# SPDX-License-Identifier: Apache-2.0
"""Single owner of the shared TPU slice wire contract, packing, and send/recv membership.

The trainer and inference engine are two jobs of one physical TPU slice. ``libtpu`` builds
the slice from the slice-wide ``RANK`` / ``WORLD_SIZE``, while each job's PyTorch world keeps
its own ranks via ``TORCH_TPU_JOB_DEVICE_IDS``.

The slice may span hosts. Its ranks are host-contiguous blocks of ``TORCH_TPU_DEVICES_PER_HOST``
devices in slice-builder order, so a worker's device on its host is ``slice rank % devices per
host``: the slice rank itself on the first host only.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

TRAINER_ENV_VAR = "MILES_TPU_SHARED_SLICE"
ENGINE_ENV_VAR = "SGLANG_TPU_SHARED_SLICE"
DEVICES_PER_HOST_ENV_VAR = "TORCH_TPU_DEVICES_PER_HOST"
DEFAULT_DEVICES_PER_HOST = 8
BACKEND_NAME = "tpu_shared_slice"
TRANSFER_ALIGN_BYTES = 4096

_JOIN_TIMEOUT = timedelta(minutes=30)
_SEND_TIMEOUT = timedelta(minutes=10)


@dataclass(frozen=True)
class SharedSlice:
    rank_offset: int
    size: int
    store_host: str
    store_port: int


@dataclass(frozen=True)
class JobRank:
    rank: int
    size: int


@dataclass
class _Membership:
    backend: dist.ProcessGroup
    store: dist.Store
    slice_rank: int
    next_tags: dict[int, int] = field(default_factory=dict)


_membership: _Membership | None = None


def spec(env_var: str = TRAINER_ENV_VAR) -> SharedSlice | None:
    value = os.environ.get(env_var)
    if not value:
        return None
    offset, size, address = value.split(",")
    host, port = address.rsplit(":", 1)
    return SharedSlice(int(offset), int(size), host, int(port))


def bucket_names_key(src_slice_rank: int, dst_slice_rank: int, tag: int) -> str:
    """Store key under which the trainer posts a bucket's HF tensor names."""
    return f"bucket_names:{src_slice_rank}:{dst_slice_rank}:{tag}"


def source_rank_key(dst_slice_rank: int) -> str:
    """Store key under which the trainer posts the slice rank that sends to ``dst_slice_rank``."""
    return f"source_rank:{dst_slice_rank}"


def packed_regions(numels: list[int], dtypes: list[torch.dtype]) -> list[tuple[int, int]]:
    """Return ``(byte offset, padded byte size)`` per tensor, each rounded up to 4 KiB."""
    regions: list[tuple[int, int]] = []
    offset = 0
    for numel, dtype in zip(numels, dtypes, strict=True):
        blocks = max(1, math.ceil(numel * dtype.itemsize / TRANSFER_ALIGN_BYTES))
        size = blocks * TRANSFER_ALIGN_BYTES
        regions.append((offset, size))
        offset += size
    return regions


def pack(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Pack tensors into one 4 KiB-aligned ``int16`` buffer for ``CopyToRemoteDevice``.

    One buffer per bucket avoids crashing ``libtpu`` on many small sends; ``int16`` avoids
    padding a 1-byte trailing axis of 2 to a full TPU tile (~64x inflation).
    """
    regions = packed_regions([t.numel() for t in tensors], [t.dtype for t in tensors])
    pieces: list[torch.Tensor] = []
    for tensor, (_, size) in zip(tensors, regions, strict=True):
        if tensor.dtype.itemsize % 2 != 0:
            raise ValueError(f"cannot pack {tensor.dtype} into 16-bit words")
        words = tensor.detach().reshape(-1).view(torch.int16)
        pieces += [words, words.new_zeros(size // 2 - words.numel())]
    return torch.cat(pieces)


def _devices_per_host() -> int:
    return int(os.environ.get(DEVICES_PER_HOST_ENV_VAR) or DEFAULT_DEVICES_PER_HOST)


def _local_world_size(world_size: int) -> int:
    """``LOCAL_WORLD_SIZE`` of ``world_size`` host-contiguous ranks: all on one host, else one host's devices."""
    return min(world_size, _devices_per_host())


def enter_slice_env(shared: SharedSlice) -> JobRank:
    """Swap the engine worker's job ``RANK`` / ``WORLD_SIZE`` for the slice-wide ones ``libtpu`` reads.

    Checked before the env changes: a rank past the slice would wait in the slice builder for a
    peer that never comes.
    """
    job = JobRank(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
    if shared.rank_offset < 0 or shared.rank_offset + job.size > shared.size:
        raise ValueError(
            f"{ENGINE_ENV_VAR}: an engine of {job.size} ranks at slice rank offset {shared.rank_offset} "
            f"does not fit in a slice of {shared.size} ranks"
        )
    slice_rank = shared.rank_offset + job.rank
    os.environ["RANK"] = str(slice_rank)
    # torch_tpu pins the device to LOCAL_RANK; on a further host the slice rank carries that
    # host's offset, which the host's device numbering does not
    os.environ["LOCAL_RANK"] = str(slice_rank % _devices_per_host())
    os.environ["WORLD_SIZE"] = str(shared.size)
    os.environ["LOCAL_WORLD_SIZE"] = str(_local_world_size(shared.size))
    return job


def _join_slice(
    shared: SharedSlice,
    *,
    job: JobRank,
    timeout: timedelta,
    restore_local_rank: bool,
) -> _Membership:
    from torch._C._distributed_c10d import PrefixStore
    from torch_tpu._internal.distributed import tpu_distributed

    slice_rank = shared.rank_offset + job.rank
    device_id = tpu_distributed.global_device_id()
    store = dist.TCPStore(shared.store_host, shared.store_port, shared.size, slice_rank == 0, _JOIN_TIMEOUT)
    store.set(f"device:{slice_rank}", str(device_id))
    os.environ["TORCH_TPU_JOB_DEVICE_IDS"] = ",".join(
        store.get(f"device:{shared.rank_offset + rank}").decode() for rank in range(job.size)
    )
    backend = tpu_distributed.create_process_group(
        PrefixStore(BACKEND_NAME, store), slice_rank, shared.size, timeout
    )
    os.environ["RANK"] = str(job.rank)
    os.environ["WORLD_SIZE"] = str(job.size)
    if restore_local_rank:
        # The device is pinned by now; the engine's per-host leader checks read LOCAL_RANK == 0,
        # so this is the job's rank within its host, as the launcher set it.
        os.environ["LOCAL_RANK"] = str(job.rank % _devices_per_host())
        os.environ["LOCAL_WORLD_SIZE"] = str(_local_world_size(job.size))
    else:
        os.environ["LOCAL_WORLD_SIZE"] = str(job.size)
    return _Membership(backend=backend, store=store, slice_rank=slice_rank)


def join_trainer(
    shared: SharedSlice,
    *,
    job_rank: int,
    job_size: int,
    node_rank_env_var: str = "MILES_RAY_NODE_RANK",
) -> None:
    """Validate host/device alignment and join the shared slice before the first TPU op."""
    global _membership
    slice_rank = shared.rank_offset + job_rank
    host, device = divmod(slice_rank, _devices_per_host())
    node_rank = os.environ.get(node_rank_env_var)
    if node_rank is not None and int(node_rank) != host:
        raise RuntimeError(f"slice rank {slice_rank} belongs on host {host}, not on {node_rank_env_var}={node_rank}")
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_rank != device:
        raise RuntimeError(
            f"slice rank {slice_rank} belongs on device {device} of host {host}, not on device {local_rank}: "
            f"order the Ray nodes by slice host with {node_rank_env_var}"
        )
    os.environ["RANK"] = str(slice_rank)
    os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = str(shared.size)
    os.environ.setdefault("MASTER_ADDR", shared.store_host)
    os.environ.setdefault("MASTER_PORT", str(shared.store_port))
    _membership = _join_slice(
        shared,
        job=JobRank(job_rank, job_size),
        timeout=_SEND_TIMEOUT,
        restore_local_rank=False,
    )


def join_engine(shared: SharedSlice, job: JobRank) -> None:
    """Join the shared slice from an inference worker and restore its job env."""
    global _membership
    _membership = _join_slice(shared, job=job, timeout=_JOIN_TIMEOUT, restore_local_rank=True)
    logger.info(
        "Joined the shared TPU slice as rank %d of %d (job devices %s)",
        _membership.slice_rank,
        shared.size,
        os.environ["TORCH_TPU_JOB_DEVICE_IDS"],
    )


def joined() -> bool:
    return _membership is not None


def reset_tags() -> None:
    assert _membership is not None, "shared slice is not joined"
    _membership.next_tags.clear()


def pair_sources(
    trainer_slice_ranks: list[int],
    engine_slice_ranks: list[int],
    *,
    strategy: str = "offset",
) -> dict[int, int]:
    """Map each engine slice rank to the trainer slice rank that sends its weights.

    ``offset`` preserves contiguous job pairing (``trainer[i % len(trainer)]``).
    ``same_chip`` pairs co-located cores on the same chip (``dst ^ 1``) so transfers
    ride the on-chip die-to-die link rather than cross-chip ICI.
    """
    if not trainer_slice_ranks or not engine_slice_ranks:
        raise ValueError("trainer_slice_ranks and engine_slice_ranks must be nonempty")
    trainer_set = set(trainer_slice_ranks)
    if len(trainer_set) != len(trainer_slice_ranks):
        raise ValueError(f"duplicate trainer slice ranks: {trainer_slice_ranks}")
    if len(set(engine_slice_ranks)) != len(engine_slice_ranks):
        raise ValueError(f"duplicate engine slice ranks: {engine_slice_ranks}")
    if strategy == "offset":
        return {
            dst: trainer_slice_ranks[idx % len(trainer_slice_ranks)]
            for idx, dst in enumerate(engine_slice_ranks)
        }
    if strategy == "same_chip":
        mapping: dict[int, int] = {}
        for dst in engine_slice_ranks:
            src = dst ^ 1
            if src not in trainer_set:
                raise ValueError(
                    f"same_chip pairing requires trainer rank {src} for engine rank {dst}; "
                    f"got trainers={trainer_slice_ranks}, engines={engine_slice_ranks}"
                )
            mapping[dst] = src
        return mapping
    raise ValueError(f"unknown ICI pairing strategy: {strategy!r} (expected 'offset' or 'same_chip')")


def post_sources(source_of: dict[int, int]) -> None:
    assert _membership is not None, "shared slice is not joined"
    for dst_slice_rank, src_slice_rank in source_of.items():
        _membership.store.set(source_rank_key(dst_slice_rank), str(src_slice_rank))


def flatten_direct(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """View tensors as contiguous 1D ``int16`` buffers for direct ``CopyToRemoteDevice``.

    Flattening to 1D ``int16`` avoids XLA tile-padding mismatches on 3D+ weights (e.g., ``conv1d``)
    and silent physical-layout mismatches between sender and receiver while avoiding ``pack()`` copies.
    """
    flat: list[torch.Tensor] = []
    for tensor in tensors:
        if tensor.dtype.itemsize % 2 != 0:
            raise ValueError(f"cannot send {tensor.dtype} over direct ICI (requires even-byte dtype)")
        if tensor.ndim == 1 and tensor.dtype == torch.int16 and tensor.is_contiguous():
            flat.append(tensor.detach())
        else:
            flat.append(tensor.detach().contiguous().reshape(-1).view(torch.int16))
    return flat


def send(
    payload: torch.Tensor | list[torch.Tensor],
    dst_slice_rank: int,
    *,
    names: list[str],
) -> None:
    """Send either a packed ``int16`` buffer or a direct list of 1D ``int16``-viewed tensors."""
    assert _membership is not None, "shared slice is not joined"
    tag = _membership.next_tags[dst_slice_rank] = _membership.next_tags.get(dst_slice_rank, 0) + 1
    key = bucket_names_key(_membership.slice_rank, dst_slice_rank, tag)
    if isinstance(payload, torch.Tensor):
        _membership.store.set(key, json.dumps(names))
        _membership.backend.send([payload], dst_slice_rank, tag).wait()
    else:
        tensors = list(payload)
        if len(tensors) != len(names):
            raise ValueError(f"expected {len(names)} tensors for direct ICI send, got {len(tensors)}")
        flat = flatten_direct(tensors)
        _membership.store.set(key, json.dumps({"names": names, "packed": False}))
        _membership.backend.send(flat, dst_slice_rank, tag).wait()


class SharedSliceBucket(list[tuple[str, torch.Tensor]]):
    """One rank's partial update. Disk checkpoint iterators never carry this marker."""

    incremental: bool = True


def _dtype(dtype: str | torch.dtype) -> torch.dtype:
    return dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)


class SharedSliceReceiver:
    """Receives each update bucket from the trainer slice rank paired with this rank."""

    def __init__(
        self,
        backend: Any,
        store: Any,
        src_slice_rank: int,
        slice_rank: int,
    ) -> None:
        self._backend = backend
        self._store = store
        self._src_slice_rank = src_slice_rank
        self._slice_rank = slice_rank
        self._next_tag = 0

    def receive(
        self,
        names: list[str],
        dtypes: list[str | torch.dtype],
        shapes: list[list[int]],
        device: torch.device | str,
    ) -> list[tuple[str, torch.Tensor]]:
        """Ignore rank 0's ``names``; read this rank's own posted metadata from the store."""
        resolved_dtypes = [_dtype(dtype) for dtype in dtypes]
        self._next_tag += 1
        key = bucket_names_key(self._src_slice_rank, self._slice_rank, self._next_tag)
        raw_meta = json.loads(self._store.get(key))
        self._store.delete_key(key)
        if isinstance(raw_meta, dict) and raw_meta.get("packed") is False:
            own_names = raw_meta["names"]
            assert len(own_names) == len(shapes), (len(own_names), len(shapes))
            for dtype in resolved_dtypes:
                if dtype.itemsize % 2 != 0:
                    raise ValueError(f"cannot receive {dtype} over direct ICI (requires even-byte dtype)")
            buffers = [
                torch.empty((math.prod(shape) * dtype.itemsize // 2,), dtype=torch.int16, device=device)
                for shape, dtype in zip(shapes, resolved_dtypes, strict=True)
            ]
            self._backend.recv(buffers, self._src_slice_rank, self._next_tag).wait()
            for buf in reversed(buffers):
                if buf.numel() > 0:
                    # wait() returns once buffers are announced, not once bytes land; read 1 element to fence.
                    buf[:1].cpu()
                    break
            return SharedSliceBucket(
                (name, buf.view(dtype).view(shape))
                for name, buf, dtype, shape in zip(own_names, buffers, resolved_dtypes, shapes, strict=True)
            )
        own_names = raw_meta
        numels = [math.prod(shape) for shape in shapes]
        regions = packed_regions(numels, resolved_dtypes)
        offset, size = regions[-1]
        packed = torch.empty((offset + size) // 2, dtype=torch.int16, device=device)
        self._backend.recv([packed], self._src_slice_rank, self._next_tag).wait()
        # wait() returns once the buffer is announced, not once bytes land; read 1 element to fence.
        packed[:1].cpu()
        assert len(own_names) == len(shapes), (len(own_names), len(shapes))
        return SharedSliceBucket(
            (
                name,
                packed[reg_offset // 2 : (reg_offset + numel * dtype.itemsize) // 2]
                .view(dtype)
                .view(shape),
            )
            for name, dtype, shape, numel, (reg_offset, _) in zip(
                own_names, resolved_dtypes, shapes, numels, regions, strict=True
            )
        )


def receiver(tp_rank: int) -> SharedSliceReceiver:
    """Return a receiver bound to the trainer slice rank posted for this rank, else ``tp_rank``."""
    assert _membership is not None, f"{ENGINE_ENV_VAR} is unset or the slice was not joined"
    key = source_rank_key(_membership.slice_rank)
    src_slice_rank = int(_membership.store.get(key)) if _membership.store.check([key]) else tp_rank
    return SharedSliceReceiver(
        _membership.backend,
        _membership.store,
        src_slice_rank=src_slice_rank,
        slice_rank=_membership.slice_rank,
    )
