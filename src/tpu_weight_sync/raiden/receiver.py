# SPDX-License-Identifier: Apache-2.0
"""Receive trainer weights over google/tpu-sync (Raiden).

Preserves exact per-tensor wire dtypes, EP dim-0 sharding for grouped MoE tensors,
TP-sharded non-expert receives with ICI all-gather (#3055), and zero resident HBM
staging outside the active sync window (google/tpu-sync#1723).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from tpu_weight_sync._tp_agree import agree_across_tp
from tpu_weight_sync.raiden.controller import (
    controller_module,
    new_weight_synchronizer,
    pick_data_endpoint,
    unit_id,
)

logger = logging.getLogger(__name__)

DEFAULT_TRANSFER_TIMEOUT_S = 300.0

PER_EXPERT_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "down_proj": ("down_proj",),
}
_GROUPED_EXPERT_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")
_GROUPED_EXPERT_BIAS_RE = re.compile(r"\.experts\.(gate_up_proj_bias|down_proj_bias)$")
_MIN_TP_SHARD_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ReceiveSpec:
    """How this rank receives one HF weight tensor from tpu-sync."""

    name: str
    global_shape: list[int]
    local_shape: list[int]
    dtype: Any
    mesh_shape: list[int]
    sharding_spec: list[str]
    global_shard_indices: list[int]
    first_expert: int | None = None
    gather_on_tp: bool = False


def parse_dtype(dtype_name: str) -> torch.dtype:
    name = dtype_name.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported wire dtype {dtype_name!r}")
    return dtype


def build_receive_spec(
    name: str,
    global_shape: list[int],
    dtype_name: str,
    *,
    ep_size: int,
    ep_rank: int,
    tp_size: int = 1,
    tp_rank: int = 0,
    unroll_grouped_experts: bool = True,
) -> ReceiveSpec:
    """Describe the receive slice for ``name`` on this TP/EP rank."""
    dtype = parse_dtype(dtype_name)
    ndim = len(global_shape)
    is_grouped_weight = ndim == 3 and _GROUPED_EXPERT_RE.search(name) is not None
    is_grouped_bias = ndim == 2 and _GROUPED_EXPERT_BIAS_RE.search(name) is not None
    is_grouped_expert = is_grouped_weight or is_grouped_bias
    if is_grouped_expert and ep_size > 1:
        if global_shape[0] % ep_size != 0:
            raise ValueError(
                f"Grouped-expert tensor {name!r} has dim 0 = {global_shape[0]}, "
                f"not divisible by ep_size = {ep_size}"
            )
        local_experts = global_shape[0] // ep_size
        return ReceiveSpec(
            name=name,
            global_shape=list(global_shape),
            local_shape=[local_experts, *global_shape[1:]],
            dtype=dtype,
            mesh_shape=[ep_size, *([1] * (ndim - 1))],
            sharding_spec=["tp", *([""] * (ndim - 1))],
            global_shard_indices=[ep_rank],
            first_expert=(ep_rank * local_experts if (is_grouped_weight and unroll_grouped_experts) else None),
        )
    if (
        not is_grouped_expert
        and tp_size > 1
        and ndim >= 1
        and global_shape[0] % tp_size == 0
        and math.prod(global_shape) * dtype.itemsize >= _MIN_TP_SHARD_BYTES
    ):
        if not 0 <= tp_rank < tp_size:
            raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")
        return ReceiveSpec(
            name=name,
            global_shape=list(global_shape),
            local_shape=[global_shape[0] // tp_size, *global_shape[1:]],
            dtype=dtype,
            mesh_shape=[tp_size, *([1] * (ndim - 1))],
            sharding_spec=["tp", *([""] * (ndim - 1))],
            global_shard_indices=[tp_rank],
            gather_on_tp=True,
        )
    first_expert = 0 if (is_grouped_weight and unroll_grouped_experts) else None
    return ReceiveSpec(
        name=name,
        global_shape=list(global_shape),
        local_shape=list(global_shape),
        dtype=dtype,
        mesh_shape=[1] * ndim,
        sharding_spec=[""] * ndim,
        global_shard_indices=[],
        first_expert=first_expert,
    )


def unroll_grouped_expert(
    name: str, local_experts: torch.Tensor, *, first_expert: int
) -> list[tuple[str, torch.Tensor]]:
    """Split a local 3D grouped expert block ``[E_local, ...]`` into per-expert HF weights."""
    experts_prefix, layout = name.rsplit(".", 1)
    projections = PER_EXPERT_PROJECTIONS[layout]
    out: list[tuple[str, torch.Tensor]] = []
    for offset, expert in enumerate(local_experts):
        if len(projections) == 1:
            out.append((f"{experts_prefix}.{first_expert + offset}.{projections[0]}.weight", expert))
        else:
            for proj, weight in zip(projections, expert.chunk(len(projections), dim=0), strict=True):
                out.append((f"{experts_prefix}.{first_expert + offset}.{proj}.weight", weight))
    return out


def _variable_metadata(**fields: Any):
    from tpu_sync.rpc import raiden_service_pb2

    return raiden_service_pb2.VariableMetadataProto(**fields)


class TpuSyncReceiver:
    """Per-rank tpu-sync receiver with transient HBM staging and optional TP all-gather."""

    def __init__(
        self,
        *,
        device: torch.device,
        controller_address: str,
        job_name: str,
        weight_shapes: Mapping[str, list[int]],
        weight_dtypes: Mapping[str, str],
        parallelism: int,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        bind_ip: str,
        tp_device_group: Any = None,
        tp_cpu_group: Any = None,
        release_staging_hbm: bool = True,
        auto_h2d: bool = True,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
        unroll_grouped_experts: bool = True,
    ) -> None:
        if transfer_timeout_s <= 0:
            raise ValueError(f"transfer_timeout_s must be positive, got {transfer_timeout_s}")
        self._device = device
        self._job_name = job_name
        self._tp_size = tp_size
        self._tp_rank = tp_rank
        self._ep_rank = ep_rank
        self._ep_size = ep_size
        self._tp_device_group = tp_device_group
        self._tp_cpu_group = tp_cpu_group
        self._release_staging_hbm = release_staging_hbm
        self._auto_h2d = auto_h2d
        self._transfer_timeout_s = float(transfer_timeout_s)
        self._active_wait_thread: threading.Thread | None = None
        self._synchronizer: Any = None
        self._staging: list[torch.Tensor] | None = None

        names = sorted(weight_shapes)
        self._specs = [
            build_receive_spec(
                name,
                list(weight_shapes[name]),
                weight_dtypes[name],
                ep_size=ep_size,
                ep_rank=ep_rank,
                tp_size=tp_size,
                tp_rank=tp_rank,
                unroll_grouped_experts=unroll_grouped_experts,
            )
            for name in names
        ]
        self._tp_gathered_count = sum(spec.gather_on_tp for spec in self._specs)
        if self._tp_gathered_count and (self._tp_device_group is None or self._tp_cpu_group is None):
            raise ValueError(
                "TP-sharded tpu-sync receive requires both tp_device_group and tp_cpu_group"
            )

        self._staging = self._alloc_staging()
        self._sync_device()

        self._synchronizer = new_weight_synchronizer(
            [[t] for t in self._staging],
            parallelism=parallelism,
            bind_ip=bind_ip,
            auto_h2d=self._auto_h2d,
        )
        data_addr = pick_data_endpoint(self._synchronizer, bind_ip, tp_rank)
        ctrl_addr = f"{bind_ip}:{self._synchronizer.listener_port}"

        variables = [
            _variable_metadata(
                name=spec.name,
                shape=spec.global_shape,
                mesh_shape=spec.mesh_shape,
                layout=list(range(len(spec.local_shape) - 1, -1, -1)),
                item_size=self._staging[idx].element_size(),
                layer_idx=idx,
                sharding_spec=spec.sharding_spec,
                global_shard_indices=spec.global_shard_indices,
            )
            for idx, spec in enumerate(self._specs)
        ]

        controller_module().RaidenControllerClientFacade(
            controller_address, name_resolver=None
        ).register_work_unit(
            unit_id(job_name, str(tp_rank)),
            [data_addr],
            ctrl_addr,
            mesh_shape=[1, tp_size],
            variables=variables,
            mesh_axes=["fsdp", "tp"],
        )

        total_mb = sum(torch.Size(s.local_shape).numel() * s.dtype.itemsize for s in self._specs) / (
            1024.0 * 1024.0
        )
        logger.info(
            "tpu-sync receiver %s/%d (ep=%d/%d) registered %d tensors "
            "(tp_sharded=%d, %.1f MiB, release_hbm=%s) at data=%s ctrl=%s -> %s",
            job_name,
            tp_rank,
            ep_rank,
            ep_size,
            len(self._specs),
            self._tp_gathered_count,
            total_mb,
            self._release_staging_hbm,
            data_addr,
            ctrl_addr,
            controller_address,
        )

    @property
    def tp_gathered_count(self) -> int:
        return self._tp_gathered_count

    @property
    def has_active_wait(self) -> bool:
        return self._active_wait_thread is not None and self._active_wait_thread.is_alive()

    def _sync_device(self) -> None:
        if self._device.type != "cpu" and torch.accelerator.is_available():
            torch.accelerator.synchronize()

    def _alloc_staging(self) -> list[torch.Tensor]:
        return [torch.empty(spec.local_shape, dtype=spec.dtype, device=self._device) for spec in self._specs]

    @torch.no_grad()
    def prepare_receive(self) -> None:
        """Re-bind transient HBM staging tensors before an incoming transfer."""
        if self._staging is not None:
            return
        t0 = time.perf_counter()
        staging = self._alloc_staging()
        self._sync_device()
        self._synchronizer.bind_weights([[t] for t in staging])
        self._staging = staging
        if self._tp_rank == 0:
            logger.info(
                "[tpu-sync] receiver %s/0 prepare_receive rebound %d staging tensors in %.3fs",
                self._job_name,
                len(staging),
                time.perf_counter() - t0,
            )

    def _wait_for_transfer_completion(self, sync_uuid: int, *, timeout_s: float) -> None:
        if self.has_active_wait:
            raise RuntimeError(
                f"tpu-sync receiver {self._job_name}/{self._tp_rank} still has a "
                "blocked waiter thread from a prior timed-out transfer; retire the engine"
            )
        synchronizer = self._synchronizer
        error: list[BaseException] = []

        def _wait() -> None:
            try:
                synchronizer.wait_for_transfer_completion(sync_uuid)
            except BaseException as exc:  # noqa: BLE001 - capture C++ waiter exception
                error.append(exc)

        thread = threading.Thread(
            target=_wait,
            name=f"tpu-sync-wait-{self._job_name}-{self._tp_rank}-{sync_uuid}",
            daemon=True,
        )
        self._active_wait_thread = thread
        try:
            thread.start()
        except BaseException:
            self._active_wait_thread = None
            raise

        thread.join(timeout=timeout_s)
        if thread.is_alive():
            raise TimeoutError(
                f"tpu-sync receiver {self._job_name}/{self._tp_rank} timed out after "
                f"{timeout_s:.1f}s waiting for transfer sync_uuid={sync_uuid}"
            )
        self._active_wait_thread = None
        if error:
            raise error[0]

    @torch.no_grad()
    def receive_weights(
        self,
        *,
        sync_uuid: int,
        timeout_s: float | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        """H2D transferred buffers, release C++ HBM holds, and return HF-named tensors."""
        t0 = time.perf_counter()
        local_error: BaseException | None = None
        weights: list[tuple[str, torch.Tensor]] = []
        gathers: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
        t_wait = t0
        t_h2d = t0
        try:
            if isinstance(sync_uuid, bool) or not isinstance(sync_uuid, int) or sync_uuid < 1:
                raise ValueError(f"sync_uuid must be an integer >= 1, got {sync_uuid!r}")
            deadline_s = self._transfer_timeout_s if timeout_s is None else float(timeout_s)
            if not math.isfinite(deadline_s) or deadline_s <= 0:
                raise ValueError(f"timeout_s must be positive, got {deadline_s}")
            self._wait_for_transfer_completion(sync_uuid, timeout_s=deadline_s)
            t_wait = time.perf_counter()

            if self._staging is None:
                raise RuntimeError(
                    f"tpu-sync receiver {self._job_name}/{self._tp_rank} has no bound "
                    "staging tensors; call tpu_sync.prepare_receive before the transfer"
                )
            staging = self._staging
            if not self._auto_h2d:
                self._synchronizer.h2d()
            self._sync_device()
            t_h2d = time.perf_counter()

            if self._release_staging_hbm:
                self._synchronizer.unbind_weights()
                self._staging = None

            staging_slots: list[torch.Tensor | None] = staging
            for idx, spec in enumerate(self._specs):
                tensor = staging_slots[idx]
                assert tensor is not None
                if spec.first_expert is not None:
                    weights.extend(unroll_grouped_expert(spec.name, tensor, first_expert=spec.first_expert))
                elif spec.gather_on_tp:
                    full = torch.empty(spec.global_shape, dtype=spec.dtype, device=self._device)
                    gathers.append((full, tensor.contiguous()))
                    weights.append((spec.name, full))
                else:
                    weights.append((spec.name, tensor))
                if self._release_staging_hbm:
                    staging_slots[idx] = None
            if gathers:
                self._sync_device()
        except BaseException as exc:  # noqa: BLE001 - synced across TP before all-gather
            gathers.clear()
            weights.clear()
            local_error = exc

        if self._tp_gathered_count:
            try:
                agree_across_tp(
                    self._tp_cpu_group,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    local_error=local_error,
                    action="TP all_gather",
                )
            except BaseException:
                gathers.clear()
                weights.clear()
                raise
            while gathers:
                full, gather_in = gathers.popleft()
                dist.all_gather_into_tensor(full, gather_in, group=self._tp_device_group)
                del gather_in
            self._sync_device()
        elif local_error is not None:
            raise local_error
        t_post = time.perf_counter()

        if self._tp_rank == 0:
            logger.info(
                "[tpu-sync] receiver %s/0 install staging: wait=%.3fs h2d=%.3fs "
                "gather_unroll=%.3fs tensors=%d (tp_gathered=%d, released_hbm=%s)",
                self._job_name,
                t_wait - t0,
                t_h2d - t_wait,
                t_post - t_h2d,
                len(weights),
                self._tp_gathered_count,
                self._release_staging_hbm,
            )
        return weights

    def shutdown(self) -> None:
        if self._synchronizer is not None:
            if self.has_active_wait:
                logger.warning(
                    "[tpu-sync] receiver %s/%d skipping C++ shutdown while a timed-out "
                    "wait_for_transfer_completion thread is still blocked",
                    self._job_name,
                    self._tp_rank,
                )
            else:
                try:
                    self._synchronizer.unbind_weights()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    pass
                try:
                    self._synchronizer.shutdown()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    pass
            self._synchronizer = None
        self._staging = None
