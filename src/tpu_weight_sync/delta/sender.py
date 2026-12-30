# SPDX-License-Identifier: Apache-2.0
"""Rank-local TBD1 data plane for CPU tensors exported by a trainer."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import platform
import queue
import re
import socket
import threading
import time
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

import numpy as np
import torch

from tpu_weight_sync.delta._compat import (
    ENCODING_FULL_RAW,
    ENCODING_UNCHANGED,
    MSG_RELAY_DONE,
    MSG_RELAY_SHARD,
    MSG_SHARD,
    MSG_SYNC_DONE,
    RELAY_HOPS_STRUCT,
    SYNC_DONE_STRUCT,
    adler32_u32,
    crc32c_u32,
    encode_gap_byteplane_zstd,
    encode_gap_byteplane_zstd_fused_ptr,
    encode_shard_header,
    has_crc32c,
    is_equal_u8,
    pack_frame_prefix,
    stream_id_to_bytes,
    write_frame,
    write_frame_prepacked,
)
from tpu_weight_sync.delta.coordinator import (
    _EXPERT_LAYOUT_ROW_MAJOR,
    _VALID_EXPERT_LAYOUTS,
    _env_opt_positive_int,
    _parse_host_port,
    _validate_endpoint_modes,
)
from tpu_weight_sync.contracts import ShardBlock
from tpu_weight_sync.delta.placement import ExpertPlacement

logger = logging.getLogger(__name__)

_GROUPED_EXPERT_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")
_GROUPED_EXPERT_BIAS_RE = re.compile(r"\.experts\.(gate_up_proj_bias|down_proj_bias)$")
# Must match sglang_tpu.rl.weight_sync.tpu_sync_receiver._MIN_TP_SHARD_BYTES.
_MIN_TP_SHARD_BYTES = 1024 * 1024
_DEFAULT_ENC_WORKERS = int(os.environ.get("TPU_DELTA_ENCODE_WORKERS") or str(min(16, os.cpu_count() or 8)))
_DEFAULT_INFLIGHT = int(os.environ.get("TPU_DELTA_INFLIGHT") or str(max(_DEFAULT_ENC_WORKERS * 2, 32)))


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _env_flag_default(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip() == "1"


def _env_nonneg_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"[tpu-delta] {name} must be a non-negative integer, got {raw!r}")
    return value


_MPOL_PREFERRED = 1
_SYS_SET_MEMPOLICY_BY_ARCH = {
    "x86_64": 238,
    "amd64": 238,
    "aarch64": 237,
    "arm64": 237,
}
_NUMA_TLS = threading.local()


class _NumaPinConfig:
    __slots__ = ("enc_cpus", "node", "node_cpus", "phys_only")

    def __init__(
        self, node: int, node_cpus: frozenset[int], enc_cpus: frozenset[int], phys_only: bool
    ) -> None:
        self.node = node
        self.node_cpus = node_cpus
        self.enc_cpus = enc_cpus
        self.phys_only = phys_only


def _parse_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"[tpu-delta-numa] invalid cpulist range {part!r}")
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _discover_numa_nodes(sys_node_root: str = "/sys/devices/system/node") -> list[int]:
    online_path = os.path.join(sys_node_root, "online")
    if os.path.exists(online_path):
        with open(online_path, encoding="utf-8") as f:
            nodes = _parse_cpulist(f.read())
        if nodes:
            return nodes
    if os.path.isdir(sys_node_root):
        found = [
            int(name[4:])
            for name in os.listdir(sys_node_root)
            if name.startswith("node") and name[4:].isdigit()
        ]
        if found:
            return sorted(found)
    return []


def _select_physical_cpus(
    cpus: frozenset[int], sys_cpu_root: str = "/sys/devices/system/cpu"
) -> frozenset[int]:
    seen_groups: set[tuple[int, ...]] = set()
    phys: list[int] = []
    for cpu in sorted(cpus):
        sib_path = os.path.join(sys_cpu_root, f"cpu{cpu}", "topology", "thread_siblings_list")
        try:
            with open(sib_path, encoding="utf-8") as f:
                sibs = tuple(_parse_cpulist(f.read()))
        except OSError:
            return cpus
        if not sibs:
            return cpus
        if sibs not in seen_groups:
            seen_groups.add(sibs)
            phys.append(cpu)
    return frozenset(phys) if phys else cpus


def _resolve_numa_node(rank: int) -> tuple[int, int, int]:
    """Return ``(node, local_rank, local_world_size)`` for ``rank``."""
    raw_map = os.environ.get("TPU_DELTA_NUMA_MAP", "").strip()
    if raw_map:
        node_map = [int(x.strip()) for x in raw_map.split(",") if x.strip()]
        if not node_map or any(n < 0 for n in node_map):
            raise ValueError(f"[tpu-delta-numa] invalid TPU_DELTA_NUMA_MAP={raw_map!r}")
        local_world = len(node_map)
        raw_lr = os.environ.get("LOCAL_RANK", "").strip()
        local_rank = int(raw_lr) if raw_lr else (rank % local_world)
        if not 0 <= local_rank < local_world:
            raise ValueError(
                f"[tpu-delta-numa] local_rank={local_rank} out of bounds for TPU_DELTA_NUMA_MAP len={local_world}"
            )
        return node_map[local_rank], local_rank, local_world
    nodes = _discover_numa_nodes()
    if not nodes:
        raise RuntimeError("[tpu-delta-numa] no NUMA nodes found under /sys/devices/system/node")
    local_world = _env_opt_positive_int("LOCAL_WORLD_SIZE") or 8
    raw_lr = os.environ.get("LOCAL_RANK", "").strip()
    local_rank = int(raw_lr) if raw_lr else (rank % local_world)
    if local_rank < 0:
        raise ValueError(f"[tpu-delta-numa] invalid local_rank={local_rank}")
    local_idx = local_rank % local_world
    node_idx = min((local_idx * len(nodes)) // local_world, len(nodes) - 1)
    return nodes[node_idx], local_rank, local_world


def _build_numa_pin_config(rank: int, enc_workers: int) -> tuple[_NumaPinConfig, int, int] | None:
    if not _env_flag("TPU_DELTA_NUMA_PIN"):
        return None
    node, local_rank, local_world = _resolve_numa_node(rank)
    cpulist_path = f"/sys/devices/system/node/node{node}/cpulist"
    with open(cpulist_path, encoding="utf-8") as f:
        raw_cpus = frozenset(_parse_cpulist(f.read()))
    if hasattr(
        os, "sched_getaffinity"
    ):  # config-access-exempt: Linux-only affinity API absent on macOS dev hosts
        allowed = os.sched_getaffinity(0)
        node_cpus = raw_cpus & allowed
    else:
        node_cpus = raw_cpus
    if not node_cpus:
        raise RuntimeError(f"[tpu-delta-numa] NUMA node {node} has no allowed CPUs (raw={len(raw_cpus)})")
    phys_cpus = _select_physical_cpus(node_cpus)
    phys_only = len(phys_cpus) >= max(1, enc_workers)
    enc_cpus = phys_cpus if phys_only else node_cpus
    return (
        _NumaPinConfig(node=node, node_cpus=node_cpus, enc_cpus=enc_cpus, phys_only=phys_only),
        local_rank,
        local_world,
    )


def _set_mempolicy_preferred(node: int) -> tuple[bool, str]:
    """Best-effort per-thread ``set_mempolicy(MPOL_PREFERRED, {node})`` (fail-soft if blocked)."""
    if os.uname().sysname != "Linux":
        return False, f"unsupported_os:{os.uname().sysname}"
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = (node // word_bits) + 1
    mask = (ctypes.c_ulong * n_words)()
    mask[node // word_bits] = 1 << (node % word_bits)
    maxnode = ctypes.c_ulong(n_words * word_bits + 1)
    try:
        libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
        ctypes.set_errno(0)
        rc = libnuma.set_mempolicy(_MPOL_PREFERRED, mask, maxnode)
        if rc == 0:
            return True, "libnuma"
        err = ctypes.get_errno()
        return False, f"libnuma_errno={err}({os.strerror(err)})"
    except OSError:
        pass
    arch = platform.machine().lower()
    sys_nr = _SYS_SET_MEMPOLICY_BY_ARCH.get(arch)
    if sys_nr is None:
        return False, f"unsupported_arch:{arch}"
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ctypes.set_errno(0)
        rc = libc.syscall(ctypes.c_long(sys_nr), ctypes.c_int(_MPOL_PREFERRED), mask, maxnode)
        if rc == 0:
            return True, f"syscall({sys_nr})"
        err = ctypes.get_errno()
        return False, f"syscall_errno={err}({os.strerror(err)})"
    except OSError as exc:
        return False, f"libc_error:{exc}"


def _apply_numa_to_thread(cfg: _NumaPinConfig, is_encoder: bool) -> tuple[bool, bool, str]:
    """Apply NUMA CPU affinity and MPOL_PREFERRED to the calling thread once per config."""
    target_cpus = cfg.enc_cpus if is_encoder else cfg.node_cpus
    state = (cfg.node, target_cpus)
    prev = getattr(
        _NUMA_TLS, "applied", None
    )  # config-access-exempt: threading.local lazy slot initialization
    if prev == state:
        return True, True, "cached"
    aff_ok = False
    aff_detail = "unavailable"
    if hasattr(
        os, "sched_setaffinity"
    ):  # config-access-exempt: Linux-only affinity API absent on macOS dev hosts
        try:
            os.sched_setaffinity(0, target_cpus)
            aff_ok = True
            aff_detail = "ok"
        except OSError as exc:
            aff_detail = f"errno={exc.errno}({exc.strerror})"
    mp_ok, mp_detail = _set_mempolicy_preferred(cfg.node)
    if aff_ok and mp_ok:
        _NUMA_TLS.applied = state
    return aff_ok, mp_ok, f"aff={aff_detail},mp={mp_detail}"


def _replicated_owner(name: str, world_size: int) -> int:
    """Deterministically spread unsharded/replicated tensors across trainer ranks."""
    return (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) % world_size


_SliceKey = tuple[str, tuple[int, int, int] | None]
_EncodeKey = tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None]
_EncodedShard = tuple[_EncodeKey, _SliceKey, np.ndarray, int, bytes | None, int, int]


def _is_grouped_expert(name: str, global_shape: list[int]) -> bool:
    ndim = len(global_shape)
    return (ndim == 3 and _GROUPED_EXPERT_RE.search(name) is not None) or (
        ndim == 2 and _GROUPED_EXPERT_BIAS_RE.search(name) is not None
    )


def _is_tp_sharded_non_expert(
    name: str,
    global_shape: list[int],
    dtype_nbytes: int,
    tp_size: int,
) -> bool:
    return (
        not _is_grouped_expert(name, global_shape)
        and tp_size > 1
        and len(global_shape) >= 1
        and global_shape[0] % tp_size == 0
        and math.prod(global_shape) * dtype_nbytes >= _MIN_TP_SHARD_BYTES
    )


_LocalWeight = tuple[str, torch.Tensor, ShardBlock | None]
SendResult = tuple[dict[_SliceKey, np.ndarray], int, int, int]


def _full_shape(tensor: torch.Tensor, block: ShardBlock | None) -> list[int]:
    shape = list(tensor.shape)
    if block is not None:
        shape[block.dim] *= block.count
    return shape


def _route_dim0_target(
    *,
    name: str,
    local_tensor: torch.Tensor,
    block: ShardBlock | None,
    global_shape: list[int],
    ep: dict[str, Any],
    size_key: str,
    rank_key: str,
    label: str,
) -> tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None] | None:
    if block is not None and block.dim != 0:
        raise ValueError(
            f"[tpu-delta] {label} {name!r} is sharded on dim={block.dim}, "
            f"but {size_key} rollout receivers require dim=0 sharding"
        )
    group_size = int(ep[size_key])
    group_rank = int(ep[rank_key])
    if global_shape[0] % group_size != 0:
        raise ValueError(
            f"[tpu-delta] {label} {name!r} dim 0 = {global_shape[0]} not divisible by {size_key} = {group_size}"
        )
    src_len = int(local_tensor.shape[0])
    src_lo = 0 if block is None else block.index * src_len
    src_hi = src_lo + src_len
    dst_len = global_shape[0] // group_size
    dst_lo = group_rank * dst_len
    dst_hi = dst_lo + dst_len
    ov_lo = max(src_lo, dst_lo)
    ov_hi = min(src_hi, dst_hi)
    if ov_lo >= ov_hi:
        return None
    ov_len = ov_hi - ov_lo
    src_slice = None if (ov_lo == src_lo and ov_len == src_len) else (0, ov_lo - src_lo, ov_len)
    dst_slice = None if (ov_lo == dst_lo and ov_len == dst_len) else (0, ov_lo - dst_lo, ov_len)
    return (ep["data_addr"], src_slice, dst_slice)


def _route_shard(
    *,
    name: str,
    local_tensor: torch.Tensor,
    block: ShardBlock | None,
    global_shape: list[int],
    rank: int,
    endpoints: Sequence[dict[str, Any]],
    world_size: int = 1,
) -> list[tuple[str, tuple[int, int, int] | None, tuple[int, int, int] | None]]:
    """Return ``(data_addr, src_dim0_slice, dst_slice)`` targets for this rank's shard."""
    if (
        local_tensor.is_meta
        or (block is None and rank != _replicated_owner(name, world_size))
        or local_tensor.numel() == 0
    ):
        return []
    grouped = _is_grouped_expert(name, global_shape)
    replicated_dst = (
        None
        if block is None
        else (block.dim, block.index * int(local_tensor.shape[block.dim]), int(local_tensor.shape[block.dim]))
    )
    dtype_nbytes = local_tensor.element_size()
    routes = []
    for ep in endpoints:
        if grouped and int(ep["ep_size"]) > 1:
            target = _route_dim0_target(
                name=name,
                local_tensor=local_tensor,
                block=block,
                global_shape=global_shape,
                ep=ep,
                size_key="ep_size",
                rank_key="ep_rank",
                label="grouped expert tensor",
            )
            if target is not None:
                routes.append(target)
        elif ep["tp_shard_non_expert"] and _is_tp_sharded_non_expert(
            name, global_shape, dtype_nbytes, int(ep["tp_size"])
        ):
            target = _route_dim0_target(
                name=name,
                local_tensor=local_tensor,
                block=block,
                global_shape=global_shape,
                ep=ep,
                size_key="tp_size",
                rank_key="tp_rank",
                label="TP-sharded non-expert tensor",
            )
            if target is not None:
                routes.append(target)
        else:
            routes.append((ep["data_addr"], None, replicated_dst))
    return routes


def _slice_to_u8(tensor: torch.Tensor, src_slice: tuple[int, int, int] | None) -> np.ndarray:
    view = tensor if src_slice is None else tensor.narrow(*src_slice)
    contig = view.contiguous()
    # Keep an owned copy so previous-step snapshots never alias reusable staging buffers.
    return contig.reshape(-1).view(torch.uint8).numpy().copy()


def _view_bf16_strided_args(view: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int]:
    """Return ``(keepalive_tensor, base_ptr, n_rows, row_elems, row_stride_bytes)`` without unnecessary copy."""
    if view.is_contiguous():
        row_elems = int(view.numel())
        return view, view.data_ptr(), 1, row_elems, row_elems * 2
    if view.ndim == 2 and view.stride(1) == 1 and view.stride(0) >= view.shape[1]:
        return view, view.data_ptr(), int(view.shape[0]), int(view.shape[1]), int(view.stride(0)) * 2
    if (
        view.ndim == 3
        and view.stride(2) == 1
        and view.stride(1) == view.shape[2]
        and view.stride(0) >= view.shape[1] * view.shape[2]
    ):
        row_elems = int(view.shape[1]) * int(view.shape[2])
        return view, view.data_ptr(), int(view.shape[0]), row_elems, int(view.stride(0)) * 2
    contig = view.contiguous()
    row_elems = int(contig.numel())
    return contig, contig.data_ptr(), 1, row_elems, row_elems * 2


def _encode_one_task(
    *,
    name: str,
    dtype_name: str,
    global_shape: list[int],
    local_tensor: torch.Tensor,
    src_slice: tuple[int, int, int] | None,
    dst_slice: tuple[int, int, int] | None,
    old_u8: np.ndarray | None,
    is_full: bool,
    skip_unchanged_copy: bool = False,
    fused_encode: bool = False,
    use_crc32c: bool = False,
    prof: bool = False,
) -> tuple[
    _SliceKey,
    np.ndarray,
    int,
    bytes | None,
    int,
    int,
    tuple[float, float, float, float, float, float, str] | None,
]:
    """Encode one unique ``(name, src_slice)`` chunk without eagerly copying ``FULL_RAW`` payloads."""
    if (
        fused_encode
        and not is_full
        and old_u8 is not None
        and old_u8.flags.writeable
        and local_tensor.dtype == torch.bfloat16
        and local_tensor.device.type == "cpu"
        and dtype_name.removeprefix("torch.") == "bfloat16"
    ):
        t0 = time.perf_counter() if prof else 0.0
        view = local_tensor if src_slice is None else local_tensor.narrow(*src_slice)
        keepalive, base_ptr, n_rows, row_elems, row_stride_bytes = _view_bf16_strided_args(view)
        t_prep = time.perf_counter() if prof else 0.0
        nbytes = n_rows * row_elems * 2
        prof_times = [0.0, 0.0, 0.0] if prof else None
        fused_used = False
        try:
            encoding, body = encode_gap_byteplane_zstd_fused_ptr(
                old_u8,
                base_ptr,
                n_rows=n_rows,
                row_elems=row_elems,
                new_row_stride_bytes=row_stride_bytes,
                dtype_name=dtype_name,
                update_old=True,
                allow_empty_raw=True,
                prof_times=prof_times,
            )
            fused_used = True
        except RuntimeError:
            # C codec unavailable (no mutation happened); fall through to non-fused path.
            fused_used = False
        if fused_used:
            del keepalive
            t_after = time.perf_counter() if prof else 0.0
            sl_s = (t_prep - t0) if prof else 0.0
            de_s, zc_s, su_s = prof_times if prof_times is not None else (0.0, 0.0, 0.0)
            co_s = (t_after - t_prep) if prof else 0.0
            if encoding == ENCODING_UNCHANGED:
                enc_prof = (sl_s, co_s, de_s, zc_s, su_s, 0.0, "unchanged") if prof else None
                return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, nbytes, enc_prof
            checksum_fn = crc32c_u32 if use_crc32c else adler32_u32
            if encoding == ENCODING_FULL_RAW:
                # old_u8 was updated in place to match the new tensor bytes.
                checksum = checksum_fn(old_u8)
                enc_prof = (
                    (sl_s, co_s, de_s, zc_s, su_s, time.perf_counter() - t_after, "full_raw")
                    if prof
                    else None
                )
                return (name, src_slice), old_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
            checksum = checksum_fn(body)
            enc_prof = (
                (sl_s, co_s, de_s, zc_s, su_s, time.perf_counter() - t_after, "delta") if prof else None
            )
            return (name, src_slice), old_u8, encoding, body, checksum, nbytes, enc_prof

    if skip_unchanged_copy and not is_full and old_u8 is not None:
        t0 = time.perf_counter() if prof else 0.0
        view = local_tensor if src_slice is None else local_tensor.narrow(*src_slice)
        if view.is_contiguous():
            view_u8 = view.reshape(-1).view(torch.uint8).numpy()
            if is_equal_u8(old_u8, view_u8):
                # Return old_u8 (owned snapshot), never view_u8 which aliases reusable _d2h_buffers.
                enc_prof = (0.0, time.perf_counter() - t0, 0.0, 0.0, 0.0, 0.0, "unchanged") if prof else None
                return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, int(view_u8.size), enc_prof

    checksum_fn = crc32c_u32 if use_crc32c else adler32_u32
    t0 = time.perf_counter() if prof else 0.0
    new_u8 = _slice_to_u8(local_tensor, src_slice)
    t1 = time.perf_counter() if prof else 0.0
    nbytes = int(new_u8.size)
    if is_full or old_u8 is None:
        # Defer FULL_RAW payload framing to _send_shards so peak DRAM avoids duplicating every shard.
        checksum = checksum_fn(new_u8)
        enc_prof = (t1 - t0, 0.0, 0.0, 0.0, 0.0, time.perf_counter() - t1, "full_raw") if prof else None
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
    encoding, body = encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name=dtype_name, allow_empty_raw=True)
    t2 = time.perf_counter() if prof else 0.0
    if encoding == ENCODING_UNCHANGED:
        enc_prof = (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, 0.0, "unchanged") if prof else None
        return (name, src_slice), old_u8, ENCODING_UNCHANGED, None, 0, nbytes, enc_prof
    if encoding == ENCODING_FULL_RAW:
        checksum = checksum_fn(new_u8)
        enc_prof = (
            (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, time.perf_counter() - t2, "full_raw") if prof else None
        )
        return (name, src_slice), new_u8, ENCODING_FULL_RAW, None, checksum, nbytes, enc_prof
    checksum = checksum_fn(body)
    enc_prof = (t1 - t0, t2 - t1, t2 - t1, 0.0, 0.0, time.perf_counter() - t2, "delta") if prof else None
    return (name, src_slice), new_u8, encoding, body, checksum, nbytes, enc_prof


class Sender:
    """One trainer rank's sockets and snapshots. Calls must be serialized.

    Pass host tensors (or non-owner meta placeholders) to send. Keep them alive
    and immutable until send returns. On uncertainty reset all senders and the
    coordinator together: fused encoding can modify a previous snapshot in place.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        timeout_s: float,
        expert_layout: str = _EXPERT_LAYOUT_ROW_MAJOR,
        numa_cfg: _NumaPinConfig | None = None,
        expert_placements: Mapping[str, ExpertPlacement] | None = None,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        if expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(f"unsupported expert layout {expert_layout!r}")
        self.rank = rank
        self.world_size = world_size
        self.timeout_s = timeout_s
        self._expert_layout = expert_layout
        self._numa_cfg = numa_cfg
        self._expert_placements = dict(expert_placements or {})
        self._conns: dict[str, socket.socket] = {}
        self._conns_lock = threading.Lock()
        self._sndbuf_logged = False
        self.stream_id: str | None = None
        self.committed_version: int | None = None
        self.snapshots: dict[_SliceKey, np.ndarray] = {}
        self._pending: tuple[str, int, SendResult] | None = None
        self._placement: dict[str, tuple[tuple[int, ...], torch.dtype, ShardBlock | None, bool]] = {}
        self._endpoints: dict[str, list[dict[str, Any]]] = {}
        self.egress_bytes_by_addr: dict[str, int] = {}

    def reset(self) -> None:
        self._close_conns()
        self.snapshots.clear()
        self._placement.clear()
        self._endpoints.clear()
        self.egress_bytes_by_addr = {}
        self._pending = None
        self.stream_id = None
        self.committed_version = None

    close = reset

    def _check_placement(
        self,
        local_weights: list[_LocalWeight],
        plan: Mapping[str, Any],
        endpoints: dict[str, list[dict[str, Any]]],
    ) -> set[str]:
        """A snapshot's local slice must still refer to the same global elements and lanes."""
        placement = {name: (tuple(t.shape), t.dtype, block, t.is_meta) for name, t, block in local_weights}
        skipped = set(plan.get("skipped_weights", ()))
        if not endpoints or not all(endpoints.values()):
            raise ValueError("expected nonempty destination cells and lanes")
        if plan["is_full"]:
            if self._expert_placements.keys() - placement.keys():
                raise ValueError("Missing mapped weights in full transfer")
            if skipped:
                raise ValueError("full transfer cannot skip weights")
            self._placement = placement
        else:
            if self._placement.keys() - placement.keys() != skipped or any(
                self._placement.get(name) != spec for name, spec in placement.items()
            ):
                raise ValueError("source placement changed within a stream; reset and send a full update")
            if any(self._endpoints.get(cell) != lanes for cell, lanes in endpoints.items()):
                raise ValueError(
                    "destination placement changed within a stream; reset and send a full update"
                )
        # A removed cell can miss deltas. Never accept its return without a full transfer.
        self._endpoints = {cell: [dict(lane) for lane in lanes] for cell, lanes in endpoints.items()}
        return skipped

    def send(
        self,
        local_weights: list[_LocalWeight],
        plan: Mapping[str, Any],
        *,
        cancel_event: threading.Event | None = None,
        prof_out: dict[str, float] | None = None,
    ) -> SendResult:
        """Return provisional snapshots and the raw byte, wire byte and dirty shard counts."""
        if self._pending is not None:
            raise RuntimeError("commit or reset the pending transfer before sending another")
        if self.world_size != plan["world_size"]:
            raise ValueError("sender and coordinator disagree on world size")
        if plan["is_full"]:
            # Release old snapshots before full encoding to bound peak host memory.
            self.reset()
        elif self.stream_id != plan["stream_id"] or self.committed_version != plan["base_version"]:
            raise RuntimeError("delta does not match the sender's committed stream and version")
        endpoint_table = plan["endpoints"]
        relay_root_cell_ids = plan["relay_root_cell_ids"]
        rank = self.rank
        if relay_root_cell_ids is not None:
            root_cell = relay_root_cell_ids[rank % len(relay_root_cell_ids)]
            target_endpoints = endpoint_table[root_cell]
        else:
            target_endpoints = [ep for eps in endpoint_table.values() for ep in eps]
        target_addrs = [ep["data_addr"] for ep in target_endpoints]

        try:
            skipped = self._check_placement(local_weights, plan, endpoint_table)
            self.egress_bytes_by_addr = {}
            result = self._encode_and_send_no_gloo(
                local_weights,
                rank=rank,
                all_endpoints=target_endpoints,
                all_addrs=target_addrs,
                is_full=plan["is_full"],
                stream_bytes=stream_id_to_bytes(plan["stream_id"]),
                base_version=plan["base_version"],
                target_version=plan["target_version"],
                relay_hops=len(relay_root_cell_ids) - 1 if relay_root_cell_ids else 0,
                cancel_event=cancel_event,
                prof_out=prof_out,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("transfer cancelled before all shards completed")
            if skipped:
                result[0].update((key, data) for key, data in self.snapshots.items() if key[0] in skipped)
        except BaseException:
            self.reset()
            raise
        self._pending = (plan["stream_id"], plan["target_version"], result)
        return result

    def commit(self, plan: Mapping[str, Any], result: SendResult) -> None:
        """Retain snapshots only after all ranks agree that installation succeeded."""
        if (
            self._pending is None
            or self._pending[:2] != (plan["stream_id"], plan["target_version"])
            or self._pending[2] is not result
        ):
            raise RuntimeError("commit requires this sender's pending plan and send result")
        self.stream_id, self.committed_version, _ = self._pending
        self.snapshots = result[0]
        self._pending = None

    def _close_conns(self) -> None:
        with self._conns_lock:
            socks = list(self._conns.values())
            self._conns.clear()
        for sock in socks:
            try:
                sock.close()
            except OSError:
                logger.debug("Failed to close delta socket", exc_info=True)

    def _get_conn(self, data_addr: str) -> socket.socket:
        with self._conns_lock:
            sock = self._conns.get(data_addr)
        if sock is not None:
            return sock
        host, port = _parse_host_port(data_addr)
        new_sock = socket.create_connection((host, port), timeout=self.timeout_s)
        new_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req_sndbuf = _env_opt_positive_int("TPU_DELTA_SO_SNDBUF")
        if req_sndbuf is not None:
            new_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, req_sndbuf)
            if not self._sndbuf_logged:
                self._sndbuf_logged = True
                eff_sndbuf = new_sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
                if eff_sndbuf < req_sndbuf:
                    logger.warning(
                        "[tpu-delta-numa] requested SO_SNDBUF=%d clamped to effective=%d "
                        "(disables TCP autotuning; unset TPU_DELTA_SO_SNDBUF or raise net.core.wmem_max)",
                        req_sndbuf,
                        eff_sndbuf,
                    )
                else:
                    logger.info(
                        "[tpu-delta-numa] requested SO_SNDBUF=%d effective=%d (kernel doubles & caps at 2*wmem_max)",
                        req_sndbuf,
                        eff_sndbuf,
                    )
        new_sock.settimeout(self.timeout_s)
        with self._conns_lock:
            existing = self._conns.get(data_addr)
            if existing is not None:
                stale = new_sock
                sock = existing
            else:
                self._conns[data_addr] = new_sock
                stale = None
                sock = new_sock
        if stale is not None:
            try:
                stale.close()
            except OSError:
                logger.debug("Failed to close delta socket", exc_info=True)
        return sock

    def _collect_encode_jobs(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
    ) -> tuple[
        dict[
            _EncodeKey,
            tuple[
                str, str, list[int], torch.Tensor, tuple[int, int, int] | None, tuple[int, int, int] | None
            ],
        ],
        dict[_EncodeKey, tuple[str, list[int]]],
        dict[_EncodeKey, list[str]],
    ]:
        _validate_endpoint_modes(self._expert_layout, all_endpoints)
        world_size = self.world_size
        encode_jobs: dict[
            _EncodeKey,
            tuple[
                str, str, list[int], torch.Tensor, tuple[int, int, int] | None, tuple[int, int, int] | None
            ],
        ] = {}
        meta_by_key: dict[_EncodeKey, tuple[str, list[int]]] = {}
        routes_by_key: dict[_EncodeKey, list[str]] = defaultdict(list)
        seen: set[str] = set()
        for name, local_tensor, block in local_weights:
            if name in seen:
                raise ValueError(f"duplicate weight name {name!r}")
            seen.add(name)
            if local_tensor.device.type not in ("cpu", "meta"):
                raise ValueError(f"expected host tensor or meta placeholder for {name!r}")
            if block is not None and not (
                0 <= block.dim < local_tensor.ndim and 0 <= block.index < block.count
            ):
                raise ValueError(f"invalid shard block for {name!r}: {block!r}")
            gshape = _full_shape(local_tensor, block)
            dtype_name = str(local_tensor.dtype).removeprefix("torch.")
            placement = self._expert_placements.get(name)
            if placement is not None:
                if not _is_grouped_expert(name, gshape) or len(placement.order) != gshape[0]:
                    raise ValueError(f"Invalid expert placement for {name}")
                routes = () if local_tensor.is_meta else placement.routes(block, all_endpoints)
            else:
                routes = _route_shard(
                    name=name,
                    local_tensor=local_tensor,
                    block=block,
                    global_shape=gshape,
                    rank=rank,
                    endpoints=all_endpoints,
                    world_size=world_size,
                )
            for addr, src_slice, dst_slice in routes:
                key = (name, src_slice, dst_slice)
                routes_by_key[key].append(addr)
                if key not in encode_jobs:
                    encode_jobs[key] = (name, dtype_name, gshape, local_tensor, src_slice, dst_slice)
                    meta_by_key[key] = (dtype_name, gshape)
        return encode_jobs, meta_by_key, routes_by_key

    def _encode_and_send_no_gloo(
        self,
        local_weights: list[_LocalWeight],
        *,
        rank: int,
        all_endpoints: Sequence[dict[str, Any]],
        all_addrs: Sequence[str],
        is_full: bool,
        stream_bytes: bytes,
        base_version: int,
        target_version: int,
        relay_hops: int = 0,
        cancel_event: threading.Event | None = None,
        addr_to_group: dict[str, int] | None = None,
        prof_out: dict[str, float] | None = None,
    ) -> tuple[dict[_SliceKey, np.ndarray], int, int, int]:
        """Stream shards over TCP as bounded-in-flight encode jobs finish (zero-copy FULL_RAW)."""
        t_col0 = time.perf_counter() if prof_out is not None else 0.0
        encode_jobs, meta_by_key, routes_by_key = self._collect_encode_jobs(
            local_weights, rank=rank, all_endpoints=all_endpoints
        )
        if prof_out is not None:
            prof_out["collect_s"] += time.perf_counter() - t_col0
            prof_out["max_routes_per_key"] = float(max((len(v) for v in routes_by_key.values()), default=0))
        new_snapshots: dict[_SliceKey, np.ndarray] = {}
        sent_counts = {addr: 0 for addr in all_addrs}
        egress = dict.fromkeys(sent_counts, 0) if prof_out is not None else None
        raw_bytes = 0
        wire_bytes = 0
        dirty_shards = 0
        hops_prefix = RELAY_HOPS_STRUCT.pack(relay_hops) if relay_hops > 0 else b""
        shard_msg_type = MSG_RELAY_SHARD if relay_hops > 0 else MSG_SHARD
        done_msg_type = MSG_RELAY_DONE if relay_hops > 0 else MSG_SYNC_DONE
        skip_unchanged_copy = _env_flag("TPU_DELTA_SKIP_UNCHANGED_COPY")
        fused_encode = _env_flag_default("TPU_DELTA_FUSED_ENCODE", True)
        use_crc32c = has_crc32c() and all(
            "crc32c" in ep.get("checksum_algos", ("adler32",)) for ep in all_endpoints
        )
        # Only allow in-place snapshot update when a single encode job reads each (name, src_slice).
        slice_refcounts: dict[_SliceKey, int] = defaultdict(int)
        for _jname, _jdtype, _jgshape, _jtensor, jsrc, _jdst in encode_jobs.values():
            slice_refcounts[(_jname, jsrc)] += 1
        sender_threads = _env_nonneg_int("TPU_DELTA_SENDER_THREADS")
        hoist_hdr = _env_flag("TPU_DELTA_HOIST_HDR") or sender_threads > 0
        use_prof = prof_out is not None

        unique_addrs = sorted(set(all_addrs))
        n_sender_workers = (
            min(sender_threads, len(unique_addrs)) if (sender_threads > 0 and unique_addrs) else 0
        )
        addr_worker: dict[str, int] = {}
        sender_queues: list[queue.Queue[Any]] = []
        sender_pool: list[threading.Thread] = []
        sender_abort = threading.Event()
        sender_error_lock = threading.Lock()
        sender_error: list[BaseException | None] = [None]
        sender_stats: list[list[float]] = []

        def _set_sender_error(exc: BaseException) -> None:
            with sender_error_lock:
                if sender_error[0] is None:
                    sender_error[0] = exc
            sender_abort.set()

        def _check_sender_abort() -> None:
            if cancel_event is not None and cancel_event.is_set():
                return
            with sender_error_lock:
                err = sender_error[0]
            if err is not None:
                raise err

        def _enqueue_sender(wid: int, item: Any) -> bool:
            q = sender_queues[wid]
            while True:
                _check_sender_abort()
                if cancel_event is not None and cancel_event.is_set():
                    return False
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue

        def _start_sender_workers() -> None:
            # Round-robin each distinct data_addr (socket) across all sender threads so a single
            # engine group never pins all of its rank sockets to one writer thread, while still
            # guaranteeing strict single-thread ownership per TCP socket.
            for idx, addr in enumerate(unique_addrs):
                addr_worker[addr] = idx % n_sender_workers
            qcap = max(16, _DEFAULT_INFLIGHT)
            for wid in range(n_sender_workers):
                q: queue.Queue[Any] = queue.Queue(maxsize=qcap)
                stats = [0.0, 0.0, 0.0]  # [send_call_s, done_send_s, n_write_calls]
                sender_queues.append(q)
                sender_stats.append(stats)

                def _sender_loop(my_q: queue.Queue[Any] = q, my_stats: list[float] = stats) -> None:
                    try:
                        if self._numa_cfg is not None:
                            _apply_numa_to_thread(self._numa_cfg, False)
                        while True:
                            if sender_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
                                return
                            try:
                                item = my_q.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            if item is None:
                                return
                            kind, addr, head, payload_view, body = item
                            sock = self._get_conn(addr)
                            t_w0 = time.perf_counter() if use_prof else 0.0
                            write_frame_prepacked(sock, head, payload_view, body)
                            if use_prof:
                                dt = time.perf_counter() - t_w0
                                if kind == "shard":
                                    my_stats[0] += dt
                                else:
                                    my_stats[1] += dt
                                my_stats[2] += 1.0
                    except BaseException as exc:  # noqa: BLE001
                        _set_sender_error(exc)

                th = threading.Thread(target=_sender_loop, name=f"tpu-delta-send-{wid}", daemon=True)
                th.start()
                sender_pool.append(th)

        def _stop_sender_workers(*, drain: bool) -> None:
            if not sender_pool:
                return
            if not drain:
                sender_abort.set()
            else:
                for wid in range(len(sender_queues)):
                    if not _enqueue_sender(wid, None):
                        sender_abort.set()
                        break
            for th in sender_pool:
                th.join()
            sender_pool.clear()
            if prof_out is not None and sender_stats:
                prof_out["send_call_s"] += max(s[0] for s in sender_stats)
                prof_out["done_send_s"] += max(s[1] for s in sender_stats)
                prof_out["n_write_calls"] += sum(s[2] for s in sender_stats)

        jobs_iter = iter(encode_jobs.items())
        pending: dict[Any, _EncodeKey] = {}
        numa_cfg = self._numa_cfg
        pool = (
            ThreadPoolExecutor(
                max_workers=_DEFAULT_ENC_WORKERS,
                initializer=_apply_numa_to_thread,
                initargs=(numa_cfg, True),
            )
            if numa_cfg is not None
            else ThreadPoolExecutor(max_workers=_DEFAULT_ENC_WORKERS)
        )
        try:
            if n_sender_workers > 0:
                _start_sender_workers()

            def _fill() -> None:
                while len(pending) < _DEFAULT_INFLIGHT:
                    try:
                        key, (name, dtype_name, gshape, local_tensor, src_slice, dst_slice) = next(jobs_iter)
                    except StopIteration:
                        return
                    fut = pool.submit(
                        _encode_one_task,
                        name=name,
                        dtype_name=dtype_name,
                        global_shape=gshape,
                        local_tensor=local_tensor,
                        src_slice=src_slice,
                        dst_slice=dst_slice,
                        old_u8=self.snapshots.get((name, src_slice)),
                        is_full=is_full,
                        skip_unchanged_copy=skip_unchanged_copy,
                        fused_encode=fused_encode and slice_refcounts[(name, src_slice)] == 1,
                        use_crc32c=use_crc32c,
                        prof=use_prof,
                    )
                    pending[fut] = key

            _fill()
            while pending:
                _check_sender_abort()
                if cancel_event is not None and cancel_event.is_set():
                    _stop_sender_workers(drain=False)
                    pool.shutdown(wait=True, cancel_futures=True)
                    return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                t_ew0 = time.perf_counter() if use_prof else 0.0
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                if prof_out is not None:
                    prof_out["enc_wait_s"] += time.perf_counter() - t_ew0
                for fut in done:
                    key = pending.pop(fut)
                    prev_key, new_u8, encoding, body, checksum, nbytes, enc_prof = fut.result()
                    if prof_out is not None and enc_prof is not None:
                        sl_s, co_s, de_s, zc_s, su_s, ad_s, enc_kind = enc_prof
                        prof_out["slice_copy_s"] += sl_s
                        prof_out["codec_s"] += co_s
                        prof_out["diff_emit_s"] += de_s
                        prof_out["zstd_comp_s"] += zc_s
                        prof_out["snap_upd_s"] += su_s
                        prof_out["adler_s"] += ad_s
                        if enc_kind == "unchanged":
                            prof_out["n_unchanged"] += 1.0
                        elif enc_kind == "full_raw":
                            prof_out["n_full_raw"] += 1.0
                        else:
                            prof_out["n_delta"] += 1.0
                    if prev_key not in new_snapshots:
                        new_snapshots[prev_key] = new_u8
                        raw_bytes += nbytes
                    if encoding == ENCODING_UNCHANGED:
                        continue
                    name, _src_slice, dst_slice = key
                    dtype_name, gshape = meta_by_key[key]
                    meta = {
                        "name": name,
                        "dtype": dtype_name,
                        "global_shape": gshape,
                        "slice": list(dst_slice) if dst_slice is not None else None,
                        "encoding": encoding,
                        ("crc32c" if use_crc32c else "adler32"): checksum,
                    }
                    shard_body: bytes | memoryview = memoryview(new_u8) if body is None else body
                    body_len = shard_body.nbytes if isinstance(shard_body, memoryview) else len(shard_body)
                    t_h0 = time.perf_counter() if use_prof else 0.0
                    shard_header = encode_shard_header(meta, prefix=hops_prefix)
                    if hoist_hdr:
                        head, payload_view = pack_frame_prefix(
                            msg_type=shard_msg_type,
                            stream_id_bytes=stream_bytes,
                            base_version=base_version,
                            target_version=target_version,
                            payload=shard_header,
                            body_len=body_len,
                        )
                    else:
                        head, payload_view = b"", None
                    if prof_out is not None:
                        prof_out["hdr_s"] += time.perf_counter() - t_h0
                    dirty_shards += 1
                    wire_bytes += len(shard_header) + body_len
                    for addr in routes_by_key[key]:
                        if n_sender_workers > 0:
                            if not _enqueue_sender(
                                addr_worker[addr],
                                ("shard", addr, head, payload_view, shard_body),
                            ):
                                _stop_sender_workers(drain=False)
                                pool.shutdown(wait=True, cancel_futures=True)
                                return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                        else:
                            sock = self._get_conn(addr)
                            t_w0 = time.perf_counter() if use_prof else 0.0
                            if hoist_hdr:
                                write_frame_prepacked(sock, head, payload_view, shard_body)
                            else:
                                write_frame(
                                    sock,
                                    msg_type=shard_msg_type,
                                    stream_id_bytes=stream_bytes,
                                    base_version=base_version,
                                    target_version=target_version,
                                    payload=shard_header,
                                    body=shard_body,
                                )
                            if prof_out is not None:
                                prof_out["send_call_s"] += time.perf_counter() - t_w0
                                prof_out["n_write_calls"] += 1.0
                        sent_counts[addr] += 1
                        if egress is not None:
                            egress[addr] += len(shard_header) + body_len
                    del shard_header, shard_body
                _fill()

            for addr, count in sent_counts.items():
                done_payload = SYNC_DONE_STRUCT.pack(rank, count)
                done_bytes = hops_prefix + done_payload if hops_prefix else done_payload
                if n_sender_workers > 0:
                    head, payload_view = pack_frame_prefix(
                        msg_type=done_msg_type,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=done_bytes,
                        body_len=0,
                    )
                    if not _enqueue_sender(
                        addr_worker[addr],
                        ("done", addr, head, payload_view, b""),
                    ):
                        _stop_sender_workers(drain=False)
                        pool.shutdown(wait=True, cancel_futures=True)
                        return new_snapshots, raw_bytes, wire_bytes, dirty_shards
                else:
                    t_d0 = time.perf_counter() if use_prof else 0.0
                    write_frame(
                        self._get_conn(addr),
                        msg_type=done_msg_type,
                        stream_id_bytes=stream_bytes,
                        base_version=base_version,
                        target_version=target_version,
                        payload=done_bytes,
                    )
                    if prof_out is not None:
                        prof_out["done_send_s"] += time.perf_counter() - t_d0
                        prof_out["n_write_calls"] += 1.0
            if n_sender_workers > 0:
                _stop_sender_workers(drain=True)
                _check_sender_abort()
            t_pj0 = time.perf_counter() if use_prof else 0.0
            pool.shutdown(wait=True)
            if prof_out is not None:
                prof_out["pool_join_s"] += time.perf_counter() - t_pj0
                # Count only successful trainer shard payloads, excluding framing, DONE and relay traffic.
                assert egress is not None
                self.egress_bytes_by_addr = egress
                prof_out["egress_bytes"] = sum(egress.values())
        except BaseException:
            _stop_sender_workers(drain=False)
            pool.shutdown(wait=True, cancel_futures=True)
            self._close_conns()
            raise
        return new_snapshots, raw_bytes, wire_bytes, dirty_shards
