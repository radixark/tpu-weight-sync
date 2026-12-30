# SPDX-License-Identifier: Apache-2.0
"""Lossless BF16-to-BF16 gap-byteplane + zstd wire codec (TBD1 v1).

Legacy socket and array API for the Miles and SGLang adapters.
  - Fixed frame header (little-endian): magic(4s) msg_type(u8) stream_id(16s)
    base_version(u32) target_version(u32) payload_len(u64).
  - MSG_SHARD payload: meta_len(u32) + UTF-8 JSON meta + raw body bytes.
  - MSG_SYNC_DONE payload: sender_rank(u32) + shard_count(u32).
  - MSG_RELAY_SHARD payload: hops_left(u16) + MSG_SHARD payload (full syncs only).
  - MSG_RELAY_DONE payload: hops_left(u16) + MSG_SYNC_DONE payload (full syncs only).
  - GAP_BP_ZSTD1 body: zstd(<IB(count, gap_bytes) + LE gap byte planes + <u2 new values).
    Carries new BF16 bit patterns (not XOR), so shard applies are idempotent and
    receivers never need a separate XOR reference snapshot.

Performance notes:
  - Optional runtime-compiled C helper (gcc -O3 -march=native) accelerates single-pass
    gap packing and scatter apply with byte-identical wire output and pure-NumPy fallback.
  - Default zstd level is -5 (TPU_DELTA_ZSTD_LEVEL overrides, e.g. 1 for tighter WAN/DCN wire).
  - POSIX sendmsg() coalesces the tiny frame header+metadata and gathers body zero-copy.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import threading
import uuid
import zlib
from typing import Any

import numpy as np

from . import _frames, _gap
from ._native import _get_c_lib

MAGIC = b"TBD1"
MSG_SHARD = 1
MSG_SYNC_DONE = 2
MSG_RELAY_SHARD = 3
MSG_RELAY_DONE = 4
FULL_BASE_VERSION = _frames.FULL_BASE

ENCODING_UNCHANGED = 0
ENCODING_FULL_RAW = 1
ENCODING_GAP_BP_ZSTD1 = 2

HEADER_STRUCT = _frames._HEADER
META_LEN_STRUCT = _frames._LENGTH
SYNC_DONE_STRUCT = _frames._DONE
RELAY_HOPS_STRUCT = _frames._HOPS
GAP_HEADER_STRUCT = _gap._GAP
_MAX_U32 = _gap.U32_MAX
_MAX_META_BYTES = _frames._MAX_META
DEFAULT_MAX_PAYLOAD_BYTES = 4 << 30
DEFAULT_ZSTD_LEVEL = int(os.environ.get("TPU_DELTA_ZSTD_LEVEL") or "-5")
_CACHE_MAX_ELEMS = 16 * 1024 * 1024  # Cap thread-local scratch cache (~192 MiB/thread).


def prewarm_c_codec() -> bool:
    """Compile/load the optional C gap helper ahead of the first delta step."""
    return _get_c_lib() is not None


def stream_id_to_bytes(stream_id: str) -> bytes:
    return uuid.UUID(hex=stream_id).bytes


def stream_id_from_bytes(raw: bytes) -> str:
    return uuid.UUID(bytes=raw).hex


def adler32_u32(data: Any) -> int:
    return zlib.adler32(data) & _MAX_U32


def has_crc32c() -> bool:
    """Return True when the native CRC32C checksum helper is available."""
    lib = _get_c_lib()
    return lib is not None and hasattr(lib, "crc32c_u32")


def crc32c_u32(data: Any) -> int:
    """Compute hardware-accelerated CRC32C (Castagnoli) without copying contiguous buffers."""
    lib = _get_c_lib()
    if lib is None or not hasattr(lib, "crc32c_u32"):
        raise RuntimeError("Native crc32c_u32 is unavailable; negotiate adler32 instead")
    if isinstance(data, np.ndarray) and data.dtype == np.uint8 and data.ndim == 1 and data.flags.c_contiguous:
        arr = data
    else:
        arr = np.frombuffer(data, dtype=np.uint8)
    nbytes = int(arr.size)
    if nbytes == 0:
        return 0
    return int(lib.crc32c_u32(0, ctypes.c_void_p(arr.ctypes.data), nbytes)) & _MAX_U32


class _FusedScratchHandle:
    __slots__ = ("_free", "ptr")

    def __init__(self, lib: Any) -> None:
        self._free = lib.fused_scratch_free
        self.ptr = None
        ptr = lib.fused_scratch_new()
        if not ptr:
            raise MemoryError("Failed to allocate FusedScratch")
        self.ptr = ptr

    def __del__(self) -> None:
        ptr = self.ptr
        if ptr:
            self.ptr = None
            self._free(ptr)


class _ZstdContextCache(threading.local):
    def __init__(self) -> None:
        self.compressors: dict[int, Any] = {}
        self.decompressor: Any = None
        self.gaps: np.ndarray | None = None
        self.vals: np.ndarray | None = None
        self.raw: np.ndarray | None = None
        self.fused_scratch: _FusedScratchHandle | None = None


def _get_fused_scratch(lib: Any) -> _FusedScratchHandle:
    handle = _TLS.fused_scratch
    if handle is None:
        handle = _FusedScratchHandle(lib)
        _TLS.fused_scratch = handle
    return handle


# Reuse zstd C contexts and bounded scratch buffers per thread.
_TLS = _ZstdContextCache()


def _require_zstandard():
    import zstandard

    return zstandard


def _get_compressor(level: int):
    cctx = _TLS.compressors.get(level)
    if cctx is None:
        cctx = _require_zstandard().ZstdCompressor(level=level)
        _TLS.compressors[level] = cctx
    return cctx


def _get_decompressor():
    if _TLS.decompressor is None:
        _TLS.decompressor = _require_zstandard().ZstdDecompressor()
    return _TLS.decompressor


def _get_gap_scratch(nelems: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if nelems <= _CACHE_MAX_ELEMS:
        if _TLS.gaps is None or _TLS.gaps.size < nelems:
            cap = min(max(nelems, 1 << 20), _CACHE_MAX_ELEMS)
            _TLS.gaps = np.empty(cap, dtype=np.uint32)
            _TLS.vals = np.empty(cap, dtype=np.uint16)
            _TLS.raw = np.empty(5 + cap * 6, dtype=np.uint8)
        return _TLS.gaps, _TLS.vals, _TLS.raw
    return (
        np.empty(nelems, dtype=np.uint32),
        np.empty(nelems, dtype=np.uint16),
        np.empty(5 + nelems * 6, dtype=np.uint8),
    )


def _check_u8_1d_contiguous(arr: np.ndarray, label: str) -> None:
    if (
        not isinstance(arr, np.ndarray)
        or arr.dtype != np.uint8
        or arr.ndim != 1
        or not arr.flags.c_contiguous
    ):
        raise ValueError(f"{label} must be a 1D C-contiguous uint8 numpy array")


def is_equal_u8(old_u8: np.ndarray, new_u8: np.ndarray) -> bool:
    """Fast byte-equality check for two 1D C-contiguous uint8 arrays (C ``memcmp`` with NumPy fallback)."""
    _check_u8_1d_contiguous(old_u8, "old_u8")
    _check_u8_1d_contiguous(new_u8, "new_u8")
    if old_u8.size != new_u8.size:
        return False
    if old_u8.size == 0:
        return True
    lib = _get_c_lib()
    if lib is not None:
        return bool(lib.is_equal_bytes(old_u8.ctypes.data, new_u8.ctypes.data, old_u8.size))
    return bool(np.array_equal(old_u8, new_u8))


def encode_gap_byteplane_zstd(
    old_u8: np.ndarray,
    new_u8: np.ndarray,
    *,
    dtype_name: str,
    zstd_level: int | None = None,
    allow_empty_raw: bool = False,
) -> tuple[int, bytes]:
    """Encode the diff from ``old_u8`` to ``new_u8``; returns ``(encoding, body)``.

    Falls back to ``ENCODING_FULL_RAW`` for non-BF16 tensors or when compressed delta
    is not smaller than the raw bytes.
    """
    _check_u8_1d_contiguous(old_u8, "old_u8")
    _check_u8_1d_contiguous(new_u8, "new_u8")
    if old_u8.size != new_u8.size:
        raise ValueError(f"Mismatched shard byte sizes: old={old_u8.size} new={new_u8.size}")
    nbytes = new_u8.size
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or nbytes % 2 != 0:
        if np.array_equal(old_u8, new_u8):
            return ENCODING_UNCHANGED, b""
        return ENCODING_FULL_RAW, (b"" if allow_empty_raw else new_u8.tobytes())

    nelems = nbytes // 2
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")

    level = DEFAULT_ZSTD_LEVEL if zstd_level is None else zstd_level
    lib = _get_c_lib()
    if lib is not None:
        gaps, vals, raw = _get_gap_scratch(nelems)
        cnt_c = ctypes.c_uint32()
        gb_c = ctypes.c_uint8()
        sz = lib.pack_gap_bp_1pass(
            old_u8.ctypes.data,
            new_u8.ctypes.data,
            nelems,
            gaps.ctypes.data,
            vals.ctypes.data,
            raw.ctypes.data,
            ctypes.byref(cnt_c),
            ctypes.byref(gb_c),
        )
        if cnt_c.value == 0:
            return ENCODING_UNCHANGED, b""
        compressed = _get_compressor(level).compress(memoryview(raw)[:sz])
        if len(compressed) >= nbytes:
            return ENCODING_FULL_RAW, (b"" if allow_empty_raw else new_u8.tobytes())
        return ENCODING_GAP_BP_ZSTD1, compressed

    change = _gap.encode_change(old_u8, new_u8, dtype=dtype_name, level=level)
    if isinstance(change, _gap.Unchanged):
        return ENCODING_UNCHANGED, b""
    if isinstance(change, _gap.Raw):
        return ENCODING_FULL_RAW, (b"" if allow_empty_raw else change.body.tobytes())
    return ENCODING_GAP_BP_ZSTD1, change.body


def encode_gap_byteplane_zstd_fused_ptr(
    old_u8: np.ndarray,
    new_base_ptr: int,
    *,
    n_rows: int,
    row_elems: int,
    new_row_stride_bytes: int,
    dtype_name: str,
    update_old: bool = False,
    zstd_level: int | None = None,
    allow_empty_raw: bool = False,
    prof_times: list[float] | None = None,
) -> tuple[int, bytes]:
    """Single-pass zero-copy fused diff+emit+optional in-place snapshot update (TBD1 v1).

    Caller must keep the memory backing ``new_base_ptr`` alive for the duration of this call.
    If ``prof_times`` is provided (3-element list), accumulates ``[diff_emit_s, zstd_comp_s, snap_upd_s]``.
    """
    import time

    _check_u8_1d_contiguous(old_u8, "old_u8")
    if update_old and not old_u8.flags.writeable:
        raise ValueError("old_u8 must be writeable when update_old=True")
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16":
        raise ValueError(f"Fused BF16 encoder requires bfloat16 dtype, got {dtype_name!r}")
    if n_rows < 0 or row_elems < 0:
        raise ValueError(f"Invalid shape parameters: n_rows={n_rows}, row_elems={row_elems}")
    total_elems = n_rows * row_elems
    if total_elems > _MAX_U32:
        raise ValueError(f"Shard element count {total_elems} exceeds uint32 gap limit {_MAX_U32}")
    nbytes = total_elems * 2
    if old_u8.size != nbytes:
        raise ValueError(f"Mismatched shard byte sizes: old={old_u8.size} new={nbytes}")
    if total_elems == 0:
        return ENCODING_UNCHANGED, b""
    if new_row_stride_bytes < row_elems * 2:
        raise ValueError(f"Invalid row stride {new_row_stride_bytes} for row_elems={row_elems}")

    lib = _get_c_lib()
    if lib is None:
        raise RuntimeError("Fused C gap codec is unavailable")

    scratch = _get_fused_scratch(lib)
    out_raw_ptr = ctypes.c_void_p()
    out_raw_len = ctypes.c_size_t()
    out_count = ctypes.c_uint32()
    out_gb = ctypes.c_uint8()

    t0 = time.perf_counter() if prof_times is not None else 0.0
    rc = int(
        lib.pack_gap_bp_fused(
            scratch.ptr,
            old_u8.ctypes.data,
            ctypes.c_void_p(new_base_ptr),
            n_rows,
            row_elems,
            new_row_stride_bytes,
            1 if update_old else 0,
            ctypes.byref(out_raw_ptr),
            ctypes.byref(out_raw_len),
            ctypes.byref(out_count),
            ctypes.byref(out_gb),
        )
    )
    t1 = time.perf_counter() if prof_times is not None else 0.0
    if prof_times is not None:
        prof_times[0] += t1 - t0
    if rc == -1:
        raise MemoryError("pack_gap_bp_fused failed to allocate scratch memory")
    if rc != 0:
        raise ValueError(f"pack_gap_bp_fused failed with rc={rc}")
    if out_count.value == 0:
        return ENCODING_UNCHANGED, b""

    raw_len = int(out_raw_len.value)
    raw_buf = (ctypes.c_char * raw_len).from_address(int(out_raw_ptr.value))
    level = DEFAULT_ZSTD_LEVEL if zstd_level is None else zstd_level
    compressed = _get_compressor(level).compress(memoryview(raw_buf))
    if prof_times is not None:
        prof_times[1] += time.perf_counter() - t1
    if len(compressed) >= nbytes:
        if allow_empty_raw:
            return ENCODING_FULL_RAW, b""
        if update_old:
            return ENCODING_FULL_RAW, old_u8.tobytes()
        if n_rows == 1:
            return ENCODING_FULL_RAW, ctypes.string_at(new_base_ptr, nbytes)
        out = bytearray(nbytes)
        row_b = row_elems * 2
        for r in range(n_rows):
            out[r * row_b : (r + 1) * row_b] = ctypes.string_at(
                new_base_ptr + r * new_row_stride_bytes, row_b
            )
        return ENCODING_FULL_RAW, bytes(out)
    return ENCODING_GAP_BP_ZSTD1, compressed


def decompress_gap_byteplane_zstd(
    body: bytes | memoryview,
    expected_nbytes: int,
    dtype_name: str,
) -> tuple[bytes, int, int, int]:
    """Decompress and header-validate a ``GAP_BP_ZSTD1`` body without touching the destination tensor.

    Returns ``(raw, nelems, count, gap_bytes)`` so callers can run zstd decompression outside per-tensor locks.
    """
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or expected_nbytes % 2 != 0:
        raise ValueError(
            f"GAP_BP_ZSTD1 requires bfloat16 even-byte shard, got dtype={dtype_name!r} bytes={expected_nbytes}"
        )
    nelems = expected_nbytes // 2
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")

    max_output_size = GAP_HEADER_STRUCT.size + nelems * 6
    zstd = _require_zstandard()
    params = zstd.get_frame_parameters(body)
    # Require embedded content size so python-zstandard validates exact size, truncation, and trailing bytes.
    if params.content_size == zstd.CONTENTSIZE_UNKNOWN:
        raise ValueError("GAP_BP_ZSTD1 frame must embed content size")
    if params.content_size > max_output_size:
        raise ValueError(
            f"GAP_BP_ZSTD1 decompressed size {params.content_size} exceeds limit {max_output_size}"
        )
    raw = _get_decompressor().decompress(body, allow_extra_data=False)

    if len(raw) < GAP_HEADER_STRUCT.size:
        raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw)} bytes")
    count, gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw, 0)
    if count == 0 or not 1 <= gap_bytes <= 4:
        raise ValueError(f"Invalid GAP_BP_ZSTD1 header: count={count} gap_bytes={gap_bytes}")
    expected_len = GAP_HEADER_STRUCT.size + count * (gap_bytes + 2)
    if len(raw) != expected_len:
        raise ValueError(f"GAP_BP_ZSTD1 length mismatch: got {len(raw)}, expected {expected_len}")
    return raw, nelems, count, gap_bytes


def _raise_gap_apply_error(rc: int, raw_bytes: bytes, nelems: int) -> None:
    if rc == -1:
        raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw_bytes)} bytes")
    if rc == -2:
        hdr_count, hdr_gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        raise ValueError(f"Invalid GAP_BP_ZSTD1 header: count={hdr_count} gap_bytes={hdr_gap_bytes}")
    if rc == -3:
        hdr_count, hdr_gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        expected_len = GAP_HEADER_STRUCT.size + hdr_count * (hdr_gap_bytes + 2)
        raise ValueError(f"GAP_BP_ZSTD1 length mismatch: got {len(raw_bytes)}, expected {expected_len}")
    if rc == -4:
        raise ValueError(f"GAP_BP_ZSTD1 index out of bounds for {nelems} elements")
    if rc == -5:
        raise ValueError("GAP_BP_ZSTD1 contains non-monotonic zero gap")
    raise ValueError(
        f"GAP_BP_ZSTD1 C apply failed with code {rc} (raw_len={len(raw_bytes)}, nelems={nelems})"
    )


def apply_gap_bp_raw_strided(
    base_ptr: int,
    n_rows: int,
    row_elems: int,
    row_stride_bytes: int,
    raw: bytes | bytearray | memoryview,
) -> int | None:
    """Apply an already-decompressed ``GAP_BP_ZSTD1`` buffer in-place into a row-strided BF16 buffer.

    Returns applied element count, or ``None`` if the C helper is unavailable.
    """
    nelems = n_rows * row_elems
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")
    if n_rows > 1 and row_stride_bytes < row_elems * 2:
        raise ValueError(
            f"Strided row_stride_bytes={row_stride_bytes} smaller than row bytes {row_elems * 2}"
        )
    lib = _get_c_lib()
    if lib is None:
        return None
    raw_bytes = raw if isinstance(raw, bytes) else memoryview(raw).tobytes()
    rc = int(
        lib.apply_gap_bp_strided(base_ptr, n_rows, row_elems, row_stride_bytes, raw_bytes, len(raw_bytes))
    )
    if rc <= 0:
        _raise_gap_apply_error(rc, raw_bytes, nelems)
    return rc


def apply_gap_bp_raw(
    dst_u8: np.ndarray,
    raw: bytes | bytearray | memoryview,
    *,
    count: int | None = None,
    gap_bytes: int | None = None,
) -> int:
    """Apply an already-decompressed ``GAP_BP_ZSTD1`` buffer into ``dst_u8``."""
    _check_u8_1d_contiguous(dst_u8, "dst_u8")
    if dst_u8.size % 2 != 0:
        raise ValueError(f"GAP_BP_ZSTD1 requires even-byte shard, got bytes={dst_u8.size}")
    nelems = dst_u8.size // 2
    if nelems > _MAX_U32:
        raise ValueError(f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}")

    lib = _get_c_lib()
    if lib is not None:
        raw_bytes = raw if isinstance(raw, bytes) else memoryview(raw).tobytes()
        rc = int(lib.apply_gap_bp(dst_u8.ctypes.data, nelems, raw_bytes, len(raw_bytes)))
        if rc <= 0:
            _raise_gap_apply_error(rc, raw_bytes, nelems)
        return rc

    if count is None or gap_bytes is None:
        if len(raw) < GAP_HEADER_STRUCT.size:
            raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw)} bytes")
        count, gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw, 0)
        if count == 0 or not 1 <= gap_bytes <= 4:
            raise ValueError(f"Invalid GAP_BP_ZSTD1 header: count={count} gap_bytes={gap_bytes}")
        expected_len = GAP_HEADER_STRUCT.size + count * (gap_bytes + 2)
        if len(raw) != expected_len:
            raise ValueError(f"GAP_BP_ZSTD1 length mismatch: got {len(raw)}, expected {expected_len}")

    dst_u16 = dst_u8.view("<u2")
    planes_end = GAP_HEADER_STRUCT.size + count * gap_bytes
    planes = np.frombuffer(
        raw, dtype=np.uint8, count=count * gap_bytes, offset=GAP_HEADER_STRUCT.size
    ).reshape(gap_bytes, count)
    raw_gap = np.zeros((count, 4), dtype=np.uint8)
    for b in range(gap_bytes):
        raw_gap[:, b] = planes[b]
    gaps = raw_gap.view("<u4").reshape(-1)
    if count > 1 and np.any(gaps[1:] == 0):
        raise ValueError("GAP_BP_ZSTD1 contains non-monotonic zero gap")

    # Accumulate in uint64 to reject wrap-around corruption before indexing.
    pos = np.cumsum(gaps, dtype=np.uint64)
    if int(pos[-1]) >= nelems:
        raise ValueError(f"GAP_BP_ZSTD1 index {int(pos[-1])} out of bounds for {nelems} elements")
    vals = np.frombuffer(raw, dtype="<u2", count=count, offset=planes_end)
    dst_u16[pos] = vals
    return count


def apply_gap_byteplane_zstd(
    dst_u8: np.ndarray,
    body: bytes | memoryview,
    *,
    dtype_name: str,
) -> int:
    """Decompress ``GAP_BP_ZSTD1`` body and overwrite changed BF16 elements in ``dst_u8``."""
    _check_u8_1d_contiguous(dst_u8, "dst_u8")
    raw, _nelems, count, gap_bytes = decompress_gap_byteplane_zstd(body, dst_u8.size, dtype_name)
    return apply_gap_bp_raw(dst_u8, raw, count=count, gap_bytes=gap_bytes)


def encode_shard_header(meta: dict[str, Any], *, prefix: bytes = b"") -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return prefix + META_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes


def encode_shard_payload(meta: dict[str, Any], body: bytes, *, prefix: bytes = b"") -> bytes:
    return encode_shard_header(meta, prefix=prefix) + body


def decode_shard_payload(payload: memoryview | bytes) -> tuple[dict[str, Any], memoryview]:
    view = memoryview(payload)
    if len(view) < META_LEN_STRUCT.size:
        raise ValueError(f"Truncated shard metadata length: {len(view)} bytes")
    (meta_len,) = META_LEN_STRUCT.unpack_from(view, 0)
    if meta_len > _MAX_META_BYTES or META_LEN_STRUCT.size + meta_len > len(view):
        raise ValueError(f"Invalid shard metadata length {meta_len} for payload of {len(view)} bytes")
    meta_end = META_LEN_STRUCT.size + meta_len
    meta = json.loads(view[META_LEN_STRUCT.size : meta_end].tobytes().decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Shard metadata must be a JSON object, got {type(meta).__name__}")  # noqa: TRY004
    return meta, view[meta_end:]


def _send_all_iov(sock: socket.socket, bufs: list[memoryview]) -> None:
    idx = 0
    while idx < len(bufs):
        n = sock.sendmsg(bufs[idx:])
        if n == 0:
            raise ConnectionError("socket connection broken during sendmsg")
        while idx < len(bufs) and n >= bufs[idx].nbytes:
            n -= bufs[idx].nbytes
            idx += 1
        if idx < len(bufs) and n > 0:
            bufs[idx] = bufs[idx][n:]


def pack_frame_prefix(
    *,
    msg_type: int,
    stream_id_bytes: bytes,
    base_version: int,
    target_version: int,
    payload: bytes | bytearray | memoryview,
    body_len: int = 0,
) -> tuple[bytes, memoryview | None]:
    """Prepack the TBD1 header (coalescing small payloads <= 4096 bytes) for multi-target fanout."""
    payload_len = payload.nbytes if isinstance(payload, memoryview) else len(payload)
    header = HEADER_STRUCT.pack(
        MAGIC, msg_type, stream_id_bytes, base_version, target_version, payload_len + body_len
    )
    if payload_len and payload_len <= 4096:
        head_meta = header + (payload.tobytes() if isinstance(payload, memoryview) else bytes(payload))
        return head_meta, None
    return header, (memoryview(payload) if payload_len else None)


def write_frame_prepacked(
    sock: socket.socket,
    head: bytes,
    payload_view: memoryview | None = None,
    body: bytes | bytearray | memoryview = b"",
) -> None:
    """Send a frame prepared by ``pack_frame_prefix`` without rebuilding header+meta per socket."""
    body_len = body.nbytes if isinstance(body, memoryview) else len(body)
    if hasattr(sock, "sendmsg"):
        bufs = [memoryview(head)]
        if payload_view is not None and payload_view.nbytes:
            bufs.append(payload_view)
        if body_len:
            bufs.append(memoryview(body))
        _send_all_iov(sock, bufs)
        return
    sock.sendall(head)
    if payload_view is not None and payload_view.nbytes:
        sock.sendall(payload_view)
    if body_len:
        sock.sendall(body)


def write_frame(
    sock: socket.socket,
    *,
    msg_type: int,
    stream_id_bytes: bytes,
    base_version: int,
    target_version: int,
    payload: bytes | bytearray | memoryview,
    body: bytes | bytearray | memoryview = b"",
) -> None:
    body_len = body.nbytes if isinstance(body, memoryview) else len(body)
    head, payload_view = pack_frame_prefix(
        msg_type=msg_type,
        stream_id_bytes=stream_id_bytes,
        base_version=base_version,
        target_version=target_version,
        payload=payload,
        body_len=body_len,
    )
    write_frame_prepacked(sock, head, payload_view, body)


def read_exact_into(sock: socket.socket, buf: bytearray) -> bool:
    """Read exactly ``len(buf)`` bytes into ``buf``. Returns False on clean EOF at offset 0."""
    view = memoryview(buf)
    offset = 0
    total = len(buf)
    while offset < total:
        n = sock.recv_into(view[offset:])
        if n == 0:
            if offset == 0:
                return False
            raise EOFError(f"Unexpected EOF after {offset}/{total} bytes")
        offset += n
    return True


def read_frame(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[int, str, int, int, bytearray] | None:
    header_buf = bytearray(HEADER_STRUCT.size)
    if not read_exact_into(sock, header_buf):
        return None
    magic, msg_type, stream_raw, base_version, target_version, payload_len = HEADER_STRUCT.unpack(header_buf)
    if magic != MAGIC:
        raise ValueError(f"Bad frame magic {magic!r}, expected {MAGIC!r}")
    if payload_len > max_payload_bytes:
        raise ValueError(
            f"TBD1 frame payload_len {payload_len} exceeds max_payload_bytes {max_payload_bytes}"
        )
    payload = bytearray(payload_len)
    if payload_len and not read_exact_into(sock, payload):
        raise EOFError(f"Unexpected EOF reading payload of {payload_len} bytes")
    return msg_type, stream_id_from_bytes(stream_raw), base_version, target_version, payload
