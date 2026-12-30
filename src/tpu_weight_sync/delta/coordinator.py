# SPDX-License-Identifier: Apache-2.0
"""TBD1 registration and receive/install scheduling for the trainer leader."""

from __future__ import annotations

import hmac
import json
import logging
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tpu_weight_sync.delta._compat import FULL_BASE_VERSION

logger = logging.getLogger(__name__)

_MAX_REG_BODY_BYTES = 1 << 20
_EXPERT_LAYOUT_ROW_MAJOR = "row_major"
_EXPERT_LAYOUT_TILED = "tiled_8x128_2x1"
_VALID_EXPERT_LAYOUTS = (_EXPERT_LAYOUT_ROW_MAJOR, _EXPERT_LAYOUT_TILED)


def _env_opt_positive_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError(f"[tpu-delta] {name} must be a positive integer, got {raw!r}")
    return value


def _install_payload(stream_id: str, target_version: int, timeout_s: float) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "stream_id": stream_id,
        "target_version": target_version,
        "timeout_s": timeout_s,
    }
    h2d_chunk_bytes = _env_opt_positive_int("TPU_DELTA_H2D_CHUNK_BYTES")
    if h2d_chunk_bytes is not None:
        payload["h2d_chunk_bytes"] = h2d_chunk_bytes
    return payload


def _require_non_bool_int(body: dict[str, Any], field: str, *, min_value: int = 0) -> int:
    value = body.get(field)
    if type(value) is not int or value < min_value:
        raise ValueError(
            f"[tpu-delta] registration field {field!r} must be an int >= {min_value}, got {value!r}"
        )
    return value


class _RegistryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # Avoid Python <3.15's default listen backlog of 5 dropping /bg_done bursts at large trainer counts.
    request_queue_size = max(socket.SOMAXCONN, 1024)


def _parse_host_port(addr: str) -> tuple[str, int]:
    """Parse ``host:port`` or ``[ipv6]:port`` with strict decimal port bounds."""
    if not isinstance(addr, str) or ":" not in addr:
        raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
    if addr.startswith("["):
        end_bracket = addr.find("]:")
        if end_bracket < 0:
            raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
        host = addr[1:end_bracket]
        port_s = addr[end_bracket + 2 :]
    else:
        host, port_s = addr.rsplit(":", 1)
        if ":" in host:
            raise ValueError(f"[tpu-delta] invalid data_addr={addr!r}")
    if not host or host.strip() != host or any(ch.isspace() or ch in "[]" for ch in host):
        raise ValueError(f"[tpu-delta] invalid host in data_addr={addr!r}")
    if not port_s.isascii() or not port_s.isdigit():
        raise ValueError(f"[tpu-delta] invalid port in data_addr={addr!r}")
    port = int(port_s)
    if not 1 <= port <= 65535:
        raise ValueError(f"[tpu-delta] invalid port in data_addr={addr!r}")
    return host, port


def _format_host_port(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _post_bg_json(
    controller_address: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    max_attempts: int = 5,
) -> dict[str, Any]:
    url = f"http://{controller_address}{path}"
    data = json.dumps(payload).encode("utf-8")
    deadline = time.monotonic() + timeout_s
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"[tpu-delta] POST {url} returned HTTP {resp.status}")
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError:
            raise
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            last_exc = exc
            remaining = deadline - time.monotonic()
            if attempt + 1 >= max_attempts or remaining <= 0:
                break
            delay = min(2.0, 0.1 * (2**attempt)) + random.uniform(0.0, 0.1)
            time.sleep(min(delay, remaining))
    if last_exc is not None:
        raise last_exc
    raise TimeoutError(f"[tpu-delta] POST {url} timed out after {timeout_s}s")


class _RegistrationServer:
    """Rank-0 HTTP registry where rollout TP/EP ranks register and background senders report completion."""

    def __init__(self, bind_ip: str, *, stream_id: str) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stream_id = stream_id
        self._lock = threading.Lock()
        self._bg_cond = threading.Condition(self._lock)
        self._closing = False
        self._endpoints: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        self._errors: dict[str, ValueError] = {}
        self._bg_expected: tuple[int, int, frozenset[int]] | None = None
        self._bg_done: dict[int, tuple[bool, str | None]] = {}
        registry_ref = weakref.ref(self)

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.path not in ("/register", "/bg_done"):
                    self.send_response(404)
                    self.end_headers()
                    return
                registry = registry_ref()
                if registry is None:
                    self.send_response(503)
                    self.end_headers()
                    return
                authenticated = False
                job_key = "__unknown__"
                try:
                    raw_len = self.headers.get("Content-Length", "")
                    length = int(raw_len)
                    if not 0 <= length <= _MAX_REG_BODY_BYTES:
                        raise ValueError(f"[tpu-delta] invalid Content-Length={length}")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("[tpu-delta] registration body must be a JSON object")  # noqa: TRY004 - HTTP 400
                    registry._verify_stream_id(body)
                    authenticated = True
                    if self.path == "/register":
                        raw_job = body.get("job_name")
                        if isinstance(raw_job, str) and raw_job:
                            job_key = raw_job
                        registry.record(body)
                    elif self.path == "/bg_done":
                        registry.record_bg_done(body)
                except ValueError as exc:
                    # Only authenticated /register errors abort wait_for_engines(); stray POSTs return 400.
                    if authenticated and self.path == "/register":
                        registry._set_error(job_key, exc)
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(str(exc).encode("utf-8"))
                    return
                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        bind_host = bind_ip.strip("[]")
        server_cls = (
            type("_IPv6RegistryHTTPServer", (_RegistryHTTPServer,), {"address_family": socket.AF_INET6})
            if ":" in bind_host
            else _RegistryHTTPServer
        )
        self._server = server_cls((bind_host, 0), _Handler)
        host, port = self._server.server_address[:2]
        self.address = _format_host_port(host, port)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="tpu-delta-registry", daemon=True
        )
        self._thread.start()

    def _verify_stream_id(self, body: dict[str, Any]) -> None:
        raw_sid = body.get("stream_id")
        if not isinstance(raw_sid, str) or not hmac.compare_digest(
            raw_sid.encode("utf-8", "surrogatepass"),
            self._stream_id.encode("utf-8", "surrogatepass"),
        ):
            raise ValueError("[tpu-delta] registration stream_id mismatch")

    def _set_error(self, job_name: str, exc: ValueError) -> None:
        with self._lock:
            self._errors.setdefault(job_name, exc)

    def record(self, body: dict[str, Any]) -> None:
        self._verify_stream_id(body)
        job_name = body.get("job_name")
        data_addr = body.get("data_addr")
        if not isinstance(job_name, str) or not job_name:
            raise ValueError(f"[tpu-delta] invalid registration job_name={job_name!r}")
        _parse_host_port(data_addr)
        tp_size = _require_non_bool_int(body, "tp_size", min_value=1)
        tp_rank = _require_non_bool_int(body, "tp_rank", min_value=0)
        ep_size = _require_non_bool_int(body, "ep_size", min_value=1)
        ep_rank = _require_non_bool_int(body, "ep_rank", min_value=0)
        tp_shard_non_expert = body.get("tp_shard_non_expert", False)
        if not isinstance(tp_shard_non_expert, bool):
            raise ValueError(  # noqa: TRY004 - HTTP 400
                f"[tpu-delta] registration field 'tp_shard_non_expert' must be a bool, got {tp_shard_non_expert!r}"
            )
        supports_relay = body.get("supports_relay", False)
        if not isinstance(supports_relay, bool):
            raise ValueError(  # noqa: TRY004 - HTTP 400
                f"[tpu-delta] registration field 'supports_relay' must be a bool, got {supports_relay!r}"
            )
        expert_layout = body.get("expert_layout", _EXPERT_LAYOUT_ROW_MAJOR)
        if not isinstance(expert_layout, str) or expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(
                f"[tpu-delta] registration field 'expert_layout' must be one of {_VALID_EXPERT_LAYOUTS}, "
                f"got {expert_layout!r}"
            )
        if tp_rank >= tp_size:
            raise ValueError(f"[tpu-delta] invalid tp_rank={tp_rank} for tp_size={tp_size} in {job_name}")
        if ep_rank >= ep_size:
            raise ValueError(f"[tpu-delta] invalid ep_rank={ep_rank} for ep_size={ep_size} in {job_name}")
        checksum_algos = body.get("checksum_algos", ["adler32"])
        if (
            not isinstance(checksum_algos, list)
            or not checksum_algos
            or not all(isinstance(a, str) and a for a in checksum_algos)
            or "adler32" not in checksum_algos
        ):
            raise ValueError(
                f"[tpu-delta] registration field 'checksum_algos' must be a nonempty string list "
                f"containing 'adler32', got {checksum_algos!r}"
            )
        entry = {
            "data_addr": data_addr,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "ep_rank": ep_rank,
            "ep_size": ep_size,
            "tp_shard_non_expert": tp_shard_non_expert,
            "supports_relay": supports_relay,
            "stream_install": body.get("stream_install") is True,
            "expert_layout": expert_layout,
            "checksum_algos": checksum_algos,
        }
        with self._lock:
            existing = self._endpoints[job_name].get(tp_rank)
            if existing is not None and existing != entry:
                raise ValueError(
                    f"[tpu-delta] conflicting re-registration for {job_name} tp_rank={tp_rank}: "
                    f"existing={existing} new={entry}"
                )
            if ep_size > 1:
                for other_tp, other in self._endpoints[job_name].items():
                    if other_tp != tp_rank and other["ep_rank"] == ep_rank:
                        raise ValueError(
                            f"[tpu-delta] duplicate ep_rank={ep_rank} in {job_name} (tp_rank {other_tp} and {tp_rank})"
                        )
            self._endpoints[job_name][tp_rank] = entry

    def wait_for_engines(
        self,
        expected_tp_sizes: dict[str, int],
        *,
        timeout_s: float,
    ) -> dict[str, list[dict[str, Any]]]:
        deadline = time.perf_counter() + timeout_s
        while True:
            with self._lock:
                for job in expected_tp_sizes:
                    if job in self._errors:
                        raise self._errors[job]
                if "__unknown__" in self._errors:
                    raise self._errors.pop("__unknown__")
                for job, expected_tp in expected_tp_sizes.items():
                    entries = self._endpoints.get(job, {})
                    for tp_rank, entry in entries.items():
                        if entry["tp_size"] != expected_tp:
                            raise ValueError(
                                f"[tpu-delta] job {job} tp_rank={tp_rank} registered tp_size={entry['tp_size']}, "
                                f"expected {expected_tp}"
                            )
                missing = [
                    job
                    for job, expected_tp in expected_tp_sizes.items()
                    if set(self._endpoints.get(job, {}).keys()) != set(range(expected_tp))
                ]
                if not missing:
                    return {
                        job: [self._endpoints[job][r] for r in range(expected_tp)]
                        for job, expected_tp in expected_tp_sizes.items()
                    }
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"[tpu-delta] rollout endpoints failed to register in {timeout_s}s: {missing}"
                )
            time.sleep(0.05)

    def expect_bg_done(self, bg_sync_id: int, target_version: int, ranks: set[int]) -> None:
        """Arm exactly one window before any sender receives the plan."""
        with self._bg_cond:
            if self._closing or self._bg_expected is not None or not ranks:
                raise RuntimeError("cannot arm background completion window")
            self._bg_expected = (bg_sync_id, target_version, frozenset(ranks))

    def record_bg_done(self, body: dict[str, Any]) -> None:
        self._verify_stream_id(body)
        bg_sync_id = _require_non_bool_int(body, "bg_sync_id", min_value=1)
        version = _require_non_bool_int(body, "target_version", min_value=1)
        rank = _require_non_bool_int(body, "rank", min_value=0)
        ok = body.get("ok")
        if not isinstance(ok, bool):
            raise ValueError(  # noqa: TRY004 - HTTP 400
                f"[tpu-delta] bg_done field 'ok' must be a bool, got {ok!r}"
            )
        error = body.get("error")
        if error is not None and not isinstance(error, str):
            raise ValueError(f"[tpu-delta] bg_done field 'error' must be str or None, got {error!r}")
        entry = (ok, error)
        with self._lock:
            expected = self._bg_expected
            if self._closing or expected is None or expected[:2] != (bg_sync_id, version):
                raise ValueError("stale or mismatched background transfer")
            if rank not in expected[2]:
                raise ValueError(f"unexpected background rank {rank}")
            existing = self._bg_done.get(rank)
            if existing is not None and existing != entry:
                raise ValueError(
                    f"[tpu-delta] conflicting bg_done for bg_sync_id={bg_sync_id} rank={rank}: "
                    f"existing={existing} new={entry}"
                )
            self._bg_done[rank] = entry
            self._bg_cond.notify_all()

    def wait_for_bg_done(
        self,
        bg_sync_id: int,
        expected_ranks: set[int],
        *,
        timeout_s: float,
        target_version: int,
    ) -> None:
        label = f"v={target_version}"
        deadline = time.monotonic() + timeout_s
        with self._lock:
            while True:
                if self._bg_expected != (bg_sync_id, target_version, expected_ranks):
                    raise RuntimeError("background completion window changed or mismatched")
                reports = self._bg_done
                for r, (ok, err) in reports.items():
                    if not ok:
                        raise RuntimeError(
                            f"[tpu-delta] background sender rank {r} failed for {label}: {err}"
                        )
                if reports.keys() >= expected_ranks:
                    return
                if self._closing:
                    raise RuntimeError(f"[tpu-delta] registry closed while waiting for bg_done {label}")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    missing = sorted(expected_ranks - reports.keys())
                    raise TimeoutError(
                        f"[tpu-delta] timed out after {timeout_s}s waiting for bg_done {label} "
                        f"from ranks {missing[:8]}"
                    )
                self._bg_cond.wait(timeout=rem)

    def clear_bg_sync(self, bg_sync_id: int) -> None:
        with self._lock:
            if self._bg_expected is not None and self._bg_expected[0] == bg_sync_id:
                self._bg_expected = None
                self._bg_done.clear()
                self._bg_cond.notify_all()

    def drop_job(self, job_name: str) -> None:
        with self._lock:
            self._endpoints.pop(job_name, None)
            self._errors.pop(job_name, None)

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            self._bg_cond.notify_all()
        server, self._server = self._server, None
        if server is None:
            return
        if threading.current_thread() is not self._thread:
            try:
                server.shutdown()
            except OSError:
                logger.debug("Failed to stop delta registrar", exc_info=True)
        try:
            server.server_close()
        except OSError:
            logger.debug("Failed to close delta registrar", exc_info=True)


def _validate_endpoint_modes(expert_layout: str, endpoints: Sequence[dict[str, Any]]) -> None:
    ep_sizes = {int(ep["ep_size"]) for ep in endpoints}
    if len(ep_sizes) > 1:
        raise ValueError(f"[tpu-delta] mixed rollout ep_size values are not supported: {sorted(ep_sizes)}")
    tp_shard_modes = {ep["tp_shard_non_expert"] for ep in endpoints if int(ep["tp_size"]) > 1}
    if len(tp_shard_modes) > 1:
        raise ValueError(
            f"[tpu-delta] mixed rollout tp_shard_non_expert values are not supported: {sorted(tp_shard_modes)}"
        )
    layouts = {ep.get("expert_layout", _EXPERT_LAYOUT_ROW_MAJOR) for ep in endpoints}
    if len(layouts) > 1:
        raise ValueError(
            f"[tpu-delta] mixed rollout expert_layout values are not supported: {sorted(layouts)}"
        )
    if layouts and next(iter(layouts)) != expert_layout:
        raise ValueError(
            f"[tpu-delta] expert_layout mismatch: trainer={expert_layout!r} vs engines={sorted(layouts)}"
        )


def _engine_job_name(cell_id: str) -> str:
    return f"engine-{cell_id}"


Dispatch = Callable[[str, dict[str, dict[str, Any]]], list[str]]


@dataclass(frozen=True)
class TransferPlan(Mapping[str, Any]):
    """Serializable immutable control data. Legacy mapping reads return independent containers."""

    controller_address: str
    stream_id: str
    world_size: int
    bg_sync_id: int
    base_version: int
    target_version: int
    is_full: bool
    # Freeze the small registration table once. No tensor data goes through JSON.
    _lanes: str
    relay_root_cell_ids: tuple[str, ...] | None
    skipped_weights: tuple[str, ...]

    @property
    def endpoints(self) -> dict[str, list[dict[str, Any]]]:
        return json.loads(self._lanes)

    def __iter__(self) -> Iterator[str]:
        return iter("endpoints" if k == "_lanes" else k for k in self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)

    def __getitem__(self, key: str) -> Any:
        if key == "endpoints":
            return self.endpoints
        if key.startswith("_") or key not in self.__dataclass_fields__:
            raise KeyError(key)
        value = getattr(self, key)
        return list(value) if isinstance(value, tuple) else value


@dataclass(frozen=True)
class TransferReceipt:
    """The installed transport baseline, distinct from the framework policy version."""

    stream_id: str
    target_version: int
    cells: tuple[str, ...]


class Coordinator:
    """Own one stream on rank zero. Dispatch must return only successful cell IDs.

    Broadcast the plan unchanged to all ranks. Call install after every sender
    succeeds, then commit after completing the engine session. Reset on failure.
    """

    def __init__(
        self,
        *,
        bind_ip: str,
        world_size: int,
        engine_tp_sizes: dict[str, int],
        dispatch: Dispatch,
        timeout_s: float,
        registration_timeout_s: float,
        expert_layout: str = _EXPERT_LAYOUT_ROW_MAJOR,
        allow_partial_prepare: bool = False,
        trainer_host_count: int | None = None,
    ) -> None:
        if world_size < 1 or not engine_tp_sizes or any(size < 1 for size in engine_tp_sizes.values()):
            raise ValueError("expected at least one trainer and a positive TP size per engine")
        if expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(f"unsupported expert layout {expert_layout!r}")
        if trainer_host_count is not None and trainer_host_count < 1:
            raise ValueError(f"trainer_host_count must be positive, got {trainer_host_count!r}")
        self.bind_ip = bind_ip
        self.world_size = world_size
        self._engine_tp_sizes = dict(engine_tp_sizes)
        self._dispatch = dispatch
        self._allow_partial_prepare = allow_partial_prepare
        self._trainer_host_count = trainer_host_count
        self.timeout_s = timeout_s
        self._registration_timeout_s = registration_timeout_s
        self._expert_layout = expert_layout
        self.registrar: _RegistrationServer | None = None
        self.endpoints: dict[str, list[dict[str, Any]]] = {}
        self._manifest: dict[str, tuple[tuple[int, ...], str]] = {}
        self._placement: dict[str, tuple] | None = None
        self._pending: TransferPlan | None = None
        self._installed = False
        self._bg_sync_seq = 0
        self.stream_id = uuid.uuid4().hex
        self.committed_version: int | None = None

    def reset(self) -> None:
        """Abandon any in-flight generation. The next prepare registers a fresh stream."""
        if self.registrar is not None:
            self.registrar.shutdown()
            self.registrar = None
        self.stream_id = uuid.uuid4().hex
        self.committed_version = None
        self.endpoints.clear()
        self._manifest.clear()
        self._placement = None
        self._pending = None
        self._installed = False

    close = reset

    def _call(self, handler: str, payloads: dict[str, dict[str, Any]]) -> list[str]:
        alive = self._dispatch(handler, payloads)
        if not alive or len(set(alive)) != len(alive) or not set(alive) <= payloads.keys():
            raise RuntimeError(f"{handler} returned an invalid set of successful cells: {alive!r}")
        if len(alive) != len(payloads) and (
            not self._allow_partial_prepare or handler == "tpu_delta.install"
        ):
            raise RuntimeError(f"{handler} failed on cells {sorted(payloads.keys() - set(alive))}")
        return alive

    def prepare(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        placement: dict[str, tuple] | None = None,
        active_cells: Sequence[str] | None = None,
        may_skip: Callable[[str], bool] | None = None,
    ) -> TransferPlan:
        """Register and begin. Only an explicitly frozen weight may be omitted on a delta."""
        if self._pending is not None:
            raise RuntimeError("commit or reset the pending transfer before preparing another")
        cells = list(self._engine_tp_sizes if active_cells is None else active_cells)
        if not cells or len(set(cells)) != len(cells) or not set(cells) <= self._engine_tp_sizes.keys():
            raise ValueError(f"invalid active cells: {cells!r}")
        if not weight_shapes or weight_shapes.keys() != weight_dtypes.keys():
            raise ValueError("expected matching nonempty shape and dtype manifests")
        manifest = {name: (tuple(shape), weight_dtypes[name]) for name, shape in weight_shapes.items()}
        if placement is not None and (
            placement.keys() != manifest.keys()
            or any(len(lanes) != self.world_size for _, lanes in placement.values())
        ):
            raise ValueError("placement must cover every weight and trainer rank")
        # A returning engine may have missed deltas. Rotate all peers together.
        if self.committed_version is not None and not set(cells) <= self.endpoints.keys():
            self.reset()
        if self.committed_version is None:
            if may_skip is not None:
                raise RuntimeError("full re-anchor requested on a sync that skipped checkpoint towers")
            self._manifest = manifest
            self._placement = deepcopy(placement)
        elif any(self._manifest.get(k) != v for k, v in manifest.items()) or any(
            may_skip is None or not may_skip(name) for name in self._manifest.keys() - manifest.keys()
        ):
            raise ValueError("weight manifest changed within a stream; reset and send a full update")
        elif (placement is None) != (self._placement is None) or (
            placement is not None and any(self._placement[name] != entry for name, entry in placement.items())
        ):
            raise ValueError("trainer placement changed within a stream; reset and send a full update")
        skipped = tuple(sorted(self._manifest.keys() - manifest.keys()))
        try:
            if self.registrar is None:
                self.registrar = _RegistrationServer(self.bind_ip, stream_id=self.stream_id)
            if self.committed_version is None:
                alive = self._call(
                    "tpu_delta.init_receiver",
                    {
                        cell: {
                            "controller_address": self.registrar.address,
                            "job_name": _engine_job_name(cell),
                            "stream_id": self.stream_id,
                            "weight_shapes": weight_shapes,
                            "weight_dtypes": weight_dtypes,
                            "tp_shard_non_expert": True,
                            "transfer_timeout_s": self.timeout_s,
                        }
                        for cell in cells
                    },
                )
                expected = {_engine_job_name(cell): self._engine_tp_sizes[cell] for cell in alive}
                registered = self.registrar.wait_for_engines(expected, timeout_s=self._registration_timeout_s)
                self.endpoints = {cell: registered[_engine_job_name(cell)] for cell in alive}
                _validate_endpoint_modes(
                    self._expert_layout, [ep for eps in self.endpoints.values() for ep in eps]
                )
                if any(not ep["stream_install"] for eps in registered.values() for ep in eps):
                    raise RuntimeError("receiver lacks stream-bound install support; upgrade all peers")
                cells = alive
            self._pending = self._begin(cells, skipped)
            return self._pending
        except BaseException:
            self.reset()
            raise

    def _begin(self, cells: list[str], skipped: tuple[str, ...]) -> TransferPlan:
        assert self.registrar is not None
        is_full = self.committed_version is None
        base_version = FULL_BASE_VERSION if is_full else self.committed_version
        target_version = (self.committed_version or 0) + 1
        relay = is_full and self.can_relay_full(cells)
        expected_senders = list(range(self.world_size))
        payloads = {}
        for idx, cell in enumerate(cells):
            payloads[cell] = {
                "stream_id": self.stream_id,
                "base_version": base_version,
                "target_version": target_version,
                "is_full": is_full,
                "expected_senders": expected_senders,
                "expert_layout": self._expert_layout,
            }
            if relay:
                next_eps = self.endpoints[cells[(idx + 1) % len(cells)]]
                payloads[cell]["relay_next_by_tp"] = [ep["data_addr"] for ep in next_eps]
        alive = self._call("tpu_delta.begin_receive", payloads)
        # A broken ring must use direct frames, even if survivors received relay hints.
        self.endpoints = {cell: self.endpoints[cell] for cell in alive}
        self._bg_sync_seq += 1
        self.registrar.expect_bg_done(self._bg_sync_seq, target_version, set(expected_senders))
        return TransferPlan(
            controller_address=self.registrar.address,
            stream_id=self.stream_id,
            world_size=self.world_size,
            bg_sync_id=self._bg_sync_seq,
            base_version=base_version,
            target_version=target_version,
            is_full=is_full,
            _lanes=json.dumps(self.endpoints),
            relay_root_cell_ids=tuple(cells) if relay and len(alive) == len(cells) else None,
            skipped_weights=skipped,
        )

    def _engine_lanes(self, cell_id: str) -> list[tuple[int, int, int, int]]:
        return [
            (int(ep["tp_rank"]), int(ep["tp_size"]), int(ep["ep_rank"]), int(ep["ep_size"]))
            for ep in self.endpoints[cell_id]
        ]

    def can_relay_full(self, cells: Sequence[str]) -> bool:
        if len(cells) < 2:
            return False
        if not all(ep["supports_relay"] for cell in cells for ep in self.endpoints[cell]):
            return False
        if self._trainer_host_count is not None:
            # Skip 2-hop relay when rollout ingress does not exceed trainer egress capacity.
            rollout_hosts = {
                _parse_host_port(ep["data_addr"])[0]
                for cell in cells
                for ep in self.endpoints[cell]
            }
            if len(rollout_hosts) <= self._trainer_host_count:
                return False
        ref_lanes = self._engine_lanes(cells[0])
        return all(self._engine_lanes(cell) == ref_lanes for cell in cells[1:])

    def install(self, plan: TransferPlan) -> list[str]:
        """Require installation on every prepared cell, including after partial preparation."""
        if self._pending is None or plan != self._pending or self._installed:
            raise RuntimeError("install requires the current uninstalled plan")
        try:
            payload = _install_payload(plan.stream_id, plan.target_version, self.timeout_s)
            alive = self._call("tpu_delta.install", {cell: dict(payload) for cell in plan.endpoints})
            self.endpoints = plan.endpoints
            self._installed = True
            return alive
        except BaseException:
            self.reset()
            raise

    def commit(self, plan: TransferPlan) -> TransferReceipt:
        if self._pending is None or plan != self._pending or not self._installed:
            raise RuntimeError("commit requires the current installed plan")
        assert self.registrar is not None
        self.registrar.clear_bg_sync(plan.bg_sync_id)
        self.committed_version = plan.target_version
        self._pending = None
        self._installed = False
        return TransferReceipt(plan.stream_id, plan.target_version, tuple(plan.endpoints))
