# SPDX-License-Identifier: Apache-2.0
"""Orchestrator-owned control plane for google/tpu-sync (Raiden) weight updates.

``RaidenCoordinator`` owns ``RaidenTransferController`` and the rollout engine session
lifecycle. Blocking session RPCs and transfer waits run on a dedicated single-worker
thread so the orchestrator's asyncio event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from miles.backends.training_utils.weight_update.protocol import (
    WeightUpdateCoordinator,
    WeightUpdatePublishResult,
    WeightUpdatePublishStatus,
)
from miles.backends.training_utils.weight_update.rollout_cell_updater import (
    _RolloutCellUpdater,
    create_rollout_cell_updaters,
)
from miles.backends.training_utils.weight_update.session import (
    begin_weight_update,
    end_weight_update,
    maybe_pause_engines,
    maybe_resume_engines,
    set_weight_version,
    weight_update_selector,
)
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.utils.misc import NodeProbeMixin

from tpu_weight_sync.integrations.miles._common import call_plugin_engines
from tpu_weight_sync.integrations.miles.raiden import assert_engines_supported
from tpu_weight_sync.raiden.controller import RaidenTransferController, engine_job_name

logger = logging.getLogger(__name__)

_Manifest = tuple[tuple[str, tuple[int, ...], str], ...]


@dataclass(frozen=True)
class _StagedPayload:
    manifest: _Manifest
    num_trainer_ranks: int
    skip_d2h: bool


def _parse_staged_payload(staged_payload: object) -> _StagedPayload:
    if not isinstance(staged_payload, dict):
        raise TypeError(f"[tpu-sync] expected dict staged payload, got {type(staged_payload).__name__}")
    missing = {"manifest", "num_trainer_ranks", "skip_d2h"} - staged_payload.keys()
    if missing:
        raise KeyError(f"[tpu-sync] staged payload missing required keys: {sorted(missing)}")
    num_trainer_ranks = staged_payload["num_trainer_ranks"]
    if isinstance(num_trainer_ranks, bool) or not isinstance(num_trainer_ranks, int) or num_trainer_ranks <= 0:
        raise ValueError(f"[tpu-sync] num_trainer_ranks must be a positive int, got {num_trainer_ranks!r}")
    skip_d2h = staged_payload["skip_d2h"]
    if not isinstance(skip_d2h, bool):
        raise TypeError(f"[tpu-sync] skip_d2h must be a bool, got {type(skip_d2h).__name__}")
    raw_manifest = staged_payload["manifest"]
    if not isinstance(raw_manifest, (list, tuple)):
        raise TypeError(f"[tpu-sync] manifest must be a sequence, got {type(raw_manifest).__name__}")
    manifest_entries: list[tuple[str, tuple[int, ...], str]] = []
    for entry in raw_manifest:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError(f"[tpu-sync] invalid manifest entry: {entry!r}")
        name, shape, dtype = entry
        if not isinstance(name, str) or not isinstance(dtype, str) or not isinstance(shape, (list, tuple)):
            raise ValueError(f"[tpu-sync] invalid manifest entry types: {entry!r}")
        manifest_entries.append((name, tuple(shape), dtype))
    return _StagedPayload(
        manifest=tuple(manifest_entries),
        num_trainer_ranks=num_trainer_ranks,
        skip_d2h=skip_d2h,
    )


def _require_alive(updaters: Sequence[_RolloutCellUpdater], *, stage: str) -> list[_RolloutCellUpdater]:
    alive = [updater for updater in updaters if not updater.is_errored]
    if not alive:
        raise RuntimeError(f"[tpu-sync] {stage} failed on all rollout engines")
    return alive


class RaidenCoordinator(WeightUpdateCoordinator):
    """Owns the Raiden controller and rollout engine session for one training driver."""

    def __init__(self, args: Any) -> None:
        self._args = args
        self._parallelism = args.tpu_sync_parallelism
        self._group_size = args.tpu_sync_group_size
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._release_staging_hbm = args.tpu_sync_release_staging_hbm
        self._return_after_d2h = bool(args.tpu_sync_return_after_d2h)
        self._request_timeout_s = args.update_weight_engine_request_timeout
        self._update_weights_timeout_s = args.update_weights_timeout

        self._lock = threading.Lock()
        self._controller: RaidenTransferController | None = None
        self._queue: queue.SimpleQueue[tuple[Future[Any], Callable[[], Any]] | None] = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._initialized_cell_hashes: dict[str, str] = {}
        self._last_completed_cell_hashes: dict[str, str] | None = None
        self._registered_manifest: _Manifest | None = None
        self._sync_counter = 0
        self._in_flight = False
        self._poisoned = False
        self._closed = False

    @property
    def controller_address(self) -> str:
        """Return ``host:port`` for the controller RPC server, starting it on first access."""
        _, address = self._ensure_started()
        return address

    @property
    def in_flight(self) -> bool:
        """Return whether a publish worker call is currently queued or running."""
        with self._lock:
            return self._in_flight

    @property
    def poisoned(self) -> bool:
        """Return whether a deadline, cancellation or unresolved transfer forbids further syncs."""
        with self._lock:
            return self._poisoned

    def can_overlap(self, info: UpdatableEngines) -> bool:
        """Return whether ``info`` has a completed cached transfer plan so trainer ranks may D2H and unbind."""
        with self._lock:
            return (
                not self._closed
                and not self._poisoned
                and not self._in_flight
                and bool(info.snapshot_cell_id_to_hashes)
                and self._last_completed_cell_hashes == info.snapshot_cell_id_to_hashes
            )

    def prepare_attempt_context(self, info: UpdatableEngines, *, allow_overlap: bool) -> dict[str, Any]:
        """Return the controller address and D2H-and-unbind permission for the next staging pass."""
        with self._lock:
            self._check_usable_locked()
            if self._in_flight:
                raise RuntimeError("[tpu-sync] cannot prepare a new attempt while a publish is in flight")
        _, address = self._ensure_started()
        d2h_and_unbind = allow_overlap and self._return_after_d2h and self.can_overlap(info)
        return {"controller_address": address, "d2h_and_unbind": d2h_and_unbind}

    def can_publish_in_background(self, staged_payload: object) -> bool:
        """Return whether trainer ranks already completed D2H and unbound device HBM."""
        return _parse_staged_payload(staged_payload).skip_d2h

    async def publish(
        self,
        info: UpdatableEngines,
        staged_payload: object,
        *,
        weight_version: int,
        timeout_s: float | None = None,
    ) -> WeightUpdatePublishResult:
        """Transfer previously staged trainer weights to ``info`` and apply ``weight_version``."""
        staged = _parse_staged_payload(staged_payload)
        with self._lock:
            self._check_usable_locked()
            if self._in_flight:
                raise RuntimeError("[tpu-sync] a publish is already in flight")
            self._in_flight = True
        cf_future = None
        try:
            controller, address = self._ensure_started()
            budget_s = self._update_weights_timeout_s if timeout_s is None else timeout_s
            deadline = time.monotonic() + budget_s
            loop = asyncio.get_running_loop()
            with self._lock:
                self._check_usable_locked()
                cf_future = self._submit_locked(
                    lambda: self._publish_sync(controller, address, info, staged, weight_version, deadline)
                )
            future = asyncio.wrap_future(cf_future, loop=loop)
        except BaseException:
            not_started = cf_future is None or cf_future.cancel() or cf_future.cancelled()
            with self._lock:
                if not_started:
                    self._in_flight = False
                elif self._in_flight:
                    self._poisoned = True
                    self._last_completed_cell_hashes = None
            raise
        try:
            # The transfer's own timeout starts only after synchronous plan construction and dispatch.
            return await asyncio.wait_for(future, timeout=deadline - time.monotonic())
        except (asyncio.CancelledError, asyncio.TimeoutError) as error:
            # A running worker thread cannot be interrupted; poison immediately so no later stage
            # proceeds and callers can keep staged buffers and the engine update lock intact.
            not_started = cf_future.cancel() or cf_future.cancelled()
            with self._lock:
                if not_started:
                    self._in_flight = False
                elif future.cancelled() or self._in_flight:
                    self._poisoned = True
                    self._last_completed_cell_hashes = None
            if isinstance(error, asyncio.TimeoutError) and future.cancelled():
                raise TimeoutError(f"[tpu-sync] publish exceeded its {budget_s:.3g}s deadline") from error
            raise

    def _worker_loop(self) -> None:
        while (item := self._queue.get()) is not None:
            future, fn = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn()
            except BaseException as exc:  # noqa: BLE001 - propagated to caller via future
                future.set_exception(exc)
            else:
                future.set_result(result)

    def _submit_locked(self, fn: Callable[[], Any]) -> Future[Any]:
        if self._worker is None:
            worker = threading.Thread(target=self._worker_loop, name="tpu-sync-coordinator", daemon=True)
            worker.start()
            self._worker = worker
        future: Future[Any] = Future()
        self._queue.put((future, fn))
        return future

    def close(self) -> None:
        """Stop the controller RPC server and worker thread (idempotent)."""
        stop_future: Future[None] | None = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            controller, self._controller = self._controller, None
            wait = not self._poisoned and not self._in_flight
            if controller is not None:
                if wait:
                    stop_future = self._submit_locked(controller.stop)
                else:

                    def _stop_and_log(ctrl: RaidenTransferController = controller) -> None:
                        try:
                            ctrl.stop()
                        except Exception:
                            logger.exception("[tpu-sync] failed to stop controller after teardown")

                    self._submit_locked(_stop_and_log)
            worker = self._worker
            if worker is not None:
                self._queue.put(None)
        # Serialize controller.stop() behind any in-flight publish on the single daemon
        # worker so server.stop() never races an active RPC call (we do not rely on
        # server.stop() to unblock a hung call). On clean shutdown, wait for the worker and
        # propagate stop() errors. When poisoned or still in flight, return immediately;
        # because the worker is a daemon thread, a wedged RPC will not block process exit.
        if wait and worker is not None:
            worker.join()
        if stop_future is not None:
            stop_future.result()

    def _check_usable_locked(self) -> None:
        if self._closed:
            raise RuntimeError("[tpu-sync] coordinator is closed")
        if self._poisoned:
            raise RuntimeError(
                "[tpu-sync] coordinator is poisoned after a deadline, cancellation or unresolved transfer; "
                "further syncs are disallowed"
            )

    def _ensure_started(self) -> tuple[RaidenTransferController, str]:
        with self._lock:
            self._check_usable_locked()
            if self._controller is not None:
                return self._controller, self._controller.address
            controller = RaidenTransferController(bind_ip=NodeProbeMixin._get_node_ip())
            self._controller = controller
            return controller, controller.address

    def _publish_sync(
        self,
        controller: RaidenTransferController,
        controller_address: str,
        info: UpdatableEngines,
        staged: _StagedPayload,
        weight_version: int,
        deadline: float,
    ) -> WeightUpdatePublishResult:
        try:
            return self._run_session(controller, controller_address, info, staged, weight_version, deadline=deadline)
        finally:
            with self._lock:
                self._in_flight = False

    def _poison(self) -> None:
        with self._lock:
            self._poisoned = True
            self._last_completed_cell_hashes = None

    def _remaining_timeout(self, deadline: float, *, sync_uuid: int, stage: str) -> float:
        with self._lock:
            self._check_usable_locked()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"[tpu-sync] sync#{sync_uuid} exceeded update_weights_timeout before {stage}; "
                "coordinator is poisoned and no further syncs are allowed"
            )
        return remaining

    def _pause_and_begin(
        self,
        all_updaters: list[_RolloutCellUpdater],
        active_updaters: list[_RolloutCellUpdater],
        *,
        sync_uuid: int,
        deadline: float,
    ) -> float:
        t0 = time.perf_counter()
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="pause_generation")
        maybe_pause_engines(self._args, active_updaters)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="begin_weight_update")
        begin_weight_update(
            all_updaters,
            weight_update_selector(enable_mtp_training=self._args.enable_mtp_training),
            sync_base=True,
        )
        return time.perf_counter() - t0

    def _wait_and_transfer(
        self,
        controller: RaidenTransferController,
        updaters: list[_RolloutCellUpdater],
        num_trainer_ranks: int,
        engine_tp_sizes: dict[str, int],
        *,
        sync_uuid: int,
        deadline: float,
        skip_d2h: bool,
    ) -> tuple[float, float]:
        dst_units_by_cell = {updater.cell_id: engine_tp_sizes[updater.cell_id] for updater in updaters}
        reg_timeout_s = min(
            self._registration_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="wait_registered"),
        )
        t_reg0 = time.perf_counter()
        controller.wait_registered(
            src_ranks=num_trainer_ranks,
            dst_units_by_cell=dst_units_by_cell,
            timeout_s=reg_timeout_s,
        )
        reg_s = time.perf_counter() - t_reg0

        xfer_timeout_s = min(
            self._request_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="start_transfer"),
        )
        t_xfer0 = time.perf_counter()
        try:
            # Runs on this worker thread's own event loop so synchronous plan computation on a
            # cache miss blocks neither the orchestrator loop nor async_utils' shared loop thread.
            controller.transfer(
                src_ranks=num_trainer_ranks,
                dst_units_by_cell=dst_units_by_cell,
                sync_uuid=sync_uuid,
                parallelism=self._parallelism,
                group_size=self._group_size,
                timeout_s=xfer_timeout_s,
                skip_d2h=skip_d2h,
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"[tpu-sync] transfer sync#{sync_uuid} timed out after {xfer_timeout_s:.3g}s; "
                "coordinator is poisoned and no further syncs are allowed"
            ) from exc
        except BaseException:
            # One sender RPC may fail while its peers still read trainer buffers. Report UNKNOWN
            # through the coordinator's poisoned state even after the local worker exits.
            self._poison()
            raise
        return reg_s, time.perf_counter() - t_xfer0

    def _install_and_finalize(
        self,
        all_updaters: list[_RolloutCellUpdater],
        active_updaters: list[_RolloutCellUpdater],
        updaters: list[_RolloutCellUpdater],
        *,
        sync_uuid: int,
        weight_version: int,
        deadline: float,
    ) -> tuple[float, float]:
        install_timeout_s = min(
            self._request_timeout_s,
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.install"),
        )
        t_inst0 = time.perf_counter()
        call_plugin_engines(
            updaters,
            "tpu_sync.install",
            lambda _updater: {"sync_uuid": sync_uuid, "timeout_s": install_timeout_s},
            flush_cache=False,
            label="tpu-sync",
            require_alive=False,
        )
        updaters = _require_alive(all_updaters, stage="tpu_sync.install")
        inst_s = time.perf_counter() - t_inst0

        t_fin0 = time.perf_counter()
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="end_weight_update")
        end_weight_update(updaters)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="set_weight_version")
        set_weight_version(updaters, weight_version)
        self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="resume_engines")
        maybe_resume_engines(self._args, active_updaters)
        return inst_s, time.perf_counter() - t_fin0

    def _run_session(
        self,
        controller: RaidenTransferController,
        controller_address: str,
        info: UpdatableEngines,
        staged: _StagedPayload,
        weight_version: int,
        *,
        deadline: float,
    ) -> WeightUpdatePublishResult:
        all_updaters = list(
            create_rollout_cell_updaters(
                self._args, info.rollout_engines, info.engine_cell_ids, deadline=deadline
            ).values()
        )
        if not all_updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        active_updaters = [u for u in all_updaters if u.cell_id not in info.kv_offloaded_cell_ids]
        skip_d2h = staged.skip_d2h
        with self._lock:
            last_completed_cell_hashes = self._last_completed_cell_hashes
        plan_matches = (
            self._registered_manifest == staged.manifest
            and last_completed_cell_hashes == info.snapshot_cell_id_to_hashes
        )
        if skip_d2h and not plan_matches:
            raise RuntimeError(
                "[tpu-sync] skip_d2h requires a prior completed transfer with matching manifest and rollout topology"
            )
        transfer_first = skip_d2h and not self._release_staging_hbm
        engine_tp_sizes = dict(zip(info.engine_cell_ids, info.engine_gpu_counts, strict=True))
        self._sync_counter += 1
        sync_uuid = self._sync_counter

        t0 = time.perf_counter()
        succeeded = False
        try:
            if transfer_first:
                # Transfer writes into each receiver's separate staging buffers (note TpuSyncReceiver
                # defaults to auto_h2d=True, so H2D overlaps into staging HBM); keep generation running
                # until install swaps model weights.
                init_s = 0.0
                prep_s = 0.0
                reg_s, xfer_s = self._wait_and_transfer(
                    controller,
                    all_updaters,
                    staged.num_trainer_ranks,
                    engine_tp_sizes,
                    sync_uuid=sync_uuid,
                    deadline=deadline,
                    skip_d2h=True,
                )
                t_pause_wall0 = time.perf_counter()
                pause_s = self._pause_and_begin(
                    all_updaters, active_updaters, sync_uuid=sync_uuid, deadline=deadline
                )
                updaters = _require_alive(all_updaters, stage="begin_weight_update")
            else:
                t_pause_wall0 = time.perf_counter()
                pause_s = self._pause_and_begin(
                    all_updaters, active_updaters, sync_uuid=sync_uuid, deadline=deadline
                )
                updaters, init_s, prep_s = self._prepare_receivers(
                    controller_address, all_updaters, info, staged, sync_uuid=sync_uuid, deadline=deadline
                )
                reg_s, xfer_s = self._wait_and_transfer(
                    controller,
                    updaters,
                    staged.num_trainer_ranks,
                    engine_tp_sizes,
                    sync_uuid=sync_uuid,
                    deadline=deadline,
                    skip_d2h=skip_d2h,
                )
            inst_s, fin_s = self._install_and_finalize(
                all_updaters,
                active_updaters,
                updaters,
                sync_uuid=sync_uuid,
                weight_version=weight_version,
                deadline=deadline,
            )
            paused_wall_s = time.perf_counter() - t_pause_wall0
            succeeded = True
        except TimeoutError:
            # Fail-stop even when "weight_update" FT is enabled: once a transfer or overall deadline expires,
            # an in-flight push could still read single-buffered host staging memory or leave receivers mixed.
            self._poison()
            raise
        finally:
            any_errored = False
            for updater in all_updaters:
                if updater.is_errored:
                    any_errored = True
                    self._initialized_cell_hashes.pop(updater.cell_id, None)
            if not succeeded or any_errored:
                with self._lock:
                    self._last_completed_cell_hashes = None

        failed_cell_ids = tuple(updater.cell_id for updater in all_updaters if updater.is_errored)
        if not failed_cell_ids:
            with self._lock:
                self._last_completed_cell_hashes = dict(info.snapshot_cell_id_to_hashes)
        metrics: tuple[tuple[str, float], ...] = (
            ("tpu_sync/pause_s", pause_s),
            ("tpu_sync/init_receiver_s", init_s),
            ("tpu_sync/prepare_receive_s", prep_s),
            ("tpu_sync/registration_s", reg_s),
            ("tpu_sync/d2h_net_s", xfer_s),
            ("tpu_sync/engine_install_s", inst_s),
            ("tpu_sync/finalize_s", fin_s),
        )
        if skip_d2h:
            metrics = (*metrics, ("tpu_sync/rollout_paused_wall_s", paused_wall_s))
        logger.info(
            "[tpu-sync] sync#%d version=%d engines=%d/%d skip_d2h=%s transfer_first=%s total=%.3fs "
            "paused_wall=%.3fs (pause=%.3fs init=%.3fs prep=%.3fs reg=%.3fs xfer=%.3fs install=%.3fs finalize=%.3fs)",
            sync_uuid,
            weight_version,
            len(all_updaters) - len(failed_cell_ids),
            len(all_updaters),
            skip_d2h,
            transfer_first,
            time.perf_counter() - t0,
            paused_wall_s,
            pause_s,
            init_s,
            prep_s,
            reg_s,
            xfer_s,
            inst_s,
            fin_s,
        )
        return WeightUpdatePublishResult(
            status=WeightUpdatePublishStatus.SUCCEEDED,
            failed_cell_ids=failed_cell_ids,
            metrics=metrics,
        )

    def _prepare_receivers(
        self,
        controller_address: str,
        all_updaters: list[_RolloutCellUpdater],
        info: UpdatableEngines,
        staged: _StagedPayload,
        *,
        sync_uuid: int,
        deadline: float,
    ) -> tuple[list[_RolloutCellUpdater], float, float]:
        updaters = _require_alive(all_updaters, stage="begin_weight_update")
        if self._registered_manifest != staged.manifest:
            self._initialized_cell_hashes.clear()
            with self._lock:
                self._last_completed_cell_hashes = None
        else:
            for stale_cell_id in set(self._initialized_cell_hashes) - set(info.snapshot_cell_id_to_hashes):
                self._initialized_cell_hashes.pop(stale_cell_id, None)

        need_init = [
            updater
            for updater in updaters
            if self._initialized_cell_hashes.get(updater.cell_id)
            != info.snapshot_cell_id_to_hashes[updater.cell_id]
        ]
        already_init = [
            updater
            for updater in updaters
            if self._initialized_cell_hashes.get(updater.cell_id)
            == info.snapshot_cell_id_to_hashes[updater.cell_id]
        ]

        t_init0 = time.perf_counter()
        if need_init:
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="get_server_info")
            assert_engines_supported(need_init)
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.init_receiver")
            weight_shapes = {name: list(shape) for name, shape, _ in staged.manifest}
            weight_dtypes = {name: dtype for name, _, dtype in staged.manifest}
            receiver_transfer_timeout_s = min(self._request_timeout_s, self._update_weights_timeout_s)
            call_plugin_engines(
                need_init,
                "tpu_sync.init_receiver",
                lambda updater: dict(
                    controller_address=controller_address,
                    job_name=engine_job_name(updater.cell_id),
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    parallelism=self._parallelism,
                    release_staging_hbm=self._release_staging_hbm,
                    transfer_timeout_s=receiver_transfer_timeout_s,
                ),
                flush_cache=False,
                label="tpu-sync",
                require_alive=False,
            )
            for updater in need_init:
                if not updater.is_errored:
                    self._initialized_cell_hashes[updater.cell_id] = info.snapshot_cell_id_to_hashes[
                        updater.cell_id
                    ]
            _require_alive(all_updaters, stage="tpu_sync.init_receiver")
            self._registered_manifest = staged.manifest
        init_s = time.perf_counter() - t_init0

        t_prep0 = time.perf_counter()
        if self._release_staging_hbm and already_init:
            self._remaining_timeout(deadline, sync_uuid=sync_uuid, stage="tpu_sync.prepare_receive")
            call_plugin_engines(
                already_init,
                "tpu_sync.prepare_receive",
                lambda _updater: {"sync_uuid": sync_uuid},
                flush_cache=False,
                label="tpu-sync",
                require_alive=False,
            )
        updaters = _require_alive(all_updaters, stage="tpu_sync.prepare_receive")
        prep_s = time.perf_counter() - t_prep0
        return updaters, init_s, prep_s
