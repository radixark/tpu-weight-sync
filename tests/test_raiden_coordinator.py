# SPDX-License-Identifier: Apache-2.0
"""Unit tests for RaidenTransferController, RaidenCoordinator, and coordinated UpdateWeightTpuSync."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import types
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from typing import Any

import pytest
import torch

from tpu_weight_sync.raiden import controller as raiden_controller


def _install_fake_tpu_sync(monkeypatch: pytest.MonkeyPatch, *, registered: list[Any] | None = None):
    """Register fake ``tpu_sync`` modules including parent packages so imports work without tpu-sync installed."""
    tpu_sync_pkg = types.ModuleType("tpu_sync")
    tpu_sync_pkg.__path__ = []
    api_pkg = types.ModuleType("tpu_sync.api")
    api_pkg.__path__ = []
    rpc_pkg = types.ModuleType("tpu_sync.rpc")
    rpc_pkg.__path__ = []
    torch_pkg = types.ModuleType("tpu_sync.api.torch")
    torch_pkg.__path__ = []

    state: dict[str, Any] = {
        "started_transfers": [],
        "stopped": 0,
        "registered": registered,
        "registrations": [],
        "synchronizers": [],
    }

    class _FakeTransfer:
        async def wait(self) -> None:
            if error := state.get("transfer_error"):
                raise error

    class _FakeController:
        def __init__(self, *, port: int) -> None:
            self.port = port

        def get_registered_units(self):
            return state["registered"] if state["registered"] is not None else []

        def start_transfer(self, **kwargs):
            state["started_transfers"].append(kwargs)
            return _FakeTransfer()

    class _FakeServer:
        def __init__(self, ctrl) -> None:
            self.ctrl = ctrl

        def start(self) -> int:
            return 41234

        def stop(self) -> None:
            state["stopped"] += 1

    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, uid, data_addrs, ctrl_addr, **kwargs):
            state["registrations"].append((self.address, uid, data_addrs, ctrl_addr, kwargs))

    class _FakeMemType:
        DRAM = "DRAM"

    def _raiden_id(*, job_name: str, job_replica_id: str, data_name: str):
        return (job_name, job_replica_id, data_name)

    class _FakeWS:
        def __init__(self, tensors, **kwargs) -> None:
            self.tensors = tensors
            self.kwargs = kwargs
            self.listener_port = 50001
            self.local_port = 50002
            self.bind_calls = 0
            self.unbind_calls = 0
            self.d2h_calls = 0
            self.d2h_result: Any = None
            state["synchronizers"].append(self)

        def get_local_endpoints(self):
            return []

        def bind_weights(self, tensors) -> None:
            self.tensors = tensors
            self.bind_calls += 1

        def unbind_weights(self) -> None:
            self.unbind_calls += 1

        def d2h(self):
            self.d2h_calls += 1
            if self.d2h_result is not None:
                return self.d2h_result
            return types.SimpleNamespace(wait=lambda: None, ok=lambda: True, error_message=lambda: "")

    common_mod = types.SimpleNamespace(RaidenId=_raiden_id)
    ctrl_mod = types.SimpleNamespace(
        RaidenController=_FakeController,
        RaidenControllerServer=_FakeServer,
        RaidenControllerClientFacade=_FakeFacade,
        RaidenMemoryType=_FakeMemType,
    )
    pb2_mod = types.SimpleNamespace(VariableMetadataProto=lambda **kw: kw)
    ws_mod = types.SimpleNamespace(WeightSynchronizer=_FakeWS)

    for name, mod in (
        ("tpu_sync", tpu_sync_pkg),
        ("tpu_sync.api", api_pkg),
        ("tpu_sync.api.common", common_mod),
        ("tpu_sync.api.torch", torch_pkg),
        ("tpu_sync.api.torch.weight_synchronizer", ws_mod),
        ("tpu_sync.rpc", rpc_pkg),
        ("tpu_sync.rpc.raiden_controller", ctrl_mod),
        ("tpu_sync.rpc.raiden_service_pb2", pb2_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def test_raiden_transfer_controller_skip_d2h_and_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_units = [("trainer", "0", "weights"), ("engine-c0", "0", "weights"), ("engine-c0", "1", "weights")]
    state = _install_fake_tpu_sync(monkeypatch, registered=expected_units)

    ctrl = raiden_controller.RaidenTransferController(bind_ip="127.0.0.1")
    assert ctrl.address == "127.0.0.1:41234"

    ctrl.wait_and_transfer(
        src_ranks=1,
        dst_units_by_cell={"c0": 2},
        sync_uuid=1,
        parallelism=4,
        group_size=8,
        registration_timeout_s=1.0,
        transfer_timeout_s=1.0,
    )
    assert "skip_d2h" not in state["started_transfers"][-1]

    ctrl.transfer(
        src_ranks=1,
        dst_units_by_cell={"c0": 2},
        sync_uuid=2,
        parallelism=4,
        group_size=8,
        timeout_s=1.0,
        skip_d2h=True,
    )
    assert state["started_transfers"][-1]["skip_d2h"] is True

    ctrl.stop()
    ctrl.stop()
    assert state["stopped"] == 1
    with pytest.raises(RuntimeError, match="stopped"):
        ctrl.wait_registered(src_ranks=1, dst_units_by_cell={"c0": 2}, timeout_s=1.0)
    with pytest.raises(RuntimeError, match="stopped"):
        ctrl.transfer(
            src_ranks=1,
            dst_units_by_cell={"c0": 2},
            sync_uuid=3,
            parallelism=4,
            group_size=8,
            timeout_s=1.0,
        )


def test_miles_integration_lazy_exports_raiden_coordinator() -> None:
    import tpu_weight_sync.integrations.miles as miles_pkg

    assert "RaidenCoordinator" in miles_pkg.__all__


def _require_miles_coordinator():
    pytest.importorskip("miles")
    from miles.backends.training_utils.weight_update import protocol as miles_proto

    if not hasattr(miles_proto.WeightTransferProtocol, "create_coordinator"):
        pytest.skip("installed miles does not include WeightTransferProtocol.create_coordinator")
    return miles_proto


def _coord_args(**overrides) -> Namespace:
    defaults = dict(
        tpu_sync_parallelism=4,
        tpu_sync_group_size=8,
        tpu_sync_registration_timeout=5.0,
        tpu_sync_release_staging_hbm=True,
        tpu_sync_return_after_d2h=False,
        update_weight_engine_request_timeout=5.0,
        update_weights_timeout=10.0,
        enable_mtp_training=False,
        ft_components=[],
        pause_generation_mode="abort",
        colocate=False,
        fully_async=True,
        train_backend="torchtitan",
        lora_rank=0,
        pipeline_model_parallel_size=1,
        log_inference_engine_weight_checksums=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


class _FakeEngine:
    def __init__(self, cell_id: str, events: list[tuple], *, fail_handler: str | None = None, spec_algo=None) -> None:
        self.cell_id = cell_id
        self.events = events
        self.fail_handler = fail_handler
        self.spec_algo = spec_algo

    async def pause_generation(self, *, mode: str):
        self.events.append(("pause", self.cell_id, mode))
        return {"success": True}

    async def flush_cache(self):
        self.events.append(("flush", self.cell_id))
        return {"success": True}

    async def begin_weight_update(self, *, selector: str, sync_base: bool):
        self.events.append(("begin", self.cell_id))
        return {"success": True}

    async def get_server_info(self):
        self.events.append(("info", self.cell_id))
        return {"speculative_algorithm": self.spec_algo}

    async def plugin_weight_update(self, *, handler: str, payload: dict[str, Any], flush_cache: bool):
        self.events.append((handler, self.cell_id, payload.get("sync_uuid")))
        if handler == self.fail_handler:
            return {"success": False, "error": "injected"}
        return {"success": True}

    async def end_weight_update(self, *, expected_lora_checksums=None):
        self.events.append(("end", self.cell_id))
        return {"success": True}

    async def update_weight_version(self, *, weight_version: str):
        self.events.append(("version", self.cell_id, weight_version))
        return {"success": True}

    async def continue_generation(self):
        self.events.append(("resume", self.cell_id))
        return {"success": True}


def test_raiden_coordinator_cold_warm_transfer_first_and_kv_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_proto = _require_miles_coordinator()
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod

    events: list[tuple] = []

    class _FakeTransferCtrl:
        def __init__(self, *, bind_ip: str) -> None:
            self.address = f"{bind_ip}:43210"
            self.stopped = 0

        def wait_registered(self, **kwargs):
            events.append(("wait_reg", kwargs["sync_uuid"] if "sync_uuid" in kwargs else kwargs["dst_units_by_cell"]))

        def transfer(self, **kwargs):
            events.append(("transfer", kwargs["sync_uuid"], kwargs["skip_d2h"]))

        def stop(self) -> None:
            self.stopped += 1

    monkeypatch.setattr(rc_mod, "RaidenTransferController", _FakeTransferCtrl)
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))

    coord = rc_mod.RaidenCoordinator(
        _coord_args(tpu_sync_release_staging_hbm=False, tpu_sync_return_after_d2h=True)
    )
    e0 = _FakeEngine("c0", events)
    e1 = _FakeEngine("c1", events)
    info = UpdatableEngines(
        rollout_engines=[e0, e1],
        engine_gpu_counts=[2, 2],
        engine_gpu_offsets=[0, 2],
        engine_cell_ids=["c0", "c1"],
        snapshot_cell_id_to_hashes={"c0": "h0", "c1": "h1"},
        kv_offloaded_cell_ids=frozenset({"c1"}),
    )

    # Cold sync: allow_overlap=True still sets d2h_and_unbind=False.
    ctx1 = coord.prepare_attempt_context(info, allow_overlap=True)
    assert ctx1 == {"controller_address": "10.0.0.1:43210", "d2h_and_unbind": False}
    payload1 = {"manifest": [["w", [4, 2], "bfloat16"]], "num_trainer_ranks": 2, "skip_d2h": False}
    assert coord.can_publish_in_background(payload1) is False

    res1 = asyncio.run(coord.publish(info, payload1, weight_version=1))
    assert res1.status is miles_proto.WeightUpdatePublishStatus.SUCCEEDED
    assert res1.failed_cell_ids == ()
    # c1 is KV-offloaded so pause/resume skip it, while begin includes both.
    assert ("pause", "c0", "abort") in events and ("pause", "c1", "abort") not in events
    assert ("begin", "c0") in events and ("begin", "c1") in events
    assert ("resume", "c0") in events and ("resume", "c1") not in events
    assert ("transfer", 1, False) in events

    # Warm sync with transfer_first (release_staging_hbm=False, skip_d2h=True).
    events.clear()
    ctx2 = coord.prepare_attempt_context(info, allow_overlap=True)
    assert ctx2["d2h_and_unbind"] is True
    assert coord.prepare_attempt_context(info, allow_overlap=False)["d2h_and_unbind"] is False
    payload2 = {"manifest": [["w", [4, 2], "bfloat16"]], "num_trainer_ranks": 2, "skip_d2h": True}
    assert coord.can_publish_in_background(payload2) is True

    res2 = asyncio.run(coord.publish(info, payload2, weight_version=2))
    assert res2.status is miles_proto.WeightUpdatePublishStatus.SUCCEEDED
    assert "tpu_sync/rollout_paused_wall_s" in dict(res2.metrics)
    names = [ev[0] for ev in events]
    assert names.index("transfer") < names.index("pause") < names.index("begin") < names.index("tpu_sync.install")
    assert "tpu_sync.init_receiver" not in names and "tpu_sync.prepare_receive" not in names

    # Topology change invalidates overlap and rejects skip_d2h=True.
    changed = UpdatableEngines(
        rollout_engines=[e0],
        engine_gpu_counts=[2],
        engine_gpu_offsets=[0],
        engine_cell_ids=["c0"],
        snapshot_cell_id_to_hashes={"c0": "h0-new"},
    )
    assert coord.prepare_attempt_context(changed, allow_overlap=True)["d2h_and_unbind"] is False
    with pytest.raises(RuntimeError, match="matching manifest and rollout topology"):
        asyncio.run(coord.publish(changed, payload2, weight_version=3))
    coord.close()


def test_raiden_coordinator_partial_failure_timeout_and_cancel_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_proto = _require_miles_coordinator()
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod

    started = threading.Event()
    release = threading.Event()
    mode = {"transfer": "ok"}
    events: list[tuple] = []

    class _FakeTransferCtrl:
        def __init__(self, *, bind_ip: str) -> None:
            self.address = f"{bind_ip}:43211"

        def wait_registered(self, **_kw):
            pass

        def transfer(self, **_kw):
            if mode["transfer"] == "timeout":
                raise TimeoutError("transfer stalled")
            if mode["transfer"] == "block":
                started.set()
                release.wait(timeout=5.0)

        def stop(self) -> None:
            pass

    monkeypatch.setattr(rc_mod, "RaidenTransferController", _FakeTransferCtrl)
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))

    # Partial failure of a newly added cell must not abort healthy already-initialized cell under FT.
    coord = rc_mod.RaidenCoordinator(_coord_args(ft_components=["weight_update"], tpu_sync_release_staging_hbm=True))
    e0 = _FakeEngine("c0", events)
    e1_bad = _FakeEngine("c1", events, fail_handler="tpu_sync.init_receiver")
    info1 = UpdatableEngines([e0], [2], [0], ["c0"], {"c0": "h0"})
    payload = {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}
    asyncio.run(coord.publish(info1, payload, weight_version=1))

    info2 = UpdatableEngines([e0, e1_bad], [2, 2], [0, 2], ["c0", "c1"], {"c0": "h0", "c1": "h1"})
    res = asyncio.run(coord.publish(info2, payload, weight_version=2))
    assert res.status is miles_proto.WeightUpdatePublishStatus.SUCCEEDED
    assert res.failed_cell_ids == ("c1",)
    assert coord.can_overlap(info2) is False
    assert ("tpu_sync.prepare_receive", "c0", 2) in events

    # Speculative decoding rejected.
    e_spec = _FakeEngine("c2", events, spec_algo="eagle")
    info_spec = UpdatableEngines([e_spec], [2], [0], ["c2"], {"c2": "h2"})
    with pytest.raises(ValueError, match="speculative decoding"):
        asyncio.run(coord.publish(info_spec, payload, weight_version=3))
    assert not coord.poisoned

    # Timeout poisons coordinator.
    mode["transfer"] = "timeout"
    with pytest.raises(TimeoutError, match="poisoned"):
        asyncio.run(coord.publish(info1, payload, weight_version=4))
    assert coord.poisoned is True
    with pytest.raises(RuntimeError, match="poisoned"):
        coord.prepare_attempt_context(info1, allow_overlap=False)
    coord.close()

    # Cancellation while worker thread is blocked poisons and keeps in_flight=True until unblocked.
    coord2 = rc_mod.RaidenCoordinator(_coord_args())
    mode["transfer"] = "block"

    async def _run_cancel():
        task = asyncio.create_task(coord2.publish(info1, payload, weight_version=1))
        while not started.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert coord2.poisoned is True
        assert coord2.in_flight is True
        # close() must not block on the stuck poisoned worker.
        coord2.close()

    try:
        asyncio.run(_run_cancel())
    finally:
        release.set()

    # Malformed payload raises loudly.
    with pytest.raises(KeyError, match="skip_d2h"):
        coord2.can_publish_in_background({"manifest": [], "num_trainer_ranks": 1})


def test_publish_deadline_covers_blocked_start_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_miles_coordinator()
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod

    _install_fake_tpu_sync(monkeypatch, registered=[("trainer", "0", "weights"), ("engine-c0", "0", "weights")])
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))
    controller = raiden_controller.controller_module().RaidenController
    start_transfer = controller.start_transfer
    started = threading.Event()
    release = threading.Event()

    def _blocked_start(self, **kwargs):
        started.set()
        assert release.wait(timeout=5.0)
        return start_transfer(self, **kwargs)

    monkeypatch.setattr(controller, "start_transfer", _blocked_start)
    coord = rc_mod.RaidenCoordinator(_coord_args())
    events: list[tuple] = []
    info = UpdatableEngines([_FakeEngine("c0", events)], [1], [0], ["c0"], {"c0": "h0"})
    payload = {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

    async def _wait_worker_exit():
        while coord.in_flight:
            await asyncio.sleep(0.005)

    async def _scenario():
        try:
            with pytest.raises(TimeoutError):
                await coord.publish(info, payload, weight_version=1, timeout_s=0.5)
            assert started.is_set() and coord.in_flight and coord.poisoned
            with pytest.raises(RuntimeError, match="poisoned"):
                coord.prepare_attempt_context(info, allow_overlap=False)
        finally:
            release.set()
            await asyncio.wait_for(_wait_worker_exit(), timeout=2.0)
            coord.close()
        assert not any(event[0] in {"tpu_sync.install", "version", "resume"} for event in events)

    asyncio.run(_scenario())


def test_update_weight_tpu_sync_coordinated_and_legacy_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    miles_proto = _require_miles_coordinator()
    from tpu_weight_sync.integrations.miles import raiden

    state = _install_fake_tpu_sync(monkeypatch, registered=[("trainer", "0", "weights")])
    monkeypatch.setattr(raiden.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(raiden.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(raiden.dist, "barrier", lambda **_kw: None)
    monkeypatch.setattr(raiden.dist, "broadcast_object_list", lambda *_a, **_kw: None)
    monkeypatch.setattr(raiden, "agree_on_failure_context", lambda **_kw: nullcontext())
    monkeypatch.setattr(raiden, "get_gloo_group", lambda: None)
    monkeypatch.setattr(raiden.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(raiden.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.2"))
    monkeypatch.setattr(
        raiden,
        "gather_and_validate_manifest",
        lambda local_weights, **_kw: (
            {n: list(t.shape) for n, t, _ in local_weights},
            {n: str(t.dtype).removeprefix("torch.") for n, t, _ in local_weights},
        ),
    )

    assert raiden.UpdateWeightTpuSync.use_weight_update_session is False
    assert raiden.UpdateWeightTpuSync.supports_background_sync is True
    args = _coord_args(tpu_sync_return_after_d2h=True)
    raiden.UpdateWeightTpuSync.validate_args(args)
    coord = raiden.UpdateWeightTpuSync.create_coordinator(args)
    coord.close()

    proto = raiden.UpdateWeightTpuSync(args)
    proto.connect([], [], [], [], None, None, "target")
    assert proto.cell_updaters_of_cell_id == {}

    # Missing attempt_context raises loudly without spawning a controller.
    with pytest.raises(RuntimeError, match="set_attempt_context"):
        proto.begin_sync(1, lambda **_kw: iter(()))

    # Cold sync: keeps weights bound until complete_coordinated_sync(SUCCEEDED).
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": True})
    proto.begin_sync(1, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert proto.has_pending_sync is True
    assert proto._weights_bound is True
    assert len(proto._collected_weights) == 1
    ws = state["synchronizers"][-1]
    assert ws.d2h_calls == 0
    payload1 = proto.pop_pending_publish_payload()
    assert json.loads(json.dumps(payload1)) == payload1
    assert payload1 == {"manifest": [["w", [2, 2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

    with pytest.raises(RuntimeError, match="complete_coordinated_sync"):
        proto.wait_pending_sync()

    publish_metrics = (
        ("tpu_sync/init_receiver_s", 0.1),
        ("tpu_sync/prepare_receive_s", 0.0),
        ("tpu_sync/registration_s", 0.05),
        ("tpu_sync/d2h_net_s", 0.2),
        ("tpu_sync/engine_install_s", 0.15),
    )
    cold_metrics = proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.SUCCEEDED, metrics=publish_metrics)
    )
    assert proto.has_pending_sync is False
    assert proto._weights_bound is False
    assert ws.unbind_calls == 1
    assert cold_metrics["tpu_sync/total_transfer_s"] >= 0.5
    assert proto.pop_metrics() == {}

    # Warm sync (reused signature + d2h_and_unbind=True): calls d2h + unbind before returning.
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": True})
    proto.begin_sync(2, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert ws.d2h_calls == 1
    assert ws.unbind_calls == 2
    assert proto._weights_bound is False
    payload2 = proto.pop_pending_publish_payload()
    assert payload2["skip_d2h"] is True
    # On a hit train(k + 1) drains step metrics before settle(k).
    assert proto.pop_metrics() == {}
    stage_metrics = proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.SUCCEEDED, metrics=publish_metrics)
    )
    assert stage_metrics["tpu_sync/exposed_s"] >= 0
    assert "tpu_sync/d2h_net_s" not in stage_metrics
    assert proto.pop_metrics() == {}

    # Warm sync where a peer rank reports a changed signature falls back to skip_d2h=False without d2h().
    monkeypatch.setattr(raiden, "_all_ranks_true", lambda _flag: False)
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": True})
    proto.begin_sync(3, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert ws.d2h_calls == 1
    assert proto.pop_pending_publish_payload()["skip_d2h"] is False
    assert proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.FAILED)
    ) is None
    assert proto.pop_metrics() == {}
    assert ws.unbind_calls == 3 and proto._weights_bound is False and proto._poisoned is False
    monkeypatch.setattr(raiden, "_all_ranks_true", lambda flag: flag)

    # d2h() failure raises loudly and unbinds cleanly so the protocol remains usable.
    ws.d2h_result = types.SimpleNamespace(wait=lambda: None, ok=lambda: False, error_message=lambda: "dma err")
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": True})
    proto.begin_sync(4, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    with pytest.raises(RuntimeError, match="D2H failed: dma err"):
        proto.after_base_weights()
    assert proto._weights_bound is False and proto.has_pending_sync is False and ws.unbind_calls == 4
    ws.d2h_result = None

    # Controller address change triggers re-registration (skip_d2h=False).
    proto.set_attempt_context({"controller_address": "10.0.0.1:9001", "d2h_and_unbind": True})
    proto.begin_sync(4, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert len(state["synchronizers"]) == 2
    assert proto.pop_pending_publish_payload()["skip_d2h"] is False
    ws2 = state["synchronizers"][-1]

    # UNKNOWN keeps bound tensors and poisons protocol.
    proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.UNKNOWN)
    )
    assert proto._poisoned is True
    assert proto._weights_bound is True
    assert ws2.unbind_calls == 0
    assert len(proto._collected_weights) == 1
    with pytest.raises(RuntimeError, match="poisoned"):
        proto.set_attempt_context({"controller_address": "10.0.0.1:9001", "d2h_and_unbind": False})

    # Legacy Miles mode fallback.
    monkeypatch.setattr(raiden, "_HOST_SUPPORTS_COORDINATOR", False)
    with pytest.raises(AssertionError, match="create_coordinator"):
        raiden.UpdateWeightTpuSync.validate_args(_coord_args(tpu_sync_return_after_d2h=True))
    with pytest.raises(RuntimeError, match="WeightUpdateCoordinator"):
        raiden.UpdateWeightTpuSync.create_coordinator(_coord_args())
    legacy = raiden.UpdateWeightTpuSync(_coord_args(tpu_sync_return_after_d2h=False))
    events: list[tuple] = []
    engine = _FakeEngine("c0", events)
    state["registered"] = [("trainer", "0", "weights"), ("engine-c0", "0", "weights")]
    legacy.connect([engine], [1], [0], ["c0"], None, None, "target")
    legacy.begin_sync(1, lambda **_kw: iter(()))
    legacy.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    legacy.after_base_weights()
    assert legacy._controller is not None
    assert legacy.has_pending_sync is False
    legacy._controller.stop()


@pytest.mark.parametrize("release_staging_hbm", [True, False])
def test_return_after_d2h_rejects_in_place_pause(release_staging_hbm: bool) -> None:
    _require_miles_coordinator()
    from tpu_weight_sync.integrations.miles.raiden import UpdateWeightTpuSync

    def validate(*, return_after_d2h: bool, pause_mode: str) -> None:
        UpdateWeightTpuSync.validate_args(
            _coord_args(
                tpu_sync_return_after_d2h=return_after_d2h,
                tpu_sync_release_staging_hbm=release_staging_hbm,
                pause_generation_mode=pause_mode,
            )
        )

    with pytest.raises(AssertionError, match="--pause-generation-mode in_place"):
        validate(return_after_d2h=True, pause_mode="in_place")
    validate(return_after_d2h=True, pause_mode="retract")
    validate(return_after_d2h=False, pause_mode="in_place")


def test_delta_protocol_strict_signatures_unchanged() -> None:
    _require_miles_coordinator()
    pytest.importorskip("zstandard")
    from tpu_weight_sync.integrations.miles.delta import UpdateWeightTpuDelta

    prep_params = list(inspect.signature(UpdateWeightTpuDelta.prepare_attempt).parameters.values())
    assert [p.name for p in prep_params] == ["self", "published_receipt", "snapshot_cell_id_to_hashes"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in prep_params[1:])
    wait_params = list(inspect.signature(UpdateWeightTpuDelta.wait_pending_sync).parameters)
    assert wait_params == ["self"]


@pytest.mark.parametrize("transfer_error", [TimeoutError, RuntimeError])
def test_end_to_end_start_update_weights_with_raiden_coordinator(
    monkeypatch: pytest.MonkeyPatch, transfer_error: type[Exception]
) -> None:
    _require_miles_coordinator()
    from miles.backends.training_utils.torch_native import actor as actor_mod
    from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
    from miles.ray.placement_group import PendingWeightUpdate, start_update_weights
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden, raiden_coordinator as rc_mod

    state = _install_fake_tpu_sync(
        monkeypatch, registered=[("trainer", "0", "weights"), ("engine-c0", "0", "weights")]
    )
    monkeypatch.setattr(actor_mod, "print_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr(raiden.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(raiden.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(raiden.dist, "barrier", lambda **_kw: None)
    monkeypatch.setattr(raiden, "agree_on_failure_context", lambda **_kw: nullcontext())
    monkeypatch.setattr(raiden, "get_gloo_group", lambda: None)
    monkeypatch.setattr(raiden.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(raiden.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.2"))
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))
    monkeypatch.setattr(
        raiden,
        "gather_and_validate_manifest",
        lambda local_weights, **_kw: (
            {n: list(t.shape) for n, t, _ in local_weights},
            {n: str(t.dtype).removeprefix("torch.") for n, t, _ in local_weights},
        ),
    )

    args = _coord_args(
        tpu_sync_release_staging_hbm=False,
        tpu_sync_return_after_d2h=True,
        check_weight_update_replay_dir=None,
        log_inference_engine_weight_checksums=False,
        debug_train_only=False,
        debug_rollout_only=False,
        ci_test=False,
        start_rollout_id=0,
        wandb_always_use_train_step=False,
    )
    coord = raiden.UpdateWeightTpuSync.create_coordinator(args)
    proto = raiden.UpdateWeightTpuSync(args)

    def _run_update(weight_version, export_dir=None, kv_offloaded_cell_ids=frozenset()):
        proto.begin_sync(weight_version, lambda **_kw: iter(()))
        proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
        proto.after_base_weights()
        return True

    class _Updater:
        protocol = proto

        @staticmethod
        def reconnect_if_needed(info):
            proto.connect(
                info.rollout_engines,
                info.engine_gpu_counts,
                info.engine_gpu_offsets,
                info.engine_cell_ids,
                None,
                None,
                "target",
            )

        update_weights = staticmethod(_run_update)
        wait_pending_sync = staticmethod(proto.wait_pending_sync)
        complete_coordinated_sync = staticmethod(proto.complete_coordinated_sync)

        @staticmethod
        def verify_engine_version(*_a, **_kw):
            return None

        @property
        def has_pending_sync(self) -> bool:
            return proto.has_pending_sync

    updater = _Updater()

    actor = object.__new__(TorchNativeTrainRayActor)
    actor.args = args
    actor.weight_updater = updater
    actor._published_weight_version = 0
    actor._pending_verify_version = None
    actor._pending_update = None
    actor._pending_update_error = None

    class _AsyncActor:
        async def update_weights(self, *, info, rollout_id, export_dir):
            return actor.update_weights(info, f"upd-{rollout_id}", rollout_id, export_dir)

        async def wait_pending_weight_update(self, *, publish_result=None):
            return actor.wait_pending_weight_update(publish_result=publish_result)

    events: list[tuple] = []
    info = UpdatableEngines([_FakeEngine("c0", events)], [1], [0], ["c0"], {"c0": "h0"})
    versions: list[int] = []
    aborts = 0

    class _Inf:
        async def start_update_weights(self, *, model_id=None):
            return info

        async def end_update_weights(self, **_kw):
            return []

        async def abort_update_weights(self):
            nonlocal aborts
            aborts += 1

    class _RolloutExec:
        async def set_weight_version(self, version, *, trainer_model_id=None):
            versions.append(version)

    async def _scenario():
        # 1. Cold sync settles inline even with allow_overlap=True.
        assert (
            await start_update_weights(args, _AsyncActor(), _RolloutExec(), _Inf(), rollout_id=0, coordinator=coord, allow_overlap=True)
            is None
        )
        assert versions == [1] and actor._published_weight_version == 1 and proto._weights_bound is False
        assert proto.pop_metrics() == {}

        # 2. Warm sync returns PendingWeightUpdate (skip_d2h=True, transfer_first) and commits on settle().
        pending = await start_update_weights(
            args, _AsyncActor(), _RolloutExec(), _Inf(), rollout_id=1, coordinator=coord, allow_overlap=True
        )
        assert isinstance(pending, PendingWeightUpdate)
        assert state["synchronizers"][-1].d2h_calls == 1
        assert proto._weights_bound is False
        assert proto.pop_metrics() == {}
        first = await pending.settle()
        assert first["tpu_sync/exposed_s"] >= 0
        assert first["tpu_sync/d2h_net_s"] >= 0
        assert versions == [1, 2] and actor._published_weight_version == 2

        # A miss settles the next update before another train() can drain metrics.
        following = await start_update_weights(
            args, _AsyncActor(), _RolloutExec(), _Inf(), rollout_id=2, coordinator=coord, allow_overlap=True
        )
        second = await following.settle()
        assert second.keys() == first.keys() and second is not first
        assert proto.pop_metrics() == {}

        # A failed sender RPC cannot prove peer senders stopped reading the cold sync's buffers.
        state["transfer_error"] = transfer_error("sender RPC failed")
        with pytest.raises(transfer_error):
            await start_update_weights(
                args, _AsyncActor(), _RolloutExec(), _Inf(), rollout_id=3, coordinator=coord, allow_overlap=False
            )
        assert len(state["started_transfers"]) == 4
        assert not coord.in_flight
        assert coord.poisoned is True
        assert proto._poisoned is True
        assert proto._weights_bound is True
        assert versions == [1, 2, 3] and actor._published_weight_version == 3 and aborts == 1

    try:
        asyncio.run(_scenario())
    finally:
        coord.close()


def test_coordinator_close_ordering_and_in_flight_nonblocking(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_miles_coordinator()
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod

    state = _install_fake_tpu_sync(
        monkeypatch, registered=[("trainer", "0", "weights"), ("engine-c0", "0", "weights")]
    )
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))

    # Clean close runs controller.stop() on the single worker thread before returning.
    coord = rc_mod.RaidenCoordinator(_coord_args())
    _ = coord.controller_address
    caller_thread = threading.current_thread()
    stop_threads: list[threading.Thread] = []
    orig_stop = coord._controller.stop
    monkeypatch.setattr(
        coord._controller, "stop", lambda: (stop_threads.append(threading.current_thread()), orig_stop())[-1]
    )
    coord.close()
    assert len(stop_threads) == 1 and stop_threads[0] is not caller_thread

    # Poisoned/in-flight close returns promptly without racing server.stop() against a
    # blocked start_transfer(); stop runs on the worker thread once start_transfer() exits.
    ctrl_cls = raiden_controller.controller_module().RaidenController
    orig_start = ctrl_cls.start_transfer
    started = threading.Event()
    release = threading.Event()
    order: list[str] = []

    def _blocked_start(self, **kwargs):
        started.set()
        release.wait(timeout=5.0)
        order.append("start_transfer_exit")
        return orig_start(self, **kwargs)

    monkeypatch.setattr(ctrl_cls, "start_transfer", _blocked_start)
    coord2 = rc_mod.RaidenCoordinator(_coord_args())
    info = UpdatableEngines([_FakeEngine("c0", [])], [1], [0], ["c0"], {"c0": "h0"})
    payload = {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

    async def _scenario() -> None:
        stopped_before = state["stopped"]
        _ = coord2.controller_address
        orig_stop2 = coord2._controller.stop
        stopped_ev = threading.Event()
        monkeypatch.setattr(
            coord2._controller,
            "stop",
            lambda: (order.append("controller_stop"), orig_stop2(), stopped_ev.set())[-1],
        )
        with pytest.raises(TimeoutError):
            await coord2.publish(info, payload, weight_version=1, timeout_s=0.3)
        assert started.is_set() and coord2.in_flight and coord2.poisoned
        t0 = time.monotonic()
        coord2.close()
        assert time.monotonic() - t0 < 1.0
        assert state["stopped"] == stopped_before
        release.set()
        await asyncio.to_thread(stopped_ev.wait, 2.0)
        assert stopped_ev.is_set()
        assert state["stopped"] == stopped_before + 1
        assert order == ["start_transfer_exit", "controller_stop"]

    asyncio.run(_scenario())


def test_coordinated_unbind_error_clears_pending_and_d2h_excludes_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    miles_proto = _require_miles_coordinator()
    from tpu_weight_sync.integrations.miles import raiden

    state = _install_fake_tpu_sync(monkeypatch, registered=[("trainer", "0", "weights")])
    monkeypatch.setattr(raiden.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(raiden.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(raiden, "agree_on_failure_context", lambda **_kw: nullcontext())
    monkeypatch.setattr(raiden, "get_gloo_group", lambda: None)
    monkeypatch.setattr(raiden.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(raiden.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.2"))
    monkeypatch.setattr(
        raiden,
        "gather_and_validate_manifest",
        lambda local_weights, **_kw: (
            {n: list(t.shape) for n, t, _ in local_weights},
            {n: str(t.dtype).removeprefix("torch.") for n, t, _ in local_weights},
        ),
    )

    proto = raiden.UpdateWeightTpuSync(
        _coord_args(tpu_sync_return_after_d2h=True, pause_generation_mode="retract")
    )
    proto.connect([], [], [], [], None, None, "target")
    seen_flags: list[bool] = []
    clock = [0.0]

    def _fake_all_ranks(flag: bool) -> bool:
        seen_flags.append(flag)
        clock[0] += 10.0
        return flag

    def _fake_d2h(ws) -> None:
        clock[0] += 2.0
        ws.d2h_calls += 1

    monkeypatch.setattr(raiden, "_all_ranks_true", _fake_all_ranks)
    monkeypatch.setattr(raiden, "_run_d2h", _fake_d2h)
    monkeypatch.setattr(raiden.time, "perf_counter", lambda: clock[0])

    # Cold sync with d2h_and_unbind=False still enters _all_ranks_true(False).
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": False})
    proto.begin_sync(1, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert seen_flags == [False]
    assert proto.pop_pending_publish_payload()["skip_d2h"] is False
    proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.FAILED)
    )

    # Warm sync measures d2h_s without the 10s spent inside _all_ranks_true.
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": True})
    proto.begin_sync(2, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    assert seen_flags == [False, True]
    assert proto.pop_pending_publish_payload()["skip_d2h"] is True
    metrics = proto.complete_coordinated_sync(
        miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.SUCCEEDED)
    )
    assert metrics["tpu_sync/bind_s"] == pytest.approx(10.0)
    assert metrics["tpu_sync/d2h_s"] == pytest.approx(2.0)

    # Exception in _unbind_weights() still clears has_pending_sync.
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": False})
    proto.begin_sync(3, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    proto.after_base_weights()
    ws = state["synchronizers"][-1]
    monkeypatch.setattr(ws, "unbind_weights", lambda: (_ for _ in ()).throw(RuntimeError("unbind boom")))
    with pytest.raises(RuntimeError, match="unbind boom"):
        proto.complete_coordinated_sync(
            miles_proto.WeightUpdatePublishResult(status=miles_proto.WeightUpdatePublishStatus.FAILED)
        )
    assert proto.has_pending_sync is False


def test_transfer_deducts_start_transfer_elapsed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_tpu_sync(
        monkeypatch, registered=[("trainer", "0", "weights"), ("engine-c0", "0", "weights")]
    )
    ctrl = raiden_controller.RaidenTransferController(bind_ip="127.0.0.1")
    clock = [10.0]
    seen_timeouts: list[float] = []
    orig_start = ctrl._controller.start_transfer

    def _slow_start(**kwargs):
        clock[0] += 0.6
        return orig_start(**kwargs)

    orig_wait_for = raiden_controller.asyncio.wait_for

    def _spy_wait_for(aw, timeout):
        seen_timeouts.append(timeout)
        return orig_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(ctrl._controller, "start_transfer", _slow_start)
    monkeypatch.setattr(raiden_controller.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(raiden_controller.asyncio, "wait_for", _spy_wait_for)
    try:
        ctrl.transfer(
            src_ranks=1, dst_units_by_cell={"c0": 1}, sync_uuid=1, parallelism=1, group_size=1, timeout_s=1.0
        )
        assert seen_timeouts == [pytest.approx(0.4)]

        with pytest.raises(TimeoutError, match="start_transfer exceeded"):
            ctrl.transfer(
                src_ranks=1,
                dst_units_by_cell={"c0": 1},
                sync_uuid=2,
                parallelism=1,
                group_size=1,
                timeout_s=0.5,
            )
    finally:
        ctrl.stop()


def test_close_propagates_or_logs_stop_errors_and_exits_process_when_wedged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _require_miles_coordinator()
    from miles.ray.rollout.inference_controller import UpdatableEngines

    from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod

    _install_fake_tpu_sync(
        monkeypatch, registered=[("trainer", "0", "weights"), ("engine-c0", "0", "weights")]
    )
    monkeypatch.setattr(rc_mod.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.1"))

    # Unused coordinator spawns no worker thread.
    unused = rc_mod.RaidenCoordinator(_coord_args())
    unused.close()
    assert unused._worker is None

    # Clean close propagates controller.stop() exceptions.
    coord = rc_mod.RaidenCoordinator(_coord_args())
    _ = coord.controller_address
    monkeypatch.setattr(coord._controller, "stop", lambda: (_ for _ in ()).throw(RuntimeError("stop boom")))
    with pytest.raises(RuntimeError, match="stop boom"):
        coord.close()

    # Poisoned/in-flight close returns without raising and logs controller.stop() failure once unblocked.
    ctrl_cls = raiden_controller.controller_module().RaidenController
    orig_start = ctrl_cls.start_transfer
    started = threading.Event()
    release = threading.Event()
    logged = threading.Event()

    def _blocked_start(self, **kwargs):
        started.set()
        release.wait(timeout=5.0)
        return orig_start(self, **kwargs)

    monkeypatch.setattr(ctrl_cls, "start_transfer", _blocked_start)
    coord2 = rc_mod.RaidenCoordinator(_coord_args())
    _ = coord2.controller_address

    def _failing_stop():
        try:
            raise RuntimeError("teardown stop boom")
        finally:
            logged.set()

    monkeypatch.setattr(coord2._controller, "stop", _failing_stop)
    info = UpdatableEngines([_FakeEngine("c0", [])], [1], [0], ["c0"], {"c0": "h0"})
    payload = {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

    async def _scenario() -> None:
        with pytest.raises(TimeoutError):
            await coord2.publish(info, payload, weight_version=1, timeout_s=0.2)
        assert started.is_set()
        coord2.close()
        release.set()
        await asyncio.to_thread(logged.wait, 2.0)
        assert coord2._worker is not None
        await asyncio.to_thread(coord2._worker.join, 2.0)

    with caplog.at_level("ERROR", logger=rc_mod.__name__):
        asyncio.run(_scenario())
    assert "teardown stop boom" in caplog.text

    # Independent subprocess: a publish worker wedged for 20s must not delay interpreter exit after close().
    script = """
import asyncio, sys, threading, time, types
from argparse import Namespace
tpu_sync_pkg = types.ModuleType("tpu_sync"); tpu_sync_pkg.__path__ = []
rpc_pkg = types.ModuleType("tpu_sync.rpc"); rpc_pkg.__path__ = []
api_pkg = types.ModuleType("tpu_sync.api"); api_pkg.__path__ = []
common_mod = types.ModuleType("tpu_sync.api.common")
common_mod.RaidenId = lambda **kw: kw
rc_api = types.ModuleType("tpu_sync.rpc.raiden_controller")
rc_api.RaidenMemoryType = types.SimpleNamespace(DRAM="DRAM")
class _Ctrl:
    def __init__(self, port=0): pass
    def get_registered_units(self): return []
    def start_transfer(self, **kw): time.sleep(20.0)
class _Srv:
    def __init__(self, c): pass
    def start(self): return 41234
    def stop(self): pass
rc_api.RaidenController = _Ctrl
rc_api.RaidenControllerServer = _Srv
for k, v in [("tpu_sync", tpu_sync_pkg), ("tpu_sync.rpc", rpc_pkg), ("tpu_sync.api", api_pkg),
             ("tpu_sync.api.common", common_mod), ("tpu_sync.rpc.raiden_controller", rc_api)]:
    sys.modules[k] = v
from tpu_weight_sync.integrations.miles import raiden_coordinator as rc_mod
rc_mod.NodeProbeMixin._get_node_ip = staticmethod(lambda: "127.0.0.1")
args = Namespace(tpu_sync_parallelism=1, tpu_sync_group_size=1, tpu_sync_registration_timeout=1.0,
                 tpu_sync_release_staging_hbm=True, tpu_sync_return_after_d2h=False,
                 update_weight_engine_request_timeout=1.0, update_weights_timeout=0.2,
                 enable_mtp_training=False, ft_components=[], pause_generation_mode="retract")
coord = rc_mod.RaidenCoordinator(args)
started = threading.Event()
def _wedged(*a, **kw):
    started.set()
    time.sleep(20.0)
coord._publish_sync = _wedged
async def main():
    try:
        payload = {"manifest": [], "num_trainer_ranks": 1, "skip_d2h": False}
        await coord.publish(None, payload, weight_version=1, timeout_s=0.1)
    except TimeoutError:
        pass
    assert started.is_set() and coord.in_flight and coord.poisoned
    coord.close()
asyncio.run(main())
print(f"EXIT_MARK {time.time():.6f}", flush=True)
"""
    res = subprocess.run(
        [sys.executable, "-c", script], env=os.environ.copy(), capture_output=True, text=True, timeout=25
    )
    after = time.time()
    assert res.returncode == 0, res.stderr
    marks = [ln for ln in res.stdout.splitlines() if ln.startswith("EXIT_MARK ")]
    assert len(marks) == 1, res.stdout
    exit_delay = after - float(marks[0].split()[1])
    assert exit_delay < 2.0, f"subprocess hung on exit after close(): {exit_delay:.2f}s"


def test_sync_accelerator_runs_inside_agree_on_failure_context(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_miles_coordinator()
    from tpu_weight_sync.integrations.miles import raiden

    _install_fake_tpu_sync(monkeypatch, registered=[("trainer", "0", "weights")])
    monkeypatch.setattr(raiden.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(raiden.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(raiden, "get_gloo_group", lambda: None)
    monkeypatch.setattr(raiden.current_platform, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(raiden.NodeProbeMixin, "_get_node_ip", staticmethod(lambda: "10.0.0.2"))

    active_contexts: list[str] = []
    sync_seen_contexts: list[str] = []

    @contextmanager
    def _track_ctx(*, context: str):
        active_contexts.append(context)
        try:
            yield
        finally:
            active_contexts.pop()

    def _boom_sync() -> None:
        sync_seen_contexts.extend(active_contexts)
        raise RuntimeError("device sync failed")

    monkeypatch.setattr(raiden, "agree_on_failure_context", _track_ctx)
    monkeypatch.setattr(raiden, "_sync_accelerator", _boom_sync)

    proto = raiden.UpdateWeightTpuSync(_coord_args())
    proto.connect([], [], [], [], None, None, "target")
    proto.set_attempt_context({"controller_address": "10.0.0.1:9000", "d2h_and_unbind": False})
    proto.begin_sync(1, lambda **_kw: iter(()))
    proto.send_bucket([("w", torch.ones(2, 2, dtype=torch.bfloat16))])
    with pytest.raises(RuntimeError, match="device sync failed"):
        proto.after_base_weights()
    assert sync_seen_contexts == ["[tpu-sync] sync accelerator"]
    assert proto.has_pending_sync is False
