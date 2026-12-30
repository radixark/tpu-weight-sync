"""Adversarial transitions on the control plane, without any TPU hardware."""

import pickle
from contextlib import closing
from dataclasses import FrozenInstanceError

import pytest

from tpu_weight_sync.delta import Coordinator, TransferReceipt
from tpu_weight_sync.delta.coordinator import _RegistrationServer


def test_background_window_rejects_replays_and_unexpected_senders():
    server = _RegistrationServer("127.0.0.1", stream_id="current")
    try:
        ack = {"stream_id": "current", "bg_sync_id": 7, "target_version": 10, "rank": 0, "ok": True}
        with pytest.raises(ValueError, match="stale"):
            server.record_bg_done(ack)
        server.expect_bg_done(7, 10, {0, 1})
        for change in ({"stream_id": "old"}, {"target_version": 9}, {"bg_sync_id": 6}, {"rank": 2}):
            with pytest.raises(ValueError):
                server.record_bg_done(ack | change)
        server.record_bg_done(ack)
        server.record_bg_done(ack)
        with pytest.raises(ValueError, match="conflicting"):
            server.record_bg_done(ack | {"ok": False})
        with pytest.raises(RuntimeError, match="mismatched"):
            server.wait_for_bg_done(7, {0}, timeout_s=1, target_version=10)
        with pytest.raises(TimeoutError):
            server.wait_for_bg_done(7, {0, 1}, timeout_s=0.01, target_version=10)
        server.record_bg_done(ack | {"rank": 1})
        server.wait_for_bg_done(7, {0, 1}, timeout_s=1, target_version=10)
        server.clear_bg_sync(7)
        with pytest.raises(ValueError, match="stale"):
            server.record_bg_done(ack)
    finally:
        server.shutdown()


def test_plan_and_placement_are_bound_to_the_stream():
    requests = []
    capable = False

    def dispatch(handler, payloads):
        request = payloads["replica"]
        requests.append((handler, request))
        if handler == "tpu_delta.init_receiver":
            coordinator.registrar.record(
                {
                    "stream_id": request["stream_id"],
                    "job_name": request["job_name"],
                    "data_addr": "127.0.0.1:9000",
                    "tp_rank": 0,
                    "ep_rank": 0,
                    "tp_size": 1,
                    "ep_size": 1,
                    "stream_install": capable,
                }
            )
        return ["replica"]

    with closing(
        Coordinator(
            bind_ip="127.0.0.1",
            world_size=2,
            engine_tp_sizes={"replica": 1},
            dispatch=dispatch,
            timeout_s=1,
            registration_timeout_s=1,
        )
    ) as coordinator:
        owners = ((0, 2), ((0, True), (1, True)))
        manifest = {"weight_shapes": {"w": [2]}, "weight_dtypes": {"w": "bfloat16"}}
        with pytest.raises(RuntimeError, match="upgrade all peers"):
            coordinator.prepare(**manifest, placement={"w": owners})
        capable = True
        full = coordinator.prepare(**manifest, placement={"w": owners})
        plan = pickle.loads(pickle.dumps(full))
        with pytest.raises(FrozenInstanceError):
            plan.target_version = 3
        plan["endpoints"]["replica"].clear()
        assert plan["endpoints"] == coordinator.endpoints
        coordinator.install(plan)
        assert requests[-1][1]["stream_id"] == plan.stream_id
        assert coordinator.commit(plan) == TransferReceipt(plan.stream_id, 1, ("replica",))
        seen = len(requests)
        with pytest.raises(ValueError, match="placement"):
            coordinator.prepare(**manifest, placement={"w": (owners[0], owners[1][::-1])})
        with pytest.raises(ValueError, match="placement"):
            coordinator.prepare(**manifest)
        assert len(requests) == seen
        coordinator.reset()
        retry = coordinator.prepare(**manifest, placement={"w": owners})
        assert retry.target_version == full.target_version and retry.stream_id != full.stream_id
        with pytest.raises(RuntimeError, match="current uninstalled"):
            coordinator.install(full)
        coordinator.install(retry)
        coordinator.commit(retry)


def test_relay_gated_on_rollout_host_count():
    def _ep(ip, port):
        return {
            "data_addr": f"{ip}:{port}",
            "tp_rank": 0,
            "tp_size": 1,
            "ep_rank": 0,
            "ep_size": 1,
            "tp_shard_non_expert": True,
            "supports_relay": True,
            "stream_install": True,
            "expert_layout": "row_major",
        }

    with closing(
        Coordinator(
            bind_ip="127.0.0.1",
            world_size=1,
            engine_tp_sizes={"c0": 1, "c1": 1},
            dispatch=lambda _h, p: list(p),
            timeout_s=1,
            registration_timeout_s=1,
            trainer_host_count=2,
        )
    ) as coord:
        coord.endpoints = {"c0": [_ep("10.0.0.1", 1000)], "c1": [_ep("10.0.0.2", 1000)]}
        assert coord.can_relay_full(["c0", "c1"]) is False
        coord.endpoints["c2"] = [_ep("10.0.0.3", 1000)]
        assert coord.can_relay_full(["c0", "c1", "c2"]) is True
