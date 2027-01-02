"""Exercise the pre-install batch all-gather agreement with two actual Gloo processes."""

import os
import socket
from datetime import timedelta
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed

from tpu_weight_sync._tp_agree import agree_across_tp  # noqa: E402
from tpu_weight_sync.delta import Receiver, ReceiveSpec, v1  # noqa: E402


def agree(group, *, tp_size, local_error, state, **kwargs):
    peers = [None] * tp_size
    dist.all_gather_object(peers, (state, str(local_error) if local_error else None), group=group)
    if local_error is not None:
        assert all(error == str(local_error) for _, error in peers), peers
        raise local_error
    assert all(error is None for _, error in peers), peers
    return [value for value, _ in peers]


def worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30)
    )
    try:
        os.environ["TPU_DELTA_BATCH_AG"] = str(rank)
        key = v1.WireKey(bytes(range(16)), v1.FULL_BASE, 1)
        stream = key.stream_id.hex()
        rx = Receiver(
            device=torch.device("cpu"),
            specs={"w": ReceiveSpec("w", [8], [4], torch.bfloat16, gather_on_tp=True)},
            controller_address="127.0.0.1:1",
            job_name="gloo",
            stream_id=stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            tp_size=2,
            tp_rank=rank,
            tp_shard_non_expert=True,
            tp_device_group=dist.group.WORLD,
            tp_cpu_group=dist.group.WORLD,
            agree_across_tp=agree,
        )
        try:
            rx.begin_receive(
                stream_id=stream, base_version=key.base, target_version=1, is_full=True, expected_senders=[0]
            )
            host, port = rx.data_addr.rsplit(":", 1)
            shard = v1.Shard("w", "bfloat16", (8,))
            with socket.create_connection((host, int(port)), timeout=10) as conn:
                conn.sendall(b"".join(v1.pack_shard(key, shard, v1.Raw(memoryview(bytes(8))))))
                conn.sendall(b"".join(v1.pack_done(key, sender=0, count=1)))
                with patch.object(
                    rx, "_gather_chunk", side_effect=AssertionError("unexpected gather")
                ) as gather:
                    with pytest.raises(ValueError, match="TP ranks disagreed on batch all-gather"):
                        rx.install(stream_id=stream, target_version=1, timeout_s=10)
                    gather.assert_not_called()
                assert rx.committed_version is None
        finally:
            rx.shutdown()
    finally:
        dist.destroy_process_group()


def test_divergent_batch_all_gather_stops_both_ranks(tmp_path):
    torch.multiprocessing.spawn(worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


class _Installer:
    """``begin_unit`` of unit 1 fails on rank 0 only; rank 1 is already heading into that unit's gather."""

    stale_units = ()

    def __init__(self, rank):
        self.rank = rank
        self.events = []

    def begin_unit(self, unit):
        if self.rank == 0 and unit == 1:
            raise RuntimeError("restore of unit 1 failed")
        self.events.append(("begin", unit))

    def end_unit(self, unit):
        self.events.append(("end", unit))


def layered_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30)
    )
    try:
        key = v1.WireKey(bytes(range(16)), v1.FULL_BASE, 1)
        stream = key.stream_id.hex()
        names = ["model.layers.0.w", "model.layers.1.w", "model.layers.2.w"]
        rx = Receiver(
            device=torch.device("cpu"),
            specs={n: ReceiveSpec(n, [8], [4], torch.bfloat16, gather_on_tp=True) for n in names},
            controller_address="127.0.0.1:1",
            job_name="gloo",
            stream_id=stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            tp_size=2,
            tp_rank=rank,
            tp_shard_non_expert=True,
            tp_device_group=dist.group.WORLD,
            tp_cpu_group=dist.group.WORLD,
            agree_across_tp=agree_or_peer_error,
            reload_mode="layered",
        )
        try:
            rx.begin_receive(
                stream_id=stream, base_version=key.base, target_version=1, is_full=True, expected_senders=[0]
            )
            host, port = rx.data_addr.rsplit(":", 1)
            with socket.create_connection((host, int(port)), timeout=10) as conn:
                for n in names:
                    shard = v1.Shard(n, "bfloat16", (8,))
                    conn.sendall(
                        b"".join(v1.pack_shard(key, shard, v1.Raw(memoryview(bytes([rank + 1]) * 8))))
                    )
                conn.sendall(b"".join(v1.pack_done(key, sender=0, count=len(names))))
            installer = _Installer(rank)
            loaded = []
            # Without the stand-in agreement, rank 1 would wait in the all-gather of unit 1
            # while rank 0 waits in the commit agreement: a hang, not an error.
            with pytest.raises(RuntimeError, match="restore of unit 1 failed|peer TP rank"):
                rx.install(
                    stream_id=stream,
                    target_version=1,
                    timeout_s=10,
                    load_chunk=loaded.append,
                    unit_installer=installer,
                )
            # Rank 1 restored unit 1 and was heading into its all-gather when rank 0's failure arrived.
            assert installer.events == [("begin", 0), ("end", 0)] + ([("begin", 1)] if rank == 1 else [])
            assert [name for chunk in loaded for name, _ in chunk] == ["model.layers.0.w"]
            assert torch.equal(
                loaded[0][0][1].view(torch.uint8), torch.tensor([1] * 8 + [2] * 8, dtype=torch.uint8)
            )
            assert rx.committed_version is None
        finally:
            rx.shutdown()
    finally:
        dist.destroy_process_group()


def agree_or_peer_error(group, *, tp_size, tp_rank, local_error, action, state=None):
    """The production agreement: deliver one rank's failure to its peers."""
    return agree_across_tp(
        group, tp_size=tp_size, tp_rank=tp_rank, local_error=local_error, action=action, state=state
    )


def test_layered_restore_failure_on_one_rank_stops_both_ranks(tmp_path):
    torch.multiprocessing.spawn(layered_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
