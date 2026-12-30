"""CPU regressions for install routing and the pre-collective handshake."""

import uuid
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Receiver, ReceiveSpec  # noqa: E402
from tpu_weight_sync.delta import _compat as wire  # noqa: E402


@contextmanager
def _receiver(stream, *, agree=None, registered=False):
    specs = {
        key: ReceiveSpec(key, [8] if agree else [4], [4], torch.bfloat16, gather_on_tp=bool(agree))
        for key in ("a", "b", "c")
    }
    rx = Receiver(
        device=torch.device("cpu"),
        specs=specs,
        controller_address="127.0.0.1:1",
        job_name="test",
        stream_id=stream,
        bind_ip="127.0.0.1",
        register_with_controller=registered,
        register_endpoint=Mock(),
        tp_size=2 if agree else 1,
        tp_shard_non_expert=bool(agree),
        tp_cpu_group=object() if agree else None,
        tp_device_group=object() if agree else None,
        agree_across_tp=agree,
    )
    try:
        yield rx
    finally:
        rx.shutdown()


def _stage(rx, stream, keys, version=1):
    rx.begin_receive(
        stream_id=stream,
        base_version=wire.FULL_BASE_VERSION if version == 1 else version - 1,
        target_version=version,
        is_full=version == 1,
        expected_senders=[0],
    )
    for key in keys:
        body = bytes([version]) * 8
        meta = {
            "name": key,
            "dtype": "bfloat16",
            "global_shape": rx.specs[key].global_shape,
            "slice": None,
            "encoding": wire.ENCODING_FULL_RAW,
            "adler32": wire.adler32_u32(body),
        }
        rx._apply_shard(rx._active_sync, memoryview(wire.encode_shard_payload(meta, body)))
    rx._record_sender_done(rx._active_sync, memoryview(wire.SYNC_DONE_STRUCT.pack(0, len(keys))))


@pytest.mark.parametrize("dirty", ["ab", "a", "ac", "abc"])
@pytest.mark.parametrize("chunked", [False, True])
def test_mode_two_installs_every_dirty_tensor(monkeypatch, dirty, chunked):
    stream = uuid.uuid4().hex
    with _receiver(stream) as rx:
        _stage(rx, stream, "abc")
        rx.install(stream_id=stream, target_version=1)
        _stage(rx, stream, dirty, version=2)
        monkeypatch.setattr(rx, "_raw_h2d_mode", 2)
        monkeypatch.setattr(rx, "_ws", Mock())
        monkeypatch.setattr(rx, "_ws_names", ["a", "b"])
        monkeypatch.setattr(rx, "_ws_name_set", {"a", "b"})
        monkeypatch.setattr(rx, "_ws_total_bytes", 16)
        transfer = Mock(return_value=[(key, rx._mirror[key].clone()) for key in "ab"])
        monkeypatch.setattr(rx, "_ws_h2d_all", transfer)
        seen = []
        final = rx.install(
            stream_id=stream,
            target_version=2,
            load_chunk=seen.extend if chunked else None,
            h2d_chunk_bytes=16,
        )
        seen.extend(final)
        assert sorted(key for key, _ in seen) == sorted(dirty)
        assert all(torch.all(value.view(torch.uint8) == 2) for _, value in seen)
        assert transfer.call_count == int("b" in dirty)
        assert rx.committed_version == 2


@pytest.mark.parametrize("mismatch", ["batch", "layout"])
def test_gather_disagreement_precedes_device_work(monkeypatch, mismatch):
    def agree(group, *, action, state, local_error, **kwargs):
        if local_error is not None:
            raise local_error
        if action != "tpu_delta.install":
            return [state, state]
        peer = list(state)
        if mismatch == "batch":
            peer[4] = not state[4]
        else:
            peer[5] = b"other gathered shapes"
        return [state, tuple(peer)]

    stream = uuid.uuid4().hex
    with _receiver(stream, agree=agree) as rx:
        _stage(rx, stream, "abc")
        device_work = Mock(side_effect=AssertionError("unexpected device gather"))
        monkeypatch.setattr(rx, "_gather_chunk", device_work)
        with pytest.raises(ValueError, match="TP ranks disagreed"):
            rx.install(stream_id=stream, target_version=1)
        device_work.assert_not_called()
        assert rx.committed_version is None


def test_stale_install_cannot_consume_reused_version():
    stream = uuid.uuid4()
    with _receiver(stream.hex) as rx:
        _stage(rx, stream.hex, "abc")
        with pytest.raises(TypeError, match="stream_id"):
            rx.install(target_version=1)
        with pytest.raises(ValueError, match="stream_id mismatch"):
            rx.install(stream_id=uuid.uuid4().hex, target_version=1)
        assert rx.committed_version is None
        assert len(rx.install(stream_id=str(stream).upper(), target_version=1)) == 3


def test_registered_begin_rejects_retired_stream_and_aborted_target():
    stream = uuid.uuid4()
    with _receiver(str(stream).upper(), registered=True) as rx:
        with pytest.raises(ValueError, match="stream mismatch"):
            _stage(rx, uuid.uuid4().hex, "abc")
        _stage(rx, stream.hex, "abc")
        rx.abort_receive(target_version=1)
        with pytest.raises(ValueError, match="target_version must advance"):
            _stage(rx, stream.hex, "abc")


@pytest.mark.parametrize("registered", [False, True])
def test_target_fence_survives_invalidation(registered):
    stream = uuid.uuid4().hex
    with _receiver(stream, registered=registered) as rx:
        _stage(rx, stream, "abc")
        rx.install(stream_id=stream, target_version=1)
        _stage(rx, stream, "a", version=2)
        rx.install(stream_id=stream, target_version=2)
        with pytest.raises(ValueError, match="target_version must advance"):
            rx.begin_receive(
                stream_id=stream, base_version=2, target_version=2, is_full=False, expected_senders=[0]
            )
        rx.invalidate()
        with pytest.raises(ValueError, match="target_version must advance"):
            _stage(rx, stream, "abc")
        if not registered:
            replacement = uuid.uuid4().hex
            _stage(rx, replacement, "abc")
            assert len(rx.install(stream_id=replacement, target_version=1)) == 3


def test_mode_three_enables_batch_transfer_for_gather_on_tp(monkeypatch):
    from tpu_weight_sync.delta import receiver as rx_mod

    stream = uuid.uuid4().hex
    with _receiver(stream, agree=lambda *_a, **_kw: []) as rx:
        specs = {
            "local": ReceiveSpec("local", [4, 4], [4, 4], torch.bfloat16, gather_on_tp=False),
            "gathered": ReceiveSpec("gathered", [8, 4], [4, 4], torch.bfloat16, gather_on_tp=True),
        }
        rx._specs = specs
        rx._raw_h2d_mode = 3
        monkeypatch.setattr(rx, "_selftest_ws3d", lambda *_a, **_kw: None)
        monkeypatch.setattr(rx, "_selftest_batch_transfer", lambda *_a, **_kw: None)
        monkeypatch.setattr(rx, "_query_phys_words", lambda n: n)
        fake_bt = Mock()
        fake_ws_cls = Mock()
        fake_ws = fake_ws_cls.return_value
        fake_ws.get_host_buffer.side_effect = lambda *_a: torch.zeros(32, dtype=torch.uint8)
        fake_ws_mod = type("_M", (), {"WeightSynchronizer": fake_ws_cls})
        fake_bt_pkg = type("_P", (), {"batch_transfer": fake_bt})
        monkeypatch.setitem(__import__("sys").modules, "tpu_sync", type("_P", (), {}))
        monkeypatch.setitem(__import__("sys").modules, "tpu_sync.api", type("_P", (), {}))
        monkeypatch.setitem(__import__("sys").modules, "tpu_sync.api.torch", type("_P", (), {}))
        monkeypatch.setitem(
            __import__("sys").modules,
            "tpu_sync.api.torch.weight_synchronizer",
            fake_ws_mod,
        )
        monkeypatch.setitem(__import__("sys").modules, "torch_tpu", type("_P", (), {}))
        monkeypatch.setitem(__import__("sys").modules, "torch_tpu._internal", fake_bt_pkg)
        monkeypatch.setitem(
            __import__("sys").modules,
            "torch_tpu._internal.batch_transfer",
            fake_bt,
        )
        mirrors = rx._init_ws3d_mirrors(["local", "gathered"], use_pinned=False)
        assert rx._raw_h2d_mode == 3
        assert rx._batch_transfer is fake_bt
        assert "gathered" in rx._mirror_raw
        assert "local" in rx._ws_name_set
        assert set(mirrors) == {"local", "gathered"}
        assert rx_mod._is_raw_eligible(specs["gathered"])
        fake_ws.shutdown.assert_not_called()
        for chunk in rx._ws_chunks:
            chunk.ws.shutdown()
        rx._ws_chunks.clear()


def test_crc32c_known_vector_and_receiver_negotiation():
    if not wire.has_crc32c():
        pytest.skip("native C codec unavailable")
    # Standard RFC 3720 / iSCSI Castagnoli check vector.
    assert wire.crc32c_u32(b"123456789") == 0xE3069283
    assert wire.crc32c_u32(b"") == 0
    stream = uuid.uuid4().hex
    with _receiver(stream) as rx:
        rx.begin_receive(
            stream_id=stream,
            base_version=wire.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        for key in "abc":
            body = bytes([7]) * 8
            meta = {
                "name": key,
                "dtype": "bfloat16",
                "global_shape": rx.specs[key].global_shape,
                "slice": None,
                "encoding": wire.ENCODING_FULL_RAW,
                "crc32c": wire.crc32c_u32(body),
            }
            rx._apply_shard(rx._active_sync, memoryview(wire.encode_shard_payload(meta, body)))
        rx._record_sender_done(rx._active_sync, memoryview(wire.SYNC_DONE_STRUCT.pack(0, 3)))
        out = rx.install(stream_id=stream, target_version=1)
        assert sorted(k for k, _ in out) == ["a", "b", "c"]
        assert all(torch.all(v.view(torch.uint8) == 7) for _, v in out)
        # Verify corruption is rejected loudly.
        rx.begin_receive(
            stream_id=stream,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0],
        )
        bad_meta = {
            "name": "a",
            "dtype": "bfloat16",
            "global_shape": rx.specs["a"].global_shape,
            "slice": None,
            "encoding": wire.ENCODING_FULL_RAW,
            "crc32c": (wire.crc32c_u32(bytes([8]) * 8) ^ 1) & 0xFFFFFFFF,
        }
        with pytest.raises(ValueError, match="crc32c checksum mismatch"):
            rx._apply_shard(rx._active_sync, memoryview(wire.encode_shard_payload(bad_meta, bytes([8]) * 8)))
