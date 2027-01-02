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


class _RecordingInstaller:
    """Records begin/end calls; ``fail_on`` makes ``begin_unit`` of that unit raise."""

    def __init__(self, *, stale_units=(), fail_on=None):
        self.stale_units = tuple(stale_units)
        self.events = []
        self.fail_on = fail_on

    def begin_unit(self, unit):
        if unit == self.fail_on:
            raise RuntimeError(f"restore of unit {unit} failed")
        self.events.append(("begin", unit))

    def end_unit(self, unit):
        self.events.append(("end", unit))


def _layered_receiver(stream, *, agree=None, reload_mode="layered"):
    # Two tensors per layer: a dirty tensor must pull its whole layer, not only itself.
    names = [f"model.layers.{i}.{p}" for i in range(3) for p in ("a", "b")] + ["lm_head"]
    specs = {
        key: ReceiveSpec(key, [8] if agree else [4], [4], torch.bfloat16, gather_on_tp=bool(agree))
        for key in names
    }
    return Receiver(
        device=torch.device("cpu"),
        specs=specs,
        controller_address="127.0.0.1:1",
        job_name="test",
        stream_id=stream,
        bind_ip="127.0.0.1",
        register_with_controller=False,
        register_endpoint=Mock(),
        tp_size=2 if agree else 1,
        tp_shard_non_expert=bool(agree),
        tp_cpu_group=object() if agree else None,
        tp_device_group=object() if agree else None,
        agree_across_tp=agree,
        reload_mode=reload_mode,
    )


def _layered_install(rx, stream, version, installer, h2d_chunk_bytes=1 << 20):
    chunks = []
    final = rx.install(
        stream_id=stream,
        target_version=version,
        load_chunk=chunks.append,
        h2d_chunk_bytes=h2d_chunk_bytes,
        unit_installer=installer,
    )
    return chunks, final


@pytest.mark.parametrize("h2d_chunk_bytes", [1 << 20, 8])
def test_layered_install_reloads_whole_units_and_leaves_the_last_begun(h2d_chunk_bytes):
    stream = uuid.uuid4().hex
    rx = _layered_receiver(stream)
    try:
        _stage(rx, stream, list(rx.specs))
        installer = _RecordingInstaller()
        chunks, final = _layered_install(rx, stream, 1, installer, h2d_chunk_bytes)
        loaded = [name for chunk in chunks for name, _ in chunk]
        # Non-layer unit first, then layer by layer; the last chunk is returned, its unit stays begun.
        assert loaded + [name for name, _ in final] == ["lm_head"] + [
            f"model.layers.{i}.{p}" for i in range(3) for p in ("a", "b")
        ]
        assert installer.events == [
            ("begin", -1),
            ("end", -1),
            ("begin", 0),
            ("end", 0),
            ("begin", 1),
            ("end", 1),
            ("begin", 2),
        ]
        if h2d_chunk_bytes == 8:
            # One tensor per chunk, yet a unit is ended only after both of its tensors.
            assert [sorted(name for name, _ in chunk) for chunk in chunks][1:3] == [
                ["model.layers.0.a"],
                ["model.layers.0.b"],
            ]
        assert rx.committed_version == 1

        # A delta dirty on one tensor of layer 1 reloads both tensors of layer 1 and nothing else.
        _stage(rx, stream, ["model.layers.1.b"], version=2)
        installer = _RecordingInstaller()
        chunks, final = _layered_install(rx, stream, 2, installer, h2d_chunk_bytes)
        assert installer.events == [("begin", 1)]
        names = sorted(name for chunk in [*chunks, final] for name, _ in chunk)
        assert names == ["model.layers.1.a", "model.layers.1.b"]
        # The clean tensor comes from the mirror at the base version, the dirty one updated.
        assert {
            name: int(value.view(torch.uint8)[0]) for chunk in [*chunks, final] for name, value in chunk
        } == {
            "model.layers.1.a": 1,
            "model.layers.1.b": 2,
        }
        assert rx.committed_version == 2

        # Units an earlier session left begun are reloaded with the dirty ones, from the mirror.
        _stage(rx, stream, ["lm_head"], version=3)
        installer = _RecordingInstaller(stale_units=(2,))
        chunks, final = _layered_install(rx, stream, 3, installer, h2d_chunk_bytes)
        assert installer.events == [("begin", -1), ("end", -1), ("begin", 2)]
        assert sorted(name for name, _ in final)[-1] == "model.layers.2.b"
        assert rx.committed_version == 3
    finally:
        rx.shutdown()


def test_install_mode_must_match_the_registered_reload_mode():
    stream = uuid.uuid4().hex
    register = Mock()
    rx = Receiver(
        device=torch.device("cpu"),
        specs={"w": ReceiveSpec("w", [4], [4], torch.bfloat16)},
        controller_address="127.0.0.1:1",
        job_name="test",
        stream_id=stream,
        bind_ip="127.0.0.1",
        register_endpoint=register,
        reload_mode="layered",
    )
    rx.shutdown()
    # The coordinator admits the receiver by this field (default "direct").
    assert register.call_args.args[1]["reload_mode"] == "layered"
    with pytest.raises(ValueError, match="reload_mode must be one of"):
        _layered_receiver(stream, reload_mode="eager")

    rx = _layered_receiver(stream, reload_mode="direct")
    try:
        _stage(rx, stream, list(rx.specs))
        with pytest.raises(ValueError, match="reload_mode='direct'"):
            _layered_install(rx, stream, 1, _RecordingInstaller())
        assert len(rx.install(stream_id=stream, target_version=1)) == 7
        assert rx.committed_version == 1
    finally:
        rx.shutdown()
    rx = _layered_receiver(stream)
    try:
        _stage(rx, stream, list(rx.specs))
        with pytest.raises(ValueError, match="reload_mode='layered'"):
            rx.install(stream_id=stream, target_version=1)
        assert rx.committed_version is None
    finally:
        rx.shutdown()


def test_a_layered_receiver_refuses_pretiled_experts_before_pacing_the_dma(monkeypatch):
    """The layered install loads units through the model loader, so pretiled experts have no path; the
    refusal comes before the pretiled branch would pace the DMA engine or inspect the targets."""
    raw_transfer = Mock()
    monkeypatch.setattr("tpu_weight_sync.delta.receiver._get_raw_transfer", raw_transfer)
    stream = uuid.uuid4().hex
    with pytest.raises(
        ValueError, match="pretiled_experts=True cannot be combined with reload_mode='layered'"
    ):
        Receiver(
            device=torch.device("cpu"),
            specs={"model.layers.0.a": ReceiveSpec("model.layers.0.a", [4], [4], torch.bfloat16)},
            controller_address="127.0.0.1:1",
            job_name="test",
            stream_id=stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            register_endpoint=Mock(),
            pretiled_experts=True,
            reload_mode="layered",
        )
    raw_transfer.assert_not_called()


def test_raw_h2d_is_inert_for_a_layered_receiver(monkeypatch):
    """A layered install reads the plain mirror, so TPU_DELTA_RAW_H2D=3 must arm no batch-transfer or
    workspace path and allocate no raw mirror; the same receiver registered direct would read the value."""
    monkeypatch.setenv("TPU_DELTA_RAW_H2D", "3")
    stream = uuid.uuid4().hex
    rx = _layered_receiver(stream)
    try:
        assert rx._raw_h2d_mode == 0
        assert rx._batch_transfer is None
        assert rx._ws_chunks == [] and rx._ws_chunk_bytes == 0
        assert rx._mirror_raw == {}
        # The device decision: a pinned (TPU) layered receiver still selects mode 0.
        assert rx._select_raw_h2d_mode(use_pinned=True) == 0
    finally:
        rx.shutdown()
    rx = _layered_receiver(stream, reload_mode="direct")
    try:
        assert rx._select_raw_h2d_mode(use_pinned=True) == 3
    finally:
        rx.shutdown()


def test_layered_install_requires_load_chunk_and_fails_closed_on_a_restore_error():
    stream = uuid.uuid4().hex
    rx = _layered_receiver(stream)
    try:
        _stage(rx, stream, list(rx.specs))
        with pytest.raises(ValueError, match="requires load_chunk"):
            rx.install(stream_id=stream, target_version=1, unit_installer=_RecordingInstaller())
        assert rx.committed_version is None
        # The staged round is still active; the retry fails while restoring layer 1.
        installer = _RecordingInstaller(fail_on=1)
        with pytest.raises(RuntimeError, match="restore of unit 1"):
            _layered_install(rx, stream, 1, installer)
        # Units after the failure are not touched; the mirror is left uncommitted.
        assert installer.events == [("begin", -1), ("end", -1), ("begin", 0), ("end", 0)]
        assert rx.committed_version is None
    finally:
        rx.shutdown()


def test_layered_install_tp_ranks_reload_the_union_of_their_dirty_units(monkeypatch):
    peer_units = [2]
    actions = []

    def agree(group, *, action, state, local_error, **kwargs):
        actions.append(action)
        if local_error is not None:
            raise local_error
        if action == "tpu_delta.install_units":
            return [state, peer_units]
        return [state, state]

    stream = uuid.uuid4().hex
    rx = _layered_receiver(stream, agree=agree)
    try:
        _stage(rx, stream, list(rx.specs))
        gathers = []

        def gather(names, **kwargs):
            gathers.append(list(names))
            return [(name, rx._mirror[name].repeat(2)) for name in names]

        monkeypatch.setattr(rx, "_gather_chunk", gather)
        installer = _RecordingInstaller()
        _layered_install(rx, stream, 1, installer)
        # Dirty on layer 0 here and on layer 2 on the peer: both ranks walk units 0 and 2.
        _stage(rx, stream, ["model.layers.0.a"], version=2)
        actions.clear()
        gathers.clear()
        installer = _RecordingInstaller()
        chunks, final = _layered_install(rx, stream, 2, installer)
        assert installer.events == [("begin", 0), ("end", 0), ("begin", 2)]
        assert gathers == [["model.layers.0.a", "model.layers.0.b"], ["model.layers.2.a", "model.layers.2.b"]]
        # One lockstep agreement per non-final gather chunk, then the commit.
        assert actions == [
            "tpu_delta.install",
            "tpu_delta.install_units",
            "tpu_delta.install_chunk",
            "tpu_delta.install_commit",
        ]
        assert rx.committed_version == 2
    finally:
        rx.shutdown()
