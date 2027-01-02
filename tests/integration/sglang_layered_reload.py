"""Layered tpu-delta reload of a quantized SGLang engine on CPU.

Run with an SGLang TPU source checkout (``python/`` and the ``sglang_tpu`` package) on
PYTHONPATH: ``python -m pytest -q tests/integration/sglang_layered_reload.py``. The model
quantizes with a toy channelwise int8 method whose restore and unwritten-weight check are
the real ``sglang_tpu.rl.fp8_reload_state`` ones; the receiver, the loader hooks and the
``tpu_delta.*`` handlers are the production code.
"""

import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sglang.srt.model_loader.loader as loader_module
import torch
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.managers.scheduler_components.weight_updater import PluginWeightUpdateContext
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang_tpu.rl import fp8_reload
from sglang_tpu.rl.fp8_reload_state import (
    queue_reload_sentinel_checks,
    record_reload_shapes,
    restore_reload_params,
)

from tpu_weight_sync.delta import Receiver, ReceiveSpec
from tpu_weight_sync.delta import _compat as wire
from tpu_weight_sync.integrations.sglang import delta_handlers, layered_reload, raiden_handlers

N, K = 4, 6
LAYERS = 3
CPU = torch.device("cpu")


class ToyQuantMethod(QuantizeMethodBase):
    """Channelwise int8 quantization with a K-major transpose, reloadable like TPU FP8."""

    def __init__(self, stats):
        self._stats = stats

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        queue_reload_sentinel_checks(layer)
        record_reload_shapes(layer, ("weight",))
        w = layer.weight.data.to(torch.float32)
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
        layer.weight.data = torch.round(w / scale).to(torch.int8).t().contiguous()
        layer.scale = scale.squeeze(1)
        self._stats["processed"].append(layer.path)
        self._stats["restored_now"].discard(layer.path)

    def restore_weights_before_loading(self, layer):
        restore_reload_params(layer)
        self._stats["restored"].append(layer.path)
        self._stats["restored_now"].add(layer.path)
        self._stats["peak_restored"] = max(self._stats["peak_restored"], len(self._stats["restored_now"]))


class ToyLinear(torch.nn.Module):
    def __init__(self, path, stats):
        super().__init__()
        self.path = path
        self.weight = torch.nn.Parameter(torch.zeros(N, K, dtype=torch.bfloat16), requires_grad=False)
        self.scale = None
        self.quant_method = ToyQuantMethod(stats)


class ToyModel(torch.nn.Module):
    """Module paths match the tensor names: model.layers.<i>.mlp.weight and lm_head.weight."""

    def __init__(self, *, extra_in_layer=None):
        super().__init__()
        self.stats = {"processed": [], "restored": [], "restored_now": set(), "peak_restored": 0}
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for i in range(LAYERS):
            layer = torch.nn.Module()
            layer.mlp = ToyLinear(f"model.layers.{i}.mlp", self.stats)
            if i == extra_in_layer:
                layer.extra = ToyLinear(f"model.layers.{i}.extra", self.stats)
            self.model.layers.append(layer)
        self.lm_head = ToyLinear("lm_head", self.stats)

    def linears(self):
        return [m for _, m in self.named_modules() if isinstance(m, ToyLinear)]

    def load_weights(self, named_tensors):
        params = dict(self.named_parameters())
        for name, tensor in named_tensors:
            param = params[name]
            # A quantized (unrestored) parameter is int8 and K-major: loading into it fails here.
            assert param.dtype == tensor.dtype, (name, param.dtype, tensor.dtype)
            assert param.shape == tensor.shape, (name, param.shape, tensor.shape)
            param.data.copy_(tensor)

    def quantized_state(self):
        return {m.path: (m.weight.data.clone(), m.scale.clone()) for m in self.linears()}

    def quantize_all(self):
        for m in self.linears():
            m.quant_method.process_weights_after_loading(m)
        for key in ("processed", "restored"):
            self.stats[key].clear()
        return self


def names():
    return [f"model.layers.{i}.mlp.weight" for i in range(LAYERS)] + ["lm_head.weight"]


def weights(seed):
    gen = torch.Generator().manual_seed(seed)
    return {name: torch.randn(N, K, generator=gen).to(torch.bfloat16) for name in names()}


def full_reload(values):
    """The reference: restore everything, load everything, post-process everything."""
    model = ToyModel().quantize_all()
    for m in model.linears():
        m.quant_method.restore_weights_before_loading(m)
    model.load_weights(list(values.items()))
    for m in model.linears():
        m.quant_method.process_weights_after_loading(m)
    return model


def u8(t):
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().copy()


def assert_same_quantized(model, reference):
    got, want = model.quantized_state(), reference.quantized_state()
    assert sorted(got) == sorted(want)
    for path in want:
        assert got[path][0].dtype == torch.int8, path
        assert torch.equal(got[path][0], want[path][0]), path
        assert torch.equal(got[path][1], want[path][1]), path


class Engine:
    """A model, its receiver and the session steps the scheduler runs around install."""

    def __init__(self, model):
        self.model = model
        self.stream = uuid.uuid4().hex
        self.receiver = Receiver(
            device=CPU,
            specs={name: ReceiveSpec(name, [N, K], [N, K], torch.bfloat16) for name in names()},
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=self.stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            reload_mode="layered",
        )
        self.loaded = []
        self.core_restore_calls = 0
        self.core_postprocess_calls = 0
        updater = SimpleNamespace(load_weights_from_distributed=self._load)
        self.context = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model, weight_updater=updater))],
            tp_rank=0,
            tp_size=1,
            state={delta_handlers._DELTA_RECEIVER_KEY: self.receiver},
        )

    def _load(self, chunk):
        self.loaded.append([name for name, _ in chunk])
        self.model.load_weights(chunk)
        return True, "ok"

    def _core_restore(self, model, target_device):
        self.core_restore_calls += 1

    def _core_postprocess(self, model, target_device):
        # The per-module loop of postprocess_weights must find nothing left to do.
        assert list(loader_module._modules_with_quant_method(model)) == []
        self.core_postprocess_calls += 1

    def stage(self, *, version, values=None, delta=None):
        """Full sync of ``values`` (version 1) or a delta of ``{name: (old, new)}`` tensors."""
        is_full = delta is None
        self.receiver.begin_receive(
            stream_id=self.stream,
            base_version=wire.FULL_BASE_VERSION if is_full else version - 1,
            target_version=version,
            is_full=is_full,
            expected_senders=[0],
        )
        shards = {}
        if is_full:
            for name, t in values.items():
                shards[name] = (wire.ENCODING_FULL_RAW, u8(t).tobytes())
        else:
            for name, (old, new) in delta.items():
                shards[name] = wire.encode_gap_byteplane_zstd(u8(old), u8(new), dtype_name="bfloat16")
        for name, (encoding, body) in shards.items():
            meta = {
                "name": name,
                "dtype": "bfloat16",
                "global_shape": [N, K],
                "slice": None,
                "encoding": encoding,
                "adler32": wire.adler32_u32(body),
            }
            self.receiver._apply_shard(
                self.receiver._active_sync, memoryview(wire.encode_shard_payload(meta, body))
            )
        self.receiver._record_sender_done(
            self.receiver._active_sync, memoryview(wire.SYNC_DONE_STRUCT.pack(0, len(shards)))
        )

    def session(self, *, version, h2d_chunk_bytes=1 << 20):
        layered_reload.defer_restore_for_layered_reload(self._core_restore, self.model, CPU)
        final = delta_handlers.install(
            context=self.context,
            payload={
                "target_version": version,
                "stream_id": self.stream,
                "timeout_s": 5.0,
                "h2d_chunk_bytes": h2d_chunk_bytes,
            },
        )
        if final:
            self._load(final)
        with patch("sglang.srt.runtime_context.get_parallel", return_value=SimpleNamespace(tp_rank=0)):
            layered_reload.finish_layered_reload_around_postprocess(self._core_postprocess, self.model, CPU)

    def close(self):
        self.receiver.shutdown()


@pytest.fixture
def switch(monkeypatch):
    monkeypatch.setenv(layered_reload.LAYERED_RELOAD_ENV, "1")


@pytest.fixture
def applied_hooks(switch):
    """The layered-reload loader hooks registered and applied, as ``load_plugins`` leaves them on an engine;
    ``HookRegistry`` and ``DefaultModelLoader`` are restored afterwards."""
    saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
    saved_patched = set(HookRegistry._patched)
    saved = {
        name: loader_module.DefaultModelLoader.__dict__[name]
        for name in ("restore_weights_before_loading", "postprocess_weights")
    }
    try:
        HookRegistry.reset()
        layered_reload.register_hooks()
        HookRegistry.apply_hooks()
        yield
    finally:
        HookRegistry._hooks.clear()
        HookRegistry._hooks.update(saved_hooks)
        HookRegistry._patched.clear()
        HookRegistry._patched.update(saved_patched)
        for name, value in saved.items():
            setattr(loader_module.DefaultModelLoader, name, value)


@pytest.fixture
def engine(switch):
    engine = Engine(ToyModel().quantize_all())
    yield engine
    engine.close()


def test_full_then_delta_equal_a_full_reload_one_layer_restored_at_a_time(engine):
    stats = engine.model.stats
    v1 = weights(seed=1)
    engine.stage(version=1, values=v1)
    engine.session(version=1)
    assert_same_quantized(engine.model, full_reload(v1))
    # The non-layer unit first, then layer by layer; never two units restored at once.
    assert stats["processed"] == ["lm_head"] + [f"model.layers.{i}.mlp" for i in range(LAYERS)]
    assert stats["peak_restored"] == 1
    assert engine.core_restore_calls == 0
    assert engine.core_postprocess_calls == 1
    assert engine.receiver.committed_version == 1

    # A delta that changes one element of layer 1 reloads layer 1 only.
    for key in ("processed", "restored"):
        stats[key].clear()
    engine.loaded.clear()
    v2 = {name: t.clone() for name, t in v1.items()}
    name = "model.layers.1.mlp.weight"
    v2[name][2, 3] = 2.5
    engine.stage(version=2, delta={name: (v1[name], v2[name])})
    engine.session(version=2)
    assert stats["restored"] == ["model.layers.1.mlp"]
    assert stats["processed"] == ["model.layers.1.mlp"]
    assert engine.loaded == [[name]]
    assert_same_quantized(engine.model, full_reload(v2))
    assert engine.receiver.committed_version == 2


def test_small_chunks_still_load_a_whole_layer_before_quantizing_it(engine):
    v1 = weights(seed=3)
    engine.stage(version=1, values=v1)
    engine.session(version=1, h2d_chunk_bytes=8)
    assert engine.loaded == [["lm_head.weight"]] + [[f"model.layers.{i}.mlp.weight"] for i in range(LAYERS)]
    assert_same_quantized(engine.model, full_reload(v1))


def test_restored_weight_that_no_tensor_writes_fails_the_reload_and_is_repaired_by_the_next_session(switch):
    # layers.0.extra is quantized but the trainer sends no tensor for it: unit 0 fails.
    engine = Engine(ToyModel(extra_in_layer=0).quantize_all())
    try:
        v1 = weights(seed=4)
        engine.stage(version=1, values=v1)
        with pytest.raises(RuntimeError, match="did not fully write"):
            engine.session(version=1)
        assert engine.receiver.committed_version is None
        stale = layered_reload.open_reload(engine.model)
        assert stale is not None and stale.begun_units == (0,)

        # The failed session stays known: the next one carries unit 0 as stale and reloads it.
        engine.receiver.invalidate()
        extra = "model.layers.0.extra.weight"
        engine.receiver.shutdown()
        engine.receiver = Receiver(
            device=CPU,
            specs={name: ReceiveSpec(name, [N, K], [N, K], torch.bfloat16) for name in [*names(), extra]},
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=engine.stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            reload_mode="layered",
        )
        engine.context.state[delta_handlers._DELTA_RECEIVER_KEY] = engine.receiver
        v1[extra] = torch.full((N, K), 0.5, dtype=torch.bfloat16)
        engine.stage(version=1, values=v1)
        engine.session(version=1)
        assert layered_reload.open_reload(engine.model) is None
        assert engine.receiver.committed_version == 1
        reference = ToyModel(extra_in_layer=0).quantize_all()
        for m in reference.linears():
            m.quant_method.restore_weights_before_loading(m)
        reference.load_weights(list(v1.items()))
        for m in reference.linears():
            m.quant_method.process_weights_after_loading(m)
        assert_same_quantized(engine.model, reference)
    finally:
        engine.close()


def test_install_without_an_open_reload_is_refused(engine, monkeypatch):
    """The receiver registered a layered reload at init, so install takes the layered path whatever the
    environment says now; without an open reload (no begin_weight_update) it refuses."""
    engine.stage(version=1, values=weights(seed=2))
    monkeypatch.delenv(layered_reload.LAYERED_RELOAD_ENV, raising=False)
    with pytest.raises(RuntimeError, match="reload_mode='layered'.*opened no layered reload"):
        delta_handlers.install(
            context=engine.context, payload={"target_version": 1, "stream_id": engine.stream}
        )


def _platform_patches(module):
    return (
        patch.object(
            module, "get_parallel", return_value=SimpleNamespace(pp_size=1, moe_ep_size=1, moe_ep_rank=0)
        ),
        patch.object(
            module, "get_exec", return_value=SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None))
        ),
    )


def _init_payload():
    return {
        "controller_address": "127.0.0.1:1",
        "job_name": "eng0",
        "stream_id": uuid.uuid4().hex,
        "weight_shapes": {"w": [4, 4]},
        "weight_dtypes": {"w": "bfloat16"},
    }


def _context(quantization):
    runner = SimpleNamespace(
        model=ToyModel(), model_config=SimpleNamespace(quantization=quantization, dtype=torch.bfloat16)
    )
    return PluginWeightUpdateContext(runners=[("target", runner)], tp_rank=0, tp_size=1, state={})


@pytest.mark.parametrize("quantization", ["fp8", "awq"])
def test_switch_off_keeps_the_core_session_and_refuses_quantized_engines(monkeypatch, quantization):
    monkeypatch.delenv(layered_reload.LAYERED_RELOAD_ENV, raising=False)
    model = ToyModel().quantize_all()
    calls = []
    layered_reload.defer_restore_for_layered_reload(lambda m, d: calls.append("restore"), model, CPU)
    assert layered_reload.open_reload(model) is None
    layered_reload.finish_layered_reload_around_postprocess(
        lambda m, d: calls.append("postprocess"), model, CPU
    )
    assert calls == ["restore", "postprocess"]
    parallel, execution = _platform_patches(delta_handlers)
    with parallel, execution, pytest.raises(ValueError, match="unquantized BF16"):
        delta_handlers.init_receiver(context=_context(quantization), payload=_init_payload())


def test_switch_on_requires_the_applied_loader_hooks(switch):
    """Without the hooks begin_weight_update would restore the whole model before any install."""
    parallel, execution = _platform_patches(delta_handlers)
    assert not layered_reload.hooks_active()
    with parallel, execution, pytest.raises(RuntimeError, match="loader hooks"):
        delta_handlers.init_receiver(context=_context("fp8"), payload=_init_payload())


def test_switch_on_accepts_fp8_only_and_refuses_tpu_sync_and_pretiled(applied_hooks, monkeypatch):
    parallel, execution = _platform_patches(delta_handlers)
    with parallel, execution, pytest.raises(ValueError, match="unquantized BF16"):
        delta_handlers.init_receiver(context=_context("awq"), payload=_init_payload())
    built = []
    with (
        parallel,
        execution,
        patch.object(
            delta_handlers, "Receiver", side_effect=lambda **kwargs: built.append(kwargs) or object()
        ),
    ):
        delta_handlers.init_receiver(context=_context("fp8"), payload=_init_payload())
    assert len(built) == 1 and built[0]["reload_mode"] == "layered"
    monkeypatch.setenv("TPU_DELTA_PRETILED_EXPERTS", "1")
    with parallel, execution, pytest.raises(ValueError, match="cannot be combined"):
        delta_handlers.init_receiver(context=_context("fp8"), payload=_init_payload())
    parallel, execution = _platform_patches(raiden_handlers)
    with parallel, execution, pytest.raises(ValueError, match="through tpu-delta only"):
        raiden_handlers.init_receiver(context=_context(None), payload=_init_payload())


def test_hooks_register_on_the_loader_and_compose_with_the_fp8_reload_hooks(switch):
    saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
    saved_patched = set(HookRegistry._patched)
    saved = {
        name: loader_module.DefaultModelLoader.__dict__[name]
        for name in ("restore_weights_before_loading", "postprocess_weights")
    }
    try:
        HookRegistry.reset()
        for target, hook, hook_type in fp8_reload.hook_specs():
            if target.startswith("sglang.srt.model_loader.loader."):
                HookRegistry.register(target, hook, hook_type)
        layered_reload.register_hooks()
        HookRegistry.apply_hooks()
        model = ToyModel().quantize_all()
        loader_module.DefaultModelLoader.restore_weights_before_loading(model, CPU)
        assert model.stats["restored"] == []
        reload = layered_reload.open_reload(model)
        assert reload is not None
        reload.driven = True
        reload.begin_unit(1)
        model.load_weights([("model.layers.1.mlp.weight", weights(seed=5)["model.layers.1.mlp.weight"])])
        with (
            patch("sglang.srt.runtime_context.get_parallel", return_value=SimpleNamespace(tp_rank=0)),
            patch.object(loader_module.current_platform, "after_model_weights_processed", create=True),
        ):
            loader_module.DefaultModelLoader.postprocess_weights(model, CPU)
        assert model.stats["processed"] == ["model.layers.1.mlp"]
        assert layered_reload.open_reload(model) is None
    finally:
        HookRegistry._hooks.clear()
        HookRegistry._hooks.update(saved_hooks)
        HookRegistry._patched.clear()
        HookRegistry._patched.update(saved_patched)
        for name, value in saved.items():
            setattr(loader_module.DefaultModelLoader, name, value)
