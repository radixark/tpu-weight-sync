# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the layered-reload session and its loader hooks.

SGLang is not importable here, so the loader surface the module touches (``HookRegistry``,
``_modules_with_quant_method``, ``device_loading_context``, ``QuantizeMethodBase``, the sentinel
checks) is stood in by minimal modules with the same shape; the ``LayeredReload`` session, the
two AROUND hooks and the hook check are the production code. The end-to-end reload against a
real SGLang checkout is ``tests/integration/sglang_layered_reload.py``.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from collections import defaultdict
from enum import Enum
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

MODULE = "tpu_weight_sync.integrations.sglang.layered_reload"


class _HookType(Enum):
    BEFORE = "before"
    AFTER = "after"
    AROUND = "around"
    REPLACE = "replace"


class _HookRegistry:
    """The registration and patch bookkeeping of ``sglang.srt.plugins.hook_registry.HookRegistry``."""

    _hooks = defaultdict(list)
    _patched = set()

    @classmethod
    def register(cls, target, hook, hook_type=_HookType.AFTER, *, source=None):
        cls._hooks[target].append((hook_type, hook, source))

    @classmethod
    def apply_hooks(cls):
        cls._patched.update(cls._hooks)

    @classmethod
    def reset(cls):
        cls._hooks.clear()
        cls._patched.clear()


class _QuantizeMethodBase:
    pass


def _modules_with_quant_method(model):
    for _, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            yield module, quant_method


@contextlib.contextmanager
def _device_loading_context(module, target_device):
    yield module


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


@pytest.fixture
def layered_reload(monkeypatch):
    stubs = {
        "sglang": _module("sglang"),
        "sglang.srt": _module("sglang.srt"),
        "sglang.srt.plugins": _module("sglang.srt.plugins"),
        "sglang.srt.plugins.hook_registry": _module(
            "sglang.srt.plugins.hook_registry", HookRegistry=_HookRegistry, HookType=_HookType
        ),
        "sglang.srt.model_loader": _module("sglang.srt.model_loader"),
        "sglang.srt.model_loader.loader": _module(
            "sglang.srt.model_loader.loader",
            _modules_with_quant_method=_modules_with_quant_method,
            device_loading_context=_device_loading_context,
        ),
        "sglang.srt.layers": _module("sglang.srt.layers"),
        "sglang.srt.layers.quantization": _module("sglang.srt.layers.quantization"),
        "sglang.srt.layers.quantization.base_config": _module(
            "sglang.srt.layers.quantization.base_config", QuantizeMethodBase=_QuantizeMethodBase
        ),
        "sglang.srt.runtime_context": _module(
            "sglang.srt.runtime_context", get_parallel=lambda: SimpleNamespace(tp_rank=0)
        ),
        "sglang_tpu": _module("sglang_tpu"),
        "sglang_tpu.rl": _module("sglang_tpu.rl"),
        "sglang_tpu.rl.fp8_reload_state": _module(
            "sglang_tpu.rl.fp8_reload_state",
            discard_reload_sentinel_checks=lambda: None,
            raise_if_reload_left_sentinels=lambda: None,
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    _HookRegistry.reset()
    module = importlib.import_module(MODULE)
    yield module
    _HookRegistry.reset()
    sys.modules.pop(MODULE, None)


class _ToyQuant(_QuantizeMethodBase):
    def __init__(self, events):
        self._events = events

    def restore_weights_before_loading(self, layer):
        self._events.append(("restore", layer.path))

    def process_weights_after_loading(self, layer):
        self._events.append(("process", layer.path))


def _toy_model(events):
    """Two quantized modules, one per layer, under the module paths ``unit_of`` buckets by."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    for i in range(2):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.path = f"model.layers.{i}.mlp"
        layer.mlp.quant_method = _ToyQuant(events)
        model.model.layers.append(layer)
    return model


def test_a_session_cannot_close_while_a_stale_unit_is_unrepaired(layered_reload):
    """HJSang's reproducer: ``LayeredReload(m, cpu, stale_units=(0,)).finish()`` returned and dropped the
    session, leaving unit 0's NaN sentinel weights in place for serving."""
    events = []
    model = _toy_model(events)
    cpu = torch.device("cpu")
    reload = layered_reload.LayeredReload(model, cpu, stale_units=(0,))
    assert reload.unrepaired_units == (0,)
    with pytest.raises(RuntimeError, match=r"units \[0\] were restored by an earlier session"):
        reload.finish()
    assert events == []

    # The postprocess hook keeps the session registered, so the next session still sees unit 0.
    layered_reload._OPEN_RELOADS[model] = reload
    original = []
    with pytest.raises(RuntimeError, match=r"units \[0\]"):
        layered_reload.finish_layered_reload_around_postprocess(lambda m, d: original.append(m), model, cpu)
    assert layered_reload.open_reload(model) is reload
    assert original == []

    # Reloading the unit (what the receiver does for stale units) repairs it and the session closes.
    reload.begin_unit(0)
    reload.end_unit(0)
    assert reload.unrepaired_units == ()
    layered_reload.finish_layered_reload_around_postprocess(lambda m, d: original.append(m), model, cpu)
    assert layered_reload.open_reload(model) is None
    assert original == [model]
    assert events == [("restore", "model.layers.0.mlp"), ("process", "model.layers.0.mlp")]


def test_the_next_session_carries_begun_and_unrepaired_stale_units(layered_reload, monkeypatch):
    monkeypatch.setenv(layered_reload.LAYERED_RELOAD_ENV, "1")
    model = _toy_model([])
    cpu = torch.device("cpu")
    failed = layered_reload.LayeredReload(model, cpu, stale_units=(0,))
    failed.begin_unit(1)
    layered_reload._OPEN_RELOADS[model] = failed
    original = []
    assert (
        layered_reload.defer_restore_for_layered_reload(lambda m, d: original.append(m), model, cpu) is None
    )
    assert original == []
    assert layered_reload.open_reload(model).stale_units == (0, 1)


def test_a_layered_engine_requires_the_applied_loader_hooks(layered_reload):
    registry = sys.modules["sglang.srt.plugins.hook_registry"].HookRegistry
    with pytest.raises(RuntimeError, match="list tpu_weight_sync_hooks"):
        layered_reload.require_hooks_active()
    # Registered by the plugin entry point but not yet applied by load_plugins: the loader is unchanged.
    layered_reload.register_hooks()
    assert not layered_reload.hooks_active()
    with pytest.raises(RuntimeError, match="SGLANG_PLUGINS"):
        layered_reload.require_hooks_active()
    registry.apply_hooks()
    layered_reload.require_hooks_active()
    assert {target for target, _, _ in layered_reload.HOOK_SPECS} <= registry._patched
