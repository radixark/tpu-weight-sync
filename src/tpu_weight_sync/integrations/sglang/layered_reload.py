# SPDX-License-Identifier: Apache-2.0
"""Layer-by-layer weight reload for tpu-delta, so quantized (FP8) SGLang engines can take delta syncs.

An SGLang weight-update session restores every quantized module to its checkpoint (BF16)
shape in ``begin_weight_update`` and re-quantizes all of them in ``end_weight_update``, so
the device holds a full BF16 copy of the model during a reload. An FP8 engine sized for
its FP8 weights cannot take that, which is why tpu-delta refuses quantized engines. The
receiver already holds an exact BF16 mirror in host DRAM and installs it unit (layer) by
unit, so restore and re-quantization can run per unit too: the device then holds the
quantized model plus one layer in BF16.

With ``SGLANG_TPU_DELTA_LAYERED_RELOAD=1`` an AROUND hook on
``DefaultModelLoader.restore_weights_before_loading`` skips the global restore and opens a
:class:`LayeredReload` for the model. ``Receiver.install`` drives it as its
``UnitInstaller``: for each unit with a dirty tensor it restores the unit's modules, loads
every tensor of the unit from the mirror and post-processes (re-quantizes) the unit. The
AROUND hook on ``DefaultModelLoader.postprocess_weights`` finishes the last unit and runs
the rest of post-processing without the per-module loop. The quantized values equal those
of a full reload of the same BF16 weights: the same ``process_weights_after_loading`` runs
on the same bytes. Online FP4 routed experts reload the same way.

The hooks are registered through the ``sglang.srt.plugins`` entry point of this package
(:func:`register_hooks`), so the engine environment must have tpu-weight-sync installed.
The switch is read on the engine, before the session knows its transport: the restore runs
in ``begin_weight_update``, ahead of the first ``plugin_weight_update`` call.
"""

from __future__ import annotations

import logging
import os
import time
import weakref
from typing import Any

import torch
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from tpu_weight_sync.contracts import unit_of

logger = logging.getLogger(__name__)

LAYERED_RELOAD_ENV = "SGLANG_TPU_DELTA_LAYERED_RELOAD"
# The ``sglang.srt.plugins`` entry point of this package (pyproject.toml); ``SGLANG_PLUGINS`` names it.
PLUGIN_NAME = "tpu_weight_sync_hooks"

# model -> the LayeredReload of the weight-update session open on it. A session that
# failed between a restore and its post-processing stays here with its begun units.
_OPEN_RELOADS: weakref.WeakKeyDictionary[torch.nn.Module, LayeredReload] = weakref.WeakKeyDictionary()


def layered_reload_enabled() -> bool:
    return os.environ.get(LAYERED_RELOAD_ENV, "0") == "1"


def open_reload(model: torch.nn.Module) -> LayeredReload | None:
    return _OPEN_RELOADS.get(model)


def _drain_device() -> None:
    """Finish a module's queued restore / quantize work so its transients are freed before the next module."""
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


class LayeredReload:
    """Restore, then post-process, the quantized modules of one unit (layer) at a time.

    One instance lives for one weight-update session (``begin_weight_update`` ..
    ``end_weight_update``) of one model and implements ``UnitInstaller`` for the receiver.
    ``begin_unit`` / ``end_unit`` run the same two calls the core loader runs for every
    module at once, on the modules of one unit.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_device: torch.device,
        *,
        stale_units: tuple[int, ...] = (),
    ) -> None:
        from sglang.srt.model_loader.loader import _modules_with_quant_method

        self._target_device = target_device
        path_of = {id(module): path for path, module in model.named_modules()}
        self._modules_of_unit: dict[int, list[tuple[Any, Any]]] = {}
        for module, quant_method in _modules_with_quant_method(model):
            unit = unit_of(path_of.get(id(module), ""))
            self._modules_of_unit.setdefault(unit, []).append((module, quant_method))
        self._begun_units: list[int] = []
        # Units an earlier session restored and never post-processed; the receiver reloads them
        # with the dirty ones, and this session may not close until each was ended again.
        self.stale_units = stale_units
        self._unrepaired_stale: set[int] = set(stale_units)
        self.driven = False
        self.units_done = 0
        self.restore_s = 0.0
        self.process_s = 0.0

    @property
    def begun_units(self) -> tuple[int, ...]:
        return tuple(self._begun_units)

    @property
    def unrepaired_units(self) -> tuple[int, ...]:
        """Units holding restored, unprocessed weights: begun here, or stale and not yet ended here."""
        return tuple(sorted(set(self._begun_units) | self._unrepaired_stale))

    def begin_unit(self, unit: int) -> None:
        """Give the modules of ``unit`` their checkpoint shapes back, ready to be loaded."""
        from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
        from sglang.srt.model_loader.loader import device_loading_context

        if unit in self._begun_units:
            raise RuntimeError(f"layered reload: unit {unit} is already begun")
        t0 = time.perf_counter()
        self._begun_units.append(unit)
        for module, quant_method in self._modules_of_unit.get(unit, ()):
            # Same filter as DefaultModelLoader.restore_weights_before_loading.
            if isinstance(quant_method, QuantizeMethodBase):
                with device_loading_context(module, self._target_device):
                    quant_method.restore_weights_before_loading(module)
                _drain_device()
        self.restore_s += time.perf_counter() - t0

    def end_unit(self, unit: int) -> None:
        """Post-process (re-quantize) the modules of ``unit`` after all its tensors were loaded."""
        from sglang.srt.model_loader.loader import device_loading_context
        from sglang_tpu.rl.fp8_reload_state import (
            discard_reload_sentinel_checks,
            raise_if_reload_left_sentinels,
        )

        if unit not in self._begun_units:
            raise RuntimeError(f"layered reload: unit {unit} is not begun")
        t0 = time.perf_counter()
        discard_reload_sentinel_checks()
        for module, quant_method in self._modules_of_unit.get(unit, ()):
            with device_loading_context(module, self._target_device):
                quant_method.process_weights_after_loading(module)
            _drain_device()
        # A restored weight the unit's tensors did not fully write would be quantized
        # from uninitialized memory; fail the reload instead.
        raise_if_reload_left_sentinels()
        self._begun_units.remove(unit)
        self._unrepaired_stale.discard(unit)
        self.units_done += 1
        self.process_s += time.perf_counter() - t0

    def finish(self) -> None:
        """Post-process whatever is still begun (the unit whose last chunk the scheduler loaded).

        Fails if a stale unit was not reloaded in this session: its weights are still the
        NaN-filled checkpoint-shaped tensors of the restore, and closing the session would
        serve them.
        """
        for unit in list(self._begun_units):
            self.end_unit(unit)
        if self._unrepaired_stale:
            raise RuntimeError(
                f"layered reload: units {sorted(self._unrepaired_stale)} were restored by an earlier "
                "session and not reloaded in this one; the engine must take a tpu-delta install "
                "before serving"
            )


def defer_restore_for_layered_reload(original_fn, model, target_device):
    if not layered_reload_enabled():
        return original_fn(model, target_device)
    stale = _OPEN_RELOADS.get(model)
    stale_units: tuple[int, ...] = ()
    if stale is not None:
        # The previous session failed between a restore and its post-processing, so
        # these units hold NaN-filled checkpoint-shaped weights. The next install
        # reloads them in full from the mirror.
        stale_units = stale.unrepaired_units
        if stale_units:
            logger.warning(
                "layered reload: the previous session left units %s restored and unprocessed",
                list(stale_units),
            )
    _OPEN_RELOADS[model] = LayeredReload(model, target_device, stale_units=stale_units)
    return None


def finish_layered_reload_around_postprocess(original_fn, model, target_device):
    reload = _OPEN_RELOADS.get(model)
    if reload is None:
        return original_fn(model, target_device)
    # Keep the session registered until every begun unit is processed and every stale
    # unit was reloaded, so a failure here leaves its units known to the next session.
    reload.finish()
    del _OPEN_RELOADS[model]
    if not reload.driven:
        # Nothing was restored, so nothing may have been loaded: any other transport
        # would have written checkpoint-shaped tensors into quantized parameters.
        logger.warning(
            "layered reload: no tpu-delta install ran in this weight-update session; with %s=1 "
            "only tpu-delta may load weights into this engine",
            LAYERED_RELOAD_ENV,
        )
    import sglang.srt.model_loader.loader as loader_module

    # Every module was post-processed with its unit (or never restored); run the rest
    # of postprocess_weights without its per-module loop.
    original_iter = loader_module._modules_with_quant_method
    loader_module._modules_with_quant_method = lambda _model: iter(())
    try:
        result = original_fn(model, target_device)
    finally:
        loader_module._modules_with_quant_method = original_iter
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank == 0:
        logger.info(
            "[tpu-delta] layered reload: %d units restore=%.3fs process=%.3fs",
            reload.units_done,
            reload.restore_s,
            reload.process_s,
        )
    return result


HOOK_SPECS: tuple[tuple[str, Any, HookType], ...] = (
    (
        "sglang.srt.model_loader.loader.DefaultModelLoader.restore_weights_before_loading",
        defer_restore_for_layered_reload,
        HookType.AROUND,
    ),
    (
        "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
        finish_layered_reload_around_postprocess,
        HookType.AROUND,
    ),
)


def register_hooks() -> None:
    """``sglang.srt.plugins`` entry point: register the two loader hooks; ``load_plugins`` applies them."""
    for target, hook, hook_type in HOOK_SPECS:
        HookRegistry.register(target, hook, hook_type)


def hooks_active() -> bool:
    """Both loader hooks are registered and ``HookRegistry.apply_hooks`` patched their targets."""
    return all(
        target in HookRegistry._patched and any(h is hook for _, h, _ in HookRegistry._hooks.get(target, ()))
        for target, hook, _ in HOOK_SPECS
    )


def require_hooks_active() -> None:
    """Refuse a layered receiver on an engine whose loader still restores every module at once.

    Without the hooks ``begin_weight_update`` restores the whole model to BF16 before any
    ``tpu_delta.install`` runs, which an FP8 engine sized for FP8 weights cannot hold.
    """
    if not hooks_active():
        raise RuntimeError(
            f"{LAYERED_RELOAD_ENV}=1 requires the {PLUGIN_NAME!r} loader hooks, which are not applied on "
            "this engine; install tpu-weight-sync in the engine environment and, if SGLANG_PLUGINS is set, "
            f"list {PLUGIN_NAME}"
        )
