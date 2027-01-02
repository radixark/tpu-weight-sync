# SPDX-License-Identifier: Apache-2.0
"""SGLang plugin entry points backed by tpu-weight-sync."""

from __future__ import annotations

from typing import Any


def get_handlers() -> dict[str, Any]:
    """Return all ``/plugin_weight_update`` handlers provided by tpu-weight-sync."""
    from .delta_handlers import DELTA_WEIGHT_UPDATE_HANDLERS
    from .raiden_handlers import RAIDEN_WEIGHT_UPDATE_HANDLERS

    return {
        **RAIDEN_WEIGHT_UPDATE_HANDLERS,
        **DELTA_WEIGHT_UPDATE_HANDLERS,
    }


def create_shared_slice_receiver(backend: str, *, tp_rank: int):
    from .ici_receiver import create_shared_slice_receiver as _create

    return _create(backend, tp_rank=tp_rank)


def get_shared_slice_bootstrap():
    from .ici_receiver import get_bootstrap

    return get_bootstrap()


def register_hooks() -> None:
    """``sglang.srt.plugins`` entry point: the loader hooks of the layered tpu-delta reload."""
    from .layered_reload import register_hooks as _register

    _register()


__all__ = [
    "create_shared_slice_receiver",
    "get_handlers",
    "get_shared_slice_bootstrap",
    "register_hooks",
]
