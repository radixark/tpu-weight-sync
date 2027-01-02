# SPDX-License-Identifier: Apache-2.0
"""Miles WeightTransferProtocol plugins: delta, raiden (tpu-sync), and ici."""

from importlib import import_module

_EXPORTS = {
    "RaidenConfig": ("raiden", "RaidenConfig"),
    "RaidenCoordinator": ("raiden_coordinator", "RaidenCoordinator"),
    "TpuDeltaConfig": ("delta", "TpuDeltaConfig"),
    "UpdateWeightIci": ("ici", "UpdateWeightIci"),
    "UpdateWeightTpuDelta": ("delta", "UpdateWeightTpuDelta"),
    "UpdateWeightTpuSync": ("raiden", "UpdateWeightTpuSync"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    return getattr(import_module(f".{module_name}", __name__), attr_name)
