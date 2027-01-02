# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the tpu-weight-sync Miles trainer protocols: plugin RPCs, model checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from miles.utils import async_utils


def model_has_routed_experts(model_config: object) -> bool:
    """Whether a torchtitan model config has routed (MoE) experts in any layer."""
    from torchtitan.models.common.moe import RoutedExperts

    return any(
        True for layer in model_config.layers for _ in layer.traverse(RoutedExperts.Config, recurse=True)
    )


def model_splits_experts_per_rank(model_config: object) -> bool:
    """Whether a torchtitan model's state_dict_adapter splits its routed experts per rank."""
    from miles.backends.torchtitan_utils.hf_weight_iterator import adapter_splits_experts_per_rank

    if not model_has_routed_experts(model_config):
        return False
    adapter_cls = getattr(type(model_config)._owner, "state_dict_adapter_cls", None)
    if adapter_cls is None:
        return False
    return adapter_splits_experts_per_rank(adapter_cls(model_config, None))


def call_plugin_engines(
    updaters: Sequence[Any],
    handler: str,
    payload_of: Callable[[Any], dict[str, Any]],
    *,
    flush_cache: bool,
    label: str,
) -> list[Any]:
    """Invoke ``/plugin_weight_update`` on every updater and return healthy survivors."""
    futures = [
        updater.submit_client_call(
            "plugin_weight_update",
            handler=handler,
            payload=payload_of(updater),
            flush_cache=flush_cache,
        )
        for updater in updaters
    ]
    results = async_utils.wait_futures(futures)
    for updater, res in zip(updaters, results, strict=True):
        if res is None:
            if not updater.is_errored:
                updater.mark_errored(
                    RuntimeError(f"[{label}] {handler} RPC failed/timed out on cell {updater.cell_id}")
                )
            continue
        if isinstance(res, dict) and res.get("success") is False:
            updater.mark_errored(
                RuntimeError(f"[{label}] {handler} rejected by cell {updater.cell_id}: {res}")
            )
    alive = [u for u in updaters if not u.is_errored]
    if not alive:
        raise RuntimeError(f"[{label}] {handler} failed on all rollout engines")
    return alive
