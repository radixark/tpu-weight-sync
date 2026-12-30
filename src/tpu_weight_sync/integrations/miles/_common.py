# SPDX-License-Identifier: Apache-2.0
"""Shared Miles plugin-RPC call helper for tpu-weight-sync trainer protocols."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from miles.utils import async_utils


def call_plugin_engines(
    updaters: Sequence[Any],
    handler: str,
    payload_of: Callable[[Any], dict[str, Any]],
    *,
    flush_cache: bool,
    label: str,
    require_alive: bool = True,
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
    if require_alive and not alive:
        raise RuntimeError(f"[{label}] {handler} failed on all rollout engines")
    return alive
