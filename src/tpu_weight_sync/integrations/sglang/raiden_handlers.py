# SPDX-License-Identifier: Apache-2.0
"""SGLang ``/plugin_weight_update`` handlers for google/tpu-sync (Raiden)."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.managers.scheduler_components.weight_updater import PluginWeightUpdateContext
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.network import get_local_ip_auto

from tpu_weight_sync._tp_agree import agree_across_tp
from tpu_weight_sync.integrations.sglang.layered_reload import LAYERED_RELOAD_ENV, layered_reload_enabled
from tpu_weight_sync.raiden.receiver import DEFAULT_TRANSFER_TIMEOUT_S, TpuSyncReceiver

logger = logging.getLogger(__name__)

_RECEIVER_KEY = "tpu_sync_receiver"


def accepts_grouped_expert_keys(model: torch.nn.Module) -> bool:
    # Inkling uses fused storage but requires per-expert keys for online updates.
    from sglang.srt.models.gpt_oss import GptOssForCausalLM

    return isinstance(model, GptOssForCausalLM)


def _target_runner(context: PluginWeightUpdateContext):
    for role, runner in context.runners:
        if role == "target":
            return runner
    raise ValueError(
        f"tpu-sync expects a 'target' runner in PluginWeightUpdateContext, "
        f"got {[r for r, _ in context.runners]}"
    )


def init_receiver(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    if any(role != "target" for role, _ in context.runners):
        raise ValueError("tpu-sync weight sync does not cover speculative draft models")

    parallel = get_parallel()
    pp_size = int(parallel.pp_size)
    if pp_size != 1:
        raise ValueError(f"tpu-sync weight sync does not support pipeline parallelism (pp_size={pp_size})")
    ep_size = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    if ep_size not in (1, context.tp_size):
        raise ValueError(
            f"tpu-sync weight sync requires ep_size in (1, tp_size={context.tp_size}), got ep_size={ep_size}"
        )
    if get_exec().moe.ep_join_mode == "scale":
        raise ValueError(
            "tpu-sync weight sync does not support elastic EP scale-up join (ep_join_mode='scale')"
        )
    if ep_size > 1 and get_global_expert_location_metadata() is not None:
        raise ValueError(
            f"tpu-sync weight sync does not support EPLB / expert location metadata with ep_size={ep_size}"
        )

    if layered_reload_enabled():
        # The session's restore was deferred to the tpu-delta install; a tpu-sync load
        # would write checkpoint-shaped tensors into quantized parameters.
        raise ValueError(f"{LAYERED_RELOAD_ENV}=1 engines take weight updates through tpu-delta only")

    prev: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    if prev is not None:
        if prev.has_active_wait:
            raise RuntimeError(
                f"tpu-sync receiver on tp_rank={context.tp_rank} still has a blocked "
                "waiter thread from a prior timed-out transfer; retire the engine"
            )
        context.state.pop(_RECEIVER_KEY, None)
        prev.shutdown()

    tp_device_group = parallel.tp_group.device_group if context.tp_size > 1 else None
    tp_cpu_group = parallel.tp_group.cpu_group if context.tp_size > 1 else None
    runner = _target_runner(context)
    context.state[_RECEIVER_KEY] = TpuSyncReceiver(
        device=next(runner.model.parameters()).device,
        controller_address=payload["controller_address"],
        job_name=payload["job_name"],
        weight_shapes=payload["weight_shapes"],
        weight_dtypes=payload["weight_dtypes"],
        parallelism=int(payload.get("parallelism", 8)),
        tp_size=context.tp_size,
        tp_rank=context.tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        bind_ip=payload.get("bind_ip") or os.environ.get("POD_IP") or get_local_ip_auto(),
        tp_device_group=tp_device_group,
        tp_cpu_group=tp_cpu_group,
        release_staging_hbm=bool(payload.get("release_staging_hbm", True)),
        transfer_timeout_s=float(payload.get("transfer_timeout_s", DEFAULT_TRANSFER_TIMEOUT_S)),
        unroll_grouped_experts=not accepts_grouped_expert_keys(runner.model),
    )
    return []


def prepare_receive(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    receiver: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    if receiver is None:
        raise RuntimeError("tpu_sync.prepare_receive requires tpu_sync.init_receiver to run first")
    receiver.prepare_receive()
    return []


def install(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    receiver: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    local_exc: Exception | None = None
    if receiver is None:
        local_exc = RuntimeError("tpu_sync.install requires tpu_sync.init_receiver to run first")
    if context.tp_size > 1:
        counts = agree_across_tp(
            get_parallel().tp_group.cpu_group,
            tp_size=context.tp_size,
            tp_rank=context.tp_rank,
            local_error=local_exc,
            action="tpu_sync.install",
            state=-1 if receiver is None else receiver.tp_gathered_count,
        )
        if len(set(counts)) != 1:
            raise RuntimeError(
                f"Skipping tpu_sync.install because TP ranks disagree on tp_gathered_count: {counts}"
            )
    elif local_exc is not None:
        raise local_exc

    assert receiver is not None
    return receiver.receive_weights(
        sync_uuid=payload.get("sync_uuid"),
        timeout_s=payload.get("timeout_s"),
    )


RAIDEN_WEIGHT_UPDATE_HANDLERS = {
    "tpu_sync.init_receiver": init_receiver,
    "tpu_sync.prepare_receive": prepare_receive,
    "tpu_sync.install": install,
}
