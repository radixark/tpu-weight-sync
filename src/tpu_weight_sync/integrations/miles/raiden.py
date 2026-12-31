# SPDX-License-Identifier: Apache-2.0
"""Miles custom weight-transfer protocol for google/tpu-sync (Raiden) over DCN."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.distributed as dist
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.platforms import current_platform
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.distributed_utils import agree_on_failure_context, get_gloo_group
from miles.utils.misc import NodeProbeMixin
from torch.distributed.tensor import DTensor

from tpu_weight_sync.integrations.miles._common import call_plugin_engines
from tpu_weight_sync.raiden.controller import (
    RaidenTransferController,
    engine_job_name,
    new_weight_synchronizer,
    register_trainer_weights,
)
from tpu_weight_sync.raiden.manifest import (
    LocalWeight,
    fsdp_shard_block,
    gather_and_validate_manifest,
    has_oversized_base,
)

logger = logging.getLogger(__name__)

_HOST_SUPPORTS_COORDINATOR = hasattr(WeightTransferProtocol, "create_coordinator")
_PUBLISH_IMPL_METRIC_KEYS: tuple[str, ...] = (
    "tpu_sync/init_receiver_s",
    "tpu_sync/prepare_receive_s",
    "tpu_sync/registration_s",
    "tpu_sync/d2h_net_s",
    "tpu_sync/engine_install_s",
)


class RaidenConfig(BaseConfig):
    """CLI configuration contributed by ``UpdateWeightTpuSync``."""

    tpu_sync_parallelism: A[
        int,
        Arg(help="Per-rank worker parallelism for tpu-sync DCN weight transfer."),
    ] = 8
    tpu_sync_group_size: A[
        int,
        Arg(help="Tree broadcast group size for tpu-sync DCN weight transfer."),
    ] = 16
    tpu_sync_registration_timeout: A[
        float,
        Arg(help="Seconds to wait for trainer and rollout units to register with the tpu-sync controller."),
    ] = 120.0
    tpu_sync_release_staging_hbm: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Unbind tpu-sync staging HBM buffers on rollout engines right after H2D so zero "
                "staging HBM stays resident during generation. Every later weight update then starts "
                "with a tpu_sync.prepare_receive round in which each engine allocates its staging "
                "buffers again, synchronizes and binds them before the transfer. "
                "--no-tpu-sync-release-staging-hbm keeps the buffers bound after the first update "
                "and skips that round, at the cost of holding the staging HBM on every engine during "
                "generation."
            ),
        ),
    ] = True
    tpu_sync_return_after_d2h: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Return control after D2H staging and HBM unbind on warm tpu-sync transfers so "
                "network transfer and engine install overlap with training."
            ),
        ),
    ] = False


def _sync_accelerator() -> None:
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


def _run_d2h(synchronizer: Any) -> None:
    future = synchronizer.d2h()
    if future is None:
        raise RuntimeError(
            "[tpu-sync] WeightSynchronizer.d2h() returned None instead of a RaidenFuture; "
            "upgrade tpu-sync-torch to use --tpu-sync-return-after-d2h"
        )
    future.wait()
    if not future.ok():
        raise RuntimeError(f"[tpu-sync] D2H failed: {future.error_message()}")


def _all_ranks_true(flag: bool) -> bool:
    world = dist.get_world_size()
    if world <= 1:
        return flag
    flags: list[bool | None] = [None] * world
    dist.all_gather_object(flags, flag, group=get_gloo_group())
    return all(bool(item) for item in flags)


def assert_engines_supported(updaters: Sequence[Any]) -> None:
    for updater in updaters:
        server_info = updater.submit_client_call("get_server_info").result()
        if server_info is not None and server_info.get("speculative_algorithm"):
            raise ValueError(
                f"tpu-sync weight transfer does not support speculative decoding yet (cell {updater.cell_id})."
            )


def _model_splits_experts(model_config: object) -> bool:
    from miles.backends.torchtitan_utils.hf_weight_iterator import adapter_splits_experts_per_rank
    from torchtitan.models.common.moe import RoutedExperts

    has_routed_experts = any(
        True for layer in model_config.layers for _ in layer.traverse(RoutedExperts.Config, recurse=True)
    )
    if not has_routed_experts:
        return False
    adapter_cls = getattr(type(model_config)._owner, "state_dict_adapter_cls", None)
    if adapter_cls is None:
        return False
    return adapter_splits_experts_per_rank(adapter_cls(model_config, None))


class UpdateWeightTpuSync(WeightTransferProtocol):
    """Cross-slice DCN weight transfer protocol powered by google/tpu-sync."""

    config_class = RaidenConfig
    supports_sender_failover = False
    use_weight_update_session = not _HOST_SUPPORTS_COORDINATOR
    supports_background_sync = _HOST_SUPPORTS_COORDINATOR
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)

    def __init__(self, args) -> None:
        super().__init__(args)
        self._coordinated = _HOST_SUPPORTS_COORDINATOR
        self._parallelism = args.tpu_sync_parallelism
        self._group_size = args.tpu_sync_group_size
        self._registration_timeout_s = args.tpu_sync_registration_timeout
        self._release_staging_hbm = args.tpu_sync_release_staging_hbm

        self._synchronizer = None
        self._weights_bound = False
        self._signature: list[tuple] | None = None
        self._controller_address: str | None = None
        self._controller: RaidenTransferController | None = None
        self._receivers_registered = False
        self._sync_counter = 0
        self._collected_weights: list[LocalWeight] = []
        self._iter_t0: float | None = None

        self._stage_configured = False
        self._d2h_and_unbind = False
        self._has_pending_sync = False
        self._pending_publish_payload: dict[str, Any] | None = None
        self._pending_stage_metrics: dict[str, float] | None = None
        self._poisoned = False

    @classmethod
    def create_coordinator(cls, args):
        if not _HOST_SUPPORTS_COORDINATOR:
            raise RuntimeError(
                "UpdateWeightTpuSync.create_coordinator requires a Miles version with WeightUpdateCoordinator."
            )
        from tpu_weight_sync.integrations.miles.raiden_coordinator import RaidenCoordinator

        return RaidenCoordinator(args)

    @classmethod
    def validate_args(cls, args) -> None:
        assert (
            args.tpu_sync_parallelism > 0
        ), f"--tpu-sync-parallelism must be positive, got {args.tpu_sync_parallelism!r}"
        assert (
            args.tpu_sync_group_size > 0
        ), f"--tpu-sync-group-size must be positive, got {args.tpu_sync_group_size!r}"
        assert (
            args.tpu_sync_registration_timeout > 0
        ), f"--tpu-sync-registration-timeout must be positive, got {args.tpu_sync_registration_timeout!r}"
        assert (
            args.train_backend == "torchtitan"
        ), "tpu-sync weight transfer is implemented for the torchtitan trainer only."
        assert not args.colocate, "tpu-sync weight transfer needs disaggregated engines; drop --colocate."
        assert args.lora_rank <= 0, "LoRA weight sync is not supported for tpu-sync weight transfer."
        assert (
            args.pipeline_model_parallel_size == 1
        ), "tpu-sync weight transfer does not support pipeline parallelism yet."
        assert not args.enable_mtp_training, "tpu-sync weight transfer does not support MTP training yet."
        if getattr(args, "sglang_speculative_algorithm", None):
            raise ValueError("tpu-sync weight transfer does not support speculative decoding yet.")
        if args.tpu_sync_return_after_d2h:
            assert _HOST_SUPPORTS_COORDINATOR, (
                "--tpu-sync-return-after-d2h requires a Miles version with "
                "WeightTransferProtocol.create_coordinator."
            )
            assert not args.log_inference_engine_weight_checksums, (
                "--tpu-sync-return-after-d2h is not yet supported with --log-inference-engine-weight-checksums."
            )
            # in_place never flushes the prefix cache. With --fully-async, Miles relies on a new cache key per
            # training step instead, and it can switch to the next key before publish() has paused the engines.
            # Prefixes computed with the old weights would then be reused after the install.
            assert args.pause_generation_mode != "in_place", (
                "--tpu-sync-return-after-d2h is not yet supported with --pause-generation-mode in_place: "
                "prefix cache entries computed with the old weights could be reused after the update. "
                "Use the default, retract."
            )

    @classmethod
    def validate_model_config(cls, args, model_config: object) -> None:
        if _model_splits_experts(model_config):
            adapter_cls = type(model_config)._owner.state_dict_adapter_cls
            raise ValueError(
                f"tpu-sync weight transfer does not support {adapter_cls.__name__}: its "
                "state_dict_adapter splits MoE routed experts per rank, so trainer ranks emit "
                "different HF weight manifests."
            )

    @property
    def has_pending_sync(self) -> bool:
        return self._has_pending_sync

    def _check_not_poisoned(self) -> None:
        if self._poisoned:
            raise RuntimeError(
                "[tpu-sync] protocol is poisoned after an unresolved transfer; "
                "further syncs are disallowed"
            )

    def _unbind_weights(self) -> None:
        try:
            if self._weights_bound and self._synchronizer is not None:
                self._synchronizer.unbind_weights()
        finally:
            self._weights_bound = False
            self._stage_configured = False
            self._d2h_and_unbind = False
            self._pending_publish_payload = None
            self._collected_weights.clear()
            self._iter_t0 = None

    def set_attempt_context(self, context: object) -> None:
        if not self._coordinated:
            raise RuntimeError("[tpu-sync] set_attempt_context() called on a host without coordinator support")
        if not isinstance(context, dict):
            raise TypeError(f"[tpu-sync] expected dict attempt_context, got {type(context).__name__}")
        missing = {"controller_address", "d2h_and_unbind"} - context.keys()
        if missing:
            raise KeyError(f"[tpu-sync] attempt_context missing required keys: {sorted(missing)}")
        controller_address = context["controller_address"]
        d2h_and_unbind = context["d2h_and_unbind"]
        if not isinstance(controller_address, str) or not controller_address:
            raise ValueError("[tpu-sync] controller_address must be a non-empty string")
        if not isinstance(d2h_and_unbind, bool):
            raise TypeError(f"[tpu-sync] d2h_and_unbind must be a bool, got {type(d2h_and_unbind).__name__}")
        self._check_not_poisoned()
        if self._weights_bound or self._has_pending_sync:
            raise RuntimeError(
                "[tpu-sync] previous staged weights are still bound or pending; settle them before staging again"
            )
        if self._controller_address is not None and self._controller_address != controller_address:
            self._signature = None
        self._controller_address = controller_address
        self._d2h_and_unbind = d2h_and_unbind
        self._pending_publish_payload = None
        self._stage_configured = True

    def pop_pending_publish_payload(self) -> dict[str, Any] | None:
        payload, self._pending_publish_payload = self._pending_publish_payload, None
        return payload

    def wait_pending_sync(self) -> None:
        if self._has_pending_sync:
            raise RuntimeError(
                "[tpu-sync] coordinated weight sync must be settled via "
                "complete_coordinated_sync(publish_result), not wait_pending_sync()"
            )

    def complete_coordinated_sync(self, publish_result) -> dict[str, float] | None:
        from miles.backends.training_utils.weight_update.protocol import WeightUpdatePublishStatus

        if not self._coordinated:
            raise RuntimeError(
                "[tpu-sync] complete_coordinated_sync() called on a host without coordinator support"
            )
        if not self._has_pending_sync:
            return
        stage_metrics, self._pending_stage_metrics = self._pending_stage_metrics, None
        status = publish_result.status
        if status is WeightUpdatePublishStatus.UNKNOWN:
            # Keep bound tensors and local references alive so an unresolved background transfer
            # cannot hit a use-after-free, and refuse all future syncs on this protocol instance.
            self._poisoned = True
            self._has_pending_sync = False
            self._stage_configured = False
            self._d2h_and_unbind = False
            self._pending_publish_payload = None
            self._iter_t0 = None
            return
        if status not in (WeightUpdatePublishStatus.SUCCEEDED, WeightUpdatePublishStatus.FAILED):
            raise ValueError(f"[tpu-sync] unexpected publish status: {status!r}")
        already_unbound = not self._weights_bound
        t0 = time.perf_counter()
        try:
            self._unbind_weights()
        finally:
            self._has_pending_sync = False
        unbind_s = time.perf_counter() - t0
        if status is not WeightUpdatePublishStatus.SUCCEEDED or stage_metrics is None:
            return None
        if not already_unbound:
            metrics = dict(publish_result.metrics)
            stage_metrics["tpu_sync/total_transfer_s"] = (
                stage_metrics["tpu_sync/iter_local_s"]
                + stage_metrics["tpu_sync/bind_s"]
                + sum(metrics[key] for key in _PUBLISH_IMPL_METRIC_KEYS)
                + unbind_s
            )
        # train(k+1) can drain the trainer log before settle(k). Report both halves
        # together on the orchestrator, including when there is no subsequent train().
        return stage_metrics

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        self.rollout_engines = rollout_engines
        self.group_name = "miles-tpu-sync"
        self.is_sender = True
        if self._coordinated:
            self.cell_updaters_of_cell_id = {}
        else:
            self.cell_updaters_of_cell_id = create_rollout_cell_updaters(
                self.args, rollout_engines, engine_cell_ids
            )
            self._engine_tp_sizes = dict(zip(engine_cell_ids, engine_gpu_counts or (), strict=True))
            self._receivers_registered = False

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        if self._coordinated:
            self._check_not_poisoned()
            if self._weights_bound or self._has_pending_sync:
                raise RuntimeError("[tpu-sync] cannot begin a new sync while previous staged weights remain bound")
            if not self._stage_configured or not self._controller_address:
                raise RuntimeError(
                    "[tpu-sync] set_attempt_context() must be called before staging weights; "
                    "orchestrator coordinator context is missing"
                )
            self._pending_publish_payload = None
        self._collected_weights = []
        self._iter_t0 = None
        return True

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        if self._iter_t0 is None:
            self._iter_t0 = time.perf_counter()
        device = current_platform.current_device()
        for name, tensor in bucket:
            block = fsdp_shard_block(tensor)
            if block is None and isinstance(tensor, DTensor) and tensor.ndim >= 2 and tensor.numel() >= 1_000_000:
                logger.warning(
                    "[tpu-sync] %s (shape=%s, placements=%s) fell back to full-tensor gather instead of local "
                    "shard export",
                    name,
                    tuple(tensor.shape),
                    tensor.placements,
                )
            raw = tensor.to_local() if block is not None else gather_full_param(tensor)
            local = raw.detach().to(device).contiguous()
            if block is None or has_oversized_base(raw) or local.storage_offset() != 0:
                fresh = torch.empty_like(local)
                fresh.copy_(local)
                local = fresh
            self._collected_weights.append((name, local, block))

    def after_base_weights(self) -> None:
        if self._coordinated:
            self._after_base_weights_coordinated()
            return
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        try:
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            with agree_on_failure_context(context="[tpu-sync] sync accelerator"):
                _sync_accelerator()
            t_iter = time.perf_counter()

            weight_shapes, weight_dtypes = gather_and_validate_manifest(
                local_weights, group=get_gloo_group()
            )
            self._ensure_controller()
            with agree_on_failure_context(context="[tpu-sync] bind weights"):
                self._bind(local_weights)
            dist.barrier(group=get_gloo_group())
            t_bind = time.perf_counter()

            self._sync_counter += 1
            sync_uuid = self._sync_counter
            transfer_timings: dict[str, float] = {}
            with agree_on_failure_context(context="[tpu-sync] transfer"):
                if dist.get_rank() == 0:
                    transfer_timings = self._push(
                        weight_shapes=weight_shapes,
                        weight_dtypes=weight_dtypes,
                        sync_uuid=sync_uuid,
                    )
            dist.barrier(group=get_gloo_group())
            t_push = time.perf_counter()
        finally:
            if self._weights_bound and self._synchronizer is not None:
                self._synchronizer.unbind_weights()
                self._weights_bound = False
            self._collected_weights.clear()
            self._iter_t0 = None
        t_end = time.perf_counter()

        if dist.get_rank() == 0:
            total_s = t_end - t0
            self.update_weight_metrics.update(
                {
                    "tpu_sync/iter_local_s": t_iter - t0,
                    "tpu_sync/bind_s": t_bind - t_iter,
                    "tpu_sync/total_transfer_s": total_s,
                    **transfer_timings,
                }
            )
            logger.info(
                "[tpu-sync] sync#%d total=%.3fs (iter=%.3fs bind=%.3fs init=%.3fs prep=%.3fs "
                "xfer=%.3fs install=%.3fs unbind=%.3fs)",
                sync_uuid,
                total_s,
                t_iter - t0,
                t_bind - t_iter,
                transfer_timings.get("tpu_sync/init_receiver_s", 0.0),
                transfer_timings.get("tpu_sync/prepare_receive_s", 0.0),
                transfer_timings.get("tpu_sync/d2h_net_s", 0.0),
                transfer_timings.get("tpu_sync/engine_install_s", 0.0),
                t_end - t_push,
            )

    def _after_base_weights_coordinated(self) -> None:
        self._check_not_poisoned()
        if not self._stage_configured or not self._controller_address:
            raise RuntimeError(
                "[tpu-sync] set_attempt_context() must be called before after_base_weights(); "
                "orchestrator coordinator context is missing"
            )
        t0 = self._iter_t0 if self._iter_t0 is not None else time.perf_counter()
        try:
            local_weights = sorted(self._collected_weights, key=lambda item: item[0])
            with agree_on_failure_context(context="[tpu-sync] sync accelerator"):
                _sync_accelerator()
            t_iter = time.perf_counter()

            weight_shapes, weight_dtypes = gather_and_validate_manifest(
                local_weights, group=get_gloo_group()
            )
            manifest = [[name, list(shape), weight_dtypes[name]] for name, shape in weight_shapes.items()]

            with agree_on_failure_context(context="[tpu-sync] bind weights"):
                reused_signature = self._bind(local_weights)

            do_d2h_and_unbind = _all_ranks_true(self._d2h_and_unbind and reused_signature)
            t_bind = time.perf_counter()
            skip_d2h = False
            t_d2h = t_bind
            t_unbind = t_bind
            if do_d2h_and_unbind:
                with agree_on_failure_context(context="[tpu-sync] d2h"):
                    _run_d2h(self._synchronizer)
                t_d2h = time.perf_counter()
                with agree_on_failure_context(context="[tpu-sync] unbind weights"):
                    self._unbind_weights()
                t_unbind = time.perf_counter()
                skip_d2h = True

            self._pending_publish_payload = {
                "manifest": manifest,
                "num_trainer_ranks": dist.get_world_size(),
                "skip_d2h": skip_d2h,
            }
            self._has_pending_sync = True
        except BaseException:
            self._has_pending_sync = False
            self._unbind_weights()
            raise
        finally:
            self._stage_configured = False
            self._d2h_and_unbind = False
            self._iter_t0 = None

        if dist.get_rank() == 0:
            self._pending_stage_metrics = {
                "tpu_sync/iter_local_s": t_iter - t0,
                "tpu_sync/bind_s": t_bind - t_iter,
            }
            if skip_d2h:
                exposed_s = t_unbind - t0
                self._pending_stage_metrics.update(
                    {
                        "tpu_sync/d2h_s": t_d2h - t_bind,
                        "tpu_sync/unbind_s": t_unbind - t_d2h,
                        "tpu_sync/exposed_s": exposed_s,
                    }
                )
                logger.info(
                    "[tpu-sync] staged %d tensors (skip_d2h=True exposed=%.3fs "
                    "iter=%.3fs bind=%.3fs d2h=%.3fs unbind=%.3fs)",
                    len(manifest),
                    exposed_s,
                    t_iter - t0,
                    t_bind - t_iter,
                    t_d2h - t_bind,
                    t_unbind - t_d2h,
                )
            else:
                logger.info(
                    "[tpu-sync] staged %d tensors (iter=%.3fs bind=%.3fs)",
                    len(manifest),
                    t_iter - t0,
                    t_bind - t_iter,
                )

    def _ensure_controller(self) -> None:
        if self._controller_address is not None:
            return
        with agree_on_failure_context(context="[tpu-sync] start controller"):
            if dist.get_rank() == 0:
                self._controller = RaidenTransferController(bind_ip=NodeProbeMixin._get_node_ip())
                self._controller_address = self._controller.address
        address = [self._controller_address]
        dist.broadcast_object_list(address, src=0, group=get_gloo_group())
        self._controller_address = address[0]

    def _bind(self, local_weights: list[LocalWeight]) -> bool:
        signature = [(name, tuple(t.shape), t.dtype, block) for name, t, block in local_weights]
        tensors = [[t] for _, t, _ in local_weights]
        if signature == self._signature:
            self._synchronizer.bind_weights(tensors)
            self._weights_bound = True
            return True
        bind_ip = NodeProbeMixin._get_node_ip()
        self._synchronizer = new_weight_synchronizer(
            tensors, parallelism=self._parallelism, bind_ip=bind_ip
        )
        self._weights_bound = True
        assert self._controller_address is not None
        register_trainer_weights(
            controller_address=self._controller_address,
            rank=dist.get_rank(),
            local_weights=local_weights,
            synchronizer=self._synchronizer,
            bind_ip=bind_ip,
        )
        self._signature = signature
        return False

    def _assert_engines_supported(self) -> None:
        assert_engines_supported(list(self.cell_updaters_of_cell_id.values()))

    def _push(
        self,
        *,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str],
        sync_uuid: int,
    ) -> dict[str, float]:
        timings: dict[str, float] = {}
        updaters = [u for u in self.cell_updaters_of_cell_id.values() if not u.is_errored]
        if not updaters:
            raise RuntimeError("[tpu-sync] no healthy rollout engines available for weight sync")
        t_init0 = time.perf_counter()
        just_initialized = False
        if not self._receivers_registered:
            self._assert_engines_supported()
            updaters = call_plugin_engines(
                updaters,
                "tpu_sync.init_receiver",
                lambda updater: dict(
                    controller_address=self._controller_address,
                    job_name=engine_job_name(updater.cell_id),
                    weight_shapes=weight_shapes,
                    weight_dtypes=weight_dtypes,
                    parallelism=self._parallelism,
                    release_staging_hbm=self._release_staging_hbm,
                    transfer_timeout_s=self.args.update_weight_engine_request_timeout,
                ),
                flush_cache=False,
                label="tpu-sync",
            )
            self._receivers_registered = True
            just_initialized = True
        timings["tpu_sync/init_receiver_s"] = time.perf_counter() - t_init0

        t_prep0 = time.perf_counter()
        if self._release_staging_hbm and not just_initialized:
            updaters = call_plugin_engines(
                updaters,
                "tpu_sync.prepare_receive",
                lambda _updater: {"sync_uuid": sync_uuid},
                flush_cache=False,
                label="tpu-sync",
            )
        timings["tpu_sync/prepare_receive_s"] = time.perf_counter() - t_prep0

        t_xfer0 = time.perf_counter()
        assert self._controller is not None
        try:
            self._controller.wait_and_transfer(
                src_ranks=dist.get_world_size(),
                dst_units_by_cell={u.cell_id: self._engine_tp_sizes[u.cell_id] for u in updaters},
                sync_uuid=sync_uuid,
                parallelism=self._parallelism,
                group_size=self._group_size,
                registration_timeout_s=self._registration_timeout_s,
                transfer_timeout_s=self.args.update_weight_engine_request_timeout,
            )
        except TimeoutError:
            err = TimeoutError(
                f"[tpu-sync] transfer sync#{sync_uuid} timed out after "
                f"{self.args.update_weight_engine_request_timeout}s"
            )
            for updater in updaters:
                if not updater.is_errored:
                    updater.mark_errored(err)
            timings["tpu_sync/d2h_net_s"] = time.perf_counter() - t_xfer0
            return timings
        timings["tpu_sync/d2h_net_s"] = time.perf_counter() - t_xfer0

        t_inst0 = time.perf_counter()
        call_plugin_engines(
            updaters,
            "tpu_sync.install",
            lambda _updater: {
                "sync_uuid": sync_uuid,
                "timeout_s": self.args.update_weight_engine_request_timeout,
            },
            flush_cache=False,
            label="tpu-sync",
        )
        timings["tpu_sync/engine_install_s"] = time.perf_counter() - t_inst0
        return timings
