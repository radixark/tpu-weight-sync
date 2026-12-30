# SPDX-License-Identifier: Apache-2.0
"""Miles custom weight-transfer protocol for shared-slice ICI transfer."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.timer import timer

from tpu_weight_sync.ici import shared_slice


class UpdateWeightIci(WeightTransferProtocol):
    """Device-to-device weight sync over the ICI links of a TPU slice shared with engines."""

    # Every trainer rank sends whole dense tensors, so it must hold every PP stage's.
    required_placement = WeightUpdatePlacement(gather_pp=True)
    # Each paired trainer rank sends its own EP experts directly to its paired engine rank.
    yields_rank_local_experts = True

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self.group_name = "miles-ici"
        self._streaming = False
        self._pending_load = None

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        from miles.utils.hf_utils.config import load_hf_config

        assert args.train_backend == "torchtitan", (
            "ICI weight transfer is implemented for the torchtitan trainer only."
        )
        assert not args.colocate, (
            "ICI weight transfer needs the engine on its own devices of the shared slice."
        )
        assert args.lora_rank <= 0, "LoRA weight sync is not supported for ICI weight transfer."
        assert (
            not args.use_critic
        ), "ICI weight transfer joins one trainer job to the slice; a critic would be a second."
        assert not args.use_fault_tolerance, (
            "ICI weight transfer cannot reconnect a restarted engine to the slice."
        )
        if shared_slice.spec(shared_slice.TRAINER_ENV_VAR) is None:
            raise ValueError(
                f"{cls.__name__} needs {shared_slice.TRAINER_ENV_VAR} on the trainer, "
                "naming the slice it shares with the engine"
            )
        hf_config = load_hf_config(args.hf_checkpoint).get_text_config()
        is_moe = any(
            getattr(hf_config, name, None)
            for name in ("n_routed_experts", "num_experts", "num_local_experts")
        )
        trainer_ranks = args.actor_num_nodes * args.actor_num_gpus_per_node
        shard_group = trainer_ranks // args.dp_replicate_size
        # a train-only run (--debug-train-only, set by --load-debug-rollout-data) starts no engine that
        # receives weights, and miles zeroes --rollout-num-gpus after this check; its stale engine size
        # must not refuse the run. An engine that does join is checked again in connect.
        receives_weights = is_moe and not args.debug_train_only
        assert not receives_weights or args.sglang_ep_size == args.rollout_num_gpus_per_engine == shard_group, (
            f"ICI weight transfer of a MoE model needs engines of {shard_group} devices (one per rank of the "
            f"trainer's expert shard group: {trainer_ranks} trainer ranks / --dp-replicate-size "
            f"{args.dp_replicate_size}) with --sglang-ep-size {shard_group}, got {args.rollout_num_gpus_per_engine} "
            f"devices per engine and --sglang-ep-size {args.sglang_ep_size}; other expert splits would keep stale "
            "experts."
        )

    @classmethod
    def before_distributed_init(cls, args: Namespace, *, job_rank: int, job_size: int) -> None:
        shared = shared_slice.spec(shared_slice.TRAINER_ENV_VAR)
        if shared is not None:
            shared_slice.join_trainer(shared, job_rank=job_rank, job_size=job_size)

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
        shared = shared_slice.spec(shared_slice.TRAINER_ENV_VAR)
        if shared is None:
            raise ValueError(f"{shared_slice.TRAINER_ENV_VAR} must be set for ICI weight transfer")
        trainer_size = dist.get_world_size()
        engine_slice_ranks = [
            trainer_size + offset + rank
            for offset, count in zip(engine_gpu_offsets or (), engine_gpu_counts or (), strict=True)
            for rank in range(count)
        ]
        if shared.rank_offset != 0 or not engine_slice_ranks or max(engine_slice_ranks) >= shared.size:
            raise ValueError(
                "ICI weight transfer puts the trainer at slice ranks 0.. and its engines right after: "
                f"slice rank offset {shared.rank_offset} (must be 0), trainer ranks {trainer_size}, "
                f"engine devices {engine_gpu_counts} at offsets {engine_gpu_offsets}, slice size {shared.size}"
            )
        shard_group = trainer_size // self.args.backend.dp_replicate_size
        if self.args.sglang.actor_value("ep_size") > 1 and (
            set(engine_gpu_counts or ()) != {shard_group}
            or any(offset % shard_group for offset in (engine_gpu_offsets or ()))
        ):
            raise ValueError(
                f"ICI weight transfer of a MoE model needs every engine to have {shard_group} devices "
                f"(one per rank of the trainer's expert shard group: {trainer_size} trainer ranks / "
                f"--dp-replicate-size {self.args.backend.dp_replicate_size}) at an offset that is a "
                f"multiple of {shard_group}, got {engine_gpu_counts} at offsets {engine_gpu_offsets}"
            )
        source_of = shared_slice.pair_sources(
            list(range(trainer_size)),
            engine_slice_ranks,
            strategy="offset",
        )
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(
            self.args, rollout_engines, engine_cell_ids
        )
        self.is_sender = True
        self._selector = selector
        self._dst_slice_ranks = [dst for dst, src in source_of.items() if src == dist.get_rank()]
        shared_slice.reset_tags()
        if dist.get_rank() == 0:
            shared_slice.post_sources(source_of)
            if self.args.backend.titan_fp8_recipe is not None:
                _assert_engines_serve_fp8(self.cell_updaters_of_cell_id)
            futures = [
                updater.submit_client_call(
                    "init_weights_update_group",
                    master_address=shared.store_host,
                    master_port=shared.store_port,
                    rank_offset=0,
                    world_size=shared.size,
                    group_name=self.group_name,
                    backend=shared_slice.BACKEND_NAME,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
            async_utils.wait_futures(futures)

    def begin_sync(self, weight_version: int, iter_buckets) -> bool:
        if self._pending_load is not None:
            raise RuntimeError("Previous ICI bucket has not finished loading")
        self._streaming = True
        return True

    def after_base_weights(self) -> None:
        self._streaming = False
        if self._pending_load is not None:
            self._finish_load()

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        names = [name for name, _ in bucket]
        pack_error = None
        packed: torch.Tensor | None = None
        try:
            if self._dst_slice_ranks or dist.get_rank() == 0:
                # Pack into one materialized 1D int16 PjRtBuffer: avoids 3D XLA tile-padding
                # mismatches (e.g., Qwen3.5 conv1d.weight) and torch_tpu CrossHostSendBuffers
                # segfaults on dtype views.
                packed = shared_slice.pack([tensor for _, tensor in bucket])
        except Exception as error:  # noqa: BLE001 - agreed across ranks in _finish_load
            pack_error = error
        self._finish_load(pack_error)
        futures = []
        if dist.get_rank() == 0:
            futures = [
                updater.submit_client_call(
                    "update_weights_from_distributed",
                    names=names,
                    dtypes=[tensor.dtype for _, tensor in bucket],
                    shapes=[tensor.shape for _, tensor in bucket],
                    selector=self._selector,
                    group_name=self.group_name,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
        with timer("ici_send"):
            for dst_slice_rank in self._dst_slice_ranks:
                shared_slice.send(packed, dst_slice_rank, names=names)
        self._pending_load = futures, packed
        if not self._streaming:
            self._finish_load()

    def _finish_load(self, pack_error: Exception | None = None) -> None:
        pending = self._pending_load
        self._pending_load = None
        with timer("ici_engine_load"):
            engine_error = None
            if pending is not None and pending[0]:
                try:
                    check_weight_sync_results(async_utils.wait_futures(pending[0]), is_lora=False)
                except Exception as error:  # noqa: BLE001 - re-raised after all ranks agree
                    engine_error = error
            status = torch.tensor([engine_error is None, pack_error is None], dtype=torch.int32)
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if engine_error is not None:
            raise engine_error
        if pack_error is not None:
            raise pack_error
        if not status[0].item():
            raise RuntimeError("the engine failed to load an ICI weight bucket (see trainer rank 0)")
        if not status[1].item():
            raise RuntimeError("another trainer rank failed to pack an ICI weight bucket")


def _assert_engines_serve_fp8(cell_updaters_of_cell_id: dict) -> None:
    for cell_id, updater in cell_updaters_of_cell_id.items():
        server_info = updater.submit_client_call("get_server_info").result()
        quantization = None if server_info is None else server_info.get("quantization")
        if quantization != "fp8":
            raise ValueError(
                f"--titan-fp8-recipe trains with W8A8 FP8 linears, but rollout engine {cell_id} serves "
                f"--quantization {quantization}; launch it with --quantization fp8 --tpu-fp8-runtime channelwise"
            )
