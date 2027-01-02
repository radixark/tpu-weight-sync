# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the Miles ICI protocol's MoE engine layout: startup flags, connect, model config."""

from __future__ import annotations

import json
import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("miles")

from tpu_weight_sync.ici import shared_slice  # noqa: E402
from tpu_weight_sync.integrations.miles.ici import UpdateWeightIci  # noqa: E402

_SHARD_GROUP = "trainer's expert shard group"
_WIDE_GROUP = "experts divisible by"
_NO_PP = "--pipeline-model-parallel-size 1, got 2: miles' local-experts export"
_ONE_SIZE = "engines of one size k"
_RANK_0_REFUSED = "trainer rank 0 refused the rollout engines"
_NO_GLOO = "tpu_weight_sync.integrations.miles.ici.get_gloo_group"


class _Store:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def set(self, key: str, value: str) -> None:
        self.values[key] = value


class _Backend:
    def send(self, tensors, dst, tag):
        return self

    def wait(self) -> None:
        pass


class _Engine:
    """The rollout engine's RPC surface as the trainer's cell updater calls it."""

    def __init__(self, ep_size: int | None = None) -> None:
        self.ep_size = ep_size

    async def get_server_info(self) -> dict:
        info = {"quantization": None}
        if self.ep_size is not None:
            info["ep_size"] = self.ep_size
        return info

    async def init_weights_update_group(self, **kwargs) -> dict:
        return {"success": True}

    async def update_weights_from_distributed(self, **kwargs) -> dict:
        return {"success": True}


class _FakeGloo:
    """``dist.all_reduce`` over threads standing in for the trainer ranks: MIN across them, in place.

    Each barrier's action runs once all ranks arrived, before any is released, so the reduced value is ready
    when a rank reads it and the inputs are cleared before a rank can start the next collective.
    """

    def __init__(self, world_size: int, *, timeout: float = 10.0) -> None:
        self._values: list[torch.Tensor] = []
        self._result: torch.Tensor | None = None
        self._lock = threading.Lock()
        self._gather = threading.Barrier(world_size, action=self._reduce, timeout=timeout)
        self._release = threading.Barrier(world_size, action=self._values.clear, timeout=timeout)

    def _reduce(self) -> None:
        self._result = torch.stack(self._values).min(dim=0).values

    def all_reduce(self, tensor: torch.Tensor, op=None, group=None) -> None:
        with self._lock:
            self._values.append(tensor.clone())
        self._gather.wait()
        tensor.copy_(self._result)
        self._release.wait()


@pytest.fixture
def membership():
    membership = shared_slice._Membership(backend=_Backend(), store=_Store(), slice_rank=0)
    with patch.object(shared_slice, "_membership", membership):
        yield membership


def _checkpoint(tmp_path, *, num_experts: int) -> str:
    """A checkpoint directory with the config.json of a MoE model, or of a dense one for ``num_experts=0``."""
    config = {"model_type": "qwen3_moe", "num_hidden_layers": 2, "num_experts": num_experts}
    if not num_experts:
        config = {"model_type": "qwen3", "num_hidden_layers": 2}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _trainer_args(
    hf_checkpoint: str,
    *,
    rollout_num_gpus_per_engine: int,
    dp_replicate_size: int = 1,
    pipeline_size: int = 1,
) -> Namespace:
    """The trainer-side args ``connect`` reads."""
    return Namespace(
        hf_checkpoint=hf_checkpoint,
        update_weight_engine_request_timeout=10,
        rollout_num_gpus_per_engine=rollout_num_gpus_per_engine,
        ft_components=(),
        backend=SimpleNamespace(
            titan_fp8_recipe=None,
            dp_replicate_size=dp_replicate_size,
            pipeline_model_parallel_size=pipeline_size,
        ),
    )


def _engines_on_a_slice(
    trainer_size: int,
    engine_gpu_counts: tuple[int, ...],
    engine_gpu_offsets: tuple[int, ...] | None,
    reported_ep_sizes: tuple[int | None, ...] | None,
) -> tuple[list[_Engine], list[int], list[str], shared_slice.SharedSlice]:
    """Engines of the given sizes laid out after the trainer, on a slice that fits them."""
    if engine_gpu_offsets is None:
        engine_gpu_offsets = tuple(sum(engine_gpu_counts[:index]) for index in range(len(engine_gpu_counts)))
    if reported_ep_sizes is None:
        reported_ep_sizes = (None,) * len(engine_gpu_counts)
    slice_size = trainer_size + max(
        offset + count for offset, count in zip(engine_gpu_offsets, engine_gpu_counts)
    )
    shared = shared_slice.SharedSlice(0, slice_size, "localhost", 29600)
    engines = [_Engine(ep_size) for ep_size in reported_ep_sizes]
    cell_ids = [f"cell-{index}" for index in range(len(engine_gpu_counts))]
    return engines, list(engine_gpu_offsets), cell_ids, shared


def _connected_protocol(
    hf_checkpoint: str,
    *,
    trainer_size: int,
    engine_gpu_counts: tuple[int, ...],
    engine_gpu_offsets: tuple[int, ...] | None = None,
    dp_replicate_size: int = 1,
    pipeline_size: int = 1,
    rollout_num_gpus_per_engine: int | None = None,
    reported_ep_sizes: tuple[int | None, ...] | None = None,
) -> tuple[UpdateWeightIci, dict[int, int]]:
    """Connect rank 0 of ``trainer_size`` to engines laid out after it on a slice that fits them.

    Returns the protocol and the pairing it posted (engine slice rank -> trainer slice rank). The one rank
    stands alone, so the status all-reduce of ``connect`` is a no-op here (``_FakeGloo`` joins ranks).
    """
    protocol = UpdateWeightIci(
        _trainer_args(
            hf_checkpoint,
            rollout_num_gpus_per_engine=rollout_num_gpus_per_engine or engine_gpu_counts[0],
            dp_replicate_size=dp_replicate_size,
            pipeline_size=pipeline_size,
        )
    )
    engines, offsets, cell_ids, shared = _engines_on_a_slice(
        trainer_size, engine_gpu_counts, engine_gpu_offsets, reported_ep_sizes
    )
    with (
        patch.object(shared_slice, "spec", return_value=shared),
        patch("torch.distributed.get_world_size", return_value=trainer_size),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce"),
        patch(_NO_GLOO, return_value=None),
    ):
        protocol.connect(engines, list(engine_gpu_counts), offsets, cell_ids, None, None, "all")
    store = shared_slice._membership.store
    posted = {
        int(key.split(":")[1]): int(value)
        for key, value in store.values.items()
        if key.startswith("source_rank:")
    }
    return protocol, posted


def test_moe_engines_of_mixed_sizes_are_refused(membership, tmp_path):
    """Engines of one size k dividing the trainer's 4 ranks split experts alike; mixed sizes keep stale ones."""
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    for counts in [(4, 2), (2, 4)]:
        with pytest.raises(ValueError, match=_ONE_SIZE):
            _connected_protocol(checkpoint, trainer_size=4, engine_gpu_counts=counts)
    _connected_protocol(checkpoint, trainer_size=4, engine_gpu_counts=(4, 4))
    _connected_protocol(checkpoint, trainer_size=4, engine_gpu_counts=(2, 2))


def test_a_dense_model_connects_engines_of_any_size(membership, tmp_path):
    """Without routed experts every rank sends whole tensors; engine sizes and offsets are free."""
    checkpoint = _checkpoint(tmp_path, num_experts=0)
    _connected_protocol(checkpoint, trainer_size=4, engine_gpu_counts=(4, 2, 3), engine_gpu_offsets=(0, 5, 8))


@pytest.mark.parametrize(
    ("rollout_num_gpus_per_engine", "accepted"), [(2, True), (4, False)], ids=["EP2", "EP4"]
)
def test_moe_engines_must_report_the_configured_engine_size(
    membership, tmp_path, rollout_num_gpus_per_engine, accepted
):
    """The trainer splits its experts by --rollout-num-gpus-per-engine: two EP2 engines behind 4 trainer ranks
    configured as EP4 would each get only half of the experts their EP ranks load."""
    connect = dict(
        trainer_size=4,
        engine_gpu_counts=(2, 2),
        rollout_num_gpus_per_engine=rollout_num_gpus_per_engine,
    )
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    if accepted:
        _connected_protocol(checkpoint, **connect)
        return
    with pytest.raises(ValueError, match=r"k = --rollout-num-gpus-per-engine \(4\)"):
        _connected_protocol(checkpoint, **connect)


@pytest.mark.parametrize(
    ("reported_ep_sizes", "accepted"),
    [((2, 2), True), ((None, None), True), ((2, 4), False)],
    ids=["EP2", "unreported", "EP4"],
)
def test_moe_engines_must_run_the_expert_parallel_size_the_trainer_sends(
    membership, tmp_path, reported_ep_sizes, accepted
):
    """An engine of k devices that serves with a different --ep-size loads other experts on each rank than the
    trainer sends it; an engine that does not report its size is trusted to the startup flags."""
    connect = dict(trainer_size=4, engine_gpu_counts=(2, 2), reported_ep_sizes=reported_ep_sizes)
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    if accepted:
        _connected_protocol(checkpoint, **connect)
        return
    with pytest.raises(ValueError, match="rollout engine cell-1 reports ep_size 4"):
        _connected_protocol(checkpoint, **connect)


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "refused"])
def test_rank_0s_engine_check_reaches_every_trainer_rank(membership, tmp_path, accepted):
    """Rank 0 alone reads the engines; miles barriers all ranks right after connect, so its refusal must reach
    them (status all-reduce over gloo) or ranks 1.. hang there. Four threads stand in for four trainer ranks
    behind two EP2 engines, one of which reports ep_size 4 in the refused case."""
    trainer_size = 4
    engine_gpu_counts = (2, 2)
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    engines, offsets, cell_ids, shared = _engines_on_a_slice(
        trainer_size, engine_gpu_counts, None, (2, 2) if accepted else (2, 4)
    )
    gloo = _FakeGloo(trainer_size)
    rank_of_thread = threading.local()
    outcomes: dict[int, BaseException | None] = {}

    def connect(rank: int) -> None:
        rank_of_thread.rank = rank
        protocol = UpdateWeightIci(_trainer_args(checkpoint, rollout_num_gpus_per_engine=2))
        try:
            protocol.connect(engines, list(engine_gpu_counts), offsets, cell_ids, None, None, "all")
        except BaseException as error:  # noqa: BLE001 - asserted below, per rank
            outcomes[rank] = error
        else:
            outcomes[rank] = None

    threads = [threading.Thread(target=connect, args=(rank,), daemon=True) for rank in range(trainer_size)]
    with (
        patch.object(shared_slice, "spec", return_value=shared),
        patch("torch.distributed.get_world_size", return_value=trainer_size),
        patch("torch.distributed.get_rank", side_effect=lambda: rank_of_thread.rank),
        patch("torch.distributed.all_reduce", side_effect=gloo.all_reduce),
        patch(_NO_GLOO, return_value=None),
    ):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
    assert not any(thread.is_alive() for thread in threads), "a trainer rank hung in connect"
    assert sorted(outcomes) == list(range(trainer_size))
    if accepted:
        assert all(error is None for error in outcomes.values())
        return
    assert isinstance(outcomes[0], ValueError)
    assert "rollout engine cell-1 reports ep_size 4" in str(outcomes[0])
    for rank in range(1, trainer_size):
        assert isinstance(outcomes[rank], RuntimeError), outcomes[rank]
        assert _RANK_0_REFUSED in str(outcomes[rank])


def test_engines_are_paired_in_slice_order_so_every_trainer_rank_feeds_one_device(membership, tmp_path):
    """Two EP2 engines with a gap between them still take trainer ranks 0-3 one each (positional pairing);
    EP rank j of each engine hears from a trainer rank i with i % 2 == j."""
    _, posted = _connected_protocol(
        _checkpoint(tmp_path, num_experts=8),
        trainer_size=4,
        engine_gpu_counts=(2, 2),
        engine_gpu_offsets=(0, 4),
    )
    assert posted == {4: 0, 5: 1, 8: 2, 9: 3}


@pytest.mark.parametrize(
    ("engine_gpu_counts", "engine_gpu_offsets", "accepted"),
    [
        # HSDP 2 x 4 behind two EP4 engines: shard s of replica j feeds EP rank s of engine j
        ((4, 4), (0, 4), True),
        # a third engine fans out from replica 0, which holds the same experts in the same order
        ((4, 4, 4), (0, 4, 8), True),
        # four EP2 engines: each EP rank's experts are gathered from two shards of its replica
        ((2, 2, 2, 2), (0, 2, 4, 6), True),
        # the pairing is positional, so an engine behind unused devices still starts at trainer rank 0
        ((4,), (2,), True),
        # one engine as large as the trainer would get each EP rank's experts from a 4-way split of 8
        ((8,), (0,), False),
        # an EP3 engine does not divide a shard group of 4
        ((3,), (0,), False),
        # engines of different sizes split the experts differently
        ((4, 2), (0, 4), False),
    ],
)
def test_a_moe_engine_under_hsdp_divides_a_shard_group(
    membership, tmp_path, engine_gpu_counts, engine_gpu_offsets, accepted
):
    """Under HSDP each replica's shard group holds every expert once, so an engine of k devices, k dividing the
    shard group, gets its EP ranks' experts from one group; anything else keeps experts stale."""
    connect = dict(
        trainer_size=8,
        engine_gpu_counts=engine_gpu_counts,
        engine_gpu_offsets=engine_gpu_offsets,
        dp_replicate_size=2,
    )
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    if accepted:
        _connected_protocol(checkpoint, **connect)
        return
    with pytest.raises(ValueError, match="that divides the trainer's expert shard group"):
        _connected_protocol(checkpoint, **connect)


@pytest.mark.parametrize(
    ("pipeline_size", "engine_gpu_counts", "num_experts", "accepted"),
    [(2, (4, 4), 8, False), (2, (8,), 8, False), (1, (8,), 8, True), (2, (4, 4), 0, True)],
    ids=["pp2-EP4", "pp2-EP8", "pp1-EP8", "pp2-dense"],
)
def test_a_moe_model_takes_no_pipeline_stages(
    membership, tmp_path, pipeline_size, engine_gpu_counts, num_experts, accepted
):
    """miles' local-experts export yields only each pipeline stage's own layers, so a MoE model over ICI is
    refused with pipeline stages whatever the engine size; a dense model gathers its stages and is free."""
    connect = dict(trainer_size=8, engine_gpu_counts=engine_gpu_counts, pipeline_size=pipeline_size)
    checkpoint = _checkpoint(tmp_path, num_experts=num_experts)
    if accepted:
        _connected_protocol(checkpoint, **connect)
        return
    with pytest.raises(ValueError, match=_NO_PP):
        _connected_protocol(checkpoint, **connect)


def test_connect_names_a_replica_count_that_does_not_split_the_trainer(membership, tmp_path):
    """A --dp-replicate-size that does not divide the trainer ranks is named, not floored into a wrong group."""
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    with pytest.raises(ValueError, match="8 trainer ranks do not split into --dp-replicate-size 3"):
        _connected_protocol(checkpoint, trainer_size=8, engine_gpu_counts=(4,), dp_replicate_size=3)
    with pytest.raises(ValueError, match="--dp-replicate-size must be at least 1"):
        _connected_protocol(checkpoint, trainer_size=8, engine_gpu_counts=(4,), dp_replicate_size=0)


def _startup_args(
    hf_checkpoint: str,
    *,
    trainer_ranks: int,
    engine_devices: int,
    dp_replicate: int = 1,
    pp: int = 1,
    sglang_ep_size: int | None = None,
    train_only: bool = False,
) -> Namespace:
    """The parsed flags ``validate_args`` reads, for a one-node trainer behind EP engines of ``engine_devices``."""
    return Namespace(
        train_backend="torchtitan",
        colocate=False,
        lora_rank=0,
        use_critic=False,
        use_fault_tolerance=False,
        hf_checkpoint=hf_checkpoint,
        actor_num_nodes=1,
        actor_num_gpus_per_node=trainer_ranks,
        dp_replicate_size=dp_replicate,
        rollout_num_gpus_per_engine=engine_devices,
        sglang_ep_size=engine_devices if sglang_ep_size is None else sglang_ep_size,
        pipeline_model_parallel_size=pp,
        debug_train_only=train_only,
    )


@pytest.mark.parametrize(
    ("trainer_ranks", "engine_devices", "dp_replicate", "num_experts", "pp", "refusal"),
    [
        (4, 4, 1, 8, 1, None),
        (2, 4, 1, 8, 1, _SHARD_GROUP),
        (4, 2, 1, 8, 1, None),
        (8, 4, 2, 8, 1, None),
        (8, 8, 2, 8, 1, _SHARD_GROUP),
        (8, 2, 2, 8, 1, None),
        (6, 4, 1, 8, 1, _SHARD_GROUP),
        # a group wider than the engine needs the experts split evenly over it
        (8, 2, 1, 12, 1, _WIDE_GROUP),
        # the engine is the shard group: the export still needs an even expert split over it
        (8, 8, 1, 12, 1, _WIDE_GROUP),
        (8, 8, 1, 16, 1, None),
        # pipeline stages are refused for every MoE layout: the export yields only a stage's own layers
        (8, 2, 1, 8, 2, _NO_PP),
        (8, 4, 1, 8, 2, _NO_PP),
        (8, 8, 1, 8, 2, _NO_PP),
    ],
)
def test_startup_refuses_engines_that_do_not_divide_the_expert_shard_group(
    tmp_path, monkeypatch, trainer_ranks, engine_devices, dp_replicate, num_experts, pp, refusal
):
    """Engine EP rank j's experts come from the trainer's expert shard group (all trainer ranks, or one replica's
    dp_shard ranks under HSDP), so an engine must be that group or a whole fraction of it; any other size would
    leave experts stale. A wider group is refused at startup when the export would refuse it only at the first
    sync, a MoE model with pipeline stages is refused outright, and the message names the value that failed."""
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, f"0,{trainer_ranks + engine_devices},localhost:29600")
    args = _startup_args(
        _checkpoint(tmp_path, num_experts=num_experts),
        trainer_ranks=trainer_ranks,
        engine_devices=engine_devices,
        dp_replicate=dp_replicate,
        pp=pp,
    )
    if refusal is None:
        UpdateWeightIci.validate_args(args)
        return
    with pytest.raises((AssertionError, ValueError), match=refusal):
        UpdateWeightIci.validate_args(args)


def test_startup_names_an_engine_size_or_replica_count_it_cannot_divide_by(tmp_path, monkeypatch):
    """Flags that miles validates only later must not reach a division here: no ZeroDivisionError, no floored
    shard group."""
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, "0,12,localhost:29600")
    checkpoint = _checkpoint(tmp_path, num_experts=8)
    with pytest.raises(ValueError, match="--rollout-num-gpus-per-engine must be at least 1"):
        UpdateWeightIci.validate_args(_startup_args(checkpoint, trainer_ranks=8, engine_devices=0))
    with pytest.raises(ValueError, match="--dp-replicate-size must be at least 1"):
        UpdateWeightIci.validate_args(
            _startup_args(checkpoint, trainer_ranks=8, engine_devices=4, dp_replicate=0)
        )
    with pytest.raises(ValueError, match="8 trainer ranks do not split into --dp-replicate-size 3"):
        UpdateWeightIci.validate_args(
            _startup_args(checkpoint, trainer_ranks=8, engine_devices=4, dp_replicate=3)
        )
    with pytest.raises(ValueError, match="--pipeline-model-parallel-size must be at least 1"):
        UpdateWeightIci.validate_args(_startup_args(checkpoint, trainer_ranks=8, engine_devices=4, pp=0))


def test_startup_requires_the_engine_to_split_experts_over_all_its_devices(tmp_path, monkeypatch):
    """--sglang-ep-size below the engine size would leave each EP rank with more experts than its trainer rank
    sends."""
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, "0,12,localhost:29600")
    args = _startup_args(
        _checkpoint(tmp_path, num_experts=8), trainer_ranks=8, engine_devices=4, sglang_ep_size=2
    )
    with pytest.raises(AssertionError, match="--sglang-ep-size 2"):
        UpdateWeightIci.validate_args(args)


@pytest.mark.parametrize("train_only", [False, True], ids=["engines", "train_only"])
def test_moe_engine_layout_applies_only_when_engines_receive_the_weights(tmp_path, monkeypatch, train_only):
    """A train-only run starts no engine that receives weights, so no engine layout has to match the trainer's
    expert shards; with engines, a 3-device engine behind 8 trainer ranks would keep stale experts."""
    # the slice holds the 8 trainer ranks, plus the 3-device engine when one receives weights
    slice_size = 8 if train_only else 11
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, f"0,{slice_size},localhost:29600")
    args = _startup_args(
        _checkpoint(tmp_path, num_experts=8), trainer_ranks=8, engine_devices=3, train_only=train_only
    )
    if train_only:
        UpdateWeightIci.validate_args(args)
        return
    with pytest.raises(AssertionError, match=_SHARD_GROUP):
        UpdateWeightIci.validate_args(args)


def test_a_dense_model_takes_engines_of_any_size(tmp_path, monkeypatch):
    """Without routed experts every rank sends whole tensors; the engine size is free."""
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, "0,12,localhost:29600")
    UpdateWeightIci.validate_args(
        _startup_args(_checkpoint(tmp_path, num_experts=0), trainer_ranks=4, engine_devices=8, pp=2)
    )


def _model_config(model_name: str, flavor: str, hf_assets_path: str):
    """A torchtitan model config as Miles builds it from the trainer flags, on one rank."""
    from miles.backends.torchtitan_utils import config as titan_config

    args = Namespace(
        backend=SimpleNamespace(
            titan_model_name=model_name,
            titan_model_flavor=flavor,
            seq_length=4096,
            titan_moe_capacity_factor=None,
        )
    )
    return titan_config.build_model_config(
        args, parallelism=titan_config.ParallelismConfig(), hf_assets_path=hf_assets_path
    )


def test_model_config_refuses_split_experts_from_a_group_wider_than_the_engine(tmp_path):
    """Only grouped experts (Qwen3.5) are gathered across a shard group; an adapter that splits experts per rank
    (GLM-4.7-Flash) fails before the load unless each engine is the whole group, or no engine receives weights.
    Pipeline stages are refused for both: the local-experts export yields only a stage's own layers."""
    pytest.importorskip("torchtitan")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "tie_word_embeddings": False}))
    grouped = _model_config("qwen3_5", "debugmodel_moe", str(tmp_path))
    split = _model_config("glm4_moe_lite", "4layer", str(tmp_path))

    def args(engine_size: int, *, pp: int = 1, train_only: bool = False) -> Namespace:
        return Namespace(
            backend=SimpleNamespace(dp_replicate_size=1, pipeline_model_parallel_size=pp),
            rollout_num_gpus_per_engine=engine_size,
            debug_train_only=train_only,
        )

    with patch("torch.distributed.get_world_size", return_value=4):
        UpdateWeightIci.validate_model_config(args(2), grouped)
        UpdateWeightIci.validate_model_config(args(4), split)
        UpdateWeightIci.validate_model_config(args(2, train_only=True), split)
        UpdateWeightIci.validate_model_config(args(2, pp=2, train_only=True), grouped)
        with pytest.raises(ValueError, match="regroups grouped experts only"):
            UpdateWeightIci.validate_model_config(args(2), split)
        for model_config in (grouped, split):
            with pytest.raises(ValueError, match=_NO_PP):
                UpdateWeightIci.validate_model_config(args(2, pp=2), model_config)
            with pytest.raises(ValueError, match=_NO_PP):
                UpdateWeightIci.validate_model_config(args(4, pp=2), model_config)
