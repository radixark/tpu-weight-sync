# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the Miles ICI protocol's startup flags."""

from __future__ import annotations

import json
from argparse import Namespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("miles")

from tpu_weight_sync.ici import shared_slice  # noqa: E402
from tpu_weight_sync.integrations.miles.ici import UpdateWeightIci  # noqa: E402


def _startup_args(
    hf_checkpoint: str, *, trainer_ranks: int, engine_devices: int, train_only: bool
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
        dp_replicate_size=1,
        rollout_num_gpus_per_engine=engine_devices,
        sglang_ep_size=engine_devices,
        debug_train_only=train_only,
    )


@pytest.mark.parametrize("train_only", [False, True], ids=["engines", "train_only"])
def test_moe_engine_layout_applies_only_when_engines_receive_the_weights(tmp_path, monkeypatch, train_only):
    """A train-only run starts no engine that receives weights, so no engine layout has to match the trainer's
    expert shards; with engines, a 4-device engine behind 8 trainer ranks would keep stale experts."""
    # the slice holds the 8 trainer ranks, plus the 4-device engine when one receives weights
    monkeypatch.setenv(shared_slice.TRAINER_ENV_VAR, f"0,{8 if train_only else 12},localhost:29600")
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 2, "num_experts": 8})
    )
    args = _startup_args(str(tmp_path), trainer_ranks=8, engine_devices=4, train_only=train_only)
    if train_only:
        UpdateWeightIci.validate_args(args)
        return
    with pytest.raises(AssertionError, match="needs engines of 8 devices"):
        UpdateWeightIci.validate_args(args)


def test_send_bucket_packs_tensors_into_single_1d_int16_buffer(monkeypatch):
    """Ensure UpdateWeightIci.send_bucket() packs buckets (incl. 3D conv1d) into one 1D int16 buffer."""
    torch = pytest.importorskip("torch")
    from unittest.mock import patch

    import tpu_weight_sync.integrations.miles.ici as ici_mod

    sent = []
    proto = UpdateWeightIci.__new__(UpdateWeightIci)
    proto._dst_slice_ranks = [4]
    proto._pending_load = None
    proto._streaming = True
    proto.cell_updaters_of_cell_id = {}
    proto._selector = "all"
    proto.group_name = "ici"

    def _fake_send(payload, dst_slice_rank, *, names):
        sent.append((payload, dst_slice_rank, names))

    monkeypatch.setattr(shared_slice, "send", _fake_send)
    with (
        patch.object(ici_mod.dist, "get_rank", return_value=0),
        patch.object(ici_mod.dist, "all_reduce"),
        patch.object(ici_mod, "get_gloo_group", return_value=None),
    ):
        proto.send_bucket(
            [
                ("conv1d.weight", torch.randn(16, 1, 4, dtype=torch.bfloat16)),
                ("norm.weight", torch.randn(8, dtype=torch.float32)),
            ]
        )
    assert len(sent) == 1
    payload, dst, names = sent[0]
    assert isinstance(payload, torch.Tensor)
    assert payload.ndim == 1 and payload.dtype == torch.int16
    assert dst == 4
    assert names == ["conv1d.weight", "norm.weight"]
