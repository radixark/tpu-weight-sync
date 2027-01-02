# SPDX-License-Identifier: Apache-2.0
"""CPU checks for shared contracts, ici packing, raiden specs, and plugin metadata."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch

from tpu_weight_sync.contracts import NON_LAYER_UNIT, ShardBlock, SyncReceipt, WeightManifest, unit_of
from tpu_weight_sync.delta import sender as delta_sender
from tpu_weight_sync.ici import shared_slice
from tpu_weight_sync.raiden.receiver import build_receive_spec, unroll_grouped_expert


def test_contracts_and_codec_import_without_torch() -> None:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys; "
        f"sys.path.insert(0, {repo_src!r}); "
        "from tpu_weight_sync import contracts; "
        "from tpu_weight_sync.delta import codec; "
        "assert 'torch' not in sys.modules; "
        "assert 'miles' not in sys.modules; "
        "assert 'sglang' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_shard_block_has_single_owner() -> None:
    assert delta_sender.ShardBlock is ShardBlock


def test_unit_of_buckets_weight_names_and_module_paths_alike() -> None:
    # Qwen3.5 experts: the module path and the per-expert checkpoint names share a unit.
    assert unit_of("model.layers.12.mlp.experts") == 12
    assert unit_of("model.layers.12.mlp.experts.3.gate_proj.weight") == 12
    assert unit_of("model.language_model.layers.7.self_attn.q_proj.weight") == 7
    assert unit_of("layers.3.self_attn.q_proj") == 3
    assert unit_of("model.layers.3") == 3
    assert unit_of("lm_head.weight") == NON_LAYER_UNIT
    assert unit_of("model.sublayers.4.x") == NON_LAYER_UNIT
    assert unit_of("model.layers.4x.weight") == NON_LAYER_UNIT


def test_weight_manifest_and_sync_receipt_validation() -> None:
    manifest = WeightManifest(shapes={"w": (4, 8)}, dtypes={"w": "bfloat16"})
    assert manifest.shapes["w"] == (4, 8)
    with pytest.raises(ValueError, match="nonempty"):
        WeightManifest(shapes={"w": (4, 8)}, dtypes={})
    with pytest.raises(ValueError, match="same weights"):
        WeightManifest(shapes={"w": (4, 8)}, dtypes={"w": "bfloat16"}, placement={"other": ()})
    receipt = SyncReceipt(
        protocol="tpu-delta",
        attempt_id="a1",
        weight_version=3,
        snapshot_hashes={"c0": "h0"},
        stream_id="s1",
    )
    assert receipt.weight_version == 3


def test_ici_pack_roundtrip_and_alignment() -> None:
    t0 = torch.tensor([[1.0, -2.0, 3.5]], dtype=torch.bfloat16)
    t1 = torch.tensor([0.25, -0.5, 4.0, 8.0], dtype=torch.float32)
    regions = shared_slice.packed_regions([t0.numel(), t1.numel()], [t0.dtype, t1.dtype])
    assert regions == [(0, 4096), (4096, 4096)]
    packed = shared_slice.pack([t0, t1])
    assert packed.dtype == torch.int16
    assert packed.numel() == 8192 // 2
    got0 = packed[0 : t0.numel()].view(t0.dtype).view(t0.shape)
    got1 = packed[4096 // 2 : 4096 // 2 + t1.numel() * 2].view(t1.dtype).view(t1.shape)
    assert torch.equal(got0.view(torch.int16), t0.view(torch.int16))
    assert torch.equal(got1.view(torch.int32), t1.view(torch.int32))
    with pytest.raises(ValueError, match="16-bit"):
        shared_slice.pack([torch.ones(4, dtype=torch.uint8)])
    bucket = shared_slice.SharedSliceBucket([("w", t0)])
    assert bucket.incremental is True


def test_ici_spec_and_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(shared_slice.ENGINE_ENV_VAR, "8,16,10.0.0.1:29500")
    parsed = shared_slice.spec(shared_slice.ENGINE_ENV_VAR)
    assert parsed == shared_slice.SharedSlice(8, 16, "10.0.0.1", 29500)
    assert shared_slice.bucket_names_key(1, 9, 3) == "bucket_names:1:9:3"
    assert shared_slice.source_rank_key(9) == "source_rank:9"


def test_raiden_build_receive_spec_and_unroll() -> None:
    dense = build_receive_spec(
        "model.layers.0.mlp.up_proj.weight", [1024, 1024], "bfloat16", ep_size=4, ep_rank=2, tp_size=4, tp_rank=3
    )
    assert dense.gather_on_tp is True
    assert dense.local_shape == [256, 1024]
    assert dense.global_shard_indices == [3]

    small = build_receive_spec(
        "model.layers.0.input_layernorm.weight", [1024], "float32", ep_size=4, ep_rank=2, tp_size=4, tp_rank=3
    )
    assert small.gather_on_tp is False
    assert small.local_shape == [1024]

    grouped = build_receive_spec(
        "model.layers.0.mlp.experts.gate_up_proj",
        [8, 4, 2],
        "bfloat16",
        ep_size=4,
        ep_rank=2,
        tp_size=4,
        tp_rank=2,
    )
    assert grouped.first_expert == 4
    assert grouped.local_shape == [2, 4, 2]
    local_e = torch.arange(16, dtype=torch.bfloat16).view(2, 4, 2)
    unrolled = unroll_grouped_expert("model.layers.0.mlp.experts.gate_up_proj", local_e, first_expert=4)
    assert [name for name, _ in unrolled] == [
        "model.layers.0.mlp.experts.4.gate_proj.weight",
        "model.layers.0.mlp.experts.4.up_proj.weight",
        "model.layers.0.mlp.experts.5.gate_proj.weight",
        "model.layers.0.mlp.experts.5.up_proj.weight",
    ]
    assert torch.equal(unrolled[0][1], local_e[0, :2])
    assert torch.equal(unrolled[1][1], local_e[0, 2:])
    assert torch.equal(unrolled[2][1], local_e[1, :2])
    assert torch.equal(unrolled[3][1], local_e[1, 2:])

    grouped_keep = build_receive_spec(
        "model.layers.0.mlp.experts.gate_up_proj",
        [8, 4, 2],
        "bfloat16",
        ep_size=4,
        ep_rank=2,
        unroll_grouped_experts=False,
    )
    assert grouped_keep.first_expert is None


def test_pyproject_declares_sglang_entry_points() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    eps = data["project"]["entry-points"]
    assert eps["sglang_tpu.weight_update_handlers"]["tpu_weight_sync"] == (
        "tpu_weight_sync.integrations.sglang:get_handlers"
    )
    assert eps["sglang_tpu.weight_update_receivers"]["tpu_shared_slice"] == (
        "tpu_weight_sync.integrations.sglang:create_shared_slice_receiver"
    )
    assert eps["sglang_tpu.shared_slice_bootstrap"]["tpu_shared_slice"] == (
        "tpu_weight_sync.integrations.sglang:get_shared_slice_bootstrap"
    )
    # The layered-reload loader hooks reach SGLang through its general plugin group.
    assert eps["sglang.srt.plugins"]["tpu_weight_sync_hooks"] == (
        "tpu_weight_sync.integrations.sglang:register_hooks"
    )


def test_raiden_auto_h2d_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from unittest.mock import Mock

    from tpu_weight_sync.raiden import controller, receiver

    captured: list[dict] = []

    class _FakeWS:
        def __init__(self, tensors, **kwargs):
            captured.append(kwargs)
            self.listener_port = 1234
            self.local_port = 5678

        def get_local_endpoints(self):
            return []

        def wait_for_transfer_completion(self, _uuid):
            return None

        def h2d(self):
            raise AssertionError("explicit h2d() must not run when auto_h2d=True")

        def unbind_weights(self):
            return None

        def shutdown(self):
            return None

    fake_ws_mod = types.SimpleNamespace(WeightSynchronizer=_FakeWS)
    fake_ctrl = Mock()
    fake_pb2 = types.SimpleNamespace(VariableMetadataProto=lambda **kw: kw)
    fake_rpc = types.SimpleNamespace(
        RaidenControllerClientFacade=lambda *_a, **_kw: fake_ctrl,
    )
    fake_common = types.SimpleNamespace(RaidenId=lambda **kw: kw)
    fake_torch_api = types.SimpleNamespace(weight_synchronizer=fake_ws_mod)
    fake_api = types.SimpleNamespace(common=fake_common, torch=fake_torch_api)
    fake_rpc_pkg = types.SimpleNamespace(raiden_controller=fake_rpc, raiden_service_pb2=fake_pb2)
    monkeypatch.setitem(sys.modules, "tpu_sync", types.SimpleNamespace(api=fake_api, rpc=fake_rpc_pkg))
    monkeypatch.setitem(sys.modules, "tpu_sync.api", fake_api)
    monkeypatch.setitem(sys.modules, "tpu_sync.api.common", fake_common)
    monkeypatch.setitem(sys.modules, "tpu_sync.api.torch", fake_torch_api)
    monkeypatch.setitem(sys.modules, "tpu_sync.api.torch.weight_synchronizer", fake_ws_mod)
    monkeypatch.setitem(sys.modules, "tpu_sync.rpc", fake_rpc_pkg)
    monkeypatch.setitem(sys.modules, "tpu_sync.rpc.raiden_controller", fake_rpc)
    monkeypatch.setitem(sys.modules, "tpu_sync.rpc.raiden_service_pb2", fake_pb2)
    controller.new_weight_synchronizer([[torch.zeros(2)]], parallelism=1, bind_ip="127.0.0.1")
    assert captured[-1]["auto_h2d"] is False
    rx = receiver.TpuSyncReceiver(
        device=torch.device("cpu"),
        controller_address="127.0.0.1:9999",
        job_name="engine-c0",
        weight_shapes={"w": [2, 2]},
        weight_dtypes={"w": "bfloat16"},
        parallelism=1,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        bind_ip="127.0.0.1",
        unroll_grouped_experts=False,
    )
    try:
        assert captured[-1]["auto_h2d"] is True
        out = rx.receive_weights(sync_uuid=1)
        assert [n for n, _ in out] == ["w"]
    finally:
        rx.shutdown()


def test_ici_pair_sources_and_direct_roundtrip() -> None:
    import json

    assert shared_slice.pair_sources([0, 1, 2, 3], [4, 5, 6, 7], strategy="offset") == {
        4: 0,
        5: 1,
        6: 2,
        7: 3,
    }
    assert shared_slice.pair_sources([0, 2, 4, 6], [1, 3, 5, 7], strategy="same_chip") == {
        1: 0,
        3: 2,
        5: 4,
        7: 6,
    }
    with pytest.raises(ValueError, match="same_chip"):
        shared_slice.pair_sources([0, 1, 2, 3], [4, 5, 6, 7], strategy="same_chip")

    # Exercise direct multi-tensor send and receive round-trip with fake store/backend.
    class _Store:
        def __init__(self):
            self.kv = {}

        def set(self, k, v):
            self.kv[k] = v

        def get(self, k):
            return self.kv[k]

        def delete_key(self, k):
            self.kv.pop(k, None)

    class _Work:
        def wait(self):
            return None

    class _Backend:
        def __init__(self):
            self.sent = []

        def send(self, tensors, _dst, _tag):
            self.sent.append([t.clone() for t in tensors])
            return _Work()

        def recv(self, buffers, _src, _tag):
            src_list = self.sent.pop(0)
            for dst, src in zip(buffers, src_list, strict=True):
                dst.copy_(src)
            return _Work()

    store = _Store()
    backend = _Backend()
    old_mem = shared_slice._membership
    shared_slice._membership = shared_slice._Membership(backend=backend, store=store, slice_rank=0)
    try:
        t0 = torch.tensor([[1.0, -2.5]], dtype=torch.bfloat16)
        t1 = torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32)
        shared_slice.send([t0, t1], dst_slice_rank=1, names=["w0", "w1"])
        assert json.loads(store.kv["bucket_names:0:1:1"]) == {"names": ["w0", "w1"], "packed": False}
        rx = shared_slice.SharedSliceReceiver(backend, store, src_slice_rank=0, slice_rank=1)
        got = rx.receive(["ignored"], ["bfloat16", "float32"], [[1, 2], [3]], "cpu")
        assert [n for n, _ in got] == ["w0", "w1"]
        assert torch.equal(got[0][1].view(torch.int16), t0.view(torch.int16))
        assert torch.equal(got[1][1].view(torch.int32), t1.view(torch.int32))
        assert isinstance(got, shared_slice.SharedSliceBucket)
        # Legacy packed metadata remains readable.
        packed = shared_slice.pack([t0])
        shared_slice.send(packed, dst_slice_rank=1, names=["w0"])
        got_packed = rx.receive(["ignored"], ["bfloat16"], [[1, 2]], "cpu")
        assert [n for n, _ in got_packed] == ["w0"]
        assert torch.equal(got_packed[0][1].view(torch.int16), t0.view(torch.int16))
    finally:
        shared_slice._membership = old_mem


def test_ici_pack_roundtrips_3d_conv1d_and_transposed_tensors() -> None:
    """Verify pack() sends a single 1D int16 buffer and preserves bits for 3D conv1d and transposed weights."""

    class _Store:
        def __init__(self):
            self.kv = {}

        def set(self, k, v):
            self.kv[k] = v

        def get(self, k):
            return self.kv[k]

        def delete_key(self, k):
            self.kv.pop(k, None)

    class _Work:
        def wait(self):
            return None

    class _Backend:
        def __init__(self):
            self.sent = []

        def send(self, tensors, _dst, _tag):
            assert len(tensors) == 1
            assert tensors[0].ndim == 1 and tensors[0].dtype == torch.int16
            self.sent.append(tensors[0].clone())
            return _Work()

        def recv(self, buffers, _src, _tag):
            assert len(buffers) == 1
            assert buffers[0].ndim == 1 and buffers[0].dtype == torch.int16
            buffers[0].copy_(self.sent.pop(0))
            return _Work()

    store = _Store()
    backend = _Backend()
    old_mem = shared_slice._membership
    shared_slice._membership = shared_slice._Membership(backend=backend, store=store, slice_rank=0)
    try:
        samples = [
            ("conv1d", torch.randn(16, 1, 4, dtype=torch.bfloat16)),
            ("transposed", torch.randn(4, 3, dtype=torch.bfloat16).T),
            ("vec_f32", torch.tensor([3.0, -4.5, 5.25], dtype=torch.float32)),
        ]
        names = [name for name, _ in samples]
        tensors = [tensor for _, tensor in samples]
        dtypes = [str(tensor.dtype).removeprefix("torch.") for tensor in tensors]
        shapes = [list(tensor.shape) for tensor in tensors]

        packed = shared_slice.pack(tensors)
        shared_slice.send(packed, dst_slice_rank=1, names=names)
        rx = shared_slice.SharedSliceReceiver(backend, store, src_slice_rank=0, slice_rank=1)
        got = rx.receive(["ignored"], dtypes, shapes, "cpu")
        assert [n for n, _ in got] == names
        assert isinstance(got, shared_slice.SharedSliceBucket)
        for (_, actual), (_, expected) in zip(got, samples, strict=True):
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            int_dtype = torch.int16 if expected.dtype.itemsize == 2 else torch.int32
            assert torch.equal(
                actual.contiguous().reshape(-1).view(int_dtype),
                expected.contiguous().reshape(-1).view(int_dtype),
            )
    finally:
        shared_slice._membership = old_mem
