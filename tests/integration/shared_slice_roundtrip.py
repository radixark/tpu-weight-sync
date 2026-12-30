# SPDX-License-Identifier: Apache-2.0
"""Single-host 8-device shared-slice roundtrip verifying packed 1D int16 ICI transfers.

Regression test for the Qwen3.5 ``conv1d.weight`` tile-padding mismatch (``bf16[6144, 1, 4]``,
``bf16[8192, 1, 4]``) and multi-tensor ``CrossHostSendBuffers`` segfaults: runs 3 back-to-back
``shared_slice.pack()`` -> ``send()`` -> ``SharedSliceReceiver.receive()`` buckets across 1D
``float32``, 2D ``bfloat16``, 3D ``conv1d``, transposed 2D, scalar, and empty tensors.
"""

from __future__ import annotations

import os

import torch
import torch_tpu  # noqa: F401

from tpu_weight_sync.ici import shared_slice

STORE_HOST = "127.0.0.1"
STORE_PORT = 29300
NUM_BUCKETS = 3

_SPECS: list[tuple[str, torch.dtype, tuple[int, ...], bool]] = [
    ("norm_1d_fp32", torch.float32, (2048,), False),
    ("proj_2d_bf16", torch.bfloat16, (2048, 768), False),
    ("qwen35_2b_conv1d", torch.bfloat16, (6144, 1, 4), False),
    ("qwen35_35b_conv1d", torch.bfloat16, (8192, 1, 4), False),
    ("tiny_1d_bf16", torch.bfloat16, (128,), False),
    ("transposed_2d_bf16", torch.bfloat16, (256, 512), True),
    ("scalar_bf16", torch.bfloat16, (), False),
    ("empty_bf16", torch.bfloat16, (0, 4), False),
]


def _make_tensors(*, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out: list[torch.Tensor] = []
    for _, dtype, shape, transposed in _SPECS:
        if transposed:
            assert len(shape) == 2
            base = torch.randn((shape[1], shape[0]), generator=gen, dtype=torch.float32).to(dtype)
            out.append(base.t())
        else:
            out.append(torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype))
    return out


def _assert_bitwise_equal(name: str, got: torch.Tensor, exp: torch.Tensor) -> None:
    assert got.dtype == exp.dtype, f"{name}: dtype {got.dtype} != {exp.dtype}"
    assert tuple(got.shape) == tuple(exp.shape), f"{name}: shape {tuple(got.shape)} != {tuple(exp.shape)}"
    if exp.numel() == 0:
        return
    got_bytes = got.contiguous().reshape(-1).view(torch.uint8)
    exp_bytes = exp.contiguous().reshape(-1).view(torch.uint8)
    assert torch.equal(got_bytes, exp_bytes), f"{name}: bitwise mismatch"


def main() -> None:
    slice_rank = int(os.environ["RANK"])
    slice_size = int(os.environ["WORLD_SIZE"])
    assert slice_size >= 2 and slice_size % 2 == 0, f"expected even slice size >= 2, got {slice_size}"
    half = slice_size // 2
    shared = shared_slice.SharedSlice(
        rank_offset=0 if slice_rank < half else half,
        size=slice_size,
        store_host=STORE_HOST,
        store_port=STORE_PORT,
    )
    trainer_ranks = list(range(half))
    engine_ranks = list(range(half, slice_size))
    source_of = shared_slice.pair_sources(trainer_ranks, engine_ranks, strategy="offset")
    names = [name for name, *_ in _SPECS]
    dtypes = [dt for _, dt, *_ in _SPECS]
    shapes = [list(sh) for _, _, sh, _ in _SPECS]

    if slice_rank < half:
        shared_slice.join_trainer(shared, job_rank=slice_rank, job_size=half)
        shared_slice.post_sources(source_of)
        device = torch.device("tpu")
        dst = slice_rank + half
        for bucket_idx in range(NUM_BUCKETS):
            tensors = [t.to(device) for t in _make_tensors(seed=100 + bucket_idx * 100 + slice_rank)]
            shared_slice.send(shared_slice.pack(tensors), dst, names=names)
            print(f"PASS trainer slice_rank={slice_rank} dst={dst} bucket={bucket_idx}", flush=True)
    else:
        job_rank = slice_rank - half
        os.environ["RANK"] = str(job_rank)
        os.environ["WORLD_SIZE"] = str(half)
        os.environ["LOCAL_RANK"] = str(job_rank)
        os.environ["LOCAL_WORLD_SIZE"] = str(half)
        job = shared_slice.enter_slice_env(shared)
        shared_slice.join_engine(shared, job)
        device = torch.device("tpu")
        recv = shared_slice.receiver(job_rank)
        src = slice_rank - half
        assert recv._src_slice_rank == src, f"expected src {src}, got {recv._src_slice_rank}"
        for bucket_idx in range(NUM_BUCKETS):
            got = recv.receive(names, dtypes, shapes, device)
            exp = _make_tensors(seed=100 + bucket_idx * 100 + src)
            assert len(got) == len(exp)
            for (name, actual), expected in zip(got, exp, strict=True):
                _assert_bitwise_equal(name, actual.cpu(), expected)
            print(f"PASS engine slice_rank={slice_rank} src={src} bucket={bucket_idx}", flush=True)

    # Hold rank 0's TCPStore open until every rank finishes reading metadata.
    store = shared_slice._membership.store
    store.set(f"done:{slice_rank}", "1")
    for rank in range(slice_size):
        store.get(f"done:{rank}")


if __name__ == "__main__":
    main()
