#!/usr/bin/env bash
# TPU CI pod entrypoint (render_jobset.py): unit tests + 8-device v7x roundtrip smoke.
# Env: TWS_SHA (commit SHA of radixark/tpu-weight-sync to test).
set -euo pipefail

ulimit -c 0
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/tmp/cache

WORKDIR=/tmp/tpu-weight-sync
rm -rf "$WORKDIR"
git init -q "$WORKDIR"
cd "$WORKDIR"
git remote add origin https://github.com/radixark/tpu-weight-sync.git
git fetch -q --depth 1 origin "$TWS_SHA"
git checkout -q FETCH_HEAD
echo "== tpu-weight-sync $(git rev-parse HEAD) =="

# Reuse the image's torch, torch_tpu, libtpu, tpu_sync_torch, and sglang-torchtpu.
pip install -q --no-build-isolation --no-deps -e .
pip install -q pytest

python3 -c "
import importlib.metadata as m
eps = {
    g: sorted(ep.name for ep in m.entry_points(group=g))
    for g in (
        'sglang_tpu.weight_update_handlers',
        'sglang_tpu.weight_update_receivers',
        'sglang_tpu.shared_slice_bootstrap',
    )
}
print('entry_points:', eps)
assert eps['sglang_tpu.weight_update_handlers'] == ['tpu_weight_sync'], eps
assert eps['sglang_tpu.weight_update_receivers'] == ['tpu_shared_slice'], eps
assert eps['sglang_tpu.shared_slice_bootstrap'] == ['tpu_shared_slice'], eps
"

echo "== pytest tests =="
python3 -m pytest -q tests

echo "== cpu cross_slice loopback =="
python3 tests/integration/cross_slice.py receiver --cpu --bind 127.0.0.1 --peer 127.0.0.1 --port 29200 --width 256 &
rp=$!
python3 tests/integration/cross_slice.py trainer --cpu --bind 127.0.0.1 --peer 127.0.0.1 --port 29200 --width 256
wait "$rp"

echo "== tpu v7x 8-device roundtrip =="
unset HOST_BOUNDS TPU_HOST_BOUNDS TPU_PROCESS_ADDRESSES TPU_WORKER_HOSTNAMES TPU_WORKER_ID \
  TPU_TOPOLOGY TPU_TOPOLOGY_ALT TPU_TOPOLOGY_WRAP TPU_ACCELERATOR_TYPE \
  TPU_CHIPS_PER_HOST_BOUNDS CHIPS_PER_HOST_BOUNDS
export TPU_SKIP_MDS_QUERY=true
export TORCH_TPU_TOPOLOGY=2,2,1,2
export TORCH_TPU_SLICEBUILDER_ADDRESSES=127.0.0.1:30100,127.0.0.1:30101,127.0.0.1:30102,127.0.0.1:30103,127.0.0.1:30104,127.0.0.1:30105,127.0.0.1:30106,127.0.0.1:30107
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_use_associative_scan_emitter=false}"

torchrun --standalone --nproc_per_node=8 tests/integration/tpu_roundtrip.py

echo "== tpu v7x 8-device shared_slice roundtrip =="
torchrun --standalone --nproc_per_node=8 tests/integration/shared_slice_roundtrip.py
echo "== TPU CI PASSED =="
