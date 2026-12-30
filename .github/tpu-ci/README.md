# TPU CI (`radixark/tpu-weight-sync`)

## Workflows

- **`.github/workflows/ci.yml`** (every push to `main` and every PR): runs on `ubuntu-latest` with CPU `torch`, verifying address-free imports, `pytest -q tests` (native C gap codec), and `tests/integration/cross_slice.py --cpu` loopback.
- **`.github/workflows/pr-test-tpu.yml`** (PRs labeled `run-ci-tpu`, or `workflow_dispatch`): submits a single-host TPU v7x `2x2x1` JobSet to the shared `tpu-cluster` (`tpu-ci` namespace, `tpu-prgate-1h` Kueue queue) using `radixark/miles:dev-tpu` (resolved by digest), installs the PR commit editable, verifies the three `sglang_tpu.*` entry points, runs `pytest -q tests`, runs `cross_slice.py --cpu`, and runs `torchrun --standalone --nproc_per_node=8 tests/integration/tpu_roundtrip.py`.

## One-time setup (cluster admins)

Before `pr-test-tpu.yml` can authenticate from `radixark/tpu-weight-sync`:

1. **Workload Identity Federation**: add `radixark/tpu-weight-sync` to the attribute condition on
   `projects/180183988733/locations/global/workloadIdentityPools/github/providers/github-oidc-v2`, and grant
   `roles/iam.workloadIdentityUser` on `tpu-ci@sglang-torchtpu.iam.gserviceaccount.com` to
   `principalSet://iam.googleapis.com/projects/180183988733/locations/global/workloadIdentityPools/github/attribute.repository/radixark/tpu-weight-sync`.
2. **GitHub label**: create the `run-ci-tpu` label in `radixark/tpu-weight-sync`.
