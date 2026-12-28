# Working on tpu-weight-sync

Start with the [transfer contract](README.md#transfer-contract). Keep reusable TBD1 logic in
`src/tpu_weight_sync/delta/`, framework glue in the [pinned adapters](README.md#integration-snapshots)
and model-specific experiments under `benchmarks/`. The shared-slice ICI backend is a separate path.

Read [development rules](.agents/rules/development.md) for every change. Read other files in
`.agents/rules/` when their `paths` match the files you touch, including new files.
Codex and Claude use the same rules and skills through relative symlinks.

| Task | Procedure |
| --- | --- |
| Change frame bytes, placement, versioning, peer adapters or extract code from a framework | [Check compatibility](.agents/skills/sync-compatibility/SKILL.md) |
| Diagnose a stall, stale model, failed transfer or teardown | [Trace a distributed failure](.agents/skills/sync-triage/SKILL.md) |
| Measure a TPU optimization, validate live weights or compare runs | [Run and interpret a benchmark](.agents/skills/sync-benchmark/SKILL.md) |

Use [local checks](README.md#local-checks) for a fresh checkout. In a configured source tree run
`PYTHONPATH=src python -m pytest -q tests`. Report failures, skips and untested hardware paths.
The standalone programs under `tests/integration/` require their own environment and invocation.
Keep cluster identities, credentials, private paths, weights and raw worker logs out of the repository.
These instructions grant no permission to publish, allocate resources or change other people's jobs.
