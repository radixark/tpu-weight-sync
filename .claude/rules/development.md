# Ownership and regression checks

Start with the [transfer contract](../../README.md#transfer-contract). Keep reusable TBD1 logic in
`src/tpu_weight_sync/delta/`, framework glue in the [pinned adapters](../../README.md#integration-snapshots)
and model-specific experiments under `benchmarks/`. The shared-slice ICI backend is a separate path.

- Start at the public entry point and follow the call through both peers. List consumers of a changed signature, return type or default, including wrappers, mocks and manually constructed arguments.
- Keep stable configuration with its owner. For a new option document the default, precedence and supported combinations. Check the unset, disabled and enabled cases in shell presets, the Ray runtime environment and each affected process. Receiver-only scheduling choices must preserve the wire contract.
- For a move, compare the old and new behavior on identical inputs before tuning. Test native acceleration against the portable path. Keep the pinned adapter revisions and patch order reproducible. Check patches in a disposable tree at the documented base.
- Add a test that would catch a concrete failure in behavior. Prefer an independent byte oracle or a real small process group over assertions about source spelling. Run focused tests first, then affected callers. Record the actual test count and explain skips.
