# Ownership and regression checks

Start with the [transfer contract](../../README.md#transfer-contract). Keep reusable TBD1 logic in
`src/tpu_weight_sync/delta/`, framework glue in the [pinned adapters](../../README.md#integration-snapshots)
and model-specific experiments under `benchmarks/`. The shared-slice ICI backend is a separate path.

- For cross-repository work, identify both adapter revisions up front. Trace changed interfaces and defaults through callers, wrappers, mocks and manually constructed arguments.
- Avoid new environment variables. Derive behavior from existing inputs or reuse existing settings. A one-off experiment belongs in its benchmark. Add a switch only for a concrete operator choice that existing settings cannot express.
- Document defaults, precedence and supported combinations for changed settings. Trace overrides through launchers, Ray and workers. Test unset, disabled and enabled cases where applicable. Receiver scheduling must preserve the wire contract.
- For a move, compare old and new behavior on identical inputs before tuning. Test native acceleration against the portable path. Verify patch order in a disposable checkout at the documented base.

## Keep tests focused

- Identify the bug that would make the test fail. Extend an existing case when it exercises the same path. Prefer the smallest test that calls the production code and checks an observable result.
- Keep mocks outside the behavior under test. Compare bytes from the real installer with an independent reference. For collective ordering, prefer a small real process group.
- For the behavior being changed, merge duplicate cases and remove tests that only check source text or replay mock expectations. Preserve distinct failure modes and move any unique coverage to a real path first.
- Run the focused tests and affected callers. Report counts and explain skips.
