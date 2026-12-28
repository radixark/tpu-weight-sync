# Working on tpu-weight-sync

## Give the agent a task

Open the repository root in Codex or Claude Code. Claude reads this file through `CLAUDE.md`.
Describe the outcome, what the agent may change, what must stay compatible and how to verify it.
Here are three requests you can use independently.

- **Explore.** “Trace a late install request from SGLang to `Receiver.install`. Show where the stream and version are checked. Cite the files and tests. Leave the tree untouched.”
- **Implement.** “Extend the stale-install test in `tests/test_receiver_safety.py`. After rejecting a request from the wrong stream, verify that the next valid install returns the staged bytes unchanged. Keep the public API unchanged and run the receiver tests on CPU.”
- **Review.** “Review the current diff without editing. Look for a rank that can skip a collective. Give the triggering inputs, affected lines and a two-rank regression test.”

## Work on the change

1. Check the current branch and local diff. Preserve work outside the request. Read the [development rules](.agents/rules/development.md) and, for Python, the [coding style](.agents/rules/code-style.md). Follow other rules in `.agents/rules/` when their `paths` match, including new files.
2. Trace one real caller to the code that owns the behavior. For cross-repository changes, identify both adapter revisions and the observable result before editing. For a bug, reproduce the failure or explain what prevents reproduction.
3. Keep each change focused on one behavior. When coordinating several agents, give each file one writer, share the interface and expected result, and have one owner run the combined tests. A reviewer works read-only.
4. Read the final diff against the request. Report what changed, the exact checks and results, and what still needs hardware or another checkout. For review findings, give the triggering case and consequence separately from unverified risks.

## Choose the relevant skill

Codex and Claude share the same rules and skills through relative symlinks. Name a skill in the request
or open its linked instructions when you need a specific procedure.

| Task | Procedure |
| --- | --- |
| Change frame bytes, placement, versioning, peer adapters or extract code from a framework | [`sync-compatibility`](.agents/skills/sync-compatibility/SKILL.md) |
| Diagnose a stall, stale model, failed transfer or teardown | [`sync-triage`](.agents/skills/sync-triage/SKILL.md) |
| Measure a TPU optimization, validate live weights or compare runs | [`sync-benchmark`](.agents/skills/sync-benchmark/SKILL.md) |

## Check the result

Use [local checks](README.md#local-checks) for a fresh checkout. In a configured source tree run
`PYTHONPATH=src python -m pytest -q tests`. Report failures, skips and untested hardware paths.
The standalone programs under `tests/integration/` require their own environment and invocation.
Keep cluster identities, credentials, private paths, weights and raw worker logs out of the repository.
These instructions grant no permission to publish, allocate resources or change other people's jobs.
