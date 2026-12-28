# Working on tpu-weight-sync

## Give the agent a task

Open the repository root in Codex or Claude Code. Claude reads this file through `CLAUDE.md`.
Describe the outcome, what the agent may change, what must stay compatible and how to verify it.
Here are three requests you can use independently.

- **Explore.** “Trace a late install request from SGLang to `Receiver.install`. Show where the stream and version are checked. Cite the files and tests. Leave the tree untouched.”
- **Implement.** “Extend the stale-install test in `tests/test_receiver_safety.py`. After rejecting a request from the wrong stream, verify that the next valid install returns the staged bytes unchanged. Keep the public API unchanged and run the receiver tests on CPU.”
- **Review.** “Review the design before the diff. Which real failure does this fix? Could the owner enforce the invariant once? Check whether a rank can skip a collective. Cite evidence and suggest a reproducer. Leave the tree untouched.”

## Work on the change

1. Check the current branch and local diff. Preserve work outside the request. Read the [development rules](.agents/rules/development.md) and, for Python, the [coding style](.agents/rules/code-style.md). Follow other rules in `.agents/rules/` when their `paths` match, including new files.
2. Review the design before coding and when reviewing a PR. Identify the affected caller and the required behavior. Use a reproducer, measurement or concrete requirement to establish the problem. If the current code already satisfies it, explain why and leave it alone.
3. Work from the invariant. Could deleting a special case, reusing an existing path or fixing the owner solve the problem? Prefer the simplest solution that handles the real cases. Explain any extra complexity in the PR.
4. Keep the diff limited to that behavior. Leave unrelated cleanup and formatting out. When coordinating agents, assign one writer per file and one owner for combined validation. Reviewers work read-only.
5. Read the final diff against the request. Remove changes that do not contribute to the fix or its verification. Report the checks, results and unverified paths. Separate confirmed failures from assumptions.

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
