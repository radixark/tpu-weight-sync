---
name: sync-triage
description: Locate the first divergent rank or lifecycle transition in TPU weight sync hangs, stale policy reports, collective failures and distributed shutdown errors.
---

# Find the first divergence

Preserve the failing run before retrying. Record topology, worker exit codes, package and adapter versions, active flags and the last completed step. Redact secrets and private addresses.

1. Build one timeline per trainer rank and per receiver engine and lane. Join by stream, base and target version. For background completion include the transfer ID and trainer rank. Compare ordered phase counts across peers before comparing timestamps across hosts.
2. Locate the earliest unmatched phase. Check manifest agreement and placement, endpoint registration, sender completion, mirror validation, device copy fences, TP allocation agreement, load, policy publication and commit. Include unchanged ranks and empty chunks. The final timeout can be far from the first error.
3. Narrow the cause. For a byte mismatch compare the source range, mirror and device readback in the same logical layout. For a stall compare blocked stacks, collective group membership, tensor shapes and launch order. Keep intrusive host reads out of timing runs.
4. If installation or publication is uncertain, keep serving paused. Follow the README recovery contract before retrying. Preserve the first exception when cleanup also fails.

For a TP gather trace local staging, CPU allocation agreement, ICI gather, load and chunk agreement in order. For paths that overlap device transfers, locate the explicit completion fences. If staging fails, check that outstanding DMA was joined and every peer rejects the allocation before ICI. A rank that fails inside ICI may never reach the next agreement. Use a bounded reproducer with a watchdog and inspect all ranks before cleanup.

For teardown inspect `benchmarks/qwen35_122b/drain.py` and `launch.py`. Check the head's training completion signal, peer readiness, release, service drain, peer exits and final Ray head shutdown. Account for each host and outstanding device handle. Avoid terminating another reservation's processes.

Run `PYTHONPATH=src python -m pytest -q tests/test_shutdown.py tests/test_receiver_safety.py tests/test_control.py tests/test_batch_ag_gloo.py`. Reproduce the original failure at the smallest representative topology and verify the repaired path at its target size when available. Distinguish confirmed causes from hypotheses.
