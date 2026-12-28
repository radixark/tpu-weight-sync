---
name: sync-benchmark
description: Plan and interpret cross-slice TPU sync benchmarks, bitwise device checks, XPlane analysis, trainer MFU and end-to-end comparisons for Miles and SGLang.
---

# Compare equivalent workloads

Start with the README launcher, then the selected report's patch order and measurement window. Record exact revisions, model and dtype, effective flags, cache state, chip split, ranks, TP/EP layout, batch, sequence limits, concurrency, staleness policy and optimizer settings. Verify the same package and resolved adapter on every host. Use only authorized resources.

## Correctness

- Test a full snapshot, changed deltas and an unchanged path. Reconcile each audited trainer byte range with every intended receiver mirror. Include frozen ranges from the anchor when omitted by design. Read installed device tensors after the final fence and compare their bytes with the correctly transformed reference. Specify every version, replica, lane and tensor family checked.
- For altered training math compare outputs and gradients on identical inputs. Report independent live rollouts separately. A matching source and destination on one step does not compare two training trajectories.
- Confirm all workers exited cleanly. Preserve failure evidence and release resources allocated for the run after collection.

## Performance

- Choose warmup and measured steps before reading results. Include slow steps. Report sample count, mean, median and tail, valid token throughput, rollout waiting and version lag. Use the slowest participating rank per update for critical phases. Separate asynchronous work from exposed time. Avoid adding nested or overlapping durations.
- Compute actor MFU as total useful training FLOPs divided by trainer peak FLOP/s times total actor seconds. For whole-step MFU replace actor seconds with elapsed step seconds and label the denominator. Count active MoE work, real sequence lengths and physical chip peaks once. Inspect reported metrics against an independent calculation.
- Warm matching shapes before capturing a short XPlane outside the measured window. Label rank, step and device. Separate measured durations, compiler costs and hardware counters. Avoid counting XLA Ops twice through asynchronous tracks. Treat a bandwidth roof as a bound. Compare peer arrival times before attributing a slow collective to a saturated link.
- Save a sanitized HTML report with machine-readable measurements. State baselines, differences, negative results and untested paths. Keep proposed savings separate from measured improvements.

## When changing the split

The checked-in 122B launcher fixes four trainer hosts and four rollout hosts. A shell override alone cannot resize it. Validate the launcher, rendezvous world size, engine discovery, replica checks, audit membership and shutdown counts together. Keep the training workload and staleness policy fixed and disclose changes in decode capacity or replication cost. For a resource-efficiency comparison add valid tokens per elapsed second per total chip. Both trainer MFU measures above count only trainer peaks.
