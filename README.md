# tpu-weight-sync

Experimental BF16 weight transfer between TPU trainers and inference engines.
Version 0.2.0a2 includes the [design review](docs/review.html) fixes. Install the same candidate and adapters on every worker. Old receivers lack the required stream-bound install capability.

## Transfer contract

1. Have every trainer call `gather_manifest(..., include_placement=True, cache=...)` on the same globally ordered CPU process group. Supply a separate `ManifestCache` on every rank or disable caching everywhere. One changed rank forces everyone to rebuild.
2. Pass the placement to `Coordinator.prepare` on the leader and broadcast its immutable `TransferPlan`. Each sender checks its local layout and the destination lanes. On placement drift, stop the delta, reset all senders and the coordinator, and export a new full snapshot including frozen towers. Miles invalidates the failed transfer. Retry on a fresh stream.
3. Collect sender outcomes before calling `install`. The receiver requires the stream ID and target version. Registered streams never reuse a target version. Background reports additionally require the transfer ID and trainer rank.
4. Keep serving paused through the final model load, postprocessing, session close and policy version update. A mirror version alone does not certify a usable policy. Commit the sender snapshots and coordinator receipt after the framework succeeds. If installation or publication is uncertain, replace affected engines and start with a full transfer. There is no in-place rollback.
5. Shared-slice ICI remains a separate selectable path. This package implements the cross-slice TBD1 protocol. Use the pre-tiled expert option only with a compatible layout on both sides.
6. The wire carries BF16. A receiver registers its `reload_mode`: `direct` (the default; BF16 parameters take the delta in place) or `layered` (a quantized engine restores one layer at a time from the BF16 host mirror and re-quantizes it). The coordinator refuses a `direct` receiver on a cell that serves quantized weights; pass those cells as `quantized_cells`. Miles reads each engine's `quantization` from `get_server_info` at connect (the field must be present), accepts a pool of BF16 engines or a pool of FP8 engines (not a mix), and with `--titan-fp8-recipe` (BF16 parameters, FP8 GEMMs) requires every engine to serve `--quantization fp8 --tpu-fp8-runtime channelwise`; the ICI protocol applies the same FP8 check.

## FP8 engines: layered reload

An SGLang weight-update session restores every quantized module to its BF16 checkpoint shape before the first tensor arrives and re-quantizes all of them after the last one, so an FP8 engine sized for its FP8 weights cannot take a reload. With `SGLANG_TPU_DELTA_LAYERED_RELOAD=1` on the engine (default off) the tpu-delta install drives the session instead: for each layer with a dirty tensor it restores that layer, loads every tensor of the layer from the BF16 host mirror, re-quantizes it and drains the device before the next layer, so the device holds the FP8 model plus one BF16 layer. The quantized values equal those of a full reload of the same bytes. The restore hooks reach SGLang through this package's `sglang.srt.plugins` entry point, so install tpu-weight-sync in the engine environment (and list `tpu_weight_sync_hooks` if `SGLANG_PLUGINS` restricts the plugins); `tpu_delta.init_receiver` refuses a layered engine whose hooks are not applied, before any session restores the model.

With the switch on, `tpu_delta.init_receiver` accepts `quantization == "fp8"` (BF16 engines stay accepted), `tpu_sync.init_receiver` is refused, and `TPU_DELTA_PRETILED_EXPERTS=1` is refused; `TPU_DELTA_RAW_H2D` is inert (the layered receiver selects mode 0 and allocates no batch-transfer, WeightSynchronizer or workspace buffers). Other weight-update transports (for example `update_weights_from_disk`) would write BF16 into FP8 parameters and are not guarded. The receiver registers `reload_mode: "layered"` with the coordinator (default `direct`), which refuses a direct receiver on a quantized cell, and `Receiver.install` refuses an install that does not match the registered mode. A failure after the mirror committed, such as the scheduler's final chunk load, follows the transfer contract: the receiver is invalidated or the engine replaced, and the next session reloads any layer the failed one left restored; a session that closes without reloading such a layer fails `end_weight_update` and stays registered, so the layer is never served.

## Local checks

Use Python 3.10 or later. The codec needs NumPy and Zstandard. The session tests also require PyTorch.

```sh
python -m pip install -e '.[sessions,test]'
python -m pytest -q tests
```

The [CPU example](tests/test_sessions.py) exercises full replication, changed weights and a no-change update. Hardware and framework checks in [tests/integration](tests/integration) require their respective runtimes and explicit invocation. Use the transport only on a trusted, isolated cluster network.

## Integration snapshots

Install the same package on every trainer and inference worker. The following patches contain the changes to the pinned framework checkouts. Apply each with `git apply --check` first, then `git apply` from the indicated repository. These are source snapshots for reproducing the experiment. The upstream PRs contain the original standalone implementations.

| Adapter | Base revision | Snapshot |
| --- | --- | --- |
| Miles | [244fe295a0](https://github.com/radixark/miles/commit/244fe295a0b7a5aac3c03fba7f3a04de1bb90d46) | [Miles patch](integrations/miles-phase2.patch) |
| SGLang | [cac8f20050](https://github.com/sgl-project/sglang-torchtpu/commit/cac8f20050f341aae8f8cf8f493040894570a316) | [SGLang patch](integrations/sglang-torchtpu-phase2.patch) |

## 122B launcher and shutdown

The [benchmark launcher](benchmarks/qwen35_122b/run.sh) targets four trainer hosts and two two-host TP16/EP16 engines. Set `MILES_ROOT`, `SGLANG_ROOT`, `MILES_MODEL_SRC_DIR`, `MILES_PROMPT_DATA` and a shared `MILES_OUTPUT_DIR` on each host. Supply ordered comma-separated `TRAINER_IPS` and `ROLLOUT_IPS`, with each engine’s two hosts in TPU worker order. Set `RUN_ENV` to the absolute path of [tuning.sh](benchmarks/qwen35_122b/tuning.sh) for the measured transport settings.

Run `bash benchmarks/qwen35_122b/run.sh trainer INDEX` or `bash benchmarks/qwen35_122b/run.sh rollout INDEX` once per dedicated host, using indices 0 through 3 in each role. These scripts assume the pinned TPU image and local model and dataset files. The original experiment also used the recipe’s fast-init and checkpoint-reader patches plus temporary measurement probes. The launcher runs training without injecting those probes or replaying captured weights.

The launcher keeps the Ray head alive until service parents report their exit status. SGLang’s leader broadcasts the shutdown request while followers remain connected. See the [shutdown validation and annotated launcher](docs/benchmarks/122b-shutdown.html).

## Evidence and design history

- [Qwen3.5 122B rollout waiting, FSDP collectives and receiver timing](docs/benchmarks/122b-flow.html) · [Measurements](docs/benchmarks/122b-flow-evidence.json) · Optional [112-sample preset](benchmarks/qwen35_122b/gather-once.sh) for the same static EP32 patch stack.
- [Qwen3.5 122B static expert placement and TPU kernel profiles](docs/benchmarks/122b-balance.html) · [Measurements](docs/benchmarks/122b-balance-evidence.json) · For a fresh BF16 checkpoint, follow the [patch order and map generation instructions](docs/benchmarks/122b-balance.html#recipe) before using [balanced.sh](benchmarks/qwen35_122b/balanced.sh).
- [Qwen3.5 122B local expert export, buffer sizing and 32-chip results](docs/benchmarks/122b-sync.html) · [Measurements](docs/benchmarks/122b-sync-evidence.json) · Apply [export](benchmarks/qwen35_122b/miles-local-experts.patch) and [layer buffers](benchmarks/qwen35_122b/miles-layer-buffers.patch) after the actor patches below, then use the [live preset](benchmarks/qwen35_122b/local-experts.sh).
- [Qwen3.5 122B actor profile, MFU audit and optimized 32-chip recipe](docs/benchmarks/122b-actor.html) · [Measurements](docs/benchmarks/122b-actor-evidence.json) · Benchmark-only patches for [Miles](benchmarks/qwen35_122b/miles-actor-ep32.patch) and [TorchTitan](benchmarks/qwen35_122b/torchtitan-actor-ep32.patch)
- [32-chip Qwen3.5 122B rerun and recipe comparison](docs/benchmarks/122b-drain32.html) · [Throughput preset for RUN_ENV](benchmarks/qwen35_122b/throughput.sh) · [Step profiles and shutdown](docs/benchmarks/122b-drain32-profile.json) · [Rank checks and timings](docs/benchmarks/122b-drain32-evidence.json)
- [Review fixes and hardware validation](docs/benchmarks/122b-fixed.html) · [Rank evidence](docs/benchmarks/122b-fixed-evidence.json) · [Standalone hardware checks](docs/benchmarks/122b-hardware-checks.json) · [Implementation walkthrough](docs/benchmarks/122b-fixed-walkthrough.html)
- [Original design review and release gates](docs/review.html)
- [Earlier 0.2.0a1 Qwen3.5-122B-A10B results](docs/benchmarks/122b-results.html) and [rank-level evidence](docs/benchmarks/122b-evidence.json)
- [Phase 2 session tests](docs/phase2.html) and [device comparisons](docs/benchmarks/phase2-tpu-checks.csv)
- [Original proposal](docs/design.html) and [Phase 1 validation](docs/validation.html)

Transport code was adapted from the pinned Miles and SGLang TPU sources. See the [upstream notices and license](third_party).
