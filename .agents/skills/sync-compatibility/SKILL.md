---
name: sync-compatibility
description: Check TBD1 wire, placement and session compatibility when changing codecs, sender or receiver state, or the pinned Miles and SGLang adapters. Use for migration and parity checks, including mechanical extractions.
---

# Trace both peers

1. Identify what crosses the boundary. Start in `src/tpu_weight_sync/delta/`. Follow public exports through `v1.py`, `_frames.py` and `_gap.py` for wire changes. For sessions follow `manifest.py`, `placement.py`, `coordinator.py`, `sender.py` and `receiver.py`. Locate both adapter callers under `integrations/`.
2. Write down the expected mapping from each trainer source range to engine, TP lane, logical expert and destination slice. Check coverage, overlap and replication in both directions. Exercise a nonidentity permutation, a rank with no changes and a placement change on one rank.
3. Compare the portable and native implementations against independent bytes. Retain the old fixtures under `tests/fixtures/tbd1/`. Treat intentional wire changes as a compatibility decision. Document supported peer pairs, negotiation and rejection before mutation.
4. From the repository root run the relevant checks below. Use a trusted standalone peer from the pinned upstream revision before applying adapters. A wrapper importing this checkout would compare the implementation with itself.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_v1.py tests/test_placement.py tests/test_static_ep.py
python -m pytest -q tests/test_sessions.py tests/test_control.py tests/test_receiver_safety.py tests/test_batch_ag_gloo.py
python tests/integration/interop.py "$PEER_CODEC"
```

For framework work, use the base revisions in the README. Run `git apply --check` on each patch from the appropriate checkout, then apply it before checking dependent patches. In the combined environment run `python -m pytest -q tests/integration/frameworks.py` from this repository. The framework smoke test exercises a single rank. Test real multi-rank agreement and TPU device ordering separately. Report exact revisions, which codec path ran, checks in each direction and any untested combination.
