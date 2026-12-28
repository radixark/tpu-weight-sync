---
paths:
  - "src/tpu_weight_sync/delta/**"
  - "integrations/**"
  - "tests/**"
---
# Transfer invariants

- Follow the [transfer contract](../../README.md#transfer-contract) across sender, coordinator and receiver. Keep the manifest and placement tied to one stream. Reject a stale base, a retired stream or a repeated registered target before mutation.
- Derive collective decisions from agreed metadata. An empty local shard or local allocation failure cannot cause one rank to skip a collective that peers will enter. Propagate errors through the existing agreement path.
- Keep pinned sources and destination buffers alive until every outstanding copy has completed, including on exceptions. Fence device work before reading or publishing results. Test nonempty, unchanged and asymmetric updates.
- Distinguish mirror readiness, installed device bytes and serving policy publication. Test a failed load or acknowledgement and show that it cannot commit a partially updated policy.
- Preserve exact bit patterns, including BF16 NaN payloads and signed zero. Validate shape, dtype, byte lengths and placement before decoding into a live buffer. Use a trusted isolated network for the transport.
