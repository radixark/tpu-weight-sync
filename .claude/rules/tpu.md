---
paths:
  - "benchmarks/**"
  - "tests/integration/**"
  - "src/tpu_weight_sync/delta/receiver.py"
  - "src/tpu_weight_sync/delta/sender.py"
  - "integrations/**"
---
# TPU execution

- Label physical chips, logical devices, process ranks and engine replicas separately. Set visibility, topology and rendezvous before the first device touch. Keep one process per addressed TPU device.
- Within a compiled step keep shapes stable, pass changing values as tensor inputs and avoid host synchronization. Check overflow before applying gradients. Verify logical expert IDs through physical routing, export and install.
- Preserve collective order and accumulation precision when changing distribution or packing. Compare forward values and gradients on identical inputs. A successful weight copy alone cannot establish training parity.
- Warm up the same shapes. Synchronize the boundaries of a microbenchmark and state cache conditions. For end-to-end throughput leave production overlap intact and put intrusive probes outside the timing window.
