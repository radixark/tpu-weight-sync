---
paths:
  - "**/*.py"
---
# Python coding style

Apply these conventions to new or substantially changed code. Follow the surrounding module for details.
Use [the project Ruff settings](../../pyproject.toml) to check changed Python files.
Limit formatting to the code you touched and review the diff for unrelated changes.

## Structure and ownership

- Keep the main operation short enough to see the order of validation, transfer and publication. Extract a helper when you can name its job and test it independently. Keep cleanup next to the resource it protects.
- Prefer pure functions for decisions such as routing. Keep mutation with the object that owns the resource or session. Treat transfer plans as read-only inputs.
- Compute stable values once when their inputs become available. Recompute or invalidate cached decisions when placement or engine membership changes.
- Use a function or an explicit callback for a single variation. Add a class when it owns a lifecycle or implements an existing interface.

## Interfaces and readability

- Type public inputs and returns. Keep implementation helpers private. Check callers before changing a public name, keyword, default or return value.
- Pass the specific values a helper needs. Use keywords to distinguish similar arguments and booleans. Keep existing positional contracts intact.
- Validate inputs at the boundary that owns the contract. Inside it, read required fields directly and rely on established invariants. Avoid speculative `if/elif/else` chains, repeated guards and silent fallbacks.
- Before adding a branch, name a reachable input that needs different behavior. For example, reject a stale stream before installation. Keep the check under the lock if state can change between validation and use.
- Name units and direction explicitly, such as `timeout_s`, `h2d_chunk_bytes` and `logical_to_physical`. Explain layout, alignment and completion requirements where a reader could misinterpret them.
- Keep imports at module scope unless a dependency is optional or must load later. Importing the codec must work without Torch, Miles, SGLang or a TPU runtime.

## Example

Use a nonidentity mapping whose inverse differs from the input. A symmetric swap would hide a direction error.

```python
from tpu_weight_sync.delta.placement import ExpertPlacement

physical_to_logical = (2, 3, 4, 5, 0, 1)
layout = ExpertPlacement(order=physical_to_logical, group=2)
logical_to_physical = layout.inverse()
assert logical_to_physical == [4, 5, 0, 1, 2, 3]
```

The explicit expected indices catch a reversed lookup even if the sender and receiver share the same bug.
