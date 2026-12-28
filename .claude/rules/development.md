# Ownership and regression checks

- Start at the public entry point and follow the call through both peers. List consumers of a changed signature, return type or default, including wrappers, mocks and manually constructed arguments.
- Keep stable configuration with its owner. For a new option document the default, precedence and supported combinations. Check the unset, disabled and enabled cases in shell presets, the Ray runtime environment and each affected process. Receiver-only scheduling choices must preserve the wire contract.
- Prefer small pure transformations and immutable plans. Explain why ordering, ownership or a fence matters beside the code that relies on it. Access required fields directly. Validate optional capabilities at the boundary.
- Preserve lazy imports. Codec-only installation must still work without Torch, Miles, SGLang or a TPU runtime. Keep native acceleration testable against the portable path.
- For a move, compare the old and new behavior on identical inputs before tuning. Keep the pinned adapter revisions and patch order reproducible. Check patches in a disposable tree at the documented base.
- Add a test that would catch a concrete failure in behavior. Prefer an independent byte oracle or a real small process group over assertions about source spelling. Run focused tests first, then affected callers. Record the actual test count and explain skips.
