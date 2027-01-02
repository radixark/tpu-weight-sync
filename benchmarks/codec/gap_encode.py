"""Time the portable BF16 gap encoder on one host core.

The input imitates one Qwen3.8-2.4T expert projection ([4096, 8192] BF16 = 64 MiB) after an optimizer
step that changed a small share of the words. Run with ``PYTHONPATH=src python benchmarks/codec/gap_encode.py``.
"""

import argparse
import time

import numpy as np

from tpu_weight_sync.delta import _gap


def inputs(size, density, clustered, rng):
    previous = rng.integers(0, 1 << 16, size, dtype="<u2")
    new = previous.copy()
    count = int(size * density)
    if count:
        if clustered:
            starts = rng.integers(0, size - 64, max(1, count // 64))
            picked = np.unique((starts[:, None] + np.arange(64)).ravel())
        else:
            picked = rng.choice(size, count, replace=False)
        new[picked] ^= rng.integers(1, 1 << 16, picked.size, dtype="<u2")
    return previous, new


def best_of(repeat, fn):
    return min(_timed(fn) for _ in range(repeat))


def _timed(fn):
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", type=float, default=64, help="tensor size in MiB")
    parser.add_argument("--level", type=int, default=-5, help="Zstandard level used by encode_change")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    size = int(args.mib * (1 << 20)) // 2
    gb = 2 * size / 1e9
    rng = np.random.default_rng(0)
    print(f"numpy {np.__version__}, {args.mib:g} MiB BF16, seconds per GB of input, best of {args.repeat}")
    print(f"{'density':>8} {'clustered':>9} {'flatnonzero':>12} {'scan':>8} {'encode_change':>14}")
    for density, clustered in [
        (0, False),
        (0.001, False),
        (0.01, False),
        (0.01, True),
        (0.05, False),
        (0.2, False),
    ]:
        previous, new = inputs(size, density, clustered, rng)
        direct = best_of(args.repeat, lambda: np.flatnonzero(new != previous))
        scan = best_of(args.repeat, lambda: _gap._changed_indices(new, previous))
        encode = best_of(
            args.repeat,
            lambda: _gap.encode_change(
                previous.view("u1"), new.view("u1"), dtype="bfloat16", level=args.level
            ),
        )
        print(f"{density:8.3f} {str(clustered):>9} {direct / gb:12.3f} {scan / gb:8.3f} {encode / gb:14.3f}")


if __name__ == "__main__":
    main()
