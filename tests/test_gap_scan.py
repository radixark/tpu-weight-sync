import numpy as np
import pytest

from tpu_weight_sync.delta import v1
from tpu_weight_sync.delta._gap import _SCAN_WORDS, _changed_indices

BF = "bfloat16"


def changed(previous, density, *, clustered=False, seed=0):
    """Flip ``density`` of the BF16 words, in runs of 64 when clustered, never to an equal value."""
    rng = np.random.default_rng(seed)
    new = previous.copy()
    count = int(previous.size * density)
    if count:
        if clustered:
            run = min(64, previous.size)
            starts = rng.integers(0, previous.size - run + 1, max(1, count // run))
            picked = np.unique((starts[:, None] + np.arange(run)).ravel())
        else:
            picked = rng.choice(previous.size, count, replace=False)
        new[picked] ^= rng.integers(1, 1 << 16, picked.size, dtype="<u2")
    return new


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("density", [0.0005, 0.01, 0.3, 0.5, 1.0])
@pytest.mark.parametrize(
    "size", [1, 3, 5, 4 * _SCAN_WORDS - 1, 4 * _SCAN_WORDS, 4 * _SCAN_WORDS + 6, 9 * _SCAN_WORDS + 2]
)
def test_gap_matches_direct_scan(size, density, clustered):
    rng = np.random.default_rng(size)
    previous = rng.integers(0, 1 << 16, size, dtype="<u2")
    new = changed(previous, density, clustered=clustered, seed=size)
    expected = np.flatnonzero(new != previous)
    # Check the index search itself, because a Raw result below carries no positions to compare.
    np.testing.assert_array_equal(_changed_indices(new, previous), expected)
    change = v1.encode_change(previous.view("u1"), new.view("u1"), dtype=BF, level=-5)
    if not expected.size:
        assert isinstance(change, v1.Unchanged)
        return
    if isinstance(change, v1.Raw):
        assert bytes(change.body) == new.tobytes()
    else:
        decoded = v1.unpack_gap(change.body, new.nbytes)
        np.testing.assert_array_equal(decoded.positions, expected)
        np.testing.assert_array_equal(decoded.values, new[expected])
    target = previous.copy()
    v1.apply_into(target.view("u1"), change.body if isinstance(change, v1.Raw) else decoded)
    np.testing.assert_array_equal(target, new)


def test_dense_block_then_sparse():
    """The direct scan takes over from the first dense block and must still cover the sparse remainder."""
    size = 6 * 4 * _SCAN_WORDS
    previous = np.zeros(size, "<u2")
    new = previous.copy()
    new[: 4 * _SCAN_WORDS : 2] = 1  # every other word in block 0
    new[size - 1] = 0x7F81  # one change far behind the dense block
    change = v1.encode_change(previous.view("u1"), new.view("u1"), dtype=BF, level=-5)
    assert isinstance(change, v1.Gap)
    decoded = v1.unpack_gap(change.body, new.nbytes)
    np.testing.assert_array_equal(decoded.positions, np.flatnonzero(new != previous))


def test_sparse_block_then_dense():
    """A dense block after a sparse one hands the rest to the direct scan at a nonzero start offset."""
    block = 4 * _SCAN_WORDS
    size = 3 * block
    previous = np.zeros(size, "<u2")
    new = previous.copy()
    new[7] = 1  # one change in block 0
    new[block : 2 * block : 2] = 1  # every other word in block 1
    new[size - 1] = 0x7F81  # one change in block 2
    expected = np.flatnonzero(new != previous)
    np.testing.assert_array_equal(_changed_indices(new, previous), expected)
    change = v1.encode_change(previous.view("u1"), new.view("u1"), dtype=BF, level=-5)
    assert isinstance(change, v1.Gap)
    decoded = v1.unpack_gap(change.body, new.nbytes)
    np.testing.assert_array_equal(decoded.positions, expected)


@pytest.mark.parametrize("offset", [1, 2])
def test_unaligned_buffer(offset):
    """The scan views the input as 64-bit words at an odd or an even but non-word-aligned byte offset."""
    length = 2 * 4 * _SCAN_WORDS
    base = bytearray(length + 10)
    previous = memoryview(base)[offset : offset + length]
    new = bytearray(previous)
    new[3] ^= 1
    new[-1] ^= 0x80
    change = v1.encode_change(previous, new, dtype=BF, level=-5)
    decoded = v1.unpack_gap(change.body, len(new))
    np.testing.assert_array_equal(decoded.positions, [1, len(new) // 2 - 1])
