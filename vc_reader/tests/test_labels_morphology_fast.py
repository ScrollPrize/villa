"""Morphology and RandomBinaryOperator against a direct NumPy reference.

Grids of 262144+ voxels with passes over 7 offsets (and 4096+ for footprints
over 32 offsets) take the bit-packed path; the odd widths put row ends inside
and across 64-bit words.
"""
import itertools
import pickle

import numpy as np
import pytest

from build_support import load_build
load_build()

import vc_reader.transforms as A


def _footprint(dim, radius, footprint):
    if footprint == "repeated_cross":
        n = int(radius)
        w = 3 * n
        return [(z - w // 2, y - w // 2, x - w // 2) for z in range(w) for y in range(w) for x in range(w)
                if abs(z // n - 1) + abs(y // n - 1) + abs(x // n - 1) <= 1]
    r = int(np.ceil(radius))
    out = []
    for q in itertools.product(range(-r, r + 1), repeat=dim):
        a = np.abs(q)
        if footprint == "ball":
            inside = (a * a).sum() <= radius * radius
        else:
            inside = (a.sum() if footprint == "cross" else a.max()) <= radius
        if inside:
            out.append(q)
    return out


def _passes(dim, radius, footprint):
    """Footprints applied in sequence, as in the README: SciPy-style iterations for cross and cube."""
    if footprint in ("ball", "repeated_cross"):
        return [_footprint(dim, radius, footprint)]
    r = int(np.floor(radius))
    if r == 0:
        return [[(0,) * dim]]
    if footprint == "cross":
        return [_footprint(dim, 1, "cross")] * r
    return [[tuple(k if a == axis else 0 for a in range(dim)) for k in range(-r, r + 1)] for axis in range(dim)]


def _pass(mask, offsets, dilate, outside):
    """OR (dilation, reflected offsets) or AND (erosion) of shifted copies, `outside` past the edges."""
    pad = max(abs(c) for o in offsets for c in o)
    padded = np.pad(mask, pad, constant_values=outside)
    out = np.zeros_like(mask) if dilate else np.ones_like(mask)
    for o in offsets:
        view = padded[tuple(slice(pad + (-c if dilate else c), pad + (-c if dilate else c) + n) for c, n in zip(o, mask.shape))]
        out = out | view if dilate else out & view
    return out


def _reference(mask, radius, footprint, op, neutral_border):
    passes = _passes(mask.ndim, radius, footprint)
    out = mask.astype(bool)
    stages = {"dilate": [(True, False)], "erode": [(False, neutral_border)],
              "close": [(True, False), (False, neutral_border)], "open": [(False, neutral_border), (True, False)]}[op]
    for dilate, outside in stages:
        for offsets in passes:
            out = _pass(out, offsets, dilate, outside)
    return out


def _masks(shape, seed):
    """All-zero, all-one, 1%, 95% and 30% masks, one per channel."""
    rng = np.random.default_rng(seed)
    return np.stack([np.zeros(shape, bool), np.ones(shape, bool)] + [rng.random(shape) < d for d in (.01, .95, .3)]).astype(np.uint8)


FOOTPRINTS_2D = [("ball", r) for r in (0, 1, 1.5, 2, 3, 5)] + [("cross", 2), ("cross", 3), ("cube", 2), ("cube", 4)]
FOOTPRINTS_3D = FOOTPRINTS_2D + [("repeated_cross", s) for s in (1, 2, 3)]
SHAPES_2D = [(1, 1), (5, 13), (63, 129), (130, 67), (517, 515)]
SHAPES_3D = [(1, 1, 1), (3, 5, 13), (17, 63, 65), (37, 53, 67), (1, 129, 64), (65, 65, 65)]
CASES = [(s, f, r) for s in SHAPES_2D for f, r in FOOTPRINTS_2D] + [(s, f, r) for s in SHAPES_3D for f, r in FOOTPRINTS_3D]


@pytest.mark.parametrize("shape,footprint,radius", CASES, ids=lambda v: str(v).replace(" ", ""))
def test_morphology_matches_reference(shape, footprint, radius):
    masks = _masks(shape, seed=sum(shape) + int(10 * radius))
    for op in ("dilate", "erode", "open", "close"):
        for neutral_border in (False, True):
            pipeline = A.Pipeline([A.Morphology(op, radius=radius, footprint=footprint, neutral_border=neutral_border)],
                                  targets={"label": A.Label()})
            actual = pipeline({"label": masks}, seed=0)["label"]
            for c, mask in enumerate(masks):
                expected = _reference(mask, radius, footprint, op, neutral_border)
                np.testing.assert_array_equal(actual[c], expected.astype(np.uint8),
                                              err_msg=f"{op} neutral_border={neutral_border} mask {c}")


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.float32, np.float64])
def test_morphology_keeps_label_values_and_dtype(dtype):
    """Results are the channel maximum or zero times it, in the input dtype (keeping -0)."""
    rng = np.random.default_rng(7)
    shape = (40, 81, 97)
    mask = rng.random(shape) < .2
    labels = np.where(mask, 3, 0).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        empty = np.full(shape, -0.0, dtype)
        labels = np.stack([labels, empty])
    else:
        labels = labels[None]
    out = A.Pipeline([A.Morphology("close", radius=3, neutral_border=True)], targets={"label": A.Label()})({"label": labels}, seed=0)["label"]
    assert out.dtype == dtype
    expected = _reference(mask, 3, "ball", "close", True)
    np.testing.assert_array_equal(out[0], np.where(expected, 3, 0).astype(dtype))
    if np.issubdtype(dtype, np.floating):
        assert np.all(out[1] == 0) and np.all(np.signbit(out[1]))


def _rbo_reference(labels, radius, op, order):
    """Each channel in turn: its 0/1 morphology result, clearing the voxels it gains in the others."""
    out = labels.copy()
    for c in order:
        original = out[c] != 0
        result = _reference(original, radius, "ball", op, False)
        gained = result & ~original
        for other in range(out.shape[0]):
            if other != c:
                out[other][gained] = 0
        out[c] = result
    return out


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
@pytest.mark.parametrize("op", ["dilate", "erode", "open", "close"])
def test_random_binary_operator_matches_reference(dtype, op):
    rng = np.random.default_rng(11)
    shape = (33, 70, 131)
    classes = rng.integers(0, 4, size=shape) * (rng.random(shape) < .4)
    labels = np.stack([classes == k for k in (1, 2, 3)]).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        labels[0][rng.random(shape) < .05] = 0.5
        labels[1][rng.random(shape) < .05] = -2
        labels[2][labels[2] == 0] = -0.0
    radius = 2 if op in ("open", "close") else 3
    pipeline = A.Pipeline([A.RandomBinaryOperator(on="mask", radius=radius, operations=(op,))], targets={"mask": A.Label()})
    sample = {"mask": labels}
    for seed in range(3):
        actual = pipeline(sample, seed=seed)["mask"]
        assert actual.dtype == dtype
        candidates = [_rbo_reference(labels, radius, op, order) for order in itertools.permutations(range(3))]
        assert any(actual.tobytes() == c.tobytes() for c in candidates), f"seed {seed}"
        plan = pickle.loads(pickle.dumps(pipeline.sample(sample, seed=seed)))
        assert plan.apply(sample)["mask"].tobytes() == actual.tobytes()
        restored = pickle.loads(pickle.dumps(pipeline))
        assert restored(sample, seed=seed)["mask"].tobytes() == actual.tobytes()
    np.testing.assert_array_equal(sample["mask"], labels)


def test_random_binary_operator_selected_channels_only():
    """Only the listed channels are transformed or cleared; radius 0 changes nothing."""
    rng = np.random.default_rng(13)
    shape = (70, 80, 90)
    labels = (rng.random((3,) + shape) < .1).astype(np.float32)
    out = A.Pipeline([A.RandomBinaryOperator(on="mask", channels=(0, 2), radius=2, operations=("dilate",))],
                     targets={"mask": A.Label()})({"mask": labels}, seed=1)["mask"]
    np.testing.assert_array_equal(out[1], labels[1])
    candidates = [_rbo_reference(labels[[0, 2]], 2, "dilate", order) for order in ((0, 1), (1, 0))]
    assert any(np.array_equal(out[[0, 2]], c) for c in candidates)
    same = A.Pipeline([A.RandomBinaryOperator(on="mask", radius=0, operations=("dilate",))],
                      targets={"mask": A.Label()})({"mask": labels}, seed=1)["mask"]
    np.testing.assert_array_equal(same, labels)
