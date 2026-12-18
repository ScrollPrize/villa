"""The fibre decimation fast path returns the original result.

_decimate_ordered_points_min_spacing runs once per fibre line while a fit
reads its inputs. The fast path must keep the same indices as the original
loop (kept below as the reference) on fibre-like walks, lattice ties at
exactly the spacing, non-finite values, -0.0 and other dtypes and shapes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiral_helpers import _decimate_ordered_points_min_spacing


def _reference_decimate(points, min_spacing, return_indices=False, force_keep=None):
    force_keep = set(force_keep or ())
    if min_spacing <= 0 or len(points) <= 1:
        keep = list(range(len(points)))
        return (points, np.asarray(keep, dtype=np.int64)) if return_indices else points
    keep = [0]
    last_kept = points[0]
    for i in range(1, len(points)):
        if i in force_keep or np.linalg.norm(points[i] - last_kept) >= min_spacing:
            keep.append(i)
            last_kept = points[i]
    if return_indices:
        return points[keep], np.asarray(keep, dtype=np.int64)
    return points[keep]


def _assert_decimation_matches(points, spacing, force_keep):
    got_points, got_keep = _decimate_ordered_points_min_spacing(
        points, spacing, return_indices=True, force_keep=force_keep)
    want_points, want_keep = _reference_decimate(
        points, spacing, return_indices=True, force_keep=force_keep)
    assert got_keep.dtype == want_keep.dtype
    np.testing.assert_array_equal(got_keep, want_keep)
    assert got_points.dtype == want_points.dtype
    np.testing.assert_array_equal(got_points, want_points)
    np.testing.assert_array_equal(
        _decimate_ordered_points_min_spacing(points, spacing, force_keep=force_keep),
        _reference_decimate(points, spacing, force_keep=force_keep))


def _walk(rng, n, step, dtype, offset=0.0, dims=3):
    return (np.cumsum(rng.normal(size=(n, dims)) * step, axis=0) + offset).astype(dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_decimation_on_fibre_like_walks(dtype):
    rng = np.random.default_rng(20261207)
    for _ in range(300):
        n = int(rng.integers(2, 3000))
        points = _walk(rng, n, rng.choice([0.3, 1.0, 2.0, 7.0]), dtype,
                       offset=rng.uniform(0, 9000, size=3))
        spacing = float(rng.choice([1.0, 2.5, 16.0, 40.0, 40.000001, 39.99999]))
        force_keep = set(rng.choice(n, size=int(rng.integers(0, 12))).tolist())
        _assert_decimation_matches(points, spacing, force_keep | {n - 1})
        _assert_decimation_matches(points, np.float32(spacing), force_keep)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_decimation_on_lattice_ties(dtype):
    # Steps that put many distances exactly at, or one rounding from, the spacing.
    rng = np.random.default_rng(7)
    directions = [np.array([1.0, 0, 0]), np.array([0.6, 0.8, 0]),
                  np.array([1.0, 1.0, 1.0]) / np.sqrt(3), np.array([3.0, 4.0, 12.0]) / 13.0]
    for trial in range(300):
        n = int(rng.integers(2, 2000))
        unit = float(rng.choice([1.0, 0.5, 0.25, 2.0, 10.0, 0.1, 1 / 3]))
        base = rng.uniform(0, 20000, size=3) if trial % 2 else np.zeros(3)
        points = (base + np.outer(np.arange(n), directions[trial % 4]) * unit).astype(dtype)
        if trial % 4 == 0:
            jitter = rng.integers(-1, 2, size=points.shape) * np.finfo(dtype).eps * np.abs(points)
            points = (points + jitter).astype(dtype)
        spacing = unit * int(rng.integers(1, 41))
        _assert_decimation_matches(points, spacing, set())
        _assert_decimation_matches(points, float(np.float32(spacing)), {0, n // 2})


def test_decimation_special_inputs():
    rng = np.random.default_rng(3)
    cases = [
        np.array([[0, 0, 0], [np.nan, 1, 1], [50, 0, 0], [100, 0, 0]], np.float32),
        np.array([[np.nan, 0, 0], [10, 0, 0], [60, 0, 0]], np.float32),
        np.array([[0, 0, 0], [np.inf, 0, 0], [np.inf, 0, 0], [5, 5, 5]], np.float32),
        np.array([[-0.0, 0, 0], [0.0, 0, 40], [0, 0, 80]], np.float32),
        np.array([[0, 0, 0], [3e38, 0, 0], [-3e38, 0, 0]], np.float32),
        np.zeros((7, 3), np.float32), np.ones((1, 3), np.float32), np.zeros((0, 3), np.float32),
        _walk(rng, 500, 1.0, np.float16, 100.0), _walk(rng, 300, 1.0, np.float32, 50.0, dims=2),
        _walk(rng, 300, 1.0, np.int64), _walk(rng, 300, 1.0, np.float32)[::2],
    ]
    for points in cases:
        for spacing in (0.0, -1.0, 1.0, 40.0, float('nan')):
            _assert_decimation_matches(
                points, spacing, {len(points) - 1} if len(points) else set())
