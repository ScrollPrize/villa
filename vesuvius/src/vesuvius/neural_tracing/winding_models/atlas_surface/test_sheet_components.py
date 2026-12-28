"""Local sheet IDs must preserve graph node order and nearest-core ties."""

import math

import numpy as np
import pytest
import scipy.ndimage as ndi

from vesuvius.neural_tracing.winding_models.atlas_surface.sheet_graph_sync import extract_tile_sheet_branches


def _reference_ids(u, qa, fg, side, minimum):
    """Independent per-group SciPy labels and full-tile feature transform."""
    levels = np.rint(u).astype(np.int32)
    result = np.full(u.shape, -1, np.int16)
    count = 0

    def components(mask):
        labels, n = ndi.label(mask)
        sizes = np.bincount(labels.ravel())
        return [labels == i for i in range(1, n + 1) if sizes[i] >= minimum]

    for k in np.unique(levels[fg]).tolist():
        for s in np.unique(side[fg]):
            group = fg & (levels == k) & (side == s)
            seeds = components(group & (qa >= 0.45) & (np.abs(u - k) < 0.38))
            if len(seeds) <= 1:
                for mask in components(group):
                    result[mask] = count
                    count += 1
            else:
                ids = np.full(u.shape, -1, np.int32)
                for mask in seeds:
                    ids[mask] = count
                    count += 1
                _, idx = ndi.distance_transform_edt(ids < 0, return_indices=True)
                result[group] = ids[tuple(idx[:, group])]
    return result, count


@pytest.mark.parametrize("shape", [(4, 8, 25), (9, 8, 1), (12, 1, 5), (1, 7, 11)])
def test_component_order(shape):
    rng = np.random.default_rng(42)
    for minimum in (1, 2, 8):
        u = rng.integers(-2, 2, size=shape).astype(np.float32)
        u += rng.choice([0, 0.38, 0.5], size=shape)
        qa = rng.choice([0.3, 0.45, 0.7], size=shape).astype(np.float32)
        fg = rng.random(shape) > 0.2
        side = rng.integers(0, 3, size=shape, dtype=np.uint8)
        inputs = [a[:, ::-1] for a in (u, qa, fg, side)]
        ids, n, _ = extract_tile_sheet_branches(*inputs, min_vox=minimum)
        expected, count = _reference_ids(*inputs, minimum)
        np.testing.assert_array_equal(ids, expected, strict=True)
        assert n == count


def test_translated_tie_uses_lower_x_even_across_gaps():
    u = np.zeros((8, 7, 12), np.float32)
    fg = np.zeros_like(u, dtype=bool)
    qa = u.copy()
    # Later seed wins at the midpoint despite the earlier seed's smaller ID.
    for seed in ((2, 2, 8), (6, 2, 4)):
        fg[seed] = True
        qa[seed] = 1
    fg[4, 2, 6] = True
    ids, n, edges = extract_tile_sheet_branches(u, qa, fg, np.zeros_like(u, dtype=np.uint8), min_vox=1)
    assert n == 2 and edges == []
    np.testing.assert_array_equal(ids[fg], [0, 1, 1])
    assert (ids[~fg] == -1).all()


def test_ordered_wrap_weights_and_empty_tile():
    u = np.repeat(np.array([2, -1, 0], np.float32), 8).reshape((1, 1, 24))
    fg = np.ones_like(u, dtype=bool)
    side = np.zeros_like(u, dtype=np.uint8)
    qa = np.linspace(0.5, 1, u.size, dtype=np.float32).reshape(u.shape)
    ids, n, edges = extract_tile_sheet_branches(u, qa, fg, side, min_vox=8, w_in_lo=0)
    assert n == 3
    np.testing.assert_array_equal(ids.ravel(), np.repeat([2, 0, 1], 8))
    a, b, c = [float(qa[ids == node].mean()) for node in range(3)]
    assert edges == [(0, 1, 1, 10 * math.sqrt(8) * (a * b) ** 2, 1), (1, 2, 2, 6 * math.sqrt(8) * (b * c) ** 2, 1)]

    ids, n, edges = extract_tile_sheet_branches(u, qa, ~fg, side)
    assert (ids == -1).all() and n == 0 and not edges
