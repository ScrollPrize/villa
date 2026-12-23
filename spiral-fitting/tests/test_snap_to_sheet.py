"""snap_to_sheet.py: ridge finding, the constrained shift solve and the slab blend, on small synthetic lattices."""
import numpy as np
import pytest

import snap_to_sheet as sts


def settings(**over):
    a = sts.parser().parse_args(['concat', 'out', '--fields', 'f', '--inputs', 'i'])
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_find_ridges_returns_the_nearest_maxima_first():
    t = np.arange(-40.0, 40.1, 2.0)
    band = np.zeros((2, len(t)), np.float32)
    for centre in (-20.0, 6.0, 30.0):
        band[0] += np.exp(-0.5 * ((t - centre) / 3.0) ** 2)
    offsets, values = sts.find_ridges(band, t, 2, 0.5)
    assert offsets[0].tolist() == [6.0, -20.0]
    assert (values[0] > 0.5).all()
    assert np.isnan(offsets[1]).all()          # a ray with no band has no ridge


def lattice(rows, cols, ridge, gap=40.0):
    ridge_t = np.full((rows, cols, 1), ridge, np.float32)
    ridge_v = np.ones((rows, cols, 1), np.float32)
    g = np.full((rows, cols), gap)
    return ridge_t, ridge_v, g


def test_solve_moves_onto_the_ridge_and_keeps_anchors():
    torch = pytest.importorskip('torch')
    rows, cols = 12, 40
    ridge_t, ridge_v, gap = lattice(rows, cols, 5.0)
    anchor = np.zeros((rows, cols), bool)
    anchor[:, 0] = True
    none = np.full((rows, cols), -1)
    patch = np.full((rows, cols), np.nan)
    d = sts.solve_slab(ridge_t, ridge_v, gap, gap, gap, anchor, none, patch,
                       settings(iterations=200), torch.device('cpu'))
    assert np.abs(d[:, 0]).max() == 0
    assert np.abs(d[:, 20:] - 5.0).max() < 0.5
    assert np.abs(np.diff(d, axis=1)).max() < 12.5      # the slope limit


def test_solve_never_lets_a_winding_cross_the_next_and_follows_patches():
    torch = pytest.importorskip('torch')
    rows, cols = 8, 20
    # Two windings side by side in columns: inner (cols 0-9) is pulled 30 outward, its outward neighbours
    # (cols 10-19) are pulled 30 inward; the gap is 40, so following both targets would cross.
    ridge_t, ridge_v, gap = lattice(rows, cols, 0.0)
    patch = np.full((rows, cols), 30.0)
    patch[:, 10:] = -30.0
    idx = np.full((rows, cols), -1)
    idx[:, :10] = np.arange(rows)[:, None] * cols + np.arange(10, 20)[None, :]
    a = settings(iterations=300, slope=1e6, membrane=0.0, thin_plate=0.0)
    d = sts.solve_slab(ridge_t, ridge_v, gap, gap, gap, np.zeros((rows, cols), bool), idx, patch, a, torch.device('cpu'))
    room = (40.0 + d[:, 10:] - d[:, :10]) / 40.0
    assert room.min() > 0.3                             # the limit asks for 0.4 and is a stiff penalty
    # without the conflict the patch is followed closely
    idx[:] = -1
    d = sts.solve_slab(ridge_t, ridge_v, gap, gap, gap, np.zeros((rows, cols), bool), idx, patch, a, torch.device('cpu'))
    assert np.abs(d - patch).max() < 0.1


def test_slabs_cover_every_row_and_blend_to_one():
    rows, length, overlap = 1504, 224, 64
    starts, length = sts.slab_starts(rows, length, overlap)
    assert starts[0] == 0 and starts[-1] + length == rows
    total = np.zeros(rows)
    for s in starts:
        w = sts.blend_weights(s, length, rows, overlap)
        assert (w > 0).all()
        total[s:s + length] += w
    assert total.min() >= 1.0 - 1e-9                    # weights are normalised by their sum in solve()
    assert sts.slab_starts(100, 224, 64) == ([0], 100)


def test_report_counts_crossings_and_adjusts_half_thickness():
    valid = np.ones((1, 4), bool)
    g = {'valid': valid, 'anchor': np.zeros((1, 4), bool), 'patch': np.full((1, 4), np.nan, np.float32),
         'limit_idx': np.array([[2, 3, -1, -1]], np.int32), 'limit_gap': np.full((1, 4), 40.0, np.float32),
         'half_in': np.full((1, 4), 20.0, np.float32), 'half_out': np.full((1, 4), 20.0, np.float32)}
    d = np.array([[45.0, 0.0, 0.0, 10.0]])
    rep = sts.report(g, d)
    assert rep['crossings'] == 1                        # vertex 0 moved 45 past a neighbour 40 away
    half = sts.adjusted_half(np.full((1, 4), 20.0), g['limit_idx'], d, valid, 1.0)
    assert half[0, 1] == pytest.approx(25.0)            # neighbour moved 10 outward: the gap grew by 10
