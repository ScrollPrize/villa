import numpy as np

import snap_windings as sw


def sheets(spacing=20.0, first=50.0, width=1.5):
    """Synthetic surface prediction: planar sheets x = first + k*spacing, value 1 within `width` voxels."""
    def sample(points):
        x = np.asarray(points)[:, 2]
        k = np.round((x - first) / spacing)
        return (np.abs(x - (first + k * spacing)) <= width).astype(np.float32)
    return sample


def plane(x, h=12, w=16, step=20.0):
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    zyx = np.stack([100 + r * step, 100 + c * step, np.full_like(r, x)], -1)
    return zyx, np.ones((h, w), bool)


def test_snaps_onto_nearest_sheet():
    for start, target in ((55.0, 50.0), (64.0, 70.0), (73.0, 70.0)):
        zyx, valid = plane(start)
        out, d, found = sw.snap_grid(zyx, valid, sheets(), reach=8, sigma=2.0)
        assert found.mean() > 0.95
        np.testing.assert_allclose(out[..., 2], target, atol=0.51)


def test_jittered_nodes_follow_their_neighbors_sheet():
    # surface near sheet 50 with +-3 voxel undulation: nodes pushed toward the midpoint (60) must still land
    # on 50 (the neighborhood's sheet), each on the sheet itself rather than at the neighbors' offset
    zyx, valid = plane(55.0)
    r, c = np.mgrid[0:zyx.shape[0], 0:zyx.shape[1]]
    zyx[..., 2] += 3 * np.sin(r / 2.5) * np.cos(c / 3.0)  # smooth +-3 voxel undulation, like a fitted surface
    out, _, found = sw.snap_grid(zyx, valid, sheets(), reach=8, sigma=2.0)
    assert found.mean() > 0.95
    np.testing.assert_allclose(out[found][:, 2], 50.0, atol=0.51)


def test_node_with_no_sheet_in_reach_is_not_reported_found():
    zyx, valid = plane(55.0)
    zyx[5, 7, 2] = 60.0  # both sheets 10 voxels away, beyond reach 8
    out, _, found = sw.snap_grid(zyx, valid, sheets(), reach=8, sigma=2.0)
    assert not found[5, 7] and found.sum() == found.size - 1


def test_on_sheet_curve_peaks_at_zero_for_snapped_surface():
    zyx, valid = plane(50.0)
    curve, bins = sw.on_sheet(zyx, valid, sheets())
    assert curve[0] > 0.95 and curve[sw.HALF_SPACING_SHIFT] < 0.05 and min(bins) > 0.95
    off, voff = plane(60.0)
    curve_off, _ = sw.on_sheet(off, voff, sheets())
    assert curve_off[0] < 0.05


def test_seams_split_by_direction():
    d = np.zeros((40, 40), np.float32)
    d[:, :20] = -4
    d[:, 20:] = 4
    s = sw.seams(d, np.ones_like(d, bool), cell_area_vx2=400, voxel_um=9.362, min_cm2=0.01)
    assert sorted(x["side"] for x in s) == ["inward", "outward"]
