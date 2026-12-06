"""Argument validation and reconstruction grid coverage for standalone mosaic tiles."""
import numpy as np
import pytest

from vc_tomography import mosaic as M


@pytest.mark.parametrize("reduce", [-1, 4, 32])
def test_tile_rejects_invalid_reduction(reduce):
    with pytest.raises(ValueError, match="reduce is 0, 1, 2 or 3"):
        M.tile_reconstructor("unused", {}, "T0", reduce=reduce, device="cpu")


def test_standalone_tile_covers_the_far_detector_edge(tmp_path):
    import h5py
    from helpers import joint_calibration
    from test_reconstruct_tool import COLS, PIXEL_UM, ROWS, _write

    angles = np.arange(128) * 360. / 64
    travel = np.arange(128) * .2
    axis = 30.
    master = _write(tmp_path, "s_B_T0", angles, travel, axis - (COLS - 1) / 2)
    with h5py.File(master, "a") as h:
        for i, kind in enumerate(["dark", "flat", "helical", "flat"]):
            h[f"1.1/technique/subscans/scan{i}/type"] = f"tomo:{kind}"
        h["4.1/instrument/mrsrot_trig/data"] = angles
        h["4.1/instrument/mrsrot_center/data"] = angles
        h["4.1/instrument/mrsz_center/data"] = -travel * PIXEL_UM * 1e-3
    cal = joint_calibration([master], [axis], travel, rows=ROWS, cols=COLS, frames_per_turn=64, pixel_um=PIXEL_UM)
    for params, expected in [({}, 2 * (COLS - 1 - axis) + 1), ({"grid_size": 101}, 101)]:
        r, info = M.tile_reconstructor(master, cal, "T0", params=params, device="cpu", log=None)
        assert info["rot_center"] == axis
        assert r.info["grid_size"] == expected


@pytest.mark.parametrize("dark_shape, flat_shape, error", [
    ((2, 3), (2, 2, 3), "detector dimensions"),
    ((4, 6), (1, 4, 6), "flat series count"),
    ((4, 6), (2, 6, 4), "flat dimensions"),
])
def test_tile_checks_supplied_calibration(tmp_path, dark_shape, flat_shape, error):
    from test_scan import _write_scan

    master = _write_scan(tmp_path, "sample_HA")
    reduced = np.ones(dark_shape, np.float32), np.ones(flat_shape, np.float32)
    with pytest.raises(ValueError, match=error):
        M.tile_reconstructor(master, {"layout": {}}, "T0", reduced=reduced, device="cpu")
