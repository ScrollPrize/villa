"""Argument validation and reconstruction grid coverage for standalone mosaic tiles."""
import numpy as np
import pytest

from vc_tomography import mosaic as M


@pytest.mark.parametrize("reduce", [-1, 4, 32])
def test_tile_rejects_invalid_reduction(reduce):
    with pytest.raises(ValueError, match="reduce is 0, 1, 2 or 3"):
        M.tile_reconstructor("unused", {}, "T0", reduce=reduce, device="cpu")


@pytest.fixture
def standalone_tile(tmp_path):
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
    return master, cal, axis


def test_tile_exposure_defaults_to_recorded_fraction(standalone_tile):
    import h5py
    import json
    from vc_tomography import _core
    from vc_tomography.recon import DEFAULTS, update_params

    master, cal, _ = standalone_tile

    def tile(*settings):
        params = json.loads(_core.parse_settings(list(settings)))
        return M.tile_reconstructor(master, cal, "T0", params=params, device="cpu", log=None)[0]

    assert DEFAULTS["exposure_arc"] == "auto"
    assert tile().info["exposure_arc_bins"] == 0
    with h5py.File(master, "a") as h:
        h["1.1/technique/scan/scan_type"] = "CONTINUOUS"
        h["4.1/measurement/mrsrot_delta"] = np.full(128, 0.9 * 360 / 64)
        h["4.1/measurement/mrsrot_period"] = np.full(128, 360 / 64)
    assert tile().info["exposure_arc_bins"] == pytest.approx(.9)
    assert tile("exposure_arc=0").info["exposure_arc_bins"] == 0
    assert tile("exposure_arc=0.5").info["exposure_arc_bins"] == pytest.approx(.5)
    legacy = update_params(DEFAULTS, {"mode": "legacy_reference"})
    assert legacy["exposure_arc"] == 0
    assert update_params(legacy, {"mode": "corrected"})["exposure_arc"] == "auto"


def test_tile_uses_requested_arc_and_sharpness(standalone_tile):
    master, cal, _ = standalone_tile
    params = dict(angle_interp="nearest", exposure_arc=.85, sharpness_weighting=[.01, 0, 0, .01, 0, 0])
    rec, _ = M.tile_reconstructor(master, cal, "T0", params=params, device="cpu", log=None)
    assert rec.info["exposure_arc_bins"] == pytest.approx(.85)
    assert rec.info["sharpness_weighting"]
    lines = []
    params.update(angle_interp="views", sharpness_weighting="off")
    rec, _ = M.tile_reconstructor(master, cal, "T0", params=params, device="cpu", log=lines.append)
    assert rec.info["exposure_arc_bins"] == pytest.approx(.85) and not rec.info["sharpness_weighting"]
    assert not any("exposure_arc is disabled" in line for line in lines)


def test_tile_sharpness_weighting_defaults_to_auto(standalone_tile):
    master, cal, _ = standalone_tile
    lines = []
    _, info = M.tile_reconstructor(master, cal, "T0", device="cpu", log=lines.append)
    assert info["params"]["sharpness_weighting"] == "auto"
    assert any(line.startswith("detector blur") for line in lines)              # measured (or tried) from the raw flats
    # binned frames: the blur cannot be measured; off by default, said; refused where asked for
    lines = []
    _, info = M.tile_reconstructor(master, cal, "T0", device="cpu", bin=2, log=lines.append)
    assert any("sharpness weighting off" in line for line in lines)
    with pytest.raises(ValueError, match="requires full resolution"):
        M.tile_reconstructor(master, cal, "T0", device="cpu", bin=2, params=dict(sharpness_weighting="auto"), log=None)


def test_standalone_tile_covers_the_far_detector_edge(standalone_tile):
    from test_reconstruct_tool import COLS
    master, cal, axis = standalone_tile
    for params, expected in [({}, 2 * (COLS - 1 - axis) + 1), ({"grid_size": 101}, 101)]:
        r, info = M.tile_reconstructor(master, cal, "T0", params=params, device="cpu", log=None)
        assert info["rot_center"] == axis
        assert r.info["grid_size"] == expected


@pytest.mark.parametrize("binning", [1, 2])
def test_tile_replaces_occluded_post_scan_flat(standalone_tile, binning):
    from pathlib import Path
    import h5py
    master, cal, _ = standalone_tile
    with h5py.File(Path(master).parent / "scan0005" / "det3_0000.h5", "r+") as post:
        post["entry_0000/instrument/det3/data"][:, :, 40:110] = 10100
    _, info = M.tile_reconstructor(master, cal, "T0", device="cpu", bin=binning, log=None)
    _, flats = info["reduced"]
    np.testing.assert_array_equal(flats[1], flats[0])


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


def test_quick_slice_cache_tracks_calibration_requests(standalone_tile, tmp_path, monkeypatch):
    from vc_tomography import geometry, quick_slice

    master, cal, _ = standalone_tile
    calls = []

    def fit(scans, **kw):
        calls.append(kw)
        return dict(cal)

    monkeypatch.setattr(geometry, "calibrate_geometry", fit)
    out = tmp_path / "slices"
    out.mkdir()
    external = out / "geometry.json"
    external.write_text('{"custom":true}')
    args = [str(master), "--device", "cpu", "--out", str(out)]
    for extra in [[], [], ["--measure-row-time"], ["--row-time-us", "0"], ["--row-time-us", "-10.2"], ["--row-time-us", "-10.2", "--map-order", "2"]]:
        assert quick_slice.main(args + extra) == 0
    assert external.read_text() == '{"custom":true}'
    assert len(calls) == 4
    assert calls[0]["row_time"] is None and calls[1]["row_time"] == 0 and calls[2]["row_time"] == pytest.approx(-10.2e-6)
    assert [c["order"] for c in calls] == [None, None, None, 2]
