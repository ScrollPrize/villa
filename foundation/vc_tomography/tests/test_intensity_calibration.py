"""vc_tomography::calibration::calibrate_intensity (vc_tomography/calibration/intensity.hpp) through its bindings, on a pair of
small synthetic BLISS scans (tests/test_scan.py writes them): the reduction against nx2etf's arithmetic, the merged
frame, the caches (vc_tomography's array files) and what invalidates them."""
import json

import numpy as np
import pytest

from vc_tomography import _core, bliss, calibration

h5py = pytest.importorskip("h5py")
from test_scan import COLS, ENTRIES, ROWS, _expected_current, _write_scan  # noqa: E402

LAYOUT = dict(cor_main_detector=3.25, vectors=[(1.0, -2.5)], measured=[(5.8, -0.97)], axis_first_scan=3.3, quantum=0.25)


@pytest.mark.parametrize("lag,radius", [(0, 0), (0, 1), (2, 0), (-1, 2), (145, 52), (-210, 209)])
def test_align_monitor_current(lag, radius):
    data = np.linspace(0.08, 0.077, 500)
    data[198:] += 0.017
    current = data[::2]
    saved = current.copy()
    aligned = calibration.align_monitor_current(current, lag, radius)
    smoothed = np.convolve(np.pad(current, radius, mode="edge"), np.ones(2 * radius + 1), mode="valid")
    expected = (smoothed / (2 * radius + 1))[np.clip(np.arange(len(current)) + lag, 0, len(current) - 1)]
    np.testing.assert_allclose(aligned, expected, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(current, saved)
    assert not np.shares_memory(current, aligned)


@pytest.mark.parametrize("series,delay,radius", [
    ([], 0, 0), ([[1]], 0, 0), ([0], 0, 0), ([-0.1], 0, 0), ([np.nan], 0, 0),
    ([np.inf], 0, 0), ([1], 0, -1), ([1], 0, 1), ([1], 1, 0), ([1], -1, 0),
])
def test_align_monitor_current_rejects_invalid_input(series, delay, radius):
    with pytest.raises(ValueError, match="align_monitor_current"):
        calibration.align_monitor_current(series, delay, radius)


def _pair(tmp_path):
    _write_scan(tmp_path, "s_HA", yrot_mm=0.00864)      # the axis a pixel right of the middle
    _write_scan(tmp_path, "s_TA", yrot_mm=0.03)
    p = bliss.pair_companions(bliss.discover_scans(str(tmp_path)))
    return p["main"], p["companion"]


def test_reduction(tmp_path):
    main, _ = _pair(tmp_path)
    dark, flats = calibration.reduce_darks_flats(main)
    _, late = calibration.reduce_darks_flats(main, last_flats=1)
    k = {e[0]: i for i, e in enumerate(ENTRIES)}           # every frame of entry i holds the value i
    assert dark.shape == (ROWS, COLS) and flats.shape == (2, ROWS, COLS)
    assert (dark == k["2.1"]).all()
    current, kinds = _expected_current()
    for s, entry in enumerate(("3.1", "5.1")):
        ctl = current[kinds == 1][4 * s:4 * s + 4]
        f = np.float32(k[entry])
        expect = sum((dark + (f - dark) * (np.float32(0.2) / np.float32(c)) for c in ctl), np.zeros_like(dark)) / np.float32(4)
        np.testing.assert_array_equal(flats[s], expect)
        np.testing.assert_array_equal(late[s], dark + (f - dark) * (np.float32(0.2) / np.float32(ctl[-1])))


def test_calibrate_and_its_caches(tmp_path):
    main, comp = _pair(tmp_path)
    cache = tmp_path / "cache"
    lines = []
    cal, arrays = calibration.calibrate([main, comp], LAYOUT, cache_dir=str(cache), log=lines.append)
    assert cal.main == main.name and cal.companion == comp.name and cal.version == calibration.CALIBRATION_VERSION
    pl, width, anchor = calibration.placement_from_vectors(LAYOUT["vectors"], COLS)
    assert cal.rot_center == 3.25 + anchor == 5.75 and cal.merged_width == width == COLS + 3
    assert (cal.placement[main.name].shift_x, cal.placement[main.name].x_readjustment) == (pl[0].shift_x, pl[0].x_readjustment) == (2, -0.5)
    assert cal.placement[comp.name].z_readjustment == 1.0
    assert cal.detector_blur_field == [] and cal.details["detector_blur"]["reason"] == "4 flats in the first series"
    assert any("detector blur: not measured" in line for line in lines)
    assert cal.details["layout"] == dict(axis_first_scan=3.3, axis_second_scan=5.8, second_scan_rows=-0.97, quantum=0.25)
    np.testing.assert_array_equal(arrays["weight_map"], calibration.weight_map([arrays["companion_flats"], arrays["main_flats"]]))
    (aw_m, aw_c) = calibration.apodisation_widths(COLS, main.estimated_cor_from_motor_pix, LAYOUT["vectors"][0][1])
    np.testing.assert_array_equal(arrays["main_weight"], arrays["weight_map"] * _core.apodisation_mask(COLS, aw_m[0], aw_m[1], 1e-8)[None, :])

    # the caches: an array file whose first line names its arrays, and calibration.json
    with open(cache / "calibration_arrays.bin", "rb") as fh:
        head = json.loads(fh.readline())
        data = fh.read()
    assert head["fingerprint"] == cal.fingerprint == calibration.acquisition_fingerprint(main, comp)
    names = [a["name"] for a in head["arrays"]]
    assert names == ["main_dark", "main_flats", "companion_dark", "companion_flats", "weight_map"]
    flats = head["arrays"][1]
    assert flats["shape"] == [2, ROWS, COLS]
    np.testing.assert_array_equal(np.frombuffer(data, "<f4", count=2 * ROWS * COLS, offset=flats["offset"]).reshape(2, ROWS, COLS), arrays["main_flats"])
    assert json.loads((cache / "calibration.json").read_text())["fingerprint"] == cal.fingerprint

    lines.clear()
    again, arrays2 = calibration.calibrate([main, comp], LAYOUT, cache_dir=str(cache), log=lines.append)
    assert any("calibration loaded from" in line for line in lines) and not any("reducing" in line for line in lines)
    for k in arrays:
        np.testing.assert_array_equal(arrays2[k], arrays[k])

    # another merged frame keeps the cached reduction and blur, and places the scans anew
    other = dict(LAYOUT, vectors=[(0.0, -3.0)])
    moved, _ = calibration.calibrate([main, comp], other, cache_dir=str(cache), log=lines.append)
    assert moved.vector == (0.0, -3.0) and moved.rot_center == 6.25

    # replaced data under the same name: another fingerprint, the caches are ignored and made again
    f = main.referenced_files()[0]
    with h5py.File(f, "a") as h:
        h.attrs["touched"] = 1
    main = bliss.open_scan(main.master)
    assert calibration.acquisition_fingerprint(main, comp) != cal.fingerprint
    lines.clear()
    calibration.calibrate([main, comp], LAYOUT, cache_dir=str(cache), log=lines.append)
    assert any("other acquisition / version, ignored" in line for line in lines) and any("reducing" in line for line in lines)


def test_reduced_darks_flats_cache(tmp_path):
    main, _ = _pair(tmp_path)
    made = calibration.reduced_darks_flats(main, str(tmp_path / "c"), print)
    path = tmp_path / "c" / f"darks_flats_{main.name}.bin"
    assert path.exists()
    path.write_bytes(path.read_bytes().replace(b'"fingerprint": "', b'"fingerprint": "x', 1))   # another acquisition's
    lines = []
    again = calibration.reduced_darks_flats(main, str(tmp_path / "c"), lines.append)
    assert any("made again" in line for line in lines)
    for a, b in zip(made, again):
        np.testing.assert_array_equal(a, b)


def test_occluded_flat_series_is_replaced(tmp_path):
    """When a post-scan flat series fails to clear the sample or case (spatially non-uniform attenuation >10%
    relative to the open-beam flat, as in PHerc0125), calibrate() replaces it with the clean reference flat and
    rebuilds the weight map — while leaving uniform intensity drift untouched."""
    main, comp = _pair(tmp_path)

    def fill(frame_list, value):
        for fi in sorted(set(frame_list.file_index)):
            with h5py.File(frame_list.files[fi], "r+") as f:
                ds = f[frame_list.dataset]
                arr = np.broadcast_to(np.asarray(value, dtype=np.uint16), ds.shape)
                ds[...] = arr

    for sc in (main, comp):
        fill(sc.darks, 100)
        fill(sc.flats[0], 20100)
    occluded = np.full((1, ROWS, COLS), 20100, dtype=np.uint16)
    occluded[:, :, COLS // 2:] = 15100  # 25% shadow over half the detector
    fill(main.flats[1], occluded)
    fill(comp.flats[1], 19500)  # uniform ~3% drift, no occlusion
    main, comp = bliss.open_scan(main.master), bliss.open_scan(comp.master)
    lines = []
    _, arrays = calibration.calibrate([main, comp], LAYOUT, cache_dir=str(tmp_path / "cache"), log=lines.append)
    assert any("flat series 1" in line and "occluded" in line for line in lines), lines
    np.testing.assert_array_equal(arrays["main_flats"][1], arrays["main_flats"][0])
    assert not np.allclose(arrays["companion_flats"][1], arrays["companion_flats"][0])
