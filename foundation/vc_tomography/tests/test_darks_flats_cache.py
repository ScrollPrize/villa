"""The shared cache of reduced darks and flats (calibration::reduced_darks_flats / keep_darks_flats): darks and flats
given from elsewhere (ESRF's ETF dark.h5 / flats.h5) kept as the scan's own, then used by the intensity calibration
and the geometry calibration's session instead of the scan's dark and flat frames, so that one cache_dir reads them
once for every step."""
from pathlib import Path

import numpy as np
import pytest

from vc_tomography import _core, bliss, calibration

h5py = pytest.importorskip("h5py")
from test_intensity_calibration import LAYOUT, _pair  # noqa: E402
from test_scan import COLS, ROWS  # noqa: E402


def _given(rows, cols, series):
    """darks and flats unlike any the scans' frames reduce to (the series a few percent apart, none occluded)"""
    rng = np.random.default_rng(7)
    dark = rng.uniform(90, 110, (rows, cols)).astype(np.float32)
    beam = rng.uniform(4000, 6000, (rows, cols))
    flats = np.stack([dark + beam * (1 - 0.02 * k) for k in range(series)]).astype(np.float32)
    return dark, flats


def _record(tmp_path):
    """test_calibration's record, with the motors' places that a scan (open_scan) also reads"""
    from test_calibration import _write_record
    master = str(_write_record(tmp_path, np.random.default_rng(4)))
    with h5py.File(master, "a") as f:
        for e in list(f):
            if "det3" in f[e].get("instrument", {}):
                for name, value in dict(srot=0.0, sz=-10.0, yrot=1.0).items():
                    f[f"{e}/instrument/positioners/{name}"] = value
    return master


def test_kept_darks_flats_are_read_back(tmp_path):
    main, _ = _pair(tmp_path)
    dark, flats = _given(ROWS, COLS, 2)
    cache = tmp_path / "c"
    calibration.keep_darks_flats(main, str(cache), dark, flats)
    assert (cache / f"darks_flats_{main.name}.bin").exists()
    lines = []
    got = calibration.reduced_darks_flats(main, str(cache), lines.append)
    assert any("read from" in line and "keep_darks_flats" in line for line in lines)
    np.testing.assert_array_equal(got[0], dark)
    np.testing.assert_array_equal(got[1], flats)

    # changed dark or flat files: the kept arrays are not the scan's any more and are made again from its frames
    with h5py.File(main.darks.files[0], "a") as h:
        h.attrs["touched"] = np.arange(100)
    lines.clear()
    again = calibration.reduced_darks_flats(bliss.open_scan(main.master), str(cache), lines.append)
    assert any("made again" in line for line in lines)
    np.testing.assert_array_equal(again[0], calibration.reduce_darks_flats(main)[0])


def test_supplied_calibration_for_a_local_band_mirror(tmp_path):
    scan, _ = _pair(tmp_path)
    cache = str(tmp_path / "c")
    original = calibration.reduced_darks_flats(scan, cache)
    raw = Path(scan.darks.files[0])
    away = raw.rename(raw.with_suffix(".away"))
    # Removing a source must never turn the earlier reduction into a valid mirror entry.
    with pytest.raises(ValueError):
        calibration.reduced_darks_flats(scan, cache)
    given = _given(ROWS, COLS, 2)
    calibration.keep_darks_flats(scan, cache, *given)
    got = calibration.reduced_darks_flats(bliss.open_scan(scan.master), cache)
    for a, b in zip(got, given):
        np.testing.assert_array_equal(a, b)

    with h5py.File(scan.master, "a") as h:
        h.attrs["changed"] = np.arange(100)
    with pytest.raises(ValueError):
        calibration.reduced_darks_flats(scan, cache)
    calibration.keep_darks_flats(scan, cache, *given)
    away.rename(raw)
    for a, b in zip(calibration.reduced_darks_flats(scan, cache), original):
        np.testing.assert_array_equal(a, b)


def test_kept_darks_flats_of_another_shape_are_refused(tmp_path):
    main, _ = _pair(tmp_path)
    dark, flats = _given(ROWS, COLS, 2)
    with pytest.raises(ValueError, match="series"):
        calibration.keep_darks_flats(main, str(tmp_path), dark, flats[:1])
    with pytest.raises(ValueError):
        calibration.keep_darks_flats(main, str(tmp_path), dark[:-1], flats[:, :-1])
    with pytest.raises(ValueError):
        calibration.keep_darks_flats(main, str(tmp_path), dark, flats[:, :, :-1])


def test_intensity_calibration_uses_the_kept_darks_flats(tmp_path):
    main, comp = _pair(tmp_path)
    cache = tmp_path / "cache"
    dark, flats = _given(ROWS, COLS, 2)
    calibration.keep_darks_flats(main, str(cache), dark, flats)
    lines = []
    _, arrays = calibration.calibrate([main, comp], LAYOUT, cache_dir=str(cache), log=lines.append)
    np.testing.assert_array_equal(arrays["main_dark"], dark)
    np.testing.assert_array_equal(arrays["main_flats"], flats)
    # the companion had none kept: reduced from its frames, and kept for the next step
    np.testing.assert_array_equal(arrays["companion_dark"], calibration.reduce_darks_flats(comp)[0])
    assert (cache / f"darks_flats_{comp.name}.bin").exists()


def test_geometry_session_uses_the_shared_cache(tmp_path):
    master = _record(tmp_path)
    scan = bliss.open_scan(master)
    plain = _core.CalibrationSession([master])
    frames_dark = plain.dark(0)

    # no darks and flats kept: the session reduces them once into the cache, as reduce_darks_flats does
    cache = tmp_path / "cache"
    s = _core.CalibrationSession([master])
    s.set_darks_flats_cache(str(cache))
    reduced = calibration.reduce_darks_flats(scan)
    np.testing.assert_array_equal(s.dark(0), reduced[0])
    np.testing.assert_allclose(s.dark(0), frames_dark, rtol=1e-6)
    assert (cache / f"darks_flats_{scan.name}.bin").exists()

    # darks and flats kept for the scan: the session's dark is theirs and its gain the flats' mean less the dark
    dark, flats = _given(*frames_dark.shape, len(scan.flats))
    calibration.keep_darks_flats(scan, str(cache), dark, flats)
    s = _core.CalibrationSession([master])
    s.set_darks_flats_cache(str(cache))
    np.testing.assert_array_equal(s.dark(0), dark)
    np.testing.assert_allclose(s.gain(0), np.maximum(1.0, flats.astype(np.float64).mean(axis=0) - dark), rtol=1e-6)

    # binned: the kept arrays binned as the frames are
    b = _core.CalibrationSession([master], bin=2)
    b.set_darks_flats_cache(str(cache))
    np.testing.assert_allclose(b.dark(0), calibration.binned_images(dark, 2), rtol=1e-6)
