"""Frames read binned (RawReader's bin): the mean of b x b stored pixels, as a detector's mean binning gives it; and
binned frames through the calibration session and the reconstruction (the side-by-side acquisition of
tests/test_reconstruct_scans_side_by_side.py)."""
import json

import numpy as np
import pytest

from vc_tomography import _core
from vc_tomography.recon import HelicalRecon
from helpers import s3_server

h5py = pytest.importorskip("h5py")
NAME = "/entry_0000/instrument/det2/data"
from test_reconstruct_scans_side_by_side import OUTER, PEAK_NEAR, PEAK_OUTER, _geometry, _peak, acquisition  # noqa: E402,F401
from test_reconstruct_tool import COLS, PIXEL_UM, ROWS  # noqa: E402


def _binned(frames, b, rows=None, cols=None):
    """numpy's mean of b x b (the rows and columns beyond the last whole bin left out), rounded halves up for uint16"""
    n, R, C = frames.shape
    r, c = R // b, C // b
    s = frames[:, :r * b, :c * b].astype(np.float64).reshape(n, r, b, c, b).sum(axis=(2, 4))
    if frames.dtype == np.uint16:
        return ((s.astype(np.int64) + (b * b) // 2) // (b * b)).astype(np.uint16)
    return (s / (b * b)).astype(np.float32)


def _plain(path, data):
    with h5py.File(path, "w") as f:
        f.create_dataset(NAME, data=data, chunks=(1,) + data.shape[1:])


def _window(binned, row0, nrows):
    """rows [row0, row0 + nrows) of each binned frame, zero outside it"""
    n, r, c = binned.shape
    out = np.zeros((len(row0), nrows, c), binned.dtype)
    for i, r0 in enumerate(row0):
        for k in range(nrows):
            if 0 <= r0 + k < r:
                out[i, k] = binned[i, r0 + k]
    return out


@pytest.mark.parametrize("b", [2, 3, 4])
def test_plain_frames_binned(tmp_path, b):
    rng = np.random.default_rng(b)
    data = rng.integers(0, 65536, (6, 37, 50)).astype(np.uint16)  # (37 rows: a partial bin at the end for 2, 3, 4)
    data[0] = 65535                                                # the largest sums still fit
    _plain(tmp_path / "a.h5", data)
    r = _core.RawReader([str(tmp_path / "a.h5")], NAME, 37, 50, bin=b)
    want = _binned(data, b)
    assert (r.rows, r.cols, r.bin, r.reduce) == (37 // b, 50 // b, b, 0)
    fi, fr = np.zeros(6, np.int32), np.arange(6, dtype=np.int32)
    assert np.array_equal(r.read_frames(fi, fr, 3), want)
    # windows that leave the binned frame at either end are zero there (a partial bin is not a row)
    row0 = np.array([-2, 0, 3, r.rows - 2, r.rows, 1], np.int32)
    assert np.array_equal(r.read_rows(fi, fr, row0, 5, 2), _window(want, row0, 5))
    # rows announced ahead change nothing
    r.prefetch_rows(fi, fr, row0, 5)
    assert np.array_equal(r.read_rows(fi, fr, row0, 5, 2), _window(want, row0, 5))


def test_float_frames_binned_without_rounding(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 16, 18)).astype(np.float32)
    _plain(tmp_path / "f.h5", data)
    r = _core.RawReader([str(tmp_path / "f.h5")], NAME, 16, 18, dtype="float32", bin=2)
    got = r.read_frames(np.zeros(3, np.int32), np.arange(3, dtype=np.int32))
    assert np.allclose(got, _binned(data, 2), rtol=0, atol=1e-6)


def test_jpeg2000_frames_binned(tmp_path):
    if not _core.jpeg2000_frames_supported():
        pytest.skip("built without OpenJPEG")
    from test_calibration import _write_frames
    rng = np.random.default_rng(1)
    data = rng.integers(1000, 4000, (3, 40, 64)).astype(np.uint16)
    _write_frames(tmp_path / "j.h5", data, chunk_rows=10)            # reversible: the stored values are these
    stored = _core.RawReader([str(tmp_path / "j.h5")], "/entry_0000/instrument/det3/data", 40, 64)
    assert stored.storage(0)["compressed"]
    r = _core.RawReader([str(tmp_path / "j.h5")], "/entry_0000/instrument/det3/data", 40, 64, bin=4)
    fi, fr = np.zeros(3, np.int32), np.arange(3, dtype=np.int32)
    assert np.array_equal(r.read_frames(fi, fr), _binned(data, 4))


def test_bin_and_reduce_are_not_both_given(tmp_path):
    with pytest.raises(ValueError, match="either reduced"):
        _core.RawReader([], NAME, 64, 64, reduce=1, bin=2)
    with pytest.raises(ValueError, match="no whole bin"):
        _core.RawReader([], NAME, 3, 64, bin=4)
    with pytest.raises(ValueError, match="bin is 1"):
        _core.RawReader([], NAME, 64, 64, bin=0)


def test_remote_frames_binned_by_byte_ranges(tmp_path):
    bucket = tmp_path / "bucket"
    (bucket / "scan").mkdir(parents=True)
    rng = np.random.default_rng(5)
    data = rng.integers(0, 60000, (8, 30, 44)).astype(np.uint16)
    _plain(bucket / "scan" / "det2_0000.h5", data)
    want = _binned(data, 2)
    fi, fr = np.zeros(4, np.int32), np.array([0, 3, 5, 7], np.int32)
    row0 = np.array([-1, 0, 4, 12], np.int32)
    with s3_server(bucket) as url:
        r = _core.RawReader([f"{url}/scan/det2_0000.h5"], NAME, 30, 44, bin=2)
        assert r.remote(0)
        assert np.array_equal(r.read_rows(fi, fr, row0, 6, 2), _window(want[fr], row0, 6))
        r.prefetch_rows(fi, fr, row0 + 1, 6)
        assert np.array_equal(r.read_rows(fi, fr, row0 + 1, 6, 2), _window(want[fr], row0 + 1, 6))
        assert np.array_equal(r.read_frames(fi, fr), want[fr])


# ---------------------------------------------------------------- binned frames through the calibration and the reconstruction

def _centroid(img, at, reach, level=0.3):
    """the centre of mass (y, x) of what lies above `level` x the value at `at` (less that much), within `reach` px
    (unbiased by the pixels' size, unlike a mask's centre)"""
    y0, x0 = at[0] - reach, at[1] - reach
    box = img[y0:at[0] + reach + 1, x0:at[1] + reach + 1].astype(np.float64)
    w = np.clip(box - level * img[at], 0, None)
    yy, xx = np.mgrid[:box.shape[0], :box.shape[1]]
    return np.array([y0 + (w * yy).sum() / w.sum(), x0 + (w * xx).sum() / w.sum()])


def test_darks_and_flats_binned_as_the_frames():
    from vc_tomography import calibration as C
    rng = np.random.default_rng(3)
    x = rng.normal(100, 10, (2, 3, 21, 30)).astype(np.float32)
    got = C.binned_images(x, 4)
    assert got.shape == (2, 3, 5, 7)
    np.testing.assert_allclose(got, x[..., :20, :28].astype(np.float64).reshape(2, 3, 5, 4, 7, 4).mean(axis=(3, 5)), rtol=1e-6)


def test_a_calibration_session_reads_binned(tmp_path):
    """the geometry calibration's session at bin 2: the frames, the dark and the gain binned, the pixel twice as large,
    and the line integrals of the binned frames"""
    from vc_tomography import calibration as C
    from test_calibration import _write_record
    master = str(_write_record(tmp_path, np.random.default_rng(4)))            # (24 x 40 frames)
    full, b = _core.CalibrationSession([master]), _core.CalibrationSession([master], bin=2)
    assert (b.info(0)["rows"], b.info(0)["cols"], b.info(0)["pixel_um"]) == (12, 20, 2 * full.info(0)["pixel_um"])
    frames = np.array([0, 5, 11], np.int64)
    raw = full.read_rows(0, 2, frames, 0, 24)
    assert np.array_equal(b.read_rows(0, 2, frames, 0, 12), _binned(raw, 2))
    dark, gain = C.binned_images(full.dark(0), 2), C.binned_images(full.gain(0), 2)
    np.testing.assert_allclose(b.dark(0), dark, rtol=1e-6)
    np.testing.assert_allclose(b.gain(0), gain, rtol=1e-6)
    want = -np.log((_binned(raw, 2) - dark) / gain)
    np.testing.assert_allclose(b.line_integrals(0, 2, frames, np.zeros(3, np.int32), 12, 0, 20), want, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="either reduced"):
        _core.CalibrationSession([master], reduce=1, bin=2)


def test_reconstruction_of_binned_frames(tmp_path, acquisition):
    """bin 2 from the detector's files and the stored pixels' geometry: the slices of the binned frames, every
    Gaussian of the sample where the stored frames' slices put it (half as many pixels from the axis) and as dense"""
    root, masters, n = acquisition
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(_geometry(masters, n), default=float))
    params = dict(geometry=str(path), sharpness_weighting="auto")
    full = HelicalRecon(root / "projections", device="cpu", params=dict(params, sharpness_weighting="off"), log=lambda *a: None)
    h = (full.lo + full.hi) // 2
    img = full.reconstruct_heights(h, h + 1)[0]
    _, _, at = _peak(img, 280, 110, 190)
    want = _centroid(img, at, 24) - 280

    lines = []
    r = HelicalRecon(root / "projections", device="cpu", params=params, log=lines.append, bin=2)
    assert r._r.bin == 2 and r._r.reduce == 0
    assert (r.cal.rows, r.cal.cols) == (ROWS // 2, COLS // 2) and r.cal.merged_width == COLS // 2 + 70
    # the rotation axis: stored merged column 280 is binned (280 - 0.5) / 2
    assert r.cal.rot_center == 139.75 and r.info["grid_size"] == 281
    assert r.arrays["main_dark"].shape == (ROWS // 2, COLS // 2) and r.arrays["companion2_flats"].shape == (2, ROWS // 2, COLS // 2)
    assert r.cal.apodisation["s_B_HA_0001"] == (25.0, 50.25)
    assert any("bins of 2 x 2" in line for line in lines)
    provenance = r.provenance()
    assert provenance["frames"]["bin"] == 2 and provenance["pixel_size_m"] == pytest.approx(2 * PIXEL_UM * 1e-6)
    assert provenance["resolved_sharpness_weighting"] == ""          # (auto: the blur field is the stored pixels')
    hb = (r.lo + r.hi) // 2
    binned = r.reconstruct_heights(hb, hb + 1)[0]
    assert binned.shape == (281, 281) and np.isfinite(binned).all()
    value, radius, at = _peak(binned, 140, 55, 95)
    assert value == pytest.approx(PEAK_OUTER, rel=0.04) and radius == pytest.approx(OUTER[0] / 2, abs=1.0)
    assert np.abs(2 * (_centroid(binned, at, 12) - 140) - want).max() < 0.05      # stored pixels
    value, _, _ = _peak(binned, 140, 0, 30)
    assert value == pytest.approx(PEAK_NEAR, rel=0.04)

    # refused: binned and reduced at once, the reference's mode, noise splitting of the binned frames
    with pytest.raises(ValueError, match="either reduced"):
        HelicalRecon(root / "projections", device="cpu", params=params, log=lambda *a: None, reduce=1, bin=2)
    with pytest.raises(ValueError, match="legacy_reference"):
        HelicalRecon(root / "projections", device="cpu", params=dict(params, mode="legacy_reference"), log=lambda *a: None, bin=2)
    with pytest.raises(ValueError, match="reduced or binned"):
        noisy = HelicalRecon(root / "projections", device="cpu", params=dict(params, noise_split="scale=0.5,seed=1,gain=1.5,floor=0"), log=lambda *a: None, bin=2)
        noisy.reconstruct_heights(hb, hb + 1)
