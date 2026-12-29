"""Gridding corrections of the default mode: the kernel of fractional column offsets (x_interp), the chunk-independent
luminosity window, and the calibration guards (rotation-axis drift, sub-pixel overlap cross-check)."""
import h5py
import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core

from helpers import raw_scan
from test_sirt_pipeline import helical_scan, recon

NU = 0.25   # cycles / pixel of the column pattern


def pattern_scan(tmp_path, offset, first=0, nd=24, nu=NU):
    """every frame: 1 + 5 % cos(2 pi nu column); the scan sits `offset` columns right of the merged origin and
    starts `first` angular steps after 0"""
    nr, ngrid = 12, 64
    p = np.arange(193)
    angles, z = (p + first) * (360 / ngrid), p * .06
    row = np.rint(40000 * (1 + .05 * np.cos(2 * np.pi * nu * np.arange(nd)))).astype(np.uint16)
    raw = np.broadcast_to(row, (len(p), nr, nd))
    return raw_scan(tmp_path / f"pattern_{offset}_{first}_{nd}_{nu}.h5", raw, angles, z * .01, x_readjustment=-offset)


def amplitude(sino, nu=NU, lo=4, hi=20):
    """amplitude of the nu component over the interior columns (whole periods, away from the detector edges)"""
    x = np.arange(lo, hi)
    s = sino[:, 0, lo:hi].mean(0)
    return 2 * abs(((s - s.mean()) * np.exp(-2j * np.pi * nu * x)).mean())


@pytest.mark.parametrize("backprojector", ["fbp", "sirt"])   # padded / measured-only gridding
def test_fractional_column_offset_kernel(tmp_path, device, backprojector):
    kw = dict(backprojector=backprojector, tomo_params={"num_iter": "1"} if backprojector == "sirt" else {})
    sino = lambda offset, **k: recon(pattern_scan(tmp_path, offset), device, **kw, **k).reconstruct(7, 8, debug=True)["sino"]
    ref = amplitude(sino(0.0))
    assert ref > 0.04
    # half a pixel: the reference splat averages two columns, cos(pi nu); the kernels keep the pattern
    expect = {"linear": np.cos(np.pi * NU), "cubic": 1.125 * np.cos(np.pi * NU) - 0.125 * np.cos(3 * np.pi * NU),
              "lanczos3": 1.027}
    for kernel, e in expect.items():
        assert abs(amplitude(sino(0.5, x_interp=kernel)) / ref - e) < 0.01, kernel
    # the default, sinc: the rows delayed exactly (see test_fractional_column_offset_exact; this detector is 24
    # columns wide, all of them near an end); measured-only gridding keeps the lanczos3 kernel
    assert abs(amplitude(sino(0.5)) / ref - (expect["lanczos3"] if backprojector == "sirt" else 1.0)) < 0.03
    assert abs(amplitude(sino(0.5, x_interp="sinc")) / amplitude(sino(0.5)) - 1) < 1e-6
    # the legacy reference keeps the splat whatever is asked
    assert abs(amplitude(sino(0.5, x_interp="lanczos3", legacy_reference=True)) / ref - expect["linear"]) < 0.01
    # the accumulated weights are the splat's
    w = lambda k: recon(pattern_scan(tmp_path, 0.5), device, x_interp=k, **kw).reconstruct(7, 8, debug=True)["weights"]
    np.testing.assert_allclose(w("lanczos3"), w("linear"), rtol=1e-5)
    np.testing.assert_allclose(w("sinc"), w("linear"), rtol=1e-5)
    with pytest.raises(Exception):
        recon(pattern_scan(tmp_path, 0.5), device, x_interp="bspline3", **kw)


def test_fractional_column_offset_exact(tmp_path, device):
    """x_interp=sinc keeps the whole band of a scan placed at a fractional column offset: at 0.45 cycles / pixel and
    half a pixel the lanczos3 kernel passes 0.35, the two-column splat 0.16."""
    nu, nd, win = 0.45, 160, dict(lo=40, hi=120)    # 80 columns = 36 periods, 40 from the detector's ends
    sino = lambda offset, **k: recon(pattern_scan(tmp_path, offset, nd=nd, nu=nu), device, backprojector="fbp",
                                     **k).reconstruct(7, 8, debug=True)["sino"]
    ref = amplitude(sino(0.0), nu, **win)
    assert ref > 0.04
    lanczos = 2 * (0.6079 * np.cos(np.pi * nu) - 0.1351 * np.cos(3 * np.pi * nu) + 0.0243 * np.cos(5 * np.pi * nu)) / 0.9942
    assert abs(amplitude(sino(0.5, x_interp="sinc"), nu, **win) / ref - 1) < 0.01
    assert abs(amplitude(sino(0.5, x_interp="lanczos3"), nu, **win) / ref - lanczos) < 0.01
    assert abs(amplitude(sino(0.5, x_interp="linear"), nu, **win) / ref - np.cos(np.pi * nu)) < 0.01
    # the pattern lands where it should: the scan at 0.5 is the scan at 0 delayed by half a pixel
    a, b = sino(0.0)[:, 0, 40:120].mean(0), sino(0.5, x_interp="sinc")[:, 0, 40:120].mean(0)
    x = np.arange(40, 120)
    phase = lambda s: np.angle(((s - s.mean()) * np.exp(-2j * np.pi * nu * x)).mean())
    assert abs(np.angle(np.exp(1j * (phase(b) - phase(a) + 2 * np.pi * nu * 0.5)))) < 0.02
    # an integer offset needs no shift: identical with every setting
    np.testing.assert_array_equal(sino(1.0, x_interp="sinc"), sino(1.0, x_interp="lanczos3"))


@pytest.mark.parametrize("backprojector", ["fbp", "ghbp"])
def test_luminosity_window_is_chunk_independent(tmp_path, device, backprojector):
    scan, *_ = helical_scan(tmp_path)
    companion, *_ = helical_scan(tmp_path, gain=.9)
    r = recon([scan, companion], device, backprojector=backprojector, luminosity_repartition=100.)
    assert r.info["margin"] == 12                      # the window's context rows
    chunk = r.reconstruct(5, 10, debug=True)
    single = [r.reconstruct(h, h + 1, debug=True) for h in range(5, 10)]
    np.testing.assert_allclose(chunk["sino"], np.concatenate([s["sino"] for s in single], axis=1), atol=2e-6)
    np.testing.assert_allclose(chunk["slices"], np.concatenate([s["slices"] for s in single]), atol=2e-6, rtol=2e-5)
    # the legacy reference clips the window to the chunk, as the reference does
    assert recon([scan, companion], device, backprojector=backprojector, luminosity_repartition=100.,
                 legacy_reference=True).info["margin"] == 0


def test_angle_subsets(tmp_path, device):
    """the two halves of a scan: half the projections each, on half the angles, the same object"""
    scan, *_ = helical_scan(tmp_path)
    kw = dict(backprojector="fbp", tomo_params={})
    whole = recon(scan, device, **kw)
    halves = [recon(scan, device, n_grid=0, angle_subsets=2, angle_subset=i, **kw) for i in (0, 1)]
    assert whole.info["projections"] == [193] and [h.info["projections"] for h in halves] == [[97], [96]]
    assert all(h.info["n_grid"] == 32 and h.info["doable"] == whole.info["doable"] for h in halves)
    a = whole.reconstruct(6, 9)
    b = [h.reconstruct(6, 9) for h in halves]
    for x in b:
        assert np.abs(x - a).max() < 0.03 * np.abs(a).max()
    assert np.abs(b[0] - b[1]).max() > 0                       # (not the same projections)
    # subsets go by angle: a companion that starts one step later keeps the main scan's angles in each half
    pair = [pattern_scan(tmp_path, 0.0), pattern_scan(tmp_path, 0.5, first=1)]
    counts = [recon(pair, device, n_grid=0, angle_subsets=2, angle_subset=i, **kw).info["projections"] for i in (0, 1)]
    assert counts == [[97, 96], [96, 97]]
    with pytest.raises(Exception):
        recon(scan, device, angle_subsets=2, angle_subset=2, **kw)
    with pytest.raises(Exception):
        recon(scan, device, angle_subsets=2, angle_subset=0, legacy_reference=True, **kw)


@pytest.mark.parametrize("per_turn", [130.456, 129.495])
def test_angle_subsets_keep_every_nth_exposure_across_slips(per_turn):
    """a turn that is not a whole number of steps (the 2025 ESRF scans: 13000.456, 15001.495 projections per turn)
    slips the recorded angles by a bin against the grid every few turns, and the encoder's jitter about the half-bin
    point there makes nearest-angle bins irregular: by exposure slot a subset keeps every 4th projection throughout,
    and a companion recorded at the same angles keeps the same ones"""
    rng = np.random.default_rng(11)
    step = 360.0 / per_turn
    angles = (np.arange(int(12 * per_turn)) + rng.uniform(-0.15, 0.15, int(12 * per_turn))) * step
    full, phase = int(round(per_turn)), 0.0                             # (grid_angle_count, angle_grid_phase)
    by_angle = [np.asarray(_core.angle_subset(angles, full, phase, 4, i)) for i in range(4)]
    assert any(len(set(np.diff(k))) > 1 for k in by_angle)            # (the irregular gaps this guards against)
    slot = (angles[-1] - angles[0]) / (len(angles) - 1)                 # (recorded_angle_step)
    by_slot = [np.asarray(_core.angle_subset(angles, full, phase, 4, i, slot)) for i in range(4)]
    assert all(np.all(np.diff(k) == 4) for k in by_slot)
    assert sorted(np.concatenate(by_slot).tolist()) == list(range(len(angles)))
    companion = angles + rng.uniform(-0.03, 0.03, len(angles)) * step
    assert all(np.array_equal(_core.angle_subset(companion, full, phase, 4, i, slot), by_slot[i]) for i in range(4))
    # a companion (or a mosaic tile) whose frames start 150 later keeps the same exposures in the main scan's slots
    # (origin: its first angle); counted from its own first angle it would keep the neighbours (the grid is not
    # 360 / step)
    later = companion[150:]
    for origin, agree in ((angles[0], True), (None, False)):
        kept = [np.asarray(_core.angle_subset(later, full, phase, 4, i, slot, origin)) + 150 for i in range(4)]
        same = [np.array_equal(k, by_slot[i][by_slot[i] >= 150]) for i, k in enumerate(kept)]
        assert all(same) if agree else not any(same)


def test_fractional_companion_turn_preserves_exposure_gaps():
    """a companion turned by 3.45 steps sits near the half-slot point of the main scan's phase: counted by exposure
    periods, the jitter there keeps one exposure per slot, and a dropped exposure (period 3) stays a gap"""
    periods = np.array([0, 1, 2, 4, 5, 6])
    angles = periods + 3.45 + np.array([0, .05, 0, .05, 0, .05])
    assert _core.angle_subset(angles, 360, 0., 4, 0, 1.) == [1, 4]
    assert _core.angle_subset(angles, 360, 0., 4, 0, 1., 3.45) == [1, 4]


@pytest.mark.parametrize("per_turn", [130.456, 129.495])
def test_a_turned_companion_starting_later_keeps_every_nth_exposure(per_turn):
    """a companion turned against the main scan by 3.45 steps (PHerc0358's TA) and with its first 150 frames left
    out, in the main scan's slots: every subset keeps every 4th of its exposures, the four together all of them
    once, and leaving out one more of its first frames keeps the same ones (seed 154 at 130.456: that frame moves
    the exposures' mean offset across the half-slot point, where rounding about it renumbered every exposure)"""
    rng = np.random.default_rng(154)
    step, n = 360.0 / per_turn, int(12 * per_turn)
    main = (np.arange(n) + rng.uniform(-0.15, 0.15, n)) * step
    turned = (np.arange(n) + 3.45 + rng.uniform(-0.15, 0.15, n)) * step
    full, phase, slot = int(round(per_turn)), 0.0, (main[-1] - main[0]) / (n - 1)
    kept = [np.asarray(_core.angle_subset(turned[150:], full, phase, 4, i, slot, main[0])) for i in range(4)]
    assert all(np.all(np.diff(k) == 4) for k in kept)
    assert sorted(np.concatenate(kept).tolist()) == list(range(n - 150))
    later = [np.asarray(_core.angle_subset(turned[151:], full, phase, 4, i, slot, main[0])) + 1 for i in range(4)]
    assert all(np.array_equal(k[k >= 1], m) for k, m in zip(kept, later))


@pytest.mark.parametrize("sense", [-1, 1])
def test_subsets_sample_the_same_calibrated_height(tmp_path, device, sense):
    # Travel is +1/4 row per projection. A detector row v sees sample height v - sense * travel.
    frames = np.arange(321)
    travel = frames / 4.
    height = np.arange(32) - sense * travel[:, None]
    signal = (30000 + 200 * height).astype(np.uint16)
    raw = np.broadcast_to(signal[:, :, None], (len(frames), 32, 24))
    scan = raw_scan(tmp_path / "ramp.h5", raw, frames * 360. / 32, travel * .01,
                    row_offset=(-(sense + 1) * travel).tolist())
    # The doable heights are bounded by the recorded travel (not the calibrated row offsets), so slice numbering does
    # not move with the calibration; with sense 1 the calibrated motion runs against the travel and only 0..23 are doable.
    target = 40 if sense < 0 else 12
    for subset in range(4):
        r = recon(scan, device, n_grid=0, backprojector="fbp", angle_subsets=4, angle_subset=subset, z_interp="linear")
        lo, hi = r.info["doable"]
        assert lo <= target < hi
        sino = r.reconstruct(target, target + 1, debug=True)["sino"]
        sampled_height = (50000 * np.exp(-np.median(sino[:, 0, 10])) - 30000) / 200
        assert sampled_height == pytest.approx(target, abs=1e-3)


@pytest.mark.parametrize("direction", [-1, 1])
def test_flat_drift_follows_the_rotation_direction(tmp_path, device, direction):
    frames = np.arange(65)
    angles = direction * frames * 360. / 64
    levels = [20000, 40000, 30000]
    flat_frames = [8, 24, 56]
    transmission = 0.5
    raw = np.rint(transmission * np.interp(frames, flat_frames, levels)).astype(np.uint16)
    scan = raw_scan(tmp_path / "flats.h5", np.broadcast_to(raw[:, None, None], (65, 16, 24)), angles,
                    flats=np.broadcast_to(np.float32(levels)[:, None, None], (3, 16, 24)).copy(),
                    flat_angles_deg=angles[flat_frames])
    r = recon(scan, device, backprojector="fbp", angle_interp="nearest")
    sino = r.reconstruct(8, 9, debug=True)["sino"]
    np.testing.assert_allclose(sino[:, 0, 10], -np.log(transmission), atol=5e-5)


def rolled_scan(tmp_path, offset, slope, nu=0.2, nr=40, nd=48, c0=20.25):
    """a stationary scan whose frames show 1 + 5 % cos(2 pi nu row), displaced along the rows by `offset` and sheared
    by `slope` rows per column about column c0; with its registration (row_offset, row_slope) when `register`"""
    p = np.arange(129)
    r, c = np.mgrid[:nr, :nd].astype(np.float64)

    def make(register):
        frame = np.rint(40000 * (1 + .05 * np.cos(2 * np.pi * nu * (r - offset - slope * (c - c0))))).astype(np.uint16)
        path = tmp_path / f"rolled_{offset}_{slope}.h5"
        reg = dict(row_offset=[-offset] * len(p), row_slope=[slope] * len(p), slope_col=c0) if register else {}
        return raw_scan(path, None if path.exists() else np.broadcast_to(frame, (len(p), nr, nd)), p * (360 / 64), **reg)
    return make


@pytest.mark.parametrize("backprojector", ["fbp", "sirt"])   # padded / measured-only gridding
def test_frame_registration_undoes_offset_and_roll(tmp_path, device, backprojector):
    """frames displaced by 0.3 rows and sheared by 0.08 rows per column (up to 2.2 rows) grid like the plain ones when
    their registration is given (ScanTrajectory::row_offset, row_slope)"""
    kw = dict(backprojector=backprojector, tomo_params={"num_iter": "1"} if backprojector == "sirt" else {},
              rot_center=23.5, grid_size=33)
    sino = lambda scan, **k: recon(scan, device, **kw, **k).reconstruct(12, 28, debug=True)["sino"][:, :, 6:42]
    plain = sino(rolled_scan(tmp_path, 0.0, 0.0)(False))
    assert np.ptp(plain.mean((0, 2))) > 0.08                 # the row pattern is there
    registered = sino(rolled_scan(tmp_path, 0.3, 0.08)(True))
    left = sino(rolled_scan(tmp_path, 0.3, 0.08)(False))
    assert np.abs(registered - plain).max() < 4e-3           # (lanczos3 at 0.2 cycles / row: 0.3 % ripple)
    assert np.abs(left - plain).max() > 0.05
    # the linear vertical kernel takes the same positions
    lin = lambda scan: sino(scan, z_interp="linear")
    assert np.abs(lin(rolled_scan(tmp_path, 0.3, 0.08)(True)) - plain).max() < 0.02
    with pytest.raises(Exception):                           # one value per projection
        _core.make_scan_data(np.arange(4.) * 5, np.zeros(4), .01, 8, 8, 0, 0., 0., np.full(4, .2), np.array([0], np.float32),
                             np.zeros((8, 8), np.float32), np.ones((1, 8, 8), np.float32), np.ones((8, 8), np.float32),
                             _core.RawReader([str(tmp_path / "rolled_0.0_0.0.h5")], "data", 40, 48), np.zeros(4, np.int32),
                             np.arange(4, dtype=np.int32), row_slope=[0.1, 0.1]) and recon(None, device)


def test_sharpness_weighting_with_zero_blur_changes_nothing(tmp_path, device):
    """sharpness_weighting: a zero field gives both weight sets the same weights, and the result of the usual ones bit for
    bit; a field leaves every ray an average of its recordings (weights that sum to one)"""
    run = lambda **k: recon(pattern_scan(tmp_path, 0.5, nd=160, nu=0.45), device, backprojector="fbp",
                            **k).reconstruct(7, 8, debug=True)["sino"]
    usual = run()
    np.testing.assert_array_equal(run(sharpness_weighting="0:0:0:0:0:0"), usual)
    blurred = run(sharpness_weighting="20:0:0:0:1:0")             # (3.2 px across this small detector)
    assert np.isfinite(blurred).all() and abs(float(blurred.mean() - usual.mean())) < 1e-3
    for bad in dict(sharpness_weighting="1:2:3"), dict(sharpness_weighting="0:0:0:0:0:0", sharp_band="0.3:0.2"), dict(sharpness_weighting="a:0:0:0:0:0"):
        with pytest.raises(Exception):
            run(**bad)


def test_frame_registration_lateral(tmp_path, device):
    """a scan whose frames are displaced along the columns by 0.3 px and by 0.02 px per row grids like the plain one
    when its lateral registration is given (ScanTrajectory::col_offset, col_slope; exact column shifts)"""
    nu, nr, nd, n, off, slope, v0 = 0.3, 40, 160, 129, 0.3, 0.02, 19.5
    r, c = np.mgrid[:nr, :nd].astype(np.float64)

    def scan(displaced, register):
        e = off + slope * (r - v0) if displaced else 0.0          # what belongs at column c is at column c + e
        frame = np.rint(40000 * (1 + .05 * np.cos(2 * np.pi * nu * (c - e)))).astype(np.uint16)
        path = tmp_path / f"lateral_{displaced}.h5"
        reg = dict(col_offset=[off] * n, col_slope=[slope] * n, slope_row=v0) if register else {}
        return raw_scan(path, None if path.exists() else np.broadcast_to(frame, (n, nr, nd)), np.arange(n) * (360 / 64), **reg)
    sino = lambda s, **k: recon(s, device, backprojector="fbp", rot_center=79.5, grid_size=33,
                                **k).reconstruct(8, 32, debug=True)["sino"][:, :, 40:120]
    plain = sino(scan(False, False))
    assert np.ptp(plain.mean((0, 1))) > 0.08                      # the column pattern is there
    assert np.abs(sino(scan(True, True)) - plain).max() < 3e-3
    assert np.abs(sino(scan(True, False)) - plain).max() > 0.03
    # only where the columns are shifted exactly
    np.testing.assert_array_equal(sino(scan(True, True), x_interp="lanczos3"), sino(scan(True, False), x_interp="lanczos3"))


def test_rolling_shutter_turns_the_slices_angles(tmp_path, device):
    """rolling_shutter = s: a slice read at row v of a projection lies s x (the angular step) x (v - middle row) /
    (rows - 1) from the projection's angle; a bin holding several projections takes their mean"""
    ngrid, rows, h = 64, 12, 7
    angles = lambda s, **kw: recon(pattern_scan(tmp_path, 0.0), device, backprojector="fbp", rolling_shutter=s, **kw).reconstruct(h, h + 1, debug=True)["angles"][0]
    r = recon(pattern_scan(tmp_path, 0.0), device, backprojector="fbp", rolling_shutter=.5)
    planned = r.nearest_view_angles(h, h + 2)
    np.testing.assert_array_equal(planned, -r.reconstruct(h, h + 2, debug=True)["angles"])
    base = angles(0.0)
    np.testing.assert_allclose(base, np.arange(ngrid) * (2 * np.pi / ngrid), atol=1e-6)
    # pattern_scan: projection p at angle p steps, 0.06 row further each: the slice is at row h - 0.06 p of it
    p = np.arange(193)
    row = h - 0.06 * p
    ok = (row >= 0) & (row <= rows - 2)
    mean_row = np.array([row[ok & (p % ngrid == b)].mean() for b in range(ngrid)])
    for s in (0.5, -1.0):
        expect = s * (2 * np.pi / ngrid) * (mean_row - 0.5 * (rows - 1)) / (rows - 1)
        np.testing.assert_allclose(angles(s) - base, expect, atol=2e-5)
    # the two halves of the detector read at once (rolling_shutter_from_middle): the row's distance from the middle row, to either side
    from_middle = np.array([np.abs(row[ok & (p % ngrid == b)] - 0.5 * (rows - 1)).mean() for b in range(ngrid)])
    assert np.abs(from_middle - np.abs(mean_row - 0.5 * (rows - 1))).max() > 0.5   # (some bins hold rows on both sides of the middle)
    for s in (0.5, -1.0):
        np.testing.assert_allclose(angles(s, rolling_shutter_from_middle=True) - base, s * (2 * np.pi / ngrid) * from_middle / (rows - 1), atol=2e-5)
    # gridding that takes one angle per bin: nothing is applied, and the reconstructor says so
    for kw in (dict(backprojector="ghbp", grid_size=0, rot_center=11.5), dict(backprojector="fbp", angle_interp="linear")):
        r = recon(pattern_scan(tmp_path, 0.0), device, **{"rolling_shutter": 0.5, **kw})
        assert r.info["rolling_shutter"] == 0.0
    assert recon(pattern_scan(tmp_path, 0.0), device, backprojector="fbp", rolling_shutter=0.5).info["rolling_shutter"] == 0.5


def test_noise_split_gives_pairs_with_independent_noise(tmp_path, device):
    """noise_split: every raw sample takes scale x sqrt(gain x (counts above the dark) + floor) x a standard normal
    number that the seed, the scan, the projection and the pixel fix. Runs with the scales a and -1 / a carry the same
    numbers, so that noise n of that variance in the frames would become n + a z and n - z / a, which do not correlate"""
    nr, nd, ngrid, level, flat, dark = 12, 24, 64, 30000, 50000, 100
    path = tmp_path / "level.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.full((2 * ngrid, nr, nd), level + dark, np.uint16), chunks=(1, nr, nd))

    def sino(**kw):
        p = np.arange(2 * ngrid)   # two turns at rest: two projections in every grid angle, whole rows
        scan = raw_scan(path, None, p * (360 / ngrid), dark=dark, flats=flat)
        dev = kw.pop("device", device)
        rows = kw.pop("rows", (4, 8))
        return np.asarray(recon(scan, dev, backprojector="fbp", tomo_params={}, z_interp="linear", **kw).reconstruct(*rows, debug=True)["sino"], np.float64)

    gain, floor, a = 1.8, 2000.0, 0.5
    split = lambda scale, seed=7, **kw: sino(noise_split_scale=scale, noise_split_seed=seed, noise_split_gain=gain, noise_split_floor=floor, **kw)
    base = sino()
    assert np.ptp(base) < 1e-6                                           # the frames hold one level: every difference below is the split's
    plus, minus = split(a), split(-1 / a)
    z1, z2 = (plus - base) / a, (minus - base) * -a                      # the numbers of each run, in units of the sinogram
    # the same numbers in both runs (-log is not linear: they differ by (a + 1 / a) / 2 of a number's square, 1 % rms)
    assert (z1 - z2).std() < 0.03 * z1.std()
    # their size: a sample of the sinogram is the mean of two projections' intensities, -log of it
    sigma = np.sqrt(gain * level + floor) / level / np.sqrt(2)
    assert abs(z1.std() / sigma - 1) < 0.02 and abs(z1.mean()) < 0.02 * sigma
    # normal, and independent from pixel to pixel, row to row and angle to angle
    u = z1 / z1.std()
    assert abs((u ** 4).mean() - 3) < 0.15
    for axis in range(3):
        assert abs((u * np.roll(u, 1, axis)).mean()) < 0.02
    # what a pair is for: frames' noise n of that variance would be left as n + a z and n - z / a, which do not correlate
    n = np.random.default_rng(3).normal(0, z1.std(), z1.shape)
    assert abs(np.corrcoef((n + a * z1).ravel(), (n - z2 / a).ravel())[0, 1]) < 0.02
    # one seed: the same numbers in every run, chunk and device; another seed: others
    np.testing.assert_array_equal(split(a), plus)
    np.testing.assert_allclose(np.concatenate([split(a, rows=(h, h + 1)) for h in range(4, 8)], 1), plus, atol=1e-7)
    other = (split(a, seed=8) - base) / a
    assert abs(np.corrcoef(other.ravel(), z1.ravel())[0, 1]) < 0.02 and abs(other.std() / z1.std() - 1) < 0.02
    if device == "cuda":
        assert np.abs(split(a, device="cpu") - plus).max() < 2e-6
    # refusals, and the text form of the reconstruction's parameter
    for bad in (dict(noise_split_gain=0.0, noise_split_floor=0.0), dict(noise_split_gain=-1.0), dict(legacy_reference=True)):
        with pytest.raises(Exception):
            sino(**dict(dict(noise_split_scale=a, noise_split_gain=gain, noise_split_floor=floor), **bad))
    # smooth fields: the share of the noise neighbouring pixels have in common, the variance kept
    smooth = (split(a, noise_split_smooth=[(1.0, 3.0)]) - base) / a
    assert abs(smooth.std() / z1.std() - 1) < 0.03
    us = smooth / smooth.std()
    lag = lambda axis: float((us * np.roll(us, 1, axis)).mean())
    assert 0.3 < lag(2) < 0.6 and 0.3 < lag(1) < 0.6 and abs(lag(0)) < 0.03       # columns and rows share it, projections do not
    np.testing.assert_allclose(np.concatenate([(split(a, noise_split_smooth=[(1.0, 3.0)], rows=(h, h + 1)) - base[:, i:i + 1]) / a
                                               for i, h in enumerate(range(4, 8))], 1), smooth, atol=1e-5)
    if device == "cuda":
        assert np.abs((split(a, noise_split_smooth=[(1.0, 3.0)], device="cpu") - base) / a - smooth).max() < 1e-3 * smooth.std()
    # the flats: a flat's noise is one pattern for every projection of the scan
    stripes = (split(a, noise_split_flat_frames=4.0) - plus) / a
    per_angle = stripes.std(0).mean() / stripes.std()                      # the same at every angle: no spread along the angles
    expect = np.sqrt(gain * flat + floor) / flat / np.sqrt(4.0)              # of the level: the flat's own noise, and -log's slope is 1
    assert per_angle < 0.02 and abs(stripes.std() / expect - 1) < 0.2      # (96 pixels of the flat: 7 % of scatter)
    assert _core.noise_split_config("") == (0.0, 0, 0.0, 0.0, [])
    assert _core.noise_split_config("scale=-2, seed=7, gain=1.8, floor=2000") == (-2.0, 7, 1.8, 2000.0, [])
    assert _core.noise_split_config("scale=0.5,gain=1.8") == (0.5, 0, 1.8, 0.0, [])
    assert _core.noise_split_config("scale=0.5,gain=1.8,smooth=0.0013:10+0.009:2.3") == (0.5, 0, 1.8, 0.0, [(0.0013, 10.0), (0.009, 2.3)])
    for bad in ("scale=0.5", "gain=1.8", "scale=0,gain=1.8", "scale=0.5,gain=1.8,seed=-1", "scale=0.5,gain=1.8,width=3", "scale=half,gain=1.8",
                "scale=0.5,gain=1.8,smooth=0.1", "scale=0.5,gain=1.8,smooth=0.1:0.5", "scale=0.5,gain=1.8,smooth=1:2+1:2+1:2"):
        with pytest.raises(Exception, match="noise_split"):
            _core.noise_split_config(bad)


def test_pixels_whose_flat_is_zero_do_not_spoil_the_sinogram(tmp_path, device):
    """A pixel whose flat equals its dark (a detector's time stamp, a dead pixel) has no finite value. In rows without
    weight, and in the rows that pad the detector's first row, it must add nothing: zero times infinity is not zero,
    and one such sample made every slice of a chunk NaN through the filters (PHerc. 172, view heights -35..36)."""
    nr, nd, ngrid, level, flat, dark = 12, 24, 64, 30000, 50000, 100
    path = tmp_path / "level.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.full((2 * ngrid, nr, nd), level + dark, np.uint16), chunks=(1, nr, nd))

    def run(stamp, **kw):
        flats = np.full((1, nr, nd), flat, np.float32)
        weight = np.ones((nr, nd), np.float32)
        weight[0] = 0                                  # the first row carries no weight (unlit), as a stamp's rows
        if stamp == "pixels":
            flats[0, 0, 3:9] = 0                       # and holds pixels whose flat is zero
        elif stamp == "row":
            flats[0, 0, :] = 0                         # or is blank altogether (the first row of PHerc. 172's camera)
            weight[0] = 1                              # (whatever the weight map says of it)
        p = np.arange(2 * ngrid)
        scan = raw_scan(path, None, p * (360 / ngrid), dark=dark, flats=flats, weight=weight)
        r = recon(scan, device, backprojector="fbp", tomo_params={}, **kw)
        lo, _ = r.info["doable"]
        return r.reconstruct(lo, lo + 4, debug=True)

    cases = [dict(z_interp="linear"), dict(), dict(filters=[{"type": "paganin", "delta_beta": 100.}], pixel_size_m=1e-5)]
    for kw, stamp in [(kw, stamp) for kw in cases for stamp in ("pixels", "row")]:
        clean, stamped = run("", **kw), run(stamp, **kw)
        for key in ("sino", "slices"):
            assert np.isfinite(np.asarray(stamped[key])).all(), (kw, stamp, key)
        # the rows that pad the detector's first row repeat it: with no flat signal there they add nothing, and no
        # huge value either (the slices stay within the clean ones' range)
        assert np.abs(np.asarray(stamped["slices"])).max() < 3 * np.abs(np.asarray(clean["slices"])).max() + 1e-6
        if stamp == "row":      # (nothing then pads the detector's first row: a filter over the rows sees that the slices end)
            continue
        # and nothing changes where the sinogram has weight (rows that only pad the detector's first row have 1e-14)
        held = np.asarray(clean["weights"]) > 1e-6
        assert held.any() and (np.asarray(stamped["weights"]) > 1e-6)[held].all()
        np.testing.assert_allclose(np.asarray(stamped["sino"])[held], np.asarray(clean["sino"])[held], atol=1e-6)


def test_angle_subsets_with_rolling_shutter(tmp_path, device):
    """rolling_shutter with angle_subsets > 1 applies the exact same physical angular shift per row as full rate
    (no 4x scaling bias)."""
    h = 7
    scan = pattern_scan(tmp_path, 0.0)
    for from_middle in (False, True):
        for s in (0.5, -1.0):
            full = recon(scan, device, backprojector="fbp", rolling_shutter=s, rolling_shutter_from_middle=from_middle)
            full_angles = full.reconstruct(h, h + 1, debug=True)["angles"][0]
            for subsets in (2, 4):
                sub = recon(scan, device, n_grid=0, backprojector="fbp", angle_subsets=subsets, angle_subset=0,
                            rolling_shutter=s, rolling_shutter_from_middle=from_middle)
                sub_angles = sub.reconstruct(h, h + 1, debug=True)["angles"][0]
                np.testing.assert_allclose(sub_angles, full_angles[::subsets], atol=2e-5)


def test_preview_margin_override_truncates_filters_cleanly(tmp_path, device):
    """Explicit margin >= 0 overrides the filter chain's default margin without clamping up or throwing,
    truncating Paganin / MtfPaganin / Wiener kernels cleanly for fast previews while keeping default margin exact."""
    scan, *_ = helical_scan(tmp_path)
    pag = [{"type": "paganin", "delta_beta": 1000.0}]
    full = recon(scan, device, backprojector="fbp", filters=pag, pixel_size_m=1e-5, distance_m=1.0, energy_kev=100.0)
    assert full.info["margin"] > 8
    preview = recon(scan, device, backprojector="fbp", filters=pag, margin=8, pixel_size_m=1e-5, distance_m=1.0, energy_kev=100.0)
    assert preview.info["margin"] == 8
    a = full.reconstruct(6, 9)
    b = preview.reconstruct(6, 9)
    assert np.isfinite(b).all()
    assert np.abs(b - a).max() < 0.05 * np.abs(a).max()
    # Multi-step chain (paganin@intensity + unsharp@log) with explicit smaller margin
    multi = [{"type": "paganin", "delta_beta": 1000.0, "stage": "intensity"}, {"type": "unsharp", "sigma": 1.2, "coeff": 0.5, "stage": "log"}]
    preview_multi = recon(scan, device, backprojector="fbp", filters=multi, margin=6, pixel_size_m=1e-5, distance_m=1.0, energy_kev=100.0)
    assert preview_multi.info["margin"] == 6
    assert np.isfinite(preview_multi.reconstruct(6, 9)).all()


def test_angle_bin_averages_adjacent_projections(tmp_path, device):
    """angle_bin=B pools groups of B temporally adjacent projections into one sinogram bin (keeping 100% of photons)
    with exact mean angles and no cross-turn drift even when frames_per_turn is odd."""
    scan, angles, z, raw = helical_scan(tmp_path)  # 64 angles/turn
    h = 7
    for interp in ("nearest", "views"):
        full = recon(scan, device, n_grid=0, backprojector="fbp", angle_interp=interp, angle_bin=1)
        binned = recon(scan, device, n_grid=0, backprojector="fbp", angle_interp=interp, angle_bin=2)
        assert binned.info["angle_bin"] == 2
        assert binned.info["n_grid"] == full.info["n_grid"] // 2
        assert binned.info["projections"] == full.info["projections"]
        out_full = full.reconstruct(h, h + 1)
        out_bin = binned.reconstruct(h, h + 1, debug=True)
        assert np.isfinite(out_bin["slices"]).all()
        # Reconstructed phantom matches full-rate reconstruction closely
        np.testing.assert_allclose(out_bin["slices"], out_full, atol=0.05 * np.abs(out_full).max())

    # Exact transmission mean-pooling & midpoint angle check on a flat-intensity ramp over an odd-turn scan (63/turn)
    ngrid_full = 63
    n_proj = 3 * ngrid_full
    nr = 24
    p = np.arange(n_proj)
    ang = (p * (360.0 / ngrid_full) + 1.3).astype(np.float64)
    vals = (25000 + 40 * (p % 17)).astype(np.uint16)
    raw_odd = np.broadcast_to(vals[:, None, None], (n_proj, nr, 32)).copy()
    z_odd = (p * 0.12).astype(np.float64)
    path = tmp_path / "odd_bin.h5"
    odd_scan = raw_scan(path, raw_odd, ang, z_m=z_odd * 0.01)
    r = recon(odd_scan, device, backprojector="fbp", angle_interp="nearest", angle_bin=2, n_grid=32)
    assert r.info["n_grid"] == 32
    lo, hi = r.info["doable"]
    mid = (lo + hi) // 2
    dbg = r.reconstruct(mid, mid + 1, debug=True)
    assert np.isfinite(dbg["slices"]).all()
    assert (np.asarray(dbg["weights"])[:, 0, 16] > 0).all()

    # Invalid combinations rejected
    with pytest.raises(Exception, match="angle_bin"):
        recon(scan, device, backprojector="fbp", angle_bin=0)
    with pytest.raises(Exception, match="angle_bin"):
        recon(scan, device, backprojector="fbp", angle_bin=2, angle_subsets=2, angle_subset=0)
    with pytest.raises(Exception, match="angular binning"):
        recon(scan, device, backprojector="ghbp", angle_bin=2, legacy_reference=True)


