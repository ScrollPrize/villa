"""Measured-frame projection, matched transpose and training-only calibration."""
import copy
import json

import numpy as np
import pytest

import vc_tomography as tomo
from vc_tomography import geometry as G, projector as P
from helpers import native_arrays


def acquisition(rows=16, cols=44, frames=64):
    course = dict(name="helix", helix=True, angle_deg=np.arange(frames) * (360 / frames), rows=np.zeros(frames))
    return dict(rows=rows, cols=cols, per_turn=frames, pixel_um=2.396, scans=[dict(stretches=[course])])


@pytest.mark.parametrize("device", tomo.devices())
def test_group_residuals_follow_helical_height_and_handle_partial_groups(device):
    ac = acquisition(48, 44, 8)
    course = ac["scans"][0]["stretches"][0]
    course.update(angle_deg=89.9 + .1 * np.arange(8), rows=-.2 * np.arange(8))
    g = dict(scans=[dict(axis=19.)], row_time=.002, divergence=0.)
    views = np.array([[0, 0, f, 18, 5] for f in [0, 1, 3, 4, 5, 6, 7]], dtype=float)
    detector = P.Detector(views, (3, 6), step=(2., 3.), samples=(2, 1, 3), exposure=[.5])
    residual = np.random.default_rng(148).normal(size=detector.shape).astype("f")
    cfg = dict(max_angle=np.deg2rad(.32), max_height=.8, device=device)
    result = P.group_residuals(ac, g, detector, residual, 3, **cfg)
    np.testing.assert_array_equal(result.detector.views[:, 2], [1, 5, 7])
    assert abs(result.detector.views[0, 3] - 18.) > .02
    expected = np.stack([r.mean(axis=0, dtype="d") for r in np.split(residual, [3, 6])])
    np.testing.assert_array_equal(result.values, expected.astype("f"))
    np.testing.assert_array_equal(result.weights, np.broadcast_to(
        np.array([3, 3, 1])[:, None, None], result.values.shape))

    def heights(windows):
        center = windows.views
        center[:, 3:] += [2., 7.5]
        p, d = P.rays(ac, g, center).transpose(1, 0, 2)
        return p[:, 2] - d[:, 2] * np.sum(p[:, :2] * d[:, :2], 1) / np.sum(d[:, :2] ** 2, 1)

    targets = [v.mean() for v in np.split(heights(detector), [3, 6])]
    np.testing.assert_allclose(heights(result.detector), targets, atol=1.e-6, rtol=0)
    np.testing.assert_array_equal(detector.views, views)
    one = P.group_residuals(ac, g, detector, residual, 1, **cfg)
    np.testing.assert_array_equal(one.detector.views, views)
    np.testing.assert_array_equal(one.values, residual)
    np.testing.assert_array_equal(one.weights, 1.)


def test_group_residuals_reject_unsafe_windows_and_data():
    ac = acquisition(frames=12)
    g = dict(scans=[dict(axis=22.)], row_time=0., divergence=0.)
    data = np.zeros((2, 3, 5), dtype="f")

    def attempt(frame=1, row=4, col=0, size=2, angle=1., height=.2, values=data):
        d = P.Detector([[0, 0, 0, 4, 0], [0, 0, frame, row, col]], (3, 5))
        return P.group_residuals(ac, g, d, values, size, max_angle=angle, max_height=height, device="cpu")

    with pytest.raises(ValueError, match="angle span"):
        attempt(frame=6)
    with pytest.raises(ValueError, match="height span"):
        attempt(row=7)
    for bad in [dict(frame=0), dict(col=1)]:
        with pytest.raises(ValueError, match="ordered frames"):
            attempt(**bad)
    for bad in [dict(size=0), dict(angle=np.nan), dict(height=-1), dict(angle=np.pi)]:
        with pytest.raises(ValueError, match="limits"):
            attempt(**bad)
    with pytest.raises(ValueError, match="shape"):
        attempt(values=data[:1])
    with pytest.raises(ValueError, match="finite"):
        attempt(values=np.full_like(data, np.nan))
    # Two equal headings a turn apart must not pass a small angular bound.
    ac["scans"][0]["stretches"][0]["angle_deg"] = np.arange(12) * 45.
    with pytest.raises(ValueError, match="angle span"):
        attempt(frame=8)


@pytest.mark.parametrize("device", tomo.devices())
def test_slice_rows_follow_helical_position_and_residual_motion(device):
    ac = acquisition(40, 29, 32)
    ac["scans"][0]["stretches"][0]["rows"] = -1.25 * np.arange(32)
    g = dict(scans=[dict(axis=14.)], row_time=0., divergence=0.,
             motion=[dict(scan=0, stretch=0, frame=0, column=.25)])
    views = [[0, 0, 0, 18, 0], [0, 0, 16, 0, 0]]
    d = P.Detector(views, (11, 29))
    y, x = np.indices((11, 29))
    obs = np.stack([2 * y + x + 36, 2 * y + x]).astype("f")
    result = P.slice_rows(ac, g, d, obs, [23.25, 24., 31.], device=device)
    np.testing.assert_allclose(np.cos(result.angles), [[1, -1]] * 3, atol=1.e-6)
    for i, z in enumerate([23.25, 24.]):
        for k, lift in enumerate([0, -20]):
            np.testing.assert_allclose(result.values[i, k, :-1], 2 * (z + lift) + np.arange(28) + .25)
    assert np.all(result.weights[:2, :, :-1] == 1)
    assert not result.weights[:, :, -1].any()
    assert not result.weights[2].any() and not result.values[2].any()


def test_slice_rows_into_uses_caller_storage(device):
    array, host = native_arrays(device)
    ac = acquisition()
    g = dict(scans=[dict(axis=22.)], row_time=.001, divergence=0.)
    det = P.Detector([[0, 0, i, 4, 1] for i in (0, 12, 25)], (6, 40))
    data = np.random.default_rng(1482).uniform(size=det.shape).astype("f")
    data[0, 1, 12] = np.nan
    heights, xy = [5.25, 6., 15.], (3., -1.)
    expected = P.slice_rows(ac, g, det, data, heights, reference_xy=xy, device=device)
    obs = array(data)
    buf = array(np.full((2, *expected.values.shape), np.nan, dtype="f"))
    def gather(v, w, x=obs):
        return P.slice_rows_into(ac, g, det, x, heights, v, w, reference_xy=xy)
    angles = gather(buf[0], buf[1])
    np.testing.assert_array_equal(angles, expected.angles)
    np.testing.assert_array_equal(host(buf[0]), expected.values)
    np.testing.assert_array_equal(host(buf[1]), expected.weights)
    with pytest.raises(ValueError, match="shape"):
        gather(buf[0, :-1], buf[1])
    with pytest.raises(ValueError, match="shape"):
        gather(buf[0], buf[1], obs[:2])
    with pytest.raises(ValueError, match="overlap"):
        gather(buf[0], buf[0])
    shifted = buf.reshape(-1)[1:1+expected.values.size].reshape(expected.values.shape)
    with pytest.raises(ValueError, match="overlap"):
        gather(buf[0], shifted)
    with pytest.raises(ValueError, match="overlap"):
        gather(buf[0], buf[1], buf.reshape(det.shape))
    with pytest.raises(TypeError):
        gather(array(expected.values.astype("d")), buf[1])
    with pytest.raises(TypeError):
        gather(buf[0], buf[1, :, :, ::2])
    if device == "cuda":
        with pytest.raises(ValueError, match="same device"):
            gather(buf[0], expected.weights)


@pytest.mark.parametrize("device", tomo.devices())
def test_slice_rows_use_measured_row_clock_and_mask_missing_pixels(device):
    ac = acquisition(40, 29, 32)
    ac["scans"][0]["stretches"][0]["rows"] = -1.25 * np.arange(32)
    g = dict(scans=[dict(axis=14.)], row_time=.02, divergence=0.)
    views = [[0, 0, 16, 0, 0]]
    d = P.Detector(views, (10, 29))
    y = np.indices((1, 10, 29), dtype="f")[1]
    y[:, :, 10] = np.nan
    result = P.slice_rows(ac, g, d, y, [23.25], device=device)
    row = (23.25 - 1.25 * (16 - .02 * 19.5)) / (1 + 1.25 * .02)
    assert result.weights[0, 0, 14] == 1
    assert result.values[0, 0, 14] == pytest.approx(row, abs=2.e-5)
    assert result.weights[0, 0, 10] == 0 and np.isfinite(result.values).all()
    with pytest.raises(ValueError, match="midpoint"):
        P.slice_rows(ac, g, P.Detector(views, (10, 29), samples=(1, 2, 1)), y, [23.], device=device)


@pytest.mark.parametrize("device", tomo.devices())
def test_helical_fbp_roi_reprojects_to_analytic_gaussian_centres(device):
    # Independent detector data, fractional axis and centre, a 25-row rise
    # per half-turn. The canvas row and sample Y increase in opposite directions.
    n, axis, z = 192, 62.24, 61.4
    ac = acquisition(80, 128, n)
    drift = -50. * np.arange(n) / n
    ac["scans"][0]["stretches"][0]["rows"] = drift
    g = dict(scans=[dict(axis=axis)], row_time=0., divergence=0.)
    a = 2 * np.pi * np.arange(n) / n
    centre = axis + 12.23 * np.cos(a) - 7.61 * np.sin(a)
    profiles = np.exp(-.5 * ((np.arange(128) - centre[:, None]) / 5.)**2)
    axial = 1 + .01 * (np.arange(80) - drift[:, None] - z)
    obs = (profiles[:, None, :] * axial[:, :, None]).astype('f')
    d = P.Detector([[0, 0, i, 0, 0] for i in range(n)], (80, 128))
    rows = P.slice_rows(ac, g, d, obs, [z], device=device)
    canvas = tomo.MosaicCanvas(n, [(axis, 0, 0, 128)], .01, device=device, levels=False, taper=4,
                               rebin_angles=True, rebin_kernel="measured", clip_to_tiles=False,
                               bp_interp="bspline3", bp_oversample=2)
    canvas.begin(1)
    canvas.add_view_angles(0, rows.angles[0])
    canvas.add(0, 0, rows.values[0], rows.weights[0], rows.angles[0])
    h = canvas.half
    image = canvas.slice(0, roi=(h-26, h+51, h-30, h+46))
    grid = P.Grid((1, *image.shape), (-26., 30., z), spacing=(1., -1., 1.))
    frames = np.arange(n)[::11]
    test = P.Detector([[0, 0, i, z+drift[i], 0] for i in frames], (1, 128))
    forecast = P.Projector(ac, g, grid, test, device=device).forward(image[None])[:, 0]
    weights = np.maximum(forecast - .02 * forecast.max(axis=1, keepdims=True), 0.)
    positions = (weights @ np.arange(128)) / weights.sum(axis=1)
    np.testing.assert_allclose(positions, centre[frames], atol=.005, rtol=0)


def calibrated_stretch(tmp_path):
    import test_calibration as fixture
    from helpers import joint_calibration

    master = fixture._write_record(tmp_path, np.random.default_rng(4))
    n = fixture.PER_TURN
    cal = joint_calibration([master], [18.7], np.zeros(2*n), rows=fixture.ROWS, cols=fixture.COLS,
                            pixel_um=8, frames_per_turn=n, frame_period_s=.033)
    cal["layout"]["scans"][0]["stretches"][0].update(index=3, offset=n)
    cal["row_time"].update(seconds_per_row=-1.e-5, from_middle=True)
    cal["layout"].update(fan=.0001)
    return cal


def test_restore_calibrated_stretch(tmp_path):
    cal = calibrated_stretch(tmp_path)
    n = cal["layout"]["frames_per_turn"]
    a, p, exposure = P.from_calibration(cal)
    assert exposure == pytest.approx([30/33])
    assert p["row_time"] == pytest.approx(-1.e-5 / .033)
    assert a.rows_from_middle
    assert p["divergence"] == pytest.approx(.0001 * 2 * np.pi / n)
    assert p["scans"][0]["axis"] == 18.7
    for field, wrong in (("name", "wrong tile"), ("stretch_height", {"wrong stretch": 0.5})):
        bad = copy.deepcopy(p)
        bad["scans"][0][field] = wrong
        with pytest.raises(ValueError, match="scan name|unknown stretch"):
            P.rays(a, bad, [[0, 0, 0, 1, 1]])
    bad = copy.deepcopy(cal)
    stretches = bad["layout"]["scans"][0]["stretches"]
    stretches.append(dict(stretches[0], name="duplicate"))
    with pytest.raises(ValueError, match="repeats a recorded exposure"):
        P.from_calibration(bad)
    bad = copy.deepcopy(cal)
    bad["scans"] *= 2
    for key in ("layout", "parameters"):
        bad[key]["scans"].append(dict(bad[key]["scans"][0], name="other"))
    with pytest.raises(ValueError, match="repeats a recorded exposure"):
        P.from_calibration(bad)
    angle, height = a.course(0, 0)
    assert len(angle) == 2*n and angle[0] > 360 and angle[-1] > 1000
    assert height[-1] > height[0]
    for key, value in [("frames", -1), ("offset", n+.1), ("first", 1.5), ("end", 2*n+1)]:
        bad = copy.deepcopy(cal)
        bad["layout"]["scans"][0]["stretches"][0][key] = value
        with pytest.raises(ValueError, match="stretch"):
            P.from_calibration(bad)
    cal["scan_identities"] = [dict(start_time="mismatch", sample_name="mismatch")]
    with pytest.raises(ValueError, match="does not match"):
        P.from_calibration(cal)


def test_helical_calibration_cannot_use_a_turn_at_rest(tmp_path):
    cal = calibrated_stretch(tmp_path)
    n = cal["layout"]["frames_per_turn"]
    # Index 2 in the master is the stationary turn before the helix.
    stretch = cal["layout"]["scans"][0]["stretches"][0]
    stretch.update(index=2, offset=0, frames=n, first=0, end=n)
    with pytest.raises(ValueError, match="helical stretch requires per-frame"):
        P.from_calibration(cal)
    stretch["helix"] = False
    a, _, _ = P.from_calibration(cal)
    _, heights = a.course(0, 0)
    assert np.ptp(heights) == 0.


@pytest.mark.parametrize("transmission", [False, True])
def test_holdout_evaluator_writes_predictions_before_opening_test(tmp_path, monkeypatch, transmission):
    from evaluation import projector_holdout

    cal = calibrated_stretch(tmp_path)
    (tmp_path / "joint.json").write_text(json.dumps(cal))
    acquisition, geometry, _ = P.from_calibration(cal)
    _, heights = acquisition.course(0, 0)
    spec = dict(calibration="joint.json",
                grid=dict(shape=[24, 40, 40], origin=[-19.5, -19.5, -heights[5]]),
                fit=dict(bounds={"scan0.axis": .3}, cycles=1, iterations=3), score=dict(margin=3, pooled=True))
    grid = P.Grid(**spec["grid"])
    x = np.random.default_rng(43).uniform(0, .01, grid.shape).astype('f')
    for key, frames in (("train", range(0, 12, 2)), ("held_out", (3, 7))):
        views = np.array([[0, 0, i, 0, 0] for i in frames])
        d = P.Detector(views, (24, 40))
        data = P.Projector(acquisition, geometry, grid, d, device="cpu").forward(x)
        spec[key] = dict(views=f"{key}_views.npy", shape=[24, 40], data=f"{key}.npy")
        np.save(tmp_path / spec[key]["views"], views)
        np.save(tmp_path / spec[key]["data"], data)
    if transmission:
        spec["train"]["initial_volume"] = "estimate.npy"
        np.save(tmp_path / "estimate.npy", np.full(grid.shape, .003, dtype="f"))
        spec["held_out"]["transmission"] = "intensity.npy"
        spec["held_out"]["response"] = dict(energy_kev=76., distance_m=.25, pixel_size_m=2.396e-6,
                                             delta_beta=1000., sigma=1.5)
        np.save(tmp_path / "intensity.npy", np.exp(-data))
        spec["pairs"] = dict(a="train_views.npy", b="train_views.npy", xy=[0., 0.])
        spec["fit"]["pair_scale"] = .005
    config, output = tmp_path / "run.json", tmp_path / "result"
    config.write_text(json.dumps(spec))
    load = np.load

    def check(path, *args, **kwargs):
        if path in (tmp_path / "held_out.npy", tmp_path / "intensity.npy"):
            for filename in ("before.npy", "after.npy", "projector_geometry.json", "forecasts.sha256.json"):
                assert (output / filename).is_file()
            if transmission:
                assert (output / "before_transmission.npy").is_file()
                assert (output / "after_transmission.npy").is_file()
                assert (output / "before_propagated.npy").is_file()
                assert (output / "after_propagated.npy").is_file()
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", check)
    result = projector_holdout.run(config, output, device="cpu", save_volume=True)
    assert result == json.loads((output / "score.json").read_text())
    assert result["after"]["scans"]["0"]["windows"] == 2
    for groups in result["after"]["scans"]["0"]["quarters"].values():
        assert len(groups) == 4 and sum(g["windows"] for g in groups) == 2
        assert all("pooled_shift" in g for g in groups)
    turns = result["after"]["scans"]["0"]["turns"]
    assert sum(q["windows"] for turn in turns for q in turn["quarters"]) == 2
    assert all("pooled_shift" in q for turn in turns for q in turn["quarters"])
    with np.load(output / "held_out_coordinates.npz") as coords:
        angle, height = acquisition.course(0, 0)
        np.testing.assert_array_equal(coords["angle_deg"], angle[[3, 7]])
        np.testing.assert_array_equal(coords["height_rows"], height[[3, 7]])
    assert load(output / "volume.npy").shape == tuple(grid.shape)
    predicted = load(output / "after.npy")
    assert result["after"]["overall"]["rms"] == pytest.approx(np.mean((predicted-data)**2)**.5)
    if transmission:
        assert json.loads((output / "fit.json").read_text())["steps"][0]["pair_after"] == 0
        intensity_turns = result["after"]["transmission"]["scans"]["0"]["turns"]
        assert all("pooled_shift" in q for t in intensity_turns for q in t["quarters"])
        assert "pooled_shift" in result["after"]["propagated"]["overall"]
        assert sum(q["windows"] for t in intensity_turns for q in t["quarters"] if "rms" in q) == 2
        intensity = load(output / "after_transmission.npy")
        np.testing.assert_allclose(intensity, np.exp(-predicted), atol=1e-7)
        assert result["after"]["transmission"]["overall"]["rms"] == pytest.approx(np.mean((intensity - np.exp(-data))**2)**.5)
        propagated = load(output / "after_propagated.npy")
        np.testing.assert_allclose(propagated, P.detector_response((24, 40), device="cpu", **spec["held_out"]["response"]).apply(intensity))
        assert result["after"]["propagated"]["overall"]["rms"] == pytest.approx(np.mean((propagated - np.exp(-data))**2)**.5)
    with np.load(output / "after_windows.npz") as metrics:
        np.testing.assert_array_equal(metrics["views"], views)
        assert metrics["correlation_terms"].shape == (2, 5)
    # Scoring can run later on a separate host with no training measurements.
    (tmp_path / "train.npy").rename(tmp_path / "hidden_train.npy")
    assert projector_holdout.evaluate(config, output) == result
    # Changing even the last file to be scored must fail before the first observation is read.
    (tmp_path / "held_out.npy").rename(tmp_path / "unavailable.npy")
    last = output / ("after_propagated.npy" if transmission else "after.npy")
    original = last.read_bytes()
    last.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="forecast files changed"):
        projector_holdout.evaluate(config, output)
    last.write_bytes(original)
    np.save(tmp_path / "held_out_views.npy", views[::-1])
    with pytest.raises(ValueError, match="views changed"):
        projector_holdout.evaluate(config, output)
    spec["score"]["margin"] = 2
    config.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="experiment changed"):
        projector_holdout.evaluate(config, output)


def test_systematic_position_error_weights_whole_exposures():
    from evaluation.projector_holdout import systematic

    views = np.array([[0, 0, 1, 0, 0], [0, 0, 1, 0, 12], [0, 0, 2, 0, 0], [0, 0, 3, 0, 0]])
    score = dict(shifts=np.array([[.2, .1], [.4, .1], [-.3, .1], [3., 3.]]))
    group = systematic(views, score, np.array([True, True, True, False]), np.zeros(4))[0]
    assert (group["windows"], group["paired"], group["paired_exposures"]) == (4, 3, 2)
    np.testing.assert_allclose(group["mean_shift"], [0., .1], atol=1e-12)
    assert group["bias_distance"] == pytest.approx(.1)


def test_helical_holdout_preserves_repeated_angles_in_different_turns():
    from evaluation.projector_holdout import turn_summary

    # Reverse rotation, interleaved tiles, and a separate stretch with its own encoder origin.
    views = np.array([[0, 0, 20, 15, 0], [1, 0, 20, 15, 0], [0, 1, 1, 18, 0],
                      [0, 0, 2, 29, 0], [0, 0, 20, 15, 8]])
    angle = np.array([-315., -315., 45., 45., -315.])
    height = np.array([-14., -100., 5., 0., -14.])
    score = dict(shifts=np.array([[.3, 0.], [9., 0.], [.1, 0.], [-.4, 0.], [.5, 0.]]),
                 view_rms=np.array([3., 9., 1., 2., 4.]))
    turns = turn_summary(views, score, np.ones(5, bool), np.flatnonzero(views[:, 0] == 0), angle, height)
    assert [(t["stretch"], t["turn"]) for t in turns] == [(0, -1), (0, 0), (1, 0)]
    assert turns[0]["frames"] == [20, 20] and turns[0]["height_rows"] == [-14., -14.]
    groups = [t["quarters"][0] for t in turns]
    assert all(g["paired_exposures"] == 1 for g in groups)
    np.testing.assert_allclose([g["mean_shift"][0] for g in groups], [.4, -.4, .1])
    np.testing.assert_allclose([g["rms"] for g in groups], [np.sqrt(12.5), 2., 1.])


@pytest.mark.parametrize("device", tomo.devices())
def test_propagation_on_native_detector_windows(device):
    kw = dict(pixel_size_m=2.396e-6, distance_m=.25, energy_kev=76., delta_beta=1000., device=device)
    rng = np.random.default_rng(232)
    x = rng.uniform(.45, .55, (2, 31, 46)).astype("f")
    # Compare with the five-point Laplacian in real space, including window edges.
    factor = 1.239842e-9 / 76 * .25 * 1000 / (4 * np.pi * kw["pixel_size_m"]**2)
    u = np.pad(x.astype("d"), ((0, 0), (1, 1), (1, 1)), mode="symmetric")
    lap = u[:, 2:, 1:-1] + u[:, :-2, 1:-1] + u[:, 1:-1, 2:] + u[:, 1:-1, :-2] - 4*x
    f = P.detector_response(x.shape[-2:], **kw)
    np.testing.assert_allclose(f.apply(x), x - factor * lap, atol=1.e-4, rtol=2.e-6)
    # A cosine at a known radial frequency is an eigenmode of the
    # symmetric extension when the padding repeats an entire half period.
    w = 48
    v = np.cos(np.pi * (np.arange(w) + .5) / 4)
    wave = np.tile(.8 + .1 * v, (1, 16, 1)).astype("f")
    for sigma, table, gain in [(1.5, None, np.exp(-2*np.pi**2*1.5**2/64)),
                               (0., "0:1/0.25:0.5/0.5:0.2", .75)]:
        g = P.detector_response(wave.shape[-2:], padding=8, sigma=sigma, mtf=table, **kw)
        expected = .8 + .1 * gain * (1 + factor * (2 - 2*np.cos(np.pi/4))) * v
        np.testing.assert_allclose(g.apply(wave), np.broadcast_to(expected, wave.shape), atol=6.e-5)


def test_fit_opposed_column_phase():
    u, v = np.meshgrid(np.arange(1, 31)/128., np.arange(-9, 10)/64.)
    u, v = u.ravel(), v.ravel()
    params = [-.35, .65, .77, 1.4, 1., .88, 2.23, 3.2, 4.3]
    # Synthesise opposed intensities with the same real-space structure.
    # Unknown object power and a common even blur cancel from the phase.
    h = np.exp(-2j*np.pi*u*params[0])
    for w, dx, sx, sy in np.reshape(params[1:], (-1, 4)):
        h += w*np.exp(-2j*np.pi*u*dx - 2*np.pi**2*((u*sx)**2 + (v*sy)**2))
    obj = np.exp(1j*np.arange(len(u)) - 9*(u*u + v*v))
    a, b = h*obj, h.conj()*obj
    c = a*b.conj()
    bins = np.c_[u, v, c.real, c.imag, abs(a)**2, abs(b)**2]
    kw = dict(start=[-.5, .8, .6, 1.5, .8, .9, 2.4, 3., 4.],
              lower=[-1.] + [.01, -1., .03, .03]*2, upper=[1.] + [4., 5., 6., 6.]*2)
    fit = P.fit_column_phase(bins, **kw)
    assert fit['usable'] and fit['rms'] < 1.e-8
    np.testing.assert_allclose(fit['x'], params, atol=1.e-6)
    P.detector_response((32, 64), energy_kev=76., distance_m=.25, pixel_size_m=2.4e-6,
                        delta_beta=1000., column_phase=fit['column_phase'], device="cpu")
    with pytest.raises(ValueError, match="rank deficient"):
        P.fit_column_phase(bins[v == 0], **kw)
    with pytest.raises(ValueError, match="bounds"):
        P.fit_column_phase(bins, **(kw | dict(lower=[-1.]*9)))
    bins[:, 2] *= 10
    with pytest.raises(ValueError, match="cross spectrum"):
        P.fit_column_phase(bins, **kw)


@pytest.mark.parametrize("device", tomo.devices())
def test_detector_column_phase(device):
    kw = dict(pixel_size_m=2.4e-6, distance_m=0., energy_kev=76., delta_beta=0., device=device)
    # Periods divide both the detector and its symmetric extension. The two lobes
    # have different offsets and vertical spreads, so both frequencies matter.
    h, w = 32, 48
    phase = "2:-0.25:0:0/1:1.5:1.2:0.6"
    f = P.detector_response((h, w), padding=8, column_phase=phase, phase_cutoff=.25, **kw)
    assert f.info["complex"]
    # A shared even Gaussian factor cancels analytically, even if it
    # underflows at high spatial frequencies.
    common = f"2:-0.25:12:20/1:1.5:{np.hypot(12,1.2)}:{np.hypot(20,.6)}"
    g = P.detector_response((h, w), padding=8, column_phase=common, phase_cutoff=.25, **kw)
    for fx in (1/8, 3/8):
        fy = 1/8
        theta = 2*np.pi*fx*(np.arange(w) + .5)
        v = .1*np.cos(2*np.pi*fy*(np.arange(h)[:, None] + .5))
        z = 2*np.exp(2j*np.pi*fx*.25) + np.exp(-2j*np.pi*fx*1.5 - 2*np.pi**2*((fx*1.2)**2+(fy*.6)**2))
        expected = .8 + v*np.cos(theta + np.angle(z)*(1. if fx < .25 else .5))
        wave = (.8 + v*np.cos(theta)).astype('f')
        for response in (f, g):
            np.testing.assert_allclose(response.apply(wave), expected, atol=2.e-6)
    # The reconstruction chain removes phase. Validate its sign, Nyquist bin and
    # taper against an independent 1D DFT across a symmetrically padded impulse.
    chain = [dict(type="correct_column_phase", column_phase="1:0.4:0:0")]
    inverse = tomo.FourierFilter.from_chain(chain, h, w, 8, device=device)
    impulse = np.zeros((h, w), 'f')
    impulse[:, w//2] = 1
    n = inverse.info["pw"]
    start = inverse.info["pad_left"]
    x = np.pad(impulse[0], (start, n-w-start), mode="symmetric")
    nu = np.fft.rfftfreq(n)
    taper = .5 + .5*np.cos(np.pi*np.maximum(0., (nu-.3)/.2))
    ref = np.fft.irfft(np.fft.rfft(x) * np.exp(2j*np.pi*nu*.4*taper), n=n)[start:start+w]
    np.testing.assert_allclose(inverse.apply(impulse), np.broadcast_to(ref, impulse.shape), atol=1.e-6)


@pytest.mark.parametrize("device", tomo.devices())
def test_opposed_texture_round_trip(device):
    # For coincident rays, applying the same asymmetric detector response
    # to both views shifts their features oppositely in object space.
    h, w = 96, 288
    phase = "1:-0.35:0:0/0.65:0.77:1.4:1/0.88:2.23:3.2:4.3"
    forward = P.detector_response((h, w), energy_kev=76., pixel_size_m=2.4e-6, distance_m=0.,
                                  delta_beta=0., column_phase=phase, device=device)
    correction = tomo.FourierFilter.from_chain(
        [dict(type="correct_column_phase", column_phase=phase)], h, w, 32, device=device)
    texture = np.random.default_rng(173).uniform(.5, .9, (4, h, w)).astype('f')
    left = forward.apply(texture)
    right = forward.apply(np.ascontiguousarray(texture[:, :, ::-1]))
    detector = P.Detector(np.zeros((len(texture), 5)), (64, 224))

    def shifts(a, b):
        # Exclude the edges affected by extending the finite detector twice.
        x = np.ascontiguousarray(a[:, 16:-16, 32:-32])
        y = np.ascontiguousarray(b[:, 16:-16, 32:-32][:, :, ::-1])
        s = P.score(detector, x, y, margin=8, device=device)
        assert s['accepted'].all()
        return np.linalg.norm(s['shifts'], axis=1)

    assert np.mean(shifts(left, right)) > .1
    assert np.max(shifts(correction.apply(left), correction.apply(right))) < .001


@pytest.mark.parametrize("params", [
    dict(column_phase=""), dict(column_phase="1:2:3"), dict(column_phase="1:0:0:0/"),
    dict(column_phase="1:0:0:0tail"), dict(column_phase="1:0:-1:2"), dict(column_phase="0:0:0:0"),
    dict(column_phase="1:0:0:0/1:2:0:0"),  # zero at 1/4 cycles/pixel
    dict(column_phase="1:0:0:0", phase_cutoff=.5), dict(phase_cutoff=.25),
])
def test_invalid_detector_phase(params):
    with pytest.raises(ValueError, match="column_phase"):
        P.detector_response((16, 32), energy_kev=76., distance_m=0., pixel_size_m=2.4e-6, delta_beta=0., **params)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("halo", [9, 200])
def test_detector_phase_profile(device, reverse, halo):
    h, w = 15, 103
    rng = np.random.default_rng(273)
    x = rng.uniform(.4, 1.1, (2, 3, h, w)).astype("f")
    settings = dict(energy_kev=76., distance_m=.2, pixel_size_m=8e-6, delta_beta=600.,
                    sigma=.8, padding=7, phase_cutoff=.26)
    offsets = [-.22, .42, -.36]
    columns = [101.5, 143., 193.125]

    def phase(dx):
        return f"1:{dx}:0:0/.33:{dx*.5}:1.4:.7"

    profile = list(zip(columns, map(phase, offsets)))
    op = P.detector_response((h, w), **settings, phase_profile=profile, first_column=100,
                             reverse_phase=reverse, phase_halo=halo, device=device)
    # Evaluate each constant response independently on its real support.
    expected = np.zeros_like(x, dtype="d")
    for i, dx in enumerate(offsets):
        weight = np.interp(np.arange(w) + 100., columns, np.eye(3)[i])
        support = np.flatnonzero(weight)
        lo, hi = max(0, support[0] - halo), min(w, support[-1] + 1 + halo)
        local = P.detector_response((h, hi-lo), **settings, column_phase=phase(-dx if reverse else dx),
                                    device="cpu")
        y = local.apply(np.ascontiguousarray(x[..., lo:hi]))
        expected[..., lo:hi] += y * weight[lo:hi]
    np.testing.assert_allclose(op.apply(x), expected, atol=4.e-6, rtol=2.e-6)
    np.testing.assert_allclose(op.apply(x[0, 0]), expected[0, 0], atol=4.e-6, rtol=2.e-6)
    with pytest.raises(ValueError, match="configured"):
        op.apply(x.reshape(6, w, h))


@pytest.mark.parametrize("device", tomo.devices())
def test_phase_profile_endpoints_and_constant_response(device):
    a, b = "1:0.4:0:0", "1:-0.2:0:0"
    x = np.random.default_rng(8).normal(size=(4, 14, 74)).astype("f")
    kw = dict(energy_kev=76., distance_m=0., pixel_size_m=2.4e-6, delta_beta=0., device=device)
    ref = P.detector_response(x.shape[1:], **kw, column_phase=a).apply(x)
    for knots in [[(12, a)], [(8, a), (30, a), (60, a)], [(-50, b), (-22, a)], [(75, a), (110, b)]]:
        op = P.detector_response(x.shape[1:], **kw, phase_profile=knots, phase_halo=0)
        np.testing.assert_array_equal(op.apply(x), ref)
        assert op.apply(x[:0]).shape == x[:0].shape


def test_phase_profile_rejects_invalid_configuration():
    a = "1:0.4:0:0"
    kw = dict(energy_kev=76., distance_m=0., pixel_size_m=2.4e-6, delta_beta=0., device="cpu")
    for cfg in [dict(phase_profile=[]), dict(phase_profile=[(0, a), (0, a)]),
                dict(phase_profile=[(1, a), (0, a)]), dict(phase_profile=[(np.nan, a)]),
                dict(phase_profile=[(1, a)], first_column=np.inf), dict(phase_profile=[(2, a)], phase_halo=-1),
                dict(column_phase=a, phase_profile=[(1, a)]), dict(phase_profile=[(-8, "bad"), (-3, a)]),
                dict(reverse_phase=True), dict(first_column=1), dict(phase_halo=6)]:
        with pytest.raises(ValueError):
            P.detector_response((10, 40), **kw, **cfg)


def test_detector_response_rejects_invalid_physics():
    kw = dict(pixel_size_m=2.396e-6, distance_m=.25, energy_kev=76., delta_beta=1000.)
    for change in (dict(energy_kev=0.), dict(distance_m=-1.), dict(padding=0), dict(delta_beta=np.nan),
                   dict(pixel_size_m=0.), dict(sigma=-.2), dict(sigma=1., mtf="0:1/0.5:0.1")):
        with pytest.raises(ValueError):
            P.detector_response((8, 16), **(kw | change))
    x = np.random.default_rng(12).uniform(0, 1, (2, 6, 8)).astype('f')
    np.testing.assert_allclose(P.detector_response((6, 8), **(kw | dict(distance_m=0))).apply(x), x, atol=1.e-6)


@pytest.mark.parametrize("middle", [False, True])
def test_dropped_exposure_shutter_and_stage(middle):
    ac = acquisition(9, 11, 6)
    ac.update(rows_from_middle=middle, per_turn=360)
    ac["scans"][0]["stretches"][0].update(angle_deg=[0, 1, 2, 5, 6, 7], rows=[0, 2, 4, 10, 12, 14])
    g = dict(scans=[dict(axis=5)], row_time=.25, roll=0., pitch=.002,
             motion=[dict(scan=0, stretch=0, frame=2, column=.3, row=-.4, angle=.003),
                     dict(scan=0, stretch=0, frame=3, column=.9, row=.2, angle=.009)])
    views = [[0, 0, 2, 8, 7], [0, 0, 3, 0, 8]]
    (point, direction), (p2, _) = P.rays(ac, g, views)
    # The lower row is one period into a three-period gap, one third
    # of the way to the next recorded frame and its motion knot.
    theta = np.deg2rad(3.) + .005
    np.testing.assert_allclose(point, [1.5*np.cos(theta), 1.5*np.sin(theta), 8-6+.2], atol=1e-12)
    np.testing.assert_allclose(direction, [-np.sin(theta), np.cos(theta), -.002], atol=1e-12)
    assert p2[2] == pytest.approx(-12.2 if middle else -8.)
    # With no extra motion the existing pairwise model and the full model
    # agree in the zero-depth plane.
    g.pop("motion")
    p = P.rays(ac, g, views)[:, 0]
    angle, distance, z = G.rays(ac, g, views).T
    np.testing.assert_allclose(p, np.c_[distance*np.cos(np.deg2rad(angle)), distance*np.sin(np.deg2rad(angle)), z])


@pytest.mark.parametrize("magnification", [1., 1.025])
def test_tile_rotation_cone_and_magnification(magnification):
    from test_geometry_solve import _turned

    ac = acquisition()
    ac["scans"] *= 2
    rotation = [.018, -.012, .007]
    g = dict(scans=[dict(axis=21.5), dict(axis=21.5, column_scale=.02, rotation=rotation, d=[4, -3], height=.7)],
             divergence=.001, pitch=.004, about_height=8.)
    g["scans"][1]["magnification"] = magnification
    # Transform three rays back to the detector-side frame by an independent
    # rotation matrix. At zero stage depth their spacing reflects magnification.
    points, directions = P.rays(ac, g, [[1, 0, 0, r, c] for r, c in [(7.5, 21.5), (7.5, 26.5), (10.5, 21.5)]]).transpose(1, 0, 2)
    centre = [0, 0, 8]
    stage = (points - centre) @ _turned(rotation).T + centre + [4, -3, .7]
    np.testing.assert_allclose(stage, [[0, 0, 7.5], [5.1/magnification, 0, 7.5],
                                       [0, 0, 7.5+3/magnification]], atol=1e-12)
    source = stage + directions @ _turned(rotation).T / g["divergence"]
    np.testing.assert_allclose(source, np.tile([0, 1000, 3.5], (3, 1)), atol=1e-12)


@pytest.mark.parametrize("device", tomo.devices())
def test_time_varying_detector_roll_and_magnification(device):
    ac = acquisition()
    ac["scans"] *= 2
    pose = [dict(scan=1, stretch=0, frame=f) for f in [0, 40]]
    start = dict(scans=[dict(axis=21.5), dict(axis=21.5, magnification=1.01)], motion=pose)
    # Generate the registration analytically, including frames beyond
    # the final knot. Rotate a detector offset about the principal ray.
    t = np.arange(0, 64, 4)
    frac = np.minimum(1., t / 40.)
    angle, scale = .014 * frac, 1.01 * np.exp(-.025 * frac)
    x = np.where(t % 8 == 0, -16., 12.)
    y = np.linspace(5., -4., len(t))
    a = np.c_[np.zeros((len(t), 2)), t, 7.5 + y, 21.5 + x]
    b = a.copy()
    b[:, 0] = 1
    b[:, 3] = 7.5 + (y*np.cos(angle) - x*np.sin(angle))*scale
    b[:, 4] = 21.5 + (x*np.cos(angle) + y*np.sin(angle))*scale
    pairs = P.RayPairs(a, b, (0., 0.))
    truth = copy.deepcopy(start)
    truth["motion"][1].update(roll=.014, log_magnification=-.025)
    np.testing.assert_allclose(P.pair_offsets(ac, truth, pairs), 0., atol=1e-12)
    grid = P.Grid((16, 44, 44), (-21.5, -21.5, 0.))
    d = P.Detector(a, (1, 1))
    r = P.refine(ac, start, grid, d, np.zeros(d.shape, dtype="f"),
                 bounds={"motion.1.roll": .02, "motion.1.log_magnification": .03},
                 pairs=pairs, pair_scale=.005, cycles=1, iterations=1, matching_steps=5, prior=0., device=device)
    assert r["steps"][0]["rank"] == 2
    np.testing.assert_allclose(P.pair_offsets(ac, r["geometry"], pairs), 0., atol=1.e-7)
    for bad in [-800., 800.]:
        truth["motion"][1]["log_magnification"] = bad
        with pytest.raises(ValueError, match="magnification"):
            P.rays(ac, truth, a)


@pytest.mark.parametrize("device", tomo.devices())
def test_radial_and_decentering_drift(device):
    ac = acquisition()
    ac["scans"] *= 2
    start = dict(scans=[dict(axis=21.5)] * 2,
                 motion=[dict(scan=1, stretch=0, frame=f) for f in [0, 48]])
    # The physical formula uses one common scale for the two coordinates,
    # even when the rectangular detector has very different side lengths.
    t, r, c = [x.ravel() for x in np.meshgrid([8, 19, 42, 50], [1., 6., 13.], [2., 20., 30., 41.])]
    b = np.c_[np.ones(len(t)), np.zeros(len(t)), t, r, c]
    x, y = (c - 21.5) / 22, (r - 7.5) / 22
    radius2 = x*x + y*y
    k, px, py = .21, -.05, .08
    scale = np.minimum(1., t/48)
    a = b.copy()
    a[:, 0] = 0
    a[:, 4] += scale * (k*x*radius2 + px*(radius2 + 2*x*x) + 2*py*x*y)
    a[:, 3] += scale * (k*y*radius2 + py*(radius2 + 2*y*y) + 2*px*x*y)
    pairs = P.RayPairs(a, b, (0., 0.))
    true = copy.deepcopy(start)
    true["motion"][1].update(radial=k, decenter_x=px, decenter_y=py)
    np.testing.assert_allclose(P.pair_offsets(ac, true, pairs), 0., atol=1.e-12)
    # Compare with an ordinary map for the fully developed correction.
    # Row and column normalization differ, and the fixed component remains.
    m = G.empty_map(16, 44)
    m["eu"][0] = .02
    # Keep the inverse-map margin outside this tiny sensor well conditioned.
    small = copy.deepcopy(true)
    small["map"] = m
    for field in ("radial", "decenter_x", "decenter_y"):
        small["motion"][1][field] *= .1
    fixed = copy.deepcopy(start)
    fixed["map"] = copy.deepcopy(m)
    rho = m["vs"] / m["cs"]
    for i, j, u, v in [(3, 0, k, 0.), (1, 2, k*rho**2, 0.), (2, 1, 0., k*rho), (0, 3, 0., k*rho**3),
                       (2, 0, 3*px, py), (0, 2, px*rho**2, 3*py*rho**2), (1, 1, 2*py*rho, 2*px*rho)]:
        term = list(zip(m["i"], m["j"])).index((i, j))
        fixed["map"]["eu"][term] += .1*u
        fixed["map"]["ev"][term] += .1*v
    np.testing.assert_allclose(P.rays(ac, small, b[t >= 48]), P.rays(ac, fixed, b[t >= 48]), atol=1.e-12, rtol=0.)
    detector = P.Detector(a, (1, 1))
    bounds = {"motion.1.radial": .3, "motion.1.decenter_x": .1, "motion.1.decenter_y": .1}
    result = P.refine(ac, start, P.Grid((1, 1, 1), (0., 0., 0.)), detector, np.zeros(detector.shape, "f"),
                      bounds=bounds, pairs=pairs, pair_scale=.005, cycles=1, iterations=1,
                      matching_steps=4, prior=0., device=device)
    assert result["steps"][0]["rank"] == 3
    np.testing.assert_allclose(P.pair_offsets(ac, result["geometry"], pairs), 0., atol=1.e-7)
    true["motion"][1]["radial"] = -20.
    with pytest.raises(ValueError, match="fold"):
        P.rays(ac, true, a)


@pytest.mark.parametrize("device", tomo.devices())
def test_motion_fit_combines_independent_times_and_coupled_pair_endpoints(device):
    ac = acquisition()
    ac["scans"] *= 2
    knots = np.arange(0, 64, 4)
    motion = [dict(scan=0, stretch=0, frame=int(f)) for f in knots]
    start = dict(scans=[dict(axis=21.5)] * 2, motion=motion, row_time=.25)
    column = .2 * np.sin(knots * .37)
    # Both scans expose the same row at the same instant. At the sensor
    # edges this can cross a knot by more than one nominal frame.
    frames = np.arange(64)
    rows = np.where(frames % 2, 14.5, .5)
    shift = np.interp(frames + .25 * (rows - 7.5), knots, column)
    a = np.c_[np.zeros((len(frames), 2)), frames, rows, 21.5 + shift]
    b = a.copy()
    b[:, 0] = 1
    b[:, 4] = 21.5
    # Couple distant knots on the first scan through opposite rays at
    # the centre row. Both endpoints move in the same residual.
    centre = np.c_[np.zeros((len(knots), 2)), knots, np.full_like(column, 7.5), 21.5 + column]
    pairs = P.RayPairs(np.vstack([a, centre[:8]]), np.vstack([b, centre[8:]]), (0., 0.))
    detector = P.Detector(b, (1, 1))
    result = P.refine(ac, start, P.Grid((1, 1, 1), (0., 0., 0.)), detector, np.zeros(detector.shape, "f"),
                      bounds={f"motion.{i}.column": .4 for i in range(len(knots))},
                      pairs=pairs, pair_scale=.005, cycles=1, iterations=1, matching_steps=4, prior=0., device=device)
    assert result["steps"][0]["rank"] == len(knots)
    actual = [k["column"] for k in result["geometry"]["motion"]]
    np.testing.assert_allclose(actual, column, atol=1.e-7)


def test_refine_relative_tile_magnification():
    ac = acquisition(10, 24, 32)
    ac["scans"] *= 2
    grid = P.Grid((10, 24, 24), (-11.5, -11.5, 0.))
    seed = dict(scans=[dict(axis=11.5), dict(axis=11.5)])
    truth = copy.deepcopy(seed)
    truth["scans"][1]["magnification"] = 1.018
    train = P.Detector([[k, 0, f, 0, 0] for k in range(2) for f in range(32)], (10, 24))
    x = np.random.default_rng(81).uniform(.01, .08, grid.shape).astype('f')
    y = P.Projector(ac, truth, grid, train, device="cpu").forward(x)
    result = P.refine(ac, seed, grid, train, y, bounds={"scan1.magnification": .03},
                      cycles=5, iterations=12, device="cpu")
    assert result["geometry"]["scans"][0]["magnification"] == 1.
    assert result["geometry"]["scans"][1]["magnification"] == pytest.approx(1.018, abs=.003)
    with pytest.raises(ValueError, match="fixed"):
        P.refine(ac, seed, grid, train, y, bounds={"scan0.magnification": .03}, device="cpu")
    truth["scans"][1]["magnification"] = 0.
    with pytest.raises(ValueError, match="magnification"):
        P.Projector(ac, truth, grid, train)


def test_matched_rays_compare_in_a_common_depth_plane():
    ac = acquisition()
    ac["scans"] *= 2
    g = dict(scans=[dict(axis=21.5), dict(axis=21.5, height=.2, d=[.6, 5.])], pitch=.01)
    a = [[0, 0, 0, 3., 20.5], [0, 0, 16, 6., 25.]]
    # At angle 0 tile B is five pixels nearer the source, shifting
    # the row by an additional 5 * pitch at the comparison plane.
    b = [[1, 0, 0, 3., 20.5], [1, 0, 16, 6., 25.]]
    np.testing.assert_allclose(P.pair_offsets(ac, g, P.RayPairs(a, b, (0, 0))),
                               [[-.25, -.6], [-.194, -5]], atol=1.e-12)
    # Opposite beams fan out symmetrically. A depth change of 10
    # changes their transverse separation by 2 * 10 * .001 * 1.
    points = [[0, 0, 0, 7.5, 22.5]] * 2
    other = [[0, 0, 32, 7.5, 20.5]] * 2
    match = P.RayPairs(points, other, [[0, 0], [0, 10]])
    cone = dict(scans=[dict(axis=21.5)]*2, divergence=.001)
    np.testing.assert_allclose(P.pair_offsets(ac, cone, match), [[0, 0], [0, .02]], atol=1.e-12)
    with pytest.raises(ValueError, match="comparison points"):
        P.pair_offsets(ac, g, P.RayPairs(a, b, [[1., 5.]]))
    with pytest.raises(ValueError, match="comparison plane"):
        P.pair_offsets(ac, g, P.RayPairs(a, b, [np.nan, 0.]))


@pytest.mark.parametrize("lift,delay_change", [(.19, .008), (-.17, -.011)])
def test_linear_helix_timing_and_rate_change_can_twist_the_object(lift, delay_change):
    ac = acquisition()
    mid_frame = (ac["per_turn"] - 1) / 2
    mid_row = (ac["rows"] - 1) / 2
    course = ac["scans"][0]["stretches"][0]
    course["rows"] = lift * (np.arange(ac["per_turn"]) - mid_frame)
    omega = 2 * np.pi / ac["per_turn"]
    g = dict(scans=[dict(axis=21.5)], row_time=-.012, divergence=0.)
    views = [[0, 0, f, r, c] for f in range(1, ac["per_turn"] - 1, 3)
             for r in (0, 6.25, ac["rows"] - 1) for c in (3., 31.5)]

    # Two points fix each line. The rotation is rigid within every horizontal section.
    def points(geometry):
        origin, direction = P.rays(ac, geometry, views).transpose(1, 0, 2)
        return np.concatenate([origin - 12 * direction, origin + 12 * direction])

    original = points(g)
    changed = dict(g, row_time=g["row_time"] + delay_change)
    assert np.max(np.abs(points(changed) - original)) > .01
    scale = 1 / (1 + lift * delay_change)
    changed["motion"] = [
        dict(scan=0, stretch=0, frame=f, angle=(scale - 1) * omega * (f - mid_frame),
             row=(scale - 1) * lift * (f - mid_frame)) for f in (0, ac["per_turn"] - 1)
    ]
    x, y, z = original.T
    twist = omega * scale * delay_change * (z - mid_row)
    expected = np.column_stack([x * np.cos(twist) - y * np.sin(twist),
                                x * np.sin(twist) + y * np.cos(twist),
                                mid_row + scale * (z - mid_row)])
    np.testing.assert_allclose(points(changed), expected, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize("device", tomo.devices())
def test_helical_opposite_views_require_different_detector_rows(device):
    ac = acquisition(40, 29, 32)
    # The translation encoder advances by -20 rows over the first
    # half-turn. The object remains visible on a different detector row.
    ac["scans"][0]["stretches"][0]["rows"] = -1.25 * np.arange(32)
    g = dict(scans=[dict(axis=14.)], row_time=0., divergence=0.)
    first = [0, 0, 0, 23, 17]
    opposite = [0, 0, 16, 3, 11]
    wrong = [0, 0, 16, 23, 11]
    views = [first, opposite, wrong]
    points = P.rays(ac, g, views)[:, 0]
    np.testing.assert_allclose(points, [[3., 0., 23.], [3., 0., 23.], [3., 0., 43.]], atol=1e-12)
    pairs = P.RayPairs([first, first], [opposite, wrong], (0., 0.))
    np.testing.assert_allclose(P.pair_offsets(ac, g, pairs), [[0., 0.], [20., 0.]], atol=1.e-12)
    # Opposing beams can still disagree away from the reference plane.
    other = P.RayPairs([first], [opposite], (0., 5.))
    np.testing.assert_allclose(P.pair_offsets(ac, dict(g, pitch=.002), other), [[.02, 0.]], atol=1.e-12)
    grid = P.Grid((40, 29, 29), (-14., -14., 0.))
    volume = np.zeros(grid.shape, dtype='f')
    volume[23, :, 17] = 1.
    plan = P.Projector(ac, g, grid, P.Detector(views, (1, 1)), device=device)
    np.testing.assert_allclose(plan.forward(volume).ravel(), [29., 29., 0.], atol=1.e-6)


@pytest.mark.parametrize("device", tomo.devices())
def test_training_pairs_constrain_relative_pose_and_exclude_both_held_endpoints(device):
    ac = acquisition()
    ac["scans"] *= 2
    grid = P.Grid((16, 44, 44), (-21.5, -21.5, 0.))
    start = dict(scans=[dict(axis=21.5), dict(axis=21.5)])
    # A feature observed in both scans. A displaced registration is
    # included to exercise robust weighting of the 2D vector.
    f = np.arange(48)
    theta = f * 2 * np.pi / 64
    a = np.c_[np.zeros((len(f), 2)), f, 8. + 0*f, 20. + 0*f]
    b = a.copy()
    b[:, 0] = 1
    b[:, 3] += .28
    b[:, 4] += .37 * np.cos(theta) - .19 * np.sin(theta)
    b[13, 3:] += [4., -5.]
    train = P.Detector(a, (1, 1))
    obs = np.zeros(train.shape, dtype='f')
    config = dict(bounds={"scan1.d0": .5, "scan1.d1": .5, "scan1.height": .4},
                  pairs=P.RayPairs(a, b, (0., 0.)), pair_scale=.005,
                  cycles=1, iterations=2, matching_steps=5, device=device)
    r = P.refine(ac, start, grid, train, obs, **config, pair_huber=.08)
    assert r["steps"][0]["rank"] == 3
    assert r["steps"][-1]["after"] < r["steps"][0]["before"]
    assert r["steps"][-1]["pair_after"] < r["steps"][0]["pair_before"]
    tile = r["geometry"]["scans"][1]
    np.testing.assert_allclose([*tile["d"], tile["height"]], [.37, -.19, .28], atol=.006)
    for side in (a, b):
        held = P.Detector([side[31]], (1, 1))
        with pytest.raises(ValueError, match="held-out frame.*pairs"):
            P.refine(ac, start, grid, train, obs, **config, held_out=held)
    for key, value in [("pairs", None), ("pair_scale", 0.)]:
        with pytest.raises(ValueError, match="pair_scale"):
            P.refine(ac, start, grid, train, obs, **{**config, key: value})


def test_bounded_step_resolves_correlated_controls_at_the_limit():
    ac = acquisition()
    ac["scans"] *= 2
    g = dict(scans=[dict(axis=21.5)]*2)
    a = [[0, 0, 0, 8., 20.], [0, 0, 16, 8., 20.]]
    b = [[1, 0, 0, 8., 21.1], [1, 0, 16, 8., 20.1]]
    result = P.refine(ac, g, P.Grid((1, 1, 1), (0., 0., 0.)), P.Detector(a, (1, 1)),
                      np.zeros((2, 1, 1), 'f'), bounds={"scan1.d0": .2, "scan1.axis": 1.},
                      cycles=1, iterations=1, matching_steps=1, prior=0., pair_huber=0.,
                      pairs=P.RayPairs(a, b, (0., 0.)), pair_scale=.005, device="cpu")
    # The free solution has d0=1 and axis=.1. With d0 pinned at .2,
    # the best axis balances the two residuals at (.9 + .1) / 2.
    assert result["changes"]["scan1.d0"] == pytest.approx(.2)
    assert result["changes"]["scan1.axis"] == pytest.approx(.5, abs=.001)


@pytest.mark.parametrize("device", tomo.devices())
def test_pair_scale_balances_the_two_mean_losses(device):
    ac = acquisition(3, 8)
    ac["scans"] *= 2
    g = dict(scans=[dict(axis=0.)]*2)
    grid = P.Grid((1, 1, 8), (0., 0., 1.))

    def displacement(scale, images=1, repeats=1):
        # The two image profiles coincide, while a registration asks for
        # a relative movement of .3. Duplicate either source independently.
        train = P.Detector([[k, 0, 0, 1, 0] for k in (0, 1)] * images, (1, 8))
        y = np.tile(np.arange(1, 9, dtype='f') * .01, (2*images, 1, 1))
        pairs = P.RayPairs([[0, 0, 0, 1, 3]] * repeats, [[1, 0, 0, 1, 3.3]] * repeats, (0., 0.))
        result = P.refine(ac, g, grid, train, y, bounds={"scan1.d0": .4}, pairs=pairs, pair_scale=scale,
                          pair_huber=0., prior=0., iterations=1, cycles=1, matching_steps=1, device=device)
        return result["changes"]["scan1.d0"]

    medium = displacement(.01)
    assert 0 < displacement(.001) < medium < .15 < displacement(.1) < .3
    assert displacement(.01, images=2) == pytest.approx(medium)
    assert displacement(.01, repeats=4) == pytest.approx(medium)


@pytest.mark.parametrize("device", tomo.devices())
def test_integral_units_and_aperture(device):
    ac = acquisition(4, 6, 8)
    g = dict(scans=[dict(axis=2.5)])
    grid = P.Grid((4, 5, 6), (-2.5, 3., 0.), spacing=(1., -1.5, 1.), length_unit=.1)
    x = np.broadcast_to(np.arange(6, dtype=np.float32)[None, None], grid.shape).copy()
    d = P.Detector([[0, 0, 0, .5, .5]], (2, 3), step=(2., 2.), samples=(2, 2, 1))
    op = P.Projector(ac, g, grid, d, device=device)
    # Five planes of thickness 1.5, in tenths of a length unit.
    expected = (.75 * np.arange(6)).reshape(3, 2)
    np.testing.assert_allclose(op.forward(x), np.broadcast_to(expected.mean(1), d.shape))
    np.testing.assert_allclose(op.transmission(x), np.broadcast_to(np.exp(-expected).mean(1), d.shape), rtol=2e-7)
    assert np.max(abs(op.transmission(x) - np.exp(-op.forward(x)))) > .03
    lines, intensity = op.predict(x)
    np.testing.assert_array_equal(lines, op.forward(x))
    np.testing.assert_array_equal(intensity, op.transmission(x))


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("dz", [1., -.125])
def test_disjoint_slabs_match_zero_filled_volume(device, dz):
    ac = acquisition(16, 24, 32)
    g = dict(scans=[dict(axis=11.5)], pitch=.29, roll=.001, divergence=.0001)
    z0 = 0. if dz > 0 else 8.
    o, step = (-11.5, -9.5, z0), (1., 1., dz)
    full = P.Grid((15, 20, 24), o, step, .02)
    which = [0, 1, 2, 6, 7, 8, 12, 13, 14]
    slim = P.Grid((9, 20, 24), o, step, .02, slab_origins=[z0+i*dz for i in which[::3]])
    d = P.Detector([[0, 0, f, 0., 0.] for f in range(32)], (16, 24),
                   samples=(2, 1, 2), exposure=[.7])
    rng = np.random.default_rng(31)
    x = rng.random(slim.shape, dtype='f')
    y = rng.standard_normal(d.shape).astype('f')
    dense = np.zeros(full.shape, dtype='f')
    dense[which] = x
    truth = P.Projector(ac, g, full, d, device="cpu")
    op = P.Projector(ac, g, slim, d, device=device)
    # Exercise the transposed CUDA scratch path as well as the forward-only path.
    np.testing.assert_allclose(op.forward(x), truth.forward(dense), atol=1e-7)
    np.testing.assert_allclose(op.adjoint(y), truth.adjoint(y)[which], atol=1e-7)
    np.testing.assert_allclose(op.transmission(x), truth.transmission(dense), atol=1e-7)
    with pytest.raises(ValueError, match="contiguous"):
        P.joint_reconstruct([P.JointScan(op, y)], gram_steps=3)


def test_gram_depth_limit_applies_to_unknowns():
    a = acquisition(3, 9, 8)
    d = P.Detector([[0, 0, 0, 0, 0]], (3, 9))
    grid = P.Grid((65, 5, 9), (-4., -2., -30.))
    op = P.Projector(a, dict(scans=[dict(axis=4.)]), grid, d, device="cpu")
    data = [P.JointScan(op, np.ones(d.shape, dtype="f"))]
    with pytest.raises(ValueError, match="64 depth layers"):
        P.joint_reconstruct(data, iterations=1, gram_steps=3)
    with pytest.raises(ValueError, match="64 depth layers"):
        P.gaussian_lattice_reconstruct(data, 1, iterations=1, gram_steps=3)
    # The two-voxel lattice has just 33 active layers.
    result = P.gaussian_lattice_reconstruct(data, 2, iterations=1, gram_steps=3)
    assert np.isfinite(result["volume"]).all()


def test_slab_positions_must_describe_disjoint_volumes():
    for zs in ([1, 8], [0, 1], [0, 4, 12], [0, np.nan], [0, -4]):
        with pytest.raises(ValueError, match="slab"):
            P.Grid((4, 5, 6), (0., 0., 0.), slab_origins=zs)


@pytest.mark.parametrize("device", tomo.devices())
def test_same_geometry_fit_at_separated_heights(device):
    ac = acquisition(4, 24, 64)
    st = ac["scans"][0]["stretches"][0]
    st.update(rows=np.repeat([0., -8000.], 32), angle_deg=np.arange(64) * 360 / 32)
    grid = P.Grid((8, 24, 24), (-11.5, -11.5, 0.), slab_origins=[0., 8000.])
    g = dict(scans=[dict(axis=11.5)])
    truth = dict(scans=[dict(axis=11.5, axis_slope=4e-5)])
    d = P.Detector([[0, 0, f, 0, 0] for f in range(64)], (4, 24))
    x = np.random.default_rng(81).uniform(.01, .08, grid.shape).astype('f')
    y = P.Projector(ac, truth, grid, d, device="cpu").forward(x)
    fit = P.refine(ac, g, grid, d, y, bounds={"scan0.axis_slope": 6e-5}, cycles=4,
                   iterations=12, ramp_limit=4, device=device)
    assert fit["changes"]["scan0.axis_slope"] == pytest.approx(4e-5, abs=5e-6)
    assert fit["training_rms"][-1] < fit["training_rms"][0]


@pytest.mark.parametrize("device", tomo.devices())
def test_subpixel_centres_along_long_off_axis_rays(device):
    # A linear density ramp measures the ray intercept at the midpoint
    # of a symmetric slab. Use the scale of an off-centre tile on a helix.
    ac = acquisition(2368, 4416, 8)
    ac["scans"][0]["stretches"][0].update(angle_deg=np.full(8, 90.033), rows=np.full(8, 89500.))
    sn, cs = np.sin(np.deg2rad(90.033)), np.cos(np.deg2rad(90.033))
    axis, dx, dy, pitch = 4110.78, 6990.12, 38.54, .0001
    g = dict(scans=[dict(axis=axis, d=[dx, dy])], pitch=pitch)
    row, col = 1577.12, 300.35
    offset = np.array([-.25, -.10, 0, .10, .25])
    d = P.Detector([[0, 0, 3, row+t, col+t] for t in offset], (1, 1))
    # Solve for the crossing at sample x = 0 without using the ray builder.
    y = (col + offset - axis - dx * cs) / sn - dy
    z = row + offset - 89500 - pitch * ((col + offset - axis) * cs - dx) / sn
    width = 16384
    grid = P.Grid((6, 16, width), (-(width-1)/2, y[2]-7.2, z[2]-2.6), length_unit=2.396e-4)
    op = P.Projector(ac, g, grid, d, device=device)
    length = width * grid.length_unit * np.hypot(1., pitch) / sn
    for ramp, expected in ((np.arange(16)[:, None], y-grid.origin[1]), (np.arange(6)[:, None, None], z-grid.origin[2])):
        volume = np.broadcast_to(ramp, grid.shape).astype('f', order='C')
        intercept = op.forward(volume).ravel().astype('d') / length
        np.testing.assert_allclose(intercept, expected, rtol=0, atol=1e-6)


def explicit_matrix(op, shape):
    n = int(np.prod(shape))
    return np.stack([op.forward(x).ravel() for x in np.eye(n, dtype='f').reshape(n, *shape)], axis=1)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("taps,mass_tol,centre_tol", [(6, 3.e-4, .005), (4, .003, .13)])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_fourier_helical_gaussian_with_tilt(device, taps, mass_tol, centre_tol, bidirectional):
    # A Gaussian column of linearly varying density. Its mass on each frame
    # depends on the stage lift AND the depth of its centre along the beam.
    n, axis, pitch = 36, 71.24, .003
    ac = acquisition(25, 144, n)
    lift = 2. * np.arange(n) / n
    ac["scans"][0]["stretches"][0]["rows"] = -lift
    g = dict(scans=[dict(axis=axis)], row_time=0., divergence=0., pitch=pitch)
    grid = P.Grid((7, 89, 111), (-55., 44., 8.), spacing=(1., -1., 1.), length_unit=.02)
    views = [[0, 0, i, 10., 0.] for i in range(n)]
    # Half a turn raises the object one whole row even when both views
    # reuse a transverse line. The Gaussian mass must track this rise.
    groups = list(range(n//2))*2 if bidirectional else list(range(n))
    op = P.Projector(ac, g, grid, P.Detector(views, (1, 144)), device=device, fourier_groups=groups,
                     fourier_taps=taps, fourier_bidirectional=bidirectional)
    z, y, x = np.indices(grid.shape)
    mx, my, sigma = 14.23, -7.61, 4.5
    volume = (1 + .12 * (z - 3)) * np.exp(-.5 * ((x - 55 - mx)**2 + (44 - y - my)**2) / sigma**2)
    lines = op.forward(volume.astype('f'))[:, 0].astype('d')
    angle = 2 * np.pi * np.arange(n) / n
    centre = axis + mx * np.cos(angle) + my * np.sin(angle)
    depth = -mx * np.sin(angle) + my * np.cos(angle)
    mass = 2 * np.pi * sigma**2 * .02 * np.hypot(1., pitch) * (1 + .12 * (lift - 1 - depth * pitch))
    np.testing.assert_allclose(lines.sum(1), mass, rtol=mass_tol)
    np.testing.assert_allclose(lines @ np.arange(144) / lines.sum(1), centre, rtol=0, atol=centre_tol)


def test_fourier_requires_near_parallel_groups_and_line_integrals():
    ac = acquisition(12, 72, 32)
    g = dict(scans=[dict(axis=35.)], row_time=0., divergence=0.)
    d = P.Detector([[0, 0, i, 2., 0.] for i in [0, 8, 16]], (2, 72))
    grid = P.Grid((4, 32, 40), (-20., -16., 1.))
    for taps, groups in [(4, []), (5, [0, 1, 2]), (0, [0, 1, 2])]:
        with pytest.raises(ValueError, match="fourier_taps"):
            P.Projector(ac, g, grid, d, device="cpu", fourier_groups=groups, fourier_taps=taps)
    for groups in ([-1, 0, 1], [0, 2, 2], [0, 1], [0, 0, 1], [0, 1, 0]):
        with pytest.raises(ValueError, match="Fourier"):
            P.Projector(ac, g, grid, d, device="cpu", fourier_groups=groups)
    for groups in ([], [0, 0, 1]):
        with pytest.raises(ValueError, match="fourier_bidirectional|Fourier"):
            P.Projector(ac, g, grid, d, device="cpu", fourier_groups=groups, fourier_bidirectional=True)
    slabs = P.Grid(grid.shape, grid.origin, slab_origins=[1., 8.])
    with pytest.raises(ValueError, match="slab"):
        P.Projector(ac, g, slabs, d, device="cpu", fourier_groups=[0, 1, 2])
    # The cubic offsets cancel at both edges and in the centre. Checking
    # only those three points would miss excessive divergence in between.
    lens = G.empty_map(12, 72)
    lens.update(c0=35.5)
    lens["ev"][6:8] = [-.3, .3]
    fine_z = P.Grid(grid.shape, grid.origin, spacing=(1., 1., .001))
    mid = P.Detector([[0, 0, 0, 5.5, 0.]], (1, 72))
    with pytest.raises(ValueError, match="diverge"):
        P.Projector(ac, dict(g, map=lens, divergence=.002), fine_z, mid, device="cpu", fourier_groups=[0])
    op = P.Projector(ac, g, grid, d, device="cpu", fourier_groups=[1, 2, 0])
    assert op.uses_fourier and op.xy_bin == 1
    coarse = P.Projector(ac, g, grid, d, device="cpu", xy_bin=2)
    assert not coarse.uses_fourier and coarse.xy_bin == 2
    for fn in (op.transmission, op.predict):
        with pytest.raises(ValueError, match="transmission"):
            fn(np.zeros(grid.shape, 'f'))


@pytest.mark.parametrize("device", tomo.devices())
def test_filtered_backprojection_rejects_nonfinite_deferred_weights(device):
    ac = acquisition(3, 14, 16)
    g = dict(scans=[dict(axis=6.7)], row_time=0., divergence=0.)
    grid = P.Grid((2, 4, 6), (-2.5, 1.5, 0.), spacing=(1., -1., 1.))
    d = P.Detector([[0, 0, 0, 0., 0.], [0, 0, 2, 0., 0.]], (2, 14))
    plan = P.Projector(ac, g, grid, d, device=device)
    scan = P.JointScan(plan, np.ones(d.shape, 'f'), np.ones(d.shape, 'f'), 2.)
    # Masking a view must not hide an invalid weight. The final case
    # overflows only when a valid pixel weight is scaled for this scan.
    for pixel, mask in [(np.nan, 0.), (np.inf, 1.), (np.finfo('f').max, 1.)]:
        scan.weights[0, 0, 1] = pixel
        with pytest.raises(ValueError, match="weight"):
            P.joint_backproject([scan], view_weights=[[mask, 1.]], detector_gains=[[1.] * 15])


@pytest.mark.parametrize("device", tomo.devices())
def test_joint_fourier_direct_and_iterative_against_small_matrix(device):
    ac = acquisition(3, 14, 16)
    g = dict(scans=[dict(axis=6.7)], row_time=0., divergence=0.)
    grid = P.Grid((2, 4, 6), (-2.5, 1.5, 0.), spacing=(1., -1., 1.))
    rng = np.random.default_rng(178)
    scans, rhs = [], []
    normal = 2. * np.eye(np.prod(grid.shape))
    for n, binning in ((5, 1), (8, 2)):
        d = P.Detector([[0, 0, 2 * i, 0., 0.] for i in range(n)], (2, 14))
        op = P.Projector(ac, g, grid, d, device=device, xy_bin=binning, fourier_groups=list(range(n)))
        m = explicit_matrix(op, grid.shape).astype('d')
        w = rng.uniform(.1, .9, d.shape).astype('f')
        w[0] = 0
        y = rng.standard_normal(d.shape).astype('f')
        y[0] = np.nan
        scans.append(P.JointScan(op, y, w, 2.))
        weighted = m.T * (2 * w.ravel())
        rhs.append((weighted @ np.nan_to_num(y.ravel())).reshape(grid.shape))
        normal += weighted @ m
    out = np.full(grid.shape, np.nan, dtype="f")
    result = P.joint_backproject(scans, out=out)
    assert np.shares_memory(out, result)
    np.testing.assert_allclose(out, sum(rhs), atol=4.e-6)
    # The second, coarser scan can expand directly into the first output.
    separate = [P.joint_backproject([s]) for s in scans]
    np.testing.assert_array_equal(out, separate[0] + separate[1])
    np.testing.assert_array_equal(P.joint_backproject(scans[::-1]), out)
    with pytest.raises(ValueError, match="shape"):
        P.joint_backproject(scans, out=out[:1])
    readonly = out.view()
    readonly.flags.writeable = False
    for bad in (readonly, out[:, :, ::-1], out.astype("d")):
        with pytest.raises(TypeError):
            P.joint_backproject(scans, out=bad)
    result = P.joint_backproject(scans, gains=[[2., 2.], [-1., -1., -1.]])
    np.testing.assert_allclose(result, 2 * rhs[0] - rhs[1], atol=7.e-6)
    # Deliberately run beyond convergence. Loss of gradient orthogonality
    # in a single-precision recurrence must not destabilize the solution.
    x = P.joint_reconstruct(scans, iterations=96, ridge=2., ramp_limit=8.)["volume"]
    np.testing.assert_allclose(x.ravel(), np.linalg.solve(normal, sum(rhs).ravel()), atol=3.e-6)
    y = np.nan_to_num(y)
    ramp = op.filtered_backproject(y, [0., 1.])
    reverse = op.filtered_backproject(y, [1., 0.])
    np.testing.assert_allclose(ramp + reverse, op.adjoint(y), atol=2.e-6)
    np.testing.assert_array_equal(op.filtered_backproject(y, [1., 1.]), op.adjoint(y))
    assert np.linalg.norm(ramp - reverse) > .1
    for gains in ([[0., 1.]], [[], [0.]], [[np.nan, 1.], []]):
        with pytest.raises(ValueError):
            P.joint_backproject(scans, gains=gains)
    with pytest.raises(ValueError, match="Fourier"):
        P.Projector(ac, g, grid, d, device=device).filtered_backproject(y, [1., 2.])


@pytest.mark.parametrize("device", tomo.devices())
def test_fourier_row_support_zeroes_empty_planes_and_misses(device):
    ac = acquisition(24, 64, 24)
    g = dict(scans=[dict(axis=31.8)], row_time=0., divergence=0.)
    grid = P.Grid((11, 28, 36), (-18., 14., 1.), spacing=(1., -1., 1.))
    d = P.Detector([[0, 0, 0, 5.25, 0.], [0, 0, 8, 17., 0.]], (1, 64))
    rng = np.random.default_rng(193)
    y = rng.normal(size=d.shape).astype('f')
    x = rng.normal(size=grid.shape).astype('f')
    op = P.Projector(ac, g, grid, d, device=device, fourier_groups=[0, 1])
    v = op.adjoint(y)
    np.testing.assert_array_equal(v[:4], 0.)
    np.testing.assert_array_equal(v[6:], 0.)
    np.testing.assert_allclose(v[4], 3. * v[5], atol=3.e-6)
    assert not op.forward(x)[1].any()
    small = P.Grid((2, 28, 36), (-18., 14., 5.), spacing=grid.spacing)
    part = P.Projector(ac, g, small, d, device=device, fourier_groups=[0, 1])
    np.testing.assert_array_equal(op.forward(x), part.forward(x[4:6]))
    np.testing.assert_array_equal(v[4:6], part.adjoint(y))
    miss = P.Projector(ac, g, P.Grid(grid.shape, (-18., 14., 50.)), d, device=device, fourier_groups=[0, 1])
    assert not miss.adjoint(y).any()
    assert not miss.forward(x).any()
    # Adding a residual from an entirely inactive plane range leaves the
    # first result intact, even when the chosen plan has no active rows.
    same_grid = P.Projector(ac, g, grid, P.Detector([[0, 0, 8, 17., 0.]], (1, 64)),
                            device=device, fourier_groups=[0])
    scans = [P.JointScan(op, y), P.JointScan(same_grid, y[1:])]
    np.testing.assert_array_equal(P.joint_backproject(scans, residual=P.ResidualPass(1, [1., 1.])), v)


def test_split_filter_uses_object_frequency_on_each_grid():
    gain = np.linspace(-.125, 1., 257, dtype='f')
    factors = np.linspace(.75, 1.5, len(gain))
    line, row = P.split_backprojection_filter(gain, 276, detector_pitch=.002396, voxel_pitch=.008139,
                                              knee=6., factors=factors)
    fd = np.fft.rfftfreq(552, .002396)
    fg = np.linspace(0., .5 / .008139, len(gain))
    np.testing.assert_allclose(row, np.hypot(1., fd / 6.), rtol=6e-8)
    np.testing.assert_allclose(line, gain * factors / np.hypot(1., fg / 6.), rtol=6e-8)
    # Identical sampling cancels the split at every tabulated frequency.
    line, row = P.split_backprojection_filter(gain, len(gain) - 1, detector_pitch=1., voxel_pitch=1., knee=.1)
    np.testing.assert_allclose(np.multiply(line, row), gain, rtol=1.2e-7)
    for change in (dict(width=0), dict(detector_pitch=-1), dict(voxel_pitch=np.inf), dict(knee=0),
                   dict(knee=np.nan), dict(gain=[0.]), dict(gain=[np.nan, 1.]), dict(factors=[1.]),
                   dict(factors=[0., np.inf]), dict(knee=1.e-50)):
        args = dict(gain=[1., 1.], width=11, detector_pitch=1., voxel_pitch=1., knee=1.)
        with pytest.raises(ValueError, match="split filter|pitches"):
            P.split_backprojection_filter(**(args | change))


def test_projection_gains_agree_with_augmented_least_squares():
    rng = np.random.default_rng(308)
    a, b = (rng.normal(size=(n, 5)) for n in (89, 158))
    # Use different sampling densities, including a redundant component.
    a[:, 4] = a[:, 2]
    h, l = a.T @ a / len(a), b.T @ b / len(b)
    ridge = .002
    for requested in (0., .35, 1., None):
        fit = P.fit_projection_gains(h, l, sparse_weight=requested, regularization=ridge)
        t = fit["sparse_weight"]
        if requested is not None:
            assert t == requested
        u = np.vstack((a * np.sqrt(t / len(a)), b * np.sqrt((1 - t) / len(b))))
        lhs = np.vstack((u[:, 1:], np.sqrt(ridge) * np.eye(4)))
        rhs = np.r_[-u[:, 0], np.full(4, np.sqrt(ridge))]
        expected = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        np.testing.assert_allclose(fit["gains"], expected, rtol=0, atol=2.e-12)
        scores = [np.mean((x @ np.r_[1., expected])**2) for x in (a, b)]
        np.testing.assert_allclose(fit["squared_errors"], scores, rtol=2.e-13)
        if requested is None:
            # The worst error equals its weighted lower bound at the optimum.
            np.testing.assert_allclose(max(scores), np.dot([t, 1 - t], scores), atol=1.e-13, rtol=0)


def test_projection_gains_balance_and_endpoints():
    h = np.outer([-3., 1.], [-3., 1.])
    l = np.outer([-1., 1.], [-1., 1.])
    fit = P.fit_projection_gains(h, l, regularization=.1)
    np.testing.assert_allclose(fit["gains"], [2.], atol=1.e-13, rtol=0)
    np.testing.assert_allclose(fit["sparse_weight"], .55, atol=1.e-13, rtol=0)
    for t in (0, 1):
        constant = np.diag([8., 0.])
        grams = (constant, h) if t else (h, constant)
        fit = P.fit_projection_gains(*grams)
        assert fit["sparse_weight"] == t
        np.testing.assert_allclose(fit["gains"], [1.])
        assert fit["squared_errors"][1 - t] == 8.


def test_projection_gain_dense_limit():
    # Sparse error x², dense error (1-x)², penalty .1*(1-x)².
    h = np.diag([0., 1.])
    l = np.outer([-1., 1.], [-1., 1.])
    fit = P.fit_projection_gains(h, l, dense_limit=.275, regularization=.1)
    np.testing.assert_allclose(fit["gains"], [.5], atol=1.e-14, rtol=0)
    np.testing.assert_allclose(fit["sparse_weight"], .55, atol=1.e-14, rtol=0)
    np.testing.assert_allclose(fit["squared_errors"], [.25, .25], atol=1.e-14, rtol=0)
    free = P.fit_projection_gains(h, l, dense_limit=1.1, regularization=.1)
    assert free["sparse_weight"] == 1.
    np.testing.assert_allclose(free["gains"], [1/11], atol=1.e-14, rtol=0)
    for sparse, weight in [(h, 0.), (l, 1.)]:
        zero = P.fit_projection_gains(sparse, l, dense_limit=0., regularization=1.)
        assert zero["sparse_weight"] == weight
        assert zero["squared_errors"][1] == 0.
        np.testing.assert_array_equal(zero["gains"], [1.])
    with pytest.raises(ValueError, match="infeasible"):
        P.fit_projection_gains(l, h, dense_limit=0.)
    with pytest.raises(ValueError, match="infeasible"):
        P.fit_projection_gains(h, l + np.diag([1., 0.]), dense_limit=.2)
    with pytest.raises(ValueError, match="dense_limit"):
        P.fit_projection_gains(h, l, dense_limit=1., sparse_weight=0.)
    for limit in (-.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="dense_limit"):
            P.fit_projection_gains(h, l, dense_limit=limit)


def test_projection_gain_dense_limit_recovers_weighted_optimum():
    # Choose the cap at a known interior point on the trade-off curve.
    rng = np.random.default_rng(609)
    h, l = (rng.normal(size=(n, 6)) for n in (23, 4))
    t, ridge = .63, .002
    design = np.vstack([np.sqrt(t) * h, np.sqrt(1 - t) * l])
    lhs = np.vstack([design[:, 1:], np.sqrt(ridge) * np.eye(5)])
    rhs = np.r_[-design[:, 0], np.full(5, np.sqrt(ridge))]
    x = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    cap = np.linalg.norm(l @ np.r_[1., x])**2 + ridge * np.sum((x - 1)**2)
    fit = P.fit_projection_gains(h.T @ h, l.T @ l, dense_limit=cap, regularization=ridge)
    np.testing.assert_allclose(fit["gains"], x, atol=2.e-13, rtol=0)
    np.testing.assert_allclose(fit["sparse_weight"], t, atol=2.e-13, rtol=0)
    penalty = ridge * np.sum((np.asarray(fit["gains"]) - 1)**2)
    np.testing.assert_allclose(fit["squared_errors"][1] + penalty, cap, atol=2.e-13, rtol=0)


def test_projection_gain_validation():
    m = np.eye(3)
    for bad in (np.eye(1), np.zeros((2, 2)), m[:, :2], np.full_like(m, np.nan),
                np.tri(3), np.diag([1., 1., -1.]), np.array([[1., 2., 0.], [2., 1., 0.], [0., 0., 1.]])):
        with pytest.raises(ValueError, match="Gram"):
            P.fit_projection_gains(m, bad)
    for x in (-.01, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="weight"):
            P.fit_projection_gains(m, m, sparse_weight=x)
    for x in (-.01, 0., np.inf, np.nan):
        with pytest.raises(ValueError, match="regularization"):
            P.fit_projection_gains(m, m, regularization=x)


@pytest.mark.parametrize("device", tomo.devices())
def test_projection_gain_predictions_match_helical_reconstruction(device):
    ac = acquisition(16, 32, 24)
    ac["scans"][0]["stretches"][0]["rows"] = -.08 * np.arange(24)
    geo = dict(scans=[dict(axis=15.5)], row_time=.001, divergence=.0001)
    grid = P.Grid((7, 20, 28), (-14., -10., 3.))
    bg = P.Grid((5, 12, 16), (-15., 11., 2.), spacing=(2., -2., 2.))
    rng = np.random.default_rng(701)
    prior = P.CoarseBackground(1, bg, rng.random(bg.shape).astype("f"))
    scans, evaluation = [], []
    for binning, stride in [(1, 6), (2, 3)]:
        def detector(offset):
            return P.Detector([[0, 0, j, 4.25, .25] for j in range(offset, 24, stride)], (3, 30))
        d = detector(0)
        plan = P.Projector(ac, geo, grid, d, device=device, xy_bin=binning,
                           fourier_groups=list(range(d.shape[0])), fourier_taps=4)
        scans.append(P.JointScan(plan, rng.standard_normal(d.shape).astype("f"), None, 1.))
        # Score at other physical poses with the ray model.
        evaluation.append(P.Projector(ac, geo, grid, detector(1), device=device, xy_bin=binning))

    def reconstruct(a, b):
        line, row = P.split_backprojection_filter([0., 1.], 30, detector_pitch=1., voxel_pitch=1.,
                                                  knee=.3, factors=[1., a])
        return P.joint_backproject(scans, background=prior, gains=[line, [b, 0.]], detector_gains=[row, []])

    fixed = reconstruct(0., 0.)
    components = [reconstruct(*g) - fixed for g in ((1., 0.), (0., 1.))]
    target = reconstruct(.8, 1.2)
    grams = []
    for op in evaluation:
        cols = [op.forward(v).astype("d").ravel() for v in (fixed - target, *components)]
        gram = np.stack(cols) @ np.stack(cols).T
        grams.append(gram / gram[0, 0])
    ref = P.fit_projection_gains(*grams, regularization=.2, sparse_weight=.6)
    cap = ref["squared_errors"][1] + .2 * np.sum((np.asarray(ref["gains"]) - 1)**2)
    for limit in (None, cap):
        fit = P.fit_projection_gains(*grams, regularization=.2, dense_limit=limit)
        result = reconstruct(*fit["gains"])
        for op, score in zip(evaluation, fit["squared_errors"], strict=True):
            actual = np.linalg.norm(op.forward(result - target)) / np.linalg.norm(op.forward(fixed - target))
            np.testing.assert_allclose(actual**2, score, atol=1.e-6, rtol=0)


@pytest.mark.parametrize("device", tomo.devices())
def test_direct_coarse_branch_respects_its_own_nyquist(device):
    # Signed Y spacing, half-height Z steps and different X/Y pitch ratios.
    a = acquisition(6, 36, 12)
    d = P.Detector([[0, 0, i, 1., 0.] for i in range(6)], (4, 36))
    grid = P.Grid((3, 20, 30), (-15., -10., 2.))
    bg = P.Grid((4, 12, 12), (-16.5, 11., 1.), spacing=(3., -2., 2.))
    rng = np.random.default_rng(9225)
    scans = []
    for b in [1, 2]:
        plan = P.Projector(a, dict(scans=[dict(axis=17.5)]), grid, d, device=device,
                           xy_bin=b, fourier_groups=list(range(6)))
        scans.append(P.JointScan(plan, rng.standard_normal(d.shape).astype('f')))
    v = rng.standard_normal(bg.shape).astype('f')
    prior = P.CoarseBackground(1, bg, v, transition=.25, padded=(28, 42))
    m = np.array([[.5, 0, 0, .5], [0, -.5, 0, 10.5], [0, 0, 1/3, .5]])
    base = tomo.resample_affine(v, m, grid.shape, "linear", device)
    high, low = [P.joint_backproject([s]) for s in scans]
    def taper(f):
        return .5 + .5 * np.cos(np.pi * np.clip((np.abs(f) - .75) * 4, 0., 1.))
    gain = taper(4*np.fft.fftfreq(28))[:, None] * taper(6*np.fft.rfftfreq(42))
    padded = np.pad(base + low, [(0, 0), (4, 4), (6, 6)], mode="symmetric")
    coarse = np.fft.irfft2(np.fft.rfft2(padded) * gain)[:, 4:-4, 6:-6]
    assert np.max(np.abs(coarse - (base + low))) > .1
    x = P.joint_backproject(scans, background=prior)
    np.testing.assert_allclose(x, high + coarse, atol=4.e-6)
    np.testing.assert_array_equal(P.joint_backproject(scans, background=prior[:-1]), x)
    np.testing.assert_array_equal(P.joint_backproject(scans[::-1], background=prior._replace(scan=0)), x)
    correction = P.joint_backproject(scans, background=prior._replace(correction_only=True))
    np.testing.assert_allclose(correction + base, x, atol=2.e-6)
    # Automatic padding must preserve a constant component away from the
    # source boundary. Use zeros for the measured residuals.
    zeros = [s._replace(values=np.zeros(d.shape, 'f')) for s in scans]
    constant = P.CoarseBackground(1, bg, np.ones_like(v))
    np.testing.assert_allclose(P.joint_backproject(zeros, background=constant), 1., atol=1.e-6)
    spatial = constant._replace(spatial_radius=9)
    np.testing.assert_allclose(P.joint_backproject(zeros, background=spatial), 1., atol=1.e-6)
    for kw in (dict(scan=2), dict(values=v[:1]), dict(values=v*np.nan), dict(transition=0.),
               dict(transition=np.inf), dict(transition=1.1), dict(padded=(18, 36)),
               dict(spatial_radius=-1), dict(spatial_radius=5),
               dict(grid=P.Grid(bg.shape, bg.origin, length_unit=3.)),
               dict(grid=P.Grid(bg.shape, bg.origin, spacing=(.5, 1., 1.)))):
        with pytest.raises(ValueError):
            P.joint_backproject(scans, background=prior._replace(**kw))
    with pytest.raises(ValueError, match="overlap"):
        P.joint_backproject(scans, background=P.CoarseBackground(0, grid, x), out=x)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("radius", [0, 9])
def test_fixed_background_skips_dense_update(device, radius):
    ac = acquisition(6, 36, 12)
    d = P.Detector([[0, 0, i, 2., 0.] for i in range(6)], (4, 36))
    grid = P.Grid((5, 24, 33), (-16., -12., 1.))
    prior_grid = P.Grid((3, 9, 11), (-12., 8., 2.), spacing=(2.25, -2.5, 1.25))
    rng = np.random.default_rng(412)
    prior = P.CoarseBackground(None, prior_grid, rng.random(prior_grid.shape).astype("f"),
                               transition=.2, padded=(48, 54), spatial_radius=radius)
    fine, coarse = [P.Projector(ac, dict(scans=[dict(axis=17.5)]), grid, d, device=device,
                                xy_bin=b, fourier_groups=list(range(6))) for b in (1, 3)]
    high = P.JointScan(fine, rng.standard_normal(d.shape).astype("f"))
    zero = P.JointScan(coarse, np.zeros(d.shape, "f"))
    # Compare against a dense block whose residuals are zero.
    for correction in (False, True):
        bg = prior._replace(correction_only=correction)
        for step in (None, P.ResidualPass(0, [0., .17, .42])):
            got = P.joint_backproject([high], background=bg, residual=step)
            expected = P.joint_backproject([high, zero], background=bg._replace(scan=1), residual=step)
            np.testing.assert_array_equal(got, expected)
    # With a fixed background no measured component gets tapered.
    low = zero._replace(values=rng.standard_normal(d.shape).astype("f"))
    a = P.joint_backproject([high, low], background=prior)
    b = P.joint_backproject([high], background=prior) + P.joint_backproject([low])
    np.testing.assert_allclose(a, b, rtol=1.e-6, atol=2.e-6)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("radius", [3, 16])
def test_spatial_coarse_filter_matches_explicit_fine_convolution(device, radius):
    # Noninteger and signed scale factors, symmetric padding, partial
    # support on each edge and sample heights outside the prior.
    a = acquisition(6, 36, 12)
    d = P.Detector([[0, 0, i, 2., 0.] for i in range(6)], (4, 36))
    grid = P.Grid((5, 24, 33), (-16., -12., 1.))
    source = P.Grid((2, 9, 11), (-12., 8., 2.), spacing=(2.25, -2.5, 1.25))
    rng = np.random.default_rng(154)
    v = rng.standard_normal(source.shape).astype("f")
    prior = P.CoarseBackground(1, source, v, transition=.2, padded=(57, 66), spatial_radius=radius)
    m = np.array([[.8, 0, 0, -.8], [0, -.4, 0, 8.], [0, 0, 1/2.25, -4/2.25]])
    base = tomo.resample_affine(v, m, grid.shape, "linear", device)
    scans = []
    for b in (1, 3):
        op = P.Projector(a, dict(scans=[dict(axis=17.5)]), grid, d, device=device,
                         xy_bin=b, fourier_groups=list(range(6)))
        scans.append(P.JointScan(op, rng.standard_normal(d.shape).astype("f")))
    high, low = [P.joint_backproject([s]) for s in scans]
    filtered = (base + low).astype("d")
    for axis, pitch, n in [(2, 2.25, 66), (1, 2.5, 57)]:
        # Independent reference on the expanded grid, evaluating the
        # full finite convolution with no combined interpolation tables.
        f = np.fft.rfftfreq(n) * 2 * pitch
        gain = .5 + .5*np.cos(np.pi*np.clip((f-.8)/.2, 0., 1.))
        lag = np.arange(-radius, radius+1)
        taps = np.fft.irfft(gain, n=n)[lag]
        taps *= .5 + .5*np.cos(np.pi*np.maximum(0, 3*np.abs(lag)/(radius+1)-2))
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        padded = np.pad(filtered, pad, mode="symmetric")
        filtered = np.apply_along_axis(np.convolve, axis, padded, taps/taps.sum(), "valid")
    x = P.joint_backproject(scans, background=prior)
    np.testing.assert_allclose(x, high + filtered, atol=4.e-6)
    np.testing.assert_array_equal(x, P.joint_backproject(scans[::-1], background=prior._replace(scan=0)))
    update = P.joint_backproject(scans, background=prior._replace(correction_only=True))
    np.testing.assert_allclose(update + base, x, atol=2.e-6)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("taps", [6, 4])
def test_filtered_residual_pass_reuses_weights_and_adds_prior_once(device, taps):
    ac = acquisition(16, 32, 12)
    detector = P.Detector([[0, 0, i, 5.25, .25] for i in range(6)], (2, 30))
    grid = P.Grid((7, 20, 28), (-14., -10., 3.))
    bg = P.Grid((5, 12, 16), (-15., 11., 2.), spacing=(2., -2., 2.))
    rng = np.random.default_rng(3657)
    g = dict(scans=[dict(axis=15.5)], row_time=.001, divergence=.0001)
    scans = []
    for b in [2, 1]:
        plan = P.Projector(ac, g, grid, detector, device=device, xy_bin=b, fourier_groups=list(range(6)),
                           fourier_taps=taps)
        values = rng.standard_normal(detector.shape).astype('f')
        weights = rng.uniform(size=values.shape).astype('f')
        values[..., 0] = np.nan
        weights[..., 0] = 0.
        scans.append(P.JointScan(plan, values, weights, .73))
    source = rng.standard_normal(bg.shape).astype('f')
    prior = P.CoarseBackground(0, bg, source, correction_only=True)
    table = [[1., 1.], [0., .25, .35]]
    w = [[1.]*6, [1., .93, .8, 0., 1.4, 1.]]
    kw = dict(gains=table, view_weights=w)
    x = P.joint_backproject(scans, **kw, background=prior)
    step = P.ResidualPass(1, [0., 0., .19, .31])
    s = scans[1]
    rem = s._replace(values=s.values-s.plan.forward(x))
    update = P.joint_backproject([rem], gains=[step.gain], view_weights=w[1:])
    assert np.linalg.norm(update) > .1
    dest = np.empty_like(x)
    got = P.joint_backproject(scans, **kw, background=prior, residual=step, out=dest)
    assert np.shares_memory(got, dest)
    np.testing.assert_array_equal(got, x+update)
    m = np.array([[.5, 0, 0, .5], [0, -.5, 0, 10.5], [0, 0, .5, .5]])
    base = tomo.resample_affine(source, m, grid.shape, "linear", device)
    physical = P.joint_backproject(scans, **kw, background=prior._replace(correction_only=False), residual=step)
    np.testing.assert_allclose(physical, got+base, atol=1.e-6)
    # Filtering the actual detector samples precedes the nonuniform
    # weights. The NaN behind the mask must not affect neighbouring pixels.
    width = detector.shape[-1]
    response = np.linspace(0., 1., width+1, dtype='f')**2
    before = step._replace(detector_gain=response.tolist())
    clean = np.where(s.weights > 0, rem.values, 0.)
    pad = np.pad(clean, ((0, 0), (0, 0), (width//2, width-width//2)), mode='symmetric')
    filtered = np.fft.irfft(np.fft.rfft(pad)*response)[..., width//2:width//2+width]
    obs = s._replace(values=np.ascontiguousarray(filtered, dtype='f'))
    correction = P.joint_backproject([obs], gains=[step.gain], view_weights=w[1:])
    assert np.linalg.norm(correction-update) > .01
    result = P.joint_backproject(scans, **kw, background=prior, residual=before)
    np.testing.assert_allclose(result, x+correction, rtol=1.e-5, atol=3.e-6)
    # Repeat with a fresh residual of the correction. Add the prior only
    # once, after the last update, even for a caller-provided output.
    r2 = np.where(s.weights > 0, s.values - s.plan.forward(result), 0.)
    filt = tomo.FourierFilter(1, 1, width, 1, 2*width, 0, width//2,
                              'symmetric', response, device=device)
    # Move part of the initial response onto detector rows. The second
    # block has a nonzero offset, a masked pixel and nonuniform weights.
    raw = np.where(s.weights > 0, s.values, 0.)
    initial = filt.apply(raw.reshape(-1, 1, width)).reshape(raw.shape)
    explicit = P.joint_backproject([scans[0], s._replace(values=initial)], **kw, background=prior)
    split = dict(**kw, detector_gains=[[], response.tolist()], background=prior)
    np.testing.assert_array_equal(P.joint_backproject(scans, **split), explicit)
    assert np.linalg.norm(explicit-x) > .01
    # The residual uses the original observations, even for a filtered start.
    error = s._replace(values=s.values-s.plan.forward(explicit))
    delta = P.joint_backproject([error], gains=[step.gain], view_weights=w[1:])
    np.testing.assert_array_equal(P.joint_backproject(scans, **split, residual=step), explicit+delta)
    for bad in [[[]], [[], [1.] * width], [[], [1.] * width + [np.inf]]]:
        with pytest.raises(ValueError, match="detector filter"):
            P.joint_backproject(scans, detector_gains=bad)
    y2 = filt.apply(r2.reshape(-1, 1, width)).reshape(r2.shape)
    u2 = P.joint_backproject([s._replace(values=y2)], gains=[step.gain], view_weights=w[1:])
    twice = P.joint_backproject(scans, **kw, background=prior._replace(correction_only=False),
                                residual=before._replace(iterations=2), out=dest)
    assert np.shares_memory(twice, dest)
    np.testing.assert_allclose(twice, (result+u2)+base, atol=1.e-6)
    # Keep accepting the original two- and three-field tuples.
    np.testing.assert_array_equal(P.joint_backproject(scans, **kw, background=prior, residual=tuple(before[:3])), result)
    np.testing.assert_array_equal(P.joint_backproject(scans, **kw, background=prior, residual=tuple(step[:2])), x+update)
    for bad in [step._replace(scan=2), step._replace(scan=0), step._replace(gain=[1.]),
                step._replace(iterations=0), step._replace(iterations=-1),
                step._replace(gain=[0., np.nan]), step._replace(detector_gain=[1., 0.]),
                step._replace(detector_gain=[1.]*width + [np.inf])]:
        with pytest.raises(ValueError, match="residual"):
            P.joint_backproject(scans, **kw, background=prior, residual=bad)
    overlap = s._replace(values=dest.ravel()[:s.values.size].reshape(s.values.shape))
    with pytest.raises(ValueError, match="overlap"):
        P.joint_backproject([scans[0], overlap], **kw, residual=step, out=dest)


@pytest.mark.parametrize("device", tomo.devices())
def test_calibrate_direct_fourier_estimator_on_training_only(device):
    ac = acquisition(18, 56, 32)
    ac["scans"][0]["stretches"][0]["rows"] = -np.arange(32) / 12.
    g = dict(scans=[dict(axis=26.5)], row_time=.001, pitch=.002, divergence=.00005)
    grid = P.Grid((5, 34, 42), (-21., -17., 7.))
    z, y, x = np.indices(grid.shape)
    truth = ((1 + .1 * z) * np.exp(-((x - 14)**2 + (y - 15)**2) / 27.) +
             np.exp(-((x - 32)**2 + (y - 19)**2) / 7.)).astype('f')
    scans = []
    for stride, binning in ((4, 1), (1, 2)):
        train = [[0, 0, i, 8. - i / 12., 0.] for i in range(0, 32, stride) if i % 7]
        d = P.Detector(train, (3, 56))
        op = P.Projector(ac, g, grid, d, device=device, xy_bin=binning, fourier_groups=list(range(len(train))))
        obs = P.Projector(ac, g, grid, d, device=device).forward(truth)
        w = np.ones_like(obs)
        obs[:, :, :2] = np.nan
        w[:, :, :2] = 0
        scans.append(P.JointScan(op, obs, w, .5))
    ref = P.joint_reconstruct(scans, iterations=4, ridge=.1, ramp_limit=12.)["volume"]
    patches = [[2, 0, 0], [2, 1, 8], [3, 2, 10]]
    model = P.fit_backprojection(scans, ref, patches, side=32, updates=2)
    assert model == P.fit_backprojection(scans, ref, patches, side=32, updates=2)
    pred = P.joint_backproject(scans, **model)
    assert np.isfinite(pred).all()
    test = P.Detector([[0, 0, i, 9. - i / 12., 0.] for i in range(0, 32, 7)], (1, 56))
    op = P.Projector(ac, g, grid, test, device=device)
    measured = op.forward(truth)
    assert np.linalg.norm(op.forward(pred) - measured) < np.linalg.norm(measured)
    for bad in ([], [[2, 0, 11]], [[5, 0, 0]]):
        with pytest.raises(ValueError):
            P.fit_backprojection(scans, ref, bad, side=32)
    for bad in ([[1.]], [[-1.] * len(s.values) for s in scans]):
        with pytest.raises(ValueError, match="view weights"):
            P.joint_backproject(scans, view_weights=bad)


@pytest.mark.parametrize("device", tomo.devices())
def test_preconditioned_cgls_matches_dense_weighted_solution(device):
    ac = acquisition(2, 6, 12)
    g = dict(scans=[dict(axis=2.6)])
    grid = P.Grid((2, 4, 5), (-2., 1.5, 0.), spacing=(1., -1., 1.))
    d = P.Detector([[0, 0, i, 0, 0] for i in range(12)], (2, 6))
    rng = np.random.default_rng(17)
    n = int(np.prod(grid.shape))
    op = P.Projector(ac, g, grid, d, device="cpu")
    matrix = explicit_matrix(op, grid.shape)
    y = rng.normal(size=d.shape).astype('f')
    weights = rng.uniform(.5, 1., d.shape).astype('f')
    weights[::3] = 0
    weighted = matrix.astype('d').T * weights.ravel()
    solution = np.linalg.solve(weighted @ matrix + 2 * np.eye(n), weighted @ y.ravel())
    y[weights == 0] = np.nan

    def solve(limit, steps):
        return P.refine(ac, g, grid, d, y, weights=weights, bounds={}, cycles=0, iterations=steps,
                        ridge=2., ramp_limit=limit, device=device)["volume"].ravel()

    with pytest.raises(ValueError, match="ramp_limit"):
        solve(.5, 1)
    assert not np.allclose(solve(1, 1), solve(4, 1))
    np.testing.assert_allclose(solve(4, 40), solution, atol=2e-6)


@pytest.mark.parametrize("device", tomo.devices())
def test_projector_xy_bin_uses_block_centres_and_exact_mean_transpose(device):
    rng = np.random.default_rng(6396)
    shape = (4, 9, 12)
    a = acquisition(6, 9, 7)
    g = dict(scans=[dict(axis=4.1)])
    d = P.Detector([[0, 0, i, 1, 0] for i in range(7)], (3, 9), samples=(2, 1, 1))
    grid = P.Grid(shape, (-3., 2., 0.), spacing=(.5, -.4, 1.))
    coarse = P.Grid((4, 3, 4), (-2.5, 1.6, 0.), spacing=(1.5, -1.2, 1.))
    plan = P.Projector(a, g, grid, d, device=device, xy_bin=3)
    direct = P.Projector(a, g, coarse, d, device=device)
    x = rng.normal(size=shape).astype("f")
    mean = x.reshape(4, 3, 3, 4, 3).mean((2, 4), dtype="d").astype("f")
    y = rng.normal(size=d.shape).astype("f")
    expected = direct.adjoint(y).repeat(3, axis=1).repeat(3, axis=2) / 9
    np.testing.assert_allclose(plan.adjoint(y), expected, atol=2e-6)
    for actual, reference in zip(plan.predict(x), direct.predict(mean)):
        np.testing.assert_allclose(actual, reference, atol=2e-6)
    assert np.vdot(plan.forward(x), y) == pytest.approx(np.vdot(x, plan.adjoint(y)), abs=2e-5)
    full = P.Projector(a, g, grid, d, device=device)
    scans = [P.JointScan(op, op.forward(x)) for op in (full, plan)]
    np.testing.assert_array_equal(P.joint_reconstruct(scans, initial_volume=x)["volume"], x)
    for invalid in (-1, 0, 2, 9):
        with pytest.raises(ValueError, match="xy_bin"):
            P.Projector(a, g, grid, d, device=device, xy_bin=invalid)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("gram_steps", [0, 6])
def test_joint_helix_different_pitches_match_stacked_least_squares(device, gram_steps):
    rng = np.random.default_rng(4201)
    shape = (2, 4, 5)
    prior = rng.normal(size=shape).astype('f')
    n = prior.size
    blocks, matrices = [], []
    for pitch, frames, width in [(1., 5, 7), (8.139 / 2.396, 17, 4)]:
        ac = acquisition(6, width, frames)
        ac["pixel_um"] *= pitch
        ac["scans"][0]["stretches"][0]["rows"] = -.65 * np.arange(frames) / (frames * pitch)
        geometry = dict(scans=[dict(axis=(width - 1) / 2)], row_time=.001)
        grid = P.Grid(shape, (-2 / pitch, 1.5 / pitch, 2.), spacing=(1 / pitch, -1 / pitch, 1 / pitch),
                      length_unit=pitch)
        detector = P.Detector([[0, 0, i, 2, 0] for i in range(frames)], (2 if pitch == 1 else 1, width),
                              samples=(1, 1 if pitch == 1 else 3, 1))
        plan = P.Projector(ac, geometry, grid, detector, device=device)
        matrices.append(explicit_matrix(P.Projector(ac, geometry, grid, detector, device="cpu"), shape))
        y = rng.normal(size=detector.shape).astype("f")
        blocks.append(P.JointScan(plan, y))
    weights = rng.uniform(.2, 1., blocks[1].values.shape).astype('f')
    weights[::3] = 0
    blocks[1] = blocks[1]._replace(weights=weights)
    blocks[1].values[::3] = np.nan
    matrix = np.vstack(matrices).astype('d')
    y = np.concatenate([np.nan_to_num(b.values.ravel()) for b in blocks])
    for gain in [.5, 2.]:
        blocks[0] = blocks[0]._replace(weight=gain)
        w = np.r_[np.full(blocks[0].values.size, gain), weights.ravel()]
        lhs = matrix.T * w
        expected = np.linalg.solve(lhs @ matrix + 4 * np.eye(n), lhs @ y + 4 * prior.ravel())
        result = P.joint_reconstruct(blocks, initial_volume=prior, iterations=55, ridge=4., ramp_limit=3.,
                                     gram_steps=gram_steps)
        np.testing.assert_allclose(result["volume"].ravel(), expected, atol=3e-6, rtol=2e-5)
        err = np.square(matrix @ expected - y)
        assert result["training_rms"] == pytest.approx(np.sqrt(np.average(err, weights=w)), abs=2e-6)
        k = blocks[0].values.size
        by_scan = [np.sqrt(np.average(err[i], weights=w[i])) for i in (slice(k), slice(k, None))]
        np.testing.assert_allclose(result["scan_rms"], by_scan, atol=2e-6)


@pytest.mark.parametrize("tiles", [(1, 1), (2, 3)])
def test_joint_gram_binned_fourier_slab(tiles):
    ac = acquisition(12, 48, 24)
    ac["scans"][0]["stretches"][0]["rows"] = -.08 * np.arange(24)
    geo = dict(scans=[dict(axis=23.5)], row_time=.001, divergence=.0001)
    grid = P.Grid((5, 18, 30), (-15., 9., 2.), spacing=(1., -1., 1.))
    d = P.Detector([[0, 0, i, 3, 0] for i in range(24)], (5, 48), samples=(2, 2, 1))
    rng = np.random.default_rng(6200)
    data = rng.normal(size=d.shape).astype("f")
    weights = rng.uniform(.2, 2., size=d.shape).astype("f")
    weights[:, :, 23:26] = 0
    reference = None
    for device in tomo.devices():
        scans = []
        for b in [1, 3]:
            plan = P.Projector(ac, geo, grid, d, device=device, xy_bin=b, fourier_groups=list(range(24)))
            scans.append(P.JointScan(plan, data, weights, 1./b))

        def solve(n):
            return P.joint_reconstruct(scans, iterations=2, ridge=.03, ramp_limit=16, gram_steps=n,
                                       gram_tiles=tiles)["volume"]

        plain = solve(0)
        np.testing.assert_array_equal(plain, solve(1))
        accelerated = solve(6)
        assert not np.allclose(plain, accelerated)
        if reference is None:
            reference = accelerated
        else:
            np.testing.assert_allclose(accelerated, reference, rtol=3.e-5, atol=2.e-5)
        if tiles == (1, 1):
            for invalid in [(0, 1), (2, 31)]:
                with pytest.raises(ValueError, match="Gram"):
                    P.joint_reconstruct(scans, gram_steps=5, gram_tiles=invalid)


@pytest.mark.parametrize("device", tomo.devices())
def test_joint_weight_staging_preserves_samples_in_multiple_chunks(device):
    # The last active ray is in the tail after the first 1,048,576 samples.
    # Both active rays have unit path length through the same voxel.
    a = acquisition(3, 1025, 16)
    d = P.Detector([[0, 0, 0, 1, 0]] * 1024, (1, 1025))
    grid = P.Grid((1, 1, 1), (0., 0., 1.))
    plan = P.Projector(a, dict(scans=[dict(axis=512.)]), grid, d, device=device)
    y = np.full(d.shape, np.nan, dtype="f")
    w = np.zeros_like(y)
    y[[0, -1], 0, 512] = [1, 5]
    w[[0, -1], 0, 512] = [3, 1]
    scans = [P.JointScan(plan, y, w, weight=2.)]
    result = P.joint_reconstruct(scans, iterations=1)
    assert result["volume"].item() == pytest.approx(2.)
    assert result["training_rms"] == pytest.approx(np.sqrt(3.))
    factors = np.linspace(.5, 3., len(y), dtype="f")
    v = P.joint_backproject(scans, view_weights=[factors.tolist()])
    assert v.item() == pytest.approx(33.)
    factors[0] = 0
    y[0, 0, 512] = np.nan
    assert P.joint_backproject(scans, view_weights=[factors.tolist()]).item() == pytest.approx(30.)
    for bad in (-1., np.inf, np.nan):
        w[0, 0, 512] = bad
        with pytest.raises(ValueError):
            P.joint_backproject(scans, view_weights=[factors.tolist()])
    w[0, 0, 512] = 1.e-30
    factors[0] = 1.e-30
    with pytest.raises(ValueError):
        P.joint_backproject(scans, view_weights=[factors.tolist()])


@pytest.mark.parametrize("device", tomo.devices())
def test_joint_single_scan_and_validation(device):
    a = acquisition(3, 8, 12)
    g = dict(scans=[dict(axis=3.5)])
    d = P.Detector([[0, 0, i, 0, 0] for i in range(12)], (3, 8))
    grid = P.Grid((3, 4, 5), (-2., -1.5, 0.))
    x = np.random.default_rng(227).random(grid.shape, dtype="f")
    plan = P.Projector(a, g, grid, d, device=device)
    b = P.JointScan(plan, plan.forward(x))
    ref = P.refine(a, g, grid, d, b.values, bounds={}, cycles=0, iterations=4, device=device)
    np.testing.assert_array_equal(P.joint_reconstruct([b], iterations=4)["volume"], ref["volume"])
    np.testing.assert_array_equal(P.joint_reconstruct([b, b], initial_volume=x)["volume"], x)
    alt = P.Grid((3, 5, 4), (-2., -1.5, 0.))
    bad_plan = P.Projector(a, g, alt, d, device=device)
    for invalid in (b._replace(plan=bad_plan), b._replace(values=b.values[:1]),
                    b._replace(weights=b.values[:1]), b._replace(values=b.values * np.nan),
                    b._replace(weights=np.zeros_like(b.values)), b._replace(weights=-np.ones_like(b.values)),
                    b._replace(weight=float('inf')), b._replace(weight=-1), b._replace(weight=0),
                    b._replace(weight=1.e-100), b._replace(weight=1.e100)):
        with pytest.raises(ValueError):
            P.joint_reconstruct([b, invalid])
        with pytest.raises(ValueError):
            P.joint_backproject([b, invalid])
    with pytest.raises(ValueError):
        P.joint_reconstruct([])
    for wrong in (dict(iterations=0), dict(ridge=-1), dict(ramp_limit=.2),
                  dict(initial_volume=x[:1]), dict(initial_volume=x * np.nan)):
        with pytest.raises(ValueError):
            P.joint_reconstruct([b], **wrong)


@pytest.mark.parametrize("device", tomo.devices())
def test_initial_volume_solves_for_a_correction_and_predicts_the_sum(device):
    ac = acquisition(3, 8, 16)
    g = dict(scans=[dict(axis=3.4)])
    grid = P.Grid((3, 5, 6), (-2.5, 2., 0.), spacing=(1., -1., 1.))
    train = P.Detector([[0, 0, i, 0, 0] for i in range(12)], (3, 8))
    test = P.Detector([[0, 0, 14, 0, 0]], (3, 8))
    op = P.Projector(ac, g, grid, train, device=device)
    rng = np.random.default_rng(73)
    base = rng.random(grid.shape, dtype="f")
    data = op.forward(base)
    args = dict(bounds={}, cycles=0, iterations=4, ramp_limit=3., ridge=.8, device=device, held_out=test)

    def solve(y, start):
        return P.refine(ac, g, grid, train, y, initial_volume=start, **args)

    np.testing.assert_array_equal(solve(data, base)["volume"], base)
    y = data + rng.normal(0., .05, train.shape).astype("f")
    correction = solve(y - data, None)["volume"]
    result = solve(y, base)
    np.testing.assert_array_equal(result["volume"], base + correction)
    held = P.Projector(ac, g, grid, test, device=device)
    np.testing.assert_array_equal(result["prediction"], held.forward(base + correction))
    with pytest.raises(ValueError, match="initial volume"):
        solve(y, base[:, :, :-1])
    base[1, 1, 1] = np.nan
    with pytest.raises(ValueError, match="finite initial volume"):
        solve(y, base)


@pytest.mark.parametrize("device", tomo.devices())
def test_fixed_volume_geometry_match_preserves_data_and_predicts_unseen_rays(device):
    ac = acquisition(9, 34, 64)
    truth = dict(scans=[dict(axis=16.37)])
    start = dict(scans=[dict(axis=16.12)])
    grid = P.Grid((9, 23, 27), (-13., 11., 0.), spacing=(1., -1., 1.))
    z, y, x = np.indices(grid.shape)
    volume = np.exp(-((x-9)**2 + (y-13)**2 + (z-5)**2)/18).astype('f')
    original = volume.copy()
    train, held = [P.Detector([[0, 0, i, 1, 0] for i in indices], (7, 34),
                              samples=(1, 1, 3), exposure=[.75])
                   for indices in (range(0, 64, 2), range(1, 64, 2))]

    def forecasts(g, d):
        return P.Projector(ac, g, grid, d, device=device).forward(volume)

    data = forecasts(truth, train)
    args = dict(bounds={"scan0.axis": .5}, cycles=1, iterations=0, matching_steps=4, samples=1800,
                initial_volume=volume, held_out=held, device=device, predict_transmission=True)
    fit = P.refine(ac, start, grid, train, data, **args)
    assert fit["samples"] == 1800 and fit["training_rms"] == [] and fit["volume"] is None
    assert fit["changes"]["scan0.axis"] == pytest.approx(.25, abs=.002)
    np.testing.assert_array_equal(original, volume)
    np.testing.assert_array_equal(fit["initial_prediction"], forecasts(start, held))
    op = P.Projector(ac, fit["geometry"], grid, held, device=device)
    np.testing.assert_array_equal(fit["prediction"], op.forward(volume))
    np.testing.assert_array_equal(fit["transmission"], op.transmission(volume))
    for options in (dict(initial_volume=None), dict(cycles=2), dict(ramp_limit=2.), dict(held_out=train)):
        with pytest.raises(ValueError, match="fixed initial volume|held-out frame"):
            P.refine(ac, start, grid, train, data, **(args | options))


def test_gate_is_integrated_at_encoder_times():
    ac = acquisition(8, 20, 16)
    g = dict(scans=[dict(axis=9.5)])
    grid = P.Grid((8, 20, 20), (-9.5, -9.5, 0))
    x = np.random.default_rng(82).uniform(0, .2, grid.shape).astype('f')
    views = [[0, 0, i, 0, 0] for i in (0, 3, 15)]
    gate = P.Detector(views, (8, 20), samples=(1, 1, 3), exposure=[.9])
    op = P.Projector(ac, g, grid, gate)
    samples = []
    for time in [-.3, 0., .3]:
        shifted = copy.deepcopy(ac)
        shifted["scans"][0]["stretches"][0]["angle_deg"] += time * 360 / 16
        samples.append(P.Projector(shifted, g, grid, P.Detector(views, (8, 20))).forward(x))
    np.testing.assert_allclose(op.forward(x), np.mean(samples, 0), atol=4e-7)
    np.testing.assert_allclose(op.transmission(x), np.mean(np.exp(-np.array(samples)), 0), atol=2e-7)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("device", tomo.devices())
def test_integrated_subrays_match_individual_helical_gates(device, n):
    ac = acquisition(8, 20, 16)
    course = ac["scans"][0]["stretches"][0]
    course["rows"] = .17 * np.arange(16)
    g = dict(scans=[dict(axis=9.5)], row_time=.012, pitch=.001)
    grid = P.Grid((8, 20, 20), (-9.5, -9.5, 0))
    x = np.random.default_rng(881).uniform(0, .12, grid.shape).astype('f')
    # Odd dimensions exercise partial blocks for both 8 and 27 samples.
    views = [[0, 0, i, 1., 2.] for i in (2, 7, 12)]
    gate = P.Detector(views, (5, 13), samples=(n, n, n), exposure=[.9])
    op = P.Projector(ac, g, grid, gate, device=device)
    singles = []
    for j in range(n):
        time = .9 * ((j + .5) / n - .5)
        shifted = copy.deepcopy(ac)
        step = shifted["scans"][0]["stretches"][0]
        step["angle_deg"] += time * 360 / 16
        step["rows"] += time * .17
        d = P.Detector(views, (5, 13), samples=(n, n, 1))
        singles.append(P.Projector(shifted, g, grid, d, device="cpu").predict(x))
    lines, intensity = op.predict(x)
    np.testing.assert_allclose((lines, intensity), np.mean(singles, axis=0), atol=4e-7)
    np.testing.assert_array_equal(lines, op.forward(x))
    np.testing.assert_array_equal(intensity, op.transmission(x))


def test_rolling_shutter_bin_midpoint_and_pixel_aperture():
    ac = acquisition(8, 20, 16)
    g = dict(scans=[dict(axis=9.5)], row_time=.1)
    grid = P.Grid((8, 20, 20), (-9.5, -9.5, 0))
    x = np.random.default_rng(19).uniform(0, .2, grid.shape).astype('f')
    view = [[0, 0, 5, 2.5, 0]]

    def project(detector):
        return P.Projector(ac, g, grid, detector).forward(x)

    mid = project(P.Detector(view, (1, 20)))
    binned = project(P.Detector(view, (1, 20), step=(2, 1)))
    np.testing.assert_array_equal(mid, binned)
    # Four samples of one bin use the two gates of its two photosites.
    full = project(P.Detector([[0, 0, 5, 2, 0]], (2, 20), samples=(2, 1, 1)))
    pair = project(P.Detector(view, (1, 20), step=(2, 1), samples=(4, 1, 1)))
    np.testing.assert_allclose(pair, full.mean(1, keepdims=True), atol=2e-7)


def complex_geometry():
    ac = acquisition()
    ac["scans"][0]["stretches"][0]["rows"] = np.linspace(-1., 1., 64)
    ac["scans"].append(dict(ac["scans"][0], moved_on_stage=True))
    distortion = G.empty_map(16, 44)
    distortion["eu"][4] = .08
    distortion["ev"][2] = -.03
    g = dict(roll=-.0006, pitch=.003, row_time=-.012, divergence=.00015, map=distortion,
             stage=dict(height_once=[.02, .06], axis_twice=[.08, -.02]),
             scans=[dict(axis=21.85), dict(axis=21.31, axis_slope=.002, axial_scale=.003, d=[6.2, -5.1],
                                          column_scale=.001, rotation=[.003, -.002, .004], height=.2)],
             motion=[dict(scan=1, stretch=0, frame=0), dict(scan=1, stretch=0, frame=35, row=.2, column=.1, angle=.001)])
    return ac, g


def test_matched_transpose_with_distortion_motion_and_gates():
    ac, g = complex_geometry()
    g["motion"][1].update(roll=.001, log_magnification=.0004, radial=.13, decenter_x=-.02, decenter_y=.03)
    grid = P.Grid((14, 39, 44), (-21., 18., -1.), spacing=(1., -.9, 1.1), length_unit=.01)
    d = P.Detector([[k, 0, i, .5, .5] for k in range(2) for i in range(0, 64, 5)], (8, 22),
                   step=(2., 2.), samples=(2, 2, 3), exposure=[.82, .63])
    rng = np.random.default_rng(61)
    x, y = (rng.standard_normal(s).astype('f') for s in (grid.shape, d.shape))
    for device in tomo.devices():
        op = P.Projector(ac, g, grid, d, device=device)
        ax, aty = op.forward(x), op.adjoint(y)
        np.testing.assert_array_equal(aty, op.adjoint(y))
        left = np.sum(ax.astype('d') * y)
        right = np.sum(aty.astype('d') * x)
        assert abs(left-right) < 2e-7 * max(1., abs(left), abs(right))
        if device == "cpu":
            expected = ax, aty
        else:
            np.testing.assert_allclose(ax, expected[0], atol=1.e-7)
            np.testing.assert_allclose(aty, expected[1], atol=1.e-7)


@pytest.mark.parametrize("xy_bin", [1, 2])
@pytest.mark.parametrize("taps", [6, 4])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_fourier_matched_transpose_with_tiles_motion_and_gates(xy_bin, taps, bidirectional):
    ac, g = complex_geometry()
    grid = P.Grid((10, 38, 46), (-22., 17., .5), spacing=(1., -.9, 1.1), length_unit=.01)
    frames = [0, 1, 16, 32, 48, 55]
    views = [[tile, 0, i, .5, .5] for tile in range(2) for i in frames]
    d = P.Detector(views, (8, 22), step=(2., 2.), samples=(2, 2, 3), exposure=[.33, .29])
    groups = ([0, 1, 2, 0, 2, 3] if bidirectional else list(range(len(frames)))) * 2
    rng = np.random.default_rng(578)
    x, y = (rng.standard_normal(s).astype('f') for s in (grid.shape, d.shape))
    for device in tomo.devices():
        op = P.Projector(ac, g, grid, d, device=device, xy_bin=xy_bin, fourier_groups=groups,
                         fourier_taps=taps, fourier_bidirectional=bidirectional)
        ax, aty = op.forward(x), op.adjoint(y)
        np.testing.assert_array_equal(aty, op.adjoint(y))
        np.testing.assert_array_equal(ax, op.forward(x))
        lhs, rhs = np.sum(ax.astype('d') * y), np.sum(aty.astype('d') * x)
        assert abs(lhs - rhs) < 3.e-6 * max(1., abs(lhs), abs(rhs))
        if device == "cpu":
            expected = ax, aty
        else:
            np.testing.assert_allclose(ax, expected[0], atol=2.e-7, rtol=1.e-5)
            np.testing.assert_allclose(aty, expected[1], atol=2.e-7, rtol=1.e-5)


@pytest.mark.parametrize("device", tomo.devices())
def test_independent_motion_gradients_match_separate_fits(device):
    ac, g = complex_geometry()
    g["motion"] = [dict(scan=k, stretch=0, frame=i) for k in range(2) for i in (0, 30, 63)]
    grid = P.Grid((13, 26, 26), (-12.5, -12.5, 1.))
    d = P.Detector([[k, 0, i, .5, 4] for k in range(2) for i in range(1, 64, 4)], (8, 36),
                   step=(2., 1.), samples=(2, 1, 3), exposure=[.82, .63])
    a = np.random.default_rng(62).standard_normal(d.shape).astype("f")

    def fit(keys):
        return P.refine(ac, g, grid, d, a, bounds={k: .3 for k in keys}, column_lag=2,
                        samples=1500, cycles=1, iterations=2, matching_steps=1, device=device)

    # These columns of the Jacobian have disjoint support. The first
    # normal equations must give the same update before the line search.
    keys = ["motion.0.column", "motion.4.row"]
    together = fit(keys)
    assert together["steps"][0]["rank"] == 2
    joint_step = together["steps"][0]["fraction"]
    assert joint_step > 0
    for k in keys:
        alone = fit([k])
        step = alone["steps"][0]["fraction"]
        assert step > 0
        assert abs(alone["changes"][k]) > 1.e-5
        assert together["changes"][k] / joint_step == pytest.approx(alone["changes"][k] / step, abs=1.e-11, rel=0.)


@pytest.mark.skipif(not tomo.cuda_available(), reason="CUDA only")
@pytest.mark.parametrize("depth", [1, 5, 6])
def test_coalesced_cuda_paths(depth):
    # Odd plane dimensions, a partial final slab, both major directions,
    # and the exact 45 degree boundary. A prediction-only plan has no
    # transpose workspace. Both layouts must produce the same values.
    ac = acquisition(depth, 177, 32)
    g = dict(scans=[dict(axis=88.04)], roll=.0005, divergence=.00003)
    grid = P.Grid((depth, 131, 159), (-79., -65., 0.))
    d = P.Detector([[0, 0, i, 0, 0] for i in range(32)], (depth, 177))
    rng = np.random.default_rng(195)
    x = rng.normal(size=grid.shape).astype('f')
    y = rng.normal(size=d.shape).astype('f')
    gpu = P.Projector(ac, g, grid, d, device="cuda")
    cpu = P.Projector(ac, g, grid, d, device="cpu")
    direct = gpu.forward(x)
    back = gpu.adjoint(y)
    np.testing.assert_array_equal(gpu.forward(x), direct)
    np.testing.assert_array_equal(gpu.adjoint(y), back)
    np.testing.assert_allclose(back, cpu.adjoint(y), atol=2.e-6)
    np.testing.assert_allclose(direct, cpu.forward(x), atol=2.e-6)


def test_registration_does_not_change_prediction_errors():
    rng = np.random.default_rng(17)
    dots = rng.uniform(0, 64, (90, 2))
    y, x = np.indices((64, 64))

    def image(dy, dx):
        return np.sum([np.exp(-((x-i-dx)**2+(y-j-dy)**2)/8.) for i, j in dots], axis=0).astype('f')

    d = P.Detector([[0, 0, i, 0, 0] for i in range(3)], (64, 64), step=(2., 3.))
    pred = np.repeat(image(0, 0)[None], 3, 0)
    obs = np.stack([image(.14, -.23), image(1.1, -1.7), np.zeros_like(pred[0])])
    for device in tomo.devices():
        r = P.score(d, pred, obs, margin=8, device=device)
        assert r["rms"] == pytest.approx(np.mean((pred-obs)**2)**.5)
        assert r["bias"] == pytest.approx(np.mean(pred-obs))
        assert r["accepted"].tolist() == [True, True, False]
        np.testing.assert_allclose(r["shifts"][:2], [[.28, -.69], [2.2, -5.1]], atol=2e-4)


def test_pooled_shift_from_complementary_windows():
    # No individual image has a unique 2D peak. Combine orthogonal features
    # and blank windows across a batch boundary, with unequal detector steps.
    y, x = np.indices((28, 56))
    d = P.Detector([[0, 0, i, 0, 0] for i in range(513)], y.shape, step=(2., 3.))
    pred, obs = np.zeros((2, *d.shape), dtype="f")
    pred[0], obs[0] = np.cos(.34*y), np.cos(.34*(y-.125))
    pred[-1], obs[-1] = np.sin(.41*x), np.sin(.41*(x+.1))
    baseline = P.score(d, pred, obs)
    assert "correlation_terms" not in baseline
    for device in tomo.devices():
        s = P.score(d, pred, obs, pooled=True, device=device)
        assert s["rms"] == baseline["rms"]
        t = s["correlation_terms"]
        assert np.isnan(P.pooled_shift(t[:-1])).all()
        assert np.isnan(P.pooled_shift(t[1:])).all()
        np.testing.assert_allclose(P.pooled_shift(t), [.25, -.3], atol=.001)
        reverse = P.score(d, obs, pred, pooled=True, device=device)["correlation_terms"]
        np.testing.assert_allclose(P.pooled_shift([t, reverse]), [[.25, -.3], [-.25, .3]], atol=.001)

    small = P.Detector([[0, 0, 0, 0, 0]], (8, 10))
    a = np.zeros(small.shape, dtype="f")
    with pytest.raises(ValueError, match="9 by 9"):
        P.score(small, a, a, pooled=True)
    with pytest.raises(ValueError, match="correlation terms"):
        P.pooled_shift(np.zeros((2, 4)))


def test_invalid_geometry_and_leakage_are_rejected():
    ac, g = complex_geometry()
    grid = P.Grid((16, 44, 44), (-21., -21., 0.))
    train = P.Detector([[0, 0, 8, 0, 0]], (8, 44))
    y = np.ones(train.shape, 'f')
    with pytest.raises(ValueError, match="held-out frame"):
        P.refine(ac, g, grid, train, y, bounds={"pitch": .01}, held_out=P.Detector([[0, 0, 8, 8, 0]], (8, 44)))
    for name in ("scan0.d0", "scan0.tilt_x", "scan0.column_scale", "scan1.height_once_cos", "map.eu.i1j0", "typo"):
        with pytest.raises(ValueError, match="unknown or fixed"):
            P.refine(ac, g, grid, train, y, bounds={name: .01})
    with pytest.raises(ValueError, match="weight"):
        P.refine(ac, g, grid, train, y, bounds={"pitch": .01}, weights=-y)
    with pytest.raises(ValueError, match="outside detector"):
        P.Projector(ac, g, grid, P.Detector([[0, 0, 8, 1, 1]], (16, 44)))
    with pytest.raises(ValueError, match="frame outside"):
        P.rays(ac, g, [[0, 0, 64, 0, 0]])
    with pytest.raises(ValueError, match="motion knots"):
        P.Projector(ac, dict(g, motion=g["motion"]*2), grid, train)
    with pytest.raises(ValueError, match="numeric row_time"):
        P.Projector(ac, dict(g, row_time="0.0001"), grid, train)
    g["scans"][1]["rotation"] = [0., .01]
    with pytest.raises(ValueError, match="dimensions for rotation"):
        P.Projector(ac, g, grid, train)


@pytest.mark.parametrize("device", tomo.devices())
def test_matching_can_use_native_training_rows_but_no_held_out_exposures(device):
    ac = acquisition(6, 16, 32)
    grid = P.Grid((6, 16, 16), (-7.5, -7.5, 0.))
    g = dict(scans=[dict(axis=7.5)])
    x = np.random.default_rng(12).uniform(0, .15, grid.shape).astype('f')
    # Fit the volume on binned data and the geometry using single rows
    # from other training exposures. The last exposure is never used.
    train = P.Detector([[0, 0, i, .5, .5] for i in range(0, 30, 2)], (3, 8), step=(2, 2))
    native = P.Detector([[0, 0, i, 2, 0] for i in range(1, 31, 2)], (1, 16),
                        samples=(1, 1, 3), exposure=[.8])
    held = P.Detector([[0, 0, 31, 0, 0]], (6, 16))
    y = P.Projector(ac, g, grid, train, device=device).forward(x)
    values = P.Projector(ac, g, grid, native, device=device).forward(x)
    weights = np.ones_like(values)
    weights[0] = 0
    values[0] = np.nan

    def fit(matching):
        return P.refine(ac, dict(scans=[dict(axis=7.8)]), grid, train, y, bounds={"scan0.axis": .5},
                        iterations=5, cycles=1, matching=matching, held_out=held, device=device)

    result = fit(P.Measurements(native, values, weights))
    assert result["samples"] == 14 * 16
    assert result["steps"][0]["rank"] == 1
    baseline = fit(None)
    np.testing.assert_array_equal(baseline["initial_prediction"], result["initial_prediction"])
    assert baseline["training_rms"][0] == result["training_rms"][0]
    with pytest.raises(ValueError, match="matching data shape"):
        fit(P.Measurements(native, y))
    with pytest.raises(ValueError, match="matching weight shape"):
        fit(P.Measurements(native, values, y))
    with pytest.raises(ValueError, match="held-out frame"):
        fit(P.Measurements(P.Detector([[0, 0, 31, 5, 8]], (1, 8)), np.ones((1, 1, 8), 'f')))


def analytic_data(views):
    """Line integrals of isotropic 3D Gaussians for complex_geometry().

    Carry the Gaussian centres through the two scans in the rotating frame
    and integrate along lines to a common source. No voxel sampling and no
    calls to the forward model.
    """
    from test_geometry_solve import _turned

    tile = views[:, 0, None, None]
    row, col = np.mgrid[:16, :44]
    t = views[:, 2, None, None] - .012*(row-7.5)
    drift = tile*np.clip(t/35, 0, 1)
    th = np.radians(360*t/64) + .001*drift
    height = 2*t/63 - 1
    sn, cs = np.sin(th), np.cos(th)
    axis = 21.85 + tile*(-.54 + .002*height) + .08*np.cos(2*th) - .02*np.sin(2*th) + .1*drift
    lift = .2*tile + (1.+tile*.003)*height + .02*cs + .06*sn + .2*drift
    u, w = (col-22.)/22., (row-7.5)/8.
    X, Y = col + .08*u*u, row - .03*u*w
    scale = 1.+.001*tile
    x = (X-axis+.0006*(Y-7.5))*scale
    z = Y-lift-.0006*x/scale
    dx = .00015*((21.5-axis)*scale-x)
    dz = -.003 + .00015*(7.5-.0006*(21.5-axis)-lift-z)
    rng = np.random.default_rng(217)
    centres = rng.uniform(-1, 1, (24, 3))*[10, 10, 4] + [0, 0, 7.5]
    sigma = rng.uniform(1., 1.85, len(centres))
    amplitude = rng.uniform(.01, .07, len(centres))
    out = 0.
    for centre, s, rho in zip(centres, sigma, amplitude):
        moved = _turned([.003, -.002, .004]) @ centre + [6.2, -5.1, 0]
        a, b, h = centre[:, None, None, None] + tile*(moved-centre)[:, None, None, None]
        ax, depth, az = cs*a+sn*b-x, -sn*a+cs*b, h-z
        distance2 = ax**2 + depth**2 + az**2 - (ax*dx+depth+az*dz)**2/(1+dx**2+dz**2)
        out += np.sqrt(2*np.pi)*s*rho*np.exp(-distance2/(2*s*s))
    return np.float32(out)


def ray_errors(ac, true, fitted, views):
    targets = np.concatenate([views+[0, 0, 0, i, j] for i in (2, 7.5, 13) for j in (6, 15, 26, 37)])
    p, d = P.rays(ac, true, targets).transpose(1, 0, 2)
    q, v = P.rays(ac, fitted, targets).transpose(1, 0, 2)
    delta = np.concatenate([p + d*t - q for t in (-12, 0, 12)])
    v = np.tile(v, (3, 1))
    delta -= v*(delta*v).sum(1)[:, None]/(v*v).sum(1)[:, None]
    return np.linalg.norm(delta, axis=1)


def test_alternating_fit_on_unseen_analytic_projections():
    ac, true = complex_geometry()
    grid = P.Grid((18, 44, 44), (-21.5, -21.5, -1.))
    views = np.array([[k, 0, i, 0, 0] for k in range(2) for i in range(64)])
    test = views[:, 2] % 7 == 3
    train, held = (P.Detector(views[m], (16, 44)) for m in (~test, test))
    observations = analytic_data(views)
    start = copy.deepcopy(true)
    start["scans"][0]["axis"] += .41
    start["scans"][1].update(axis=20.98, d=[6., -5.], rotation=[0., 0., 0.], column_scale=0.)
    start["stage"]["axis_twice"] = [0., 0.]
    start.update(row_time=0., pitch=0., roll=0., divergence=0., map=G.empty_map(16, 44))
    start["motion"][1].update(row=0., column=0., angle=0.)
    bounds = {"scan0.axis": .7, "scan1.axis": .65, "stage.axis_twice_cos": .2, "stage.axis_twice_sin": .1,
              "row_time": .02, "pitch": .006, "roll": .003, "divergence": .0003, "map.eu.i2j0": .12,
              "map.ev.i1j1": .08, "scan1.d0": .3, "scan1.d1": .2, "scan1.column_scale": .003,
              "scan1.spin": .006, "scan1.tilt_x": .005, "scan1.tilt_y": .005,
              "motion.1.column": .2, "motion.1.row": .3, "motion.1.angle": .002}
    for device in tomo.devices():
        result = P.refine(ac, start, grid, train, observations[~test], bounds=bounds, held_out=held,
                          cycles=5, iterations=10, matching_steps=2, samples=16000, device=device)
        assert result["steps"][-1]["rank"] == len(bounds)
        for key, bound in bounds.items():
            assert abs(result["changes"][key]) <= bound
        # The final predictions must be reproducible from only the returned geometry and volume.
        op = P.Projector(ac, result["geometry"], grid, held, device=device)
        np.testing.assert_array_equal(op.forward(result["volume"]), result["prediction"])
        initial, final = (P.score(held, result[k], observations[test])["rms"] for k in ("initial_prediction", "prediction"))
        assert final < .4 * initial
        before = ray_errors(ac, true, start, views[test])
        after = ray_errors(ac, true, result["geometry"], views[test])
        assert np.sqrt(np.mean(before**2)) > .4
        assert np.sqrt(np.mean(after**2)) < .06 and np.percentile(after, 95) < .1
        if device == "cpu":
            reference = result
        else:
            np.testing.assert_allclose(result["prediction"], reference["prediction"], atol=2e-5)


def test_masked_measurements_cannot_change_fit_and_bounds_are_cumulative():
    ac = acquisition()
    grid = P.Grid((16, 44, 44), (-21.5, -21.5, 0.))
    views = [[0, 0, i, 0, 0] for i in range(64) if i != 47]
    train, held = P.Detector(views, (16, 44)), P.Detector([[0, 0, 47, 0, 0]], (16, 44))
    x = np.zeros(grid.shape, 'f')
    x[4:9, 13:25, 18:23] = .1
    y = P.Projector(ac, dict(scans=[dict(axis=21.5)]), grid, train).forward(x)
    weights = np.ones_like(y)
    weights[:, :, 3::7] = 0
    weights[:, 0] = .25

    def fit(fill):
        return P.refine(ac, dict(scans=[dict(axis=22.)]), grid, train, np.where(weights, y, np.float32(fill)),
                        weights=weights, bounds={"scan0.axis": .1}, held_out=held, cycles=2, iterations=5,
                        samples=1024, ridge=.01, huber=.05)

    r, other = fit(np.nan), fit(1.e6)
    assert r["changes"]["scan0.axis"] == pytest.approx(-.1)
    assert r["changes"] == other["changes"]
    np.testing.assert_array_equal(r["volume"], other["volume"])
    np.testing.assert_array_equal(r["prediction"], other["prediction"])


def test_column_differences_respect_windows_and_missing_pixels():
    ac, true = complex_geometry()
    grid = P.Grid((18, 44, 44), (-21.5, -21.5, -1.))
    views = np.array([[k, 0, i, 0, 0] for k in range(2) for i in range(0, 64, 2)])
    held = views[:, 2] % 10 == 0
    train, test = (P.Detector(views[m], (16, 44)) for m in (~held, held))
    obs = analytic_data(views)
    x = obs[~held].copy()
    weights = np.ones_like(x)
    weights[:, ::3, ::4] = 0
    x[weights == 0] = np.nan
    start = copy.deepcopy(true)
    start["scans"][0]["axis"] += .42

    def solve(w, lag, device="cpu"):
        return P.refine(ac, start, grid, train, x, weights=w, bounds={"scan0.axis": .6},
                        held_out=test, iterations=8, cycles=2, samples=x.size,
                        column_lag=lag, device=device)

    with pytest.raises(ValueError, match="column_lag"):
        solve(weights, 44)
    disjoint = weights.copy()
    disjoint[:, :, 1::2] = 0
    with pytest.raises(ValueError, match="no positive-weight pairs"):
        solve(disjoint, 1)
    for device in tomo.devices():
        fit = solve(weights, 3, device)
        assert fit["samples"] == np.count_nonzero(weights[:, :, :-3] * weights[:, :, 3:])
        before, after = (P.score(test, fit[key], obs[held])["rms"] for key in ("initial_prediction", "prediction"))
        assert after < before
        assert fit["changes"]["scan0.axis"] == pytest.approx(-.42, abs=.1)
