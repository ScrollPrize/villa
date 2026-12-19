"""Opposed predictions on a moving helix, without access to target data."""
import numpy as np
import pytest

import vc_tomography as tomo
from vc_tomography import projector as P
from test_gaussians import analytic
from test_projector import acquisition


def helix(turn=128, rise=16., sign=1):
    acq = acquisition(64, 64, turn)
    course = acq["scans"][0]["stretches"][0]
    course.update(angle_deg=sign*np.arange(turn)*360./turn, rows=np.arange(turn)*rise/turn)
    geometry = dict(scans=[dict(axis=31.5)], row_time=0., divergence=0.)
    frames = np.array([9, 13, 23])
    views = np.c_[np.zeros((3, 2)), frames, np.full(3, 20), np.full(3, 24)]
    target = P.Detector(views, (8, 16))
    source = P.Detector(views+[0, 0, turn//2, 2, -8], (20, 32))
    return acq, geometry, target, source


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("sign", [1, -1])
def test_predict_opposed_moves_eight_rows_and_reverses_columns(device, sign):
    acq, g, target, source = helix(sign=sign)
    x = np.random.default_rng(112).normal(size=(3, 9, 20, 32)).astype("f")
    out = P.predict_opposed(acq, g, target, source, x, tile=(7, 5), device=device)
    # Row 20 of the target has the height of row 28 in the opposed shot.
    np.testing.assert_allclose(out["prediction"], x[:, 4, 6:14, 23:7:-1], atol=3.e-6, rtol=0.)
    for key in ("angle_error", "position_error", "slope_error"):
        assert out[key] < 1.e-9
    # Even if the two beams cross at the correct height they may diverge.
    tilted = P.predict_opposed(acq, dict(g, pitch=.001), target, source, x, device=device)
    assert tilted["slope_error"] == pytest.approx(.002, rel=1.e-6)


@pytest.mark.parametrize("device", tomo.devices())
def test_fractional_opposing_angle_shutter_and_encoder_motion(device):
    acq, g, target, source = helix(255, 15.4)
    course = acq["scans"][0]["stretches"][0]
    course["angle_deg"] += .012*np.cos(np.arange(255)/45.)
    course["rows"] += .06*np.sin(np.arange(255)/23.)
    g.update(row_time=-.004, roll=.0017, stage=dict(axis_twice=[.17, -.04], height_once=[.04, .13]))
    g["scans"][0]["axis"] += .2
    grid = P.Grid((45, 64, 64), (-31.5, -31.5, 0.))
    components = np.array([[.13, 27., 32., 22., 2.8, .4, 3., -.22, .5, 3.2],
                           [.07, 38., 34., 26., 2.6, .12, 3., .18, .05, 2.6]])
    views = np.repeat(source.views, 9, axis=0)
    views[:, 2] += np.tile(np.arange(-4, 5), 3)
    d = P.Detector(views, (20, 32))
    x = analytic(acq, g, grid, d, components).reshape(3, 9, 20, 32).astype("f")
    wanted = analytic(acq, g, grid, target, components)
    out = P.predict_opposed(acq, g, target, source, x, device=device)
    assert np.linalg.norm(out["prediction"]-wanted) < .01*np.linalg.norm(wanted)
    assert out["position_error"] < .001
    assert out["angle_error"] < .001
    with pytest.raises(ValueError, match="smaller tiles"):
        P.predict_opposed(acq, g, target, source, x, position_tolerance=0., device=device)


def test_opposed_validates_sampling_support_and_exposure_roles():
    acq, g, target, source = helix()
    data = np.ones((3, 9, 20, 32), "f")

    def run(v=source, x=data, **kwargs):
        return P.predict_opposed(acq, g, target, v, x, device="cpu", **kwargs)

    def change(index, frame):
        views = source.views
        views[index, 2] = frame
        return P.Detector(views, (20, 32))

    with pytest.raises(ValueError, match="reused"):
        run(change(0, 25))  # source window 0 contains target frame 23 of window 2
    with pytest.raises(ValueError, match="outside stretch"):
        run(change(0, 1))
    with pytest.raises(ValueError, match="opposing"):
        run(change(0, 31))
    with pytest.raises(ValueError, match="odd stack"):
        run(x=data[:, :-1].copy())
    with pytest.raises(ValueError, match="shaped"):
        run(x=data[0])
    with pytest.raises(ValueError, match="Lanczos3"):
        run(P.Detector(source.views+[0, 0, 0, 5, 0], (20, 32)))
    with pytest.raises(ValueError, match="unbinned"):
        run(P.Detector(source.views, (20, 32), samples=(2, 1, 1)))
    with pytest.raises(ValueError, match="tile size"):
        run(tile=(16, 0))
    data[1, 4, 9, 18] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        run()


def test_opposed_rejects_overlap_across_unordered_windows():
    acq, g, target, source = helix()
    # The last source window reaches the first target at its upper endpoint.
    # Both are in different rows and the target exposures are out of order.
    t = P.Detector(target.views[[2, 0, 1]], (8, 16))
    views = source.views
    views[2, 2] = t.views[0, 2]-4
    s = P.Detector(views, (20, 32))
    with pytest.raises(ValueError, match="reused"):
        P.predict_opposed(acq, g, t, s, np.ones((3, 9, 20, 32), "f"))


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("rows,cols", [(15, 41), (16, 42)])
def test_opposed_spectrum_against_independent_windowed_fft(device, rows, cols):
    rng = np.random.default_rng(rows*100 + cols)
    # The last pair falls in a different batch.
    obs = rng.normal(1., .04, (129, rows, cols)).astype("f")
    aligned = np.roll(obs, 1, axis=-1) + rng.normal(0., .01, obs.shape).astype("f")
    win = np.outer(np.hanning(rows), np.hanning(cols))

    def spectra(x):
        mean = np.sum(win*x, axis=(1, 2))/np.sum(win)
        return np.fft.rfft2(win*(x-mean[:, None, None]))

    a, b = spectra(obs), spectra(aligned)
    cross = (a*b.conj()).sum(0)
    pa, pb = (np.sum(abs(t)**2, axis=0) for t in (a, b))
    u, v = np.meshgrid(np.fft.rfftfreq(cols), np.fft.fftfreq(rows))
    keep = (u > 0) & (u < .5) & (abs(cross) >= .2*np.sqrt(pa*pb)) & (np.hypot(u, v) <= .56)
    expected = np.column_stack([t[keep] for t in (u, v, cross.real, cross.imag, pa, pb)])
    got = P.opposed_bins(obs, aligned, frequency=(0., .56), device=device)
    np.testing.assert_allclose(got[:, :2], expected[:, :2], rtol=1.e-14, atol=0.)
    np.testing.assert_allclose(got[:, 2:], expected[:, 2:], rtol=2.e-6, atol=2.e-6)
    with pytest.raises(ValueError, match="matching"):
        P.opposed_bins(obs, aligned[1:], device=device)
    with pytest.raises(ValueError, match="frequency band"):
        P.opposed_bins(obs, aligned, min_coherence=1.01, device=device)
    obs[0, 5, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        P.opposed_bins(obs, aligned, device=device)


@pytest.mark.parametrize("device", tomo.devices())
def test_fit_stage_from_opposed_gaussian_measurements(device):
    acq, original, _, _ = helix(256)
    truth = dict(original, stage=dict(axis_twice=[.13, -.09], height_once=[-.08, .11]))
    frames = np.arange(6, 120, 6)
    views = np.c_[frames*0, frames*0, frames, frames*0+20, frames*0+16]
    target = P.Detector(views, (24, 32))
    source = P.Detector(views+[0, 0, 128, 2, -8], (36, 48))
    stack = np.repeat(source.views, 9, axis=0)
    stack[:, 2] += np.tile(np.arange(-4, 5), len(frames))
    grid = P.Grid((64, 64, 64), (-31.5, -31.5, 0.))
    features = np.array([[.16, 24., 31., 27., 1.3, .3, 1.4, .2, .4, 1.6],
                         [.13, 34., 28., 31., 1.4, .0, 1.5, -.4, -.2, 1.2],
                         [.08, 35., 36., 25., 1.4, .1, 1.4, 0., .3, 1.8]])

    def measured(d):
        plan = P.Projector(acq, truth, grid, d, device=device)
        return plan.forward_gaussians(features, 0.)

    def aligned(g):
        return P.predict_opposed(acq, g, target, source, data, device=device)["prediction"]

    y = measured(target)
    data = measured(P.Detector(stack, (36, 48))).reshape(len(frames), 9, 36, 48)
    initial = P.score(target, aligned(original), y, margin=2, device=device)
    fit = P.fit_opposed_stage(acq, original, target, source, initial["shifts"], initial["accepted"], limit=.25)
    assert fit["used"] == len(frames) and not fit["at_limit"]
    assert fit["rms_after"] < .1*fit["rms_before"]
    for key in ("axis_twice", "height_once"):
        np.testing.assert_allclose(fit["geometry"]["stage"][key], truth["stage"][key], atol=.005)
    final = P.score(target, aligned(fit["geometry"]), y)
    assert final["rms"] < .05*initial["rms"]


def test_opposed_stage_uses_row_clock_bounds_masks_and_angular_rank():
    acq, g, target, source = helix(128, sign=-1)
    g["row_time"] = -.035
    g["stage"] = dict(axis_twice=[-.1, .04], height_once=[.02, .03])
    course = acq["scans"][0]["stretches"][0]["angle_deg"]
    course += .3*np.sin(np.arange(128)/11.)

    def phase(d):
        v = d.views
        t = v[:, 2] + g["row_time"]*(v[:, 3]+(d.shape[1]-64)*.5)
        return np.deg2rad(np.interp(t, np.arange(128), course))

    a, b = phase(target), phase(source)
    dy = .11*(np.cos(a)-np.cos(b)) - .07*(np.sin(a)-np.sin(b))
    dx = .17*(np.cos(2*a)+np.cos(2*b)) + .09*(np.sin(2*a)+np.sin(2*b))
    shifts = np.c_[dy, dx]
    shifts[1] = np.nan

    def fit(ok=(True, False, True), limit=.25, **kw):
        return P.fit_opposed_stage(acq, g, target, source, shifts, ok, limit=limit, **kw)

    out = fit()
    assert out["used"] == 2 and out["rms_after"] < 1.e-12
    np.testing.assert_allclose(out["geometry"]["stage"]["height_once"], [.13, -.04], atol=1.e-12)
    np.testing.assert_allclose(out["geometry"]["stage"]["axis_twice"], [.07, .13], atol=1.e-12)
    assert g["stage"]["axis_twice"] == [-.1, .04]
    short = fit(limit=.05)
    assert short["at_limit"] and max(map(abs, short["changes"].values())) <= .05
    with pytest.raises(ValueError, match="angular coverage"):
        fit([False, False, True])
    with pytest.raises(ValueError, match="non-finite"):
        fit([True, True, True])
    with pytest.raises(ValueError, match="no accepted"):
        fit([False]*3)
    with pytest.raises(ValueError, match="invalid"):
        fit(huber=0.)
    with pytest.raises(ValueError, match="accepted mask"):
        fit([True, False])
    with pytest.raises(ValueError, match="opposing"):
        P.fit_opposed_stage(acq, g, target, target, shifts, [True, False, True], limit=.25)
