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
