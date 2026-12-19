"""Calibration of a single moving helix from disjoint exposure groups."""
import copy
import numpy as np
import pytest

import vc_tomography as tomo
from vc_tomography import projector as P
from test_projector import complex_geometry, ray_errors
from test_gaussians import analytic


def helix():
    ac, start = complex_geometry()
    ac.update(rows=48, period_s=.02, scans=ac["scans"][:1])
    f = np.arange(96)
    ac["scans"][0]["stretches"][0].update(angle_deg=f*360./64, rows=(f-47.5)*12/64)
    start.update(scans=start["scans"][:1],
                 motion=[dict(scan=0, stretch=0, frame=k, row=0.) for k in (0, 47, 95)])
    start["map"].update(v0=23.5, vs=24.)
    true = copy.deepcopy(start)
    true["scans"][0]["axis"] += .25
    true["motion"][1]["row"] = -.25
    return ac, start, true


def region(ac, true, row, *, integrated=False, bad_validation=None):
    grid = P.Grid((24, 44, 44), (-21.5, -21.5, row-4.))
    g = np.array([[.092, 11.3, 12.2, 8.6, 1.3, .18, 1.1, .15, -.12, .93],
                  [.081, 29.5, 30.9, 14.1, 1.1, .2, 1.46, -.2, .13, 1.18]])
    if row:
        g[:, 2] = 43-g[:, 2]
    seed = g.copy()
    seed[:, 0] *= .85
    seed[:, 1:4] = np.rint(seed[:, 1:4])
    seed[:, 4:] = [1.2, 0, 1.2, 0, 0, 1.2]
    f = np.arange(96)
    masks = [np.isin(f % 6, [0, 2, 5]), f % 3 == 1, f % 12 == 3, f % 12 == 9]
    views = np.array([[0, 0, i, row, 0] for i in f])
    rng = np.random.default_rng(239 + row)
    background = None
    if integrated:
        z, y, x = np.indices(grid.shape)
        background = (.01*np.exp(-((x-21)**2+(y-23)**2+(z-12)**2)/58)).astype("f")

    def observe(i, mask):
        geometry = bad_validation if i == 2 and bad_validation is not None else true
        if integrated:
            d = P.Detector(views[mask], (16, 44), samples=(2, 2, 3), exposure=[.82])
            op = P.Projector(ac, geometry, grid, d, device="cpu")
            y = op.forward(background) + op.forward_gaussians(g, 0.)
        else:
            d = P.Detector(views[mask], (16, 44))
            y = analytic(ac, geometry, grid, d, g)
        y = (y + rng.normal(0, .0005, y.shape)).astype("f")
        w = rng.uniform(.5, 1.5, y.shape).astype("f")
        if i != 3:
            w[::5, :, 15:18] = 0.
            y[w == 0] = np.nan
        return P.Measurements(d, y, w)
    train, match, valid, held = [observe(i, mask) for i, mask in enumerate(masks)]
    return P.GaussianRegion(grid, seed, train, match, valid, held.detector, background), held.values


bounds = {"scan0.axis": .5, "motion.1.row": .5}


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("lag", [0, 4])
def test_coupled_helical_fit_across_heights(device, lag):
    ac, start, true = helix()
    blocks, targets = zip(*(region(ac, true, r) for r in (0, 32)))
    out = P.refine_gaussians(ac, start, blocks, bounds=bounds, positive=True, cutoff=0., device=device,
                             column_lag=lag)
    assert out["accepted"]
    assert out["changes"] == pytest.approx({"scan0.axis": .25, "motion.1.row": -.25}, abs=.003)
    assert out["geometry"]["row_time"] == start["row_time"]
    step = out["steps"][0]
    assert step["geometry_rank"] == 2 and step["object_rank"] == [20, 20]
    assert 0.1 < step["surviving"]["motion.1.row"] < .8
    assert step["after"] < .25 * step["before"]
    for r, b, y in zip(out["regions"], blocks, targets):
        assert r["validation_candidate"] < .25 * r["validation_before"]
        if lag:
            assert r["difference_candidate"] < .3 * r["difference_before"]
        assert np.linalg.norm(r["prediction"]-y) < .25 * np.linalg.norm(r["initial_prediction"]-y)
        assert np.percentile(ray_errors(ac, true, out["geometry"], b.held_out.views), 95) < .005
        plan = P.Projector(ac, out["geometry"], b.grid, b.held_out, device=device)
        np.testing.assert_array_equal(r["prediction"], plan.forward_gaussians(r["components"], 0.))


@pytest.mark.parametrize("device", tomo.devices())
def test_masked_differences_match_weighted_linear_fit(device):
    ac, start, true = helix()
    b, _ = region(ac, true, 0)
    lag = 5
    out = P.refine_gaussians(ac, start, [b], bounds=bounds, cycles=1, column_lag=lag,
                             position_limit=0., shape_limit=0., cutoff=0., device=device)
    r = out["regions"][0]

    def system(m, k):
        # Fix all but the peaks. Form an independent weighted design for
        # within-row differences, excluding either end of a masked pair.
        basis = b.initial.copy()
        basis[:, 0] = 1.
        x = np.stack([analytic(ac, start, b.grid, m.detector, [g]) for g in basis], axis=-1)
        y = m.values.astype(float)
        w = m.weights.astype(float)
        if k:
            x = x[:, :, k:] - x[:, :, :-k]
            y = y[:, :, k:] - y[:, :, :-k]
            l, h = w[:, :, :-k], w[:, :, k:]
            w = l*h/np.where(l+h > 0., l+h, 1.)
        keep = w > 0.
        root = np.sqrt(w[keep])
        return x[keep]*root[:, None], y[keep]*root, w.sum()

    x, y, _ = system(b.train, lag)
    peaks = np.linalg.lstsq(x, y, rcond=None)[0]
    np.testing.assert_allclose(r["initial_components"][:, 0], peaks, rtol=2.e-6)
    for k, key in [(0, "validation_before"), (lag, "difference_before")]:
        x, y, weight = system(b.validation, k)
        assert r[key] == pytest.approx(np.linalg.norm(x @ peaks - y)/np.sqrt(weight), rel=2.e-6)


@pytest.mark.parametrize("device", tomo.devices())
def test_gaussian_calibration_reprojects_background_and_integrates_gate(device):
    ac, start, true = helix()
    b, y = region(ac, true, 0, integrated=True)
    out = P.refine_gaussians(ac, start, [b], bounds=bounds, positive=True, device=device)
    assert out["accepted"]
    assert out["changes"] == pytest.approx({"scan0.axis": .25, "motion.1.row": -.25}, abs=.005)
    r, = out["regions"]
    plan = P.Projector(ac, out["geometry"], b.grid, b.held_out, device=device)
    full = plan.forward(b.background) + plan.forward_gaussians(r["components"])
    np.testing.assert_array_equal(r["prediction"], full)
    assert np.mean((full-y)**2)**.5 < .00055


def test_gaussian_calibration_validation_is_a_single_veto():
    ac, start, true = helix()
    first, _ = region(ac, true, 0)
    second, _ = region(ac, true, 32, bad_validation=start)
    args = dict(bounds=bounds, positive=True, device="cpu", cycles=2)
    out = P.refine_gaussians(ac, start, [first, second], **args)
    assert not out["accepted"] and set(out["changes"].values()) == {0.}
    assert out["candidate_changes"]["scan0.axis"] == pytest.approx(.25, abs=.004)
    for r, b in zip(out["regions"], [first, second]):
        np.testing.assert_array_equal(P.rays(ac, start, b.held_out.views),
                                      P.rays(ac, out["geometry"], b.held_out.views))
        np.testing.assert_array_equal(r["components"], r["initial_components"])
        np.testing.assert_array_equal(r["prediction"], r["initial_prediction"])
    # Changing only validation observations cannot change any fit step.
    second, _ = region(ac, true, 32)
    other = P.refine_gaussians(ac, start, [first, second._replace(held_out=None)], **args)
    assert other["accepted"] and out["steps"] == other["steps"]
    assert other["regions"][1]["prediction"] is None


def test_gaussian_calibration_isolation_and_constraints():
    ac, start, true = helix()
    b, _ = region(ac, true, 0)
    c, _ = region(ac, true, 32)
    def run(regions=(b,), controls=bounds, **kw):
        return P.refine_gaussians(ac, start, regions, bounds=controls, device="cpu", **kw)
    for invalid in ("row_time", "scan0.axial_scale", "motion.0.angle", "motion.2.row", "scan0.height"):
        with pytest.raises(Exception, match="fixed"):
            run(controls={invalid: .1})
    # A different part of the same frame is still the same exposure.
    for leak in (c._replace(validation=c.train), c._replace(matching=c.validation),
                 c._replace(held_out=c.train.detector), c._replace(train=c.matching, matching=c.train)):
        with pytest.raises(Exception, match="exposure reused"):
            run((b, leak))
    with pytest.raises(Exception, match="exposure reused"):
        run(beam=P.BeamTrace(0, 0, np.ones((16, 2)), [0, 47], .25))
    with pytest.raises(Exception, match="background shape"):
        run((c._replace(background=np.zeros((2, 2, 2), "f")),))
    with pytest.raises(Exception, match="positive-weight"):
        run((b._replace(validation=b.validation._replace(weights=b.validation.weights*0)),))
    with pytest.raises(Exception, match="column_lag"):
        run(column_lag=44)
    alternate = np.zeros_like(b.train.weights)
    alternate[:, :, ::2] = 1.
    with pytest.raises(Exception, match="positive-weight"):
        run((b._replace(train=P.Measurements(b.train.detector, np.zeros_like(alternate), alternate)),), column_lag=1)
    with pytest.raises(Exception, match="one scan"):
        P.refine_gaussians(*complex_geometry(), [b], bounds=bounds, device="cpu")


def test_beam_clock_uses_independent_exposures_and_stays_locked():
    ac, start, true = helix()
    true["row_time"] = -.006
    n = 2401
    rows = np.arange(ac["rows"])
    same = ac["scans"][0]["stretches"]
    same.append(dict(name="refill", angle_deg=np.zeros(n), rows=np.zeros(n)))
    b, _ = region(ac, true, 0)
    t = (np.arange(n)[:, None] + true["row_time"]*(rows-23.5))*ac["period_s"]
    levels = np.cos(8*np.pi*t+.3) + .4*np.sin(48*np.pi*t)
    beam = P.BeamTrace(1, 0, levels, rows, .25)
    out = P.refine_gaussians(ac, start, [b], bounds=bounds, beam=beam, positive=True, device="cpu")
    assert out["accepted"] and out["clock"]["usable"]
    assert out["geometry"]["row_time"] == pytest.approx(true["row_time"], abs=1.e-6)
    assert out["changes"]["row_time"] == pytest.approx(.006, abs=1.e-6)
    assert out["changes"]["scan0.axis"] == pytest.approx(.25, abs=.004)

    def clock_only(g):
        return P.refine_gaussians(ac, g, [b], bounds={}, cycles=0, beam=beam, positive=True, device="cpu")

    earlier = dict(true, row_time=start["row_time"])
    fixed = clock_only(earlier)
    assert fixed["accepted"] and not fixed["steps"]
    assert fixed["changes"] == pytest.approx({"row_time": .006}, abs=1.e-6)
    same_clock = clock_only(fixed["geometry"])
    region_fit, = same_clock["regions"]
    assert not same_clock["accepted"] and same_clock["changes"] == {"row_time": 0.}
    assert region_fit["total_iterations"] == region_fit["initial_iterations"]
    np.testing.assert_array_equal(region_fit["prediction"], region_fit["initial_prediction"])
    for invalid, message in [(beam._replace(first=1), "outside recorded stretch"),
                             (beam._replace(levels=levels*0), "beam phase failed")]:
        with pytest.raises(Exception, match=message):
            P.refine_gaussians(ac, start, [b], bounds=bounds, beam=invalid, device="cpu")


def test_no_geometry_update_from_unobservable_mode_or_insufficient_gain():
    ac, start, true = helix()
    b, _ = region(ac, true, 0)
    # No training or matching rays reach this region of the compact mixture.
    empty = b.initial.copy()
    empty[:, 3] += 2000
    result = P.refine_gaussians(ac, start, [b._replace(initial=empty)],
                                bounds=bounds, device="cpu")
    assert not result["accepted"] and result["steps"][0]["geometry_rank"] == 0
    assert result["steps"][0]["object_rank"] == [0]
    out = P.refine_gaussians(ac, start, [b], bounds=bounds, position_limit=0., shape_limit=0.,
                             minimum_gain=.9999, cycles=1, device="cpu")
    assert not out["accepted"] and out["steps"][0]["object_rank"] == [2]
    assert set(out["changes"].values()) == {0.}
