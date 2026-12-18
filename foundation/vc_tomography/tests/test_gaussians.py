"""Independent line and volume checks for an anisotropic attenuation model."""
import numpy as np
import pytest

import vc_tomography as tomo
from vc_tomography import projector as P
from test_projector import complex_geometry


def mixture():
    return np.array([[.42, 17.4, 15., 7.5, 2., .9, 1.4, -.54, .7, 1.6],
                     [-.23, 27., 22., 5.2, 1.3, -1., 2.7, .8, .2, .8]])


def grid():
    return P.Grid((16, 37, 43), (-20., 16., -.6), spacing=(1., -.91, 1.12), length_unit=.037)


def views(frames):
    return [[k, 0, i, 0, 0] for k in range(2) for i in frames]


def precision(g):
    l = np.zeros((3, 3))
    l[np.tril_indices(3)] = g[4:]
    return np.linalg.inv(l @ l.T)


def analytic(ac, geom, grid, detector, components):
    # Independent integration by completing the scalar quadratic in
    # the physical line parameter, with no support or grid truncation.
    _, h, w = detector.shape
    v = np.repeat(detector.views, h*w, axis=0)
    v[:, 3:] += np.tile(np.indices((h, w)).reshape(2, -1).T, (len(detector.views), 1))
    p, d = P.rays(ac, geom, v).transpose(1, 0, 2)
    out = np.zeros(len(p))
    u = d / grid.spacing
    for g in components:
        q = (p - grid.origin) / grid.spacing - g[1:4]
        m = precision(g)
        a = np.sum((u @ m) * u, axis=1)
        b = np.sum((q @ m) * u, axis=1)
        c = np.sum((q @ m) * q, axis=1)
        out += g[0] * np.sqrt(2*np.pi/a) * np.exp(-.5 * (c - b*b/a))
    return (out * grid.length_unit * np.linalg.norm(d, axis=1)).reshape(detector.shape)


@pytest.mark.parametrize("device", tomo.devices())
def test_integrals_render_and_support(device):
    ac, geom = complex_geometry()
    geom["motion"][1].update(roll=.015, log_magnification=.001, radial=.12, decenter_x=.08)
    g = mixture()
    d = P.Detector(views(range(0, 64, 7)), (16, 44))
    op = P.Projector(ac, geom, grid(), d, device=device)
    ref = analytic(ac, geom, grid(), d, g)
    np.testing.assert_allclose(op.forward_gaussians(g, 0), ref, atol=7.e-9, rtol=7.e-8)
    np.testing.assert_allclose(op.forward_gaussians(g), ref, atol=9.e-9, rtol=7.e-8)
    np.testing.assert_array_equal(op.forward_gaussians(g), op.forward_gaussians(g))
    xyz = np.indices(grid().shape)[::-1].reshape(3, -1).T
    expected = np.zeros(len(xyz))
    for row in g:
        q = xyz - row[1:4]
        expected += row[0] * np.exp(-.5 * np.sum((q @ precision(row)) * q, axis=1))
    vol = P.gaussian_volume(grid(), g, device=device)
    np.testing.assert_allclose(vol, expected.reshape(vol.shape), atol=1.e-8, rtol=1.e-7)


@pytest.mark.parametrize("device", tomo.devices())
def test_gaussian_quadrature_gradient_and_mask(device):
    ac, geom = complex_geometry()
    v = np.array(views([4, 13, 22, 41, 57]), dtype=float)
    v[:, 3:] = .5
    d = P.Detector(v, (8, 22), step=(2., 2.), samples=(2, 3, 3), exposure=[.8, .65])
    op = P.Projector(ac, geom, grid(), d, device=device)
    g = mixture()
    full = op.forward_gaussians(g, 0)
    np.testing.assert_allclose(op.forward_gaussians(g), full, atol=7.e-9)
    y = np.random.default_rng(73).normal(0, .01, d.shape).astype("f")
    w = np.random.default_rng(79).uniform(0, 1, d.shape).astype("f")
    w[..., 1:3] = 0
    y[w == 0] = np.nan
    scans = [P.JointScan(op, y, w, .75), P.JointScan(op, np.zeros_like(y), weight=.25)]
    cost, grad = P.gaussian_loss(scans, g, cutoff=0)
    cached, approx = P.gaussian_loss(scans, g, cutoff=0, cached_float=True)
    assert cached == pytest.approx(cost, rel=2.e-6)
    np.testing.assert_allclose(approx, grad, atol=1.e-7, rtol=2.e-5)
    expect = .5 * np.sum(.75*w*np.nan_to_num(full-y)**2 + .25*full**2, dtype="d")
    assert cost == pytest.approx(expect, rel=2.e-7)
    np.testing.assert_array_equal(grad, P.gaussian_loss(scans, g, cutoff=0)[1])
    for j in np.ndindex(g.shape):
        step = np.zeros_like(g)
        step[j] = 1.e-5
        a, b = [P.gaussian_loss(scans, trial, cutoff=0)[0] for trial in (g+step, g-step)]
        assert grad[j] == pytest.approx((a-b)/(2*step[j]), rel=2.e-6, abs=2.e-10)


@pytest.mark.parametrize("device", tomo.devices())
def test_sampled_mixture_with_ray_and_fourier_plans(device):
    ac, geom = complex_geometry()
    v = P.Grid((11, 32, 40), (-19., 16., .5), spacing=(1., -1., 1.), length_unit=.037)
    g = mixture()
    # The second component crosses the Z boundary. The sampled objective
    # must clip it in exactly the same way as the public volume renderer.
    g[1, 3] = 1.1
    x = P.gaussian_volume(v, g, device=device, cutoff=0)
    rng = np.random.default_rng(37)
    scans = []
    expected, dx = 0., np.zeros(v.shape, dtype="d")
    for i, frames in enumerate(([3, 19, 35], [9, 22, 47, 51])):
        d = P.Detector(views(frames), (14, 44))
        groups = list(range(len(d.views))) if i else []
        plan = P.Projector(ac, geom, v, d, device=device, fourier_groups=groups)
        y = rng.normal(0., .02, d.shape).astype("f")
        weights = rng.uniform(.05, 1., d.shape).astype("f")
        weights[..., 3] = 0
        y[..., 3] = np.nan
        scans.append(P.JointScan(plan, y, weights, .5))
        residual = np.nan_to_num(plan.forward(x).astype("d") - y)
        expected += .25 * np.sum(weights * residual**2)
        dx += plan.adjoint((.5 * weights * residual).astype("f"))
    cost, grad = P.gaussian_loss(scans, g, sampled=True, cutoff=0)
    assert cost == pytest.approx(expected, rel=1.e-10)
    np.testing.assert_array_equal(grad, P.gaussian_loss(scans, g, sampled=True, cutoff=0)[1])
    xyz = np.indices(v.shape)[::-1].reshape(3, -1).T

    def pairing(component):
        q = xyz - component[1:4]
        a = np.exp(-.5 * np.sum((q @ precision(component)) * q, axis=1))
        return component[0] * np.sum(a * dx.ravel())

    for i, j in np.ndindex(g.shape):
        step = np.zeros(10)
        step[j] = 1.e-5
        diff = pairing(g[i]+step) - pairing(g[i]-step)
        assert grad[i, j] == pytest.approx(diff / (2*step[j]), rel=5.e-6, abs=2.e-8)
    result = P.fit_gaussians(scans, g, sampled=True, iterations=4)
    assert result["cost"] < result["initial_cost"]
    assert result["cost"] == pytest.approx(P.gaussian_loss(scans, result["components"], sampled=True)[0])
    with pytest.raises(ValueError, match="cached_float"):
        P.gaussian_loss(scans, g, sampled=True, cached_float=True)


@pytest.mark.parametrize("device", tomo.devices())
def test_reconstruct_gaussians_from_helical_lines(device):
    ac, geom = complex_geometry()
    truth = mixture()
    truth[1, 0] *= -1
    def inputs(frames):
        d = P.Detector(views(frames), (16, 44))
        y = analytic(ac, geom, grid(), d, truth).astype("f")
        return P.JointScan(P.Projector(ac, geom, grid(), d, device=device), y)
    train, held = inputs(range(0, 64, 4)), inputs(range(2, 64, 8))
    start = truth.copy()
    start[:, 0] *= .78
    start[:, 1:4] += [.52, -.43, .28]
    start[:, 4:] *= [1.15, .61, .9, 1.28, .73, 1.12]
    result = P.fit_gaussians([train], start, iterations=65, positive=True)
    fit = result["components"]
    assert 0 < result["iterations"] <= 65 and result["cost"] < 1.e-8 * result["initial_cost"]
    np.testing.assert_allclose(fit, truth, atol=2.e-4)
    np.testing.assert_allclose(held.plan.forward_gaussians(fit), held.values, atol=5.e-6)
    signed = P.fit_gaussians([train], start, position_limit=0, shape_limit=0, iterations=5)
    np.testing.assert_array_equal(start[:, 1:], signed["components"][:, 1:])
    assert signed["cost"] < signed["initial_cost"]


def test_gaussian_validation():
    ac, geom = complex_geometry()
    d = P.Detector(views([11]), (8, 22))
    op = P.Projector(ac, geom, grid(), d, device="cpu")
    g = mixture()
    y = op.forward_gaussians(g)
    for bad in [g[:, :9].copy(), g[:0], g * np.nan, g * -1]:
        with pytest.raises(ValueError):
            op.forward_gaussians(bad)
    for w in [np.zeros_like(y), -np.ones_like(y), np.full_like(y, np.nan)]:
        with pytest.raises(ValueError):
            P.gaussian_loss([P.JointScan(op, y, w)], g)
    for bad in [dict(positive=True), dict(cutoff=-1.), dict(iterations=0), dict(shape_limit=-1)]:
        with pytest.raises(ValueError):
            P.fit_gaussians([P.JointScan(op, y)], g, **bad)
    with pytest.raises(ValueError, match="unbinned"):
        P.Projector(ac, geom, grid(), d, device="cpu", fourier_groups=[0, 1]).forward_gaussians(g)
