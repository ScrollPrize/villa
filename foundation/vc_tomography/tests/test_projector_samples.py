"""Unaveraged detector quadrature and its transpose, including a nonlinear sensor."""
import copy

import numpy as np
import pytest

from helpers import native_arrays
from test_projector import acquisition
import vc_tomography as tomo
from vc_tomography import projector as P


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("bins,samples", [(1, (2, 2, 3)), (2, (2, 3, 2)), (1, (1, 1, 1))])
def test_separate_rays(device, bins, samples):
    a = acquisition(10, 26, 26)
    g = dict(scans=[dict(axis=12.5)], row_time=.0017, pitch=.01, divergence=.0002)
    grid = P.Grid((10, 26, 28), (-13., 12., 0.), spacing=(1., -1., 1.), length_unit=.014)
    views = [[0, 0, i, 1., 2.] for i in range(1, 25)]
    d = P.Detector(views, (8, 22), samples=samples, exposure=[.90])
    op = P.Projector(a, g, grid, d, device=device, xy_bin=bins)
    assert op.samples == np.prod(samples)
    rng = np.random.default_rng(4213)
    x = rng.uniform(0, 1, grid.shape).astype("f")
    s = op.forward_samples(x)
    assert s.shape == (op.samples, *d.shape)
    np.testing.assert_allclose(s.mean(0, dtype="d"), op.forward(x), atol=1.e-7)
    np.testing.assert_allclose(np.exp(-s.astype("d")).mean(0), op.transmission(x), atol=1.e-7)
    r = rng.normal(size=s.shape).astype("f")
    r[0] = 0 if op.samples > 1 else 1
    z = op.adjoint_samples(r)
    np.testing.assert_allclose((s*r).sum(dtype="d"), (x*z).sum(dtype="d"), rtol=5.e-6, atol=1.e-6)
    q = np.broadcast_to(r[-1] / op.samples, s.shape).copy()
    np.testing.assert_allclose(op.adjoint_samples(q), op.adjoint(r[-1]), rtol=2.e-6, atol=1.e-7)
    with pytest.raises(ValueError, match="shape"):
        op.adjoint_samples(r[0])
    array, host = native_arrays(device)
    out = array(np.empty_like(s))
    back = array(np.empty_like(x))
    op.forward_samples_into(array(x), out)
    op.adjoint_samples_into(array(r), back)
    np.testing.assert_array_equal(host(out), s)
    np.testing.assert_array_equal(host(back), z)
    with pytest.raises(ValueError, match="shape"):
        op.forward_samples_into(array(x), back)


@pytest.mark.parametrize("device", tomo.devices())
def test_sample_order_and_propagation(device):
    a = acquisition(9, 19, 24)
    g = dict(scans=[dict(axis=9.)], row_time=0., divergence=0.)
    grid = P.Grid((9, 21, 21), (-10., 10., 0.), spacing=(1., -1., 1.), length_unit=.024)
    views = np.array([[0, 0, i, 1., 1.] for i in [2, 6, 14, 18]])
    d = P.Detector(views, (7, 17), samples=(2, 2, 3), exposure=[.9])
    op = P.Projector(a, g, grid, d, device=device)
    rng = np.random.default_rng(4217)
    x, y, dx, dy = rng.normal(size=(4, *grid.shape)).astype("f")
    x = np.abs(x)
    y *= 80
    u, v = op.forward_samples(x), op.forward_samples(y)
    expected = []
    for row in [-.25, .25]:
        for time in [-.3, 0., .3]:
            shift = copy.deepcopy(a)
            shift["scans"][0]["stretches"][0]["angle_deg"] += time * 360 / 24
            for col in [-.25, .25]:
                gate = P.Detector(views + [0, 0, 0, row, col], (7, 17))
                expected.append(P.Projector(shift, g, grid, gate, device="cpu").forward(x))
    np.testing.assert_allclose(u, expected, rtol=2.e-6, atol=1.e-7)
    wave = P.fresnel_response((7, 17), energy_kev=99., distance_m=1.63, pixel_size_m=8.e-6, device=device)
    intensity = wave.apply(u, v).mean(0)
    assert np.max(np.abs(intensity - wave.apply(op.forward(x), op.forward(y)))) > .001
    r = rng.normal(size=d.shape).astype("f")
    jvp = wave.jvp(u, v, op.forward_samples(dx), op.forward_samples(dy)).mean(0)
    ga, gb = wave.adjoint(u, v, np.broadcast_to(r / op.samples, u.shape).copy())
    lhs = (jvp * r).sum(dtype="d")
    rhs = (dx * op.adjoint_samples(ga) + dy * op.adjoint_samples(gb)).sum(dtype="d")
    assert abs(lhs - rhs) < 1.e-6 * np.linalg.norm(jvp) * np.linalg.norm(r)
    spectral = P.Projector(a, g, grid, d, device=device, fourier_groups=list(range(4)))
    u, v = spectral.forward_samples(x), spectral.forward_samples(y)
    jvp = wave.jvp(u, v, spectral.forward_samples(dx), spectral.forward_samples(dy)).mean(0)
    ga, gb = wave.adjoint(u, v, np.broadcast_to(r / spectral.samples, u.shape).copy())
    lhs = (jvp * r).sum(dtype="d")
    rhs = (dx * spectral.adjoint_samples(ga) + dy * spectral.adjoint_samples(gb)).sum(dtype="d")
    assert abs(lhs - rhs) < 2.e-6 * np.linalg.norm(jvp) * np.linalg.norm(r)


@pytest.mark.parametrize("taps,depth,gaussian", [
    (6, 11, []), (4, 2, []), (6, 8, [.9, .05, .7, -.03, .1, .68]),
])
def test_fourier_detector_samples(taps, depth, gaussian):
    a = acquisition(26, 48, 56)
    g = dict(scans=[dict(axis=23.4)], row_time=.0017, pitch=.01, divergence=.0002)
    grid = P.Grid((depth, 34, 36), (-18., 17., 3.), spacing=(1., -1., 1.), length_unit=.014)
    views = [[0, 0, i, 2., 1.] for i in range(1, 54, 5)] + [[0, 0, 18, 21., 1.]]
    d = P.Detector(views, (4, 44), samples=(2, 2, 3), exposure=[.74])
    rng = np.random.default_rng(441)
    x = rng.normal(size=grid.shape).astype("f")
    r = rng.normal(size=(12, *d.shape)).astype("f")
    for device in tomo.devices():
        op = P.Projector(a, g, grid, d, device=device, fourier_groups=list(range(len(views))),
                         fourier_taps=taps, fourier_gaussian=gaussian)
        s, z = op.forward_samples(x), op.adjoint_samples(r)
        assert s.shape == r.shape
        np.testing.assert_array_equal(s[:, -1], 0.)
        np.testing.assert_allclose(s.mean(0, dtype="d"), op.forward(x), rtol=3.e-6, atol=3.e-7)
        np.testing.assert_allclose((s * r).sum(dtype="d"), (x * z).sum(dtype="d"), rtol=7.e-6, atol=3.e-6)
        q = np.broadcast_to(r[2] / op.samples, s.shape).copy()
        np.testing.assert_allclose(op.adjoint_samples(q), op.adjoint(r[2]), rtol=3.e-6, atol=4.e-7)
        array, host = native_arrays(device)
        fwd, back = array(np.full_like(s, np.nan)), array(np.full_like(z, np.nan))
        op.forward_samples_into(array(x), fwd)
        op.adjoint_samples_into(array(r), back)
        np.testing.assert_array_equal(host(fwd), s)
        np.testing.assert_array_equal(host(back), z)
        if device == "cpu":
            reference = (s, z)
        else:
            np.testing.assert_allclose(s, reference[0], rtol=1.e-5, atol=6.e-7)
            np.testing.assert_allclose(z, reference[1], rtol=1.e-5, atol=6.e-7)
