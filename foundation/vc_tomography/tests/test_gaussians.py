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
    np.testing.assert_allclose(op.forward_gaussians(g, footprint=True), ref, atol=2.e-7, rtol=3.e-6)
    np.testing.assert_array_equal(op.forward_gaussians(g), op.forward_gaussians(g))
    xyz = np.indices(grid().shape)[::-1].reshape(3, -1).T
    expected = np.zeros(len(xyz))
    for row in g:
        q = xyz - row[1:4]
        expected += row[0] * np.exp(-.5 * np.sum((q @ precision(row)) * q, axis=1))
    vol = P.gaussian_volume(grid(), g, device=device)
    np.testing.assert_allclose(vol, expected.reshape(vol.shape), atol=1.e-8, rtol=1.e-7)


@pytest.mark.parametrize("device", tomo.devices())
def test_footprint_batches(device):
    ac, geom = complex_geometry()
    geom["motion"][1].update(roll=.015, log_magnification=.001, radial=.12, decenter_x=.08)
    d = P.Detector(views(range(0, 64, 5)), (16, 44), samples=(1, 2, 2), exposure=[.65, .83])
    op = P.Projector(ac, geom, grid(), d, device=device)
    rng = np.random.default_rng(121)
    g = mixture()[np.arange(257) % 2]
    g[:, 1:4] += rng.normal(size=(len(g), 3))
    measured = rng.normal(size=d.shape).astype("f")
    weights = rng.uniform(size=d.shape).astype("f")
    weights[:, :, 4:8] = 0
    measured[weights == 0] = np.nan
    scans = [P.JointScan(op, measured, weights)]
    y = op.forward_gaussians(g, footprint=True)
    np.testing.assert_array_equal(y, op.forward_gaussians(g, footprint=True))
    np.testing.assert_allclose(y, op.forward_gaussians(g), atol=4.e-6, rtol=3.e-6)
    cost, grad = P.gaussian_loss(scans, g)
    approx, derivative = P.gaussian_loss(scans, g, footprint=True)
    assert approx == pytest.approx(cost, rel=2.e-6)
    assert np.linalg.norm(grad-derivative) < 1.e-5 * np.linalg.norm(grad)
    for invalid in (dict(cutoff=0), dict(cached_float=True), dict(sampled=True)):
        with pytest.raises(ValueError, match="footprint"):
            P.gaussian_loss(scans, g, footprint=True, **invalid)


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
def test_shared_fourier_gaussian(device):
    ac, geom = complex_geometry()
    v = P.Grid((6, 13, 16), (-23., 19., -1.), spacing=(3., -3., 3.2), length_unit=.037)
    d = P.Detector(views(range(0, 64, 7)), (16, 44), samples=(1, 2, 2), exposure=[.52, .43])
    groups = list(range(len(d.views)))
    shape = [.82, -.31, .9, .34, -.25, .7]
    op = P.Projector(ac, geom, v, d, device=device, fourier_groups=groups, fourier_gaussian=shape)
    rng = np.random.default_rng(43)
    x = np.zeros(v.shape, dtype="f")
    x.flat[rng.choice(x.size, 57, replace=False)] = rng.normal(size=57)
    x[0, 0, 0] = 1
    xyz = np.argwhere(x)[:, ::-1]
    g = np.column_stack((x[x != 0], xyz, np.tile(shape, (len(xyz), 1))))
    direct = P.Projector(ac, geom, v, d, device=device).forward_gaussians(g, 0)
    y = op.forward(x)
    np.testing.assert_array_equal(y, op.forward(x))
    assert np.linalg.norm(y-direct) < .002 * np.linalg.norm(direct)
    r = rng.normal(size=y.shape).astype("f")
    dx = op.adjoint(r)
    np.testing.assert_array_equal(dx, op.adjoint(r))
    assert np.vdot(x.astype("d"), dx) == pytest.approx(np.vdot(y.astype("d"), r), abs=2.e-5, rel=2.e-5)
    for bad in ([1.], [1, 0, 1, 0, 0, 0], [.1, 0, 1, 0, 0, 1], [1, 0, 1, np.nan, 0, 1]):
        with pytest.raises(ValueError, match="fourier_gaussian"):
            P.Projector(ac, geom, v, d, device=device, fourier_groups=groups, fourier_gaussian=bad)
    with pytest.raises(ValueError, match="fourier_gaussian"):
        P.Projector(ac, geom, v, d, device=device, fourier_gaussian=shape)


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


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("mode", ["voxel", "lattice", "continuous", "sampled", "analytic"])
def test_checkpoints_match_uninterrupted_fit(mode, device):
    ac, geom = complex_geometry()
    v = grid()
    d = P.Detector(views([1, 6, 18, 30, 41, 45]), (16, 44))
    coeff = mode == "continuous"
    plan = P.Projector(ac, geom, P.gaussian_lattice_grid(v, 2) if coeff else v, d,
                       device=device, **(dict(fourier_groups=list(range(len(d.views))),
                                              fourier_gaussian=(.6, 0, .6, 0, 0, .6)) if coeff else {}))
    rng = np.random.default_rng(991)
    y = rng.normal(0., .025, d.shape).astype("f")
    scans = [P.JointScan(plan, y, rng.uniform(.1, 1., d.shape).astype("f"))]
    nonlinear = mode in ("sampled", "analytic")
    start = rng.normal(0., .02, v.shape).astype("f")
    field, metric = ("components", "cost") if nonlinear else ("volume", "training_rms")

    def solve(steps, **kwargs):
        if nonlinear:
            return P.fit_gaussians(scans, mixture(), sampled=mode == "sampled", iterations=steps, **kwargs)
        options = dict(initial_volume=start, ridge=.003, ramp_limit=4, iterations=steps, **kwargs)
        if mode == "voxel":
            return P.joint_reconstruct(scans, **options)
        return P.gaussian_lattice_reconstruct(scans, 2, output_grid=v if coeff else None, **options)

    visits = {}

    def keep(step, score, value):
        assert step not in visits
        visits[step] = score, value

    observed = solve(5, checkpoint=keep, checkpoint_steps=[1, 3, 5])
    assert list(visits) == [1, 3, 5]
    for i, (metric_value, x) in visits.items():
        control = solve(i)
        assert metric_value == control[metric]
        np.testing.assert_array_equal(x, control[field])
        if nonlinear:
            cost, _ = P.gaussian_loss(scans, x, sampled=mode == "sampled")
            assert cost == pytest.approx(metric_value, rel=2.e-13)
    np.testing.assert_array_equal(observed[field], control[field])
    assert observed[metric] == control[metric]

    steps = []

    def stop(i, _, snapshot):
        steps.append(i)
        snapshot.fill(0)  # Clients can keep or change their copy.
        return i < 3

    ended = solve(5, checkpoint=stop)
    assert steps == [1, 2, 3]
    np.testing.assert_array_equal(ended[field], visits[3][1])
    assert ended[metric] == visits[3][0]
    if nonlinear:
        assert ended["termination"] == "USER_SUCCESS"


@pytest.mark.parametrize("nonlinear", [False, True])
def test_checkpoint_validation_and_exceptions(nonlinear):
    ac, geom = complex_geometry()
    d = P.Detector(views([3, 18]), (16, 44))
    op = P.Projector(ac, geom, grid(), d)
    scans = [P.JointScan(op, np.ones(d.shape, "f"))]

    def solve(**options):
        if nonlinear:
            return P.fit_gaussians(scans, mixture(), iterations=3, **options)
        return P.joint_reconstruct(scans, iterations=3, **options)

    def failure(*args):
        raise LookupError("checkpoint failure")

    with pytest.raises(LookupError, match="checkpoint failure"):
        solve(checkpoint=failure)
    with pytest.raises(ValueError, match="callback"):
        solve(checkpoint_steps=[1])
    with pytest.raises(ValueError, match="callable"):
        solve(checkpoint=42)
    for bad in ([0], [3, 1], [2, 2], [4]):
        with pytest.raises(ValueError, match="checkpoint steps"):
            solve(checkpoint=failure, checkpoint_steps=bad)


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


def lattice_columns(size, pitch):
    centers = np.arange(0, size, pitch)
    centers = centers + .5 * (size - 1 - centers[-1])
    t = (np.arange(size)[:, None] - centers) / (.6 * pitch)
    return np.where(abs(t) <= 6., np.exp(-.5*t*t), 0.)


def lattice_basis(size, pitch):
    return np.linalg.qr(lattice_columns(size, pitch))[0]


@pytest.mark.parametrize("device", tomo.devices())
def test_continuous_lattice_solve(device):
    ac, geom = complex_geometry()
    full = P.Grid((13, 16, 19), (-8., 7., 1.), spacing=(1., -1., 1.1), length_unit=.037)
    pitch = 2
    centres = P.gaussian_lattice_grid(full, pitch)
    np.testing.assert_array_equal(centres.shape, (7, 8, 10))
    np.testing.assert_allclose(centres.origin, (-8., 6.5, 1.))
    np.testing.assert_allclose(centres.spacing, (2., -2., 2.2))
    assert centres.length_unit == full.length_unit
    d = P.Detector(views([1, 8, 23, 32, 45]), (16, 44))
    plan = P.Projector(ac, geom, centres, d, device=device, fourier_groups=list(range(len(d.views))),
                       fourier_gaussian=(.6, 0, .6, 0, 0, .6))
    rng = np.random.default_rng(204)
    x = rng.normal(size=full.shape).astype("f")
    y = rng.normal(size=d.shape).astype("f")
    weights = rng.uniform(.01, 1., d.shape).astype("f")
    scans = [P.JointScan(plan, y, weights)]
    with pytest.raises(ValueError, match="Gram filtering requires voxel plans"):
        P.joint_reconstruct(scans, gram_steps=3)
    result = P.gaussian_lattice_reconstruct(scans, pitch, initial_volume=x, iterations=1,
                                            ridge=.03, output_grid=full)

    # Dense pseudoinverses map voxel data into actual Gaussian peaks.
    # In these coordinates the gradient is preconditioned by (B'B)^-1.
    def apply(a, transforms):
        for i, t in enumerate(transforms):
            a = np.moveaxis(np.tensordot(t, a, (1, i)), 0, i)
        return a.astype("f")

    basis = [lattice_columns(size, pitch) for size in full.shape]
    initial = apply(x, [np.linalg.pinv(b) for b in basis])
    r = y - plan.forward(initial)
    grad = plan.adjoint(weights * r)
    direction = apply(grad, [np.linalg.inv(b.T @ b) for b in basis])
    norm2 = np.vdot(grad.astype("d"), direction)
    step = norm2 / (np.sum(weights * plan.forward(direction).astype("d")**2) + .03*norm2)
    fitted = initial + step*direction
    np.testing.assert_allclose(result["volume"], apply(fitted, basis), atol=5.e-6, rtol=3.e-6)
    rms = np.sqrt(np.average((y - plan.forward(fitted.astype("f")))**2, weights=weights))
    assert result["training_rms"] == pytest.approx(rms, rel=1.e-6)
    for opts in ({}, dict(output_grid=centres), dict(output_grid=full, width=.7)):
        with pytest.raises(ValueError, match="output_grid"):
            P.gaussian_lattice_reconstruct(scans, pitch, **opts)
    with pytest.raises(ValueError, match="pitch"):
        P.gaussian_lattice_grid(full, 0)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("pitch", [1, 2, 6])
def test_lattice_step_matches_full_orthogonal_projection(device, pitch):
    # Independent dense basis on small axes, including partial edge cells.
    ac, geom = complex_geometry()
    v = P.Grid((13, 15, 16), (-8., 7., 1.), spacing=(1., -1., 1.), length_unit=.037)
    d = P.Detector(views([1, 8, 23, 32, 45]), (16, 44))
    plan = P.Projector(ac, geom, v, d, device=device)
    rng = np.random.default_rng(887)
    x = rng.normal(size=v.shape).astype("f")
    y = rng.normal(size=d.shape).astype("f")
    weights = rng.uniform(.01, 1., d.shape).astype("f")
    scans = [P.JointScan(plan, y, weights)]
    result = P.gaussian_lattice_reconstruct(scans, pitch, initial_volume=x, iterations=1, ridge=.03)

    def project(a):
        for axis, size in enumerate(a.shape):
            q = lattice_basis(size, pitch)
            a = np.moveaxis(np.tensordot(q @ q.T, a, (1, axis)), 0, axis)
        return a.astype("f")

    initial = project(x)
    residual = y - plan.forward(initial)
    grad = project(plan.adjoint(weights * residual))
    norm2 = np.sum(grad.astype("d")**2)
    step = norm2 / (np.sum(weights * plan.forward(grad).astype("d")**2) + .03*norm2)
    np.testing.assert_allclose(result["volume"], initial + step*grad, atol=4.e-6, rtol=2.e-6)
    rms = np.sqrt(np.average((y - plan.forward(result["volume"]))**2, weights=weights))
    assert result["training_rms"] == pytest.approx(rms, rel=1.e-6)
    for args in [(0, .6), (2, np.nan), (-1, .6), (1, 0.)]:
        with pytest.raises(ValueError):
            P.gaussian_lattice_reconstruct(scans, *args)


@pytest.mark.parametrize("gram_steps", [0, 6])
def test_lattice_full_depth_with_mixed_plans(gram_steps):
    ac, geom = complex_geometry()
    v = P.Grid((15, 39, 42), (-20., 19., 0.), spacing=(1., -1., 1.), length_unit=.037)
    d = P.Detector(views([2, 10, 19, 25, 39, 44, 50, 57]), (16, 44))
    rng = np.random.default_rng(127)
    truth = rng.normal(size=v.shape).astype("f")
    y = rng.normal(size=d.shape).astype("f")
    w = np.ones_like(y)
    w[:, 2] = 0
    y[:, 2] = np.nan
    reference = None
    for device in tomo.devices():
        ray = P.Projector(ac, geom, v, d, device=device)
        fourier = P.Projector(ac, geom, v, d, device=device, fourier_groups=list(range(len(d.views))))
        scans = [P.JointScan(ray, y, w, .5), P.JointScan(fourier, fourier.forward(truth))]
        result = P.gaussian_lattice_reconstruct(scans, 2, iterations=3, ramp_limit=4, gram_steps=gram_steps)
        volume = result["volume"]
        for i, scan in enumerate(scans):
            diff = scan.plan.forward(volume) - scan.values
            assert result["scan_rms"][i] == pytest.approx(np.sqrt(np.nanmean(diff**2)), rel=1.e-5)
        if reference is None:
            reference = volume
        else:
            np.testing.assert_allclose(volume, reference, atol=3.e-5, rtol=2.e-5)
        # More than 16 centres along X and Y exercise the local basis
        # change. Check the full output still lies in each Gaussian span.
        for axis, size in enumerate(v.shape):
            q = lattice_basis(size, 2)
            values = np.moveaxis(volume, axis, 0).reshape(size, -1)
            np.testing.assert_allclose(q @ (q.T @ values), values, atol=3.e-6, rtol=2.e-6)


@pytest.mark.parametrize("continuous,tiles", [(False, (1, 1)), (False, (2, 3)), (True, (2, 3))])
def test_gram_steps_use_measured_line_search(continuous, tiles):
    ac, geom = complex_geometry()
    v = P.Grid((11, 19, 23), (-11., 9., 2.), spacing=(1., -1., 1.), length_unit=.037)
    d = P.Detector(views([1, 8, 12, 18, 23, 32, 44, 45, 58]), (16, 44),
                   samples=(1, 2, 2), exposure=[.9, .7])
    rng = np.random.default_rng(185)
    y = rng.normal(size=d.shape).astype("f")
    weights = rng.uniform(.1, 1., d.shape).astype("f")
    weights[2] = 0
    y[2] = np.nan
    pitch = 2
    grid = P.gaussian_lattice_grid(v, pitch) if continuous else v
    spec = dict(fourier_groups=list(range(len(d.views))), fourier_gaussian=(.6, 0, .6, 0, 0, .6))
    ridge = .005
    reference = None
    for device in tomo.devices():
        plan = P.Projector(ac, geom, grid, d, device=device, **(spec if continuous else {}))
        scans = [P.JointScan(plan, y, weights, 1.2)]

        def solve(steps, outer=1, rank=3):
            return P.gaussian_lattice_reconstruct(scans, pitch, iterations=outer, ridge=ridge, ramp_limit=14,
                                                  gram_tiles=tiles, gram_steps=steps, gram_rank=rank,
                                                  output_grid=v if continuous else None)

        plain = solve(0)["volume"]
        np.testing.assert_array_equal(plain, solve(1)["volume"])
        result = solve(7)
        x = result["volume"]
        np.testing.assert_array_equal(x, solve(7)["volume"])
        assert not np.allclose(x, plain)
        if reference is None:
            reference = x
        else:
            np.testing.assert_allclose(x, reference, rtol=2.e-5, atol=3.e-5)

        def predicted(a):
            if continuous:
                for axis, size in enumerate(v.shape):
                    inverse = np.linalg.pinv(lattice_columns(size, pitch))
                    a = np.moveaxis(np.tensordot(inverse, a, (1, axis)), 0, axis)
            return plan.forward(a.astype("f")).astype("d")

        # The synthesized columns are orthonormal on these short axes.
        # At the optimum along the proposed direction d/dt L(t*x) = 0.
        z = predicted(x)
        w = weights.astype("d") * 1.2
        obs = np.nan_to_num(y).astype("d")
        linear = np.sum(z * w * obs)
        quadratic = np.sum(z * w * z) + ridge * np.sum(x.astype("d")**2)
        assert linear > 0 and quadratic == pytest.approx(linear, rel=3.e-6)
        assert result["training_rms"] == pytest.approx(np.sqrt(np.average((z - obs)**2, weights=w)), rel=1.e-6)

        def cost(a):
            return np.sum(w * (predicted(a) - obs)**2) + ridge * np.sum(a.astype("d")**2)

        assert cost(solve(7, 3)["volume"]) < cost(x) < np.sum(w * obs**2)
        assert np.isfinite(solve(7, rank=1)["volume"]).all()
        for steps, rank in [(-1, 3), (2, 0)]:
            with pytest.raises(ValueError, match="Gram"):
                solve(steps, rank=rank)
