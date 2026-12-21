"""The persistent sampled field must agree with the independent Ceres path."""
import gc

import numpy as np
import pytest

import vc_tomography as tomo
from vc_tomography import projector as P
from helpers import native_arrays
from test_gaussians import grid, mixture, precision, views
from test_projector import complex_geometry

AMP, POS, COV = P.GAUSSIAN_AMPLITUDE, P.GAUSSIAN_POSITION, P.GAUSSIAN_COVARIANCE
ALL = P.GAUSSIAN_ALL


def scans(device):
    ac, geom = complex_geometry()
    rng = np.random.default_rng(432)
    result = []
    for i, frames in enumerate(([3, 12, 20], [33, 45])):
        d = P.Detector(views(frames), (13, 43))
        groups = list(range(len(d.views))) if i else []
        op = P.Projector(ac, geom, grid(), d, device=device, fourier_groups=groups)
        x = rng.normal(0, .04, d.shape).astype("f")
        w = rng.uniform(.1, 1., d.shape).astype("f")
        x[..., 2] = np.nan
        w[..., 2] = 0
        result.append(P.JointScan(op, x, w, 1.25-i))
    return result


@pytest.mark.parametrize("device", tomo.devices())
def test_staged_scans_and_projection_pullback(device):
    data = scans(device)
    g = mixture()
    f = P.GaussianField(grid(), g, device=device, cutoff=0)
    expected = P.gaussian_volume(grid(), g, device=device, cutoff=0)
    np.testing.assert_array_equal(f.render(), expected)
    assert len(f) == len(g) and f.device == device
    val, grad = P.gaussian_loss(data, g, sampled=True, cutoff=0)
    for scan in data:
        op = scan.plan
        y = f.forward(op)
        np.testing.assert_array_equal(y, op.forward(expected))
        dy = np.nan_to_num((y-scan.values)*scan.weights*scan.weight)
        f.backward(op, dy)
        before = f.gradients()
        f.backward_volume(op.adjoint(dy))
        np.testing.assert_array_equal(f.gradients(), before)
    del op, scan
    batch = P.GaussianBatch(data)
    # The batch holds its own plan references and a device copy of each scan.
    for scan in data:
        scan.values.fill(3)
        scan.weights.fill(0)
    del scan
    data.clear()
    gc.collect()
    assert batch.differentiate(f) == pytest.approx(val, rel=2.e-12)
    np.testing.assert_allclose(f.gradients(), grad, rtol=2.e-12, atol=2.e-14)
    batch.differentiate(f, groups=AMP)
    np.testing.assert_allclose(f.gradients()[:, 0], grad[:, 0], rtol=2.e-12)
    np.testing.assert_array_equal(f.gradients()[:, 1:], 0)


@pytest.mark.parametrize("device", tomo.devices())
def test_arbitrary_volume_gradient_and_sgd(device):
    g = mixture()
    f = P.GaussianField(grid(), g, device=device, cutoff=0)
    rng = np.random.default_rng(87)
    dx = rng.normal(size=grid().shape).astype("f")
    f.backward_volume(dx)
    grad = f.gradients()
    # Independent directional derivatives in all ten physical coordinates.
    xyz = np.indices(grid().shape)[::-1].reshape(3, -1).T

    def pairing(row):
        r = xyz-row[1:4]
        return row[0] * np.sum(dx.ravel()*np.exp(-.5*((r @ precision(row))*r).sum(1)))

    for i, j in np.ndindex(grad.shape):
        h = np.eye(10)[j]*1.e-5
        ref = (pairing(g[i]+h)-pairing(g[i]-h))/2.e-5
        assert grad[i, j] == pytest.approx(ref, rel=2.e-7, abs=5.e-9)
    rates = np.arange(10)*.0001
    f.step(P.GaussianOptimizer("sgd", rates=rates))
    np.testing.assert_allclose(f.components(), g-rates*grad, atol=1.e-14)
    with pytest.raises(ValueError, match="fresh"):
        f.step(P.GaussianOptimizer("sgd", amplitude=.1))
    with pytest.raises(ValueError, match="fresh"):
        f.gradients()


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("shape", [(1, 27, 28), (7, 32, 44), (14, 35, 40)])
def test_volume_seed_and_shared_footprint(device, shape):
    grid = P.Grid(shape, (0., 0., 0.))
    rng = np.random.default_rng(17)
    x = rng.normal(size=shape).astype("f")
    f = P.GaussianField.from_volume(grid, x, pitch=(2, 2, 3), sigma=(1.2, 1.2, 1.8),
                                    threshold=.05, device=device)
    assert len(f) > 128
    g = f.components()
    other = P.GaussianField(grid, g, device=device)
    # The first and last Z support and XY edges are clipped. After a
    # selective update both shared and moved ellipsoids are present.
    mask = np.full(len(f), AMP, dtype=np.uint8)
    mask[::5] = ALL
    mask[::7] = 0
    for field in (f, other):
        field.set_trainable(mask)
    for groups in (AMP, ALL, ALL):
        np.testing.assert_array_equal(f.render(), other.render())
        derivative = rng.normal(size=shape).astype("f")
        f.backward_volume(derivative, groups)
        other.backward_volume(derivative, groups)
        np.testing.assert_allclose(f.gradients(), other.gradients(), rtol=2.e-12, atol=2.e-13)
        opt = P.GaussianOptimizer("sgd", amplitude=.0001, position=.0005, covariance=.001)
        f.step(opt)
        other.step(opt)
    np.testing.assert_array_equal(f.components()[::7], g[::7])


@pytest.mark.parametrize("device", tomo.devices())
def test_seed_block_normalization(device):
    x = np.arange(5*6*8, dtype="f").reshape(5, 6, 8)-32.
    v = P.Grid(x.shape, (3, 5, 4), spacing=(1., -2., 1.))
    coarse = P.gaussian_lattice_grid(v, (2, 3, 2))
    np.testing.assert_array_equal(coarse.shape, (3, 2, 4))
    np.testing.assert_array_equal(coarse.origin, (3.5, 3, 4))
    f = P.GaussianField.from_volume(v, x, device=device, pitch=(2, 3, 2), sigma=(1., 2., .75),
                                    threshold=4, positive=True, average_z=False)
    z, y, k = np.indices(coarse.shape)
    expected = x[::2].reshape(3, 2, 3, 4, 2).mean((2, 4))
    mask = expected > 4
    g = f.components()
    np.testing.assert_allclose(g[:, 0], expected[mask].astype("d")*12/((2*np.pi)**1.5*1.5), rtol=1.e-14)
    np.testing.assert_array_equal(g[:, 1:4], np.stack([2*k+.5, 3*y+1, 2*z], axis=-1)[mask])
    np.testing.assert_array_equal(g[:, 4:], np.tile([1., 0., 2., 0., 0., .75], (len(g), 1)))


@pytest.mark.parametrize("device", tomo.devices())
def test_frozen_rows_optimizer_history_and_schedule(device):
    a, b = mixture()
    initial = np.stack((a, a, b))
    f = P.GaussianField(grid(), initial, device=device)
    opt = P.GaussianOptimizer("adam", amplitude=.02, position=.01, covariance=.005)
    dx = np.ones(grid().shape, "f")
    mask = np.array([0, AMP, POS | COV], dtype="u1")
    f.set_trainable(mask)
    f.backward_volume(dx)
    gradient = f.gradients()
    np.testing.assert_array_equal(gradient[0], 0)
    np.testing.assert_array_equal(gradient[1, 1:], 0)
    assert gradient[2, 0] == 0.
    f.step(opt)
    updated = f.components()
    np.testing.assert_array_equal(updated[0], a)
    np.testing.assert_array_equal(updated[1, 1:], a[1:])
    assert updated[2, 0] == b[0]
    assert updated[1, 0] != a[0]
    # Reactivation starts a parameter's clock with its first actual update.
    f.set_trainable(np.array([AMP, 0, 0], dtype="u1"))
    f.backward_volume(dx)
    f.step(opt)
    np.testing.assert_array_equal(f.components()[0], updated[1])
    np.testing.assert_array_equal(f.components()[1:], updated[1:])
    data = scans(device)
    m = P.GaussianBatch(data)
    f = P.GaussianField(grid(), initial, device=device)
    other = P.GaussianField(grid(), initial, device=device)
    schedule = [AMP, POS, COV, ALL]
    values = m.optimize(f, opt, schedule)
    for value, group in zip(values, schedule, strict=True):
        assert m.differentiate(other, groups=group) == value
        other.step(opt)
    np.testing.assert_array_equal(f.components(), other.components())
    # Reset clocks and moments when switching optimizer families.
    m.optimize(f, P.GaussianOptimizer("sgd", amplitude=.001), [AMP])
    ref = P.GaussianField(grid(), f.components(), device=device)
    m.optimize(ref, opt, [ALL])
    m.optimize(f, opt, [ALL])
    np.testing.assert_array_equal(f.components(), ref.components())


def moments(g):
    mass = g[:, 0]*g[:, 4]*g[:, 6]*g[:, 9]
    centre = np.average(g[:, 1:4], axis=0, weights=mass)
    d = g[:, 1:4]-centre
    cov = np.array([np.linalg.inv(precision(row)) for row in g])
    return mass.sum(), centre, np.average(cov + d[:, :, None]*d[:, None, :], axis=0, weights=mass)


@pytest.mark.parametrize("device", tomo.devices())
def test_topology_moments_and_rollback(device):
    original = mixture()[0:1]
    f = P.GaussianField(grid(), original, device=device)
    with pytest.raises(ValueError, match="cap"):
        f.adapt(split_above=1., max_components=1)
    with pytest.raises(ValueError, match="empty"):
        f.adapt(prune_below=1.)
    np.testing.assert_array_equal(original, f.components())
    assert f.adapt(split_above=1.) == {"pruned": 0, "split": 1, "merged": 0}
    assert len(f) == 2
    for a, b in zip(moments(f.components()), moments(original), strict=True):
        np.testing.assert_allclose(a, b, rtol=1.e-13, atol=1.e-13)
    assert f.adapt(merge_within=3.)["merged"] == 1
    np.testing.assert_allclose(f.components(), original, atol=1.e-13)
    # A tie chooses the first partner, across hash bins. Never merge
    # opposite signs or a frozen component, even at identical centres.
    g = np.repeat(original, 5, axis=0)
    g[:, 1] = [8, 7, 9, 8, 8]
    g[3, 0] *= -1
    f = P.GaussianField(grid(), g, device=device)
    f.set_trainable(np.array([7, 7, 7, 7, 0], dtype="u1"))
    assert f.adapt(merge_within=1.)["merged"] == 1
    np.testing.assert_array_equal(f.components()[:, 1], [7.5, 9., 8., 8.])
    np.testing.assert_array_equal(f.trainable(), [7, 7, 7, 0])


@pytest.mark.parametrize("device", tomo.devices())
def test_adaptation_preserves_survivor_state(device):
    g = np.repeat(mixture()[0:1], 4, axis=0)
    g[:, 1] = [1., 9., 17., 25.]
    g[0, 0] = .002
    g[2, 4] = 4.
    f = P.GaussianField(grid(), g, device=device)
    reference = P.GaussianField(grid(), g[[1, 3]], device=device)
    opt = P.GaussianOptimizer(amplitude=.0001, position=.01, covariance=.001)
    rng = np.random.default_rng(87)
    before, after = rng.normal(size=(2, *grid().shape)).astype("f")
    for model in (f, reference):
        model.backward_volume(before)
        model.step(opt)
    assert f.adapt(prune_below=.01, split_above=3.) == {"pruned": 1, "split": 1, "merged": 0}
    children = P.GaussianField(grid(), f.components()[1:3], device=device)
    for model in (f, reference, children):
        model.backward_volume(after)
        model.step(opt)
    np.testing.assert_array_equal(f.components()[[0, 3]], reference.components())
    np.testing.assert_array_equal(f.components()[1:3], children.components())


@pytest.mark.parametrize("device", tomo.devices())
def test_projection_objective_callback(device):
    data = scans(device)
    f = P.GaussianField(grid(), mixture(), device=device)
    batch = P.GaussianBatch(data)
    val = batch.differentiate(f)
    gradient = f.gradients()
    if device == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("no CUDA tensor consumer")

    def custom(prediction, measured, weight):
        # Exercise a different scaling and a borrowed CPU or CUDA view.
        if device == "cpu":
            assert not prediction.flags.writeable
            err = np.nan_to_num(prediction.astype("d")-measured)
            return (weight*err**2).sum(), (2*weight*err).astype("f")
        a, b, w = map(torch.utils.dlpack.from_dlpack, (prediction, measured, weight))
        assert a.is_cuda and b.is_cuda and w.is_cuda
        err = torch.nan_to_num(a.double()-b)
        return (w*err.square()).sum().item(), (2*w*err).float()

    assert batch.differentiate(f, loss=custom) == pytest.approx(2*val, rel=1.e-12)
    np.testing.assert_allclose(f.gradients(), 2*gradient, rtol=1.e-10, atol=2.e-12)
    with pytest.raises(ValueError, match="derivative"):
        batch.differentiate(f, loss=lambda *_: (1., np.zeros(8, dtype="f")))
    with pytest.raises(ValueError, match="fresh"):
        f.gradients()


@pytest.mark.parametrize("device", tomo.devices())
def test_constraints_and_invalid_inputs(device):
    g = mixture()
    f = P.GaussianField(grid(), g, device=device)
    x = np.ones(grid().shape, "f")
    with pytest.raises(ValueError, match="sigma"):
        P.GaussianField.from_volume(grid(), x, device=device, sigma=(1., 0., 1.))
    with pytest.raises(ValueError, match="nonempty"):
        P.GaussianField.from_volume(grid(), x, device=device, threshold=2.)
    for bad in ([0], [0, 8]):
        with pytest.raises(ValueError, match="mask"):
            f.set_trainable(np.array(bad, dtype="u1"))
    with pytest.raises(ValueError, match="shape"):
        f.backward_volume(x[1:])
    with pytest.raises(ValueError, match="groups"):
        f.backward_volume(x, 8)
    batch = P.GaussianBatch(scans(device))
    with pytest.raises(ValueError, match="learning rates"):
        batch.optimize(f, P.GaussianOptimizer(amplitude=.01), [AMP, COV])
    # An invalid schedule is rejected before even the first update.
    np.testing.assert_array_equal(f.components(), g)
    f.backward_volume(x, AMP)
    with pytest.raises(ValueError, match="learning rates"):
        f.step(P.GaussianOptimizer(amplitude=-1))
    f.backward_volume(x*np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        f.step(P.GaussianOptimizer(amplitude=.1))
    np.testing.assert_array_equal(f.components(), g)
    f.backward_volume(x)
    f.step(P.GaussianOptimizer("sgd", amplitude=10., covariance=10., positive=True, min_diagonal=.01))
    assert np.all(f.components()[:, 0] >= 0)
    assert np.all(f.components()[:, [4, 6, 9]] >= .01)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("positive", [False, True])
def test_extract_frozen_components(device, positive):
    array, host = native_arrays(device)
    shape = (9, 32, 44)
    domain = P.Grid(shape, (0., 0., 0.))
    rng = np.random.default_rng(12833)
    x = rng.normal(size=shape).astype("f")
    if positive:
        x = np.abs(x)
    options = dict(device=device, pitch=(2, 2, 3), sigma=(1.2, 1.2, 1.8))
    ref, compact = [P.GaussianField.from_volume(domain, x, **options) for _ in range(2)]
    opt = P.GaussianOptimizer("adam", amplitude=.002, position=.01, covariance=.005, positive=positive)
    # Mix shared seed footprints and individually moved rows.
    move = np.resize(np.array([ALL, AMP], dtype="u1"), len(ref))
    mask = np.resize(np.array([0, 0, AMP, POS, COV, ALL], dtype="u1"), len(ref))
    active = mask != 0
    derivative = rng.normal(size=shape).astype("f")
    for field in [ref, compact]:
        field.set_trainable(move)
        field.backward_volume(derivative)
        field.step(opt)
        field.set_trainable(mask)
    out = array(np.full(shape, np.nan, dtype="f"))
    compact.backward_volume(derivative)
    assert compact.extract_frozen_into(out) == np.count_nonzero(~active)
    with pytest.raises(ValueError, match="fresh"):
        compact.gradients()
    frozen = host(out).copy()
    expected = P.GaussianField(domain, ref.components()[~active], device=device)
    np.testing.assert_allclose(frozen, expected.render(), atol=1.e-7, rtol=1.e-6)
    if positive:
        assert frozen.min() >= 0
    np.testing.assert_array_equal(compact.trainable(), mask[active])
    for _ in range(3):
        np.testing.assert_array_equal(ref.components()[active], compact.components())
        np.testing.assert_allclose(frozen + compact.render(), ref.render(), atol=2.e-7, rtol=1.e-6)
        derivative = rng.normal(size=shape).astype("f")
        for field in [ref, compact]:
            field.backward_volume(derivative)
            field.step(opt)
    np.testing.assert_array_equal(ref.components()[active], compact.components())
    # An empty selection clears the destination and keeps all rows.
    assert compact.extract_frozen_into(out) == 0
    np.testing.assert_array_equal(host(out), 0.)
    compact.set_trainable(np.zeros(len(compact), dtype="u1"))
    with pytest.raises(ValueError, match="empty"):
        compact.extract_frozen_into(out)
    with pytest.raises(ValueError, match="shape"):
        compact.extract_frozen_into(out[1:])
    np.testing.assert_array_equal(ref.components()[active], compact.components())


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("shape,pitch,sigma", [
    ((9, 17, 22), (1, 1, 2), (.6, .55, 1.2)),
    ((7, 13, 11), (1, 1, 1), (.32, .32, .32)),
    ((6, 11, 14), (3, 4, 2), (1.6, 2., 1.)),
    ((1, 13, 19), (4, 2, 1), (.35, .8, .6)),
    ((3, 4, 5), (8, 16, 8), (4., 9., 4.)),
])
def test_lattice_peak_render_and_adjoint(device, shape, pitch, sigma):
    array, host = native_arrays(device)
    g = P.Grid(shape, (2., -1., 4.), spacing=(1., -2., .5))
    plan = P.GaussianLattice(g, pitch, sigma, device=device)
    centres = P.gaussian_lattice_grid(g, pitch)
    assert plan.centres.shape == centres.shape and plan.centres.origin == centres.origin
    assert plan.grid.shape == g.shape and plan.device == device
    rng = np.random.default_rng(771)
    a = rng.standard_normal(centres.shape).astype("f")
    v = rng.standard_normal(shape).astype("f")
    # Explicit per-axis matrices in double, including fractional centres
    # and edge clipping. Peaks are independent and may have either sign.
    matrices = []
    for n, m, step, width in zip(shape, a.shape, pitch[::-1], sigma[::-1]):
        x = np.arange(m)*step + .5*((n-1) % step)
        t = (np.arange(n)[:, None]-x)/width
        matrices.append(np.where(np.abs(t) <= 6, np.exp(-.5*t**2), 0.))
    expected = np.einsum("zi,yj,xk,ijk->zyx", *matrices, a, optimize=True)
    grad = np.einsum("zi,yj,xk,zyx->ijk", *matrices, v, optimize=True)
    out, result = array(np.empty_like(v)), array(np.empty_like(a))
    for sign in (1, -1):
        plan.render_into(array(sign*a), out)
        plan.adjoint_into(array(sign*v), result)
        np.testing.assert_allclose(host(out), sign*expected, atol=7.e-7, rtol=2.e-6)
        np.testing.assert_allclose(host(result), sign*grad, atol=2.e-6, rtol=2.e-6)
    with pytest.raises(ValueError, match="shape"):
        plan.render_into(result[0], out)
    with pytest.raises(ValueError, match="overlap"):
        plan.render_into(out.reshape(-1)[-a.size:].reshape(a.shape), out)
    with pytest.raises(ValueError, match="overlap"):
        plan.adjoint_into(out, out.reshape(-1)[-a.size:].reshape(a.shape))
    with pytest.raises(TypeError):
        plan.render_into(array(a.astype("d")), out)


def test_invalid_lattice():
    with pytest.raises(ValueError, match="pitch"):
        P.GaussianLattice(grid(), (1, 0, 2), (.6, .6, 1.2), device="cpu")
    for s in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="sigma"):
            P.GaussianLattice(grid(), (1, 1, 2), (s, .6, 1.2), device="cpu")


@pytest.mark.parametrize("device", tomo.devices())
def test_native_array_inputs_and_outputs(device):
    array, host = native_arrays(device)
    op = scans(device)[0].plan
    x = P.gaussian_volume(grid(), mixture(), device=device)
    kwargs = dict(device=device, pitch=(3, 3, 2), sigma=(1.8, 1.8, 1.2), threshold=.01)
    model = P.GaussianField.from_volume(grid(), array(x), **kwargs)
    baseline = P.GaussianField.from_volume(grid(), x, **kwargs)
    table = array(np.empty((len(model), 10), "d"))
    model.components_into(table)
    np.testing.assert_array_equal(host(table), baseline.components())
    mask = np.full(len(model), ALL, "u1")
    mask[::3] = 0
    model.set_trainable(array(mask))
    np.testing.assert_array_equal(model.trainable(), mask)
    with pytest.raises(ValueError, match="mask"):
        model.set_trainable(array(mask + 8))
    np.testing.assert_array_equal(model.trainable(), mask)
    volume = array(np.empty_like(x))
    model.render_into(volume)
    np.testing.assert_array_equal(host(volume), model.render())
    y = model.forward(op)
    projection = array(np.empty_like(y))
    model.forward_into(op, projection)
    np.testing.assert_array_equal(host(projection), y)
    for group in (AMP, ALL):
        model.backward(op, projection, group)
        model.gradients_into(table)
        np.testing.assert_array_equal(host(table), model.gradients())
        model.backward_volume(array(op.adjoint(y)), group)
        np.testing.assert_array_equal(host(table), model.gradients())
    with pytest.raises(ValueError, match="shape"):
        model.render_into(array(np.empty_like(x[1:])))

    # A caller can now project a sum of moving and cached densities without
    # transferring either the combined volume or the derivative to the host.
    for entry in scans(device):
        op = entry.plan
        y = op.forward(x)
        projection = array(np.empty_like(y))
        assert op.forward_into(array(x), projection) is None
        np.testing.assert_array_equal(host(projection), y)
        op.adjoint_into(projection, volume)
        np.testing.assert_array_equal(host(volume), op.adjoint(y))
        if op.uses_fourier:
            op.filtered_backproject_into(projection, volume, [0., 1.])
            np.testing.assert_array_equal(host(volume), op.filtered_backproject(y, [0., 1.]))

        with pytest.raises(ValueError, match="output shape"):
            op.forward_into(volume, projection[:1])
        with pytest.raises(ValueError, match="input shape"):
            op.adjoint_into(projection[:1], volume)
        with pytest.raises(TypeError):
            op.forward_into(volume, array(np.empty_like(y, dtype="d")))
        with pytest.raises(TypeError):
            op.adjoint_into(projection, volume[:, :, ::2])
        overlap = volume.reshape(-1)[3:3+y.size].reshape(y.shape)
        with pytest.raises(ValueError, match="overlap"):
            op.forward_into(volume, overlap)
        with pytest.raises(ValueError, match="overlap"):
            op.adjoint_into(overlap, volume)
        if device == "cuda":
            with pytest.raises(ValueError, match="device"):
                op.forward_into(x, projection)
        else:
            projection.flags.writeable = False
            with pytest.raises(TypeError):
                op.forward_into(volume, projection)


@pytest.mark.parametrize("device", tomo.devices())
def test_column_order_preserves_fixed_point_sums(device):
    # Signed, almost-cancelling pairs expose small rounding differences.
    rng = np.random.default_rng(1938)
    g = P.Grid((24, 37, 53), (0., 0., 0.))
    anchors = rng.normal(0, .25, (32, 10))
    anchors[:, 0] = .125
    anchors[:, 1:4] = rng.uniform(0, g.shape[::-1], (len(anchors), 3))
    anchors[:, [4, 6, 9]] = rng.uniform(.7, 2.8, (len(anchors), 3))
    groups = np.repeat(anchors[:, None, :], 8, axis=1)
    groups[:, 1::2, 0] *= -1
    groups[:, :, 1:4] += rng.normal(0, 1.e-9, groups[:, :, 1:4].shape)
    grouped = P.GaussianField(g, groups.reshape(-1, 10), device=device)
    interleaved = P.GaussianField(g, groups.transpose(1, 0, 2).copy().reshape(-1, 10), device=device)
    a = grouped.render()
    assert np.any(a)
    np.testing.assert_array_equal(interleaved.render(), a)


@pytest.mark.parametrize("device", tomo.devices())
def test_scatter_rounding_at_half_integers(device):
    # An off-grid peak fixes the unit. Every other absolute peak is
    # smaller than half an ulp of that first summand in the peak bound.
    unit = 1.72931
    half = (np.arange(256) + .5)*unit
    a = np.stack([np.nextafter(half, -np.inf), half, np.nextafter(half, np.inf)])
    peaks = np.concatenate((a, -a))
    expected = np.rint(peaks/unit)
    assert np.any(expected != np.rint(peaks*(1./unit)))
    v = P.Grid((2, *peaks.shape), (0, 0, 0))
    rows = np.zeros((peaks.size+1, 10))
    rows[:, [4, 6, 9]] = .6
    rows[0, :2] = (unit*2**62, -100.)
    rows[1:, 0] = peaks.ravel()
    rows[1:, 1:3] = np.indices(peaks.shape)[::-1].reshape(2, -1).T
    # The centre is at Z=0, so the first recurrence sample is exactly one.
    out = P.GaussianField(v, rows, device=device, cutoff=1.).render()
    np.testing.assert_array_equal(out[0], (expected*unit).astype("f"))
    np.testing.assert_array_equal(out[1], 0.)


@pytest.mark.parametrize("device", tomo.devices())
def test_rotated_column_recurrence(device):
    # Include several re-anchoring intervals, tilted supports, and partial
    # ellipsoids outside the grid. Check the independent direct exponential.
    rng = np.random.default_rng(4817)
    v = P.Grid((37, 43, 61), (-30., 21., 1.5), spacing=(1., -1., 1.), length_unit=.001)
    ac, geom = complex_geometry()
    d = P.Detector(views([1, 3, 12, 38]), (14, 44))
    op = P.Projector(ac, geom, v, d, device=device)
    scan = P.JointScan(op, rng.normal(size=d.shape).astype("f"))
    batch = P.GaussianBatch([scan])
    g = rng.normal(size=(128, 10))
    g[:, 1:4] = rng.uniform(-4, np.array(v.shape)[::-1]+4, size=(len(g), 3))
    g[:, [4, 6, 9]] = np.exp(rng.uniform(-1.2, 1.5, (len(g), 3)))
    for cutoff in (2.5, 6., 8.):
        f = P.GaussianField(v, g, device=device, cutoff=cutoff)
        expected = P.gaussian_volume(v, g, device=device, cutoff=cutoff)
        np.testing.assert_allclose(f.render(), expected, rtol=1.e-7, atol=1.e-9)
        value, grad = P.gaussian_loss([scan], g, cutoff=cutoff, sampled=True)
        assert batch.differentiate(f) == pytest.approx(value, rel=1.e-11)
        np.testing.assert_allclose(f.gradients(), grad, rtol=1.e-9, atol=1.e-12)


@pytest.mark.parametrize("device", tomo.devices())
def test_branch_and_restore_masks_topology_and_moments(device):
    # Exercise a cached seed footprint, partial per-row clocks and multiple
    # restores after both in-place changes and changes to the number of rows.
    shape = (4, 10, 12)
    v = P.Grid(shape, (0, 0, 0))
    rng = np.random.default_rng(870)
    x = rng.uniform(.03, .1, shape).astype("f")
    f = P.GaussianField.from_volume(v, x, device=device, cutoff=3)
    step = P.GaussianOptimizer(amplitude=.001, position=.02, covariance=.004, beta1=.8)
    start = f.snapshot()
    mask = (np.arange(len(f)) % 8).astype("u1")
    f.set_trainable(mask)
    for group in (AMP, POS, ALL):
        f.backward_volume(rng.normal(size=shape).astype("f"), group)
        f.step(step)
    saved = f.snapshot()
    assert len(saved) == len(f) and saved.nbytes > start.nbytes >= f.components().nbytes
    base, volume = f.components(), f.render()
    dx = rng.normal(size=shape).astype("f")

    def branch():
        f.set_trainable(np.full(len(f), ALL, "u1"))
        for sign in (1, -1):
            f.backward_volume(dx*sign)
            f.step(step)
        return f.components()

    expected = branch()
    for topology in (False, True):
        f.set_trainable(mask)
        if topology:
            to, _ = native_arrays(device)
            assert f.extract_frozen_into(to(np.empty(shape, "f"))) > 0
        f.backward_volume(dx)
        f.step(P.GaussianOptimizer("sgd", amplitude=.01))
        f.backward_volume(dx)
        f.restore(saved)
        with pytest.raises(ValueError, match="fresh"):
            f.step(step)
        np.testing.assert_array_equal(f.components(), base)
        np.testing.assert_array_equal(f.trainable(), mask)
        np.testing.assert_array_equal(f.render(), volume)
        np.testing.assert_array_equal(branch(), expected)
    g = P.GaussianField.from_volume(v, x, device=device, cutoff=3)
    with pytest.raises(ValueError, match="belong"):
        g.restore(saved)
    f.restore(start)
    np.testing.assert_array_equal(f.render(), g.render())
    for field in (f, g):
        field.backward_volume(dx)
        field.step(step)
    np.testing.assert_array_equal(f.components(), g.components())


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("group", [AMP, ALL])
def test_optional_checkpoint_gradient_for_optimizer_forks(device, group):
    f = P.GaussianField(grid(), mixture(), device=device)
    with pytest.raises(ValueError, match="fresh"):
        f.snapshot(include_gradient=True)
    x = np.ones(grid().shape, "f")
    f.backward_volume(x, group)
    g = f.gradients()
    saved = f.snapshot(include_gradient=True)
    assert saved.nbytes == f.snapshot().nbytes + (len(f)*8 if group == AMP else g.nbytes)
    for optimizer in (P.GaussianOptimizer(amplitude=.01),
                      P.GaussianOptimizer("sgd", amplitude=.05, position=.01, covariance=.001)):
        f.restore(saved)
        np.testing.assert_array_equal(f.gradients(), g)
        f.step(optimizer)
        expected = f.components()
        f.restore(saved)
        f.backward_volume(x, group)
        f.step(optimizer)
        np.testing.assert_array_equal(f.components(), expected)
        f.backward_volume(-x, ALL if group == AMP else AMP)


@pytest.mark.parametrize("device", tomo.devices())
def test_cache_lifetime_callbacks_and_live_volume(device):
    to, host = native_arrays(device)
    data = scans(device)
    f = P.GaussianField(grid(), mixture(), device=device)
    b = P.GaussianBatch(data)
    cache = b.project(f)
    val = b.differentiate(f)
    grad = f.gradients()
    x, out = to(f.render()), to(np.empty(grid().shape, "f"))
    cached_volume = b.project_volume(x)
    assert cache.nbytes == sum(s.values.nbytes for s in data)
    assert b.differentiate_volume_into(x, out) == val
    expected = host(out).copy()
    x *= 0
    assert b.project_volume(x).score() != val
    f.step(P.GaussianOptimizer(amplitude=.01))
    assert b.project(f).score() != val
    del data, b
    gc.collect()
    assert cache.device == device
    for p in (cache, cached_volume):
        assert p.score() == pytest.approx(val, rel=1.e-12)
        assert p.adjoint_into(out) == p.score()
        np.testing.assert_array_equal(host(out), expected)
        values = []
        def custom(pred, obs, w):
            if device == "cuda":
                import torch
                pred, obs, w = map(torch.utils.dlpack.from_dlpack, (pred, obs, w))
                r = torch.nan_to_num(pred.double() - obs)
                return (r.square()*w).sum().item(), (2*w*r).float()
            assert not pred.flags.writeable
            values.append(pred)
            r = np.nan_to_num(pred.astype("d") - obs)
            return (r*r*w).sum(), (2*w*r).astype("f")
        assert p.score(custom) == pytest.approx(2*val)
        assert p.score(lambda *args: custom(*args)[0]) == pytest.approx(2*val)
        assert p.adjoint_into(out, loss=custom) == pytest.approx(2*val)
        np.testing.assert_allclose(host(out), 2*expected, atol=2.e-7, rtol=1.e-6)
        with pytest.raises(ValueError, match="derivative"):
            p.adjoint_into(out, loss=lambda *_: 1.)
        with pytest.raises(ValueError, match="non-finite"):
            p.score(lambda *_: float("nan"))
        assert p.score() == pytest.approx(val, rel=1.e-12)
    # Pull the volume derivative back on the original field.
    f = P.GaussianField(grid(), mixture(), device=device)
    cache.adjoint_into(out)
    f.backward_volume(out)
    np.testing.assert_allclose(f.gradients(), grad, atol=2.e-12, rtol=1.e-11)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("line,huber,differences", [(1., 0., []), (0., 0., [(42, .6)]),
                                                    (.015, 0., [(1, .5), (4, 1.)]),
                                                    (.5, .025, [(1, 2.), (3, .7), (5, .3)])])
def test_detector_loss_value_gradient_and_row_boundaries(device, line, huber, differences):
    to, host = native_arrays(device)
    data = scans(device)
    f = P.GaussianField(grid(), mixture(), device=device)
    b = P.GaussianBatch(data)
    p = b.project(f)
    loss = P.GaussianDetectorLoss(line=line, offset=-.0123, differences=differences, huber=huber)
    expected = np.zeros(grid().shape, "f")
    value = 0.

    def term(x, w):
        abs_x = np.abs(x)
        capped = np.minimum(abs_x, huber) if huber else abs_x
        return np.sum(w*capped*(abs_x-.5*capped)), w*capped*np.sign(x)

    for s in data:
        r = np.nan_to_num(f.forward(s.plan).astype("d")-s.values)
        w = (s.weights*s.weight).astype("d")
        v, g = term(r+loss.offset, line*w)
        value += v
        for lag, scale in differences:
            v, edge = term(r[..., lag:]-r[..., :-lag], scale*np.minimum(w[..., lag:], w[..., :-lag]))
            value += v
            g[..., lag:] += edge
            g[..., :-lag] -= edge
        expected += s.plan.adjoint(g.astype("f"))
    out = to(np.empty(grid().shape, "f"))
    assert p.score(loss) == pytest.approx(value, rel=1.e-12)
    assert p.adjoint_into(out, loss=loss) == pytest.approx(value, rel=1.e-12)
    np.testing.assert_allclose(host(out), expected, atol=2.e-7, rtol=1.e-6)
    f.backward_volume(expected)
    grad = f.gradients()
    assert b.differentiate(f, loss=loss) == pytest.approx(value, rel=1.e-12)
    np.testing.assert_allclose(f.gradients(), grad, rtol=1.e-6, atol=2.e-7)
    assert p.score(loss) == pytest.approx(value, rel=1.e-12)


@pytest.mark.parametrize("filtered", [False, True])
def test_detector_lags_and_response_pullback(device, filtered):
    to, host = native_arrays(device)
    data = scans(device)
    field = P.GaussianField(grid(), mixture(), device=device)
    batch = P.GaussianBatch(data)
    cached = batch.project(field)
    original = cached.score()
    edges = [(1, 0, 2.), (2, 0, 1.), (12, -42, .5), (3, 7, .375), (0, 4, 1.)]
    base = P.GaussianDetectorLoss(line=.005, offset=.017, differences=[(1, 2.)],
                                  differences_2d=edges, huber=.008)
    assert base.differences_2d == edges
    filt = P.detector_response((13, 43), energy_kev=116., distance_m=0., pixel_size_m=8.64e-6,
                               delta_beta=0., sigma=.85, column_phase="1:0.65:0:0/0.3:-1.2:1:2",
                               padding=16, device=device)
    objective = P.GaussianDetectorResponse(filt, base) if filtered else base
    cost = 0.
    expected = np.zeros(grid().shape, "f")

    def huber(x, weight):
        slope = np.clip(x, -base.huber, base.huber)
        return np.sum(weight * slope * (x - .5*slope)), weight * slope

    for scan in data:
        prediction = field.forward(scan.plan)
        z = filt.apply(prediction) if filtered else prediction
        r = np.nan_to_num(z.astype("d") - scan.values)
        w = (scan.weight * scan.weights).astype("d")
        value, grad = huber(r + base.offset, base.line * w)
        cost += value
        for dy, dx, a in [(0, 1, 2.), *edges]:
            lo = np.s_[:, :13-dy, max(0, -dx):43-max(0, dx)]
            hi = np.s_[:, dy:, max(0, dx):43-max(0, -dx)]
            value, edge = huber(r[hi] - r[lo], a * np.minimum(w[lo], w[hi]))
            cost += value
            grad[hi] += edge
            grad[lo] -= edge
        if filtered:
            # Independent dot-product check for a complex, non-even response.
            dual = filt.adjoint(grad.astype("f"))
            np.testing.assert_allclose(np.sum(grad*z), np.sum(dual.astype("d")*prediction), atol=2.e-6)
        else:
            dual = grad.astype("f")
        expected += scan.plan.adjoint(dual)
    out = to(np.empty(grid().shape, "f"))
    assert cached.score(objective) == pytest.approx(cost, rel=2.e-10)
    assert cached.adjoint_into(out, loss=objective) == pytest.approx(cost, rel=2.e-10)
    np.testing.assert_allclose(host(out), expected, rtol=2.e-6, atol=3.e-7)
    assert batch.differentiate(field, loss=objective) == pytest.approx(cost, rel=2.e-10)
    assert cached.score() == original


def test_detector_lags_across_reduction_strides():
    # More than three CPU reduction strides. A masked column must advance
    # the row position too, including when a lane crosses a row boundary.
    ac, geom = complex_geometry()
    d = P.Detector(views(range(56)), (13, 43))
    plan = P.Projector(ac, geom, grid(), d, device="cpu")
    x = np.zeros(grid().shape, "f")
    y = np.arange(np.prod(d.shape)).reshape(d.shape).astype("f") % 32
    w = np.ones_like(y)
    w[..., ::17] = 0
    y[w == 0] = np.nan
    p = P.GaussianBatch([P.JointScan(plan, y, w)]).project_volume(x)
    for lag in (1, 11, 42):
        loss = P.GaussianDetectorLoss(line=0, differences=[(lag, 1.)])
        expected = .5*np.nansum((y[..., lag:]-y[..., :-lag])**2, dtype="d")
        assert p.score(loss) == expected
        assert p.adjoint_into(x, loss=loss) == expected
    for dy, dx in ((1, 0), (11, -4), (12, 42)):
        loss = P.GaussianDetectorLoss(line=0, differences_2d=[(dy, dx, 1.)])
        a = y[:, dy:, max(0, dx):43-max(0, -dx)]
        b = y[:, :13-dy, max(0, -dx):43-max(0, dx)]
        expected = .5*np.nansum((a-b)**2, dtype="d")
        assert p.score(loss) == expected
        assert p.adjoint_into(x, loss=loss) == expected


@pytest.mark.skipif("cuda" not in tomo.devices(), reason="requires a CUDA device")
def test_cached_score_waits_for_callback_streams():
    torch = pytest.importorskip("torch")
    f = P.GaussianField(grid(), mixture(), device="cuda")
    p = P.GaussianBatch(scans("cuda")[:1]).project(f)
    stream = torch.cuda.Stream()
    done = torch.cuda.Event()

    def score(pred, target, weights):
        with torch.cuda.stream(stream):
            x = torch.utils.dlpack.from_dlpack(pred)
            x.square().sum()
            done.record()
        return 1.

    assert p.score(score) == 1.
    assert done.query()


def test_detector_loss_validation():
    data = scans("cpu")
    s = data[0]
    b = P.GaussianBatch([P.JointScan(s.plan, np.nan_to_num(s.values))])
    x = np.zeros(grid().shape, "f")
    p = b.project_volume(x)
    assert p.score(P.GaussianDetectorLoss()) == p.score()
    for args in (dict(line=-1), dict(huber=-1), dict(offset=np.nan), dict(differences=[(0, 1.)]),
                 dict(differences=[(43, 1.)]), dict(line=0), dict(differences=[(1, -1.)]),
                 dict(differences=[(1, 1.)]*9), dict(differences_2d=[(0, 0, 1.)]),
                 dict(differences_2d=[(13, 0, 1.)]), dict(differences_2d=[(1, -43, 1.)]),
                 dict(differences_2d=[(-1, 2, 1.)]), dict(differences_2d=[(1, 0, np.inf)]),
                 dict(differences=[(1, 1.)]*8, differences_2d=[(1, 0, 1.)])):
        with pytest.raises(ValueError, match="detector|Huber"):
            p.score(P.GaussianDetectorLoss(**args))
    bad = P.detector_response((14, 43), energy_kev=100., distance_m=0., pixel_size_m=8.e-6,
                              delta_beta=0., sigma=1., device="cpu")
    with pytest.raises(ValueError, match="window shape"):
        p.score(P.GaussianDetectorResponse(bad, P.GaussianDetectorLoss()))
    with pytest.raises(ValueError):
        b.project_volume(x[0])
    with pytest.raises(ValueError):
        p.adjoint_into(x[0])


@pytest.mark.parametrize("device", tomo.devices())
def test_gradient_comparison_at_a_fixed_field(device):
    table = mixture()
    table[1, 0] = 0
    f = P.GaussianField(grid(), table, device=device)
    dx = np.ones(grid().shape, "f")
    origin = f.snapshot()
    f.backward_volume(-dx)
    ref = f.snapshot(include_gradient=True)
    h = f.gradients()
    with pytest.raises(ValueError, match="gradient checkpoint"):
        f.compare_gradient(origin)
    f.backward_volume(dx)
    g = f.gradients()
    for positive in (False, True):
        results = f.compare_gradient(ref, positive=positive, min_diagonal=1.4)
        a = g.copy()
        if positive:
            a[1, 0] = 0
        for j in (4, 6, 9):
            a[(table[:, j] <= 1.4) & (a[:, j] > 0), j] = 0
        for group, sl in zip(("amplitude", "position", "covariance"),
                             (slice(0, 1), slice(1, 4), slice(4, 10)), strict=True):
            x, y = a[:, sl], h[:, sl]
            d = results[group]
            dot = (x*y).sum()
            assert d["norm"] == pytest.approx(np.linalg.norm(x))
            assert d["reference_norm"] == pytest.approx(np.linalg.norm(y))
            assert d["dot"] == pytest.approx(dot)
            assert d["max_abs"] == pytest.approx(np.abs(x).max())
            assert d["cosine"] == pytest.approx(dot/np.linalg.norm(x)/np.linalg.norm(y))
    f.backward_volume(dx, AMP)
    amp = f.snapshot(include_gradient=True)
    assert f.compare_gradient(ref)["position"]["cosine"] is None
    f.restore(ref)
    assert f.compare_gradient(amp)["amplitude"]["cosine"] == pytest.approx(-1.)
    f.step(P.GaussianOptimizer(amplitude=.01))
    f.backward_volume(dx)
    moved = f.snapshot(include_gradient=True)
    with pytest.raises(ValueError, match="same field state"):
        f.compare_gradient(ref)
    f.restore(origin)
    f.backward_volume(dx)
    assert f.compare_gradient(ref)["position"]["cosine"] == pytest.approx(-1.)
    f.step(P.GaussianOptimizer(amplitude=.02))
    f.backward_volume(dx)
    with pytest.raises(ValueError, match="same field state"):
        f.compare_gradient(moved)
    f.restore(ref)
    f.set_trainable(np.array([AMP, ALL], "u1"))
    f.backward_volume(dx)
    with pytest.raises(ValueError, match="same field state"):
        f.compare_gradient(ref)
