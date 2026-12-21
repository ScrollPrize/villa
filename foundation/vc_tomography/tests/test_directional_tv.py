import numpy as np
import pytest

import vc_tomography
from vc_tomography.regularization import DirectionalTV, DirectionalTVWeights

SHAPE = (9, 40, 34)


def sheets(shape=SHAPE, normal=(.6, .8, 0.), period=7., seed=5, noise=.01):
    """Parallel layers with the given normal (x, y, z), plus a little noise."""
    z, y, x = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    n = np.asarray(normal) / np.linalg.norm(normal)
    v = .05 + .04 * np.sin(2 * np.pi * (n[0] * x + n[1] * y + n[2] * z) / period)
    v += noise * np.random.default_rng(seed).standard_normal(shape)
    return np.ascontiguousarray(v, dtype=np.float32)


def smooth(a, sigma, axis):
    radius = int(np.ceil(3 * sigma))
    k = np.arange(-radius, radius + 1)
    taps = np.exp(-.5 * k * k / sigma**2)
    taps = (taps / taps.sum()).astype(np.float32)
    pad = [(0, 0)] * 3
    pad[axis] = (radius, radius)
    p = np.pad(a, pad, mode="edge")
    out = np.zeros_like(a)
    for j, t in enumerate(taps):
        index = [slice(None)] * 3
        index[axis] = slice(j, j + a.shape[axis])
        out += t * p[tuple(index)]
    return out


def reference_orientation(v, gradient_sigma, integration_sigma, floor):
    s = v
    for axis in (2, 1, 0):
        s = smooth(s, gradient_sigma, axis)
    # Gradient at the centre of the cell that starts at each voxel, ends replicated.
    p = np.pad(s, ((0, 1),) * 3, mode="edge")
    g = [np.zeros(v.shape, np.float32) for _ in range(3)]
    for k in (0, 1):
        for j in (0, 1):
            for h in (0, 1):
                corner = p[k:k + v.shape[0], j:j + v.shape[1], h:h + v.shape[2]]
                for axis, far in enumerate((h, j, k)):
                    g[axis] += np.float32(.25 if far else -.25) * corner
    J = np.empty(v.shape + (3, 3))
    for a in range(3):
        for b in range(a, 3):
            c = g[a] * g[b]
            for axis in (2, 1, 0):
                c = smooth(c, integration_sigma, axis)
            J[..., a, b] = J[..., b, a] = c
    mu, vectors = np.linalg.eigh(J)
    normal = vectors[..., :, 2]
    confidence = (mu[..., 2] - mu[..., 1]) / (mu[..., 2] + mu[..., 1] + floor)
    return normal, confidence


def reference_penalty(u, normals, confidence, w):
    """R and dR/du in float64 from the stored (quantised) field, or the isotropic penalty without one."""
    u = u.astype(np.float64)
    d = w.huber

    def huber(t):
        return np.where(t <= d, .5 * t * t / d, t - .5 * d)

    if normals is None:
        c = np.zeros(u.shape)
        n = np.zeros(u.shape + (3,))
    else:
        n = normals.astype(np.float64)
        length = np.linalg.norm(n, axis=-1)
        c = np.where(length > 0, confidence / 255., 0.)
        n = n / np.maximum(length, 1e-30)[..., None]
    # Forward differences at every voxel, zero past the last index.
    g = np.zeros(u.shape + (3,))
    g[:, :, :-1, 0] = u[:, :, 1:] - u[:, :, :-1]
    g[:, :-1, :, 1] = u[:, 1:] - u[:, :-1]
    g[:-1, :, :, 2] = u[1:] - u[:-1]
    size = np.linalg.norm(g, axis=-1)
    weight = (1 - c) * w.isotropic + c * w.normal
    value = (weight * huber(size)).sum()
    p = (weight / np.maximum(size, d))[..., None] * g
    slope = -p.sum(-1)
    slope[:, :, 1:] += p[:, :, :-1, 0]
    slope[:, 1:] += p[:, :-1, :, 1]
    slope[1:] += p[:-1, :, :, 2]
    # Gradient at the centre of each 2 x 2 x 2 cell and its part along the sheet.
    corner = lambda k, j, h: u[k:u.shape[0] - 1 + k, j:u.shape[1] - 1 + j, h:u.shape[2] - 1 + h]
    G = np.zeros(corner(0, 0, 0).shape + (3,))
    for k in (0, 1):
        for j in (0, 1):
            for h in (0, 1):
                for axis, far in enumerate((h, j, k)):
                    G[..., axis] += (.25 if far else -.25) * corner(k, j, h)
    nc, cc = n[:-1, :-1, :-1], c[:-1, :-1, :-1]
    t = G - (G * nc).sum(-1)[..., None] * nc
    along = np.linalg.norm(t, axis=-1)
    extra = max(w.tangent - w.normal, 0.)
    value += (cc * extra * huber(along)).sum()
    q = (cc * extra / np.maximum(along, d))[..., None] * t
    for k in (0, 1):
        for j in (0, 1):
            for h in (0, 1):
                target = slope[k:u.shape[0] - 1 + k, j:u.shape[1] - 1 + j, h:u.shape[2] - 1 + h]
                for axis, far in enumerate((h, j, k)):
                    target += (.25 if far else -.25) * q[..., axis]
    return value, slope


def test_orientation_matches_reference(device):
    v = sheets(noise=.004)
    tv = DirectionalTV(SHAPE, device=device)
    assert tv.device == device and tuple(tv.shape) == SHAPE and not tv.oriented
    tv.orient(v, gradient_sigma=.8, integration_sigma=1.6, floor=1e-6)
    assert tv.oriented
    normals, confidence = tv.orientation()
    assert normals.shape == SHAPE + (3,) and normals.dtype == np.int8
    assert confidence.shape == SHAPE and confidence.dtype == np.uint8
    expected, c = reference_orientation(v, .8, 1.6, 1e-6)
    unit = normals / np.maximum(np.linalg.norm(normals.astype(np.float64), axis=-1), 1e-30)[..., None]
    np.testing.assert_allclose(confidence / 255., c, atol=3e-3)
    sure = c > .5
    assert sure.mean() > .9
    # Stored to 1 / 127 per component. A normal and its opposite are the same direction.
    assert abs((unit * expected).sum(-1))[sure].min() > 1 - 3e-4
    assert abs((unit[sure] * np.array([.6, .8, 0.])).sum(-1)).mean() > .98


def test_orientation_ignores_block_size_and_flat_regions(device):
    v = sheets()
    v[:, :12] = .03
    tv = DirectionalTV(SHAPE, device=device)
    tv.orient(v, floor=1e-7)
    whole = tv.orientation()
    assert not whole[1][:, :2].any() and not whole[0][:, :2].any()  # rows beyond the two Gaussians' reach
    for rows in (1, 5, 17):
        tv.orient(v, floor=1e-7, block_rows=rows)
        for a, b in zip(whole, tv.orientation()):
            np.testing.assert_array_equal(a, b)
    tv.clear_orientation()
    assert not tv.oriented
    with pytest.raises(Exception, match="no orientation"):
        tv.orientation()


@pytest.mark.parametrize("directional", [False, True])
def test_penalty_and_gradient_match_reference(device, directional):
    v = sheets(noise=.006)
    w = DirectionalTVWeights(tangent=3., normal=.4, isotropic=.7, huber=.004)
    tv = DirectionalTV(SHAPE, device=device)
    field = (None, None)
    if directional:
        tv.orient(v, floor=1e-6)
        field = tv.orientation()
    value, slope = reference_penalty(v, *field, w)
    out = np.empty_like(v)
    assert tv.gradient_into(v, out, w) == pytest.approx(value, rel=2e-5)
    assert tv.value(v, w) == pytest.approx(value, rel=2e-5)
    assert tv.gradient_into(v, out, w, with_value=False) == 0
    np.testing.assert_allclose(out, slope, atol=2e-5 * abs(slope).max())
    # The gradient is the derivative of the value along an arbitrary direction.
    step = np.random.default_rng(2).standard_normal(SHAPE)
    h = 1e-4
    up = reference_penalty(v.astype(np.float64) + h * step, *field, w)[0]
    down = reference_penalty(v.astype(np.float64) - h * step, *field, w)[0]
    assert (out.astype(np.float64) * step).sum() == pytest.approx((up - down) / (2 * h), rel=2e-3)


def test_directional_penalty_prefers_smoothing_along_sheets(device):
    v = sheets(noise=0.)
    tv = DirectionalTV(SHAPE, device=device)
    tv.orient(v)
    # The along-sheet term alone against the total variation on oblique layers: 2 % in this small volume, nearly
    # all of it from the replicated ends (0.4 % in the interior, from storing the normal in 8 bits).
    along = DirectionalTVWeights(tangent=1., huber=1e-4)
    total = DirectionalTVWeights(tangent=1., normal=1., isotropic=1., huber=1e-4)
    assert tv.value(v, along) < .03 * tv.value(v, total)


def test_difference_scale(device):
    v = sheets()
    w = DirectionalTVWeights(isotropic=1., huber=.002)
    plain = DirectionalTV(SHAPE, device=device)
    scaled = DirectionalTV(SHAPE, device=device, difference_scale=(1., 1., 1e-6))
    assert plain.value(v, w) > scaled.value(v, w)
    # With no weight on z differences every plane is penalised on its own.
    per_plane = sum(DirectionalTV((1,) + SHAPE[1:], device=device).value(np.ascontiguousarray(v[k:k + 1]), w)
                    for k in range(SHAPE[0]))
    assert scaled.value(v, w) == pytest.approx(per_plane, rel=1e-4)


@pytest.mark.parametrize("directional", [False, True])
def test_prox_minimises_the_denoising_objective(device, directional):
    v = sheets(noise=.01)
    v[:, :3] -= .2  # negative values for the constraint
    w = DirectionalTVWeights(tangent=2., normal=.2, isotropic=.5, huber=.003)
    tv = DirectionalTV(SHAPE, device=device)
    if directional:
        tv.orient(np.maximum(v, 0), floor=1e-6)
    step = .02

    def objective(u):
        return .5 * ((u.astype(np.float64) - v) ** 2).sum() + step * tv.value(np.ascontiguousarray(u), w)

    out = np.empty_like(v)
    tv.prox_into(v, out, step, w, iterations=0)
    np.testing.assert_array_equal(out, v)
    previous = objective(v)
    for iterations in (2, 8, 40):
        tv.prox_into(v, out, step, w, iterations=iterations)
        value = objective(out)
        assert value < previous
        previous = value
    tv.prox_into(v, out, step, w, iterations=400)
    slope = np.empty_like(v)
    tv.gradient_into(out, slope, w)
    residual = (out - v) + step * slope
    assert abs(residual).max() < 2e-5
    # With the constraint, the slope vanishes where u > 0 and points into the bound where u = 0.
    tv.prox_into(v, out, step, w, iterations=400, positive=True)
    assert out.min() == 0 and (out == 0).any()
    tv.gradient_into(out, slope, w)
    residual = (out - v) + step * slope
    assert abs(residual[out > 0]).max() < 2e-5 and residual[out == 0].min() > -2e-5
    tv.release_scratch()


def test_invalid_arguments(device):
    tv = DirectionalTV(SHAPE, device=device)
    v = sheets()
    out = np.empty_like(v)
    with pytest.raises(Exception, match="shape"):
        tv.value(v[:, :-1].copy(), DirectionalTVWeights(isotropic=1.))
    with pytest.raises(Exception, match="Huber"):
        tv.value(v, DirectionalTVWeights(isotropic=1., huber=0.))
    with pytest.raises(Exception, match="weights"):
        tv.value(v, DirectionalTVWeights(isotropic=-1.))
    if device == "cpu":  # host arrays of a CUDA object are staged through separate device copies
        with pytest.raises(Exception, match="overlap"):
            tv.gradient_into(v, v, DirectionalTVWeights(isotropic=1.))
    with pytest.raises(Exception, match="smoothing width"):
        tv.orient(v, integration_sigma=9.)
    with pytest.raises(Exception, match="positive"):
        DirectionalTV((0, 4, 4), device=device)
    assert out.shape == SHAPE


@pytest.mark.skipif("cuda" not in vc_tomography.devices(), reason="requires a CUDA device")
def test_devices_agree():
    v = sheets(noise=.008)
    w = DirectionalTVWeights(tangent=3., normal=.3, isotropic=.6, huber=.004)
    results = []
    for device in ("cpu", "cuda"):
        tv = DirectionalTV(SHAPE, device=device)
        tv.orient(v, floor=1e-6)
        slope, smooth_volume = np.empty_like(v), np.empty_like(v)
        value = tv.gradient_into(v, slope, w)
        tv.prox_into(v, smooth_volume, .02, w, iterations=12, positive=True)
        results.append((tv.orientation(), value, slope, smooth_volume))
    (field_a, value_a, slope_a, prox_a), (field_b, value_b, slope_b, prox_b) = results
    # The eigenvector's cosine can round differently: at most one stored unit, in a few voxels.
    assert abs(field_a[0].astype(int) - field_b[0]).max() <= 1 and (field_a[0] != field_b[0]).mean() < 1e-3
    assert abs(field_a[1].astype(int) - field_b[1]).max() <= 1
    assert value_a == pytest.approx(value_b, rel=1e-5)
    np.testing.assert_allclose(slope_a, slope_b, atol=1e-4 * abs(slope_a).max())
    np.testing.assert_allclose(prox_a, prox_b, atol=1e-6)


@pytest.mark.skipif("cuda" not in vc_tomography.devices(), reason="requires a CUDA device")
def test_device_arrays_are_used_in_place():
    torch = pytest.importorskip("torch")
    v = sheets()
    w = DirectionalTVWeights(tangent=2., normal=.2, isotropic=.5, huber=.003)
    tv = DirectionalTV(SHAPE, device="cuda")
    host = np.empty_like(v)
    tv.orient(v)
    expected = tv.gradient_into(v, host, w)
    x = torch.from_numpy(v).cuda()
    out = torch.empty_like(x)
    tv.orient(x)
    assert tv.gradient_into(x, out, w) == pytest.approx(expected, rel=1e-6)
    np.testing.assert_array_equal(out.cpu().numpy(), host)
    with pytest.raises(Exception, match="same device"):
        tv.gradient_into(x, host, w)


def joint_problem(device):
    from test_projector import acquisition
    from vc_tomography import projector as P

    grid = P.Grid((4, 9, 12), (-5.5, 4., 2.), spacing=(1., -1., 1.))
    det = P.Detector([[0, 0, i, 2, 0] for i in range(12)], (4, 18))
    plan = P.Projector(acquisition(8, 18, 12), dict(scans=[dict(axis=8.5)]), grid, det, device=device)
    rng = np.random.default_rng(2871)
    start = rng.normal(.02, .016, grid.shape).astype('f')
    measurements = plan.forward(np.maximum(start, 0))
    scans = []
    for gain in (.5, 1.5):
        values = measurements + rng.normal(0., .004, det.shape).astype('f')
        weights = rng.uniform(.1, 1., det.shape).astype('f')
        weights[::2, :, 3:7] = 0
        values[weights == 0] = np.nan
        scans.append(P.JointScan(plan, values, weights, gain))
    return scans, start


@pytest.mark.parametrize("gram", [0, 3])
def test_joint_tv_matches_independent_steps(device, gram):
    from vc_tomography import projector as P

    scans, start = joint_problem(device)
    tv = DirectionalTV(start.shape, device=device)
    tv.orient(start, integration_sigma=2.5, floor=1.e-5)
    w = DirectionalTVWeights(tangent=.001, normal=.0001, isotropic=.0001, huber=.002)
    options = dict(ramp_limit=12., gram_steps=gram, gram_tiles=(2, 3))
    # Each restarted one-step CGLS solve performs a line minimisation at y.
    x, y, t = start, start, 1.
    snapshots = []
    for _ in range(4):
        step = P.joint_reconstruct(scans, iterations=1, initial_volume=y, **options)["volume"]
        out = np.empty_like(x)
        tv.prox_into(step, out, 1., w, iterations=5, positive=True)
        next_t = .5 * (1 + np.sqrt(1 + 4 * t * t))
        y = out + np.float32((t - 1) / next_t) * (out - x)
        x, t = out, next_t
        snapshots.append(x)

    def verify(i, rms, volume):
        np.testing.assert_allclose(volume, snapshots[i-1], atol=1.e-6)
        assert volume.min() >= 0
        sums, counts = [], []
        for s in scans:
            error = (s.plan.forward(volume).astype('d') - s.values)[s.weights > 0]
            weight = s.weights[s.weights > 0].astype('d') * s.weight
            sums.append(weight @ (error ** 2))
            counts.append(weight.sum())
        assert rms == pytest.approx(np.sqrt(sum(sums) / sum(counts)), abs=1.e-8)
        volume.fill(-1.)
        return i < 4

    result = P.joint_reconstruct(scans, iterations=6, initial_volume=start, tv=tv, tv_weights=w,
                                 prox_iterations=5, checkpoint=verify, **options)
    np.testing.assert_allclose(result["volume"], x, atol=1.e-6)
    for s, rms in zip(scans, result["scan_rms"]):
        err = np.nan_to_num(s.plan.forward(x) - s.values)
        assert rms == pytest.approx(np.sqrt(np.average(err ** 2, weights=s.weights)), abs=1.e-6)


def test_joint_tv_controls(device):
    from vc_tomography import projector as P

    scans, start = joint_problem(device)
    tv = DirectionalTV(start.shape, device=device)
    zero = DirectionalTVWeights()
    kw = dict(iterations=1, initial_volume=start, ridge=.1)
    expected = P.joint_reconstruct(scans, **kw)["volume"]
    result = P.joint_reconstruct(scans, tv=tv, tv_weights=zero, positive=False, **kw)
    np.testing.assert_allclose(result["volume"], expected, atol=1.e-7)
    # An exact data fit still needs a nonnegativity step. Its reported
    # residual must include the change made by the projection.
    op = scans[0].plan
    exact = P.JointScan(op, op.forward(start))
    clipped = P.joint_reconstruct([exact], tv=tv, tv_weights=zero, **kw)
    np.testing.assert_array_equal(clipped["volume"], np.maximum(start, 0))
    assert clipped["training_rms"] > 0
    with pytest.raises(ValueError, match="together"):
        P.joint_reconstruct(scans, tv=tv)
    for options in (dict(positive=True), dict(positive=False), dict(prox_iterations=8)):
        with pytest.raises(ValueError, match="require tv"):
            P.joint_reconstruct(scans, **options)
    with pytest.raises(ValueError, match="iterations|iteration count"):
        P.joint_reconstruct(scans, tv=tv, tv_weights=zero, prox_iterations=0)
    with pytest.raises(ValueError, match="shape"):
        P.joint_reconstruct(scans, tv=DirectionalTV((4, 12, 9), device=device), tv_weights=zero)


@pytest.mark.parametrize("inner", [1, 4])
def test_joint_tv_few_rays_with_ridge(device, inner):
    """An undersampled detector cannot serve as volume scratch. Verify the ridge about a nonzero start."""
    from test_projector import acquisition
    from vc_tomography import projector as P

    grid = P.Grid((4, 9, 12), (-5.5, 4., 2.), spacing=(1., -1., 1.))
    det = P.Detector([[0, 0, i, 2, 0] for i in (0, 5)], (4, 18))
    op = P.Projector(acquisition(8, 18, 12), dict(scans=[dict(axis=8.5)]), grid, det, device=device)
    rng = np.random.default_rng(43)
    start = rng.normal(.01, .02, grid.shape).astype('f')
    data = op.forward(np.maximum(start, 0))
    assert data.size < start.size
    tv = DirectionalTV(grid.shape, device=device)
    weights = DirectionalTVWeights(tangent=.001, normal=.001, isotropic=.001, huber=.002)
    ridge = .4
    x, y, t = start, start, 1.
    for _ in range(3):
        g = op.adjoint(data - op.forward(y)) - np.float32(ridge) * (y - start)
        q = op.forward(g)
        norm = np.square(g, dtype=np.float64).sum()
        alpha = np.float32(norm / (np.square(q, dtype=np.float64).sum() + ridge * norm))
        out = np.empty_like(start)
        tv.prox_into(y + alpha * g, out, 1., weights, iterations=inner)
        next_t = .5 * (1 + np.sqrt(1 + 4 * t * t))
        y = out + np.float32((t - 1) / next_t) * (out - x)
        x, t = out, next_t
    result = P.joint_reconstruct([P.JointScan(op, data)], initial_volume=start, ridge=ridge, iterations=3,
                                 tv=tv, tv_weights=weights, prox_iterations=inner, positive=False)
    np.testing.assert_allclose(result["volume"], x, atol=1.e-6)
    assert result["training_rms"] == pytest.approx(np.sqrt(np.mean((op.forward(x) - data) ** 2)), abs=1.e-7)
