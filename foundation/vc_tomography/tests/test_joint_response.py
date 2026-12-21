"""Constrained and unconstrained detector-domain steps against explicit compositions."""
import numpy as np
import pytest

from test_directional_tv import joint_problem
import vc_tomography as tomo
from vc_tomography import projector as P
from vc_tomography.regularization import DirectionalTV, DirectionalTVWeights


def phase(shape, device):
    return P.detector_response(shape, energy_kev=99., distance_m=0., pixel_size_m=8.139e-6,
                               delta_beta=0., column_phase="1:0.36:0:0/0.4:-0.5:1:1.5", device=device)


@pytest.mark.parametrize("device", tomo.devices())
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("proximal", [False, True])
def test_one_step(device, weighted, proximal):
    scans, x = joint_problem(device)
    if not weighted:
        scans = [P.JointScan(s.plan, np.nan_to_num(s.values)) for s in scans]
    response = phase((4, 18), device)
    opts = {}
    if proximal:
        opts = dict(tv=DirectionalTV(x.shape, device=device), tv_weights=DirectionalTVWeights(), positive=True)

    def predict(s, v):
        return response.apply(s.plan.forward(v))

    def w(s):
        return np.ones_like(s.values) if s.weights is None else s.weight * s.weights

    def gradient(s):
        return s.plan.adjoint(response.adjoint(w(s) * (np.nan_to_num(s.values) - predict(s, x))))

    g = sum(map(gradient, scans))
    alpha = np.sum(g.astype('d')**2) / sum(np.sum(w(s) * predict(s, g).astype('d')**2) for s in scans)
    expected = x + np.float32(alpha) * g
    if proximal:
        expected = np.maximum(expected, 0)
    first = P.joint_reconstruct(scans, iterations=1, initial_volume=x, response=response, **opts)
    np.testing.assert_allclose(first["volume"], expected, atol=2e-6)
    result = P.joint_reconstruct(scans, iterations=4, initial_volume=x, response=response, **opts)
    error = sum(np.nansum(w(s) * (predict(s, result["volume"]).astype('d') - s.values)**2) for s in scans)
    assert result["training_rms"] == pytest.approx(np.sqrt(error / sum(w(s).sum(dtype='d') for s in scans)),
                                                    rel=3e-5, abs=1e-7)


def test_reject_different_window():
    scans, _ = joint_problem("cpu")
    with pytest.raises(ValueError, match="response shape"):
        P.joint_reconstruct(scans, iterations=1, response=phase((2, 36), "cpu"))


@pytest.mark.parametrize("device", tomo.devices())
def test_phase_gram_checkpoints(device):
    """Check a tiled Fourier solve against independent one-step restarts and direct residual sums."""
    from test_projector import acquisition

    n, frames = 24, 9600
    grid = P.Grid((7, 24, 36), (-17.5, 11.5, 2.), spacing=(1., -1., 1.))
    views = [[0, 0, i, 3, j] for i in range(0, frames, frames // n) for j in (0, 24)]
    det = P.Detector(views, (5, 24), samples=(2, 2, 3), exposure=[.8])
    geometry = dict(scans=[dict(axis=23.5)], row_time=.00005, divergence=0.)
    op = P.Projector(acquisition(11, 48, frames), geometry, grid, det,
                     device=device, fourier_groups=np.repeat(np.arange(n), 2).tolist())
    assert op.uses_fourier
    response = phase((5, 24), device)
    rng = np.random.default_rng(3295)
    initial = rng.normal(.025, .018, grid.shape).astype("f")
    values = response.apply(op.forward(initial.clip(0)))
    weights = rng.uniform(.1, 1., det.shape).astype("f")
    weights[1::3, :2, 4:12] = 0
    values[weights == 0] = np.nan
    scans = [P.JointScan(op, values, weights)]
    opts = dict(response=response, ramp_limit=16., gram_steps=6, gram_tiles=(2, 3), gram_rank=3)
    tv = DirectionalTV(initial.shape, device=device)
    tv.orient(initial, gradient_sigma=.8, integration_sigma=2.5, floor=1.e-5)
    penalty = DirectionalTVWeights(tangent=3.e-5, normal=3.e-6, isotropic=3.e-6, huber=.002)
    x, y, t = initial, initial, 1.
    snapshots = {}
    for i in range(1, 7):
        step = P.joint_reconstruct(scans, initial_volume=y, iterations=1, **opts)["volume"]
        out = np.empty_like(x)
        tv.prox_into(step, out, 1., penalty, iterations=8, positive=True)
        t_next = .5 * (1 + np.sqrt(1 + 4 * t * t))
        y = out + np.float32((t - 1) / t_next) * (out - x)
        x, t = out, t_next
        if i in (3, 6):
            snapshots[i] = x

    def inspect(i, rms, density):
        np.testing.assert_allclose(density, snapshots.pop(i), rtol=2.e-4, atol=3.e-6)
        residual = response.apply(op.forward(density)).astype("d") - values
        expected = np.sqrt(np.nansum(weights * residual**2) / weights.sum(dtype="d"))
        assert rms == pytest.approx(expected, rel=4.e-5, abs=1.e-7)

    result = P.joint_reconstruct(scans, initial_volume=initial, iterations=6, positive=True,
                                 tv=tv, tv_weights=penalty, prox_iterations=8,
                                 checkpoint=inspect, checkpoint_steps=(3, 6), **opts)
    assert not snapshots
    np.testing.assert_allclose(result["volume"], x, rtol=2.e-4, atol=3.e-6)
