"""gap_smoothness_penalty: the penalty on gap differences between adjacent
nodes of the gap expander's lattice."""
import pytest
import torch

from gap_parameterization import (
    GAP_SMOOTHNESS_L1_EPSILON,
    calibrated_gap_softplus_scale,
    gap_smoothness_penalty,
    lower_bounded_gap,
)

DR, MIN_GAP, BIAS = 20.0, 1.0, 4.0
SCALE = calibrated_gap_softplus_scale(DR, MIN_GAP, BIAS)


def _penalty(latents, norm):
    return gap_smoothness_penalty(
        latents, torch.tensor(DR, dtype=latents.dtype), MIN_GAP, BIAS, SCALE, norm)


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_constant_lattice_has_no_penalty(norm):
    latents = torch.full([1, 1, 5, 7], 0.3, dtype=torch.float64)
    assert float(_penalty(latents, norm)) == pytest.approx(0.0, abs=1e-12)


def test_values_are_the_mean_over_all_edges_of_both_directions():
    torch.manual_seed(0)
    latents = torch.randn([1, 1, 4, 6], dtype=torch.float64)
    gaps = lower_bounded_gap(
        latents, torch.tensor(DR, dtype=torch.float64), MIN_GAP, BIAS, SCALE)[0, 0]
    along_z = gaps[1:] - gaps[:-1]
    along_strip = gaps[:, 1:] - gaps[:, :-1]
    edges = torch.cat([along_z.flatten(), along_strip.flatten()])
    assert edges.numel() == 3 * 6 + 4 * 5
    assert float(_penalty(latents, 'l2')) == pytest.approx(float(edges.square().mean()))
    charbonnier = torch.sqrt(edges.square() + GAP_SMOOTHNESS_L1_EPSILON ** 2) - GAP_SMOOTHNESS_L1_EPSILON
    assert float(_penalty(latents, 'l1')) == pytest.approx(float(charbonnier.mean()))
    # Differences here are far above the Charbonnier width: a total variation.
    assert float(_penalty(latents, 'l1')) == pytest.approx(float(edges.abs().mean()), rel=0.05)


def test_zero_latents_give_the_nominal_gap_and_a_step_is_penalised_in_voxels():
    latents = torch.zeros([1, 1, 1, 2], dtype=torch.float64)
    # One edge along the strip; a single row has no z edges.
    latents[..., 1] = 1.0
    gap = lower_bounded_gap(
        latents, torch.tensor(DR, dtype=torch.float64), MIN_GAP, BIAS, SCALE)
    assert float(gap[0, 0, 0, 0]) == pytest.approx(DR)
    step = float(gap[0, 0, 0, 1] - gap[0, 0, 0, 0])
    assert float(_penalty(latents, 'l2')) == pytest.approx(step ** 2)


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_gradient_pulls_a_spike_back_and_is_finite_at_zero_difference(norm):
    latents = torch.zeros([1, 1, 5, 5], dtype=torch.float64)
    latents[0, 0, 2, 2] = 0.5
    latents.requires_grad_(True)
    _penalty(latents, norm).backward()
    assert torch.isfinite(latents.grad).all()
    assert float(latents.grad[0, 0, 2, 2]) > 0
    for z, u in ((1, 2), (3, 2), (2, 1), (2, 3)):
        assert float(latents.grad[0, 0, z, u]) < 0
    assert float(latents.grad[0, 0, 0, 0]) == 0.0


def test_unknown_norm_is_refused():
    with pytest.raises(ValueError, match='gap smoothness norm'):
        _penalty(torch.zeros([1, 1, 2, 2]), 'huber')
