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


# --- get_gap_surface_smoothness_loss: waviness of the summed gaps ---

from losses import get_gap_surface_smoothness_loss
from transforms import GapExpanderParams, GapExpandingTransform

MAX_Z, RESOLUTION, WINDINGS = 480.0, 8, 12


def _expander(logits=None):
    params = GapExpanderParams(resolution=RESOLUTION, min_z=0.0, max_z=MAX_Z,
                               num_windings=WINDINGS, dr_per_winding=DR)
    if logits is not None:
        with torch.no_grad():
            params.logits.copy_(logits(params))
    return params, GapExpandingTransform(params, torch.tensor(DR), 0.0, MAX_Z,
                                         gap_expander_lr_scale=0.3, min_gap=MIN_GAP,
                                         softplus_bias=BIAS)


def _surface(expander, norm='l2', seed=0, outer=WINDINGS - 2):
    return get_gap_surface_smoothness_loss(
        expander, outer, 20000, RESOLUTION, norm, z_begin=0.0, z_end=MAX_Z,
        generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_surface_penalty_is_zero_for_a_uniform_table_and_without_an_outer_winding(norm):
    _, expander = _expander()
    assert float(_surface(expander, norm)) == pytest.approx(0.0, abs=1e-8)
    _, rough = _expander(lambda p: 0.05 * torch.randn_like(p.logits))
    assert float(_surface(rough, norm, outer=None)) == 0.0
    assert float(_surface(rough, norm)) > 0.0


def test_surface_penalty_sees_a_bump_shared_by_every_gap_and_the_gap_penalty_does_not():
    # One lattice row raised a little in every gap, against the same rise in
    # one outer gap only: per gap node raised the gap penalty charges the same,
    # but under the shared bump surface k moves k times as far.
    torch.manual_seed(0)

    def row_bump(params):
        logits = torch.zeros_like(params.logits)
        logits[..., params.logits.shape[-2] // 2, :] = 0.02
        return logits

    def one_gap_bump(params):
        logits = torch.zeros_like(params.logits)
        first = params.winding_first_logit_idx.long()
        logits[..., params.logits.shape[-2] // 2, int(first[8]):int(first[9])] = 0.02
        return logits

    values = {}
    for name, bump in (('shared', row_bump), ('single', one_gap_bump)):
        params, expander = _expander(bump)
        values[name] = (float(_surface(expander)),
                        float(gap_smoothness_penalty(
                            expander._get_pinned_scaled_logits(), torch.tensor(DR),
                            MIN_GAP, BIAS, expander.softplus_scale, 'l2')))
    surface_ratio = values['shared'][0] / values['single'][0]
    gap_ratio = values['shared'][1] / values['single'][1]
    # The per-gap penalty grows with the number of gaps raised; the surface
    # penalty much faster, as the bumps add up through the windings.
    assert surface_ratio > 5 * gap_ratio


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_surface_penalty_gradient_flattens_a_rough_table(norm):
    torch.manual_seed(1)
    params, _ = _expander(lambda p: 0.05 * torch.randn_like(p.logits))
    dr = torch.tensor(DR)

    def make():
        return GapExpandingTransform(params, dr, 0.0, MAX_Z, gap_expander_lr_scale=0.3,
                                     min_gap=MIN_GAP, softplus_bias=BIAS)
    before = float(_surface(make(), norm, seed=5))
    optimiser = torch.optim.Adam([params.logits], lr=2e-3)
    for step in range(60):
        optimiser.zero_grad()
        _surface(make(), norm, seed=100 + step).backward()
        assert torch.isfinite(params.logits.grad).all()
        optimiser.step()
    assert float(_surface(make(), norm, seed=5)) < 0.5 * before
