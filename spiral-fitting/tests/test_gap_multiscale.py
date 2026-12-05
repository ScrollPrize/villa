"""Multi-scale gap lattice (a coarse level added in logit space), its
collapse into one table, the fine-residual penalty and the membrane order
of the winding-surface penalty."""
import math
import types

import pytest
import torch
import torch.nn.functional as F

from config import Config, FitConfig
from gap_parameterization import GAP_SMOOTHNESS_L1_EPSILON, lower_bounded_gap
from losses import get_gap_surface_smoothness_loss
from transforms import (GapExpanderParams, GapExpandingTransform, SpiralAndTransform,
                        coarse_node_count, fit_coarse_logits, pinned_scaled_gap_logits,
                        upsample_coarse_logits)

DR, MIN_GAP, BIAS, LR_SCALE = 16.0, 1.0, 4.0, 0.3
MAX_Z, RESOLUTION, WINDINGS = 480.0, 8, 12


def _params(coarse_factor=0, coarse_scale=1.0):
    return GapExpanderParams(resolution=RESOLUTION, min_z=0.0, max_z=MAX_Z, num_windings=WINDINGS,
                             dr_per_winding=DR, coarse_factor=coarse_factor,
                             coarse_scale=coarse_scale)


def _transform(params):
    return GapExpandingTransform(params, torch.tensor(DR), 0.0, MAX_Z, gap_expander_lr_scale=LR_SCALE,
                                 min_gap=MIN_GAP, softplus_bias=BIAS)


def _points(count=5000, seed=0):
    generator = torch.Generator().manual_seed(seed)
    theta = torch.rand(count, generator=generator) * 2 * math.pi
    z = torch.rand(count, generator=generator) * MAX_Z
    return theta, z


def _model(**overrides):
    values = Config().as_dict()
    values.update({'model_gap_expander_num_windings': 10,
                   'model_gap_expander_capacity_windings': 10,
                   'model_gap_expander_logit_resolution': 8, **overrides})
    config = FitConfig(values)
    z_span = 16 * 12
    zs = torch.arange(0, z_span + 1, dtype=torch.float32)
    return SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([0, -96, -96]),
        flow_max_corner_zyx=torch.tensor([z_span, 96, 96]),
        umbilicus_zyx=torch.stack([zs, torch.zeros_like(zs), torch.zeros_like(zs)], dim=-1),
        config=config), config


# --- defaults ---------------------------------------------------------------

def test_defaults_leave_the_single_scale_model_and_penalties_unchanged():
    config = Config().as_dict()
    assert config['model_gap_expander_coarse_logit_resolution'] == 0
    assert config['model_gap_expander_coarse_lr_scale'] == 1.0
    assert config['loss_weight_gap_fine_residual'] == 0.0
    assert config['loss_gap_surface_smoothness_order'] == 2
    model, _ = _model()
    assert model.gap_expander_params.coarse_logits is None
    assert sorted(model.gap_expander_params.state_dict()) == ['logits', 'winding_first_logit_idx']
    with torch.no_grad():
        model.gap_expander_params.logits.normal_(std=0.01)
    logits = model.gap_expander_params.logits
    # The same tensor as before the multi-scale code, bit for bit.
    legacy = torch.cat([torch.zeros_like(logits[..., :1]), logits[..., 1:]], dim=-1) \
        * model.cfg['model_gap_expander_lr_scale']
    assert torch.equal(model.get_shared_transform_tensors()[2], legacy)
    assert torch.equal(model.get_gap_expander()._get_pinned_scaled_logits(), legacy)


def test_config_refuses_a_coarse_spacing_that_is_not_a_multiple_and_a_bad_order():
    with pytest.raises(ValueError, match='integer multiple'):
        Config({'model_gap_expander_logit_resolution': 8,
                'model_gap_expander_coarse_logit_resolution': 20})
    with pytest.raises(ValueError, match='integer multiple'):
        Config({'model_gap_expander_logit_resolution': 8,
                'model_gap_expander_coarse_logit_resolution': 8})
    with pytest.raises(ValueError, match='order'):
        Config({'loss_gap_surface_smoothness_order': 3})
    Config({'model_gap_expander_logit_resolution': 8,
            'model_gap_expander_coarse_logit_resolution': 32})


# --- the multi-scale field --------------------------------------------------

@pytest.mark.parametrize('factor', [2, 3, 4])
def test_coarse_level_alone_is_the_coarse_lattice_bilinear_field(factor):
    params = _params(factor, coarse_scale=0.5)
    torch.manual_seed(factor)
    with torch.no_grad():
        params.coarse_logits.normal_(std=0.02)
    assert params.coarse_logits.shape[-2:] == (
        coarse_node_count(params.num_z, factor),
        coarse_node_count(params.logits.shape[-1], factor))
    theta, z = _points()
    got = _transform(params).get_logits_by_winding(theta, z)
    # Direct bilinear sampling of the coarse lattice: coarse node i sits on
    # fine node i * factor, fine node j at strip coordinate j * T / (T - 1).
    first = params.winding_first_logit_idx
    total = float(first[-1])
    strip = torch.lerp(first[:-1], first[1:], (theta / (2 * math.pi))[..., None])
    fine_x = strip / total * (params.logits.shape[-1] - 1)
    fine_y = (z / MAX_Z * (params.num_z - 1))[..., None].expand_as(fine_x)
    coarse = params.coarse_logits * params.coarse_scale
    cz, cx = coarse.shape[-2:]
    grid = torch.stack([fine_x / factor / (cx - 1) * 2 - 1, fine_y / factor / (cz - 1) * 2 - 1],
                       dim=-1)
    expected = F.grid_sample(coarse, grid.view(1, -1, grid.shape[-2], 2), align_corners=True,
                             padding_mode='border').view_as(fine_x) * LR_SCALE
    # Gap 0 (winding 0 to 1) near theta = 0 reads the pinned node 0.
    keep = torch.ones_like(expected, dtype=torch.bool)
    keep[:, 0] = fine_x[:, 0] >= 1.0
    torch.testing.assert_close(got[keep], expected[keep], rtol=0, atol=1e-6)


def test_fit_coarse_logits_inverts_the_upsampling():
    params = _params(3)
    torch.manual_seed(2)
    coarse = torch.randn_like(params.coarse_logits, dtype=torch.float64)
    table = upsample_coarse_logits(coarse, 3, params.logits.shape)
    torch.testing.assert_close(fit_coarse_logits(table, 3), coarse, rtol=0, atol=1e-9)


def test_gradient_reaches_both_levels_and_the_fine_level_starts_at_zero():
    params = _params(4)
    assert float(params.logits.abs().max()) == 0 and float(params.coarse_logits.abs().max()) == 0
    theta, z = _points(500)
    radii = _transform(params).get_transformed_winding_radii(theta, z)
    radii[..., -1].sum().backward()
    assert float(params.logits.grad.abs().sum()) > 0
    assert float(params.coarse_logits.grad.abs().sum()) > 0


# --- collapse ---------------------------------------------------------------

def test_collapse_reproduces_the_field_and_saves_a_plain_single_scale_model(tmp_path):
    from fit_spiral import FitContext, replace_gap_expander_params
    model, config = _model(model_gap_expander_coarse_logit_resolution=24,
                           model_gap_expander_coarse_lr_scale=2.0)
    params = model.gap_expander_params
    torch.manual_seed(3)
    with torch.no_grad():
        params.coarse_logits.normal_(std=0.01)
        params.logits.normal_(std=0.002)
    gap = list(params.parameters())
    others = [p for p in model.parameters() if not any(p is q for q in gap)]
    optimiser = torch.optim.AdamW([{'params': others}, {'params': gap}], lr=1e-6)
    sum(p.sum() for p in model.parameters()).backward()
    optimiser.step()
    theta, z = _points(4000, seed=5)
    z = z * (192 / MAX_Z)
    before = model.get_gap_expander().get_transformed_winding_radii(theta, z).detach()
    ctx = types.SimpleNamespace(
        spiral_and_transform=model, optimiser=optimiser, config=config,
        device=torch.device('cpu'), gap_expander_params=gap, dist_grad_params=None,
        dist_grad_named=None, slice_to_spiral_transform=None)
    ctx.replace_gap_expander_params = lambda new: replace_gap_expander_params(ctx, new)
    assert FitContext.collapse_gap_expander_scales(ctx)
    after = model.get_gap_expander().get_transformed_winding_radii(theta, z).detach()
    assert torch.equal(after, before)
    single = model.gap_expander_params
    assert single.coarse_logits is None and ctx.gap_expander_params == [single.logits]
    assert config['model_gap_expander_coarse_logit_resolution'] == 0
    assert config['model_gap_expander_coarse_lr_scale'] == 1.0
    assert [p for p in optimiser.param_groups[1]['params']] == [single.logits]
    assert not any(p in optimiser.state for p in gap)
    assert not FitContext.collapse_gap_expander_scales(ctx)
    # The checkpoint loads into the single-scale model its configuration builds.
    path = tmp_path / 'ck.pt'
    torch.save({'cfg': dict(config), 'spiral_and_transform': model.state_dict(),
                'optimiser': optimiser.state_dict()}, path)
    loaded = torch.load(path, weights_only=False)
    again, _ = _model(**{k: v for k, v in loaded['cfg'].items() if k.startswith('model_gap')})
    again.load_state_dict(loaded['spiral_and_transform'])
    redo = again.get_gap_expander().get_transformed_winding_radii(theta, z).detach()
    assert torch.equal(redo, before)


def test_a_multi_scale_checkpoint_resumes_with_both_levels():
    model, config = _model(model_gap_expander_coarse_logit_resolution=16)
    with torch.no_grad():
        model.gap_expander_params.coarse_logits.normal_(std=0.01)
    again, _ = _model(model_gap_expander_coarse_logit_resolution=16)
    again.load_state_dict(model.state_dict())
    assert torch.equal(again.gap_expander_params.coarse_logits,
                       model.gap_expander_params.coarse_logits)
    with pytest.raises(RuntimeError):
        _model()[0].load_state_dict(model.state_dict())


# --- fine-residual penalty ------------------------------------------------

def _residual_expected(full_logits, coarse_logits, model, norm):
    lr_scale = model.cfg['model_gap_expander_lr_scale']
    dr = model.get_dr_per_winding().detach()
    gaps = lower_bounded_gap(pinned_scaled_gap_logits(full_logits, lr_scale), dr, model.gap_min_gap,
                             model.gap_softplus_bias, model.gap_softplus_scale)
    if coarse_logits is None:
        reference = dr
    else:
        reference = lower_bounded_gap(pinned_scaled_gap_logits(coarse_logits, lr_scale), dr,
                                      model.gap_min_gap, model.gap_softplus_bias,
                                      model.gap_softplus_scale)
    d = gaps - reference
    if norm == 'l2':
        return float(d.square().mean())
    return float((torch.sqrt(d.square() + GAP_SMOOTHNESS_L1_EPSILON ** 2)
                  - GAP_SMOOTHNESS_L1_EPSILON).mean())


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_fine_residual_penalty_values(norm):
    model, _ = _model(model_gap_expander_coarse_logit_resolution=32)
    params = model.gap_expander_params
    torch.manual_seed(7)
    with torch.no_grad():
        params.coarse_logits.normal_(std=0.01)
    # A zero fine level costs nothing, whatever the coarse level.
    assert float(model.get_gap_fine_residual_loss(norm)) == pytest.approx(0.0, abs=1e-10)
    with torch.no_grad():
        params.logits.normal_(std=0.003)
    coarse = params.coarse_part()
    value = float(model.get_gap_fine_residual_loss(norm))
    assert value > 0
    assert value == pytest.approx(
        _residual_expected(params.combined_logits(), coarse, model, norm), rel=1e-5)
    # One node's residual: the mean over the lattice of its one gap change d,
    # d^2 (l2) or sqrt(d^2 + eps^2) - eps (l1).
    with torch.no_grad():
        params.logits.zero_()
        params.logits[0, 0, 3, 40] = 0.01
    lr_scale = model.cfg['model_gap_expander_lr_scale']
    dr = model.get_dr_per_winding().detach()
    node = coarse[0, 0, 3, 40]
    d = float(lower_bounded_gap((node + 0.01) * lr_scale, dr, model.gap_min_gap,
                                model.gap_softplus_bias, model.gap_softplus_scale)
              - lower_bounded_gap(node * lr_scale, dr, model.gap_min_gap,
                                  model.gap_softplus_bias, model.gap_softplus_scale))
    cost = d * d if norm == 'l2' else math.sqrt(d * d + GAP_SMOOTHNESS_L1_EPSILON ** 2) \
        - GAP_SMOOTHNESS_L1_EPSILON
    assert abs(d) > 0.1
    assert float(model.get_gap_fine_residual_loss(norm)) == pytest.approx(
        cost / params.logits.numel(), rel=1e-4)
    # Without a coarse level the reference is the nominal spacing.
    plain, _ = _model()
    with torch.no_grad():
        plain.gap_expander_params.logits.normal_(std=0.003)
    assert float(plain.get_gap_fine_residual_loss(norm)) == pytest.approx(
        _residual_expected(plain.gap_expander_params.logits, None, plain, norm), rel=1e-5)


def test_fine_residual_penalty_moves_only_the_fine_level_and_not_dr():
    model, _ = _model(model_gap_expander_coarse_logit_resolution=16)
    params = model.gap_expander_params
    with torch.no_grad():
        params.coarse_logits.normal_(std=0.01)
        params.logits.normal_(std=0.003)
    model.get_gap_fine_residual_loss('l2').backward()
    assert float(params.logits.grad.abs().sum()) > 0
    assert model.dr_per_winding_logit.grad is None


# --- membrane order of the surface penalty --------------------------------

def _surface(expander, order, norm='l2', seed=0):
    return get_gap_surface_smoothness_loss(
        expander, WINDINGS - 2, 20000, RESOLUTION, norm, z_begin=0.0, z_end=MAX_Z,
        generator=torch.Generator().manual_seed(seed), order=order)


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_membrane_is_zero_for_a_perfect_spiral_and_positive_for_a_step(norm):
    params = _params()
    assert float(_surface(_transform(params), 1, norm)) == pytest.approx(0.0, abs=1e-8)
    with torch.no_grad():
        params.logits[..., params.num_z // 2:, :] = 0.01  # a step in z, every gap
    step = float(_surface(_transform(params), 1, norm))
    assert step > 0
    with pytest.raises(ValueError, match='order'):
        _surface(_transform(params), 3)


def test_membrane_charges_a_tilt_that_curvature_lets_through():
    # Gaps rising linearly in z: every surface tilts. The curvature penalty
    # sees only the small nonlinearity of the gap map; the membrane the slope.
    params = _params()
    with torch.no_grad():
        ramp = torch.linspace(0, 0.02, params.num_z)[:, None]
        params.logits.copy_(ramp.expand_as(params.logits[0, 0])[None, None])
    expander = _transform(params)
    assert float(_surface(expander, 1)) > 100 * float(_surface(expander, 2))


def test_membrane_gradient_is_finite_and_flattens_a_rough_table():
    torch.manual_seed(1)
    params = _params()
    with torch.no_grad():
        params.logits.normal_(std=0.05)
    before = float(_surface(_transform(params), 1, seed=5))
    optimiser = torch.optim.Adam([params.logits], lr=2e-3)
    for step in range(60):
        optimiser.zero_grad()
        _surface(_transform(params), 1, seed=100 + step).backward()
        assert torch.isfinite(params.logits.grad).all()
        optimiser.step()
    assert float(_surface(_transform(params), 1, seed=5)) < 0.5 * before
