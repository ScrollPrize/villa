"""loss_gap_surface_smoothness_space 'slice': the winding-surface smoothness
penalty measured after the whole transform (losses.get_slice_surface_smoothness_loss)."""
import pytest
import torch

from config import Config
from losses import get_gap_surface_smoothness_loss, get_slice_surface_smoothness_loss
from test_gap_multiscale import _model

OUTER, SPACING = 4, 8


def _slice(model, norm='l2', seed=0):
    return get_slice_surface_smoothness_loss(
        model.get_slice_to_spiral_transform(), model.get_dr_per_winding(), OUTER, 4000, SPACING,
        norm, z_begin=0.0, z_end=192.0, generator=torch.Generator().manual_seed(seed))


def _table(model, seed=0):
    return get_gap_surface_smoothness_loss(
        model.get_gap_expander(), OUTER, 4000, SPACING, 'l2', z_begin=0.0, z_end=192.0,
        generator=torch.Generator().manual_seed(seed))


def test_the_default_is_the_table_space_penalty():
    assert Config().as_dict()['loss_gap_surface_smoothness_space'] == 'table'
    with pytest.raises(ValueError, match='order 2'):
        Config({'loss_gap_surface_smoothness_space': 'slice',
                'loss_gap_surface_smoothness_order': 1})


@pytest.mark.parametrize('norm', ['l2', 'l1'])
def test_identity_map_costs_only_the_spirals_own_curvature(norm):
    model, _ = _model()
    # Only the circle's sagitta: |m| ~ spacing^2 / (2 R), R >= dr.
    dr = float(model.get_dr_per_winding())
    assert float(_slice(model, norm)) < (SPACING ** 2 / (2 * dr)) ** 2


def test_a_flow_bump_is_seen_in_slice_space_and_not_in_table_space():
    model, _ = _model(model_flow_field_type='cartesian', model_flow_voxel_resolution=16)
    before = float(_slice(model))
    with torch.no_grad():
        flow = model.flow_field.flows[1]
        generator = torch.Generator().manual_seed(3)
        flow.add_(0.02 * torch.randn(flow.shape, generator=generator))
    assert float(_table(model)) == pytest.approx(0.0, abs=1e-8)
    assert float(_slice(model)) > 10 * before + 0.1


def test_the_gradient_reaches_the_flow_and_the_gap_table():
    model, _ = _model()
    with torch.no_grad():
        model.flow_field.flows[1].add_(0.01 * torch.randn(model.flow_field.flows[1].shape,
                                                          generator=torch.Generator().manual_seed(1)))
        model.gap_expander_params.logits.normal_(std=0.01)
    _slice(model).backward()
    model.flow_field.apply_accumulated_field_grad()
    flow_grad = model.flow_field.flows[1].grad
    assert flow_grad is not None and float(flow_grad.abs().sum()) > 0
    assert float(model.gap_expander_params.logits.grad.abs().sum()) > 0
