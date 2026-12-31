"""The per-step slice->spiral transform is freed without the cyclic GC.

torch 2.13 caches ``Transform.inv`` with strong references in both directions
(pytorch/pytorch#182769). The fitter builds a new transform every step; if
inverting it leaves reference cycles, the step's transform and the tensors its
parts hold stay alive until ``gc.collect()`` runs, which on a GPU fit shows up
as memory growing every step. These tests hold on torch 2.11-2.13.
"""

import gc
import sys
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import transforms
from transforms import IntegratedFlowDiffeomorphism, SpiralAndTransform


def _model(sense='CW'):
    config = {
        'model_initial_dr_per_winding': 16.,
        'model_flow_voxel_resolution': 8,
        'model_flow_field_type': 'cartesian',
        'model_num_flow_stages': 1,
        'model_linear_z_resolution': 48,
        'model_gap_expander_logit_resolution': 24,
        'model_gap_expander_num_windings': 6,
        'model_gap_expander_capacity_windings': 6,
        'model_gap_expander_min_gap': 1.0,
        'model_gap_expander_softplus_bias': 4.0,
        'model_gap_expander_lr_scale': 0.3,
        'output_first_winding': 1,
    }
    torch.manual_seed(0)
    umbilicus = torch.zeros([5, 3])
    umbilicus[:, 0] = torch.linspace(0., 192., 5)
    model = SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([0, -96, -96]),
        flow_max_corner_zyx=torch.tensor([192, 96, 96]),
        umbilicus_zyx=umbilicus, config=config, spiral_outward_sense=sense)
    with torch.no_grad():
        for flow in model.flow_field.flows:
            flow.normal_(std=1e-3)
    return model


def _points():
    generator = torch.Generator().manual_seed(1)
    return torch.stack([
        torch.empty([64]).uniform_(10., 180., generator=generator),
        torch.empty([64]).uniform_(-80., 80., generator=generator),
        torch.empty([64]).uniform_(-80., 80., generator=generator),
    ], dim=-1)


def _training_step(model, points):
    """Use the transform both ways with gradients, as a training step does."""
    transform = model.get_slice_to_spiral_transform()
    spiral = transform(points)
    loss = (transform.inv(spiral) - points).square().sum() + spiral.square().mean()
    loss.backward()
    diffeomorphism = next(
        part._inv for part in transform.parts
        if isinstance(part._inv, IntegratedFlowDiffeomorphism))
    return [weakref.ref(transform), weakref.ref(transform.inv),
            weakref.ref(diffeomorphism)]


@pytest.mark.parametrize('sense', ['CW', 'ACW'])
def test_step_transform_is_freed_by_reference_counting(sense):
    model = _model(sense)
    points = _points()
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        refs = []
        for _ in range(3):
            refs += _training_step(model, points)
        alive = sum(ref() is not None for ref in refs)
    finally:
        if was_enabled:
            gc.enable()
    assert alive == 0


def test_forgetting_the_caches_changes_no_value(monkeypatch):
    model = _model()
    points = _points()

    def run():
        model.zero_grad(set_to_none=True)
        transform = model.get_slice_to_spiral_transform()
        spiral = transform(points)
        back = transform.inv(spiral)
        (spiral.square().sum() + back.square().sum()).backward()
        again = transform.inv.inv(points)
        grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        return spiral.detach(), back.detach(), again.detach(), grads

    fixed = run()
    monkeypatch.setattr(transforms, '_forget_cached_inverses', lambda compose: None)
    cached = run()
    for a, b in zip(fixed[:3], cached[:3]):
        assert torch.equal(a, b)
    assert len(fixed[3]) == len(cached[3]) > 0
    for a, b in zip(fixed[3], cached[3]):
        assert torch.equal(a, b)
