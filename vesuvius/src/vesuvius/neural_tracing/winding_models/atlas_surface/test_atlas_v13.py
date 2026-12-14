"""V13 normal displacement, including folded geometry and v9 transfer."""
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface import losses, train
from vesuvius.neural_tracing.winding_models.atlas_surface.flow import pull_normal
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model, NormalLocalizer, align_phase_circular_3d,
)


def _normal(phi):
    return F.normalize(torch.cat(torch.gradient(phi, dim=(2, 3, 4)), 1), dim=1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_displacement_normal_slope(sign):
    _, y, x = torch.meshgrid(*[torch.arange(8.)] * 3, indexing="ij")
    s = sign * x[None]
    base = (.1 * s).requires_grad_()
    ct = torch.ones_like(base)
    original, counts = losses.phase_monotonicity_sums(base, base.detach(), ct, .01)
    for disp in (s * 0 + 3, -2 * s, .75 * s + y[None]):
        sums, sizes = losses.phase_monotonicity_sums(base, base.detach(), ct, .01, disp)
        torch.testing.assert_close(sums[:2], original, rtol=0, atol=0)
        assert sums[2] == 0 and (sizes == counts[0]).all()
    d = s.clone().requires_grad_()
    sums, sizes = losses.phase_monotonicity_sums(base, base.detach(), ct, .01, d)
    loss = sums[2] / sizes[2]
    torch.testing.assert_close(loss, torch.tensor(.04))
    loss.backward()
    assert base.grad is None and (d.grad * s).sum() > 0
    # A one-voxel spike is invisible to a centered difference at its peak.
    spike = torch.zeros_like(s)
    spike[..., 4] = 1.
    assert losses.phase_monotonicity_sums(base, base.detach(), ct, .01, spike)[0][2] > 0
    ct[..., 4] = 0
    assert losses.phase_monotonicity_sums(base, base.detach(), ct, .01, spike)[0][2] == 0
    flat = torch.zeros_like(base)
    sums, sizes = losses.phase_monotonicity_sums(flat, flat, ct, .01, spike)
    assert not sums.any() and not sizes.any()


def _points(xs, ids):
    pts = torch.full((len(xs), 8, 3), 16.)
    pts[..., 0] = torch.arange(8., 16.)
    pts[..., 2] = torch.tensor(xs)[:, None]
    normals = torch.zeros_like(pts)
    normals[..., 2] = 1.
    return (pts, normals, torch.ones_like(pts[..., 0], dtype=torch.bool),
            torch.zeros(len(xs), dtype=torch.long), torch.tensor(ids))


@pytest.mark.parametrize("sign", [-1, 1])
def test_joint_levels_signed_targets_and_regression(sign):
    # The last label is over half a wrap away. Independent rounding would
    # silently redirect it to the following winding.
    phi = sign * (torch.arange(32.).expand(1, 1, 32, 32, 32) - 4) / 8
    args = _points([5., 11., 25.], [20, 21, 22])
    normal = _normal(phi)
    target, keep = losses.displacement_targets(phi, normal, *args)
    assert keep.all()
    torch.testing.assert_close(target, sign * torch.tensor([[1.], [-1.], [5.]]).expand(3, 8))
    d = torch.zeros_like(phi, requires_grad=True)
    fit, smooth, stats = losses.displacement_loss(
        dict(base_192=phi, phase_normal=normal, displacement=d), *args,
    )
    assert stats["disp_coverage"] == 1 and smooth == 0
    fit.backward()
    assert d.grad[..., 5].sum() * sign < 0 < d.grad[..., 11].sum() * sign
    shifted = pull_normal(phi, normal, torch.full_like(phi, 1. * sign))
    torch.testing.assert_close(shifted[..., 5], torch.zeros_like(phi[..., 5]), atol=1.e-6, rtol=0)


@pytest.mark.parametrize("shape,crossings", [("hairpin", 2), ("S", 3)])
def test_folded_normal_refinement(shape, crossings):
    # Connected level y=f(x). A straight ray across the fold revisits k=0.
    _, y, x = torch.meshgrid(*[torch.arange(32.) - 16] * 3, indexing="ij")
    f = (x.square() - 16) / 4 if shape == "hairpin" else x * (x.square() - 64) / 40
    phi = ((f - y) / 16)[None, None]
    normal = _normal(phi)
    shifted = pull_normal(phi, normal, torch.full_like(phi, .5))
    for field in (phi, shifted):
        side = field[0, 0, 16, 16] >= 0
        assert (side[:-1] != side[1:]).sum() == crossings
    if shape == "hairpin":
        # The ray also sees the return leg. It must match the local branch.
        args = _points([11., 21.], [0, 0])
        target, keep = losses.displacement_targets(phi, normal, *args)
        assert keep.all() and (target > .5).all() and (target < 1.5).all()


def test_missing_and_ambiguous_crossings_are_skipped():
    x = torch.arange(32.).expand(1, 1, 32, 32, 32)
    for phi in (x * 0 + .2, torch.sin((x - 16) * torch.pi / 4) * .2):
        args = _points([16.], [-1])
        d = torch.zeros_like(phi, requires_grad=True)
        fit, smooth, stats = losses.displacement_loss(
            dict(base_192=phi, phase_normal=_normal(phi), displacement=d), *args,
        )
        assert stats["disp_coverage"] == 0 and fit == smooth == 0
        (fit + smooth).backward()
        assert d.grad is not None and not d.grad.any()


@pytest.mark.slow
@pytest.mark.parametrize("shape,crossings", [("hairpin", 2), ("S", 3)])
def test_learn_folded_stack_offsets(shape, crossings):
    """Fit opposing offsets on three neighboring levels of a bent 32³ stack."""
    torch.manual_seed(72)
    cfg = json.loads((Path(__file__).parent / "configs/atlas_joint_192_v13.json").read_text())
    _, y, x = torch.meshgrid(*[torch.arange(32.) - 16] * 3, indexing="ij")
    if shape == "hairpin":
        f, slope = (x.square() - 36) / 10, x / 5
    else:
        f, slope = x * (x.square() - 64) / 120, (3 * x.square() - 64) / 120
    base = ((y - f) / 8)[None, None]
    normal = _normal(base)
    grad = torch.cat(torch.gradient(base, dim=(2, 3, 4)), 1)
    ids = torch.arange(3)
    levels = ids - 1
    offsets = torch.tensor([1., -1.25, 1.])
    centers = 8 * levels + offsets
    dist = ((y - f)[..., None] - centers).abs().amin(-1)
    bp = torch.exp(-.5 * dist.square())[None, None]
    z, xi = torch.meshgrid(torch.arange(5, 28, 4), torch.arange(6, 27), indexing="ij")
    z, xi = z.flatten().expand(3, -1), xi.flatten().expand(3, -1)
    yi = 16 + f[0, 0, xi] + centers[:, None]
    pts = torch.stack((z, yi, xi), -1)
    normals = F.normalize(torch.stack((yi * 0, yi * 0 + 1, -slope[0, 0, xi]), -1), dim=-1)
    args = pts, normals, (yi > 1) & (yi < 30), torch.zeros_like(ids), ids
    head = NormalLocalizer(3)
    opt = torch.optim.AdamW(head.parameters(), lr=5.e-4)
    for step in range(41):
        d = head(normal, bp, base, bp, losses.normal_to_Q(normal), grad)
        fit, smooth, stats = losses.displacement_loss(
            dict(base_192=base, phase_normal=normal, displacement=d), *args,
        )
        if step == 0:
            initial = stats["disp_mae"]
        refined = pull_normal(base, normal, d)
        sums, counts = losses.phase_monotonicity_sums(
            base[:, 0], refined[:, 0], torch.ones_like(bp[:, 0]), cfg["phase_monotonicity_margin"], d[:, 0],
        )
        opt.zero_grad()
        loss = (cfg["displacement_weight"] * fit + cfg["displacement_tangent_weight"] * smooth
                + cfg["phase_monotonicity_weight"] * sums[0] / counts[0]
                + cfg["displacement_normal_weight"] * sums[2] / counts[2])
        loss.backward()
        opt.step()
    assert stats["disp_coverage"] > .8
    assert stats["disp_mae"] < .5 * initial
    side = refined[0, 0, 16, 16] >= 0
    assert (side[:-1] != side[1:]).sum() == crossings

    def error(field):
        values = losses.sample_grouped_3d(field, args[3], pts)[..., 0]
        return (values - levels[:, None])[args[2]].abs().mean()

    assert error(refined) < .5 * error(base)


def test_v13_warm_start_identity_and_joint_gradients():
    torch.manual_seed(31)
    parent = AtlasV9Model(init_backbone="none").eval()
    model = AtlasV9Model(init_backbone="none", normal_displacement=True)
    train._warm_start_from_ema(model, {"ema_model": parent.state_dict()})
    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        old = parent(ct)
        expected = align_phase_circular_3d(
            losses.trilinear_upsample_3d(old["phi_96"], (32,) * 3), old["band"].sigmoid(),
        )[0]
    out = model(ct)
    assert torch.equal(out["phi_192"], expected)
    assert torch.equal(out["base_192"], expected)
    assert not out["displacement"].any()
    assert set(model(ct, phase_only=True)) == {"phi_96"}
    groups = model.parameter_groups(head_lr=3.e-5, localizer_lr=3.e-4)
    assert groups[-1]["lr"] == 3.e-4 and groups[-2]["lr"] == 3.e-5
    out["displacement"].mean().backward()
    proj = model.heads["displacement"].projection
    assert proj.weight.grad.norm() > 0
    with torch.no_grad():
        proj.weight.normal_(std=.02)
    model.zero_grad()
    model(ct)["displacement"].square().mean().backward()
    for part in (model.backbone, model.decoder, model.heads["band"], model.heads["phi_24"]):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in part.parameters())
