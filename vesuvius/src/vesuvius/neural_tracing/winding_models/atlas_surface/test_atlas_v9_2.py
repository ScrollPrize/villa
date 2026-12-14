"""Regression tests for integer crossings on the unchanged v9 pyramid."""
import json
from pathlib import Path

import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface import losses, train


def _labels(xs, ids):
    pts = torch.zeros(len(xs), 8, 3)
    pts[..., 0] = torch.arange(4., 12.)
    pts[..., 1] = 8.
    pts[..., 2] = torch.tensor(xs)[:, None]
    normals = torch.zeros_like(pts)
    normals[..., 2] = 1.
    normals[:, ::2] *= -1  # unoriented surface labels
    return pts, normals, torch.ones_like(pts[..., 0], dtype=torch.bool), torch.zeros(len(xs), dtype=torch.long), torch.tensor(ids)


@pytest.mark.parametrize("sign", [1, -1])
def test_crossing_penalizes_touch_and_reversal_even_at_exact_integer(sign):
    x = torch.arange(16.).expand(1, 1, 16, 16, 16) - 8
    args = _labels([8.], [-1])
    coarse = (sign * x * .1).requires_grad_()
    loss, metrics = losses.phase_crossing_loss(sign * x * .05, coarse, *args)
    assert loss == 0 and metrics["cross_bracket"] == 1
    flat = torch.zeros_like(x, requires_grad=True)
    loss, metrics = losses.phase_crossing_loss(flat, coarse, *args)
    assert metrics["cross_center"] == metrics["cross_bracket"] == 0
    torch.testing.assert_close(loss, torch.tensor(.03))
    loss.backward()
    assert coarse.grad is None
    for offset in (1, 2):
        assert sign * flat.grad[..., 8 - offset].sum() > 0 > sign * flat.grad[..., 8 + offset].sum()
    for wrong in (-sign * x.abs() * .05, -sign * x * .05):
        cost, stats = losses.phase_crossing_loss(wrong, coarse, *args)
        assert stats["cross_center"] == 0 and cost > 0


def test_shared_integer_identity_and_empty_annotations():
    x = torch.arange(32.).expand(1, 1, 16, 16, 32)
    phi = ((x - 4) / 8).requires_grad_()
    args = _labels([4., 12., 25.], [10, 11, 12])
    loss, metrics = losses.phase_crossing_loss(phi, phi, *args)
    # Third sheet is at 2.625 but must target 2, not 3.
    torch.testing.assert_close(metrics["cross_center"], torch.tensor((.625 - .01) / 3))
    loss.backward()
    assert phi.grad[..., 25].sum() > 0
    for empty in (True, False):
        phi.grad = None
        args[2].zero_()
        cost, _ = losses.phase_crossing_loss(phi, phi, *(a[:0] if empty else a for a in args))
        cost.backward()
        assert cost == 0 and not phi.grad.any()


def test_border_and_ambiguous_orientation_keep_center_only():
    x = torch.arange(16.).expand(1, 1, 16, 16, 16)
    for p, reference in [(1., x), (8., x * 0), (8., (x - 8).abs())]:
        cost, stats = losses.phase_crossing_loss(x * 0 + .03, reference, *_labels([p], [-1]))
        assert stats["cross_side"] == 0
        torch.testing.assert_close(cost, torch.tensor(.02))


@pytest.mark.parametrize("roots", [(4., 12.), (4., 8., 12.)], ids=["hairpin", "S"])
def test_local_direction_allows_multiple_crossings_of_one_level(roots):
    z, y, x = torch.meshgrid(*[torch.arange(16.)] * 3, indexing="ij")
    f = torch.stack([x - p for p in roots]).prod(0) * .01
    phi = (f - .1 * (y - 8))[None, None]
    args = _labels(roots, [7] * len(roots))
    args[1][:, :, 1] = -.1
    for i, p in enumerate(roots):
        args[1][i, :, 2] = (f[0, 8, int(p)+1] - f[0, 8, int(p)-1]) / 2
    cost, stats = losses.phase_crossing_loss(phi, phi, *args)
    assert stats["cross_bracket"] == 1 and cost < 1.e-6


def test_v92_config_and_warm_start(tmp_path):
    path = Path(__file__).parent / "configs/atlas_joint_192_v9_2.json"
    config = json.loads(path.read_text())
    assert config.pop("warm_start").endswith("atlas_joint_192_v9_1/ckpt_012000.pt")
    local = tmp_path / "test.json"
    local.write_text(json.dumps(config))
    cfg = train.load_v9_config(local)
    assert cfg["phase_crossing_weight"] == 1 and cfg["val_every"] == 500
    start = cfg["phase_local_alignment_start_step"]
    ramp = cfg["phase_local_alignment_ramp_steps"]
    assert (start, ramp) == (4500, 500)
    assert [cfg["phase_local_alignment_weight"] * train.compute_ramp_scale(step, start, ramp)
            for step in (4500, 4750, 5000, 5500)] == [0., .125, .25, .25]
    assert train.load_v9_config(None)["phase_local_alignment_weight"] == 0
    for change in (dict(side=48), dict(phase_local_alignment_weight=-1),
                   dict(phase_local_alignment_ramp_steps=-1)):
        local.write_text(json.dumps({**config, **change}))
        with pytest.raises(ValueError):
            train.load_v9_config(local)
    assert not any(cfg[k] for k in ("normal_displacement", "direct_phase_192", "phase_monotonicity_weight"))
    assert train.load_v9_config(None)["phase_crossing_weight"] == 0
    for change in (dict(normal_displacement=True), dict(direct_phase_192=True), dict(phase_crossing_weight=-1)):
        local.write_text(json.dumps({**config, **change}))
        with pytest.raises(ValueError, match="phase_crossing_weight"):
            train.load_v9_config(local)


def test_local_alignment_preserves_integers_and_opposing_local_drifts():
    # The crop-wide circular offset is zero despite opposing regional biases.
    phase = torch.empty(1, 1, 32, 32, 64)
    phase[..., :32] = .1
    phase[..., 32:] = -.1
    phase[..., 16:, :] += 3
    phase.requires_grad_()
    band = torch.ones_like(phase, requires_grad=True)
    code = torch.zeros_like(phase[:, 0], dtype=torch.uint8)
    aligned = train.align_phase_circular_3d(phase, band)[0]
    loss, stats = losses.local_phase_alignment_loss(aligned, band, code, code)
    torch.testing.assert_close(stats["local_drift"], torch.tensor(.1))
    torch.testing.assert_close(loss, torch.tensor(.1**2 / .3))
    loss.backward()
    assert (phase.grad[..., :32] > 0).all() and (phase.grad[..., 32:] < 0).all()
    assert band.grad is None


@pytest.mark.parametrize("case", ["empty", "sparse", "cancel", "negative"])
def test_local_alignment_abstains_with_finite_gradients(case):
    phase = torch.full((1, 1, 32, 32, 32), .1)
    band = torch.ones_like(phase)
    code = torch.zeros_like(phase[:, 0], dtype=torch.uint8)
    if case == "empty":
        band.zero_()
    elif case == "sparse":
        band.zero_()
        band[..., 0, 0, 0] = 1
    elif case == "cancel":
        phase[..., :16] += .5
    else:
        code.fill_(2)
    phase.requires_grad_()
    loss, stats = losses.local_phase_alignment_loss(phase, band, code, torch.zeros_like(code))
    loss.backward()
    assert all(v == 0 for v in stats.values())
    assert (phase.grad == 0).all()


def test_local_alignment_limits_influence_without_losing_gradient():
    phase = torch.full((1, 1, 32, 32, 32), .35, requires_grad=True)
    band = torch.ones_like(phase)
    code = torch.full_like(phase[:, 0], 2, dtype=torch.uint8)
    target = torch.full_like(code, 255)
    loss, _ = losses.local_phase_alignment_loss(phase, band, code, target)
    torch.testing.assert_close(loss, torch.tensor(.075))
    loss.backward()
    torch.testing.assert_close(phase.grad.sum(), torch.tensor(1.))
    target[..., :16] = 0
    weak, stats = losses.local_phase_alignment_loss(phase, band, code, target)
    torch.testing.assert_close(stats["local_confidence"], torch.tensor(.25))
    torch.testing.assert_close(weak, loss * .25)


@pytest.mark.parametrize("sign", [1., -1.])
def test_shared_integer_targets_do_not_refit_coarse_or_fine(sign):
    # At each label the final field is .08 turns above its integer (before
    # sign reversal). The coarse prediction would independently round up.
    x = torch.arange(32.).expand(1, 1, 16, 16, 32)
    base = (x - 4.) / 8.
    field = (sign * (base + .08)).requires_grad_()
    coarse = (sign * (base + .6)).requires_grad_()
    residual = torch.full((1, 1, 8, 8, 16), -sign * .52, requires_grad=True)
    args = _labels([4., 12., 20.], [10, 11, -1])
    gt, crossing, stats = losses.shared_integer_phase_loss(
        field, coarse, residual, *args, deep_sup_weight=.025, localization_weight=.05,
    )
    assert stats["phase_integer_mae"].item() == pytest.approx(.08, abs=1e-6)
    assert stats["phase_24_loss"].item() == pytest.approx(.55, abs=1e-6)
    assert stats["phase_localization_loss"].item() == pytest.approx(.5 * (.08/.125)**2, abs=1e-6)
    assert stats["cross_center"].item() == pytest.approx(.07, abs=1e-6)
    assert sign * torch.autograd.grad(crossing, field, retain_graph=True)[0].sum() > 0
    gt.backward()
    for tensor in (field, coarse, residual):
        assert sign * tensor.grad.sum() > 0


def test_shared_integer_supervision_keeps_ids_and_handles_no_labels():
    field = ((torch.arange(32.) - 4.) / 8.).expand(1, 1, 16, 16, 32).requires_grad_()
    coarse = field.detach().clone().requires_grad_()
    residual = torch.zeros(1, 1, 8, 8, 16, requires_grad=True)
    args = _labels([4., 12., 25.], [10, 11, 12])
    for n in (3, 0):
        gt, crossing, stats = losses.shared_integer_phase_loss(
            field, coarse, residual, *(a[:n] for a in args), deep_sup_weight=.025, localization_weight=.05,
        )
        grads = torch.autograd.grad(gt + crossing, (field, coarse, residual))
        if n:
            assert stats["phase_integer_mae"].item() == pytest.approx(.625 / 3)
            assert all(g.sum() > 0 for g in grads)
        else:
            assert gt == crossing == 0 and all(not g.any() for g in grads)


def test_shared_integer_config(tmp_path):
    path = Path(__file__).parent / "configs/atlas_joint_192_v9_3.json"
    run = json.loads(path.read_text())
    assert run["resume"].endswith("ckpt_006000.pt")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    cfg = train.load_v9_config(path, resume=str(checkpoint))
    assert cfg["phase_shared_integer_targets"] and cfg["val_every"] == 500
    assert not cfg["phase_local_alignment_weight"] and not cfg["phase_fractional_weight"]
    assert not train.load_v9_config(None)["phase_shared_integer_targets"]
    for key, value in (("phase_crossing_weight", 0), ("phase_local_alignment_weight", .25),
                       ("phase_fractional_weight", .25), ("split_phase_supervision", True)):
        changed = tmp_path / "changed.json"
        changed.write_text(json.dumps({**run, key: value}))
        with pytest.raises(ValueError, match="Shared integer targets"):
            train.load_v9_config(changed, resume=str(checkpoint))
