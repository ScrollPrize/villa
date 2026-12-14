"""Single phase field, optimizer transfer and integer localization."""
import json
from pathlib import Path

import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface import losses, train
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model


def test_single_phase_resume_and_gradient():
    torch.manual_seed(23)
    source = AtlasV9Model(init_backbone="none")
    student = AtlasV9Model(init_backbone="none", single_phase_head=True)
    old_opt = torch.optim.AdamW(source.parameter_groups())
    for p in source.heads.parameters():
        p.grad = torch.ones_like(p)
    old_opt.step()
    ck = dict(model=source.state_dict(), ema_model=source.state_dict(), opt=old_opt.state_dict())
    train._replace_pyramid(ck, source, student)
    student.load_state_dict(ck["model"])
    student.load_state_dict(ck["ema_model"])
    opt = torch.optim.AdamW(student.parameter_groups())
    opt.load_state_dict(ck["opt"])
    assert student.heads["phi_192"].weight not in opt.state
    assert opt.state[student.heads["band"].weight]["step"] == 1
    assert torch.equal(student.heads["band"].weight, source.heads["band"].weight)
    assert set(student.heads) == {"band", "Q", "phi_192"}
    ct = torch.randint(1, 255, (1, 32, 32, 32), dtype=torch.uint8)
    out = student(ct)
    assert set(out) == {"band", "Q", "phi_192", "phi_96"}
    phi = out["phi_192"]
    assert phi.shape == (1, 1, 32, 32, 32)
    pooled = torch.nn.functional.avg_pool3d(phi - phi.mean(), 2)
    torch.testing.assert_close(pooled, out["phi_96"])
    with torch.no_grad():
        torch.testing.assert_close(student(ct, phase_only=True)["phi_96"], pooled)
    phi.square().mean().backward()
    assert student.heads["phi_192"].weight.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in student.backbone.parameters())


def test_single_phase_config(tmp_path):
    cfg = json.loads((Path(__file__).parent / "configs/atlas_joint_192_single.json").read_text())
    path = tmp_path / "cfg.json"
    cfg["resume"] = cfg["phase_teacher_checkpoint"] = str(path)
    path.write_text(json.dumps(cfg))
    resolved = train.load_v9_config(path)
    assert resolved["single_phase_head"] and resolved["val_every"] == 500
    assert resolved["multiview_every_n_batches"] == resolved["multiview_loss_weight"] == 0
    assert resolved["phase_d2_weight"] == 20.
    for bad in (dict(phase_pyr_res_final=.01), dict(phase_deep_sup_weight=.01),
                dict(phase_teacher_fade=0), dict(direct_phase_192=True)):
        path.write_text(json.dumps({**cfg, **bad}))
        with pytest.raises(ValueError):
            train.load_v9_config(path)


def test_single_field_localization_moves_the_crossing():
    phi = ((torch.arange(32.) - 16.5) / 8).expand(1, 1, 32, 32, 32).requires_grad_()
    pts = torch.full((1, 8, 3), 16.)
    normals = torch.zeros_like(pts)
    normals[..., 2] = 1.
    loss, _, metrics = losses.shared_integer_phase_loss(
        phi, torch.nn.functional.avg_pool3d(phi.detach(), 8), None, pts, normals,
        torch.ones(1, 8, dtype=torch.bool), torch.tensor([0]), torch.tensor([-1]),
        deep_sup_weight=0., localization_weight=1.,
    )
    assert metrics["phase_localization_loss"] > 0
    loss.backward()
    assert phi.grad[..., 16].sum() < 0


def test_single_geometry_sees_variations_hidden_by_pooling():
    """Two opposing changes inside each 2-voxel cell disappear in phi_96."""
    x = torch.arange(16.).expand(1, 1, 16, 16, 16)
    ramp = .02 * x
    phase = (ramp + .03 * (2 * x.remainder(2) - 1)).requires_grad_()
    pooled = torch.nn.functional.avg_pool3d(phase, 2)
    torch.testing.assert_close(pooled, torch.nn.functional.avg_pool3d(ramp, 2))
    # Only one voxel in each 2³ cell is in band. Pooling the band first
    # would disable the tangent and gradient-floor penalties entirely.
    band = torch.full_like(phase, -10.)
    band[..., ::2, ::2, ::2] = 10.
    normals = torch.zeros(1, 3, 16, 16, 16)
    normals[:, 0] = 1.
    q = losses.normal_to_Q(normals)
    ct = torch.ones_like(phase[:, 0], dtype=torch.uint8)
    batch = dict(ct=ct, target_band=ct, code=ct, target_normal=normals,
                 sheet_pts_zyx=torch.empty(0, 8, 3), sheet_normals=torch.empty(0, 8, 3),
                 sheet_valid=torch.empty(0, 8, dtype=torch.bool), sheet_cube_idx=torch.empty(0, dtype=torch.long),
                 sheet_wrap_id=torch.empty(0, dtype=torch.long))
    cfg = train.load_v9_config(None)
    cfg.update(json.loads((Path(__file__).parent / "configs/atlas_joint_192_single.json").read_text()))
    cfg.update(band_loss_weight=0., orient_loss_weight=0.)
    # Even a supplied pair must not trigger an EMA forward when disabled.
    def unexpected_ema(*args, **kwargs):
        pytest.fail("Unexpected multiview training pass")

    batch["mv_has_pair"] = torch.tensor(True)
    output = dict(phi_192=phase, band=band, Q=q)
    total, stats = train._V9TrainStepModule(lambda _: output)(
        batch, torch.device("cpu"), cfg, band_guided_scale=1., mv_scale=1., ema_model=unexpected_ema)
    assert "mv_loss" not in stats and "mv_mae" not in stats
    # The absolute second difference is .12 along x and zero on both other axes.
    torch.testing.assert_close(stats["phase_d2_loss"], torch.tensor((.12 - .005) / 3))
    assert stats["phase_tan_loss"] > .005
    torch.testing.assert_close(stats["phase_gfloor_loss"], torch.tensor((1 - .02 / .035)**2), atol=1e-5, rtol=0)
    expected = sum(cfg[f"phase_{k}_weight"] * stats[f"phase_{k}_loss"] for k in ("d2", "tan", "gfloor"))
    torch.testing.assert_close(total, expected)
    total.backward()
    assert torch.isfinite(phase.grad).all() and (phase.grad * (phase.detach() - ramp)).sum() > 0
