"""Focused tests for the shared-backbone coarse-to-fine 2x pyramid and 48^3 coarse heads."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from .. import context_figures, model as atlas_model, train, val_overlap
from ..losses import coarse as coarse_losses, geometry as geometry_losses


def _tiny_coarse_pyramid(**overrides) -> atlas_model.AtlasV9Model:
    kw = dict(
        init_backbone="none",
        geometry_v15=True,
        coarse_pyramid_2x=True,
        coarse_delta_24_max_turns=2.0,
        coarse_delta_48_max_turns=1.0,
        phase_head_res=True,
        pooled_phasor_grid=4,
        phase_snap_width=8,
        widths=(32, 24, 16, 16),
    )
    kw.update(overrides)
    return atlas_model.AtlasV9Model(**kw)


def test_crop_coarse_with_halo_coordinates_and_gradients():
    gd = 24
    coords = torch.arange(gd, dtype=torch.float32) * 16.0 + 8.0
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    a, b, c, d = 0.031, -0.027, 0.043, -1.7
    phi_global = (a * zz + b * yy + c * xx + d)[None, None].clone().requires_grad_(True)

    u = torch.arange(gd, dtype=torch.float32) * 8.0 + 4.0
    uz, uy, ux = torch.meshgrid(u, u, u, indexing="ij")
    origins = [(6, 6, 6), (2, 2, 2), (10, 10, 10), (1, 11, 5)]
    for oz, oy, ox in origins:
        expected = a * (16.0 * oz + uz) + b * (16.0 * oy + uy) + c * (16.0 * ox + ux) + d
        out_tuple = atlas_model.crop_coarse_with_halo(phi_global, (oz, oy, ox))
        assert out_tuple.shape == (1, 1, gd, gd, gd)
        torch.testing.assert_close(out_tuple[0, 0], expected, atol=1e-4, rtol=0)

    out_batch = atlas_model.crop_coarse_with_halo(phi_global, torch.tensor(origins, dtype=torch.long))
    assert out_batch.shape == (len(origins), 1, gd, gd, gd)
    for i, ori in enumerate(origins):
        torch.testing.assert_close(out_batch[i : i + 1], atlas_model.crop_coarse_with_halo(phi_global, ori), atol=1e-5, rtol=0)

    phi_g = phi_global.detach().clone().requires_grad_(True)
    atlas_model.crop_coarse_with_halo(phi_g, torch.tensor([[2, 10, 5]])).square().sum().backward()
    mask = torch.zeros((gd, gd, gd), dtype=torch.bool)
    mask[1:15, 9:23, 4:18] = True
    assert (phi_g.grad[0, 0][mask].abs() > 0).all()
    assert (phi_g.grad[0, 0][~mask] == 0).all()

    with pytest.raises(ValueError, match="halo-safe"):
        atlas_model.crop_coarse_with_halo(phi_global, (0, 6, 6))


def test_coarse_pyramid_forward_bounds_and_all_param_grads():
    torch.manual_seed(7)
    m = _tiny_coarse_pyramid()
    groups = m.parameter_groups(coarse_lr=1.5e-4)
    assert "coarse_pyramid" in [g["name"] for g in groups]

    ct = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (2, 32, 32, 32), dtype=torch.uint8)
    ori = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long)

    out = m(ct, context_ct=ctx, fine_origin_cells=ori, predict_context=True)
    assert out["phi_global"].shape == (2, 1, 4, 4, 4)
    assert out["phi_192"].shape == (2, 1, 32, 32, 32)
    assert out["phi_global"].mean(dim=(2, 3, 4)).abs().max() < 1e-5

    pts = torch.tensor([
        [[8.0, 16.0, 16.0]] * 12,
        [[20.0, 16.0, 16.0]] * 12,
        [[10.0, 16.0, 16.0]] * 12,
        [[22.0, 16.0, 16.0]] * 12,
    ], dtype=torch.float32) + torch.randn(4, 12, 3) * 0.5
    nrm = torch.zeros_like(pts)
    nrm[..., 0] = 1.0
    val = torch.ones((4, 12), dtype=torch.bool)
    cidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    wids = torch.tensor([0, 2, 0, 2], dtype=torch.long)
    code = torch.ones((2, 32, 32, 32), dtype=torch.uint8)
    cfg = dict(geometry_losses.DEFAULTS, coarse_deep_sup_weight=0.25, coarse_delta_24_max_turns=2.0, coarse_delta_48_max_turns=1.0)
    geom, metrics = geometry_losses.geometry_loss(out, ct, code, (pts, nrm, val, cidx, wids), None, None, cfg)
    (geom + out["band"].square().mean() + out["Q"].square().mean()).backward()
    assert "coarse_winding_loss" in metrics and torch.isfinite(metrics["coarse_winding_loss"])
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters without gradients: {missing}"


def test_shared_regional_inference_preserves_gauge():
    torch.manual_seed(11)
    m = _tiny_coarse_pyramid().eval()
    ct_a = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)
    ct_b = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)
    ctx = torch.randint(20, 220, (1, 64, 64, 64), dtype=torch.uint8)
    o_a, o_b = (1, 2, 2), (3, 2, 2)

    with torch.no_grad():
        phi_global = m.predict_coarse(ctx)
        out_e2e = m(ct_a, context_ct=ctx, fine_origin_cells=o_a)
        out_reuse = m(ct_a, phi_global=phi_global, fine_origin_cells=o_a)
        torch.testing.assert_close(out_e2e["phi_192"], out_reuse["phi_192"], atol=1e-6, rtol=0)

        z_ramp = torch.linspace(-8.0, 8.0, 8).view(1, 1, 8, 1, 1).expand(1, 1, 8, 8, 8).contiguous()
        out_r_a = m(ct_a, phi_global=z_ramp, fine_origin_cells=o_a)
        out_r_b = m(ct_b, phi_global=z_ramp, fine_origin_cells=o_b)
        mean_diff = float(out_r_b["phi_96"].mean() - out_r_a["phi_96"].mean())
        assert abs(mean_diff - (2.0 / 7.0) * 16.0) < 0.05


def test_coarse_48_heads_warmstart_losses_val_overlap_and_config(tmp_path):
    torch.manual_seed(7)
    base_cfg = {
        "architecture": atlas_model.V15,
        "coarse_pyramid_2x": True,
        "coarse_48_heads": False,
        "pooled_phasor_grid": 4,
        "phase_snap_width": 8,
        "phase_snap_extra_dilations": [2],
        "phase_snap_triton": False,
        "decoder_width_96": 32,
        "decoder_width_192": 16,
        "phase_head_res": True,
    }
    m24 = atlas_model.build_v9_model(base_cfg, init_backbone="none", grad_checkpointing=False).eval()
    c48_cfg = dict(
        base_cfg,
        coarse_48_heads=True,
        coarse_48_channels=32,
        coarse_48_delta_max_turns=1.0,
        coarse_grad_checkpointing=True,
    )
    m48 = atlas_model.build_v9_model(c48_cfg, init_backbone="none", grad_checkpointing=False).eval()
    train._warm_start_from_ema(m48, {"cfg": base_cfg, "ema_model": m24.state_dict()})

    ct = torch.randint(10, 220, (2, 1, 64, 64, 64), dtype=torch.uint8)
    ctx = torch.randint(10, 220, (2, 1, 64, 64, 64), dtype=torch.uint8)
    ori = torch.tensor([[1, 2, 3], [3, 1, 2]], dtype=torch.long)

    with torch.no_grad():
        o24 = m24(ct, context_ct=ctx, fine_origin_cells=ori)
        o48 = m48(ct, context_ct=ctx, fine_origin_cells=ori)

    assert o48["phi_global"].shape == (2, 1, 16, 16, 16)
    assert o48["Q_global"].shape == (2, 5, 16, 16, 16)
    assert "band_global" not in o48
    torch.testing.assert_close(o48["phi_192"], o24["phi_192"], atol=1e-5, rtol=0)

    # Losses + backward through coarse_48_decoder & Q_coarse / int-lock
    m48.train()
    o_tr = m48(ct, context_ct=ctx, fine_origin_cells=ori)
    s_pts = torch.rand((4, 32, 3), dtype=torch.float32) * 56.0 + 4.0
    s_nrm = torch.zeros((4, 32, 3), dtype=torch.float32)
    s_nrm[..., 0] = 1.0
    s_val = torch.ones((4, 32), dtype=torch.bool)
    s_cidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    s_wid = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    cq_loss, _ = coarse_losses.coarse_q_loss(o_tr["Q_coarse_24"], s_pts, s_nrm, s_val, s_cidx, coord_shape=(64, 64, 64))
    cil_loss, _ = coarse_losses.coarse_int_lock_loss(o_tr["phi_coarse_24"], s_pts, s_val, s_cidx, s_wid, coord_shape=(64, 64, 64))
    ctx_q_pts = torch.zeros((2, 32, 7), dtype=torch.float32)
    ctx_q_pts[..., :3] = torch.rand((2, 32, 3)) * 100.0 + 14.0
    ctx_q_pts[..., 3] = 1.0
    ctx_q_pts[..., 6] = 1.0
    ccq_loss, _ = coarse_losses.coarse_context_q_loss(o_tr["Q_global"], ctx_q_pts, side=64)
    ccil_loss, _ = coarse_losses.coarse_context_int_lock_loss(o_tr["phi_global"], ctx_q_pts, side=64)
    (o_tr["phi_global"].square().mean() + cq_loss + ccq_loss + cil_loss + ccil_loss).backward()
    assert m48.heads["delta_phi_coarse_48"].weight.grad is not None
    assert m48.heads["Q_coarse"][3].weight.grad is not None
    assert m48.coarse_48_decoder.block_48.first.weight.grad is not None

    # val_overlap + real A100 config + context figure
    m48.eval()
    ori_a, ori_b = val_overlap.shared_pair_origins(64, 8, axis=2, side_sign=1)
    pair = {
        "ct_a": torch.randint(10, 200, (64, 64, 64), dtype=torch.uint8),
        "ctx_a": torch.randint(10, 200, (64, 64, 64), dtype=torch.uint8),
        "ct_b": torch.randint(10, 200, (64, 64, 64), dtype=torch.uint8),
        "ctx_b": torch.randint(10, 200, (64, 64, 64), dtype=torch.uint8),
        "pair_ctx": torch.randint(10, 200, (64, 64, 64), dtype=torch.uint8),
        "axis": 2,
        "side_sign": 1,
        "ori_a": ori_a,
        "ori_b": ori_b,
    }
    ov_m, _ = val_overlap.run_overlap_validation(m48, [pair], torch.device("cpu"), is_ddp=False)
    assert ov_m.get("ov_pairs") == 1.0

    a100_cfg = json.loads((Path(__file__).parent.parent / "configs/atlas30k_coarse_pyramid_18k_coarse48_10k.json").read_text())
    a100_cfg["resume"] = ""
    a100_cfg["warm_start"] = ""
    cfg_p = tmp_path / "a100.json"
    cfg_p.write_text(json.dumps(a100_cfg))
    resolved = train.load_v9_config(cfg_p)
    assert resolved["coarse_pyramid_2x"] is True and resolved["coarse_48_heads"] is True

    fig_p = tmp_path / "ctx5.png"
    context_figures.save_context_figure(
        fig_p,
        np.full((64, 64, 64), 100, dtype=np.uint8),
        np.zeros((64, 64, 64), dtype=np.float32),
        np.full((64, 64, 64), 100, dtype=np.uint8),
        np.zeros((16, 16, 16), dtype=np.float32),
        "test 5-col Q-only",
        32,
        32,
        Q_context=np.zeros((5, 16, 16, 16), dtype=np.float32),
    )
    assert fig_p.exists() and fig_p.stat().st_size > 10_000
