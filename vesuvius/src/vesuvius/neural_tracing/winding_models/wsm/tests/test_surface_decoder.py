"""Regression tests for PromptedMeshCoarse3Head, 3-sheet loss, and shared surface_decoder helpers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.wsm.augmentation.coarse_mesh import (
    CoarseMeshGPUAugment,
    apply_flip_3d_q,
    build_continuation_prompt,
)
from vesuvius.neural_tracing.winding_models.wsm.augmentation.spatial import apply_nonlinear_ct_aug
from vesuvius.neural_tracing.winding_models.wsm.losses.mesh import (
    compute_coarse3_mesh_loss,
    symmetric_dirichlet_and_dihedral_reg,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.model import (
    PromptedMeshCoarse3Head,
)
from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.common import (
    CUBE_SIDE_VX,
    GRID_HALF,
    GRID_SIZE,
    GRID_STEP_VX,
    CoarseCubeCache,
    _cube_origin_coarse,
    _is_large_atlas_patch,
    _lr_scale,
    canonical_frame_from_normal,
    collate_coarse_mesh_batch,
    normal_from_coarse_grad,
    resample_gt_sheet_canonical,
)


def _make_synthetic_batch(
    batch_size: int = 1,
    *,
    use_q48: bool = False,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    g_res = 48 if use_q48 else 24
    # Smooth linear phase along Y: 1 wrap per 24 vx
    coords = torch.linspace(0.0, CUBE_SIDE_VX, g_res, device=device)
    _, yy, _ = torch.meshgrid(coords, coords, coords, indexing="ij")
    phi = ((yy - 192.0) / 24.0).view(1, 1, g_res, g_res, g_res).expand(batch_size, -1, -1, -1, -1).contiguous()
    grad = torch.zeros((batch_size, 3, g_res, g_res, g_res), device=device)
    grad[:, 1] = 16.0 / 24.0  # wraps per 16-vx cell

    ct_192 = torch.zeros((batch_size, 192, 192, 192), device=device)
    cfeat_24 = torch.zeros((batch_size, 256, 24, 24, 24), device=device)
    seed_zyx = torch.tensor([[192.0, 192.0, 192.0]], device=device).expand(batch_size, -1).contiguous()
    eu, ev, n0 = canonical_frame_from_normal(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    frame = torch.from_numpy(np.stack([eu, ev, n0], axis=0)).to(device).unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    offs = (torch.arange(-GRID_HALF, GRID_HALF + 1, device=device, dtype=torch.float32) * GRID_STEP_VX)
    iv, iu = torch.meshgrid(offs, offs, indexing="ij")
    gt_pts = torch.zeros((batch_size, 3, GRID_SIZE, GRID_SIZE, 3), device=device)
    gt_nrm = torch.zeros_like(gt_pts)
    for slot, dy in ((0, -24.0), (1, 0.0), (2, 24.0)):
        gt_pts[:, slot, :, :, 0] = 192.0 + iv
        gt_pts[:, slot, :, :, 1] = 192.0 + dy
        gt_pts[:, slot, :, :, 2] = 192.0 + iu
        gt_nrm[:, slot, :, :, 1] = 1.0

    gt_valid = torch.ones((batch_size, 3, GRID_SIZE, GRID_SIZE), device=device, dtype=torch.bool)
    gt_has_sheet = torch.tensor([[True, True, False]], device=device).expand(batch_size, -1).contiguous()
    band_96 = torch.ones((batch_size, 1, 96, 96, 96), device=device)

    out = {
        "ct_192": ct_192,
        "phi_24": phi,
        "grad_24": grad,
        "cfeat_24": cfeat_24,
        "seed_zyx": seed_zyx,
        "frame_uvn": frame,
        "gt_pts": gt_pts,
        "gt_nrm": gt_nrm,
        "gt_valid": gt_valid,
        "gt_has_sheet": gt_has_sheet,
        "band_96": band_96,
    }
    if use_q48:
        q_48 = torch.zeros((batch_size, 5, 48, 48, 48), device=device)
        q_48[:, 0] = -1.0 / 3.0
        q_48[:, 1] = 2.0 / 3.0
        out["q_48"] = q_48
    return out


def test_common_geometry_and_helpers():
    eu, ev, n0 = canonical_frame_from_normal(np.array([0.1, 0.9, -0.3], dtype=np.float32))
    assert np.isclose(np.linalg.norm(eu), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(ev), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(n0), 1.0, atol=1e-5)
    assert abs(float(np.dot(eu, ev))) < 1e-5
    assert abs(float(np.dot(eu, n0))) < 1e-5
    assert abs(float(np.dot(ev, n0))) < 1e-5

    grad = torch.zeros((3, 24, 24, 24), dtype=torch.float32)
    grad[1] = 0.75
    n_s = normal_from_coarse_grad(grad, np.array([192.0, 192.0, 192.0], dtype=np.float32))
    assert np.allclose(n_s, [0.0, 1.0, 0.0], atol=1e-5)

    # Flat planar GT sheet resampling & symmetric Dirichlet = 0 on exact 8-vx squares
    H, W = 60, 60
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    pts = np.stack([rr * 8.0, np.full_like(rr, 192.0), cc * 8.0], axis=-1)
    nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pts.shape).copy()
    val = np.ones((H, W), dtype=bool)
    eu_p, ev_p, n0_p = canonical_frame_from_normal(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    res = resample_gt_sheet_canonical(pts, nrm, val, 24, 24, eu_p, ev_p, n0_p)
    assert res is not None
    gt_pts, gt_nrm, gt_val = res
    assert gt_pts.shape == (GRID_SIZE, GRID_SIZE, 3)
    assert gt_val[GRID_HALF, GRID_HALF]

    sd_ext, sd_lab, dih_ext, fold = symmetric_dirichlet_and_dihedral_reg(
        torch.from_numpy(gt_pts)[None], torch.from_numpy(gt_val)[None]
    )
    assert float(sd_lab.item()) < 1e-5
    assert float(fold.item()) < 1e-6

    rng = np.random.default_rng(0)
    prev_pts, prev_mask, mode_id = build_continuation_prompt(gt_pts, gt_nrm, gt_val, rng, mode="strip")
    assert prev_pts.shape == gt_pts.shape
    assert prev_mask.shape == gt_val.shape
    assert mode_id == 1

    # Q flip equivariance
    q = torch.randn(5, 4, 4, 4)
    q_ff = apply_flip_3d_q(apply_flip_3d_q(q, (True, False, True)), (True, False, True))
    assert torch.allclose(q, q_ff)

    assert _is_large_atlas_patch({"area": 200_000.0, "bbox_min": [0, 0, 0], "bbox_max": [400, 100, 100]})
    assert not _is_large_atlas_patch({"area": 50_000.0, "bbox_min": [0, 0, 0], "bbox_max": [400, 100, 100]})
    assert _cube_origin_coarse(np.array([200.0, 200.0, 200.0]), (1024, 1024, 1024)) == (0, 0, 0)
    assert _lr_scale(10, 100, 20) == pytest.approx(0.5)

    cc_cache = CoarseCubeCache(max_cubes=2)
    cc_cache.put((0, 0, 0), {"a": 1})
    cc_cache.put((64, 0, 0), {"a": 2})
    cc_cache.put((128, 0, 0), {"a": 3})
    assert cc_cache.get((0, 0, 0)) == "MISS"
    assert cc_cache.get((64, 0, 0)) == {"a": 2}

    batch = collate_coarse_mesh_batch([{"x": torch.ones(2), "mode_id": 0, "meta": {"id": 1}}])
    assert batch["x"].shape == (1, 2)
    assert batch["mode_id"] == [0]


@pytest.mark.parametrize("use_coarse_q,cross_sheet", [(False, False), (True, True)])
def test_prompted_mesh_coarse3_forward_and_loss(use_coarse_q: bool, cross_sheet: bool):
    model = PromptedMeshCoarse3Head(
        cfeat_ch=256,
        f96_ch=16,
        f48_ch=32,
        f24_ch=32,
        hidden_dim=28,
        num_iters=1,
        num_heads=4,
        grad_checkpointing=False,
        cross_sheet_axial=cross_sheet,
        use_coarse_q=use_coarse_q,
    )
    batch = _make_synthetic_batch(batch_size=1, use_q48=use_coarse_q)
    out = model(
        batch["ct_192"],
        batch["phi_24"],
        batch["grad_24"],
        batch["cfeat_24"],
        batch["seed_zyx"],
        batch["frame_uvn"],
        q_48=batch.get("q_48"),
    )
    assert len(out["pts_list"]) == 1
    assert out["pts_list"][0].shape == (1, 3, GRID_SIZE, GRID_SIZE, 3)
    assert out["exist_list"][0].shape == (1, 3, GRID_SIZE, GRID_SIZE)

    loss, metrics = compute_coarse3_mesh_loss(
        out,
        batch["phi_24"],
        batch["band_96"],
        batch["gt_pts"],
        batch["gt_nrm"],
        batch["gt_valid"],
        batch["gt_has_sheet"],
    )
    assert torch.isfinite(loss)
    assert "loss_total" in metrics
    assert "order_viol" in metrics
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_vc_reader_ct_and_coarse_mesh_device_augmentations():
    rng = np.random.default_rng(123)
    ct_np = rng.integers(20, 220, size=(16, 16, 16), dtype=np.uint8)
    ct_np[:4] = 0
    aug_np = apply_nonlinear_ct_aug(ct_np, rng)
    assert aug_np.dtype == np.uint8 and aug_np.shape == ct_np.shape
    assert (aug_np[:4] == 0).all() and (aug_np[4:] >= 1).all()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ct_t = torch.from_numpy(ct_np).to(dev)
    aug_t = apply_nonlinear_ct_aug(ct_t, 42)
    assert aug_t.device == ct_t.device and aug_t.dtype == torch.uint8
    assert (aug_t[:4] == 0).all() and (aug_t[4:] >= 1).all()

    # On-device CoarseMeshGPUAugment runs flip + vc_reader CT jitter + Q equivariant flip on device
    gpu_aug = CoarseMeshGPUAugment(cfeat_drop_p=0.0, q_drop_p=0.0)
    ct_192 = torch.randn((2, 16, 16, 16), device=dev, dtype=torch.bfloat16)
    fg_48 = torch.zeros((2, 8, 8, 8), device=dev, dtype=torch.bool)
    fg_48[0, 0, 0, 0] = True
    cfeat = torch.randn((2, 4, 8, 8, 8), device=dev, dtype=torch.bfloat16)
    q_48 = torch.randn((2, 5, 8, 8, 8), device=dev, dtype=torch.bfloat16)
    flips = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
    seeds = torch.tensor([11, 22], dtype=torch.int64)
    ct_o, fg_o, cf_o, q_o = gpu_aug(ct_192, fg_48, cfeat, q_48, flips, seeds)
    assert ct_o.device == ct_192.device and ct_o.dtype == torch.bfloat16
    assert bool(fg_o[0, -1, 0, -1].item()) is True
    assert torch.equal(cf_o[0], cfeat[0].flip([1, 3]))
    assert torch.equal(q_o[0], apply_flip_3d_q(q_48[0], (True, False, True)))


def test_eval_grow_scoring_and_eval_winding_formatting():
    from vesuvius.neural_tracing.winding_models.wsm import eval_winding
    from vesuvius.neural_tracing.winding_models.wsm.surface_decoder import eval_grow

    yy, xx = np.meshgrid(np.linspace(0, 200, 51), np.linspace(0, 200, 51), indexing="ij")
    gt = np.stack([np.full_like(yy, 50.0), yy, xx], axis=-1).astype(np.float32)
    gv = np.ones((51, 51), dtype=bool)
    nb = np.stack([np.full_like(yy, 62.0), yy, xx], axis=-1).astype(np.float32).reshape(-1, 3)

    seed, fiber = eval_grow._pick_seed_and_fiber(gt, gv)
    assert seed.shape == (3,) and fiber is not None and len(fiber) == 64

    py, px = np.meshgrid(np.linspace(8, 192, 24), np.linspace(8, 192, 24), indexing="ij")
    pz = np.full_like(py, 50.5)
    pz[:, -2:] = 62.0
    pred = np.stack([pz, py, px], axis=-1).astype(np.float32)
    pv = np.ones((24, 24), dtype=bool)
    grow_res = {
        "pts_zyx": pred,
        "valid": pv,
        "n_tiles": 4,
        "n_rejected": 1,
        "n_winding_tiles": 2,
        "ov_norm_med_vx": 0.3,
        "ov_inlier_25vx": 1.0,
        "grow_s": 1.2,
    }
    m = eval_grow.score_grown_against_gt(grow_res, gt, gv, [nb], seed, 8.64)
    assert abs(m["norm_err_p50"] - 0.5) < 1e-3
    assert abs(m["wrap_jump_rate"] - (2.0 / 24.0)) < 0.02
    assert m["normal_flip_rate"] == 0.0
    assert 0.70 < m["gt_recall_2vx"] < 0.85

    md = eval_winding.format_comparison_markdown(
        [{"label": "test_m", "step": 1000, "metrics": {"n_val_cubes": 10, "sel_score": 0.05, "cert_anchor_recall": 0.95}}]
    )
    assert "`test_m`" in md and "0.0500" in md


