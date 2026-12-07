"""Unit tests for AtlasSurfaceModel geometry, discovery, losses, and end-to-end forward/backward."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _apply_3d_sym_ct_and_pts
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    canonical_frame_np,
    canonical_frame_torch,
    discover_windings_in_cube,
    make_plane_grid_torch,
    resample_tifxyz_to_canonical_grid,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import surface_decoder_loss
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel


def test_canonical_frame_orthonormal_and_torch_parity():
    for vec in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-0.3, 0.7, -0.6], [0.95, 0.2, -0.2]):
        f_np = canonical_frame_np(np.array(vec, dtype=np.float32))
        f_th = canonical_frame_torch(torch.tensor(vec, dtype=torch.float32)).numpy()
        assert np.allclose(f_np @ f_np.T, np.eye(3), atol=1e-5)
        assert abs(np.linalg.det(f_np) - 1.0) < 1e-5
        assert np.allclose(f_np, f_th, atol=1e-5)


def test_resample_rotated_and_curved_tifxyz():
    r_grid = np.linspace(-60.0, 60.0, 25)
    c_grid = np.linspace(-60.0, 60.0, 25)
    rr, cc = np.meshgrid(r_grid, c_grid, indexing="ij")
    ang = math.radians(37.0)
    u = rr * math.cos(ang) - cc * math.sin(ang)
    v = rr * math.sin(ang) + cc * math.cos(ang)
    R = 90.0
    theta = u / R
    z = 64.0 + v
    y = 64.0 + R * np.sin(theta)
    x = 64.0 + R * (np.cos(theta) - 1.0)
    xyz_zyx = np.stack([z, y, x], axis=-1).astype(np.float32)
    valid = np.ones((25, 25), dtype=bool)

    res = resample_tifxyz_to_canonical_grid(xyz_zyx, valid, (12, 12), grid_size=33, spacing=4.0, side=128)
    assert res is not None
    pts, val, anc, frame = res
    assert int(val.sum()) > 400
    assert np.allclose(anc, np.array([64.0, 64.0, 64.0]), atol=1e-3)
    assert np.allclose(pts[16, 16], anc, atol=1e-3)
    du = (pts[17, 16] - pts[15, 16]) / 8.0
    dv = (pts[16, 17] - pts[16, 15]) / 8.0
    assert abs(float(np.dot(du / np.linalg.norm(du), frame[0])) - 1.0) < 0.02
    assert abs(float(np.dot(dv / np.linalg.norm(dv), frame[1])) - 1.0) < 0.02
    vp = pts[val]
    rad = np.sqrt((vp[:, 1] - 64.0) ** 2 + (vp[:, 2] - (64.0 - R)) ** 2)
    assert float(np.abs(rad - R).max()) < 0.35


def test_discover_windings_in_multi_sheet_cube():
    side = 64
    xs = [14, 24, 34, 44, 54]
    band_p = torch.zeros((side, side, side), dtype=torch.float32)
    normal_zyx = torch.zeros((3, side, side, side), dtype=torch.float32)
    normal_zyx[2] = 1.0
    emb = torch.zeros((32, side, side, side), dtype=torch.float32)
    x_coord = torch.arange(side, dtype=torch.float32)
    phase = (x_coord[None, None, :] - 14.0).expand(side, side, side) / 10.0

    for wi, cx in enumerate(xs):
        band_p[:, :, cx - 1 : cx + 2] = 0.92
        x0 = 0 if wi == 0 else (xs[wi - 1] + cx) // 2
        x1 = side if wi == len(xs) - 1 else (cx + xs[wi + 1]) // 2
        emb[wi, :, :, x0:x1] = 1.0

    found = discover_windings_in_cube(band_p, normal_zyx, emb, phase, border=4, min_vox=50)
    assert len(found) == 5
    found_x = [float(w["anchor_zyx"][2].item()) for w in found]
    for exp_x, got_x in zip(xs, found_x):
        assert abs(exp_x - got_x) <= 2.0


def test_surface_decoder_forward_backward_and_loss():
    model = AtlasSurfaceModel(winding_ckpt=None, pretrained_atlas=False, freeze_encoder=True)
    b = 2
    enc = {
        "tokens": torch.randn(b, 480, 16, 16, 16),
        "tok_proj": model.tok_proj(torch.randn(b, 480, 16, 16, 16)),
        "feat": torch.randn(b, 32, 128, 128, 128),
        "band_p": torch.full((b, 1, 128, 128, 128), 0.8),
        "normal_zyx": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, 128, 128, 128).contiguous(),
        "embedding": torch.nn.functional.normalize(torch.randn(b, 32, 128, 128, 128), dim=1),
        "phase": torch.linspace(0.0, 8.0, 128)[None, None, None, None, :].expand(b, 1, 128, 128, 128).contiguous(),
        "band_64": torch.full((b, 1, 64, 64, 64), 0.8),
        "normal_64": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, 64, 64, 64).contiguous(),
        "emb_64": torch.nn.functional.normalize(torch.randn(b, 32, 64, 64, 64), dim=1),
        "phase_64": torch.linspace(0.0, 8.0, 64)[None, None, None, None, :].expand(b, 1, 64, 64, 64).contiguous(),
    }
    cube_idx = torch.tensor([0, 0, 1], dtype=torch.long)
    anchor_zyx = torch.tensor([[64.0, 64.0, 40.0], [64.0, 64.0, 80.0], [64.0, 64.0, 64.0]])
    frame_zyx = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 3))
    gt_pts = make_plane_grid_torch(anchor_zyx, frame_zyx, 33, 4.0).clamp(2.0, 125.0)
    gt_valid = torch.ones((3, 33, 33), dtype=torch.bool)

    pred = model.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx)
    assert pred["pts_17"].shape == (3, 17, 17, 3)
    assert pred["pts_33"].shape == (3, 33, 33, 3)
    assert pred["valid_33"].shape == (3, 33, 33)

    loss, m = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 10
    assert all(torch.isfinite(g).all() for g in grads)


def test_3d_sym_and_tifxyz_write(tmp_path: Path):
    ct = np.zeros((128, 128, 128), dtype=np.uint8)
    ct[10, 20, 30] = 200
    pts = np.array([[[10.0, 20.0, 30.0]]], dtype=np.float32)
    val = np.array([[True]])
    ct2, sh2 = _apply_3d_sym_ct_and_pts(ct, [(pts, val)], (True, False, True), (2, 0, 1))
    z, y, x = (int(round(v)) for v in sh2[0][0][0, 0])
    assert ct2[z, y, x] == 200

    surf = tifxyz.Surface(np.full((9, 9, 3), 50.0, dtype=np.float32), uuid="test_u", scale=(0.25, 0.25))
    out_p = tmp_path / "surf_test"
    tifxyz.write(out_p, surf, overwrite=True)
    loaded = tifxyz.read(out_p)
    assert loaded.shape == (9, 9)


def test_partial_gt_validity_masking():
    """gt_valid=0 on strong same-winding continuations inside cube must be ignored; air/border/other-wrap must still be penalized."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _partial_gt_valid_sup_mask

    side = 64
    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.05),
        "phase": torch.zeros((1, 1, side, side, side)),
        "embedding": torch.zeros((1, 32, side, side, side)),
    }
    enc["embedding"][:, 0] = 1.0  # wrap 0 everywhere by default
    # Put a crisp continuation sheet at x=32 with wrap 0 (cos=1, dphi=0, band=0.9)
    enc["band_p"][:, :, :, :, 31:34] = 0.90
    # Put an adjacent wrap 1 at x=48 (band=0.9, but emb=e1 -> cos=0, dphi=1.0)
    enc["band_p"][:, :, :, :, 47:50] = 0.90
    enc["phase"][:, :, :, :, 46:] = 1.0
    enc["embedding"][:, 0, :, :, 46:] = 0.0
    enc["embedding"][:, 1, :, :, 46:] = 1.0

    # 2x2 grid of 4 test points, all with gt_valid=False:
    # [0,0]: continuation on wrap 0 inside cube (z=32,y=32,x=32) -> MUST BE IGNORED (sup=False)
    # [0,1]: air inside cube (z=32,y=32,x=12) -> MUST BE SUPERVISED (sup=True)
    # [1,0]: adjacent wrap 1 inside cube (z=32,y=32,x=48) -> MUST BE SUPERVISED (sup=True)
    # [1,1]: out-of-cube border (z=1,y=32,x=32) -> MUST BE SUPERVISED (sup=True)
    pts = torch.tensor([[[[32.0, 32.0, 32.0], [32.0, 32.0, 12.0]], [[32.0, 32.0, 48.0], [1.0, 32.0, 32.0]]]])
    gt_valid = torch.zeros((1, 2, 2), dtype=torch.bool)
    cube_idx = torch.zeros((1,), dtype=torch.long)
    phi_m = torch.tensor([0.0])
    emb_m = torch.zeros((1, 32))
    emb_m[0, 0] = 1.0

    sup = _partial_gt_valid_sup_mask(pts, gt_valid, enc, cube_idx, phi_m, emb_m)
    assert bool(sup[0, 0, 0].item()) is False  # same-winding continuation ignored!
    assert bool(sup[0, 0, 1].item()) is True   # air penalized
    assert bool(sup[0, 1, 0].item()) is True   # adjacent wrap penalized
    assert bool(sup[0, 1, 1].item()) is True   # out-of-cube penalized


def test_192_49x49_joint_forward_backward_and_uv_resize(tmp_path: Path):
    """Verify 192^3 (24^3 tokens, 25->49 grid), uv_query 17x17->25x25 warm-start, and joint backward."""
    m128 = AtlasSurfaceModel(winding_ckpt=None, coarse_grid=17, fine_grid=33, pretrained_atlas=False, freeze_encoder=True)
    ckpt_p = tmp_path / "surf_128.pt"
    torch.save({"model": m128.state_dict()}, ckpt_p)

    m192 = AtlasSurfaceModel(
        winding_ckpt=None,
        coarse_grid=25,
        fine_grid=49,
        spacing=4.0,
        refine_radii=((-12.0, -6.0, 0.0, 6.0, 12.0), (-4.0, -2.0, 0.0, 2.0, 4.0)),
        refine_caps=(20.0, 8.0),
        pretrained_atlas=False,
        freeze_encoder=False,
        trainable_blocks=1,
        grad_checkpointing=True,
    )
    loaded = m192.load_surface_head_checkpoint(ckpt_p)
    assert loaded > 20
    assert m192.uv_query.shape == (1, 25 * 25, 256)

    # Synthetic 192^3 encoder dict (24^3 tokens, 96^3 half-res, 192^3 full-res)
    b = 1
    enc = {
        "tokens": torch.randn(b, 480, 24, 24, 24),
        "tok_proj": m192.tok_proj(torch.randn(b, 480, 24, 24, 24)),
        "feat": torch.randn(b, 32, 192, 192, 192),
        "band_p": torch.full((b, 1, 192, 192, 192), 0.8),
        "normal_zyx": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, 192, 192, 192).contiguous(),
        "embedding": torch.nn.functional.normalize(torch.randn(b, 32, 192, 192, 192), dim=1),
        "phase": torch.linspace(0.0, 12.0, 192)[None, None, None, None, :].expand(b, 1, 192, 192, 192).contiguous(),
        "band_64": torch.full((b, 1, 96, 96, 96), 0.8),
        "normal_64": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, 96, 96, 96).contiguous(),
        "emb_64": torch.nn.functional.normalize(torch.randn(b, 32, 96, 96, 96), dim=1),
        "phase_64": torch.linspace(0.0, 12.0, 96)[None, None, None, None, :].expand(b, 1, 96, 96, 96).contiguous(),
    }
    cube_idx = torch.tensor([0, 0], dtype=torch.long)
    anchor_zyx = torch.tensor([[96.0, 96.0, 64.0], [96.0, 96.0, 128.0]])
    frame_zyx = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 2))
    gt_pts = make_plane_grid_torch(anchor_zyx, frame_zyx, 49, 4.0).clamp(2.0, 189.0)
    gt_valid = torch.ones((2, 49, 49), dtype=torch.bool)

    pred = m192.decode_windings(enc, cube_idx, anchor_zyx, frame_zyx)
    assert pred["pts_17"].shape == (2, 25, 25, 3)
    assert pred["pts_33"].shape == (2, 49, 49, 3)
    assert pred["valid_33"].shape == (2, 49, 49)

    loss, m = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid, mask_partial_gt_valid=True)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in m192.surface_head_parameters() if p.grad is not None]
    assert len(grads) > 10 and all(torch.isfinite(g).all() for g in grads)


def test_joint_config_and_dataset_smoke():
    import json
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import JointAtlasDataset

    cfg_p = Path("/scratch/sean/winding_atlas/runs/atlas_joint_192/config.json")
    cfg = json.loads(cfg_p.read_text())
    assert cfg["side"] == 192 and cfg["coarse_grid"] == 25 and cfg["fine_grid"] == 49
    assert cfg["mask_partial_gt_valid"] is True
    for key in ("sheets_config", "index_path", "unlabeled_manifest"):
        assert Path(cfg[key]).is_file(), f"Missing {key}: {cfg[key]}"
    idx = json.loads(Path(cfg["index_path"]).read_text())
    ds = JointAtlasDataset(
        idx, "val", cache_dir=cfg["cache_dir"], side=192, grid_size=49, spacing=4.0, max_surface_sheets=4
    )
    sample = ds[0]
    assert sample["ct"].shape == (192, 192, 192)
    assert sample["gt_pts_33"].shape[1:] == (49, 49, 3)
    assert sample["gt_pts_33"].shape[0] >= 1


def test_inter_sheet_repulsion_and_discovered_consistency():
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import canonical_frame_torch, make_plane_grid_torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        discovered_surface_consistency_loss,
        inter_sheet_repulsion_loss,
    )

    # 1. Repulsion: two colliding distinct wraps must have >0 loss and push-apart gradients
    frame = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    anc_close = torch.tensor([[32.0, 32.0, 20.0], [32.0, 32.0, 20.5]])
    pts_close = make_plane_grid_torch(anc_close, frame, 9, 4.0).clone().requires_grad_(True)
    valid = torch.ones((2, 9, 9), dtype=torch.bool)
    cidx = torch.tensor([0, 0], dtype=torch.long)
    phi_m = torch.tensor([1.0, 2.0])
    emb_m = torch.zeros((2, 8))
    emb_m[0, 0] = 1.0
    emb_m[1, 1] = 1.0

    l_rep, m_rep = inter_sheet_repulsion_loss(pts_close, valid, cidx, phi_m, emb_m, min_sep=2.0)
    l_rep.backward()
    assert float(l_rep.item()) > 1.5
    assert float(m_rep["sheet_overlap_rate"].item()) == 1.0
    # Sheet 0 (at x=20.0) should get pushed toward -x (grad > 0), Sheet 1 (at x=20.5) toward +x (grad < 0)
    assert float(pts_close.grad[0, :, :, 2].mean().item()) > 0.0
    assert float(pts_close.grad[1, :, :, 2].mean().item()) < 0.0

    # Separated wraps (>= 8 vx apart) must get zero repulsion & zero overlap
    anc_far = torch.tensor([[32.0, 32.0, 20.0], [32.0, 32.0, 28.0]])
    pts_far = make_plane_grid_torch(anc_far, frame, 9, 4.0)
    l_far, m_far = inter_sheet_repulsion_loss(pts_far, valid, cidx, phi_m, emb_m, min_sep=2.0)
    assert float(l_far.item()) == 0.0
    assert float(m_far["sheet_overlap_rate"].item()) == 0.0

    # 2. Discovered self-supervised consistency loss produces finite gradients
    side = 48
    x = torch.arange(side, dtype=torch.float32)
    band_p = torch.full((1, 1, side, side, side), 0.05)
    band_p[:, :, 12:36, 12:36, 19:22] = 0.85
    band_p[:, :, 12:36, 12:36, 20] = 0.95
    phase = (x[None, None, None, None, :] / 10.0).expand(1, 1, side, side, side).clone()
    emb = torch.zeros((1, 8, side, side, side))
    emb[:, 0] = 1.0
    enc = {"band_p": band_p, "phase": phase, "embedding": emb}

    f1 = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    a1 = torch.tensor([[24.0, 24.0, 20.4]])  # slightly off x=20, spans both on-sheet and air
    p_c = make_plane_grid_torch(a1, f1, 5, 8.0).clone().requires_grad_(True)
    p_m = make_plane_grid_torch(a1, f1, 9, 4.0).clone().requires_grad_(True)
    p_f = make_plane_grid_torch(a1, f1, 9, 4.0).clone().requires_grad_(True)
    v_c = torch.zeros((1, 5, 5), requires_grad=True)
    v_m = torch.zeros((1, 9, 9), requires_grad=True)
    v_f = torch.zeros((1, 9, 9), requires_grad=True)
    pred = {
        "pts_17": p_c, "valid_17": v_c,
        "pts_33_mid": p_m, "valid_33_mid": v_m,
        "pts_33": p_f, "valid_33": v_f,
        "phi_m": torch.tensor([2.0]),
        "emb_m": emb_m[:1],
    }
    l_disc, m_disc = discovered_surface_consistency_loss(pred, enc, torch.tensor([0], dtype=torch.long))
    l_disc.backward()
    assert torch.isfinite(l_disc) and float(l_disc.item()) > 0.0
    assert p_f.grad is not None and torch.isfinite(p_f.grad).all()
    assert v_f.grad is not None and torch.isfinite(v_f.grad).all() and float(v_f.grad.abs().sum().item()) > 0.0


def test_evaluate_cube_extraction_audit():
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import canonical_frame_torch, make_plane_grid_torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import evaluate_cube_extraction

    side = 64
    band_p = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    xs = [18.0, 32.0, 46.0]
    for cx in xs:
        band_p[:, :, 12:52, 12:52, int(cx)] = 0.9

    frames = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 3))
    ancs = torch.tensor([[32.0, 32.0, cx] for cx in xs])
    pts_g = make_plane_grid_torch(ancs, frames, 13, 4.0)
    val_logits = torch.full((3, 13, 13), 4.0)
    emb_m = torch.eye(3, 8)
    phi_m = torch.tensor([1.0, 2.0, 3.0])

    inf = {
        "enc": {"band_p": band_p},
        "windings": [{"phi_m": phi_m[i]} for i in range(3)],
        "pred": {"pts_33": pts_g, "valid_33": val_logits, "phi_m": phi_m, "emb_m": emb_m},
    }
    gt_p = [pts_g[0], pts_g[1]]
    gt_v = [torch.ones((13, 13), dtype=torch.bool)] * 2
    res = evaluate_cube_extraction(inf, gt_p, gt_v)
    assert res["cube_windings"] == 3.0
    assert abs(res["phase_gap_med"] - 1.0) < 1e-4
    assert res["band_coverage"] > 0.99
    assert res["gt_recall"] > 0.99
    assert res["cube_overlap"] == 0.0
