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
    """Unlabeled interior gt_valid=0 vertices must NEVER be penalized; gt_valid=1 and out-of-cube must be supervised."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _partial_gt_valid_sup_mask

    side = 64
    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.05),
        "phase": torch.zeros((1, 1, side, side, side)),
        "embedding": torch.zeros((1, 32, side, side, side)),
    }
    enc["embedding"][:, 0] = 1.0

    # 2x2 grid of 4 test points (well-spaced so healthy=True):
    # [0,0]: gt_valid=True inside cube -> supervised (sup=True)
    # [0,1]: gt_valid=False inside cube -> unlabeled, MUST BE IGNORED (sup=False)
    # [1,0]: gt_valid=False inside cube -> unlabeled, MUST BE IGNORED (sup=False)
    # [1,1]: gt_valid=False out-of-cube (z=-1) -> MUST BE SUPERVISED as valid=0 (sup=True)
    pts = torch.tensor([[[[32.0, 32.0, 32.0], [32.0, 32.0, 12.0]], [[32.0, 32.0, 48.0], [-1.0, 32.0, 32.0]]]])
    gt_valid = torch.zeros((1, 2, 2), dtype=torch.bool)
    gt_valid[0, 0, 0] = True
    cube_idx = torch.zeros((1,), dtype=torch.long)
    phi_m = torch.tensor([0.0])
    emb_m = torch.zeros((1, 32))
    emb_m[0, 0] = 1.0

    sup = _partial_gt_valid_sup_mask(pts, gt_valid, enc, cube_idx, phi_m, emb_m)
    assert bool(sup[0, 0, 0].item()) is True   # labeled positive supervised
    assert bool(sup[0, 0, 1].item()) is False  # unlabeled interior ignored
    assert bool(sup[0, 1, 0].item()) is False  # unlabeled interior ignored
    assert bool(sup[0, 1, 1].item()) is True   # out-of-cube penalized as valid=0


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


def test_3pass_local_normal_warmstart_from_2pass_ckpt(tmp_path: Path):
    """3-pass + local-normal model warm-starts cleanly from 2-pass joint ckpt with zero step-0 shift."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import discovered_surface_consistency_loss

    m2 = AtlasSurfaceModel(
        winding_ckpt=None,
        dim=128,
        heads=4,
        num_layers=1,
        coarse_grid=9,
        fine_grid=17,
        spacing=4.0,
        refine_channels=32,
        refine_dilations=(1, 2),
        refine_radii=((-8.0, 0.0, 8.0), (-3.0, 0.0, 3.0)),
        refine_caps=(12.0, 6.0),
        use_local_normal_input=False,
        pretrained_atlas=False,
        freeze_encoder=True,
    )
    m2.eval()
    ckpt_p = tmp_path / "joint_2pass.pt"
    torch.save({"step": 10000, "model": m2.state_dict()}, ckpt_p)

    m3 = AtlasSurfaceModel(
        winding_ckpt=ckpt_p,
        dim=128,
        heads=4,
        num_layers=1,
        coarse_grid=9,
        fine_grid=17,
        spacing=4.0,
        refine_channels=32,
        refine_dilations=(1, 2),
        refine_radii=((-8.0, 0.0, 8.0), (-3.0, 0.0, 3.0), (-1.5, 0.0, 1.5)),
        refine_caps=(12.0, 6.0, 2.5),
        use_local_normal_input=True,
        pretrained_atlas=False,
        freeze_encoder=True,
    )
    n_loaded = m3.load_surface_head_checkpoint(ckpt_p)
    assert n_loaded > 20
    assert m3.num_refine == 3
    m3.eval()

    side = 64
    b = 1
    torch.manual_seed(0)
    tok = torch.randn(b, 480, 8, 8, 8)
    enc2 = {
        "tokens": tok,
        "tok_proj": m2.tok_proj(tok),
        "feat": torch.randn(b, 32, side, side, side),
        "band_p": torch.full((b, 1, side, side, side), 0.8),
        "normal_zyx": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, side, side, side).contiguous(),
        "embedding": torch.nn.functional.normalize(torch.randn(b, 32, side, side, side), dim=1),
        "phase": torch.linspace(0.0, 6.0, side)[None, None, None, None, :].expand(b, 1, side, side, side).contiguous(),
        "band_64": torch.full((b, 1, 32, 32, 32), 0.8),
        "normal_64": torch.tensor([0.0, 0.0, 1.0])[None, :, None, None, None].expand(b, 3, 32, 32, 32).contiguous(),
        "emb_64": torch.nn.functional.normalize(torch.randn(b, 32, 32, 32, 32), dim=1),
        "phase_64": torch.linspace(0.0, 6.0, 32)[None, None, None, None, :].expand(b, 1, 32, 32, 32).contiguous(),
    }
    enc3 = dict(enc2)
    enc3["tok_proj"] = m3.tok_proj(tok)

    cidx = torch.tensor([0, 0], dtype=torch.long)
    anc = torch.tensor([[32.0, 32.0, 20.0], [32.0, 32.0, 44.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 2))
    with torch.no_grad():
        p2 = m2.decode_windings(enc2, cidx, anc, frm)
        p3 = m3.decode_windings(enc3, cidx, anc, frm)
    # Zero-padded local-normal conv channels + zero-init refine_delta[2] => identical step-0 geometry!
    assert torch.allclose(p2["pts_33"], p3["pts_33"], atol=1e-4)
    assert len(p3["pts_refine_steps"]) == 3

    # Backward with curvature + tail weighting + 3-stage discovered consistency
    m3.train()
    enc3_t = dict(enc2)
    enc3_t["tok_proj"] = m3.tok_proj(tok)
    pred = m3.decode_windings(enc3_t, cidx, anc, frm)
    gt_pts = make_plane_grid_torch(anc, frm, 17, 4.0).clamp(2.0, side - 3.0)
    # Add synthetic curvature bump to exercise curvature weights
    gt_pts = gt_pts.clone()
    gt_pts[:, 8, 8, 2] += 3.0
    gt_val = torch.ones((2, 17, 17), dtype=torch.bool)
    l_s, m_s = surface_decoder_loss(
        pred, enc3_t, cidx, frm, gt_pts, gt_val,
        curvature_weight_alpha=1.5, tail_weight=0.35, tail_frac=0.15,
    )
    l_d, _ = discovered_surface_consistency_loss(pred, enc3_t, cidx)
    (l_s + 0.15 * l_d).backward()
    assert torch.isfinite(l_s) and torch.isfinite(l_d)
    assert "err_n_p90" in m_s and "err_n_p95" in m_s
    assert m3.refine_delta[2].weight.grad is not None and torch.isfinite(m3.refine_delta[2].weight.grad).all()


def test_residual_discovery_and_tiled_inference():
    """Residual pass catches uncovered wraps with zero overlap, and tiled inference merges global coords."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import rasterize_surfaces_occupancy

    side = 64
    xs = [16, 32, 48]
    band_p = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    normal_zyx = torch.zeros((1, 3, side, side, side), dtype=torch.float32)
    normal_zyx[:, 2] = 1.0
    emb = torch.zeros((1, 32, side, side, side), dtype=torch.float32)
    x_coord = torch.arange(side, dtype=torch.float32)
    phase = ((x_coord - 16.0) / 16.0)[None, None, None, None, :].expand(1, 1, side, side, side).clone()
    for wi, cx in enumerate(xs):
        band_p[:, :, 10:54, 10:54, cx - 1 : cx + 2] = 0.92
        x0 = 0 if wi == 0 else (xs[wi - 1] + cx) // 2
        x1 = side if wi == len(xs) - 1 else (cx + xs[wi + 1]) // 2
        emb[:, wi, :, :, x0:x1] = 1.0

    # Dummy lightweight model overriding encode_cube + decode_windings to test residual + tiling deterministically
    model = AtlasSurfaceModel(
        winding_ckpt=None, dim=128, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=4.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
        refine_caps=(4.0, 2.0), pretrained_atlas=False, freeze_encoder=True,
    )
    model.encode_cube = lambda ct_b: {
        "band_p": band_p.to(ct_b.device),
        "normal_zyx": normal_zyx.to(ct_b.device),
        "embedding": emb.to(ct_b.device),
        "phase": phase.to(ct_b.device),
    }

    def _mock_decode(enc, cube_idx, anchor_zyx, frame_zyx, phi_m=None, emb_m=None):
        pts = make_plane_grid_torch(anchor_zyx, frame_zyx, 9, 4.0)
        val = torch.full((anchor_zyx.shape[0], 9, 9), 4.0, device=anchor_zyx.device)
        return {
            "pts_17": pts[:, ::2, ::2], "valid_17": val[:, ::2, ::2],
            "pts_33_mid": pts, "valid_33_mid": val,
            "pts_33": pts, "valid_33": val,
            "pts_refine_steps": [pts, pts], "valid_refine_steps": [val, val],
            "phi_m": phi_m, "emb_m": emb_m,
        }

    model.decode_windings = _mock_decode

    # Force Pass 1 to find only 1 winding (max_windings=1); residual pass must pick up the remaining 2 wraps
    # AND can also extend the oversized 44x44 sheet beyond the 32x32 mock grid with zero overlap!
    inf_no_res = model.infer_cube_all_windings(
        torch.zeros((side, side, side), dtype=torch.uint8),
        border=4, min_vox=50, max_windings=1, residual_pass=False,
    )
    inf = model.infer_cube_all_windings(
        torch.zeros((side, side, side), dtype=torch.uint8),
        border=4, min_vox=50, max_windings=1, residual_pass=True, max_residual=4, residual_min_vox=40,
    )
    assert len(inf["windings"]) >= 3
    assert sum(1 for w in inf["windings"] if not w["is_residual"]) == 1
    assert sum(1 for w in inf["windings"] if w["is_residual"]) >= 2
    found_phis = {round(float(w["phi_m"].item())) for w in inf["windings"]}
    assert found_phis == {0, 1, 2}
    occ0 = rasterize_surfaces_occupancy(
        inf_no_res["pred"]["pts_33"], inf_no_res["pred"]["valid_33"].sigmoid() > 0.5, (side, side, side), dilate_radius=1.5
    )
    occ = rasterize_surfaces_occupancy(
        inf["pred"]["pts_33"], inf["pred"]["valid_33"].sigmoid() > 0.5, (side, side, side), dilate_radius=1.5
    )
    cov0 = float(occ0[band_p[0, 0] > 0.5].float().mean().item())
    cov1 = float(occ[band_p[0, 0] > 0.5].float().mean().item())
    assert cov1 > cov0 + 0.40
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import evaluate_cube_extraction
    audit = evaluate_cube_extraction(inf, [], [])
    assert audit["cube_overlap"] == 0.0

    # Tiled inference across a 96x64x64 volume with tile_side=64, stride=32 -> 2 tiles
    tiled = model.infer_volume_tiled(
        torch.zeros((96, 64, 64), dtype=torch.uint8),
        tile_side=64, stride=32, cube_border_vx=4.0,
        border=4, min_vox=50, max_windings=3, residual_pass=False,
    )
    assert tiled["n_tiles"] == 2
    assert len(tiled["patches"]) == 6
    max_z = max(float(p["pts_zyx"][p["valid"], 0].max().item()) for p in tiled["patches"])
    assert max_z > 64.0  # second tile shifted into global Z coordinates!


def test_winding_completeness_loss_and_same_wrap_dups_metric():
    """Completeness loss pulls truncated single meshes to cover their full winding; audit catches same-wrap dups."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        evaluate_cube_extraction,
        winding_completeness_loss,
    )

    side = 64
    dh = side // 2
    band_64 = torch.zeros((1, 1, dh, dh, dh), dtype=torch.float32)
    band_64[:, :, 4:28, 4:28, 16] = 0.92  # full sheet at x=32.5, z,y in [8.5, 56.5]
    emb_64 = torch.zeros((1, 8, dh, dh, dh), dtype=torch.float32)
    emb_64[:, 0] = 1.0
    phase_64 = torch.full((1, 1, dh, dh, dh), 2.0, dtype=torch.float32)
    enc = {"band_64": band_64, "emb_64": emb_64, "phase_64": phase_64}

    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    anc = torch.tensor([[32.5, 32.5, 32.5]])
    # Complete 13x13 @ 5vx mesh (spans 60x60) -> covers entire sheet
    pts_full = make_plane_grid_torch(anc, frm, 13, 5.0)
    val_full = torch.full((1, 13, 13), 4.0)
    pred_full = {
        "pts_33": pts_full, "valid_33": val_full,
        "phi_m": torch.tensor([2.0]), "emb_m": emb_64[0, :, 16, 16, 16][None],
    }
    l_full, m_full = winding_completeness_loss(pred_full, enc, torch.tensor([0]), spacing=5.0)
    assert float(l_full.item()) < 0.05
    assert float(m_full["comp_recall"].item()) > 0.95

    # Truncated small 5x5 @ 5vx mesh (spans only 20x20) with low valid logits -> strong recall loss + grads
    pts_small = make_plane_grid_torch(anc, frm, 5, 5.0).clone().requires_grad_(True)
    val_small = torch.full((1, 5, 5), -2.0, requires_grad=True)
    pred_small = {
        "pts_33": pts_small, "valid_33": val_small,
        "phi_m": torch.tensor([2.0]), "emb_m": emb_64[0, :, 16, 16, 16][None],
    }
    l_sm, m_sm = winding_completeness_loss(pred_small, enc, torch.tensor([0]), spacing=5.0)
    l_sm.backward()
    assert float(l_sm.item()) > 1.0
    assert float(m_sm["comp_recall"].item()) < 0.30
    assert pts_small.grad is not None and float(pts_small.grad.abs().sum().item()) > 0.0
    assert val_small.grad is not None and float(val_small.grad.abs().sum().item()) > 0.0

    # Audit: two fragmented half-meshes on the SAME winding must trigger same_wrap_dups == 1 and low per_winding_cov
    band_p = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    band_p[:, :, 10:54, 10:54, 32] = 0.92
    emb_full = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    emb_full[:, 0] = 1.0
    phase_full = torch.full((1, 1, side, side, side), 2.0, dtype=torch.float32)
    anc2 = torch.tensor([[20.0, 32.0, 32.0], [44.0, 32.0, 32.0]])
    frm2 = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 2))
    pts2 = make_plane_grid_torch(anc2, frm2, 5, 5.0)  # each 20x20, covering only ~half of 44x44 sheet
    val2 = torch.full((2, 5, 5), 4.0)
    inf_dup = {
        "enc": {"band_p": band_p, "embedding": emb_full, "phase": phase_full},
        "windings": [{"phi_m": torch.tensor(2.0)}, {"phi_m": torch.tensor(2.0)}],
        "pred": {
            "pts_33": pts2, "valid_33": val2,
            "phi_m": torch.tensor([2.0, 2.0]),
            "emb_m": emb_full[0, :, 32, 32, 32][None].repeat(2, 1),
        },
    }
    audit = evaluate_cube_extraction(inf_dup, [], [])
    assert audit["same_wrap_dups"] == 1.0
    assert audit["per_winding_cov"] < 0.65


def test_normal_profile_zero_pads_outside_cube():
    """Out-of-cube overhang vertices must see (band=0, cos=0, dphi=1, ncos=0, feat=0), never border-clamped papyrus."""
    model = AtlasSurfaceModel(
        winding_ckpt=None, dim=128, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True,
    )
    side = 32
    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.95),
        "phase": torch.full((1, 1, side, side, side), 2.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
        "normal_zyx": torch.zeros((1, 3, side, side, side)),
        "feat": torch.full((1, 32, side, side, side), 1.5),
    }
    enc["embedding"][:, 0] = 1.0
    enc["normal_zyx"][:, 2] = 1.0
    pts = torch.tensor([[[[16.0, 16.0, 16.0], [-10.0, 16.0, 16.0]], [[16.0, 16.0, 40.0], [16.0, 16.0, 16.0]]]])
    n_loc = torch.tensor([[[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]])
    emb_m = torch.zeros((1, 8))
    emb_m[0, 0] = 1.0
    out = model._sample_normal_profile(enc, torch.tensor([0]), pts, n_loc, torch.tensor([2.0]), emb_m, (0.0,))
    # Inside point: band=0.95, cos=1.0, dphi=0.0, ncos=1.0, feat=1.5
    assert abs(float(out[0, 0, 0, 0].item()) - 0.95) < 1e-4
    assert abs(float(out[0, 1, 0, 0].item()) - 1.0) < 1e-4
    assert abs(float(out[0, 2, 0, 0].item()) - 0.0) < 1e-4
    assert abs(float(out[0, 4, 0, 0].item()) - 1.5) < 1e-4
    # Outside point: band=0, cos=0, dphi=1.0, ncos=0, feat=0
    assert float(out[0, 0, 0, 1].item()) == 0.0
    assert float(out[0, 1, 0, 1].item()) == 0.0
    assert float(out[0, 2, 0, 1].item()) == 1.0
    assert float(out[0, 3, 0, 1].item()) == 0.0
    assert float(out[0, 4:, 0, 1].abs().max().item()) == 0.0


def test_grid_normals_masked_and_completeness_border_guard():
    """Masked grid normals ignore (0,0,0) invalid borders; completeness never pushes out-of-cube vertices valid."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import grid_normals_torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import winding_completeness_loss

    # 1. Planar sheet at x=50 with invalid (0,0,0) exterior ring -> masked normals MUST stay exact [0,0,1] everywhere!
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    anc = torch.tensor([[50.0, 50.0, 50.0]])
    pts = make_plane_grid_torch(anc, frm, 9, 5.0)
    valid = torch.zeros((1, 9, 9), dtype=torch.bool)
    valid[:, 2:7, 2:7] = True
    pts_zeroed = torch.where(valid[..., None], pts, torch.zeros_like(pts))

    n_unmasked = grid_normals_torch(pts_zeroed, frm[:, 2, :])
    n_masked = grid_normals_torch(pts_zeroed, frm[:, 2, :], valid=valid)
    # Unmasked fails badly on the perimeter, masked is exact [0,0,1] on every single valid vertex
    assert float((n_unmasked[valid][:, 2]).abs().min().item()) < 0.7
    assert float((n_masked[valid][:, 2]).abs().min().item()) > 0.999

    # 2. Completeness validity pull must NOT push an out-of-cube vertex (z=1.0) to valid=1
    dh = 32  # full side = 64
    band_64 = torch.zeros((1, 1, dh, dh, dh), dtype=torch.float32)
    band_64[:, :, 2:5, 10:22, 16] = 0.92  # winding voxels near z=4.5..8.5
    emb_64 = torch.zeros((1, 8, dh, dh, dh), dtype=torch.float32)
    emb_64[:, 0] = 1.0
    phase_64 = torch.full((1, 1, dh, dh, dh), 1.0, dtype=torch.float32)
    enc = {"band_64": band_64, "emb_64": emb_64, "phase_64": phase_64}

    pts_out = torch.full((1, 3, 3, 3), 32.0)
    pts_out[..., 0] = -2.0  # ALL vertices outside [0, side-1]^3 (at z=-2.0, still within 4.5 vx of z=2.5!)
    val_out = torch.full((1, 3, 3), -4.0, requires_grad=True)
    pred = {
        "pts_33": pts_out, "valid_33": val_out,
        "phi_m": torch.tensor([1.0]), "emb_m": emb_64[0, :, 3, 16, 16][None],
    }
    l_comp, _ = winding_completeness_loss(pred, enc, torch.tensor([0]), spacing=5.0)
    l_comp.backward()
    assert val_out.grad is not None and float(val_out.grad.abs().max().item()) == 0.0


def test_sheet_wide_winding_identity_immune_to_jittered_anchor():
    """Sheet-wide GT (phi_m, emb_m) must match the true sheet even when anchor_zyx is jittered onto an adjacent wrap."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.joint_train import _sample_sheet_winding_identity

    side = 48
    enc = {
        "phase": torch.full((1, 1, side, side, side), 5.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
    }
    # True sheet at x=20 has phi=2.0, emb=e0; adjacent wrap at x=23 has phi=3.0, emb=e1
    enc["phase"][:, :, :, :, 18:22] = 2.0
    enc["embedding"][:, 0, :, :, 18:22] = 1.0
    enc["phase"][:, :, :, :, 22:] = 3.0
    enc["embedding"][:, 1, :, :, 22:] = 1.0

    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    gt_anc = torch.tensor([[24.0, 24.0, 20.0]])
    gt_pts = make_plane_grid_torch(gt_anc, frm, 9, 4.0)
    gt_val = torch.ones((1, 9, 9), dtype=torch.bool)
    # Jittered anchor sits at x=23 (on the WRONG adjacent wrap!)
    bad_anc = torch.tensor([[24.0, 24.0, 23.0]])
    phi_m, emb_m = _sample_sheet_winding_identity(enc, torch.tensor([0]), gt_pts, gt_val, bad_anc, stride=2)
    assert abs(float(phi_m[0].item()) - 2.0) < 1e-4
    assert float(emb_m[0, 0].item()) > 0.99 and float(emb_m[0, 1].item()) < 0.01


def test_half_cell_shifted_coincident_sheets_repulsion_and_overlap():
    """Half-cell shifted coincident 5-vx sheets (3.54-vx vertex gap) must trigger repulsion and high voxel overlap."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        evaluate_cube_extraction,
        inter_sheet_repulsion_loss,
    )

    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    p0 = make_plane_grid_torch(torch.tensor([[32.0, 32.0, 32.0]]), frm, 7, 5.0)[0]
    # Shift by half a 5-vx cell along u & v and 0.5 vx along normal -> nearest raw vertex distance is 3.57 vx (> 2.2)!
    p1 = make_plane_grid_torch(torch.tensor([[34.5, 34.5, 32.5]]), frm, 7, 5.0)[0]
    pts = torch.stack([p0, p1], dim=0).clone().requires_grad_(True)
    val = torch.full((2, 7, 7), 4.0)
    phi_m = torch.tensor([1.0, 2.0])
    emb_m = torch.zeros((2, 8))
    emb_m[0, 0] = 1.0
    emb_m[1, 1] = 1.0

    # 1. Upsampled repulsion loss must catch the coincident plane and produce finite gradients
    l_rep, _ = inter_sheet_repulsion_loss(pts, val, torch.tensor([0, 0]), phi_m=phi_m, emb_m=emb_m)
    l_rep.backward()
    assert float(l_rep.item()) > 0.1
    assert pts.grad is not None and torch.isfinite(pts.grad).all() and float(pts.grad.abs().max().item()) > 0.0

    # 2. 4x-upsampled voxel-occupancy overlap must flag coincident distinct wraps (> 0.7)
    side = 64
    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.1),
        "embedding": torch.zeros((1, 8, side, side, side)),
        "phase": torch.full((1, 1, side, side, side), 1.0),
    }
    enc["embedding"][:, 0] = 1.0
    inf = {
        "enc": enc,
        "windings": [{"phi_m": torch.tensor(1.0)}, {"phi_m": torch.tensor(2.0)}],
        "pred": {"pts_33": pts.detach(), "valid_33": val, "phi_m": phi_m, "emb_m": emb_m},
    }
    audit = evaluate_cube_extraction(inf, [], [])
    assert audit["cube_overlap"] > 0.70

    # 3. Empty predictions with non-empty GT must report gt_recall == 0.0 (never NaN)
    inf_empty = {"enc": enc, "windings": [], "pred": None}
    audit_empty = evaluate_cube_extraction(inf_empty, [p0], [torch.ones((7, 7), dtype=torch.bool)])
    assert audit_empty["gt_recall"] == 0.0


def test_grid_normals_curved_fold_no_sign_flip():
    """A curved cylindrical fold spanning >130 deg must have smooth normals with no 180-deg sign discontinuity."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import grid_normals_torch

    # Quarter-plus cylinder spanning 0..140 deg around Z axis (normal swings from +X to beyond -Y)
    g = 15
    u = torch.linspace(0.0, 28.0, g)
    theta = torch.linspace(0.0, math.radians(140.0), g)
    r = 12.0
    uu, tt = torch.meshgrid(u, theta, indexing="ij")
    pts = torch.stack([uu + 16.0, 32.0 + r * torch.sin(tt), 32.0 + r * torch.cos(tt)], dim=-1)[None]
    # Fallback normal points along +X (theta=0), which has NEGATIVE dot product at theta > 90 deg!
    fb = torch.tensor([[0.0, 0.0, 1.0]])

    for mask in (None, torch.ones((1, g, g), dtype=torch.bool)):
        n = grid_normals_torch(pts, fb, valid=mask)[0]
        # Adjacent normals along the bend must stay continuously oriented (dot > 0.9, never flip to -1)
        adj_dot = (n[:, :-1] * n[:, 1:]).sum(dim=-1)
        assert float(adj_dot.min().item()) > 0.90


def test_affinity_fp32_phase_and_ckpt_loader_guards(tmp_path):
    """Large |phase| preserves sub-0.1 precision in affinity tokens; loader safely skips incompatible shapes."""
    model = AtlasSurfaceModel(
        winding_ckpt=None, dim=64, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True, use_local_normal_input=False,
    )
    dh = 8
    enc = {
        "band_p": torch.full((1, 1, dh * 2, dh * 2, dh * 2), 0.9),
        "band_64": torch.full((1, 1, dh, dh, dh), 0.9),
        "emb_64": torch.zeros((1, 8, dh, dh, dh)),
        "phase_64": torch.full((1, 1, dh, dh, dh), 32.0),
        "normal_64": torch.zeros((1, 3, dh, dh, dh)),
    }
    enc["emb_64"][:, 0] = 1.0
    enc["normal_64"][:, 2] = 1.0
    emb_m = torch.zeros((2, 8))
    emb_m[:, 0] = 1.0
    anc = torch.full((2, 3), float(dh))
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    tok = model._build_winding_affinity_tok(enc, torch.tensor([0, 0]), anc, frm, torch.tensor([32.0, 32.1]), emb_m)
    # Channel 0 is w_self: dphi=0.0 vs dphi=0.1 must remain clearly distinct even at |phase|=32
    assert float(tok[0, 0].mean().item()) > float(tok[1, 0].mean().item()) + 0.02

    # Loader guard: incompatible uv_query dim and non-+3 conv width must be safely skipped, not crash
    bad_sd = {
        "uv_query": torch.randn(1, 25, 128),  # wrong dim (128 != 64)
        "refiners.0.net.0.weight": torch.randn(16, 10, 3, 3),  # wrong in_ch & use_local_normal_input=False
    }
    ckpt_file = tmp_path / "bad_surface.pt"
    torch.save({"model": bad_sd}, ckpt_file)
    loaded = model.load_surface_head_checkpoint(ckpt_file)
    assert loaded == 0


def test_discover_windings_preserves_adjacent_wraps_with_similar_embedding():
    """Distinct wraps (|dphi| >= 1.0) sharing smooth 8D embeddings (cos ~ 0.75 > 0.55) must ALL be discovered."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import discover_windings_in_cube

    side = 48
    band_p = torch.zeros((side, side, side), dtype=torch.float32)
    phase = torch.zeros((side, side, side), dtype=torch.float32)
    normal = torch.zeros((3, side, side, side), dtype=torch.float32)
    normal[2] = 1.0
    emb = torch.zeros((8, side, side, side), dtype=torch.float32)

    # 3 planar sheets at x=12, 24, 36 with phi=1, 2, 3 and pairwise emb cosine ~0.78 (> 0.55!)
    e_vecs = [
        torch.tensor([0.90, 0.4359, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        torch.tensor([1.00, 0.0000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        torch.tensor([0.90, -0.4359, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    for cx, phi_v, ev in zip((12, 24, 36), (1.0, 2.0, 3.0), e_vecs):
        band_p[:, :, cx - 1 : cx + 2] = 0.92
        phase[:, :, cx - 4 : cx + 5] = phi_v
        emb[:, :, :, cx - 4 : cx + 5] = ev[:, None, None, None]

    windings = discover_windings_in_cube(band_p, normal, emb, phase, border=2, min_vox=80)
    phis = sorted(float(w["phi_m"].item()) for w in windings)
    assert len(windings) == 3, f"Expected all 3 wraps, got {len(windings)} ({phis})"
    assert abs(phis[0] - 1.0) < 0.1 and abs(phis[1] - 2.0) < 0.1 and abs(phis[2] - 3.0) < 0.1


def test_wall_skirt_collapsed_overhang_rejected_and_pushed_outward():
    """Collapsed overhang rings piled on a cube wall must be rejected as valid continuations and pushed outward."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        _grid_regularization,
        _partial_gt_valid_sup_mask,
        _uncollapsed_grid_mask,
    )

    # 9x9 sheet at spacing=5.0 moving along +Z with u and +Y with v, centered at (24, 24, 24)
    g = 9
    u = torch.arange(g, dtype=torch.float32) * 5.0 + 4.0  # z = 4, 9, 14, ..., 44
    v = torch.arange(g, dtype=torch.float32) * 5.0 + 4.0
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    pts = torch.stack([uu, vv, torch.full_like(uu, 24.0)], dim=-1)[None]
    # Simulate a wall-pulling skirt: pile outer rows u=0,1 right onto u=2 (z=14.0 -> 0.0 vx edge!)
    pts[:, 0, :, 0] = 14.0
    pts[:, 1, :, 0] = 14.0
    pts = pts.clone().requires_grad_(True)

    healthy = _uncollapsed_grid_mask(pts, spacing=5.0)
    assert not bool(healthy[0, 0].any()) and not bool(healthy[0, 1].any())
    assert bool(healthy[0, 4:8, 2:7].all())

    # High band_p everywhere inside the cube: collapsed rows u=0,1 must STILL have sup_mask=True (supervised to valid=0!)
    side = 48
    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.95),
        "phase": torch.full((1, 1, side, side, side), 1.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
    }
    enc["embedding"][:, 0] = 1.0
    gt_val = torch.ones((1, g, g), dtype=torch.bool)
    gt_val[:, :2, :] = False
    sup = _partial_gt_valid_sup_mask(
        pts, gt_val, enc, torch.tensor([0]), torch.tensor([1.0]), enc["embedding"][0, :, 0, 0, 0][None], spacing=5.0
    )
    assert bool(sup[0, 0].all()) and bool(sup[0, 1].all())

    # Full-grid regularization must push collapsed row u=1 OUTWARD (negative Z direction -> positive dL/dz!)
    l_reg = _grid_regularization(pts, torch.ones((1, g, g), dtype=torch.bool), spacing=5.0)
    l_reg.backward()
    assert pts.grad is not None and torch.isfinite(pts.grad).all()
    # Gradient descent does z <- z - lr * grad_z, so grad_z > 0 on every vertex pushes z=14 outward toward z=9!
    assert float(pts.grad[0, 1, :, 0].min().item()) > 0.005


def test_border_zero_full_edge_gt_and_direct_overhang_supervision():
    """border=0 marks valid right to [0, side-1]^3 and preserves uncropped GT overhang for outward supervision."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import resample_tifxyz_to_canonical_grid
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import surface_decoder_loss

    # Planar uncropped tifxyz spanning z in [-20, 84], y in [-20, 84], x = 32 inside a 64^3 crop
    side = 64
    r = np.linspace(-20.0, 84.0, 53, dtype=np.float32)
    c = np.linspace(-20.0, 84.0, 53, dtype=np.float32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    xyz_zyx = np.stack([rr, cc, np.full_like(rr, 32.0)], axis=-1)
    valid = np.ones((53, 53), dtype=bool)

    res = resample_tifxyz_to_canonical_grid(xyz_zyx, valid, (26, 26), grid_size=17, spacing=5.0, side=side)
    assert res is not None
    gt_pts, gt_val, _, frm = res
    # Inside [0, 63] must be valid right up to the edge (e.g. z <= 2 and z >= 61)
    assert float(gt_pts[gt_val, 0].min()) <= 2.5
    assert float(gt_pts[gt_val, 0].max()) >= 60.5
    # Out-of-cube overhang vertices must be gt_val=False yet preserve true <0 / >63 coordinates!
    out_mask = (~gt_val) & ((gt_pts[..., 0] < -1.0) | (gt_pts[..., 0] > side))
    assert int(out_mask.sum()) > 20

    # Verify surface_decoder_loss directly pulls an overhang vertex trapped at the cube wall (z=2)
    # back outward toward its true GT overhang coordinate (z < 0)
    gt_pts_t = torch.from_numpy(gt_pts)[None]
    gt_val_t = torch.from_numpy(gt_val)[None]
    frm_t = torch.from_numpy(frm)[None]
    pts_pred = gt_pts_t.clone()
    neg_z = (~gt_val_t) & (gt_pts_t[..., 0] < -2.0)
    pts_pred[neg_z, 0] = 2.0  # trap out-of-cube overhang inside the wall at z=2!
    pts_pred = pts_pred.clone().requires_grad_(True)
    pts_c = pts_pred[:, ::2, ::2]
    val_f = torch.where(gt_val_t, torch.full_like(gt_val_t, 4.0, dtype=torch.float32), torch.full_like(gt_val_t, -4.0, dtype=torch.float32))
    val_c = val_f[:, ::2, ::2]

    enc = {
        "band_p": torch.full((1, 1, side, side, side), 0.9),
        "phase": torch.full((1, 1, side, side, side), 1.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
    }
    enc["embedding"][:, 0] = 1.0
    pred = {
        "pts_17": pts_c, "valid_17": val_c,
        "pts_33_mid": pts_pred, "valid_33_mid": val_f,
        "pts_33": pts_pred, "valid_33": val_f,
        "pts_refine_steps": [pts_pred], "valid_refine_steps": [val_f],
        "phi_m": torch.tensor([1.0]), "emb_m": enc["embedding"][0, :, 0, 0, 0][None],
    }
    loss, _ = surface_decoder_loss(pred, enc, torch.tensor([0]), frm_t, gt_pts_t, gt_val_t, spacing=5.0, reg_weight=0.0)
    loss.backward()
    assert pts_pred.grad is not None and torch.isfinite(pts_pred.grad).all()
    # Positive grad_z pushes trapped z=2 vertices outward toward negative z!
    assert float(pts_pred.grad[neg_z, 0].min().item()) > 1e-4


def test_factored_scene_fuse_matches_dense_concat_exactly():
    """Factored 1x1x1 scene_fuse must match dense cat(tok_proj[cube_idx], aff_f) to fp32 precision."""
    model = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True,
    )
    tok_proj = torch.randn(2, 32, 4, 4, 4)
    aff_f = torch.randn(5, 64, 4, 4, 4)
    cube_idx = torch.tensor([0, 0, 1, 1, 0], dtype=torch.long)

    ref = model.scene_fuse(torch.cat((tok_proj[cube_idx], aff_f), dim=1))
    w = model.scene_fuse[0].weight
    c_tok = tok_proj.shape[1]
    factored = model.scene_fuse[2](
        model.scene_fuse[1](
            torch.nn.functional.conv3d(tok_proj, w[:, :c_tok], None)[cube_idx]
            + torch.nn.functional.conv3d(aff_f, w[:, c_tok:], model.scene_fuse[0].bias)
        )
    )
    assert float((ref - factored).abs().max().item()) < 1e-5


def test_zero_init_capacity_expansion_exact_identity_on_resume():
    """Expanding surface_layers + winding.token_refine via load_joint_resume_state_dict must be exact identity at step 0."""
    torch.manual_seed(7)
    base = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=2,
        coarse_grid=5, fine_grid=9, spacing=4.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=False, trainable_blocks=0,
        token_refine_dilations=(),
    ).eval()
    expanded = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=4,
        coarse_grid=5, fine_grid=9, spacing=4.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=False, trainable_blocks=0,
        token_refine_dilations=(1, 2),
    ).eval()

    missing = expanded.load_joint_resume_state_dict(base.state_dict())
    assert any(k.startswith("blocks.2.") for k in missing)
    assert any(k.startswith("blocks.3.") for k in missing)
    assert any(k.startswith("winding.token_refine.") for k in missing)

    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    cidx = torch.tensor([0], dtype=torch.long)
    anc = torch.tensor([[16.0, 16.0, 16.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))

    with torch.no_grad():
        enc0 = base.encode_cube(ct)
        enc1 = expanded.encode_cube(ct)
        p0 = base.decode_windings(enc0, cidx, anc, frm)
        p1 = expanded.decode_windings(enc1, cidx, anc, frm)

    assert float((enc0["band"] - enc1["band"]).abs().max().item()) < 1e-5
    assert float((enc0["phase"] - enc1["phase"]).abs().max().item()) < 1e-5
    assert float((p0["pts_33"] - p1["pts_33"]).abs().max().item()) < 1e-5
    assert float((p0["valid_33"] - p1["valid_33"]).abs().max().item()) < 1e-5

    # Verify gradients flow cleanly into BOTH new token_refine blocks and new cross-attention blocks
    expanded.train()
    enc_g = expanded.encode_cube(ct)
    p_g = expanded.decode_windings(enc_g, cidx, anc, frm)
    loss = p_g["pts_33"].square().mean() + p_g["valid_33"].square().mean() + enc_g["band"].square().mean()
    loss.backward()
    tr_gn = max(float(p.grad.abs().max().item()) for p in expanded.winding.token_refine.parameters() if p.grad is not None)
    b3_gn = max(float(p.grad.abs().max().item()) for p in expanded.blocks[3].parameters() if p.grad is not None)
    assert tr_gn > 0.0 and b3_gn > 0.0


def test_triton_kernels_and_zero_sync_losses_exact_parity():
    """Verify separable trilinear upsample, group_norm_3d, fused RMSNorm, and zero-sync losses match reference math."""
    from torch import nn
    from torch.nn import functional as F
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        _decomposed_vertex_loss,
        _grid_regularization,
    )
    from vesuvius.neural_tracing.winding_models.triton_kernels import (
        group_norm_3d,
        patch_fused_rms_norm,
        trilinear_upsample_3d,
    )

    torch.manual_seed(0)
    # 1) trilinear_upsample_3d forward + backward exact parity (NCDHW and NDHWC)
    for cl in (False, True):
        x = torch.randn(1, 8, 4, 4, 4, dtype=torch.float32)
        if cl:
            x = x.to(memory_format=torch.channels_last_3d)
        x_ref = x.clone().requires_grad_(True)
        x_opt = x.clone().requires_grad_(True)
        dy = torch.randn(1, 8, 32, 32, 32, dtype=torch.float32)
        if cl:
            dy = dy.to(memory_format=torch.channels_last_3d)
        y_ref = F.interpolate(x_ref, size=(32, 32, 32), mode="trilinear", align_corners=False)
        y_ref.backward(dy)
        y_opt = trilinear_upsample_3d(x_opt, (32, 32, 32))
        y_opt.backward(dy)
        assert float((y_ref - y_opt).abs().max().item()) < 1e-5
        torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-5, atol=1e-4)

    # 2) group_norm_3d CPU fallback exact parity (apply_silu=False & True)
    xg = torch.randn(1, 16, 4, 4, 4, requires_grad=True)
    wg = torch.randn(16, requires_grad=True)
    bg = torch.randn(16, requires_grad=True)
    for silu in (False, True):
        y_r = F.group_norm(xg, 8, wg, bg, 1e-5)
        if silu:
            y_r = F.silu(y_r)
        y_o = group_norm_3d(xg, 8, wg, bg, 1e-5, apply_silu=silu)
        assert float((y_r - y_o).abs().max().item()) < 1e-6

    # 3) patch_fused_rms_norm preserves state_dict & exact output
    m = nn.Sequential(nn.RMSNorm(16, eps=1e-6))
    sd_before = {k: v.clone() for k, v in m.state_dict().items()}
    assert patch_fused_rms_norm(m) == 1
    assert isinstance(m[0], nn.RMSNorm)
    assert list(m.state_dict().keys()) == list(sd_before.keys())
    xr = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    yr = m(xr)
    assert yr.dtype == torch.bfloat16 and torch.isfinite(yr).all()

    # 4) Zero-sync _decomposed_vertex_loss handles empty mask & NaN invalid targets cleanly
    pred = torch.randn(2, 5, 5, 3, requires_grad=True)
    gt = pred.detach().clone()
    gt[0, 0, 0] = float("nan")
    valid = torch.zeros(2, 5, 5, dtype=torch.bool)
    gt_n = torch.zeros(2, 5, 5, 3)
    gt_n[..., 2] = 1.0
    l0, en0, e30 = _decomposed_vertex_loss(pred, gt, valid, gt_n)
    l0.backward()
    assert float(l0.item()) == 0.0 and float(en0.item()) == 0.0 and float(e30.item()) == 0.0
    assert pred.grad is not None and torch.isfinite(pred.grad).all() and float(pred.grad.abs().max().item()) == 0.0

    # Empty mask in _grid_regularization returns exact 0 with finite zero grads
    pred2 = torch.randn(2, 5, 5, 3, requires_grad=True)
    lr0 = _grid_regularization(pred2, torch.zeros(2, 5, 5, dtype=torch.bool), spacing=4.0)
    lr0.backward()
    assert float(lr0.item()) == 0.0 and float(pred2.grad.abs().max().item()) == 0.0


def test_v4_half_res_detach_local_frame_and_v3_warmstart(tmp_path):
    """Verify v4: half-res 16-ch heads, exact physical-head grad detach, local refine frame, and v3 warm-start."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
        canonical_frame_torch,
        local_grid_frame_torch,
        make_plane_grid_torch,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        _grid_regularization,
        surface_decoder_loss,
        winding_completeness_loss,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import contrastive_embedding_loss

    torch.manual_seed(0)
    # 1) local_grid_frame_torch equals anchor frame on a flat plane and stays orthonormal on a curved fold
    anc = torch.tensor([[16.0, 16.0, 16.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    plane = make_plane_grid_torch(anc, frm, grid_size=9, spacing=4.0)
    tu_l, tv_l, n_l = local_grid_frame_torch(plane, frm)
    assert float((tu_l - frm[:, 0][:, None, None, :]).abs().max().item()) < 1e-5
    assert float((tv_l - frm[:, 1][:, None, None, :]).abs().max().item()) < 1e-5
    assert float((n_l - frm[:, 2][:, None, None, :]).abs().max().item()) < 1e-5

    # Curved 120-deg cylinder: verify (tu_l, tv_l, n_l) are orthonormal & right-handed everywhere
    theta = torch.linspace(-1.0, 1.0, 9) * 1.1
    v_lin = torch.linspace(-16.0, 16.0, 9)
    tt, vv = torch.meshgrid(theta, v_lin, indexing="ij")
    cyl = torch.stack([16.0 + 12.0 * torch.sin(tt), 16.0 + vv, 16.0 + 12.0 * torch.cos(tt)], dim=-1)[None]
    tu_c, tv_c, n_c = local_grid_frame_torch(cyl, frm)
    assert float(((tu_c * tv_c).sum(-1)).abs().max().item()) < 1e-5
    assert float(((tu_c * n_c).sum(-1)).abs().max().item()) < 1e-5
    assert float((torch.cross(tu_c, tv_c, dim=-1) - n_c).abs().max().item()) < 1e-5

    # 2) v3 -> v4 warm-start skips full-res embed/phase heads cleanly while loading backbone/decoder/surface
    v3 = AtlasSurfaceModel(
        winding_ckpt=None, pretrained_atlas=False, freeze_encoder=False,
        dim=96, heads=4, num_layers=2, coarse_grid=5, fine_grid=9, spacing=4.0,
        refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(6.0,), refine_channels=16, refine_dilations=(1,),
        use_local_normal_input=True, token_refine_dilations=(1,),
    )
    v3_ckpt = tmp_path / "v3_fake.pt"
    torch.save({"model": v3.state_dict(), "step": 20000}, v3_ckpt)

    v4 = AtlasSurfaceModel(
        winding_ckpt=v3_ckpt, pretrained_atlas=False, freeze_encoder=False,
        dim=96, heads=4, num_layers=2, coarse_grid=5, fine_grid=9, spacing=4.0,
        refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(6.0,), refine_channels=16, refine_dilations=(1,),
        use_local_normal_input=True, use_local_refine_frame=True,
        detach_physical_heads_for_surface=True, use_pooled_kv_deformable=True,
        use_cross_sheet_attn=True, cross_sheet_pool_grid=3, coarse_span_scale=2.0,
        embed_dim=16, half_res_winding_heads=True,
        token_refine_dilations=(1,),
    )
    loaded_s = v4.load_surface_head_checkpoint(v3_ckpt)
    assert loaded_s > 20
    assert v4.deform_blocks is not None and v4.cross_sheet_blocks is not None

    # 3) Half-res shapes + exact physical-head detach + multi-sheet cross-sheet attn (M=3 across 1 cube)
    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    enc = v4.encode_cube(ct)
    assert enc["embedding"].shape == (1, 16, 16, 16, 16)
    assert enc["emb_64"].shape == (1, 16, 16, 16, 16)
    assert enc["phase"].shape == (1, 1, 32, 32, 32)
    assert enc["phase_64"].shape == (1, 1, 16, 16, 16)

    cidx = torch.tensor([0, 0, 0], dtype=torch.long)
    anc3 = torch.tensor([[16.0, 16.0, 10.0], [16.0, 16.0, 16.0], [16.0, 16.0, 22.0]])
    frm3 = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 3))
    pred = v4.decode_windings(enc, cidx, anc3, frm3)
    assert "pts_17_aux" in pred and len(pred["pts_17_aux"]) == 1
    assert pred["pts_17_aux"][0].shape == pred["pts_17"].shape
    gt_p3 = make_plane_grid_torch(anc3, frm3, 9, 4.0)
    gt_v3 = torch.ones((3, 9, 9), dtype=torch.bool)
    surf_only_loss, _ = surface_decoder_loss(
        pred, enc, cidx, frm3, gt_p3, gt_v3, spacing=4.0, spacing_deadzone_frac=0.15
    )
    surf_only_loss.backward()

    # Zero-init deformable & cross-sheet output projections MUST receive non-zero gradients
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.deform_blocks.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.cross_sheet_blocks.parameters())

    # Physical heads MUST receive ZERO grad from surface decoder
    for head_name, mod in (
        ("embed_head", v4.winding.embed_head),
        ("phase_head", v4.winding.phase_head),
        ("band", v4.winding.atlas.decoder.band),
        ("normal", v4.winding.atlas.decoder.normal),
    ):
        g_max = max((float(p.grad.abs().max().item()) for p in mod.parameters() if p.grad is not None), default=0.0)
        assert g_max == 0.0, f"{head_name} leaked surface grad={g_max}"
    # Shared features (tok_proj + decoder.refine) MUST still receive live gradients!
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.tok_proj.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.winding.atlas.decoder.refine.parameters())

    # Also test M=1 single-sheet cube through cross-sheet attn (uses null_kv cleanly without NaNs)
    with torch.no_grad():
        p_single = v4.decode_windings(enc, torch.tensor([0]), anc, frm)
        assert torch.isfinite(p_single["pts_33"]).all()

    # 4) Contrastive loss on half-res embedding with coord_shape=(32,32,32) + spacing deadzone + completeness mask
    v4.zero_grad(set_to_none=True)
    enc2 = v4.encode_cube(ct)
    pts_z = torch.rand(1, 16, 3) * 30.0
    sids = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
    p_val = torch.ones(1, 16, dtype=torch.bool)
    l_c, _ = contrastive_embedding_loss(enc2["embedding"], pts_z, sids, p_val, coord_shape=(32, 32, 32))
    l_c.backward()
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.winding.embed_head.parameters())

    # Spacing deadzone produces 0 spacing penalty for lengths within +-15% of nominal spacing
    stretched = make_plane_grid_torch(anc, frm, grid_size=7, spacing=4.4)  # +10% of 4.0 -> inside 15% deadzone
    assert float(_grid_regularization(stretched, torch.ones(1, 7, 7, dtype=torch.bool), spacing=4.0, spacing_deadzone_frac=0.15).item()) < 1e-6

    # Inference unprompted + evaluate_cube_extraction work cleanly with half-res 16-ch embedding
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import evaluate_cube_extraction
    v4.eval()
    inf = v4.infer_cube_all_windings(ct[0])
    assert "windings" in inf and "enc" in inf
    inf_syn = {
        "enc": {
            "band_p": torch.full((1, 1, 32, 32, 32), 0.9),
            "phase": torch.zeros((1, 1, 32, 32, 32)),
            "embedding": torch.randn((1, 16, 16, 16, 16)),  # half-res embedding
        },
        "windings": [{"is_residual": False}],
        "pred": {
            "pts_33": make_plane_grid_torch(anc, frm, grid_size=9, spacing=3.0),
            "valid_33": torch.full((1, 9, 9), 5.0),
            "phi_m": torch.zeros(1),
            "emb_m": torch.nn.functional.normalize(torch.randn(1, 16), dim=-1),
        },
    }
    ext = evaluate_cube_extraction(inf_syn, [make_plane_grid_torch(anc, frm, grid_size=9, spacing=3.0)[0]], [torch.ones(9, 9, dtype=torch.bool)])
    assert "per_winding_cov" in ext and ext["band_coverage"] >= 0.0


def test_two_view_consensus_and_pseudo_dataset(tmp_path):
    """Verify 2-view consensus rejects hallucinations/overlaps, keeps agreeing sheets, and loads in JointAtlasDataset."""
    import json
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
        JointAtlasDataset,
        _apply_3d_sym_ct_and_pts,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.generate_pseudo_sheets import (
        _invert_3d_sym_pts,
        build_two_view_consensus_sheets,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
        canonical_frame_torch,
        make_plane_grid_torch,
    )

    # 1) Exact inverse of 3D flip + axis permutation
    side = 64
    pts0 = torch.rand(1, 5, 5, 3) * (side - 2) + 1.0
    ct0 = np.zeros((side, side, side), dtype=np.uint8)
    for flips, perm in [((True, False, False), (1, 2, 0)), ((False, True, True), (2, 1, 0))]:
        _, sh = _apply_3d_sym_ct_and_pts(ct0, [(pts0[0].numpy(), np.ones((5, 5), dtype=bool))], flips, perm)
        p_inv = _invert_3d_sym_pts(torch.from_numpy(sh[0][0])[None], side, flips, perm)
        assert float((p_inv - pts0).abs().max().item()) < 1e-5

    # 2) Consensus keeps 2 real agreeing sheets, rejects 1 hallucination and 1 overlapping duplicate
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 4))
    anc1 = torch.tensor([[48.0, 48.0, 24.0], [48.0, 48.0, 40.0], [48.0, 48.0, 24.4], [48.0, 48.0, 56.0]])
    p1 = make_plane_grid_torch(anc1, frm, 17, 4.0)  # 4 sheets: 0 & 1 real, 2 dup of 0, 3 hallucination
    v1 = torch.ones((4, 17, 17), dtype=torch.bool)
    n1 = frm[:, 2, :][:, None, None, :].expand_as(p1).clone()

    # View 2 only has sheets 0 and 1 (shifted by +0.4 vx along X)
    p2 = p1[:2].clone()
    p2[..., 2] += 0.4
    v2 = torch.ones((2, 17, 17), dtype=torch.bool)
    n2 = n1[:2].clone()
    band1 = torch.full((64, 64, 64), 0.85)

    pts_out, val_out, stats = build_two_view_consensus_sheets(
        p1, v1, n1, band1, (16, 16, 16), p2, v2, n2,
        max_view_dist=1.25, min_normal_cos=0.90, min_band_p=0.50, min_verts=50,
    )
    assert pts_out.shape[0] == 2, f"Expected exactly 2 consensus sheets, got {pts_out.shape[0]} ({stats})"
    # Averaged X coordinates should sit near 24.2 and 40.2
    xs = sorted(float(pts_out[k, val_out[k], 2].mean()) for k in range(2))
    assert abs(xs[0] - 24.2) < 0.15 and abs(xs[1] - 40.2) < 0.15

    # 3) JointAtlasDataset._sample_pseudo loads the .npz cleanly with code==0 & dense sheets
    blk_path = tmp_path / "blk.npy"
    npz_path = tmp_path / "pseudo_0.npz"
    man_path = tmp_path / "pseudo_manifest.json"
    np.save(blk_path, np.full((80, 80, 80), 128, dtype=np.uint8))
    np.savez_compressed(npz_path, pts_zyx=pts_out.astype(np.float16), valid=val_out)
    man_path.write_text(json.dumps({
        "block_size": 80, "side": 64,
        "items": [{"scroll": "S1", "ct_path": str(blk_path), "sheets_path": str(npz_path)}],
    }))
    ds = JointAtlasDataset(
        {"scrolls": [{"patches": []}], "train_windows": [], "val_windows": []},
        "train",
        side=64, grid_size=17, spacing=4.0, max_surface_sheets=4, min_valid_verts=20,
        unlabeled_fraction=0.0, pseudo_manifest=man_path, pseudo_fraction=1.0,
    )
    sample = ds[0]
    assert sample["ct"].shape == (64, 64, 64)
    assert int(sample["code"].sum().item()) == 0
    assert int(sample["pts_valid"].sum().item()) >= 32
    assert sample["gt_pts_33"].shape[0] >= 1 and sample["gt_pts_33"].shape[1:] == (17, 17, 3)

    # 4) All healthy interior gt_valid=False vertices are treated as unlabeled (0 BCE loss),
    #    while labeled positives (gt_valid=True) and out-of-cube overhang are supervised.
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _partial_gt_valid_sup_mask

    anc_m = torch.tensor([[32.0, 32.0, 32.0]])
    frm_m = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    pts_g = make_plane_grid_torch(anc_m, frm_m, grid_size=5, spacing=4.0)
    pts_g[0, 0, 0, 0] = -2.0  # out-of-cube corner
    gt_v = torch.zeros((1, 5, 5), dtype=torch.bool)
    gt_v[0, 2, 2] = True
    enc_dummy = {"band_p": torch.zeros((1, 1, 64, 64, 64))}
    cidx = torch.zeros(1, dtype=torch.long)
    phi_m = torch.zeros(1)
    emb_m = torch.zeros((1, 16))
    sup = _partial_gt_valid_sup_mask(pts_g, gt_v, enc_dummy, cidx, phi_m, emb_m, spacing=4.0)
    assert bool(sup[0, 2, 2]) is True, "Labeled positive must be supervised"
    assert bool(sup[0, 2, 3]) is False, "Unlabeled interior vertex must NOT be penalized as valid=0"
    assert bool(sup[0, 0, 0]) is True, "Out-of-cube vertex must be supervised as valid=0"

    # 5) 3x3 neighborhood median Jacobian ignores a single pinched quad at (r0, c0)
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import resample_tifxyz_to_canonical_grid

    r_n, c_n = 21, 21
    rr, cc = np.meshgrid(np.arange(r_n, dtype=np.float32) * 4.0 + 16.0, np.arange(c_n, dtype=np.float32) * 4.0 + 16.0, indexing="ij")
    sheet_zyx = np.stack([rr, cc, np.full_like(rr, 48.0)], axis=-1)
    # Pinch only the single anchor vertex (10, 10) along Z so local 1-vertex dr is distorted, while 3x3 neighborhood is 4.0 vx
    sheet_zyx[10, 10, 0] += 1.8
    sheet_val = np.ones((r_n, c_n), dtype=bool)
    res_g = resample_tifxyz_to_canonical_grid(sheet_zyx, sheet_val, (10, 10), grid_size=9, spacing=4.0, side=128)
    assert res_g is not None
    pts_res, val_res, _, _ = res_g
    # Check away from the pinched center vertex (4,4) to verify global grid spacing stayed exact 4.0 vx
    du_len = float(np.linalg.norm(pts_res[7, 6] - pts_res[6, 6]))
    dv_len = float(np.linalg.norm(pts_res[6, 7] - pts_res[6, 6]))
    assert abs(du_len - 4.0) < 0.15 and abs(dv_len - 4.0) < 0.15, f"Pinched quad distorted spacing: du={du_len}, dv={dv_len}"

    # 6) Local closest-point surface loss gives ~0 normal error under pure tangential slide along a curved cylinder,
    #    while accurately measuring true 2.0-vx radial off-surface error
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _local_closest_surface_loss

    g_cyl = 17
    rad = 60.0
    ang = torch.linspace(-0.4, 0.4, g_cyl)  # arc spacing ~3.0 vx
    zv = torch.linspace(20.0, 68.0, g_cyl)
    aa, zz = torch.meshgrid(ang, zv, indexing="ij")
    gt_cyl = torch.stack([zz, rad * aa.sin() + 64.0, rad * aa.cos() + 20.0], dim=-1)[None]
    gn_cyl = torch.stack([torch.zeros_like(aa), aa.sin(), aa.cos()], dim=-1)[None]
    val_cyl = torch.ones((1, g_cyl, g_cyl), dtype=torch.bool)

    # Pure tangential slide (+4.0 vx along cylinder arc) -> on-surface, err_n must be < 0.05 vx!
    aa_slide = aa + (4.0 / rad)
    pred_slide = torch.stack([zz, rad * aa_slide.sin() + 64.0, rad * aa_slide.cos() + 20.0], dim=-1)[None]
    _, en_slide, _, _ = _local_closest_surface_loss(pred_slide, gt_cyl, val_cyl, gn_cyl, tangent_weight=0.05)
    assert float(en_slide.item()) < 0.05, f"Tangential slide gave false normal err={en_slide.item()}"

    # Radial 2.0-vx off-surface shift -> must measure ~2.0 vx!
    pred_off = gt_cyl + 2.0 * gn_cyl
    _, en_off, _, _ = _local_closest_surface_loss(pred_off, gt_cyl, val_cyl, gn_cyl, tangent_weight=0.05)
    assert abs(float(en_off.item()) - 2.0) < 0.05, f"Expected 2.0 vx off-surface err, got {en_off.item()}"

    # 7) Anti-shear quad orthogonality in _grid_regularization: 0 on orthogonal plane, >0 on sheared diamond with exact spacing
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _grid_regularization

    u_idx = torch.arange(5, dtype=torch.float32)
    uu, vv = torch.meshgrid(u_idx, u_idx, indexing="ij")
    ortho = torch.stack([uu * 5.0, vv * 5.0, torch.zeros_like(uu)], dim=-1)[None]
    # 60-deg sheared diamond with exact edge lengths = 5.0 along both u and v!
    sheared = torch.stack([uu * 5.0 + vv * 2.5, vv * (5.0 * (3.0 ** 0.5) / 2.0), torch.zeros_like(uu)], dim=-1)[None]
    v_all = torch.ones((1, 5, 5), dtype=torch.bool)
    assert float(_grid_regularization(ortho, v_all, spacing=5.0).item()) < 1e-6
    assert float(_grid_regularization(sheared, v_all, spacing=5.0).item()) > 0.05

    # 8) Normal-projected winding consistency gradient: even on a steep in-plane band cliff (along Z/Y),
    #    l_wind must have ZERO tangential gradient on pts_final while preserving full normal gradient (along X).
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import surface_decoder_loss

    side_w = 48
    enc_w = {
        "band_p": torch.zeros((1, 1, side_w, side_w, side_w), dtype=torch.float32),
        "phase": torch.full((1, 1, side_w, side_w, side_w), 1.0, dtype=torch.float32),
        "embedding": torch.zeros((1, 8, side_w, side_w, side_w), dtype=torch.float32),
    }
    # Steep in-plane ramp along Z (axis 0) + normal ramp along X (axis 2) around sheet at X=24
    z_ramp = torch.linspace(0.1, 0.9, side_w)[:, None, None]
    x_ramp = torch.linspace(0.1, 0.9, side_w)[None, None, :]
    enc_w["band_p"][0, 0] = 0.5 * z_ramp + 0.5 * x_ramp
    enc_w["embedding"][:, 0] = 1.0

    frm_w = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))  # normal = +X (axis 2), tangent = Z, Y
    gt_w = make_plane_grid_torch(torch.tensor([[24.0, 24.0, 24.0]]), frm_w, 5, 4.0)
    val_w = torch.ones((1, 5, 5), dtype=torch.bool)
    pts_w = gt_w.clone().requires_grad_(True)
    pts_wc = pts_w[:, ::2, ::2].detach()
    val_wl = torch.full((1, 5, 5), 4.0)
    pred_w = {
        "pts_17": pts_wc, "valid_17": val_wl[:, ::2, ::2],
        "pts_33_mid": pts_w, "valid_33_mid": val_wl,
        "pts_33": pts_w, "valid_33": val_wl,
        "pts_refine_steps": [pts_w], "valid_refine_steps": [val_wl],
        "phi_m": torch.tensor([1.0]), "emb_m": enc_w["embedding"][0, :, 0, 0, 0][None],
    }
    # Zero out gt/reg losses by exact GT match + reg_weight=0 so ONLY l_wind contributes gradient!
    l_w_only, _ = surface_decoder_loss(
        pred_w, enc_w, torch.tensor([0]), frm_w, gt_w, val_w,
        spacing=4.0, reg_weight=0.0, overhang_weight=0.0, winding_weight=1.0,
        use_closest_point_fine=True, tangent_weight=0.0,
    )
    l_w_only.backward()
    assert pts_w.grad is not None and torch.isfinite(pts_w.grad).all()
    # Tangential Z, Y gradients must be strictly 0; normal X gradient must be non-zero!
    assert float(pts_w.grad[..., :2].abs().max().item()) < 1e-6, f"Tangential leak: {pts_w.grad[..., :2].abs().max().item()}"
    assert float(pts_w.grad[..., 2].abs().mean().item()) > 1e-4, "Normal gradient disappeared!"


def test_v5_training_improvements():
    """Verify v5 band_pos_weight, isophase tail_weight, scroll sqrt-balancing, border valid calibration, and refine dphi attenuation."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import JointAtlasDataset
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _auto_in_cube_wrap_valid_mask
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
        band_normal_loss,
        isophase_and_stability_loss,
    )

    # 1) band_pos_weight > 1 increases loss on positive voxels while leaving pure-negative loss identical
    b_log = torch.zeros((1, 1, 8, 8, 8))
    p_nrm = torch.zeros((1, 3, 8, 8, 8))
    p_nrm[:, 2] = 1.0
    t_nrm = torch.zeros((1, 3, 8, 8, 8), dtype=torch.int8)
    code = torch.ones((1, 8, 8, 8), dtype=torch.uint8)
    t_pos = torch.full((1, 8, 8, 8), 255, dtype=torch.uint8)
    t_neg = torch.zeros((1, 8, 8, 8), dtype=torch.uint8)
    l_p1, _ = band_normal_loss(b_log, p_nrm, t_pos, code, t_nrm, band_pos_weight=1.0)
    l_p2, _ = band_normal_loss(b_log, p_nrm, t_pos, code, t_nrm, band_pos_weight=2.0)
    l_n1, _ = band_normal_loss(b_log, p_nrm, t_neg, code, t_nrm, band_pos_weight=1.0)
    l_n2, _ = band_normal_loss(b_log, p_nrm, t_neg, code, t_nrm, band_pos_weight=2.0)
    assert abs(float(l_p2.item()) - 2.0 * float(l_p1.item())) < 1e-4
    assert abs(float(l_n2.item()) - float(l_n1.item())) < 1e-5

    # 2) isophase tail_weight penalizes localized mid-sheet phase jumps strongly
    ph = torch.zeros((1, 1, 16, 16, 16))
    ph[:, :, :, :, 12:] = 1.0  # localized +1 wrap jump on 25% of cube
    pts = torch.zeros((1, 20, 3))
    pts[0, :18, 2] = 4.0  # 18 points at phi=0
    pts[0, 18:, 2] = 14.0  # 2 outlier points (10%) jumped to phi=1
    sid = torch.zeros((1, 20), dtype=torch.long)
    val = torch.ones((1, 20), dtype=torch.bool)
    l_iso0, _ = isophase_and_stability_loss(ph, pts, sid, val, torch.zeros((1, 3, 16, 16, 16), dtype=torch.int8), cross_crop_weight=0.0, tangent_weight=0.0, tail_weight=0.0)
    l_iso1, _ = isophase_and_stability_loss(ph, pts, sid, val, torch.zeros((1, 3, 16, 16, 16), dtype=torch.int8), cross_crop_weight=0.0, tangent_weight=0.0, tail_weight=1.0, tail_frac=0.15)
    assert float(l_iso1.item()) > float(l_iso0.item()) * 4.0

    # 3) scroll_balance_alpha=0.5 yields sqrt-tempered probabilities (100 vs 4 -> 5:1 ratio instead of 25:1)
    items = [{"s": 0}] * 100 + [{"s": 1}] * 4
    groups, probs = JointAtlasDataset._build_scroll_groups(items, key_fn=lambda x: x["s"], alpha=0.5)
    assert len(groups) == 2 and probs is not None
    assert abs(float(probs[0] / probs[1]) - 5.0) < 1e-5

    # 4) _auto_in_cube_wrap_valid_mask marks healthy in-cube on-wrap vertices True, out-of-cube & void False
    side = 48
    enc_v = {
        "band_p": torch.zeros((1, 1, side, side, side)),
        "phase": torch.full((1, 1, side, side, side), 2.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
    }
    enc_v["band_p"][:, :, :32, :, :] = 0.85  # bright papyrus for z < 32, dark void for z >= 32
    enc_v["embedding"][:, 0] = 1.0
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    pts_g = make_plane_grid_torch(torch.tensor([[24.0, 24.0, 24.0]]), frm, 9, 5.0)
    # Shift one row outside cube (z=-2) while keeping spacing clean
    pts_g[0, 0, :, 0] = -2.0
    auto_ok = _auto_in_cube_wrap_valid_mask(
        pts_g, enc_v, torch.tensor([0]), torch.tensor([2.0]), enc_v["embedding"][0, :, 0, 0, 0][None], spacing=5.0
    )
    assert not bool(auto_ok[0, 0].any()), "Out-of-cube row must stay False"
    assert bool(auto_ok[0, 4, 4]), "Healthy in-cube on-wrap center must be True"
    void_mask = pts_g[0, :, :, 0] >= 33.0
    assert bool(void_mask.any()) and not bool(auto_ok[0][void_mask].any()), "Dark void vertices (z >= 33) must stay False"

    # 5) _sample_normal_profile dphi_scale & dphi_dropout attenuate/zero ONLY the dphi channel
    mdl = AtlasSurfaceModel(
        winding_ckpt=None, dim=64, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True,
        refine_final_dphi_scale=0.25, refine_final_dphi_dropout=1.0,
    )
    enc_p = {
        "band_p": torch.full((1, 1, 32, 32, 32), 0.9),
        "phase": torch.full((1, 1, 32, 32, 32), 3.2),
        "embedding": torch.zeros((1, 8, 32, 32, 32)),
        "normal_zyx": torch.zeros((1, 3, 32, 32, 32)),
        "feat": torch.ones((1, 32, 32, 32, 32)),
    }
    enc_p["embedding"][:, 0] = 1.0
    enc_p["normal_zyx"][:, 2] = 1.0
    p_in = torch.full((1, 3, 3, 3), 16.0)
    n_in = torch.zeros((1, 3, 3, 3))
    n_in[..., 2] = 1.0
    mdl.eval()
    prof_full = mdl._sample_normal_profile(enc_p, torch.tensor([0]), p_in, n_in, torch.tensor([2.0]), enc_p["embedding"][0, :, 0, 0, 0][None], (0.0,), dphi_scale=1.0)
    prof_att = mdl._sample_normal_profile(enc_p, torch.tensor([0]), p_in, n_in, torch.tensor([2.0]), enc_p["embedding"][0, :, 0, 0, 0][None], (0.0,), dphi_scale=0.25)
    # Channel 2 is dphi_s; channels 0,1,3 are band, cos, ncos (must be identical!)
    assert abs(float(prof_att[0, 2, 1, 1].item()) - 0.25 * float(prof_full[0, 2, 1, 1].item())) < 1e-5
    assert float((prof_att[:, [0, 1, 3]] - prof_full[:, [0, 1, 3]]).abs().max().item()) < 1e-6
    mdl.train()
    prof_drop = mdl._sample_normal_profile(enc_p, torch.tensor([0]), p_in, n_in, torch.tensor([2.0]), enc_p["embedding"][0, :, 0, 0, 0][None], (0.0,), dphi_scale=0.25, dphi_dropout=1.0)
    assert float(prof_drop[0, 2].abs().max().item()) == 0.0

    # 6) Symmetric Dirichlet + bending regularization: 0 on isometric plane, 0 inside 5% deadzone,
    #    strong penalty on 180-deg foldover & finite gradients on completely collapsed zero-area quad
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _grid_regularization

    u5 = torch.arange(5, dtype=torch.float32)
    uu5, vv5 = torch.meshgrid(u5, u5, indexing="ij")
    v5_all = torch.ones((1, 5, 5), dtype=torch.bool)
    plane_iso = torch.stack([uu5 * 5.0, vv5 * 5.0, torch.zeros_like(uu5)], dim=-1)[None]
    plane_4pct = torch.stack([uu5 * 5.2, vv5 * 5.2, torch.zeros_like(uu5)], dim=-1)[None]  # +4% stretch < 5% dz
    assert float(_grid_regularization(plane_iso, v5_all, spacing=5.0).item()) < 1e-6
    assert float(_grid_regularization(plane_4pct, v5_all, spacing=5.0, spacing_deadzone_frac=0.05).item()) < 1e-6

    # 180-deg accordion foldover along u=2 (rows 3,4 fold back onto rows 1,0): metric is isometric yet bending catches it!
    u_fold = torch.tensor([0.0, 5.0, 10.0, 5.0, 0.0])[:, None].expand(5, 5)
    folded = torch.stack([u_fold, vv5 * 5.0, torch.zeros_like(vv5)], dim=-1)[None]
    assert float(_grid_regularization(folded, v5_all, spacing=5.0).item()) > 0.25

    # Completely collapsed zero-area grid must produce finite gradients (no NaN from 1/det)
    collapsed = torch.zeros((1, 5, 5, 3), dtype=torch.float32, requires_grad=True)
    l_col = _grid_regularization(collapsed, v5_all, spacing=5.0)
    l_col.backward()
    assert torch.isfinite(l_col) and collapsed.grad is not None and torch.isfinite(collapsed.grad).all()

    # 7) coarse_pos_weight override scales coarse loss contribution cleanly, and coarse_phi_jitter_std is train-only
    mdl_jit = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True, coarse_phi_jitter_std=0.20,
    ).eval()
    ct_j = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        enc_j = mdl_jit.encode_cube(ct_j)
        cidx_j = torch.tensor([0], dtype=torch.long)
        anc_j = torch.tensor([[16.0, 16.0, 16.0]])
        frm_j = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
        p_ev1 = mdl_jit.decode_windings(enc_j, cidx_j, anc_j, frm_j)["pts_17"]
        p_ev2 = mdl_jit.decode_windings(enc_j, cidx_j, anc_j, frm_j)["pts_17"]
    # Eval mode must be strictly deterministic (zero jitter)
    assert float((p_ev1 - p_ev2).abs().max().item()) == 0.0
