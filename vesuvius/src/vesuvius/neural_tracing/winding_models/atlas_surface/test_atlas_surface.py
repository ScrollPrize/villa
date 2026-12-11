"""Unit tests for AtlasSurfaceModel geometry, discovery, simplified v6 losses, and end-to-end forward/backward."""
from __future__ import annotations

import json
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
    grid_normals_torch,
    local_grid_frame_torch,
    make_plane_grid_torch,
    rasterize_surfaces_occupancy,
    resample_tifxyz_to_canonical_grid,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    _decomposed_vertex_loss,
    _grid_regularization,
    _local_closest_surface_loss,
    _uncollapsed_grid_mask,
    compute_surface_valid_mask,
    evaluate_cube_extraction,
    surface_decoder_loss,
)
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
    assert not hasattr(model, "coarse_valid")
    assert not hasattr(model, "refine_valid")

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
    assert "valid_33" not in pred and "valid_17" not in pred

    loss, m = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid, spacing=4.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert "reg_loss" in m and "err_n" in m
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


def test_192_49x49_joint_forward_backward_and_uv_resize(tmp_path: Path):
    """Verify 192^3 (24^3 tokens, 25->49 grid), uv_query 17x17->25x25 warm-start, and joint backward."""
    m128 = AtlasSurfaceModel(winding_ckpt=None, coarse_grid=17, fine_grid=33, pretrained_atlas=False, freeze_encoder=True)
    ckpt_p = tmp_path / "surf_128.pt"
    # Include legacy coarse_valid/refine_valid keys to prove v5 -> v6 warm-start ignores them cleanly
    sd_legacy = dict(m128.state_dict())
    sd_legacy["coarse_valid.weight"] = torch.randn(1, 256)
    sd_legacy["coarse_valid.bias"] = torch.randn(1)
    sd_legacy["refine_valid.0.weight"] = torch.randn(1, 128, 1, 1)
    sd_legacy["refine_valid.0.bias"] = torch.randn(1)
    torch.save({"model": sd_legacy}, ckpt_p)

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

    # Also verify load_joint_resume_state_dict ignores legacy valid head keys without error
    m128_v6 = AtlasSurfaceModel(winding_ckpt=None, coarse_grid=17, fine_grid=33, pretrained_atlas=False, freeze_encoder=True)
    missing = m128_v6.load_joint_resume_state_dict(sd_legacy)
    assert missing == []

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

    loss, _ = surface_decoder_loss(pred, enc, cube_idx, frame_zyx, gt_pts, gt_valid, spacing=4.0)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in m192.surface_head_parameters() if p.grad is not None]
    assert len(grads) > 10 and all(torch.isfinite(g).all() for g in grads)


def test_joint_config_and_dataset_smoke():
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import JointAtlasDataset

    cfg_p = Path("/scratch/sean/winding_atlas/runs/atlas_joint_192/config.json")
    cfg = json.loads(cfg_p.read_text())
    assert cfg["side"] == 192 and cfg["coarse_grid"] == 25 and cfg["fine_grid"] == 49
    for key in ("sheets_config", "index_path"):
        assert Path(cfg[key]).is_file(), f"Missing {key}: {cfg[key]}"
    idx = json.loads(Path(cfg["index_path"]).read_text())
    ds = JointAtlasDataset(
        idx, "val", cache_dir=cfg["cache_dir"], side=192, grid_size=49, spacing=4.0, max_surface_sheets=4
    )
    sample = ds[0]
    assert sample["ct"].shape == (192, 192, 192)
    assert sample["gt_pts_33"].shape[1:] == (49, 49, 3)
    assert sample["gt_pts_33"].shape[0] >= 1


def test_compute_surface_valid_mask_cc_void_and_overhang():
    """Geometric+band validity mask drops void and detached specks while keeping 1-ring boundary quads intact."""
    side = 48
    enc = {"band_p": torch.zeros((1, 1, side, side, side), dtype=torch.float32)}
    # Papyrus spans z in [0, 26], y in [0, 48], x=24; z in [31, 39] is empty air; isolated speck at z=45, y=45
    enc["band_p"][:, :, :27, :, 23:26] = 0.85
    enc["band_p"][:, :, 45:47, 45:47, 23:26] = 0.85

    # 11x11 @ 5vx grid spanning z in [-2, 48], y in [-2, 48], x = 24 (row 0 at z=-2 is 1-ring overhang!)
    u = torch.arange(11, dtype=torch.float32) * 5.0 - 2.0
    v = torch.arange(11, dtype=torch.float32) * 5.0 - 2.0
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    pts = torch.stack([uu, vv, torch.full_like(uu, 24.0)], dim=-1)[None]

    mask_nodil = compute_surface_valid_mask(pts, enc, spacing=5.0, dilate_overhang=False)
    mask_dil = compute_surface_valid_mask(pts, enc, spacing=5.0, dilate_overhang=True)

    # Center on papyrus (z=23, row 5, col 5) -> True
    assert bool(mask_dil[0, 5, 5]) is True
    # Empty air inside cube (z=38, row 8, col 5) -> False in both (dilation never expands into in-cube air!)
    assert bool(mask_nodil[0, 8, 5]) is False
    assert bool(mask_dil[0, 8, 5]) is False
    # Detached corner speck at (z=43, y=43 -> row 9, col 9) -> dropped by anchor 4-CC!
    assert bool(mask_dil[0, 9, 9]) is False
    # Out-of-cube 1-ring overhang at z=-2 (row 0, col 5): False without dilation, True with 1-ring dilation!
    assert bool(mask_nodil[0, 0, 5]) is False
    assert bool(mask_dil[0, 0, 5]) is True

    # Far runaway overhang (z=-25, beyond 2*spacing=10) must stay False even when adjacent to core
    pts_far = pts.clone()
    pts_far[0, 0, 5, 0] = -25.0
    mask_far = compute_surface_valid_mask(pts_far, enc, spacing=5.0, dilate_overhang=True)
    assert bool(mask_far[0, 0, 5]) is False


def test_evaluate_cube_extraction_audit():
    side = 64
    band_p = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    xs = [18.0, 32.0, 46.0]
    for cx in xs:
        band_p[:, :, 12:52, 12:52, int(cx)] = 0.9

    frames = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 3))
    ancs = torch.tensor([[32.0, 32.0, cx] for cx in xs])
    pts_g = make_plane_grid_torch(ancs, frames, 13, 4.0)
    val_mask = torch.ones((3, 13, 13), dtype=torch.bool)
    emb_m = torch.eye(3, 8)
    phi_m = torch.tensor([1.0, 2.0, 3.0])

    inf = {
        "enc": {"band_p": band_p},
        "windings": [{"phi_m": phi_m[i]} for i in range(3)],
        "pred": {"pts_33": pts_g, "valid_mask": val_mask, "phi_m": phi_m, "emb_m": emb_m},
    }
    gt_p = [pts_g[0], pts_g[1]]
    gt_v = [torch.ones((13, 13), dtype=torch.bool)] * 2
    res = evaluate_cube_extraction(inf, gt_p, gt_v)
    assert res["cube_windings"] == 3.0
    assert abs(res["phase_gap_med"] - 1.0) < 1e-4
    assert res["band_coverage"] > 0.99
    assert res["gt_recall"] > 0.99
    assert res["cube_overlap"] == 0.0

    # Same-wrap duplicate detection + empty prediction gt_recall == 0.0
    emb_full = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    emb_full[:, 0] = 1.0
    phase_full = torch.full((1, 1, side, side, side), 2.0, dtype=torch.float32)
    band_one = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    band_one[:, :, 10:54, 10:54, 32] = 0.92
    anc2 = torch.tensor([[20.0, 32.0, 32.0], [44.0, 32.0, 32.0]])
    frm2 = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 2))
    pts2 = make_plane_grid_torch(anc2, frm2, 5, 5.0)
    inf_dup = {
        "enc": {"band_p": band_one, "embedding": emb_full, "phase": phase_full},
        "windings": [{"phi_m": torch.tensor(2.0)}, {"phi_m": torch.tensor(2.0)}],
        "pred": {
            "pts_33": pts2, "valid_mask": torch.ones((2, 5, 5), dtype=torch.bool),
            "phi_m": torch.tensor([2.0, 2.0]),
            "emb_m": emb_full[0, :, 32, 32, 32][None].repeat(2, 1),
        },
    }
    audit = evaluate_cube_extraction(inf_dup, [], [])
    assert audit["same_wrap_dups"] == 1.0
    assert audit["per_winding_cov"] < 0.65

    inf_empty = {"enc": {"band_p": band_one}, "windings": [], "pred": None}
    assert evaluate_cube_extraction(inf_empty, [pts_g[0]], [torch.ones((13, 13), dtype=torch.bool)])["gt_recall"] == 0.0


def test_3pass_local_normal_warmstart_from_2pass_ckpt(tmp_path: Path):
    """3-pass + local-normal model warm-starts cleanly from 2-pass joint ckpt with zero step-0 shift."""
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
    assert torch.allclose(p2["pts_33"], p3["pts_33"], atol=1e-4)
    assert len(p3["pts_refine_steps"]) == 3

    m3.train()
    enc3_t = dict(enc2)
    enc3_t["tok_proj"] = m3.tok_proj(tok)
    pred = m3.decode_windings(enc3_t, cidx, anc, frm)
    gt_pts = make_plane_grid_torch(anc, frm, 17, 4.0).clamp(2.0, side - 3.0).clone()
    gt_pts[:, 8, 8, 2] += 3.0
    gt_val = torch.ones((2, 17, 17), dtype=torch.bool)
    l_s, m_s = surface_decoder_loss(
        pred, enc3_t, cidx, frm, gt_pts, gt_val, spacing=4.0, curvature_weight_alpha=1.5
    )
    l_s.backward()
    assert torch.isfinite(l_s)
    assert "err_n_p90" in m_s and "err_n_p95" in m_s
    assert m3.refine_delta[2].weight.grad is not None and torch.isfinite(m3.refine_delta[2].weight.grad).all()


def test_residual_discovery_and_tiled_inference():
    """Residual pass catches uncovered wraps with zero overlap, and tiled inference merges global coords."""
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
        return {
            "pts_17": pts[:, ::2, ::2],
            "pts_33_mid": pts,
            "pts_33": pts,
            "pts_refine_steps": [pts, pts],
            "phi_m": phi_m, "emb_m": emb_m,
        }

    model.decode_windings = _mock_decode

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
        inf_no_res["pred"]["pts_33"], inf_no_res["pred"]["valid_mask"], (side, side, side), dilate_radius=1.5
    )
    occ = rasterize_surfaces_occupancy(
        inf["pred"]["pts_33"], inf["pred"]["valid_mask"], (side, side, side), dilate_radius=1.5
    )
    cov0 = float(occ0[band_p[0, 0] > 0.5].float().mean().item())
    cov1 = float(occ[band_p[0, 0] > 0.5].float().mean().item())
    assert cov1 > cov0 + 0.40
    audit = evaluate_cube_extraction(inf, [], [])
    assert audit["cube_overlap"] == 0.0

    tiled = model.infer_volume_tiled(
        torch.zeros((96, 64, 64), dtype=torch.uint8),
        tile_side=64, stride=32, cube_border_vx=4.0,
        border=4, min_vox=50, max_windings=3, residual_pass=False,
    )
    assert tiled["n_tiles"] == 2
    assert len(tiled["patches"]) == 6
    max_z = max(float(p["pts_zyx"][p["valid"], 0].max().item()) for p in tiled["patches"])
    assert max_z > 64.0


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
    assert abs(float(out[0, 0, 0, 0].item()) - 0.95) < 1e-4
    assert abs(float(out[0, 1, 0, 0].item()) - 1.0) < 1e-4
    assert abs(float(out[0, 2, 0, 0].item()) - 0.0) < 1e-4
    assert abs(float(out[0, 4, 0, 0].item()) - 1.5) < 1e-4
    assert float(out[0, 0, 0, 1].item()) == 0.0
    assert float(out[0, 1, 0, 1].item()) == 0.0
    assert float(out[0, 2, 0, 1].item()) == 1.0
    assert float(out[0, 3, 0, 1].item()) == 0.0
    assert float(out[0, 4:, 0, 1].abs().max().item()) == 0.0


def test_grid_normals_masked_and_curved_fold():
    """Masked grid normals ignore (0,0,0) invalid borders and stay smooth across >130-deg folds."""
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    anc = torch.tensor([[50.0, 50.0, 50.0]])
    pts = make_plane_grid_torch(anc, frm, 9, 5.0)
    valid = torch.zeros((1, 9, 9), dtype=torch.bool)
    valid[:, 2:7, 2:7] = True
    pts_zeroed = torch.where(valid[..., None], pts, torch.zeros_like(pts))

    n_unmasked = grid_normals_torch(pts_zeroed, frm[:, 2, :])
    n_masked = grid_normals_torch(pts_zeroed, frm[:, 2, :], valid=valid)
    assert float((n_unmasked[valid][:, 2]).abs().min().item()) < 0.7
    assert float((n_masked[valid][:, 2]).abs().min().item()) > 0.999

    g = 15
    u = torch.linspace(0.0, 28.0, g)
    theta = torch.linspace(0.0, math.radians(140.0), g)
    r = 12.0
    uu, tt = torch.meshgrid(u, theta, indexing="ij")
    pts_cyl = torch.stack([uu + 16.0, 32.0 + r * torch.sin(tt), 32.0 + r * torch.cos(tt)], dim=-1)[None]
    fb = torch.tensor([[0.0, 0.0, 1.0]])
    for mask in (None, torch.ones((1, g, g), dtype=torch.bool)):
        n = grid_normals_torch(pts_cyl, fb, valid=mask)[0]
        adj_dot = (n[:, :-1] * n[:, 1:]).sum(dim=-1)
        assert float(adj_dot.min().item()) > 0.90


def test_sheet_wide_winding_identity_immune_to_jittered_anchor():
    """Sheet-wide GT (phi_m, emb_m) must match the true sheet even when anchor_zyx is jittered onto an adjacent wrap."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.joint_train import _sample_sheet_winding_identity

    side = 48
    enc = {
        "phase": torch.full((1, 1, side, side, side), 5.0),
        "embedding": torch.zeros((1, 8, side, side, side)),
    }
    enc["phase"][:, :, :, :, 18:22] = 2.0
    enc["embedding"][:, 0, :, :, 18:22] = 1.0
    enc["phase"][:, :, :, :, 22:] = 3.0
    enc["embedding"][:, 1, :, :, 22:] = 1.0

    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    gt_anc = torch.tensor([[24.0, 24.0, 20.0]])
    gt_pts = make_plane_grid_torch(gt_anc, frm, 9, 4.0)
    gt_val = torch.ones((1, 9, 9), dtype=torch.bool)
    bad_anc = torch.tensor([[24.0, 24.0, 23.0]])
    phi_m, emb_m = _sample_sheet_winding_identity(enc, torch.tensor([0]), gt_pts, gt_val, bad_anc, stride=2)
    assert abs(float(phi_m[0].item()) - 2.0) < 1e-4
    assert float(emb_m[0, 0].item()) > 0.99 and float(emb_m[0, 1].item()) < 0.01


def test_half_cell_shifted_coincident_sheets_overlap():
    """Half-cell shifted coincident 5-vx sheets must flag high 4x-upsampled voxel overlap."""
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    p0 = make_plane_grid_torch(torch.tensor([[32.0, 32.0, 32.0]]), frm, 7, 5.0)[0]
    p1 = make_plane_grid_torch(torch.tensor([[34.5, 34.5, 32.5]]), frm, 7, 5.0)[0]
    pts = torch.stack([p0, p1], dim=0)
    val = torch.ones((2, 7, 7), dtype=torch.bool)
    phi_m = torch.tensor([1.0, 2.0])
    emb_m = torch.zeros((2, 8))
    emb_m[0, 0] = 1.0
    emb_m[1, 1] = 1.0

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
        "pred": {"pts_33": pts, "valid_mask": val, "phi_m": phi_m, "emb_m": emb_m},
    }
    audit = evaluate_cube_extraction(inf, [], [])
    assert audit["cube_overlap"] > 0.70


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
    assert float(tok[0, 0].mean().item()) > float(tok[1, 0].mean().item()) + 0.02

    bad_sd = {
        "uv_query": torch.randn(1, 25, 128),
        "refiners.0.net.0.weight": torch.randn(16, 10, 3, 3),
    }
    ckpt_file = tmp_path / "bad_surface.pt"
    torch.save({"model": bad_sd}, ckpt_file)
    assert model.load_surface_head_checkpoint(ckpt_file) == 0


def test_discover_windings_preserves_adjacent_wraps_with_similar_embedding():
    side = 48
    band_p = torch.zeros((side, side, side), dtype=torch.float32)
    phase = torch.zeros((side, side, side), dtype=torch.float32)
    normal = torch.zeros((3, side, side, side), dtype=torch.float32)
    normal[2] = 1.0
    emb = torch.zeros((8, side, side, side), dtype=torch.float32)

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


def test_developable_grid_regularization():
    """Symmetric Dirichlet + hinged anti-foldback: 0 on isometric plane & smooth bend, strong on shear/fold/skirt."""
    u5 = torch.arange(5, dtype=torch.float32)
    uu5, vv5 = torch.meshgrid(u5, u5, indexing="ij")
    v5_all = torch.ones((1, 5, 5), dtype=torch.bool)

    # 1. Isometric plane & +4% inside 5% deadzone -> ~0
    plane_iso = torch.stack([uu5 * 5.0, vv5 * 5.0, torch.zeros_like(uu5)], dim=-1)[None]
    plane_4pct = torch.stack([uu5 * 5.2, vv5 * 5.2, torch.zeros_like(uu5)], dim=-1)[None]
    assert float(_grid_regularization(plane_iso, v5_all, spacing=5.0).item()) < 1e-6
    assert float(_grid_regularization(plane_4pct, v5_all, spacing=5.0, spacing_deadzone_frac=0.05).item()) < 1e-6

    # 2. Smooth isometric cylinder (radius=15 vx, chord=5 vx -> ~19 deg/quad < 60 deg hinge!) -> ZERO penalty!
    r = 15.0
    dtheta = 2.0 * math.asin(5.0 / (2.0 * r))  # exact chord length = 5.0 vx!
    theta = (u5 - 2.0) * dtheta
    tt, vv_c = torch.meshgrid(theta, u5 * 5.0, indexing="ij")
    cyl = torch.stack([vv_c, r * torch.sin(tt), r * torch.cos(tt)], dim=-1)[None]
    assert float(_grid_regularization(cyl, v5_all, spacing=5.0, fold_cos_thresh=0.5).item()) < 1e-5

    # 3. 60-deg sheared diamond with exact edge lengths = 5.0 -> >0
    sheared = torch.stack([uu5 * 5.0 + vv5 * 2.5, vv5 * (5.0 * (3.0 ** 0.5) / 2.0), torch.zeros_like(uu5)], dim=-1)[None]
    assert float(_grid_regularization(sheared, v5_all, spacing=5.0).item()) > 0.05

    # 4. 180-deg accordion foldover along u=2 -> strong hinged anti-foldback penalty!
    u_fold = torch.tensor([0.0, 5.0, 10.0, 5.0, 0.0])[:, None].expand(5, 5)
    folded = torch.stack([u_fold, vv5 * 5.0, torch.zeros_like(vv5)], dim=-1)[None]
    assert float(_grid_regularization(folded, v5_all, spacing=5.0).item()) > 0.25

    # 5. Compressed wall skirt (edge compressed to 1.0 vx vs 5.0 vx) pushed outward (-Z -> positive grad_z)
    u_comp = torch.tensor([13.0, 14.0, 19.0, 24.0, 29.0])[:, None].expand(5, 5)
    comp = torch.stack([u_comp, vv5 * 5.0, torch.full_like(vv5, 24.0)], dim=-1)[None].clone().requires_grad_(True)
    healthy = _uncollapsed_grid_mask(comp, spacing=5.0)
    assert not bool(healthy[0, 0].any()) and bool(healthy[0, 3].all())
    l_comp = _grid_regularization(comp, v5_all, spacing=5.0)
    l_comp.backward()
    assert comp.grad is not None and torch.isfinite(comp.grad).all()
    assert float(comp.grad[0, 0, :, 0].min().item()) > 0.005

    # 6. Completely collapsed zero-area grid -> finite gradients (no NaN)
    collapsed = torch.zeros((1, 5, 5, 3), dtype=torch.float32, requires_grad=True)
    l_col = _grid_regularization(collapsed, v5_all, spacing=5.0)
    l_col.backward()
    assert torch.isfinite(l_col) and collapsed.grad is not None and torch.isfinite(collapsed.grad).all()

    # 7. Isotropic compression must NEVER have a collapse well: strictly monotone E(0) > E(0.2) > E(0.4) > E(0.7) > E(1.0)
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import _tri_symmetric_dirichlet

    prev_e = float("inf")
    for s_val in (0.0, 0.15, 0.25, 0.35, 0.45, 0.70, 1.0):
        st = torch.tensor(s_val, dtype=torch.float32, requires_grad=True)
        eu = torch.stack([st, torch.zeros(()), torch.zeros(())])[None]
        ev = torch.stack([torch.zeros(()), st, torch.zeros(())])[None]
        e_s, _, _ = _tri_symmetric_dirichlet(eu, ev, sd_deadzone=0.0)
        e_s.backward()
        e_f = float(e_s.item())
        assert e_f < prev_e, f"Non-monotone SD energy at s={s_val}: {e_f} >= {prev_e}"
        prev_e = e_f
        if 0.0 < s_val < 1.0:
            assert float(st.grad.item()) < 0.0, f"Collapse well at s={s_val}: dE/ds={st.grad.item()}"


def test_factored_scene_fuse_matches_dense_concat_exactly():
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
    torch.manual_seed(7)
    base = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=2,
        coarse_grid=5, fine_grid=9, spacing=4.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=False, trainable_blocks=0,
        token_refine_dilations=(),
    ).eval()
    # Simulate a trained checkpoint (non-zero coarse_delta) so gradients flow through expanded blocks on step 0
    torch.nn.init.normal_(base.coarse_delta.weight, std=0.05)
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

    expanded.train()
    enc_g = expanded.encode_cube(ct)
    p_g = expanded.decode_windings(enc_g, cidx, anc, frm)
    loss = p_g["pts_33"].square().mean() + enc_g["band"].square().mean()
    loss.backward()
    tr_gn = max(float(p.grad.abs().max().item()) for p in expanded.winding.token_refine.parameters() if p.grad is not None)
    b3_gn = max(float(p.grad.abs().max().item()) for p in expanded.blocks[3].parameters() if p.grad is not None)
    assert tr_gn > 0.0 and b3_gn > 0.0


def test_triton_kernels_and_zero_sync_losses_exact_parity():
    from torch import nn
    from torch.nn import functional as F
    from vesuvius.neural_tracing.winding_models.triton_kernels import (
        group_norm_3d,
        patch_fused_rms_norm,
        trilinear_upsample_3d,
    )

    torch.manual_seed(0)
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

    xg = torch.randn(1, 16, 4, 4, 4, requires_grad=True)
    wg = torch.randn(16, requires_grad=True)
    bg = torch.randn(16, requires_grad=True)
    for silu in (False, True):
        y_r = F.group_norm(xg, 8, wg, bg, 1e-5)
        if silu:
            y_r = F.silu(y_r)
        y_o = group_norm_3d(xg, 8, wg, bg, 1e-5, apply_silu=silu)
        assert float((y_r - y_o).abs().max().item()) < 1e-6

    m = nn.Sequential(nn.RMSNorm(16, eps=1e-6))
    sd_before = {k: v.clone() for k, v in m.state_dict().items()}
    assert patch_fused_rms_norm(m) == 1
    assert isinstance(m[0], nn.RMSNorm)
    assert list(m.state_dict().keys()) == list(sd_before.keys())
    xr = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    yr = m(xr)
    assert yr.dtype == torch.bfloat16 and torch.isfinite(yr).all()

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

    pred2 = torch.randn(2, 5, 5, 3, requires_grad=True)
    lr0 = _grid_regularization(pred2, torch.zeros(2, 5, 5, dtype=torch.bool), spacing=4.0)
    lr0.backward()
    assert float(lr0.item()) == 0.0 and float(pred2.grad.abs().max().item()) == 0.0


def test_half_res_detach_local_frame_and_warmstart(tmp_path):
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import contrastive_embedding_loss

    torch.manual_seed(0)
    anc = torch.tensor([[16.0, 16.0, 16.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    plane = make_plane_grid_torch(anc, frm, grid_size=9, spacing=4.0)
    tu_l, tv_l, n_l = local_grid_frame_torch(plane, frm)
    assert float((tu_l - frm[:, 0][:, None, None, :]).abs().max().item()) < 1e-5
    assert float((tv_l - frm[:, 1][:, None, None, :]).abs().max().item()) < 1e-5
    assert float((n_l - frm[:, 2][:, None, None, :]).abs().max().item()) < 1e-5

    theta = torch.linspace(-1.0, 1.0, 9) * 1.1
    v_lin = torch.linspace(-16.0, 16.0, 9)
    tt, vv = torch.meshgrid(theta, v_lin, indexing="ij")
    cyl = torch.stack([16.0 + 12.0 * torch.sin(tt), 16.0 + vv, 16.0 + 12.0 * torch.cos(tt)], dim=-1)[None]
    tu_c, tv_c, n_c = local_grid_frame_torch(cyl, frm)
    assert float(((tu_c * tv_c).sum(-1)).abs().max().item()) < 1e-5
    assert float(((tu_c * n_c).sum(-1)).abs().max().item()) < 1e-5
    assert float((torch.cross(tu_c, tv_c, dim=-1) - n_c).abs().max().item()) < 1e-5

    v3 = AtlasSurfaceModel(
        winding_ckpt=None, pretrained_atlas=False, freeze_encoder=False,
        dim=96, heads=4, num_layers=2, coarse_grid=5, fine_grid=9, spacing=4.0,
        refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(6.0,), refine_channels=16, refine_dilations=(1,),
        use_local_normal_input=True, token_refine_dilations=(1,),
    )
    torch.nn.init.normal_(v3.coarse_delta.weight, std=0.05)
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
    assert v4.load_surface_head_checkpoint(v3_ckpt) > 20

    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    enc = v4.encode_cube(ct)
    cidx = torch.tensor([0, 0, 0], dtype=torch.long)
    anc3 = torch.tensor([[16.0, 16.0, 10.0], [16.0, 16.0, 16.0], [16.0, 16.0, 22.0]])
    frm3 = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 3))
    pred = v4.decode_windings(enc, cidx, anc3, frm3)
    assert "pts_17_aux" in pred and len(pred["pts_17_aux"]) == 1
    gt_p3 = make_plane_grid_torch(anc3, frm3, 9, 4.0)
    gt_v3 = torch.ones((3, 9, 9), dtype=torch.bool)
    surf_only_loss, _ = surface_decoder_loss(
        pred, enc, cidx, frm3, gt_p3, gt_v3, spacing=4.0, spacing_deadzone_frac=0.15
    )
    surf_only_loss.backward()

    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.deform_blocks.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.cross_sheet_blocks.parameters())
    for head_name, mod in (
        ("embed_head", v4.winding.embed_head),
        ("phase_head", v4.winding.phase_head),
        ("band", v4.winding.atlas.decoder.band),
        ("normal", v4.winding.atlas.decoder.normal),
        ("atlas_decoder", v4.winding.atlas.decoder),
        ("token_refine", v4.winding.token_refine),
        ("backbone", v4.winding.atlas.backbone),
    ):
        g_max = max((float(p.grad.abs().max().item()) for p in mod.parameters() if p.grad is not None), default=0.0)
        assert g_max == 0.0, f"{head_name} leaked surface grad={g_max}"
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.tok_proj.parameters())

    v4.zero_grad(set_to_none=True)
    enc2 = v4.encode_cube(ct)
    pts_z = torch.rand(1, 16, 3) * 30.0
    sids = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
    p_val = torch.ones(1, 16, dtype=torch.bool)
    l_c, _ = contrastive_embedding_loss(enc2["embedding"], pts_z, sids, p_val, coord_shape=(32, 32, 32))
    l_c.backward()
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in v4.winding.embed_head.parameters())

    v4.eval()
    inf = v4.infer_cube_all_windings(ct[0])
    assert "windings" in inf and "enc" in inf


def test_two_view_consensus_pseudo_dataset_and_closest_point_loss(tmp_path):
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import JointAtlasDataset
    from vesuvius.neural_tracing.winding_models.atlas_surface.generate_pseudo_sheets import (
        _invert_3d_sym_pts,
        build_two_view_consensus_sheets,
    )

    side = 64
    pts0 = torch.rand(1, 5, 5, 3) * (side - 2) + 1.0
    ct0 = np.zeros((side, side, side), dtype=np.uint8)
    for flips, perm in [((True, False, False), (1, 2, 0)), ((False, True, True), (2, 1, 0))]:
        _, sh = _apply_3d_sym_ct_and_pts(ct0, [(pts0[0].numpy(), np.ones((5, 5), dtype=bool))], flips, perm)
        p_inv = _invert_3d_sym_pts(torch.from_numpy(sh[0][0])[None], side, flips, perm)
        assert float((p_inv - pts0).abs().max().item()) < 1e-5

    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]] * 4))
    anc1 = torch.tensor([[48.0, 48.0, 24.0], [48.0, 48.0, 40.0], [48.0, 48.0, 24.4], [48.0, 48.0, 56.0]])
    p1 = make_plane_grid_torch(anc1, frm, 17, 4.0)
    v1 = torch.ones((4, 17, 17), dtype=torch.bool)
    n1 = frm[:, 2, :][:, None, None, :].expand_as(p1).clone()
    p2 = p1[:2].clone()
    p2[..., 2] += 0.4
    v2 = torch.ones((2, 17, 17), dtype=torch.bool)
    n2 = n1[:2].clone()
    band1 = torch.full((64, 64, 64), 0.85)

    pts_out, val_out, stats = build_two_view_consensus_sheets(
        p1, v1, n1, band1, (16, 16, 16), p2, v2, n2,
        max_view_dist=1.25, min_normal_cos=0.90, min_band_p=0.50, min_verts=50,
    )
    assert pts_out.shape[0] == 2, f"Expected 2 consensus sheets, got {pts_out.shape[0]} ({stats})"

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
    assert sample["gt_pts_33"].shape[0] >= 1

    # Local closest-point surface loss gives ~0 normal error under pure tangential slide along a curved cylinder
    g_cyl = 17
    rad = 60.0
    ang = torch.linspace(-0.4, 0.4, g_cyl)
    zv = torch.linspace(20.0, 68.0, g_cyl)
    aa, zz = torch.meshgrid(ang, zv, indexing="ij")
    gt_cyl = torch.stack([zz, rad * aa.sin() + 64.0, rad * aa.cos() + 20.0], dim=-1)[None]
    gn_cyl = torch.stack([torch.zeros_like(aa), aa.sin(), aa.cos()], dim=-1)[None]
    val_cyl = torch.ones((1, g_cyl, g_cyl), dtype=torch.bool)
    aa_slide = aa + (4.0 / rad)
    pred_slide = torch.stack([zz, rad * aa_slide.sin() + 64.0, rad * aa_slide.cos() + 20.0], dim=-1)[None]
    _, en_slide, _, _ = _local_closest_surface_loss(pred_slide, gt_cyl, val_cyl, gn_cyl, tangent_weight=0.05)
    assert float(en_slide.item()) < 0.05
    pred_off = gt_cyl + 2.0 * gn_cyl
    _, en_off, _, _ = _local_closest_surface_loss(pred_off, gt_cyl, val_cyl, gn_cyl, tangent_weight=0.05)
    assert abs(float(en_off.item()) - 2.0) < 0.05


def test_v6_config_dphi_attenuation_and_scroll_balance():
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import JointAtlasDataset

    # 1) v6 config parses cleanly with rebalanced loss parameters
    cfg_path = Path(__file__).parent / "configs" / "atlas_joint_192_v6.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["band_pos_weight"] == 1.20
    assert cfg["reg_weight"] == 0.30
    assert cfg["fold_cos_thresh"] == 0.5
    assert cfg["use_cross_sheet_attn"] is False
    assert cfg["coarse_dphi_sigma"] == 0.50
    assert cfg["refine_dphi_dropout"] == 0.15
    assert cfg["detach_refine_input"] is True
    assert cfg["band_loss_weight"] == 1.5
    assert cfg["normal_loss_weight"] == 2.0
    assert cfg["emb_loss_weight"] == 3.0
    assert cfg["iso_loss_weight"] == 4.0
    assert cfg["wc_loss_weight"] == 0.5
    assert cfg["valley_sep_weight"] == 0.25
    assert cfg["normal_jitter_deg"] == 22.0
    assert cfg["pseudo_tangent_weight"] == 0.0
    assert cfg["pseudo_curvature_weight_alpha"] == 0.0
    assert cfg["out"].endswith("atlas_joint_192_v6")
    assert cfg["winding_ckpt"].endswith("atlas_joint_192_v5/ckpt_020000.pt")

    # 1b) load_joint_resume_state_dict ignores legacy cross_sheet_blocks.* when disabled
    m_cs = AtlasSurfaceModel(
        winding_ckpt=None, dim=64, heads=4, num_layers=2,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True, use_cross_sheet_attn=True,
    )
    m_nocs = AtlasSurfaceModel(
        winding_ckpt=None, dim=64, heads=4, num_layers=2,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True, use_cross_sheet_attn=False,
    )
    assert m_nocs.load_joint_resume_state_dict(m_cs.state_dict()) == []

    # 2) scroll_balance_alpha=0.5 sqrt-tempered probabilities
    items = [{"s": 0}] * 100 + [{"s": 1}] * 4
    groups, probs = JointAtlasDataset._build_scroll_groups(items, key_fn=lambda x: x["s"], alpha=0.5)
    assert len(groups) == 2 and probs is not None
    assert abs(float(probs[0] / probs[1]) - 5.0) < 1e-5

    # 3) _sample_normal_profile dphi_scale & dphi_dropout + deterministic eval mode
    mdl = AtlasSurfaceModel(
        winding_ckpt=None, dim=64, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        pretrained_atlas=False, freeze_encoder=True,
        refine_final_dphi_scale=0.25, refine_final_dphi_dropout=1.0, coarse_phi_jitter_std=0.20,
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
    assert abs(float(prof_att[0, 2, 1, 1].item()) - 0.25 * float(prof_full[0, 2, 1, 1].item())) < 1e-5
    mdl.train()
    prof_drop = mdl._sample_normal_profile(enc_p, torch.tensor([0]), p_in, n_in, torch.tensor([2.0]), enc_p["embedding"][0, :, 0, 0, 0][None], (0.0,), dphi_scale=0.25, dphi_dropout=1.0)
    assert float((prof_drop[0, 2] - 1.0).abs().max().item()) == 0.0


def test_detach_refine_split_params_partial_quads_and_bowtie():
    """Verify refiner stage detachment, parameter split, partial-quad resampling, bowtie penalty, and invariant err_n."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import resample_tifxyz_to_canonical_grid
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import parameterization_invariant_err_n

    # 1. detach_refine_input=True blocks refine_delta loss from backpropping through coarse_delta
    mdl = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
        refine_caps=(8.0, 3.0), pretrained_atlas=False, freeze_encoder=True,
        detach_refine_input=True,
    )
    torch.nn.init.normal_(mdl.coarse_delta.weight, std=0.05)
    torch.nn.init.normal_(mdl.refine_delta[0].weight, std=0.05)
    torch.nn.init.normal_(mdl.refine_delta[1].weight, std=0.05)
    c_p, r_p = mdl.split_surface_head_parameters()
    all_sp = mdl.surface_head_parameters()
    assert len(c_p) + len(r_p) == len(all_sp) and len({id(p) for p in c_p} & {id(p) for p in r_p}) == 0

    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    enc = mdl.encode_cube(ct)
    cidx = torch.tensor([0], dtype=torch.long)
    anc = torch.tensor([[16.0, 16.0, 16.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    pred = mdl.decode_windings(enc, cidx, anc, frm)
    pred["pts_33"].square().mean().backward()
    assert mdl.coarse_delta.weight.grad is None
    assert mdl.refine_delta[0].weight.grad is None
    assert mdl.refine_delta[1].weight.grad is not None and float(mdl.refine_delta[1].weight.grad.abs().max()) > 0.0

    # 2. allow_partial_quads preserves neighbors of a 1-pixel hole on continuous pseudo-grids
    g = 17
    u = np.arange(g, dtype=np.float32) * 5.0 + 16.0
    uu, vv = np.meshgrid(u, u, indexing="ij")
    pts_p = np.stack([uu, vv, np.full_like(uu, 50.0)], axis=-1)
    val_p = np.ones((g, g), dtype=bool)
    val_p[5, 5] = False
    val_p[10, 10] = False
    r_strict = resample_tifxyz_to_canonical_grid(pts_p, val_p, (8, 8), grid_size=17, spacing=5.0, side=128, allow_partial_quads=False)
    r_part = resample_tifxyz_to_canonical_grid(pts_p, val_p, (8, 8), grid_size=17, spacing=5.0, side=128, allow_partial_quads=True)
    assert r_strict is not None and r_part is not None
    assert int(r_part[1].sum()) > int(r_strict[1].sum())

    # 3. parameterization_invariant_err_n is 0 under 90-deg (u,v) rotation
    gt_t = torch.from_numpy(pts_p)[None]
    gt_v = torch.ones((1, g, g), dtype=torch.bool)
    gt_n = torch.zeros_like(gt_t)
    gt_n[..., 2] = 1.0
    pred_rot = gt_t.transpose(1, 2).flip(1)
    assert float(parameterization_invariant_err_n(pred_rot, gt_t, gt_v, gt_n).item()) < 1e-5
    assert abs(float(parameterization_invariant_err_n(pred_rot + 2.0 * gt_n, gt_t, gt_v, gt_n).item()) - 2.0) < 1e-4

    # 4. Intra-quad bowtie (p11 swapped across diagonal) triggers non-zero fold penalty
    q_bt = torch.tensor([[[[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]], [[5.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]])
    assert float(_grid_regularization(q_bt, torch.ones((1, 2, 2), dtype=torch.bool), spacing=5.0).item()) > 1.0


def test_v7_half_res_fuse_and_no_token_refine(tmp_path: Path):
    """Verify v7 config, shared /2 stem + 1x1x1 full-res fuse heads, v5->v7 warm-start, and patch_grow load."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.joint_train import _load_config
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import load_surface_model

    # 1. Verify v7 config fields
    cfg_p = Path(__file__).parent / "configs" / "atlas_joint_192_v7.json"
    cfg = _load_config(cfg_p)
    assert cfg["out"].endswith("atlas_joint_192_v7")
    assert cfg["winding_ckpt"].endswith("atlas_joint_192_v5/ckpt_020000.pt")
    assert cfg["token_refine_dilations"] == []
    assert cfg["winding_head_mode"] == "half_res_fuse"
    assert cfg["half_res_winding_heads"] is False
    assert cfg["warmup_winding_heads_steps"] == 500
    assert cfg["use_cross_sheet_attn"] is False
    assert cfg["int_phase_weight"] == 0.35
    assert cfg["phase_smooth_weight"] == 2.0
    assert "valley_sep_weight" not in cfg
    assert cfg["discovery_mode"] == "integer_phase"
    assert cfg["surface_decoder_mode"] == "tps_stack3d"
    assert cfg["stack3d_channels"] == [48, 80, 112]
    assert cfg["max_stack_sheets"] == 24
    assert cfg["noncross_weight"] == 0.25
    assert cfg["tps_n_ctrl"] == 256
    assert cfg["tps_reg"] == 0.05
    assert cfg["tps_clip_res_vx"] == 4.0
    assert cfg["surface_head_ckpt"] == ""
    assert cfg["index_path"].endswith("window_index_192_fixed_wrapids.json")

    # 2. Build legacy v5/v6-style model (token_refine + full-res 3x3x3 heads) and save checkpoint
    v5 = AtlasSurfaceModel(
        winding_ckpt=None, dim=96, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        embed_dim=16, winding_head_mode="full", token_refine_dilations=(1,),
        pretrained_atlas=False, freeze_encoder=False, trainable_blocks=0,
    )
    ckpt_v5 = tmp_path / "v5.pt"
    torch.save({"step": 20000, "model": v5.state_dict()}, ckpt_v5)

    # 3. Warm-start v7 model (no token_refine + half_res_fuse) from v5 checkpoint
    v7 = AtlasSurfaceModel(
        winding_ckpt=ckpt_v5, dim=96, heads=4, num_layers=1,
        coarse_grid=5, fine_grid=9, spacing=5.0, refine_channels=16,
        refine_dilations=(1,), refine_radii=((-2.0, 0.0, 2.0),), refine_caps=(4.0,),
        embed_dim=16, winding_head_mode="half_res_fuse", token_refine_dilations=(),
        pretrained_atlas=False, freeze_encoder=False, trainable_blocks=0,
    )
    n_surf = v7.load_surface_head_checkpoint(ckpt_v5)
    assert n_surf > 0
    assert v7.winding.token_refine is None
    assert v7.winding.winding_stem is not None
    assert v7.winding.winding_stem in v7.winding.winding_head_modules()
    assert torch.allclose(v7.winding.atlas.decoder.band.weight, v5.winding.atlas.decoder.band.weight)
    assert torch.allclose(v7.winding.token_ctx[0].weight, v5.winding.token_ctx[0].weight)

    # 4. Forward + backward at full resolution + grad flow through winding_stem & 1x1x1 heads
    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    enc = v7.encode_cube(ct)
    assert enc["embedding"].shape == (1, 16, 32, 32, 32)
    assert enc["phase"].shape == (1, 1, 32, 32, 32)
    assert enc["emb_64"].shape == (1, 16, 16, 16, 16)
    assert enc["phase_64"].shape == (1, 1, 16, 16, 16)
    loss = enc["embedding"].square().mean() + enc["phase"].square().mean()
    loss.backward()
    for name, mod in (
        ("token_ctx", v7.winding.token_ctx),
        ("winding_stem", v7.winding.winding_stem),
        ("embed_head", v7.winding.embed_head),
        ("phase_head", v7.winding.phase_head),
    ):
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in mod.parameters()), name

    # 5. patch_grow.load_surface_model round-trip (including auto-detection without cfg key)
    ckpt_v7 = tmp_path / "v7.pt"
    torch.save(
        {
            "step": 100,
            "model": v7.state_dict(),
            "cfg": {
                "surface_dim": 96,
                "surface_heads": 4,
                "surface_layers": 1,
                "coarse_grid": 5,
                "fine_grid": 9,
                "spacing": 5.0,
                "refine_channels": 16,
                "refine_dilations": [1],
                "refine_radii": [[-2.0, 0.0, 2.0]],
                "refine_caps": [4.0],
                "embed_dim": 16,
                "token_refine_dilations": [],
                "discovery_mode": "integer_phase",
            },
        },
        ckpt_v7,
    )
    reloaded = load_surface_model(ckpt_v7, device="cpu", use_ema=False, compile_encoder=False)
    assert reloaded.winding.winding_head_mode == "half_res_fuse"
    assert reloaded.winding.token_refine is None
    assert reloaded.discovery_mode == "integer_phase"


def test_integer_phase_loss_and_level_set_discovery():
    """Verify sin^2(pi*phi) integer-lattice phase loss and integer-phase 3D-CC + PCA discovery."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import integer_phase_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import discover_windings_from_integer_phase

    # 1. integer_phase_loss: zero at integers, 1.0 at half-integers, integer-shift invariant, correct grad sign
    d = 16
    pts = torch.tensor([[[8.0, 8.0, 4.0], [8.0, 8.0, 5.0], [8.0, 8.0, 6.0], [8.0, 8.0, 7.0],
                         [8.0, 8.0, 10.0], [8.0, 8.0, 11.0], [8.0, 8.0, 12.0], [8.0, 8.0, 13.0]]])
    sid = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    val = torch.ones((1, 8), dtype=torch.bool)

    ph_int = torch.zeros((1, 1, d, d, d))
    ph_int[:, :, :, :, :9] = -2.0
    ph_int[:, :, :, :, 9:] = 3.0
    l0, m0 = integer_phase_loss(ph_int, pts, sid, val)
    assert float(l0.item()) < 1e-6 and float(m0["int_phase_mae"].item()) < 1e-6

    ph_half = ph_int + 0.5
    lh, mh = integer_phase_loss(ph_half, pts, sid, val)
    assert abs(float(lh.item()) - 1.0) < 1e-5 and abs(float(mh["int_phase_mae"].item()) - 0.5) < 1e-5

    ph_grad = torch.full((1, 1, d, d, d), 1.2, requires_grad=True)
    lg, _ = integer_phase_loss(ph_grad, pts, sid, val)
    lg.backward()
    # Gradient at 1.2 must be positive so gradient descent pushes 1.2 -> 1.0
    assert float(ph_grad.grad.sum().item()) > 0.0
    l_shift, _ = integer_phase_loss(ph_grad.detach() + 7.0, pts, sid, val)
    assert abs(float(l_shift.item()) - float(lg.item())) < 1e-5

    # 2. discover_windings_from_integer_phase: 3 integer sheets (k=-1, 0, +1) + 1 disconnected sheet on k=0
    side = 64
    band = torch.zeros((side, side, side), dtype=torch.float32)
    phase = torch.full((side, side, side), 0.5, dtype=torch.float32)  # void at half-integer
    # Corrupt normal_zyx to point along Z while true sheets are X-planes -> PCA must recover X normal!
    norm = torch.zeros((3, side, side, side), dtype=torch.float32)
    norm[0] = 1.0
    emb = torch.zeros((8, side, side, side), dtype=torch.float32)
    emb[0] = 1.0

    # Sheet k=-1 at x=12, sheet k=0 (piece A) at x=26 (y in [8, 28]), sheet k=0 (piece B) at x=26 (y in [42, 58]),
    # sheet k=+1 at x=44 with a small 3-vx crack (must stay ONE connected component on /4 grid).
    band[10:54, 10:54, 11:14] = 0.9
    phase[10:54, 10:54, 11:14] = -1.08

    band[10:54, 8:28, 25:28] = 0.9
    phase[10:54, 8:28, 25:28] = 0.05

    band[10:54, 42:58, 25:28] = 0.9
    phase[10:54, 42:58, 25:28] = -0.06

    band[10:54, 10:54, 43:46] = 0.9
    band[:, 30:33, 43:46] = 0.0  # 3-vx crack should stay bridged
    phase[10:54, 10:54, 43:46] = 1.07

    ws = discover_windings_from_integer_phase(band, norm, emb, phase, min_vox=80)
    assert len(ws) == 4
    phis = [float(w["phi_m"].item()) for w in ws]
    assert phis == [-1.0, 0.0, 0.0, 1.0]
    # PCA normal must recover x-axis (0, 0, +-1) despite corrupted normal_zyx = (1, 0, 0)
    for w in ws:
        nz_vec = w["frame_zyx"][2]
        assert abs(float(nz_vec[2].item())) > 0.99


def test_tps_stack3d_surface_decoder_and_patch_grow_roundtrip(tmp_path: Path):
    """Verify shared cube-frame TPS stack + 3D (k,u,v) U-Net, dense context, non-crossing, and patch_grow load."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import load_surface_model

    torch.manual_seed(0)

    mdl = AtlasSurfaceModel(
        winding_ckpt=None,
        coarse_grid=5,
        fine_grid=9,
        spacing=5.0,
        refine_radii=(),
        refine_caps=(8.0, 2.5),
        use_local_normal_input=False,
        use_local_refine_frame=True,
        detach_physical_heads_for_surface=True,
        detach_refine_input=True,
        embed_dim=16,
        winding_head_mode="half_res_fuse",
        discovery_mode="integer_phase",
        surface_decoder_mode="tps_stack3d",
        stack3d_channels=(16, 24, 32),
        max_stack_sheets=8,
        tps_n_ctrl=64,
        tps_reg=0.05,
        tps_clip_res_vx=4.0,
        token_refine_dilations=(),
        pretrained_atlas=False,
        freeze_encoder=False,
        trainable_blocks=0,
    )
    assert mdl.blocks is None and mdl.refiners is None and mdl.tok_proj is None
    assert mdl.stack3d_unet_refiner is not None
    assert int(mdl.stack3d_unet_refiner.enc0[0].in_channels) == 45
    c_p, r_p = mdl.split_surface_head_parameters()
    assert len(c_p) == 0 and len(r_p) == len(mdl.surface_head_parameters()) and len(r_p) > 0

    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    enc = mdl.encode_cube(ct)
    assert enc["tok_proj"] is None
    # Inject 3 parallel integer-phase wraps at x = 8 (k=-1), 16 (k=0), 24 (k=+1)
    zz, yy, xx = torch.meshgrid(
        torch.arange(32, dtype=torch.float32),
        torch.arange(32, dtype=torch.float32),
        torch.arange(32, dtype=torch.float32),
        indexing="ij",
    )
    b_map = (
        ((xx - 8.0).abs() <= 1.2)
        | ((xx - 16.0).abs() <= 1.2)
        | ((xx - 24.0).abs() <= 1.2)
    ).float()
    enc["band_p"] = b_map[None, None]
    enc["phase"] = ((xx - 16.0) / 8.0)[None, None]
    enc["normal_zyx"] = torch.zeros((1, 3, 32, 32, 32))
    enc["normal_zyx"][:, 2] = 1.0

    # 1) Single-sheet prompt with augment_stack_context=True automatically pulls all 3 wraps into the 3D stack
    cidx = torch.tensor([0], dtype=torch.long)
    anc = torch.tensor([[16.0, 16.0, 16.0]])
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    phi_m = torch.tensor([0.0])
    emb_m = torch.zeros((1, 16))
    emb_m[0, 0] = 1.0

    mdl.eval()
    pred_eval = mdl.decode_windings(enc, cidx, anc, frm, phi_m, emb_m, augment_stack_context=True)
    assert pred_eval["pts_33"].shape == (1, 9, 9, 3)
    assert pred_eval["pts_17"].shape == (1, 5, 5, 3)
    assert len(pred_eval["stack_groups"]) == 1
    assert int(pred_eval["stack_groups"][0]["phi"].shape[0]) == 3
    assert torch.allclose(pred_eval["pts_33"], pred_eval["pts_33_mid"], atol=1e-5)
    gt_eval = pred_eval["pts_33"].detach()
    _, m_eval = surface_decoder_loss(
        pred_eval, enc, cidx, frm, gt_eval, torch.ones((1, 9, 9), dtype=torch.bool),
        spacing=5.0, coarse_pos_weight=0.0, noncross_weight=0.25,
    )
    assert float(m_eval["noncross_loss"].item()) == 0.0  # 8-vx spaced unperturbed wraps have zero crossing penalty

    # 2) Train mode: parameterization-invariant global closest-point loss works even on rotated GT grid!
    mdl.train()
    pred = mdl.decode_windings(enc, cidx, anc, frm, phi_m, emb_m, augment_stack_context=True)
    gt_pts = pred["pts_33"].detach().transpose(1, 2).flip(1) + torch.tensor([0.0, 0.0, 1.0])
    gt_val = torch.ones((1, 9, 9), dtype=torch.bool)
    loss, m_loss = surface_decoder_loss(
        pred, enc, cidx, frm, gt_pts, gt_val, spacing=5.0, coarse_pos_weight=0.0, noncross_weight=0.25
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert float(m_loss["noncross_loss"].item()) < 0.05
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in mdl.stack3d_unet_refiner.parameters())
    assert all(p.grad is None for p in mdl.winding.parameters())

    # 3) Non-crossing hinge triggers positive penalty when adjacent stack slices cross
    sg = pred["stack_groups"][0]
    crossed_steps = [sp.detach().clone() for sp in sg["pts_steps"]]
    crossed_steps[-1][1] = crossed_steps[-1][0] - 2.0 * sg["n_cube"][None, None, :]
    pred_cross = dict(pred, stack_groups=[{"pts_steps": crossed_steps, "phi": sg["phi"], "n_cube": sg["n_cube"]}])
    _, m_cross = surface_decoder_loss(
        pred_cross, enc, cidx, frm, gt_pts, gt_val, spacing=5.0, coarse_pos_weight=0.0, noncross_weight=0.25
    )
    assert float(m_cross["noncross_loss"].item()) > 0.5

    # 4) patch_grow.load_surface_model auto-detects tps_stack3d + stack3d_channels without cfg keys
    ckpt_p = tmp_path / "v7_tps_stack3d.pt"
    torch.save(
        {
            "step": 50,
            "model": mdl.state_dict(),
            "cfg": {
                "coarse_grid": 5,
                "fine_grid": 9,
                "spacing": 5.0,
                "refine_radii": [],
                "refine_caps": [8.0, 2.5],
                "use_local_normal_input": False,
                "use_local_refine_frame": True,
                "embed_dim": 16,
                "discovery_mode": "integer_phase",
            },
        },
        ckpt_p,
    )
    reloaded = load_surface_model(ckpt_p, device="cpu", use_ema=False, compile_encoder=False)
    assert reloaded.surface_decoder_mode == "tps_stack3d"
    assert reloaded.stack3d_channels == (16, 24, 32)
    assert reloaded.winding.winding_head_mode == "half_res_fuse"
    assert reloaded.discovery_mode == "integer_phase"

    # 5) _JointDDPModule forward+backward works in BOTH warmup_winding_heads and joint phases when tok_proj is None!
    from vesuvius.neural_tracing.winding_models.atlas_surface.joint_train import _JointDDPModule, _load_config
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import _reparameterize_mesh_to_frame

    cfg_v7 = _load_config(
        Path(__file__).resolve().parent / "configs" / "atlas_joint_192_v7.json"
    )
    assert cfg_v7["coarse_phi_jitter_std"] == 0.0
    assert cfg_v7["int_phase_weight"] == 0.35
    assert cfg_v7["phase_smooth_weight"] == 2.0
    ddp_wrap = _JointDDPModule(mdl)
    fake_batch = {
        "ct": ct,
        "target_band": (b_map[None] * 255.0).to(torch.uint8),
        "code": torch.ones((1, 32, 32, 32), dtype=torch.uint8),
        "target_normal": torch.zeros((1, 3, 32, 32, 32), dtype=torch.int8),
        "pts_zyx": torch.tensor([[[16.0, 16.0, 8.0]] * 8 + [[16.0, 16.0, 16.0]] * 8]),
        "pts_sid": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "pts_wrap_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "pts_valid": torch.ones((1, 16), dtype=torch.bool),
        "cube_idx": cidx,
        "anchor_zyx": anc,
        "frame_zyx": frm,
        "gt_pts_33": gt_pts,
        "gt_valid_33": gt_val,
        "scroll": ["S1"],
    }
    for ph_mode in ("warmup_winding_heads", "joint"):
        mdl.zero_grad(set_to_none=True)
        mdl.train()
        l_ddp, m_ddp = ddp_wrap(fake_batch, torch.device("cpu"), cfg_v7, ph_mode)
        l_ddp.backward()
        assert torch.isfinite(l_ddp)
        if ph_mode == "joint":
            assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in mdl.stack3d_unet_refiner.parameters())

    # 6) _reparameterize_mesh_to_frame accurately recovers canvas-aligned frame from a 45-deg rotated curved mesh
    ang = math.radians(45.0)
    frm_rot = torch.tensor(
        [[math.cos(ang), math.sin(ang), 0.0], [-math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    frm_tgt = torch.eye(3, dtype=torch.float32)
    anc_np = np.array([16.0, 16.0, 16.0], dtype=np.float32)
    mesh_rot = make_plane_grid_torch(torch.from_numpy(anc_np)[None], frm_rot[None], 17, 5.0)[0].numpy()
    # Add smooth parabolic curvature z = 16 + 0.004 * (x-16)^2
    mesh_rot[..., 2] = 16.0 + 0.004 * ((mesh_rot[..., 0] - 16.0) ** 2)
    p_rep, v_rep, _, _ = _reparameterize_mesh_to_frame(mesh_rot, anc_np, frm_tgt.numpy(), 5.0)
    assert int(v_rep.sum()) > 100
    expected_z = 16.0 + 0.004 * ((p_rep[..., 0] - 16.0) ** 2)
    assert float(np.abs(p_rep[v_rep, 2] - expected_z[v_rep]).max()) < 0.05
    # Verify (u, v) axes now match frm_tgt (tu = [1,0,0], tv = [0,1,0])
    assert float(np.abs(p_rep[8, 9, 1] - p_rep[8, 8, 1] - 5.0)) < 0.05
    assert float(np.abs(p_rep[9, 8, 0] - p_rep[8, 8, 0] - 5.0)) < 0.05

    # 7) Degenerate perpendicular frame in _reparameterize_mesh_to_frame returns all-False validity mask
    frm_perp = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    flat_xy = make_plane_grid_torch(torch.from_numpy(anc_np)[None], frm_tgt[None], 9, 5.0)[0].numpy()
    _, v_perp, _, _ = _reparameterize_mesh_to_frame(flat_xy, anc_np, frm_perp, 5.0)
    assert not bool(v_perp.any())

    # 8) Non-square (W > H) surface untangling does not collapse columns j >= H
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import untangle_tangential_pinwheels
    ii_ns, jj_ns = np.meshgrid(np.arange(16, dtype=np.float32), np.arange(32, dtype=np.float32), indexing="ij")
    pts_ns = np.stack([ii_ns * 5.0, jj_ns * 5.0, np.full_like(ii_ns, 10.0)], axis=-1)
    pts_ns_out = untangle_tangential_pinwheels(pts_ns, np.ones((16, 32), dtype=bool), n_iters=6)
    assert float(np.abs(pts_ns_out - pts_ns).max()) < 1e-3

    # 9) certify_two_view_wrap_ids rejects compressed/stretched cycle-inconsistent chains completely
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
        _solve_tps_2d_batched,
        certify_two_view_wrap_ids,
    )
    comp_chain = np.array([0.00, 0.74, 1.48, 2.22], dtype=np.float64)
    assert (certify_two_view_wrap_ids(comp_chain, comp_chain) == -1).all()
    stretch_chain = np.array([0.00, 1.25, 2.50, 3.75], dtype=np.float64)
    assert (certify_two_view_wrap_ids(stretch_chain, stretch_chain) == -1).all()

    # 10) _solve_tps_2d_batched never returns NaNs on collinear degenerate control points
    uv_col = torch.stack([torch.linspace(-0.5, 0.5, 32), torch.zeros(32)], dim=-1)[None]
    h_col = torch.full((1, 32, 1), 12.0)
    w_col = torch.ones((1, 32))
    h_eval = _solve_tps_2d_batched(uv_col, h_col, w_col, uv_col, reg=0.05)
    assert torch.isfinite(h_eval).all()

    # 11) label_wrap_ids._load_winding_encoder loads v7 (tps_stack3d) checkpoints cleanly
    from vesuvius.neural_tracing.winding_models.atlas_surface.label_wrap_ids import _load_winding_encoder
    w_enc, _, step_loaded = _load_winding_encoder(ckpt_p, torch.device("cpu"), compile_encoder=False)
    assert step_loaded == 50 and w_enc.winding_head_mode == "half_res_fuse"

    # 12) winding_count_and_teacher_loss pulls same-wrap fragments (wa == wb >= 0) together instead of repelling
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import winding_count_and_teacher_loss
    ph_same = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    ct_same = torch.full((1, 16, 16, 16), 128, dtype=torch.uint8)
    pts_same = torch.tensor([[[8.0, 8.0, 4.0]] * 6 + [[8.0, 8.0, 12.0]] * 6])
    sid_same = torch.tensor([[0] * 6 + [1] * 6], dtype=torch.long)
    wid_same = torch.tensor([[2] * 6 + [2] * 6], dtype=torch.long)
    val_same = torch.ones((1, 12), dtype=torch.bool)
    l_same, _ = winding_count_and_teacher_loss(
        ph_same, None, None, ct_same, pts_same, sid_same, val_same, pts_wrap_id=wid_same, dense_weight=0.0
    )
    assert float(l_same.item()) < 1e-6 and l_same.requires_grad
    # Single-sheet empty-pairs fallback also retains grad connectivity
    l_empty, _ = winding_count_and_teacher_loss(
        ph_same, None, None, ct_same, pts_same[:, :6], sid_same[:, :6], val_same[:, :6], dense_weight=0.0
    )
    assert l_empty.requires_grad and float(l_empty.item()) == 0.0

    # 13) phase_smoothness_loss is ~0 on linear ramp and large on sawtooth oscillations
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import phase_smoothness_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import parallel_transport_frame_torch
    xx_r = torch.arange(16, dtype=torch.float32)[None, None, None, None, :].expand(1, 1, 16, 16, 16)
    ph_lin = (xx_r * 0.2).clone().requires_grad_(True)
    n_x = torch.zeros((1, 3, 16, 16, 16)); n_x[:, 2] = 1.0
    bp_all = torch.ones((1, 1, 16, 16, 16))
    ct_fg = torch.full((1, 16, 16, 16), 128, dtype=torch.uint8)
    l_lin, _ = phase_smoothness_loss(ph_lin, n_x, bp_all, ct_fg)
    assert float(l_lin.item()) < 1e-4 and l_lin.requires_grad
    ph_saw = (torch.cos(math.pi * xx_r) * 2.0).clone().requires_grad_(True)
    l_saw, _ = phase_smoothness_loss(ph_saw, n_x, bp_all, ct_fg)
    assert float(l_saw.item()) > 0.5

    # 14) parallel_transport_frame_torch preserves exact orthonormality and right-handedness up to 90 deg
    fr0 = canonical_frame_torch(torch.tensor([0.0, 0.0, 1.0]))
    fr90 = parallel_transport_frame_torch(fr0, torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(fr90 @ fr90.t(), torch.eye(3), atol=1e-5)
    assert float(torch.linalg.det(fr90).item()) > 0.999
    assert float((fr90[2] - torch.tensor([0.0, 1.0, 0.0])).abs().max().item()) < 1e-5


def test_v8_implicit_phase_decoder(tmp_path):
    from vesuvius.neural_tracing.winding_models.atlas_surface.joint_train import _JointDDPModule, _load_config
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        evaluate_implicit_cube,
        implicit_surface_loss,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
        AtlasSurfaceModel,
        align_phase_circular_3d,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import load_surface_model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _save_implicit_cube_figure

    # 1) v8 config parses with expected implicit_phase parameters
    cfg_path = Path(__file__).parent / "configs" / "atlas_joint_192_v8.json"
    cfg = _load_config(cfg_path)
    assert cfg["surface_decoder_mode"] == "implicit_phase"
    assert cfg["winding_head_mode"] == "half_res_fuse"
    assert cfg["out"].endswith("atlas_joint_192_v8")
    assert cfg["implicit_phase_cap"] == 0.45
    assert cfg["warmup_winding_heads_steps"] == 0

    # 2) align_phase_circular_3d recovers arbitrary constant phase offset c_cube cleanly
    D = 32
    xx = torch.arange(D, dtype=torch.float32)[None, None, None, None, :].expand(1, 1, D, D, D)
    true_phi = xx / 8.0  # integer wraps at x = 0, 8, 16, 24
    band_p = torch.exp(-0.5 * ((true_phi - true_phi.round()) * 8.0 / 0.9) ** 2)
    shifted = (true_phi + 0.37).clone().requires_grad_(True)
    aligned, c_cube, circ_r = align_phase_circular_3d(shifted, band_p)
    assert abs(float(c_cube.item()) - 0.37) < 0.02, f"c_cube={c_cube.item()}"
    assert float(circ_r.item()) > 0.85
    # Zero band_p fallback produces finite zero offset without NaN
    aligned0, c0, r0 = align_phase_circular_3d(shifted.detach(), torch.zeros_like(band_p))
    assert torch.isfinite(aligned0).all() and float(c0.item()) == 0.0 and float(r0.item()) == 0.0

    # 3) Model builds with zero-init _ImplicitPhaseRefiner (delta_phase == 0 at init)
    m_v8 = AtlasSurfaceModel(
        winding_ckpt=None,
        coarse_grid=5,
        fine_grid=9,
        spacing=4.0,
        winding_head_mode="half_res_fuse",
        token_refine_dilations=(),
        surface_decoder_mode="implicit_phase",
        implicit_phase_cap=0.45,
        pretrained_atlas=False,
        freeze_encoder=False,
    )
    assert m_v8.implicit_phase_refiner is not None
    assert m_v8.stack3d_unet_refiner is None and m_v8.tok_proj is None
    coarse_p, refine_p = m_v8.split_surface_head_parameters()
    assert len(coarse_p) == 0 and len(refine_p) > 0

    ct = torch.randint(40, 200, (1, 32, 32, 32), dtype=torch.uint8)
    enc = m_v8.encode_cube(ct)
    imp = m_v8.refine_implicit_phase(enc)
    assert imp["phase_fine"].shape == (1, 1, 32, 32, 32)
    assert float(imp["delta_phase"].abs().max().item()) == 0.0

    # 4) implicit_surface_loss computes exact Taubin distance & detects non-monotonic sawtooth reversals
    yy, zz = torch.meshgrid(
        torch.linspace(6.0, 26.0, 9), torch.linspace(6.0, 26.0, 9), indexing="ij"
    )
    gt_pts = torch.stack((zz, yy, torch.full_like(zz, 16.0)), dim=-1)[None]  # x=16 -> true_phi=2.0
    gt_val = torch.ones((1, 9, 9), dtype=torch.bool)
    frm = canonical_frame_torch(torch.tensor([[0.0, 0.0, 1.0]]))
    cidx = torch.tensor([0], dtype=torch.long)

    # Shifted phase_fine by +0.25 wraps (= +2.0 vx at spacing 8 vx/wrap)
    ga = torch.zeros((1, 3, D, D, D))
    ga[:, 2] = 1.0 / 8.0
    delta_const = torch.full((1, 1, D, D, D), 0.25, requires_grad=True)
    imp_syn = {
        "phase_aligned": true_phi,
        "phase_fine": true_phi + delta_const,
        "delta_phase": delta_const,
        "grad_aligned": ga,
        "grad_aligned_mag": torch.full((1, 1, D, D, D), 1.0 / 8.0),
        "c_cube": torch.zeros(1),
        "circ_R": torch.ones(1),
    }
    enc_syn = {"phase": true_phi, "band_p": band_p}
    l_imp, m_imp = implicit_surface_loss(imp_syn, enc_syn, cidx, gt_pts, gt_val, frm, ct)
    assert abs(float(m_imp["err_n"].item()) - 2.0) < 0.05, f"Expected Taubin err_n=2.0, got {m_imp['err_n'].item()}"
    assert float(m_imp["imp_mono_loss"].item()) < 1e-6
    l_imp.backward()
    assert delta_const.grad is not None and float(delta_const.grad.abs().max().item()) > 0.0

    # Reversing sawtooth delta triggers monotonicity hinge > 0
    delta_saw = (-0.4 * torch.sin(xx * (math.pi / 2.0))).requires_grad_(True)
    imp_saw = {**imp_syn, "phase_fine": true_phi + delta_saw, "delta_phase": delta_saw}
    _, m_saw = implicit_surface_loss(imp_saw, enc_syn, cidx, gt_pts, gt_val, frm, ct)
    assert float(m_saw["imp_mono_loss"].item()) > 0.02

    # 1-voxel Nyquist alternating bump (blind to central differences) MUST trigger 1-voxel forward/backward mono hinge
    delta_nyq = (0.30 * ((xx.long() % 2).float() * 2.0 - 1.0)).requires_grad_(True)
    imp_nyq = {**imp_syn, "phase_fine": true_phi + delta_nyq, "delta_phase": delta_nyq}
    _, m_nyq = implicit_surface_loss(imp_nyq, enc_syn, cidx, gt_pts, gt_val, frm, ct)
    assert float(m_nyq["imp_mono_loss"].item()) > 0.05 and float(m_nyq["imp_mono_ok"].item()) < 0.5

    # Sheet-plateau staircase cheat (flattening slope on band voxels via -A*sin(2*pi*phi)) MUST incur heavy slope loss
    delta_stair = (-0.14 * torch.sin((2.0 * math.pi) * true_phi)).requires_grad_(True)
    imp_stair = {**imp_syn, "phase_fine": true_phi + delta_stair, "delta_phase": delta_stair}
    _, m_stair = implicit_surface_loss(imp_stair, enc_syn, cidx, gt_pts, gt_val, frm, ct)
    assert float(m_stair["imp_mono_loss"].item()) > 0.50, f"Staircase penalty too weak: {m_stair['imp_mono_loss'].item()}"

    # Empty-GT batch returns NaN (not 0.0) for err_n so it never zero-dilutes validation averages
    _, m_empty = implicit_surface_loss(imp_syn, enc_syn, cidx[:0], gt_pts[:0], gt_val[:0], frm[:0], ct)
    assert math.isnan(float(m_empty["err_n"].item()))

    # decode_windings explicitly raises NotImplementedError on implicit_phase models
    try:
        m_v8.decode_windings(enc, cidx, torch.full((1, 3), 16.0), frm)
        assert False, "Expected NotImplementedError"
    except NotImplementedError:
        pass

    # trilinear_upsample_3d preserves FP32 phase accuracy under BF16 CUDA autocast (no staircase quantization)
    if torch.cuda.is_available():
        from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d
        ph_hi = (torch.linspace(20.0, 45.0, 16, device="cuda", dtype=torch.float32)[None, None, None, None, :]
                 .expand(1, 1, 16, 16, 16).contiguous())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            up_eager = trilinear_upsample_3d(ph_hi, (32, 32, 32))
        assert up_eager.dtype == torch.float32
        ref_up = torch.nn.functional.interpolate(ph_hi, size=(32, 32, 32), mode="trilinear", align_corners=False)
        assert float((up_eager - ref_up).abs().max().item()) < 1e-4

    # 5) evaluate_implicit_cube (incl. uncheatable 1D ray-root err_true) & _save_implicit_cube_figure
    ext_m = evaluate_implicit_cube(imp_syn, enc_syn, [gt_pts[0]], [gt_val[0]], batch_idx=0)
    assert ext_m["cube_windings"] >= 2.0 and math.isfinite(ext_m["gt_recall"])
    assert abs(ext_m["err_true"] - 2.0) < 0.08, f"Expected true ray-root distance ~2.0, got {ext_m['err_true']}"

    # 5b) 1-voxel band_p centerline NMS + band_centerline_integer_loss + tangential fragment guard
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
        band_centerline_integer_loss,
        extract_band_centerline_mask,
        winding_count_and_teacher_loss,
    )
    n_x_3d = torch.zeros((1, 3, D, D, D))
    n_x_3d[:, 2] = 1.0  # normal along +X
    pk_m = extract_band_centerline_mask(band_p, n_x_3d, ct, band_thresh=0.55)
    assert bool(pk_m[0, 16, 16, 16].item()) and not bool(pk_m[0, 16, 16, 15].item())
    l_bi0, _ = band_centerline_integer_loss(true_phi, band_p, n_x_3d, ct)
    l_bi_sh, _ = band_centerline_integer_loss(true_phi + 0.25, band_p, n_x_3d, ct)
    assert float(l_bi0.item()) < 1e-4 and float(l_bi_sh.item()) > 0.45

    # Tangential same-wrap fragments (separated along Y, normal along X) are NOT pushed apart
    ph_flat = torch.zeros((1, 1, D, D, D), requires_grad=True)
    pts_tan = torch.tensor([[[16.0, 8.0, 16.0]] * 6 + [[16.0, 20.0, 16.0]] * 6])
    sid_tan = torch.tensor([[0] * 6 + [1] * 6], dtype=torch.long)
    val_tan = torch.ones((1, 12), dtype=torch.bool)
    l_tan_wc, _ = winding_count_and_teacher_loss(
        ph_flat, None, None, ct, pts_tan, sid_tan, val_tan, normal_zyx_det=n_x_3d, dense_weight=0.0
    )
    assert float(l_tan_wc.item()) < 1e-4, f"Tangential fragments pushed apart: {l_tan_wc.item()}"
    # Stacked wraps (separated along normal X) ARE pushed apart
    pts_stk = torch.tensor([[[16.0, 16.0, 10.0]] * 6 + [[16.0, 16.0, 20.0]] * 6])
    l_stk_wc, _ = winding_count_and_teacher_loss(
        ph_flat, None, None, ct, pts_stk, sid_tan, val_tan, normal_zyx_det=n_x_3d, dense_weight=0.0
    )
    assert float(l_stk_wc.item()) > 0.4

    # 5c) FP32 phase_head output under CUDA BF16 autocast (no BF16 quantization)
    if torch.cuda.is_available():
        m_fp = m_v8.to("cuda")
        ct_cu = ct.to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            w_cu = m_fp.winding.forward_with_features(ct_cu, allow_grad=False)
        assert w_cu["phase_half"].dtype == torch.float32 and w_cu["phase"].dtype == torch.float32
        assert bool((w_cu["phase_half"] != w_cu["phase_half"].bfloat16().float()).any().item())
        m_v8.to("cpu")

    fig_path = tmp_path / "val_v8_test.png"
    _save_implicit_cube_figure(
        fig_path,
        ct[0].numpy(),
        {**enc, "band_p": band_p},
        imp_syn,
        [gt_pts[0].numpy()],
        [gt_val[0].numpy()],
        "v8 test",
    )
    assert fig_path.is_file() and fig_path.stat().st_size > 5000
    renders_path = tmp_path / "val_v8_test_renders.png"
    assert renders_path.is_file() and renders_path.stat().st_size > 5000

    # 6) _JointDDPModule forward + backward runs cleanly with implicit_phase, and detach_physical_heads_for_surface
    # strictly blocks implicit_surface_loss gradients from leaking into winding.phase_head
    m_v8_det = AtlasSurfaceModel(
        winding_ckpt=None,
        coarse_grid=5,
        fine_grid=9,
        spacing=4.0,
        winding_head_mode="half_res_fuse",
        token_refine_dilations=(),
        surface_decoder_mode="implicit_phase",
        detach_physical_heads_for_surface=True,
        implicit_phase_cap=0.45,
        pretrained_atlas=False,
        freeze_encoder=False,
    )
    m_v8_det.zero_grad(set_to_none=True)
    enc_det = m_v8_det.encode_cube(ct)
    imp_det = m_v8_det.refine_implicit_phase(enc_det)
    l_det, _ = implicit_surface_loss(imp_det, enc_det, cidx, gt_pts, gt_val, frm, ct)
    l_det.backward()
    g_wind = max((float(p.grad.abs().max().item()) for p in m_v8_det.winding.parameters() if p.grad is not None), default=0.0)
    assert g_wind == 0.0, f"implicit_surface_loss leaked grad={g_wind} into winding encoder"
    assert any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for p in m_v8_det.implicit_phase_refiner.parameters()
    )

    m_v8.zero_grad(set_to_none=True)
    ddp_mod = _JointDDPModule(m_v8)
    batch_fake = {
        "ct": ct,
        "target_band": torch.full((1, 32, 32, 32), 20, dtype=torch.uint8),
        "code": torch.ones((1, 32, 32, 32), dtype=torch.uint8),
        "target_normal": torch.zeros((1, 3, 32, 32, 32), dtype=torch.float32),
        "pts_zyx": torch.rand((1, 16, 3)) * 20.0 + 6.0,
        "pts_sid": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "pts_wrap_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "pts_valid": torch.ones((1, 16), dtype=torch.bool),
        "cube_idx": cidx,
        "anchor_zyx": torch.tensor([[16.0, 16.0, 16.0]]),
        "frame_zyx": frm,
        "gt_pts_33": gt_pts,
        "gt_valid_33": gt_val,
        "scroll": ("S1",),
    }
    loss_j, m_j = ddp_mod(batch_fake, torch.device("cpu"), cfg, "joint")
    assert torch.isfinite(loss_j) and "imp_mono_loss" in m_j and "err_n" in m_j
    loss_j.backward()
    assert any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for p in m_v8.implicit_phase_refiner.parameters()
    )

    # 7) Warm-start v8 winding encoder from a v7 (tps_stack3d) checkpoint & auto-load v8 in patch_grow
    m_v7 = AtlasSurfaceModel(
        winding_ckpt=None,
        coarse_grid=5,
        fine_grid=9,
        spacing=4.0,
        winding_head_mode="half_res_fuse",
        token_refine_dilations=(),
        surface_decoder_mode="tps_stack3d",
        stack3d_channels=(16, 24, 32),
        pretrained_atlas=False,
        freeze_encoder=True,
    )
    v7_ckpt = tmp_path / "v7_ckpt.pt"
    torch.save({"step": 15000, "model": m_v7.state_dict(), "cfg": {"winding_head_mode": "half_res_fuse"}}, v7_ckpt)
    m_v8_ws = AtlasSurfaceModel(
        winding_ckpt=v7_ckpt,
        coarse_grid=5,
        fine_grid=9,
        spacing=4.0,
        winding_head_mode="half_res_fuse",
        token_refine_dilations=(),
        surface_decoder_mode="implicit_phase",
        pretrained_atlas=False,
        freeze_encoder=False,
    )
    assert torch.allclose(m_v8_ws.winding.phase_head[0].weight, m_v7.winding.phase_head[0].weight)

    v8_ckpt = tmp_path / "v8_ckpt.pt"
    torch.save(
        {
            "step": 100,
            "model": m_v8.state_dict(),
            "cfg": {"winding_head_mode": "half_res_fuse", "implicit_phase_cap": 0.45},
        },
        v8_ckpt,
    )
    loaded_v8 = load_surface_model(v8_ckpt, torch.device("cpu"), use_ema=False)
    assert loaded_v8.surface_decoder_mode == "implicit_phase"
    assert loaded_v8.implicit_phase_refiner is not None




