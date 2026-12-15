"""Unit tests for AtlasSurfaceModel multi-patch growth and overlap-aligned blending."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from vc_reader import tifxyz
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel
from vesuvius.neural_tracing.winding_models.atlas_surface.patch_grow import (
    GrowConfig,
    GrowResult,
    _SelfOverlapIndex,
    _bilinear_eval_and_jac,
    _bilinear_sample_2d,
    align_frame_to_normal,
    align_patch_uv_to_overlap,
    filter_patch_local_geometry,
    fit_local_frame_from_grid,
    keep_connected_component,
    load_surface_model,
    make_blend_window,
    untangle_tangential_pinwheels,
)


def test_blend_window_properties():
    w = make_blend_window(33, power=2.0, border_cells=1)
    assert w.shape == (33, 33)
    assert abs(float(w[16, 16]) - 1.0) < 1e-6
    assert float(w[0, :].max()) < 1e-12
    assert float(w[-1, :].max()) < 1e-12
    assert float(w[:, 0].max()) < 1e-12
    assert float(w[:, -1].max()) < 1e-12
    assert np.allclose(w, w.T, atol=1e-6)


def test_fit_local_frame_on_cylinder():
    # Cylinder of radius R=200 around Z axis; r -> circumferential, c -> axial Z
    R = 200.0
    spacing = 4.0
    G = 41
    half = (G - 1) // 2
    rr, cc = np.meshgrid(np.arange(G) - half, np.arange(G) - half, indexing="ij")
    theta = rr * spacing / R
    z = 100.0 + cc * spacing
    y = R * np.sin(theta)
    x = R * np.cos(theta)
    pts = np.stack([z, y, x], axis=-1).astype(np.float32)
    valid = np.ones((G, G), dtype=bool)
    weights = np.ones((G, G), dtype=np.float64)

    res = fit_local_frame_from_grid(pts, valid, weights, (half + 8, half - 4), radius=5)
    assert res is not None
    anc, fr = res
    assert np.allclose(anc, pts[half + 8, half - 4], atol=1e-4)
    # Orthonormal right-handed frame
    assert np.allclose(fr @ fr.T, np.eye(3), atol=1e-5)
    assert abs(float(np.linalg.det(fr)) - 1.0) < 1e-5
    # Normal should match radial direction at theta = 8 * 4 / 200
    th0 = 8 * spacing / R
    expected_n = np.array([0.0, math.sin(th0), math.cos(th0)], dtype=np.float32)
    assert abs(float(np.dot(fr[2], expected_n))) > 0.999


def test_align_patch_uv_recovers_tangential_shift():
    G = 33
    spacing = 4.0
    R = 160.0
    ii, jj = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")

    def make_cyl(u_grid: np.ndarray, v_grid: np.ndarray) -> np.ndarray:
        th = (u_grid - 16.0) * spacing / R
        z = (v_grid - 16.0) * spacing
        y = R * np.sin(th)
        x = R * (np.cos(th) - 1.0)
        return np.stack([z, y, x], axis=-1).astype(np.float32)

    pts_cur = make_cyl(ii, jj)
    # Simulate a predicted patch shifted tangentially by (+0.75, -0.6) cells with 3% scale drift
    pts_new = make_cyl(ii * 0.97 + 0.75 + 0.48, jj * 1.02 - 0.60 - 0.32)
    valid_new = np.ones((G, G), dtype=bool)
    valid_cur = np.zeros((G, G), dtype=bool)
    valid_cur[:, :21] = True  # 64% overlap on left side

    before_err = float(np.linalg.norm(pts_new[valid_cur] - pts_cur[valid_cur], axis=-1).mean())
    warped_pts, warped_valid, _, shift_mag = align_patch_uv_to_overlap(
        pts_new, valid_new, pts_cur, valid_cur, n_iters=6, ridge=1.0
    )
    both = valid_cur & warped_valid
    after_err = float(np.linalg.norm(warped_pts[both] - pts_cur[both], axis=-1).mean())
    assert shift_mag > 0.3
    assert after_err < 0.25 * before_err
    assert after_err < 0.35


def test_grow_result_to_tifxyz_roundtrip(tmp_path: Path):
    pts = np.zeros((20, 20, 3), dtype=np.float32)
    val = np.zeros((20, 20), dtype=bool)
    for r in range(5, 15):
        for c in range(6, 16):
            pts[r, c] = [100.0 + c * 4.0, 200.0 + r * 4.0, 300.0]
            val[r, c] = True
    res = GrowResult(
        pts_zyx=pts,
        valid=val,
        weights=val.astype(np.float32),
        cover_count=val.astype(np.int32),
        seed_rc=(10, 10),
        spacing=4.0,
    )
    surf = res.to_tifxyz(uuid="unit_test_grow", scale_mult=4.0)
    assert surf.shape == (10, 10)
    assert np.allclose(surf.scale, (1.0 / 16.0, 1.0 / 16.0))
    out_dir = tmp_path / "grown_surf"
    tifxyz.write(out_dir, surf, overwrite=True)
    loaded = tifxyz.read(out_dir)
    assert loaded.shape == (10, 10)
    assert bool(loaded.valid.all())
    # Check XYZ order and scale_mult=4.0
    assert np.allclose(loaded.xyz[0, 0], [300.0 * 4.0, (200.0 + 5 * 4.0) * 4.0, (100.0 + 6 * 4.0) * 4.0], atol=1e-2)


def test_self_overlap_index_detects_nonlocal_loop_closure_only():
    idx = _SelfOverlapIndex(merge_every=2)
    # Build a flat sheet along r=0..19, c=0..19 (spacing=4 vx)
    rr, cc = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    pts = np.stack([np.zeros_like(rr), rr * 4.0, cc * 4.0], axis=-1).reshape(-1, 3).astype(np.float32)
    rc = np.stack([rr, cc], axis=-1).reshape(-1, 2).astype(np.int32)
    nrm = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
    idx.add_vertices(pts, rc, nrm)

    # Query 1: local continuation at grid (18, 10) right next to existing (18, 10) -> MUST NOT trigger
    q_local_pts = np.array([[0.5, 18 * 4.0, 10 * 4.0]], dtype=np.float32)
    q_local_rc = np.array([[18, 10]], dtype=np.int32)
    q_local_n = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    hit, hit_w, _, _, _ = idx.query_nonlocal_collisions(
        q_local_pts, q_local_rc, q_local_n, dist_thresh_vx=6.5, min_grid_dist=10.0
    )
    assert not bool(hit[0])
    assert not bool(hit_w[0])

    # Query 2: loop-closure wrap-around where grid (50, 10) lands at exact same 3D pos as (10, 10)!
    q_loop_pts = np.array([[1.0, 10 * 4.0, 10 * 4.0], [100.0, 200.0, 200.0]], dtype=np.float32)
    q_loop_rc = np.array([[50, 10], [50, 11]], dtype=np.int32)
    q_loop_n = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    hit2, hit_w2, min_d3, min_gd, mean_ncos = idx.query_nonlocal_collisions(
        q_loop_pts, q_loop_rc, q_loop_n, dist_thresh_vx=6.5, min_grid_dist=10.0
    )
    assert bool(hit2[0]) is True
    assert bool(hit2[1]) is False
    assert abs(min_d3 - 1.0) < 1e-4
    assert min_gd >= 30.0
    assert abs(mean_ncos - 1.0) < 1e-4

    # Query 3: two-wrap normal stacking (10 vx directly above (10, 10) at nearby grid (15, 10)!)
    q_wrap_pts = np.array([[10.0, 10 * 4.0 + 1.0, 10 * 4.0], [0.0, 22 * 4.0, 10 * 4.0]], dtype=np.float32)
    q_wrap_rc = np.array([[15, 10], [22, 10]], dtype=np.int32)
    q_wrap_n = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    hit_s3, hit_w3, _, _, _ = idx.query_nonlocal_collisions(
        q_wrap_pts, q_wrap_rc, q_wrap_n, dist_thresh_vx=6.5, min_grid_dist=10.0, check_two_wrap=True
    )
    assert bool(hit_s3[0]) is False
    assert bool(hit_w3[0]) is True
    assert bool(hit_w3[1]) is False


def test_keep_connected_component_blocks_crack_island():
    valid = np.zeros((15, 15), dtype=bool)
    valid[1:6, 1:14] = True    # Island A (anchored)
    valid[9:14, 1:14] = True   # Island B (across a 3-cell crack)
    ov = np.zeros((15, 15), dtype=bool)
    ov[2:5, 2:10] = True
    kept = keep_connected_component(valid, ov, (7, 7))
    assert bool(kept[3, 5]) is True
    assert bool(kept[11, 5]) is False


def test_filter_patch_local_geometry_drops_folded_quads():
    G = 9
    rr, cc = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")
    pts = np.stack([np.zeros_like(rr), rr * 4.0, cc * 4.0], axis=-1)
    # Normal is cross([0,4,0], [0,0,4]) = [+16, 0, 0] -> +Z
    frame_n = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    valid = np.ones((G, G), dtype=bool)
    # Fold the last row backward so its quads invert!
    pts[-1, :, 1] = (G - 4) * 4.0
    clean = filter_patch_local_geometry(pts, valid, frame_n, max_edge=8.0, min_edge=1.2)
    assert bool(clean[2, 2]) is True
    assert bool(clean[-1, 4]) is False


def test_filter_local_geometry_cuts_wrap_ramp_and_air_gap():
    G = 11
    rr, cc = np.meshgrid(np.arange(G, dtype=np.float32), np.arange(G, dtype=np.float32), indexing="ij")
    pts = np.stack([np.zeros_like(rr), rr * 4.0, cc * 4.0], axis=-1)
    # Create a 1-wrap ramp at rows 5->6 (jumps +10 vx in normal Z across 2 rows -> ~51 deg ramp!)
    pts[6:, :, 0] = 10.0
    pts[5, :, 0] = 5.0
    frame_n = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    enc_n = np.tile(frame_n[None, None, :], (G, G, 1))
    valid = np.ones((G, G), dtype=bool)
    quad_bp = np.full((G - 1, G - 1), 0.85, dtype=np.float32)
    quad_bp[4:6, :] = 0.05  # air gap between wraps

    clean = filter_patch_local_geometry(
        pts, valid, frame_n,
        enc_normals_zyx=enc_n, min_enc_normal_cos=0.62, max_edge_normal_slope=0.50,
        quad_band_p=quad_bp, min_quad_band_p=0.15,
    )
    # Row 5 (on the ramp) must be cut, cleanly separating rows 0..4 from rows 6..10!
    assert bool(clean[2, 5]) is True
    assert bool(clean[5, 5]) is False
    ov = np.zeros((G, G), dtype=bool)
    ov[:4, :] = True
    anchored = keep_connected_component(clean, ov, (2, 5))
    assert bool(anchored[2, 5]) is True
    assert bool(anchored[8, 5]) is False  # second wrap completely severed!


def test_load_surface_model_supports_192_cfg_and_ema(tmp_path: Path):
    cfg = {
        "side": 192,
        "coarse_grid": 25,
        "fine_grid": 49,
        "spacing": 4.0,
        "surface_dim": 384,
        "surface_heads": 12,
        "surface_layers": 6,
        "refine_channels": 160,
        "refine_dilations": [1, 2, 4, 1],
        "refine_radii": [
            [-16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0],
            [-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0],
        ],
        "refine_caps": [24.0, 8.0],
    }
    ref = AtlasSurfaceModel(
        winding_ckpt=None,
        dim=384,
        heads=12,
        num_layers=6,
        coarse_grid=25,
        fine_grid=49,
        spacing=4.0,
        refine_channels=160,
        refine_dilations=(1, 2, 4, 1),
        refine_radii=tuple(tuple(r) for r in cfg["refine_radii"]),
        refine_caps=(24.0, 8.0),
        freeze_encoder=True,
        pretrained_atlas=False,
    )
    ema_uv = torch.full_like(ref.uv_query, 0.123)
    ckpt_path = tmp_path / "dummy_192.pt"
    torch.save(
        {
            "step": 3500,
            "cfg": cfg,
            "model": ref.state_dict(),
            "ema": {"_orig_mod.uv_query": ema_uv},
        },
        ckpt_path,
    )
    loaded = load_surface_model(ckpt_path, device="cpu", use_ema=True, compile_encoder=False)
    assert loaded.cube_side == 192
    assert loaded.dim == 384
    assert loaded.coarse_grid == 25
    assert loaded.fine_grid == 49
    assert len(loaded.blocks) == 6
    assert loaded.blocks[0].heads == 12
    assert loaded.refine_caps == (24.0, 8.0)
    assert torch.allclose(loaded.uv_query, ema_uv)


def test_align_frame_to_normal_preserves_orthonormality_and_respects_cap():
    fr = np.eye(3, dtype=np.float32)  # tu=[1,0,0], tv=[0,1,0], n=[0,0,1]
    # 20-deg tilt toward +X with flipped sign (-target) should sign-align and blend smoothly
    ang = math.radians(20.0)
    target = -np.array([math.sin(ang), 0.0, math.cos(ang)], dtype=np.float32)
    aligned = align_frame_to_normal(fr, target, blend=0.5, max_deg=45.0)
    assert np.allclose(aligned @ aligned.T, np.eye(3), atol=1e-5)
    assert abs(float(np.linalg.det(aligned)) - 1.0) < 1e-5
    # Normal should move ~10 deg toward +X, tv=[0,1,0] stays untouched
    moved_deg = math.degrees(math.acos(float(np.clip(np.dot(aligned[2], fr[2]), -1.0, 1.0))))
    assert 9.5 <= moved_deg <= 10.5
    assert np.allclose(aligned[1], fr[1], atol=1e-5)
    # 70-deg tilt exceeds max_deg=45 -> frame must remain unchanged
    ang_big = math.radians(70.0)
    big_t = np.array([math.sin(ang_big), 0.0, math.cos(ang_big)], dtype=np.float32)
    unchanged = align_frame_to_normal(fr, big_t, blend=0.65, max_deg=45.0)
    assert np.allclose(unchanged, fr, atol=1e-6)


def test_self_overlap_index_returns_wrap_ref_pts():
    idx = _SelfOverlapIndex(merge_every=2)
    rr, cc = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    pts = np.stack([np.zeros_like(rr), rr * 5.0, cc * 5.0], axis=-1).reshape(-1, 3).astype(np.float32)
    rc = np.stack([rr, cc], axis=-1).reshape(-1, 2).astype(np.int32)
    nrm = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(pts), 1))
    idx.add_vertices(pts, rc, nrm)

    q_pts = np.array([[9.0, 6 * 5.0, 6 * 5.0]], dtype=np.float32)
    q_rc = np.array([[9, 6]], dtype=np.int32)
    q_n = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    hit_s, hit_w, _, _, _, ref_pts = idx.query_nonlocal_collisions(
        q_pts, q_rc, q_n, dist_thresh_vx=6.5, min_grid_dist=8.0,
        check_two_wrap=True, two_wrap_min_grid_dist=2.0, spacing=5.0,
        return_wrap_ref_pts=True,
    )
    assert not bool(hit_s[0])
    assert bool(hit_w[0])
    assert np.allclose(ref_pts[0], [0.0, 30.0, 30.0], atol=1e-4)


def test_untangle_tangential_pinwheels_preserves_cylinder_and_removes_shear():
    G = 25
    R = 120.0
    spacing = 5.0
    half = (G - 1) / 2.0
    ii, jj = np.meshgrid(np.arange(G, dtype=np.float64) - half, np.arange(G, dtype=np.float64) - half, indexing="ij")
    # Inject a strong radial + swirl pinwheel distortion at the center on a curved cylinder
    r2 = ii * ii + jj * jj
    w = np.exp(-r2 / 8.0)
    ang_swirl = 0.75 * w
    u_d = ii * np.cos(ang_swirl) - jj * np.sin(ang_swirl) - 0.55 * w * ii
    v_d = ii * np.sin(ang_swirl) + jj * np.cos(ang_swirl) - 0.55 * w * jj
    theta = u_d * spacing / R
    z = v_d * spacing
    y = R * np.sin(theta)
    x = R * np.cos(theta)
    pts = np.stack([z, y, x], axis=-1).astype(np.float32)
    valid = np.ones((G, G), dtype=bool)

    def max_shear(p):
        er = p[1:, :-1] - p[:-1, :-1]
        ec = p[:-1, 1:] - p[:-1, :-1]
        c = np.abs((er * ec).sum(axis=-1)) / np.maximum(np.linalg.norm(er, axis=-1) * np.linalg.norm(ec, axis=-1), 1e-6)
        return float(c.max())

    before_sh = max_shear(pts)
    fixed = untangle_tangential_pinwheels(pts, valid, n_iters=20, alpha=0.5, project_every=3)
    after_sh = max_shear(fixed)
    # Radius on cylinder must stay tightly preserved (zero normal shrinkage!)
    rad_err = np.abs(np.hypot(fixed[..., 1], fixed[..., 2]) - R)
    assert before_sh > 0.45
    assert after_sh < 0.35 * before_sh
    assert float(rad_err.max()) < 0.25


def test_rectangular_canvas_bilinear_no_oob_or_right_half_truncation():
    """Verify non-square (H != W) bilinear sampling neither raises IndexError (W < H) nor truncates columns (W > H)."""
    spacing = 5.0

    # Case A: wide rectangular canvas (W > H: 15 x 33) — previously clamped v <= H - 1 and collapsed columns 15..31
    rr_w, cc_w = np.meshgrid(np.arange(15, dtype=np.float32), np.arange(33, dtype=np.float32), indexing="ij")
    pts_wide = np.stack([rr_w * spacing, cc_w * spacing, np.zeros_like(rr_w)], axis=-1)
    val_wide = np.ones((15, 33), dtype=bool)
    out_wide = untangle_tangential_pinwheels(pts_wide, val_wide, n_iters=6, project_every=2)
    assert out_wide.shape == (15, 33, 3)
    assert np.allclose(out_wide[:, 15:, 1], pts_wide[:, 15:, 1], atol=1e-3)
    assert np.allclose(out_wide, pts_wide, atol=1e-3)
    sample_wide = _bilinear_sample_2d(pts_wide[..., 1], np.array([7.0]), np.array([25.0]))
    assert np.allclose(sample_wide, [25.0 * spacing], atol=1e-3)

    # Case B: tall rectangular canvas (W < H: 31 x 15) — previously clamped v to H - 1.0001 and raised IndexError
    rr_t, cc_t = np.meshgrid(np.arange(31, dtype=np.float32), np.arange(15, dtype=np.float32), indexing="ij")
    pts_tall = np.stack([rr_t * spacing, cc_t * spacing, np.zeros_like(rr_t)], axis=-1)
    val_tall = np.ones((31, 15), dtype=bool)
    u_q = np.array([15.0, 15.0], dtype=np.float64)
    v_q = np.array([20.0, 35.0], dtype=np.float64)
    val_q, du_q, dv_q = _bilinear_eval_and_jac(pts_tall.astype(np.float64), u_q, v_q)
    assert np.allclose(val_q, pts_tall[15, 14][None, :], atol=1e-3)
    assert np.allclose(du_q, [[spacing, 0.0, 0.0], [spacing, 0.0, 0.0]], atol=1e-3)
    assert np.allclose(dv_q, [[0.0, spacing, 0.0], [0.0, spacing, 0.0]], atol=1e-3)
    sample_tall = _bilinear_sample_2d(pts_tall[..., 1], u_q, v_q)
    assert np.allclose(sample_tall, [pts_tall[15, 14, 1], pts_tall[15, 14, 1]], atol=1e-3)
    out_tall = untangle_tangential_pinwheels(pts_tall, val_tall, n_iters=6, project_every=2)
    assert out_tall.shape == (31, 15, 3)
    assert np.allclose(out_tall, pts_tall, atol=1e-3)
