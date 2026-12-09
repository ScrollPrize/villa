"""Unit tests for atlas_winding losses, 3D augmentation equivariance, and query_pair."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import _apply_3d_aug
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
    contrastive_embedding_loss,
    isophase_and_stability_loss,
    shifted_crop_consistency_loss,
    winding_count_and_teacher_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.model import query_pair


def _make_planar_sheets(side: int = 32):
    """Two exact parallel planar sheets at x=8 (sid=0) and x=24 (sid=1) with normal=(1,0,0)."""
    z = torch.arange(side, dtype=torch.float32)
    y = torch.arange(side, dtype=torch.float32)
    x = torch.arange(side, dtype=torch.float32)
    # Exact phase: 1 winding every 8 voxels along x -> sheet 0 at phi=1.0, sheet 1 at phi=3.0 (delta=2)
    phase = (x[None, None, None, None, :] / 8.0).expand(1, 1, side, side, side).clone()

    # Sample 32 points per sheet spread across full y, z extent
    yy, zz = torch.meshgrid(torch.linspace(4, side - 5, 6), torch.linspace(4, side - 5, 6), indexing="ij")
    pts0 = torch.stack((zz.reshape(-1), yy.reshape(-1), torch.full((36,), 8.0)), dim=-1)
    pts1 = torch.stack((zz.reshape(-1), yy.reshape(-1), torch.full((36,), 24.0)), dim=-1)
    pts_zyx = torch.cat((pts0, pts1), dim=0)[None]  # (1, 72, 3)
    pts_sid = torch.cat((torch.zeros(36, dtype=torch.long), torch.ones(36, dtype=torch.long)))[None]
    pts_valid = torch.ones((1, 72), dtype=torch.bool)

    normal = torch.zeros((1, 3, side, side, side), dtype=torch.int8)
    normal[:, 0, :, :, 7:10] = 127   # nx = +1 on sheet 0
    normal[:, 0, :, :, 23:26] = 127  # nx = +1 on sheet 1
    return phase, pts_zyx, pts_sid, pts_valid, normal


def test_isophase_and_drift_zero_on_planar_and_nonzero_on_drift():
    phase, pts_zyx, pts_sid, pts_valid, normal = _make_planar_sheets(32)
    loss0, m0 = isophase_and_stability_loss(phase, pts_zyx, pts_sid, pts_valid, normal)
    assert float(loss0.item()) < 1e-4, f"Expected ~0 loss on exact planar field, got {loss0.item()}"
    assert float(m0["wrap_dist_drift"].item()) < 1e-4

    # Introduce spatial drift across y on sheet 1 -> wrap distance changes from one end of crop to the other!
    yy = torch.linspace(0.0, 1.5, 32)[None, None, None, :, None]
    drifted = phase + yy * (torch.arange(32)[None, None, None, None, :] > 16).float()
    drifted.requires_grad_(True)
    loss1, m1 = isophase_and_stability_loss(drifted, pts_zyx, pts_sid, pts_valid, normal)
    loss1.backward()
    assert float(m1["wrap_dist_drift"].item()) > 0.5
    assert float(loss1.item()) > 0.1
    assert drifted.grad is not None and torch.isfinite(drifted.grad).all()


def test_contrastive_embedding_separates_sheets():
    _, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    # Perfect orthogonal sheet embeddings -> same_cos = 1, adj_cos = 0
    emb = torch.zeros((1, 8, 32, 32, 32), dtype=torch.float32)
    emb[:, 0, :, :, :16] = 1.0
    emb[:, 1, :, :, 16:] = 1.0
    loss_good, m_good = contrastive_embedding_loss(emb, pts_zyx, pts_sid, pts_valid)
    assert float(m_good["same_cos"].item()) > 0.99
    assert float(m_good["adj_cos"].item()) < 0.01

    # Collapsed constant embedding -> high loss & finite gradients
    emb_bad = torch.randn((1, 8, 32, 32, 32), requires_grad=True)
    loss_bad, _ = contrastive_embedding_loss(emb_bad, pts_zyx, pts_sid, pts_valid)
    loss_bad.backward()
    assert float(loss_bad.item()) > float(loss_good.item())
    assert emb_bad.grad is not None and torch.isfinite(emb_bad.grad).all()


def test_winding_count_sign_and_shift_invariant():
    phase, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    ct = torch.full((1, 32, 32, 32), 120, dtype=torch.uint8)
    # Put one intervening recto band peak at x=16 so k_band = 1 + 1 = 2 matches delta_t = 2!
    band_prob = torch.zeros((1, 32, 32, 32), dtype=torch.float32)
    band_prob[:, :, :, 15:18] = 0.9

    # Flipped sign and shifted offset: -phase + 17.3 should have ~0 loss against +phase teacher!
    pred_flipped = (-phase + 17.3).requires_grad_(True)
    loss, m = winding_count_and_teacher_loss(
        pred_flipped, phase[:, 0], band_prob, ct, pts_zyx, pts_sid, pts_valid
    )
    loss.backward()
    assert float(m["certified_frac"].item()) == 1.0
    assert float(m["pair_mae_cert"].item()) < 1e-4
    assert float(loss.item()) < 1e-4
    assert pred_flipped.grad is not None and torch.isfinite(pred_flipped.grad).all()


def test_shifted_crop_consistency_exact():
    side = 32
    x = torch.arange(side, dtype=torch.float32)
    y = torch.arange(side, dtype=torch.float32)
    z = torch.arange(side, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    phase_a = (0.12 * xx + 0.03 * yy - 0.02 * zz)[None, None]
    shift = (4, -6, 8)
    # Crop B origin is origin_A + shift, so voxel (zb, yb, xb) in B equals (zb+sz, yb+sy, xb+sx) in A
    phase_b = -(0.12 * (xx + shift[2]) + 0.03 * (yy + shift[1]) - 0.02 * (zz + shift[0]))[None, None] + 5.5

    # Orthogonal rotation of embeddings between A and B preserves pairwise cosine similarity!
    torch.manual_seed(0)
    raw = torch.randn(1, 8, side + 16, side + 16, side + 16)
    emb_a = F.normalize(raw[:, :, 8 : 8 + side, 8 : 8 + side, 8 : 8 + side], dim=1)
    emb_b = F.normalize(
        raw[:, :, 8 + shift[0] : 8 + shift[0] + side, 8 + shift[1] : 8 + shift[1] + side, 8 + shift[2] : 8 + shift[2] + side],
        dim=1,
    )
    loss, m = shifted_crop_consistency_loss(
        phase_a, emb_a, phase_b, emb_b,
        torch.tensor([shift]), torch.tensor([True]),
    )
    assert float(loss.item()) < 1e-4, f"Expected ~0 shifted loss, got {loss.item()} ({m})"


def test_3d_aug_normal_and_point_consistency():
    # Place a single marker voxel and normal vector, verify flip+permute moves both identically
    side = 128
    ct = np.zeros((side, side, side), dtype=np.uint8)
    band = np.zeros_like(ct)
    code = np.zeros_like(ct)
    norm = np.zeros((3, side, side, side), dtype=np.int8)
    z0, y0, x0 = 10, 25, 40
    ct[z0, y0, x0] = 200
    # Normal along +X in (x, y, z) channel order
    norm[0, z0, y0, x0] = 127
    pts = np.zeros((4, 3), dtype=np.float32)
    pts[0] = [z0, y0, x0]
    valid = np.array([True, False, False, False])

    ct2, _, _, norm2, pts2, dom2, _, _ = _apply_3d_aug(
        ct, band, code, norm, pts, valid, dominant_axis=2,
        flips=(False, True, True), perm=(2, 0, 1),
    )
    # Check marker voxel matches transformed point
    tz, ty, tx = (int(v) for v in pts2[0])
    assert ct2[tz, ty, tx] == 200
    # Original axis 2 (X) was flipped -> -127, and moved to new axis 0 (Z -> channel 2 in xyz order)
    assert dom2 == 0
    assert norm2[2, tz, ty, tx] == -127


def test_query_pair():
    phase, _, _, _, _ = _make_planar_sheets(32)
    emb = torch.zeros((1, 4, 32, 32, 32))
    emb[:, 0, :, :, :16] = 1.0
    emb[:, 1, :, :, 16:] = 1.0
    out = {"phase": phase, "embedding": emb, "band": torch.zeros_like(phase)}
    q_same = query_pair(out, (10, 10, 8), (20, 20, 8))
    q_diff = query_pair(out, (10, 10, 8), (20, 20, 24))
    assert abs(q_same["same_winding_cos"] - 1.0) < 1e-5
    assert abs(q_same["winding_distance"] - 0.0) < 1e-5
    assert abs(q_diff["same_winding_cos"] - 0.0) < 1e-5
    assert abs(q_diff["winding_distance"] - 2.0) < 1e-5


def test_winding_count_post_handoff_no_external_teacher():
    phase, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    ct = torch.full((1, 32, 32, 32), 120, dtype=torch.uint8)
    band_prob = torch.zeros((1, 32, 32, 32), dtype=torch.float32)
    band_prob[:, :, :, 15:18] = 0.9  # 1 intervening band -> k_band = 2
    pred = (phase * 1.05).requires_grad_(True)  # delta = 2.10, within 0.22 of 2 and agrees with k_band=2
    loss, m = winding_count_and_teacher_loss(
        pred, None, band_prob, ct, pts_zyx, pts_sid, pts_valid, dense_weight=0.0
    )
    loss.backward()
    assert float(m["certified_frac"].item()) == 1.0
    assert float(m["dense_teacher_loss"].item()) == 0.0
    assert float(loss.item()) > 0.0
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_unlabeled_self_supervision_losses_and_delamination_veto():
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import unlabeled_self_supervision_loss
    side = 48
    x = torch.arange(side, dtype=torch.float32)
    # 3 planar sheets at x = 12, 22, 32 (spacing 10 vx -> 1 wrap per 10 vx)
    band_prob = torch.zeros((1, 1, side, side, side), dtype=torch.float32)
    for cx in (12, 22, 32):
        band_prob[:, :, :, :, cx - 1 : cx + 2] = 0.92
    band_logits = torch.logit(band_prob.clamp(1e-3, 1 - 1e-3))
    normal = torch.zeros((1, 3, side, side, side), dtype=torch.float32)
    normal[:, 0] = 1.0  # +X normal
    code = torch.zeros((1, side, side, side), dtype=torch.uint8)  # all unlabeled

    # Case A: distinct orthogonal wrap embeddings -> #1 fires and penalizes 0.8 under-scaled phase!
    emb_diff = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    emb_diff[:, 0, :, :, :17] = 1.0
    emb_diff[:, 1, :, :, 17:27] = 1.0
    emb_diff[:, 2, :, :, 27:] = 1.0
    phase_exact = (x[None, None, None, None, :] / 10.0).expand(1, 1, side, side, side).clone()
    l_exact, m_exact = unlabeled_self_supervision_loss(phase_exact, emb_diff, band_logits, normal, code, n_rays=64)
    assert float(m_exact["unlab_pairs"].item()) > 0
    assert float(m_exact["unlab_step_loss"].item()) < 1e-3
    assert float(m_exact["unlab_tang_loss"].item()) < 1e-3

    phase_under = (x[None, None, None, None, :] * 0.08).expand(1, 1, side, side, side).clone().requires_grad_(True)
    emb_live = emb_diff.clone().requires_grad_(True)
    l_under, m_under = unlabeled_self_supervision_loss(phase_under, emb_live, band_logits, normal, code, n_rays=64)
    l_under.backward()
    assert float(m_under["unlab_step_loss"].item()) > 0.05
    assert phase_under.grad is not None and torch.isfinite(phase_under.grad).all()

    # Case B: DELAMINATION VETO — identical embeddings across sheets -> #1 MUST reject all pairs!
    emb_same = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    emb_same[:, 0] = 1.0
    _, m_delam = unlabeled_self_supervision_loss(phase_under.detach(), emb_same, band_logits, normal, code, n_rays=64)
    assert float(m_delam["unlab_pairs"].item()) == 0.0


def test_post_handoff_targets_k_band_not_rounded_delta():
    """Post-handoff winding loss must pull a compressed 3-wrap gap (2.40) UP to 3.0, not down to 2.0."""
    side = 48
    x = torch.arange(side, dtype=torch.float32)
    # Sheet 0 at x=6, Sheet 1 at x=36; two crisp intervening bands at x=16 and x=26 -> k_band = 3.0
    band_prob = torch.zeros((1, side, side, side), dtype=torch.float32)
    band_prob[:, :, :, 15:18] = 0.92
    band_prob[:, :, :, 25:28] = 0.92
    ct = torch.full((1, side, side, side), 120, dtype=torch.uint8)

    pts = []
    sids = []
    for y_i in range(8, 40, 4):
        for z_i in range(8, 40, 4):
            pts.append([float(z_i), float(y_i), 6.0])
            sids.append(0)
            pts.append([float(z_i), float(y_i), 36.0])
            sids.append(1)
    pts_zyx = torch.tensor(pts, dtype=torch.float32)[None]
    pts_sid = torch.tensor(sids, dtype=torch.long)[None]
    pts_valid = torch.ones((1, len(pts)), dtype=torch.bool)

    # Compressed phase: 2.40 wraps across 30 vx (rounds to 2, but k_band=3!)
    pred = ((x[None, None, None, None, :] - 6.0) * (2.40 / 30.0)).expand(1, 1, side, side, side).clone().requires_grad_(True)
    loss, m = winding_count_and_teacher_loss(
        pred, None, band_prob, ct, pts_zyx, pts_sid, pts_valid, dense_weight=0.0
    )
    loss.backward()
    assert float(m["certified_frac"].item()) == 1.0
    assert abs(float(m["pair_mae_cert"].item()) - 0.60) < 0.05
    # Verify gradient increases delta = phi(x=36) - phi(x=6): grad at x=36 < 0, grad at x=6 > 0
    assert float(pred.grad[:, :, :, :, 36].mean().item()) < 0.0
    assert float(pred.grad[:, :, :, :, 6].mean().item()) > 0.0


def test_unlabeled_tight_4vx_wraps():
    """Unlabeled Delta=1 loss must catch tight 4-vx-spaced wraps cleanly without centroid bleed."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import unlabeled_self_supervision_loss

    side = 48
    x = torch.arange(side, dtype=torch.float32)
    # 5 tight planar sheets at x = 12, 16, 20, 24, 28 (4-vx spacing, moderate peak 0.68, valley 0.15)
    band_prob = torch.full((1, 1, side, side, side), 0.15, dtype=torch.float32)
    for cx in (12, 16, 20, 24, 28):
        band_prob[:, :, :, :, cx] = 0.70
        band_prob[:, :, :, :, cx - 1] = 0.42
        band_prob[:, :, :, :, cx + 1] = 0.42
    band_logits = torch.logit(band_prob.clamp(1e-3, 1 - 1e-3))
    normal = torch.zeros((1, 3, side, side, side), dtype=torch.float32)
    normal[:, 0] = 1.0
    code = torch.zeros((1, side, side, side), dtype=torch.uint8)

    emb = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    bounds = [(0, 14), (14, 18), (18, 22), (22, 26), (26, side)]
    for wi, (x0, x1) in enumerate(bounds):
        emb[:, wi, :, :, x0:x1] = 1.0

    phase_exact = (x[None, None, None, None, :] / 4.0).expand(1, 1, side, side, side).clone()
    _, m_ex = unlabeled_self_supervision_loss(phase_exact, emb, band_logits, normal, code, n_rays=64)
    assert float(m_ex["unlab_pairs"].item()) > 10
    assert float(m_ex["unlab_step_loss"].item()) < 1e-3
    assert abs(float(m_ex["unlab_step_med"].item()) - 1.0) < 0.02

    phase_comp = (x[None, None, None, None, :] * (0.80 / 4.0)).expand(1, 1, side, side, side).clone().requires_grad_(True)
    l_comp, m_comp = unlabeled_self_supervision_loss(phase_comp, emb, band_logits, normal, code, n_rays=64)
    l_comp.backward()
    assert float(m_comp["unlab_step_loss"].item()) > 0.08
    assert phase_comp.grad is not None and torch.isfinite(phase_comp.grad).all()


def test_save_val_figure(tmp_path):
    """3x4 validation diagnostic figure renders cleanly with and without target_normal."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.train import save_val_figure

    side = 32
    ct = np.random.randint(0, 255, size=(side, side, side), dtype=np.uint8)
    x = torch.arange(side, dtype=torch.float32)
    band = torch.full((1, 1, side, side, side), -2.0)
    band[:, :, :, :, 10] = 2.0
    band[:, :, :, :, 20] = 2.0
    normal = torch.zeros((1, 3, side, side, side))
    normal[:, 0] = 1.0
    phase = (x[None, None, None, None, :] / 10.0).expand(1, 1, side, side, side).clone()
    emb = torch.randn((1, 8, side, side, side))
    out = {"band": band, "normal": normal, "phase": phase, "embedding": emb}

    pts_zyx = np.array([[16.0, 16.0, 10.0], [16.0, 16.0, 20.0]], dtype=np.float32)
    pts_sid = np.array([0, 1], dtype=np.int64)
    pts_valid = np.array([True, True], dtype=bool)
    tgt_n = np.zeros((3, side, side, side), dtype=np.int8)
    tgt_n[0, :, :, 10] = 127
    tgt_n[0, :, :, 20] = -127  # sign-invariant match

    p1 = tmp_path / "val_with_gt.png"
    save_val_figure(p1, ct, out, pts_zyx, pts_sid, pts_valid, step=1500, target_normal=tgt_n)
    assert p1.is_file() and p1.stat().st_size > 10_000

    p2 = tmp_path / "val_no_gt.png"
    save_val_figure(p2, ct, out, pts_zyx, pts_sid, pts_valid, step=1500, target_normal=None)
    assert p2.is_file() and p2.stat().st_size > 10_000


def test_phase_ramp_regularization_3vx_touching_vs_staircase():
    """Linear ramps down to 3-vx touching wraps get ~0 penalty; 1-vx staircase cliffs get strong penalty + smoothing grads."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import phase_ramp_regularization_loss

    side = 32
    x = torch.arange(side, dtype=torch.float32)
    ct = torch.full((1, side, side, side), 120, dtype=torch.uint8)
    normal = torch.zeros((1, 3, side, side, side), dtype=torch.float32)
    normal[:, 0] = 1.0  # +X normal
    band_p = torch.full((1, side, side, side), 0.1, dtype=torch.float32)

    # 1. Tight 3-vx touching linear ramp (slope = 1/3 = 0.333 < 1/2.5 = 0.40) -> ZERO slope & linearity penalty
    phi_3vx = (x[None, None, None, None, :] / 3.0).expand(1, 1, side, side, side).clone()
    l_3, m_3 = phase_ramp_regularization_loss(phi_3vx, normal, band_p, ct, min_wrap_vx=2.5)
    assert float(l_3.item()) < 1e-5
    assert float(m_3["ramp_slope_loss"].item()) == 0.0
    assert float(m_3["ramp_steep_frac"].item()) == 0.0

    # 2. Wide 16-vx linear ramp -> ZERO penalty
    phi_16vx = (x[None, None, None, None, :] / 16.0).expand(1, 1, side, side, side).clone()
    l_16, m_16 = phase_ramp_regularization_loss(phi_16vx, normal, band_p, ct, min_wrap_vx=2.5)
    assert float(l_16.item()) < 1e-5

    # 3. Staircase cliff (flat plateau + 1-vx jump of 1.0 wrap every 10 vx) -> strong penalty + finite grads
    stair = torch.floor(x / 10.0)
    phi_stair = stair[None, None, None, None, :].expand(1, 1, side, side, side).clone().requires_grad_(True)
    l_st, m_st = phase_ramp_regularization_loss(phi_stair, normal, band_p, ct, min_wrap_vx=2.5)
    l_st.backward()
    assert float(l_st.item()) > 0.05
    assert float(m_st["ramp_slope_loss"].item()) > 0.01
    assert float(m_st["ramp_lin_loss"].item()) > 0.01
    assert float(m_st["ramp_steep_frac"].item()) > 0.05
    assert phi_stair.grad is not None and torch.isfinite(phi_stair.grad).all()

    # 4. Piecewise-linear bend right on a sheet centerline (band_p=0.95) gets lower penalty than same bend in air
    pw = torch.where(x <= 16.0, x / 3.0, 16.0 / 3.0 + (x - 16.0) / 15.0)
    phi_pw = pw[None, None, None, None, :].expand(1, 1, side, side, side).clone()
    band_sheet = torch.full((1, side, side, side), 0.05, dtype=torch.float32)
    band_sheet[:, :, :, 15:18] = 0.95
    torch.manual_seed(0)
    l_pw_air, _ = phase_ramp_regularization_loss(phi_pw, normal, band_p, ct, min_wrap_vx=2.5, n_samples=20000)
    torch.manual_seed(0)
    l_pw_sheet, _ = phase_ramp_regularization_loss(phi_pw, normal, band_sheet, ct, min_wrap_vx=2.5, n_samples=20000)
    assert float(l_pw_sheet.item()) < float(l_pw_air.item())


def test_intervening_band_peaks_strips_oblique_endpoints():
    """Oblique rays that remain inside sheet A/B's band beyond the 2.5-vx margin must not self-count endpoints."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import _estimate_intervening_band_peaks

    side = 48
    band = torch.zeros((side, side, side), dtype=torch.float32)
    # Thick sheets at x=10 and x=30 (width +-2 vx) so an oblique ray exits sheet A well past 2.5 vx
    band[:, :, 8:13] = 0.9
    band[:, :, 28:33] = 0.9

    # Oblique endpoints: sheet A around y=8..12, x=10; sheet B around y=32..36, x=30
    z = torch.linspace(12.0, 36.0, 16)
    xa = torch.stack([z, torch.full_like(z, 10.0), torch.full_like(z, 10.0)], dim=-1)
    xb = torch.stack([z, torch.full_like(z, 34.0), torch.full_like(z, 30.0)], dim=-1)

    k1, _, std1 = _estimate_intervening_band_peaks(band, xa, xb)
    assert k1 == 1.0 and std1 == 0.0

    # Add a single true intervening sheet at x=20 -> must count exactly k=2.0
    band_mid = band.clone()
    band_mid[:, :, 19:22] = 0.9
    k2, _, std2 = _estimate_intervening_band_peaks(band_mid, xa, xb)
    assert k2 == 2.0 and std2 == 0.0


def test_audit_fixes_tight_stacks_shell_multiview_and_unlabeled():
    """Regression suite for all 4 atlas_winding audit findings."""
    from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import _build_crop_targets
    from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
        _estimate_intervening_band_peaks,
        shifted_crop_consistency_loss,
        unlabeled_self_supervision_loss,
    )

    # 1) Tight 3.0-vx touching stack: _estimate_intervening_band_peaks must count k=1,2,4 EXACTLY (never k-2!)
    side = 48
    x = torch.arange(side, dtype=torch.float32)
    band3 = torch.zeros((side, side, side), dtype=torch.float32)
    for cx in range(6, 42, 3):
        dist = (x - float(cx)).abs()
        band3 = torch.maximum(band3, torch.clamp(1.0 - dist / 1.5, 0.0, 1.0)[None, None, :])
    z = torch.linspace(12.0, 36.0, 16)
    xa = torch.stack([z, torch.full_like(z, 24.0), torch.full_like(z, 12.0)], dim=-1)
    for k_true in (1, 2, 3, 4):
        xb = torch.stack([z, torch.full_like(z, 24.0), torch.full_like(z, 12.0 + 3.0 * k_true)], dim=-1)
        k_est, _, std = _estimate_intervening_band_peaks(band3, xa, xb)
        assert k_est == float(k_true) and std == 0.0, f"k_true={k_true} got k_est={k_est} std={std}"

    # 2) Bright unlabeled neighbor 3.5-4.0 vx from a labeled sheet must stay code=0 (unlabeled), not code=1 neg!
    ct_bright = np.full((32, 32, 32), 160, dtype=np.uint8)
    ct_bright[:, :, 24] = 20  # dark air gap at x=24 (d1=4 from sheet at x=20)
    # Build one labeled sheet plane at x=20 (drawn coords are XYZ + MARGIN=8 -> x=28)
    yy, zz = np.meshgrid(np.arange(8, 40), np.arange(8, 40), indexing="ij")
    pts_s = np.stack([np.full(zz.size, 28, dtype=np.int64), yy.ravel(), zz.ravel()], axis=-1)
    nrms_s = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (zz.size, 1))
    built = _build_crop_targets(ct_bright, [(pts_s, nrms_s)], max_sheets=4, points_per_sheet=32)
    # At x=16 (d1=4, bright=160): must be code=0 (unlabeled)!
    assert int(built["code"][16, 16, 16]) == 0
    # At x=24 (d1=4, dark=20): must still be code=1 (supervised negative in air gap)!
    assert int(built["code"][16, 16, 24]) == 1

    # 3) shifted_crop_consistency_loss with half-res embeddings must give ~0 loss on both + and - shifts!
    full = 48
    half = 24
    # Smooth linear embedding field over global coords so shifted half-res crops match identically
    g_h = torch.linspace(-1.0, 1.0, half)
    zz_h, yy_h, xx_h = torch.meshgrid(g_h, g_h, g_h, indexing="ij")
    for sh in ([8, 8, 8], [-8, -8, -8]):
        sh_f = torch.tensor([sh], dtype=torch.long)
        # Build full-res linear phase and half-res linear embedding shifted by exact shift/2
        ph_a = torch.arange(full, dtype=torch.float32)[None, None, None, None, :].expand(1, 1, full, full, full).clone()
        ph_b = (torch.arange(full, dtype=torch.float32) + float(sh[2]))[None, None, None, None, :].expand(1, 1, full, full, full).clone()
        em_a = torch.stack([zz_h, yy_h, xx_h, torch.ones_like(xx_h)], dim=0)[None]
        d_norm = float(sh[0]) / float(full) * 2.0
        em_b = torch.stack([zz_h + d_norm, yy_h + d_norm, xx_h + d_norm, torch.ones_like(xx_h)], dim=0)[None]
        loss_mv, m_mv = shifted_crop_consistency_loss(ph_a, em_a, ph_b, em_b, sh_f, torch.tensor([True]))
        assert float(m_mv["mv_sim_loss"].item()) < 1e-3, f"shift={sh} mv_sim_loss={m_mv['mv_sim_loss'].item()}"

    # 4) unlabeled_self_supervision_loss on 3-vx touching stack AND faint 0.55 intervening sheets must NEVER compress phase!
    phi3 = (x / 3.0)[None, None, None, None, :].expand(1, 1, side, side, side).clone()
    nrm_x = torch.zeros((1, 3, side, side, side), dtype=torch.float32)
    nrm_x[:, 0] = 1.0  # normal along +X
    emb3 = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    for k_i, cx in enumerate(range(6, 42, 3)):
        emb3[:, k_i % 8, :, :, max(0, cx - 1) : min(side, cx + 2)] = 1.0
    code_z = torch.zeros((1, side, side, side), dtype=torch.uint8)
    torch.manual_seed(0)
    _, m_u3 = unlabeled_self_supervision_loss(
        phi3, emb3, torch.zeros_like(phi3), nrm_x, code_z,
        band_p_detached=band3[None], normal_normalized=True,
    )
    assert abs(float(m_u3["unlab_step_med"].item()) - 1.0) < 0.15, f"3-vx stack compressed: {m_u3}"

    # Faint 0.55 intervening sheets at x=18,24 between crisp 0.95 sheets at x=12,30 -> must be VETOED (0 pairs), NOT step=3!
    band_faint = torch.zeros((side, side, side), dtype=torch.float32)
    for cx, amp in ((12, 0.95), (18, 0.55), (24, 0.55), (30, 0.95)):
        dist = (x - float(cx)).abs()
        band_faint = torch.maximum(band_faint, (amp * torch.clamp(1.0 - dist / 2.0, 0.0, 1.0))[None, None, :])
    phi6 = (x / 6.0)[None, None, None, None, :].expand(1, 1, side, side, side).clone()
    emb6 = torch.zeros((1, 8, side, side, side), dtype=torch.float32)
    for k_i, cx in enumerate((12, 18, 24, 30)):
        emb6[:, k_i, :, :, cx - 2 : cx + 3] = 1.0
    torch.manual_seed(0)
    _, m_uf = unlabeled_self_supervision_loss(
        phi6, emb6, torch.zeros_like(phi6), nrm_x, code_z,
        band_p_detached=band_faint[None], normal_normalized=True,
    )
    assert float(m_uf["unlab_pairs"].item()) == 0.0, f"Skipped faint intervening sheets! {m_uf}"
