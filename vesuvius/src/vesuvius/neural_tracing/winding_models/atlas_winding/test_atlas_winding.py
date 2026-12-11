"""Unit tests for atlas_winding losses, 3D augmentation equivariance, and query_pair."""
from __future__ import annotations

import numpy as np
import torch

from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import _apply_3d_aug, _build_crop_targets
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
    band_normal_loss,
    contrastive_embedding_loss,
    isophase_and_stability_loss,
    winding_count_and_teacher_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.model import query_pair


def _make_planar_sheets(side: int = 32):
    """Two exact parallel planar sheets at x=8 (sid=0) and x=24 (sid=1) with normal=(1,0,0)."""
    x = torch.arange(side, dtype=torch.float32)
    phase = (x[None, None, None, None, :] / 8.0).expand(1, 1, side, side, side).clone()

    yy, zz = torch.meshgrid(torch.linspace(4, side - 5, 6), torch.linspace(4, side - 5, 6), indexing="ij")
    pts0 = torch.stack((zz.reshape(-1), yy.reshape(-1), torch.full((36,), 8.0)), dim=-1)
    pts1 = torch.stack((zz.reshape(-1), yy.reshape(-1), torch.full((36,), 24.0)), dim=-1)
    pts_zyx = torch.cat((pts0, pts1), dim=0)[None]  # (1, 72, 3)
    pts_sid = torch.cat((torch.zeros(36, dtype=torch.long), torch.ones(36, dtype=torch.long)))[None]
    pts_valid = torch.ones((1, 72), dtype=torch.bool)

    normal = torch.zeros((1, 3, side, side, side), dtype=torch.int8)
    normal[:, 0, :, :, 7:10] = 127
    normal[:, 0, :, :, 23:26] = 127
    return phase, pts_zyx, pts_sid, pts_valid, normal


def test_isophase_zero_on_planar_and_nonzero_on_drift():
    phase, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    loss0, m0 = isophase_and_stability_loss(phase, pts_zyx, pts_sid, pts_valid)
    assert float(loss0.item()) < 1e-4, f"Expected ~0 loss on exact planar field, got {loss0.item()}"
    assert float(m0["isophase_mae"].item()) < 1e-4

    yy = torch.linspace(0.0, 1.5, 32)[None, None, None, :, None]
    drifted = phase + yy * (torch.arange(32)[None, None, None, None, :] > 16).float()
    drifted.requires_grad_(True)
    loss1, m1 = isophase_and_stability_loss(drifted, pts_zyx, pts_sid, pts_valid)
    loss1.backward()
    assert float(m1["isophase_mae"].item()) > 0.1
    assert float(loss1.item()) > 0.05
    assert drifted.grad is not None and torch.isfinite(drifted.grad).all()


def test_contrastive_embedding_separates_sheets():
    _, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    # Perfect orthogonal sheet embeddings -> same_cos = 1, adj_cos = 0, exact zero loss
    emb = torch.zeros((1, 8, 32, 32, 32), dtype=torch.float32)
    emb[:, 0, :, :, :16] = 1.0
    emb[:, 1, :, :, 16:] = 1.0
    loss_good, m_good = contrastive_embedding_loss(emb, pts_zyx, pts_sid, pts_valid)
    assert float(m_good["same_cos"].item()) > 0.99
    assert float(m_good["adj_cos"].item()) < 0.01
    assert float(loss_good.item()) < 1e-5

    # Random embedding -> high loss & finite gradients
    emb_bad = torch.randn((1, 8, 32, 32, 32), requires_grad=True)
    loss_bad, _ = contrastive_embedding_loss(emb_bad, pts_zyx, pts_sid, pts_valid)
    loss_bad.backward()
    assert float(loss_bad.item()) > float(loss_good.item())
    assert emb_bad.grad is not None and torch.isfinite(emb_bad.grad).all()


def test_band_normal_loss_pos_weight():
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


def test_winding_count_sign_and_shift_invariant():
    phase, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    ct = torch.full((1, 32, 32, 32), 120, dtype=torch.uint8)
    band_prob = torch.zeros((1, 32, 32, 32), dtype=torch.float32)
    band_prob[:, :, :, 15:18] = 0.9

    pred_flipped = (-phase + 17.3).requires_grad_(True)
    loss, m = winding_count_and_teacher_loss(
        pred_flipped, phase[:, 0], band_prob, ct, pts_zyx, pts_sid, pts_valid
    )
    loss.backward()
    assert float(m["certified_frac"].item()) == 1.0
    assert float(m["pair_mae_cert"].item()) < 1e-4
    assert float(loss.item()) < 1e-4
    assert pred_flipped.grad is not None and torch.isfinite(pred_flipped.grad).all()


def test_3d_aug_normal_and_point_consistency():
    side = 128
    ct = np.zeros((side, side, side), dtype=np.uint8)
    band = np.zeros_like(ct)
    code = np.zeros_like(ct)
    norm = np.zeros((3, side, side, side), dtype=np.int8)
    z0, y0, x0 = 10, 25, 40
    ct[z0, y0, x0] = 200
    norm[0, z0, y0, x0] = 127
    pts = np.zeros((4, 3), dtype=np.float32)
    pts[0] = [z0, y0, x0]
    valid = np.array([True, False, False, False])

    ct2, _, _, norm2, pts2, dom2, _, _ = _apply_3d_aug(
        ct, band, code, norm, pts, valid, dominant_axis=2,
        flips=(False, True, True), perm=(2, 0, 1),
    )
    tz, ty, tx = (int(v) for v in pts2[0])
    assert ct2[tz, ty, tx] == 200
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


def test_winding_count_with_offline_wrap_ids():
    """Offline certified pts_wrap_id supervises exact integer wrap counts with global sign alignment."""
    phase, pts_zyx, pts_sid, pts_valid, _ = _make_planar_sheets(32)
    ct = torch.full((1, 32, 32, 32), 120, dtype=torch.uint8)
    # Two sheets are 2 wraps apart (wrap_ids 0 and 2); compressed pred has delta = 1.4 -> pulled UP to 2.0
    pts_wrap_id = torch.where(pts_sid == 0, torch.zeros_like(pts_sid), torch.full_like(pts_sid, 2))
    pred = (phase * 0.70).requires_grad_(True)
    loss, m = winding_count_and_teacher_loss(
        pred, None, None, ct, pts_zyx, pts_sid, pts_valid, pts_wrap_id=pts_wrap_id, dense_weight=0.0
    )
    loss.backward()
    assert float(m["certified_frac"].item()) == 1.0
    assert abs(float(m["pair_mae_cert"].item()) - 0.60) < 1e-4
    assert float(pred.grad[:, :, :, :, 24].mean().item()) < 0.0
    assert float(pred.grad[:, :, :, :, 8].mean().item()) > 0.0

    # Sign-flipped phase with matching wrap_ids gets ~0 loss
    pred_flip = (-phase + 5.3).requires_grad_(True)
    loss_f, m_f = winding_count_and_teacher_loss(
        pred_flip, None, None, ct, pts_zyx, pts_sid, pts_valid, pts_wrap_id=pts_wrap_id, dense_weight=0.0
    )
    assert float(m_f["certified_frac"].item()) == 1.0
    assert float(m_f["pair_mae_cert"].item()) < 1e-4
    assert float(loss_f.item()) < 1e-4

    # Uncertified (-1) wrap_ids fall back to clean |delta| >= 1 separation bound
    unlabeled = torch.full_like(pts_sid, -1)
    pred_flat = torch.full_like(phase, 1.0, requires_grad=True)
    loss_u, m_u = winding_count_and_teacher_loss(
        pred_flat, None, None, ct, pts_zyx, pts_sid, pts_valid, pts_wrap_id=unlabeled, dense_weight=0.0
    )
    loss_u.backward()
    assert float(m_u["certified_frac"].item()) == 0.0
    assert float(loss_u.item()) > 0.4


def test_certify_two_view_wrap_ids_and_geometric_crop_targets():
    """Verify 2-view cycle-consistent wrap_id certification and purely geometric _build_crop_targets."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import certify_two_view_wrap_ids

    # 1. Exact recovery with sign-flipped View 2 + gap (wraps 0, 1, 3, 4) + 1 noisy sheet rejected
    p1 = np.array([1.05, 2.02, 4.04, 5.01, 2.50], dtype=np.float64)
    p2 = np.array([8.92, 7.98, 5.95, 5.00, 6.20], dtype=np.float64)  # opposite sign + offset, sheet 4 disagrees
    s1 = np.array([0.05, 0.06, 0.04, 0.05, 0.05], dtype=np.float64)
    s2 = np.array([0.05, 0.05, 0.05, 0.05, 0.40], dtype=np.float64)
    wids = certify_two_view_wrap_ids(p1, p2, std_v1=s1, std_v2=s2)
    assert wids.tolist() == [0, 1, 3, 4, -1]

    # 2. _build_crop_targets is purely geometric (independent of CT intensity) and propagates drawn_wrap_ids
    ct_bright = np.full((32, 32, 32), 160, dtype=np.uint8)
    ct_bright[:, :, 24] = 20
    yy, zz = np.meshgrid(np.arange(8, 40), np.arange(8, 40), indexing="ij")
    pts_s = np.stack([np.full(zz.size, 28, dtype=np.int64), yy.ravel(), zz.ravel()], axis=-1)
    nrms_s = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (zz.size, 1))
    built = _build_crop_targets(
        ct_bright, [(pts_s, nrms_s)], max_sheets=4, points_per_sheet=32, drawn_wrap_ids=[3]
    )
    assert int(built["code"][16, 16, 20]) == 1  # on sheet (d1 = 0 <= HALF)
    assert int(built["code"][16, 16, 16]) == 0  # outside HALF stays unlabeled (code=0)
    assert int(built["code"][16, 16, 24]) == 0  # dark outer shell stays unlabeled (no CT heuristic)
    assert (built["pts_wrap_id"][built["pts_valid"]] == 3).all()

    ct_hi = np.full((32, 32, 32), 75, dtype=np.uint8)
    ct_hi[:, :, 18:23] = 135
    built_hi = _build_crop_targets(ct_hi, [(pts_s, nrms_s)], max_sheets=4, points_per_sheet=32)
    assert np.array_equal(built["code"], built_hi["code"])
    assert np.array_equal(built["target_band"], built_hi["target_band"])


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
    tgt_n[0, :, :, 20] = -127

    p1 = tmp_path / "val_with_gt.png"
    save_val_figure(p1, ct, out, pts_zyx, pts_sid, pts_valid, step=1500, target_normal=tgt_n)
    assert p1.is_file() and p1.stat().st_size > 10_000

    p2 = tmp_path / "val_no_gt.png"
    save_val_figure(p2, ct, out, pts_zyx, pts_sid, pts_valid, step=1500, target_normal=None)
    assert p2.is_file() and p2.stat().st_size > 10_000
