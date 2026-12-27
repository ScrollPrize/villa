"""V14 PooledPhasorHead: warm-start identity, detachment, trunk warmup, loss, and synthetic fit."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface import dataset, losses, train
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    AtlasV9Model,
    PooledPhasorHead,
    align_phase_circular_3d,
)


def test_v14_warm_start_identity_and_detachment():
    torch.manual_seed(14)
    parent = AtlasV9Model(init_backbone="none").eval()
    model = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8, pooled_phasor_max_turns=0.55)
    train._warm_start_from_ema(model, {"ema_model": parent.state_dict()})

    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        old = parent(ct)
        expected, _, _ = align_phase_circular_3d(
            losses.trilinear_upsample_3d(old["phi_96"], (32,) * 3),
            old["band"].sigmoid(),
        )

    out = model(ct)
    assert torch.equal(out["phi_192"], expected)
    assert torch.equal(out["base_192"], expected)
    assert out["phasor_delta_96"].shape == (1, 1, 16, 16, 16)
    assert not out["phasor_delta_96"].any()
    assert set(model(ct, phase_only=True)) == {"phi_96"}

    groups = model.parameter_groups(head_lr=3e-5, localizer_lr=5e-4)
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"down_projection", "backbone", "decoder", "heads", "refinement"}
    assert by_name["refinement"]["lr"] == 5e-4
    assert by_name["heads"]["lr"] == 3e-5

    # Step 0 gradient reaches out_proj; after perturbing out_proj, gradients reach ev_proj & decoder
    # while staying strictly detached from base phase pyramid and band heads.
    out["phasor_delta_96"].mean().backward()
    proj = model.heads["phasor"].out_proj
    assert proj.weight.grad is not None and proj.weight.grad.norm() > 0

    with torch.no_grad():
        proj.weight.normal_(std=0.05)
    model.zero_grad()
    out2 = model(ct)
    out2["phasor_delta_96"].square().mean().backward()
    assert model.heads["phasor"].ev_proj.weight.grad.norm() > 0
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.decoder.parameters())
    for detached_head in ("band", "phi_24", "delta_phi_48", "delta_phi_96", "Q"):
        assert all(p.grad is None for p in model.heads[detached_head].parameters())


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_v14_phasor_refinement_loss_and_empty_rank(sign):
    # Linear base on 16³ (= 32³ / 2): slope = 0.125 turns/vx along X
    x = torch.arange(16.0).expand(1, 1, 16, 16, 16)
    base_96 = sign * (x * 0.25 - 1.0)
    ct = torch.full((1, 32, 32, 32), 128, dtype=torch.uint8)

    # Three certified sheets shifted by +0.25 turns from integer levels
    xs = torch.tensor([6.0, 14.0, 22.0])
    pts = torch.full((3, 8, 3), 16.0)
    pts[..., 0] = torch.arange(8.0, 16.0)
    pts[..., 2] = xs[:, None]
    valid = torch.ones((3, 8), dtype=torch.bool)
    cube_idx = torch.zeros(3, dtype=torch.long)
    wrap_ids = torch.tensor([10, 11, 12], dtype=torch.long)

    delta_96 = torch.zeros_like(base_96, requires_grad=True)
    loss, metrics = losses.phasor_refinement_loss(
        base_96, delta_96, pts, valid, cube_idx, wrap_ids, ct,
        d2_weight=20.0, mono_weight=20.0,
    )
    assert torch.isfinite(loss) and loss > 0
    assert metrics["phasor_d2"] == 0
    assert metrics["phasor_mono"] == 0
    loss.backward()
    assert delta_96.grad is not None and delta_96.grad.abs().sum() > 0

    # Degenerate empty-supervision batch stays finite and connected for DDP
    delta_empty = torch.zeros_like(base_96, requires_grad=True)
    loss_e, m_e = losses.phasor_refinement_loss(
        base_96, delta_empty, pts, torch.zeros_like(valid), cube_idx, wrap_ids, ct,
    )
    assert torch.isfinite(loss_e) and m_e["phasor_place"] == 0
    loss_e.backward()
    assert delta_empty.grad is not None and torch.isfinite(delta_empty.grad).all()

    # Reversing delta triggers monotonicity penalty
    delta_rev = (-1.5 * base_96).detach().requires_grad_(True)
    _, m_rev = losses.phasor_refinement_loss(
        base_96, delta_rev, pts, valid, cube_idx, wrap_ids, ct,
    )
    assert m_rev["phasor_mono"] > 0


def test_v14_trunk_warmup_freeze_and_unfreeze():
    torch.manual_seed(7)
    model = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8)
    groups = model.parameter_groups(
        down_projection_lr=3e-6, backbone_lr=2e-6, decoder_lr=2e-5, head_lr=3e-5, localizer_lr=5e-4,
    )
    base_lrs = {g["name"]: float(g["lr"]) for g in groups}
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    dec_before = model.decoder.tokens_proj[0].weight.detach().clone()
    band_before = model.heads["band"].weight.detach().clone()
    phasor_before = model.heads["phasor"].out_proj.weight.detach().clone()

    # Step 10 (inside trunk_warmup_delay_steps=500): only refinement gets nonzero LR
    dh_scale, bb_scale = train.compute_lr_scales(10, 35000, warmup=200, backbone_delay=500, backbone_ramp=500)
    _, trunk_scale = train.compute_lr_scales(10, 35000, warmup=200, backbone_delay=500, backbone_ramp=500)
    assert dh_scale > 0 and bb_scale == 0.0 and trunk_scale == 0.0

    for pg in opt.param_groups:
        name = pg["name"]
        sc = bb_scale if name in ("down_projection", "backbone") else (
            trunk_scale if name in ("decoder", "heads") else dh_scale
        )
        pg["lr"] = base_lrs[name] * sc

    ct = torch.randint(1, 240, (1, 32, 32, 32), dtype=torch.uint8)
    out = model(ct)
    loss = out["band"].square().mean() + (out["phasor_delta_96"] - 0.1).square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    train.zero_delayed_backbone_grads(opt)
    opt.step()

    assert torch.equal(model.decoder.tokens_proj[0].weight, dec_before)
    assert torch.equal(model.heads["band"].weight, band_before)
    assert not torch.equal(model.heads["phasor"].out_proj.weight, phasor_before)
    assert len(opt.state[model.decoder.tokens_proj[0].weight]) == 0
    assert len(opt.state[model.heads["band"].weight]) == 0

    # Step 501: trunk smoothly begins ramping
    _, trunk_501 = train.compute_lr_scales(501, 35000, warmup=200, backbone_delay=500, backbone_ramp=500)
    assert math.isclose(trunk_501, 1.0 / 500.0, rel_tol=1e-6)


def test_v14_config_validation(tmp_path):
    cfg_path = Path(__file__).parent / "configs/atlas_joint_192_v14_phasor.json"
    raw = json.loads(cfg_path.read_text())
    dummy_ckpt = tmp_path / "v9_2.pt"
    dummy_ckpt.write_bytes(b"ok")
    raw["warm_start"] = str(dummy_ckpt)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(raw))
    loaded = train.load_v9_config(good)
    assert loaded["pooled_phasor_grid"] == 16
    assert loaded["steps"] == 35000
    assert loaded["trunk_warmup_delay_steps"] == 500

    for bad_patch in (
        {"pooled_phasor_grid": 15},
        {"pooled_phasor_grid": 10},
        {"direct_phase_192": True},
        {"normal_displacement": True},
        {"phasor_loss_weight": 0.0},
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({**raw, **bad_patch}))
        with pytest.raises(ValueError):
            train.load_v9_config(bad)


def test_v14_head_recovers_spatially_varying_phase_drift():
    """Verify PooledPhasorHead locks onto bright bands across spatially varying ±0.35-turn drift."""
    torch.manual_seed(2026)
    z, y, x = torch.meshgrid(*[torch.arange(32.0)] * 3, indexing="ij")
    # True phase increases along X; base phase has a smooth spatially varying error along Y
    true_phi = ((x - 4.0) / 8.0)[None, None]
    drift = (0.35 * torch.sin(math.pi * (y - 16.0) / 16.0))[None, None]
    base_192 = true_phi - drift
    base_96 = F.avg_pool3d(base_192, 2, 2)
    # Bright Gaussian bands centered at integer true_phi
    dist_turns = (true_phi - true_phi.round()).abs()
    bp = torch.exp(-0.5 * (dist_turns / 0.14).square())
    ct_raw = (80.0 + 140.0 * bp).clamp(1.0, 255.0)
    ct_std = (ct_raw - ct_raw.mean()) / ct_raw.std().clamp_min(1.0)
    feat = torch.cat((bp, ct_std, torch.zeros((1, 6, 32, 32, 32))), dim=1)

    # Sample labeled points on 3 integer sheets k = 0, 1, 2 (x = 4, 12, 20)
    zz, yy = torch.meshgrid(torch.arange(4.0, 28.0, 4.0), torch.arange(4.0, 28.0, 4.0), indexing="ij")
    pts_list = []
    for xk in (4.0, 12.0, 20.0):
        pts_list.append(torch.stack((zz.flatten(), yy.flatten(), torch.full_like(zz.flatten(), xk)), dim=-1))
    pts = torch.stack(pts_list, dim=0)
    valid = torch.ones(pts.shape[:2], dtype=torch.bool)
    cube_idx = torch.zeros(3, dtype=torch.long)
    wrap_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    head = PooledPhasorHead(channels=8, grid=8, k_ev=4, width=16, max_turns=0.55)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-3)

    init_err = (base_192 - true_phi).abs().mean().item()
    for _ in range(35):
        delta_96 = head(feat, ct_std, ct_raw, base_192, base_96, bp)
        loss, _ = losses.phasor_refinement_loss(
            base_96, delta_96, pts, valid, cube_idx, wrap_ids, ct_raw,
            d2_weight=10.0, mono_weight=20.0,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        delta_96 = head(feat, ct_std, ct_raw, base_192, base_96, bp)
        refined_192 = base_192 + losses.trilinear_upsample_3d(delta_96, (32, 32, 32))
        final_err = (refined_192 - true_phi).abs().mean().item()
        sums, counts = losses.phase_monotonicity_sums(base_192[:, 0], refined_192[:, 0], ct_raw[:, 0], 0.01)
        rev = float((sums[1] / counts[1]).item())

    assert final_err < 0.35 * init_err
    assert rev == 0.0


def _make_plane_grid_zyx(x_const: float, n: int = 12, lo: float = 4.0, hi: float = 28.0) -> np.ndarray:
    """Create an (n, n, 3) ZYX grid for a vertical plane at x = x_const."""
    zz, yy = np.meshgrid(
        np.linspace(lo, hi, n, dtype=np.float32),
        np.linspace(lo, hi, n, dtype=np.float32),
        indexing="ij",
    )
    return np.stack([zz, yy, np.full_like(zz, float(x_const))], axis=-1)


def test_pseudo_loss_weighting_exact_identity_and_ratios():
    """Verify exact identity when weights=1.0, and 2:1 human:pseudo ratio when weight=0.5."""
    torch.manual_seed(101)
    # 1) band_and_orient_loss voxel weighting
    B, S = 2, 16
    band_logits = torch.zeros((B, 1, S, S, S))
    band_logits[0] = 0.0  # human cube BCE = ln(2)
    band_logits[1] = 2.0  # pseudo cube BCE = softplus(2) on target=0
    Q_pred = torch.zeros((B, 5, S, S, S))
    t_band = torch.zeros((B, S, S, S), dtype=torch.uint8)
    code = torch.ones((B, S, S, S), dtype=torch.uint8)
    t_norm = torch.zeros((B, 3, S, S, S), dtype=torch.int8)
    t_norm[0, 2] = 127
    t_norm[1, 0] = 127
    p_vox = torch.zeros((B, S, S, S), dtype=torch.bool)
    p_vox[1] = True

    b_base, o_base, _ = losses.band_and_orient_loss(band_logits, Q_pred, t_band, code, t_norm)
    b_one, o_one, _ = losses.band_and_orient_loss(
        band_logits, Q_pred, t_band, code, t_norm, pseudo_voxel=p_vox, pseudo_weight=1.0
    )
    assert torch.equal(b_base, b_one) and torch.equal(o_base, o_one)

    b_half, o_half, _ = losses.band_and_orient_loss(
        band_logits, Q_pred, t_band, code, t_norm, pseudo_voxel=p_vox, pseudo_weight=0.5
    )
    bce0 = F.binary_cross_entropy_with_logits(torch.tensor(0.0), torch.tensor(0.0)).item()
    bce1 = F.binary_cross_entropy_with_logits(torch.tensor(2.0), torch.tensor(0.0)).item()
    # Unweighted denominator ensures pseudo weight 0.5 scales pseudo voxels by 0.5x without inflating human voxels
    expected_b_half = (1.0 * bce0 + 0.5 * bce1) / 2.0
    assert math.isclose(b_half.item(), expected_b_half, rel_tol=1e-5)

    # Pure-pseudo batch must scale band & orient losses by exact pseudo_weight (no w_p / w_p = 1.0 cancellation!)
    p_all = torch.ones_like(p_vox)
    b_pure, o_pure, _ = losses.band_and_orient_loss(
        band_logits, Q_pred, t_band, code, t_norm, pseudo_voxel=p_all, pseudo_weight=0.15
    )
    assert math.isclose(b_pure.item(), 0.15 * b_base.item(), rel_tol=1e-5)
    assert math.isclose(o_pure.item(), 0.15 * o_base.item(), rel_tol=1e-5)

    # Densified single cube: 1/16 human voxels (logit=0 -> bce0) + 15/16 pseudo voxels (logit=2 -> bce1)
    # Source-balanced per-cube formula gives (1.0 * bce0 + 0.15 * bce1) / 1.15 regardless of 15:1 voxel ratio!
    bl_dens = torch.full((1, 1, S, S, S), 2.0)
    bl_dens[:, :, :, :, 0] = 0.0
    pv_dens = torch.ones((1, S, S, S), dtype=torch.bool)
    pv_dens[:, :, :, 0] = False
    b_dens, _, _ = losses.band_and_orient_loss(
        bl_dens, Q_pred[:1], t_band[:1], code[:1], t_norm[:1], pseudo_voxel=pv_dens, pseudo_weight=0.15
    )
    expected_b_dens = (1.0 * bce0 + 0.15 * bce1) / 1.15
    assert math.isclose(b_dens.item(), expected_b_dens, rel_tol=1e-5)

    # 2) phasor_refinement_loss & phase_gt_loss & phase_crossing_loss sheet/cube weighting
    x = torch.arange(16.0).expand(2, 1, 16, 16, 16)
    base_96 = x * 0.25 - 1.0  # slope 0.125 turns/vx along X
    # Cube 0 (human): 2 sheets with small offset (+0.10); Cube 1 (pseudo): 2 sheets with larger offset (+0.30)
    delta_96 = torch.zeros_like(base_96)
    delta_96[0] = 0.10
    delta_96[1] = 0.30
    ct = torch.full((2, 32, 32, 32), 128, dtype=torch.uint8)

    xs = torch.tensor([8.0, 16.0, 8.0, 16.0])
    pts = torch.full((4, 16, 3), 16.0)
    pts[..., 0] = torch.linspace(6.0, 22.0, 16)
    pts[..., 2] = xs[:, None]
    nrm = torch.zeros_like(pts)
    nrm[..., 2] = 1.0
    valid = torch.ones((4, 16), dtype=torch.bool)
    cidx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    wids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    sw_all1 = torch.ones(4)
    sw_half = torch.tensor([1.0, 1.0, 0.5, 0.5])

    # Phasor refinement loss: identity at weight=1.0, strictly lower (closer to cube 0) at weight=0.5
    lp_none, mp_none = losses.phasor_refinement_loss(base_96, delta_96, pts, valid, cidx, wids, ct)
    lp_ones, _ = losses.phasor_refinement_loss(
        base_96, delta_96, pts, valid, cidx, wids, ct, sheet_weights=sw_all1
    )
    lp_half, mp_half = losses.phasor_refinement_loss(
        base_96, delta_96, pts, valid, cidx, wids, ct, sheet_weights=sw_half
    )
    assert math.isclose(lp_none.item(), lp_ones.item(), rel_tol=1e-6)
    # Exact 2:1 weighted average between cube 0 (err0 = 0.0375) and cube 1 (err1 = 0.2375)
    # under align_corners=False half-voxel sampling of base_96 = x * 0.25 - 1.0
    assert mp_half["phasor_int_mae"].item() < mp_none["phasor_int_mae"].item()
    mae0 = mp_none["phasor_int_mae"].item() * 2.0 - 0.2375
    assert math.isclose(mp_half["phasor_int_mae"].item(), (1.0 * mae0 + 0.5 * 0.2375) / 1.5, rel_tol=1e-4)

    # Phase GT loss: identity at weight=1.0, and cube-1 down-weighting at weight=0.5
    phi_96 = base_96.clone()
    phi_96[1] = base_96[1] * 1.4  # cube 1 has spacing error (0.4 turns across wrap)
    phi_24 = F.avg_pool3d(phi_96, 4, 4)
    lg_none, _ = losses.phase_gt_loss(phi_96, phi_24, pts, nrm, valid, cidx, wids, coord_shape=(32, 32, 32))
    lg_ones, _ = losses.phase_gt_loss(
        phi_96, phi_24, pts, nrm, valid, cidx, wids, coord_shape=(32, 32, 32), sheet_weights=sw_all1
    )
    lg_half, _ = losses.phase_gt_loss(
        phi_96, phi_24, pts, nrm, valid, cidx, wids, coord_shape=(32, 32, 32), sheet_weights=sw_half
    )
    assert math.isclose(lg_none.item(), lg_ones.item(), rel_tol=1e-6)
    assert lg_half.item() < lg_none.item()

    # Phase crossing loss: identity at weight=1.0, down-weights cube 1 at weight=0.5
    aligned = losses.trilinear_upsample_3d(base_96 + delta_96, (32, 32, 32))
    lc_none, _ = losses.phase_crossing_loss(aligned, phi_24, pts, nrm, valid, cidx, wids)
    lc_ones, _ = losses.phase_crossing_loss(aligned, phi_24, pts, nrm, valid, cidx, wids, sheet_weights=sw_all1)
    lc_half, _ = losses.phase_crossing_loss(aligned, phi_24, pts, nrm, valid, cidx, wids, sheet_weights=sw_half)
    assert math.isclose(lc_none.item(), lc_ones.item(), rel_tol=1e-6)
    assert lc_half.item() < lc_none.item()

    # Pure-pseudo sheet batch (all sw = 0.15) must scale placement/GT/crossing losses by exact 0.15x!
    sw_pure = torch.full((4,), 0.15)
    lp_pure, _ = losses.phasor_refinement_loss(
        base_96, delta_96, pts, valid, cidx, wids, ct,
        sheet_weights=sw_pure, mono_weight=0.0, d2_weight=0.0,
    )
    lp_pure_base, _ = losses.phasor_refinement_loss(
        base_96, delta_96, pts, valid, cidx, wids, ct,
        sheet_weights=sw_all1, mono_weight=0.0, d2_weight=0.0,
    )
    assert math.isclose(lp_pure.item(), 0.15 * lp_pure_base.item(), rel_tol=1e-5)
    lg_pure, _ = losses.phase_gt_loss(
        phi_96, phi_24, pts, nrm, valid, cidx, wids, coord_shape=(32, 32, 32), sheet_weights=sw_pure
    )
    assert math.isclose(lg_pure.item(), 0.15 * lg_none.item(), rel_tol=1e-5)
    lc_pure, _ = losses.phase_crossing_loss(
        aligned, phi_24, pts, nrm, valid, cidx, wids, sheet_weights=sw_pure
    )
    assert math.isclose(lc_pure.item(), 0.15 * lc_none.item(), rel_tol=1e-5)

    # _sheet_integer_levels must source-balance: 1 human (w=1.0) beats even 10 conflicting pseudo sheets (w=0.5 each)!
    p_mix = torch.zeros((11, 16), dtype=torch.float32)
    p_mix[0] = 0.0  # human sheet wid=0 -> wants integer shift = 0
    for si in range(1, 11):
        p_mix[si] = float(si + 1)  # 10 pseudo sheets wid=1..10 -> want integer shift = 1
    v_mix = torch.ones((11, 16), dtype=torch.bool)
    c_mix = torch.zeros((11,), dtype=torch.long)
    w_mix = torch.arange(11, dtype=torch.long)
    sw_1v10 = torch.tensor([1.0] + [0.5] * 10)
    lvl_unw = losses._sheet_integer_levels(p_mix, v_mix, c_mix, w_mix, 1, sheet_weights=None)[0][2]
    lvl_w = losses._sheet_integer_levels(p_mix, v_mix, c_mix, w_mix, 1, sheet_weights=sw_1v10)[0][2]
    assert lvl_unw[0].item() == 1.0
    assert lvl_w[0].item() == 0.0

    # phasor_refinement_loss interior fg_96 erosion: reversed gradient strictly in ct==0 padding pays zero mono penalty
    ct_pad = torch.full((1, 32, 32, 32), 128, dtype=torch.uint8)
    ct_pad[:, :, :, :8] = 0  # left 8 voxels (x96 in 0..3) are padding
    b96_pad = base_96[:1].clone()
    d96_pad = torch.zeros_like(b96_pad)
    # Inject a huge negative jump strictly inside the padding border (x96 <= 4)
    d96_pad[:, :, :, :, :4] = 5.0
    _, mp_pad = losses.phasor_refinement_loss(
        b96_pad, d96_pad, pts[:2], valid[:2], torch.zeros(2, dtype=torch.long), wids[:2], ct_pad,
        mono_weight=1.0, d2_weight=0.0,
    )
    assert float(mp_pad["phasor_mono"].item()) == 0.0

    # Relative + localized phasor_mono: exact 0 at delta=0 on slow air-gap ramp (0.01 wraps/vx < old 0.02 blind spot),
    # and strong non-zero penalty + finite grad when a localized reversal bubble is injected into that air gap!
    b96_gap = (x[:1] * 0.02).clone()  # slope = 0.01 wraps/vx (half-res 2 vx/cell)
    d96_zero = torch.zeros_like(b96_gap)
    _, mp_gap0 = losses.phasor_refinement_loss(
        b96_gap, d96_zero, pts[:2], valid[:2], torch.zeros(2, dtype=torch.long), wids[:2], ct[:1],
        mono_weight=20.0, d2_weight=0.0,
    )
    assert float(mp_gap0["phasor_mono"].item()) == 0.0
    d96_rev = torch.zeros_like(b96_gap)
    d96_rev[:, :, 6:10, 6:10, 6:10] = -0.25 * (x[:1, :, 6:10, 6:10, 6:10] - 8.0)
    d96_rev.requires_grad_(True)
    l_gap_rev, mp_gap_rev = losses.phasor_refinement_loss(
        b96_gap, d96_rev, pts[:2], valid[:2], torch.zeros(2, dtype=torch.long), wids[:2], ct[:1],
        mono_weight=20.0, d2_weight=0.0,
    )
    assert float(mp_gap_rev["phasor_mono"].item()) > 1e-3
    l_gap_rev.backward()
    assert d96_rev.grad is not None and float(d96_rev.grad.abs().max()) > 1e-4


def test_pseudo_and_densified_dataset_pipeline(tmp_path):
    """End-to-end test of standalone 224->32 pseudo cubes, densified windows, annealing, and collate."""
    side = 32
    full_side = 64  # slack = 32 (mirrors real 224 -> 192) -> guaranteed even-integer MV shift >= 16!

    # 1) Create standalone pseudo cube (.npy + .npz) on an unseen scroll
    ct_full = np.full((full_side, full_side, full_side), 120, dtype=np.uint8)
    p1 = _make_plane_grid_zyx(24.0, n=20, lo=2.0, hi=62.0)
    p2 = _make_plane_grid_zyx(36.0, n=20, lo=2.0, hi=62.0)
    pts_pseudo = np.stack([p1, p2], axis=0).astype(np.float16)
    val_pseudo = np.ones((2, 20, 20), dtype=bool)
    wid_pseudo = np.array([0, 1], dtype=np.int16)

    ct_path = tmp_path / "pseudo_ct.npy"
    sh_path = tmp_path / "pseudo_sh.npz"
    np.save(ct_path, ct_full)
    np.savez_compressed(sh_path, pts_zyx=pts_pseudo, valid=val_pseudo, wrap_id=wid_pseudo)

    # Find deterministic train-safe tile interiors and a held-out val tile for leakage filtering tests
    def _find_tile_zyx(scroll_name: str, want_split: str, block_sz: int) -> list[int]:
        for t in range(200):
            low_xyz = (t * 1024 + 350, 350, 350)
            if dataset.split_window_tile(scroll_name, low_xyz, side=block_sz) == want_split:
                return [low_xyz[2], low_xyz[1], low_xyz[0]]
        raise RuntimeError(f"Could not find {want_split} tile for {scroll_name}")

    unseen_train_zyx = _find_tile_zyx("PHercUnseen", "train", full_side)
    seen_train_zyx = _find_tile_zyx("PHercSeen", "train", full_side)
    seen_val_zyx = _find_tile_zyx("PHercSeen", "val", full_side)
    seen_highz_zyx = [4960, seen_train_zyx[1], seen_train_zyx[2]]  # bz + 64 = 5024 > z_cut=5000

    pseudo_manifest = tmp_path / "pseudo_manifest.json"
    pseudo_manifest.write_text(json.dumps({
        "block_size": full_side,
        "items": [
            {"scroll": "PHercUnseen", "zyx": unseen_train_zyx, "ct_path": str(ct_path), "sheets_path": str(sh_path)},
            {"scroll": "PHercSeen", "zyx": seen_train_zyx, "ct_path": str(ct_path), "sheets_path": str(sh_path)},
            # Both leakage items below MUST be filtered out at __init__!
            {"scroll": "PHercSeen", "zyx": seen_val_zyx, "ct_path": str(ct_path), "sheets_path": str(sh_path)},
            {"scroll": "PHercSeen", "zyx": seen_highz_zyx, "ct_path": str(ct_path), "sheets_path": str(sh_path)},
        ]
    }))

    # 2) Build a tiny synthetic index with one labeled scroll + one densified window
    d_sh_path = tmp_path / "dens_win0.npz"
    p_add = _make_plane_grid_zyx(15.0, n=12, lo=4.0, hi=28.0)  # +7 vx from human sheet at x=8!
    np.savez_compressed(
        d_sh_path,
        pts_zyx=p_add[None].astype(np.float16),
        valid=np.ones((1, 12, 12), dtype=bool),
        wrap_id=np.array([1], dtype=np.int16),
    )
    dens_manifest = tmp_path / "densified_manifest.json"
    dens_manifest.write_text(json.dumps({
        "windows": {
            "0": {"scroll_idx": 0, "scroll": "PHercSeen", "low_xyz": [0, 0, 0], "sheets_path": str(d_sh_path)}
        }
    }))

    index_data = {
        "side": side,
        "scrolls": [{"scroll": "PHercSeen", "volume": "unused", "patches": [], "z_cut": 5000}],
        "train_windows": [{"scroll_idx": 0, "low_xyz": [0, 0, 0], "n_patches": 1, "wrap_ids": {}}],
        "val_windows": [],
    }

    ds = dataset.AtlasV9Dataset(
        index_data,
        "train",
        side=side,
        jitter_vx=0,
        points_per_sheet=64,
        batch_size=2,
        accum=1,
        multiview_every_n_batches=1,
        densified_manifest=str(dens_manifest),
        pseudo_manifests=[str(pseudo_manifest)],
        pseudo_prob=1.0,
        pseudo_prob_final=0.0,
        pseudo_anneal_start_step=10,
        pseudo_anneal_end_step=20,
        pseudo_unseen_boost=2.0,
        enable_intensity_aug=False,
    )
    # Verify unseen scroll got 2x boost over seen scroll (2/3 vs 1/3)
    assert len(ds._pseudo_items) == 2
    assert math.isclose(float(ds._pseudo_probs[0]), 2.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(float(ds._pseudo_probs[1]), 1.0 / 3.0, rel_tol=1e-6)
    assert len(ds._densified_by_win) == 1

    # Verify deterministic pseudo_prob annealing (batch_size=2, accum=1 -> idx=20 is step 10, idx=30 is step 15)
    assert math.isclose(ds._effective_pseudo_prob(0), 1.0, rel_tol=1e-6)
    assert math.isclose(ds._effective_pseudo_prob(20), 1.0, rel_tol=1e-6)
    assert math.isclose(ds._effective_pseudo_prob(30), 0.5, rel_tol=1e-6)
    assert math.isclose(ds._effective_pseudo_prob(40), 0.0, rel_tol=1e-6)

    # Sample standalone pseudo item (idx=0 requests MV pair)
    sample = ds[0]
    assert sample["is_pseudo_cube"] is True
    assert sample["ct"].shape == (side, side, side)
    assert sample["pseudo_voxel"].all()
    assert sample["sheet_is_pseudo"].all()
    assert sample["sheet_pts_zyx"].shape[0] >= 1
    assert sample["mv_has_pair"] is True
    assert sample["mv_ct_pair"].shape == (side, side, side)
    assert all(int(v) % 2 == 0 for v in sample["mv_shift_zyx"].tolist())

    # Verify build_v9_crop_targets on a mixed (human + adjacent pseudo + human) densified crop
    # Human at x=8, adjacent pseudo at x=15 (+7 vx -> previously missed by coarse EDT!), human at x=24
    h_grid1 = _make_plane_grid_zyx(8.0, n=12, lo=4.0, hi=28.0)
    h_q1 = dataset.extract_valid_quads_zyx(
        h_grid1[..., ::-1], np.ones((12, 12), dtype=bool),
        np.array([-16.0] * 3, dtype=np.float32), np.array([side + 16.0] * 3, dtype=np.float32),
    )
    h_rec1 = {
        "quads_zyx": h_q1["quads_zyx"],
        "normals_zyx": h_q1["normals_zyx"],
        "areas": h_q1["areas"],
        "is_interior": h_q1["is_interior"],
        "neighbors_8": h_q1["neighbors_8"],
        "wrap_id": 0,
        "is_pseudo": False,
    }
    h_grid2 = _make_plane_grid_zyx(24.0, n=12, lo=4.0, hi=28.0)
    h_q2 = dataset.extract_valid_quads_zyx(
        h_grid2[..., ::-1], np.ones((12, 12), dtype=bool),
        np.array([-16.0] * 3, dtype=np.float32), np.array([side + 16.0] * 3, dtype=np.float32),
    )
    h_rec2 = {
        "quads_zyx": h_q2["quads_zyx"],
        "normals_zyx": h_q2["normals_zyx"],
        "areas": h_q2["areas"],
        "is_interior": h_q2["is_interior"],
        "neighbors_8": h_q2["neighbors_8"],
        "wrap_id": 2,
        "is_pseudo": False,
    }
    p_recs = dataset._extract_npz_sheet_records(d_sh_path, np.zeros(3), side, is_pseudo=True)
    assert len(p_recs) == 1
    built = dataset.build_v9_crop_targets(
        np.full((side, side, side), 120, dtype=np.uint8),
        [h_rec1, *p_recs, h_rec2],
        points_per_sheet=64,
        rng=np.random.default_rng(0),
    )
    assert built["sheet_is_pseudo"].tolist() == [False, True, False]
    assert built["sheet_wrap_id"].tolist() == [0, 1, 2]
    # Exact nid1_vol sheet ownership: human x=8 & x=24 -> False; adjacent +7 vx pseudo x=15 -> True!
    assert not built["pseudo_voxel"][16, 16, 8]
    assert built["pseudo_voxel"][16, 16, 15]
    assert not built["pseudo_voxel"][16, 16, 24]

    # Verify enable_pseudo_code3=False suppresses pseudo code=3 cavities on densified crops
    built_no_pc3 = dataset.build_v9_crop_targets(
        np.full((side, side, side), 120, dtype=np.uint8),
        [h_rec1, *p_recs],
        points_per_sheet=64,
        rng=np.random.default_rng(0),
        enable_pseudo_code3=False,
    )
    assert not (built_no_pc3["code"] == 3).any()

    # Verify sample_area_weighted_quad_points keeps 100% of sampled points strictly inside [box_lo, box_hi]
    straddle = _make_plane_grid_zyx(16.0, n=4, lo=-6.0, hi=6.0)
    sq = dataset.extract_valid_quads_zyx(
        straddle[..., ::-1], np.ones((4, 4), dtype=bool),
        np.array([-16.0] * 3, dtype=np.float32), np.array([side + 16.0] * 3, dtype=np.float32),
    )
    s_pts, _ = dataset.sample_area_weighted_quad_points(
        sq["quads_zyx"], sq["normals_zyx"], sq["areas"],
        128, np.random.default_rng(0),
        box_lo=0.0, box_hi=float(side),
    )
    assert s_pts.shape[0] > 0
    assert float(s_pts.min()) >= 0.0 and float(s_pts.max()) <= float(side)

    # Verify nid2_vol marks pseudo-induced code=2 separation valleys on human-adjacent seams as pseudo_voxel=True,
    # keeps ct==0 padding (code=3) as pseudo_voxel=False, and matches native C++ <-> Python fallback!
    p_close_grid = _make_plane_grid_zyx(12.0, n=12, lo=4.0, hi=28.0)  # 4 vx from human x=8 -> code=2 valley at x=9..11!
    p_close_q = dataset.extract_valid_quads_zyx(
        p_close_grid[..., ::-1], np.ones((12, 12), dtype=bool),
        np.array([-16.0] * 3, dtype=np.float32), np.array([side + 16.0] * 3, dtype=np.float32),
    )
    p_close_rec = {
        "quads_zyx": p_close_q["quads_zyx"],
        "normals_zyx": p_close_q["normals_zyx"],
        "areas": p_close_q["areas"],
        "is_interior": p_close_q["is_interior"],
        "neighbors_8": p_close_q["neighbors_8"],
        "wrap_id": 1,
        "is_pseudo": True,
    }
    ct_with_pad = np.full((side, side, side), 120, dtype=np.uint8)
    ct_with_pad[:, :, 15:18] = 0  # ct==0 padding within 4.5 vx of pseudo sheet x=12!
    built_nat = dataset.build_v9_crop_targets(
        ct_with_pad, [h_rec1, p_close_rec], points_per_sheet=64, rng=np.random.default_rng(0)
    )
    orig_nat = dataset.compute_exact_quad_sdf_native
    try:
        dataset.compute_exact_quad_sdf_native = lambda *a, **kw: None
        built_py = dataset.build_v9_crop_targets(
            ct_with_pad, [h_rec1, p_close_rec], points_per_sheet=64, rng=np.random.default_rng(0)
        )
    finally:
        dataset.compute_exact_quad_sdf_native = orig_nat
    # Human-side of human(x=8)-pseudo(x=12) separation valley at x=9 is code=2 and MUST be pseudo_voxel=True
    assert built_nat["code"][16, 16, 9] == 2 and built_nat["pseudo_voxel"][16, 16, 9]
    # Pure human ridge away from pseudo (x=6) stays pseudo_voxel=False
    assert not built_nat["pseudo_voxel"][16, 16, 6]
    # ct==0 padding outside sheet_sup_mask (x=17) stays pseudo_voxel=False (never leaked!)
    assert built_nat["code"][16, 16, 17] == 3 and not built_nat["pseudo_voxel"][16, 16, 17]
    # Exact native C++ <-> Python fallback parity on pseudo_voxel and code
    assert np.array_equal(built_nat["pseudo_voxel"], built_py["pseudo_voxel"])
    assert np.array_equal(built_nat["code"], built_py["code"])

    # Verify collate_v9_batch promotes homogeneous uint16 ct & mv_ct_pair to float32 so `ct > 0` never crashes
    u16_sample = dict(sample)
    u16_sample["ct"] = sample["ct"].to(torch.uint16)
    u16_sample["mv_ct_pair"] = sample["mv_ct_pair"].to(torch.uint16)
    u16_batch = dataset.collate_v9_batch([u16_sample])
    assert u16_batch["ct"].dtype == torch.float32 and u16_batch["mv_ct_pair"].dtype == torch.float32
    assert (u16_batch["ct"] > 0).all()

    # Verify collate_v9_batch handles mixed human + pseudo batch cleanly
    batch = dataset.collate_v9_batch([sample, sample])
    assert batch["pseudo_voxel"].shape == (2, side, side, side)
    assert batch["is_pseudo_cube"].tolist() == [True, True]
    assert batch["sheet_is_pseudo"].shape[0] == batch["sheet_pts_zyx"].shape[0]


def test_v14_pseudo_config_validation(tmp_path):
    cfg_path = Path(__file__).parent / "configs/atlas_joint_192_v14_pseudo.json"
    raw = json.loads(cfg_path.read_text())
    dummy_ckpt = tmp_path / "best.pt"
    dummy_ckpt.write_bytes(b"ok")
    raw["warm_start"] = str(dummy_ckpt)
    good = tmp_path / "good_pseudo.json"
    good.write_text(json.dumps(raw))
    loaded = train.load_v9_config(good)
    assert loaded["pseudo_prob"] == 0.20
    assert loaded["pseudo_loss_weight"] == 0.5
    assert loaded["pseudo_prob_final"] is None
    assert loaded["pseudo_enable_code3"] is True
    assert loaded["scroll_balance_min_count"] == 300
    assert loaded["pseudo_scroll_balance_min_count"] == 200

    for bad_patch in (
        {"pseudo_loss_weight": 0.0},
        {"pseudo_loss_weight": 1.5},
        {"pseudo_prob": -0.1},
        {"pseudo_prob": 1.2},
        {"pseudo_prob_final": 1.5},
        {"phase_coarse_mono_weight": -1.0},
        {"phase_coarse_mono_margin": 0.0},
    ):
        bad = tmp_path / "bad_pseudo.json"
        bad.write_text(json.dumps({**raw, **bad_patch}))
        with pytest.raises(ValueError):
            train.load_v9_config(bad)


def test_coarse_n24_monotonicity_catches_base_bubble_and_leaves_valid_sheets_zero():
    """Verify h_vx=2.0 coarse monotonicity pays zero on valid curved sheets and catches local bubbles."""
    z, y, x = torch.meshgrid(*[torch.arange(16.0)] * 3, indexing="ij")
    # Smooth coarse ramp along X: 0.20 turns per 96-cell = 0.10 turns per full-res voxel (h_vx=2.0)
    coarse_96 = (0.20 * x)[None]
    # Valid gently curved phase field (always strictly monotone along X -> slope >= 0.075 turns/vx > 0.015)
    valid_phi_96 = (0.20 * x + 0.3 * torch.sin(0.2 * y))[None]
    ct_96 = torch.ones((1, 16, 16, 16), dtype=torch.bool)

    sums_ok, cnts_ok = losses.phase_monotonicity_sums(coarse_96, valid_phi_96, ct_96, 0.015, h_vx=2.0)
    assert float(sums_ok[0] / cnts_ok[0]) == 0.0
    assert float(sums_ok[1] / cnts_ok[1]) == 0.0

    # Inject a local Gaussian bubble into phi_96 that reverses gradient locally while coarse_96 stays smooth
    r2 = (z - 8.0).square() + (y - 8.0).square() + (x - 8.0).square()
    bubbled = (valid_phi_96[0] + 1.2 * torch.exp(-r2 / 3.0))[None].detach().requires_grad_(True)
    sums_b, cnts_b = losses.phase_monotonicity_sums(coarse_96, bubbled, ct_96, 0.015, h_vx=2.0)
    pen = sums_b[0] / cnts_b[0]
    rev = sums_b[1] / cnts_b[1]
    assert float(pen) > 0.0 and float(rev) > 0.0
    pen.backward()
    assert bubbled.grad is not None and bubbled.grad.abs().sum() > 0

    # End-to-end _V9TrainStepModule check with phase_coarse_mono_weight=2.0
    cfg = train.load_v9_config(None)
    cfg.update(
        pooled_phasor_grid=8,
        phase_crossing_weight=1.0,
        phase_monotonicity_weight=0.5,
        phase_coarse_mono_weight=2.0,
        phase_coarse_mono_margin=0.015,
        phasor_loss_weight=1.0,
        multiview_loss_weight=0.0,
    )
    model = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8)
    step_mod = train._V9TrainStepModule(model, compile_loss=False)
    B, S = 1, 32
    batch = {
        "ct": torch.randint(40, 220, (B, S, S, S), dtype=torch.uint8),
        "target_band": torch.randint(0, 255, (B, S, S, S), dtype=torch.uint8),
        "code": torch.ones((B, S, S, S), dtype=torch.uint8),
        "target_normal": torch.zeros((B, 3, S, S, S), dtype=torch.int8),
        "sheet_pts_zyx": torch.tensor([[[6.0 + i, 16.0, 10.0] for i in range(16)]], dtype=torch.float32),
        "sheet_normals": torch.tensor([[[0.0, 0.0, 1.0]] * 16], dtype=torch.float32),
        "sheet_valid": torch.ones((1, 16), dtype=torch.bool),
        "sheet_wrap_id": torch.tensor([0], dtype=torch.long),
        "sheet_cube_idx": torch.tensor([0], dtype=torch.long),
        "mv_has_pair": torch.tensor(False),
    }
    batch["target_normal"][:, 2] = 127
    loss, metrics = step_mod(batch, torch.device("cpu"), cfg, ema_model=None, band_guided_scale=1.0, mv_scale=0.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert "c_rev96" in metrics and "c_rev192" in metrics
    assert torch.isfinite(metrics["c_rev96"]) and torch.isfinite(metrics["c_rev192"])


def test_scroll_balance_min_count_caps_oversampling(tmp_path):
    """scroll_balance_min_count and pseudo_scroll_balance_min_count cap per-item weights on tiny scrolls."""
    # Human pool: scroll 0 has 10 windows, scroll 1 has 1000 windows
    pool = [{"scroll_idx": 0} for _ in range(10)] + [{"scroll_idx": 1} for _ in range(1000)]
    p_uncapped = dataset.AtlasV9Dataset._compute_pool_probs(pool, alpha=0.5, min_count=0)
    p_capped = dataset.AtlasV9Dataset._compute_pool_probs(pool, alpha=0.5, min_count=250)
    # Uncapped per-window weight ratio = sqrt(1000 / 10) = 10x
    assert math.isclose(float(p_uncapped[0] / p_uncapped[-1]), 10.0, rel_tol=1e-6)
    # Capped per-window weight ratio = sqrt(1000 / 250) = 2x
    assert math.isclose(float(p_capped[0] / p_capped[-1]), 2.0, rel_tol=1e-6)

    # Pseudo pool: unseen scroll with 4 cubes vs seen scroll with 400 cubes
    ct_path = tmp_path / "c.npy"
    sh_path = tmp_path / "s.npz"
    np.save(ct_path, np.zeros((32, 32, 32), dtype=np.uint8))
    np.savez_compressed(
        sh_path,
        pts_zyx=np.zeros((1, 4, 4, 3), dtype=np.float16),
        valid=np.ones((1, 4, 4), dtype=bool),
        wrap_id=np.array([0], dtype=np.int16),
    )
    def _train_base(scroll_name: str) -> tuple[int, int, int]:
        for t in range(200):
            low_xyz = (t * 1024 + 300, 300, 300)
            if dataset.split_window_tile(scroll_name, low_xyz, side=32) == "train":
                return (low_xyz[2], low_xyz[1], low_xyz[0])
        raise RuntimeError(f"No train tile found for {scroll_name}")

    tz_t, ty_t, tx_t = _train_base("PHercTiny")
    tz_b, ty_b, tx_b = _train_base("PHercBig")
    items = [
        {"scroll": "PHercTiny", "zyx": [tz_t + i, ty_t, tx_t], "ct_path": str(ct_path), "sheets_path": str(sh_path)}
        for i in range(4)
    ] + [
        {"scroll": "PHercBig", "zyx": [tz_b + i, ty_b, tx_b], "ct_path": str(ct_path), "sheets_path": str(sh_path)}
        for i in range(400)
    ]
    pm = tmp_path / "pm.json"
    pm.write_text(json.dumps({"block_size": 32, "items": items}))
    idx_data = {
        "side": 32,
        "scrolls": [{"scroll": "PHercBig", "volume": "unused", "patches": [], "z_cut": 100000}],
        "train_windows": [{"scroll_idx": 0, "low_xyz": [0, 0, 0], "n_patches": 1}],
        "val_windows": [],
    }
    ds_cap = dataset.AtlasV9Dataset(
        idx_data,
        "train",
        side=32,
        pseudo_manifests=[str(pm)],
        pseudo_prob=0.2,
        pseudo_scroll_balance_alpha=0.5,
        pseudo_scroll_balance_min_count=100,
        pseudo_unseen_boost=2.0,
    )
    # Per-cube ratio = (100^-0.5 * 2.0) / (400^-0.5 * 1.0) = 4.0 (instead of 20.0 uncapped!)
    assert math.isclose(float(ds_cap._pseudo_probs[0] / ds_cap._pseudo_probs[-1]), 4.0, rel_tol=1e-6)


def test_decoder_96_only_pixel_shuffle_and_warm_start():
    """Verify decoder_96_only removes 192^3 decoder blocks, uses 3D pixel shuffle for band,
    runs Q and PooledPhasorHead at 96^3, preserves exact outputs/grads, and warm-starts from 192^3 EMA."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import model, train as train_mod

    # 1) Exact 3D pixel shuffle sub-voxel placement & zero-init skip0 residual identity check
    head = model.PixelShuffle3dBandHead(8)
    with torch.no_grad():
        # Set net output to known channel index c = 4*dz + 2*dy + dx
        y_96 = torch.randn((1, 8, 2, 2, 2))
        skip0 = torch.randn((1, 32, 4, 4, 4))
        ct_std = torch.randn((1, 1, 4, 4, 4))
        # Zero-init skip0 residual must match base PixelShuffle output identically at init
        assert torch.equal(head(y_96), head(y_96, skip0, ct_std))
        y_shuffled = (
            torch.arange(8, dtype=torch.float32)
            .view(1, 8, 1, 1, 1)
            .expand(1, 8, 2, 2, 2)
            .view(1, 1, 2, 2, 2, 2, 2, 2)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .reshape(1, 1, 4, 4, 4)
        )
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    assert int(y_shuffled[0, 0, dz, dy, dx].item()) == 4 * dz + 2 * dy + dx

    # 2) Model build + forward + backward + phase_only + frozen down_projection
    m96 = model.AtlasV9Model(
        init_backbone="none",
        pooled_phasor_grid=4,
        vit_attention_mode="plane_axial_g3_369",
        freeze_down_projection=True,
        decoder_96_only=True,
    )
    assert not hasattr(m96.decoder, "block_192")
    assert not hasattr(m96.decoder, "proj_96")
    assert not hasattr(m96.decoder, "skip0_proj")
    assert isinstance(m96.heads["band"], model.PixelShuffle3dBandHead)

    ct = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
    out = m96(ct)
    assert out["band"].shape == (1, 1, 32, 32, 32)
    assert out["Q"].shape == (1, 5, 32, 32, 32)
    assert out["phi_96"].shape == (1, 1, 16, 16, 16)
    assert out["phi_192"].shape == (1, 1, 32, 32, 32)
    assert out["phasor_delta_96"].shape == (1, 1, 16, 16, 16)

    out_po = m96(ct, phase_only=True)
    assert set(out_po.keys()) == {"phi_96"} and out_po["phi_96"].shape == (1, 1, 16, 16, 16)

    loss = out["band"].square().mean() + out["Q"].square().mean() + out["phi_96"].square().mean() + out["phi_192"].square().mean()
    loss.backward()
    assert not any(p.grad is not None for p in m96.backbone.down_projection.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m96.heads["band"].parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m96.heads["Q"].parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m96.heads["phasor"].parameters())

    # 3) Warm-start from full 192^3 EMA checkpoint preserves shared ViT + 24/48/96 decoder weights
    m192 = model.AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, vit_attention_mode="full")
    fake_ck = {"ema_model": m192.state_dict(), "step": 100}
    train_mod._warm_start_from_ema(m96, fake_ck)
    assert torch.equal(m96.decoder.block_96.first.weight, m192.decoder.block_96.first.weight)
    assert torch.equal(m96.heads["phi_24"].weight, m192.heads["phi_24"].weight)
    assert torch.equal(m96.heads["phasor"].e0.first.weight, m192.heads["phasor"].e0.first.weight)


def test_midpoint_normal_a3_test_caps_points_and_phase_gt_1024():
    """Verify midpoint_normal_a3_test subsamples >256 pts and phase_gt_loss works cleanly at P=1024."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev).manual_seed(7)
    # Two parallel planes at x=10 and x=20 with 1024 points each
    yz = torch.rand((1024, 2), generator=g, device=dev) * 60.0 + 4.0
    pts_a = torch.cat([yz, torch.full((1024, 1), 10.0, device=dev)], dim=-1)
    pts_b = torch.cat([yz, torch.full((1024, 1), 20.0, device=dev)], dim=-1)
    nrm = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(1024, 3).contiguous()

    is_tan, min_dist = L.midpoint_normal_a3_test(pts_a, nrm, pts_b, nrm, max_pts=256)
    assert not is_tan
    assert abs(min_dist - 10.0) < 1.5

    # Verify phase_gt_loss + Huber solver runs cleanly on P=1024 (both certified and uncertified)
    phi_96 = torch.linspace(0.0, 6.0, 32, device=dev)[None, None, None, None, :].expand(1, 1, 32, 32, 32).clone().requires_grad_(True)
    phi_24 = torch.linspace(0.0, 6.0, 8, device=dev)[None, None, None, None, :].expand(1, 1, 8, 8, 8).clone().requires_grad_(True)
    pts = torch.stack([pts_a, pts_b], dim=0)  # (2, 1024, 3)
    nrms = torch.stack([nrm, nrm], dim=0)
    val = torch.ones((2, 1024), dtype=torch.bool, device=dev)
    cidx = torch.zeros((2,), dtype=torch.long, device=dev)
    for wids in (torch.tensor([0, 1], device=dev), torch.tensor([-1, -1], device=dev)):
        loss, metrics = L.phase_gt_loss(
            phi_96, phi_24, pts, nrms, val, cidx, wids,
            coord_shape=(64, 64, 64),
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert phi_96.grad is not None and torch.isfinite(phi_96.grad).all()
        phi_96.grad = None
        phi_24.grad = None


def test_phasor_mono_allows_widening_and_penalizes_airgap_reversals():
    """Verify phasor_refinement_loss leaves valid wrap widening (proj_slope=0.10*|grad(base)|)
    unpenalized under default mono_rel_margin=0.05 while penalizing localized low-slope reversals."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L

    s96 = 16
    s192 = 32
    x = torch.linspace(0.0, 1.0, s96)[None, None, None, None, :].expand(1, 1, s96, s96, s96)
    ct = torch.full((1, 1, s192, s192, s192), 120.0)
    pts = torch.tensor([[[16.0, 16.0, 16.0]]], dtype=torch.float32)
    valid = torch.ones((1, 1), dtype=torch.bool)
    cidx = torch.zeros((1,), dtype=torch.long)
    wids = torch.zeros((1,), dtype=torch.long)

    # Case 1: valid 10x wrap-spacing widening (proj_slope = 0.10 * |grad(base)|) -> exact 0 mono penalty
    base_steep = x * 1.6  # |grad(base)| ~ 0.053 wraps/vx
    delta_widen = (-0.90 * base_steep).clone().requires_grad_(True)
    _, m_widen = L.phasor_refinement_loss(
        base_steep, delta_widen, pts, valid, cidx, wids, ct,
        d2_weight=0.0, mono_weight=5.0,
    )
    assert float(m_widen["phasor_mono"].item()) == 0.0

    # Case 2: localized reversal pocket in a wide low-slope air gap (|grad(base)| ~ 0.0083 wraps/vx)
    base_gap = x * 0.25  # |grad(base)| ~ 0.0083 wraps/vx (< old 0.02 blind spot, > 0.003)
    delta_rev = torch.zeros_like(base_gap)
    delta_rev[:, :, 6:10, 6:10, 6:10] = -2.5 * (base_gap[:, :, 6:10, 6:10, 6:10] - base_gap[:, :, 6:10, 6:10, 6:7])
    delta_rev = delta_rev.clone().requires_grad_(True)
    loss_rev, m_rev = L.phasor_refinement_loss(
        base_gap, delta_rev, pts, valid, cidx, wids, ct,
        d2_weight=0.0, mono_weight=5.0,
    )
    assert float(m_rev["phasor_mono"].item()) > 1e-4
    loss_rev.backward()
    assert delta_rev.grad is not None and torch.isfinite(delta_rev.grad).all()
    assert float(delta_rev.grad.abs().max().item()) > 0.0


def test_wsd_poly_schedule_decays_from_full_lr():
    from vesuvius.neural_tracing.winding_models.atlas_surface import train as T

    def scales(step, **kw):
        return T.compute_lr_scales(
            step, 30000, warmup=200, backbone_delay=0, backbone_ramp=1, schedule="wsd_poly", decay_steps=25500, **kw)

    assert scales(4500) == (1.0, 1.0)
    assert 0.9999 < scales(4501)[0] < 1.0
    assert scales(17250)[0] == pytest.approx(0.05 + 0.95 * 0.5 ** 0.9)
    assert scales(17250, decay_power=2.0)[1] == pytest.approx(0.05 + 0.95 * 0.25)
    assert scales(30000) == pytest.approx((0.05, 0.05))


def test_wsd_schedule_and_macro_mono_airgap_laplacian():
    """Verify WSD LR schedule, base macro-monotonicity, and air-gap harmonic Laplacian."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L, train as T

    # 1) WSD schedule: constant when decay_steps=0, flat-then-decay when decay_steps>0
    dh1, bb1 = T.compute_lr_scales(5000, 10000, warmup=200, backbone_delay=0, backbone_ramp=200, schedule="wsd", decay_steps=0)
    dh2, bb2 = T.compute_lr_scales(10000, 10000, warmup=200, backbone_delay=0, backbone_ramp=200, schedule="wsd", decay_steps=0)
    assert dh1 == 1.0 and bb1 == 1.0 and dh2 == 1.0 and bb2 == 1.0
    dh_flat, _ = T.compute_lr_scales(7500, 10000, warmup=200, backbone_delay=0, backbone_ramp=200, schedule="wsd", decay_steps=2500)
    dh_mid, _ = T.compute_lr_scales(8750, 10000, warmup=200, backbone_delay=0, backbone_ramp=200, schedule="wsd", decay_steps=2500)
    dh_end, _ = T.compute_lr_scales(10000, 10000, warmup=200, backbone_delay=0, backbone_ramp=200, schedule="wsd", decay_steps=2500)
    assert dh_flat == 1.0 and 0.45 < dh_mid < 0.60 and abs(dh_end - 0.05) < 1e-6

    # 2) Base phi_96 air-gap bubble: detected by macro_mono and airgap_laplacian; band_p=1 pays 0 airgap_lap
    s96 = 24
    s192 = 48
    x = torch.linspace(0.0, 2.0, s96)[None, None, None, None, :].expand(1, 1, s96, s96, s96)
    zz, yy, xx = torch.meshgrid(
        torch.arange(s96, dtype=torch.float32),
        torch.arange(s96, dtype=torch.float32),
        torch.arange(s96, dtype=torch.float32),
        indexing="ij",
    )
    bubble = 0.6 * torch.exp(-((zz - 12.0) ** 2 + (yy - 12.0) ** 2 + (xx - 12.0) ** 2) / (2.0 * 1.8 ** 2))
    phi_bub = (x + bubble[None, None]).clone().requires_grad_(True)
    ct = torch.full((1, 1, s192, s192, s192), 120.0)
    Q = torch.zeros((1, 5, s96, s96, s96))
    band_void = torch.zeros((1, 1, s96, s96, s96))
    band_sheet = torch.ones((1, 1, s96, s96, s96))

    loss_void, m_void = L.phase_geom_reg_loss(
        phi_bub, None, None, Q, band_void, ct,
        d2_weight=0.0, pyr_res_weight=0.0, tan_weight=0.0, gfloor_weight=0.0,
        airgap_laplacian_weight=1.0, macro_mono_weight=3.0,
    )
    assert float(m_void["base_macro_mono"].item()) > 1e-4
    assert float(m_void["base_macro_rev"].item()) > 0.0
    assert float(m_void["phase_airgap_lap"].item()) > 1e-4
    loss_void.backward()
    assert phi_bub.grad is not None and torch.isfinite(phi_bub.grad).all()
    assert float(phi_bub.grad.abs().max().item()) > 0.0

    # On pure papyrus (band_p == 1), air-gap Laplacian weight is exact 0.0
    _, m_sheet = L.phase_geom_reg_loss(
        phi_bub.detach(), None, None, Q, band_sheet, ct,
        d2_weight=0.0, pyr_res_weight=0.0, tan_weight=0.0, gfloor_weight=0.0,
        airgap_laplacian_weight=1.0, macro_mono_weight=0.0,
    )
    assert float(m_sheet["phase_airgap_lap"].item()) == 0.0

    # 3) Phasor macro-mono detects a base_96 bubble at delta=0 and drops to 0 when delta cancels the bubble!
    pts = torch.tensor([[[24.0, 24.0, 24.0]]], dtype=torch.float32)
    valid = torch.ones((1, 1), dtype=torch.bool)
    cidx = torch.zeros((1,), dtype=torch.long)
    wids = torch.zeros((1,), dtype=torch.long)
    _, m_zero = L.phasor_refinement_loss(
        phi_bub.detach(), torch.zeros_like(phi_bub), pts, valid, cidx, wids, ct,
        d2_weight=0.0, mono_weight=8.0,
    )
    _, m_fixed = L.phasor_refinement_loss(
        phi_bub.detach(), -bubble[None, None], pts, valid, cidx, wids, ct,
        d2_weight=0.0, mono_weight=8.0,
    )
    assert float(m_zero["phasor_mono"].item()) > 1e-4 and float(m_zero["phasor_rev"].item()) > 0.0
    assert float(m_fixed["phasor_mono"].item()) == 0.0 and float(m_fixed["phasor_rev"].item()) == 0.0


def test_phasor_native_grid_d2_airgap_boost_and_q_guided_tan():
    """Verify native-grid phasor_d2 ignores linear ramps, boosts void blobs 4x, and Q-guided
    phasor_tan penalizes tangential scallops while leaving pure normal shifts unpenalized."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import losses as L

    # 24^3 = 4^3 * 6 (same stride=6 as 96^3 / 16^3!)
    s96, s192, g = 24, 48, 4
    ct = torch.full((1, 1, s192, s192, s192), 120.0)
    pts = torch.tensor([[[24.0, 24.0, 24.0]]], dtype=torch.float32)
    valid = torch.ones((1, 1), dtype=torch.bool)
    cidx = torch.zeros((1,), dtype=torch.long)
    wids = torch.zeros((1,), dtype=torch.long)
    x = torch.linspace(0.0, 2.0, s96)[None, None, None, None, :].expand(1, 1, s96, s96, s96)
    y = torch.linspace(0.0, 2.0, s96)[None, None, None, :, None].expand(1, 1, s96, s96, s96)

    # 1) Linear ramp in delta -> exact 0 native-grid d2
    _, m_lin = L.phasor_refinement_loss(
        x, 0.25 * x, pts, valid, cidx, wids, ct,
        band_p=torch.zeros((1, 1, s96, s96, s96)), phasor_grid=g, d2_weight=1.5, mono_weight=0.0,
    )
    assert float(m_lin["phasor_d2"].item()) < 1e-10

    # 2) Isolated coarse cell blob -> 4x larger d2 in empty air gap (band_p=0) than papyrus (band_p=1)
    blob = torch.zeros((1, 1, s96, s96, s96))
    blob[:, :, 6:12, 6:12, 6:12] = 0.25
    _, m_sheet = L.phasor_refinement_loss(
        x, blob, pts, valid, cidx, wids, ct,
        band_p=torch.ones((1, 1, s96, s96, s96)), phasor_grid=g, d2_weight=1.5, airgap_d2_boost=3.0, mono_weight=0.0,
    )
    _, m_gap = L.phasor_refinement_loss(
        x, blob, pts, valid, cidx, wids, ct,
        band_p=torch.zeros((1, 1, s96, s96, s96)), phasor_grid=g, d2_weight=1.5, airgap_d2_boost=3.0, mono_weight=0.0,
    )
    assert float(m_sheet["phasor_d2"].item()) > 1e-3
    assert abs(float(m_gap["phasor_d2"].item()) / float(m_sheet["phasor_d2"].item()) - 4.0) < 1e-4

    # 3) Q-guided phasor_tan: sheet normal = +x -> Q = n n^T - I/3 = diag(-1/3, -1/3, +2/3)
    # 5-ch traceless symmetric order: (q_zz, q_yy, q_zy, q_zx, q_yx)
    Q_x = torch.zeros((1, 5, s96, s96, s96))
    Q_x[:, 0] = -1.0 / 3.0
    Q_x[:, 1] = -1.0 / 3.0
    band_hi = torch.ones((1, 1, s96, s96, s96))

    # Pure normal shift along x -> tangential grad = 0
    _, m_norm = L.phasor_refinement_loss(
        x, 0.2 * x, pts, valid, cidx, wids, ct,
        Q_pred=Q_x, band_p=band_hi, phasor_grid=g, d2_weight=0.0, tan_weight=5.0, mono_weight=0.0,
    )
    assert float(m_norm["phasor_tan"].item()) < 1e-5

    # Tangential scallop along y (orthogonal to normal x) -> strong phasor_tan penalty + finite grad
    delta_wig = (0.3 * torch.sin(3.0 * y)).clone().requires_grad_(True)
    loss_wig, m_wig = L.phasor_refinement_loss(
        x, delta_wig, pts, valid, cidx, wids, ct,
        Q_pred=Q_x, band_p=band_hi, phasor_grid=g, d2_weight=0.0, tan_weight=5.0, mono_weight=0.0,
    )
    assert float(m_wig["phasor_tan"].item()) > 1e-3
    loss_wig.backward()
    assert delta_wig.grad is not None and torch.isfinite(delta_wig.grad).all()
    assert float(delta_wig.grad.abs().max().item()) > 0.0






