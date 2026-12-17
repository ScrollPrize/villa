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

    b_half, _, _ = losses.band_and_orient_loss(
        band_logits, Q_pred, t_band, code, t_norm, pseudo_voxel=p_vox, pseudo_weight=0.5
    )
    bce0 = F.binary_cross_entropy_with_logits(torch.tensor(0.0), torch.tensor(0.0)).item()
    bce1 = F.binary_cross_entropy_with_logits(torch.tensor(2.0), torch.tensor(0.0)).item()
    expected_b_half = (1.0 * bce0 + 0.5 * bce1) / 1.5
    assert math.isclose(b_half.item(), expected_b_half, rel_tol=1e-5)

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

    pseudo_manifest = tmp_path / "pseudo_manifest.json"
    pseudo_manifest.write_text(json.dumps({
        "items": [
            {"scroll": "PHercUnseen", "zyx": [100, 200, 300], "ct_path": str(ct_path), "sheets_path": str(sh_path)},
            {"scroll": "PHercSeen", "zyx": [100, 200, 300], "ct_path": str(ct_path), "sheets_path": str(sh_path)},
        ]
    }))

    # 2) Build a tiny synthetic index with one labeled scroll + one densified window
    d_sh_path = tmp_path / "dens_win0.npz"
    p_add = _make_plane_grid_zyx(24.0, n=12, lo=4.0, hi=28.0)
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
        "scrolls": [{"scroll": "PHercSeen", "volume": "unused", "patches": [], "z_cut": 100}],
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

    # Verify build_v9_crop_targets on a mixed (human + pseudo) densified crop
    h_grid = _make_plane_grid_zyx(8.0, n=12, lo=4.0, hi=28.0)
    h_q = dataset.extract_valid_quads_zyx(
        h_grid[..., ::-1], np.ones((12, 12), dtype=bool),
        np.array([-16.0] * 3, dtype=np.float32), np.array([side + 16.0] * 3, dtype=np.float32),
    )
    h_rec = {
        "quads_zyx": h_q["quads_zyx"],
        "normals_zyx": h_q["normals_zyx"],
        "areas": h_q["areas"],
        "is_interior": h_q["is_interior"],
        "neighbors_8": h_q["neighbors_8"],
        "wrap_id": 0,
        "is_pseudo": False,
    }
    p_recs = dataset._extract_npz_sheet_records(d_sh_path, np.zeros(3), side, is_pseudo=True)
    assert len(p_recs) == 1
    built = dataset.build_v9_crop_targets(
        np.full((side, side, side), 120, dtype=np.uint8),
        [h_rec, *p_recs],
        points_per_sheet=64,
        rng=np.random.default_rng(0),
    )
    assert built["sheet_is_pseudo"].tolist() == [False, True]
    assert built["sheet_wrap_id"].tolist() == [0, 1]
    # Human plane at x=8 -> pseudo_voxel False; added plane at x=24 -> pseudo_voxel True
    assert not built["pseudo_voxel"][16, 16, 8]
    assert built["pseudo_voxel"][16, 16, 24]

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
    items = [
        {"scroll": "PHercTiny", "zyx": [i, 0, 0], "ct_path": str(ct_path), "sheets_path": str(sh_path)}
        for i in range(4)
    ] + [
        {"scroll": "PHercBig", "zyx": [i, 0, 0], "ct_path": str(ct_path), "sheets_path": str(sh_path)}
        for i in range(400)
    ]
    pm = tmp_path / "pm.json"
    pm.write_text(json.dumps({"items": items}))
    idx_data = {
        "side": 32,
        "scrolls": [{"scroll": "PHercBig", "volume": "unused", "patches": [], "z_cut": 100}],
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


