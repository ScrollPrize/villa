"""Comprehensive unit and regression test suite for atlas_joint_192_v9."""
from __future__ import annotations

import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
    assign_window_wrap_ids,
    compute_z_cut,
    count_hysteresis_peaks,
    extract_valid_quads_zyx,
    repartition_highz_index,
    solve_scroll_patch_graph,
    trace_ballistic_streamlines_cube,
)


def test_highz_repartition_strict_exclusion_and_balanced_val():
    """Verify train strictly satisfies z0 + side + jitter + margin <= z_cut and val_highz >= z_cut + 64."""
    side = 192
    jitter = 20
    margin = 8
    z_max = 9000
    z_cut = compute_z_cut(z_max)  # 6000
    assert z_cut == 6000

    # Create windows spanning train, buffer, and high-Z across 2 scrolls
    wins = []
    for s_idx in range(2):
        for z0 in (1000, 3000, 5780, 5781, 5990, 6000, 6063, 6064, 7500, 8200):
            wins.append({"scroll_idx": s_idx, "low_xyz": [1000, 1000, z0], "n_patches": 3, "wrap_ids": {"0": 1}})
    raw = {
        "side": side,
        "scrolls": [
            {"scroll": "ScrollA", "volume": "volA", "patches": []},
            {"scroll": "ScrollB", "volume": "volB", "patches": []},
        ],
        "train_windows": wins,
        "val_windows": [{"scroll_idx": 0, "low_xyz": [1000, 1000, 7500], "n_patches": 3}],  # duplicate
    }
    out = repartition_highz_index(
        raw, {0: [z_max, 5000, 5000], 1: [z_max, 5000, 5000]},
        jitter_vx=jitter, margin=margin, val_buffer_z=64, max_val_windows=10, verbose=False,
    )
    assert out["scrolls"][0]["vol_shape_zyx"] == [z_max, 5000, 5000]
    assert out["scrolls"][0]["z_cut"] == z_cut
    # Every train window strictly below z_cut even with max jitter + margin, and legacy wrap_ids stripped
    for w in out["train_windows"]:
        assert w["low_xyz"][2] + side + jitter + margin <= z_cut
        assert "wrap_ids" not in w
    # Every high-Z val pool window strictly >= z_cut + 64
    for w in out["val_highz_pool"]:
        assert w["low_xyz"][2] >= z_cut + 64
    # Buffer windows (5781..6063) must appear in neither train nor val
    all_z = {w["low_xyz"][2] for w in out["train_windows"] + out["val_highz_pool"] + out["val_tile_pool"]}
    for buf_z in (5781, 5990, 6000, 6063):
        assert buf_z not in all_z


def test_hysteresis_and_ballistic_cavity_coasting():
    """Verify ballistic coasting crosses a 40-vx low-band_p cavity with noisy normals and agrees on delta=1."""
    # 1D hysteresis check: clean peak, cavity, and weak delamination disagreement
    clean_1 = np.array([0.9, 0.7, 0.3, 0.05, 0.05, 0.05, 0.4, 0.85])
    assert count_hysteresis_peaks(clean_1, 0.60, 0.20) == 1
    assert count_hysteresis_peaks(clean_1, 0.50, 0.35) == 1

    clean_2 = np.array([0.9, 0.1, 0.85, 0.1, 0.9])
    assert count_hysteresis_peaks(clean_2, 0.60, 0.20) == 2
    assert count_hysteresis_peaks(clean_2, 0.50, 0.35) == 2

    # Delamination sub-peak (0.55) with shallow valley (0.28): strict=1, loose=2 -> abstains!
    delam = np.array([0.9, 0.28, 0.55, 0.10, 0.92])
    assert count_hysteresis_peaks(delam, 0.60, 0.20) == 1
    assert count_hysteresis_peaks(delam, 0.50, 0.35) == 2

    # 3D synthetic volume with 3 parallel wraps along Z:
    #   patch 0 at z=20, patch 1 at z=60 (40-vx empty cavity with noisy garbage normals!), patch 2 at z=72
    side = 96
    zz = np.arange(side, dtype=np.float32)[:, None, None]
    band_p = (
        np.exp(-0.5 * ((zz - 20.0) / 1.5) ** 2)
        + np.exp(-0.5 * ((zz - 60.0) / 1.5) ** 2)
        + np.exp(-0.5 * ((zz - 72.0) / 1.5) ** 2)
    )
    band_p = np.broadcast_to(band_p, (side, side, side)).astype(np.float32).copy()
    ct = np.full((side, side, side), 128, dtype=np.uint8)

    # Corrupt normals inside the empty cavity (band_p < 0.25) with pure orthogonal sideways noise!
    normal_zyx = np.zeros((3, side, side, side), dtype=np.float32)
    normal_zyx[0] = 1.0  # true normal +Z
    cavity = band_p < 0.25
    normal_zyx[0, cavity] = 0.0
    normal_zyx[2, cavity] = 1.0  # pure sideways noise in cavity — ballistic coasting must ignore it!

    def _plane_patch(z_val: float, normal_sign: float = 1.0) -> dict[str, np.ndarray]:
        yy, xx = np.meshgrid(np.linspace(12.0, 84.0, 30), np.linspace(12.0, 84.0, 30), indexing="ij")
        pts = np.stack([np.full_like(yy, z_val), yy, xx], axis=-1).reshape(-1, 3).astype(np.float32)
        nrm = np.zeros_like(pts)
        nrm[:, 0] = normal_sign
        return {"pts_zyx": pts, "normals_zyx": nrm, "seed_pts": pts[::9], "seed_nrms": nrm[::9]}

    # Give patch 1 FLIPPED intrinsic normal (-Z) to test relative orientation o_i handling!
    patches_data = {
        10: _plane_patch(20.0, normal_sign=1.0),
        20: _plane_patch(60.0, normal_sign=-1.0),
        30: _plane_patch(72.0, normal_sign=1.0),
    }
    obs, _ = trace_ballistic_streamlines_cube(
        band_p, normal_zyx, ct, patches_data, seeds_per_patch=64, max_steps=160, rng=np.random.default_rng(7)
    )
    assign, diag = solve_scroll_patch_graph(obs, min_rays=24, min_consensus=0.85)
    assert set(assign.keys()) == {10, 20, 30}
    assert diag["n_cycle_rejected"] == 0
    # Relative wrap IDs must be consecutive 0, 1, 2 (or 2, 1, 0) regardless of patch 20's flipped normal!
    k10, k20, k30 = assign[10][2], assign[20][2], assign[30][2]
    assert abs(k20 - k10) == 1
    assert abs(k30 - k20) == 1
    assert abs(k30 - k10) == 2


def test_scroll_graph_cycle_consistency_rejects_bad_edge():
    """Verify inconsistent cycle k_AC != k_AB + k_BC drops the bad edge and preserves clean ones."""
    obs = []
    # Clean triangle 0 -> 1 (+1), 1 -> 2 (+1), 0 -> 2 (+2) with strong support (40 rays each),
    # plus a corrupted edge 0 -> 3 (+5, 25 rays) contradicting 1 -> 3 (+1, 50 rays) & 2 -> 3 (+0? no, use 0->1:+1, 1->3:+1, 0->3:+3)
    def _add_bidir(a, b, delta, n_rays, dir_a=1, dir_b=1):
        for _ in range(n_rays):
            obs.append({"p_a": a, "p_b": b, "dir_a": dir_a, "dir_b": dir_b, "c_strict": delta, "c_loose": delta})
            obs.append({"p_a": b, "p_b": a, "dir_a": -dir_b, "dir_b": -dir_a, "c_strict": delta, "c_loose": delta})

    _add_bidir(0, 1, 1, 60)
    _add_bidir(1, 2, 1, 60)
    _add_bidir(0, 2, 2, 60)
    _add_bidir(1, 3, 2, 60)
    _add_bidir(2, 3, 1, 60)
    # Corrupted edge 0 <-> 3 claiming delta=5 (should be 3!) with weaker support (30 rays)
    _add_bidir(0, 3, 5, 30)

    assign, diag = solve_scroll_patch_graph(obs, min_rays=24, min_consensus=0.85)
    assert diag["n_cycle_rejected"] >= 1
    assert set(assign.keys()) == {0, 1, 2, 3}
    ks = [assign[i][2] for i in range(4)]
    assert ks == [0, 1, 2, 3] or ks == [3, 2, 1, 0]

    # Verify assign_window_wrap_ids picks single largest component and shifts min_k to 0
    wins = [{"scroll_idx": 0, "low_xyz": [0, 0, 0], "n_patches": 3}]
    n_cw, n_adj = assign_window_wrap_ids(wins, {0: assign}, {0: [1, 2, 3]})
    assert n_cw == 1 and n_adj == 2
    assert set(wins[0]["wrap_ids"].values()) == {0, 1, 2}


def test_extract_valid_quads_interior_erosion_no_shared_edge_holes():
    """Interior quad erosion rejects only open patch boundaries, keeping all interior quads intact."""
    # 6x6 vertex grid -> 5x5 quads; interior (1-cell eroded) is 3x3 = 9 quads
    uu, vv = np.meshgrid(np.arange(6, dtype=np.float32) * 3.0, np.arange(6, dtype=np.float32) * 3.0, indexing="ij")
    xyz = np.stack([uu, vv, np.full_like(uu, 10.0)], axis=-1)
    valid = np.ones((6, 6), dtype=bool)
    q = extract_valid_quads_zyx(xyz, valid, np.array([0.0, 0.0, 0.0]), np.array([30.0, 30.0, 30.0]))
    assert q["quads_zyx"].shape == (25, 4, 3)
    assert int(q["is_interior"].sum()) == 9
    assert np.allclose(np.abs(q["normals_zyx"][:, 0]), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Step 1: Unified 3-Head Model, Q Tensor, Closed-Form 3x3 Eigen, O_h Equivariance
# ---------------------------------------------------------------------------


def test_Q_tensor_closed_form_eigen_and_oh_equivariance():
    """Verify normal_to_Q, closed-form 3x3 eigendecomp vs torch.linalg.eigh, and O_h equivariance."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
        Q_to_matrix,
        apply_oh_to_Q,
        apply_oh_to_vol,
        eigendecomp_Q_3x3,
        invert_oh_to_vol,
        normal_to_Q,
    )

    rng = torch.Generator().manual_seed(1234)
    # 1) Exact rank-1 recovery on random unit normals + axis-aligned normals
    n_rand = torch.randn((512, 3), generator=rng)
    n_axes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    n_all = torch.nn.functional.normalize(torch.cat([n_rand, n_axes], dim=0), dim=-1)
    Q_rank1 = normal_to_Q(n_all, channel_dim=-1)
    # Sign invariance: Q(-n) == Q(n)
    assert torch.allclose(Q_rank1, normal_to_Q(-n_all, channel_dim=-1), atol=1e-6)
    vec, aniso, lam1, lam2 = eigendecomp_Q_3x3(Q_rank1, channel_dim=-1)
    cos_abs = (vec * n_all).sum(dim=-1).abs()
    assert float(cos_abs.min().item()) > 0.99999
    assert torch.allclose(aniso, torch.ones_like(aniso), atol=5e-4)
    assert torch.allclose(lam1, torch.ones_like(lam1), atol=5e-4)
    assert torch.allclose(lam2, torch.zeros_like(lam2), atol=5e-4)

    # 2) General random traceless symmetric 3x3 matrices vs torch.linalg.eigh
    Q_gen = torch.randn((2048, 5), generator=rng)
    M_T = Q_to_matrix(Q_gen, channel_dim=-1, add_identity_third=True)
    evals_ref, evecs_ref = torch.linalg.eigh(M_T)  # ascending
    vec_g, aniso_g, lam1_g, lam2_g = eigendecomp_Q_3x3(Q_gen, channel_dim=-1)
    assert torch.allclose(lam1_g, evals_ref[:, 2], atol=5e-4)
    assert torch.allclose(lam2_g, evals_ref[:, 1], atol=5e-4)
    assert torch.allclose(aniso_g, (evals_ref[:, 2] - evals_ref[:, 1]).clamp(0.0, 1.0), atol=5e-4)
    well_sep = (evals_ref[:, 2] - evals_ref[:, 1]) > 1e-3
    cos_ref = (vec_g[well_sep] * evecs_ref[well_sep, :, 2]).sum(dim=-1).abs()
    assert float(cos_ref.min().item()) > 0.9999

    # 3) Isotropic Q == 0 must return finite unit vector and aniso == 0
    Q_zero = torch.zeros((4, 5))
    vec_z, aniso_z, lam1_z, lam2_z = eigendecomp_Q_3x3(Q_zero, channel_dim=-1)
    assert torch.isfinite(vec_z).all()
    assert torch.allclose(vec_z.norm(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.allclose(aniso_z, torch.zeros(4), atol=1e-6)

    # 4) O_h equivariance: apply_oh_to_Q(normal_to_Q(n)) == normal_to_Q(P n)
    n_vol = torch.nn.functional.normalize(torch.randn((2, 3, 8, 8, 8), generator=rng), dim=1)
    Q_vol = normal_to_Q(n_vol, channel_dim=1)
    for flips in ((True, False, False), (False, True, True), (True, True, True)):
        for perm in ((0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)):
            # Round-trip volume inverse
            assert torch.equal(invert_oh_to_vol(apply_oh_to_vol(n_vol, flips, perm), flips, perm), n_vol)
            # Transform normal field directly
            n_t = apply_oh_to_vol(n_vol, flips, perm).clone()
            for ax, fl in enumerate(flips):
                if fl:
                    n_t[:, ax] = -n_t[:, ax]
            n_t = n_t[:, list(perm)]
            Q_expected = normal_to_Q(n_t, channel_dim=1)
            Q_actual = apply_oh_to_Q(Q_vol, flips, perm)
            assert torch.allclose(Q_actual, Q_expected, atol=1e-5)


def test_atlas_v9_model_architecture_fp32_pyramid_and_param_groups():
    """Verify base-DINOvol auto-norm init, no ConvTranspose3d, 4 param groups, FP32 zero-centered pyramid."""
    import torch
    from torch import nn
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
        AtlasV9Model,
        align_phase_circular_3d,
        sample_volume_points,
    )
    from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d

    model = AtlasV9Model(init_backbone="none", grad_checkpointing=False)
    # Zero ConvTranspose3d modules anywhere in the clean decoder
    assert not any(isinstance(m, nn.ConvTranspose3d) for m in model.modules())
    # Backbone must stay in eval mode even after model.train()
    model.train()
    assert not model.backbone.training
    # down_projection, all 10 blocks, and norm are trainable; unused mask/cls tokens stay frozen
    assert all(p.requires_grad for p in model.backbone.down_projection.parameters())
    assert all(p.requires_grad for p in model.backbone.blocks.parameters())
    assert all(p.requires_grad for p in model.backbone.norm.parameters())
    for unused_name in ("mask_token", "cls_token", "storage_tokens", "local_cls_norm", "cls_norm"):
        attr = getattr(model.backbone, unused_name, None)
        if isinstance(attr, nn.Parameter):
            assert not attr.requires_grad
        elif isinstance(attr, nn.Module):
            assert not any(p.requires_grad for p in attr.parameters())

    groups = model.parameter_groups()
    assert [g["name"] for g in groups] == ["down_projection", "backbone", "decoder", "heads"]
    assert all(len(g["params"]) > 0 for g in groups)

    # Forward pass at 32^3 (multiple of 8) -> check shapes, FP32 pyramid, zero-centering, zero-init residuals
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cuda":
        model.enable_channels_last_3d()
    ct = torch.randint(10, 240, (2, 32, 32, 32), dtype=torch.uint8, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(ct)

    assert set(out.keys()) == {"band", "Q", "phi_24_c", "delta_phi_48", "delta_phi_96", "phi_96"}
    assert out["band"].shape == (2, 1, 32, 32, 32)
    assert out["Q"].shape == (2, 5, 32, 32, 32)
    assert out["phi_24_c"].shape == (2, 1, 4, 4, 4)
    assert out["delta_phi_48"].shape == (2, 1, 8, 8, 8)
    assert out["delta_phi_96"].shape == (2, 1, 16, 16, 16)
    assert out["phi_96"].shape == (2, 1, 16, 16, 16)
    # Explicit FP32 even under bf16 autocast
    for k in ("band", "Q", "phi_24_c", "delta_phi_48", "delta_phi_96", "phi_96"):
        assert out[k].dtype == torch.float32
    # Exact zero-init residuals at step 0 and per-cube zero-centering
    assert float(out["delta_phi_48"].abs().max().item()) == 0.0
    assert float(out["delta_phi_96"].abs().max().item()) == 0.0
    assert float(out["phi_24_c"].mean(dim=(2, 3, 4)).abs().max().item()) < 1e-5
    assert float(out["phi_96"].mean(dim=(2, 3, 4)).abs().max().item()) < 1e-5

    # Verify align_corners=False sample_volume_points matches trilinear_upsample_3d identically
    phi_up = trilinear_upsample_3d(out["phi_96"], (32, 32, 32))
    pts = torch.randint(0, 32, (2, 64, 3), device=device).float()
    samp_direct = sample_volume_points(out["phi_96"], pts, coord_shape=(32, 32, 32))[..., 0]
    samp_up = phi_up[
        torch.arange(2, device=device)[:, None], 0, pts[..., 0].long(), pts[..., 1].long(), pts[..., 2].long()
    ]
    assert torch.allclose(samp_direct, samp_up, atol=1e-5)

    # Verify ridge-weighted align_phase_circular_3d recovers exact offset
    z_lin = torch.arange(32, device=device, dtype=torch.float32)[None, None, :, None, None].expand(1, 1, 32, 32, 32)
    phi_true = z_lin / 8.0
    band_p = torch.exp(-0.5 * ((phi_true - phi_true.round()) / 0.12) ** 2)
    phi_shifted = phi_true + 0.37
    phi_al, c_est, circ_r = align_phase_circular_3d(phi_shifted, band_p, band_thresh=0.50)
    assert abs(float(c_est.item()) - 0.37) < 0.01
    assert float(circ_r.item()) > 0.90
    assert float((phi_al - phi_true).abs().max().item()) < 0.01

