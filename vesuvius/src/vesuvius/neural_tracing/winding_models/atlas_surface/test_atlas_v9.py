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

    # Verify GPU-accelerated ballistic streamline tracer matches CPU identically!
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
        trace_ballistic_streamlines_cube_gpu,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    field_4ch = torch.cat([
        torch.from_numpy(band_p)[None, None],
        torch.from_numpy(normal_zyx)[None],
    ], dim=1).to(dev)
    ct_t = torch.from_numpy(ct).to(dev)
    obs_g, _ = trace_ballistic_streamlines_cube_gpu(
        field_4ch, ct_t, patches_data, seeds_per_patch=64, max_steps=160, rng=np.random.default_rng(7)
    )
    assert len(obs_g) == len(obs)
    key_fn = lambda o: (o["p_a"], o["p_b"], o["dir_a"], o["dir_b"], o["c_strict"], o["c_loose"])
    assert sorted(key_fn(o) for o in obs_g) == sorted(key_fn(o) for o in obs)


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


def test_certify_wrap_ids_v9_guards_phi_group_grazing_and_k_collision():
    """Verify all 5 v9 certification guards: jumping-sheet filter, grazing rejection, dual-oracle phi,
    ATLAS-30K group_uuid consistency/propagation, and in-cube normal-stacking k-collision guard."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
        filter_jumping_patches_phi,
    )

    side = 64
    zz = np.arange(side, dtype=np.float32)[:, None, None]
    # True wraps at z=16 (phi=0), z=32 (phi=1), z=48 (phi=2) -> phi = (z - 16) / 16
    phi_vol = np.broadcast_to((zz - 16.0) / 16.0, (side, side, side)).astype(np.float32).copy()
    # Fused gap between z=32 and z=48: band_p stays high (0.55) so hysteresis misses the valley!
    band_p = np.exp(-0.5 * ((zz - 16.0) / 1.5) ** 2) + np.exp(-0.5 * ((zz - 32.0) / 1.5) ** 2) + np.exp(-0.5 * ((zz - 48.0) / 1.5) ** 2)
    band_p = np.broadcast_to(band_p, (side, side, side)).astype(np.float32).copy()
    band_p[32:49] = np.maximum(band_p[32:49], 0.55)  # fused sheets 1 & 2 -> hysteresis sees 1 peak instead of 2!
    ct = np.full((side, side, side), 128, dtype=np.uint8)
    normal_zyx = np.zeros((3, side, side, side), dtype=np.float32)
    normal_zyx[0] = 1.0

    def _plane(z_val: float, tilted_normal: tuple[float, float, float] = (1.0, 0.0, 0.0)):
        yy, xx = np.meshgrid(np.linspace(10.0, 54.0, 22), np.linspace(10.0, 54.0, 22), indexing="ij")
        pts = np.stack([np.full_like(yy, z_val), yy, xx], axis=-1).reshape(-1, 3).astype(np.float32)
        nv = np.array(tilted_normal, dtype=np.float32)
        nv /= np.linalg.norm(nv)
        nrm = np.broadcast_to(nv[None, :], pts.shape).copy()
        return {"pts_zyx": pts, "normals_zyx": nrm, "seed_pts": pts[::4], "seed_nrms": nrm[::4]}

    # 1) Jumping sheet spans z=16..34 (phi=0.0..1.125) -> must be flagged & excluded!
    yy, xx = np.meshgrid(np.linspace(10.0, 54.0, 22), np.linspace(10.0, 54.0, 22), indexing="ij")
    z_jump = 16.0 + 18.0 * (yy - 10.0) / 44.0
    pts_jump = np.stack([z_jump, yy, xx], axis=-1).reshape(-1, 3).astype(np.float32)
    nrm_jump = np.zeros_like(pts_jump); nrm_jump[:, 0] = 1.0
    pdata = {
        0: _plane(16.0),
        1: _plane(32.0),
        2: _plane(48.0),
        9: {"pts_zyx": pts_jump, "normals_zyx": nrm_jump, "seed_pts": pts_jump[::4], "seed_nrms": nrm_jump[::4]},
        # Grazing target patch (normal perpendicular to +Z ray!) -> must be rejected by min_arrive_dot!
        8: _plane(24.0, tilted_normal=(0.05, 1.0, 0.0)),
    }
    clean, jumping, _ = filter_jumping_patches_phi(pdata, phi_vol, max_phi_span=0.65, max_phi_iqr=0.35)
    assert jumping == [9]
    assert set(clean.keys()) == {0, 1, 2, 8}

    # 2) Trace with strict dual-oracle (band_p hysteresis == phi_192) + grazing filter:
    #   - 0 <-> 8 has grazing |dot|=0.05 < 0.70 -> zero accepted hits
    #   - 0 <-> 2 has fused gap (band_p counts 1 while dphi=+2.00) -> REJECTED by strict dual-oracle!
    #   - 0 <-> 1 has clean valley (band_p counts 1 AND dphi=+1.00) -> certified delta=1!
    obs, _ = trace_ballistic_streamlines_cube(
        band_p, normal_zyx, ct, clean, seeds_per_patch=48, max_steps=120,
        min_arrive_dot=0.70, phi_192=phi_vol, rng=np.random.default_rng(11),
    )
    assert all(o["p_b"] != 8 for o in obs), "Grazing rays onto patch 8 must be dropped"
    # Patch 10 shares group_uuid with patch 1 -> must receive propagated k=k_1!
    assign, diag = solve_scroll_patch_graph(
        obs, min_rays=12, min_consensus=0.85, max_phi_err=0.20,
        patch_groups={1: "grp_sheet1", 10: "grp_sheet1"},
    )
    assert diag["n_phi_rejected_rays"] > 0
    assert 0 in assign and 1 in assign and 10 in assign
    assert 2 not in assign, "Discrepant 0<->2 pair (band_p=1 vs dphi=2) must be rejected by strict dual-oracle"
    assert abs(assign[1][2] - assign[0][2]) == 1
    assert assign[10][2] == assign[1][2] and diag["n_group_propagated"] == 1

    # 2b) Air-crack phi hallucination (band_p=3 vs dphi=4.0) OR cavity skip (band_p=3 vs dphi=2.0) MUST be rejected!
    bad_phi_obs = [
        {"p_a": 0, "p_b": 7, "dir_a": 1, "dir_b": 1, "c_strict": 3, "c_loose": 3, "dphi": 4.00}
        for _ in range(30)
    ] + [
        {"p_a": 7, "p_b": 0, "dir_a": -1, "dir_b": -1, "c_strict": 3, "c_loose": 3, "dphi": -4.00}
        for _ in range(30)
    ] + [
        {"p_a": 0, "p_b": 6, "dir_a": 1, "dir_b": 1, "c_strict": 3, "c_loose": 3, "dphi": 2.00}
        for _ in range(30)
    ] + [
        {"p_a": 6, "p_b": 0, "dir_a": -1, "dir_b": -1, "c_strict": 3, "c_loose": 3, "dphi": -2.00}
        for _ in range(30)
    ]
    a_bad, d_bad = solve_scroll_patch_graph(bad_phi_obs, min_rays=12, max_phi_err=0.20)
    assert d_bad["n_phi_rejected_rays"] == 120
    assert d_bad["n_final_edges"] == 0 and len(a_bad) == 0

    # 3) Same-group delta>=1 rays must be blocked
    bad_same_grp = [
        {"p_a": 1, "p_b": 10, "dir_a": 1, "dir_b": 1, "c_strict": 1, "c_loose": 1, "dphi": 1.0}
        for _ in range(30)
    ] + [
        {"p_a": 10, "p_b": 1, "dir_a": -1, "dir_b": -1, "c_strict": 1, "c_loose": 1, "dphi": -1.0}
        for _ in range(30)
    ]
    _, diag_sg = solve_scroll_patch_graph(bad_same_grp, min_rays=12, patch_groups={1: "gA", 10: "gA"})
    assert diag_sg["n_same_group_rejected"] == 60
    assert diag_sg["n_final_edges"] == 0

    # 4) In-cube normal-stacking k-collision guard: if p=1 and p=10 share k=1 yet are normal-stacked, drop both!
    wins = [{"scroll_idx": 0, "low_xyz": [0, 0, 0], "n_patches": 3}]
    cstats: dict[str, int] = {}
    n_cw, _ = assign_window_wrap_ids(
        wins,
        {0: {0: (0, 1, 0), 1: (0, 1, 1), 10: (0, 0, 1), 5: (0, 1, 2)}},
        {0: [0, 1, 10, 5]},
        window_stacked_pairs={0: [(1, 10)]},
        window_ignored_patches={0: [9]},
        collision_stats=cstats,
    )
    assert n_cw == 1
    assert cstats["n_k_collisions"] == 1
    assert wins[0]["ignored_patches"] == [9]
    assert set(wins[0]["wrap_ids"].keys()) == {"0", "5"}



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


def test_split_upsample_gradient_layout():
    """Decoder cat gradients have twice the spatial stride of dense NDHWC."""
    import torch
    from vesuvius.neural_tracing.winding_models.triton_kernels import (
        _contiguous_upsample_grad, _separable_trilinear_bwd,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for channels, side in ((32, 16), (64, 8), (128, 8), (32, 6)):
        shape = (2, side, side, side, 2 * channels)
        cat = torch.arange(np.prod(shape), device=device, dtype=torch.int32).reshape(shape)
        cat = (cat % 251).to(torch.bfloat16).permute(0, 4, 1, 2, 3)
        for split in cat.chunk(2, dim=1):
            packed = _contiguous_upsample_grad(split)
            assert packed.is_contiguous()
            assert torch.equal(packed, split)
            if device == "cuda":
                size = (side // 2,) * 3
                assert torch.equal(
                    _separable_trilinear_bwd(split, size),
                    _separable_trilinear_bwd(split.contiguous(), size),
                )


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

    # The frozen multiview teacher uses all three trained phase heads but no 192³ stage.
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        model.eval()
        model.heads["delta_phi_48"].weight.fill_(0.001)
        model.heads["delta_phi_96"].weight.fill_(-0.002)
        expected = model(ct)["phi_96"]
        calls = []
        hook = model.decoder.proj_96.register_forward_hook(lambda *_: calls.append(True))
        try:
            phase = model(ct, phase_only=True)
        finally:
            hook.remove()
        assert not calls
        assert set(phase) == {"phi_96"}
        assert torch.equal(phase["phi_96"], expected)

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


# ---------------------------------------------------------------------------
# Step 2.1: Native-Quad Analytical d1/d2, Safe 48^3 code=3, High-Z Guard, CT Aug
# ---------------------------------------------------------------------------


def _make_plane_patch_record(
    z_plane: float, y0: float, y1: float, x0: float, x1: float, step: float = 4.0, wrap_id: int = -1
) -> dict:
    """Create a synthetic planar patch record in cube-local (z, y, x) coordinates."""
    ys = np.arange(y0, y1 + 0.1, step, dtype=np.float32)
    xs = np.arange(x0, x1 + 0.1, step, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    xyz = np.stack([xx, yy, np.full_like(xx, z_plane)], axis=-1)  # (H, W, 3) in (x, y, z)
    valid = np.ones(yy.shape, dtype=bool)
    q = extract_valid_quads_zyx(xyz, valid, np.array([-10.0, -10.0, -10.0]), np.array([200.0, 200.0, 200.0]))
    return {**q, "wrap_id": int(wrap_id)}


def test_native_quad_exact_d1_d2_and_safe_48_code3_corridor():
    """Verify exact float32 analytical d1/d2, no quad-edge holes in code=3, and diagonal-corridor safety."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
        HALF,
        build_v9_crop_targets,
        closest_points_on_triangles,
    )

    # 1) Direct analytical point-to-triangle precision test (0.000 vx error on tilted plane)
    a = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32)
    b = np.array([[[0.0, 10.0, 0.0]]], dtype=np.float32)
    c = np.array([[[0.0, 0.0, 10.0]]], dtype=np.float32)
    p_in = np.array([[[3.25, 2.0, 3.0]]], dtype=np.float32)
    d2, cl = closest_points_on_triangles(p_in, a, b, c)
    assert abs(float(np.sqrt(d2[0, 0])) - 3.25) < 1e-5
    assert np.allclose(cl[0, 0], [0.0, 2.0, 3.0], atol=1e-5)

    # 2) Two certified adjacent parallel sheets (k=0 at z=16.3, k=1 at z=44.3 -> 28 vx cavity!)
    #    Sheet A covers y in [4, 60], x in [4, 60].
    #    Sheet B covers y in [4, 60], x in [32, 60] (ONLY overlaps on right half x >= 32!).
    #    Diagonal corridor on left half (x < 32) MUST NOT be marked code=3!
    side = 64
    ct = np.full((side, side, side), 120, dtype=np.uint8)
    ct[:4, :, :] = 0  # exact out-of-volume zero padding
    p0 = _make_plane_patch_record(16.3, 4.0, 60.0, 4.0, 60.0, step=4.0, wrap_id=0)
    p1 = _make_plane_patch_record(44.3, 4.0, 60.0, 32.0, 60.0, step=4.0, wrap_id=1)

    built = build_v9_crop_targets(ct, [p0, p1], points_per_sheet=64, rng=np.random.default_rng(42))
    tb = built["target_band"]
    code = built["code"]
    tn = built["target_normal"]

    # Sub-voxel analytical accuracy at z=16 (true d1 = 0.3 vx -> target_band = 1 - 0.3/3.0 = 0.90)
    # and z=17 (true d1 = 0.7 vx -> target_band = 1 - 0.7/3.0 = 0.7667)
    assert abs(float(tb[16, 30, 44]) / 255.0 - (1.0 - 0.3 / HALF)) < 0.01
    assert abs(float(tb[17, 30, 44]) / 255.0 - (1.0 - 0.7 / HALF)) < 0.01
    # ZYX normal channel 0 (nz) should be +-127 on the Z-plane
    assert abs(int(tn[0, 16, 30, 44])) == 127
    assert int(tn[1, 16, 30, 44]) == 0 and int(tn[2, 16, 30, 44]) == 0

    # Padding ct == 0 must be code = 3 with target_band = 0
    assert (code[:4] == 3).all()
    assert (tb[:4] == 0).all()

    # Inside the overlapping interior corridor (z=28..32, y=24..40, x=42..50): MUST be solid code = 3 (no Swiss-cheese holes!)
    interior_cav = code[26:35, 24:40, 42:50]
    assert float((interior_cav == 3).mean()) > 0.95
    assert (tb[26:35, 24:40, 42:50] == 0).all()

    # Outside overlap on left half (z=26..35, y=24..40, x=8..24): MUST stay code = 0 (unlabeled), ZERO false negatives!
    non_overlap = code[26:35, 24:40, 8:24]
    assert int((non_overlap == 3).sum()) == 0

    # Uncapped sheet cloud returns both sheets with exact wrap_ids
    assert built["sheet_pts_zyx"].shape == (2, 64, 3)
    assert set(built["sheet_wrap_id"].tolist()) == {0, 1}


def test_nonlinear_ct_aug_preserves_zero_padding_and_oh_crop_consistency():
    """Verify nonlinear CT aug preserves ct==0 strictly and O_h crop transform matches invert_oh_to_vol."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
        apply_nonlinear_ct_aug,
        apply_oh_np_crop,
        apply_oh_np_vol,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import invert_oh_to_vol

    rng = np.random.default_rng(7)
    ct = rng.integers(1, 256, size=(32, 32, 32), dtype=np.uint8)
    ct[:5, :, :] = 0
    ct[:, -3:, :] = 0
    aug = apply_nonlinear_ct_aug(ct, rng)
    assert (aug[ct == 0] == 0).all()
    assert (aug[ct > 0] >= 1).all()
    assert (aug[ct > 0] <= 255).all()

    # Verify independent-O_h + even-shift alignment between ct and ct_pair
    vol = rng.integers(10, 250, size=(64, 64, 64), dtype=np.uint8)
    low = np.array([16, 16, 16])
    shift_raw = (4, -6, 8)
    ct1_raw = vol[16:48, 16:48, 16:48]
    ct2_raw = vol[16 + shift_raw[0] : 48 + shift_raw[0], 16 + shift_raw[1] : 48 + shift_raw[1], 16 + shift_raw[2] : 48 + shift_raw[2]]
    dummy_tb = np.zeros_like(ct1_raw)
    dummy_code = np.zeros_like(ct1_raw)
    dummy_n = np.zeros((3, 32, 32, 32), dtype=np.int8)
    dummy_pts = np.array([[[5.0, 7.0, 9.0]]], dtype=np.float32)
    dummy_sn = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    dummy_val = np.array([[True]], dtype=bool)

    flips1, perm1 = (True, False, True), (2, 0, 1)
    flips2, perm2 = (False, True, True), (1, 2, 0)
    ct1, _, _, _, _, _, ct2_v1, shift_v1 = apply_oh_np_crop(
        ct1_raw, dummy_tb, dummy_code, dummy_n, dummy_pts, dummy_sn, dummy_val,
        flips1, perm1, ct_pair_raw=ct2_raw, shift_zyx=shift_raw,
    )
    ct2 = apply_oh_np_vol(ct2_v1, flips2, perm2)
    # Invert independent O_h (flips2, perm2) on ct2 and verify exact voxel-for-voxel match in overlap!
    ct2_inv = invert_oh_to_vol(torch.from_numpy(ct2), flips2, perm2).numpy()
    sz, sy, sx = shift_v1
    assert sz % 2 == 0 and sy % 2 == 0 and sx % 2 == 0
    s1_z = slice(max(0, sz), min(32, 32 + sz))
    s1_y = slice(max(0, sy), min(32, 32 + sy))
    s1_x = slice(max(0, sx), min(32, 32 + sx))
    s2_z = slice(max(0, -sz), min(32, 32 - sz))
    s2_y = slice(max(0, -sy), min(32, 32 - sy))
    s2_x = slice(max(0, -sx), min(32, 32 - sx))
    assert np.array_equal(ct1[s1_z, s1_y, s1_x], ct2_inv[s2_z, s2_y, s2_x])


def test_dataset_highz_runtime_guard_and_ddp_deterministic_rng():
    """Verify _read_ct raises RuntimeError if train ever touches z0 + side > z_cut, and RNG is rank-deterministic."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import AtlasV9Dataset

    idx_data = {
        "side": 32,
        "scrolls": [{"scroll": "S0", "volume": "dummy", "vol_shape_zyx": [90, 64, 64], "z_cut": 60, "patches": []}],
        "train_windows": [{"scroll_idx": 0, "low_xyz": [0, 0, 10], "n_patches": 2}],
        "val_windows": [{"scroll_idx": 0, "low_xyz": [0, 0, 64], "n_patches": 2}],
    }
    ds_r0 = AtlasV9Dataset(idx_data, "train", side=32, rank=0, base_seed=99, sample_offset=100)
    ds_r0_dup = AtlasV9Dataset(idx_data, "train", side=32, rank=0, base_seed=99, sample_offset=100)
    ds_r1 = AtlasV9Dataset(idx_data, "train", side=32, rank=1, base_seed=99, sample_offset=100)

    # Identical rank+offset gives identical RNG stream; different ranks give distinct streams
    assert np.array_equal(ds_r0._sample_rng(5).random(8), ds_r0_dup._sample_rng(5).random(8))
    assert not np.array_equal(ds_r0._sample_rng(5).random(8), ds_r1._sample_rng(5).random(8))

    # Runtime high-Z guard must raise if z0 + side > z_cut (29 + 32 = 61 > 60)
    vol = np.full((90, 64, 64), 100, dtype=np.uint8)
    assert ds_r0._read_ct(vol, 0, np.array([28, 0, 0])) is not None  # 28 + 32 == 60 OK
    with pytest.raises(RuntimeError, match="High-Z leakage guard"):
        ds_r0._read_ct(vol, 0, np.array([29, 0, 0]))


# ---------------------------------------------------------------------------
# Step 2.2 & 3.1: 5-Term Orthogonal Loss, Zero DC Grad, Curvature-Exact A3, Val
# ---------------------------------------------------------------------------


def test_band_orient_Q_loss_and_phase_gt_irls_zero_dc_grad():
    """Verify Q Frobenius MSE and Envelope-Theorem zero DC grad on 3-step no_grad() IRLS."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        band_and_orient_loss,
        phase_gt_loss,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    # 1) Exact Q Frobenius loss == 0 when Q_pred matches int8 target_normal (sign-invariant!)
    n_gt = torch.zeros((1, 3, 16, 16, 16), dtype=torch.int8)
    n_gt[0, 0] = 127  # +Z
    Q_gt = normal_to_Q(n_gt.float() / 127.0, channel_dim=1)
    band_logits = torch.full((1, 1, 16, 16, 16), 5.0)
    tb = torch.full((1, 16, 16, 16), 255, dtype=torch.uint8)
    code = torch.ones((1, 16, 16, 16), dtype=torch.uint8)
    l_b, l_o, _ = band_and_orient_loss(band_logits, Q_gt, tb, code, n_gt)
    assert float(l_o.item()) < 1e-6
    assert float(l_b.item()) < 0.02
    # Flip sign of target_normal -> identical Q_gt -> still 0 loss!
    _, l_o_neg, _ = band_and_orient_loss(band_logits, Q_gt, tb, code, -n_gt)
    assert float(l_o_neg.item()) < 1e-6

    # 2) Pure phase-space Case A IRLS: exact zero DC grad and exact sign invariance!
    z96 = torch.arange(16, dtype=torch.float32)[None, None, :, None, None].expand(1, 1, 16, 16, 16)
    # Inverted ramp (-z / 4 + 2.3) so argmin MUST choose sigma = -1
    phi_96 = (-0.25 * z96 + 2.3).clone().detach().requires_grad_(True)
    phi_24 = (-1.0 * torch.arange(4, dtype=torch.float32)[None, None, :, None, None].expand(1, 1, 4, 4, 4)).clone().detach().requires_grad_(True)
    # Two certified sheets at z_32 = 8.0 and z_32 = 24.0 (diff = 16 vx -> 2 wraps at slope 0.125/vx)
    pts = torch.zeros((2, 32, 3), dtype=torch.float32)
    pts[0, :, 0] = 8.0; pts[0, :, 1] = torch.linspace(4, 28, 32); pts[0, :, 2] = 16.0
    pts[1, :, 0] = 24.0; pts[1, :, 1] = torch.linspace(4, 28, 32); pts[1, :, 2] = 16.0
    nrms = torch.zeros_like(pts); nrms[..., 0] = 1.0
    val = torch.ones((2, 32), dtype=torch.bool)
    cidx = torch.tensor([0, 0], dtype=torch.long)
    wid = torch.tensor([0, 2], dtype=torch.long)

    # Perturb phi_96 slightly so loss > 0 and gradients are non-trivial
    with torch.no_grad():
        phi_96[0, 0, :8] += 0.04
    l_gt, m_gt = phase_gt_loss(
        phi_96, phi_24, pts, nrms, val, cidx, wid, coord_shape=(32, 32, 32), beta=0.10
    )
    l_gt.backward()
    # By the Envelope Theorem at exact Huber IRLS c*, sum of gradients (DC component) == 0!
    dc_grad = abs(float(phi_96.grad.sum().item()))
    grad_l1 = float(phi_96.grad.abs().sum().item())
    assert grad_l1 > 1e-4
    assert dc_grad / grad_l1 < 1e-3, f"Expected near-zero DC grad, got ratio {dc_grad / grad_l1}"


def test_curvature_exact_a3_circular_arc_and_far_pairs():
    """On a circular arc (same wrap!), midpoint-normal A3 classifies separated fragments as tangential;
    on concentric wraps, classifies as distinct; for dist >= 50 vx, leaves unconstrained."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import midpoint_normal_a3_test

    R = 30.0
    # Two fragments on the SAME circle of radius 30 separated by a 35-deg gap (chord ~ 18 vx!)
    th_a = torch.linspace(0.0, 0.35, 32)
    th_b = torch.linspace(0.95, 1.30, 32)
    pts_a = torch.stack([torch.zeros_like(th_a), R * torch.sin(th_a), R * torch.cos(th_a)], dim=-1)
    nrm_a = torch.stack([torch.zeros_like(th_a), torch.sin(th_a), torch.cos(th_a)], dim=-1)
    pts_b = torch.stack([torch.zeros_like(th_b), R * torch.sin(th_b), R * torch.cos(th_b)], dim=-1)
    nrm_b = torch.stack([torch.zeros_like(th_b), torch.sin(th_b), torch.cos(th_b)], dim=-1)
    # Flip nrm_b sign to verify sign-alignment invariance too!
    is_tan, dist = midpoint_normal_a3_test(pts_a, nrm_a, pts_b, -nrm_b)
    assert dist < 50.0
    assert is_tan is True, f"Circular-arc same-wrap fragments must be tangential (dist={dist})"

    # Two concentric distinct wraps (R=30 vs R=38 -> 8 vx apart along radial normal!)
    pts_c = torch.stack([torch.zeros_like(th_a), (R + 8.0) * torch.sin(th_a), (R + 8.0) * torch.cos(th_a)], dim=-1)
    is_tan_c, dist_c = midpoint_normal_a3_test(pts_a, nrm_a, pts_c, nrm_a)
    assert abs(dist_c - 8.0) < 0.1
    assert is_tan_c is False

    # Distant pair >= 50 vx -> left unconstrained (is_tan=True)
    pts_far = pts_a.clone(); pts_far[:, 0] += 55.0
    nrm_z = torch.zeros_like(pts_a); nrm_z[:, 0] = 1.0
    is_tan_f, dist_f = midpoint_normal_a3_test(pts_a, nrm_z, pts_far, nrm_z)
    assert dist_f >= 50.0 and is_tan_f is True


def test_geom_reg_zero_normal_shrinkage_gfloor_and_multiview_taper():
    """Verify voxel-unit d2, zero-normal-shrinkage l_tan, normalized g_floor, and independent-O_h l_mv."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        multiview_consistency_loss,
        phase_geom_reg_loss,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import apply_oh_to_vol, normal_to_Q

    # 1) Linear ramp along Z with slope 0.10 wraps/vx (10 vx spacing) -> h=2.0 means dphi/di = 0.20 at 96^3
    z_idx = torch.arange(16, dtype=torch.float32)[None, None, :, None, None].expand(1, 1, 16, 16, 16)
    phi_lin = (0.20 * z_idx).clone().detach().requires_grad_(True)
    d48 = torch.zeros((1, 1, 8, 8, 8), requires_grad=True)
    d96 = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    n_z = torch.zeros((1, 3, 32, 32, 32)); n_z[:, 0] = 1.0
    # Attenuated Q (0.5 * Q_rank1 -> lam1 < 1) MUST STILL give l_tan == 0 (zero normal shrinkage!)
    Q_atten = 0.5 * normal_to_Q(n_z, channel_dim=1)
    band_p = torch.full((1, 1, 32, 32, 32), 0.9)
    ct = torch.full((1, 32, 32, 32), 120, dtype=torch.uint8)

    tot, m = phase_geom_reg_loss(phi_lin, d48, d96, Q_atten, band_p, ct, h_vx=2.0)
    assert float(m["phase_d2_loss"].item()) < 1e-6
    assert float(m["phase_tan_loss"].item()) < 2e-4  # ~sqrt(1e-8) floor only!
    assert float(m["phase_gfloor_loss"].item()) == 0.0  # 0.10 >= 0.035

    # Stalled constant phi -> normalized g_floor MUST evaluate to ~1.0 (not 0.035^2 = 1.2e-3!)
    phi_flat = torch.zeros_like(phi_lin, requires_grad=True)
    _, m_flat = phase_geom_reg_loss(phi_flat, d48, d96, Q_atten, band_p, ct, h_vx=2.0)
    assert float(m_flat["phase_gfloor_loss"].item()) > 0.95

    # 2) Independent-O_h + even-shift multiview consistency on 64^3 (32^3 phase)
    z_full = torch.arange(48, dtype=torch.float32)[:, None, None].expand(48, 48, 48)
    y_full = torch.arange(48, dtype=torch.float32)[None, :, None].expand(48, 48, 48)
    phi_world = 0.12 * z_full + 0.05 * y_full
    # View 1: [0:32]^3; View 2: shifted by (4, 2, -4) in 32^3 coords = (8, 4, -8) in 64^3 coords, flipped & permuted!
    phi1 = phi_world[8:40, 8:40, 8:40][None, None].clone().requires_grad_(True)
    phi2_aligned = -phi_world[12:44, 10:42, 4:36][None, None] + 3.7  # inverted sign + offset!
    fl2, pm2 = (True, False, True), (2, 0, 1)
    phi2_oh = apply_oh_to_vol(phi2_aligned, fl2, pm2)
    ct1 = torch.full((1, 64, 64, 64), 100, dtype=torch.uint8)
    ct2 = torch.full((1, 64, 64, 64), 100, dtype=torch.uint8)
    l_mv, m_mv = multiview_consistency_loss(phi1, phi2_oh, ct1, ct2, (8, 4, -8), fl2, pm2)
    assert float(l_mv.item()) < 1e-5
    assert float(m_mv["mv_mae"].item()) < 1e-4


def test_uncheatable_edge_crossing_precision_and_evaluate_implicit_cube():
    """Verify exact edge-crossing precision catches phantom wraps in cavities and evaluate_implicit_cube works."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import evaluate_implicit_cube
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q

    # 32^3 cube with 2 GT wraps at z=8 and z=24 (16 vx apart), phase slope 0.125/vx -> phantom wrap at z=16!
    side = 32
    z16 = torch.arange(side // 2, dtype=torch.float32)[None, :, None, None].expand(1, side // 2, side // 2, side // 2)
    # 2x too steep: crossings at z=8 (k=1), z=16 (k=2, PHANTOM!), z=24 (k=3) -> true wrap diff = 1, pred diff = 2!
    phi_96 = (0.25 * (z16 + 0.5)) - 2.0  # zero-centered
    z32 = torch.arange(side, dtype=torch.float32)[:, None, None].expand(side, side, side)
    band_p = (torch.exp(-0.5 * ((z32 - 8.0) / 1.2) ** 2) + torch.exp(-0.5 * ((z32 - 24.0) / 1.2) ** 2))[None]
    n_z = torch.zeros((3, side, side, side)); n_z[0] = 1.0
    Q = normal_to_Q(n_z, channel_dim=0)
    ct = torch.full((side, side, side), 120, dtype=torch.uint8)
    code = torch.zeros((side, side, side), dtype=torch.uint8)
    code[6:11] = 1; code[22:27] = 1; code[13:19] = 3  # cavity at z=13..18 where phantom wrap sits!
    tb = torch.zeros((side, side, side), dtype=torch.uint8)
    tb[7:10] = 255; tb[23:26] = 255
    tn = torch.zeros((3, side, side, side), dtype=torch.int8); tn[0, 6:11] = 127; tn[0, 22:27] = 127

    pts = torch.zeros((2, 32, 3), dtype=torch.float32)
    pts[0, :, 0] = 8.0; pts[0, :, 1] = torch.linspace(4, 28, 32); pts[0, :, 2] = 16.0
    pts[1, :, 0] = 24.0; pts[1, :, 1] = torch.linspace(4, 28, 32); pts[1, :, 2] = 16.0
    nrms = torch.zeros_like(pts); nrms[..., 0] = 1.0
    val = torch.ones((2, 32), dtype=torch.bool)
    wid = torch.tensor([0, 1], dtype=torch.long)  # certified adjacent!

    res = evaluate_implicit_cube(
        band_p, Q, phi_96, torch.zeros((1, 8, 8, 8)), torch.zeros((1, 16, 16, 16)),
        ct, code, tb, tn, pts, nrms, val, wid,
    )
    # Phantom wrap at z=16 inside code=3 drops iso_precision_sup to ~2/3 (~0.67) and wrap_count_exact_acc to 0.0!
    assert res["iso_precision_sup"] < 0.75
    assert res["wrap_count_exact_acc"] == 0.0
    assert abs(res["wrap_count_mae"] - 1.0) < 0.15
    assert res["orient_deg_err"] < 0.5
    assert res["band_stall_frac"] == 0.0
    assert "cube_overlap" not in res and "same_wrap_dups" not in res


# ---------------------------------------------------------------------------
# Step 6: Trainer Warmup Delay (p.grad = None), EMA Warmup, Config Guard
# ---------------------------------------------------------------------------


def test_trainer_p_grad_none_adamw_warmup_ema_decay_and_config_guard(tmp_path):
    """Verify p.grad=None keeps AdamW state['step']==0 + zero weight decay during delay, EMA decay warmup,
    and load_v9_config rejects inert v1-v8 keys."""
    import json
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
        compute_best_selection_score,
        compute_lr_scales,
        compute_ramp_scale,
        load_v9_config,
        update_ema_model,
        zero_delayed_backbone_grads,
    )

    # 1) LR schedule & ramp checks
    dh0, bb0 = compute_lr_scales(1, 15000, warmup=200, backbone_delay=300, backbone_ramp=500)
    assert dh0 > 0.0 and bb0 == 0.0
    _, bb300 = compute_lr_scales(300, 15000, warmup=200, backbone_delay=300, backbone_ramp=500)
    _, bb301 = compute_lr_scales(301, 15000, warmup=200, backbone_delay=300, backbone_ramp=500)
    _, bb800 = compute_lr_scales(800, 15000, warmup=200, backbone_delay=300, backbone_ramp=500)
    assert bb300 == 0.0 and abs(bb301 - 1.0 / 500.0) < 1e-6 and abs(bb800 - 1.0) < 1e-6
    assert compute_ramp_scale(500, 500, 500) == 0.0
    assert abs(compute_ramp_scale(750, 500, 500) - 0.5) < 1e-6
    assert compute_ramp_scale(1000, 500, 500) == 1.0

    # 2) Verify p.grad = None leaves AdamW state completely untouched (no step increment, zero weight decay!)
    model = AtlasV9Model(init_backbone="none", grad_checkpointing=False)
    groups = model.parameter_groups(down_projection_lr=0.0, backbone_lr=0.0, decoder_lr=1e-3, head_lr=1e-3)
    opt = torch.optim.AdamW(groups, weight_decay=0.1)  # huge weight decay to catch any accidental decay!
    dp_p0 = groups[0]["params"][0].detach().clone()
    bb_p0 = groups[1]["params"][0].detach().clone()
    dec_p0 = groups[2]["params"][0].detach().clone()

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        for g in groups:
            for p in g["params"]:
                p.grad = torch.ones_like(p)
        zero_delayed_backbone_grads(opt)
        opt.step()

    # Delayed groups: BIT-IDENTICAL weights and ZERO AdamW state!
    assert torch.equal(groups[0]["params"][0].detach(), dp_p0)
    assert torch.equal(groups[1]["params"][0].detach(), bb_p0)
    assert len(opt.state[groups[0]["params"][0]]) == 0
    assert len(opt.state[groups[1]["params"][0]]) == 0
    # Active decoder group updated cleanly
    assert not torch.equal(groups[2]["params"][0].detach(), dec_p0)
    assert int(opt.state[groups[2]["params"][0]]["step"].item()) == 3

    # 3) EMA decay warmup: fast early forgetting, approaches max_decay smoothly
    import copy
    ema_m = copy.deepcopy(model).eval()
    ema_m.requires_grad_(False)
    d1 = update_ema_model(ema_m, model, step=1, max_decay=0.999)
    d1000 = update_ema_model(ema_m, model, step=1000, max_decay=0.999)
    assert abs(d1 - 2.0 / 11.0) < 1e-6
    assert d1000 > 0.99 and d1000 <= 0.999
    assert not any(p.requires_grad for p in ema_m.parameters())

    # 4) Inert v1-v8 config keys must be rejected
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(json.dumps({"embed_dim": 32}))
    with pytest.raises(ValueError, match="Unknown / inert config keys"):
        load_v9_config(bad_cfg)

    # 5) Best selection score prefers accurate certified model over hallucinating one
    s_good = compute_best_selection_score({"err_true": 0.6, "wrap_count_mae": 0.05, "iso_precision_near": 0.95, "gt_k_coll_rate": 0.0})
    s_bad = compute_best_selection_score({"err_true": 0.6, "wrap_count_mae": 0.50, "iso_precision_near": 0.60, "gt_k_coll_rate": 0.15})
    assert s_good < s_bad


# ---------------------------------------------------------------------------
# Step 3.2: Implicit Extraction, Parabolic Ridge Snap, Z_2 Sign-Sync & Tiled Stitching
# ---------------------------------------------------------------------------


def test_infer_cube_all_windings_and_parabolic_ridge_snap():
    """Extract complete integer levels and test the standalone snap utility separately."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q
    from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
        _surface_nets_isosurface,
        infer_cube_all_windings,
        parabolic_ridge_snap_vertices,
    )

    side = 32
    z32 = torch.arange(side, dtype=torch.float32)[:, None, None].expand(side, side, side)
    # 2 real wraps at z = 8.4 and z = 24.4, with a phantom integer crossing at z = 16.4 inside air (band_p = 0)!
    band_p = (
        torch.exp(-0.5 * ((z32 - 8.4) / 1.4) ** 2)
        + torch.exp(-0.5 * ((z32 - 24.4) / 1.4) ** 2)
    )[None]
    # Phase intentionally shifted by 0.6 vx from band_p peaks to test parabolic ridge snap!
    z16 = torch.arange(side // 2, dtype=torch.float32)[None, :, None, None].expand(1, side // 2, side // 2, side // 2)
    phi_96 = ((2.0 * z16 + 0.5) - 7.8) / 8.0  # integer crossings at z = 7.8, 15.8 (air!), 23.8
    n_z = torch.zeros((3, side, side, side)); n_z[0] = 1.0
    Q = normal_to_Q(n_z, channel_dim=0)

    # First test Surface Nets fallback directly
    sn_v, sn_f = _surface_nets_isosurface(z32.numpy(), 12.3, mask=(band_p[0].numpy() >= 0.0))
    assert sn_v.shape[0] > 100 and sn_f.shape[0] > 100
    assert abs(float(sn_v[:, 0].mean()) - 12.3) < 0.05

    # Even the unsupported middle crossing is returned, with confidence metadata.
    res_raw = infer_cube_all_windings(band_p, Q, phi_96)
    assert [sheet["k"] for sheet in res_raw["windings"]] == [0, 1, 2]
    middle = res_raw["windings"][1]
    assert middle["band_p"].shape == (len(middle["verts_zyx"]),)
    assert middle["band_p"].max() < .01
    assert abs(res_raw["c_cube"]) > .01
    with pytest.warns(DeprecationWarning):
        legacy = infer_cube_all_windings(band_p, Q, phi_96, snap_ridge=True, band_mask_thresh=.45)
    assert len(legacy["windings"]) == 3
    for a, b in zip(res_raw["windings"], legacy["windings"]):
        for key in ("verts_zyx", "faces", "band_p"):
            assert (a[key] == b[key]).all()

    # Check parabolic ridge snap pulls vertices from off-peak (e.g. z=8.0) tightly onto true peak z=8.4!
    v_test = torch.tensor([[7.9, 16.0, 16.0], [8.9, 16.0, 16.0], [23.9, 16.0, 16.0]], dtype=torch.float32)
    v_snapped = parabolic_ridge_snap_vertices(v_test, band_p[0], Q, band_thresh=0.50, max_snap_vx=1.5)
    assert abs(float(v_snapped[0, 0].item()) - 8.4) < 0.05
    assert abs(float(v_snapped[1, 0].item()) - 8.4) < 0.05
    assert abs(float(v_snapped[2, 0].item()) - 24.4) < 0.05


def test_tiled_z2_sign_sync_offset_sync_and_umbilicus_branch_cut():
    """Verify band_p-weighted Z_2 sign-sync ignores corrupted empty cavities, recovers exact signs + offsets,
    and handles 360-deg umbilicus holonomy cleanly via radial branch cut."""
    from vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.phase_overlap_sync import sync_tiled_phase_blocks

    # True global linear ramp on a 32x48x48 coarse-96 grid: phi_true(z, y, x) = 0.20 * y + 0.10 * x + 0.37
    D, H, W = 24, 56, 56
    zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    phi_true = (0.20 * yy + 0.10 * xx + 0.37).astype(np.float32)
    band_true = np.exp(-0.5 * ((phi_true - np.round(phi_true)) / 0.18) ** 2).astype(np.float32)

    # 2x2 overlapping tiles of size (24, 36, 36) with stride 20 -> 16-voxel overlap,
    # arbitrary random signs (+1, -1, -1, +1) and arbitrary offsets!
    true_signs = [1, -1, -1, 1]
    true_offsets = [0.0, 5.2, -3.7, 11.4]
    origins = [(0, 0, 0), (0, 0, 20), (0, 20, 0), (0, 20, 20)]
    tiles = []
    for i, (oz, oy, ox) in enumerate(origins):
        ph = (true_signs[i] * phi_true[oz : oz + 24, oy : oy + 36, ox : ox + 36] + true_offsets[i]).copy()
        bp = band_true[oz : oz + 24, oy : oy + 36, ox : ox + 36].copy()
        tiles.append({"origin_96_zyx": (oz, oy, ox), "phi_96": ph, "band_96": bp})

    stitched = sync_tiled_phase_blocks(tiles, taper_margin_96=4)
    assert stitched["z2_stats"]["frustrated"] == 0
    assert stitched["offset_stats"]["edge_residual_median_abs"] < 1e-4
    # Signs must match true_signs up to one global flip
    s_pred = stitched["signs"].tolist()
    assert s_pred == true_signs or s_pred == [-s for s in true_signs]
    # Stitched aligned phase must match phi_true up to global sign + integer shift across ALL 4 tiles!
    diff_pos = stitched["phi_96_aligned"] - phi_true
    diff_neg = stitched["phi_96_aligned"] + phi_true
    err = min(float(np.std(diff_pos)), float(np.std(diff_neg)))
    assert err < 1e-3, f"Expected seamless stitched phase across all 4 tiles, got std={err}"

    # Verify umbilicus radial branch cut omits the edge crossing angle=0 cleanly
    stitched_cut = sync_tiled_phase_blocks(
        tiles, taper_margin_96=4, umbilicus_96_yx=(28.0, 28.0), branch_cut_angle_rad=0.0
    )
    assert stitched_cut["offset_stats"]["branch_cut_omitted"] >= 1
    assert stitched_cut["offset_stats"]["edge_residual_median_abs"] < 1e-4


def test_audit_figure_helpers_smoke(tmp_path):
    """Verify all built-in human-verifiable audit figure helpers (cert, dataset, train/val, multiview) render cleanly."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids import (
        save_certification_diagnostic_figure,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
        build_v9_crop_targets,
        save_dataset_target_audit_figure,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import (
        save_v9_multiview_audit_figure,
        save_v9_val_figure,
    )

    side = 64
    ct = np.full((side, side, side), 120, dtype=np.uint8)
    p0 = _make_plane_patch_record(16.0, 4.0, 60.0, 4.0, 60.0, step=4.0, wrap_id=0)
    p1 = _make_plane_patch_record(44.0, 4.0, 60.0, 4.0, 60.0, step=4.0, wrap_id=1)
    built = build_v9_crop_targets(ct, [p0, p1], points_per_sheet=32, rng=np.random.default_rng(1))
    item = {**built, "ct": ct, "scroll": "Synthetic", "low_xyz": [0, 0, 0]}

    # 1) Dataset target audit (explicit quads AND batch-tensor-only reconstruction quads_by_sheet=None)
    ds_png = tmp_path / "ds_audit.png"
    save_dataset_target_audit_figure(ds_png, item, [p0["quads_zyx"], p1["quads_zyx"]], [0, 1])
    assert ds_png.exists() and ds_png.stat().st_size > 1000
    ds_batch_png = tmp_path / "ds_audit_batch.png"
    save_dataset_target_audit_figure(ds_batch_png, item, quads_by_sheet=None)
    assert ds_batch_png.exists() and ds_batch_png.stat().st_size > 1000

    # 2) Certification diagnostic figure
    bp = built["target_band"].astype(np.float32) / 255.0
    pdata = {
        0: {"pts_zyx": built["sheet_pts_zyx"][0], "quads_local_zyx": p0["quads_zyx"]},
        1: {"pts_zyx": built["sheet_pts_zyx"][1], "quads_local_zyx": p1["quads_zyx"]},
    }
    ray_pts = np.stack([np.linspace(16.0, 44.0, 57), np.full(57, 32.0), np.full(57, 32.0)], axis=-1).astype(np.float32)
    paths = [{
        "p_a": 0, "p_b": 1, "c_strict": 1, "c_loose": 1, "length_vx": 28.0, "min_bp": 0.0,
        "pts_zyx": ray_pts, "bp_profile": np.exp(-0.5 * ((np.linspace(0, 28, 57) - 0) / 1.5) ** 2) + np.exp(-0.5 * ((np.linspace(0, 28, 57) - 28) / 1.5) ** 2),
    }]
    cert_png = tmp_path / "cert_audit.png"
    save_certification_diagnostic_figure(cert_png, ct, bp, pdata, paths, {0: 0, 1: 1}, "Smoke cert")
    assert cert_png.exists() and cert_png.stat().st_size > 1000

    # 3) Train/Val Preds-vs-Targets figure + paired Targets audit
    pred_png = tmp_path / "val_preds.png"
    tgt_png = tmp_path / "val_targets.png"
    Q_t = torch.zeros((5, side, side, side), dtype=torch.float32)
    Q_t[0] = 2.0 / 3.0
    Q_t[1] = -1.0 / 3.0
    phi_al = np.linspace(0.0, 2.0, side, dtype=np.float32)[:, None, None].repeat(side, axis=1).repeat(side, axis=2)
    save_v9_val_figure(
        pred_png,
        ct,
        built["code"],
        built["target_band"],
        built["target_normal"],
        bp,
        Q_t,
        phi_al,
        np.zeros((side // 4, side // 4, side // 4), dtype=np.float32),
        np.zeros((side // 2, side // 2, side // 2), dtype=np.float32),
        built["sheet_pts_zyx"],
        built["sheet_normals"],
        built["sheet_valid"],
        built["sheet_wrap_id"],
        "Smoke val preds",
        save_targets_path=tgt_png,
    )
    assert pred_png.exists() and pred_png.stat().st_size > 1000
    assert tgt_png.exists() and tgt_png.stat().st_size > 1000

    # 4) Multiview audit figure
    mv_png = tmp_path / "train_mv.png"
    p96 = torch.from_numpy(phi_al[::2, ::2, ::2])[None, None]
    save_v9_multiview_audit_figure(
        mv_png,
        ct,
        ct,
        p96,
        p96 + 0.5,
        torch.tensor([4, -4, 0], dtype=torch.long),
        torch.tensor([False, False, False], dtype=torch.bool),
        torch.tensor([0, 1, 2], dtype=torch.long),
        "Smoke multiview",
    )
    assert mv_png.exists() and mv_png.stat().st_size > 1000

    # 5) 2D flattened raw-CT sheets contact sheet (zero ridge snapping!)
    from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
        save_v9_flattened_sheets_figure,
    )
    sh_png = tmp_path / "val_sheets.png"
    n_w = save_v9_flattened_sheets_figure(
        sh_png, ct, phi_al, "Smoke flattened sheets", band_p_np=bp
    )
    assert n_w >= 1 and sh_png.exists() and sh_png.stat().st_size > 1000


def test_native_cpp_quad_sdf_matches_numpy_fallback():
    """Verify the portable C++17 quad SDF matches the pure-NumPy analytical fallback."""
    from vesuvius.neural_tracing.winding_models.atlas_surface import dataset as ds_mod
    from vesuvius.neural_tracing.winding_models.atlas_surface._exact_quad_sdf import _load_native_lib

    if _load_native_lib() is None:
        return
    side = 48
    ct = np.full((side, side, side), 120, dtype=np.uint8)
    p0 = _make_plane_patch_record(14.3, 4.0, 44.0, 4.0, 44.0, step=3.0, wrap_id=0)
    p1 = _make_plane_patch_record(20.1, 4.0, 44.0, 4.0, 44.0, step=3.0, wrap_id=1)  # close enough for sep gap!
    p2 = _make_plane_patch_record(36.7, 4.0, 44.0, 4.0, 44.0, step=3.0, wrap_id=2)  # wide enough for code=3!
    out_native = ds_mod.build_v9_crop_targets(ct, [p0, p1, p2], points_per_sheet=32, rng=np.random.default_rng(7))
    orig_fn = ds_mod.compute_exact_quad_sdf_native
    try:
        ds_mod.compute_exact_quad_sdf_native = lambda *a, **kw: None
        out_np = ds_mod.build_v9_crop_targets(ct, [p0, p1, p2], points_per_sheet=32, rng=np.random.default_rng(7))
    finally:
        ds_mod.compute_exact_quad_sdf_native = orig_fn
    assert np.array_equal(out_native["target_band"], out_np["target_band"])
    assert np.array_equal(out_native["target_normal"], out_np["target_normal"])
    assert float((out_native["code"] != out_np["code"]).mean()) < 1e-4


# ---------------------------------------------------------------------------
# Audit 1 Regression Tests (overlap merge, ct==0 precedence, Huber stationarity,
# A3 curved folds, fractional phase lock, extraction-aware checkpoint score)
# ---------------------------------------------------------------------------


def test_audit_overlap_merge_and_zero_ct_precedence():
    """Verify triangle-based overlap merge, certified-ID conflict guard, and ct==0 target precedence."""
    from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
        _merge_overlapping_patches_quads,
        build_v9_crop_targets,
    )

    side = 48
    ct = np.full((side, side, side), 120, dtype=np.uint8)

    # 1) Coincident planes on 4-vx grids shifted by (2, 2) in-plane MUST merge (remesh/shift invariant)
    p_a = _make_plane_patch_record(16.0, 4.0, 40.0, 4.0, 40.0, step=4.0, wrap_id=0)
    p_b = _make_plane_patch_record(16.0, 6.0, 42.0, 6.0, 42.0, step=4.0, wrap_id=0)
    out_dup = build_v9_crop_targets(ct, [p_a, p_b], points_per_sheet=32, rng=np.random.default_rng(1))
    assert out_dup["sheet_pts_zyx"].shape[0] == 1
    assert int(out_dup["target_band"][16, 24, 24]) == 255
    assert int(out_dup["code"][16, 24, 24]) == 1

    # 2) Remeshed coincident planes (step=2 vs step=5) MUST merge
    p_fine = _make_plane_patch_record(16.0, 4.0, 40.0, 4.0, 40.0, step=2.0, wrap_id=-1)
    p_coarse = _make_plane_patch_record(16.0, 4.0, 40.0, 4.0, 40.0, step=5.0, wrap_id=-1)
    assert len(set(_merge_overlapping_patches_quads([p_fine["quads_zyx"], p_coarse["quads_zyx"]]))) == 1

    # 3) Conflicting certified IDs at z=16 (wid=0) and z=17 (wid=1) MUST NOT merge into -1,
    #    and their ambiguous <1.8 vx overlap zone MUST be excluded (code=0), not code=2 (10x neg)
    p_c0 = _make_plane_patch_record(16.0, 4.0, 40.0, 4.0, 40.0, step=4.0, wrap_id=0)
    p_c1 = _make_plane_patch_record(17.0, 4.0, 40.0, 4.0, 40.0, step=4.0, wrap_id=1)
    out_conf = build_v9_crop_targets(ct, [p_c0, p_c1], points_per_sheet=32, rng=np.random.default_rng(1))
    assert set(out_conf["sheet_wrap_id"].tolist()) == {0, 1}
    assert int(out_conf["code"][16, 24, 24]) == 0
    assert int(out_conf["code"][17, 24, 24]) == 0

    assert not out_conf["target_normal"][:, 16:18, 24, 24].any()

    # A 1.4 vx contact at one edge cannot propagate a winding ID.
    qa = p_fine["quads_zyx"]
    qb = qa.copy()
    qb[..., 0] += np.clip(1.4 + (qb[..., 1] - 6.) * 0.5, 1.4, 10.)
    assert len(set(_merge_overlapping_patches_quads([qa, qb], patch_wrap_ids=[0, -1]))) == 2

    # Transitive join guard: A(wid=0) -- B(wid=-1) -- C(wid=1) must not merge A and C
    p_mid = _make_plane_patch_record(16.5, 4.0, 40.0, 4.0, 40.0, step=4.0, wrap_id=-1)
    sids_trans = _merge_overlapping_patches_quads(
        [p_c0["quads_zyx"], p_mid["quads_zyx"], p_c1["quads_zyx"]],
        patch_wrap_ids=[0, -1, 1],
    )
    assert sids_trans[0] != sids_trans[2]

    # 4) Orthogonal crossing planes MUST NOT merge (normal compatibility check)
    ys = np.arange(4.0, 40.1, 4.0, dtype=np.float32)
    zs = np.arange(4.0, 40.1, 4.0, dtype=np.float32)
    zz_g, xx_g = np.meshgrid(zs, ys, indexing="ij")
    xyz_yplane = np.stack([xx_g, np.full_like(xx_g, 24.0), zz_g], axis=-1)
    q_yplane = extract_valid_quads_zyx(
        xyz_yplane, np.ones(zz_g.shape, dtype=bool), np.array([-10.0] * 3), np.array([100.0] * 3)
    )
    assert len(set(_merge_overlapping_patches_quads([p_a["quads_zyx"], q_yplane["quads_zyx"]]))) == 2

    # 5) Zero CT intensity on a GT sheet voxel must preserve target_band (consistent with code=1)
    ct_dark = ct.copy()
    ct_dark[16, 24, 24] = 0  # dark voxel directly on sheet
    ct_dark[2, 24, 24] = 0   # out-of-sheet padding voxel
    out_dark = build_v9_crop_targets(ct_dark, [p_a], points_per_sheet=32, rng=np.random.default_rng(1))
    assert int(out_dark["code"][16, 24, 24]) == 1
    assert int(out_dark["target_band"][16, 24, 24]) == 255
    assert int(out_dark["code"][2, 24, 24]) == 3
    assert int(out_dark["target_band"][2, 24, 24]) == 0


def test_audit_exact_huber_bisection_stationarity_and_multiview():
    """Verify bracketed bisection reaches exact Huber stationarity even with outliers & unequal sheets."""
    import torch
    from torch.nn import functional as F
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        multiview_consistency_loss,
        solve_sheet_balanced_huber_offset_irls,
    )

    # Exact audit counterexample: phases [0, 1, 4], IDs [0, 1, 2], beta=0.1 -> exact c* = 0.05
    p_list = [torch.tensor([v], dtype=torch.float32, requires_grad=True) for v in (0.0, 1.0, 4.0)]
    ks = [0.0, 1.0, 2.0]
    c_star = solve_sheet_balanced_huber_offset_irls(p_list, ks, +1.0, beta=0.10)
    assert abs(float(c_star.item()) - 0.05) < 1e-5
    loss = torch.stack([F.smooth_l1_loss(p - c_star - k, torch.zeros_like(p), beta=0.10) for p, k in zip(p_list, ks)]).mean()
    loss.backward()
    grad_sum = sum(float(p.grad.sum().item()) for p in p_list)
    assert abs(grad_sum) < 1e-4

    # Unequal sheet sizes with severe outlier -> exact Envelope-Theorem zero DC grad & finite-diff match
    s0 = torch.tensor([0.0, 0.01, -0.02, 0.01], requires_grad=True)
    s1 = torch.tensor([1.0, 0.98], requires_grad=True)
    s2 = torch.tensor([5.0, 4.9, 5.1, 5.0, 5.0, 5.0], requires_grad=True)
    c_u = solve_sheet_balanced_huber_offset_irls([s0, s1, s2], ks, +1.0, beta=0.10)
    lu = torch.stack([F.smooth_l1_loss(p - c_u - k, torch.zeros_like(p), beta=0.10) for p, k in zip([s0, s1, s2], ks)]).mean()
    lu.backward()
    assert abs(float(s0.grad.sum() + s1.grad.sum() + s2.grad.sum())) < 1e-4

    # Multiview weighted Huber offset with strong localized outlier block -> stationary zero DC grad
    phi1 = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32, requires_grad=True)
    phi2 = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32)
    phi2[:, :, :16] = 3.5  # large outlier block
    ct = torch.full((1, 64, 64, 64), 100, dtype=torch.uint8)
    l_mv, _ = multiview_consistency_loss(phi1, phi2, ct, ct, (0, 0, 0), (False, False, False), (0, 1, 2), beta=0.10)
    l_mv.backward()
    grad_l1 = float(phi1.grad.abs().sum().item())
    assert grad_l1 > 1e-4
    assert abs(float(phi1.grad.sum().item())) / grad_l1 < 1e-3


def test_audit_a3_curved_fold_and_fractional_phase_lock():
    """Verify A3 does not split 120-deg/90-deg folds and Case B penalizes fractional phase gaps without collapse."""
    import math
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        midpoint_normal_a3_test,
        phase_gt_loss,
    )

    # 1) Audit 120-deg circular arc counterexample (R=10, chord ~ 17.32) -> must NOT enforce lower bound
    R = 10.0
    th_a = torch.linspace(-0.15, 0.0, 32)
    th_b = torch.linspace(2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0 + 0.15, 32)
    pts_a = torch.stack([torch.zeros_like(th_a), R * torch.sin(th_a), R * torch.cos(th_a)], dim=-1)
    nrm_a = torch.stack([torch.zeros_like(th_a), torch.sin(th_a), torch.cos(th_a)], dim=-1)
    pts_b = torch.stack([torch.zeros_like(th_b), R * torch.sin(th_b), R * torch.cos(th_b)], dim=-1)
    nrm_b = torch.stack([torch.zeros_like(th_b), torch.sin(th_b), torch.cos(th_b)], dim=-1)
    is_tan_120, dist_120 = midpoint_normal_a3_test(pts_a, nrm_a, pts_b, nrm_b)
    assert abs(dist_120 - R * math.sqrt(3.0)) < 0.2
    assert is_tan_120 is True

    # An obtuse hairpin with parallel unoriented normals has only tip support.
    a = torch.linspace(-0.08, 0., 32)
    b = math.radians(160) - a
    na = torch.stack([torch.zeros_like(a), a.sin(), a.cos()], dim=1)
    nb = torch.stack([torch.zeros_like(b), b.sin(), b.cos()], dim=1)
    assert midpoint_normal_a3_test(R * na, na, R * nb, nb)[0]

    # 90-deg bend (|dot_ab| == 0 <= 0.3) -> must also be unconstrained (is_tan == True)
    pts_90 = torch.stack([torch.zeros(32), torch.linspace(10.0, 20.0, 32), torch.zeros(32)], dim=-1)
    nrm_90 = torch.tensor([[0.0, 0.0, 1.0]]).expand(32, 3)
    pts_90b = torch.stack([torch.zeros(32), torch.zeros(32), torch.linspace(10.0, 20.0, 32)], dim=-1)
    nrm_90b = torch.tensor([[0.0, 1.0, 0.0]]).expand(32, 3)
    is_tan_90, _ = midpoint_normal_a3_test(pts_90, nrm_90, pts_90b, nrm_90b)
    assert is_tan_90 is True

    # 2) Audit fractional phase-gap counterexample: 2 uncertified planes at z=15.5, 31.5 with slope 1.4/16
    side = 64
    z32 = torch.arange(side // 2, dtype=torch.float32)[None, None, :, None, None].expand(1, 1, side // 2, side // 2, side // 2)
    z_phys = 2.0 * z32 + 0.5
    phi_24 = torch.zeros((1, 1, side // 8, side // 8, side // 8))
    pts = torch.zeros((2, 64, 3), dtype=torch.float32)
    nrms = torch.zeros_like(pts); nrms[..., 0] = 1.0
    yy, xx = torch.meshgrid(torch.linspace(12.0, 52.0, 8), torch.linspace(12.0, 52.0, 8), indexing="ij")
    pts[0, :, 0] = 15.5; pts[0, :, 1] = yy.reshape(-1); pts[0, :, 2] = xx.reshape(-1)
    pts[1, :, 0] = 31.5; pts[1, :, 1] = yy.reshape(-1); pts[1, :, 2] = xx.reshape(-1)
    val = torch.ones((2, 64), dtype=torch.bool)
    cidx = torch.zeros((2,), dtype=torch.long)
    wid = torch.tensor([-1, -1], dtype=torch.long)

    # Gap 1.4 must incur strong positive fractional penalty (previously ~1e-13!) while gap 1.0 has ~0 loss
    phi_14 = ((z_phys - 15.5) * (1.4 / 16.0)).clone().detach().requires_grad_(True)
    phi_10 = ((z_phys - 15.5) * (1.0 / 16.0)).clone().detach().requires_grad_(True)
    l_14, _ = phase_gt_loss(phi_14, phi_24, pts, nrms, val, cidx, wid, coord_shape=(side, side, side))
    l_10, _ = phase_gt_loss(phi_10, phi_24, pts, nrms, val, cidx, wid, coord_shape=(side, side, side))
    # Each sheet lies 0.2 turns from the shared fractional phase.
    assert l_14.item() == pytest.approx(0.25 * (0.2 - 0.05), abs=1e-5)
    l_14.backward()
    assert phi_14.grad[0, 0, 15].sum() > 0
    assert phi_14.grad[0, 0, 7].sum() < 0
    assert float(l_10.item()) < 1e-4

    # Gap 0.4 < 1.0 must push sheets APART (never collapse toward 0!)
    phi_04 = ((z_phys - 15.5) * (0.4 / 16.0)).clone().detach().requires_grad_(True)
    l_04, _ = phase_gt_loss(phi_04, phi_24, pts, nrms, val, cidx, wid, coord_shape=(side, side, side))
    l_04.backward()
    # Sheet 1 is at higher phase (z=31.5, idx ~15); gradient must be negative there to increase phi_1 - phi_0!
    assert float(phi_04.grad[0, 0, 15].sum().item()) < -1e-4
    assert float(phi_04.grad[0, 0, 7].sum().item()) > 1e-4


def test_audit_extraction_aware_checkpoint_score():
    """Band support cannot gate geometry or affect ranking except through the shared phase origin."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import evaluate_implicit_cube
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import compute_best_selection_score

    side = 64
    z32 = torch.arange(side // 2, dtype=torch.float32)[None, :, None, None].expand(1, side // 2, side // 2, side // 2)
    z64 = torch.arange(side, dtype=torch.float32)[:, None, None].expand(side, side, side)
    phi_good = ((2.0 * z32 + 0.5) - 15.5) / 16.0  # exact integer crossings at z=15.5 (k=0) and z=31.5 (k=1)
    phi_good = phi_good - phi_good.mean()
    band_good = (
        torch.exp(-0.5 * ((z64 - 15.5) / 1.5) ** 2) + torch.exp(-0.5 * ((z64 - 31.5) / 1.5) ** 2)
    ).clamp(0.0, 1.0)[None]
    band_empty = torch.zeros_like(band_good)
    band_overfill = torch.ones_like(band_good)

    n_z = torch.zeros((3, side, side, side)); n_z[0] = 1.0
    Q = normal_to_Q(n_z, channel_dim=0)
    ct = torch.full((side, side, side), 120, dtype=torch.uint8)
    code = torch.zeros((side, side, side), dtype=torch.uint8)
    code[13:19] = 1; code[29:35] = 1; code[21:27] = 3
    tb = (band_good[0] * 255.0).round().to(torch.uint8)
    tn = torch.zeros((3, side, side, side), dtype=torch.int8); tn[0, 13:19] = 127; tn[0, 29:35] = 127

    pts = torch.zeros((2, 64, 3), dtype=torch.float32)
    nrms = torch.zeros_like(pts); nrms[..., 0] = 1.0
    yy, xx = torch.meshgrid(torch.linspace(12.0, 52.0, 8), torch.linspace(12.0, 52.0, 8), indexing="ij")
    pts[0, :, 0] = 15.5; pts[0, :, 1] = yy.reshape(-1); pts[0, :, 2] = xx.reshape(-1)
    pts[1, :, 0] = 31.5; pts[1, :, 1] = yy.reshape(-1); pts[1, :, 2] = xx.reshape(-1)
    val = torch.ones((2, 64), dtype=torch.bool)
    wid = torch.tensor([0, 1], dtype=torch.long)

    def _eval_and_score(bp, p96):
        m = evaluate_implicit_cube(
            bp, Q, p96, torch.zeros((1, 16, 16, 16)), torch.zeros((1, 32, 32, 32)),
            ct, code, tb, tn, pts, nrms, val, wid,
        )
        sup = (code == 1) | (code == 2)
        pred_pos = (bp[0] > 0.5) & sup
        gt_pos = (tb >= 128) & sup
        m["band_dice"] = float((2.0 * (pred_pos & gt_pos).sum()).item()) / max(float((pred_pos.sum() + gt_pos.sum()).item()), 1.0)
        return m, compute_best_selection_score(m)

    m_good, s_good = _eval_and_score(band_good, phi_good)
    m_empty, s_empty = _eval_and_score(band_empty, phi_good)
    m_over, s_over = _eval_and_score(band_overfill, phi_good)
    # Offset-biased: band_p shifted by 6 vx so circular alignment puts integer crossings off the true sheets!
    band_shifted = (
        torch.exp(-0.5 * ((z64 - 21.5) / 1.5) ** 2) + torch.exp(-0.5 * ((z64 - 37.5) / 1.5) ** 2)
    ).clamp(0.0, 1.0)[None]
    m_bias, s_bias = _eval_and_score(band_shifted, phi_good)

    assert m_good["extract_recall"] > 0.99
    assert m_empty["extract_recall"] == 1.0
    assert m_empty["extract_err"] < 1.e-4 and m_empty["cert_extract_err"] < 1.e-4
    assert m_empty["masked_extract_recall"] == 0 and m_empty["masked_extract_err"] == 12
    assert m_empty["cert_extract_recall"] == 1 and m_empty["cert_extract_miss_rate"] == 0
    assert s_good < 0.5
    assert s_empty == pytest.approx(s_good, abs=1e-5)
    # Uniform support can change the shared circular offset. Its effect must
    # be accounted for entirely by geometry, with no separate Dice penalty.
    assert s_over == compute_best_selection_score({
        k: m_over[k] for k in ("err_true", "cert_extract_err", "gt_recall", "iso_precision_sup",
                               "wrap_count_mae", "gt_k_coll_rate")
    })
    assert compute_best_selection_score(dict(m_good, band_dice=0., iso_precision_near=0.,
                                               masked_cert_err=12., masked_extract_err=12.)) == s_good
    assert compute_best_selection_score(dict(m_good, cert_extract_err=3.)) > s_good
    assert s_good < s_bias

    m_flat, _ = _eval_and_score(band_good, torch.zeros_like(phi_good))
    assert m_flat["extract_recall"] == 0
    assert m_flat["extract_miss_rate"] == 1
    assert m_flat["cert_extract_err"] == m_flat["masked_cert_err"] == 12
    assert m_good["masked_cert_err"] < 0.01
    assert m_empty["masked_cert_err"] == 12
    assert m_empty["err_true_cert"] < 0.01
    assert m_good["fine_gain_vx"] == pytest.approx(0., abs=1e-6)

    # No predicted band leaves the offset unchanged. Medians -0.4 and +0.4
    # round to the same level although their difference rounds to one.
    m_collision, _ = _eval_and_score(band_empty, 0.8 * phi_good + 0.4)
    assert m_collision["wrap_count_exact_acc"] == 0
    assert m_collision["gt_k_coll_rate"] == 1

    # Reverse the order on a small part of the first sheet, preserving both medians.
    reversed_patch = phi_good.clone()
    reversed_patch[:, 6:10, :, :10] += 2
    m_local, _ = _eval_and_score(band_good, reversed_patch)
    assert m_local["wrap_count_exact_acc"] == 1
    assert 0 < m_local["gt_order_viol"] < 0.5

    # A correct fine correction on a flat coarse field recovers every hit.
    m_recovered = evaluate_implicit_cube(
        band_good, Q, phi_good, torch.zeros(1, 16, 16, 16), phi_good,
        ct, code, tb, tn, pts, nrms, val, wid,
    )
    assert m_recovered["fine_gain_vx"] > 11.9
    assert m_recovered["fine_recall_gain"] > 0.99


def test_compressed_sheet_separation_weight():
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
        band_and_orient_loss, supervised_band_positive,
    )

    logits = torch.zeros(1, 1, 1, 1, 3, requires_grad=True)
    code = torch.tensor([1, 2, 2]).view(1, 1, 1, 3)
    target = torch.tensor([255, 255, 0]).view_as(code)
    assert supervised_band_positive(code, target).flatten().tolist() == [True, True, False]
    band, _, _ = band_and_orient_loss(logits, torch.zeros(1, 5, 1, 1, 3), target, code,
                                      torch.zeros(1, 3, 1, 1, 3))
    band.backward()
    torch.testing.assert_close(logits.grad.flatten(), torch.tensor([-1., -1., 10.]) / 24)


def test_shared_fraction_and_localization_gradient():
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import phase_gt_loss

    shape = (96, 16, 16)
    pts = torch.zeros(2, 8, 3)
    pts[:, :, 0] = torch.tensor([15.5, 79.5])[:, None]
    pts[:, :, 1] = torch.arange(4., 12.)
    pts[:, :, 2] = 8.
    normals = torch.zeros_like(pts)
    normals[..., 0] = 1.
    valid = torch.ones((2, 8), dtype=torch.bool)
    idx = torch.zeros(2, dtype=torch.long)
    z = torch.arange(48.) * 2 + 0.5
    phi = ((z - 15.5) * (3.4 / 64))[:, None, None].expand(48, 8, 8)[None, None].requires_grad_()
    fine = torch.zeros_like(phi, requires_grad=True)
    args = (phi + fine, phi[:, :, ::4, ::4, ::4], pts, normals, valid, idx)
    # Too far apart for a pairwise hinge. Unknown sheets still share one phase.
    loss, metrics = phase_gt_loss(*args, idx - 1, coord_shape=shape)
    assert metrics["phase_case_b_bounds"] == 0
    assert loss.item() == pytest.approx(0.0375, abs=1e-5)
    # Certified fragments of one winding must agree, even with no other ID.
    same, _ = phase_gt_loss(*args, idx, coord_shape=shape)
    assert same > 1.5
    ids = torch.tensor([0, 3])
    base, _ = phase_gt_loss(*args, ids, coord_shape=shape)
    loc, metrics = phase_gt_loss(*args, ids, coord_shape=shape, localization_weight=0.05, fine_residual=fine)
    assert metrics["phase_localization_loss"] > 0
    coarse_grad, fine_grad = torch.autograd.grad(loc - base, (phi, fine))
    torch.testing.assert_close(coarse_grad, torch.zeros_like(phi), atol=1e-6, rtol=0)
    assert fine_grad[0, 0, 15:,:,:].sum() > 0


def test_ddp_weighted_means_with_uneven_supervision(monkeypatch):
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface import losses

    monkeypatch.setattr(losses.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(losses.dist, "get_world_size", lambda: 2)
    other = torch.tensor([[6., 0.], [3., 0.]])
    monkeypatch.setattr(losses.dist, "all_reduce", lambda stats: stats.add_(other))
    x = torch.tensor(4., requires_grad=True)
    means = losses.ddp_weighted_means(torch.stack([x, x * 0]), torch.tensor([1., 0.]))
    torch.testing.assert_close(means, torch.tensor([2.5, 0.]))
    means.sum().backward()
    assert x.grad.item() / 2 == pytest.approx(0.25)


def test_selection_version_and_resume_guard(tmp_path):
    import json
    from vesuvius.neural_tracing.winding_models.atlas_surface import train

    old = {"kind": "val", "step": 3000, "best_score": 3.408}
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(old))
    assert train._resume_selection(old) == (float("inf"), True)
    assert not train._has_logged_val_step(log, 3000)
    current = dict(old, selection_version=train.SELECTION_VERSION, best_score=12.)
    log.write_text(json.dumps(current))
    assert train._has_logged_val_step(log, 3000)
    assert train._resume_selection(current) == (12., False)
    with pytest.raises(FileNotFoundError):
        train.load_v9_config(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        train.load_v9_config(None, resume=str(tmp_path / "missing.pt"))


def test_surface_cache_byte_limit_and_lru(monkeypatch):
    from types import SimpleNamespace
    from vesuvius.neural_tracing.winding_models.atlas_surface import dataset

    def read(path):
        n = 400 if path == "large" else 192
        return SimpleNamespace(xyz=np.zeros((n, n, 3), np.float32), valid=np.ones((n, n), bool))

    monkeypatch.setattr(dataset.tifxyz, "read", read)
    ds = dataset.AtlasV9Dataset({"scrolls": [], "train_windows": []}, "train", surface_cache_mb=1)
    first = ds._get_surface("first")
    ds._get_surface("second")
    assert ds._get_surface("first") is first
    ds._get_surface("third")
    assert list(ds._surf_cache) == ["first", "third"]
    assert ds._get_surface("large")[0].shape == (400, 400, 3)
    assert list(ds._surf_cache) == ["first", "third"]
    assert ds._surf_cache_bytes == 2 * 192 * 192 * 13


def test_integer_crossing_slope_loss_targets_flat_integer_crossings():
    import torch

    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import integer_crossing_slope_loss

    ct = torch.ones((1, 24, 24, 24))
    x = torch.arange(24, dtype=torch.float32)[None, None, None, None, :].expand(1, 1, 24, 24, 24)
    # A healthy ramp (0.07 wraps/vx) in either direction costs nothing: no reference direction is used.
    for sign in (1.0, -1.0):
        loss, flat = integer_crossing_slope_loss(sign * 0.07 * x, ct)
        assert float(loss) == 0.0 and float(flat) == 0.0
    # A plateau on an integer level is penalized; the same plateau on a half-integer level is not.
    ramp = 0.07 * x
    on_integer = torch.where((x > 8) & (x < 16), torch.full_like(ramp, 1.0), ramp).clone().requires_grad_(True)
    loss, flat = integer_crossing_slope_loss(on_integer, ct)
    assert float(loss) > 0.5 and float(flat) > 0.0
    loss.backward()
    assert torch.isfinite(on_integer.grad).all() and float(on_integer.grad.abs().sum()) > 0.0
    on_half = torch.where((x > 8) & (x < 16), torch.full_like(ramp, 1.5), ramp)
    assert float(integer_crossing_slope_loss(on_half, ct)[0]) == 0.0
    # CT background is excluded, and a half-resolution phase uses input-voxel slope units.
    assert float(integer_crossing_slope_loss(torch.ones((1, 1, 24, 24, 24)), torch.zeros((1, 24, 24, 24)))[0]) == 0.0
    x12 = torch.arange(12, dtype=torch.float32)[None, None, None, None, :].expand(1, 1, 12, 12, 12)
    assert float(integer_crossing_slope_loss(0.14 * x12, ct)[0]) == 0.0
    assert float(integer_crossing_slope_loss(0.014 * x12, ct)[0]) > 0.0


def test_sheet_snap_head_starts_at_zero_and_sheet_integer_loss():
    """The snap head leaves a model's outputs unchanged until trained, gets its own LR group, and learns from
    sheet_integer_loss; the loss is zero for points on one integer and measures their spread otherwise."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import sheet_integer_loss
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model, SheetSnapHead

    torch.manual_seed(0)
    plain = AtlasV9Model(init_backbone="none", grad_checkpointing=False, pooled_phasor_grid=4)
    snap = AtlasV9Model(init_backbone="none", grad_checkpointing=False, pooled_phasor_grid=4, phase_snap_width=4)
    missing = snap.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith("heads.snap.") for k in missing)
    ct = torch.rand(1, 32, 32, 32) * 255
    with torch.no_grad():
        a, b = plain.eval()(ct), snap.eval()(ct)
    assert torch.equal(a["phi_192"], b["phi_192"]) and torch.equal(b["snap_192"], torch.zeros_like(b["snap_192"]))
    names = [g["name"] for g in snap.parameter_groups(snap_lr=1e-3)]
    assert names[-1] == "snap" and "snap" not in [g["name"] for g in plain.parameter_groups()]
    group_ids = [{id(p) for p in g["params"]} for g in snap.parameter_groups()]
    assert sum(len(g) for g in group_ids) == len(set().union(*group_ids))      # disjoint

    # loss: one sheet exactly on integer 3 -> 0; a second sheet spread +-0.2 around 5 -> positive, gradient on phi
    phi = torch.zeros(1, 1, 8, 8, 8)
    phi[..., :4] = 3.0
    phi[..., 4:] = 5.0 + torch.linspace(-0.2, 0.2, 8).view(1, 1, 8, 1, 1)
    phi.requires_grad_(True)
    pts = torch.stack([torch.stack(torch.meshgrid(torch.arange(8.), torch.arange(8.), torch.full((1,), x), indexing="ij"), -1).view(-1, 3)
                       for x in (1.0, 6.0)])
    val = torch.ones(2, 64, dtype=torch.bool)
    loss, m = sheet_integer_loss(phi, torch.zeros(2, dtype=torch.long), pts, val, coord_shape=(8, 8, 8))
    one, _ = sheet_integer_loss(phi, torch.zeros(1, dtype=torch.long), pts[:1], val[:1], coord_shape=(8, 8, 8))
    assert float(one) == 0.0 and float(loss) > 0.0 and 0.05 < float(m["sheet_int_mae"]) < 0.07
    loss.backward()
    assert phi.grad[..., 6].abs().sum() > 0 and phi.grad[..., 1].abs().sum() == 0

    # the head can move the phase: one optimizer step on the loss changes its output
    head = SheetSnapHead(4, width=4)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    feat, ph, bp = torch.randn(1, 4, 8, 8, 8), phi.detach(), torch.rand(1, 1, 8, 8, 8)
    for _ in range(2):
        opt.zero_grad()
        l, _ = sheet_integer_loss(ph + head(feat, ph, bp), torch.zeros(2, dtype=torch.long), pts, val, coord_shape=(8, 8, 8))
        l.backward()
        opt.step()
    assert head(feat, ph, bp).abs().max() > 0


def test_band_ridge_integer_loss_finds_ridges_and_ignores_off_ridge_phase():
    """Loss is ~0 when the phase is an integer on the band's ridge planes whatever it does between them, positive when
    the ridges sit at half-integers; gradients reach only ridge voxels; voxels outside the scroll are ignored."""
    import math
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import band_ridge_integer_loss

    x = torch.arange(32.0)
    band = torch.exp(-0.5 * ((x[:, None] - torch.tensor([6.0, 16.0, 26.0])[None]).abs().min(dim=1).values / 1.2) ** 2)
    band_p = band.view(1, 1, 1, 1, 32).expand(1, 1, 16, 16, 32).contiguous()      # sheets: planes x = 6, 16, 26
    ct = torch.full((1, 16, 16, 32), 100.0)
    on = ((x - 6.0) / 10.0).view(1, 1, 1, 1, 32).expand(1, 1, 16, 16, 32).contiguous()   # integers at the ridges
    half = on + 0.5
    l_on, m_on = band_ridge_integer_loss(on, band_p, ct)
    l_half, m_half = band_ridge_integer_loss(half, band_p, ct)
    assert float(l_on) < 1e-6 and abs(float(m_half["ridge_frac_mae"]) - 0.5) < 1e-4
    assert abs(float(l_half) - 2.0 / (2 * math.pi ** 2)) < 1e-4
    assert abs(float(m_on["ridge_share"]) - 3 / 32) < 1e-6        # one voxel plane per sheet
    phi = (on + 0.2).requires_grad_(True)
    band_ridge_integer_loss(phi, band_p, ct)[0].backward()
    touched = phi.grad[0, 0, 0, 0].nonzero().flatten().tolist()
    assert touched == [6, 16, 26]
    ct_out = ct.clone()
    ct_out[..., :20] = 0                                            # only the x = 26 sheet inside the scroll
    l_in, m_in = band_ridge_integer_loss(on + 0.2, band_p, ct_out)
    assert abs(float(m_in["ridge_share"]) - 1 / 32) < 1e-6 and float(l_in) > 0


def test_snap_slope_loss_allows_shifts_and_penalises_squashing():
    """A correction constant along the phase gradient (a shift) costs nothing; one that cancels the slope (a staircase
    snapping the phase to integers) is penalised; gradients reach the correction only."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import snap_slope_loss

    x = torch.arange(32.0)
    base = (x / 15.0).view(1, 1, 1, 1, 32).expand(1, 1, 8, 8, 32).contiguous()     # 1 wrap per 15 vx along x
    ct = torch.full((1, 8, 8, 32), 100.0)
    shift = torch.full_like(base, 0.2) + 0.05 * torch.linspace(-1, 1, 8).view(1, 1, 8, 1, 1)   # varies only across n
    l_shift, m_shift = snap_slope_loss(shift, base, ct)
    stair = (base.round() - base)                                                     # cancels the slope between jumps
    l_stair, m_stair = snap_slope_loss(stair.clone().requires_grad_(True), base, ct)
    assert float(l_shift) == 0.0 and float(m_shift["snap_slope_viol"]) == 0.0
    assert float(l_stair) > 0.1 and float(m_stair["snap_slope_viol"]) > 0.5
    s = stair.clone().requires_grad_(True)
    b = base.clone().requires_grad_(True)
    snap_slope_loss(s, b, ct)[0].backward()
    assert s.grad.abs().sum() > 0 and b.grad is None



def test_phase_gt_loss_direct_mode_pulls_a_sheet_one_wrap_off_back():
    """On phi_192 (direct mode) two sheets with known wrap ids 0 and 1 must sit one integer apart: a field that puts
    them two apart costs, one that puts them one apart (at any integer offset) does not."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.losses import phase_gt_loss

    s = 32
    pts = torch.zeros(2, 16, 3)
    pts[0, :, 0], pts[1, :, 0] = 8.0, 20.0
    pts[:, :, 1] = torch.linspace(4, 27, 16)
    pts[:, :, 2] = 16.0
    normals = torch.zeros(2, 16, 3); normals[..., 0] = 1.0
    valid = torch.ones(2, 16, dtype=torch.bool)
    cidx, wid = torch.zeros(2, dtype=torch.long), torch.tensor([0, 1])

    def field(k_b):
        z = torch.arange(s, dtype=torch.float32).view(1, 1, s, 1, 1).expand(1, 1, s, s, s)
        return 3.0 + k_b * (z - 8.0) / 12.0

    def loss(k_b):
        phi = field(k_b)
        out, m = phase_gt_loss(phi, phi, pts, normals, valid, cidx, wid, coord_shape=(s, s, s),
                               deep_sup_weight=0.0, phi_192=phi)
        return float(out), float(m["phase_case_a_mae"])

    good, slip = loss(1.0), loss(2.0)
    assert good[0] < 1e-4 and good[1] < 1e-3
    assert slip[0] > 0.1 and slip[1] > 0.4


def test_sheet_snap_head_extra_dilations_start_at_zero_and_keep_shape():
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import SheetSnapHead

    head = SheetSnapHead(4, width=4, extra_dilations=(8, 16))
    assert len(head.extra) == 2 and head.extra[1].dilation == (16, 16, 16)
    feat, phi, bp = torch.randn(1, 4, 20, 20, 20), torch.rand(1, 1, 20, 20, 20), torch.rand(1, 1, 20, 20, 20)
    out = head(feat, phi, bp)
    assert out.shape == (1, 1, 20, 20, 20) and out.abs().max() == 0
    plain = SheetSnapHead(4, width=4)
    assert not hasattr(plain, "extra")  # checkpoints without the extra layers keep their keys


def test_warm_start_adds_zero_wider_reach_layers_to_a_trained_snap_head():
    """Warm-starting a model whose snap head has extra dilations from a checkpoint whose snap head has none keeps the
    checkpoint's outputs: the new layers start at zero."""
    import torch
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import SheetSnapHead
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import _warm_start_from_ema

    torch.manual_seed(0)

    class Holder(torch.nn.Module):
        def __init__(self, extra):
            super().__init__()
            self.decoder = torch.nn.Identity()
            self.heads = torch.nn.ModuleDict({"snap": SheetSnapHead(4, width=4, extra_dilations=extra)})

    old, new = Holder(()), Holder((8, 16))
    torch.nn.init.normal_(old.heads["snap"].out_proj.weight, std=0.5)  # a trained, non-zero head
    _warm_start_from_ema(new, {"ema_model": old.state_dict()})
    feat, phi, bp = torch.randn(1, 4, 20, 20, 20), torch.rand(1, 1, 20, 20, 20), torch.rand(1, 1, 20, 20, 20)
    a, b = old.heads["snap"](feat, phi, bp), new.heads["snap"](feat, phi, bp)
    assert a.abs().max() > 1e-3 and torch.equal(a, b)
    assert all((p == 0).all() for p in new.heads["snap"].extra.parameters())


def test_nonfinite_gradients_are_detected_before_the_optimizer_step():
    import torch

    from vesuvius.neural_tracing.winding_models.atlas_surface.train import clip_group_grads

    a, b, frozen = (torch.nn.Parameter(torch.ones(3)) for _ in range(3))
    opt = torch.optim.AdamW([{"name": "decoder", "params": [a], "lr": 1e-2}, {"name": "heads", "params": [b], "lr": 1e-2},
                             {"name": "backbone", "params": [frozen], "lr": 0.0}])
    a.grad, b.grad = torch.full((3,), 10.0), torch.full((3,), 0.1)
    norms, ok = clip_group_grads(opt, 1.0)
    assert ok and set(norms) == {"decoder", "heads"}                        # a delayed group is not looked at
    assert float(norms["decoder"]) == pytest.approx(300 ** 0.5) and float(a.grad.norm()) == pytest.approx(1.0, abs=1e-4)
    for bad in (float("nan"), float("inf")):
        a.grad, b.grad = torch.ones(3), torch.tensor([0.0, bad, 0.0])
        norms, ok = clip_group_grads(opt, 1.0)
        assert not ok and torch.isfinite(norms["decoder"]) and not torch.isfinite(norms["heads"])
