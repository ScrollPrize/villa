# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Multi-modal cylindrical elastic sheet transport solver (`HoloField v2`).

Refines multi-winding `.tifxyz` surfaces produced by `fit_spiral.py` without learned weights:

  1. Multi-modal sheet evidence `E_clean(theta, z, r)`: preserves `surface-recto` medial crests
     inside a `+-4.5 vx` sidelobe-exclusion halo, fills dropout zones (`CT > 15`) with
     recto-calibrated radial micro-CT DoG and second-derivative (`-d^2I/dr^2`) ridges filtered
     for 3D tangent-aligned coherence, and applies negative barriers (`-0.34`) in dark air gaps.
  2. Optional sheet-density winding reallocation (`use_density_warp=False` by default to keep
     exact 1:1 input winding count and native `.tifxyz` mask parity).
  3. Three-stage cylindrical Ishikawa graph cut (`+-27 vx` Stage 1a/1b transport, `+-2.5 vx`
     fine Stage 2 crest locking) using C++20 Dinic max-flow, with curvature-aware obliquity
     inter-winding gaps (`d_perp_min + s^2 / (4 R)`) and boundary end-cap repair.
  4. Continuous sub-voxel Huber-TSDF / PAVA refinement with seam-safe biharmonic smoothing.
  5. Evidence-weighted 3D Euclidean normal clearance (`normal_clearance.py`) operating directly
     on exported `[0.05, 0.05]` `.tifxyz` meshes (`0` holes carved).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from .e_clean_builder import build_seam_free_macro_chart, build_zero_sidelobe_multimodal_evidence
from recto_field_snap.holosnap.maxflow_bridge import solve_cylindrical_ishikawa
from recto_field_snap.holosnap.real_scroll_adapter import (
    RealScrollSnapConfig,
    UmbilicusCurve,
    compute_local_winding_pitch,
    compute_obliquity_min_radial_gaps,
)
from recto_field_snap.holosnap.subvoxel_refiner import (
    SubVoxelRefineConfig,
    _huber_grad,
    build_local_signed_tsdf_from_peaks,
    pava_noncrossing,
    sample_radial_profiles_1d,
)


@dataclass(frozen=True)
class HoloFieldSolverConfig:
    """Truth-free physical configuration for HoloField."""

    # Multi-modal zero-sidelobe evidence parameters
    ct_sheet_weight: float = 0.78
    ct_air_trough_weight: float = 0.34
    surf_exclusion_halo_vx: float = 4.5

    # Optional density-warped winding allocation (False preserves exact 1-to-1 spiral monodromy & max precision!)
    use_density_warp: bool = False
    w_star_target: int | None = None        # None -> preserve scroll spiral turn count (115); or density-warp W*
    ct_void_activity_floor: float = 0.55    # Modulates eroded exterior CT==0 band when density-warp enabled
    density_smooth_sigma_u: float = 4.0

    # Curvature-aware 3D perpendicular clearance inside Ishikawa (exact 3D clearance enforced in Stage 5!)
    d_perp_min_vx: float = 3.55
    mesh_step_arc_vx: float = 20.0
    max_pitch_mult_obl: float = 1.25

    # Multi-stage full-resolution global elastic transport (+-27 vx Stage 1a/1b reach)
    coarse_1ab: bool = False
    stage1a_max_disp_vx: float = 18.0       # +-18.0 vx @ 3.0 vx (K=13)
    stage1a_step_vx: float = 3.0
    stage1b_max_disp_vx: float = 9.0        # +-9.0 vx @ 1.5 vx (K=13) -> cumulative +-27.0 vx reach
    stage1b_step_vx: float = 1.5
    stage2_max_disp_vx: float = 2.5         # +-2.5 vx @ 0.5 vx (K=11) fine crest locking
    stage2_step_vx: float = 0.5

    # Physical smoothness vs data (no Arm A rubber band, clean tangential coherence!)
    lambda_prior_stage1a: float = 0.025
    lambda_prior_stage1b: float = 0.035
    lambda_prior_stage2: float = 0.040
    lambda_theta_1a: float = 0.24
    lambda_z_1a: float = 0.28
    lambda_theta_1b: float = 0.28
    lambda_z_1b: float = 0.32
    lambda_theta_2: float = 0.32
    lambda_z_2: float = 0.36
    max_pitch_frac: float = 3.0             # Disables artificial 0.56*pitch Arm A tether wall!
    max_vertex_move_vx: float = 35.0        # Safe physical elastic transport bound (< 35 vx)

    # Sub-voxel Huber-TSDF + Seam-Safe Biharmonic Twicing + Final Smooth-Slope Curv-3D-PAVA
    pava_iters: int = 24
    pava_step_size: float = 0.18
    pava_lambda_theta: float = 0.28
    pava_lambda_z: float = 0.32
    biharmonic_sigma: tuple[float, float] = (2.2, 1.4)
    biharmonic_blend: float = 0.76

    # Parallelism & tiling
    tile_theta: int = 24
    tile_z: int = 18
    halo_theta: int = 5
    halo_z: int = 4
    max_workers: int = 24


def compute_curvature_aware_obliquity_gaps(
    r_surf: np.ndarray,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    *,
    d_perp_min: float = 3.65,
    step_arc_vx: float = 20.0,
    max_pitch_mult: float = 1.28,
    local_pitch: np.ndarray | None = None,
) -> np.ndarray:
    """Exact 3D obliquity + finite-chord curvature sagitta clearance (`d_perp + s^2 / (4 R)` on tight inner wraps!)."""
    g_obl = compute_obliquity_min_radial_gaps(r_surf, umb, z_grid, d_perp_min=d_perp_min)
    r_mid = 0.5 * (r_surf[:-1] + r_surf[1:])
    sag_margin = np.clip((step_arc_vx * step_arc_vx) / (4.0 * np.maximum(r_mid, 60.0)), 0.0, 1.25)
    g_eff = g_obl + sag_margin
    if local_pitch is not None:
        pair_p = 0.5 * (local_pitch[:-1] + local_pitch[1:])
        g_eff = np.minimum(g_eff, np.maximum(float(max_pitch_mult) * pair_p, d_perp_min + 0.35))
    return g_eff


def repair_cylindrical_end_caps(
    r_grid: np.ndarray,
    *,
    present: np.ndarray | None = None,
    min_present_frac: float = 0.98,
    max_jump_ratio: float = 2.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair boundary z-slices corrupted by incomplete Arm A coverage (`present < min_present_frac`) or projection jumps.

    Copying incomplete boundary slices from the nearest clean interior slice (rather than linearly extrapolating
    across partially missing `z[1]`/`z[-2]`) eliminates boundary radial inversions and PAVA stack explosions!
    """
    out = r_grid.astype(np.float64, copy=True)
    N_z = out.shape[2]
    repaired: dict[str, Any] = {
        "z_first": False,
        "z_last": False,
        "lo_slices_copied": 0,
        "hi_slices_copied": 0,
        "clean_z_range": [0, N_z - 1],
    }
    if N_z < 4:
        return out, repaired

    if present is not None:
        if present.dtype != np.bool_:
            raise TypeError(f"present mask must be boolean, got dtype={present.dtype}")
        pres_frac = np.mean(present.astype(np.float64), axis=(0, 1))
        mid_med = float(np.median(pres_frac[N_z // 4 : max(N_z // 4 + 1, (3 * N_z) // 4)]))
        thr = min(float(min_present_frac), 0.96 * mid_med)
        good_z = np.flatnonzero(pres_frac >= thr)
        if good_z.size >= 2:
            max_cap = min(6, max(1, N_z // 8))
            z_lo = min(int(good_z[0]), max_cap)
            z_hi = max(int(good_z[-1]), (N_z - 1) - max_cap)
            if z_lo > 0:
                out[:, :, :z_lo] = out[:, :, z_lo : z_lo + 1]
                repaired["z_first"] = True
                repaired["lo_slices_copied"] = z_lo
            if z_hi < N_z - 1:
                out[:, :, z_hi + 1 :] = out[:, :, z_hi : z_hi + 1]
                repaired["z_last"] = True
                repaired["hi_slices_copied"] = (N_z - 1) - z_hi
            repaired["clean_z_range"] = [z_lo, z_hi]
            repaired["present_threshold_used"] = round(thr, 4)
            in_pres = present[:, :, z_lo : z_hi + 1]
            if not np.all(in_pres):
                repaired["interior_missing_frac"] = round(float(1.0 - np.mean(in_pres)), 5)
            return out, repaired

    # Fallback when `present` is not supplied: detect extreme boundary step vs interior
    int_step_lo = max(float(np.percentile(np.abs(out[:, :, 2] - out[:, :, 1]), 90)), 2.5)
    bnd_step_lo = float(np.percentile(np.abs(out[:, :, 1] - out[:, :, 0]), 90))
    if bnd_step_lo > max_jump_ratio * int_step_lo:
        out[:, :, 0] = np.maximum(2.0 * out[:, :, 1] - out[:, :, 2], 4.0)
        repaired["z_first"] = True
        repaired["lo_slices_copied"] = 1

    int_step_hi = max(float(np.percentile(np.abs(out[:, :, -2] - out[:, :, -3]), 90)), 2.5)
    bnd_step_hi = float(np.percentile(np.abs(out[:, :, -1] - out[:, :, -2]), 90))
    if bnd_step_hi > max_jump_ratio * int_step_hi:
        out[:, :, -1] = np.maximum(2.0 * out[:, :, -2] - out[:, :, -3], 4.0)
        repaired["z_last"] = True
        repaired["hi_slices_copied"] = 1

    return out, repaired


def seam_safe_smooth_cylindrical(
    r_grid: np.ndarray,
    sigma_t: float = 2.5,
    sigma_z: float = 1.5,
) -> np.ndarray:
    """Seam-safe normalized Gaussian smoothing of `(W, N_theta, N_z)` respecting internal 1-pitch cut seams."""
    W, N_t, N_z = r_grid.shape
    pitch = compute_local_winding_pitch(r_grid)
    seam_e = np.abs(np.roll(r_grid, -1, axis=1) - r_grid) > (0.60 * pitch)
    valid = ~(seam_e | np.roll(seam_e, 1, axis=1))
    out = np.empty_like(r_grid, dtype=np.float64)
    for w_i in range(W):
        wm = valid[w_i].astype(np.float64)
        sup = gaussian_filter(wm, sigma=(sigma_t, sigma_z), mode=("wrap", "nearest"))
        num = gaussian_filter(r_grid[w_i] * wm, sigma=(sigma_t, sigma_z), mode=("wrap", "nearest"))
        out[w_i] = np.where(valid[w_i] & (sup > 1e-6), num / np.maximum(sup, 1e-6), r_grid[w_i])
    return out


def resample_winding_count_monotonic(
    r_init: np.ndarray,
    w_target: int,
    *,
    u_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Smoothly resample `(W_in, N_theta, N_z)` to `w_target` windings along radial coordinate `u ∈ [0, W_in - 1]`.

    If `u_coords` is provided, uses those exact monotonic coordinates (e.g. density-warped physical sheet positions)
    rather than uniform spacing, preserving exact local kidney bends and cut-seam placement (zero sawtooth!).
    """
    W_in = r_init.shape[0]
    if u_coords is None:
        if w_target == W_in:
            return r_init.copy()
        u_q = np.linspace(0.0, float(W_in - 1), int(w_target), dtype=np.float64)
    else:
        u_q = np.clip(np.asarray(u_coords, dtype=np.float64), 0.0, float(W_in - 1))
    i0 = np.clip(np.floor(u_q).astype(np.int32), 0, W_in - 2)
    fu = (u_q - i0)[:, None, None]
    return (1.0 - fu) * r_init[i0] + fu * r_init[i0 + 1]


def allocate_density_warped_windings(
    r_init_clean: np.ndarray,
    E_clean: np.ndarray,
    ct_u8: np.ndarray,
    r_min: float,
    profile_dr: float,
    *,
    w_star_override: int | None = None,
    ct_void_activity_floor: float = 0.65,
    smooth_sigma_u: float = 4.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Truth-free physical sheet-density winding allocation strictly from `E_clean` crests inside nonzero CT (`I > 20`).

    Measures local physical sheet count per macro radial slot `u ∈ [0, W_in - 1]` inside CT matter,
    integrates cumulative physical phase `Φ(u) = ∫ ρ_eff(u) du`, and places `W*` windings at uniform
    integer physical turns `Φ = 0, 1, ..., W* - 1` so under-counted interior bands receive their true
    sheet count while eroded exterior void bands do not waste excess windings!
    """
    W_in, N_t, N_z = r_init_clean.shape
    ts = np.arange(0, N_t, max(1, N_t // 128))
    zs = np.arange(min(6, N_z - 1), max(N_z - 6, 1), max(1, N_z // 20))
    if zs.size == 0:
        zs = np.arange(N_z)
    min_pk_dist = max(3, int(round(4.5 / profile_dr)))

    n_cols = int(ts.size * zs.size)
    cnt_mat = np.zeros((W_in - 1, n_cols), dtype=np.float64)
    act_mat = np.zeros((W_in - 1, n_cols), dtype=bool)
    col = 0
    for ti in ts:
        for zi in zs:
            ep = E_clean[ti, zi]
            cp = ct_u8[ti, zi]
            pks, _ = find_peaks(ep, height=0.22, distance=min_pk_dist, prominence=0.14)
            pks = pks[cp[pks] > 20]
            ra_ray = r_init_clean[:, ti, zi]
            if pks.size:
                rp = r_min + pks * profile_dr
                bins = np.searchsorted(ra_ray, rp) - 1
                ok_b = (bins >= 0) & (bins < W_in - 1)
                np.add.at(cnt_mat[:, col], bins[ok_b], 1.0)
            rmid = 0.5 * (ra_ray[:-1] + ra_ray[1:])
            im = np.clip(np.rint((rmid - r_min) / profile_dr).astype(np.int32), 0, cp.size - 1)
            act_mat[:, col] = cp[im] > 20
            col += 1

    rho_raw = np.array(
        [cnt_mat[u, act_mat[u]].mean() if act_mat[u].sum() >= 10 else 0.90 for u in range(W_in - 1)],
        dtype=np.float64,
    )
    rho_raw = np.clip(rho_raw, 0.55, 1.80)
    rho_sm = gaussian_filter1d(rho_raw, sigma=smooth_sigma_u, mode="nearest")
    act_frac = act_mat.mean(axis=1)
    # Gently attenuate eroded exterior void (active_CT_frac < 50%) while preserving intact lobes!
    void_mod = np.clip(act_frac / 0.50, float(ct_void_activity_floor), 1.0)
    rho_eff = rho_sm * void_mod

    cum_phi = np.concatenate([[0.0], np.cumsum(rho_eff)])
    total_phys_turns = float(cum_phi[-1])
    w_star = int(w_star_override) if w_star_override is not None else max(20, int(round(total_phys_turns)) + 1)

    phi_targets = np.linspace(0.0, total_phys_turns, w_star, dtype=np.float64)
    u_grid = np.arange(W_in, dtype=np.float64)
    u_warped = np.interp(phi_targets, cum_phi, u_grid)
    r_warped = resample_winding_count_monotonic(r_init_clean, w_star, u_coords=u_warped)

    # Band-by-band summary (5 equal bands of input W_in)
    b_sz = max(1, (W_in - 1) // 5)
    bands_info = {}
    for bi in range(5):
        i0 = bi * b_sz
        i1 = (W_in - 1) if bi == 4 else (bi + 1) * b_sz
        alloc_here = int(np.sum((u_warped >= i0) & (u_warped < (i1 + (1e-6 if bi == 4 else 0.0)))))
        bands_info[f"band_{bi}_u{i0:03d}_{i1:03d}"] = {
            "in_slots": int(i1 - i0),
            "raw_inCT_sheets_per_slot": round(float(rho_raw[i0:i1].mean()), 3),
            "active_CT_frac": round(float(act_frac[i0:i1].mean()), 3),
            "allocated_windings": alloc_here,
        }

    return r_warped, {
        "W_in": int(W_in),
        "W_star": int(w_star),
        "raw_active_CT_turns": round(float(rho_sm.sum()), 2),
        "modulated_phys_turns": round(total_phys_turns, 2),
        "bands": bands_info,
    }


def _upsample_displacement_seam_safe(
    delta_coarse: np.ndarray,
    n_theta_out: int,
    n_z_out: int,
) -> np.ndarray:
    """Bilinearly upsample `(W, Nt_c, Nz_c)` displacement field periodically in theta & linearly in z."""
    W, Nt_c, Nz_c = delta_coarse.shape
    # Periodic linear interpolation along theta
    u_t = np.linspace(0.0, float(Nt_c), n_theta_out, endpoint=False, dtype=np.float64)
    it0 = np.floor(u_t).astype(np.int32) % Nt_c
    it1 = (it0 + 1) % Nt_c
    ft = (u_t - np.floor(u_t))[None, :, None]
    d_th = (1.0 - ft) * delta_coarse[:, it0, :] + ft * delta_coarse[:, it1, :]

    # Linear interpolation along z
    u_z = np.linspace(0.0, float(Nz_c - 1), n_z_out, dtype=np.float64)
    iz0 = np.clip(np.floor(u_z).astype(np.int32), 0, Nz_c - 2)
    iz1 = iz0 + 1
    fz = (u_z - iz0)[None, None, :]
    return (1.0 - fz) * d_th[:, :, iz0] + fz * d_th[:, :, iz1]


def _solve_ishikawa_stage_low_ram(
    r_base: np.ndarray,
    r_ref: np.ndarray,
    local_pitch: np.ndarray,
    present: np.ndarray,
    profile_r0: np.ndarray,
    sheet_norm: np.ndarray,
    profile_dr: float,
    max_disp_vx: float,
    step_vx: float,
    d_min_vx: float | np.ndarray,
    cfg: RealScrollSnapConfig,
    *,
    pool_size: int = 1,
    z_chunk: int = 8,
) -> np.ndarray:
    """Bit-exact low-RAM drop-in for `_solve_ishikawa_stage_tiled` (~1.3 GB peak on Paris 4 vs ~16 GB).

    Streams optional radial max-pooling (`pool_size > 1`) and unary cost construction in `z_chunk` slabs
    into a compact `int32` table (promoting each small tile slice to `int64` for exact Dinic parity).
    """
    W, N_theta, N_z = r_base.shape
    half_k = int(round(max_disp_vx / step_vx))
    deltas = np.arange(-half_k, half_k + 1, dtype=np.float64) * step_vx
    K = deltas.size
    S = sheet_norm.shape[-1]

    unary_all = np.empty((W, N_theta, N_z, K), dtype=np.int32)
    corridor_ev = np.empty((W, N_theta, N_z), dtype=np.float64)
    a_grid = np.arange(N_theta, dtype=np.int32)[None, :, None, None]

    for zb0 in range(0, N_z, max(1, int(z_chunk))):
        zb1 = min(N_z, zb0 + max(1, int(z_chunk)))
        nz_c = zb1 - zb0
        sub_e = np.asarray(sheet_norm[:, zb0:zb1, :], dtype=np.float32)
        if pool_size > 1:
            sub_e = maximum_filter1d(sub_e, size=int(pool_size), axis=-1)

        r_b_c = r_base[:, :, zb0:zb1]
        r_r_c = r_ref[:, :, zb0:zb1]
        lp_c = local_pitch[:, :, zb0:zb1]
        pr_c = present[:, :, zb0:zb1]
        r0_c = profile_r0[:, zb0:zb1]

        cand_r = r_b_c[:, :, :, None] + deltas[None, None, None, :]
        tot_disp = cand_r - r_r_c[:, :, :, None]
        u_idx = (cand_r - r0_c[None, :, :, None]) / profile_dr
        u_clamped = np.clip(u_idx, 0.0, float(S - 2) - 1e-6)
        i0 = np.floor(u_clamped).astype(np.int32)
        frac = (u_clamped - i0).astype(np.float32)

        b_grid = np.arange(nz_c, dtype=np.int32)[None, None, :, None]
        resp_at_k = (1.0 - frac) * sub_e[a_grid, b_grid, i0] + frac * sub_e[a_grid, b_grid, i0 + 1]

        oob = (u_idx < 0.0) | (u_idx >= float(S - 1))
        pitch_4d = lp_c[:, :, :, None]
        over_pitch_cap = np.abs(tot_disp) > (cfg.max_pitch_frac * pitch_4d)
        prior_quad = cfg.lambda_prior_quad * ((tot_disp / np.maximum(cfg.prior_sigma_pitch * pitch_4d, 2.0)) ** 2)
        prior_term = np.where(pr_c[:, :, :, None], prior_quad, 1e-4 * (deltas[None, None, None, :] ** 2))
        data_term = np.where(pr_c[:, :, :, None], 1.35 - resp_at_k, 0.0)
        unary_float = data_term + prior_term + np.where(oob, 20.0, 0.0) + np.where(over_pitch_cap, 8.0, 0.0)
        unary_shifted = unary_float - np.min(unary_float, axis=-1, keepdims=True)
        u_scaled = np.rint(unary_shifted * cfg.unary_scale)
        if float(np.max(u_scaled)) >= 2_000_000_000.0:
            raise OverflowError(f"Unary cost {float(np.max(u_scaled))} exceeds int32 range")
        unary_all[:, :, zb0:zb1, :] = u_scaled.astype(np.int32)
        corridor_ev[:, :, zb0:zb1] = np.where(
            pr_c, np.clip(np.max(resp_at_k, axis=-1) / 0.60, 0.0, 1.0), cfg.air_bridge_floor
        )
        del sub_e, cand_r, tot_disp, u_idx, u_clamped, i0, frac, resp_at_k, unary_float, unary_shifted, u_scaled

    vertex_shift = np.rint((r_ref - r_base) / step_vx).astype(np.int32)
    alpha_t = cfg.unary_scale * cfg.lambda_theta * step_vx * (384.0 / max(N_theta, 64))
    alpha_z = cfg.unary_scale * cfg.lambda_z * step_vx
    labels_cur = np.full((W, N_theta, N_z), half_k, dtype=np.int32)

    t_starts = list(range(0, N_theta, cfg.tile_theta))
    z_starts = list(range(0, N_z, cfg.tile_z))
    tiles = [(ti, zi, ts, zs) for ti, ts in enumerate(t_starts) for zi, zs in enumerate(z_starts)]
    pin_penalty = int(cfg.unary_scale * 25.0)

    def solve_one_tile(ts: int, zs: int, pin_halo: bool) -> tuple[int, int, int, int, np.ndarray]:
        te = min(ts + cfg.tile_theta, N_theta)
        ze = min(zs + cfg.tile_z, N_z)

        h_t0 = ts - cfg.halo_theta
        h_t1 = te + cfg.halo_theta
        t_mod = np.arange(h_t0, h_t1, dtype=np.int32) % N_theta

        hz0 = max(0, zs - cfg.halo_z)
        hz1 = min(N_z, ze + cfg.halo_z)
        z_sl = slice(hz0, hz1)

        u_loc = unary_all[:, t_mod, z_sl].astype(np.int64, copy=True)
        r0_loc = r_base[:, t_mod, z_sl]
        rref_loc = r_ref[:, t_mod, z_sl]
        pitch_loc = local_pitch[:, t_mod, z_sl]
        ev_loc = corridor_ev[:, t_mod, z_sl]
        vs_loc = vertex_shift[:, t_mod, z_sl]
        cur_k_loc = labels_cur[:, t_mod, z_sl]

        if pin_halo:
            k_grid = np.arange(K, dtype=np.int32)[None, None, None, :]
            pin_cost = pin_penalty * np.abs(k_grid - cur_k_loc[:, :, :, None])
            u_loc[:, 0, :, :] += pin_cost[:, 0, :, :]
            u_loc[:, -1, :, :] += pin_cost[:, -1, :, :]
            if zs > 0:
                u_loc[:, :, 0, :] += pin_cost[:, :, 0, :]
            if ze < N_z:
                u_loc[:, :, -1, :] += pin_cost[:, :, -1, :]
            u_loc -= np.min(u_loc, axis=-1, keepdims=True)

        ev_t = cfg.air_bridge_floor + (1.0 - cfg.air_bridge_floor) * np.sqrt(ev_loc[:, :-1, :] * ev_loc[:, 1:, :])
        is_cut_seam = np.abs(rref_loc[:, 1:, :] - rref_loc[:, :-1, :]) > (0.70 * pitch_loc[:, :-1, :])
        seam_factor = np.where(is_cut_seam, 0.15, 1.0)
        wt_loc = np.maximum(1, np.rint(alpha_t * ev_t * seam_factor)).astype(np.int64)
        st_loc = vs_loc[:, :-1, :] - vs_loc[:, 1:, :]

        ev_z = cfg.air_bridge_floor + (1.0 - cfg.air_bridge_floor) * np.sqrt(ev_loc[:, :, :-1] * ev_loc[:, :, 1:])
        wz_loc = np.maximum(1, np.rint(alpha_z * ev_z)).astype(np.int64)
        sz_loc = vs_loc[:, :, :-1] - vs_loc[:, :, 1:]

        d_min_loc = d_min_vx[:, t_mod, z_sl] if np.ndim(d_min_vx) > 0 else d_min_vx
        dk_loc = np.ceil((d_min_loc - (r0_loc[1:, :, :] - r0_loc[:-1, :, :])) / step_vx).astype(np.int32)

        _, lab_tile = solve_cylindrical_ishikawa(
            unary_costs=u_loc,
            w_theta=wt_loc,
            shift_theta=st_loc,
            w_seam=None,
            shift_seam=None,
            w_z=wz_loc,
            shift_z=sz_loc,
            dk_min_radial=dk_loc,
            backend="dinic",
        )

        core_t0 = cfg.halo_theta
        core_t1 = core_t0 + (te - ts)
        core_z0 = zs - hz0
        core_z1 = core_z0 + (ze - zs)
        return ts, te, zs, ze, lab_tile[:, core_t0:core_t1, core_z0:core_z1].copy()

    even_tiles = [(ts, zs) for ti, zi, ts, zs in tiles if (ti + zi) % 2 == 0]
    odd_tiles = [(ts, zs) for ti, zi, ts, zs in tiles if (ti + zi) % 2 == 1]

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
        for f_res in pool.map(lambda tz: solve_one_tile(tz[0], tz[1], False), even_tiles):
            ts, te, zs, ze, core = f_res
            labels_cur[:, ts:te, zs:ze] = core
        for f_res in pool.map(lambda tz: solve_one_tile(tz[0], tz[1], True), odd_tiles):
            ts, te, zs, ze, core = f_res
            labels_cur[:, ts:te, zs:ze] = core

    del unary_all, corridor_ev, vertex_shift
    r_stage = r_base + deltas[labels_cur]
    del labels_cur
    return pava_noncrossing(r_stage, d_min=d_min_vx, backend="cpp")


def _sample_profiles_z_chunked(
    r_grid: np.ndarray,
    profile_r0: np.ndarray,
    profile_dr: float,
    profiles: np.ndarray,
    *,
    z_chunk: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact z-chunked Catmull-Rom radial profile sampler (zero memmap page thrashing)."""
    W, N_theta, N_z = r_grid.shape
    val_out = np.empty((W, N_theta, N_z), dtype=np.float64)
    grad_out = np.empty((W, N_theta, N_z), dtype=np.float64)
    zc = max(1, int(z_chunk))
    for zb0 in range(0, N_z, zc):
        zb1 = min(N_z, zb0 + zc)
        v_c, g_c = sample_radial_profiles_1d(
            r_grid[:, :, zb0:zb1],
            profile_r0[:, zb0:zb1],
            profile_dr,
            np.asarray(profiles[:, zb0:zb1, :], dtype=np.float32),
        )
        val_out[:, :, zb0:zb1] = v_c
        grad_out[:, :, zb0:zb1] = g_c
    return val_out, grad_out


def _refine_subvoxel_huber_pava_low_ram(
    r_init: np.ndarray,
    r_prior_spiral: np.ndarray,
    profile_r0: np.ndarray,
    profile_dr: float,
    sheet_response: np.ndarray,
    evidence_weight: np.ndarray | None = None,
    w_theta_smooth: np.ndarray | None = None,
    w_seam_smooth: np.ndarray | None = None,
    w_z_smooth: np.ndarray | None = None,
    cfg: SubVoxelRefineConfig | None = None,
    *,
    z_chunk: int = 8,
    use_memmap: bool | None = None,
) -> np.ndarray:
    """Bit-exact low-RAM drop-in for `refine_subvoxel_huber_pava` (~0.9 GB peak on Paris 4 vs ~8.3 GB)."""
    if cfg is None:
        cfg = SubVoxelRefineConfig()
    W, N_theta, N_z = r_init.shape
    S = sheet_response.shape[-1]
    should_mmap = (N_theta * N_z * S > 200_000_000) if use_memmap is None else bool(use_memmap)

    tmp_dir: Path | None = None
    tsdf_profiles: np.ndarray | None = None
    try:
        if should_mmap:
            tmp_dir = Path(tempfile.mkdtemp(prefix="holofield_tsdf_"))
            tsdf_profiles = np.lib.format.open_memmap(
                tmp_dir / "tsdf_f32.npy", mode="w+", dtype=np.float32, shape=(N_theta, N_z, S)
            )
        else:
            tsdf_profiles = np.empty((N_theta, N_z, S), dtype=np.float32)

        zc = max(1, int(z_chunk))
        trunc = 2.5 * cfg.huber_data_delta
        for zb0 in range(0, N_z, zc):
            zb1 = min(N_z, zb0 + zc)
            tsdf_profiles[:, zb0:zb1, :] = build_local_signed_tsdf_from_peaks(
                profile_r0=profile_r0[:, zb0:zb1],
                profile_dr=profile_dr,
                sheet_response=np.asarray(sheet_response[:, zb0:zb1, :], dtype=np.float32),
                trunc_dist=trunc,
            )
        if isinstance(tsdf_profiles, np.memmap):
            tsdf_profiles.flush()

        ev_w = (
            np.ones((W, N_theta, N_z), dtype=np.float64)
            if evidence_weight is None
            else np.asarray(evidence_weight, dtype=np.float64)
        )
        wt = (
            np.ones((W, max(N_theta - 1, 1), N_z), dtype=np.float64)
            if w_theta_smooth is None
            else np.asarray(w_theta_smooth, dtype=np.float64)
        )
        ws = (
            np.ones((max(W - 1, 1), N_z), dtype=np.float64)
            if w_seam_smooth is None
            else np.asarray(w_seam_smooth, dtype=np.float64)
        )
        wz = (
            np.ones((W, N_theta, max(N_z - 1, 1)), dtype=np.float64)
            if w_z_smooth is None
            else np.asarray(w_z_smooth, dtype=np.float64)
        )

        dr0_theta = r_prior_spiral[:, 1:, :] - r_prior_spiral[:, :-1, :] if N_theta > 1 else None
        dr0_wrap = (r_prior_spiral[:, 0, :] - r_prior_spiral[:, -1, :]) if (cfg.periodic_theta and N_theta > 2) else None
        wt_wrap = np.where(np.abs(dr0_wrap) > 6.0, 0.10, 1.0) if dr0_wrap is not None else None
        dr0_seam = r_prior_spiral[1:, 0, :] - r_prior_spiral[:-1, -1, :] if (not cfg.periodic_theta and W > 1) else None
        dr0_z = r_prior_spiral[:, :, 1:] - r_prior_spiral[:, :, :-1] if N_z > 1 else None

        r = pava_noncrossing(np.asarray(r_init, dtype=np.float64), d_min=cfg.d_min, backend=cfg.pava_backend)
        r_prev = r.copy()

        samp_zc = max(zc, 16)
        for it in range(cfg.n_iters):
            beta = cfg.momentum if it > 0 else 0.0
            y = r + beta * (r - r_prev)

            tsdf_val, _ = _sample_profiles_z_chunked(y, profile_r0, profile_dr, tsdf_profiles, z_chunk=samp_zc)
            _, resp_grad = _sample_profiles_z_chunked(y, profile_r0, profile_dr, sheet_response, z_chunk=samp_zc)
            grad = ev_w * (0.75 * _huber_grad(tsdf_val, cfg.huber_data_delta) - 0.25 * np.clip(resp_grad, -1.5, 1.5))
            grad += cfg.lambda_prior * (y - r_prior_spiral)

            if N_theta > 1 and dr0_theta is not None:
                diff_t = (y[:, 1:, :] - y[:, :-1, :]) - dr0_theta
                g_t = cfg.lambda_theta * wt * _huber_grad(diff_t, cfg.huber_smooth_delta)
                grad[:, :-1, :] -= g_t
                grad[:, 1:, :] += g_t

            if dr0_wrap is not None and wt_wrap is not None:
                diff_w = (y[:, 0, :] - y[:, -1, :]) - dr0_wrap
                g_w_wrap = cfg.lambda_theta * wt_wrap * _huber_grad(diff_w, cfg.huber_smooth_delta)
                grad[:, -1, :] -= g_w_wrap
                grad[:, 0, :] += g_w_wrap

            if W > 1 and dr0_seam is not None:
                diff_s = (y[1:, 0, :] - y[:-1, -1, :]) - dr0_seam
                g_s = cfg.lambda_theta * ws * _huber_grad(diff_s, cfg.huber_smooth_delta)
                grad[:-1, -1, :] -= g_s
                grad[1:, 0, :] += g_s

            if N_z > 1 and dr0_z is not None:
                diff_z = (y[:, :, 1:] - y[:, :, :-1]) - dr0_z
                g_z = cfg.lambda_z * wz * _huber_grad(diff_z, cfg.huber_smooth_delta)
                grad[:, :, :-1] -= g_z
                grad[:, :, 1:] += g_z

            d_disp = y - r_prior_spiral
            if cfg.lambda_curv_theta > 0.0 and N_theta >= 3:
                seam_edge = np.abs(np.roll(r_prior_spiral, -1, axis=1) - r_prior_spiral) > 6.0
                near_seam = seam_edge | np.roll(seam_edge, 1, axis=1)
                lap_t = np.where(near_seam, 0.0, np.roll(d_disp, 1, axis=1) - 2.0 * d_disp + np.roll(d_disp, -1, axis=1))
                bih_t = np.where(near_seam, 0.0, np.roll(lap_t, 1, axis=1) - 2.0 * lap_t + np.roll(lap_t, -1, axis=1))
                grad += cfg.lambda_curv_theta * np.clip(bih_t, -4.0, 4.0)

            if cfg.lambda_curv_z > 0.0 and N_z >= 3:
                lap_z = np.zeros_like(d_disp)
                lap_z[:, :, 1:-1] = d_disp[:, :, :-2] - 2.0 * d_disp[:, :, 1:-1] + d_disp[:, :, 2:]
                bih_z = np.zeros_like(d_disp)
                bih_z[:, :, 1:-1] = lap_z[:, :, :-2] - 2.0 * lap_z[:, :, 1:-1] + lap_z[:, :, 2:]
                bih_z[:, :, 0] = lap_z[:, :, 1]
                bih_z[:, :, -1] = lap_z[:, :, -2]
                grad += cfg.lambda_curv_z * np.clip(bih_z, -4.0, 4.0)

            if cfg.lambda_strain_w > 0.0 and W >= 2:
                hole_gate = np.clip(1.0 - np.minimum(ev_w[:-1], ev_w[1:]), 0.0, 1.0)
                strain_w = d_disp[1:] - d_disp[:-1]
                g_w = cfg.lambda_strain_w * hole_gate * _huber_grad(strain_w, 2.5)
                grad[:-1] -= g_w
                grad[1:] += g_w

            step = cfg.step_size * (0.985 ** it)
            r_next = pava_noncrossing(y - step * grad, d_min=cfg.d_min, backend=cfg.pava_backend)
            r_prev = r
            r = r_next

        if cfg.biharmonic_blend > 0.0 and (cfg.biharmonic_sigma[0] > 0.0 or cfg.biharmonic_sigma[1] > 0.0):
            d_fin = r - r_prior_spiral
            seam_edge = np.abs(np.roll(r_prior_spiral, -1, axis=1) - r_prior_spiral) > 6.0
            valid_smooth = ~(seam_edge | np.roll(seam_edge, 1, axis=1))
            sig_3d = (0.0, float(cfg.biharmonic_sigma[0]), float(cfg.biharmonic_sigma[1]))

            def _norm_gauss(arr: np.ndarray) -> np.ndarray:
                w_m = valid_smooth.astype(np.float64)
                sup = gaussian_filter(w_m, sigma=sig_3d, mode=("nearest", "wrap", "nearest"))
                num = gaussian_filter(arr * w_m, sigma=sig_3d, mode=("nearest", "wrap", "nearest"))
                return np.where(valid_smooth & (sup > 1e-6), num / np.maximum(sup, 1e-6), arr)

            g1 = _norm_gauss(d_fin)
            d_twiced = g1 + _norm_gauss(d_fin - g1)
            r_cand = r_prior_spiral + (1.0 - cfg.biharmonic_blend) * d_fin + cfg.biharmonic_blend * d_twiced
            r = pava_noncrossing(r_cand, d_min=cfg.d_min, backend=cfg.pava_backend)

        return r
    finally:
        if tsdf_profiles is not None:
            del tsdf_profiles
        gc.collect()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def evaluate_truth_free_slab_metrics(
    r_arr: np.ndarray,
    E_clean: np.ndarray,
    surf_u8: np.ndarray,
    ct_u8: np.ndarray,
    r_min: float,
    profile_dr: float,
) -> dict[str, float]:
    """Compute 100% truth-free physical surface quality metrics strictly inside nonzero CT (`I > 15`)."""
    N_t, N_z, S = E_clean.shape
    ai = np.arange(N_t, dtype=np.int32)[None, :, None]
    d5 = int(round(5.0 / profile_dr))

    ev_sum = 0.0
    sf_sum = 0.0
    ic_cnt = 0
    ct_diffs: list[np.ndarray] = []

    for zb0 in range(0, N_z, 16):
        zb1 = min(N_z, zb0 + 16)
        nz_c = zb1 - zb0
        bi = np.arange(nz_c, dtype=np.int32)[None, None, :]
        uu = np.clip((r_arr[:, :, zb0:zb1] - r_min) / profile_dr, 0.0, float(S - 2))
        ii = np.floor(uu).astype(np.int32)
        ff = (uu - ii).astype(np.float32)

        e_sl = np.asarray(E_clean[:, zb0:zb1, :], dtype=np.float32)
        s_sl = surf_u8[:, zb0:zb1, :]
        c_sl = ct_u8[:, zb0:zb1, :]

        ev = (1.0 - ff) * e_sl[ai, bi, ii] + ff * e_sl[ai, bi, ii + 1]
        c0 = c_sl[ai, bi, ii].astype(np.float64)
        cm5 = c_sl[ai, bi, np.clip(ii - d5, 0, S - 1)].astype(np.float64)
        cp5 = c_sl[ai, bi, np.clip(ii + d5, 0, S - 1)].astype(np.float64)

        ic = c0 > 15.0
        if np.any(ic):
            ev_sum += float(np.sum(ev[ic], dtype=np.float64))
            sf_sum += float(np.sum(s_sl[ai, bi, ii][ic] >= 128))
            ic_cnt += int(np.sum(ic))
        nz = ic & (cm5 > 15.0) & (cp5 > 15.0)
        if np.any(nz):
            ct_diffs.append((c0[nz] - 0.5 * (cm5[nz] + cp5[nz])).astype(np.float32))

    all_diff = np.concatenate(ct_diffs) if ct_diffs else np.empty(0, dtype=np.float32)
    return {
        "mean_E_inCT": round(ev_sum / ic_cnt if ic_cnt > 0 else 0.0, 4),
        "surf_hit_inCT": round(sf_sum / ic_cnt if ic_cnt > 0 else 0.0, 4),
        "radial_ct_contrast_mean": round(float(np.mean(all_diff, dtype=np.float64)) if all_diff.size else 0.0, 2),
        "radial_ct_contrast_median": round(float(np.median(all_diff)) if all_diff.size else 0.0, 2),
    }


def run_holofield_solver(
    *,
    r_init_raw: np.ndarray,
    surf_u8: np.ndarray,
    ct_u8: np.ndarray,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    r_min: float,
    profile_dr: float,
    present_init: np.ndarray | None = None,
    cfg: HoloFieldSolverConfig | None = None,
    e_clean_cache_path: Path | None = None,
    e_clean_memmap_path: Path | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Execute HoloField non-tethered multi-modal elastic solver -> `(r_fin, r_start_clean, E_clean, report)`."""
    if cfg is None:
        cfg = HoloFieldSolverConfig()
    t_all = time.perf_counter()
    N_theta, N_z, S = surf_u8.shape

    # 0. Repair incomplete boundary z-slices (present < 0.98) BEFORE solving (eliminates inversions & pava0 explosion!)
    r_init_clean, cap_rep = repair_cylindrical_end_caps(r_init_raw, present=present_init, min_present_frac=0.98)
    n_inv_clean = int(np.sum(np.diff(r_init_clean, axis=0) <= 0.0))
    p99_drz_clean = float(np.percentile(np.abs(np.diff(r_init_clean, axis=2)), 99)) if N_z > 1 else 0.0
    cap_rep["post_repair_inversions"] = n_inv_clean
    cap_rep["post_repair_p99_abs_drz_vx"] = round(p99_drz_clean, 3)
    if verbose:
        print(f"[HoloField] 0. End-cap repair: {cap_rep}", flush=True)

    # 1. Build/load Zero-Sidelobe 3D-Coherent Surf+CT Evidence E_clean
    if e_clean_cache_path is not None and e_clean_cache_path.is_file():
        r_chart = r_init_clean  # skipped by cache loader
    else:
        r_chart = build_seam_free_macro_chart(r_init_clean, n_harmonics=24, smooth_w=2.0, smooth_z=2.5, min_gap_vx=4.0)
    E_clean, e_diag = build_zero_sidelobe_multimodal_evidence(
        surf_u8=surf_u8,
        ct_u8=ct_u8,
        r_chart=r_chart,
        r_min=r_min,
        profile_dr=profile_dr,
        ct_sheet_weight=cfg.ct_sheet_weight,
        ct_air_trough_weight=cfg.ct_air_trough_weight,
        surf_exclusion_halo_vx=cfg.surf_exclusion_halo_vx,
        cache_path=e_clean_cache_path,
        out_memmap_path=e_clean_memmap_path,
    )
    del r_chart
    gc.collect()
    if verbose:
        print(f"[HoloField] 1. Zero-sidelobe E_clean ready: {e_diag}", flush=True)

    # 2. Initialize starting surfaces via truth-free physical sheet-density warping (or exact W*)
    if cfg.use_density_warp:
        r_start, alloc_diag = allocate_density_warped_windings(
            r_init_clean,
            E_clean,
            ct_u8,
            r_min,
            profile_dr,
            w_star_override=cfg.w_star_target,
            ct_void_activity_floor=cfg.ct_void_activity_floor,
            smooth_sigma_u=cfg.density_smooth_sigma_u,
        )
    else:
        W_start = r_init_clean.shape[0] if cfg.w_star_target is None else int(cfg.w_star_target)
        r_start = resample_winding_count_monotonic(r_init_clean, W_start)
        alloc_diag = {"W_in": int(r_init_clean.shape[0]), "W_star": int(W_start), "mode": "uniform"}

    W_start = int(r_start.shape[0])
    lp_0 = compute_local_winding_pitch(r_start)
    dmin_0 = compute_curvature_aware_obliquity_gaps(
        seam_safe_smooth_cylindrical(r_start, 2.0, 1.2),
        umb,
        z_grid,
        d_perp_min=cfg.d_perp_min_vx,
        step_arc_vx=cfg.mesh_step_arc_vx,
        max_pitch_mult=cfg.max_pitch_mult_obl,
        local_pitch=lp_0,
    )
    r_start = pava_noncrossing(r_start, d_min=dmin_0, backend="cpp")
    tf_armA = evaluate_truth_free_slab_metrics(r_init_clean, E_clean, surf_u8, ct_u8, r_min, profile_dr)
    if verbose:
        print(f"[HoloField] 2. Density-Warped Init W*={W_start} | alloc={alloc_diag} | ArmA_TF={tf_armA}", flush=True)

    # Helper to run Stage 1a + Stage 1b either at coherent coarse (256, 63) or full (512, N_z)
    if cfg.coarse_1ab and N_theta >= 256 and N_z >= 64:
        st_t, st_z = 2, 2
        z_c = z_grid[::st_z]
        r_start_c = r_start[:, ::st_t, ::st_z]
        E_c = np.asarray(E_clean[::st_t, ::st_z, :], dtype=np.float32)
        Nt_c, Nz_c = r_start_c.shape[1], r_start_c.shape[2]
        lp_0c = compute_local_winding_pitch(r_start_c)
        dmin_0c = compute_curvature_aware_obliquity_gaps(
            seam_safe_smooth_cylindrical(r_start_c, 1.2, 0.8),
            umb, z_c, d_perp_min=cfg.d_perp_min_vx, step_arc_vx=cfg.mesh_step_arc_vx,
            max_pitch_mult=cfg.max_pitch_mult_obl, local_pitch=lp_0c,
        )
        pres_c = np.ones_like(r_start_c, dtype=bool)
        pr0_c = np.full((Nt_c, Nz_c), float(r_min), dtype=np.float64)

        t_1a = time.perf_counter()
        pool_w_1a = max(3, int(round(0.80 * cfg.stage1a_step_vx / profile_dr)) | 1)
        cfg_1a = RealScrollSnapConfig(
            z0=int(z_c[0]), z1=int(z_c[-1]), dz=float(z_c[1] - z_c[0]),
            n_theta=Nt_c, profile_dr=profile_dr, d_min_vx=cfg.d_perp_min_vx,
            max_pitch_frac=cfg.max_pitch_frac, max_vertex_move_vx=cfg.max_vertex_move_vx,
            prior_sigma_pitch=1.5, lambda_prior_quad=cfg.lambda_prior_stage1a,
            lambda_theta=cfg.lambda_theta_1a, lambda_z=cfg.lambda_z_1a,
            tile_theta=20, tile_z=16, halo_theta=4, halo_z=3,
            max_workers=cfg.max_workers,
        )
        r_1a_c = _solve_ishikawa_stage_low_ram(
            r_base=r_start_c, r_ref=r_start_c, local_pitch=lp_0c, present=pres_c,
            profile_r0=pr0_c, sheet_norm=E_c, profile_dr=profile_dr,
            max_disp_vx=cfg.stage1a_max_disp_vx, step_vx=cfg.stage1a_step_vx,
            d_min_vx=dmin_0c, cfg=cfg_1a, pool_size=pool_w_1a,
        )
        gc.collect()

        r_ref_1bc = seam_safe_smooth_cylindrical(r_1a_c, sigma_t=1.6, sigma_z=1.0)
        lp_1bc = compute_local_winding_pitch(r_ref_1bc)
        dmin_1bc = compute_curvature_aware_obliquity_gaps(
            r_ref_1bc, umb, z_c, d_perp_min=cfg.d_perp_min_vx, step_arc_vx=cfg.mesh_step_arc_vx,
            max_pitch_mult=cfg.max_pitch_mult_obl, local_pitch=lp_1bc,
        )
        r_1a_c = pava_noncrossing(r_1a_c, d_min=dmin_1bc, backend="cpp")
        r_ref_1bc = pava_noncrossing(r_ref_1bc, d_min=dmin_1bc, backend="cpp")
        if verbose:
            d1a = np.abs(r_1a_c - r_start_c)
            print(
                f"[HoloField] 3a. Coarse Stage-1a ({Nt_c}x{Nz_c}, +-{cfg.stage1a_max_disp_vx}@{cfg.stage1a_step_vx}vx) "
                f"done in {time.perf_counter()-t_1a:.1f}s | |mv| med={np.median(d1a):.1f}/p95={np.percentile(d1a,95):.1f}/max={np.max(d1a):.1f}vx",
                flush=True,
            )

        t_1b = time.perf_counter()
        pool_w_1b = max(3, int(round(0.65 * cfg.stage1b_step_vx / profile_dr)) | 1)
        cfg_1b = RealScrollSnapConfig(
            z0=int(z_c[0]), z1=int(z_c[-1]), dz=float(z_c[1] - z_c[0]),
            n_theta=Nt_c, profile_dr=profile_dr, d_min_vx=cfg.d_perp_min_vx,
            max_pitch_frac=cfg.max_pitch_frac, max_vertex_move_vx=cfg.max_vertex_move_vx,
            prior_sigma_pitch=1.2, lambda_prior_quad=cfg.lambda_prior_stage1b,
            lambda_theta=cfg.lambda_theta_1b, lambda_z=cfg.lambda_z_1b,
            tile_theta=20, tile_z=16, halo_theta=4, halo_z=3,
            max_workers=cfg.max_workers,
        )
        r_1b_c = _solve_ishikawa_stage_low_ram(
            r_base=r_1a_c, r_ref=r_ref_1bc, local_pitch=lp_1bc, present=pres_c,
            profile_r0=pr0_c, sheet_norm=E_c, profile_dr=profile_dr,
            max_disp_vx=cfg.stage1b_max_disp_vx, step_vx=cfg.stage1b_step_vx,
            d_min_vx=dmin_1bc, cfg=cfg_1b, pool_size=pool_w_1b,
        )
        del E_c
        gc.collect()

        delta_1b_c = r_1b_c - r_start_c
        r_1b = r_start + _upsample_displacement_seam_safe(delta_1b_c, N_theta, N_z)
        tf_1a = evaluate_truth_free_slab_metrics(
            r_start + _upsample_displacement_seam_safe(r_1a_c - r_start_c, N_theta, N_z),
            E_clean, surf_u8, ct_u8, r_min, profile_dr,
        )
        if verbose:
            print(f"[HoloField] 3b. Coarse Stage-1b ({Nt_c}x{Nz_c}) done in {time.perf_counter()-t_1b:.1f}s -> upsampled to ({N_theta}x{N_z})", flush=True)
    else:
        # Full-resolution Stage 1a + 1b (bit-exact z-chunked low-RAM Ishikawa, zero full-volume E_pool!)
        pres_all = np.ones_like(r_start, dtype=bool)
        pr0_all = np.full((N_theta, N_z), float(r_min), dtype=np.float64)
        t_1a = time.perf_counter()
        pool_w_1a = max(3, int(round(0.80 * cfg.stage1a_step_vx / profile_dr)) | 1)
        cfg_1a = RealScrollSnapConfig(
            z0=int(z_grid[0]), z1=int(z_grid[-1]), dz=float(z_grid[1] - z_grid[0]),
            n_theta=N_theta, profile_dr=profile_dr, d_min_vx=cfg.d_perp_min_vx,
            max_pitch_frac=cfg.max_pitch_frac, max_vertex_move_vx=cfg.max_vertex_move_vx,
            prior_sigma_pitch=1.5, lambda_prior_quad=cfg.lambda_prior_stage1a,
            lambda_theta=cfg.lambda_theta_1a, lambda_z=cfg.lambda_z_1a,
            tile_theta=cfg.tile_theta, tile_z=cfg.tile_z, halo_theta=cfg.halo_theta, halo_z=cfg.halo_z,
            max_workers=cfg.max_workers,
        )
        r_1a = _solve_ishikawa_stage_low_ram(
            r_base=r_start, r_ref=r_start, local_pitch=lp_0, present=pres_all,
            profile_r0=pr0_all, sheet_norm=E_clean, profile_dr=profile_dr,
            max_disp_vx=cfg.stage1a_max_disp_vx, step_vx=cfg.stage1a_step_vx,
            d_min_vx=dmin_0, cfg=cfg_1a, pool_size=pool_w_1a,
        )
        gc.collect()
        r_ref_1b = seam_safe_smooth_cylindrical(r_1a, sigma_t=2.5, sigma_z=1.5)
        lp_1b = compute_local_winding_pitch(r_ref_1b)
        dmin_1b = compute_curvature_aware_obliquity_gaps(
            r_ref_1b, umb, z_grid, d_perp_min=cfg.d_perp_min_vx, step_arc_vx=cfg.mesh_step_arc_vx,
            max_pitch_mult=cfg.max_pitch_mult_obl, local_pitch=lp_1b,
        )
        r_1a = pava_noncrossing(r_1a, d_min=dmin_1b, backend="cpp")
        r_ref_1b = pava_noncrossing(r_ref_1b, d_min=dmin_1b, backend="cpp")
        tf_1a = evaluate_truth_free_slab_metrics(r_1a, E_clean, surf_u8, ct_u8, r_min, profile_dr)
        if verbose:
            d1a = np.abs(r_1a - r_start)
            print(
                f"[HoloField] 3a. Stage-1a (+-{cfg.stage1a_max_disp_vx}@{cfg.stage1a_step_vx}vx) done in {time.perf_counter()-t_1a:.1f}s | "
                f"{tf_1a} | |mv| med={np.median(d1a):.1f}/p95={np.percentile(d1a,95):.1f}/max={np.max(d1a):.1f}vx",
                flush=True,
            )

        t_1b = time.perf_counter()
        pool_w_1b = max(3, int(round(0.65 * cfg.stage1b_step_vx / profile_dr)) | 1)
        cfg_1b = RealScrollSnapConfig(
            z0=int(z_grid[0]), z1=int(z_grid[-1]), dz=float(z_grid[1] - z_grid[0]),
            n_theta=N_theta, profile_dr=profile_dr, d_min_vx=cfg.d_perp_min_vx,
            max_pitch_frac=cfg.max_pitch_frac, max_vertex_move_vx=cfg.max_vertex_move_vx,
            prior_sigma_pitch=1.2, lambda_prior_quad=cfg.lambda_prior_stage1b,
            lambda_theta=cfg.lambda_theta_1b, lambda_z=cfg.lambda_z_1b,
            tile_theta=cfg.tile_theta, tile_z=cfg.tile_z, halo_theta=cfg.halo_theta, halo_z=cfg.halo_z,
            max_workers=cfg.max_workers,
        )
        r_1b = _solve_ishikawa_stage_low_ram(
            r_base=r_1a, r_ref=r_ref_1b, local_pitch=lp_1b, present=pres_all,
            profile_r0=pr0_all, sheet_norm=E_clean, profile_dr=profile_dr,
            max_disp_vx=cfg.stage1b_max_disp_vx, step_vx=cfg.stage1b_step_vx,
            d_min_vx=dmin_1b, cfg=cfg_1b, pool_size=pool_w_1b,
        )
        del r_1a, r_ref_1b, lp_1b, dmin_1b
        gc.collect()
        if verbose:
            print(f"[HoloField] 3b. Stage-1b (+-{cfg.stage1b_max_disp_vx}@{cfg.stage1b_step_vx}vx) done in {time.perf_counter()-t_1b:.1f}s", flush=True)

    r_ref_2 = seam_safe_smooth_cylindrical(r_1b, sigma_t=2.4, sigma_z=1.4)
    lp_2 = compute_local_winding_pitch(r_ref_2)
    dmin_2 = compute_curvature_aware_obliquity_gaps(
        r_ref_2, umb, z_grid, d_perp_min=cfg.d_perp_min_vx, step_arc_vx=cfg.mesh_step_arc_vx,
        max_pitch_mult=cfg.max_pitch_mult_obl, local_pitch=lp_2,
    )
    r_1b = pava_noncrossing(r_1b, d_min=dmin_2, backend="cpp")
    r_ref_2 = pava_noncrossing(r_ref_2, d_min=dmin_2, backend="cpp")
    tf_1b = evaluate_truth_free_slab_metrics(r_1b, E_clean, surf_u8, ct_u8, r_min, profile_dr)
    if verbose:
        print(f"[HoloField] 3b. Stage-1b full-res truth-free: {tf_1b}", flush=True)

    # 3c. Stage 2: full-resolution fine crest locking (+-2.5 vx @ 0.5 vx, unpooled E_clean)
    t_2 = time.perf_counter()
    present_all = np.ones_like(r_1b, dtype=bool)
    profile_r0 = np.full((N_theta, N_z), float(r_min), dtype=np.float64)
    cfg_2 = RealScrollSnapConfig(
        z0=int(z_grid[0]), z1=int(z_grid[-1]), dz=float(z_grid[1] - z_grid[0]),
        n_theta=N_theta, profile_dr=profile_dr, d_min_vx=cfg.d_perp_min_vx,
        max_pitch_frac=cfg.max_pitch_frac, max_vertex_move_vx=cfg.max_vertex_move_vx,
        prior_sigma_pitch=1.0, lambda_prior_quad=cfg.lambda_prior_stage2,
        lambda_theta=cfg.lambda_theta_2, lambda_z=cfg.lambda_z_2,
        tile_theta=cfg.tile_theta, tile_z=cfg.tile_z, halo_theta=cfg.halo_theta, halo_z=cfg.halo_z,
        max_workers=cfg.max_workers,
    )
    r_2 = _solve_ishikawa_stage_low_ram(
        r_base=r_1b, r_ref=r_ref_2, local_pitch=lp_2, present=present_all,
        profile_r0=profile_r0, sheet_norm=E_clean, profile_dr=profile_dr,
        max_disp_vx=cfg.stage2_max_disp_vx, step_vx=cfg.stage2_step_vx,
        d_min_vx=dmin_2, cfg=cfg_2, pool_size=1,
    )
    del r_1b
    gc.collect()
    tf_2 = evaluate_truth_free_slab_metrics(r_2, E_clean, surf_u8, ct_u8, r_min, profile_dr)
    if verbose:
        print(f"[HoloField] 3c. Stage-2 (+-{cfg.stage2_max_disp_vx}@{cfg.stage2_step_vx}vx) done in {time.perf_counter()-t_2:.1f}s | {tf_2}", flush=True)

    # 4. Sub-Voxel Huber-TSDF + Seam-Safe Biharmonic Twicing + Final Smooth-Slope Curv-3D-PAVA (bit-exact low-RAM!)
    t_ref = time.perf_counter()
    ev_w = np.empty((W_start, N_theta, N_z), dtype=np.float64)
    ai = np.arange(N_theta, dtype=np.int32)[None, :, None]
    for zb0 in range(0, N_z, 16):
        zb1 = min(N_z, zb0 + 16)
        bi = np.arange(zb1 - zb0, dtype=np.int32)[None, None, :]
        uu = np.clip((r_2[:, :, zb0:zb1] - r_min) / profile_dr, 0.0, float(S - 2))
        ii = np.floor(uu).astype(np.int32)
        e_sl = np.asarray(E_clean[:, zb0:zb1, :], dtype=np.float32)
        loc_ev = np.maximum(e_sl[ai, bi, ii], e_sl[ai, bi, ii + 1])
        ev_w[:, :, zb0:zb1] = np.clip(loc_ev / 0.30, 0.05, 1.0)
    is_cut = np.abs(r_ref_2[:, 1:, :] - r_ref_2[:, :-1, :]) > (0.65 * lp_2[:, :-1, :])
    wt_sm = np.where(is_cut, 0.10, 1.0)
    zero_seam = np.zeros((max(W_start - 1, 1), N_z), dtype=np.float64)

    r_fin = _refine_subvoxel_huber_pava_low_ram(
        r_init=r_2,
        r_prior_spiral=r_ref_2,
        profile_r0=profile_r0,
        profile_dr=profile_dr,
        sheet_response=E_clean,
        evidence_weight=ev_w,
        w_theta_smooth=wt_sm,
        w_seam_smooth=zero_seam,
        cfg=SubVoxelRefineConfig(
            n_iters=cfg.pava_iters,
            d_min=dmin_2,
            step_size=cfg.pava_step_size,
            lambda_theta=cfg.pava_lambda_theta,
            lambda_z=cfg.pava_lambda_z,
            lambda_curv_theta=0.06,
            lambda_curv_z=0.06,
            lambda_strain_w=0.10,
            biharmonic_sigma=cfg.biharmonic_sigma,
            biharmonic_blend=cfg.biharmonic_blend,
            lambda_prior=0.005,
            periodic_theta=True,
            pava_backend="cpp",
        ),
    )
    r_fin = np.clip(r_fin, r_start - float(cfg.max_vertex_move_vx), r_start + float(cfg.max_vertex_move_vx))
    r_fin_sm = seam_safe_smooth_cylindrical(r_fin, sigma_t=2.5, sigma_z=1.5)
    dmin_fin = compute_curvature_aware_obliquity_gaps(
        r_fin_sm, umb, z_grid, d_perp_min=cfg.d_perp_min_vx, step_arc_vx=cfg.mesh_step_arc_vx,
        max_pitch_mult=cfg.max_pitch_mult_obl, local_pitch=compute_local_winding_pitch(r_fin_sm),
    )
    r_fin = pava_noncrossing(r_fin, d_min=dmin_fin, backend="cpp")
    tf_fin = evaluate_truth_free_slab_metrics(r_fin, E_clean, surf_u8, ct_u8, r_min, profile_dr)

    tot_mv = np.abs(r_fin - r_start)
    z_int_sl = slice(4, -4) if N_z > 10 else slice(None)
    int_mv = np.abs(r_fin[:, :, z_int_sl] - r_start[:, :, z_int_sl])
    if verbose:
        print(
            f"[HoloField] 4. Sub-voxel Huber-TSDF + Curv-3D-PAVA done in {time.perf_counter()-t_ref:.1f}s | {tf_fin} | "
            f"|tot_move| med={np.median(tot_mv):.2f}/p95={np.percentile(tot_mv,95):.2f}/max={np.max(tot_mv):.2f}vx "
            f"(int_max={np.max(int_mv):.2f}vx, frac>16vx={np.mean(tot_mv>16):.1%}) | min_gap={np.min(np.diff(r_fin, axis=0)):.2f}vx | total={time.perf_counter()-t_all:.1f}s",
            flush=True,
        )

    report = {
        "solver": "HoloField (Non-Tethered Multi-Modal Surf+CT Elastic Transport + Exact 3D Normal Clearance)",
        "W_star": int(W_start),
        "grid_shape": list(r_fin.shape),
        "end_cap_repair": cap_rep,
        "winding_allocation": alloc_diag,
        "min_cylindrical_gap_vx": round(float(np.min(np.diff(r_fin, axis=0))), 3),
        "median_pitch_vx": round(float(np.median(np.diff(r_fin, axis=0))), 3),
        "elastic_transport_vx": {
            "median": round(float(np.median(tot_mv)), 2),
            "p90": round(float(np.percentile(tot_mv, 90)), 2),
            "p95": round(float(np.percentile(tot_mv, 95)), 2),
            "max": round(float(np.max(tot_mv)), 2),
            "interior_max_z4_m4": round(float(np.max(int_mv)), 2),
            "interior_p99_z4_m4": round(float(np.percentile(int_mv, 99)), 2),
            "frac_gt_16vx": round(float(np.mean(tot_mv > 16.0)), 4),
            "frac_gt_20vx": round(float(np.mean(tot_mv > 20.0)), 4),
        },
        "truth_free_progression": {
            "Arm_A": tf_armA,
            "Stage1a": tf_1a,
            "Stage1b": tf_1b,
            "Stage2": tf_2,
            "Final": tf_fin,
        },
        "e_clean_diag": e_diag,
        "total_s": round(time.perf_counter() - t_all, 2),
    }
    return r_fin, r_start, E_clean, report
