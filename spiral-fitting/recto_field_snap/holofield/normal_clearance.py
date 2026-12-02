# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Truth-Free Evidence-Weighted Exact 3D Normal-Clearance Projector (`normal_clearance.py`).

Enforces true 3D Euclidean surface-normal non-interpenetration directly on a family of winding
meshes `{(w, zyx_w)}`:
    For every interior vertex P_i on winding w and neighbor P_j on winding w' != w within 25 vx:
        |(P_j - P_i) · N_j| >= d_clear_vx   (e.g. 3.55 vx > physical sheet separation 3.126 vx)

Crucially, when separating a colliding pair `(P_i, P_j)`, radial motion is weighted inversely by
each vertex's **truth-free physical sheet evidence `E_clean(P)`** so a surface locked dead-center
onto a high-evidence papyrus crest (`E_clean ~ 1.3`) stays pinned (`~0.0 vx` drift) while the
weaker/off-crest neighbor yields smoothly along the radial/normal axis!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from recto_field_snap.holosnap.real_scroll_adapter import UmbilicusCurve
from recto_field_snap.tifxyz_io import TifxyzSurface


def _sample_evidence_at_zyx(
    pts_zyx: np.ndarray,
    umb: UmbilicusCurve,
    E_clean: np.ndarray,
    z_grid: np.ndarray,
    r_min: float,
    profile_dr: float,
) -> np.ndarray:
    """Bilinearly sample truth-free `E_clean(N_theta, N_z, S)` at arbitrary 3D `(z, y, x)` points."""
    N_t, N_z, S = E_clean.shape
    z = pts_zyx[:, 0]
    y = pts_zyx[:, 1]
    x = pts_zyx[:, 2]
    cy, cx = umb.yx_at(z)
    dy = y - cy
    dx = x - cx
    r = np.hypot(dy, dx)
    ang = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)

    it = np.clip(np.rint(ang / (2.0 * math.pi) * N_t).astype(np.int32) % N_t, 0, N_t - 1)
    dz = float(z_grid[1] - z_grid[0]) if N_z > 1 else 1.0
    iz = np.clip(np.rint((z - float(z_grid[0])) / dz).astype(np.int32), 0, N_z - 1)
    is_r = np.clip(np.rint((r - r_min) / profile_dr).astype(np.int32), 0, S - 1)
    return E_clean[it, iz, is_r].astype(np.float64)


def project_exact_3d_normal_clearance(
    windings: list[tuple[int, str, TifxyzSurface]],
    umb: UmbilicusCurve,
    *,
    E_clean: np.ndarray | None = None,
    z_grid: np.ndarray | None = None,
    r_min: float = 4.0,
    profile_dr: float = 0.5,
    d_clear_vx: float = 3.55,
    lateral_vx: float = 25.0,
    n_iters: int = 8,
    step_gain: float = 0.65,
    smooth_sigma: tuple[float, float] = (0.75, 1.0),
    pre_smooth_radial_sigma: tuple[float, float] = (0.0, 0.0),
    pre_smooth_max_delta_vx: float = 6.0,
    fix_end_caps: bool = True,
    verbose: bool = True,
) -> tuple[list[tuple[int, str, TifxyzSurface]], dict[str, Any]]:
    """Iteratively resolve 3D normal-clearance collisions using truth-free evidence-weighted radial separation."""
    W = len(windings)
    grids = [surf.zyxs.astype(np.float64, copy=True) for _, _, surf in windings]
    valids = [surf.valid_vertex_mask.copy() for _, _, surf in windings]

    # Optionally repair extrapolated boundary rows strictly on valid vertices (never extrapolating -1.0 padding!)
    if fix_end_caps:
        for i in range(W):
            g = grids[i]
            vm = valids[i]
            if g.shape[0] >= 4:
                ok_lo = vm[0] & vm[1] & vm[2]
                if np.any(ok_lo):
                    z_step = max(float(np.median(np.abs(g[2, ok_lo, 0] - g[1, ok_lo, 0]))), 1.0)
                    if float(np.percentile(np.linalg.norm(g[1, ok_lo] - g[0, ok_lo], axis=-1), 90)) > 3.0 * z_step:
                        g[0, ok_lo] = 2.0 * g[1, ok_lo] - g[2, ok_lo]
                ok_hi = vm[-1] & vm[-2] & vm[-3]
                if np.any(ok_hi):
                    z_step = max(float(np.median(np.abs(g[-2, ok_hi, 0] - g[-3, ok_hi, 0]))), 1.0)
                    if float(np.percentile(np.linalg.norm(g[-1, ok_hi] - g[-2, ok_hi], axis=-1), 90)) > 3.0 * z_step:
                        g[-1, ok_hi] = 2.0 * g[-2, ok_hi] - g[-3, ok_hi]

    # Optional gentle tangential radial smoothing STRICTLY normalized by valid_vertex_mask (zero -1.0 padding bleed!)
    if pre_smooth_radial_sigma[0] > 0.0 or pre_smooth_radial_sigma[1] > 0.0:
        for i in range(W):
            g = grids[i]
            vm = valids[i]
            if not np.any(vm):
                continue
            Z, Y, X = g[..., 0], g[..., 1], g[..., 2]
            cy, cx = umb.yx_at(np.where(vm, Z, float(np.median(Z[vm]))))
            dy = np.where(vm, Y - cy, 0.0)
            dx = np.where(vm, X - cx, 0.0)
            rr = np.hypot(dy, dx)
            vm_f = vm.astype(np.float64)
            num = gaussian_filter(np.where(vm, rr, 0.0), sigma=pre_smooth_radial_sigma, mode="nearest")
            den = gaussian_filter(vm_f, sigma=pre_smooth_radial_sigma, mode="nearest")
            rr_s = np.where(vm & (den > 1e-6), num / np.maximum(den, 1e-6), rr)
            # Tear-guard clamp: smooths micro-wrinkles without dragging across pre-existing >40 vx mesh folds!
            if pre_smooth_max_delta_vx > 0.0:
                rr_s = np.maximum(rr + np.clip(rr_s - rr, -float(pre_smooth_max_delta_vx), float(pre_smooth_max_delta_vx)), 2.0)
            sc = np.where(vm & (rr > 1e-4), rr_s / np.maximum(rr, 1e-4), 1.0)
            g[..., 1] = np.where(vm, cy + dy * sc, g[..., 1])
            g[..., 2] = np.where(vm, cx + dx * sc, g[..., 2])

    # Precompute truth-free evidence pinning weights per vertex (higher E_clean -> stays pinned to sheet!)
    ev_grids: list[np.ndarray] = []
    for i in range(W):
        g = grids[i]
        H, C, _ = g.shape
        if E_clean is not None and z_grid is not None:
            ev_flat = _sample_evidence_at_zyx(g.reshape(-1, 3), umb, E_clean, z_grid, r_min, profile_dr)
            ev_g = np.clip(ev_flat.reshape(H, C), 0.0, 1.45)
        else:
            ev_g = np.full((H, C), 0.5, dtype=np.float64)
        ev_grids.append(ev_g)

    history: list[dict[str, Any]] = []

    for it in range(n_iters):
        P_list, N_list, Wi_list, RC_list, Ev_list = [], [], [], [], []
        for i in range(W):
            g = grids[i]
            ok = valids[i]
            Z, Y, X = g[..., 0], g[..., 1], g[..., 2]
            Xi, Xj = np.gradient(X); Yi, Yj = np.gradient(Y); Zi, Zj = np.gradient(Z)
            nx, ny, nz = Yi * Zj - Zi * Yj, Zi * Xj - Xi * Zj, Xi * Yj - Yi * Xj
            nn = np.sqrt(nx**2 + ny**2 + nz**2)
            good = ok & (nn > 0) & np.isfinite(nn)
            good[1:-1, 1:-1] &= ok[:-2, 1:-1] & ok[2:, 1:-1] & ok[1:-1, :-2] & ok[1:-1, 2:]
            good[[0, -1], :] = False
            good[:, [0, -1]] = False
            rr, cc = np.nonzero(good)
            if rr.size == 0:
                continue
            P_list.append(np.stack([X[rr, cc], Y[rr, cc], Z[rr, cc]], axis=1))
            N_list.append(np.stack([nx[rr, cc], ny[rr, cc], nz[rr, cc]], axis=1) / nn[rr, cc][:, None])
            Wi_list.append(np.full(rr.size, i, dtype=np.int32))
            RC_list.append(np.stack([rr, cc], axis=1).astype(np.int32))
            Ev_list.append(ev_grids[i][rr, cc])

        P = np.concatenate(P_list)
        N = np.concatenate(N_list)
        Wi = np.concatenate(Wi_list)
        RC = np.concatenate(RC_list)
        Ev = np.concatenate(Ev_list)

        dist, idx = cKDTree(P).query(P, k=12, distance_upper_bound=lateral_vx, workers=16)

        # Accumulate signed radial push per winding grid to resolve ALL violating pairs (perp < d_clear_vx)
        push_r = [np.zeros(grids[i].shape[:2], dtype=np.float64) for i in range(W)]
        push_cnt = [np.zeros(grids[i].shape[:2], dtype=np.float64) for i in range(W)]

        # Precompute radial coordinates for fast outward-direction determination
        # P is in (X, Y, Z) order!
        cy_p, cx_p = umb.yx_at(P[:, 2])
        rx_p = P[:, 0] - cx_p
        ry_p = P[:, 1] - cy_p
        rr_p = np.hypot(rx_p, ry_p)
        rhat_x = rx_p / np.maximum(rr_p, 1e-6)
        rhat_y = ry_p / np.maximum(rr_p, 1e-6)

        viol_mask = np.zeros(len(P), dtype=bool)
        # Check across k=1..11 neighbors for ANY violation (same criterion as score_ab.py L226!)
        for c in range(1, 12):
            j = idx[:, c]
            have = np.isfinite(dist[:, c])
            jj = np.where(have, j, 0)
            other = have & (Wi[jj] != Wi)
            if not np.any(other):
                continue
            d = P[jj] - P
            perp = np.abs((d * N[jj]).sum(1))
            lat = np.sqrt(np.maximum((d * d).sum(1) - perp**2, 0.0))
            hit = other & (perp < d_clear_vx) & (lat < lateral_vx)
            if not np.any(hit):
                continue
            viol_mask |= hit

            h_idx = np.flatnonzero(hit)
            j_idx = jj[h_idx]
            wi_h = Wi[h_idx]
            wj_h = Wi[j_idx]

            # Required perpendicular separation deficit (capped for stability)
            deficit = np.clip(d_clear_vx - perp[h_idx], 0.0, 2.5)
            # Convert perpendicular deficit to radial push using neighbor normal obliquity (clamped safely)
            cos_nj = np.clip(np.abs(N[j_idx, 0] * rhat_x[j_idx] + N[j_idx, 1] * rhat_y[j_idx]), 0.45, 1.0)
            rad_need = np.clip(deficit / cos_nj, 0.0, 3.2)

            # Sign: higher winding index MUST be pushed outward (+), lower winding index inward (-)!
            sgn_i = np.where(wi_h > wj_h, 1.0, -1.0)
            # Evidence-weighted split: pin high-E_clean sheet, yield low-E_clean sheet!
            pin_i = 0.15 + 3.0 * (Ev[h_idx] ** 2)
            pin_j = 0.15 + 3.0 * (Ev[j_idx] ** 2)
            frac_i = pin_j / (pin_i + pin_j)  # fraction of separation absorbed by i!
            frac_j = pin_i / (pin_i + pin_j)

            dp_i = step_gain * rad_need * frac_i * sgn_i
            dp_j = step_gain * rad_need * frac_j * (-sgn_i)

            # Accumulate max-magnitude push per vertex (group by winding)
            for w_u in np.unique(wi_h):
                m = wi_h == w_u
                rc = RC[h_idx[m]]
                np.add.at(push_r[w_u], (rc[:, 0], rc[:, 1]), dp_i[m])
                np.add.at(push_cnt[w_u], (rc[:, 0], rc[:, 1]), 1.0)
            for w_u in np.unique(wj_h):
                m = wj_h == w_u
                rc = RC[j_idx[m]]
                np.add.at(push_r[w_u], (rc[:, 0], rc[:, 1]), dp_j[m])
                np.add.at(push_cnt[w_u], (rc[:, 0], rc[:, 1]), 1.0)

        viol_frac = float(viol_mask.mean())
        history.append({"iter": it, "viol_frac_lt_dclear": round(viol_frac, 5)})
        if verbose:
            print(f"  [3D-Clearance] iter {it:2d}: viol(<{d_clear_vx:.2f}vx) = {viol_frac:.3%}", flush=True)
        if viol_frac < 0.008:
            break

        # Apply masked smoothed radial push to each winding (preserving exact valid masks and zero -1.0 bleed!)
        for i in range(W):
            cnt = push_cnt[i]
            if not np.any(cnt > 0):
                continue
            vm = valids[i]
            avg_dp = np.where(vm & (cnt > 0), push_r[i] / np.maximum(cnt, 1.0), 0.0)
            # Propagate interior push cleanly to border ring strictly where both interior and border are valid
            if avg_dp.shape[0] >= 3 and avg_dp.shape[1] >= 3:
                avg_dp[0, :] = np.where(vm[0, :] & vm[1, :], avg_dp[1, :], 0.0)
                avg_dp[-1, :] = np.where(vm[-1, :] & vm[-2, :], avg_dp[-2, :], 0.0)
                avg_dp[:, 0] = np.where(vm[:, 0] & vm[:, 1], avg_dp[:, 1], 0.0)
                avg_dp[:, -1] = np.where(vm[:, -1] & vm[:, -2], avg_dp[:, -2], 0.0)
            # Smooth push with normalized valid_vertex_mask Gaussian so -1.0 padding never dilutes valid edges!
            if smooth_sigma[0] > 0 or smooth_sigma[1] > 0:
                vm_f = vm.astype(np.float64)
                num = gaussian_filter(np.where(vm, avg_dp, 0.0), sigma=smooth_sigma, mode="nearest")
                den = gaussian_filter(vm_f, sigma=smooth_sigma, mode="nearest")
                dp_sm = np.where(vm & (den > 1e-6), num / np.maximum(den, 1e-6), avg_dp)
                dp_eff = np.where(vm, 0.55 * avg_dp + 0.45 * dp_sm, 0.0)
            else:
                dp_eff = np.where(vm, avg_dp, 0.0)
            dp_eff = np.clip(dp_eff, -2.5, 2.5)

            g = grids[i]
            if not np.any(vm):
                continue
            Z = g[..., 0]; Y = g[..., 1]; X = g[..., 2]
            cy, cx = umb.yx_at(np.where(vm, Z, float(np.median(Z[vm]))))
            dy = np.where(vm, Y - cy, 0.0)
            dx = np.where(vm, X - cx, 0.0)
            rr = np.hypot(dy, dx)
            r_new = np.maximum(rr + dp_eff, 2.0)
            sc = np.where(vm & (rr > 1e-4), r_new / np.maximum(rr, 1e-4), 1.0)
            g[..., 1] = np.where(vm, cy + dy * sc, g[..., 1])
            g[..., 2] = np.where(vm, cx + dx * sc, g[..., 2])

    out_windings: list[tuple[int, str, TifxyzSurface]] = []
    for i, (wid, name, orig) in enumerate(windings):
        out_windings.append(
            (
                wid,
                name,
                TifxyzSurface(
                    zyxs=grids[i].astype(np.float32),
                    scale_yx=orig.scale_yx,
                    uuid=orig.uuid,
                    source=f"{orig.source}+3dclear",
                    voxel_size_um=orig.voxel_size_um,
                    grid_orientation=orig.grid_orientation,
                    surface_orientation=orig.surface_orientation,
                    snap_conf=(orig.snap_conf.copy() if orig.snap_conf is not None else None),
                    winding=(orig.winding.copy() if orig.winding is not None else None),
                    extra_channels={k: v.copy() for k, v in orig.extra_channels.items()},
                    extra_meta=dict(orig.extra_meta),
                    inferred_cm2_per_vx2=orig.inferred_cm2_per_vx2,
                ),
            )
        )
    return out_windings, {"d_clear_vx": d_clear_vx, "iters_run": len(history), "history": history}
