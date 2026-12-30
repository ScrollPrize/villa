"""Local CT cartography for thickness, recto/verso interface, contact, and crack masks."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "vesuvius.coupled_recto_align requires opencv-python-headless "
            "(install vesuvius[models] or vesuvius[render])"
        ) from exc
    return cv2


def _smooth_masked(arr: np.ndarray, valid: np.ndarray, sigma_px: float, ds: int = 4) -> np.ndarray:
    """Normalized convolution Gaussian smoothing preserving mask boundaries and sheet continuity."""
    cv2 = _require_cv2()
    H, W = arr.shape
    if ds > 1 and min(H, W) >= 64:
        sh, sw = max(8, H // ds), max(8, W // ds)
        a_d = cv2.resize(np.where(valid, arr, 0.0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        m_d = cv2.resize(valid.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        sig = max(0.5, float(sigma_px) / float(ds))
        num = gaussian_filter(a_d, sigma=sig)
        den = np.maximum(gaussian_filter(m_d, sigma=sig), 1e-5)
        out = cv2.resize((num / den).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        num = gaussian_filter(np.where(valid, arr, 0.0).astype(np.float32), sigma=float(sigma_px))
        den = np.maximum(gaussian_filter(valid.astype(np.float32), sigma=float(sigma_px)), 1e-5)
        out = (num / den).astype(np.float32)
    return np.where(valid, out, 0.0).astype(np.float32)


def _dp_1d_track(cost: np.ndarray, lam: float, step_vox: float) -> np.ndarray:
    """Bidirectional min-sum 1D DP along axis 2 for topologically continuous sheet core tracking."""
    K, B, N = cost.shape
    fwd = np.empty_like(cost)
    bwd = np.empty_like(cost)
    tc1 = lam * (step_vox ** 2)
    fwd[:, :, 0] = cost[:, :, 0]
    for j in range(1, N):
        prev = fwd[:, :, j - 1]
        best = prev.copy()
        np.minimum(best[1:], prev[:-1] + tc1, out=best[1:])
        np.minimum(best[:-1], prev[1:] + tc1, out=best[:-1])
        fj = cost[:, :, j] + best
        fj -= fj.min(axis=0, keepdims=True)
        fwd[:, :, j] = fj
    bwd[:, :, -1] = 0.0
    for j in range(N - 2, -1, -1):
        nxt = bwd[:, :, j + 1] + cost[:, :, j + 1]
        best = nxt.copy()
        np.minimum(best[:-1], nxt[1:] + tc1, out=best[:-1])
        np.minimum(best[1:], nxt[:-1] + tc1, out=best[1:])
        best -= best.min(axis=0, keepdims=True)
        bwd[:, :, j] = best
    return fwd + bwd


def _sample_z_stack_at_offsets(ct_ds: np.ndarray, z_axis: np.ndarray, z_query: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (D, H, W) CT volume at per-pixel float query depth z_query (H, W)."""
    D, H, W = ct_ds.shape
    z0, step = float(z_axis[0]), float(z_axis[1] - z_axis[0])
    pos = np.clip((z_query - z0) / step, 0.0, float(D - 1.0001))
    lo = np.floor(pos).astype(np.int32)
    f = (pos - lo).astype(np.float32)
    hi = np.minimum(D - 1, lo + 1)
    yy, xx = np.ogrid[:H, :W]
    return ((1.0 - f) * ct_ds[lo, yy, xx] + f * ct_ds[hi, yy, xx]).astype(np.float32)


def map_sheets_pure_ct(
    ct_slab: np.ndarray,
    z_axis_vox: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    vox_um: float = 8.64,
    down: int = 4,
    N_xyz: np.ndarray | None = None,
    max_core_dz: float = 3.5,
) -> dict[str, np.ndarray | dict]:
    """Build pure-CT volumetric sheet cartography on a normal-aligned CT slab (D, H, W)."""
    cv2 = _require_cv2()
    D, H, W = ct_slab.shape
    z_axis = np.asarray(z_axis_vox, dtype=np.float32)
    if z_axis.shape != (D,) or not np.all(np.diff(z_axis) > 0):
        raise ValueError("z_axis_vox must be strictly increasing with length D")
    step_z = float(np.median(np.diff(z_axis)))
    mid_idx = int(np.argmin(np.abs(z_axis)))
    v = (ct_slab[mid_idx] > 0) if valid is None else np.asarray(valid, dtype=bool)

    ds = max(1, int(down)) if min(H, W) >= 160 else 1
    sh, sw = max(8, (H + ds - 1) // ds), max(8, (W + ds - 1) // ds)

    has_holes = not bool(v.all())
    if ds > 1:
        val_ds = cv2.resize(v.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        m_area = cv2.resize(v.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) if has_holes else None
    else:
        val_ds = v.copy()
        m_area = None

    ct_ds = np.empty((D, sh, sw), dtype=np.float32)
    for i in range(D):
        sl = ct_slab[i].astype(np.float32, copy=False)
        if ds > 1:
            if has_holes:
                num = cv2.resize(np.where(v, sl, 0.0), (sw, sh), interpolation=cv2.INTER_AREA)
                sl = np.where(m_area > 1e-4, num / np.maximum(m_area, 1e-4), 0.0).astype(np.float32)
            else:
                sl = cv2.resize(sl, (sw, sh), interpolation=cv2.INTER_AREA)
        if has_holes:
            ct_ds[i] = _smooth_masked(sl, val_ds, 0.9, ds=1)
        else:
            ct_ds[i] = cv2.GaussianBlur(sl, (0, 0), 0.9)

    ct_med_g = float(np.median(ct_ds[mid_idx][val_ds])) if val_ds.any() else 100.0
    col_p15 = np.percentile(ct_ds, 15.0, axis=0)
    col_p85 = np.percentile(ct_ds, 85.0, axis=0)
    col_span = np.maximum(col_p85 - col_p15, 12.0).astype(np.float32)
    sig_z = max(0.4, 0.55 / step_z)
    if has_holes:
        ct_zsm = gaussian_filter(ct_ds, sigma=(sig_z, 0.0, 0.0)).astype(np.float32)
        for k in range(D):
            ct_zsm[k] = _smooth_masked(ct_zsm[k], val_ds, 0.6, ds=1)
    else:
        ct_zsm = gaussian_filter(ct_ds, sigma=(sig_z, 0.6, 0.6)).astype(np.float32)

    core_indices = np.flatnonzero(np.abs(z_axis) <= max_core_dz + 1e-4)
    if core_indices.size < 3:
        core_indices = np.arange(max(0, mid_idx - 2), min(D, mid_idx + 3))
    z_core_grid = z_axis[core_indices]
    K = len(core_indices)
    tr_shift = max(1, int(round(3.5 / step_z)))
    cost = np.empty((K, sh, sw), dtype=np.float32)
    for k, idx in enumerate(core_indices):
        i_lo = max(0, idx - tr_shift)
        i_hi = min(D - 1, idx + tr_shift)
        ridge = (ct_zsm[idx] - 0.55 * 0.5 * (ct_zsm[i_lo] + ct_zsm[i_hi])) / col_span
        cost[k] = -1.3 * ridge + 0.045 * (z_core_grid[k] ** 2)
    cost[:, ~val_ds] = 0.045 * (z_core_grid[:, None] ** 2)

    msg_h = np.zeros_like(cost)
    msg_v = np.zeros_like(cost)
    lam = 1.35
    for _ in range(3):
        cur = cost + msg_v
        nh = _dp_1d_track(cur, lam, step_z) - cur
        nh -= nh.min(axis=0, keepdims=True)
        msg_h = 0.5 * msg_h + 0.5 * nh
        cur_t = np.transpose(cost + msg_h, (0, 2, 1))
        nv = np.transpose(_dp_1d_track(cur_t, lam, step_z) - cur_t, (0, 2, 1))
        nv -= nv.min(axis=0, keepdims=True)
        msg_v = 0.5 * msg_v + 0.5 * nv

    tot = cost + msg_h + msg_v
    best_k = np.argmin(tot, axis=0)
    yy, xx = np.indices((sh, sw))
    km = np.maximum(0, best_k - 1)
    kp = np.minimum(K - 1, best_k + 1)
    cm, c0, cp = tot[km, yy, xx], tot[best_k, yy, xx], tot[kp, yy, xx]
    denom = cm - 2.0 * c0 + cp
    delta = np.where((best_k > 0) & (best_k < K - 1) & (denom > 1e-4), 0.5 * (cm - cp) / np.maximum(denom, 1e-4), 0.0)
    z_core_ds = (z_core_grid[best_k] + step_z * np.clip(delta, -0.5, 0.5)).astype(np.float32)
    z_core_ds = _smooth_masked(z_core_ds, val_ds, 1.1, ds=1) if has_holes else gaussian_filter(z_core_ds, sigma=1.1).astype(np.float32)
    ct_core_ds = _sample_z_stack_at_offsets(ct_zsm, z_axis, z_core_ds)

    rel_max = min(
        float(z_axis[-1] - np.percentile(z_core_ds[val_ds], 90.0)) if val_ds.any() else 8.0,
        float(np.percentile(z_core_ds[val_ds], 10.0) - z_axis[0]) if val_ds.any() else 8.0,
    )
    rel_max = max(5.0, min(14.0, math.floor(rel_max * 2.0) / 2.0))
    rel_grid = np.arange(-rel_max, rel_max + 1e-4, 0.5, dtype=np.float32)
    R = len(rel_grid)
    prof = np.empty((R, sh, sw), dtype=np.float32)
    for ri, dr in enumerate(rel_grid):
        prof[ri] = _sample_z_stack_at_offsets(ct_zsm, z_axis, z_core_ds + float(dr))

    def _trace_side(side: int):
        t_lo = 2.0
        t_hi = min(9.5, rel_max - 1.0)
        t_idxs = [i for i, d in enumerate(rel_grid) if t_lo <= side * d <= t_hi]
        sub_t = prof[t_idxs]
        d_t = np.abs(rel_grid[t_idxs])
        pen_t = 0.012 * col_span[None] * ((d_t[:, None, None] - 5.2) ** 2)
        k_tr = np.argmin(sub_t + pen_t, axis=0)
        z_trough_rel = side * d_t[k_tr]

        sig_topo = max(1.2, (500.0 / vox_um) / ds)
        z_trough_rel_s = _smooth_masked(z_trough_rel, val_ds, sig_topo, ds=1)
        z_trough_rel_s = np.clip(z_trough_rel_s, t_lo, t_hi) if side > 0 else np.clip(z_trough_rel_s, -t_hi, -t_lo)
        ct_trough_s = _sample_z_stack_at_offsets(ct_zsm, z_axis, z_core_ds + z_trough_rel_s)

        z_nb_rel = np.full((sh, sw), side * min(rel_max, 11.0), dtype=np.float32)
        best_val = np.full((sh, sw), -1e9, dtype=np.float32)
        for ri, d in enumerate(rel_grid):
            ad = side * float(d)
            if ad < 3.5:
                continue
            eligible = (ad >= np.abs(z_trough_rel_s) + 1.5) & (ad <= np.abs(z_trough_rel_s) + 7.5)
            better = eligible & (prof[ri] > best_val)
            best_val = np.where(better, prof[ri], best_val)
            z_nb_rel = np.where(better, float(d), z_nb_rel)
        has_nb = best_val > -1e8
        z_nb_rel = np.where(has_nb, z_nb_rel, z_trough_rel_s + side * 3.5)
        z_nb_rel_s = _smooth_masked(z_nb_rel, val_ds, sig_topo * 1.4, ds=1)
        ct_nb_s = _sample_z_stack_at_offsets(ct_zsm, z_axis, z_core_ds + z_nb_rel_s)

        mid_lvl = 0.50 * (ct_core_ds + ct_trough_s)
        best_iface = np.full((sh, sw), side * np.clip(0.55 * np.abs(z_trough_rel_s), 1.0, 3.8), dtype=np.float32)
        best_score = np.full((sh, sw), -1e9, dtype=np.float32)
        for ri in range(1, R - 1):
            d = float(rel_grid[ri])
            ad = side * d
            if ad < 0.75 or ad > 5.5:
                continue
            inside = ad <= np.maximum(1.25, np.abs(z_trough_rel_s) - 0.75)
            grad_out = (prof[ri - side] - prof[ri + side]) / 1.0
            lvl_pen = np.abs(prof[ri] - mid_lvl) / col_span
            sc = grad_out / col_span - 0.65 * lvl_pen
            take = inside & (sc > best_score)
            best_score = np.where(take, sc, best_score)
            best_iface = np.where(take, d, best_iface)
        z_iface_rel_s = _smooth_masked(best_iface, val_ds, sig_topo, ds=1)
        if side > 0:
            z_iface_rel_s = np.clip(z_iface_rel_s, 0.75, np.maximum(1.0, z_trough_rel_s - 0.5))
        else:
            z_iface_rel_s = np.clip(z_iface_rel_s, np.minimum(-1.0, z_trough_rel_s + 0.5), -0.75)

        trough_depth = np.maximum(0.0, np.minimum(ct_core_ds, ct_nb_s) - ct_trough_s)
        trough_contrast = trough_depth / col_span
        return z_iface_rel_s, z_trough_rel_s, z_nb_rel_s, ct_trough_s, ct_nb_s, trough_depth, trough_contrast

    z_recto_rel, z_tr_hi_rel, z_up_rel, ct_tr_hi, _, drop_hi, c_hi = _trace_side(+1)
    z_verso_rel, z_tr_lo_rel, z_lo_rel, ct_tr_lo, _, drop_lo, c_lo = _trace_side(-1)

    z_recto_ds = (z_core_ds + z_recto_rel).astype(np.float32)
    z_verso_ds = (z_core_ds + z_verso_rel).astype(np.float32)
    z_tr_hi_ds = (z_core_ds + z_tr_hi_rel).astype(np.float32)
    z_tr_lo_ds = (z_core_ds + z_tr_lo_rel).astype(np.float32)
    z_up_ds = (z_core_ds + z_up_rel).astype(np.float32)
    z_lo_ds = (z_core_ds + z_lo_rel).astype(np.float32)
    thick_vox_ds = np.maximum(1.5, z_recto_ds - z_verso_ds).astype(np.float32)
    dist_up_ds = np.maximum(1.5, z_up_ds - z_core_ds).astype(np.float32)
    dist_lo_ds = np.maximum(1.5, z_core_ds - z_lo_ds).astype(np.float32)

    air_ref = float(np.percentile(np.minimum(ct_tr_hi[val_ds], ct_tr_lo[val_ds]), 25.0)) if val_ds.any() else 45.0
    pap_ref = float(np.percentile(ct_core_ds[val_ds], 65.0)) if val_ds.any() else max(air_ref + 40.0, ct_med_g)
    crack_thr = air_ref + 0.28 * max(20.0, pap_ref - air_ref)
    crack_score_ds = np.clip((crack_thr - ct_core_ds) / max(10.0, 0.25 * (pap_ref - air_ref)), 0.0, 1.0).astype(np.float32)
    crack_mask_ds = (ct_core_ds < crack_thr) & val_ds

    contact_hi = ((c_hi < 0.22) | (drop_hi < 8.0) | (dist_up_ds < thick_vox_ds + 1.2)) & val_ds & (~crack_mask_ds)
    contact_lo = ((c_lo < 0.22) | (drop_lo < 8.0) | (dist_lo_ds < thick_vox_ds + 1.2)) & val_ds & (~crack_mask_ds)
    contact_mask_ds = contact_hi | contact_lo

    bend_deg_ds = np.zeros((sh, sw), dtype=np.float32)
    flip_mask_ds = np.zeros((sh, sw), dtype=bool)
    if N_xyz is not None and N_xyz.shape[:2] == (H, W):
        Ns = N_xyz[::ds, ::ds] if ds > 1 else N_xyz
        Ns = Ns[:sh, :sw]
        if Ns.shape[:2] != (sh, sw):
            Ns = cv2.resize(N_xyz.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        norm_l = np.maximum(np.linalg.norm(Ns, axis=-1, keepdims=True), 1e-6)
        Ns = Ns / norm_l
        dx = np.pad((Ns[:, :-1] * Ns[:, 1:]).sum(-1), ((0, 0), (0, 1)), constant_values=1.0)
        dy = np.pad((Ns[:-1, :] * Ns[1:, :]).sum(-1), ((0, 1), (0, 0)), constant_values=1.0)
        bend_deg_ds = np.degrees(np.arccos(np.clip(np.minimum(dx, dy), -1.0, 1.0))).astype(np.float32)
        if val_ds.any():
            n_med = np.median(Ns[val_ds], axis=0)
            n_med /= max(1e-6, float(np.linalg.norm(n_med)))
            flip_mask_ds = ((Ns * n_med).sum(-1) < 0.0) & val_ds

    dp_sharp = np.maximum(denom, 1e-3)
    unc_ct = np.clip(0.35 / np.sqrt(dp_sharp), 0.10, 2.0)
    unc_tr = np.where(contact_hi, 1.2, 0.0) + np.where(contact_lo, 0.8, 0.0)
    unc_cr = 1.8 * crack_score_ds
    unc_geo = np.clip(bend_deg_ds / 20.0, 0.0, 3.0) + np.where(flip_mask_ds, 3.0, 0.0)
    geom_unc_ds = np.clip(unc_ct + unc_tr + unc_cr + unc_geo, 0.1, 6.0).astype(np.float32)

    def _up(a, nearest=False):
        if ds == 1:
            return (a > 0.5) if nearest else a.astype(np.float32)
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC
        res = cv2.resize(a.astype(np.float32), (W, H), interpolation=interp)
        return (res > 0.5) if nearest else res.astype(np.float32)

    z_core = np.where(v, _up(z_core_ds), 0.0).astype(np.float32)
    z_recto = np.where(v, _up(z_recto_ds), 0.0).astype(np.float32)
    z_verso = np.where(v, _up(z_verso_ds), 0.0).astype(np.float32)
    z_tr_hi = np.where(v, _up(z_tr_hi_ds), 0.0).astype(np.float32)
    z_tr_lo = np.where(v, _up(z_tr_lo_ds), 0.0).astype(np.float32)
    z_up = np.where(v, _up(z_up_ds), 0.0).astype(np.float32)
    z_lo = np.where(v, _up(z_lo_ds), 0.0).astype(np.float32)
    thick_vox = np.where(v, np.maximum(1.5, z_recto - z_verso), 0.0).astype(np.float32)
    thick_um = (thick_vox * float(vox_um)).astype(np.float32)
    dist_up = np.where(v, np.maximum(1.5, z_up - z_core), 0.0).astype(np.float32)
    dist_lo = np.where(v, np.maximum(1.5, z_core - z_lo), 0.0).astype(np.float32)
    crack_mask = _up(crack_mask_ds.astype(np.float32), nearest=True) & v
    contact_hi_full = _up(contact_hi.astype(np.float32), nearest=True) & v
    contact_lo_full = _up(contact_lo.astype(np.float32), nearest=True) & v
    contact_mask = (contact_hi_full | contact_lo_full) & v
    flip_mask = _up(flip_mask_ds.astype(np.float32), nearest=True) & v
    bend_deg = np.where(v, np.maximum(0.0, _up(bend_deg_ds)), 0.0).astype(np.float32)
    geom_unc = np.where(v, np.clip(_up(geom_unc_ds), 0.1, 6.0), 6.0).astype(np.float32)

    summary = dict(
        shape_dhw=[int(D), int(H), int(W)],
        vox_um=float(vox_um),
        valid_px=int(v.sum()),
        air_ref_ct=round(air_ref, 1),
        papyrus_ref_ct=round(pap_ref, 1),
        crack_thr_ct=round(crack_thr, 1),
        z_core_p10_p50_p90=[round(float(x), 2) for x in np.percentile(z_core[v], [10, 50, 90])] if v.any() else [],
        z_recto_p10_p50_p90=[round(float(x), 2) for x in np.percentile(z_recto[v], [10, 50, 90])] if v.any() else [],
        z_verso_p10_p50_p90=[round(float(x), 2) for x in np.percentile(z_verso[v], [10, 50, 90])] if v.any() else [],
        thickness_um_p10_p50_p90=[round(float(x), 1) for x in np.percentile(thick_um[v], [10, 50, 90])] if v.any() else [],
        dist_upper_wrap_vox_p10_p50_p90=[round(float(x), 2) for x in np.percentile(dist_up[v], [10, 50, 90])] if v.any() else [],
        dist_lower_wrap_vox_p10_p50_p90=[round(float(x), 2) for x in np.percentile(dist_lo[v], [10, 50, 90])] if v.any() else [],
        trough_upper_rel_p10_p50_p90=[round(float(x), 2) for x in np.percentile((z_tr_hi - z_core)[v], [10, 50, 90])] if v.any() else [],
        trough_lower_rel_p10_p50_p90=[round(float(x), 2) for x in np.percentile((z_core - z_tr_lo)[v], [10, 50, 90])] if v.any() else [],
        crack_pct=round(100.0 * float(crack_mask.sum()) / max(1, int(v.sum())), 2),
        contact_upper_pct=round(100.0 * float(contact_hi_full.sum()) / max(1, int(v.sum())), 2),
        contact_lower_pct=round(100.0 * float(contact_lo_full.sum()) / max(1, int(v.sum())), 2),
        contact_any_pct=round(100.0 * float(contact_mask.sum()) / max(1, int(v.sum())), 2),
        normal_flip_pct=round(100.0 * float(flip_mask.sum()) / max(1, int(v.sum())), 3),
        geom_uncertainty_vox_p50_p90=[round(float(x), 2) for x in np.percentile(geom_unc[v], [50, 90])] if v.any() else [],
    )

    return dict(
        z_core=z_core,
        z_recto=z_recto,
        z_verso=z_verso,
        thickness_vox=thick_vox,
        thickness_um=thick_um,
        z_trough_upper=z_tr_hi,
        z_trough_lower=z_tr_lo,
        z_upper_wrap=z_up,
        z_lower_wrap=z_lo,
        dist_upper_wrap_vox=dist_up,
        dist_lower_wrap_vox=dist_lo,
        crack_mask=crack_mask,
        contact_upper_mask=contact_hi_full,
        contact_lower_mask=contact_lo_full,
        contact_mask=contact_mask,
        flip_mask=flip_mask,
        bend_deg=bend_deg,
        geom_uncertainty_vox=geom_unc,
        ct_trough_upper=_up(ct_tr_hi),
        ct_trough_lower=_up(ct_tr_lo),
        valid=v,
        summary=summary,
    )
