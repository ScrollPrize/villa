"""Coupled three-sheet CT surface alignment in the frame of a normal-oriented slab."""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.signal import find_peaks

from ._cartography import _require_cv2, _smooth_masked, map_sheets_pure_ct


def normal_axis() -> np.ndarray:
    """Native voxel offsets along the oriented surface normal (-12..+12 at 0.5 vox)."""
    return np.linspace(-12, 12, 49, dtype=np.float32)


def _validate(cube, axis, mask, down):
    data = np.asarray(cube)
    axis = np.asarray(axis, dtype=np.float32)
    keep = np.asarray(mask, dtype=bool)
    if data.ndim != 3 or data.shape[0] != 49 or min(data.shape[1:]) < 8:
        raise ValueError("Expected (49, H, W) with H and W at least 8")
    if keep.shape != data.shape[1:] or not keep.any():
        raise ValueError("Expected a nonempty H by W validity mask")
    if not np.array_equal(axis, normal_axis()):
        raise ValueError("Expected 49 half-voxel offsets from -12 through +12")
    if data.dtype.kind not in "iuf" or not all(np.isfinite(s).all() for s in data):
        raise ValueError("CT samples must be real and finite")
    if not isinstance(down, (int, np.integer)) or down < 1:
        raise ValueError("down must be a positive integer")
    return data, axis, keep


def enforce_monotone_separation(r_stack: np.ndarray, d_min: float) -> np.ndarray:
    """Exact L2 projection onto adjacent gaps >= d_min along axis 0.

    Subtract k * d_min. The isotonic fit at i is the maximum over a <= i
    of the minimum mean on [a, b] over b >= i, evaluated in float64 across
    all columns in parallel.
    """
    values = np.asarray(r_stack, dtype=np.float64)
    if not values.ndim or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected one or more finite surfaces")
    if not np.isfinite(d_min) or d_min < 0:
        raise ValueError("Separation must be nonnegative and finite")
    n = len(values)
    offset = np.arange(n).reshape((n,) + (1,) * (values.ndim - 1)) * d_min
    adjusted = values - offset
    result = np.empty_like(adjusted)
    for i in range(n):
        best = -np.inf
        for start in range(i + 1):
            bound = np.inf
            for end in range(i + 1, n + 1):
                bound = np.minimum(bound, adjusted[start:end].mean(axis=0))
            best = np.maximum(best, bound)
        result[i] = best
    return (result + offset).astype(np.float32)


def build_global_ridge_and_slope(stack: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared 3D beam-hardening-normalized ridge energy and coherent 3D structure-tensor slope field."""
    R_len, H, W = stack.shape
    sig_r = max(0.7, min(1.4, pitch * 0.11))
    ct_sm = gaussian_filter(stack.astype(np.float32), sigma=(sig_r, min(1.0, max(0.4, H / 8.0)), 1.0))
    span = np.maximum(np.percentile(ct_sm, 92, axis=0) - np.percentile(ct_sm, 8, axis=0), 8.0)
    half_p = max(2, int(round(min(pitch * 0.44, 7.0))))
    ridge = np.empty_like(ct_sm)
    for k in range(R_len):
        i_lo = max(0, k - half_p)
        i_hi = min(R_len - 1, k + half_p)
        ridge[k] = (ct_sm[k] - 0.55 * 0.5 * (ct_sm[i_lo] + ct_sm[i_hi])) / span
    env = np.maximum(
        gaussian_filter(np.maximum(ridge, 0.0), sigma=(max(4.0, pitch * 0.75), max(1.0, min(4.0, H / 4.0)), 6.0)),
        0.14,
    )
    ridge_norm = np.clip(ridge / env, -2.0, 2.0).astype(np.float32)

    sig_y = min(2.0, max(0.6, H / 10.0))
    s = gaussian_filter(stack.astype(np.float32), sigma=(1.2, sig_y, 3.5))
    gr, gy, gx = np.gradient(s)
    sig_r_j = max(6.0, pitch * 1.25)
    sig_x_j = max(10.0, W * 0.035)
    sig_y_j = max(1.5, H * 0.10)
    Jrr = gaussian_filter(gr * gr, sigma=(sig_r_j, sig_y_j, sig_x_j))
    Jrx = gaussian_filter(gr * gx, sigma=(sig_r_j, sig_y_j, sig_x_j))
    Jry = gaussian_filter(gr * gy, sigma=(sig_r_j, sig_y_j, sig_x_j))
    eps = np.maximum(np.percentile(Jrr, 25.0) * 0.15, 1e-3)
    slope_x = np.clip(-Jrx / (Jrr + eps), -0.36, 0.36).astype(np.float32)
    slope_y = np.clip(-Jry / (Jrr + eps), -0.25, 0.25).astype(np.float32)
    return ridge_norm, slope_x, slope_y


def _dp_1d_coherent(
    cost: np.ndarray,
    slope_step: np.ndarray,
    lam: float,
    max_step: int = 2,
    edge_active: np.ndarray | None = None,
) -> np.ndarray:
    """Bidirectional min-sum 1D DP; edges with edge_active == False break coupling cleanly."""
    K, B, N = cost.shape
    fwd = np.empty_like(cost)
    bwd = np.empty_like(cost)
    ds = list(range(-max_step, max_step + 1))
    fwd[:, :, 0] = cost[:, :, 0]
    for j in range(1, N):
        prev = fwd[:, :, j - 1]
        sj = slope_step[:, j - 1]
        best = np.full((K, B), 1e12, dtype=np.float32)
        for d in ds:
            pen = (lam * ((float(d) - sj) ** 2))[None, :]
            if d == 0:
                np.minimum(best, prev + pen, out=best)
            elif d > 0:
                np.minimum(best[d:], prev[:-d] + pen, out=best[d:])
            else:
                ad = -d
                np.minimum(best[:-ad], prev[ad:] + pen, out=best[:-ad])
        if edge_active is not None:
            best = np.where(edge_active[:, j - 1][None, :], best, 0.0)
        fj = cost[:, :, j] + best
        fj -= fj.min(axis=0, keepdims=True)
        fwd[:, :, j] = fj

    bwd[:, :, -1] = 0.0
    for j in range(N - 2, -1, -1):
        nxt = bwd[:, :, j + 1] + cost[:, :, j + 1]
        sj = slope_step[:, j]
        best = np.full((K, B), 1e12, dtype=np.float32)
        for d in ds:
            pen = (lam * ((float(d) - sj) ** 2))[None, :]
            if d == 0:
                np.minimum(best, nxt + pen, out=best)
            elif d > 0:
                np.minimum(best[:-d], nxt[d:] + pen, out=best[:-d])
            else:
                ad = -d
                np.minimum(best[ad:], nxt[:-ad] + pen, out=best[ad:])
        best -= best.min(axis=0, keepdims=True)
        if edge_active is not None:
            best = np.where(edge_active[:, j][None, :], best, 0.0)
        bwd[:, :, j] = best
    return fwd + bwd


def solve_dp_2d_macro(
    cost_arr: np.ndarray,
    r_grid: np.ndarray,
    slope_x_full: np.ndarray,
    slope_y_full: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    lam_x: float = 4.5,
    lam_y: float = 2.5,
    stride_x: int = 5,
    stride_y: int = 2,
    max_step: int = 2,
    n_iter: int = 5,
) -> np.ndarray:
    cv2 = _require_cv2()
    K, H, W = cost_arr.shape
    Hc = max(3, H // max(1, stride_y))
    Wc = max(8, W // max(1, stride_x))
    dx_eff, dy_eff = float(W) / float(Wc), float(H) / float(Hc)
    c_ds = np.empty((K, Hc, Wc), dtype=np.float32)
    for k in range(K):
        c_ds[k] = cv2.resize(cost_arr[k], (Wc, Hc), interpolation=cv2.INTER_AREA)
    sx_c = cv2.resize(slope_x_full, (Wc, Hc), interpolation=cv2.INTER_AREA) * dx_eff
    sy_c = cv2.resize(slope_y_full, (Wc, Hc), interpolation=cv2.INTER_AREA) * dy_eff
    sx_step = np.clip(0.5 * (sx_c[:, :-1] + sx_c[:, 1:]), -1.8, 1.8).astype(np.float32)
    sy_step = np.clip(0.5 * (sy_c[:-1, :] + sy_c[1:, :]), -1.5, 1.5).T.astype(np.float32)

    edge_h = None
    edge_v = None
    if valid_mask is not None and not bool(valid_mask.all()):
        v_c = cv2.resize(valid_mask.astype(np.float32), (Wc, Hc), interpolation=cv2.INTER_AREA) > 0.25
        edge_h = v_c[:, :-1] & v_c[:, 1:]
        edge_v = (v_c[:-1, :] & v_c[1:, :]).T

    msg_h = np.zeros_like(c_ds)
    msg_v = np.zeros_like(c_ds)
    for _ in range(n_iter):
        cur = c_ds + msg_v
        nh = _dp_1d_coherent(cur, sx_step, lam_x, max_step=max_step, edge_active=edge_h) - cur
        nh -= nh.min(axis=0, keepdims=True)
        msg_h = 0.5 * msg_h + 0.5 * nh
        cur_t = np.transpose(c_ds + msg_h, (0, 2, 1))
        nv = np.transpose(
            _dp_1d_coherent(cur_t, sy_step, lam_y, max_step=max_step, edge_active=edge_v) - cur_t,
            (0, 2, 1),
        )
        nv -= nv.min(axis=0, keepdims=True)
        msg_v = 0.5 * msg_v + 0.5 * nv

    tot = c_ds + msg_h + msg_v
    bk = np.argmin(tot, axis=0)
    yy, xx = np.indices((Hc, Wc))
    km, kp = np.maximum(0, bk - 1), np.minimum(K - 1, bk + 1)
    cm, c0, cp = tot[km, yy, xx], tot[bk, yy, xx], tot[kp, yy, xx]
    denom = cm - 2.0 * c0 + cp
    delta = np.where((bk > 0) & (bk < K - 1) & (denom > 1e-4), 0.5 * (cm - cp) / np.maximum(denom, 1e-4), 0.0)
    r_c = (r_grid[bk] + np.clip(delta, -0.5, 0.5)).astype(np.float32)
    return cv2.resize(r_c, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _historical_projection(r_stack: np.ndarray, d_min: float) -> np.ndarray:
    """Pair averaging as used for archived comparison. Not an exact L2 projection."""
    N, H, W = r_stack.shape
    if N < 2:
        return r_stack.astype(np.float32)
    offsets = (np.arange(N, dtype=np.float32) * float(d_min))[:, None, None]
    out = (r_stack - offsets).reshape(N, -1).copy()
    for _ in range(N):
        changed = False
        for k in range(N - 1):
            viol = out[k] > out[k + 1]
            if viol.any():
                avg = 0.5 * (out[k, viol] + out[k + 1, viol])
                out[k, viol] = avg
                out[k + 1, viol] = avg
                changed = True
        if not changed:
            break
    for k in range(1, N):
        np.maximum(out[k], out[k - 1], out=out[k])
    return (out.reshape(N, H, W) + offsets).astype(np.float32)


def _track_single_component(
    cube49: np.ndarray,
    z_ax: np.ndarray,
    valid: np.ndarray,
    *,
    down: int,
    max_drift_vox: float,
    historical: bool,
    seed_vox: float | None,
) -> dict:
    """Solve coupled 3-sheet alignment on one connected (or historical full-grid) region."""
    cv2 = _require_cv2()
    project = _historical_projection if historical else enforce_monotone_separation
    t0 = time.perf_counter()
    D, H, W = cube49.shape
    step_z = float(z_ax[1] - z_ax[0])  # 0.5 vox
    sh, sw = max(32, H // down), max(32, W // down)

    ct_ds = np.empty((D, sh, sw), dtype=np.float32)
    for k in range(D):
        ct_ds[k] = cv2.resize(cube49[k].astype(np.float32, copy=False), (sw, sh), interpolation=cv2.INTER_AREA)
    val_ds = cv2.resize(valid.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    if not val_ds.any():
        raise ValueError("No valid coarse samples. Try down=1 or a wider patch.")

    prof = np.array([ct_ds[k][val_ds].mean() for k in range(D)], dtype=np.float32)
    ctr_mask = np.abs(z_ax) <= 4.5
    k_center = int(np.flatnonzero(ctr_mask)[int(np.argmax(prof[ctr_mask]))])
    pks_all, _ = find_peaks(gaussian_filter(prof, 1.2), distance=10, prominence=0.8)
    diffs = np.diff(pks_all) if len(pks_all) >= 2 else np.array([])
    valid_diffs = diffs[(diffs >= 12) & (diffs <= 24)]
    pitch_idx = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else 17.0
    pitch_vox = pitch_idx * step_z

    if seed_vox is not None:
        if historical or not np.isfinite(seed_vox) or abs(seed_vox) > max_drift_vox:
            raise ValueError("Invalid normal seed or conflicting historical mode")
        nearby = pks_all[np.abs(z_ax[pks_all] - seed_vox) <= 0.45 * pitch_vox]
        if not len(nearby):
            raise ValueError("No sheet peak close to the provided seed")
        k_center = int(nearby[np.argmin(np.abs(z_ax[nearby] - seed_vox))])
    elif not historical:
        if len(pks_all) == 3 and len(valid_diffs) == 2 and abs(z_ax[pks_all[1]]) <= max_drift_vox:
            k_center = int(pks_all[1])
        elif len(pks_all) == 2 and np.all(np.abs(z_ax[pks_all]) <= max_drift_vox):
            raise ValueError("Two plausible sheets. Supply a CT-based --seed-vox.")
        elif not len(pks_all) and np.ptp(prof) < 0.8:
            raise ValueError("Insufficient CT contrast for alignment")

    ridge_3d, sx_3d, sy_3d = build_global_ridge_and_slope(ct_ds, pitch=pitch_idx)

    lower_limited = bool(k_center - pitch_idx < 0)
    upper_limited = bool(k_center + pitch_idx >= D)
    truncated = lower_limited or upper_limited

    k_seeds = [
        max(4, int(round(k_center - pitch_idx))),
        int(k_center),
        min(D - 5, int(round(k_center + pitch_idx))),
    ]
    d_min_idx = max(9.0, 0.58 * pitch_idx)
    d_hard_idx = max(7.0, 0.45 * pitch_idx)
    hw_idx = int(round(max_drift_vox / step_z))

    def separate(stack):
        if not historical:
            # At a missing outer sheet, the slab edge is a depth boundary only.
            if lower_limited:
                stack[0].fill(0)
            if upper_limited:
                stack[2].fill(D - 1)
        return project(stack, d_min=d_min_idx)

    windows = []
    for s_idx, pk in enumerate(k_seeds):
        r0 = max(0, pk - hw_idx)
        r1 = min(D, pk + hw_idx + 1)
        r_grid = np.arange(r0, r1, dtype=np.float32)
        sub_r = ridge_3d[r0:r1].copy()
        sub_r[:, ~val_ds] = 0.0
        sx_loc = sx_3d[max(0, pk - 5):min(D, pk + 6)].mean(axis=0)
        sy_loc = sy_3d[max(0, pk - 5):min(D, pk + 6)].mean(axis=0)
        sx_loc[~val_ds] = 0.0
        sy_loc[~val_ds] = 0.0

        w_id = 0.0045 if s_idx == 1 else 0.008
        id_pen = (w_id * ((r_grid - float(pk)) ** 2))[:, None, None] * np.ones((1, sh, sw), dtype=np.float32)
        windows.append((pk, r_grid, sub_r, sx_loc, sy_loc, id_pen))

    r_est = np.empty((3, sh, sw), dtype=np.float32)
    for i, (_, r_grid, sub_r, sx_loc, sy_loc, id_pen) in enumerate(windows):
        c1 = (-1.45 * sub_r + id_pen).astype(np.float32)
        raw = solve_dp_2d_macro(
            c1, r_grid, sx_loc, sy_loc, lam_x=3.2, lam_y=3.2, stride_x=4, stride_y=4, max_step=2, n_iter=5
        )
        r_est[i] = gaussian_filter(raw, sigma=1.8)
    r_est = separate(r_est)

    band_hw = max(2.5, pitch_idx * 0.22)
    conf_target = np.ones((sh, sw), dtype=np.float32)
    for _ in range(2):
        r_prev = r_est.copy()
        for i, (_, r_grid, sub_r, sx_loc, sy_loc, id_pen) in enumerate(windows):
            in_b = np.abs(r_grid[:, None, None] - r_prev[i][None, :, :]) <= band_hw
            b_ridge = np.where(in_b, sub_r, -1e3).max(axis=0)
            r_med = max(float(np.percentile(b_ridge[val_ds], 65.0)) if val_ds.any() else 0.2, 0.12)
            conf = np.clip((b_ridge - 0.22 * r_med) / max(0.55 * r_med, 0.06), 0.02, 1.0).astype(np.float32)
            conf = gaussian_filter(conf, sigma=1.2).astype(np.float32)
            if i == 1:
                conf_target = conf

            barrier = np.zeros_like(sub_r)
            if i > 0:
                gap_in = r_grid[:, None, None] - r_prev[i - 1][None, :, :]
                pen_in = np.maximum(0.0, d_min_idx - gap_in)
                barrier += 12.0 * (pen_in ** 2) + np.where(gap_in < d_hard_idx, 400.0, 0.0)
            if i < 2:
                gap_out = r_prev[i + 1][None, :, :] - r_grid[:, None, None]
                pen_out = np.maximum(0.0, d_min_idx - gap_out)
                barrier += 12.0 * (pen_out ** 2) + np.where(gap_out < d_hard_idx, 400.0, 0.0)

            r_guide = 0.5 * (r_prev[0] + r_prev[2]) if i == 1 else r_prev[i]
            if i == 1 and not historical and truncated:
                r_guide = r_prev[i]
            tether_w = 0.16 * (1.0 - 0.85 * conf)
            cost_c = (
                -1.85 * conf[None] * sub_r
                + tether_w[None] * ((r_grid[:, None, None] - r_guide[None, :, :]) ** 2)
                + barrier
                + id_pen
            ).astype(np.float32)
            raw = solve_dp_2d_macro(
                cost_c, r_grid, sx_loc, sy_loc, lam_x=2.2, lam_y=2.2, stride_x=3, stride_y=3, max_step=2, n_iter=5
            )
            r_est[i] = gaussian_filter(raw, sigma=1.2)
        r_est = separate(r_est)

    z_lo_ds = float(z_ax[0]) + r_est[0] * step_z
    z_tg_ds = float(z_ax[0]) + r_est[1] * step_z
    z_hi_ds = float(z_ax[0]) + r_est[2] * step_z

    z_lo = np.where(valid, cv2.resize(z_lo_ds, (W, H), interpolation=cv2.INTER_CUBIC), 0.0).astype(np.float32)
    z_tg = np.where(valid, cv2.resize(z_tg_ds, (W, H), interpolation=cv2.INTER_CUBIC), 0.0).astype(np.float32)
    z_hi = np.where(valid, cv2.resize(z_hi_ds, (W, H), interpolation=cv2.INTER_CUBIC), 0.0).astype(np.float32)
    conf_full = np.where(valid, cv2.resize(conf_target, (W, H), interpolation=cv2.INTER_LINEAR), 0.0).astype(np.float32)

    d_min = d_min_idx * step_z
    before = valid & (((z_tg - z_lo) < d_min) | ((z_hi - z_tg) < d_min))
    if not historical and before.any():
        subset = np.stack([z_lo[before], z_tg[before], z_hi[before]])
        z_lo[before], z_tg[before], z_hi[before] = enforce_monotone_separation(subset, d_min)

    lower_clearance = float((z_tg - z_lo)[valid].min())
    upper_clearance = float((z_hi - z_tg)[valid].min())
    dense_min = min(lower_clearance, upper_clearance)
    if not lower_limited and not upper_limited:
        measured_sep: float | None = dense_min
    elif lower_limited and not upper_limited:
        measured_sep = upper_clearance
    elif upper_limited and not lower_limited:
        measured_sep = lower_clearance
    else:
        measured_sep = None

    dense_violations = int((valid & (((z_tg - z_lo) < d_min - 1e-5) | ((z_hi - z_tg) < d_min - 1e-5))).sum())
    if not historical and dense_violations:
        raise ArithmeticError("Final separation check failed")
    med_tg = float(np.median(z_tg[valid])) if valid.any() else 0.0
    dz_zero_med = np.where(valid, np.clip(z_tg - med_tg, -max_drift_vox, max_drift_vox), 0.0).astype(np.float32)

    gaps_ds = np.diff(r_est, axis=0) * step_z
    crossings = int((gaps_ds[:, val_ds] < (d_min_idx * step_z - 1e-3)).sum())
    dx_tg = np.abs(np.diff(z_tg_ds, axis=1))
    dy_tg = np.abs(np.diff(z_tg_ds, axis=0))
    cliffs = int(
        (dx_tg[val_ds[:, :-1] & val_ds[:, 1:]] >= 2.2).sum()
        + (dy_tg[val_ds[:-1, :] & val_ds[1:, :]] >= 2.2).sum()
    )

    return {
        "z_lower_v5": z_lo,
        "z_core_v5": z_tg,
        "z_upper_v5": z_hi,
        "dz_zero_med": dz_zero_med,
        "conf_v5": conf_full,
        "meta": {
            "d_min_vox": d_min,
            "edge_limited": bool(truncated),
            "lower_boundary_limited": lower_limited,
            "upper_boundary_limited": upper_limited,
            "projection": "legacy" if historical else "isotonic",
            "lower_clearance_vox": lower_clearance,
            "upper_clearance_vox": upper_clearance,
            "dense_min_gap_vox": dense_min,
            "measured_sheet_separation_vox": measured_sep,
            "dense_violations": dense_violations,
            "dense_corrected": 0 if historical else int(before.sum()),
            "pitch_vox": round(pitch_vox, 2),
            "k_center_vox": round(float(z_ax[k_center]), 2),
            "z_core_v5_p05_p50_p95": [round(float(x), 2) for x in np.percentile(z_tg[valid], [5, 50, 95])],
            "dz_zero_med_p05_p50_p95": [round(float(x), 2) for x in np.percentile(dz_zero_med[valid], [5, 50, 95])],
            "dz_abs_max_vox": round(float(np.abs(dz_zero_med[valid]).max()), 2),
            "min_gap_vox": round(float(gaps_ds[:, val_ds].min()), 2),
            "med_gap_vox": round(float(np.median(gaps_ds[:, val_ds])), 2),
            "crossings": crossings,
            "cliffs": cliffs,
            "components": 1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        },
    }


def _component_crop(comp_mask: np.ndarray, H: int, W: int) -> tuple[int, int, int, int, np.ndarray]:
    ys, xs = np.nonzero(comp_mask)
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    # Pad tiny bounding crops to satisfy the 8x8 minimum while keeping only comp_mask valid.
    if r1 - r0 < 8:
        r0 = max(0, min(r0, H - 8))
        r1 = min(H, r0 + 8)
    if c1 - c0 < 8:
        c0 = max(0, min(c0, W - 8))
        c1 = min(W, c0 + 8)
    sub_mask = comp_mask[r0:r1, c0:c1]
    return r0, r1, c0, c1, sub_mask


def _isolated_component_cube(
    cube49: np.ndarray, valid: np.ndarray, r0: int, r1: int, c0: int, c1: int, sub_mask: np.ndarray
) -> np.ndarray:
    sub_cube = cube49[:, r0:r1, c0:c1]
    other_valid = valid[r0:r1, c0:c1] & ~sub_mask
    if other_valid.any():
        sub_cube = np.where(other_valid[None, :, :], 0, sub_cube)
    return sub_cube


def _merge_component_metas(
    comp_metas: list[dict],
    z_tg: np.ndarray,
    dz_zm: np.ndarray,
    valid: np.ndarray,
    n_comp: int,
    t0: float,
) -> dict:
    lower_clear = min(m["lower_clearance_vox"] for m in comp_metas)
    upper_clear = min(m["upper_clearance_vox"] for m in comp_metas)
    measured_vals = [
        m["measured_sheet_separation_vox"] for m in comp_metas if m["measured_sheet_separation_vox"] is not None
    ]
    return {
        "d_min_vox": min(m["d_min_vox"] for m in comp_metas),
        "edge_limited": any(m["edge_limited"] for m in comp_metas),
        "lower_boundary_limited": any(m["lower_boundary_limited"] for m in comp_metas),
        "upper_boundary_limited": any(m["upper_boundary_limited"] for m in comp_metas),
        "projection": "isotonic",
        "lower_clearance_vox": lower_clear,
        "upper_clearance_vox": upper_clear,
        "dense_min_gap_vox": min(lower_clear, upper_clear),
        "measured_sheet_separation_vox": min(measured_vals) if measured_vals else None,
        "dense_violations": sum(m["dense_violations"] for m in comp_metas),
        "dense_corrected": sum(m["dense_corrected"] for m in comp_metas),
        "pitch_vox": round(float(np.median([m["pitch_vox"] for m in comp_metas])), 2),
        "k_center_vox": round(float(np.median([m["k_center_vox"] for m in comp_metas])), 2),
        "z_core_v5_p05_p50_p95": [round(float(x), 2) for x in np.percentile(z_tg[valid], [5, 50, 95])],
        "dz_zero_med_p05_p50_p95": [round(float(x), 2) for x in np.percentile(dz_zm[valid], [5, 50, 95])],
        "dz_abs_max_vox": round(float(np.abs(dz_zm[valid]).max()), 2),
        "min_gap_vox": round(min(m["min_gap_vox"] for m in comp_metas), 2),
        "med_gap_vox": round(float(np.median([m["med_gap_vox"] for m in comp_metas])), 2),
        "crossings": sum(m["crossings"] for m in comp_metas),
        "cliffs": sum(m["cliffs"] for m in comp_metas),
        "components": n_comp,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _merge_component_cartos(
    sub_cartos: list[tuple[np.ndarray, np.ndarray, dict]],
    shape_dhw: tuple[int, int, int],
    valid: np.ndarray,
    vox_um: float,
) -> dict:
    D, H, W = shape_dhw
    sample = sub_cartos[0][2]
    merged: dict = {}
    for key, val in sample.items():
        if key in ("valid", "summary"):
            continue
        arr = np.asarray(val)
        if arr.dtype == bool:
            full = np.zeros((H, W), dtype=bool)
        elif key == "geom_uncertainty_vox":
            full = np.full((H, W), 6.0, dtype=np.float32)
        else:
            full = np.zeros((H, W), dtype=arr.dtype)
        for comp_mask, sub_mask, sub_carto in sub_cartos:
            full[comp_mask] = sub_carto[key][sub_mask]
        merged[key] = full
    merged["valid"] = valid.copy()
    merged["summary"] = {
        "shape_dhw": [int(D), int(H), int(W)],
        "vox_um": float(vox_um),
        "valid_px": int(valid.sum()),
        "components": len(sub_cartos),
        "component_summaries": [sc["summary"] for _, _, sc in sub_cartos],
    }
    return merged


def track_papyrus_v5_coupled(
    cube49: np.ndarray,
    z_ax: np.ndarray,
    valid: np.ndarray,
    *,
    down: int = 4,
    max_drift_vox: float = 8.0,
    historical: bool = False,
    seed_vox: float | None = None,
) -> dict:
    """Track three sheet cores in a 49-plane half-voxel normal slab.

    In production mode, every connected valid component (whether single or
    multiple) is solved independently on its tight bounding crop (padded to
    8x8 only when smaller than 8 px) so canvas padding and unrelated fragments
    cannot shift a component. ``historical=True`` replays the archived
    coarse-grid constraint on the full array.
    """
    cube49, z_ax, valid = _validate(cube49, z_ax, valid, down)
    if not 0 < max_drift_vox <= 8:
        raise ValueError("Drift limit must be in (0, 8] voxels")

    if historical or bool(valid.all()):
        return _track_single_component(
            cube49, z_ax, valid, down=down, max_drift_vox=max_drift_vox, historical=historical, seed_vox=seed_vox
        )

    t0 = time.perf_counter()
    _, H, W = cube49.shape
    labels, n_comp = label(valid, structure=np.ones((3, 3), dtype=int))
    z_lo = np.zeros((H, W), dtype=np.float32)
    z_tg = np.zeros((H, W), dtype=np.float32)
    z_hi = np.zeros((H, W), dtype=np.float32)
    dz_zm = np.zeros((H, W), dtype=np.float32)
    conf_full = np.zeros((H, W), dtype=np.float32)

    comp_metas = []
    for cid in range(1, n_comp + 1):
        comp_mask = labels == cid
        r0, r1, c0, c1, sub_mask = _component_crop(comp_mask, H, W)
        sub_cube = _isolated_component_cube(cube49, valid, r0, r1, c0, c1, sub_mask)
        sub = _track_single_component(
            sub_cube,
            z_ax,
            sub_mask,
            down=int(down),
            max_drift_vox=max_drift_vox,
            historical=False,
            seed_vox=seed_vox,
        )
        z_lo[comp_mask] = sub["z_lower_v5"][sub_mask]
        z_tg[comp_mask] = sub["z_core_v5"][sub_mask]
        z_hi[comp_mask] = sub["z_upper_v5"][sub_mask]
        dz_zm[comp_mask] = sub["dz_zero_med"][sub_mask]
        conf_full[comp_mask] = sub["conf_v5"][sub_mask]
        comp_metas.append(sub["meta"])

    return {
        "z_lower_v5": z_lo,
        "z_core_v5": z_tg,
        "z_upper_v5": z_hi,
        "dz_zero_med": dz_zm,
        "conf_v5": conf_full,
        "meta": _merge_component_metas(comp_metas, z_tg, dz_zm, valid, n_comp, t0),
    }


def recto_offset(carto: dict, tracking: dict) -> tuple[np.ndarray, float, int]:
    """Estimate a constant half-thickness recto offset for a component from CT without ink labels."""
    valid = carto["valid"]
    clean = valid & ~carto["contact_mask"] & ~carto["crack_mask"]
    region = clean if clean.sum() > 200 else valid
    half = float(np.clip(np.median((carto["z_recto"] - carto["z_core"])[region]), 1.2, 3.2))
    offset = np.where(valid, np.clip(tracking["z_core_v5"] + half, -8, 8), 0)
    return offset.astype(np.float32), half, int(clean.sum())


def align_slab(
    cube49: np.ndarray,
    valid: np.ndarray,
    *,
    vox_um: float,
    down: int = 4,
    historical: bool = False,
    with_carto: bool = False,
    seed_vox: float | None = None,
) -> dict:
    """Return normal displacements in voxels. Input samples are never modified.

    In production mode, every connected valid component (whether a single
    padded island or multiple disconnected islands) is solved independently on
    its tight bounding crop (padded to 8x8 only when smaller than 8 px) for
    both coupled core tracking and CT half-thickness recto offset estimation.
    Within each connected component, the recto offset is a single scalar median
    added to ``z_core_v5`` (bounded to ``[1.2, 3.2]`` voxels).
    """
    if not np.isfinite(vox_um) or vox_um <= 0:
        raise ValueError("vox_um must be finite and positive")
    axis = normal_axis()
    cube49, axis, valid = _validate(cube49, axis, valid, down)

    if historical or bool(valid.all()):
        tracking = _track_single_component(
            cube49, axis, valid, down=down, max_drift_vox=8.0, historical=historical, seed_vox=seed_vox
        )
        carto = map_sheets_pure_ct(cube49, axis, valid, vox_um=vox_um, down=down, max_core_dz=3.0)
        offset, half, count = recto_offset(carto, tracking)
        if not np.isfinite(offset).all():
            raise ArithmeticError("Nonfinite recto offset")
        tracking["z_recto_v5"] = offset
        tracking["meta"].update(
            h_recto_med=half,
            recto_export_offset_vox=half,
            component_recto_offsets_vox=[half],
            clean_count=count,
            used_all_valid=count <= 200,
        )
        if with_carto:
            tracking["carto"] = carto
        return tracking

    t0 = time.perf_counter()
    _, H, W = cube49.shape
    labels, n_comp = label(valid, structure=np.ones((3, 3), dtype=int))
    z_lo = np.zeros((H, W), dtype=np.float32)
    z_tg = np.zeros((H, W), dtype=np.float32)
    z_hi = np.zeros((H, W), dtype=np.float32)
    dz_zm = np.zeros((H, W), dtype=np.float32)
    conf_full = np.zeros((H, W), dtype=np.float32)
    offset_full = np.zeros((H, W), dtype=np.float32)

    comp_metas: list[dict] = []
    comp_halves: list[float] = []
    comp_cleans: list[int] = []
    sub_cartos: list[tuple[np.ndarray, np.ndarray, dict]] = []
    single_full_canvas = False

    for cid in range(1, n_comp + 1):
        comp_mask = labels == cid
        r0, r1, c0, c1, sub_mask = _component_crop(comp_mask, H, W)
        if n_comp == 1 and r0 == 0 and r1 == H and c0 == 0 and c1 == W:
            single_full_canvas = True
        sub_cube = _isolated_component_cube(cube49, valid, r0, r1, c0, c1, sub_mask)
        sub_track = _track_single_component(
            sub_cube,
            axis,
            sub_mask,
            down=int(down),
            max_drift_vox=8.0,
            historical=False,
            seed_vox=seed_vox,
        )
        sub_carto = map_sheets_pure_ct(
            sub_cube,
            axis,
            sub_mask,
            vox_um=vox_um,
            down=int(down),
            max_core_dz=3.0,
        )
        sub_offset, sub_half, sub_clean = recto_offset(sub_carto, sub_track)
        if not np.isfinite(sub_offset).all():
            raise ArithmeticError("Nonfinite recto offset")
        z_lo[comp_mask] = sub_track["z_lower_v5"][sub_mask]
        z_tg[comp_mask] = sub_track["z_core_v5"][sub_mask]
        z_hi[comp_mask] = sub_track["z_upper_v5"][sub_mask]
        dz_zm[comp_mask] = sub_track["dz_zero_med"][sub_mask]
        conf_full[comp_mask] = sub_track["conf_v5"][sub_mask]
        offset_full[comp_mask] = sub_offset[sub_mask]
        comp_metas.append(sub_track["meta"])
        comp_halves.append(sub_half)
        comp_cleans.append(sub_clean)
        if with_carto:
            sub_cartos.append((comp_mask, sub_mask, sub_carto))

    meta = _merge_component_metas(comp_metas, z_tg, dz_zm, valid, n_comp, t0)
    med_half = float(np.median(comp_halves))
    meta.update(
        h_recto_med=med_half,
        recto_export_offset_vox=med_half,
        component_recto_offsets_vox=comp_halves,
        clean_count=sum(comp_cleans),
        used_all_valid=any(c <= 200 for c in comp_cleans),
    )
    out: dict = {
        "z_lower_v5": z_lo,
        "z_core_v5": z_tg,
        "z_upper_v5": z_hi,
        "dz_zero_med": dz_zm,
        "conf_v5": conf_full,
        "z_recto_v5": offset_full,
        "meta": meta,
    }
    if with_carto:
        out["carto"] = (
            sub_cartos[0][2]
            if single_full_canvas
            else _merge_component_cartos(sub_cartos, cube49.shape, valid, vox_um)
        )
    return out
