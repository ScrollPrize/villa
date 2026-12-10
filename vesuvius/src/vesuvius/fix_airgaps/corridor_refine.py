"""Hole-safe normals/upsampling, non-valley corridor, SO(2) structure-tensor height locking, and 2D FFT tilt (MIT)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .scale_guard import StoredGridTooLargeError


@dataclass(frozen=True)
class CorridorConfig:
    """Physical-unit & scroll-regime configuration for non-valley corridor detection and refinement."""

    max_off: int = 8
    valley_thr: float = 0.20
    corridor_half_width_vx: float = 1.5
    rel_rebound_ratio: float = 0.08
    voxel_um: float = 9.362
    max_slope: float = 0.10

    def __post_init__(self) -> None:
        if int(self.max_off) < 1:
            raise ValueError(f"max_off must be >= 1, got {self.max_off}")
        if not (math.isfinite(self.valley_thr) and 0.0 < float(self.valley_thr) < 1.0):
            raise ValueError(f"valley_thr must be finite in (0, 1), got {self.valley_thr}")
        if not (math.isfinite(self.rel_rebound_ratio) and float(self.rel_rebound_ratio) >= 0.0):
            raise ValueError(f"rel_rebound_ratio must be finite >= 0, got {self.rel_rebound_ratio}")
        if not (math.isfinite(self.corridor_half_width_vx) and float(self.corridor_half_width_vx) >= 0.0):
            raise ValueError(f"corridor_half_width_vx must be finite >= 0, got {self.corridor_half_width_vx}")
        if not (math.isfinite(self.voxel_um) and float(self.voxel_um) > 0.0):
            raise ValueError(f"voxel_um must be finite > 0, got {self.voxel_um}")
        if not (math.isfinite(self.max_slope) and float(self.max_slope) >= 0.0):
            raise ValueError(f"max_slope must be finite >= 0, got {self.max_slope}")


def _fill_invalid_nearest(arr: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Replace invalid (~ok) cells with nearest valid cell value so interpolation/gradients never bleed holes."""
    if ok.all() or not ok.any():
        return np.where(ok, arr, 0.0).astype(np.float32)
    _, idx = distance_transform_edt(~ok, return_indices=True)
    return arr[idx[0], idx[1]].astype(np.float32)


def compute_masked_normals(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit surface normals using hole-safe valid-only finite differences (never bleeds -1/NaN holes)."""
    H, W = x.shape
    if not ok.any():
        return np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), np.ones((H, W), np.float32)

    xf = _fill_invalid_nearest(x, ok)
    yf = _fill_invalid_nearest(y, ok)
    zf = _fill_invalid_nearest(z, ok)

    def _masked_diff_u(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a, dtype=np.float32)
        if W < 2:
            return out
        has_l = np.zeros_like(ok)
        has_r = np.zeros_like(ok)
        has_l[:, 1:] = ok[:, :-1] & ok[:, 1:]
        has_r[:, :-1] = ok[:, :-1] & ok[:, 1:]
        both = has_l & has_r
        out[:, 1:-1] = np.where(both[:, 1:-1], 0.5 * (a[:, 2:] - a[:, :-2]), out[:, 1:-1])
        only_r = has_r & (~both)
        out[:, :-1] = np.where(only_r[:, :-1], a[:, 1:] - a[:, :-1], out[:, :-1])
        only_l = has_l & (~both) & (~only_r)
        out[:, 1:] = np.where(only_l[:, 1:], a[:, 1:] - a[:, :-1], out[:, 1:])
        return out

    def _masked_diff_v(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a, dtype=np.float32)
        if H < 2:
            return out
        has_u = np.zeros_like(ok)
        has_d = np.zeros_like(ok)
        has_u[1:, :] = ok[:-1, :] & ok[1:, :]
        has_d[:-1, :] = ok[:-1, :] & ok[1:, :]
        both = has_u & has_d
        out[1:-1, :] = np.where(both[1:-1, :], 0.5 * (a[2:, :] - a[:-2, :]), out[1:-1, :])
        only_d = has_d & (~both)
        out[:-1, :] = np.where(only_d[:-1, :], a[1:, :] - a[:-1, :], out[:-1, :])
        only_u = has_u & (~both) & (~only_d)
        out[1:, :] = np.where(only_u[1:, :], a[1:, :] - a[:-1, :], out[1:, :])
        return out

    dxu, dyu, dzu = _masked_diff_u(xf), _masked_diff_u(yf), _masked_diff_u(zf)
    dxv, dyv, dzv = _masked_diff_v(xf), _masked_diff_v(yf), _masked_diff_v(zf)
    nx = dyu * dzv - dzu * dyv
    ny = dzu * dxv - dxu * dzv
    nz = dxu * dyv - dyu * dxv
    nlen = np.sqrt(nx**2 + ny**2 + nz**2)
    good_n = ok & (nlen > 1e-6)
    nx = np.where(good_n, nx / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    ny = np.where(good_n, ny / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    nz = np.where(good_n, nz / np.maximum(nlen, 1e-6), 1.0).astype(np.float32)
    if good_n.any() and (~good_n & ok).any():
        nx = _fill_invalid_nearest(nx, good_n)
        ny = _fill_invalid_nearest(ny, good_n)
        nz = _fill_invalid_nearest(nz, good_n)
        nl2 = np.maximum(np.sqrt(nx**2 + ny**2 + nz**2), 1e-6)
        nx, ny, nz = nx / nl2, ny / nl2, nz / nl2
    nx = np.where(ok, nx, 0.0).astype(np.float32)
    ny = np.where(ok, ny, 0.0).astype(np.float32)
    nz = np.where(ok, nz, 0.0).astype(np.float32)
    return nx, ny, nz


# cv2.remap rejects any source or destination side >= SHRT_MAX (32767).
_CV_REMAP_MAX_SIDE = 32766


def require_evaluable_grid(n_rows: int, n_cols: int) -> None:
    if max(n_rows, n_cols) > _CV_REMAP_MAX_SIDE:
        raise StoredGridTooLargeError(
            f"Stored grid {n_rows}x{n_cols} exceeds the {_CV_REMAP_MAX_SIDE}-px evaluation limit per side; "
            f"subsample or split the stored mesh."
        )


def _warn_if_native_grid_floored(
    stored_shape: tuple[int, int],
    native_shape: tuple[int, int],
    *,
    uv_step_floored: bool,
    uv_step: int,
    max_native_side: int,
) -> None:
    """The native grid never drops below the stored grid, so `--uv-step` / `--max-native-side` cannot shrink a dense mesh."""
    (h_s, w_s), (h_n, w_n) = stored_shape, native_shape
    ignored = []
    if max_native_side > 0 and max(h_n, w_n) > max_native_side:
        ignored.append(f"--max-native-side {max_native_side}")
    if uv_step_floored:
        ignored.append(f"--uv-step {uv_step}")
    if not ignored:
        return
    print(
        f"[fix_airgaps] WARNING: {' and '.join(ignored)} cannot reduce the evaluation grid below the stored "
        f"{h_s}x{w_s} mesh; evaluating at {h_n}x{w_n} native px. Subsample or split the stored mesh to lower memory use.",
        file=sys.stderr,
        flush=True,
    )


def upsample_tifxyz_to_native(
    x_g: np.ndarray,
    y_g: np.ndarray,
    z_g: np.ndarray,
    nx_g: np.ndarray,
    ny_g: np.ndarray,
    nz_g: np.ndarray,
    ok_g: np.ndarray,
    *,
    target_vx_per_px: float = 1.0,
    max_native_side: int = 4096,
    uv_step: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Upsample a coarse (16-20 vx/px) tifxyz UV grid cleanly to native 1.0 vx/px resolution without hole bleed."""
    Hg, Wg = x_g.shape
    if Hg == 0 or Wg == 0:
        return x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g, 1.0
    oku = ok_g[:, :-1] & ok_g[:, 1:] if Wg >= 2 else np.zeros((Hg, 0), dtype=bool)
    okv = ok_g[:-1, :] & ok_g[1:, :] if Hg >= 2 else np.zeros((0, Wg), dtype=bool)
    xs_g = np.where(ok_g, x_g, 0.0)
    ys_g = np.where(ok_g, y_g, 0.0)
    zs_g = np.where(ok_g, z_g, 0.0)
    du = np.sqrt(
        np.where(oku, np.diff(xs_g, axis=1) ** 2 + np.diff(ys_g, axis=1) ** 2 + np.diff(zs_g, axis=1) ** 2, 0.0)
    )
    dv = np.sqrt(
        np.where(okv, np.diff(xs_g, axis=0) ** 2 + np.diff(ys_g, axis=0) ** 2 + np.diff(zs_g, axis=0) ** 2, 0.0)
    )
    med_u = float(np.median(du[oku])) if oku.any() else 1.0
    med_v = float(np.median(dv[okv])) if okv.any() else 1.0
    step_u = float(np.clip(med_u, 1.0, 256.0))
    step_v = float(np.clip(med_v, 1.0, 256.0))

    raw_h = max(Hg, int(round((Hg - 1) * step_v / max(target_vx_per_px, 0.5))) + 1)
    raw_w = max(Wg, int(round((Wg - 1) * step_u / max(target_vx_per_px, 0.5))) + 1)
    cap_scale = 1.0
    side_cap = min(int(max_native_side), _CV_REMAP_MAX_SIDE) if max_native_side > 0 else _CV_REMAP_MAX_SIDE
    if max(raw_h, raw_w) > side_cap:
        cap_scale = float(side_cap) / float(max(raw_h, raw_w))
    H_nat = max(Hg, int(round(raw_h * cap_scale)))
    W_nat = max(Wg, int(round(raw_w * cap_scale)))
    require_evaluable_grid(H_nat, W_nat)
    _warn_if_native_grid_floored(
        (Hg, Wg),
        (H_nat, W_nat),
        uv_step_floored=int(uv_step) > 1
        and (
            int(round((Hg - 1) * step_v / max(target_vx_per_px, 0.5))) + 1 < Hg
            or int(round((Wg - 1) * step_u / max(target_vx_per_px, 0.5))) + 1 < Wg
        ),
        uv_step=int(uv_step),
        max_native_side=int(max_native_side),
    )
    eff_u = float((Wg - 1) * med_u / max(W_nat - 1, 1)) if Wg > 1 else med_u
    eff_v = float((Hg - 1) * med_v / max(H_nat - 1, 1)) if Hg > 1 else med_v
    eff_vx_per_px = float(0.5 * (eff_u + eff_v))

    if H_nat == Hg and W_nat == Wg:
        return x_g, y_g, z_g, nx_g, ny_g, nz_g, ok_g, eff_vx_per_px

    # Exact endpoint-aligned (align_corners=True) coordinate grid so boundary pixels never duplicate/clamp
    map_x = np.linspace(0.0, float(max(Wg - 1, 0)), W_nat, dtype=np.float32)[None, :].repeat(H_nat, axis=0)
    map_y = np.linspace(0.0, float(max(Hg - 1, 0)), H_nat, dtype=np.float32)[:, None].repeat(W_nat, axis=1)

    def _up_filled(arr: np.ndarray) -> np.ndarray:
        filled = _fill_invalid_nearest(arr, ok_g)
        return cv2.remap(
            filled.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    ok_n = (
        cv2.remap(
            ok_g.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        > 0.99
    )
    x_n = np.where(ok_n, _up_filled(x_g), -1.0).astype(np.float32)
    y_n = np.where(ok_n, _up_filled(y_g), -1.0).astype(np.float32)
    z_n = np.where(ok_n, _up_filled(z_g), -1.0).astype(np.float32)
    nx_n, ny_n, nz_n = _up_filled(nx_g), _up_filled(ny_g), _up_filled(nz_g)
    nlen = np.maximum(np.sqrt(nx_n**2 + ny_n**2 + nz_n**2), 1e-6)
    nx_n = np.where(ok_n, nx_n / nlen, 0.0).astype(np.float32)
    ny_n = np.where(ok_n, ny_n / nlen, 0.0).astype(np.float32)
    nz_n = np.where(ok_n, nz_n / nlen, 0.0).astype(np.float32)
    return x_n, y_n, z_n, nx_n, ny_n, nz_n, ok_n, eff_vx_per_px


def _subpixel_peak_1d(vals: np.ndarray, in_mask: np.ndarray, max_off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sub-voxel parabolic peak `(dz, peak_val, has_sig)` strictly inside boolean mask `in_mask`."""
    D, H, W = vals.shape
    masked = np.where(in_mask, vals, -1.0)
    peak_val = masked.max(axis=0)
    has_sig = peak_val > 1e-4
    pk = np.argmax(masked, axis=0)
    rr, cc = np.indices((H, W))
    km1 = np.clip(pk - 1, 0, D - 1)
    kp1 = np.clip(pk + 1, 0, D - 1)
    can_fit = has_sig & (pk > 0) & (pk < D - 1) & in_mask[km1, rr, cc] & in_mask[kp1, rr, cc]
    v0 = vals[pk, rr, cc]
    vm = vals[km1, rr, cc]
    vp = vals[kp1, rr, cc]
    denom = vm - 2.0 * v0 + vp
    concave = can_fit & (denom < -1e-5)
    safe_den = np.where(concave, denom, -1.0)
    sub = np.where(concave, np.clip(0.5 * (vm - vp) / safe_den, -0.5, 0.5), 0.0)
    dz = np.where(has_sig, (pk - max_off).astype(np.float32) + sub.astype(np.float32), 0.0).astype(np.float32)
    return dz, peak_val.astype(np.float32), has_sig


def compute_non_valley_corridor(
    b_stack: np.ndarray,
    max_off: int | None = None,
    valley_thr: float | None = None,
    vx_per_px: float = 1.0,
    *,
    voxel_um: float | None = None,
    rel_rebound_ratio: float | None = None,
    corridor_half_width_vx: float | None = None,
    valid: np.ndarray | None = None,
    config: CorridorConfig | None = None,
    return_lobe: bool = False,
) -> tuple[np.ndarray, ...]:
    """Compute single-sheet peak `dz_atlas` and non-valley-crossing corridor [dz_lo, dz_hi].

    - On-sheet vertices (`b_bar[mid] >= valley_thr`): walk outward and stop at the first air valley
      (`< valley_thr`) or relative-prominence rebound, keeping on-sheet updates within the same sheet
      (minor raw-pixel rim crossings `<1%` can occur where `b_bar = min(b_stack, bs) < valley_thr <= b_stack`).
    - Off-sheet vertices (`b_bar[mid] < valley_thr`, starting in air): detect the first complete
      sheet lobe on `-` and `+` independently, then select STRICTLY ONE coherent lobe per air
      pocket using nearest-sheet geometry + spatial continuity from neighboring on-sheet rims.
    - In-plane XY smoothing kernels are expressed in physical microns (`voxel_um * vx_per_px`);
      normal-axis bounds (`max_off`, `corridor_half_width_vx`) are in voxels and should be scaled
      proportionally for ultra-fine (e.g. 4 um) scans.
    """
    cfg = config if config is not None else CorridorConfig()
    max_off = cfg.max_off if max_off is None else int(max_off)
    valley_thr = cfg.valley_thr if valley_thr is None else float(valley_thr)
    rel_rebound_ratio = cfg.rel_rebound_ratio if rel_rebound_ratio is None else float(rel_rebound_ratio)
    corridor_half_width_vx = (
        cfg.corridor_half_width_vx if corridor_half_width_vx is None else float(corridor_half_width_vx)
    )
    voxel_um = cfg.voxel_um if voxel_um is None else float(voxel_um)
    if max_off < 1:
        raise ValueError(f"max_off must be >= 1, got {max_off}")
    if not (math.isfinite(valley_thr) and 0.0 < valley_thr < 1.0):
        raise ValueError(f"valley_thr must be finite in (0, 1), got {valley_thr}")
    if not (math.isfinite(rel_rebound_ratio) and rel_rebound_ratio >= 0.0):
        raise ValueError(f"rel_rebound_ratio must be finite >= 0, got {rel_rebound_ratio}")
    if not (math.isfinite(corridor_half_width_vx) and corridor_half_width_vx >= 0.0):
        raise ValueError(f"corridor_half_width_vx must be finite >= 0, got {corridor_half_width_vx}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if b_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) b_stack, got shape {b_stack.shape}")
    D, H, W = b_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected b_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if H == 0 or W == 0:
        z0 = np.zeros((H, W), dtype=np.float32)
        if return_lobe:
            return z0, z0.copy(), z0.copy(), z0.copy(), z0.copy()
        return z0, z0.copy(), z0.copy()
    if np.issubdtype(b_stack.dtype, np.floating) and not np.isfinite(b_stack).all():
        b_stack = np.nan_to_num(b_stack, nan=0.0, posinf=1.0, neginf=0.0)
    mid = max_off
    um_per_px = max(float(voxel_um), 1e-3) * max(float(vx_per_px), 1e-3)
    sig_band = max(0.5, 28.0 / um_per_px)
    sig_dz = max(1.0, 112.0 / um_per_px)
    if valid is not None:
        v_mask = np.asarray(valid, dtype=bool)
        if v_mask.shape != (H, W):
            raise ValueError(f"Expected valid mask shape {(H, W)}, got {v_mask.shape}")
        v_f = v_mask.astype(np.float32)
        v_blur = cv2.GaussianBlur(v_f, (0, 0), sig_band)
        bs = np.stack(
            [
                np.where(
                    v_mask,
                    cv2.GaussianBlur(np.where(v_mask, b_stack[k].astype(np.float32), 0.0), (0, 0), sig_band)
                    / np.maximum(v_blur, 1e-4),
                    0.0,
                )
                for k in range(D)
            ],
            axis=0,
        ).astype(np.float32)
    else:
        v_mask = None
        bs = np.stack([cv2.GaussianBlur(b_stack[k].astype(np.float32), (0, 0), sig_band) for k in range(D)], axis=0)
    b_bar = np.minimum(b_stack, bs)
    on_sheet = (b_bar[mid] >= valley_thr) if v_mask is None else (v_mask & (b_bar[mid] >= valley_thr))

    def _walk_side(step_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(entered_any, enter_step, far_step)` along `step_sign` in {+1, -1} (positive magnitudes)."""
        entered = on_sheet.copy()
        enter_s = np.zeros((H, W), dtype=np.int32)
        far_s = np.where(on_sheet, max_off, 0).astype(np.int32)
        min_v = b_bar[mid].copy()
        local_pk = bs[mid].copy()
        stopped = np.zeros((H, W), dtype=bool)
        for s in range(1, max_off + 1):
            cur = b_bar[mid + step_sign * s]
            cur_bs = bs[mid + step_sign * s]
            newly_entered = (~entered) & (~stopped) & (cur >= valley_thr)
            enter_s = np.where(newly_entered, s, enter_s)
            far_s = np.where(newly_entered, max_off, far_s)
            entered = entered | newly_entered
            min_v = np.where(newly_entered, cur, min_v)
            local_pk = np.where(newly_entered, cur_bs, local_pk)

            hard_gap = (~stopped) & entered & (~newly_entered) & (cur < valley_thr)
            rel_floor = np.minimum(max(valley_thr, 0.35), 0.55 * np.maximum(local_pk, valley_thr))
            rel_rebound = np.maximum(0.02, float(rel_rebound_ratio) * local_pk)
            rel_hit = (
                (~stopped)
                & entered
                & (~newly_entered)
                & (min_v < rel_floor)
                & (cur > min_v + rel_rebound)
                & (s > enter_s + 1)
            )
            hit = hard_gap | rel_hit
            far_s = np.where(hit, s - 1, far_s)
            stopped |= hit
            climbing = entered & (~stopped) & (cur_bs >= local_pk)
            local_pk = np.where(entered & (~stopped), np.maximum(local_pk, cur_bs), local_pk)
            min_v = np.where(climbing, cur, np.where(entered & (~stopped), np.minimum(min_v, cur), min_v))
        return entered, enter_s, far_s

    ent_neg, enter_neg, far_neg = _walk_side(-1)
    ent_pos, enter_pos, far_pos = _walk_side(+1)
    offs = np.arange(-max_off, max_off + 1, dtype=np.int32)[:, None, None]

    # 1. On-sheet single-sheet peaks strictly inside [-far_neg, +far_pos]
    lo_on = -far_neg
    hi_on = far_pos
    in_on = on_sheet[None] & (offs >= lo_on[None]) & (offs <= hi_on[None])
    dz_on, val_on, has_on = _subpixel_peak_1d(bs, in_on, max_off)

    # 2. Off-sheet single-lobe selection (strictly either L_neg or L_pos, NEVER both!)
    off_mask = ~on_sheet
    lobe_neg_ok = off_mask & ent_neg & (enter_neg >= 1) & (far_neg >= enter_neg)
    lobe_pos_ok = off_mask & ent_pos & (enter_pos >= 1) & (far_pos >= enter_pos)
    in_neg = lobe_neg_ok[None] & (offs >= (-far_neg)[None]) & (offs <= (-enter_neg)[None])
    in_pos = lobe_pos_ok[None] & (offs >= enter_pos[None]) & (offs <= far_pos[None])
    dz_neg, val_neg, has_neg = _subpixel_peak_1d(bs, in_neg, max_off)
    dz_pos, val_pos, has_pos = _subpixel_peak_1d(bs, in_pos, max_off)

    both = has_neg & has_pos
    dist_neg = np.abs(dz_neg)
    dist_pos = np.abs(dz_pos)
    denom_off = max(float(max_off), 1.0)
    geom_pref = (dist_neg - dist_pos) / denom_off + 0.15 * (val_pos - val_neg)
    if on_sheet.any() and both.any():
        dist_to_on, idx_on = distance_transform_edt(~on_sheet, return_indices=True)
        dz_near = dz_on[idx_on[0], idx_on[1]]
        cont_pref = (np.abs(dz_neg - dz_near) - np.abs(dz_pos - dz_near)) / denom_off
        r_cont = max(1.0, 450.0 / um_per_px)
        w_cont = np.exp(-((dist_to_on / r_cont) ** 2)).astype(np.float32)
        both_pref = geom_pref + 1.5 * w_cont * cont_pref
    else:
        both_pref = geom_pref

    # Deadzone on benign on-sheet offsets (|dz_on| <= 1.5 vx) so normal papyrus does not veto genuine single-sheet blisters
    on_sign = np.where(
        np.abs(dz_on) > 1.5,
        np.clip((dz_on - np.sign(dz_on) * 1.5) / 2.5, -1.0, 1.0),
        0.0,
    ).astype(np.float32)
    raw_pref = np.where(
        on_sheet,
        on_sign,
        np.where(
            has_pos & (~has_neg),
            1.0,
            np.where(has_neg & (~has_pos), -1.0, np.where(both, both_pref, 0.0)),
        ),
    ).astype(np.float32)
    valid_pref = on_sheet | (off_mask & (has_neg | has_pos))
    if valid_pref.any():
        sig_pref = max(2.0, 350.0 / um_per_px)
        w_p = valid_pref.astype(np.float32)
        den_p = cv2.GaussianBlur(w_p, (0, 0), sig_pref)
        sm_pref = np.where(den_p > 1e-5, cv2.GaussianBlur(raw_pref * w_p, (0, 0), sig_pref) / np.maximum(den_p, 1e-5), raw_pref)
    else:
        sm_pref = raw_pref

    # Reject isolated opposite-wrap teleportation when surrounding coherent papyrus strongly prefers the other side.
    reject_neg = off_mask & has_neg & (~has_pos) & (sm_pref > 0.25) & (dz_neg < -3.5)
    reject_pos = off_mask & has_pos & (~has_neg) & (sm_pref < -0.25) & (dz_pos > 3.5)
    rejected = reject_neg | reject_pos

    choose_pos = (has_pos & (~has_neg) & (~reject_pos)) | (both & (sm_pref > 0.0))
    choose_neg = (has_neg & (~has_pos) & (~reject_neg)) | (both & (sm_pref <= 0.0))

    lo_idx = np.where(on_sheet, lo_on, np.where(choose_pos, enter_pos, np.where(choose_neg, -far_neg, 0))).astype(np.int32)
    hi_idx = np.where(on_sheet, hi_on, np.where(choose_pos, far_pos, np.where(choose_neg, -enter_neg, 0))).astype(np.int32)
    raw_dz = np.where(on_sheet, dz_on, np.where(choose_pos, dz_pos, np.where(choose_neg, dz_neg, 0.0))).astype(np.float32)
    peak_val = np.where(on_sheet, val_on, np.where(choose_pos, val_pos, np.where(choose_neg, val_neg, 0.0))).astype(np.float32)
    has_sig = np.where(on_sheet, has_on, choose_pos | choose_neg)

    w_sig = has_sig.astype(np.float32)
    num_dz = cv2.GaussianBlur(raw_dz * w_sig, (0, 0), sig_dz)
    den_dz = cv2.GaussianBlur(w_sig, (0, 0), sig_dz)
    dz_coarse = np.where(den_dz > 1e-5, num_dz / np.maximum(den_dz, 1e-5), 0.0).astype(np.float32)
    # Adaptive off-sheet pocket snap: tighter 32 um smoothing strictly localized around off-sheet pockets
    # closes small 20-40 px blisters cleanly while leaving faint on-sheet papyrus at full 112 um continuity.
    if off_mask.any():
        sig_dz_off = max(0.8, 32.0 / um_per_px)
        num_off = cv2.GaussianBlur(raw_dz * w_sig, (0, 0), sig_dz_off)
        den_off = cv2.GaussianBlur(w_sig, (0, 0), sig_dz_off)
        dz_fine = np.where(den_off > 1e-5, num_off / np.maximum(den_off, 1e-5), dz_coarse).astype(np.float32)
        sig_ow = max(0.8, 28.0 / um_per_px)
        if v_mask is not None:
            off_valid = (off_mask & v_mask).astype(np.float32)
            ow_den = cv2.GaussianBlur(v_mask.astype(np.float32), (0, 0), sig_ow)
            off_w = np.where(v_mask, cv2.GaussianBlur(off_valid, (0, 0), sig_ow) / np.maximum(ow_den, 1e-4), 0.0)
        else:
            off_w = cv2.GaussianBlur(off_mask.astype(np.float32), (0, 0), sig_ow)
        dz_atlas = ((1.0 - off_w) * dz_coarse + off_w * dz_fine).astype(np.float32)
    else:
        dz_atlas = dz_coarse
    dz_atlas = np.where(
        has_sig,
        np.clip(dz_atlas, lo_idx.astype(np.float32), hi_idx.astype(np.float32)),
        np.where(rejected, dz_coarse, 0.0),
    ).astype(np.float32)
    # Papyrus-core corridor guard (evaluated on spatially smoothed bs for low-SNR stability, preserving
    # >= 0.75 vx sub-voxel freedom inside [lo_idx, hi_idx] so thin ~20 um sheets never collapse to width 0).
    core_thr = np.maximum(float(valley_thr), 0.45 * peak_val)
    in_core = (offs >= lo_idx[None]) & (offs <= hi_idx[None]) & (bs >= core_thr[None])
    has_core = has_sig & in_core.any(axis=0)
    core_lo = np.where(has_core, np.where(in_core, offs, max_off + 1).min(axis=0), lo_idx).astype(np.float32)
    core_hi = np.where(has_core, np.where(in_core, offs, -max_off - 1).max(axis=0), hi_idx).astype(np.float32)
    lo_eff = np.maximum(lo_idx.astype(np.float32), np.minimum(core_lo, dz_atlas - 0.75))
    hi_eff = np.minimum(hi_idx.astype(np.float32), np.maximum(core_hi, dz_atlas + 0.75))
    lo_eff = np.minimum(lo_eff, dz_atlas)
    hi_eff = np.maximum(hi_eff, dz_atlas)
    hw = float(corridor_half_width_vx)
    dz_lo = np.where(has_sig, np.maximum(lo_eff, dz_atlas - hw), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
    dz_hi = np.where(has_sig, np.minimum(hi_eff, dz_atlas + hw), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
    if return_lobe:
        lobe_lo = np.where(has_sig, lo_idx.astype(np.float32), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
        lobe_hi = np.where(has_sig, hi_idx.astype(np.float32), np.where(rejected, dz_atlas, 0.0)).astype(np.float32)
        return dz_atlas, dz_lo, dz_hi, lobe_lo, lobe_hi
    return dz_atlas, dz_lo, dz_hi


def g3_hv_corridor_refine(
    vol_stack: np.ndarray,
    dz_atlas: np.ndarray,
    dz_lo: np.ndarray,
    dz_hi: np.ndarray,
    max_off: int | None = None,
    vx_per_px: float = 1.0,
    *,
    voxel_um: float | None = None,
    config: CorridorConfig | None = None,
) -> tuple[np.ndarray, float]:
    """Refine surface offset strictly INSIDE [dz_lo, dz_hi] via SO(2) rotation-invariant 2D Structure Tensor."""
    cfg = config if config is not None else CorridorConfig()
    max_off = cfg.max_off if max_off is None else int(max_off)
    voxel_um = cfg.voxel_um if voxel_um is None else float(voxel_um)
    if max_off < 1:
        raise ValueError(f"max_off must be >= 1, got {max_off}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if vol_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) vol_stack, got shape {vol_stack.shape}")
    D, H, W = vol_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected vol_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    if not (math.isfinite(voxel_um) and voxel_um > 0.0):
        raise ValueError(f"voxel_um must be finite > 0, got {voxel_um}")
    if H == 0 or W == 0:
        return dz_atlas.astype(np.float32).copy(), 1.0
    if np.issubdtype(vol_stack.dtype, np.floating) and not np.isfinite(vol_stack).all():
        vol_stack = np.nan_to_num(vol_stack, nan=0.0, posinf=255.0, neginf=0.0)
    offs = list(range(-max_off, max_off + 1))
    um_per_px = max(float(voxel_um), 1e-3) * max(float(vx_per_px), 1e-3)
    sig_hp = max(0.8, 37.5 / um_per_px)
    sig_st = max(2.0, 375.0 / um_per_px)
    sig_dz = max(1.0, 112.0 / um_per_px)
    coh_maps, tot_maps, medians = [], [], []
    for k in range(D):
        sl = vol_stack[k].astype(np.float32)
        hp = sl - cv2.GaussianBlur(sl, (0, 0), sig_hp)
        gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig_st)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig_st)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig_st)
        trace = jxx + jyy
        diff = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * (jxy ** 2), 0.0))
        valid_tr = (sl > 0.0) & (trace > 0.0)
        med_tr = float(np.median(trace[valid_tr])) if valid_tr.any() else float(np.median(trace))
        eps_tr = max(1e-3, 0.05 * med_tr)
        coh = diff / (trace + eps_tr)
        coh_maps.append(coh)
        tot_maps.append(np.sqrt(np.maximum(trace, 0.0) + 1e-6))
        med_coh = float(np.median(coh[valid_tr])) if valid_tr.any() else float(np.median(coh))
        medians.append(med_coh + 1e-4)
    coh_stack = np.stack(coh_maps, axis=0)
    tot_stack = np.stack(tot_maps, axis=0)
    comb_stack = (
        0.5 * (coh_stack / np.maximum(coh_stack.mean(axis=0, keepdims=True), 1e-6))
        + 0.5 * (tot_stack / np.maximum(tot_stack.mean(axis=0, keepdims=True), 1e-6))
    )
    off_arr = np.asarray(offs, dtype=np.float32)[:, None, None]
    in_c = (off_arr >= dz_lo[None] - 0.5) & (off_arr <= dz_hi[None] + 0.5)
    score = np.where(in_c, comb_stack - 0.12 * (off_arr - dz_atlas[None]) ** 2, -1e4)
    w = np.exp((score - score.max(axis=0, keepdims=True)) * 10.0) * in_c
    w_sum = w.sum(axis=0, keepdims=True)
    dz_hv = np.where(w_sum[0] > 1e-6, (off_arr * w).sum(axis=0) / np.maximum(w_sum[0], 1e-6), dz_atlas)
    has_c = (dz_hi - dz_lo) > 1e-4
    off_c = (dz_lo > 0.5) | (dz_hi < -0.5)
    sig_dz_off = max(0.8, 32.0 / um_per_px)
    if has_c.any() and not has_c.all():
        wc = has_c.astype(np.float32)
        sm_c = cv2.GaussianBlur(dz_hv * wc, (0, 0), sig_dz) / np.maximum(cv2.GaussianBlur(wc, (0, 0), sig_dz), 1e-5)
        if off_c.any():
            sm_f = cv2.GaussianBlur(dz_hv * wc, (0, 0), sig_dz_off) / np.maximum(cv2.GaussianBlur(wc, (0, 0), sig_dz_off), 1e-5)
            ow = cv2.GaussianBlur(off_c.astype(np.float32), (0, 0), max(0.8, 28.0 / um_per_px))
            sm = (1.0 - ow) * sm_c + ow * sm_f
        else:
            sm = sm_c
        dz_final = np.where(has_c, np.clip(sm, dz_lo, dz_hi), dz_atlas).astype(np.float32)
    else:
        sm_c = cv2.GaussianBlur(dz_hv, (0, 0), sig_dz)
        if off_c.any():
            sm_f = cv2.GaussianBlur(dz_hv, (0, 0), sig_dz_off)
            ow = cv2.GaussianBlur(off_c.astype(np.float32), (0, 0), max(0.8, 28.0 / um_per_px))
            sm = (1.0 - ow) * sm_c + ow * sm_f
        else:
            sm = sm_c
        dz_final = np.clip(sm, dz_lo, dz_hi).astype(np.float32)
    hv_span = float(max(medians) / max(min(medians), 1e-6))
    return dz_final, hv_span


def _excess_slope_diffuse(
    u: np.ndarray,
    v: np.ndarray,
    thr: float,
    n_iters: int,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
) -> np.ndarray:
    """Explicit 4-neighbor excess-slope diffusion (dt=0.22 <= 0.25 unconditionally stable), optionally projected to [lo, hi]."""
    u = u.astype(np.float32, copy=True)
    mr = v[:, :-1] & v[:, 1:]
    md = v[:-1, :] & v[1:, :]
    for _ in range(int(n_iters)):
        dr = u[:, 1:] - u[:, :-1]
        dd = u[1:, :] - u[:-1, :]
        fr = np.where(mr & (np.abs(dr) > thr), np.sign(dr) * (np.abs(dr) - thr), 0.0)
        fd = np.where(md & (np.abs(dd) > thr), np.sign(dd) * (np.abs(dd) - thr), 0.0)
        div = np.zeros_like(u)
        div[:, :-1] += fr
        div[:, 1:] -= fr
        div[:-1, :] += fd
        div[1:, :] -= fd
        u = u + 0.22 * div
        if lo is not None:
            u = np.maximum(u, lo)
        if hi is not None:
            u = np.minimum(u, hi)
        u = np.where(v, u, 0.0)
    return u.astype(np.float32)


def smooth_dz_slope_limited(
    dz: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    max_slope: float | None = None,
    vx_per_px: float = 1.0,
    n_iters: int = 40,
    config: CorridorConfig | None = None,
    dz_lo: np.ndarray | None = None,
    dz_hi: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-scale (4x -> 2x -> 1x) anisotropic excess-slope diffusion preventing steep cliffs from shearing 3D ink stacks.

    Flux is identically zero where `|grad dz| <= max_slope * vx_per_px`, preserving smooth real sheet
    undulations and tears while rapidly converging across wide air-gap canyons to eliminate 3D slab
    shear and background smudge in downstream ink detectors. When `dz_lo` and/or `dz_hi` are given,
    every scale update and fine diffusion step is projected back onto `[dz_lo, dz_hi]` so smoothing
    can never push a valid vertex outside its selected same-sheet corridor. Set `max_slope=0.0` to disable.
    """
    eff_slope = float(max_slope) if max_slope is not None else (float(config.max_slope) if config is not None else 0.10)
    if not (math.isfinite(eff_slope) and eff_slope >= 0.0):
        raise ValueError(f"max_slope must be finite >= 0, got {eff_slope}")
    if not (math.isfinite(vx_per_px) and float(vx_per_px) > 0.0):
        raise ValueError(f"vx_per_px must be finite > 0, got {vx_per_px}")
    if int(n_iters) < 0:
        raise ValueError(f"n_iters must be >= 0, got {n_iters}")
    u = np.nan_to_num(dz.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if u.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) dz array, got shape {u.shape}")
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != u.shape:
            raise ValueError(f"valid shape {v.shape} must match dz shape {u.shape}")
        u = np.where(v, u, 0.0)
    else:
        v = np.ones(u.shape, dtype=bool)
    lo_arr: np.ndarray | None = None
    hi_arr: np.ndarray | None = None
    if dz_lo is not None:
        lo_arr = np.nan_to_num(np.asarray(dz_lo, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if lo_arr.shape != u.shape:
            raise ValueError(f"dz_lo shape {lo_arr.shape} must match dz shape {u.shape}")
    if dz_hi is not None:
        hi_arr = np.nan_to_num(np.asarray(dz_hi, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if hi_arr.shape != u.shape:
            raise ValueError(f"dz_hi shape {hi_arr.shape} must match dz shape {u.shape}")
    if lo_arr is not None and hi_arr is not None:
        lo_arr = np.minimum(lo_arr, hi_arr)
    if lo_arr is not None:
        u = np.where(v, np.maximum(u, lo_arr), 0.0).astype(np.float32)
    if hi_arr is not None:
        u = np.where(v, np.minimum(u, hi_arr), 0.0).astype(np.float32)
    H, W = u.shape
    if eff_slope == 0.0 or int(n_iters) == 0 or H < 2 or W < 2:
        return u
    base_thr = eff_slope * float(vx_per_px)
    wf = v.astype(np.float32)
    for scale in (4, 2, 1):
        if scale == 1 or min(H, W) < 4 * scale:
            if scale == 1:
                u = _excess_slope_diffuse(u, v, base_thr, int(n_iters), lo=lo_arr, hi=hi_arr)
            continue
        hs, ws = max(2, H // scale), max(2, W // scale)
        num_c = cv2.resize(u * wf, (ws, hs), interpolation=cv2.INTER_AREA)
        den_c = cv2.resize(wf, (ws, hs), interpolation=cv2.INTER_AREA)
        vc = den_c > 0.99
        uc0 = np.where(vc, num_c / np.maximum(den_c, 1e-6), 0.0).astype(np.float32)
        uc1 = _excess_slope_diffuse(uc0, vc, base_thr * float(scale), int(n_iters))
        delta_c = np.where(vc, uc1 - uc0, 0.0).astype(np.float32)
        delta_f = cv2.resize(delta_c, (W, H), interpolation=cv2.INTER_LINEAR)
        vc_fine = cv2.resize(vc.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        u = np.where(v & vc_fine, u + delta_f, u).astype(np.float32)
        if lo_arr is not None:
            u = np.maximum(u, lo_arr)
        if hi_arr is not None:
            u = np.minimum(u, hi_arr)
        u = np.where(v, u, 0.0).astype(np.float32)
    return u.astype(np.float32)


def compute_valley_crossing_pct(
    b_stack: np.ndarray,
    dz_final: np.ndarray,
    valid: np.ndarray,
    max_off: int = 8,
    valley_thr: float = 0.20,
) -> float:
    """Fraction (%) of valid on-sheet pixels whose path 0 -> dz_final crosses an air valley (< valley_thr).

    Excludes the starting plane (mid) when a vertex begins off-sheet in air so snapping *onto*
    the nearest sheet is not miscounted as a cross-sheet jump.
    """
    if not valid.any():
        return 0.0
    if b_stack.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) b_stack, got shape {b_stack.shape}")
    D, H, W = b_stack.shape
    if D != 2 * max_off + 1:
        raise ValueError(f"Expected b_stack depth {2 * max_off + 1} for max_off={max_off}, got {D}")
    b_clean = np.nan_to_num(b_stack.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    mid = max_off
    k_tgt = np.clip(np.rint(dz_final + max_off).astype(np.int32), 0, D - 1)
    lo = np.minimum(mid, k_tgt)
    hi = np.maximum(mid, k_tgt)
    offs = np.arange(D, dtype=np.int32)[:, None, None]
    # Check interior + target planes strictly excluding the starting plane mid
    on_path = (offs >= lo[None]) & (offs <= hi[None]) & (offs != mid)
    min_on_path = np.where(on_path, b_clean, 1.0).min(axis=0)
    started_on_sheet = b_clean[mid] >= valley_thr
    on_valid = valid & started_on_sheet
    if not on_valid.any():
        return 0.0
    moved = np.abs(k_tgt - mid) >= 2
    crossed = on_valid & moved & (min_on_path < valley_thr)
    return float(crossed.sum() / max(int(on_valid.sum()), 1) * 100.0)


def detect_fiber_tilt_deg(sl: np.ndarray, max_deg: float = 90.0, *, voxel_um: float = 9.362) -> float:
    """2D FFT Dominant-Fiber-Angle detector in image coordinates supporting full [-90, +90] degrees."""
    if sl.ndim != 2 or sl.size < 256:
        return 0.0
    H, W = sl.shape
    cy, cx = H // 2, W // 2
    s = min(H, W, 1024)
    crop = sl[cy - s // 2 : cy - s // 2 + s, cx - s // 2 : cx - s // 2 + s].astype(np.float32)
    if not np.isfinite(crop).all():
        crop = np.nan_to_num(crop, nan=0.0, posinf=0.0, neginf=0.0)
    if crop.size < 256 or float(np.std(crop)) < 1e-5:
        return 0.0
    crop = crop - crop.mean()
    win = np.hanning(crop.shape[0])[:, None] * np.hanning(crop.shape[1])[None, :]
    F_mag = np.abs(np.fft.fftshift(np.fft.fft2(crop * win)))
    ch, cw = crop.shape
    yy, xx = np.indices((ch, cw), dtype=np.float32)
    ky = (yy - (ch // 2)) / float(ch)
    kx = (xx - (cw // 2)) / float(cw)
    freq = np.hypot(kx, ky)
    v_um = float(voxel_um) if (math.isfinite(voxel_um) and voxel_um > 0.0) else 9.362
    p_min = max(2.5, 37.45 / v_um)
    p_max = max(p_min + 2.0, 131.07 / v_um)
    mask = (freq >= 1.0 / p_max) & (freq <= 1.0 / p_min)
    if not mask.any():
        return 0.0
    ang_deg = np.degrees(np.arctan2(-kx[mask], ky[mask]))
    ang_deg = ((ang_deg + 90.0) % 180.0) - 90.0
    w_mag = F_mag[mask] ** 2
    if float(w_mag.sum()) <= 1e-12:
        return 0.0
    n_bins = 180
    hist, edges = np.histogram(ang_deg, bins=n_bins, range=(-90.0, 90.0), weights=w_mag)
    k_sm = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    hist_pad = np.concatenate([hist[-2:], hist, hist[:2]])
    hist_sm = np.convolve(hist_pad, k_sm, mode="valid")
    centers = 0.5 * (edges[:-1] + edges[1:])
    if max_deg < 89.5:
        keep = np.abs(centers) <= max(float(max_deg), 0.5)
        hist_sm = np.where(keep, hist_sm, -1.0)
    best = int(np.argmax(hist_sm))
    return round(float(centers[best]), 2)
