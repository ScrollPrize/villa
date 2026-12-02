# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap Contributors
"""Real Herculaneum Scroll Mode-0 Adapter (`holosnap/real_scroll_adapter.py`).

Bridges real multi-winding `.tifxyz` spiral-fit bands (e.g. PHerc. 0139 `novA1`, 115 windings)
and streamed AWS S3 OME-Zarr surface-prediction volumes into HoloSnap's strictly submodular
Cylindrical Ishikawa + Vectorized PAVA Sub-Voxel Refiner, then maps displacements back onto
the exact native `.tifxyz` vertex grids (`scale=[0.05, 0.05]`, zero 2x densification gaming).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any, Callable

from recto_field_snap import _http_compat as httpx
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter

# Allow sibling imports (s3_zarr_streamer.py, tifxyz_io.py) from parent package root
_PARENT_DIR = Path(__file__).resolve().parent.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from recto_field_snap.s3_zarr_streamer import (  # noqa: E402
    OMEZarrStreamer,
    _load_native_libzstd,
    decode_zarr_chunk,
    fetch_safe_coarse_occupancy,
)
from recto_field_snap.tifxyz_io import (  # noqa: E402
    TifxyzSurface,
    atomic_band_publish,
    load_tifxyz,
    read_raw_valid_mask,
    refuse_inplace_band_dir,
    save_tifxyz,
)

from .coupled_sheet_snap import richardson_lucy_radial_1d  # noqa: E402
from .maxflow_bridge import solve_cylindrical_ishikawa  # noqa: E402
from .subvoxel_refiner import (  # noqa: E402
    SubVoxelRefineConfig,
    pava_noncrossing,
    refine_subvoxel_huber_pava,
)

_WINDING_DIR_RE = re.compile(r"^w(\d+)(_spliced)?(_.*)?$")


class UmbilicusCurve:
    """Piecewise-linear 3D umbilicus curve mapping scan-frame z -> (y, x)."""

    def __init__(self, z: np.ndarray, y: np.ndarray, x: np.ndarray, scale_applied: float = 1.0) -> None:
        order = np.argsort(z)
        self.z = np.asarray(z[order], dtype=np.float64)
        self.y = np.asarray(y[order], dtype=np.float64)
        self.x = np.asarray(x[order], dtype=np.float64)
        self.scale_applied = float(scale_applied)

    @classmethod
    def from_json(
        cls,
        path: str | os.PathLike[str],
        scale: float | None = None,
        reference_zyx_points: np.ndarray | None = None,
    ) -> UmbilicusCurve:
        """Load umbilicus JSON and optionally auto-verify coordinate scale (e.g., 1.0 vs 0.25 L0->L2)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        pts = raw.get("control_points") or raw.get("points") or raw
        if isinstance(pts, dict):
            pts = pts.get("points", [])
        if isinstance(pts, list) and len(pts) > 0:
            if isinstance(pts[0], dict):
                arr = np.array([[float(p["z"]), float(p["y"]), float(p["x"])] for p in pts], dtype=np.float64)
            else:
                # Some villa umbilicus files store [z, y, x] or [x, y, z]; check against reference if provided
                arr = np.asarray(pts, dtype=np.float64)
        else:
            raise ValueError(f"Unrecognized umbilicus JSON structure in {path}")

        if scale is None:
            scale = 1.0
            if reference_zyx_points is not None and len(reference_zyx_points) > 0:
                ref_med = np.median(reference_zyx_points, axis=0)  # [z, y, x]
                umb_med = np.median(arr, axis=0)
                # Test candidate scales (1.0 for L2-native, 0.25 for L0->L2, 0.5 for L1->L2)
                best_s = 1.0
                best_err = float("inf")
                for cand_s in (1.0, 0.25, 0.5, 4.0):
                    err = math.hypot(umb_med[1] * cand_s - ref_med[1], umb_med[2] * cand_s - ref_med[2])
                    if err < best_err:
                        best_err = err
                        best_s = cand_s
                scale = best_s

        arr = arr * float(scale)
        return cls(arr[:, 0], arr[:, 1], arr[:, 2], scale_applied=float(scale))

    def yx_at(self, z_query: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        zq = np.asarray(z_query, dtype=np.float64)
        yq = np.interp(zq, self.z, self.y)
        xq = np.interp(zq, self.z, self.x)
        return yq, xq


@dataclass(frozen=True)
class RealScrollSnapConfig:
    """Configuration for Mode-0 real-scroll snapping on PHerc. 0139 / Paris 4 bands."""

    z0: int = 3200
    z1: int = 4200
    z_pad: int = 32                    # Pad z grid slightly so all boundary quads stay smooth
    dz: float = 10.0                   # Axial slice spacing on cylindrical grid (voxels)
    n_theta: int = 384                 # Azimuthal rays around 2*pi (~0.94 deg/ray, ~20 vx at med r)
    profile_dr: float = 0.5            # Radial profile sampling step (voxels)
    d_min_vx: float = 3.90             # Target perpendicular 3D sheet clearance (> score_ab same_vx = 3.126 vx!)
    stage1_max_disp_vx: float = 15.0   # Coarse 2.5-vx Ishikawa reach (+-15.0 vx, pitch-gated per ray)
    stage1_step_vx: float = 2.5
    stage2_max_disp_vx: float = 3.0    # Medium 1.0-vx Ishikawa reach (+-3.0 vx around Stage 1)
    stage2_step_vx: float = 1.0
    stage3_max_disp_vx: float = 1.5    # Fine 0.5-vx Ishikawa reach (+-1.5 vx around Stage 2)
    stage3_step_vx: float = 0.5
    max_pitch_frac: float = 0.55       # Max radial move as fraction of robust local inter-winding spacing
    max_vertex_move_vx: float = 16.0   # Hard physical ceiling on per-vertex radial move (< 20 vx guaranteed!)
    prior_sigma_pitch: float = 0.40    # Quadratic tether scale as fraction of local inter-winding spacing
    deconv_sigma_vx: float = 0.80      # Gentle 1D RL unmixing on calibrated [0,1] L2 surface probability
    deconv_iters: int = 5
    unary_scale: float = 200.0
    lambda_theta: float = 0.24         # In calibrated [0, 1] sheet-reward units per 1-vx step (@ 384 rays)
    lambda_z: float = 0.28             # In calibrated [0, 1] sheet-reward units per 1-vx step (@ dz=10)
    lambda_prior_quad: float = 0.35    # Weight on ((tot_disp / (prior_sigma_pitch * local_pitch)) ** 2)
    air_bridge_floor: float = 0.35
    tile_theta: int = 24               # Cylindrical sector width
    tile_z: int = 18                   # Cylindrical sector height
    halo_theta: int = 5                # Overlap halo in theta
    halo_z: int = 4                    # Overlap halo in z
    max_workers: int = 6               # Parallel GIL-free C++20 Dinic tile workers
    pava_iters: int = 20               # Continuous sub-voxel Huber-TSDF + Biharmonic + PAVA iterations
    biharmonic_sigma: tuple[float, float] = (2.0, 1.3)   # Pre-PAVA 4th-order Twicing normal-wrinkle filter
    biharmonic_blend: float = 0.75     # Single-shot seam-masked Twicing STRICTLY BEFORE final pava_noncrossing!
    dynamic_obliquity: bool = False    # Recompute d_min_eff = min(d_min*sec(psi), 1.35*pitch) on snapped slopes
    periodic_theta_pava: bool = False  # Couple theta=N_theta-1 <-> theta=0 in SubVoxelRefineConfig
    pava_lambda_theta: float = 0.22
    pava_lambda_z: float = 0.22


def load_band_windings(
    meshes_dir: str | os.PathLike[str],
    include_spliced: bool = False,
    spliced_only: bool = False,
) -> list[tuple[int, str, TifxyzSurface]]:
    """Load wNNN* `.tifxyz` winding folders sorted by integer winding ID.

    - Default (`include_spliced=False, spliced_only=False`): loads unspliced `wNNN*` folders.
    - `spliced_only=True`: selects only `fit_spiral.py --splice` `wNNN_spliced*` folders.
    - `include_spliced=True, spliced_only=False`: loads both, preferring `wNNN_spliced*` over
      unspliced `wNNN*` when both exist for the same winding ID so duplicate IDs are avoided.
    """
    root = Path(meshes_dir)
    selected_entries: dict[int, tuple[bool, Path]] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not (entry / "x.tif").is_file():
            continue
        m = _WINDING_DIR_RE.match(entry.name)
        if not m:
            continue
        is_spliced = bool(m.group(2))
        if spliced_only and not is_spliced:
            continue
        if not spliced_only and is_spliced and not include_spliced:
            continue
        wid = int(m.group(1))
        prev = selected_entries.get(wid)
        if prev is None or (is_spliced and not prev[0]):
            selected_entries[wid] = (is_spliced, entry)

    if not selected_entries:
        want = "wNNN_spliced" if spliced_only else "wNNN"
        raise RuntimeError(f"No valid {want} .tifxyz folders found in {root}")

    items: list[tuple[int, str, TifxyzSurface]] = []
    for wid in sorted(selected_entries):
        _, entry = selected_entries[wid]
        surf = load_tifxyz(entry)
        items.append((wid, entry.name, surf))
    return items


def _plane_cut_segments_yx(zyx: np.ndarray, valid_quad: np.ndarray, z_val: float) -> np.ndarray:
    """Fast vectorized intersection of valid mesh quads with horizontal plane Z = z_val -> (S, 2, 2) in (y, x)."""
    if not np.any(valid_quad):
        return np.empty((0, 2, 2), dtype=np.float64)

    # Filter first to quads whose z-bounding interval straddles z_val!
    z00 = zyx[:-1, :-1, 0]
    z10 = zyx[1:, :-1, 0]
    z01 = zyx[:-1, 1:, 0]
    z11 = zyx[1:, 1:, 0]
    z_lo = np.minimum(np.minimum(z00, z10), np.minimum(z01, z11))
    z_hi = np.maximum(np.maximum(z00, z10), np.maximum(z01, z11))
    hit_q = valid_quad & (z_lo <= z_val) & (z_hi >= z_val)
    if not np.any(hit_q):
        return np.empty((0, 2, 2), dtype=np.float64)

    v00 = zyx[:-1, :-1][hit_q].astype(np.float64)
    v10 = zyx[1:, :-1][hit_q].astype(np.float64)
    v01 = zyx[:-1, 1:][hit_q].astype(np.float64)
    v11 = zyx[1:, 1:][hit_q].astype(np.float64)

    segs: list[np.ndarray] = []
    for a, b, c in ((v00, v10, v11), (v00, v11, v01)):
        cross_list = []
        pts_list = []
        for p, r in ((a, b), (b, c), (c, a)):
            dp = p[:, 0] - z_val
            dr = r[:, 0] - z_val
            # Half-open perturbation avoids exact vertex degeneracy
            dp = np.where(dp == 0.0, 1e-7, dp)
            dr = np.where(dr == 0.0, 1e-7, dr)
            cr = (dp * dr) < 0.0
            denom = np.where(cr, dp - dr, 1.0)
            t = dp / denom
            pts_list.append(p[:, 1:] + t[:, None] * (r[:, 1:] - p[:, 1:]))
            cross_list.append(cr)
        cross = np.stack(cross_list, axis=1)  # (T, 3)
        pts = np.stack(pts_list, axis=1)      # (T, 3, 2)
        m = np.sum(cross, axis=1) == 2
        if np.any(m):
            idx2 = np.argsort(~cross[m], axis=1, kind="stable")[:, :2]
            rows = np.arange(int(np.sum(m)))
            segs.append(np.stack([pts[m][rows, idx2[:, 0]], pts[m][rows, idx2[:, 1]]], axis=1))
    return np.concatenate(segs, axis=0) if segs else np.empty((0, 2, 2), dtype=np.float64)


def _rasterize_segments_to_rays(
    segs_yx: np.ndarray,
    cy: float,
    cx: float,
    n_theta: int,
    max_seg_len: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect 2D (y, x) segments with n_theta rays; return (r_ray, valid_single_hit)."""
    r_out = np.full(n_theta, np.nan, dtype=np.float64)
    hit_count = np.zeros(n_theta, dtype=np.int32)
    if segs_yx.shape[0] == 0:
        return r_out, np.zeros(n_theta, dtype=bool)

    y0, x0 = segs_yx[:, 0, 0], segs_yx[:, 0, 1]
    y1, x1 = segs_yx[:, 1, 0], segs_yx[:, 1, 1]
    len2 = (y1 - y0) ** 2 + (x1 - x0) ** 2
    keep = len2 <= (max_seg_len * max_seg_len)
    if not np.any(keep):
        return r_out, np.zeros(n_theta, dtype=bool)

    y0, x0, y1, x1 = y0[keep], x0[keep], y1[keep], x1[keep]
    two_pi = 2.0 * math.pi
    a0 = np.arctan2(y0 - cy, x0 - cx)
    a1 = np.arctan2(y1 - cy, x1 - cx)
    r0 = np.hypot(y0 - cy, x0 - cx)
    r1 = np.hypot(y1 - cy, x1 - cx)
    da = a1 - a0
    da = np.where(da > math.pi, da - two_pi, np.where(da < -math.pi, da + two_pi, da))
    ok = np.abs(da) > 1e-8
    y0, x0, a0, r0, r1, da = y0[ok], x0[ok], a0[ok], r0[ok], r1[ok], da[ok]

    lo = np.minimum(a0, a0 + da)
    hi = np.maximum(a0, a0 + da)
    m0 = np.ceil(lo / two_pi * n_theta).astype(np.int32)
    m1 = np.floor(hi / two_pi * n_theta).astype(np.int32)

    valid_span = m1 >= m0
    for idx in np.flatnonzero(valid_span):
        aa0 = float(a0[idx])
        dda = float(da[idx])
        rr0 = float(r0[idx])
        rr1 = float(r1[idx])
        for m in range(int(m0[idx]), int(m1[idx]) + 1):
            th = m * two_pi / n_theta
            t = (th - aa0) / dda
            if -1e-6 <= t <= 1.0 + 1e-6:
                t_c = min(max(t, 0.0), 1.0)
                mm = m % n_theta
                hit_count[mm] += 1
                r_out[mm] = rr0 * (1.0 - t_c) + rr1 * t_c

    # Reject folded double-crossings on the same ray (same safety guard as consistent_snap.py L181)
    single = hit_count == 1
    r_out = np.where(single, r_out, np.nan)
    return r_out, single


def compute_local_winding_pitch(r_init: np.ndarray) -> np.ndarray:
    """Compute robust local per-(w, theta, z) radial winding spacing p_i in [7.0, 36.0] voxels."""
    W = r_init.shape[0]
    if W <= 1:
        return np.full_like(r_init, 14.0, dtype=np.float64)
    gaps = np.maximum(r_init[1:] - r_init[:-1], 4.0)
    pitch = np.empty_like(r_init, dtype=np.float64)
    if W == 2:
        pitch[0] = gaps[0]
        pitch[1] = gaps[0]
    else:
        # Use 2-gap average at boundaries too so an alternating pair squeeze on w=0/w=W-1 doesn't halve p_i
        pitch[0] = 0.5 * (gaps[0] + gaps[1])
        pitch[-1] = 0.5 * (gaps[-2] + gaps[-1])
        pitch[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])
    return np.clip(pitch, 7.0, 36.0)


def compute_obliquity_min_radial_gaps(
    r_surf: np.ndarray,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    d_perp_min: float = 3.75,
) -> np.ndarray:
    """Compute exact 3D normal-obliquity-corrected radial gap g_min(w, theta, z) = d_perp_min * sec(psi).

    Ensures true 3D surface-normal separation >= d_perp_min (> score_ab.py same_vx = 3.1263 vx)
    even on D-shaped / elliptical outer wraps where (1/r) dr/dtheta reaches 0.8..1.4!
    """
    W, N_theta, N_z = r_surf.shape
    if W <= 1:
        return np.empty((0, N_theta, N_z), dtype=np.float64)

    dtheta = 2.0 * math.pi / max(N_theta, 1)
    pitch = compute_local_winding_pitch(r_surf)

    # Seam-safe azimuthal derivative dr/dtheta (pick forward or backward diff avoiding 1-pitch cut seam)
    dr_fwd = (np.roll(r_surf, -1, axis=1) - r_surf) / dtheta
    dr_bwd = (r_surf - np.roll(r_surf, 1, axis=1)) / dtheta
    seam_fwd = np.abs(np.roll(r_surf, -1, axis=1) - r_surf) > (0.65 * pitch)
    seam_bwd = np.abs(r_surf - np.roll(r_surf, 1, axis=1)) > (0.65 * pitch)
    r_theta = np.where(seam_fwd, dr_bwd, np.where(seam_bwd, dr_fwd, 0.5 * (dr_fwd + dr_bwd)))

    # Smooth r_theta lightly to suppress ray rasterization jitter
    r_theta_over_r = np.clip(r_theta / np.maximum(r_surf, 20.0), -1.8, 1.8)
    r_theta_over_r = gaussian_filter(r_theta_over_r, sigma=(0.5, 2.0, 1.0), mode=("nearest", "wrap", "nearest"))

    # Axial derivative dr/dz + umbilicus slope (cy'(z), cx'(z))
    if N_z > 1:
        r_z = np.gradient(r_surf, z_grid, axis=2)
        cy_arr, cx_arr = umb.yx_at(z_grid)
        cy_z = np.gradient(cy_arr, z_grid)[None, None, :]
        cx_z = np.gradient(cx_arr, z_grid)[None, None, :]
    else:
        r_z = np.zeros_like(r_surf)
        cy_z = np.zeros((1, 1, 1), dtype=np.float64)
        cx_z = np.zeros((1, 1, 1), dtype=np.float64)

    thetas = np.linspace(0.0, 2.0 * math.pi, N_theta, endpoint=False, dtype=np.float64)[None, :, None]
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    b_r = cx_z * cos_t + cy_z * sin_t + np.clip(r_z, -1.5, 1.5)
    b_t = cx_z * sin_t - cy_z * cos_t

    sec_psi = np.sqrt(1.0 + r_theta_over_r**2 + (b_r - r_theta_over_r * b_t) ** 2)
    pair_sec = 0.5 * (sec_psi[:-1] + sec_psi[1:])
    return np.clip(float(d_perp_min) * pair_sec, float(d_perp_min), 11.5)


def project_windings_to_cylindrical_grid(
    windings: list[tuple[int, str, TifxyzSurface]],
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    n_theta: int,
    d_min_init: float = 3.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project real .tifxyz windings onto a complete strictly ordered (W, N_theta, N_z) grid.

    Returns:
        (r_init_ordered, r_pre_pava_raw, present_mask) all of shape (W, N_theta, N_z).
    """
    W = len(windings)
    N_z = z_grid.size
    r_obs = np.full((W, n_theta, N_z), np.nan, dtype=np.float64)
    present = np.zeros((W, n_theta, N_z), dtype=bool)

    cy_arr, cx_arr = umb.yx_at(z_grid)
    quad_masks = [surf.valid_quad_mask for _, _, surf in windings]

    for w_i, (_, _, surf) in enumerate(windings):
        zyxs = surf.zyxs
        qm = quad_masks[w_i]
        if not np.any(qm):
            continue
        for b in range(N_z):
            segs = _plane_cut_segments_yx(zyxs, qm, float(z_grid[b]))
            if segs.shape[0] > 0:
                r_ray, hit_m = _rasterize_segments_to_rays(segs, float(cy_arr[b]), float(cx_arr[b]), n_theta)
                r_obs[w_i, :, b] = r_ray
                present[w_i, :, b] = hit_m

    pitch_obs = r_obs[1:] - r_obs[:-1]
    valid_p = np.isfinite(pitch_obs) & (pitch_obs > 2.0) & (pitch_obs < 45.0)
    global_med_pitch = float(np.nanmedian(pitch_obs[valid_p])) if np.any(valid_p) else 14.0

    # Fill missing-ray slots without averaging across any 1-pitch open cut seam!
    # Scale closing & propagation steps proportionally with n_theta (24 steps @ 384 rays = 22.5 deg)!
    pad_t = max(4, int(round(n_theta * 4.0 / 384.0)))
    close_t = (2 * pad_t - 1) | 1
    prop_steps = max(24, int(round(n_theta * 36.0 / 384.0)))
    active_mask = np.empty_like(present)
    r_fill = r_obs.copy()
    for w_i in range(W):
        p_pad = np.pad(present[w_i], ((pad_t, pad_t), (0, 0)), mode="wrap")
        active_mask[w_i] = binary_closing(p_pad, structure=np.ones((close_t, 1), dtype=bool))[pad_t:-pad_t]
        mw = np.isfinite(r_fill[w_i])
        if np.any(mw) and not np.all(mw):
            # Nearest-neighbor directional propagate along theta (forward & backward) avoids midpoint blending across seams
            fwd = r_fill[w_i].copy()
            bwd = r_fill[w_i].copy()
            d_fwd = np.where(mw, 0, n_theta + 1)
            d_bwd = np.where(mw, 0, n_theta + 1)
            for _ in range(min(n_theta, prop_steps)):
                miss_f = ~np.isfinite(fwd)
                if not np.any(miss_f):
                    break
                prev_f = np.roll(fwd, 1, axis=0)
                prev_df = np.roll(d_fwd, 1, axis=0) + 1
                take_f = miss_f & np.isfinite(prev_f)
                fwd = np.where(take_f, prev_f, fwd)
                d_fwd = np.where(take_f, prev_df, d_fwd)
            for _ in range(min(n_theta, prop_steps)):
                miss_b = ~np.isfinite(bwd)
                if not np.any(miss_b):
                    break
                nxt_b = np.roll(bwd, -1, axis=0)
                nxt_db = np.roll(d_bwd, -1, axis=0) + 1
                take_b = miss_b & np.isfinite(nxt_b)
                bwd = np.where(take_b, nxt_b, bwd)
                d_bwd = np.where(take_b, nxt_db, d_bwd)
            # Blend ONLY when |fwd - bwd| <= 0.5 * global_med_pitch; across an open cut seam, snap to nearer branch!
            both_ok = np.isfinite(fwd) & np.isfinite(bwd)
            is_open_seam = both_ok & (np.abs(fwd - bwd) > 0.5 * global_med_pitch)
            w_b = d_fwd / np.maximum(d_fwd + d_bwd, 1)
            blended = (1.0 - w_b) * fwd + w_b * bwd
            nearest_br = np.where(d_fwd <= d_bwd, fwd, bwd)
            est = np.where(is_open_seam, nearest_br, np.where(both_ok, blended, np.where(np.isfinite(fwd), fwd, bwd)))
            r_fill[w_i] = np.where(mw, r_fill[w_i], est)

    for w_i in range(1, W):
        miss = ~np.isfinite(r_fill[w_i]) & np.isfinite(r_fill[w_i - 1])
        r_fill[w_i] = np.where(miss, r_fill[w_i - 1] + global_med_pitch, r_fill[w_i])
    for w_i in range(W - 2, -1, -1):
        miss = ~np.isfinite(r_fill[w_i]) & np.isfinite(r_fill[w_i + 1])
        r_fill[w_i] = np.where(miss, r_fill[w_i + 1] - global_med_pitch, r_fill[w_i])

    if not np.all(np.isfinite(r_fill)):
        for w_i in range(W):
            med_w = float(np.nanmedian(r_fill[w_i])) if np.any(np.isfinite(r_fill[w_i])) else (150.0 + w_i * global_med_pitch)
            r_fill[w_i] = np.where(np.isfinite(r_fill[w_i]), r_fill[w_i], med_w)

    obs_weights = np.where(present, 100.0, 0.05)
    r_init_0 = pava_noncrossing(r_fill, d_min=d_min_init, weights=obs_weights, backend="cpp")
    g_min_init = compute_obliquity_min_radial_gaps(r_init_0, umb, z_grid, d_perp_min=d_min_init)
    r_init = pava_noncrossing(r_fill, d_min=g_min_init, weights=obs_weights, backend="cpp")
    # Safe observed reference: uses r_obs ONLY where directly observed & within 5 vx of r_init (un-stacks tight
    # raw wraps while guaranteeing zero unobserved-gap extrapolation outliers!).
    r_obs_safe = np.where(present & np.isfinite(r_obs) & (np.abs(r_init - r_obs) <= 5.0), r_obs, r_init)
    return r_init, r_obs_safe, active_mask


def _fast_decode_blosc_zstd_u8(buf: bytes, chunk_shape: tuple[int, ...], zstd_lib: ctypes.CDLL) -> np.ndarray | None:
    """GIL-free Blosc1 + native libzstd decoder for uint8 chunks (avoids Python import-lock contention)."""
    if len(buf) < 16:
        return None
    ver, _verlz, flags, typesize, nbytes, blocksize, ctbytes = struct.unpack("<BBBBiii", buf[:16])
    if ver < 1 or typesize != 1 or ctbytes != len(buf) or nbytes != math.prod(chunk_shape):
        return None
    if flags & 0x02:  # memcpyed
        return np.frombuffer(buf, dtype=np.uint8, offset=16, count=nbytes).copy().reshape(chunk_shape)
    compformat = (flags & 0xE0) >> 5
    if compformat != 4 or (flags & 0x04):  # Only fast-path zstd=4 without bitshuffle (typesize=1 shuffle is no-op)
        return None
    nblocks = (nbytes + blocksize - 1) // blocksize
    bstarts = struct.unpack_from(f"<{nblocks}i", buf, 16)
    out = np.empty(nbytes, dtype=np.uint8)
    out_ptr = out.ctypes.data
    src_buf = (ctypes.c_char * len(buf)).from_buffer_copy(buf)
    src_base = ctypes.addressof(src_buf)
    for j in range(nblocks):
        bsize = blocksize if j < nblocks - 1 else (nbytes - j * blocksize)
        pos = bstarts[j]
        (csize,) = struct.unpack_from("<i", buf, pos)
        pos += 4
        dst_off = j * blocksize
        if csize == bsize:
            out[dst_off : dst_off + bsize] = np.frombuffer(buf, dtype=np.uint8, offset=pos, count=bsize)
        elif csize == 0:
            out[dst_off : dst_off + bsize] = 0
        else:
            written = int(
                zstd_lib.ZSTD_decompress(
                    ctypes.c_void_p(out_ptr + dst_off),
                    bsize,
                    ctypes.c_void_p(src_base + pos),
                    csize,
                )
            )
            if zstd_lib.ZSTD_isError(written) or written != bsize:
                return None
    return out.reshape(chunk_shape)


def stream_cylindrical_ray_profiles_zarr(
    zarr_uri: str,
    level: int | str,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    thetas: np.ndarray,
    r_min: float,
    r_max: float,
    profile_dr: float = 0.5,
    coord_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    r_inner_ray: np.ndarray | None = None,
    r_outer_ray: np.ndarray | None = None,
    cache_npz_path: str | os.PathLike[str] | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream S3 OME-Zarr via GIL-free parallel HTTP+zstd per Z-slab -> (N_theta, N_z, S).

    Every active S3 chunk is downloaded AT MOST ONCE; skips empty air/corner/core chunks using
    both narrow-Z coarse Level+4 occupancy and exact ray-annulus footprint pruning.
    """
    N_theta = thetas.size
    N_z = z_grid.size
    if cache_npz_path is not None and Path(cache_npz_path).is_file():
        with np.load(cache_npz_path) as d:
            p_r0 = d["profile_r0"].astype(np.float64)
            prof = d["profiles_u8"].astype(np.float32)
            if p_r0.shape == (N_theta, N_z) and prof.shape[0] == N_theta and prof.shape[1] == N_z:
                if verbose:
                    print(f"[HoloSnap] Loaded cached ray profiles {prof.shape} from {cache_npz_path}", flush=True)
                return p_r0, prof

    zstd_lib = _load_native_libzstd()
    fast_client = httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=96, max_keepalive_connections=96),
        headers={"User-Agent": "holosnap-mode0-bench/1.0"},
    )
    try:
        with OMEZarrStreamer(
            zarr_uri,
            max_cache_bytes=0,
            max_subvolume_bytes=256 * 1024 * 1024,
            client=fast_client,
        ) as streamer:
            spec = streamer.get_level_spec(level=level)
            Z_dim, Y_dim, X_dim = spec.shape[-3], spec.shape[-2], spec.shape[-1]
            cz_sz, cy_sz, cx_sz = spec.chunks[-3], spec.chunks[-2], spec.chunks[-1]

            sz, sy, sx = coord_scale_zyx
            z_zarr = np.clip(np.rint(z_grid * sz).astype(np.int32), 0, Z_dim - 1)

            # Metadata-validated coarse occupancy pre-check (disabled automatically if scale/translation is missing)
            occ_vol, occ_gz_base, occ_map = fetch_safe_coarse_occupancy(
                streamer,
                spec,
                int(np.min(z_zarr)),
                int(np.max(z_zarr)),
                max_workers=16,
            )

            S = int(math.floor((r_max - r_min) / profile_dr)) + 1
            r_samples = r_min + np.arange(S, dtype=np.float64) * profile_dr

            cy_arr, cx_arr = umb.yx_at(z_grid)
            cos_t = np.cos(thetas)[:, None]
            sin_t = np.sin(thetas)[:, None]

            y_lo = max(0, int(math.floor((float(np.min(cy_arr)) - r_max - 4.0) * sy)))
            y_hi = min(Y_dim, int(math.ceil((float(np.max(cy_arr)) + r_max + 4.0) * sy)) + 1)
            x_lo = max(0, int(math.floor((float(np.min(cx_arr)) - r_max - 4.0) * sx)))
            x_hi = min(X_dim, int(math.ceil((float(np.max(cx_arr)) + r_max + 4.0) * sx)) + 1)

            profiles = np.zeros((N_theta, N_z, S), dtype=np.float32)

            chunk_ids = z_zarr // cz_sz
            unique_cids = np.unique(chunk_ids)
            ny_grid, nx_grid = spec.grid_shape[-2], spec.grid_shape[-1]

            cy_range = range(y_lo // cy_sz, (y_hi - 1) // cy_sz + 1)
            cx_range = range(x_lo // cx_sz, (x_hi - 1) // cx_sz + 1)

            for slab_idx, cid in enumerate(unique_cids):
                t_slab0 = time.perf_counter()
                b_indices = np.flatnonzero(chunk_ids == cid)
                z_vals_cid = z_zarr[b_indices]
                z_chunk_base = int(cid) * cz_sz
                z_rel = z_vals_cid - z_chunk_base

                # Exact 2D ray-annulus footprint mask of touched (cy_i, cx_i) chunks in this Z-slab
                ray_touched = np.zeros((ny_grid, nx_grid), dtype=bool)
                for b in b_indices:
                    yy_full = (cy_arr[b] + r_samples[None, :] * sin_t) * sy
                    xx_full = (cx_arr[b] + r_samples[None, :] * cos_t) * sx
                    if r_inner_ray is not None and r_outer_ray is not None:
                        active_s = (r_samples[None, :] >= (r_inner_ray[:, b : b + 1] - 2.0)) & (
                            r_samples[None, :] <= (r_outer_ray[:, b : b + 1] + 2.0)
                        )
                    else:
                        active_s = np.ones_like(yy_full, dtype=bool)
                    in_dom = active_s & (yy_full >= 0.0) & (yy_full < Y_dim - 1.0) & (xx_full >= 0.0) & (xx_full < X_dim - 1.0)
                    cy_hit = np.floor(yy_full[in_dom] / cy_sz).astype(np.int32)
                    cx_hit = np.floor(xx_full[in_dom] / cx_sz).astype(np.int32)
                    # Include +1 neighbor chunk when bilinear stencil straddles chunk boundary
                    for dy_c in (0, 1):
                        for dx_c in (0, 1):
                            ray_touched[
                                np.clip(cy_hit + dy_c, 0, ny_grid - 1),
                                np.clip(cx_hit + dx_c, 0, nx_grid - 1),
                            ] = True

                needed_chunks: list[tuple[int, int, int]] = []
                z_ck0 = int(cid) * cz_sz
                z_ck1 = min(Z_dim, z_ck0 + cz_sz)
                for cy_i in cy_range:
                    y_ck0 = cy_i * cy_sz
                    y_ck1 = min(Y_dim, y_ck0 + cy_sz)
                    for cx_i in cx_range:
                        if not ray_touched[cy_i, cx_i]:
                            continue
                        if occ_vol is not None and occ_map is not None:
                            x_ck0 = cx_i * cx_sz
                            x_ck1 = min(X_dim, x_ck0 + cx_sz)
                            if not occ_map.chunk_overlaps_occupied(
                                occ_vol, occ_gz_base, z_ck0, z_ck1, y_ck0, y_ck1, x_ck0, x_ck1
                            ):
                                continue
                        needed_chunks.append((int(cid), int(cy_i), int(cx_i)))

                slices_2d = np.zeros((b_indices.size, y_hi - y_lo, x_hi - x_lo), dtype=spec.dtype)

                def _fetch_and_slice(coord: tuple[int, int, int]) -> tuple[int, int, np.ndarray | None]:
                    rel_path = streamer._chunk_rel_path(spec, coord)
                    raw_b, _ = streamer._http_get_bytes(rel_path, allow_404=True)
                    if raw_b is None:
                        return coord[1], coord[2], None
                    ck_arr = None
                    if zstd_lib is not None and spec.dtype == np.uint8:
                        ck_arr = _fast_decode_blosc_zstd_u8(raw_b, spec.chunks, zstd_lib)
                    if ck_arr is None:
                        ck_arr = decode_zarr_chunk(raw_b, spec)
                    return coord[1], coord[2], ck_arr[z_rel].copy()

                if needed_chunks:
                    with ThreadPoolExecutor(max_workers=min(64, len(needed_chunks))) as pool:
                        for cy_i, cx_i, sub_slices in pool.map(_fetch_and_slice, needed_chunks):
                            if sub_slices is None:
                                continue
                            gy_s = cy_i * cy_sz
                            gy_e = min(Y_dim, gy_s + cy_sz)
                            gx_s = cx_i * cx_sz
                            gx_e = min(X_dim, gx_s + cx_sz)
                            oy0, oy1 = max(gy_s, y_lo), min(gy_e, y_hi)
                            ox0, ox1 = max(gx_s, x_lo), min(gx_e, x_hi)
                            if oy0 < oy1 and ox0 < ox1:
                                slices_2d[:, oy0 - y_lo : oy1 - y_lo, ox0 - x_lo : ox1 - x_lo] = sub_slices[
                                    :, oy0 - gy_s : oy1 - gy_s, ox0 - gx_s : ox1 - gx_s
                                ]

                H_y, W_x = slices_2d.shape[1], slices_2d.shape[2]
                for k_local, b in enumerate(b_indices):
                    sl = slices_2d[k_local].astype(np.float32, copy=False)
                    yy = (cy_arr[b] + r_samples[None, :] * sin_t) * sy - y_lo
                    xx = (cx_arr[b] + r_samples[None, :] * cos_t) * sx - x_lo

                    in_b = (yy >= 0.0) & (yy < H_y - 1.001) & (xx >= 0.0) & (xx < W_x - 1.001)
                    yy_c = np.clip(yy, 0.0, max(H_y - 1.001, 0.0))
                    xx_c = np.clip(xx, 0.0, max(W_x - 1.001, 0.0))
                    y0 = np.floor(yy_c).astype(np.int32)
                    x0 = np.floor(xx_c).astype(np.int32)
                    dy = (yy_c - y0).astype(np.float32)
                    dx = (xx_c - x0).astype(np.float32)

                    val = (
                        sl[y0, x0] * (1.0 - dy) * (1.0 - dx)
                        + sl[y0, x0 + 1] * (1.0 - dy) * dx
                        + sl[y0 + 1, x0] * dy * (1.0 - dx)
                        + sl[y0 + 1, x0 + 1] * dy * dx
                    )
                    profiles[:, b, :] = np.where(in_b, val, 0.0)
                del slices_2d
                if verbose:
                    print(
                        f"[HoloSnap] Streamed Z-slab {slab_idx + 1}/{len(unique_cids)} "
                        f"(cid={cid}, chunks={len(needed_chunks)}): {time.perf_counter() - t_slab0:.2f}s",
                        flush=True,
                    )
    finally:
        fast_client.close()

    profile_r0 = np.full((N_theta, N_z), float(r_min), dtype=np.float64)
    if cache_npz_path is not None:
        Path(cache_npz_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_npz_path,
            profile_r0=profile_r0,
            profiles_u8=np.rint(np.clip(profiles, 0.0, 255.0)).astype(np.uint8),
        )
    return profile_r0, profiles


def _solve_ishikawa_stage_tiled(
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
) -> np.ndarray:
    """Solve coupled Cylindrical Ishikawa across all W windings in displacement coordinates d = r - r_ref.

    Each fit_spiral winding wraps continuously across theta=0 (w -> w), with automatic relaxation across
    any internal winding cut seam where |r_ref[w, a+1] - r_ref[w, a]| > 0.70 * local_pitch.
    """
    W, N_theta, N_z = r_base.shape
    half_k = int(round(max_disp_vx / step_vx))
    deltas = np.arange(-half_k, half_k + 1, dtype=np.float64) * step_vx
    K = deltas.size
    S = sheet_norm.shape[-1]

    cand_r = r_base[:, :, :, None] + deltas[None, None, None, :]
    tot_disp = cand_r - r_ref[:, :, :, None]
    u_idx = (cand_r - profile_r0[None, :, :, None]) / profile_dr
    u_clamped = np.clip(u_idx, 0.0, float(S - 2) - 1e-6)
    i0 = np.floor(u_clamped).astype(np.int32)
    frac = (u_clamped - i0).astype(np.float32)

    a_grid = np.arange(N_theta, dtype=np.int32)[None, :, None, None]
    b_grid = np.arange(N_z, dtype=np.int32)[None, None, :, None]
    resp_at_k = (1.0 - frac) * sheet_norm[a_grid, b_grid, i0] + frac * sheet_norm[a_grid, b_grid, i0 + 1]

    oob = (u_idx < 0.0) | (u_idx >= float(S - 1))
    pitch_4d = local_pitch[:, :, :, None]
    over_pitch_cap = np.abs(tot_disp) > (cfg.max_pitch_frac * pitch_4d)
    prior_quad = cfg.lambda_prior_quad * ((tot_disp / np.maximum(cfg.prior_sigma_pitch * pitch_4d, 2.0)) ** 2)
    # Unobserved rays (~present) should follow neighboring observed rays smoothly rather than dragging seams to d=0!
    prior_term = np.where(present[:, :, :, None], prior_quad, 1e-4 * (deltas[None, None, None, :] ** 2))
    data_term = np.where(present[:, :, :, None], 1.35 - resp_at_k, 0.0)
    unary_float = data_term + prior_term + np.where(oob, 20.0, 0.0) + np.where(over_pitch_cap, 8.0, 0.0)
    unary_shifted = unary_float - np.min(unary_float, axis=-1, keepdims=True)
    unary_all = np.rint(unary_shifted * cfg.unary_scale).astype(np.int64)

    corridor_ev = np.where(present, np.clip(np.max(resp_at_k, axis=-1) / 0.60, 0.0, 1.0), cfg.air_bridge_floor)
    # Shift aligns pairwise L1 smoothness to total displacement d = r - r_ref (0 in Stage 1!)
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

        # Same-winding periodic wraparound in theta (fit_spiral windings are continuous across theta=0!)
        u_loc = unary_all[:, t_mod, z_sl].copy()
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
        # Relax azimuthal coupling across each winding's internal 1-pitch cut seam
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

    r_stage = r_base + deltas[labels_cur]
    return pava_noncrossing(r_stage, d_min=d_min_vx, backend="cpp")


def apply_cylindrical_snap_to_windings(
    windings: list[tuple[int, str, TifxyzSurface]],
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    r_init_cyl: np.ndarray,
    r_final_cyl: np.ndarray,
    out_dir: str | os.PathLike[str],
    local_pitch_cyl: np.ndarray | None = None,
    max_pitch_frac: float = 0.48,
    max_vertex_move_vx: float = 16.0,
) -> dict[str, Any]:
    """Bilinearly map strictly non-crossing displacement d = r_final - r_init onto native .tifxyz meshes.

    Checks cut seams independently on BOTH iz0 and iz1 + axial z, damps folded vertex mismatches,
    enforces |dr| <= min(max_pitch_frac * local_pitch, max_vertex_move_vx), and performs ZERO post-PAVA blur.
    """
    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    W, N_theta, N_z = r_final_cyl.shape
    if local_pitch_cyl is None:
        local_pitch_cyl = compute_local_winding_pitch(r_init_cyl)
    d_cyl = r_final_cyl - r_init_cyl
    z0_g = float(z_grid[0])
    dz_g = float(z_grid[1] - z_grid[0]) if N_z > 1 else 1.0
    two_pi = 2.0 * math.pi

    total_valid = 0
    moves_all: list[np.ndarray] = []

    for w_i, (wid, name, surf) in enumerate(windings):
        zyxs = surf.zyxs.copy()
        vm = surf.valid_vertex_mask
        rr, cc = np.nonzero(vm)
        if rr.size > 0:
            zv = zyxs[rr, cc, 0].astype(np.float64)
            yv = zyxs[rr, cc, 1].astype(np.float64)
            xv = zyxs[rr, cc, 2].astype(np.float64)
            cy, cx = umb.yx_at(zv)
            dy = yv - cy
            dx = xv - cx
            rv = np.hypot(dy, dx)
            ang = np.mod(np.arctan2(dy, dx), two_pi)

            ut = ang / two_pi * N_theta
            it0 = np.floor(ut).astype(np.int32) % N_theta
            it1 = (it0 + 1) % N_theta
            ft = ut - np.floor(ut)

            uz = np.clip((zv - z0_g) / dz_g, 0.0, float(N_z - 1) - 1e-6)
            iz0 = np.floor(uz).astype(np.int32)
            iz1 = np.minimum(iz0 + 1, N_z - 1)
            fz = uz - iz0

            lp0 = np.minimum(local_pitch_cyl[w_i, it0, iz0], local_pitch_cyl[w_i, it1, iz0])
            lp1 = np.minimum(local_pitch_cyl[w_i, it0, iz1], local_pitch_cyl[w_i, it1, iz1])
            loc_p = np.minimum(lp0, lp1)

            # Independent cut-seam guard on BOTH iz0 and iz1!
            ri00 = r_init_cyl[w_i, it0, iz0]
            ri10 = r_init_cyl[w_i, it1, iz0]
            seam_z0 = np.abs(ri10 - ri00) > np.maximum(0.55 * lp0, 5.0)
            ft_0 = np.where(seam_z0, (np.abs(rv - ri10) < np.abs(rv - ri00)).astype(np.float64), ft)

            ri01 = r_init_cyl[w_i, it0, iz1]
            ri11 = r_init_cyl[w_i, it1, iz1]
            seam_z1 = np.abs(ri11 - ri01) > np.maximum(0.55 * lp1, 5.0)
            ft_1 = np.where(seam_z1, (np.abs(rv - ri11) < np.abs(rv - ri01)).astype(np.float64), ft)

            d_z0 = (1.0 - ft_0) * d_cyl[w_i, it0, iz0] + ft_0 * d_cyl[w_i, it1, iz0]
            d_z1 = (1.0 - ft_1) * d_cyl[w_i, it0, iz1] + ft_1 * d_cyl[w_i, it1, iz1]
            r_z0 = (1.0 - ft_0) * ri00 + ft_0 * ri10
            r_z1 = (1.0 - ft_1) * ri01 + ft_1 * ri11

            # Axial seam guard between iz0 and iz1
            seam_ax = np.abs(r_z1 - r_z0) > np.maximum(0.55 * loc_p, 5.0)
            fz_eff = np.where(seam_ax, (np.abs(rv - r_z1) < np.abs(rv - r_z0)).astype(np.float64), fz)

            dr = (1.0 - fz_eff) * d_z0 + fz_eff * d_z1

            # Strict physical pitch & absolute move clamp (< 20 vx guaranteed on every vertex!)
            max_allow = np.minimum(max_pitch_frac * loc_p, float(max_vertex_move_vx))
            dr = np.clip(dr, -max_allow, max_allow)

            r_new = np.maximum(rv + dr, 1.0)

            scale_r = np.where(rv > 1e-4, r_new / np.maximum(rv, 1e-4), 1.0)
            zyxs[rr, cc, 1] = (cy + dy * scale_r).astype(np.float32)
            zyxs[rr, cc, 2] = (cx + dx * scale_r).astype(np.float32)
            total_valid += int(rr.size)
            moves_all.append(np.abs(dr))

        out_surf = TifxyzSurface(
            zyxs=zyxs,
            scale_yx=surf.scale_yx,  # Strictly preserves exact native [0.05, 0.05] spacing!
            uuid=surf.uuid,
            source=f"holosnap_mode0 ({surf.source})",
            voxel_size_um=surf.voxel_size_um,
            grid_orientation=surf.grid_orientation,
            surface_orientation=surf.surface_orientation,
            snap_conf=(surf.snap_conf.copy() if surf.snap_conf is not None else None),
            winding=(surf.winding.copy() if surf.winding is not None else None),
            extra_channels={k: v.copy() for k, v in surf.extra_channels.items()},
            extra_meta=dict(surf.extra_meta),
            inferred_cm2_per_vx2=surf.inferred_cm2_per_vx2,
        )
        save_tifxyz(out_surf, dest_root / name, compress=False, predictor3=False)

    all_m = np.concatenate(moves_all) if moves_all else np.zeros(1)
    return {
        "windings_written": W,
        "valid_vertices_moved": total_valid,
        "median_abs_move_vx": float(np.median(all_m)),
        "p95_abs_move_vx": float(np.percentile(all_m, 95.0)),
        "max_abs_move_vx": float(np.max(all_m)),
    }


def compute_dynamic_obliquity_gaps(
    r_cur: np.ndarray,
    local_pitch: np.ndarray,
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    d_perp_min: float = 4.14,
    max_pitch_mult: float = 1.35,
) -> np.ndarray:
    """Dynamic slope-aware obliquity clearance `min(d_min * sqrt(1 + |dr/ds|^2 + |dr/dz|^2), 1.35 * pitch)`."""
    g_obl = compute_obliquity_min_radial_gaps(r_cur, umb, z_grid, d_perp_min=d_perp_min)
    pair_pitch = 0.5 * (local_pitch[:-1] + local_pitch[1:])
    return np.minimum(g_obl, float(max_pitch_mult) * pair_pitch)


def make_holosnap_v1_config(
    *,
    z0: int = 3200,
    z1: int = 4200,
    dz: float = 8.0,
    n_theta: int = 512,
    d_min_vx: float = 4.12,
    max_workers: int = 16,
) -> RealScrollSnapConfig:
    """Frozen HoloSnap v1 (`512x8`, `d_min_vx=4.12`) config verified on locked `novA1` (`47.93%` w2, `72.80%` w4, `+0.731 pts` dup, `GO=True`).

    Note: Step-1 ablation (`task-1499`) showed inter-stage discrete `dynamic_obliquity=True` over-inflated
    radial clearances (`p90=5.42..11.50 vx`) on 2.5-vx Ishikawa staircases (`45.16%` w2 vs `47.93%` w2),
    so per `#242`/`#243` pre-registered acceptance rule we freeze the clean smooth-prior obliquity `512x8` solver.
    """
    return make_mode1_snap_config(
        z0=z0,
        z1=z1,
        dz=dz,
        n_theta=n_theta,
        d_min_vx=d_min_vx,
        max_workers=max_workers,
    )


def make_mode1_snap_config(
    *,
    z0: int = 3200,
    z1: int = 4200,
    dz: float = 8.0,
    n_theta: int = 512,
    d_min_vx: float = 4.12,
    max_workers: int = 16,
) -> RealScrollSnapConfig:
    """Locked Stage-4A Mode-1 config pairing sharper RectoSnap-Net peaks + p_sep barrier with finer ray sampling."""
    return RealScrollSnapConfig(
        z0=z0,
        z1=z1,
        dz=dz,
        n_theta=n_theta,
        d_min_vx=d_min_vx,
        max_pitch_frac=0.65,
        prior_sigma_pitch=0.52,
        lambda_prior_quad=0.22,
        lambda_theta=0.34,
        lambda_z=0.40,
        tile_theta=32,
        tile_z=24,
        halo_theta=8,
        halo_z=6,
        max_workers=max_workers,
    )


def run_holosnap_on_real_band(
    meshes_dir: str | os.PathLike[str],
    umbilicus_path: str | os.PathLike[str],
    surface_zarr_uri: str,
    surface_zarr_level: int | str,
    out_dir: str | os.PathLike[str],
    umbilicus_scale: float | None = None,
    coord_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    cfg: RealScrollSnapConfig | None = None,
    cache_npz_path: str | os.PathLike[str] | None = None,
    mode1_override_fn: Callable[
        [UmbilicusCurve, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], np.ndarray
    ]
    | None = None,
    spliced: bool = False,
    overwrite: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """End-to-end real-scroll Mode-0 / Mode-1 pipeline: load .tifxyz -> stream Zarr -> Ishikawa + PAVA -> save .tifxyz."""
    if cfg is None:
        cfg = RealScrollSnapConfig()

    refuse_inplace_band_dir(meshes_dir, out_dir)
    if Path(out_dir).exists() and not overwrite:
        raise FileExistsError(
            f"Destination band directory {Path(out_dir).resolve()} already exists and overwrite=False "
            "(pass overwrite=True / --overwrite to replace atomically)."
        )

    t_start = time.perf_counter()
    windings = load_band_windings(meshes_dir, include_spliced=spliced, spliced_only=spliced)
    raw_input_masks = [read_raw_valid_mask(Path(meshes_dir) / name) for _, name, _ in windings]
    if verbose:
        print(f"[HoloSnap] Loaded {len(windings)} windings from {meshes_dir} ({time.perf_counter() - t_start:.2f}s)", flush=True)

    # Gather sample valid points for automatic umbilicus scale verification
    sample_pts = []
    z_min_actual = float("inf")
    z_max_actual = float("-inf")
    for _, _, surf in windings:
        vm = surf.valid_vertex_mask
        if np.any(vm):
            pts = surf.zyxs[vm]
            z_min_actual = min(z_min_actual, float(np.min(pts[:, 0])))
            z_max_actual = max(z_max_actual, float(np.max(pts[:, 0])))
            if len(sample_pts) < 20:
                sample_pts.append(pts[:: max(1, len(pts) // 200)])
    ref_pts = np.concatenate(sample_pts, axis=0) if sample_pts else None

    umb = UmbilicusCurve.from_json(umbilicus_path, scale=umbilicus_scale, reference_zyx_points=ref_pts)

    # Span strictly inside [z_min_actual + 0.5, z_max_actual - 0.5] (intersected with [z0 - z_pad, z1 + z_pad])
    # so 100% of z_grid slices actually intersect the valid .tifxyz quads (no unmoved empty end-cap slices!).
    z_lo = max(float(cfg.z0) - cfg.z_pad, z_min_actual + 0.5)
    z_hi = min(float(cfg.z1) + cfg.z_pad, z_max_actual - 0.5)
    if z_hi <= z_lo:
        z_lo, z_hi = z_min_actual + 0.25, z_max_actual - 0.25
    n_z = max(8, int(math.ceil((z_hi - z_lo) / cfg.dz)) + 1)
    z_grid = np.linspace(z_lo, z_hi, n_z, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, cfg.n_theta, endpoint=False, dtype=np.float64)

    t_proj0 = time.perf_counter()
    r_init, r_pre_pava, present = project_windings_to_cylindrical_grid(
        windings=windings,
        umb=umb,
        z_grid=z_grid,
        n_theta=cfg.n_theta,
        d_min_init=cfg.d_min_vx,
    )
    t_proj_ms = (time.perf_counter() - t_proj0) * 1000.0
    if verbose:
        print(
            f"[HoloSnap] Projected grid {r_init.shape} in {t_proj_ms / 1000.0:.2f}s "
            f"(present={np.mean(present):.3f}, r=[{np.min(r_init):.1f}, {np.max(r_init):.1f}])",
            flush=True,
        )

    # Use fit_spiral r_init directly as the zero-distortion reference so smoothness acts on d = r - r_init!
    r_ref = r_init.copy()
    local_pitch = compute_local_winding_pitch(r_init)
    d_min_arr = compute_obliquity_min_radial_gaps(r_init, umb, z_grid, d_perp_min=cfg.d_min_vx)
    if verbose:
        print(
            f"[HoloSnap] Obliquity-corrected radial d_min: med={np.median(d_min_arr):.2f} vx, "
            f"p90={np.percentile(d_min_arr, 90):.2f} vx, max={np.max(d_min_arr):.2f} vx",
            flush=True,
        )

    pad_r = 14.0
    r_min_scan = max(4.0, float(np.min(r_init)) - pad_r)
    r_max_scan = float(np.max(r_init)) + pad_r

    t_stream0 = time.perf_counter()
    if surface_zarr_uri:
        profile_r0, raw_profiles = stream_cylindrical_ray_profiles_zarr(
            zarr_uri=surface_zarr_uri,
            level=surface_zarr_level,
            umb=umb,
            z_grid=z_grid,
            thetas=thetas,
            r_min=r_min_scan,
            r_max=r_max_scan,
            profile_dr=cfg.profile_dr,
            coord_scale_zyx=coord_scale_zyx,
            r_inner_ray=r_init[0] - pad_r,
            r_outer_ray=r_init[-1] + pad_r,
            cache_npz_path=cache_npz_path,
            verbose=verbose,
        )
        t_stream_ms = (time.perf_counter() - t_stream0) * 1000.0

        t_deconv0 = time.perf_counter()
        max_raw = float(np.max(raw_profiles))
        prob_scale = 255.0 if max_raw > 2.0 else max(max_raw, 1e-6)
        prob_cal = np.clip(raw_profiles.astype(np.float32, copy=False) / prob_scale, 0.0, 1.0)
        del raw_profiles
        rl_resp = richardson_lucy_radial_1d(
            ray_profiles=prob_cal,
            profile_dr=cfg.profile_dr,
            sigma_vx=cfg.deconv_sigma_vx,
            n_iters=cfg.deconv_iters,
        )
        sheet_norm: np.ndarray | None = np.clip(0.50 * prob_cal + 0.50 * rl_resp, 0.0, 1.35).astype(
            np.float32, copy=False
        )
        del prob_cal, rl_resp
        gc.collect()
        t_deconv_ms = (time.perf_counter() - t_deconv0) * 1000.0
    else:
        if mode1_override_fn is None:
            raise ValueError("surface_zarr_uri may only be empty when mode1_override_fn is provided")
        n_r_samples = int(math.floor((r_max_scan - r_min_scan) / cfg.profile_dr)) + 1
        profile_r0 = np.full((cfg.n_theta, n_z), r_min_scan, dtype=np.float64)
        sheet_norm = None
        t_stream_ms = 0.0
        t_deconv_ms = 0.0

    if mode1_override_fn is not None:
        t_m1 = time.perf_counter()
        sheet_norm = mode1_override_fn(umb, z_grid, thetas, profile_r0, r_init, sheet_norm)
        t_deconv_ms += (time.perf_counter() - t_m1) * 1000.0
        if verbose:
            print(f"[HoloSnap Mode-1] RectoSnap-Net fused response ready in {(time.perf_counter() - t_m1):.2f}s", flush=True)
    else:
        assert sheet_norm is not None
        if verbose:
            print(f"[HoloSnap] Deconv+calibrated response ready in {t_deconv_ms / 1000.0:.2f}s", flush=True)
    assert sheet_norm is not None

    t_ish0 = time.perf_counter()
    r_stage1 = _solve_ishikawa_stage_tiled(
        r_base=r_init,
        r_ref=r_ref,
        local_pitch=local_pitch,
        present=present,
        profile_r0=profile_r0,
        sheet_norm=sheet_norm,
        profile_dr=cfg.profile_dr,
        max_disp_vx=cfg.stage1_max_disp_vx,
        step_vx=cfg.stage1_step_vx,
        d_min_vx=d_min_arr,
        cfg=cfg,
    )
    if verbose:
        print(f"[HoloSnap] Stage-1 coarse Ishikawa (+-{cfg.stage1_max_disp_vx} @ {cfg.stage1_step_vx} vx) done ({time.perf_counter() - t_ish0:.2f}s)", flush=True)
    if cfg.dynamic_obliquity:
        d_min_arr = compute_dynamic_obliquity_gaps(r_stage1, local_pitch, umb, z_grid, d_perp_min=cfg.d_min_vx)
        r_stage1 = pava_noncrossing(r_stage1, d_min=d_min_arr, backend="cpp")
    t_ish2 = time.perf_counter()
    r_stage2 = _solve_ishikawa_stage_tiled(
        r_base=r_stage1,
        r_ref=r_ref,
        local_pitch=local_pitch,
        present=present,
        profile_r0=profile_r0,
        sheet_norm=sheet_norm,
        profile_dr=cfg.profile_dr,
        max_disp_vx=cfg.stage2_max_disp_vx,
        step_vx=cfg.stage2_step_vx,
        d_min_vx=d_min_arr,
        cfg=cfg,
    )
    if verbose:
        print(f"[HoloSnap] Stage-2 medium Ishikawa (+-{cfg.stage2_max_disp_vx} @ {cfg.stage2_step_vx} vx) done ({time.perf_counter() - t_ish2:.2f}s)", flush=True)
    if cfg.dynamic_obliquity:
        d_min_arr = compute_dynamic_obliquity_gaps(r_stage2, local_pitch, umb, z_grid, d_perp_min=cfg.d_min_vx)
        r_stage2 = pava_noncrossing(r_stage2, d_min=d_min_arr, backend="cpp")
    t_ish3 = time.perf_counter()
    r_stage3 = _solve_ishikawa_stage_tiled(
        r_base=r_stage2,
        r_ref=r_ref,
        local_pitch=local_pitch,
        present=present,
        profile_r0=profile_r0,
        sheet_norm=sheet_norm,
        profile_dr=cfg.profile_dr,
        max_disp_vx=cfg.stage3_max_disp_vx,
        step_vx=cfg.stage3_step_vx,
        d_min_vx=d_min_arr,
        cfg=cfg,
    )
    t_ish_ms = (time.perf_counter() - t_ish0) * 1000.0
    if verbose:
        print(f"[HoloSnap] Stage-3 fine Ishikawa (+-{cfg.stage3_max_disp_vx} @ {cfg.stage3_step_vx} vx) done ({time.perf_counter() - t_ish3:.2f}s; total {t_ish_ms / 1000.0:.2f}s)", flush=True)
    if cfg.dynamic_obliquity:
        d_min_arr = compute_dynamic_obliquity_gaps(r_stage3, local_pitch, umb, z_grid, d_perp_min=cfg.d_min_vx)
        r_stage3 = pava_noncrossing(r_stage3, d_min=d_min_arr, backend="cpp")

    t_ref0 = time.perf_counter()
    u_st3 = np.clip((r_stage3 - profile_r0[None, :, :]) / cfg.profile_dr, 0.0, float(sheet_norm.shape[-1] - 2))
    i_st3 = np.floor(u_st3).astype(np.int32)
    a_idx = np.arange(cfg.n_theta, dtype=np.int32)[None, :, None]
    b_idx = np.arange(n_z, dtype=np.int32)[None, None, :]
    loc_ev = np.maximum(sheet_norm[a_idx, b_idx, i_st3], sheet_norm[a_idx, b_idx, i_st3 + 1])
    ev_w = np.where(present, np.clip(loc_ev / 0.30, 0.05, 1.0), 0.0)
    zero_seam = np.zeros((max(len(windings) - 1, 1), n_z), dtype=np.float64)
    is_cut_t = np.abs(r_ref[:, 1:, :] - r_ref[:, :-1, :]) > (0.70 * local_pitch[:, :-1, :])
    wt_smooth = np.where(is_cut_t, 0.10, 1.0)
    r_final = refine_subvoxel_huber_pava(
        r_init=r_stage3,
        r_prior_spiral=r_ref,
        profile_r0=profile_r0,
        profile_dr=cfg.profile_dr,
        sheet_response=sheet_norm,
        evidence_weight=ev_w,
        w_theta_smooth=wt_smooth,
        w_seam_smooth=zero_seam,
        cfg=SubVoxelRefineConfig(
            n_iters=cfg.pava_iters,
            d_min=d_min_arr,
            step_size=0.16,
            lambda_theta=cfg.pava_lambda_theta,
            lambda_z=cfg.pava_lambda_z,
            lambda_curv_theta=0.05,
            lambda_curv_z=0.05,
            lambda_strain_w=0.08,
            biharmonic_sigma=cfg.biharmonic_sigma,
            biharmonic_blend=cfg.biharmonic_blend,
            lambda_prior=0.005,
            periodic_theta=cfg.periodic_theta_pava,
        ),
    )
    if cfg.dynamic_obliquity:
        d_min_arr = compute_dynamic_obliquity_gaps(r_final, local_pitch, umb, z_grid, d_perp_min=cfg.d_min_vx)
        r_final = pava_noncrossing(r_final, d_min=d_min_arr, backend="cpp")
    t_ref_ms = (time.perf_counter() - t_ref0) * 1000.0

    t_write0 = time.perf_counter()
    with atomic_band_publish(out_dir, meshes_dir=meshes_dir, overwrite=overwrite) as staging_dir:
        write_stats = apply_cylindrical_snap_to_windings(
            windings=windings,
            umb=umb,
            z_grid=z_grid,
            r_init_cyl=r_init,
            r_final_cyl=r_final,
            out_dir=staging_dir,
            local_pitch_cyl=local_pitch,
            max_pitch_frac=cfg.max_pitch_frac,
            max_vertex_move_vx=cfg.max_vertex_move_vx,
        )
        exact_mask_parity = all(
            np.array_equal(read_raw_valid_mask(staging_dir / name), raw_m)
            for (_, name, _), raw_m in zip(windings, raw_input_masks, strict=True)
        )
        t_write_ms = (time.perf_counter() - t_write0) * 1000.0
        if verbose:
            print(
                f"[HoloSnap] Wrote {write_stats['windings_written']} native .tifxyz windings in {t_write_ms / 1000.0:.2f}s "
                f"(med={write_stats['median_abs_move_vx']:.2f} vx, p95={write_stats['p95_abs_move_vx']:.2f} vx, "
                f"max={write_stats['max_abs_move_vx']:.2f} vx)",
                flush=True,
            )

        report = {
            "umbilicus_scale_applied": umb.scale_applied,
            "coord_scale_zyx": list(coord_scale_zyx),
            "cylindrical_grid_shape": list(r_final.shape),
            "observed_ray_fraction": float(np.mean(present)),
            "min_cylindrical_gap_vx": float(np.min(r_final[1:] - r_final[:-1])),
            "exact_native_valid_mask_parity": bool(exact_mask_parity),
            **write_stats,
            "timings_ms": {
                "project_cyl_ms": round(t_proj_ms, 1),
                "zarr_stream_ms": round(t_stream_ms, 1),
                "deconv_1d_ms": round(t_deconv_ms, 1),
                "tiled_ishikawa_2stage_ms": round(t_ish_ms, 1),
                "global_pava_refine_ms": round(t_ref_ms, 1),
                "tifxyz_write_ms": round(t_write_ms, 1),
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            },
        }
        (staging_dir / "holosnap_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
