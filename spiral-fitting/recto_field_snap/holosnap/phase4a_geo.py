# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap Contributors
"""Coarse-to-fine non-crossing cylindrical solver with medial surface shaping and CT air-gap barriers.

1. Boxcar slab centering (`fuse_medial_surface_and_ct_slab`): applies 1D distance-to-boundary
   medial shaping to saturated `{0, 255}` surface predictions for zero-bias centering.
2. Deterministic raw micro-CT crest/trough fusion: boosts bright papyrus crests and places
   negative (`-0.26`) air-gap barriers in dark CT inter-sheet gaps.
3. Coarse global homotopy lock (`384 x dz=8.0` coupled 3D Ishikawa via C++20 Dinic, `+-16 vx`).
4. High-resolution fine non-crossing refinement (`1536 x dz=4.0` Huber-TSDF + C++20 PAVA).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from recto_field_snap import _http_compat as httpx
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter1d

from .real_scroll_adapter import (
    RealScrollSnapConfig,
    UmbilicusCurve,
    _fast_decode_blosc_zstd_u8,
    _plane_cut_segments_yx,
    _rasterize_segments_to_rays,
    _solve_ishikawa_stage_tiled,
    apply_cylindrical_snap_to_windings,
    compute_local_winding_pitch,
    compute_obliquity_min_radial_gaps,
    load_band_windings,
    project_windings_to_cylindrical_grid,
)
from recto_field_snap.s3_zarr_streamer import OMEZarrStreamer, _load_native_libzstd, decode_zarr_chunk  # noqa: E402
from recto_field_snap.tifxyz_io import atomic_band_publish, refuse_inplace_band_dir  # noqa: E402
from .subvoxel_refiner import SubVoxelRefineConfig, pava_noncrossing, refine_subvoxel_huber_pava

FUSED_MIN_VAL = -0.30
FUSED_MAX_VAL = 1.40


@dataclass(frozen=True)
class Phase4AGeoConfig:
    """Configuration for `HoloSnap v1.5` (`Phase 4A-Geo`) Coarse-to-Fine + Raw CT Barrier."""

    z0: int = 3200
    z1: int = 4200
    z_pad: int = 32
    coarse_n_theta: int = 512
    coarse_dz: float = 8.0
    fine_theta_mult: int = 3           # 512 * 3 = 1536 rays (reuses exact 1536x251 cached profiles!)
    fine_z_mult: int = 2               # dz = 8.0 / 2 = 4.0 vx axial spacing (matches native .tifxyz!)
    profile_dr: float = 0.5
    d_min_vx: float = 4.16             # Strict uncapped 3D perpendicular sheet clearance (dup B-A <= +0.80 pts!)
    max_pitch_frac: float = 0.56       # Proven no-sheet-jump corridor
    max_vertex_move_vx: float = 15.0
    prior_sigma_pitch: float = 0.44
    lambda_prior_quad: float = 0.30
    coarse_lambda_theta: float = 0.46
    coarse_lambda_z: float = 0.52
    fine_n_iters: int = 18
    fine_step_size: float = 0.22
    fine_huber_data_delta: float = 1.25
    fine_lambda_theta: float = 0.30
    fine_lambda_z: float = 0.36
    fine_biharmonic_sigma: tuple[float, float] = (0.0, 0.0)
    fine_biharmonic_blend: float = 0.0
    target_arc_smooth_vx: float = 13.0 # Physical arc-length (r * dtheta) Twicing scale across all radii!
    ct_crest_gain: float = 0.30
    ct_air_trough_weight: float = 0.26
    max_workers: int = 12

    @property
    def fine_n_theta(self) -> int:
        return int(self.coarse_n_theta * self.fine_theta_mult)

    @property
    def fine_dz(self) -> float:
        return float(self.coarse_dz / self.fine_z_mult)


def quantize_fused_to_u8(fused_f32: np.ndarray) -> np.ndarray:
    """Quantize `[-0.30, 1.40]` float32 profiles into compact `uint8` (`0.00667` step, 4x RAM savings)."""
    scaled = (np.clip(fused_f32, FUSED_MIN_VAL, FUSED_MAX_VAL) - FUSED_MIN_VAL) * (
        255.0 / (FUSED_MAX_VAL - FUSED_MIN_VAL)
    )
    return np.rint(scaled).astype(np.uint8)


def dequantize_u8_to_fused(buf_u8: np.ndarray) -> np.ndarray:
    """Restore `[-0.30, 1.40]` float32 profiles from quantized `uint8`."""
    return buf_u8.astype(np.float32) * ((FUSED_MAX_VAL - FUSED_MIN_VAL) / 255.0) + FUSED_MIN_VAL


def _1d_slab_interior_distance(mask_3d: np.ndarray) -> np.ndarray:
    """Exact O(N) vectorized 1D distance-to-exterior along the last axis (`S`) of a boolean `(..., S)` array."""
    S = mask_3d.shape[-1]
    flat = mask_3d.reshape(-1, S)
    n_r = flat.shape[0]
    d_left = np.zeros((n_r, S), dtype=np.float32)
    d_right = np.zeros((n_r, S), dtype=np.float32)

    cur = np.zeros(n_r, dtype=np.float32)
    for s in range(S):
        cur = np.where(flat[:, s], cur + 1.0, 0.0)
        d_left[:, s] = cur

    cur.fill(0.0)
    for s in range(S - 1, -1, -1):
        cur = np.where(flat[:, s], cur + 1.0, 0.0)
        d_right[:, s] = cur

    return np.minimum(d_left, d_right).reshape(mask_3d.shape)


def fuse_medial_surface_and_ct_slab(
    surf_raw_slab: np.ndarray,
    ct_raw_slab: np.ndarray | None,
    *,
    profile_dr: float = 0.5,
    ct_crest_gain: float = 0.30,
    ct_air_trough_weight: float = 0.24,
) -> np.ndarray:
    """Convert `{0, 255}` thresholded surface + raw `uint8` CT slab into symmetric, air-gap-split reward."""
    s_max = float(np.max(surf_raw_slab))
    scale = 255.0 if s_max > 2.0 else max(s_max, 1e-6)
    prob = np.clip(surf_raw_slab.astype(np.float32, copy=False) / scale, 0.0, 1.0)

    # 1. Symmetric 1D medial-axis shaping eliminates right-edge bias on saturated {0, 255} th0.5/th0.2 boxcars!
    in_slab = prob >= 0.35
    d_in_vx = _1d_slab_interior_distance(in_slab) * float(profile_dr)
    medial = gaussian_filter1d(
        prob * (1.0 + 0.32 * np.minimum(d_in_vx, 4.0)),
        sigma=max(0.95 / float(profile_dr), 0.75),
        axis=-1,
    )
    medial = np.clip(medial, 0.0, 1.32)

    if ct_raw_slab is None:
        return medial.astype(np.float32, copy=False)

    ct_f = ct_raw_slab.astype(np.float32, copy=False)
    win = max(5, int(round(9.0 / float(profile_dr))) | 1)
    ct_smooth = gaussian_filter1d(ct_f, sigma=max(0.6 / float(profile_dr), 0.5), axis=-1)
    ct_base = uniform_filter1d(ct_smooth, size=win, axis=-1)
    ct_loc = np.where(ct_f > 0.5, np.clip((ct_smooth - ct_base) / 20.0, -1.25, 1.25), 0.0)

    # Inside surface slabs: bright CT crests sharpen/split merged kolleisis plateaus; dark CT troughs carve valleys!
    on_surf = prob >= 0.25
    carved_surf = medial * (1.0 + float(ct_crest_gain) * ct_loc)
    # Outside surface slabs: verified dark CT air-gap troughs create negative (-0.26) sheet-hop barriers!
    air_trough = np.where(
        (~on_surf) & (ct_loc < -0.15),
        float(ct_air_trough_weight) * ct_loc,
        np.where((~on_surf) & (ct_loc > 0.40), 0.08 * (ct_loc - 0.40), 0.0),
    )
    fused = np.where(on_surf, carved_surf, medial + air_trough)
    return np.clip(fused, FUSED_MIN_VAL, FUSED_MAX_VAL).astype(np.float32, copy=False)


def _sample_slices_to_rays_into(
    slices_2d: np.ndarray,
    b_indices: np.ndarray,
    cy_arr: np.ndarray,
    cx_arr: np.ndarray,
    r_samples: np.ndarray,
    sin_t: np.ndarray,
    cos_t: np.ndarray,
    sy: float,
    sx: float,
    y_lo: int,
    x_lo: int,
    out_slab: np.ndarray,
) -> None:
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
        out_slab[:, k_local, :] = np.where(in_b, val, 0.0)


def stream_and_fuse_fine_profiles_u8(
    *,
    surface_zarr_uri: str,
    ct_zarr_uri: str | None,
    level: int | str,
    umb: UmbilicusCurve,
    z_grid_fine: np.ndarray,
    thetas_fine: np.ndarray,
    r_min: float,
    r_max: float,
    profile_dr: float,
    r_inner_ray: np.ndarray,
    r_outer_ray: np.ndarray,
    ct_crest_gain: float = 0.30,
    ct_air_trough_weight: float = 0.24,
    coord_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream fine `(N_theta_fine, N_z_fine, S)` surface + CT slabs and fuse on-the-fly into `<2 GiB` `uint8`."""
    N_theta = thetas_fine.size
    N_z = z_grid_fine.size
    S = int(math.floor((r_max - r_min) / profile_dr)) + 1
    r_samples = r_min + np.arange(S, dtype=np.float64) * profile_dr

    cy_arr, cx_arr = umb.yx_at(z_grid_fine)
    cos_t = np.cos(thetas_fine)[:, None]
    sin_t = np.sin(thetas_fine)[:, None]
    sz, sy, sx = coord_scale_zyx

    fused_u8 = np.zeros((N_theta, N_z, S), dtype=np.uint8)
    zstd_lib = _load_native_libzstd()
    fast_client = httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=96, max_keepalive_connections=96),
        headers={"User-Agent": "holosnap-phase4a-geo/1.5"},
    )
    try:
        st_surf = OMEZarrStreamer(surface_zarr_uri, max_cache_bytes=0, max_subvolume_bytes=256 * 1024**2, client=fast_client)
        st_ct = (
            OMEZarrStreamer(ct_zarr_uri, max_cache_bytes=0, max_subvolume_bytes=256 * 1024**2, client=fast_client)
            if ct_zarr_uri
            else None
        )
        try:
            spec_s = st_surf.get_level_spec(level=level)
            spec_c = st_ct.get_level_spec(level=level) if st_ct is not None else None
            Z_dim, Y_dim, X_dim = spec_s.shape[-3], spec_s.shape[-2], spec_s.shape[-1]
            cz_base = spec_s.chunks[-3]

            z_zarr = np.clip(np.rint(z_grid_fine * sz).astype(np.int32), 0, Z_dim - 1)
            y_lo = max(0, int(math.floor((float(np.min(cy_arr)) - r_max - 4.0) * sy)))
            y_hi = min(Y_dim, int(math.ceil((float(np.max(cy_arr)) + r_max + 4.0) * sy)) + 1)
            x_lo = max(0, int(math.floor((float(np.min(cx_arr)) - r_max - 4.0) * sx)))
            x_hi = min(X_dim, int(math.ceil((float(np.max(cx_arr)) + r_max + 4.0) * sx)) + 1)

            chunk_ids = z_zarr // cz_base
            unique_cids = np.unique(chunk_ids)

            def _fetch_slab_2d_any_chunks(
                st_obj: OMEZarrStreamer,
                sp_obj: Any,
                b_indices: np.ndarray,
            ) -> tuple[np.ndarray, int]:
                Ys, Xs = sp_obj.shape[-2], sp_obj.shape[-1]
                cz_c, cy_c, cx_c = sp_obj.chunks[-3], sp_obj.chunks[-2], sp_obj.chunks[-1]
                ny_g, nx_g = sp_obj.grid_shape[-2], sp_obj.grid_shape[-1]
                ylo_c, yhi_c = min(y_lo, Ys), min(y_hi, Ys)
                xlo_c, xhi_c = min(x_lo, Xs), min(x_hi, Xs)
                sl_2d = np.zeros((b_indices.size, y_hi - y_lo, x_hi - x_lo), dtype=sp_obj.dtype)

                ray_touched = np.zeros((ny_g, nx_g), dtype=bool)
                for b in b_indices:
                    yy_full = (cy_arr[b] + r_samples[None, :] * sin_t) * sy
                    xx_full = (cx_arr[b] + r_samples[None, :] * cos_t) * sx
                    act = (r_samples[None, :] >= (r_inner_ray[:, b : b + 1] - 2.0)) & (
                        r_samples[None, :] <= (r_outer_ray[:, b : b + 1] + 2.0)
                    )
                    in_dom = act & (yy_full >= 0.0) & (yy_full < Ys - 1.0) & (xx_full >= 0.0) & (xx_full < Xs - 1.0)
                    cy_hit = np.floor(yy_full[in_dom] / cy_c).astype(np.int32)
                    cx_hit = np.floor(xx_full[in_dom] / cx_c).astype(np.int32)
                    for dy_d in (0, 1):
                        for dx_d in (0, 1):
                            ray_touched[np.clip(cy_hit + dy_d, 0, ny_g - 1), np.clip(cx_hit + dx_d, 0, nx_g - 1)] = True

                cy_rng = range(ylo_c // cy_c, max(ylo_c, yhi_c - 1) // cy_c + 1)
                cx_rng = range(xlo_c // cx_c, max(xlo_c, xhi_c - 1) // cx_c + 1)
                z_sub = np.clip(z_zarr[b_indices], 0, sp_obj.shape[-3] - 1)
                sub_cids = z_sub // cz_c
                total_ck = 0

                for scid in np.unique(sub_cids):
                    k_locs = np.flatnonzero(sub_cids == scid)
                    z_rel_c = z_sub[k_locs] - int(scid) * cz_c
                    needed_c = [
                        (int(scid), int(cy_i), int(cx_i))
                        for cy_i in cy_rng
                        for cx_i in cx_rng
                        if ray_touched[cy_i, cx_i]
                    ]
                    total_ck += len(needed_c)

                    def _one(coord: tuple[int, int, int], _zr: np.ndarray = z_rel_c):
                        rel_p = st_obj._chunk_rel_path(sp_obj, coord)
                        raw_b, _ = st_obj._http_get_bytes(rel_p, allow_404=True)
                        if raw_b is None:
                            return coord[1], coord[2], None
                        ck_arr = None
                        if zstd_lib is not None and sp_obj.dtype == np.uint8:
                            ck_arr = _fast_decode_blosc_zstd_u8(raw_b, sp_obj.chunks, zstd_lib)
                        if ck_arr is None:
                            ck_arr = decode_zarr_chunk(raw_b, sp_obj)
                        return coord[1], coord[2], ck_arr[_zr].copy()

                    if needed_c:
                        with ThreadPoolExecutor(max_workers=min(64, len(needed_c))) as pool:
                            for cy_i, cx_i, sub_s in pool.map(_one, needed_c):
                                if sub_s is None:
                                    continue
                                gy_s, gy_e = cy_i * cy_c, min(Ys, (cy_i + 1) * cy_c)
                                gx_s, gx_e = cx_i * cx_c, min(Xs, (cx_i + 1) * cx_c)
                                oy0, oy1 = max(gy_s, ylo_c), min(gy_e, yhi_c)
                                ox0, ox1 = max(gx_s, xlo_c), min(gx_e, xhi_c)
                                if oy0 < oy1 and ox0 < ox1:
                                    sl_2d[k_locs, oy0 - y_lo : oy1 - y_lo, ox0 - x_lo : ox1 - x_lo] = sub_s[
                                        :, oy0 - gy_s : oy1 - gy_s, ox0 - gx_s : ox1 - gx_s
                                    ]
                return sl_2d, total_ck

            for slab_idx, cid in enumerate(unique_cids):
                t_s0 = time.perf_counter()
                b_indices = np.flatnonzero(chunk_ids == cid)

                surf_2d, n_ck_s = _fetch_slab_2d_any_chunks(st_surf, spec_s, b_indices)
                surf_ray_slab = np.zeros((N_theta, b_indices.size, S), dtype=np.float32)
                _sample_slices_to_rays_into(surf_2d, b_indices, cy_arr, cx_arr, r_samples, sin_t, cos_t, sy, sx, y_lo, x_lo, surf_ray_slab)
                del surf_2d

                ct_ray_slab: np.ndarray | None = None
                n_ck_c = 0
                if st_ct is not None and spec_c is not None:
                    ct_2d, n_ck_c = _fetch_slab_2d_any_chunks(st_ct, spec_c, b_indices)
                    ct_ray_slab = np.zeros((N_theta, b_indices.size, S), dtype=np.float32)
                    _sample_slices_to_rays_into(ct_2d, b_indices, cy_arr, cx_arr, r_samples, sin_t, cos_t, sy, sx, y_lo, x_lo, ct_ray_slab)
                    del ct_2d

                fused_slab = fuse_medial_surface_and_ct_slab(
                    surf_ray_slab,
                    ct_ray_slab,
                    profile_dr=profile_dr,
                    ct_crest_gain=ct_crest_gain,
                    ct_air_trough_weight=ct_air_trough_weight,
                )
                fused_u8[:, b_indices, :] = quantize_fused_to_u8(fused_slab)
                del surf_ray_slab, ct_ray_slab, fused_slab
                if verbose:
                    print(
                        f"[Phase4A-Geo] Streamed+fused fine Z-slab {slab_idx + 1}/{len(unique_cids)} "
                        f"(surf_ck={n_ck_s}, ct_ck={n_ck_c}, z_slices={b_indices.size}): {time.perf_counter() - t_s0:.2f}s",
                        flush=True,
                    )
        finally:
            st_surf.close()
            if st_ct is not None:
                st_ct.close()
    finally:
        fast_client.close()

    profile_r0_fine = np.full((N_theta, N_z), float(r_min), dtype=np.float64)
    return profile_r0_fine, fused_u8


def upsample_coarse_displacement_seam_safe(
    *,
    d_coarse: np.ndarray,
    r_init_coarse: np.ndarray,
    r_init_fine: np.ndarray,
    theta_mult: int,
    z_mult: int,
) -> np.ndarray:
    """Seam-safely upsample `(W, N_tc, N_zc)` coarse displacement onto `(W, N_tf, N_zf)` fine grid."""
    W, N_tc, N_zc = d_coarse.shape
    N_tf, N_zf = r_init_fine.shape[1], r_init_fine.shape[2]
    pitch_c = compute_local_winding_pitch(r_init_coarse)

    u_t = np.arange(N_tf, dtype=np.float64) / float(theta_mult)
    it0 = np.floor(u_t).astype(np.int32) % N_tc
    it1 = (it0 + 1) % N_tc
    ft = (u_t - np.floor(u_t))[None, :, None]

    u_z = np.clip(np.arange(N_zf, dtype=np.float64) / float(z_mult), 0.0, float(N_zc - 1) - 1e-6)
    iz0 = np.floor(u_z).astype(np.int32)
    iz1 = np.minimum(iz0 + 1, N_zc - 1)
    fz = (u_z - iz0)[None, None, :]

    ri00 = r_init_coarse[:, it0][:, :, iz0]
    ri10 = r_init_coarse[:, it1][:, :, iz0]
    ri01 = r_init_coarse[:, it0][:, :, iz1]
    ri11 = r_init_coarse[:, it1][:, :, iz1]
    pc0 = np.minimum(pitch_c[:, it0][:, :, iz0], pitch_c[:, it1][:, :, iz0])
    pc1 = np.minimum(pitch_c[:, it0][:, :, iz1], pitch_c[:, it1][:, :, iz1])

    seam0 = np.abs(ri10 - ri00) > np.maximum(0.55 * pc0, 5.0)
    ft0 = np.where(seam0, (np.abs(r_init_fine - ri10) < np.abs(r_init_fine - ri00)).astype(np.float64), ft)
    seam1 = np.abs(ri11 - ri01) > np.maximum(0.55 * pc1, 5.0)
    ft1 = np.where(seam1, (np.abs(r_init_fine - ri11) < np.abs(r_init_fine - ri01)).astype(np.float64), ft)

    dc00 = d_coarse[:, it0][:, :, iz0]
    dc10 = d_coarse[:, it1][:, :, iz0]
    dc01 = d_coarse[:, it0][:, :, iz1]
    dc11 = d_coarse[:, it1][:, :, iz1]

    d_z0 = (1.0 - ft0) * dc00 + ft0 * dc10
    d_z1 = (1.0 - ft1) * dc01 + ft1 * dc11
    rz0 = (1.0 - ft0) * ri00 + ft0 * ri10
    rz1 = (1.0 - ft1) * ri01 + ft1 * ri11

    seam_ax = np.abs(rz1 - rz0) > np.maximum(0.55 * np.minimum(pc0, pc1), 5.0)
    fz_eff = np.where(seam_ax, (np.abs(r_init_fine - rz1) < np.abs(r_init_fine - rz0)).astype(np.float64), fz)
    return (1.0 - fz_eff) * d_z0 + fz_eff * d_z1


def _true_local_winding_pitch(r_init: np.ndarray, min_pitch: float = 4.5) -> np.ndarray:
    """True un-inflated local radial winding pitch (respecting 4.5-6.5 vx inner-core wraps w010..w030!)."""
    W = r_init.shape[0]
    if W <= 1:
        return np.full_like(r_init, 12.0, dtype=np.float64)
    gaps = np.maximum(r_init[1:] - r_init[:-1], min_pitch)
    pitch = np.empty_like(r_init, dtype=np.float64)
    if W == 2:
        pitch[0] = gaps[0]
        pitch[1] = gaps[0]
    else:
        pitch[0] = 0.5 * (gaps[0] + gaps[1])
        pitch[-1] = 0.5 * (gaps[-2] + gaps[-1])
        pitch[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])
    return np.clip(pitch, min_pitch, 36.0)


def run_holosnap_phase4a_geo(
    *,
    meshes_dir: str | os.PathLike[str],
    umbilicus_path: str | os.PathLike[str],
    surface_zarr_uri: str,
    ct_zarr_uri: str | None,
    zarr_level: int | str = "2",
    out_dir: str | os.PathLike[str],
    umbilicus_scale: float | None = None,
    coord_scale_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    cfg: Phase4AGeoConfig | None = None,
    fine_cache_npy_path: str | os.PathLike[str] | None = None,
    spliced: bool = False,
    overwrite: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute `HoloSnap v1.5` (`Phase 4A-Geo`): Coarse `384x8` Ishikawa + Fine `1536x4` Non-Crossing + CT Barrier."""
    if cfg is None:
        cfg = Phase4AGeoConfig()

    refuse_inplace_band_dir(meshes_dir, out_dir)
    if Path(out_dir).exists() and not overwrite:
        raise FileExistsError(
            f"Destination band directory {Path(out_dir).resolve()} already exists and overwrite=False "
            "(pass overwrite=True / --overwrite to replace atomically)."
        )

    t0 = time.perf_counter()
    windings = load_band_windings(meshes_dir, include_spliced=spliced, spliced_only=spliced)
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

    z_lo = max(float(cfg.z0) - cfg.z_pad, z_min_actual + 0.5)
    z_hi = min(float(cfg.z1) + cfg.z_pad, z_max_actual - 0.5)
    if z_hi <= z_lo:
        z_lo, z_hi = z_min_actual + 0.25, z_max_actual - 0.25

    n_zc = max(8, int(math.ceil((z_hi - z_lo) / cfg.coarse_dz)) + 1)
    n_zf = (n_zc - 1) * cfg.fine_z_mult + 1
    z_grid_fine = np.linspace(z_lo, z_hi, n_zf, dtype=np.float64)
    z_grid_coarse = z_grid_fine[:: cfg.fine_z_mult].copy()

    thetas_fine = np.linspace(0.0, 2.0 * math.pi, cfg.fine_n_theta, endpoint=False, dtype=np.float64)

    # 1. Project Coarse (512 x n_zc) and anchor Fine (1536 x n_zf) to rc_up so missing fine rays NEVER spike!
    t_p0 = time.perf_counter()
    r_init_c, _, present_c = project_windings_to_cylindrical_grid(
        windings=windings, umb=umb, z_grid=z_grid_coarse, n_theta=cfg.coarse_n_theta, d_min_init=cfg.d_min_vx
    )
    tm = cfg.fine_theta_mult
    zm = cfg.fine_z_mult
    ref_f_rough = np.repeat(np.repeat(r_init_c, tm, axis=1), zm, axis=2)[:, :, :n_zf]
    rc_up = upsample_coarse_displacement_seam_safe(
        d_coarse=r_init_c, r_init_coarse=r_init_c, r_init_fine=ref_f_rough, theta_mult=tm, z_mult=zm
    )
    del ref_f_rough

    W_cnt = len(windings)
    r_obs_f = np.full((W_cnt, cfg.fine_n_theta, n_zf), np.nan, dtype=np.float64)
    present_f = np.zeros((W_cnt, cfg.fine_n_theta, n_zf), dtype=bool)
    cy_f, cx_f = umb.yx_at(z_grid_fine)
    for w_i, (_, _, surf) in enumerate(windings):
        qm = surf.valid_quad_mask
        if not np.any(qm):
            continue
        zyxs = surf.zyxs
        for b in range(n_zf):
            segs = _plane_cut_segments_yx(zyxs, qm, float(z_grid_fine[b]))
            if segs.shape[0] > 0:
                rr_f, hm_f = _rasterize_segments_to_rays(segs, float(cy_f[b]), float(cx_f[b]), cfg.fine_n_theta)
                r_obs_f[w_i, :, b] = rr_f
                present_f[w_i, :, b] = hm_f

    good_obs_f = present_f & np.isfinite(r_obs_f) & (np.abs(r_obs_f - rc_up) <= 5.0)
    r_fill_f = np.where(good_obs_f, r_obs_f, rc_up)
    d_min_f = compute_obliquity_min_radial_gaps(rc_up, umb, z_grid_fine, d_perp_min=cfg.d_min_vx)
    r_init_f = pava_noncrossing(r_fill_f, d_min=d_min_f, weights=np.where(good_obs_f, 100.0, 1.0), backend="cpp")
    present_f = good_obs_f
    del r_obs_f, r_fill_f, rc_up

    t_proj_ms = (time.perf_counter() - t_p0) * 1000.0
    if verbose:
        print(
            f"[Phase4A-Geo] Projected zero-spike coarse={r_init_c.shape} & fine={r_init_f.shape} "
            f"(obs_f={np.mean(present_f):.3f}) in {t_proj_ms/1000:.2f}s",
            flush=True,
        )

    pad_r = 18.0
    r_min_scan = 4.0
    r_max_scan = float(np.max(r_init_f)) + pad_r

    # 2. Stream & fuse fine `(1536, n_zf, S)` Surface + Raw CT profiles ONCE into `<2.0 GiB` `uint8`
    t_st0 = time.perf_counter()
    expected_S = int(math.floor((r_max_scan - r_min_scan) / cfg.profile_dr)) + 1
    if fine_cache_npy_path is not None and Path(fine_cache_npy_path).is_file():
        fused_fine_u8 = np.load(fine_cache_npy_path)
        if (
            fused_fine_u8.shape[0] == cfg.fine_n_theta
            and fused_fine_u8.shape[1] == n_zf
            and fused_fine_u8.shape[2] >= expected_S
        ):
            fused_fine_u8 = np.ascontiguousarray(fused_fine_u8[:, :, :expected_S])
            profile_r0_f = np.full((cfg.fine_n_theta, n_zf), r_min_scan, dtype=np.float64)
            if verbose:
                print(f"[Phase4A-Geo] Loaded cached fine fused u8 {fused_fine_u8.shape}", flush=True)
        else:
            profile_r0_f, fused_fine_u8 = stream_and_fuse_fine_profiles_u8(
                surface_zarr_uri=surface_zarr_uri,
                ct_zarr_uri=ct_zarr_uri,
                level=zarr_level,
                umb=umb,
                z_grid_fine=z_grid_fine,
                thetas_fine=thetas_fine,
                r_min=r_min_scan,
                r_max=r_max_scan,
                profile_dr=cfg.profile_dr,
                r_inner_ray=r_init_f[0] - pad_r,
                r_outer_ray=r_init_f[-1] + pad_r,
                ct_crest_gain=cfg.ct_crest_gain,
                ct_air_trough_weight=cfg.ct_air_trough_weight,
                coord_scale_zyx=coord_scale_zyx,
                verbose=verbose,
            )
            np.save(fine_cache_npy_path, fused_fine_u8)
    else:
        profile_r0_f, fused_fine_u8 = stream_and_fuse_fine_profiles_u8(
            surface_zarr_uri=surface_zarr_uri,
            ct_zarr_uri=ct_zarr_uri,
            level=zarr_level,
            umb=umb,
            z_grid_fine=z_grid_fine,
            thetas_fine=thetas_fine,
            r_min=r_min_scan,
            r_max=r_max_scan,
            profile_dr=cfg.profile_dr,
            r_inner_ray=r_init_f[0] - pad_r,
            r_outer_ray=r_init_f[-1] + pad_r,
            ct_crest_gain=cfg.ct_crest_gain,
            ct_air_trough_weight=cfg.ct_air_trough_weight,
            coord_scale_zyx=coord_scale_zyx,
            verbose=verbose,
        )
        if fine_cache_npy_path is not None:
            Path(fine_cache_npy_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(fine_cache_npy_path, fused_fine_u8)
    t_stream_ms = (time.perf_counter() - t_st0) * 1000.0

    # 3. Stage A: coarse global homotopy lock (384 x n_zc coupled 3D Ishikawa)
    t_ish0 = time.perf_counter()
    # Box-average theta across `tm` fine rays at exact coarse z slices (`::zm`)
    coarse_u8_view = fused_fine_u8[:, ::zm, :].reshape(cfg.coarse_n_theta, tm, n_zc, -1)
    sheet_coarse = dequantize_u8_to_fused(coarse_u8_view.mean(axis=1))
    del coarse_u8_view
    profile_r0_c = np.full((cfg.coarse_n_theta, n_zc), r_min_scan, dtype=np.float64)

    pitch_c = compute_local_winding_pitch(r_init_c)
    d_min_c = compute_obliquity_min_radial_gaps(r_init_c, umb, z_grid_coarse, d_perp_min=cfg.d_min_vx)
    ish_cfg = RealScrollSnapConfig(
        z0=cfg.z0,
        z1=cfg.z1,
        z_pad=cfg.z_pad,
        dz=cfg.coarse_dz,
        n_theta=cfg.coarse_n_theta,
        profile_dr=cfg.profile_dr,
        d_min_vx=cfg.d_min_vx,
        stage1_max_disp_vx=15.0,
        stage1_step_vx=2.5,
        stage2_max_disp_vx=3.0,
        stage2_step_vx=1.0,
        stage3_max_disp_vx=1.5,
        stage3_step_vx=0.5,
        max_pitch_frac=cfg.max_pitch_frac,
        max_vertex_move_vx=cfg.max_vertex_move_vx,
        prior_sigma_pitch=cfg.prior_sigma_pitch,
        lambda_prior_quad=cfg.lambda_prior_quad,
        lambda_theta=cfg.coarse_lambda_theta,
        lambda_z=cfg.coarse_lambda_z,
        tile_theta=24,
        tile_z=18,
        halo_theta=5,
        halo_z=4,
        max_workers=cfg.max_workers,
    )
    r_c1 = _solve_ishikawa_stage_tiled(
        r_base=r_init_c, r_ref=r_init_c, local_pitch=pitch_c, present=present_c,
        profile_r0=profile_r0_c, sheet_norm=sheet_coarse, profile_dr=cfg.profile_dr,
        max_disp_vx=ish_cfg.stage1_max_disp_vx, step_vx=ish_cfg.stage1_step_vx, d_min_vx=d_min_c, cfg=ish_cfg,
    )
    r_c2 = _solve_ishikawa_stage_tiled(
        r_base=r_c1, r_ref=r_init_c, local_pitch=pitch_c, present=present_c,
        profile_r0=profile_r0_c, sheet_norm=sheet_coarse, profile_dr=cfg.profile_dr,
        max_disp_vx=ish_cfg.stage2_max_disp_vx, step_vx=ish_cfg.stage2_step_vx, d_min_vx=d_min_c, cfg=ish_cfg,
    )
    r_c3 = _solve_ishikawa_stage_tiled(
        r_base=r_c2, r_ref=r_init_c, local_pitch=pitch_c, present=present_c,
        profile_r0=profile_r0_c, sheet_norm=sheet_coarse, profile_dr=cfg.profile_dr,
        max_disp_vx=ish_cfg.stage3_max_disp_vx, step_vx=ish_cfg.stage3_step_vx, d_min_vx=d_min_c, cfg=ish_cfg,
    )
    del sheet_coarse
    gc.collect()
    t_ish_ms = (time.perf_counter() - t_ish0) * 1000.0
    if verbose:
        print(f"[Phase4A-Geo] Coarse 3-stage Ishikawa homotopy lock done in {t_ish_ms/1000:.2f}s", flush=True)

    # 4. Stage B: high-resolution fine non-crossing refinement (1536 x n_zf, z-chunked)
    t_f0 = time.perf_counter()
    d_coarse = r_c3 - r_init_c
    d_up_fine = upsample_coarse_displacement_seam_safe(
        d_coarse=d_coarse, r_init_coarse=r_init_c, r_init_fine=r_init_f, theta_mult=tm, z_mult=zm
    )
    pitch_f = compute_local_winding_pitch(r_init_f)
    r_fine_0 = pava_noncrossing(r_init_f + d_up_fine, d_min=d_min_f, backend="cpp")

    r_fine_final = r_fine_0.copy()
    z_chunk_core = 64
    z_halo = 6
    S = fused_fine_u8.shape[-1]

    for zs0 in range(0, n_zf, z_chunk_core):
        zs1 = min(n_zf, zs0 + z_chunk_core)
        hz0 = max(0, zs0 - z_halo)
        hz1 = min(n_zf, zs1 + z_halo)
        z_sl = slice(hz0, hz1)
        nz_sub = hz1 - hz0

        sheet_sub = dequantize_u8_to_fused(fused_fine_u8[:, z_sl, :])
        r0_sub = r_fine_0[:, :, z_sl]
        r_prior_sub = r_init_f[:, :, z_sl]
        pres_sub = present_f[:, :, z_sl]
        pitch_sub = pitch_f[:, :, z_sl]
        dmin_sub = d_min_f[:, :, z_sl]
        pr0_sub = profile_r0_f[:, z_sl]

        # Local constrained peak-snap warm-start within +-1.5 vx (active mainly on outer wraps where coarse aliased!)
        k_offs = np.arange(-3, 4, dtype=np.float64) * cfg.profile_dr  # +-1.5 vx @ 0.5 vx
        cand_r = r0_sub[:, :, :, None] + k_offs[None, None, None, :]
        u_idx = np.clip((cand_r - pr0_sub[None, :, :, None]) / cfg.profile_dr, 0.0, float(S - 2) - 1e-6)
        i0_c = np.floor(u_idx).astype(np.int32)
        fr_c = (u_idx - i0_c).astype(np.float32)
        a_g = np.arange(cfg.fine_n_theta, dtype=np.int32)[None, :, None, None]
        b_g = np.arange(nz_sub, dtype=np.int32)[None, None, :, None]
        resp_c = (1.0 - fr_c) * sheet_sub[a_g, b_g, i0_c] + fr_c * sheet_sub[a_g, b_g, i0_c + 1]
        score_c = resp_c - 0.12 * (k_offs[None, None, None, :] ** 2)
        best_k = np.argmax(score_c, axis=-1)
        best_val = np.max(resp_c, axis=-1)
        outer_gate = np.clip((r_prior_sub - 320.0) / 350.0, 0.10, 1.0)
        snap_blend = np.where(pres_sub & (best_val >= 0.45), 0.35 * outer_gate, 0.0)
        r_warm = pava_noncrossing(r0_sub + snap_blend * k_offs[best_k], d_min=dmin_sub, backend="cpp")
        del cand_r, u_idx, i0_c, fr_c, resp_c, score_c

        ev_w = np.where(pres_sub, np.clip(np.maximum(best_val, 0.15) / 0.40, 0.10, 1.0), 0.02)
        is_cut_t = np.abs(r_prior_sub[:, 1:, :] - r_prior_sub[:, :-1, :]) > (0.65 * pitch_sub[:, :-1, :])
        # Riemannian arc-length scaling (ds = r * dtheta): inner small-r wraps get ~5x stronger angular coupling!
        arc_scale = np.clip(950.0 / np.maximum(r_prior_sub[:, :-1, :], 180.0), 0.80, 5.5)
        wt_sm = np.where(is_cut_t, 0.08, arc_scale)
        zero_seam = np.zeros((max(len(windings) - 1, 1), nz_sub), dtype=np.float64)

        r_sub_ref = refine_subvoxel_huber_pava(
            r_init=r_warm,
            r_prior_spiral=r_prior_sub,
            profile_r0=pr0_sub,
            profile_dr=cfg.profile_dr,
            sheet_response=sheet_sub,
            evidence_weight=ev_w,
            w_theta_smooth=wt_sm,
            w_seam_smooth=zero_seam,
            cfg=SubVoxelRefineConfig(
                n_iters=cfg.fine_n_iters,
                step_size=cfg.fine_step_size,
                momentum=0.60,
                d_min=dmin_sub,
                huber_data_delta=cfg.fine_huber_data_delta,
                huber_smooth_delta=0.55,
                lambda_theta=cfg.fine_lambda_theta,
                lambda_z=cfg.fine_lambda_z,
                lambda_curv_theta=0.05,
                lambda_curv_z=0.05,
                lambda_strain_w=0.10,
                biharmonic_sigma=(0.0, 0.0),
                biharmonic_blend=0.0,
                lambda_prior=0.010,
                periodic_theta=True,
                pava_backend="cpp",
            ),
        )
        c0 = zs0 - hz0
        c1 = c0 + (zs1 - zs0)
        r_fine_final[:, :, zs0:zs1] = r_sub_ref[:, :, c0:c1]
        del sheet_sub, r_warm, r_sub_ref

    del fused_fine_u8
    gc.collect()

    # Per-winding Riemannian physical-arc-length (`target_arc_smooth_vx = 13.0 vx`) 4th-order Twicing BEFORE final PAVA!
    # Eliminates 1.8-vx jagged normal cliffs on inner wraps w010..w030 while preserving 13-vx wrinkles on outer wraps!
    d_raw_f = r_fine_final - r_init_f
    dtheta_f = 2.0 * math.pi / float(cfg.fine_n_theta)
    sig_z_f = max(0.8, 6.0 / float(cfg.fine_dz))
    for w_i in range(W_cnt):
        r_med_w = max(float(np.median(r_init_f[w_i])), 160.0)
        sig_t_w = min(max(cfg.target_arc_smooth_vx / (r_med_w * dtheta_f), 1.6), 22.0)
        seam_e = np.abs(np.roll(r_init_f[w_i], -1, axis=0) - r_init_f[w_i]) > (0.60 * pitch_f[w_i])
        val_sm = ~(seam_e | np.roll(seam_e, 1, axis=0))
        wm = val_sm.astype(np.float64)
        sup = gaussian_filter(wm, sigma=(sig_t_w, sig_z_f), mode=("wrap", "nearest"))
        g1_num = gaussian_filter(d_raw_f[w_i] * wm, sigma=(sig_t_w, sig_z_f), mode=("wrap", "nearest"))
        g1 = np.where(val_sm & (sup > 1e-6), g1_num / np.maximum(sup, 1e-6), d_raw_f[w_i])
        g2_num = gaussian_filter((d_raw_f[w_i] - g1) * wm, sigma=(sig_t_w, sig_z_f), mode=("wrap", "nearest"))
        g2 = np.where(val_sm & (sup > 1e-6), g2_num / np.maximum(sup, 1e-6), 0.0)
        d_tw = g1 + g2
        d_raw_f[w_i] = 0.25 * d_raw_f[w_i] + 0.75 * d_tw

    max_allow_f = np.minimum(cfg.max_pitch_frac * pitch_f, float(cfg.max_vertex_move_vx))
    d_clamped = np.clip(d_raw_f, -max_allow_f, max_allow_f)
    r_fine_final = pava_noncrossing(r_init_f + d_clamped, d_min=d_min_f, backend="cpp")
    t_fine_ms = (time.perf_counter() - t_f0) * 1000.0
    if verbose:
        print(f"[Phase4A-Geo] High-res fine ({cfg.fine_n_theta}x{n_zf}) non-crossing refine done in {t_fine_ms/1000:.2f}s", flush=True)

    # 5. Map fine displacement `d = r_fine_final - r_init_f` onto native `.tifxyz` vertices (`scale=[0.05, 0.05]`)
    t_w0 = time.perf_counter()
    with atomic_band_publish(out_dir, meshes_dir=meshes_dir, overwrite=overwrite) as staging_dir:
        write_stats = apply_cylindrical_snap_to_windings(
            windings=windings,
            umb=umb,
            z_grid=z_grid_fine,
            r_init_cyl=r_init_f,
            r_final_cyl=r_fine_final,
            out_dir=staging_dir,
            local_pitch_cyl=pitch_f,
            max_pitch_frac=cfg.max_pitch_frac,
            max_vertex_move_vx=cfg.max_vertex_move_vx,
        )
        t_write_ms = (time.perf_counter() - t_w0) * 1000.0
        if verbose:
            print(
                f"[Phase4A-Geo] Wrote {write_stats['windings_written']} native .tifxyz windings in {t_write_ms/1000:.2f}s "
                f"(med={write_stats['median_abs_move_vx']:.2f} vx, p95={write_stats['p95_abs_move_vx']:.2f} vx, "
                f"max={write_stats['max_abs_move_vx']:.2f} vx)",
                flush=True,
            )

        report = {
            "solver": "HoloSnap v1.5 (Phase 4A-Geo Coarse-to-Fine + Raw CT Air-Gap Barrier)",
            "coarse_grid_shape": list(r_init_c.shape),
            "fine_grid_shape": list(r_fine_final.shape),
            "min_fine_cylindrical_gap_vx": float(np.min(r_fine_final[1:] - r_fine_final[:-1])),
            **write_stats,
            "timings_ms": {
                "project_cyl_ms": round(t_proj_ms, 1),
                "zarr_stream_and_ct_fuse_ms": round(t_stream_ms, 1),
                "coarse_ishikawa_ms": round(t_ish_ms, 1),
                "fine_noncrossing_refine_ms": round(t_fine_ms, 1),
                "tifxyz_write_ms": round(t_write_ms, 1),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        }
        (staging_dir / "holosnap_phase4a_geo_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_phase4a_geo_gate(
    nova1_score_report: dict[str, Any],
    *,
    min_within_2: float = 0.530,
    max_dup_delta_vs_A: float = 0.0080,
    max_winding_hops: int = 200000,
) -> dict[str, Any]:
    """Evaluate coarse-to-fine geometric benchmark gate on `PHerc. 0139` `novA1`."""
    arm_a = nova1_score_report["arms"]["A"]
    arm_b = nova1_score_report["arms"]["B"]
    w2_b = float(arm_b["within_2"])
    w4_b = float(arm_b["within_4"])
    hops_b = int(arm_b["winding_hops_total"])
    adj_b = float(arm_b["adjacent_pairs"]["exact_share"])
    dup_a = float(arm_a["duplicate_sheet"]["shared_share"])
    dup_b = float(arm_b["duplicate_sheet"]["shared_share"])
    dup_delta = dup_b - dup_a

    p_w2 = w2_b >= min_within_2
    p_dup = dup_delta <= max_dup_delta_vs_A
    p_hops = hops_b <= max_winding_hops
    ok = bool(p_w2 and p_dup and p_hops)
    return {
        "PHASE4A_GEO_PASS_UNLOCK_BLIND_BANDS": ok,
        "checks": {
            "within_2_ge_53p0pct": p_w2,
            "dup_delta_vs_A_le_0p80pts": p_dup,
            "winding_hops_le_200000": p_hops,
        },
        "metrics": {
            "within_2": round(w2_b, 5),
            "within_4": round(w4_b, 5),
            "adjacent_exact": round(adj_b, 5),
            "duplicate_sheet_A": round(dup_a, 5),
            "duplicate_sheet_B": round(dup_b, 5),
            "duplicate_sheet_B_minus_A_pts": round(dup_delta * 100.0, 3),
            "winding_hops": hops_b,
        },
    }
