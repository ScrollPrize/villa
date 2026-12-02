# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""On-demand OME-Zarr cylindrical ray streamer (`surface-recto` + raw micro-CT) into ephemeral temp cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time
from typing import Any

from recto_field_snap import _http_compat as httpx
import numpy as np

from recto_field_snap.holosnap.real_scroll_adapter import UmbilicusCurve, _fast_decode_blosc_zstd_u8
from recto_field_snap.s3_zarr_streamer import OMEZarrStreamer, _load_native_libzstd, decode_zarr_chunk

DEFAULT_P139_SURF_S3 = (
    "s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/"
    "20260102150214-surface-20260203205514-surface-recto-2um-ps192-L0-th0.5.zarr"
)
DEFAULT_P139_CT_S3 = "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr"


def _sample_2d_to_rays(
    slices_2d: np.ndarray,
    cy_sub: np.ndarray,
    cx_sub: np.ndarray,
    r_samples: np.ndarray,
    sin_t: np.ndarray,
    cos_t: np.ndarray,
    y_lo: int,
    x_lo: int,
) -> np.ndarray:
    n_t = sin_t.shape[0]
    n_k = slices_2d.shape[0]
    S = r_samples.size
    H_y, W_x = slices_2d.shape[1], slices_2d.shape[2]
    out = np.zeros((n_t, n_k, S), dtype=np.uint8)
    for k in range(n_k):
        sl = slices_2d[k].astype(np.float32, copy=False)
        yy = cy_sub[k] + r_samples[None, :] * sin_t - y_lo
        xx = cx_sub[k] + r_samples[None, :] * cos_t - x_lo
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
        out[:, k, :] = np.rint(np.clip(np.where(in_b, val, 0.0), 0.0, 255.0)).astype(np.uint8)
    return out


def stream_or_load_raw_cyl_cache(
    umb: UmbilicusCurve,
    z_grid: np.ndarray,
    thetas: np.ndarray,
    r_min: float,
    r_max: float,
    profile_dr: float,
    cache_path: Path,
    r_inner_ray: np.ndarray | None = None,
    r_outer_ray: np.ndarray | None = None,
    sample_2d_zs: tuple[int, ...] = (3400, 3700, 4000),
    surf_uri: str = DEFAULT_P139_SURF_S3,
    ct_uri: str = DEFAULT_P139_CT_S3,
    zarr_level: str = "2",
) -> dict[str, Any]:
    """Stream raw L2 surface-recto AND raw L2 CT into ephemeral temp cache (0 B persistent local disk)."""
    N_theta = thetas.size
    N_z = z_grid.size
    S = int(math.floor((r_max - r_min) / profile_dr)) + 1
    r_samples = r_min + np.arange(S, dtype=np.float64) * profile_dr

    if cache_path.is_file():
        d = np.load(cache_path)
        if d["surf_u8"].shape == (N_theta, N_z, S) and d["ct_u8"].shape == (N_theta, N_z, S):
            print(f"[Cache] Loaded {cache_path} surf={d['surf_u8'].shape}", flush=True)
            return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    cy_arr, cx_arr = umb.yx_at(z_grid)
    cos_t = np.cos(thetas)[:, None]
    sin_t = np.sin(thetas)[:, None]

    surf_u8 = np.zeros((N_theta, N_z, S), dtype=np.uint8)
    ct_u8 = np.zeros((N_theta, N_z, S), dtype=np.uint8)
    slices_2d_saved: dict[str, np.ndarray] = {}

    zstd_lib = _load_native_libzstd()
    client = httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=96, max_keepalive_connections=96),
        headers={"User-Agent": "holofield/2.0"},
    )
    try:
        st_surf = OMEZarrStreamer(surf_uri, max_cache_bytes=0, max_subvolume_bytes=256 * 1024**2, client=client)
        st_ct = OMEZarrStreamer(ct_uri, max_cache_bytes=0, max_subvolume_bytes=256 * 1024**2, client=client)
        try:
            sp_s = st_surf.get_level_spec(zarr_level)
            sp_c = st_ct.get_level_spec(zarr_level)
            Z_dim, Y_dim, X_dim = sp_s.shape[-3], sp_s.shape[-2], sp_s.shape[-1]
            z_zarr = np.clip(np.rint(z_grid).astype(np.int32), 0, Z_dim - 1)

            y_lo = max(0, int(math.floor(float(np.min(cy_arr)) - r_max - 8.0)))
            y_hi = min(Y_dim, int(math.ceil(float(np.max(cy_arr)) + r_max + 8.0)) + 1)
            x_lo = max(0, int(math.floor(float(np.min(cx_arr)) - r_max - 8.0)))
            x_hi = min(X_dim, int(math.ceil(float(np.max(cx_arr)) + r_max + 8.0)) + 1)

            # Coarse occupancy mask from CT level 5 (8x coarser -> tiny, < 1s) to skip 100% empty air chunks!
            occ_vol = None
            occ_gz_base = 0
            occ_ratio = 8
            try:
                c_spec = st_ct.get_level_spec("5")
                occ_gz_base = max(0, int(np.min(z_zarr)) // occ_ratio - 2)
                occ_gz_stop = min(c_spec.shape[0], int(np.max(z_zarr)) // occ_ratio + 3)
                occ_vol, _ = st_ct.stream_subvolume(
                    slice(occ_gz_base, occ_gz_stop),
                    slice(0, c_spec.shape[1]),
                    slice(0, c_spec.shape[2]),
                    level="5",
                    max_workers=16,
                )
            except Exception:
                occ_vol = None

            def _fetch_slab(st_obj, sp_obj, b_indices: np.ndarray, z_indices: np.ndarray) -> tuple[np.ndarray, int]:
                Ys, Xs = sp_obj.shape[-2], sp_obj.shape[-1]
                cz_c, cy_c, cx_c = sp_obj.chunks[-3], sp_obj.chunks[-2], sp_obj.chunks[-1]
                ny_g, nx_g = sp_obj.grid_shape[-2], sp_obj.grid_shape[-1]
                ylo_c, yhi_c = min(y_lo, Ys), min(y_hi, Ys)
                xlo_c, xhi_c = min(x_lo, Xs), min(x_hi, Xs)
                out_2d = np.zeros((z_indices.size, y_hi - y_lo, x_hi - x_lo), dtype=sp_obj.dtype)

                # Exact ray-annulus footprint pruning
                ray_touched = np.zeros((ny_g, nx_g), dtype=bool)
                for b in b_indices:
                    yy_full = cy_arr[b] + r_samples[None, :] * sin_t
                    xx_full = cx_arr[b] + r_samples[None, :] * cos_t
                    if r_inner_ray is not None and r_outer_ray is not None:
                        act = (r_samples[None, :] >= (r_inner_ray[:, b : b + 1] - 32.0)) & (
                            r_samples[None, :] <= (r_outer_ray[:, b : b + 1] + 32.0)
                        )
                    else:
                        act = np.ones_like(yy_full, dtype=bool)
                    in_dom = act & (yy_full >= 0.0) & (yy_full < Ys - 1.0) & (xx_full >= 0.0) & (xx_full < Xs - 1.0)
                    cy_hit = np.floor(yy_full[in_dom] / cy_c).astype(np.int32)
                    cx_hit = np.floor(xx_full[in_dom] / cx_c).astype(np.int32)
                    for dy_d in (0, 1):
                        for dx_d in (0, 1):
                            ray_touched[np.clip(cy_hit + dy_d, 0, ny_g - 1), np.clip(cx_hit + dx_d, 0, nx_g - 1)] = True

                cy_rng = range(ylo_c // cy_c, max(ylo_c, yhi_c - 1) // cy_c + 1)
                cx_rng = range(xlo_c // cx_c, max(xlo_c, xhi_c - 1) // cx_c + 1)
                z_cl = np.clip(z_indices, 0, sp_obj.shape[-3] - 1)
                sub_cids = z_cl // cz_c
                n_ck = 0
                for scid in np.unique(sub_cids):
                    kl = np.flatnonzero(sub_cids == scid)
                    zr = z_cl[kl] - int(scid) * cz_c
                    coords = []
                    for cy_i in cy_rng:
                        for cx_i in cx_rng:
                            if not ray_touched[cy_i, cx_i]:
                                continue
                            if occ_vol is not None:
                                gz0 = max(0, (int(scid) * cz_c) // occ_ratio - 1 - occ_gz_base)
                                gz1 = min(occ_vol.shape[0], ((int(scid) + 1) * cz_c + occ_ratio - 1) // occ_ratio + 1 - occ_gz_base)
                                gy0 = max(0, (cy_i * cy_c) // occ_ratio - 1)
                                gy1 = min(occ_vol.shape[1], ((cy_i + 1) * cy_c + occ_ratio - 1) // occ_ratio + 1)
                                gx0 = max(0, (cx_i * cx_c) // occ_ratio - 1)
                                gx1 = min(occ_vol.shape[2], ((cx_i + 1) * cx_c + occ_ratio - 1) // occ_ratio + 1)
                                if gz0 < gz1 and not np.any(occ_vol[gz0:gz1, gy0:gy1, gx0:gx1] > 0):
                                    continue
                            coords.append((int(scid), int(cy_i), int(cx_i)))
                    n_ck += len(coords)

                    def _one(coord, _zr=zr):
                        rel_p = st_obj._chunk_rel_path(sp_obj, coord)
                        raw_b, _ = st_obj._http_get_bytes(rel_p, allow_404=True)
                        if raw_b is None:
                            return coord[1], coord[2], None
                        ck = None
                        if sp_obj.compressor is not None and zstd_lib is not None and sp_obj.dtype == np.uint8:
                            ck = _fast_decode_blosc_zstd_u8(raw_b, sp_obj.chunks, zstd_lib)
                        if ck is None:
                            ck = decode_zarr_chunk(raw_b, sp_obj)
                        return coord[1], coord[2], ck[_zr].copy()

                    if coords:
                        with ThreadPoolExecutor(max_workers=min(64, len(coords))) as pool:
                            for cy_i, cx_i, sub_s in pool.map(_one, coords):
                                if sub_s is None:
                                    continue
                                gy_s, gy_e = cy_i * cy_c, min(Ys, (cy_i + 1) * cy_c)
                                gx_s, gx_e = cx_i * cx_c, min(Xs, (cx_i + 1) * cx_c)
                                oy0, oy1 = max(gy_s, ylo_c), min(gy_e, yhi_c)
                                ox0, ox1 = max(gx_s, xlo_c), min(gx_e, xhi_c)
                                if oy0 < oy1 and ox0 < ox1:
                                    out_2d[kl, oy0 - y_lo : oy1 - y_lo, ox0 - x_lo : ox1 - x_lo] = sub_s[
                                        :, oy0 - gy_s : oy1 - gy_s, ox0 - gx_s : ox1 - gx_s
                                    ]
                return out_2d, n_ck

            cz_base = sp_s.chunks[-3]
            chunk_ids = z_zarr // cz_base
            for idx_s, cid in enumerate(np.unique(chunk_ids)):
                t_s = time.perf_counter()
                b_idx = np.flatnonzero(chunk_ids == cid)
                s_2d, ns_ck = _fetch_slab(st_surf, sp_s, b_idx, z_zarr[b_idx])
                surf_u8[:, b_idx, :] = _sample_2d_to_rays(s_2d, cy_arr[b_idx], cx_arr[b_idx], r_samples, sin_t, cos_t, y_lo, x_lo)
                for z_want in sample_2d_zs:
                    diffs = np.abs(z_grid[b_idx] - z_want)
                    if np.min(diffs) <= 5.0 and f"surf2d_z{z_want}" not in slices_2d_saved:
                        k_best = int(np.argmin(diffs))
                        slices_2d_saved[f"surf2d_z{z_want}"] = s_2d[k_best].copy()
                        slices_2d_saved[f"z_actual_z{z_want}"] = np.array([z_grid[b_idx[k_best]], y_lo, x_lo], dtype=np.float64)
                del s_2d
                c_2d, nc_ck = _fetch_slab(st_ct, sp_c, b_idx, z_zarr[b_idx])
                ct_u8[:, b_idx, :] = _sample_2d_to_rays(c_2d, cy_arr[b_idx], cx_arr[b_idx], r_samples, sin_t, cos_t, y_lo, x_lo)
                for z_want in sample_2d_zs:
                    diffs = np.abs(z_grid[b_idx] - z_want)
                    if np.min(diffs) <= 5.0 and f"ct2d_z{z_want}" not in slices_2d_saved:
                        k_best = int(np.argmin(diffs))
                        slices_2d_saved[f"ct2d_z{z_want}"] = c_2d[k_best].copy()
                del c_2d
                print(f"[Stream] Slab {idx_s+1}/{len(np.unique(chunk_ids))} (s_ck={ns_ck}, c_ck={nc_ck}, slices={b_idx.size}) in {time.perf_counter()-t_s:.2f}s", flush=True)
        finally:
            st_surf.close()
            st_ct.close()
    finally:
        client.close()

    payload = {
        "surf_u8": surf_u8,
        "ct_u8": ct_u8,
        "z_grid": z_grid,
        "thetas": thetas,
        "r_samples": r_samples,
        "r_min": np.array([r_min], dtype=np.float64),
        "profile_dr": np.array([profile_dr], dtype=np.float64),
        **slices_2d_saved,
    }
    np.savez(cache_path, **payload)
    print(f"[Stream] Saved raw cache {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return payload

