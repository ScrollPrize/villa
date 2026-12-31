"""Precompute & cache 384³ multi-sheet phase + internal-feature cubes from frozen p8+slim_v2+dec96
using large ground-truth surfaces from the atlas30k label set (`max_span >= 384 vx`, `area >= 120k vx²`).

For each 384³ voxel cube (tiled via 3×3×3 overlapping 192³ tiles at stride=96, 50% overlap,
with per-scroll in-RAM tile reuse so adjacent cubes share tiles):
  - Runs frozen `p8 + slim_v2 + dec96` with each tile's own centered 384³ `context_ct`.
  - Syncs 1-bit Z₂ sign `s_T in {+1, -1}` across the 27 tiles via `<grad phi_A, grad phi_B>`
    over all wraps in the 50% overlap (~99.9% reliable).
  - Smoothly blends onto the 384³ cube's grids:
      * `preds_96` (float16, [13, 96, 96, 96] @ 4 vx spacing):
            0: cos(2π s φ)      (multi-tile phasor average, normalized)
            1: sin(2π s φ)
            2: coh = |Z| / W    (multi-tile agreement in [0, 1])
            3..5: s ∇φ (z,y,x)  (blended unwrapped gradient, wraps per 4-vx cell)
            6: band             (blended sheet probability)
            7..11: Q (5 ch)     (blended traceless symmetric orientation tensor)
            12: ct_norm         (z-scored CT downsampled to 4 vx)
      * `y24_48` (float16, [256, 48, 48, 48] @ 8 vx spacing):
            blended internal `y_24` decoder features from frozen phase model
      * `y96_48` (float16, [128, 48, 48, 48] @ 8 vx spacing):
            blended avg-pooled internal `y_96` decoder features from frozen phase model
  - Rasterizes all large `atlas30k` ground-truth `tifxyz` surfaces intersecting the 384³ cube
    into exact sub-voxel sparse signed-distance collars (`±10 vx` around each sheet on the 96³ grid).

Each cube is saved atomically as `<out_dir>/<split>/cube_XXXXX.pt` so runs are 100% resumable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from vc_reader import tifxyz as vc_tifxyz
from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.atlas_surface.model import build_v9_model, normalize_ct
from vesuvius.neural_tracing.winding_models.atlas_surface.neighbors import overlap

def _is_large_atlas_patch(p: dict, *, min_span_vx: float = 384.0, min_area_vx2: float = 120_000.0) -> bool:
    if float(p.get("area", 0.0)) < min_area_vx2:
        return False
    bmin = p["bbox_min"]
    bmax = p["bbox_max"]
    span = max(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    return span >= min_span_vx


def _taper_1d(n: int) -> np.ndarray:
    return (np.sin(np.pi * (np.arange(n, dtype=np.float32) + 0.5) / n) ** 2).astype(np.float32)


def _sample_surface_points_and_normals(
    surf: vc_tifxyz.TifxyzSurface,
    c0_xyz: np.ndarray,
    c1_xyz: np.ndarray,
    *,
    pad_vx: float = 16.0,
    target_step_vx: float = 2.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(pts_zyx, normals_zyx)` sampled at ~`target_step_vx` inside `[c0-pad, c1+pad]`."""
    xyz = surf.xyz
    valid = surf.valid
    if not valid.any():
        return None

    lo = c0_xyz - pad_vx
    hi = c1_xyz + pad_vx
    in_box = valid & ((xyz >= lo[None, None, :]) & (xyz <= hi[None, None, :])).all(axis=-1)
    if int(in_box.sum()) < 4:
        return None

    rs, cs = np.nonzero(in_box)
    r0, r1 = max(0, int(rs.min()) - 2), min(valid.shape[0] - 1, int(rs.max()) + 2)
    c0, c1 = max(0, int(cs.min()) - 2), min(valid.shape[1] - 1, int(cs.max()) + 2)
    if r1 - r0 < 1 or c1 - c0 < 1:
        return None

    sx, sy = float(surf.scale[0]), float(surf.scale[1])
    # Stored grid spacing in voxels: 1/sy along rows, 1/sx along cols
    step_r = 1.0 / max(sy, 1e-4)
    step_c = 1.0 / max(sx, 1e-4)
    out_h = max(2, int(round((r1 - r0) * step_r / target_step_vx)) + 1)
    out_w = max(2, int(round((c1 - c0) * step_c / target_step_vx)) + 1)
    # Cap runaway allocation on huge distorted patches
    if out_h * out_w > 600_000:
        scale_down = math.sqrt(600_000.0 / float(out_h * out_w))
        out_h = max(2, int(out_h * scale_down))
        out_w = max(2, int(out_w * scale_down))

    step_r_cell = float(r1 - r0) / float(max(1, out_h - 1))
    step_c_cell = float(c1 - c0) / float(max(1, out_w - 1))
    pts_xyz, m_sub, nrm_xyz = surf.resample(
        (float(r0), float(c0)),
        (step_r_cell, step_c_cell),
        (out_h, out_w),
        interpolation="linear",
        normals=True,
    )
    keep = m_sub & ((pts_xyz >= lo[None, None, :]) & (pts_xyz <= hi[None, None, :])).all(axis=-1)
    n_k = int(keep.sum())
    if n_k < 24:
        return None
    p_xyz = pts_xyz[keep].astype(np.float32)
    n_xyz = nrm_xyz[keep].astype(np.float32)
    n_mag = np.linalg.norm(n_xyz, axis=-1, keepdims=True)
    ok_n = n_mag[:, 0] > 1e-4
    if int(ok_n.sum()) < 24:
        return None
    p_xyz = p_xyz[ok_n]
    n_xyz = n_xyz[ok_n] / n_mag[ok_n]
    # Flip XYZ -> ZYX
    return p_xyz[:, ::-1].copy(), n_xyz[:, ::-1].copy()


def rasterize_sheet_collar_96(
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    *,
    grid_n: int = 96,
    step_vx: float = 4.0,
    collar_vx: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Rasterize one GT sheet into sparse 96³ collar voxels `(flat_idx_int32, sdf_vx_fp16, n_on_sheet)`."""
    o = np.asarray(origin_zyx, dtype=np.float32)
    # Local coordinates in voxel units relative to origin_zyx (voxel centers at (i + 0.5) * step_vx)
    p_loc = pts_zyx - o[None, :]
    in_c = ((p_loc >= -collar_vx) & (p_loc <= grid_n * step_vx + collar_vx)).all(axis=-1)
    if int(in_c.sum()) < 24:
        return None
    p_loc = p_loc[in_c]
    n_loc = nrm_zyx[in_c]

    # Mark candidate grid cells within `ceil(collar_vx / step_vx)` of any point
    g_pts = np.clip(np.floor(p_loc / step_vx).astype(np.int32), 0, grid_n - 1)
    occ = np.zeros((grid_n, grid_n, grid_n), dtype=bool)
    occ[g_pts[:, 0], g_pts[:, 1], g_pts[:, 2]] = True
    rad_cells = int(math.ceil(collar_vx / step_vx))
    cand_mask = ndi.binary_dilation(occ, iterations=rad_cells)
    cz, cy, cx = np.nonzero(cand_mask)
    if len(cz) < 16:
        return None

    vox_pos = np.stack(
        [(cz + 0.5) * step_vx, (cy + 0.5) * step_vx, (cx + 0.5) * step_vx],
        axis=-1,
    ).astype(np.float32)

    tree = cKDTree(p_loc)
    dists, nn_idx = tree.query(vox_pos, k=1, distance_upper_bound=collar_vx + 0.5)
    ok = np.isfinite(dists) & (dists <= collar_vx)
    if int(ok.sum()) < 32:
        return None

    cz, cy, cx = cz[ok], cy[ok], cx[ok]
    d_ok = dists[ok].astype(np.float32)
    idx_ok = nn_idx[ok]
    diff = vox_pos[ok] - p_loc[idx_ok]
    dot = np.sum(diff * n_loc[idx_ok], axis=-1)
    sgn = np.where(dot >= 0.0, 1.0, -1.0).astype(np.float32)
    # Exact signed distance (magnitude = Euclidean distance to surface, sign = normal side)
    sdf_vx = (sgn * d_ok).astype(np.float16)
    n_on = int((d_ok <= 3.5).sum())
    if n_on < 40:
        return None

    flat_idx = (cz.astype(np.int32) * (grid_n * grid_n) + cy.astype(np.int32) * grid_n + cx.astype(np.int32))
    return flat_idx, sdf_vx, n_on


class ScrollTileCache:
    """Bounded LRU cache of predicted 192³ tiles for a single scroll so adjacent 384³ cubes reuse tiles."""

    def __init__(self, max_tiles_ram: int = 320):
        self.max_tiles_ram = max_tiles_ram
        self.cache: OrderedDict[tuple[int, int, int], dict | None] = OrderedDict()

    def get(self, o: tuple[int, int, int]):
        if o in self.cache:
            self.cache.move_to_end(o)
            return self.cache[o]
        return "MISS"

    def put(self, o: tuple[int, int, int], val: dict | None):
        self.cache[o] = val
        self.cache.move_to_end(o)
        while len(self.cache) > self.max_tiles_ram:
            self.cache.popitem(last=False)


def _read_ct_and_ctx(vol, ctx_vol, o: tuple[int, int, int], side: int = 192) -> tuple[np.ndarray, np.ndarray]:
    raw = _coerce_raw_ct(vol.read_region(o, (side, side, side)))
    ctx_start = tuple((c - side // 2) // 2 for c in o)
    ctx = _coerce_raw_ct(ctx_vol.read_region(ctx_start, (side, side, side)))
    return raw, ctx


@torch.inference_mode()
def predict_tiles_with_features(
    model,
    vol,
    ctx_vol,
    origins: list[tuple[int, int, int]],
    tile_cache: ScrollTileCache,
    pool: concurrent.futures.ThreadPoolExecutor,
    *,
    device: torch.device,
    batch_size: int = 6,
    side: int = 192,
) -> dict[tuple[int, int, int], dict | None]:
    """Predict missing 192³ tiles via frozen p8+slim_v2+dec96, capturing `y_24` (24³) & `y_96` pooled (24³)."""
    out_map: dict[tuple[int, int, int], dict | None] = {}
    todo = []
    for o in origins:
        hit = tile_cache.get(o)
        if hit != "MISS":
            out_map[o] = hit
        else:
            todo.append(o)

    if not todo:
        return out_map

    futs = {o: pool.submit(_read_ct_and_ctx, vol, ctx_vol, o, side) for o in todo}
    valid_o, raw_list, ctx_list = [], [], []
    for o in todo:
        raw, ctx = futs[o].result()
        if not raw.any():
            tile_cache.put(o, None)
            out_map[o] = None
            continue
        valid_o.append(o)
        raw_list.append(raw)
        ctx_list.append(ctx)

    captured: dict[str, torch.Tensor] = {}

    def _dec_hook(_mod, _inp, dec_out):
        captured["y_24"] = dec_out[0]
        captured["y_96"] = dec_out[2]

    hook = model.decoder.register_forward_hook(_dec_hook)
    try:
        for i0 in range(0, len(valid_o), batch_size):
            sub_o = valid_o[i0 : i0 + batch_size]
            sub_r = raw_list[i0 : i0 + batch_size]
            sub_c = ctx_list[i0 : i0 + batch_size]
            ct_t = torch.from_numpy(np.stack(sub_r, axis=0)).to(device, non_blocking=True)
            ctx_t = torch.from_numpy(np.stack(sub_c, axis=0)).to(device, non_blocking=True)

            # Downsampled normalized CT at 48³ (4 vx spacing)
            ct_norm_192 = normalize_ct(ct_t, mode="zscore_nonzero")
            ct_48 = F.avg_pool3d(ct_norm_192, kernel_size=4, stride=4)[:, 0].half().cpu().numpy()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ct_t, context_ct=ctx_t)

            # Extract predictions at 48³ (4 vx spacing -> tiles seamlessly into 96³ for 384³ cube!)
            phi_96 = out["phi_192"][:, 0, ::2, ::2, ::2].float()  # 2 vx for clean gradient
            # Compute unwrapped phase gradient in wraps per 4-vx cell (= 2 * grad at 2-vx)
            gz = (phi_96[:, 2:, 1:-1, 1:-1] - phi_96[:, :-2, 1:-1, 1:-1]) * 1.0  # per 4 vx!
            gy = (phi_96[:, 1:-1, 2:, 1:-1] - phi_96[:, 1:-1, :-2, 1:-1]) * 1.0
            gx = (phi_96[:, 1:-1, 1:-1, 2:] - phi_96[:, 1:-1, 1:-1, :-2]) * 1.0
            grad_96 = F.pad(torch.stack([gz, gy, gx], dim=1), (1, 1, 1, 1, 1, 1), mode="replicate")
            grad_48 = F.avg_pool3d(grad_96, kernel_size=2, stride=2).half().cpu().numpy()  # [B, 3, 48, 48, 48]

            # Point-sample phi_192 at exact 4-vx cell centers (idx 2, 6, 10, ..., 190 -> 48³)
            phi_48 = out["phi_192"][:, 0, 2::4, 2::4, 2::4].float().cpu().numpy()
            band_48 = F.avg_pool3d(out["band"].float().sigmoid(), kernel_size=4, stride=4)[:, 0].half().cpu().numpy()
            q_src = out["Q"].float()
            q_48 = F.avg_pool3d(q_src, kernel_size=q_src.shape[-1] // 48, stride=q_src.shape[-1] // 48).half().cpu().numpy()

            # Internal decoder features at 24³ (8 vx spacing -> tiles seamlessly into 48³ for 384³ cube!)
            y24 = captured["y_24"].float().half().cpu().numpy()  # [B, 256, 24, 24, 24]
            y96_24 = F.avg_pool3d(captured["y_96"].float(), kernel_size=4, stride=4).half().cpu().numpy()  # [B, 128, 24, 24, 24]
            fg_48 = (ct_t[:, 2::4, 2::4, 2::4] > 0).cpu().numpy()

            for idx, o in enumerate(sub_o):
                entry = {
                    "phi_48": phi_48[idx].astype(np.float32),
                    "grad_48": grad_48[idx],
                    "band_48": band_48[idx],
                    "Q_48": q_48[idx],
                    "ct_48": ct_48[idx],
                    "fg_48": fg_48[idx],
                    "y24": y24[idx],
                    "y96_24": y96_24[idx],
                }
                tile_cache.put(o, entry)
                out_map[o] = entry
    finally:
        hook.remove()
    return out_map


def assemble_384_cube(
    origin_zyx: tuple[int, int, int],
    tiles: dict[tuple[int, int, int], dict | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Sync 1-bit Z₂ signs across the 3×3×3 tiles and blend into `(preds_96, y24_48, y96_48, sign_agree)`."""
    oz0, oy0, ox0 = origin_zyx
    grid_origins = [
        (oz0 + iz * 96, oy0 + iy * 96, ox0 + ix * 96)
        for iz in (0, 1, 2)
        for iy in (0, 1, 2)
        for ix in (0, 1, 2)
    ]
    valid_o = [o for o in grid_origins if tiles.get(o) is not None]
    if len(valid_o) < 4:
        return None

    # 1-bit Z₂ sign sync via BFS from center tile (or first valid tile) over 6-neighbors
    center_o = (oz0 + 96, oy0 + 96, ox0 + 96)
    seed_o = center_o if tiles.get(center_o) is not None else valid_o[0]
    signs: dict[tuple[int, int, int], int] = {seed_o: 1}
    shifts6 = ((96, 0, 0), (-96, 0, 0), (0, 96, 0), (0, -96, 0), (0, 0, 96), (0, 0, -96))
    queue = [seed_o]
    valid_set = set(valid_o)
    agrees = []

    while queue:
        u = queue.pop(0)
        tu = tiles[u]
        su = signs[u]
        gu = tu["grad_48"].astype(np.float32) * float(su)
        bu = tu["band_48"].astype(np.float32)
        for sh in shifts6:
            v = (u[0] + sh[0], u[1] + sh[1], u[2] + sh[2])
            if v not in valid_set or v in signs:
                continue
            tv = tiles[v]
            dst_48, src_48 = overlap(48, (sh[0] // 4, sh[1] // 4, sh[2] // 4))
            gv = tv["grad_48"].astype(np.float32)
            bv = tv["band_48"].astype(np.float32)
            m = (bu[dst_48] > 0.20) & (bv[src_48] > 0.20) & tu["fg_48"][dst_48] & tv["fg_48"][src_48]
            if int(m.sum()) < 32:
                m = tu["fg_48"][dst_48] & tv["fg_48"][src_48]
            if int(m.sum()) < 16:
                signs[v] = su
                queue.append(v)
                continue
            dot = (
                gu[0][dst_48][m] * gv[0][src_48][m]
                + gu[1][dst_48][m] * gv[1][src_48][m]
                + gu[2][dst_48][m] * gv[2][src_48][m]
            )
            pos = float((dot > 0).mean())
            if pos >= 0.5:
                signs[v] = 1
                agrees.append(pos)
            else:
                signs[v] = -1
                agrees.append(1.0 - pos)
            queue.append(v)

    for o in valid_o:
        if o not in signs:
            signs[o] = 1
    mean_sa = float(np.mean(agrees)) if agrees else 1.0

    # Smooth sin^2 tapers (crop 4 vx = 1 cell at 48^3 border for clean seam blending)
    t1_48 = _taper_1d(48)
    t3_48 = (t1_48[:, None, None] * t1_48[None, :, None] * t1_48[None, None, :] + 1e-4).astype(np.float32)
    t1_24 = _taper_1d(24)
    t3_24 = (t1_24[:, None, None] * t1_24[None, :, None] * t1_24[None, None, :] + 1e-4).astype(np.float32)

    z_re = np.zeros((96, 96, 96), dtype=np.float32)
    z_im = np.zeros((96, 96, 96), dtype=np.float32)
    g_sum = np.zeros((3, 96, 96, 96), dtype=np.float32)
    b_sum = np.zeros((96, 96, 96), dtype=np.float32)
    q_sum = np.zeros((5, 96, 96, 96), dtype=np.float32)
    ct_sum = np.zeros((96, 96, 96), dtype=np.float32)
    w_96 = np.zeros((96, 96, 96), dtype=np.float32)

    y24_sum = np.zeros((256, 48, 48, 48), dtype=np.float32)
    y96_sum = np.zeros((128, 48, 48, 48), dtype=np.float32)
    w_48 = np.zeros((48, 48, 48), dtype=np.float32)

    for o in valid_o:
        t = tiles[o]
        s = float(signs[o])
        iz4 = (o[0] - oz0) // 4
        iy4 = (o[1] - oy0) // 4
        ix4 = (o[2] - ox0) // 4
        sl4 = (slice(iz4, iz4 + 48), slice(iy4, iy4 + 48), slice(ix4, ix4 + 48))

        wt = np.where(t["fg_48"], t3_48, 0.0).astype(np.float32)
        ang = (2.0 * math.pi * s) * t["phi_48"]
        z_re[sl4] += np.cos(ang) * wt
        z_im[sl4] += np.sin(ang) * wt
        g_sum[(slice(None), *sl4)] += (t["grad_48"].astype(np.float32) * s) * wt[None, ...]
        b_sum[sl4] += t["band_48"].astype(np.float32) * wt
        q_sum[(slice(None), *sl4)] += t["Q_48"].astype(np.float32) * wt[None, ...]
        ct_sum[sl4] += t["ct_48"].astype(np.float32) * wt
        w_96[sl4] += wt

        iz8, iy8, ix8 = iz4 // 2, iy4 // 2, ix4 // 2
        sl8 = (slice(iz8, iz8 + 24), slice(iy8, iy8 + 24), slice(ix8, ix8 + 24))
        fg_24 = t["fg_48"].reshape(24, 2, 24, 2, 24, 2).any(axis=(1, 3, 5))
        wt24 = np.where(fg_24, t3_24, 0.0).astype(np.float32)
        y24_sum[(slice(None), *sl8)] += t["y24"].astype(np.float32) * wt24[None, ...]
        y96_sum[(slice(None), *sl8)] += t["y96_24"].astype(np.float32) * wt24[None, ...]
        w_48[sl8] += wt24

    has96 = w_96 > 1e-6
    inv96 = np.where(has96, 1.0 / np.where(has96, w_96, 1.0), 0.0).astype(np.float32)
    z_re_n = z_re * inv96
    z_im_n = z_im * inv96
    coh = np.sqrt(z_re_n * z_re_n + z_im_n * z_im_n).clip(0.0, 1.0)
    # Unit-normalized phasor where coh > 1e-3 (coh channel preserves confidence separately!)
    inv_c = np.where(coh > 1e-3, 1.0 / np.where(coh > 1e-3, coh, 1.0), 0.0)
    cos_p = z_re_n * inv_c
    sin_p = z_im_n * inv_c

    preds_96 = np.empty((13, 96, 96, 96), dtype=np.float16)
    preds_96[0] = cos_p.astype(np.float16)
    preds_96[1] = sin_p.astype(np.float16)
    preds_96[2] = coh.astype(np.float16)
    preds_96[3:6] = (g_sum * inv96[None, ...]).astype(np.float16)
    preds_96[6] = (b_sum * inv96).astype(np.float16)
    preds_96[7:12] = (q_sum * inv96[None, ...]).astype(np.float16)
    preds_96[12] = (ct_sum * inv96).astype(np.float16)

    has48 = w_48 > 1e-6
    inv48 = np.where(has48, 1.0 / np.where(has48, w_48, 1.0), 0.0).astype(np.float32)
    y24_48 = (y24_sum * inv48[None, ...]).astype(np.float16)
    y96_48 = (y96_sum * inv48[None, ...]).astype(np.float16)
    return preds_96, y24_48, y96_48, mean_sa


def build_cube_manifest(
    index_path: Path,
    *,
    n_train: int = 1050,
    n_val: int = 150,
    min_span_vx: float = 384.0,
    min_area_vx2: float = 120_000.0,
    min_sheets_per_cube: int = 4,
    seed: int = 202661,
) -> dict:
    """Build a leak-free, spatially-clustered train/val manifest of 384³ cubes using ONLY large atlas30k surfaces."""
    idx = json.loads(index_path.read_text())
    scrolls = idx["scrolls"]

    large_patches_by_si: list[list[dict]] = []
    holdout_boxes_by_si: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for s in scrolls:
        large_patches_by_si.append([
            p for p in s.get("patches", [])
            if _is_large_atlas_patch(p, min_span_vx=min_span_vx, min_area_vx2=min_area_vx2)
        ])
        hb = []
        for b in s.get("holdout_boxes", []):
            hb.append((np.asarray(b[0], dtype=np.float32), np.asarray(b[1], dtype=np.float32)))
        holdout_boxes_by_si.append(hb)

    def _overlaps_holdout(si: int, origin_zyx: tuple[int, int, int]) -> bool:
        oz, oy, ox = origin_zyx
        c0_xyz = np.array([ox, oy, oz], dtype=np.float32)
        c1_xyz = c0_xyz + 384.0
        for h0, h1 in holdout_boxes_by_si[si]:
            if ((h1 > c0_xyz) & (h0 < c1_xyz)).all():
                return True
        return False

    def _collect_atlas_candidates(windows: list[dict], *, is_val: bool) -> dict[int, list[tuple[int, int, int, int]]]:
        by_si: dict[int, dict[tuple[int, int, int], int]] = defaultdict(dict)
        for w in windows:
            si = int(w["scroll_idx"])
            x, y, z = w["low_xyz"]
            ox = ((x - 96) // 96) * 96
            oy = ((y - 96) // 96) * 96
            oz = ((z - 96) // 96) * 96
            vshape = scrolls[si]["vol_shape_zyx"]
            if oz < 96 or oy < 96 or ox < 96:
                continue
            if oz + 480 > vshape[0] or oy + 480 > vshape[1] or ox + 480 > vshape[2]:
                continue
            origin_zyx = (int(oz), int(oy), int(ox))
            if not is_val and _overlaps_holdout(si, origin_zyx):
                continue
            if origin_zyx in by_si[si]:
                continue
            patches = large_patches_by_si[si]
            c0 = np.array([ox, oy, oz], dtype=np.float32)
            c1 = c0 + 384.0
            n_ov = 0
            for p in patches:
                if not is_val and p.get("held_out", False):
                    continue
                if ((np.asarray(p["bbox_max"]) > c0) & (np.asarray(p["bbox_min"]) < c1)).all():
                    n_ov += 1
            if n_ov >= min_sheets_per_cube:
                by_si[si][origin_zyx] = n_ov

        out: dict[int, list[tuple[int, int, int, int]]] = {}
        for si, mp in by_si.items():
            items = [(oz, oy, ox, cnt) for (oz, oy, ox), cnt in mp.items()]
            items.sort(key=lambda t: (t[0] // 192, t[1] // 192, t[2] // 192, -t[3]))
            out[si] = items
        return out

    def _select_balanced(cands_by_si: dict[int, list[tuple[int, int, int, int]]], target_n: int, *, min_sep_vx: int = 192) -> list[dict]:
        active_sis = sorted([si for si, lst in cands_by_si.items() if lst])
        if not active_sis:
            return []
        filtered: dict[int, list[tuple[int, int, int, int]]] = {}
        for si in active_sis:
            grid_best: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
            for item in cands_by_si[si]:
                k = (item[0] // min_sep_vx, item[1] // min_sep_vx, item[2] // min_sep_vx)
                if k not in grid_best or item[3] > grid_best[k][3]:
                    grid_best[k] = item
            lst = sorted(grid_best.values(), key=lambda t: (t[0] // 384, t[1] // 384, t[2] // 384))
            filtered[si] = lst

        weights = np.array([math.sqrt(len(filtered[si])) for si in active_sis], dtype=np.float64)
        quotas = np.maximum(1, np.floor(target_n * weights / weights.sum()).astype(int))
        quotas = np.minimum(quotas, [len(filtered[si]) for si in active_sis])
        while quotas.sum() < min(target_n, sum(len(filtered[si]) for si in active_sis)):
            room = np.array([len(filtered[si]) - q for si, q in zip(active_sis, quotas)])
            if not (room > 0).any():
                break
            quotas[int(np.argmax(room))] += 1

        chosen = []
        for si, q in zip(active_sis, quotas):
            lst = filtered[si]
            if q >= len(lst):
                sub = lst
            else:
                chunk = min(6, max(1, q // 3))
                n_chunks = max(1, (q + chunk - 1) // chunk)
                starts = np.linspace(0, max(0, len(lst) - chunk), n_chunks, dtype=int)
                picked_idx = []
                for st in starts:
                    for j in range(st, min(len(lst), st + chunk)):
                        if j not in picked_idx:
                            picked_idx.append(j)
                sub = [lst[j] for j in picked_idx[:q]]
            for oz, oy, ox, cnt in sub:
                chosen.append({
                    "source": "atlas30k",
                    "scroll_idx": int(si),
                    "scroll": scrolls[si]["scroll"],
                    "origin_zyx": [int(oz), int(oy), int(ox)],
                    "n_est_sheets": int(cnt),
                })
        return chosen

    atlas_tr_cands = _collect_atlas_candidates(idx["train_windows"], is_val=False)
    atlas_va_cands = _collect_atlas_candidates(idx["val_windows"], is_val=True)
    train_cubes = _select_balanced(atlas_tr_cands, n_train, min_sep_vx=192)
    val_cubes = _select_balanced(atlas_va_cands, n_val, min_sep_vx=192)

    train_cubes.sort(key=lambda c: (c["scroll_idx"], c["origin_zyx"][0] // 192, c["origin_zyx"][1] // 192, c["origin_zyx"][2] // 192))
    val_cubes.sort(key=lambda c: (c["scroll_idx"], c["origin_zyx"][0] // 192, c["origin_zyx"][1] // 192, c["origin_zyx"][2] // 192))

    return {
        "index_path": str(index_path),
        "min_span_vx": float(min_span_vx),
        "min_area_vx2": float(min_area_vx2),
        "train": train_cubes,
        "val": val_cubes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_cache"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--vol-cache-dir", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--n-train", type=int, default=1050)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--min-span-vx", type=float, default=384.0)
    ap.add_argument("--min-area-vx2", type=float, default=120000.0)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--splits", nargs="*", default=["val", "train"])
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print(f"[cache] Loaded existing manifest: train={len(manifest['train'])}, val={len(manifest['val'])}", flush=True)
    else:
        manifest = build_cube_manifest(
            args.index,
            n_train=args.n_train, n_val=args.n_val,
            min_span_vx=args.min_span_vx, min_area_vx2=args.min_area_vx2,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2))
        n_tr_sc = len({c["scroll"] for c in manifest["train"]})
        n_va_sc = len({c["scroll"] for c in manifest["val"]})
        print(
            f"[cache] Built atlas30k-large manifest (span>={args.min_span_vx:.0f}, area>={args.min_area_vx2:.0f}): "
            f"train={len(manifest['train'])} ({n_tr_sc} scrolls), val={len(manifest['val'])} ({n_va_sc} scrolls)",
            flush=True,
        )

    idx_data = json.loads(args.index.read_text())
    scrolls = idx_data["scrolls"]
    min_span_vx = float(manifest.get("min_span_vx", args.min_span_vx))
    min_area_vx2 = float(manifest.get("min_area_vx2", args.min_area_vx2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    cfg = dict(ck["cfg"])
    model = build_v9_model(
        dict(cfg, phase_snap_triton=(device.type == "cuda"), triton_attention_48=(device.type == "cuda")),
        init_backbone="none",
        grad_checkpointing=False,
    )
    model.load_state_dict(ck["ema_model"], strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        model.enable_channels_last_3d()
    del ck

    mem_cache = MemoryCache(4096 << 20)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    surf_cache: OrderedDict[str, vc_tifxyz.TifxyzSurface] = OrderedDict()

    def get_surf(path_str: str) -> vc_tifxyz.TifxyzSurface:
        if path_str in surf_cache:
            surf_cache.move_to_end(path_str)
            return surf_cache[path_str]
        s = vc_tifxyz.read(path_str)
        surf_cache[path_str] = s
        while len(surf_cache) > 512:
            surf_cache.popitem(last=False)
        return s

    t_start = time.monotonic()
    total_done = 0
    total_new_tiles = 0

    try:
        for split in args.splits:
            split_dir = args.out / split
            split_dir.mkdir(parents=True, exist_ok=True)
            entries = manifest[split]
            print(f"\n=== Precomputing split='{split}' ({len(entries)} cubes) ===", flush=True)

            by_scroll: dict[int, list[tuple[int, dict]]] = defaultdict(list)
            for idx_i, ent in enumerate(entries):
                cube_path = split_dir / f"cube_{idx_i:05d}.pt"
                if cube_path.exists():
                    continue
                by_scroll[ent["scroll_idx"]].append((idx_i, ent))

            for si in sorted(by_scroll.keys()):
                todo_cubes = by_scroll[si]
                sc_info = scrolls[si]
                lvl = int(sc_info.get("volume_level", 0))
                grp = open_group(
                    sc_info["volume"],
                    cache_dir=args.vol_cache_dir,
                    memory_cache=mem_cache,
                    cache_writes=True,
                    threads=8,
                    connections=8,
                )
                vol, ctx_vol = grp.level(lvl), grp.level(lvl + 1)
                tile_cache = ScrollTileCache(max_tiles_ram=360)
                cand_patches = [
                    p for p in sc_info.get("patches", [])
                    if _is_large_atlas_patch(p, min_span_vx=min_span_vx, min_area_vx2=min_area_vx2)
                ]

                for idx_i, ent in todo_cubes:
                    cube_path = split_dir / f"cube_{idx_i:05d}.pt"
                    if cube_path.exists():
                        continue
                    oz, oy, ox = ent["origin_zyx"]
                    c0_xyz = np.array([ox, oy, oz], dtype=np.float32)
                    c1_xyz = c0_xyz + 384.0

                    sheets = []
                    for p in cand_patches:
                        if split == "train" and p.get("held_out", False):
                            continue
                        if not ((np.asarray(p["bbox_max"]) > c0_xyz) & (np.asarray(p["bbox_min"]) < c1_xyz)).all():
                            continue
                        try:
                            s_obj = get_surf(p["path"])
                            pn = _sample_surface_points_and_normals(s_obj, c0_xyz, c1_xyz, pad_vx=16.0, target_step_vx=2.0)
                            if pn is None:
                                continue
                            rast = rasterize_sheet_collar_96(pn[0], pn[1], (oz, oy, ox), grid_n=96, step_vx=4.0, collar_vx=10.0)
                            if rast is None:
                                continue
                            flat_idx, sdf_vx, n_on = rast
                            if n_on < 100:
                                continue
                            sheets.append({
                                "idx": torch.from_numpy(flat_idx),
                                "sdf_vx": torch.from_numpy(sdf_vx),
                                "n_on": int(n_on),
                                "is_full_span": False,
                            })
                        except Exception:
                            continue

                    if len(sheets) < 2:
                        continue
                    sheets.sort(key=lambda d: d["n_on"], reverse=True)
                    sheets = sheets[:48]

                    tile_origins = [
                        (oz + dz * 96, oy + dy * 96, ox + dx * 96)
                        for dz in (0, 1, 2)
                        for dy in (0, 1, 2)
                        for dx in (0, 1, 2)
                    ]
                    before_misses = sum(1 for o in tile_origins if o not in tile_cache.cache)
                    t_map = predict_tiles_with_features(
                        model, vol, ctx_vol, tile_origins, tile_cache, pool,
                        device=device, batch_size=args.batch_size, side=192,
                    )
                    total_new_tiles += before_misses
                    assembled = assemble_384_cube((oz, oy, ox), t_map)
                    if assembled is None:
                        continue
                    preds_96, y24_48, y96_48, mean_sa = assembled

                    payload = {
                        "preds_96": torch.from_numpy(preds_96),
                        "y24_48": torch.from_numpy(y24_48),
                        "y96_48": torch.from_numpy(y96_48),
                        "sheets": sheets,
                        "meta": {
                            "scroll": sc_info["scroll"],
                            "scroll_idx": int(si),
                            "source": "atlas30k",
                            "origin_zyx": [int(oz), int(oy), int(ox)],
                            "sign_agree": round(mean_sa, 4),
                            "n_sheets": len(sheets),
                        },
                    }
                    tmp = cube_path.with_suffix(".tmp.pt")
                    torch.save(payload, tmp)
                    tmp.replace(cube_path)
                    total_done += 1

                    if total_done % 10 == 0 or total_done <= 5:
                        dt = time.monotonic() - t_start
                        print(
                            f"  [{split}] done={total_done} ({sc_info['scroll']} #{idx_i:05d}) "
                            f"sheets={len(sheets):2d} new_tiles={before_misses:2d}/27 sa={mean_sa*100:.1f}% "
                            f"({dt:.1f}s, {dt/max(1,total_done):.2f}s/cube, tot_tiles={total_new_tiles})",
                            flush=True,
                        )
    finally:
        pool.shutdown(wait=False)
    print(f"\n[DONE] Precomputed {total_done} cubes ({total_new_tiles} tiles) in {time.monotonic()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
