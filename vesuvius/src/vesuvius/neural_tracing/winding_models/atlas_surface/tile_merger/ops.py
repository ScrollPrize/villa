"""Core tensor ops for the 3x3x3 (448^3 native / 224^3 half-res) unblended tile merger.

All spatial and channel coordinates are standardized to `(z, y, x)`.
Takes 27 raw `96^3` half-res tiles straight out of `AtlasV9Model`, aligns them locally
within the block (no `infer_volume.py` required), and packs explicit unblended conflict
channels + geometry into a `(28, 224, 224, 224)` feature volume.
"""
from __future__ import annotations

import functools
import heapq
import math

import numpy as np
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.model import normalize_ct

GRID_N = 3
NUM_TILES = GRID_N ** 3  # 27
TILE_NATIVE_SIDE = 192
TILE_NATIVE_STRIDE = 128
BLOCK_NATIVE_SIDE = TILE_NATIVE_SIDE + (GRID_N - 1) * TILE_NATIVE_STRIDE  # 448

TILE_HALF_SIDE = TILE_NATIVE_SIDE // 2        # 96
TILE_HALF_STRIDE = TILE_NATIVE_STRIDE // 2    # 64
BLOCK_HALF_SIDE = BLOCK_NATIVE_SIDE // 2      # 224

# 3 (phi_ref/8, cos, sin) + 2 (w_ref, conf_ref)
# + 3*4 (top-3 competing tiles: dphi, w, band, conf)
# + 4 (max_abs_diff, std_phi, R_tiles, count/8)
# + 1 (ct_norm) + 1 (band_mean) + 5 (Q_mean) = 28 channels
TOP_COMPETITORS = 3
MERGER_IN_CHANNELS = 3 + 2 + TOP_COMPETITORS * 4 + 4 + 1 + 1 + 5  # 28


@functools.lru_cache(maxsize=8)
def tile_interior_taper_np(side: int = TILE_HALF_SIDE) -> np.ndarray:
    """Raised-cosine interiority weight in [1e-3, 1] on a `side^3` tile (1 at center, 1e-3 at borders)."""
    t = np.sin(np.pi * (np.arange(side, dtype=np.float32) + 0.5) / float(side)) ** 2
    w = (t[:, None, None] * t[None, :, None] * t[None, None, :]).astype(np.float32)
    return np.maximum(w, 1e-3)


@functools.lru_cache(maxsize=8)
def _tile_interior_taper_torch(side: int, device_str: str) -> torch.Tensor:
    return torch.from_numpy(tile_interior_taper_np(side)).to(torch.device(device_str))


def tile_grid_coords(tile_idx: int) -> tuple[int, int, int]:
    """Map linear tile index `0..26` -> `(gz, gy, gx)` in `{0, 1, 2}^3`."""
    gz = tile_idx // (GRID_N * GRID_N)
    rem = tile_idx % (GRID_N * GRID_N)
    return gz, rem // GRID_N, rem % GRID_N


def tile_linear_index(gz: int, gy: int, gx: int) -> int:
    return (gz * GRID_N + gy) * GRID_N + gx


def _pairwise_relation_np(
    phi_a: np.ndarray,
    band_a: np.ndarray,
    ct_a: np.ndarray,
    phi_b: np.ndarray,
    band_b: np.ndarray,
    ct_b: np.ndarray,
) -> tuple[float, int, int] | None:
    """Estimate `phi_a ~= s * phi_b + k` on the common band-active overlap.

    Returns `(confidence_weight, sign, integer_k)` or `None` if too few active voxels or ambiguous sign.
    """
    mask = (np.minimum(band_a, band_b) > 0.18) & (ct_a > 0) & (ct_b > 0)
    n = int(np.count_nonzero(mask))
    if n < 24:
        # Fallback: relax band threshold on sparse/air-heavy regions
        mask = (np.minimum(band_a, band_b) > 0.08) & (ct_a > 0) & (ct_b > 0)
        n = int(np.count_nonzero(mask))
        if n < 16:
            return None
    x = phi_a[mask].astype(np.float32)
    y = phi_b[mask].astype(np.float32)
    scores = []
    for s in (1, -1):
        delta = x - s * y
        k = int(np.rint(float(np.median(delta))))
        res = np.abs(delta - float(k))
        inlier = float(np.maximum(0.0, 1.0 - res / 0.35).mean())
        scores.append((inlier, s, k))
    (best_s, s, k), (other_s, _, _) = sorted(scores, reverse=True)
    margin = best_s - other_s
    if best_s < 0.25 or margin < 0.03:
        return None
    return float(margin * math.sqrt(n)), int(s), int(k)


def compute_tile_agreement_torch(
    phi_aligned: torch.Tensor,
    band_tiles: torch.Tensor,
    ct_tiles: torch.Tensor,
    present: torch.Tensor,
    *,
    tile_side: int = TILE_HALF_SIDE,
    tile_stride: int = TILE_HALF_STRIDE,
    tol: float = 0.35,
) -> torch.Tensor:
    """Compute per-tile neighbor-agreement score in `[0, 1]` directly from the 27 input tiles.

    100% identical at train and inference time (uses ONLY input `phi_aligned`, `band_tiles`, `ct_tiles`).
    A tile agreeing with all its face-adjacent neighbors gets ~1.0; a slipped outlier tile gets ~0.0.
    Supports unbatched `(27, S, S, S)` or batched `(B, 27, S, S, S)`.
    """
    unbatched = phi_aligned.ndim == 4
    if unbatched:
        phi_aligned = phi_aligned.unsqueeze(0)
        band_tiles = band_tiles.unsqueeze(0)
        ct_tiles = ct_tiles.unsqueeze(0)
        present = present.unsqueeze(0)

    bsz = int(phi_aligned.shape[0])
    dev = phi_aligned.device
    ov = tile_side - tile_stride
    score_sum = torch.zeros((bsz, NUM_TILES), dtype=torch.float32, device=dev)
    edge_cnt = torch.zeros((bsz, NUM_TILES), dtype=torch.float32, device=dev)

    for gz in range(GRID_N):
        for gy in range(GRID_N):
            for gx in range(GRID_N):
                a = tile_linear_index(gz, gy, gx)
                for axis in range(3):
                    cb = [gz, gy, gx]
                    cb[axis] += 1
                    if cb[axis] >= GRID_N:
                        continue
                    b = tile_linear_index(*cb)
                    both = present[:, a] & present[:, b]
                    if not bool(both.any()):
                        continue
                    sl_a = [slice(None)] * 3
                    sl_b = [slice(None)] * 3
                    sl_a[axis] = slice(tile_stride, tile_side)
                    sl_b[axis] = slice(0, ov)
                    sub = [slice(None, None, 2)] * 3
                    sub[axis] = slice(None)
                    pa = phi_aligned[:, a][(slice(None), *sl_a)][(slice(None), *sub)].float()
                    pb = phi_aligned[:, b][(slice(None), *sl_b)][(slice(None), *sub)].float()
                    ba = band_tiles[:, a][(slice(None), *sl_a)][(slice(None), *sub)].float()
                    bb = band_tiles[:, b][(slice(None), *sl_b)][(slice(None), *sub)].float()
                    ca = ct_tiles[:, a][(slice(None), *sl_a)][(slice(None), *sub)] > 0
                    cb_m = ct_tiles[:, b][(slice(None), *sl_b)][(slice(None), *sub)] > 0

                    fg = ca & cb_m
                    m = (torch.minimum(ba, bb) > 0.15) & fg
                    cnt = m.flatten(1).sum(dim=1)
                    need_fb = cnt < 16
                    if bool(need_fb.any()):
                        m_fb = (torch.minimum(ba, bb) > 0.05) & fg
                        m = torch.where(need_fb[:, None, None, None], m_fb, m)
                        cnt = m.flatten(1).sum(dim=1)
                        still_low = cnt < 8
                        if bool(still_low.any()):
                            m = torch.where(still_low[:, None, None, None], fg, m)
                            cnt = m.flatten(1).sum(dim=1)

                    has_edge = both & (cnt >= 8)
                    if not bool(has_edge.any()):
                        continue
                    agree = ((pa - pb).abs() < float(tol)) & m
                    frac = agree.flatten(1).float().sum(dim=1) / cnt.float().clamp_min(1.0)
                    w_e = has_edge.float()
                    score_sum[:, a] += frac * w_e
                    score_sum[:, b] += frac * w_e
                    edge_cnt[:, a] += w_e
                    edge_cnt[:, b] += w_e

    out = torch.where(edge_cnt > 0.5, score_sum / edge_cnt.clamp_min(1.0), present.float())
    return out[0] if unbatched else out


def align_block_tiles(
    phi_tiles: np.ndarray,
    band_tiles: np.ndarray,
    ct_tiles: np.ndarray,
    present: np.ndarray,
    *,
    tile_side: int = TILE_HALF_SIDE,
    tile_stride: int = TILE_HALF_STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Locally align a `3x3x3` block of raw `AtlasV9Model` tiles via MST + cycle coordinate descent.

    Args:
      phi_tiles: `(27, S, S, S)` float32 raw unaligned tile phases
      band_tiles: `(27, S, S, S)` float32 probabilities in `[0, 1]`
      ct_tiles: `(27, S, S, S)` uint8 or float32 raw half-res CT (`> 0` foreground)
      present: `(27,)` bool mask indicating valid non-empty tiles

    Returns:
      `signs: (27,) int8` in `{+1, -1}`,
      `offsets: (27,) int32` integer turn shifts so `aligned_t = signs[t]*phi_t + offsets[t]`,
      `align_conf: (27,) float32` in `[0, 1]` (post-alignment per-tile neighbor agreement),
      `k0: int` integer center offset subtracted from all tiles so values stay near 0.
    """
    ov = tile_side - tile_stride  # 32 half-res voxels
    edges: dict[int, list[tuple[float, float, int, int, int]]] = {i: [] for i in range(NUM_TILES)}
    undir_edges: list[tuple[int, int, float, int, int]] = []

    # Check all 54 undirected face-adjacent pairs (every (a, b) with b = a + e_axis)
    for gz in range(GRID_N):
        for gy in range(GRID_N):
            for gx in range(GRID_N):
                a = tile_linear_index(gz, gy, gx)
                if not present[a]:
                    continue
                for axis in range(3):
                    coords_b = [gz, gy, gx]
                    coords_b[axis] += 1
                    if coords_b[axis] >= GRID_N:
                        continue
                    b = tile_linear_index(*coords_b)
                    if not present[b]:
                        continue
                    sl_a = [slice(None)] * 3
                    sl_b = [slice(None)] * 3
                    sl_a[axis] = slice(tile_stride, tile_side)
                    sl_b[axis] = slice(0, ov)
                    sa, sb = tuple(sl_a), tuple(sl_b)
                    # Subsample by 2 on the two transverse axes for ultra-fast <0.5ms alignment
                    sub = [slice(None, None, 2)] * 3
                    sub[axis] = slice(None)
                    sub_t = tuple(sub)
                    rel = _pairwise_relation_np(
                        phi_tiles[a][sa][sub_t], band_tiles[a][sa][sub_t], ct_tiles[a][sa][sub_t],
                        phi_tiles[b][sb][sub_t], band_tiles[b][sb][sub_t], ct_tiles[b][sb][sub_t],
                    )
                    if rel is not None:
                        w, s, k = rel
                        conf = float(min(1.0, w / 25.0))
                        edges[a].append((-w, conf, b, s, k))
                        edges[b].append((-w, conf, a, s, -s * k))
                        undir_edges.append((a, b, w, s, k))

    signs = np.ones((NUM_TILES,), dtype=np.int8)
    offsets = np.zeros((NUM_TILES,), dtype=np.int32)
    align_conf = np.zeros((NUM_TILES,), dtype=np.float32)

    center = tile_linear_index(1, 1, 1)
    if present[center]:
        root = center
    else:
        masses = [float(band_tiles[i].sum()) if present[i] else -1.0 for i in range(NUM_TILES)]
        root = int(np.argmax(masses))
        if masses[root] < 0:
            return signs, offsets, align_conf, 0

    # Stage 1: Maximum-spanning-tree initialization
    visited: set[int] = set()
    heap: list[tuple[float, float, int, int, int]] = [(0.0, 1.0, root, 1, 0)]
    while heap:
        _, path_conf, u, su, cu = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        signs[u] = su
        offsets[u] = cu
        align_conf[u] = path_conf
        for neg_w, e_conf, v, s_uv, k_uv in edges[u]:
            if v not in visited:
                heapq.heappush(heap, (neg_w, min(path_conf, e_conf), v, su * s_uv, cu + su * k_uv))

    # Stage 2: Cycle-consistent coordinate descent over all 54 face edges (fixes MST cycle drift)
    if undir_edges:
        for _ in range(12):
            changed = False
            for u in range(NUM_TILES):
                if not present[u] or u == root:
                    continue
                best_sc = -1.0
                best_su = int(signs[u])
                best_ou = int(offsets[u])
                for cand_s in (1, -1):
                    votes: dict[int, float] = {}
                    for a, b, w, s_ab, k_ab in undir_edges:
                        if a == u:
                            if cand_s * s_ab == int(signs[b]):
                                ov_cand = int(offsets[b]) - cand_s * k_ab
                                votes[ov_cand] = votes.get(ov_cand, 0.0) + w
                        elif b == u:
                            if int(signs[a]) * s_ab == cand_s:
                                ov_cand = int(offsets[a]) + int(signs[a]) * k_ab
                                votes[ov_cand] = votes.get(ov_cand, 0.0) + w
                    if not votes:
                        continue
                    top_o, top_sc = max(votes.items(), key=lambda kv: kv[1])
                    if top_sc > best_sc + 1e-6:
                        best_sc = top_sc
                        best_su, best_ou = cand_s, top_o
                if best_su != int(signs[u]) or best_ou != int(offsets[u]):
                    signs[u] = best_su
                    offsets[u] = best_ou
                    changed = True
            if not changed:
                break

    # Integer-center on the anchor tile's foreground so input magnitudes stay O(1)
    fg_root = ct_tiles[root] > 0
    if np.any(fg_root):
        aligned_root = float(signs[root]) * phi_tiles[root][fg_root] + float(offsets[root])
        k0 = int(np.rint(float(np.median(aligned_root))))
    else:
        k0 = 0
    offsets = offsets - k0

    # Populate align_conf with actual post-alignment per-tile neighbor agreement
    phi_al = signs[:, None, None, None].astype(np.float32) * phi_tiles.astype(np.float32) + offsets[:, None, None, None].astype(np.float32)
    agree = compute_tile_agreement_torch(
        torch.from_numpy(phi_al),
        torch.from_numpy(band_tiles.astype(np.float32)),
        torch.from_numpy(ct_tiles),
        torch.from_numpy(present.astype(bool)),
        tile_side=tile_side,
        tile_stride=tile_stride,
    ).numpy()
    return signs, offsets, agree.astype(np.float32), k0


def corrupt_block_tiles(
    phi_aligned: np.ndarray,
    band_tiles: np.ndarray,
    ct_tiles: np.ndarray,
    present: np.ndarray,
    align_conf: np.ndarray,
    rng: np.random.Generator,
    *,
    p_corrupt: float = 0.80,
    max_corrupt_tiles: int = 3,
    allow_center_corrupt: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inject realistic unblended tile-seam failures into aligned tiles for Merger training.

    Corruption modes (matching real Pass-1 failure modes, all within `max_delta_turns=3.5`):
      - `whole_slip`: whole-tile integer slip `±1` (85%) or `±2` (15%) wraps
      - `half_slip`: smooth sigmoid half-tile `±1` wrap slip (internal branch cut / missed wrap!)
      - `local_warp`: 3D Gaussian phase pinch/warp (`±0.45..1.25` turns, radius 16..36 half-res vx)

    Returns `(phi_out, band_out, present_out, conf_out, tile_corrupted_mask_27)`.
    """
    phi_out = phi_aligned.copy()
    band_out = band_tiles.copy()
    present_out = present.copy()
    conf_out = align_conf.copy()
    corrupted_tile = np.zeros((NUM_TILES,), dtype=bool)

    if rng.random() >= p_corrupt:
        return phi_out, band_out, present_out, conf_out, corrupted_tile

    avail = np.flatnonzero(present_out)
    if avail.size < 3:
        return phi_out, band_out, present_out, conf_out, corrupted_tile

    center = tile_linear_index(1, 1, 1)
    if not allow_center_corrupt:
        avail = avail[avail != center]
    if avail.size == 0:
        return phi_out, band_out, present_out, conf_out, corrupted_tile

    n_pick = int(rng.integers(1, min(max_corrupt_tiles, int(avail.size) - 1) + 1))
    picked = rng.choice(avail, size=n_pick, replace=False)
    s = phi_out.shape[-1]
    coords_1d = np.arange(s, dtype=np.float32)

    for ti in picked:
        ti = int(ti)
        corrupted_tile[ti] = True
        mode = str(rng.choice(
            ["whole_slip", "half_slip", "local_warp"],
            p=[0.40, 0.35, 0.25],
        ))
        if mode == "whole_slip":
            delta = float(rng.choice([-2, -1, 1, 2], p=[0.075, 0.425, 0.425, 0.075]))
            phi_out[ti] += delta
        elif mode == "half_slip":
            # Smooth sigmoid ramp along a random 3D normal splitting the tile
            nrm = rng.normal(size=3).astype(np.float32)
            nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
            mid = rng.uniform(0.25 * s, 0.75 * s, size=3).astype(np.float32)
            width = float(rng.uniform(4.0, 12.0))
            delta = float(rng.choice([-1.0, 1.0]))
            proj = (
                (coords_1d[:, None, None] - mid[0]) * nrm[0]
                + (coords_1d[None, :, None] - mid[1]) * nrm[1]
                + (coords_1d[None, None, :] - mid[2]) * nrm[2]
            )
            ramp = 1.0 / (1.0 + np.exp(-np.clip(proj / width, -20.0, 20.0)))
            phi_out[ti] += delta * ramp.astype(np.float32)
        elif mode == "local_warp":
            ctr = rng.uniform(0.15 * s, 0.85 * s, size=3).astype(np.float32)
            sigma = float(rng.uniform(16.0, 36.0))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.25))
            d2 = (
                (coords_1d[:, None, None] - ctr[0]) ** 2
                + (coords_1d[None, :, None] - ctr[1]) ** 2
                + (coords_1d[None, None, :] - ctr[2]) ** 2
            )
            phi_out[ti] += (amp * np.exp(-0.5 * d2 / (sigma * sigma))).astype(np.float32)

    return phi_out, band_out, present_out, conf_out, corrupted_tile


@torch.no_grad()
def compute_clean_reference(
    phi_clean: torch.Tensor,
    band_tiles: torch.Tensor,
    ct_tiles: torch.Tensor,
    present: torch.Tensor,
    *,
    tile_side: int = TILE_HALF_SIDE,
    tile_stride: int = TILE_HALF_STRIDE,
    min_tile_agree: float = 0.70,
    max_clean_spread: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-VRAM helper returning `(phi_ref_clean, clean_reliable)` for dense restoration targets.

    `clean_reliable` is True ONLY at voxels whose clean owning tile agrees with its neighbors
    (`>= min_tile_agree`) AND where all overlapping clean tiles agree (`max_phi - min_phi < max_clean_spread`).
    Pre-existing real Pass-1 conflicts are automatically excluded so dense restoration never
    contradicts ground-truth `winding_loss`.
    """
    unbatched = phi_clean.ndim == 4
    if unbatched:
        phi_clean = phi_clean.unsqueeze(0)
        band_tiles = band_tiles.unsqueeze(0)
        ct_tiles = ct_tiles.unsqueeze(0)
        present = present.unsqueeze(0)
    bsz = int(phi_clean.shape[0])
    dev = phi_clean.device
    full = tile_side + (GRID_N - 1) * tile_stride
    taper = _tile_interior_taper_torch(tile_side, str(dev))
    clean_agree = compute_tile_agreement_torch(
        phi_clean, band_tiles, ct_tiles, present, tile_side=tile_side, tile_stride=tile_stride
    )  # (B, 27)

    best_w = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    best_phi = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    best_agree = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    min_phi = torch.full((bsz, full, full, full), float("inf"), dtype=torch.float32, device=dev)
    max_phi = torch.full((bsz, full, full, full), float("-inf"), dtype=torch.float32, device=dev)

    for ti in range(NUM_TILES):
        pres_t = present[:, ti].view(bsz, 1, 1, 1)
        if not bool(pres_t.any()):
            continue
        gz, gy, gx = tile_grid_coords(ti)
        z0, y0, x0 = gz * tile_stride, gy * tile_stride, gx * tile_stride
        sl = (slice(z0, z0 + tile_side), slice(y0, y0 + tile_side), slice(x0, x0 + tile_side))
        fg_t = pres_t & (ct_tiles[:, ti] > 0)
        if not bool(fg_t.any()):
            continue
        phi_t = phi_clean[:, ti].float()
        w_t = taper[None] * fg_t.float()
        better = w_t > best_w[:, sl[0], sl[1], sl[2]]
        if bool(better.any()):
            best_w[:, sl[0], sl[1], sl[2]] = torch.where(better, w_t, best_w[:, sl[0], sl[1], sl[2]])
            best_phi[:, sl[0], sl[1], sl[2]] = torch.where(better, phi_t, best_phi[:, sl[0], sl[1], sl[2]])
            ag_t = clean_agree[:, ti].view(bsz, 1, 1, 1).expand_as(phi_t)
            best_agree[:, sl[0], sl[1], sl[2]] = torch.where(better, ag_t, best_agree[:, sl[0], sl[1], sl[2]])
        cur_min = min_phi[:, sl[0], sl[1], sl[2]]
        cur_max = max_phi[:, sl[0], sl[1], sl[2]]
        min_phi[:, sl[0], sl[1], sl[2]] = torch.where(fg_t, torch.minimum(cur_min, phi_t), cur_min)
        max_phi[:, sl[0], sl[1], sl[2]] = torch.where(fg_t, torch.maximum(cur_max, phi_t), cur_max)

    has_fg = best_w > 0.0
    spread = torch.where(has_fg, max_phi - min_phi, torch.zeros_like(best_phi))
    reliable = has_fg & (best_agree >= float(min_tile_agree)) & (spread < float(max_clean_spread))
    phi_out = best_phi.unsqueeze(1)
    rel_out = reliable.unsqueeze(1)
    if unbatched:
        return phi_out[0], rel_out[0]
    return phi_out, rel_out


@torch.no_grad()
def compute_reference_phase(
    phi_aligned: torch.Tensor,
    ct_tiles: torch.Tensor,
    present: torch.Tensor,
    *,
    tile_side: int = TILE_HALF_SIDE,
    tile_stride: int = TILE_HALF_STRIDE,
) -> torch.Tensor:
    """Fast low-VRAM helper returning only `(B, 1, 224, 224, 224)` highest-interiority `phi_ref`."""
    unbatched = phi_aligned.ndim == 4
    if unbatched:
        phi_aligned = phi_aligned.unsqueeze(0)
        ct_tiles = ct_tiles.unsqueeze(0)
        present = present.unsqueeze(0)
    bsz = int(phi_aligned.shape[0])
    dev = phi_aligned.device
    full = tile_side + (GRID_N - 1) * tile_stride
    taper = _tile_interior_taper_torch(tile_side, str(dev))
    best_w = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    best_phi = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    for ti in range(NUM_TILES):
        pres_t = present[:, ti].view(bsz, 1, 1, 1)
        if not bool(pres_t.any()):
            continue
        gz, gy, gx = tile_grid_coords(ti)
        z0, y0, x0 = gz * tile_stride, gy * tile_stride, gx * tile_stride
        sl = (slice(z0, z0 + tile_side), slice(y0, y0 + tile_side), slice(x0, x0 + tile_side))
        fg_t = pres_t & (ct_tiles[:, ti] > 0)
        w_t = taper[None] * fg_t.float()
        better = w_t > best_w[:, sl[0], sl[1], sl[2]]
        if bool(better.any()):
            best_w[:, sl[0], sl[1], sl[2]] = torch.where(better, w_t, best_w[:, sl[0], sl[1], sl[2]])
            best_phi[:, sl[0], sl[1], sl[2]] = torch.where(
                better, phi_aligned[:, ti].float(), best_phi[:, sl[0], sl[1], sl[2]]
            )
    out = best_phi.unsqueeze(1)
    return out[0] if unbatched else out


@torch.no_grad()
def pack_block_features(
    phi_aligned: torch.Tensor,
    band_tiles: torch.Tensor,
    q_tiles: torch.Tensor,
    ct_tiles: torch.Tensor,
    present: torch.Tensor,
    align_conf: torch.Tensor,
    *,
    tile_side: int = TILE_HALF_SIDE,
    tile_stride: int = TILE_HALF_STRIDE,
    corrupted_tile: torch.Tensor | None = None,
    x_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Pack 27 locally-aligned unblended tiles into the 28-channel `224^3` Merger input.

    Supports single block (`(27, S, S, S)`) or batched (`(B, 27, S, S, S)`).
    Works identically on CPU and CUDA.

    Returns dict with:
      - `x`: `(B, 28, 224, 224, 224)` float32 input feature volume
      - `phi_ref`: `(B, 1, 224, 224, 224)` float32 reference phase (most-central tile at each voxel)
      - `valid_mask`: `(B, 1, 224, 224, 224)` bool (`ct > 0` and covered by >= 1 present tile)
      - `overlap_mask`: `(B, 1, 224, 224, 224)` bool (covered by >= 2 present tiles)
      - `agree_mask`: `(B, 1, 224, 224, 224)` bool (high-agreement uncorrupted voxels for anchor reg)
      - `corrupted_mask`: `(B, 1, 224, 224, 224)` bool (voxels touched by any synthetically corrupted tile)
    """
    unbatched = phi_aligned.ndim == 4
    if unbatched:
        phi_aligned = phi_aligned.unsqueeze(0)
        band_tiles = band_tiles.unsqueeze(0)
        q_tiles = q_tiles.unsqueeze(0)
        ct_tiles = ct_tiles.unsqueeze(0)
        present = present.unsqueeze(0)
        align_conf = align_conf.unsqueeze(0)
        if corrupted_tile is not None:
            corrupted_tile = corrupted_tile.unsqueeze(0)

    bsz = int(phi_aligned.shape[0])
    dev = phi_aligned.device
    full = tile_side + (GRID_N - 1) * tile_stride  # 224
    taper = _tile_interior_taper_torch(tile_side, str(dev))  # (96, 96, 96)

    # Always compute live per-tile neighbor agreement from the actual input tiles
    # (100% identical at train and inference; immediately identifies outlier tiles across the 3x3x3 graph)
    live_conf = compute_tile_agreement_torch(
        phi_aligned, band_tiles, ct_tiles, present, tile_side=tile_side, tile_stride=tile_stride
    )  # (B, 27)

    # Top-K slots: slot 0 = reference (highest weight), slots 1..TOP_COMPETITORS = competing tiles
    k_slots = 1 + TOP_COMPETITORS  # 4
    slot_w = torch.zeros((bsz, k_slots, full, full, full), dtype=torch.float32, device=dev)
    slot_phi = torch.zeros((bsz, k_slots, full, full, full), dtype=torch.float32, device=dev)
    slot_band = torch.zeros((bsz, k_slots, full, full, full), dtype=torch.float32, device=dev)
    slot_conf = torch.zeros((bsz, k_slots, full, full, full), dtype=torch.float32, device=dev)

    # Running summaries across ALL overlapping tiles at each voxel
    w_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    ct_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    band_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    q_sum = torch.zeros((bsz, 5, full, full, full), dtype=torch.float32, device=dev)
    phi_w_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    phi2_w_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    cos_w_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    sin_w_sum = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    tile_count = torch.zeros((bsz, full, full, full), dtype=torch.float32, device=dev)
    corrupted_vox = torch.zeros((bsz, full, full, full), dtype=torch.bool, device=dev)

    for ti in range(NUM_TILES):
        gz, gy, gx = tile_grid_coords(ti)
        z0, y0, x0 = gz * tile_stride, gy * tile_stride, gx * tile_stride
        sl = (slice(z0, z0 + tile_side), slice(y0, y0 + tile_side), slice(x0, x0 + tile_side))

        pres_t = present[:, ti].view(bsz, 1, 1, 1)
        if not bool(pres_t.any()):
            continue
        ct_t = ct_tiles[:, ti].float()
        fg_t = pres_t & (ct_t > 0)
        w_t = taper[None] * fg_t.float()  # (B, 96, 96, 96)
        phi_t = phi_aligned[:, ti].float() * fg_t.float()
        band_t = band_tiles[:, ti].float() * fg_t.float()
        conf_t = live_conf[:, ti].float().view(bsz, 1, 1, 1) * fg_t.float()
        q_t = q_tiles[:, ti].float() * fg_t[:, None].float()

        # Accumulate summaries
        w_sum[:, sl[0], sl[1], sl[2]] += w_t
        ct_sum[:, sl[0], sl[1], sl[2]] += ct_t * w_t
        band_sum[:, sl[0], sl[1], sl[2]] += band_t * w_t
        q_sum[:, :, sl[0], sl[1], sl[2]] += q_t * w_t[:, None]
        phi_w_sum[:, sl[0], sl[1], sl[2]] += phi_t * w_t
        phi2_w_sum[:, sl[0], sl[1], sl[2]] += (phi_t * phi_t) * w_t
        ang_t = math.tau * phi_t
        cos_w_sum[:, sl[0], sl[1], sl[2]] += torch.cos(ang_t) * w_t
        sin_w_sum[:, sl[0], sl[1], sl[2]] += torch.sin(ang_t) * w_t
        tile_count[:, sl[0], sl[1], sl[2]] += fg_t.float()

        if corrupted_tile is not None:
            corr_t = corrupted_tile[:, ti].view(bsz, 1, 1, 1) & fg_t
            corrupted_vox[:, sl[0], sl[1], sl[2]] |= corr_t

        # Insertion-sort into top-k_slots sorted descending by interiority weight `w_t`
        cur_w = w_t
        cur_phi = phi_t
        cur_band = band_t
        cur_conf = conf_t
        for slot in range(k_slots):
            sw = slot_w[:, slot, sl[0], sl[1], sl[2]]
            sp = slot_phi[:, slot, sl[0], sl[1], sl[2]]
            sb = slot_band[:, slot, sl[0], sl[1], sl[2]]
            sc = slot_conf[:, slot, sl[0], sl[1], sl[2]]
            better = cur_w > sw
            if not bool(better.any()):
                continue
            new_w = torch.where(better, cur_w, sw)
            new_phi = torch.where(better, cur_phi, sp)
            new_band = torch.where(better, cur_band, sb)
            new_conf = torch.where(better, cur_conf, sc)
            # Evicted value cascades to next slot
            cur_w = torch.where(better, sw, cur_w)
            cur_phi = torch.where(better, sp, cur_phi)
            cur_band = torch.where(better, sb, cur_band)
            cur_conf = torch.where(better, sc, cur_conf)
            slot_w[:, slot, sl[0], sl[1], sl[2]] = new_w
            slot_phi[:, slot, sl[0], sl[1], sl[2]] = new_phi
            slot_band[:, slot, sl[0], sl[1], sl[2]] = new_band
            slot_conf[:, slot, sl[0], sl[1], sl[2]] = new_conf

    valid = tile_count > 0.5
    inv_w = 1.0 / w_sum.clamp_min(1e-6)

    ct_mean = torch.where(valid, ct_sum * inv_w, torch.zeros_like(ct_sum))
    ct_norm = normalize_ct(ct_mean, mode="zscore_nonzero")[:, 0]  # (B, 224, 224, 224)
    band_mean = torch.where(valid, band_sum * inv_w, torch.zeros_like(band_sum))
    q_mean = torch.where(valid[:, None], q_sum * inv_w[:, None], torch.zeros_like(q_sum))

    phi_ref = slot_phi[:, 0]  # (B, 224, 224, 224)
    w_ref = slot_w[:, 0]
    conf_ref = slot_conf[:, 0]

    ang_ref = math.tau * phi_ref
    cos_ref = torch.cos(ang_ref) * valid.float()
    sin_ref = torch.sin(ang_ref) * valid.float()

    # Competing tile residuals relative to `phi_ref`
    comp_feats = []
    max_abs_diff = torch.zeros_like(phi_ref)
    for slot in range(1, k_slots):
        has_k = slot_w[:, slot] > 0.0
        diff_k = torch.where(has_k, (slot_phi[:, slot] - phi_ref).clamp(-3.0, 3.0), torch.zeros_like(phi_ref))
        max_abs_diff = torch.maximum(max_abs_diff, diff_k.abs())
        comp_feats.extend((diff_k, slot_w[:, slot], slot_band[:, slot], slot_conf[:, slot]))

    # Weighted std and circular resultant R across ALL overlapping tiles
    phi_mean = phi_w_sum * inv_w
    var_phi = (phi2_w_sum * inv_w - phi_mean * phi_mean).clamp_min(0.0)
    std_phi = torch.sqrt(var_phi).clamp_max(3.0) * valid.float()
    r_tiles = torch.hypot(cos_w_sum * inv_w, sin_w_sum * inv_w).clamp(0.0, 1.0) * valid.float()
    count_norm = (tile_count / 8.0).clamp(0.0, 1.0)

    x = torch.cat(
        [
            (phi_ref / 8.0).unsqueeze(1),
            cos_ref.unsqueeze(1),
            sin_ref.unsqueeze(1),
            w_ref.unsqueeze(1),
            conf_ref.unsqueeze(1),
            *[t.unsqueeze(1) for t in comp_feats],
            max_abs_diff.unsqueeze(1),
            std_phi.unsqueeze(1),
            r_tiles.unsqueeze(1),
            count_norm.unsqueeze(1),
            ct_norm.unsqueeze(1),
            band_mean.unsqueeze(1),
            q_mean,
        ],
        dim=1,
    )
    assert x.shape[1] == MERGER_IN_CHANNELS, f"Expected {MERGER_IN_CHANNELS} channels, got {x.shape[1]}"
    if x_dtype is not None and x.dtype != x_dtype:
        x = x.to(dtype=x_dtype)

    overlap_mask = tile_count >= 1.5
    # Only anchor where >= 2 tiles actually overlap and agree; never pin single-tile interiors!
    agree_mask = overlap_mask & (max_abs_diff < 0.10) & (r_tiles > 0.90) & (~corrupted_vox)

    out = {
        "x": x,
        "phi_ref": phi_ref.unsqueeze(1),
        "valid_mask": valid.unsqueeze(1),
        "overlap_mask": overlap_mask.unsqueeze(1),
        "agree_mask": agree_mask.unsqueeze(1),
        "corrupted_mask": corrupted_vox.unsqueeze(1),
    }
    if unbatched:
        out = {k: v[0] for k, v in out.items()}
    return out
