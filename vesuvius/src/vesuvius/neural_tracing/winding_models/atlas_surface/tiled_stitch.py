"""Step 3.2: Dead-simple implicit extraction (`infer_cube_all_windings`) & full-volume tiled stitching.

Single-cube extraction:
  1. Upsample `phi_96 -> 192^3` (FP32) and run ridge-weighted `align_phase_circular_3d(phi, band_p)` once.
  2. Extract `phi == k` isosurface meshes masked strictly to `band_p > 0.45` (zero phantom air surfaces,
     native tight S-fold support, clean bridging across cracks).
  3. Optional 3-line parabolic sub-voxel ridge snap along `Q`'s principal eigenvector for vertices
     where `band_p(v) > 0.50`, clamped to `[-1.5, +1.5]` vx so vertices never cross adjacent wraps.

Full-volume tiled stitching:
  1. `band_p`-weighted `Z_2` sign-sync prepass (`sigma_i in {+1, -1}` via overlap `sign(<grad phi_i, grad phi_j>)`
     weighted by `(band_96 > 0.35)` and interior taper so empty cavities never corrupt sign edges).
  2. Continuous offset synchronization (`c_i`) on sign-aligned raw `phi_96` reusing
     `vesuvius.neural_tracing.winding_models._robust_graph_solver.solve_robust_graph_offsets`, with
     optional radial umbilicus branch cut for 360-deg scroll holonomy.
  3. Taper-weighted tile blending + ONE global ridge-weighted circular alignment at the end.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models._robust_graph_solver import (
    solve_robust_graph_offsets,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    align_phase_circular_3d,
    eigendecomp_Q_3x3,
    sample_volume_points,
)
from vesuvius.neural_tracing.winding_models.triton_kernels import trilinear_upsample_3d


# ---------------------------------------------------------------------------
# 1) Single-Cube Implicit Isosurface Extraction + Parabolic Ridge Snap
# ---------------------------------------------------------------------------


def _surface_nets_isosurface(
    vol: np.ndarray,
    level: float,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dependency-free vectorized 3D Surface Nets isosurface extractor (fallback when skimage is absent).

    Places one sub-voxel vertex per sign-changing cell (mean of exact linear edge crossings on its 12 edges)
    and emits 2 triangles per sign-changing interior grid edge connecting the 4 incident cells.
    Returns `(verts_zyx: (V, 3) float32, faces: (F, 3) int32)`.
    """
    d, h, w = vol.shape
    if min(d, h, w) < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    f = vol.astype(np.float32) - float(level)
    s = f >= 0.0

    # 8 corners of every cell [z, y, x] in [0..D-2, 0..H-2, 0..W-2]
    c000 = s[:-1, :-1, :-1]
    c001 = s[:-1, :-1, 1:]
    c010 = s[:-1, 1:, :-1]
    c011 = s[:-1, 1:, 1:]
    c100 = s[1:, :-1, :-1]
    c101 = s[1:, :-1, 1:]
    c110 = s[1:, 1:, :-1]
    c111 = s[1:, 1:, 1:]
    n_pos = (
        c000.astype(np.int8) + c001 + c010 + c011
        + c100 + c101 + c110 + c111
    )
    active = (n_pos > 0) & (n_pos < 8)
    if mask is not None:
        m_cell = (
            mask[:-1, :-1, :-1] | mask[:-1, :-1, 1:] | mask[:-1, 1:, :-1] | mask[:-1, 1:, 1:]
            | mask[1:, :-1, :-1] | mask[1:, :-1, 1:] | mask[1:, 1:, :-1] | mask[1:, 1:, 1:]
        )
        active &= m_cell
    if not active.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    cz, cy, cx = np.nonzero(active)
    n_v = int(cz.shape[0])
    cell_vid = np.full((d - 1, h - 1, w - 1), -1, dtype=np.int32)
    cell_vid[cz, cy, cx] = np.arange(n_v, dtype=np.int32)

    # Exact sub-voxel vertex position = mean of linear zero-crossings along the 12 cell edges
    edges = (
        ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)),
    )
    acc = np.zeros((n_v, 3), dtype=np.float32)
    cnt = np.zeros((n_v,), dtype=np.float32)
    for (dz0, dy0, dx0), (dz1, dy1, dx1) in edges:
        f0 = f[cz + dz0, cy + dy0, cx + dx0]
        f1 = f[cz + dz1, cy + dy1, cx + dx1]
        cr = (f0 >= 0.0) != (f1 >= 0.0)
        if not cr.any():
            continue
        t = np.abs(f0[cr]) / np.maximum(np.abs(f0[cr]) + np.abs(f1[cr]), 1e-8)
        acc[cr, 0] += cz[cr] + dz0 + t * (dz1 - dz0)
        acc[cr, 1] += cy[cr] + dy0 + t * (dy1 - dy0)
        acc[cr, 2] += cx[cr] + dx0 + t * (dx1 - dx0)
        cnt[cr] += 1.0
    verts = acc / np.maximum(cnt[:, None], 1.0)

    # Emit 2 triangles for each interior sign-changing grid edge along Z, Y, X
    face_chunks = []
    # Z-edge at (z..z+1, y, x) for y in 1..H-2, x in 1..W-2 -> incident cells (z, y-1..y, x-1..x)
    ez = (s[:-1, 1:-1, 1:-1] != s[1:, 1:-1, 1:-1])
    if ez.any():
        zz, yy, xx = np.nonzero(ez)
        yy = yy + 1; xx = xx + 1
        v0 = cell_vid[zz, yy - 1, xx - 1]
        v1 = cell_vid[zz, yy, xx - 1]
        v2 = cell_vid[zz, yy, xx]
        v3 = cell_vid[zz, yy - 1, xx]
        ok = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        if ok.any():
            face_chunks.append(np.stack([v0[ok], v1[ok], v2[ok]], axis=-1))
            face_chunks.append(np.stack([v0[ok], v2[ok], v3[ok]], axis=-1))

    # Y-edge at (z, y..y+1, x) for z in 1..D-2, x in 1..W-2
    ey = (s[1:-1, :-1, 1:-1] != s[1:-1, 1:, 1:-1])
    if ey.any():
        zz, yy, xx = np.nonzero(ey)
        zz = zz + 1; xx = xx + 1
        v0 = cell_vid[zz - 1, yy, xx - 1]
        v1 = cell_vid[zz - 1, yy, xx]
        v2 = cell_vid[zz, yy, xx]
        v3 = cell_vid[zz, yy, xx - 1]
        ok = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        if ok.any():
            face_chunks.append(np.stack([v0[ok], v1[ok], v2[ok]], axis=-1))
            face_chunks.append(np.stack([v0[ok], v2[ok], v3[ok]], axis=-1))

    # X-edge at (z, y, x..x+1) for z in 1..D-2, y in 1..H-2
    ex = (s[1:-1, 1:-1, :-1] != s[1:-1, 1:-1, 1:])
    if ex.any():
        zz, yy, xx = np.nonzero(ex)
        zz = zz + 1; yy = yy + 1
        v0 = cell_vid[zz - 1, yy - 1, xx]
        v1 = cell_vid[zz, yy - 1, xx]
        v2 = cell_vid[zz, yy, xx]
        v3 = cell_vid[zz - 1, yy, xx]
        ok = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        if ok.any():
            face_chunks.append(np.stack([v0[ok], v1[ok], v2[ok]], axis=-1))
            face_chunks.append(np.stack([v0[ok], v2[ok], v3[ok]], axis=-1))

    faces = np.concatenate(face_chunks, axis=0).astype(np.int32) if face_chunks else np.zeros((0, 3), dtype=np.int32)
    return verts.astype(np.float32), faces


def extract_level_set_mesh(
    phi_3d: np.ndarray,
    level: float,
    band_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `phi_3d == level` mesh masked to `band_mask` (uses skimage marching_cubes if available,
    else dependency-free exact Surface Nets). Returns `(verts_zyx, faces)`."""
    if float(phi_3d.min()) > float(level) or float(phi_3d.max()) < float(level):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    try:
        from skimage.measure import marching_cubes

        verts, faces, _, _ = marching_cubes(
            phi_3d.astype(np.float32),
            level=float(level),
            mask=band_mask,
            allow_degenerate=False,
        )
        return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int32)
    except ImportError:
        return _surface_nets_isosurface(phi_3d, float(level), mask=band_mask)
    except (ValueError, RuntimeError):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)


@torch.no_grad()
def parabolic_ridge_snap_vertices(
    verts_zyx: torch.Tensor,
    band_p: torch.Tensor,
    Q: torch.Tensor,
    *,
    band_thresh: float = 0.50,
    max_snap_vx: float = 1.5,
) -> torch.Tensor:
    """3-line parabolic sub-voxel ridge snap onto exact `band_p` peak along `Q`'s principal eigenvector.

    For vertices where `band_p(v) > band_thresh`, recovers unit normal `n` from `Q(v) + (1/3)I`,
    samples `band_p` at `(v - n, v, v + n)`, and snaps `v` by `delta in [-max_snap_vx, +max_snap_vx]`
    onto the concave quadratic peak (clamped so vertices never cross adjacent wraps).
    """
    if verts_zyx.shape[0] == 0:
        return verts_zyx.clone()
    device = band_p.device
    v = verts_zyx.to(device=device, dtype=torch.float32)
    bp_5d = band_p[None, None].float() if band_p.ndim == 3 else (band_p[None].float() if band_p.ndim == 4 else band_p.float())
    Q_5d = Q[None].float() if Q.ndim == 4 else Q.float()
    c_shape = (int(bp_5d.shape[2]), int(bp_5d.shape[3]), int(bp_5d.shape[4]))

    b0 = sample_volume_points(bp_5d, v[None], coord_shape=c_shape)[0, :, 0]
    active = b0 > float(band_thresh)
    if not bool(active.any()):
        return v

    v_act = v[active]
    q_act = sample_volume_points(Q_5d, v_act[None], coord_shape=c_shape)[0]  # (N_act, 5)
    n_act, _, _, _ = eigendecomp_Q_3x3(q_act, channel_dim=-1)  # (N_act, 3) in ZYX

    bm = sample_volume_points(bp_5d, (v_act - n_act)[None], coord_shape=c_shape)[0, :, 0]
    bp = sample_volume_points(bp_5d, (v_act + n_act)[None], coord_shape=c_shape)[0, :, 0]
    b0_a = b0[active]

    denom = bm - 2.0 * b0_a + bp
    concave = denom < -1e-4
    delta = torch.where(
        concave,
        (0.5 * (bm - bp) / torch.where(concave, denom, -torch.ones_like(denom))).clamp(-float(max_snap_vx), float(max_snap_vx)),
        torch.zeros_like(b0_a),
    )
    out = v.clone()
    out[active] = v_act + delta[:, None] * n_act
    # Keep inside valid volume bounds
    for ax, lim in enumerate(c_shape):
        out[:, ax] = out[:, ax].clamp(0.0, float(lim - 1))
    return out


@torch.no_grad()
def infer_cube_all_windings(
    band_p: torch.Tensor,
    Q: torch.Tensor,
    phi_96: torch.Tensor,
    *,
    band_mask_thresh: float = 0.45,
    align_band_thresh: float = 0.50,
    snap_ridge: bool = False,
    snap_band_thresh: float = 0.50,
    max_snap_vx: float = 1.5,
    min_verts: int = 32,
) -> dict[str, object]:
    """Dead-simple single-cube implicit extraction from `(band_p, Q, phi_96)`.

    1. Upsamples `phi_96 -> 192^3` (FP32) and runs ridge-weighted `align_phase_circular_3d` once.
    2. Extracts `phi == k` meshes masked strictly to `band_p > band_mask_thresh`.
    3. Optionally snaps vertices onto the exact 3-point parabolic `band_p` ridge along `Q`'s eigenvector.
    """
    bp_3d = band_p[0, 0].float() if band_p.ndim == 5 else (band_p[0].float() if band_p.ndim == 4 else band_p.float())
    Q_4d = Q[0].float() if Q.ndim == 5 else Q.float()
    p96_5d = phi_96.float() if phi_96.ndim == 5 else (phi_96[None].float() if phi_96.ndim == 4 else phi_96[None, None].float())
    d, h, w = (int(v) for v in bp_3d.shape)

    phi_192 = trilinear_upsample_3d(p96_5d, (d, h, w))
    phi_al_b, c_cube, circ_r = align_phase_circular_3d(phi_192, bp_3d[None, None], band_thresh=align_band_thresh)
    phi_al = phi_al_b[0, 0]

    b_mask_t = bp_3d > float(band_mask_thresh)
    if not bool(b_mask_t.any()):
        return {
            "phi_aligned": phi_al,
            "c_cube": float(c_cube[0].item()),
            "circ_R": float(circ_r[0].item()),
            "windings": [],
        }

    phi_np = phi_al.detach().cpu().numpy()
    b_mask_np = b_mask_t.detach().cpu().numpy()
    p_vals = phi_np[b_mask_np]
    k_lo = int(math.ceil(float(p_vals.min())))
    k_hi = int(math.floor(float(p_vals.max())))

    windings: list[dict] = []
    for k in range(k_lo, k_hi + 1):
        verts, faces = extract_level_set_mesh(phi_np, float(k), band_mask=b_mask_np)
        if verts.shape[0] < int(min_verts) or faces.shape[0] == 0:
            continue
        if snap_ridge:
            v_t = torch.from_numpy(verts).to(device=bp_3d.device, dtype=torch.float32)
            verts = parabolic_ridge_snap_vertices(
                v_t, bp_3d, Q_4d, band_thresh=snap_band_thresh, max_snap_vx=max_snap_vx
            ).cpu().numpy()
        windings.append({
            "k": int(k),
            "verts_zyx": verts,
            "faces": faces,
        })

    return {
        "phi_aligned": phi_al,
        "c_cube": float(c_cube[0].item()),
        "circ_R": float(circ_r[0].item()),
        "windings": windings,
    }


# ---------------------------------------------------------------------------
# 2) Full-Volume Tiled Stitching: Z_2 Sign-Sync + Offset Sync + Global Align
# ---------------------------------------------------------------------------


def _raised_cosine_taper_3d(shape_zyx: tuple[int, int, int], margin: int = 8) -> np.ndarray:
    """Smooth 3D raised-cosine interior reliability taper in `[0, 1]`."""
    d, h, w = shape_zyx
    m = max(1, int(margin))

    def _t1d(n: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float32)
        dist = np.minimum(idx, float(n - 1) - idx)
        frac = np.clip((dist + 0.5) / float(m), 0.0, 1.0)
        return np.sin(0.5 * math.pi * frac) ** 2

    return (_t1d(d)[:, None, None] * _t1d(h)[None, :, None] * _t1d(w)[None, None, :]).astype(np.float32)


def _segment_crosses_radial_branch_cut(
    c_i_yx: tuple[float, float],
    c_j_yx: tuple[float, float],
    umbilicus_yx: tuple[float, float],
    branch_cut_angle_rad: float,
) -> bool:
    """Return True iff the 2D XY segment between tile centers crosses the radial ray from umbilicus."""
    uy, ux = float(umbilicus_yx[0]), float(umbilicus_yx[1])
    ang_i = math.atan2(c_i_yx[0] - uy, c_i_yx[1] - ux) - float(branch_cut_angle_rad)
    ang_j = math.atan2(c_j_yx[0] - uy, c_j_yx[1] - ux) - float(branch_cut_angle_rad)
    # Wrap to (-pi, pi]
    ang_i = (ang_i + math.pi) % (2.0 * math.pi) - math.pi
    ang_j = (ang_j + math.pi) % (2.0 * math.pi) - math.pi
    # Crossing ray at angle 0 happens when one is slightly > 0 and other slightly < 0 (and not crossing +-pi)
    if (ang_i > 0.0 and ang_j < 0.0) or (ang_i < 0.0 and ang_j > 0.0):
        return abs(ang_i - ang_j) < math.pi
    return False


def _tile_overlap_slices(
    orig_i: tuple[int, int, int],
    shape_i: tuple[int, int, int],
    orig_j: tuple[int, int, int],
    shape_j: tuple[int, int, int],
) -> tuple[tuple[slice, slice, slice], tuple[slice, slice, slice]] | None:
    lo = [max(orig_i[a], orig_j[a]) for a in range(3)]
    hi = [min(orig_i[a] + shape_i[a], orig_j[a] + shape_j[a]) for a in range(3)]
    if any(hi[a] - lo[a] < 4 for a in range(3)):
        return None
    si = tuple(slice(lo[a] - orig_i[a], hi[a] - orig_i[a]) for a in range(3))
    sj = tuple(slice(lo[a] - orig_j[a], hi[a] - orig_j[a]) for a in range(3))
    return si, sj


def solve_z2_tile_signs(
    tiles: list[dict],
    *,
    band_thresh: float = 0.35,
    taper_margin_96: int = 8,
    min_cosine_conf: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Solve global per-tile signs `sigma_i in {+1, -1}` via `band_p`-weighted overlap gradient dot products.

    Each tile dict contains:
      - `origin_96_zyx`: `(z0, y0, x0)` integer origin on the `96^3` (stride-2) grid
      - `phi_96`: `(D, H, W)` float32 raw phase
      - `band_96`: `(D, H, W)` float32 band probability on the `96^3` grid
    """
    n = len(tiles)
    if n <= 1:
        return np.ones((n,), dtype=np.int8), {"edges": 0, "frustrated": 0}

    grads = []
    tapers = []
    for t in tiles:
        phi = np.asarray(t["phi_96"], dtype=np.float32)
        gz, gy, gx = np.gradient(phi)
        grads.append(np.stack((gz, gy, gx), axis=0))
        tapers.append(_raised_cosine_taper_3d(phi.shape, margin=taper_margin_96))

    edges: list[tuple[int, int, int, float]] = []  # (i, j, s_ij, weight)
    for i in range(n):
        oi = tuple(int(v) for v in tiles[i]["origin_96_zyx"])
        si_shape = tiles[i]["phi_96"].shape
        for j in range(i + 1, n):
            oj = tuple(int(v) for v in tiles[j]["origin_96_zyx"])
            sj_shape = tiles[j]["phi_96"].shape
            ov = _tile_overlap_slices(oi, si_shape, oj, sj_shape)
            if ov is None:
                continue
            sl_i, sl_j = ov
            bi = np.asarray(tiles[i]["band_96"][sl_i], dtype=np.float32)
            bj = np.asarray(tiles[j]["band_96"][sl_j], dtype=np.float32)
            w = ((bi > float(band_thresh)) & (bj > float(band_thresh))).astype(np.float32)
            w *= tapers[i][sl_i] * tapers[j][sl_j]
            if float(w.sum()) < 4.0:
                continue
            gi = grads[i][(slice(None), *sl_i)]
            gj = grads[j][(slice(None), *sl_j)]
            dot = (gi * gj).sum(axis=0)
            norm_prod = np.sqrt((gi * gi).sum(axis=0) * (gj * gj).sum(axis=0)) + 1e-8
            signed_sum = float((w * dot).sum())
            denom = float((w * norm_prod).sum())
            conf = abs(signed_sum) / max(denom, 1e-8)
            if conf >= float(min_cosine_conf):
                s_ij = 1 if signed_sum >= 0.0 else -1
                edges.append((i, j, s_ij, abs(signed_sum)))

    # Maximum-weight spanning forest for exact Z_2 sign propagation + greedy refinement
    edges_sorted = sorted(edges, key=lambda e: -e[3])
    parent = list(range(n))
    rel_sign = [1] * n

    def _find(x: int) -> tuple[int, int]:
        if parent[x] == x:
            return x, 1
        r, rs = _find(parent[x])
        parent[x] = r
        rel_sign[x] *= rs
        return r, rel_sign[x]

    for i, j, s_ij, _w in edges_sorted:
        ri, si = _find(i)
        rj, sj = _find(j)
        if ri != rj:
            parent[rj] = ri
            rel_sign[rj] = si * sj * s_ij

    signs = np.array([_find(i)[1] for i in range(n)], dtype=np.int8)

    # Local flip refinement maximizing sum_e w_e * s_ij * sigma_i * sigma_j
    adj: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    for i, j, s_ij, w in edges:
        adj[i].append((j, s_ij, w))
        adj[j].append((i, s_ij, w))
    for _ in range(10):
        flipped = False
        for i in range(1, n):  # anchor tile 0 sign to +1
            score = sum(w * s_ij * int(signs[i]) * int(signs[j]) for j, s_ij, w in adj[i])
            if score < -1e-6:
                signs[i] = -signs[i]
                flipped = True
        if not flipped:
            break

    frustrated = sum(1 for i, j, s_ij, _ in edges if int(signs[i]) * int(signs[j]) != s_ij)
    return signs, {
        "edges": len(edges),
        "frustrated": int(frustrated),
        "frustrated_frac": float(frustrated) / max(len(edges), 1),
    }


def solve_tile_phase_offsets(
    tiles: list[dict],
    signs: np.ndarray,
    *,
    taper_margin_96: int = 8,
    umbilicus_96_yx: tuple[float, float] | None = None,
    branch_cut_angle_rad: float = 0.0,
    iterations: int = 6,
    huber: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Solve continuous per-tile offsets `c_i` on sign-aligned raw `phi_96` via shared `_robust_graph_solver`.

    When `umbilicus_96_yx` is provided, omits overlap edges crossing the radial branch cut ray
    at `branch_cut_angle_rad` so full 360-deg rings around the umbilicus stay simply connected.
    """
    n = len(tiles)
    if n <= 1:
        return np.zeros((n,), dtype=np.float64), {"edges": 0, "edge_residual_median_abs": 0.0}

    tapers = [_raised_cosine_taper_3d(t["phi_96"].shape, margin=taper_margin_96) for t in tiles]
    centers_yx = [
        (float(t["origin_96_zyx"][1]) + 0.5 * t["phi_96"].shape[1],
         float(t["origin_96_zyx"][2]) + 0.5 * t["phi_96"].shape[2])
        for t in tiles
    ]

    edge_u, edge_v, edge_delta, edge_w = [], [], [], []
    n_cut_omitted = 0
    for i in range(n):
        oi = tuple(int(v) for v in tiles[i]["origin_96_zyx"])
        si_shape = tiles[i]["phi_96"].shape
        for j in range(i + 1, n):
            if umbilicus_96_yx is not None and _segment_crosses_radial_branch_cut(
                centers_yx[i], centers_yx[j], umbilicus_96_yx, branch_cut_angle_rad
            ):
                n_cut_omitted += 1
                continue
            oj = tuple(int(v) for v in tiles[j]["origin_96_zyx"])
            sj_shape = tiles[j]["phi_96"].shape
            ov = _tile_overlap_slices(oi, si_shape, oj, sj_shape)
            if ov is None:
                continue
            sl_i, sl_j = ov
            w = tapers[i][sl_i] * tapers[j][sl_j]
            if "fg_96" in tiles[i] and "fg_96" in tiles[j]:
                w = w * (tiles[i]["fg_96"][sl_i] & tiles[j]["fg_96"][sl_j]).astype(np.float32)
            w_sum = float(w.sum())
            if w_sum < 4.0:
                continue
            pi = float(signs[i]) * np.asarray(tiles[i]["phi_96"][sl_i], dtype=np.float64)
            pj = float(signs[j]) * np.asarray(tiles[j]["phi_96"][sl_j], dtype=np.float64)
            # We want (pi + c_i) == (pj + c_j) => c_j - c_i == pi - pj
            diff = pi - pj
            # Exact weighted Huber offset via bracketed bisection on monotone stationarity
            w_pos = w > 0.0
            d_act = diff[w_pos]
            w_act = w[w_pos].astype(np.float64)
            lo_c = float(d_act.min())
            hi_c = float(d_act.max())
            inv_b = 1.0 / 0.15
            for _ in range(24):
                mid_c = 0.5 * (lo_c + hi_c)
                if float((w_act * np.clip((d_act - mid_c) * inv_b, -1.0, 1.0)).sum()) > 0.0:
                    lo_c = mid_c
                else:
                    hi_c = mid_c
            c_ij = 0.5 * (lo_c + hi_c)
            edge_u.append(i)
            edge_v.append(j)
            edge_delta.append(c_ij)
            edge_w.append(w_sum)

    if not edge_u:
        return np.zeros((n,), dtype=np.float64), {"edges": 0, "branch_cut_omitted": n_cut_omitted}

    prior = np.zeros((n,), dtype=np.float64)
    solved, _corr, residual, degree = solve_robust_graph_offsets(
        prior,
        np.asarray(edge_u, dtype=np.int64),
        np.asarray(edge_v, dtype=np.int64),
        np.asarray(edge_delta, dtype=np.float64),
        np.asarray(edge_w, dtype=np.float64),
        iterations=iterations,
        huber=huber,
        prior_weight=1e-6,
        prior_huber=10.0,
        max_correction=1e4,
        error_context="v9 tiled phase sync",
    )
    solved = solved - solved[0]
    abs_r = np.abs(residual)
    return solved, {
        "edges": int(len(residual)),
        "supported_tiles": int(np.count_nonzero(degree)),
        "branch_cut_omitted": int(n_cut_omitted),
        "edge_residual_median_abs": float(np.median(abs_r)) if len(abs_r) else 0.0,
        "edge_residual_p95_abs": float(np.quantile(abs_r, 0.95)) if len(abs_r) else 0.0,
    }


def stitch_tiles_volume(
    tiles: list[dict],
    *,
    taper_margin_96: int = 8,
    band_thresh_z2: float = 0.35,
    align_band_thresh: float = 0.50,
    umbilicus_96_yx: tuple[float, float] | None = None,
    branch_cut_angle_rad: float = 0.0,
) -> dict[str, object]:
    """End-to-end tiled stitching: Z_2 sign-sync -> continuous offset sync -> taper blend -> ONE global align.

    Each tile dict contains `origin_96_zyx`, `phi_96`, `band_96`, and optional `Q_96` `(5, D, H, W)`.
    Returns stitched `phi_96_aligned`, `band_96`, optional `Q_96`, `origin_96_zyx`, `signs`, `offsets`, and stats.
    """
    assert len(tiles) >= 1
    signs, z2_stats = solve_z2_tile_signs(
        tiles, band_thresh=band_thresh_z2, taper_margin_96=taper_margin_96
    )
    offsets, off_stats = solve_tile_phase_offsets(
        tiles,
        signs,
        taper_margin_96=taper_margin_96,
        umbilicus_96_yx=umbilicus_96_yx,
        branch_cut_angle_rad=branch_cut_angle_rad,
    )

    mins = np.min([t["origin_96_zyx"] for t in tiles], axis=0).astype(np.int64)
    maxs = np.max(
        [np.asarray(t["origin_96_zyx"], dtype=np.int64) + np.asarray(t["phi_96"].shape, dtype=np.int64) for t in tiles],
        axis=0,
    )
    out_shape = tuple(int(v) for v in (maxs - mins))

    phi_num = np.zeros(out_shape, dtype=np.float64)
    band_num = np.zeros(out_shape, dtype=np.float64)
    has_Q = all("Q_96" in t for t in tiles)
    Q_num = np.zeros((5, *out_shape), dtype=np.float64) if has_Q else None
    w_den = np.zeros(out_shape, dtype=np.float64)

    for i, t in enumerate(tiles):
        o = np.asarray(t["origin_96_zyx"], dtype=np.int64) - mins
        sh = t["phi_96"].shape
        sl = tuple(slice(int(o[a]), int(o[a] + sh[a])) for a in range(3))
        w = _raised_cosine_taper_3d(sh, margin=taper_margin_96).astype(np.float64) + 1e-4
        phi_i = float(signs[i]) * np.asarray(t["phi_96"], dtype=np.float64) + float(offsets[i])
        phi_num[sl] += w * phi_i
        band_num[sl] += w * np.asarray(t["band_96"], dtype=np.float64)
        if has_Q and Q_num is not None:
            Q_num[(slice(None), *sl)] += w[None] * np.asarray(t["Q_96"], dtype=np.float64)
        w_den[sl] += w

    valid = w_den > 0.0
    phi_raw = np.zeros(out_shape, dtype=np.float32)
    band_out = np.zeros(out_shape, dtype=np.float32)
    phi_raw[valid] = (phi_num[valid] / w_den[valid]).astype(np.float32)
    band_out[valid] = (band_num[valid] / w_den[valid]).astype(np.float32)
    Q_out = None
    if has_Q and Q_num is not None:
        Q_out = np.zeros((5, *out_shape), dtype=np.float32)
        Q_out[:, valid] = (Q_num[:, valid] / w_den[None, valid]).astype(np.float32)

    # Apply ridge-weighted circular alignment ONCE globally at the end (zero per-tile +-0.5 seam jumps!)
    phi_al_t, c_glob, circ_r = align_phase_circular_3d(
        torch.from_numpy(phi_raw)[None, None],
        torch.from_numpy(band_out)[None, None],
        band_thresh=align_band_thresh,
    )
    return {
        "origin_96_zyx": tuple(int(v) for v in mins.tolist()),
        "phi_96_raw": phi_raw,
        "phi_96_aligned": phi_al_t[0, 0].numpy(),
        "band_96": band_out,
        "Q_96": Q_out,
        "signs": signs,
        "offsets": offsets,
        "c_global": float(c_glob[0].item()),
        "circ_R": float(circ_r[0].item()),
        "z2_stats": z2_stats,
        "offset_stats": off_stats,
    }


def _trilinear_sample_2d_slice(img2d: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear sampling of a `(H, W)` float32/uint8 image at float `(rr, cc)`."""
    h, w = img2d.shape
    r = np.clip(rr, 0.0, float(h - 1) - 1e-4)
    c = np.clip(cc, 0.0, float(w - 1) - 1e-4)
    r0 = np.floor(r).astype(np.int32)
    c0 = np.floor(c).astype(np.int32)
    r1 = r0 + 1
    c1 = c0 + 1
    dr = r - r0
    dc = c - c0
    return (
        img2d[r0, c0].astype(np.float32) * (1.0 - dr) * (1.0 - dc)
        + img2d[r0, c1].astype(np.float32) * (1.0 - dr) * dc
        + img2d[r1, c0].astype(np.float32) * dr * (1.0 - dc)
        + img2d[r1, c1].astype(np.float32) * dr * dc
    )


def flatten_winding_sheet_ct(
    ct_np: np.ndarray,
    phi_al_np: np.ndarray,
    k_val: float,
    *,
    band_p_np: np.ndarray | None = None,
    slice_axis: int | None = None,
) -> dict[str, object] | None:
    """Intersect the raw integer phase surface `phi_al == k_val` (ZERO ridge snapping!) directly
    with the CT volume and arc-length flatten it into a 2D textured papyrus sheet image.

    Slices along `slice_axis` (auto-selected as the axis most parallel to the sheet, typically Z=0
    in Herculaneum scrolls), extracts exact sub-voxel 2D `phi == k_val` marching-squares polylines
    via `contourpy`, resamples each row at exact 1-voxel arc length (`ds = 1.0 vx`), aligns row
    anchors across consecutive slices to prevent shear, and samples raw CT directly on the surface.

    Returns dict with:
      - `image`: `(H, W)` float32 raw CT texture (`NaN` where the sheet does not exist on a row)
      - `band_mean`: float mean `band_p` on the raw `phi == k_val` surface (if `band_p_np` given)
      - `slice_axis`: int slicing axis used (`0=Z, 1=Y, 2=X`)
      - `n_rows`: int number of valid rows
      - `n_cols`: int width in arc-length voxels
    or `None` if the surface is too small (`< 16` rows or `< 16` vx median width).
    """
    import contourpy

    side = int(ct_np.shape[0])
    if slice_axis is None:
        # Pick the axis most parallel to the sheet (smallest |mean(grad_axis phi)| on foreground)
        gz, gy, gx = np.gradient(phi_al_np[::2, ::2, ::2])
        fg2 = ct_np[::2, ::2, ::2] > 0
        if fg2.any():
            means = [float(np.abs(gz[fg2]).mean()), float(np.abs(gy[fg2]).mean()), float(np.abs(gx[fg2]).mean())]
        else:
            means = [float(np.abs(gz).mean()), float(np.abs(gy).mean()), float(np.abs(gx).mean())]
        # Prefer Z (axis 0) whenever it is reasonably parallel (within 1.35x of min) for natural scroll view
        ax_min = int(np.argmin(means))
        slice_ax = 0 if means[0] <= 1.35 * max(means[ax_min], 1e-6) else ax_min
    else:
        slice_ax = int(slice_axis)

    # Move slice_ax to axis 0 -> working volume is (S, H, W)
    ct_v = np.moveaxis(ct_np, slice_ax, 0)
    phi_v = np.moveaxis(phi_al_np, slice_ax, 0)
    bp_v = np.moveaxis(band_p_np, slice_ax, 0) if band_p_np is not None else None

    rows_ct: dict[int, tuple[np.ndarray, int]] = {}  # r -> (vals_1d, anchor_idx)
    bp_samples: list[np.ndarray] = []
    prev_poly: np.ndarray | None = None
    prev_anchor_pt: np.ndarray | None = None

    for r in range(side):
        sl_phi = phi_v[r]
        if float(sl_phi.min()) > float(k_val) or float(sl_phi.max()) < float(k_val):
            continue
        cg = contourpy.contour_generator(z=sl_phi)
        lines = cg.lines(float(k_val))
        if not lines:
            continue

        # Pick the longest continuous polyline (contourpy returns (N, 2) in (x=col, y=row) order)
        poly = max(lines, key=lambda arr: arr.shape[0]).astype(np.float32)
        if poly.shape[0] < 8:
            continue

        # Keep consistent tangent orientation across consecutive slices
        if prev_poly is not None:
            v_prev = prev_poly[-1] - prev_poly[0]
            v_cur = poly[-1] - poly[0]
            if float(np.dot(v_prev, v_cur)) < 0.0:
                poly = poly[::-1].copy()

        # Resample at exact 1-voxel arc-length spacing ds = 1.0 vx
        diffs = np.diff(poly, axis=0)
        seg_len = np.sqrt((diffs * diffs).sum(axis=1))
        cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
        total_len = float(cum_s[-1])
        if total_len < 12.0:
            continue

        n_s = int(np.floor(total_len)) + 1
        s_grid = np.linspace(0.0, total_len, n_s, dtype=np.float32)
        cols = np.interp(s_grid, cum_s, poly[:, 0]).astype(np.float32)
        rows2d = np.interp(s_grid, cum_s, poly[:, 1]).astype(np.float32)
        pts2d = np.stack((cols, rows2d), axis=-1)

        # Anchor horizontal alignment to nearest point to previous slice's anchor (zero shear!)
        if prev_anchor_pt is None:
            anc_i = n_s // 2
        else:
            d2 = ((pts2d - prev_anchor_pt[None, :]) ** 2).sum(axis=1)
            anc_i = int(np.argmin(d2))
        prev_anchor_pt = pts2d[anc_i]
        prev_poly = poly

        # Sample raw CT directly on the exact phi == k_val surface (no snapping!)
        ct_vals = _trilinear_sample_2d_slice(ct_v[r], rows2d, cols)
        # Mask out exact ct == 0 out-of-volume padding
        in_fg = _trilinear_sample_2d_slice((ct_v[r] > 0).astype(np.float32), rows2d, cols) > 0.5
        ct_vals = np.where(in_fg, ct_vals, np.nan)
        rows_ct[r] = (ct_vals, anc_i)

        if bp_v is not None:
            bp_vals = _trilinear_sample_2d_slice(bp_v[r], rows2d, cols)
            if in_fg.any():
                bp_samples.append(bp_vals[in_fg])

    if len(rows_ct) < 16:
        return None

    # Pack aligned rows into a tight 2D flattened image `(H_span, W_span)`
    r_lo = min(rows_ct.keys())
    r_hi = max(rows_ct.keys())
    max_left = max(anc_i for _, anc_i in rows_ct.values())
    max_right = max(len(vals) - anc_i for vals, anc_i in rows_ct.values())
    h_img = r_hi - r_lo + 1
    w_img = max_left + max_right
    if w_img < 16:
        return None

    img = np.full((h_img, w_img), np.nan, dtype=np.float32)
    for r, (vals, anc_i) in rows_ct.items():
        c0 = max_left - anc_i
        img[r - r_lo, c0 : c0 + len(vals)] = vals

    # Trim columns that are completely NaN
    col_valid = np.isfinite(img).any(axis=0)
    if not col_valid.any():
        return None
    c_idx = np.flatnonzero(col_valid)
    img = img[:, int(c_idx[0]) : int(c_idx[-1]) + 1]

    band_mean = float(np.concatenate(bp_samples).mean()) if bp_samples else float("nan")
    return {
        "image": img,
        "band_mean": band_mean,
        "slice_axis": slice_ax,
        "n_rows": int(img.shape[0]),
        "n_cols": int(img.shape[1]),
    }


def save_v9_flattened_sheets_figure(
    out_path,
    ct_np: np.ndarray,
    phi_al_np: np.ndarray,
    title: str,
    *,
    band_p_np: np.ndarray | None = None,
    z_slice: int | None = None,
    max_sheets: int | None = None,
) -> int:
    """Render a dynamic-grid contact sheet of **ALL 2D flattened raw-CT textured papyrus sheets**
    sampled directly on every raw `phi_aligned == k` isosurface (ZERO ridge snapping!):
      - Panel 0: Raw XY CT slice (`Z=z_sl`) with all rendered `phi = k` contours overlaid & labeled
      - Remaining panels: 2D flattened CT texture images for EVERY extracted wrap `k` in consecutive
        order (1:1 voxel arc-length; set `max_sheets` to cap if desired, default `None` = all wraps).
    Returns the number of rendered flattened sheets.
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    out_p = Path(out_path)
    side = int(ct_np.shape[0])
    z_sl = int(z_slice) if z_slice is not None else side // 2

    fg = ct_np > 0
    pf_fg = phi_al_np[fg]
    pf_fg = pf_fg[np.isfinite(pf_fg)]
    if pf_fg.size == 0:
        return 0

    k_lo = int(math.ceil(float(np.percentile(pf_fg, 0.5))))
    k_hi = int(math.floor(float(np.percentile(pf_fg, 99.5))))
    cand_ks = list(range(k_lo, k_hi + 1))

    # Flatten every candidate integer wrap and keep valid substantial sheets
    rendered: list[tuple[int, dict]] = []
    for k in cand_ks:
        res = flatten_winding_sheet_ct(ct_np, phi_al_np, float(k), band_p_np=band_p_np)
        if res is not None and int(np.isfinite(res["image"]).sum()) >= 1500:
            rendered.append((k, res))

    if max_sheets is not None and len(rendered) > int(max_sheets):
        pick_idx = np.linspace(0, len(rendered) - 1, int(max_sheets), dtype=int)
        rendered = [rendered[int(i)] for i in pick_idx]

    n_total_panels = 1 + len(rendered)
    n_cols = 5 if n_total_panels >= 13 else 4
    n_rows = max(1, int(math.ceil(float(n_total_panels) / float(n_cols))))

    vmin, vmax = float(np.percentile(ct_np[fg], 2)), float(np.percentile(ct_np[fg], 98))
    cmap_turbo = plt.get_cmap("turbo")
    cmap_gray = plt.get_cmap("gray").with_extremes(bad=(0.08, 0.08, 0.14))
    ax_names = ("Z", "Y", "X")

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 4.9 * n_rows))
    axes_flat = np.asarray(axes).ravel()

    # Panel 0: XY CT slice with exact rendered phi = k contours colored & labeled to match Panels 1..N
    ax0 = axes_flat[0]
    ax0.imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)
    colors_k = [
        cmap_turbo(0.08 + 0.84 * i / max(len(rendered) - 1, 1)) for i in range(len(rendered))
    ]
    for (k, _res), col in zip(rendered, colors_k):
        try:
            cs = ax0.contour(
                np.ma.masked_where(ct_np[z_sl] == 0, phi_al_np[z_sl]),
                levels=[float(k)],
                colors=[col],
                linewidths=1.8,
            )
            segs = [s for s in (cs.allsegs[0] if getattr(cs, "allsegs", None) else []) if len(s) > 0]
            if segs:
                longest = max(segs, key=lambda s: len(s))
                mid_pt = longest[len(longest) // 2]
                ax0.text(
                    float(mid_pt[0]),
                    float(mid_pt[1]),
                    f"k={k}",
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    path_effects=[pe.withStroke(linewidth=2.0, foreground="black")],
                    bbox=dict(boxstyle="round,pad=0.10", facecolor=col, edgecolor="black", alpha=0.88, lw=0.5),
                )
        except ValueError:
            pass
    ax0.set_title(f"Ref CT (Z={z_sl}) + all {len(rendered)} raw phi=k", fontsize=9.5)
    ax0.axis("off")

    # Panels 1..N: Flattened 2D raw-CT textured papyrus sheets for EVERY wrap k
    for slot in range(1, len(axes_flat)):
        ax = axes_flat[slot]
        if slot - 1 >= len(rendered):
            ax.axis("off")
            continue
        k, res = rendered[slot - 1]
        col = colors_k[slot - 1]
        img = res["image"]
        ax.imshow(img, cmap=cmap_gray, vmin=vmin, vmax=vmax, aspect="equal")
        bm_str = f" | bp={res['band_mean']:.2f}" if math.isfinite(res["band_mean"]) else ""
        ax.set_title(
            f"Wrap k={k} ({res['n_rows']}x{res['n_cols']}, ax={ax_names[res['slice_axis']]}){bm_str}",
            fontsize=9.0,
            color="black",
            bbox=dict(boxstyle="round,pad=0.16", facecolor=col, edgecolor="black", alpha=0.30, lw=0.7),
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{title} | ALL {len(rendered)} raw phi=k flattened CT sheets (ZERO ridge snapping)",
        fontsize=12,
    )
    fig.tight_layout()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return len(rendered)
