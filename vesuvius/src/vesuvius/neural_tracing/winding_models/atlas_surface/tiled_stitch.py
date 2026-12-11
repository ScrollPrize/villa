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
    snap_ridge: bool = True,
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
            # Weighted 3-step Huber offset estimate
            c_ij = float((w * diff).sum() / w_sum)
            for _ in range(3):
                r = np.abs(diff - c_ij)
                rw = w * np.where(r <= 0.15, 1.0, 0.15 / np.maximum(r, 1e-8))
                c_ij = float((rw * diff).sum() / max(float(rw.sum()), 1e-8))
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


@torch.no_grad()
def save_v9_sheets_3d_figure(
    out_path,
    ct_np: np.ndarray,
    band_p_t: torch.Tensor,
    Q_t: torch.Tensor,
    phi_96_t: torch.Tensor,
    title: str,
    *,
    z_slice: int | None = None,
    band_mask_thresh: float = 0.45,
    max_faces_total: int = 16000,
) -> int:
    """Extract all integer `phi = k` wraps via `infer_cube_all_windings` (at 96^3 for fast,
    smooth 3D meshing, scaled into 192^3 voxel coords) and render a crisp 1x3 3D sheets figure:
      [0] 3D lit isometric view (elev=26, azim=-55) colored sequentially by wrap `k`
      [1] 3D lit side-stack view (elev=10, azim=25) showing wrap spacing & non-intersection
      [2] XY Raw CT (`Z=z_sl`) + extracted ridge-snapped sheet cross-sections colored by `k`
    Returns the number of extracted windings.
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_p = Path(out_path)
    side = int(ct_np.shape[0])
    z_sl = int(z_slice) if z_slice is not None else side // 2

    # Run extraction cleanly at 96^3 (matches phi_96 native resolution -> fast ~0.15s & smooth faces)
    bp_4d = band_p_t.detach().float().cpu()
    if bp_4d.ndim == 3:
        bp_4d = bp_4d[None, None]
    elif bp_4d.ndim == 4:
        bp_4d = bp_4d[None]
    Q_5d = Q_t.detach().float().cpu()
    if Q_5d.ndim == 4:
        Q_5d = Q_5d[None]
    p96_5d = phi_96_t.detach().float().cpu()
    if p96_5d.ndim == 3:
        p96_5d = p96_5d[None, None]
    elif p96_5d.ndim == 4:
        p96_5d = p96_5d[None]

    s96 = int(p96_5d.shape[2])
    scale = float(side) / float(s96)
    bp_96 = F.avg_pool3d(bp_4d, kernel_size=2, stride=2) if int(bp_4d.shape[2]) == 2 * s96 else bp_4d
    Q_96 = F.avg_pool3d(Q_5d, kernel_size=2, stride=2) if int(Q_5d.shape[2]) == 2 * s96 else Q_5d

    ext = infer_cube_all_windings(
        bp_96,
        Q_96,
        p96_5d,
        band_mask_thresh=float(band_mask_thresh),
        align_band_thresh=0.50,
        snap_ridge=True,
        snap_band_thresh=0.45,
        max_snap_vx=1.0,
        min_verts=24,
    )
    windings = ext["windings"]

    fig = plt.figure(figsize=(20.5, 6.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax3 = fig.add_subplot(1, 3, 3)

    vmin, vmax = float(np.percentile(ct_np, 2)), float(np.percentile(ct_np, 98))
    ax3.imshow(ct_np[z_sl], cmap="gray", vmin=vmin, vmax=vmax)

    if windings:
        ks = [int(w["k"]) for w in windings]
        k_lo, k_hi = min(ks), max(ks)
        k_span = max(k_hi - k_lo, 1)
        cmap = plt.get_cmap("turbo")

        total_faces = sum(int(w["faces"].shape[0]) for w in windings)
        stride = max(1, int(math.ceil(float(total_faces) / float(max(max_faces_total, 1)))))

        light_dir = np.array([0.38, -0.48, 0.79], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        all_tris = []
        all_rgba = []
        for w in windings:
            verts_zyx = np.asarray(w["verts_zyx"], dtype=np.float32) * scale
            faces = np.asarray(w["faces"], dtype=np.int32)
            col_rgb = np.array(cmap(0.08 + 0.84 * (int(w["k"]) - k_lo) / k_span)[:3], dtype=np.float32)

            # Panel 3: cross-section of extracted 3D sheet vertices near Z = z_sl
            near_sl = np.abs(verts_zyx[:, 0] - float(z_sl)) <= 2.0
            if near_sl.any():
                ax3.scatter(
                    verts_zyx[near_sl, 2],
                    verts_zyx[near_sl, 1],
                    s=5.0,
                    color=col_rgb,
                    alpha=0.92,
                    linewidths=0,
                )

            if faces.shape[0] == 0:
                continue
            f_sub = faces[::stride]
            # Plot in (X, Y, Z) display coordinates so Z points up cleanly
            verts_xyz = verts_zyx[:, [2, 1, 0]]
            tris = verts_xyz[f_sub]  # (F, 3, 3)
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            fn = np.cross(e1, e2)
            fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
            fn_u = fn / np.maximum(fn_len, 1e-6)
            shade = 0.38 + 0.62 * np.abs((fn_u * light_dir[None, :]).sum(axis=-1))
            rgb = np.clip(col_rgb[None, :] * shade[:, None], 0.0, 1.0)
            rgba = np.concatenate([rgb, np.full((tris.shape[0], 1), 0.92, dtype=np.float32)], axis=-1)
            all_tris.append(tris)
            all_rgba.append(rgba)

        if all_tris:
            tris_cat = np.concatenate(all_tris, axis=0)
            rgba_cat = np.concatenate(all_rgba, axis=0)
            for ax3d, elev, azim, vtitle in (
                (ax1, 26, -55, f"1. 3D Extracted Sheets ({len(windings)} wraps, k={k_lo}..{k_hi}) — Iso"),
                (ax2, 10, 28, f"2. 3D Extracted Sheets (side stack view)"),
            ):
                poly = Poly3DCollection(tris_cat, facecolors=rgba_cat, edgecolors="none", antialiased=False)
                ax3d.add_collection3d(poly)
                ax3d.set_xlim(0, side)
                ax3d.set_ylim(0, side)
                ax3d.set_zlim(0, side)
                ax3d.set_xlabel("X", fontsize=8)
                ax3d.set_ylabel("Y", fontsize=8)
                ax3d.set_zlabel("Z", fontsize=8)
                ax3d.view_init(elev=elev, azim=azim)
                ax3d.set_title(vtitle, fontsize=10)
    else:
        for ax3d in (ax1, ax2):
            ax3d.text2D(0.5, 0.5, "No windings extracted above band_p > 0.45", ha="center", va="center", transform=ax3d.transAxes)
            ax3d.set_title("3D Extracted Sheets (none)", fontsize=10)

    ax3.set_title(f"3. XY CT (Z={z_sl}) + Extracted 3D Sheet Cross-Sections", fontsize=10)
    ax3.axis("off")

    fig.suptitle(f"{title} | extracted={len(windings)} wraps (circ_R={ext['circ_R']:.2f})", fontsize=11.5)
    fig.tight_layout()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return len(windings)
