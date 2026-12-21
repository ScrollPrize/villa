"""Step 3.2: Dead-simple implicit extraction (`infer_cube_all_windings`) & full-volume tiled stitching.

Single-cube extraction:
  1. Use direct `phi_192`, or upsample legacy `phi_96` and align once using the predicted band.
  2. Extract all integer levels without masking or snapping.
  3. If supplied, sample band probability at the resulting vertices as metadata.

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
import warnings

import numpy as np
import torch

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
    band_p: torch.Tensor | None = None,
    Q: torch.Tensor | None = None,
    phi_96: torch.Tensor | None = None,
    *,
    phi_192: torch.Tensor | None = None,
    band_mask_thresh: float | None = None,
    align_band_thresh: float = 0.50,
    snap_ridge: bool = False,
    snap_band_thresh: float = 0.50,
    max_snap_vx: float = 1.5,
    min_verts: int = 32,
) -> dict[str, object]:
    """Extract v9 from phi_96 or a direct field from phi_192.

    Direct phase needs no auxiliary output. Without a predicted band, omit
    vertex confidence and circular concentration. V9 uses one circular offset
    for the cube. Q and old masking and snapping options remain for compatibility.
    """
    if band_mask_thresh is not None or snap_ridge:
        warnings.warn("Mesh masking and snapping are disabled. Use vertex band_p for confidence.",
                      DeprecationWarning, stacklevel=2)
    if (phi_96 is None) == (phi_192 is None):
        raise ValueError("Provide exactly one of phi_96 or phi_192")
    bp_3d = None
    diagnostics = {}
    if band_p is None:
        if phi_192 is None:
            raise ValueError("A predicted band is required for phi_96 alignment")
        phi_al = phi_192.float().reshape(phi_192.shape[-3:])
        offset = 0.
    else:
        bp_3d = band_p[0, 0].float() if band_p.ndim == 5 else (band_p[0].float() if band_p.ndim == 4 else band_p.float())
        d, h, w = (int(v) for v in bp_3d.shape)
        if phi_192 is not None:
            if phi_192.shape[-3:] != (d, h, w):
                raise ValueError("Direct phase and band must have the same resolution")
            field = phi_192.reshape(1, 1, d, h, w)
        else:
            field = trilinear_upsample_3d(phi_96.float().reshape(1, 1, *phi_96.shape[-3:]), (d, h, w))
        phi_al_b, c_cube, circ_r = align_phase_circular_3d(
            field, bp_3d[None, None], band_thresh=align_band_thresh, direct=phi_192 is not None
        )
        phi_al = phi_al_b[0, 0]
        offset = float(c_cube[0].item())
        diagnostics["circ_R"] = float(circ_r[0].item())

    phi_np = phi_al.detach().cpu().numpy()
    k_lo = math.ceil(float(phi_np.min()))
    k_hi = math.floor(float(phi_np.max()))

    windings: list[dict] = []
    for k in range(k_lo, k_hi + 1):
        verts, faces = extract_level_set_mesh(phi_np, float(k))
        if len(verts) < min_verts or not len(faces):
            continue
        winding = dict(k=k, verts_zyx=verts, faces=faces)
        if bp_3d is not None:
            points = torch.as_tensor(verts, dtype=torch.float32, device=bp_3d.device)
            prob = sample_volume_points(bp_3d[None, None], points[None])[0, :, 0]
            winding["band_p"] = prob.cpu().numpy()
        windings.append(winding)

    return {
        "phi_aligned": phi_al,
        "c_cube": offset,
        **diagnostics,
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


def _z2_components(n: int, edges: list[tuple[int, int, int, float]]) -> np.ndarray:
    """Label each tile with the connected group of tiles the sign edges `(i, j, s_ij, w)` join it to."""
    parent = list(range(n))

    def _root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _s, _w in edges:
        ri, rj = _root(int(i)), _root(int(j))
        if ri != rj:
            parent[rj] = ri
    return np.array([_root(i) for i in range(n)], dtype=np.int64)


# A group's tile majority is clear when at least this share of its tiles agree and they lead by at least
# _Z2_CLEAR_LEAD tiles, so the majority still holds if one tile changes sides.
_Z2_WEAK_MAJORITY = 0.6
_Z2_CLEAR_LEAD = 3
_Z2_FIT_TOL = 0.15  # wraps between an overlap sample and the overlap's single offset for one relative sign
_Z2_FIT_SHARE = 0.8  # overlap weight one relative sign must fit, while the other fits at most 1 minus this
_Z2_FIT_MIN_WEIGHT = 64.0  # overlap weight (taper times foreground, half-resolution voxels) the fit needs to orient
_Z2_RADIAL_MIN = 0.25  # mean cosine a cluster's radial vote needs before it joins the cluster to others


def _clear_majority(lead: int, n: int) -> int:
    """+1 or -1 when n tiles whose signs sum to ``lead`` have a clear majority (see _Z2_WEAK_MAJORITY), else 0."""
    if abs(lead) < _Z2_CLEAR_LEAD or n + abs(lead) < 2 * _Z2_WEAK_MAJORITY * n:
        return 0
    return 1 if lead > 0 else -1


def _overlap_fit_sign(
    pi: np.ndarray, pj: np.ndarray, w: np.ndarray, vote: int = 1
) -> tuple[int, int, float, float | None]:
    """Sign, level and offsets of an overlap below the sign cutoff, from its phase values.

    For s = +1 and s = -1 one weighted Huber offset is fitted to ``pi - s * pj`` over every weighted voxel of
    the overlap, and s fits when at least _Z2_FIT_SHARE of the weight lies within _Z2_FIT_TOL wraps of its
    offset. Returns ``(s, level, offset, other)`` with ``offset`` the one fitted for s:

    - level 2 when the phase settles s: s fits and the other sign fits at most 1 - _Z2_FIT_SHARE.
    - level 1 when a sign fits but the phase cannot rule the other one out, as across a shallow overlap where
      the phase hardly changes. s is +1, both tiles as the model wrote them, when +1 fits, else -1. When both
      fit, ``other`` is the offset for -1, so the overlap stays continuous whichever sign its tiles end with.
    - level 0 when neither sign fits or the overlap holds less than _Z2_FIT_MIN_WEIGHT. s is the sign of the
      gradient vote, ``vote``, and the overlap orients nothing.

    ``other`` is None unless both signs fit at level 1.
    """
    vote = 1 if vote >= 0 else -1
    w = np.asarray(w, dtype=np.float64)
    total = float(w.sum())
    if total <= 0.0:
        return vote, 0, 0.0, None
    pi = np.asarray(pi, dtype=np.float64)
    pj = np.asarray(pj, dtype=np.float64)
    share, offset = {}, {}
    for s in (1, -1):
        d = pi - s * pj
        offset[s] = _weighted_huber_offset(d, w)
        share[s] = float(w[np.abs(d - offset[s]) <= _Z2_FIT_TOL].sum()) / total
    s, level = vote, 0
    if total >= _Z2_FIT_MIN_WEIGHT:
        for t in (1, -1):
            if share[t] >= _Z2_FIT_SHARE and share[-t] <= 1.0 - _Z2_FIT_SHARE:
                s, level = t, 2
        if not level and max(share.values()) >= _Z2_FIT_SHARE:
            s, level = (1 if share[1] >= _Z2_FIT_SHARE else -1), 1
    other = float(offset[-s]) if level == 1 and share[-s] >= _Z2_FIT_SHARE else None
    return s, level, float(offset[s]), other


def _orient_sign_groups(
    signs: np.ndarray,
    components: np.ndarray,
    weak_edges: list[tuple[int, int, int, float, int]] = (),
    radial: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Choose the one flip each group of sign-joined tiles is left with (``components`` labels the groups).

    Groups are first joined into clusters, by the strongest evidence first:

    1. overlaps of level 2, whose phase values settle the relative sign, heaviest first,
    2. clear radial votes (_Z2_RADIAL_MIN), so that the phase of their clusters grows the same way around the
       umbilicus wherever they sit,
    3. overlaps of level 1, whose phase fits a relative sign but cannot rule out the other one, as across a
       shallow overlap, heaviest first.

    An overlap never turns two groups of _Z2_CLEAR_LEAD or more tiles against each other when the tiles of each
    agree. Each cluster then takes one flip: the direction of its clear tile majority (see _clear_majority),
    else inward by its radial vote (or the way the largest cluster grows), else the direction of such a group
    in it, else the majority of its largest group.

    ``weak_edges`` are the overlaps too weak for a sign edge, ``(i, j, s_ij, w, level)`` (see
    _overlap_fit_sign). ``radial`` holds, for each tile, the outward component of its phase gradient as the
    model wrote it and the weight behind it (see _tile_radial_votes in infer_volume). Their ratio over a
    cluster is its radial vote, negative when the phase grows towards the umbilicus.
    """
    signs = np.asarray(signs).astype(np.int8, copy=True)
    n = len(signs)
    _, group = np.unique(np.asarray(components), return_inverse=True)
    k = int(group.max()) + 1 if n else 0

    def per_group(x: np.ndarray) -> list:
        return np.bincount(group, weights=x, minlength=k).tolist()

    group_size = [int(x) for x in per_group(np.ones(n))]
    group_lead = [int(x) for x in per_group(signs)]
    fixed = [abs(d) == m >= _Z2_CLEAR_LEAD for d, m in zip(group_lead, group_size)]
    # union-find over groups: rel[g] is the flip of g relative to parent[g], and a root holds its cluster's
    # sums in its own frame: tiles, tile lead, radial sums and the flip a fixed group asks for (0 for none)
    parent, rel = list(range(k)), [1] * k
    tiles, lead = list(group_size), list(group_lead)
    outward, weight = (per_group(signs * radial[0]), per_group(radial[1])) if radial is not None else ([0.0] * k, [0.0] * k)
    need = [int(np.sign(d)) if f else 0 for d, f in zip(group_lead, fixed)]

    def find(g: int) -> tuple[int, int]:
        f = 1
        while parent[g] != g:
            f *= rel[g]
            g = parent[g]
        return g, f

    def join(ra: int, rb: int, t: int) -> None:
        # join the clusters of roots ra and rb with flip_rb == t * flip_ra, the larger one keeps its frame
        if tiles[ra] < tiles[rb]:
            ra, rb = rb, ra
        parent[rb], rel[rb] = ra, t
        tiles[ra] += tiles[rb]
        lead[ra] += t * lead[rb]
        outward[ra] += t * outward[rb]
        weight[ra] += weight[rb]
        need[ra] = need[ra] or t * need[rb]

    def join_overlaps(level: int) -> int:
        joined = 0
        edges = [(-float(w), int(i), int(j), int(s)) for i, j, s, w, lv in weak_edges if lv == level]
        for _, i, j, s in sorted(edges):
            ra, fa = find(int(group[i]))
            rb, fb = find(int(group[j]))
            # the overlap holds when flip_i * flip_j == s * sigma_i * sigma_j
            t = s * int(signs[i]) * int(signs[j]) * fa * fb
            if ra != rb and not (need[ra] and need[rb] and need[rb] != t * need[ra]):
                join(ra, rb, t)
                joined += 1
        return joined

    joined = join_overlaps(2)
    clear = [r for r in range(k) if parent[r] == r and weight[r] > 0.0 and abs(outward[r]) >= _Z2_RADIAL_MIN * weight[r]]
    clear.sort(key=lambda r: -tiles[r])
    for r in clear[1:]:
        join(clear[0], r, 1 if outward[clear[0]] * outward[r] > 0.0 else -1)
    joined += join_overlaps(1)

    members: dict[int, list[tuple[int, int]]] = {}
    for g in range(k):
        r, f = find(g)
        members.setdefault(r, []).append((g, f))
    first = np.full(k, n, dtype=np.int64)
    np.minimum.at(first, group, np.arange(n))

    def by_size(g: int) -> tuple[int, int]:
        return group_size[g], -int(first[g])

    flip = np.ones(k, dtype=np.int8)
    rule = [""] * k
    votes: dict[int, float] = {}
    grows = -1.0  # -1 when the largest cluster grows inward, 1 when its tile majority leaves it growing outward
    for at, r in enumerate(sorted(members, key=lambda r: (-tiles[r], r))):
        cluster = members[r]
        fr = _clear_majority(lead[r], tiles[r])
        if fr:
            why = "tile_majority"
        elif weight[r] > 0.0:
            fr, why = (1 if grows * outward[r] > 0.0 else -1), "umbilicus"
            votes.update((g, fr * outward[r] / weight[r]) for g, _ in cluster)
        else:
            big, f = max(cluster, key=lambda m: by_size(m[0]))
            fr, why = need[r] or (-1 if group_lead[big] * f < 0 else 1), "overlap"
        if at == 0 and fr * outward[r] > 0.0:
            grows = 1.0
        for g, f in cluster:
            flip[g], rule[g] = fr * f, why
        if why == "overlap":
            for g in [g for g, _ in cluster if fixed[g]] or [big]:
                rule[g] = "tile_majority" if group_lead[g] else "solver"
    signs = (signs * flip[group]).astype(np.int8)
    stats: dict = {
        "orientation_rule": rule[max(range(k), key=by_size)] if k else "solver",
        "groups_by_rule": {r: rule.count(r) for r in sorted(set(rule))},
        "clusters": len(members),
        "settled_overlaps": sum(1 for e in weak_edges if e[4] == 2),
        "shallow_overlaps": sum(1 for e in weak_edges if e[4] == 1),
        "joined_by_overlap": joined,
        "joined_by_umbilicus": max(len(clear) - 1, 0),
    }
    if votes:
        stats["umbilicus_groups"] = len(votes)
        stats["radial_vote"] = votes[max(votes, key=by_size)]
    return signs, stats


def _solve_z2_from_edges(
    n: int,
    edges: list[tuple[int, int, int, float]],
    weak_edges: list[tuple[int, int, int, float, int]] = (),
) -> tuple[np.ndarray, dict]:
    """Solve global per-tile signs `sigma_i in {+1, -1}` from weighted pairwise sign edges `(i, j, s_ij, w)`.

    ``weak_edges`` go to _orient_sign_groups, which chooses each group's flip.
    """
    if n <= 1:
        return np.ones((n,), dtype=np.int8), {
            "edges": 0, "frustrated": 0, "frustrated_frac": 0.0, "majority_frac": 1.0, "components": n,
        }

    edges_sorted = sorted(edges, key=lambda e: -e[3])
    parent = list(range(n))
    rel_sign = [1] * n

    def _find(x: int) -> tuple[int, int]:
        # Iterative path compression so very large tile graphs never hit recursion limits
        trail = []
        cur = x
        while parent[cur] != cur:
            trail.append(cur)
            cur = parent[cur]
        root = cur
        acc = 1
        for node in reversed(trail):
            acc *= rel_sign[node]
            rel_sign[node] = acc
            parent[node] = root
        return root, (1 if x == root else rel_sign[x])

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
        for i in range(1, n):  # tile 0 stays fixed here, each group's flip is chosen below
            score = sum(w * s_ij * int(signs[i]) * int(signs[j]) for j, s_ij, w in adj[i])
            if score < -1e-6:
                signs[i] = -signs[i]
                flipped = True
        if not flipped:
            break

    # The edges fix the signs only up to one flip per connected group of tiles, and the solve above takes
    # it from whichever tile the group starts at, so two runs over different crops or tile orders can
    # write opposite phase orientations. _orient_sign_groups joins groups through the weak overlaps whose
    # phase settles their sign and orients each cluster from its own tiles, which makes it run independent.
    # majority_frac near 0.5 means the orientation is not well determined.
    components = _z2_components(n, edges)
    signs, orient_stats = _orient_sign_groups(signs, components, weak_edges)

    frustrated = sum(1 for i, j, s_ij, _ in edges if int(signs[i]) * int(signs[j]) != s_ij)
    return signs, {
        "edges": len(edges),
        "frustrated": int(frustrated),
        "frustrated_frac": float(frustrated) / max(len(edges), 1),
        "majority_frac": float((signs > 0).mean()),
        "components": int(len(np.unique(components))),
        **orient_stats,
    }


def _weighted_huber_offset(
    diff: np.ndarray,
    weights: np.ndarray,
    *,
    beta: float = 0.15,
    n_iter: int = 24,
) -> float:
    """Exact weighted Huber offset via bracketed bisection on monotone stationarity."""
    w_pos = weights > 0.0
    d_act = np.asarray(diff[w_pos], dtype=np.float64)
    w_act = np.asarray(weights[w_pos], dtype=np.float64)
    if d_act.size == 0:
        return 0.0
    lo_c = float(d_act.min())
    hi_c = float(d_act.max())
    inv_b = 1.0 / max(float(beta), 1e-6)
    for _ in range(int(n_iter)):
        mid_c = 0.5 * (lo_c + hi_c)
        if float((w_act * np.clip((d_act - mid_c) * inv_b, -1.0, 1.0)).sum()) > 0.0:
            lo_c = mid_c
        else:
            hi_c = mid_c
    return 0.5 * (lo_c + hi_c)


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
    weak: list[tuple[int, int, int, float, int]] = []  # overlaps below min_cosine_conf, plus their level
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
            banded = float(w.sum()) >= 4.0
            if not banded:
                # too little band for a sign edge, but the offset sync uses this overlap all the same, so
                # its sign over the whole overlap still joins the two tiles' groups as a weak overlap
                w = (tapers[i][sl_i] * tapers[j][sl_j]).astype(np.float32)
                if "fg_96" in tiles[i] and "fg_96" in tiles[j]:
                    w *= (tiles[i]["fg_96"][sl_i] & tiles[j]["fg_96"][sl_j]).astype(np.float32)
                if float(w.sum()) < 4.0:
                    continue
            gi = grads[i][(slice(None), *sl_i)]
            gj = grads[j][(slice(None), *sl_j)]
            dot = (gi * gj).sum(axis=0)
            norm_prod = np.sqrt((gi * gi).sum(axis=0) * (gj * gj).sum(axis=0)) + 1e-8
            signed_sum = float((w * dot).sum())
            denom = float((w * norm_prod).sum())
            conf = abs(signed_sum) / max(denom, 1e-8)
            s_ij = 1 if signed_sum >= 0.0 else -1
            if banded and conf >= float(min_cosine_conf):
                edges.append((i, j, s_ij, abs(signed_sum)))
            else:
                # below the cutoff the gradient vote alone is unreliable: the overlap's phase values on the
                # weights the offset sync uses settle its sign, or keep the vote's sign when they fit it but
                # cannot tell the signs apart (see _overlap_fit_sign)
                wf = (tapers[i][sl_i] * tapers[j][sl_j]).astype(np.float32)
                if "fg_96" in tiles[i] and "fg_96" in tiles[j]:
                    wf *= (tiles[i]["fg_96"][sl_i] & tiles[j]["fg_96"][sl_j]).astype(np.float32)
                s_ij, level, _, _ = _overlap_fit_sign(tiles[i]["phi_96"][sl_i], tiles[j]["phi_96"][sl_j], wf, s_ij)
                weak.append((i, j, s_ij, float(wf.sum()), level))

    return _solve_z2_from_edges(n, edges, weak)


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
            c_ij = _weighted_huber_offset(pi - pj, w)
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


def _select_sheet_slice_axis(
    phi_al_np: np.ndarray,
    fg_mask_np: np.ndarray | None = None,
) -> int:
    """Pick the slicing axis most parallel to sheets (preferring Z=0 within 1.35x of min)."""
    gz, gy, gx = np.gradient(phi_al_np[::2, ::2, ::2])
    if fg_mask_np is not None:
        fg2 = fg_mask_np[::2, ::2, ::2]
        if fg2.any():
            means = [float(np.abs(gz[fg2]).mean()), float(np.abs(gy[fg2]).mean()), float(np.abs(gx[fg2]).mean())]
        else:
            means = [float(np.abs(gz).mean()), float(np.abs(gy).mean()), float(np.abs(gx).mean())]
    else:
        means = [float(np.abs(gz).mean()), float(np.abs(gy).mean()), float(np.abs(gx).mean())]
    ax_min = int(np.argmin(means))
    return 0 if means[0] <= 1.35 * max(means[ax_min], 1e-6) else ax_min


def _resample_polyline_arclen(poly_xy: np.ndarray, step: float) -> np.ndarray | None:
    """Resample a `(N, 2)` 2D polyline at uniform arc-length spacing `step`."""
    if poly_xy.shape[0] < 4:
        return None
    diffs = np.diff(poly_xy, axis=0)
    seg_len = np.sqrt((diffs * diffs).sum(axis=1))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(cum_s[-1])
    if total_len < max(6.0, 2.0 * step):
        return None
    n_s = max(2, int(round(total_len / step)) + 1)
    s_grid = np.linspace(0.0, total_len, n_s, dtype=np.float32)
    cols = np.interp(s_grid, cum_s, poly_xy[:, 0]).astype(np.float32)
    rows = np.interp(s_grid, cum_s, poly_xy[:, 1]).astype(np.float32)
    return np.stack((cols, rows), axis=-1)


def _polyline_pair_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Fast symmetric mean nearest-neighbor distance between two `(N, 2)` polylines (8-pt subsample)."""
    na = min(len(a), 8)
    nb = min(len(b), 8)
    sa = a[np.linspace(0, len(a) - 1, na, dtype=int)]
    sb = b[np.linspace(0, len(b) - 1, nb, dtype=int)]
    d2 = ((sa[:, None, :] - sb[None, :, :]) ** 2).sum(axis=-1)
    return 0.5 * (float(np.sqrt(d2.min(axis=1)).mean()) + float(np.sqrt(d2.min(axis=0)).mean()))


def _orient_polyline_to_prev(pts: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Orient `pts` to match `prev` robustly even on 180-deg U-bends and tight curls."""
    ns = min(len(pts), len(prev), 9)
    idx_cur = np.linspace(0, len(pts) - 1, ns, dtype=int)
    idx_prv = np.linspace(0, len(prev) - 1, ns, dtype=int)
    p_prv = prev[idx_prv]
    d_fwd = float(((pts[idx_cur] - p_prv) ** 2).sum())
    d_rev = float(((pts[::-1][idx_cur] - p_prv) ** 2).sum())
    return pts[::-1].copy() if d_rev < d_fwd else pts


def extract_cube_sheet_surfaces(
    phi_al_np: np.ndarray,
    *,
    band_p_np: np.ndarray | None = None,
    fg_mask_np: np.ndarray | None = None,
    origin_zyx: tuple[int, int, int] = (0, 0, 0),
    grid_step: int = 2,
    min_rows: int = 6,
    min_cols: int = 6,
    min_verts: int = 48,
    min_band_mean: float = 0.25,
    max_branch_match_dist: float | None = None,
    slice_axis: int | None = None,
) -> list[dict[str, object]]:
    """Extract all valid integer phase sheets `phi_al == k` as fold-safe structured `(R, C, 3)` XYZ grids.

    Uses multi-branch 2D marching-squares contour tracking (`contourpy`) along `slice_axis` (default
    auto-selected, preferring Z=0) with uniform arc-length resampling (`ds = grid_step`) and
    nearest-anchor row alignment, so tightly bent, curled, or U-folded sheets stay intact without
    dropping >90-deg regions.

    Returned coordinates are float32 **XYZ** in the same voxel coordinate space as `origin_zyx`
    (`-1.0` where invalid), ready to pass directly into `vc_reader.tifxyz.Surface` and `tifxyz.write`.
    """
    import contourpy

    phi_f = np.asarray(phi_al_np, dtype=np.float32)
    fg_b = np.asarray(fg_mask_np, dtype=bool) if fg_mask_np is not None else np.ones(phi_f.shape, dtype=bool)
    bp_f = np.asarray(band_p_np, dtype=np.float32) if band_p_np is not None else None
    step = max(1, int(grid_step))
    match_dist = float(max_branch_match_dist) if max_branch_match_dist is not None else max(10.0, 4.5 * step)

    pf_fg = phi_f[fg_b]
    pf_fg = pf_fg[np.isfinite(pf_fg)]
    if pf_fg.size < 64:
        return []

    slice_ax = _select_sheet_slice_axis(phi_f, fg_b) if slice_axis is None else int(slice_axis)
    phi_v = np.moveaxis(phi_f, slice_ax, 0)
    fg_v = np.moveaxis(fg_b.astype(np.float32), slice_ax, 0)
    bp_v = np.moveaxis(bp_f, slice_ax, 0) if bp_f is not None else None
    n_slices = int(phi_v.shape[0])
    z0, y0, x0 = (float(origin_zyx[0]), float(origin_zyx[1]), float(origin_zyx[2]))

    k_lo = int(math.ceil(float(pf_fg.min())))
    k_hi = int(math.floor(float(pf_fg.max())))
    slice_indices = list(range(0, n_slices, step))

    # Pre-build contour generators once per slice (reused across all k levels!)
    slice_cgs: list[tuple[int, object, float, float]] = []
    for r in slice_indices:
        sl = phi_v[r]
        smin, smax = float(sl.min()), float(sl.max())
        if math.isfinite(smin) and math.isfinite(smax):
            slice_cgs.append((r, contourpy.contour_generator(z=sl), smin, smax))

    surfaces: list[dict[str, object]] = []
    for k in range(k_lo, k_hi + 1):
        kf = float(k)
        # Active/finished branches: each branch holds rows[(row_slot, r, pts2d, anc_i, fg_1d, bp_1d)]
        active: list[dict] = []
        finished: list[dict] = []

        for row_slot, (r, cg, smin, smax) in enumerate(slice_cgs):
            if smin > kf or smax < kf:
                if active:
                    finished.extend(active)
                    active = []
                continue
            raw_lines = cg.lines(kf)
            polys: list[np.ndarray] = []
            for ln in raw_lines:
                rs = _resample_polyline_arclen(np.asarray(ln, dtype=np.float32), float(step))
                if rs is not None:
                    polys.append(rs)

            if not polys:
                if active:
                    finished.extend(active)
                    active = []
                continue

            # Greedy closest-pair matching between active branches from previous row_slot and new polys
            pairs: list[tuple[float, int, int]] = []
            for bi, br in enumerate(active):
                if br["last_slot"] != row_slot - 1:
                    continue
                for pi, poly in enumerate(polys):
                    d = _polyline_pair_dist(br["last_pts"], poly)
                    if d <= match_dist:
                        pairs.append((d, bi, pi))
            pairs.sort(key=lambda x: x[0])

            matched_b: set[int] = set()
            matched_p: set[int] = set()
            for _d, bi, pi in pairs:
                if bi in matched_b or pi in matched_p:
                    continue
                matched_b.add(bi)
                matched_p.add(pi)
                br = active[bi]
                pts = _orient_polyline_to_prev(polys[pi], br["last_pts"])
                d2 = ((pts - br["last_anchor"][None, :]) ** 2).sum(axis=1)
                anc_i = int(np.argmin(d2))
                fg_1d = _trilinear_sample_2d_slice(fg_v[r], pts[:, 1], pts[:, 0]) > 0.5
                bp_1d = _trilinear_sample_2d_slice(bp_v[r], pts[:, 1], pts[:, 0]) if bp_v is not None else None
                br["rows"].append((row_slot, r, pts, anc_i, fg_1d, bp_1d))
                br["last_slot"] = row_slot
                br["last_pts"] = pts
                br["last_anchor"] = pts[anc_i]

            # Retire unmatched active branches
            next_active: list[dict] = []
            for bi, br in enumerate(active):
                if bi in matched_b:
                    next_active.append(br)
                else:
                    finished.append(br)

            # Start new branches for unmatched polylines
            for pi, poly in enumerate(polys):
                if pi in matched_p:
                    continue
                anc_i = len(poly) // 2
                fg_1d = _trilinear_sample_2d_slice(fg_v[r], poly[:, 1], poly[:, 0]) > 0.5
                bp_1d = _trilinear_sample_2d_slice(bp_v[r], poly[:, 1], poly[:, 0]) if bp_v is not None else None
                next_active.append({
                    "last_slot": row_slot,
                    "last_pts": poly,
                    "last_anchor": poly[anc_i],
                    "rows": [(row_slot, r, poly, anc_i, fg_1d, bp_1d)],
                })
            active = next_active

        finished.extend(active)

        # Pack each branch into a tight (R, C, 3) float32 XYZ grid
        branch_idx = 0
        for br in finished:
            rows = br["rows"]
            if len(rows) < min_rows:
                continue
            slot_lo = rows[0][0]
            slot_hi = rows[-1][0]
            h_grid = slot_hi - slot_lo + 1
            max_left = max(anc_i for _, _, _, anc_i, _, _ in rows)
            max_right = max(len(pts) - anc_i for _, _, pts, anc_i, _, _ in rows)
            w_grid = max_left + max_right
            if h_grid < min_rows or w_grid < min_cols:
                continue

            xyz = np.full((h_grid, w_grid, 3), -1.0, dtype=np.float32)
            mask = np.zeros((h_grid, w_grid), dtype=bool)
            band_grid = np.zeros((h_grid, w_grid), dtype=np.float32) if bp_v is not None else None

            for row_slot, r, pts, anc_i, fg_1d, bp_1d in rows:
                rr = row_slot - slot_lo
                c0 = max_left - anc_i
                c1 = c0 + len(pts)
                ok = fg_1d
                if not ok.any():
                    continue
                cols2d = pts[:, 0]
                rows2d = pts[:, 1]
                r_arr = np.full_like(cols2d, float(r))
                if slice_ax == 0:
                    # moveaxis(0->0): remaining=(Y, X) => col=X, row=Y, slice=Z
                    gx, gy, gz = x0 + cols2d, y0 + rows2d, z0 + r_arr
                elif slice_ax == 1:
                    # moveaxis(1->0): remaining=(Z, X) => col=X, row=Z, slice=Y
                    gx, gy, gz = x0 + cols2d, y0 + r_arr, z0 + rows2d
                else:
                    # moveaxis(2->0): remaining=(Z, Y) => col=Y, row=Z, slice=X
                    gx, gy, gz = x0 + r_arr, y0 + cols2d, z0 + rows2d
                row_xyz = np.stack((gx, gy, gz), axis=-1)
                mask[rr, c0:c1] = ok
                xyz[rr, c0:c1][ok] = row_xyz[ok]
                if band_grid is not None and bp_1d is not None:
                    band_grid[rr, c0:c1][ok] = np.clip(bp_1d[ok], 0.0, 1.0)

            # Trim empty border rows/columns
            r_any = mask.any(axis=1)
            c_any = mask.any(axis=0)
            if not (r_any.any() and c_any.any()):
                continue
            r_idx = np.flatnonzero(r_any)
            c_idx = np.flatnonzero(c_any)
            r0_t, r1_t = int(r_idx[0]), int(r_idx[-1]) + 1
            c0_t, c1_t = int(c_idx[0]), int(c_idx[-1]) + 1
            xyz = np.ascontiguousarray(xyz[r0_t:r1_t, c0_t:c1_t], dtype=np.float32)
            mask = np.ascontiguousarray(mask[r0_t:r1_t, c0_t:c1_t], dtype=bool)
            if band_grid is not None:
                band_grid = np.ascontiguousarray(band_grid[r0_t:r1_t, c0_t:c1_t], dtype=np.float32)

            n_valid = int(mask.sum())
            if xyz.shape[0] < min_rows or xyz.shape[1] < min_cols or n_valid < min_verts:
                continue

            band_mean = float(band_grid[mask].mean()) if band_grid is not None else 1.0
            if band_grid is not None and band_mean < float(min_band_mean):
                continue

            band_u8 = (
                np.clip(np.rint(band_grid * 255.0), 0, 255).astype(np.uint8)
                if band_grid is not None
                else None
            )
            inv_s = 1.0 / float(step)
            surfaces.append({
                "k": int(k),
                "branch": int(branch_idx),
                "xyz": xyz,
                "mask": mask,
                "scale": (inv_s, inv_s),
                "slice_axis": int(slice_ax),
                "band_mean": band_mean,
                "band_u8": band_u8,
                "n_valid": n_valid,
            })
            branch_idx += 1

    return surfaces
