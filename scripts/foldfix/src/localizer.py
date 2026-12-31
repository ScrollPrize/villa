"""Full-mesh fold localizer for tifxyz grids (FoldFix stage 1).

Adaptation of the patch-level fold criterion in growpatch_retrace/geometry.py
(`inspect`): for every complete quad, project the column and row edge vectors
onto a local tangent frame and compute the 2x2 projected Jacobian determinant
    det = (ecol . t1)(erow . t2) - (ecol . t2)(erow . t1)
taking the minimum over the four (top/bottom column edge) x (left/right row
edge) combinations, exactly as `inspect` does. det <= 0 means the quad folds
back in its frame.

Difference from `inspect`: `inspect` uses ONE frame per small tangent-chart
patch (the anchor quad's frame). A full mesh has no single frame, so here the
frame at each quad comes from box-smoothed (window x window) average column /
row edge fields over complete quads in the neighbourhood. The frame follows
the surface smoothly; a locally doubled-back quad still reverses against it.

Two further per-quad signals, both parameter-free geometry:
  - intra_angle: angle (degrees) between the normals of the quad's two
    triangles, maximised over the two diagonal splits.
  - adj_angle: angle (degrees) between the quad's face normal (diagonal
    cross product) and the face normals of its right and bottom neighbours,
    maximised.

Invalid vertices are exactly -1 in every plane (tifxyz convention), matching
geometry.py's `valid = (xyz >= 0).all(-1)` and stripe_repair's mask.

A quad is "complete" when all four corner vertices are valid. Signals are
only defined on complete quads (adj_angle also needs the neighbour complete).
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as nd


def load_tifxyz(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a tifxyz directory -> (xyz float32 (H, W, 3), valid (H, W) bool)."""
    planes = []
    for name in ("x.tif", "y.tif", "z.tif"):
        with Image.open(f"{path.rstrip('/')}/{name}") as im:
            planes.append(np.asarray(im, dtype=np.float32))
    xyz = np.stack(planes, axis=-1)
    valid = np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)
    return xyz, valid


def _angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle in degrees between vector fields u, v (..., 3); NaN where either is 0."""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    denom = nu * nv
    cos = np.full(denom.shape, np.nan, dtype=np.float64)
    ok = denom > 0
    cos[ok] = np.einsum("...i,...i->...", u[ok], v[ok]) / denom[ok]
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def quad_signals(xyz: np.ndarray, valid: np.ndarray, frame_window: int = 9):
    """Compute per-quad signals on the full grid.

    Returns dict with float32 arrays of shape (H-1, W-1):
      det_min     minimum projected-Jacobian determinant over the 4 edge
                  combinations, in the locally smoothed frame (units: the
                  determinant is scale-free in sign; magnitude is in
                  projected edge units^2). NaN on incomplete quads.
      intra_angle max over both diagonals of the angle between the two
                  triangle normals of the quad. NaN on incomplete quads.
      adj_angle   max angle between this quad's face normal and the face
                  normals of its right / bottom neighbour quads. NaN where
                  the quad or the compared neighbour is incomplete.
      complete    bool mask of complete quads.
    """
    q = xyz.astype(np.float64)
    a = q[:-1, :-1]
    b = q[:-1, 1:]
    c = q[1:, 1:]
    d = q[1:, :-1]
    complete = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]

    e_col_top = b - a
    e_col_bot = c - d
    e_row_left = d - a
    e_row_right = c - b

    # --- intra-quad triangle normal angles (both diagonals) ---
    n1 = np.cross(e_col_top, c - a)          # tri (a, b, c)
    n2 = np.cross(c - a, e_row_left)         # tri (a, c, d)
    intra1 = _angle_deg(n1, n2)
    n3 = np.cross(e_col_top, e_row_left)     # tri (a, b, d)
    n4 = np.cross(c - b, d - b)              # tri (b, c, d)
    intra2 = _angle_deg(n3, n4)
    intra = np.fmax(intra1, intra2)
    intra[~complete] = np.nan

    # --- face normals and adjacent-quad angles ---
    nf = np.cross(c - a, d - b)
    nn = np.linalg.norm(nf, axis=-1, keepdims=True)
    nf = np.divide(nf, nn, out=np.zeros_like(nf), where=nn > 0)
    adj = np.full(complete.shape, np.nan, dtype=np.float64)
    for sl_self, sl_nb in (
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        ang = _angle_deg(nf[sl_self], nf[sl_nb])
        both = complete[sl_self] & complete[sl_nb]
        cur = adj[sl_self]
        upd = both & np.isfinite(ang) & (~np.isfinite(cur) | (ang > cur))
        cur[upd] = ang[upd]
        adj[sl_self] = cur

    # --- locally smoothed frame + projected Jacobian determinants ---
    e_col = 0.5 * (e_col_top + e_col_bot)
    e_row = 0.5 * (e_row_left + e_row_right)
    w = complete.astype(np.float64)
    wsum = nd.uniform_filter(w, size=frame_window, mode="nearest")

    def smooth(field):
        out = np.empty_like(field)
        for k in range(3):
            num = nd.uniform_filter(field[..., k] * w, size=frame_window, mode="nearest")
            out[..., k] = np.divide(num, wsum, out=np.zeros_like(num), where=wsum > 0)
        return out

    U = smooth(e_col)
    V = smooth(e_row)
    nrm = np.cross(U, V)
    nn2 = np.linalg.norm(nrm, axis=-1, keepdims=True)
    n_hat = np.divide(nrm, nn2, out=np.zeros_like(nrm), where=nn2 > 0)
    # t1 = component of U perpendicular to n_hat, normalised; t2 = n_hat x t1
    u_par = np.einsum("...i,...i->...", U, n_hat)[..., None] * n_hat
    t1v = U - u_par
    t1n = np.linalg.norm(t1v, axis=-1, keepdims=True)
    t1 = np.divide(t1v, t1n, out=np.zeros_like(t1v), where=t1n > 0)
    t2 = np.cross(n_hat, t1)

    det_min = np.full(complete.shape, np.nan, dtype=np.float64)
    frame_ok = complete & (wsum > 0) & (nn2[..., 0] > 0) & (t1n[..., 0] > 0)
    for ec in (e_col_top, e_col_bot):
        for er in (e_row_left, e_row_right):
            det = (
                np.einsum("...i,...i->...", ec, t1) * np.einsum("...i,...i->...", er, t2)
                - np.einsum("...i,...i->...", ec, t2) * np.einsum("...i,...i->...", er, t1)
            )
            upd = frame_ok & (~np.isfinite(det_min) | (det < det_min))
            det_min[upd] = det[upd]

    return {
        "det_min": det_min.astype(np.float32),
        "intra_angle": intra.astype(np.float32),
        "adj_angle": adj.astype(np.float32),
        "complete": complete,
    }


def iter_block_signals(xyz, valid, block_rows: int = 256, halo: int = 12,
                       frame_window: int = 9):
    """Yield (quad_row_start, signals) over row blocks of the grid.

    Each block is computed on a halo-extended slice (halo covers the frame
    smoothing window and the neighbour-angle reach) and only the core rows
    are yielded, so block boundaries do not create artefacts. Signals dicts
    have the shapes of the core quad rows x (W-1) columns.
    """
    H, W = valid.shape
    for r0 in range(0, H - 1, block_rows):
        r1 = min(r0 + block_rows, H - 1)          # quad rows [r0, r1)
        lo = max(0, r0 - halo)
        hi = min(H, r1 + 1 + halo)                # vertex rows [lo, hi)
        sig = quad_signals(xyz[lo:hi], valid[lo:hi], frame_window=frame_window)
        core = slice(r0 - lo, r1 - lo)
        yield r0, {k: (v[core] if isinstance(v, np.ndarray) else v)
                   for k, v in sig.items()}


def flag_quads(signals, det_threshold: float = 0.0, angle_threshold: float | None = None):
    """Fold flag per quad: det_min <= det_threshold, OR (if given) either
    angle signal strictly greater than angle_threshold degrees."""
    det = signals["det_min"]
    flags = np.isfinite(det) & (det <= det_threshold)
    if angle_threshold is not None:
        for key in ("intra_angle", "adj_angle"):
            s = signals[key]
            flags |= np.isfinite(s) & (s > angle_threshold)
    return flags
