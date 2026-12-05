#!/usr/bin/env python3
"""Re-grid a tifxyz patch so that every grid cell is 1/scale voxels long in both directions.

Renderers (vc_render_tifxyz, the ink-detection surface renderers) draw one cell of a
tifxyz as 1/scale pixels. If the cells of a mesh are longer or shorter than that, the
papyrus is drawn squeezed or stretched there, and the ink model sees letters at the wrong
size. Fitted spiral windings and their Lasagna flattening have such uneven cells: on a
PHerc0846B patch with letters, the flattened grid has cells of about 28 x 18 voxels where
the scale says 20 x 20.

This tool re-parameterises the patch as-rigid-as-possibly (libigl ARAP, started from the
patch's own grid, so the result stays close to the input layout), then samples a regular
grid of 1/scale-voxel cells on the surface. The 3D surface does not move: every output
vertex is a barycentric point of an input triangle. Folded and torn cells (an edge much
longer than the median, or a normal that disagrees with its neighbourhood) are left out,
and so is everything that is joined to the main part only through a single vertex.

    python regrid_tifxyz.py IN.tifxyz OUT.tifxyz [--rows R0:R1] [--cols C0:C1]

Meant for patches (tested up to about 60k vertices); cut a large flattened band into
patches with --rows/--cols. The output keeps the input's scale and axis directions and
refuses to write if the result is not close to isometric.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def read_tifxyz(path: Path):
    from vc_reader import tifxyz

    xyz = tifxyz.read(path).xyz.astype(np.float64)
    meta = json.loads((path / "meta.json").read_text())
    return xyz, meta


def valid_mask(xyz: np.ndarray) -> np.ndarray:
    return np.isfinite(xyz).all(-1) & (xyz[..., 0] != -1) & (xyz[..., 2] != -1)


def grid_triangles(valid: np.ndarray) -> np.ndarray:
    """Two triangles per grid cell, using only valid corners (indices into the flattened grid)."""
    h, w = valid.shape
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    va, vb, vc, vd = valid[:-1, :-1], valid[:-1, 1:], valid[1:, :-1], valid[1:, 1:]
    return np.concatenate([np.stack([a, b, c], -1)[va & vb & vc], np.stack([b, d, c], -1)[vb & vd & vc]])


def renderable_cells(xyz: np.ndarray) -> np.ndarray:
    v = valid_mask(xyz)
    return v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]


def clean_triangles(xyz, tris, max_edge_factor=3.0, min_normal_dot=0.5):
    """Drop torn and folded triangles; keep the largest set of triangles connected through edges."""
    h, w = xyz.shape[:2]
    p = xyz.reshape(-1, 3)
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    lengths = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                        np.linalg.norm(a - c, axis=1)], 1)
    med = float(np.median(lengths))
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area2[:, None], 1e-12)
    r0, c0 = np.divmod(tris[:, 0], w)
    acc = np.zeros((h, w, 3))
    np.add.at(acc, (r0, c0), n)
    local = np.stack([uniform_filter(acc[..., k], 5, mode="nearest") for k in range(3)], -1)
    local /= np.maximum(np.linalg.norm(local, axis=-1, keepdims=True), 1e-12)
    dot = (n * local[r0, c0]).sum(1)
    good = ((lengths.max(1) <= max_edge_factor * med) & (dot >= min_normal_dot)
            & (area2 > 1e-3 * med * med) & (lengths.min(1) > 1e-3 * med))
    dropped = int((~good).sum())
    tris = tris[good]
    if len(tris) == 0:
        return tris, {"dropped_bad": dropped, "dropped_small_parts": 0, "kept": 0, "median_edge": med}
    m = len(tris)
    edges = np.concatenate([np.sort(tris[:, [0, 1]], 1), np.sort(tris[:, [1, 2]], 1), np.sort(tris[:, [2, 0]], 1)])
    owner = np.tile(np.arange(m), 3)
    key = edges[:, 0].astype(np.int64) * (h * w) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    ks, ts = key[order], owner[order]
    same = ks[1:] == ks[:-1]
    adj = coo_matrix((np.ones(int(same.sum())), (ts[1:][same], ts[:-1][same])), shape=(m, m))
    _, label = connected_components(adj, directed=False)
    big = np.bincount(label).argmax()
    keep = label == big
    return tris[keep], {"dropped_bad": dropped, "dropped_small_parts": int((~keep).sum()),
                        "kept": int(keep.sum()), "median_edge": round(med, 3)}


def arap_uv(points, tris, uv0, iters=50):
    import igl

    data = igl.ARAPData()
    data.max_iter = int(iters)
    data.energy = igl.ARAP_ENERGY_TYPE_ELEMENTS
    pin = np.array([0], np.int32)
    igl.arap_precomputation(points, tris.astype(np.int64), 2, pin, data)
    return igl.arap_solve(uv0[pin], data, uv0)


def regrid(xyz: np.ndarray, scale: float, iters: int = 50):
    """Return (new_xyz, stats). new_xyz has cells of 1/scale voxels; invalid nodes are -1."""
    from vc_reader import tifxyz

    h, w = xyz.shape[:2]
    tris, clean = clean_triangles(xyz, grid_triangles(valid_mask(xyz)))
    if len(tris) == 0:
        raise ValueError(f"no usable triangles ({clean})")
    used = np.unique(tris)
    remap = -np.ones(h * w, np.int64)
    remap[used] = np.arange(len(used))
    pts = xyz.reshape(-1, 3)[used]
    t = remap[tris]
    step = 1.0 / scale
    rows, cols = np.divmod(used, w)
    uv0 = np.stack([cols, rows], 1).astype(np.float64) * step
    uv = arap_uv(pts, t, uv0, iters)
    # keep the input's axis directions: rotation (no mirror) that best maps uv onto the input grid
    gc, uc = uv0 - uv0.mean(0), uv - uv.mean(0)
    u_, _, vt = np.linalg.svd(uc.T @ gc)
    d = np.sign(np.linalg.det(u_ @ vt))
    rot = u_ @ np.diag([1.0, d]) @ vt
    uv = uc @ rot
    uv -= uv.min(0)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    ratio = (np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1)
             / np.maximum(np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1), 1e-12))
    w2 = int(np.floor(uv[:, 0].max() / step)) + 1
    h2 = int(np.floor(uv[:, 1].max() / step)) + 1
    out = -np.ones((h2, w2, 3), np.float32)
    src = -np.ones((h2, w2), np.int64)
    tu = uv[t] / step
    lo = np.floor(tu.min(1)).astype(np.int64)
    span = min(int((np.ceil(tu.max(1)).astype(np.int64) - lo).max()) + 1, 8)
    oy, ox = (a.ravel() for a in np.mgrid[0:span, 0:span])
    for s in range(0, len(t), 20000):
        sl = slice(s, s + 20000)
        q = tu[sl]
        gx = lo[sl, 0][:, None] + ox[None]
        gy = lo[sl, 1][:, None] + oy[None]
        a, b, c = q[:, 0], q[:, 1], q[:, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        den = np.where(np.abs(den) < 1e-12, np.nan, den)[:, None]
        w0 = ((b[:, 1] - c[:, 1])[:, None] * (gx - c[:, 0][:, None])
              + (c[:, 0] - b[:, 0])[:, None] * (gy - c[:, 1][:, None])) / den
        w1 = ((c[:, 1] - a[:, 1])[:, None] * (gx - c[:, 0][:, None])
              + (a[:, 0] - c[:, 0])[:, None] * (gy - c[:, 1][:, None])) / den
        w2_ = 1.0 - w0 - w1
        inside = ((w0 >= -1e-6) & (w1 >= -1e-6) & (w2_ >= -1e-6)
                  & (gx >= 0) & (gy >= 0) & (gx < w2) & (gy < h2))
        ti, ci = np.nonzero(inside)
        tri = t[sl][ti]
        p = (w0[ti, ci][:, None] * pts[tri[:, 0]] + w1[ti, ci][:, None] * pts[tri[:, 1]]
             + w2_[ti, ci][:, None] * pts[tri[:, 2]])
        out[gy[ti, ci], gx[ti, ci]] = p.astype(np.float32)
        src[gy[ti, ci], gx[ti, ci]] = s + ti
    # A cell crossed by the mesh boundary spans a gap even when its four corners are valid.
    edges, count = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    q = uv / step
    a, b = q[edges[count == 1, 0]], q[edges[count == 1, 1]]
    s = np.linspace(0, 1, int(np.ceil(np.linalg.norm(b - a, axis=1).max(initial=0) * 8)) + 2)
    on = (a[:, None] + (b - a)[:, None] * s[None, :, None]).reshape(-1, 2)
    cell = np.floor(on).astype(np.int64)
    frac = on - cell
    cell = cell[((frac > 1e-3) & (frac < 1 - 1e-3)).all(1)
                & (cell[:, 0] < w2 - 1) & (cell[:, 1] < h2 - 1)]
    cx, cy = np.unique(cell, axis=0).T
    bad = renderable_cells(out)[cy, cx]
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        out[cy[bad] + dy, cx[bad] + dx] = -1
    # The renderer steps along the normal of the bicubic patch; drop cells where it turns away
    # from the input triangles that their corners were sampled from.
    tn = np.cross(pts[t[:, 1]] - pts[t[:, 0]], pts[t[:, 2]] - pts[t[:, 0]])
    f = np.arange(8, dtype=np.float32) / 8
    flipped = 0
    while (cells := renderable_cells(out)).any():
        cy, cx = np.nonzero(cells)
        rows = np.repeat(cy[:, None] + f, 8, 1).astype(np.float32)
        cols = np.tile(cx[:, None] + f, 8).astype(np.float32)
        n = tifxyz.Surface(np.ascontiguousarray(out)).points_at(rows, cols, normals=True)[2]
        corners = tn[src[cy[:, None] + [0, 0, 1, 1], cx[:, None] + [0, 1, 0, 1]]]
        flip = (np.einsum("nsk,nck->nsc", n, corners) < 0).any((1, 2))
        if not flip.any():
            break
        flipped += int(flip.sum())
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            out[cy[flip] + dy, cx[flip] + dx] = -1
    stats = {"in_shape": [h, w], "out_shape": [h2, w2], "clean": clean,
             "edge_ratio_p5_p50_p95": [round(float(x), 4) for x in np.percentile(ratio, [5, 50, 95])],
             "in_step_p50": cell_steps(xyz), "out_step_p50": cell_steps(out.astype(np.float64)),
             "boundary_cells_dropped": int(bad.sum()),
             "flipped_cells_dropped": flipped}
    return out, stats


def cell_steps(xyz: np.ndarray):
    """Median distance between neighbouring valid vertices along rows and along columns."""
    v = valid_mask(xyz)
    dr = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[v[1:] & v[:-1]]
    dc = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[v[:, 1:] & v[:, :-1]]
    return [round(float(np.median(dr)), 2) if dr.size else None, round(float(np.median(dc)), 2) if dc.size else None]


def parse_range(text):
    if not text:
        return None
    a, b = text.split(":")
    return int(a), int(b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--rows", help="R0:R1, cut these input rows first")
    ap.add_argument("--cols", help="C0:C1, cut these input columns first")
    ap.add_argument("--iters", type=int, default=50, help="ARAP iterations (default 50)")
    ap.add_argument("--max-distortion", type=float, default=0.15,
                    help="refuse when the 5th/95th percentile edge-length ratio is off by more (default 0.15)")
    args = ap.parse_args(argv)
    if args.output.exists():
        print(f"refusing to overwrite {args.output}", file=sys.stderr)
        return 2
    xyz, meta = read_tifxyz(args.input)
    rr, cc = parse_range(args.rows), parse_range(args.cols)
    if rr:
        xyz = xyz[rr[0]:rr[1]]
    if cc:
        xyz = xyz[:, cc[0]:cc[1]]
    scale = meta.get("scale", [0.05, 0.05])
    if abs(scale[0] - scale[1]) > 1e-9:
        print(f"scale must be the same along both axes, got {scale}", file=sys.stderr)
        return 2
    out, stats = regrid(xyz, float(scale[0]), args.iters)
    p5, _, p95 = stats["edge_ratio_p5_p50_p95"]
    if p5 < 1 - args.max_distortion or p95 > 1 + args.max_distortion:
        print(f"not written: re-gridding is too far from isometric {json.dumps(stats)}", file=sys.stderr)
        return 1
    if not renderable_cells(out).any():
        print(f"not written: no renderable cell is left {json.dumps(stats)}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(args.output / f"{c}.tif", np.ascontiguousarray(out[..., i]))
    v = valid_mask(out.astype(np.float64))
    meta = dict(meta)
    meta["bbox"] = [out[v].min(0).tolist(), out[v].max(0).tolist()]
    meta["uuid"] = args.output.name
    meta["regrid_tifxyz"] = {"source": os.fspath(args.input), "rows": args.rows, "cols": args.cols, **stats}
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
