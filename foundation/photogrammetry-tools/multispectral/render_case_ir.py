#!/usr/bin/env python
"""
Render each fragment posed as in its scrollcase (the generator's kit folders), textured with the
registered IR frame, together with the case, the base's alignment arrow and the case origin.

Per fragment:
  1. Fit the similarity from the textured photogrammetry mesh (the frame of poses/<id>_pose.json)
     to CASES/<id>/<id>_scroll.stl, which is the generator's smoothed copy of the same fragment
     in the case frame. The case axis (WORK/<id>/scrollcase-input/<id>/<id>-axis.txt) fixes z up to sign, so
     both signs and every 10 degrees about it are tried, each refined by trimmed ICP; the best is
     refined with scale free. Written to case_poses/<id>_case_pose.json with residuals.
  2. Orthographic ray-cast views in the case frame: the fragment carries IR where the multispectral
     camera saw it and the photogrammetry texture elsewhere; the case (both halves) is a translucent
     ghost with its silhouette in black, and the silhouette of its cavity (the lining's inner wall:
     the case triangles within 2.7 mm of <id>_scroll.stl) is drawn in blue. The alignment arrow is
     orange, the origin a ringed dot with x/y/z axes (15 mm).

Case frame (scrollcase's): z along the case axis, z = 0 at the fragment's lowest point, the axis
through x = y = 0; the base's top face is at z = -7 and the alignment arrow is a 10 mm recess in it
at the +y edge, its tip pointing outwards (+y).

Usage:
    render_case_ir.py ID [ID ...] | all  --msi DIR --work DIR --cases DIR [--out DIR] [--roi FILE] [--mosaic] [--refit]

--msi and --work are as for register_ir.py; --cases holds the scrollcase kits (<id>/<id>_scroll.stl,
_left.stl, _right.stl). --out (default MSI/registration) is register_ir.py's output folder: poses/ is
read from it and case_poses/, case_views_ir/, case_face_ir/ and logs/ are written to it.

--roi FILE draws regions of interest as dashed boxes, e.g. {"0525": [{"x": [-10, 20], "z": [20, 40]}]}:
per id, a list of boxes in the case frame (mm), each with "x", "y" and "z" as [low, high]; an axis left
out takes the fragment's extent. In the oblique views the parts of a box behind the fragment's near
surface are drawn faint.

--mosaic adds a second top view with the CT mosaic centred on the case axis: the tiles (circles: the
columns scanned) with at least 25% of their disc over the fragment's projection along z. The tile geometry
is the 2.4 um mosaic protocol of the 2026-12 session (constants MOSAIC_* below). Where optimise_mosaic.py
has written mosaic_plan/<id>_mosaic_plan.json it also adds three views of that placement: the top view
with the chosen tiles, and the two oblique views with the columns drawn and the important surface (the
pink marking of face_ir_masked/<id>_face_ir.png) tinted by how far inside the columns' union it is. With
`all`, those three columns are also stacked, each row named, as case_views_ir/stacked_mosaic_views.jpg.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register_ir as ri  # noqa: E402

CASES = None  # set from --cases: the scrollcase kit folders
IDS = list(ri.FRAGMENTS)

PX_MM = 12.0          # overview panels
CLOSE_PX_MM = 20.0    # close-up of the IR face
BASE_TOP_Z = -7.0     # top face of the base (bottom cap), where the arrow is cut
CAP_HALF = 56.25      # half side of the square caps
# Alignment arrow outline in the base's top face (x, y), read off the recess in the STLs.
ARROW = np.array([[-0.625, 46.25], [0.625, 46.25], [0.625, 51.0], [1.67, 51.0], [0.0, 56.25], [-1.67, 51.0],
                  [-0.625, 51.0]])

C_ARROW = (255, 80, 0)
C_SECTION = (20, 90, 200)
C_OUTLINE = (40, 40, 40)
C_BOX = (200, 0, 200)
# CT mosaic tiles (columns along z, so circles in the xy plane). This geometry is that of the 2.4 um mosaic
# protocol used in the 2026-12 session, read off the planning drawing at 10 px/mm: rings 19.0 mm inside,
# 19.6 mm outside; 11 rows 11.8 mm apart holding 4,5,6,7,8,9,8,7,6,5,4 tiles 16.7 mm apart, alternate rows
# shifted half a pitch. Placed with the pattern's centre on the case axis and its rows along x.
MOSAIC_RING_MM = (19.0, 19.6)
MOSAIC_PITCH_MM = (16.7, 11.8)
MOSAIC_CENTRES = np.array([[(i - (8 - abs(r)) / 2) * MOSAIC_PITCH_MM[0], r * MOSAIC_PITCH_MM[1], 0.0]
                           for r in range(-5, 6) for i in range(9 - abs(r))])
C_MOSAIC = (0, 0, 255)
C_AXES = {"x": (220, 30, 30), "y": (20, 150, 40), "z": (40, 80, 230)}


# ---------------------------------------------------------------- mesh -> case transform

def umeyama(A, B, with_scale):
    """Least-squares s, R, t with B ~ s R A + t."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - cb).T @ (A - ca) / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((A - ca) ** 2).sum(1).mean() if with_scale else 1.0
    return s, R, cb - s * R @ ca


def icp(P, tree, Q, s, R, t, iters, with_scale, trim=0.85):
    for _ in range(iters):
        d, j = tree.query(s * P @ R.T + t, workers=-1)
        keep = d <= np.quantile(d, trim)
        s, R, t = umeyama(P[keep], Q[j[keep]], with_scale)
    d, _ = tree.query(s * P @ R.T + t, workers=-1)
    return s, R, t, d


def fit_case_pose(fid, mesh, log):
    """Similarity X_case = s R X_mesh + t taking the textured mesh onto <id>_scroll.stl."""
    dst = trimesh.load(CASES / fid / f"{fid}_scroll.stl")
    axis = np.loadtxt(ri.WORK / fid / "scrollcase-input" / fid / f"{fid}-axis.txt")
    if axis.ndim == 2:
        axis = axis[1] - axis[0]
    axis = axis / np.linalg.norm(axis)
    src = mesh.tm
    P, Pf = src.sample(2500, seed=1), src.sample(40000, seed=2)
    Q = dst.sample(400000, seed=3)
    tree = cKDTree(Q)
    cs = src.area_faces @ src.triangles_center / src.area
    cd = dst.area_faces @ dst.triangles_center / dst.area
    trials = []
    for sign in (1, -1):
        z = sign * axis
        x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0])
        x /= np.linalg.norm(x)
        B = np.stack([x, np.cross(z, x), z])
        for ang in np.deg2rad(np.arange(0, 360, 10)):
            c, sn = np.cos(ang), np.sin(ang)
            R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]) @ B
            s, R, t, d = icp(P, tree, Q, 1.0, R, cd - R @ cs, 20, False)
            trials.append((float(np.sqrt((np.sort(d)[:int(0.85 * len(d))] ** 2).mean())), sign, R, t))
    trials.sort(key=lambda r: r[0])
    rms0, sign, R, t = trials[0]

    def angle_to_best(r):
        return np.arccos(np.clip((np.trace(r[2] @ R.T) - 1) / 2, -1, 1))

    other = next((r[0] for r in trials if angle_to_best(r) > 0.3), None)
    s, R, t, d = icp(Pf, tree, Q, 1.0, R, t, 40, True)
    # symmetric check against the dense samples of each surface (sample spacing ~0.2 mm)
    back, _ = cKDTree(s * src.sample(400000, seed=4) @ R.T + t).query(dst.sample(40000, seed=5))
    info = dict(scale=float(s), axis_dot_z=float(R[2] @ axis), trimmed_rms_best_mm=rms0,
                trimmed_rms_next_distinct_mm=other,
                mesh_to_stl_mm=dict(median=float(np.median(d)), p90=float(np.quantile(d, 0.9)),
                                    p99=float(np.quantile(d, 0.99)), max=float(d.max())),
                stl_to_mesh_mm=dict(median=float(np.median(back)), p90=float(np.quantile(back, 0.9)),
                                    p99=float(np.quantile(back, 0.99)), max=float(back.max())))
    log(f"  case pose: scale {s:.5f}, case z . input axis {info['axis_dot_z']:+.5f}; trimmed rms {rms0:.3f} mm "
        f"(next distinct solution {other:.3f} mm)")
    log(f"  mesh -> scroll.stl distance median {info['mesh_to_stl_mm']['median']:.3f}, p90 "
        f"{info['mesh_to_stl_mm']['p90']:.3f}, p99 {info['mesh_to_stl_mm']['p99']:.3f}, max "
        f"{info['mesh_to_stl_mm']['max']:.2f} mm; scroll.stl -> mesh median {info['stl_to_mesh_mm']['median']:.3f}, "
        f"p90 {info['stl_to_mesh_mm']['p90']:.3f}, p99 {info['stl_to_mesh_mm']['p99']:.3f}, max "
        f"{info['stl_to_mesh_mm']['max']:.2f} mm")
    return s, R, t, info


# ---------------------------------------------------------------- views

class View:
    """Orthographic view: image x along `right`, image y along -`up`, camera looking along -`out`."""

    def __init__(self, name, right, up, lo, hi, px_mm):
        self.name = name
        self.right, self.up = np.asarray(right, float), np.asarray(up, float)
        self.out = np.cross(self.right, self.up)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)   # (u, v) bounds in mm
        self.px = px_mm
        self.w = int(round((self.hi[0] - self.lo[0]) * px_mm))
        self.h = int(round((self.hi[1] - self.lo[1]) * px_mm))

    def to_px(self, X):
        X = np.atleast_2d(X)
        return np.stack([(X @ self.right - self.lo[0]) * self.px, (self.hi[1] - X @ self.up) * self.px], 1)

    def rays(self, far=400.0):
        us = self.lo[0] + (np.arange(self.w) + 0.5) / self.px
        vs = self.hi[1] - (np.arange(self.h) + 0.5) / self.px
        gu, gv = np.meshgrid(us, vs)
        o = gu.reshape(-1, 1) * self.right + gv.reshape(-1, 1) * self.up + far * self.out
        return o, np.repeat(-self.out[None], len(o), 0)


def render_case(view, case_tm, case_ray):
    """Ghost of the case: shaded first hit (float 0..1), hit mask, and a crease/depth edge mask."""
    o, d = view.rays()
    fi, ri_, loc = case_ray.intersects_id(o, d, multiple_hits=False, return_locations=True)
    n = case_tm.face_normals[fi]
    light = 0.35 * view.right + 0.45 * view.up + 0.82 * view.out
    light /= np.linalg.norm(light)
    shade = np.zeros(view.h * view.w, np.float32)
    shade[ri_] = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    mask = np.zeros(view.h * view.w, np.uint8)
    mask[ri_] = 1
    depth = np.full(view.h * view.w, -1e3, np.float32)
    depth[ri_] = loc @ view.out
    nmap = np.zeros((view.h * view.w, 3), np.float32)
    nmap[ri_] = n
    depth, nmap = depth.reshape(view.h, view.w), nmap.reshape(view.h, view.w, 3)
    edge = np.zeros((view.h, view.w), bool)
    for ax in (0, 1):
        dd = np.abs(np.diff(depth, axis=ax)) > 1.5
        dn = (np.diff(nmap, axis=ax) ** 2).sum(-1) > 0.5
        e = dd | dn
        if ax == 0:
            edge[:-1] |= e
        else:
            edge[:, :-1] |= e
    return shade.reshape(view.h, view.w), mask.reshape(view.h, view.w), edge


def render_fragment(view, mesh, s, R, t, pose_R, pose_t, ir8, mask):
    """Fragment colours on the view's pixel grid: IR where the multispectral camera saw it, texture elsewhere.
    Rays are cast in the mesh frame (X_mesh = R^T (X_case - t) / s). Returns rgb (h,w,3), hit mask, IR mask, depth."""
    o, d = view.rays()
    ri_, fi, loc = mesh.cast((o - t) @ R / s, d @ R)
    bary = np.clip(trimesh.triangles.points_to_barycentric(mesh.V[mesh.F[fi]], loc), 0, 1)
    col = mesh.texture_at(fi, bary)
    grey, seen = ri.ir_colours(mesh, loc, mesh.tm.face_normals[fi], pose_R, pose_t, ir8, mask)
    col[seen] = np.clip(grey[seen], 0, 255).astype(np.uint8)[:, None]
    rgb = np.zeros((view.h * view.w, 3), np.uint8)
    rgb[ri_] = col
    hit = np.zeros(view.h * view.w, bool)
    hit[ri_] = True
    ir = np.zeros(view.h * view.w, bool)
    ir[ri_] = seen
    depth = np.full(view.h * view.w, -np.inf, np.float32)
    depth[ri_] = (s * loc @ R.T + t) @ view.out   # first-hit depth in the case frame, larger = nearer
    return (rgb.reshape(view.h, view.w, 3), hit.reshape(view.h, view.w), ir.reshape(view.h, view.w),
            depth.reshape(view.h, view.w))


def cavity_faces(case_tm, fid, reach=2.7):
    """Triangles of the case within `reach` mm of the generator's own <id>_scroll.stl: the lining's inner wall
    (nominally 2 mm off the fragment). Chosen from the generator's copy, so independent of the fitted pose."""
    ref = trimesh.load(CASES / fid / f"{fid}_scroll.stl").sample(400000, seed=11)
    d, _ = cKDTree(ref).query(case_tm.triangles_center, workers=-1, distance_upper_bound=reach)
    return case_tm.triangles[np.isfinite(d)]


def silhouette(view, tris):
    """Contours of the projection of triangles (N,3,3) onto the view."""
    m = np.zeros((view.h, view.w), np.uint8)
    p = np.round(view.to_px(tris.reshape(-1, 3)) * 8).astype(np.int32).reshape(-1, 3, 2)
    for i in range(0, len(p), 20000):
        cv2.fillPoly(m, list(p[i:i + 20000]), 1, cv2.LINE_8, shift=3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # drop slivers (bits of the split's faces that pass near the fragment) and keep the cavity itself
    k = max(int(round(view.px)), 3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]


def text(img, s, org, colour=(0, 0, 0), scale=0.8, thick=2):
    cv2.putText(img, s, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick + 4, cv2.LINE_AA)
    cv2.putText(img, s, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def annotate(img, view, axis_len=15.0, arrow_label=True):
    """Alignment arrow (true size, in the base's top face), origin and axes triad, scale bar, title."""
    k = view.px / 12.0
    arrow3 = np.column_stack([ARROW, np.full(len(ARROW), BASE_TOP_Z)])
    p = np.round(view.to_px(arrow3) * 8).astype(np.int32)
    cv2.fillPoly(img, [p], C_ARROW, cv2.LINE_AA, shift=3)
    cv2.polylines(img, [p], True, C_ARROW, max(int(round(2 * k)), 1), cv2.LINE_AA, shift=3)
    if arrow_label:
        a = view.to_px([0, CAP_HALF, BASE_TOP_Z])[0]
        # leader away from the case centre, then the label
        c = view.to_px([0, 0, BASE_TOP_Z])[0]
        v = a - c
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 20 * k else np.array([0.7, 0.7])
        b = a + v * 26 * k + np.array([0, 14 * k])
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), C_ARROW, max(int(2 * k), 1), cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize("arrow (+y)", cv2.FONT_HERSHEY_SIMPLEX, 0.7 * k, 2)
        tx = b[0] + 4 * k if v[0] >= 0 else b[0] - tw - 4 * k
        tx = float(np.clip(tx, 4, img.shape[1] - tw - 4))
        text(img, "arrow (+y)", (tx, min(b[1] + th / 2, img.shape[0] - 6)), C_ARROW, 0.7 * k, max(int(2 * k), 1))
    o = view.to_px([0, 0, 0])[0]
    for name, e in zip("xyz", np.eye(3)):
        tip = view.to_px(e * axis_len)[0]
        if np.linalg.norm(tip - o) > 4:
            cv2.arrowedLine(img, tuple(np.round(o).astype(int)), tuple(np.round(tip).astype(int)), C_AXES[name],
                            max(int(round(3 * k)), 2), cv2.LINE_AA, tipLength=0.22)
            lab = tip + (tip - o) / np.linalg.norm(tip - o) * 12 * k
            text(img, name, (lab[0] - 7 * k, lab[1] + 7 * k), C_AXES[name], 0.7 * k, max(int(2 * k), 1))
    oi = tuple(np.round(o).astype(int))
    cv2.circle(img, oi, int(round(6 * k)), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, oi, int(round(6 * k)), (0, 0, 0), max(int(round(2 * k)), 1), cv2.LINE_AA)
    cv2.circle(img, oi, max(int(round(2 * k)), 1), (0, 0, 0), -1, cv2.LINE_AA)
    # 10 mm scale bar, bottom left
    x0, y0 = int(20 * k), img.shape[0] - int(20 * k)
    cv2.line(img, (x0, y0), (x0 + int(round(10 * view.px)), y0), (0, 0, 0), max(int(round(3 * k)), 2))
    text(img, "10 mm", (x0, y0 - 10 * k), (0, 0, 0), 0.9 * k, max(int(2 * k), 1))
    text(img, view.name, (int(16 * k), int(40 * k)), (0, 0, 0), 1.2 * k, max(int(3 * k), 1))


def roi_boxes(rois, fid, Vc, log):
    """(lo, hi) corners in the case frame of each region of interest given for this fragment. A box gives
    "x", "y" and "z" as [low, high] in mm; a missing axis takes the fragment's extent along it."""
    out = []
    for i, spec in enumerate(rois.get(fid, [])):
        unknown = set(spec) - set("xyz")
        if unknown:
            raise SystemExit(f"{fid}: region {i}: unknown keys {sorted(unknown)} (expected x, y, z)")
        lo, hi = Vc.min(0), Vc.max(0)
        for ax, name in enumerate("xyz"):
            if name in spec:
                a, b = map(float, spec[name])
                if not a < b:
                    raise SystemExit(f"{fid}: region {i}: {name} needs [low, high] with low < high, got {spec[name]}")
                lo[ax], hi[ax] = a, b
        inside = ((Vc >= lo) & (Vc <= hi)).all(1).mean()
        log(f"  region {i}: x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f} mm"
            f"{''.join(f' ({n}: fragment extent)' for n in 'xyz' if n not in spec)}; holds {inside:.1%} of the "
            f"fragment's vertices")
        out.append((lo, hi))
    return out


def draw_box(img, view, box, frag_depth=None, hidden_alpha=0.28):
    """The box's 12 edges, dashed. With frag_depth (the fragment's first-hit depth along view.out, -inf
    where it is not hit), the parts of an edge behind the fragment's near surface are drawn faint."""
    lo, hi = box
    k = view.px / 12.0
    c = np.array([[(lo[0], hi[0])[i], (lo[1], hi[1])[j], (lo[2], hi[2])[m]] for i in (0, 1) for j in (0, 1) for m in (0, 1)])
    p, depth = view.to_px(c), c @ view.out
    on, off = 14 * k, 9 * k
    col = np.array(C_BOX, np.float32)
    for a in range(8):
        for b in range(a + 1, 8):
            if bin(a ^ b).count("1") != 1:
                continue
            d = p[b] - p[a]
            n = np.linalg.norm(d)
            if n < 1:
                continue
            layer = np.zeros(img.shape[:2], np.uint8)
            for q in np.arange(0, n, on + off):
                u, v = p[a] + d * q / n, p[a] + d * min(q + on, n) / n
                cv2.line(layer, tuple(np.round(u * 8).astype(int)), tuple(np.round(v * 8).astype(int)), 255,
                         max(int(round(3 * k)), 2), cv2.LINE_AA, shift=3)
            ys, xs = np.nonzero(layer)
            alpha = layer[ys, xs].astype(np.float32) / 255
            if frag_depth is not None:
                # depth of the edge at each of its pixels, from the pixel's position along the edge
                f = np.clip(((xs + 0.5 - p[a, 0]) * d[0] + (ys + 0.5 - p[a, 1]) * d[1]) / n ** 2, 0, 1)
                behind = depth[a] + f * (depth[b] - depth[a]) < frag_depth[ys, xs] - 0.05
                alpha = alpha * np.where(behind, hidden_alpha, 1.0)
            img[ys, xs] = (img[ys, xs] * (1 - alpha[:, None]) + col * alpha[:, None]).astype(np.uint8)


MOSAIC_MIN_OVERLAP = 0.25   # tiles with less than this share of their disc over the fragment are not drawn


def mosaic_overlap(Vc, F, px_mm=20.0):
    """Share of each tile's disc (outer diameter) lying over the fragment's projection along z."""
    r = MOSAIC_RING_MM[1] / 2
    lo = Vc[:, :2].min(0) - 1
    size = np.ceil((Vc[:, :2].max(0) + 1 - lo) * px_mm).astype(int)
    foot = np.zeros((size[1], size[0]), np.uint8)
    tri = np.round((Vc[F][:, :, :2] - lo) * px_mm * 8).astype(np.int32)
    for i in range(0, len(tri), 20000):
        cv2.fillPoly(foot, list(tri[i:i + 20000]), 1, cv2.LINE_8, shift=3)
    yy, xx = np.nonzero(foot)
    P = np.stack([xx, yy], 1) / px_mm + lo   # centres of the footprint's cells, mm
    disc = np.pi * r * r * px_mm ** 2
    return np.array([(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) <= r).sum() / disc for c in MOSAIC_CENTRES])


def draw_mosaic(img, view, overlap):
    """Rings of the mosaic tiles with at least MOSAIC_MIN_OVERLAP of their disc over the fragment.
    Only meaningful in a view along z."""
    r = sum(MOSAIC_RING_MM) / 4 * view.px
    width = max(int(round((MOSAIC_RING_MM[1] - MOSAIC_RING_MM[0]) / 2 * view.px)), 2)
    for c, f in zip(view.to_px(MOSAIC_CENTRES), overlap):
        if f >= MOSAIC_MIN_OVERLAP:
            cv2.circle(img, tuple(np.round(c * 8).astype(int)), int(round(r * 8)), C_MOSAIC, width, cv2.LINE_AA, shift=3)


EDGE_MM = 1.5   # inside a column but nearer than this to its wall counts as only "probably" scanned
C_COVER = {"clear": (0, 170, 70), "probable": (255, 170, 0), "outside": (235, 30, 30)}
COVER_TEXT = {"clear": f"important surface at least {EDGE_MM:g} mm inside the columns' union",
              "probable": f"important surface in the union, within {EDGE_MM:g} mm of its edge",
              "outside": "important surface outside every column"}


class FaceMask:
    """The "important" surface: the pink marking painted on face_ir_masked/<id>_face_ir.png, lifted onto the
    mesh. That image has the geometry of register_ir.face_ortho (orthographic along the mesh's thin axis from
    the multispectral camera's side, 20 px/mm), so each pixel is a first hit of a ray, recast here."""

    def __init__(self, fid, mesh, pose, folder, px_per_mm=20.0):
        path = folder / f"{fid}_face_ir.png"
        if not path.exists():
            raise SystemExit(f"{path} is missing: copy face_ir/{fid}_face_ir.png there and paint the surface that "
                             f"must be scanned in solid pink, about RGB (200, 24, 120)")
        im = cv2.imread(str(path))[..., ::-1].astype(int)
        pink = (im[..., 0] > 150) & (im[..., 1] < 90) & (im[..., 2] > 70) & (im[..., 2] < 180)
        C = -np.array(pose["R"]).T @ np.array(pose["t"])
        self.n = mesh.axes[2] * np.sign((C - mesh.c) @ mesh.axes[2])
        self.a = mesh.axes[0]
        self.b = np.cross(self.n, self.a)
        Q = mesh.V - mesh.c
        self.ext = np.abs(Q @ self.a).max() * 1.04, np.abs(Q @ self.b).max() * 1.04
        self.px, self.c = px_per_mm, mesh.c
        w, h = int(2 * self.ext[0] * px_per_mm), int(2 * self.ext[1] * px_per_mm)
        if (h, w) != pink.shape:
            raise SystemExit(f"{path}: {pink.shape[1]} x {pink.shape[0]} px, expected {w} x {h}")
        gx, gy = np.meshgrid((np.arange(w) + 0.5) / px_per_mm - self.ext[0], self.ext[1] - (np.arange(h) + 0.5) / px_per_mm)
        far = np.abs(Q @ self.n).max() + 10
        o = mesh.c + gx.reshape(-1, 1) * self.a + gy.reshape(-1, 1) * self.b + far * self.n
        ri_, _, loc = mesh.cast(o, np.repeat(-self.n[None], len(o), 0))
        self.depth = np.full(h * w, -np.inf)
        self.depth[ri_] = (loc - mesh.c) @ self.n
        self.depth = self.depth.reshape(h, w)
        on = np.zeros(h * w, bool)
        on[ri_] = pink.reshape(-1)[ri_]
        self.pink = on.reshape(h, w)
        self.points = loc[pink.reshape(-1)[ri_]]            # mesh frame, one per pink pixel on the fragment
        self.off_fragment = int(pink.sum() - self.pink.sum())

    def lookup(self, X):
        """Whether mesh-frame surface points X are on the pink-marked surface."""
        q = X - self.c
        x = np.floor((q @ self.a + self.ext[0]) * self.px).astype(int)
        y = np.floor((self.ext[1] - q @ self.b) * self.px).astype(int)
        h, w = self.pink.shape
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        out = np.zeros(len(X), bool)
        xi, yi = x[ok], y[ok]
        # on the face the image shows: within a little of that pixel's first hit
        out[ok] = self.pink[yi, xi] & (q[ok] @ self.n >= self.depth[yi, xi] - 0.15)
        return out


def union_margin(xy, centres, radius, cell=0.05, reach=4.0):
    """How far inside the union of the columns (full-diameter discs) each point is, mm: its distance to the
    union's boundary, negative outside. Measured on a raster of the union, so good to about a cell; points
    farther than `reach` outside the discs' bounding box just read as far outside."""
    centres = np.asarray(centres, float)
    lo = centres.min(0) - radius - reach
    n = np.ceil((centres.max(0) + radius + reach - lo) / cell).astype(int)
    gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * cell, lo[1] + (np.arange(n[1]) + 0.5) * cell)
    inside = np.zeros(gx.shape, bool)
    for c in centres:
        inside |= (gx - c[0]) ** 2 + (gy - c[1]) ** 2 <= radius * radius
    m = np.where(inside, cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5),
                 -cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)) * cell
    ij = np.floor((np.asarray(xy, float) - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < n[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < n[1])
    out = np.full(len(ij), -reach)
    out[ok] = m[ij[ok, 1], ij[ok, 0]]
    return out


def column_margin(xy, plan):
    """Margin of each point inside the union of the plan's columns (see union_margin)."""
    return union_margin(xy, plan["tile_centres_in_case_frame_mm"], plan["tile_diameter_mm"] / 2)


def cover_class(margin):
    return np.where(margin >= EDGE_MM, 0, np.where(margin >= 0, 1, 2))   # index into C_COVER's order


def tint_coverage(img, view, hit, depth, cover, alpha=0.5):
    """Tint the important (pink-marked) surface by where it stands relative to the plan's columns."""
    plan, fm, (sc, R, t) = cover
    ys, xs = np.nonzero(hit)
    u = view.lo[0] + (xs + 0.5) / view.px
    v = view.hi[1] - (ys + 0.5) / view.px
    X = u[:, None] * view.right + v[:, None] * view.up + depth[ys, xs][:, None] * view.out
    keep = fm.lookup((X - t) @ R / sc)
    ys, xs, X = ys[keep], xs[keep], X[keep]
    cls = cover_class(column_margin(X[:, :2], plan))
    col = np.array(list(C_COVER.values()), np.float32)[cls]
    img[ys, xs] = img[ys, xs] * (1 - alpha) + col * alpha


def draw_columns(img, view, plan):
    """Each column's circle at the fragment's base (z = 0) and at its top, joined by its two outline edges."""
    k = view.px / 12.0
    top = float(plan.get("fragment_top_mm", 0.0))
    a = np.linspace(0, 2 * np.pi, 181)
    r = plan["tile_diameter_mm"] / 2
    for c in plan["tile_centres_in_case_frame_mm"]:
        for zc in (0.0, top):
            ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(len(a), zc)])
            cv2.polylines(img, [np.round(view.to_px(ring) * 8).astype(np.int32)], True, C_MOSAIC,
                          max(int(round(2 * k)), 1), cv2.LINE_AA, shift=3)
        # outline edges: the generators farthest left and right as seen in this view
        side = np.cross(view.out, [0.0, 0.0, 1.0])
        if np.linalg.norm(side) > 1e-6:
            side = side / np.linalg.norm(side) * r
            for sgn in (-1, 1):
                seg = np.array([[c[0] + sgn * side[0], c[1] + sgn * side[1], zc] for zc in (0.0, top)])
                cv2.polylines(img, [np.round(view.to_px(seg) * 8).astype(np.int32)], False, C_MOSAIC,
                              max(int(round(2 * k)), 1), cv2.LINE_AA, shift=3)


def draw_cover_legend(img, view):
    k = view.px / 12.0
    y = int(62 * k)
    for name, colour in C_COVER.items():
        cv2.rectangle(img, (int(18 * k), y), (int(46 * k), y + int(24 * k)), colour, -1)
        text(img, COVER_TEXT[name], (int(56 * k), y + int(20 * k)), (0, 0, 0), 0.75 * k, max(int(2 * k), 1))
        y += int(34 * k)


def draw_plan(img, view, plan):
    """The optimised placement from optimise_mosaic.py: its tiles, and a cross at the mosaic's centre tile."""
    k = view.px / 12.0
    r = plan["tile_diameter_mm"] / 2 * view.px
    width = max(int(round((MOSAIC_RING_MM[1] - MOSAIC_RING_MM[0]) / 2 * view.px)), 2)
    for c in view.to_px(np.column_stack([np.array(plan["tile_centres_in_case_frame_mm"]), np.zeros(plan["tiles"])])):
        cv2.circle(img, tuple(np.round(c * 8).astype(int)), int(round(r * 8)), C_MOSAIC, width, cv2.LINE_AA, shift=3)
        cv2.circle(img, tuple(np.round(c).astype(int)), max(int(round(3 * k)), 2), C_MOSAIC, -1, cv2.LINE_AA)
    m = view.to_px([*plan["mosaic_centre_in_case_frame_mm"], 0.0])[0]
    cv2.drawMarker(img, tuple(np.round(m).astype(int)), C_MOSAIC, cv2.MARKER_TILTED_CROSS, int(round(26 * k)),
                   max(int(round(3 * k)), 2), cv2.LINE_AA)


def compose(view, case_tm, case_ray, frag, section=None, ghost=True, arrow_label=True, boxes=(), occlude=False,
            mosaic=None, plan=None, cover=None):
    """One panel. frag = (rgb, hit, ir, depth) from render_fragment; section = the cavity's triangles or None."""
    img = np.full((view.h, view.w, 3), 255, np.float32)
    shade, cmask, edge = render_case(view, case_tm, case_ray)
    if ghost:
        tint = np.array([196, 208, 222], np.float32)
        body = shade[..., None] * tint + (1 - shade[..., None]) * tint * 0.55
        a = 0.42 * cmask[..., None]
        img = img * (1 - a) + body * a
        img[edge] = img[edge] * 0.45 + np.array(C_OUTLINE, np.float32) * 0.55 * 0.6 + 255 * 0.55 * 0.4
    rgb, hit, _, frag_depth = frag
    img[hit] = rgb[hit]
    if cover is not None:
        tint_coverage(img, view, hit, frag_depth, cover)
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    k = view.px / 12.0
    cnts, _ = cv2.findContours(cmask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, C_OUTLINE, max(int(round(2 * k)), 2), cv2.LINE_AA)
    if section is not None:
        cv2.drawContours(img, silhouette(view, section), -1, C_SECTION, max(int(round(2 * k)), 2), cv2.LINE_AA)
    for box in boxes:
        draw_box(img, view, box, frag_depth if occlude else None)
    if mosaic is not None:
        draw_mosaic(img, view, mosaic)
    if plan is not None:
        draw_plan(img, view, plan)
    if cover is not None:
        draw_columns(img, view, cover[0])
        draw_cover_legend(img, view)
    annotate(img, view, arrow_label=arrow_label)
    return img


def hstack(tiles, gap=24):
    h = max(t.shape[0] for t in tiles)
    out = []
    for t in tiles:
        pad = np.full((h, t.shape[1], 3), 255, np.uint8)
        y = (h - t.shape[0]) // 2
        pad[y:y + t.shape[0]] = t
        out += [pad, np.full((h, gap, 3), 255, np.uint8)]
    return np.concatenate(out[:-1], 1)


# ---------------------------------------------------------------- driver

def run(fid, outdir, refit, rois, mosaic):
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    pose = json.loads((outdir / "poses" / f"{fid}_pose.json").read_text())
    folder = pose["multispectral_folder"]
    log(f"== {fid}: {pose['mesh']} in {CASES / fid}")
    mesh = ri.TexturedMesh(pose["mesh"])
    pose_R, pose_t = np.array(pose["R"]), np.array(pose["t"])

    cp_path = outdir / "case_poses" / f"{fid}_case_pose.json"
    if cp_path.exists() and not refit:
        cp = json.loads(cp_path.read_text())
        s, R, t = cp["scale"], np.array(cp["R"]), np.array(cp["t"])
        log(f"  case pose read from {cp_path.name}")
    else:
        s, R, t, fit = fit_case_pose(fid, mesh, log)
        # multispectral camera in the case frame: x_cam = Rc X_case + tc, with X_case in mm
        Rc = pose_R @ R.T
        tc = s * pose_t - Rc @ t
        cp = dict(id=fid, mesh=pose["mesh"], scroll_stl=str(CASES / fid / f"{fid}_scroll.stl"),
                  convention="X_case = scale * R @ X_mesh + t (mm); case frame: z along the case axis, z=0 at the "
                             "fragment's lowest point, axis at x=y=0, alignment arrow at the +y edge of the base",
                  scale=float(s), R=R.tolist(), t=t.tolist(), fit=fit,
                  ir_camera_in_case_frame=dict(
                      convention="x_cam = R @ X_case + t (mm); intrinsics as in poses/<id>_pose.json",
                      R=Rc.tolist(), t=tc.tolist(), camera_centre=(-Rc.T @ tc).tolist()))
        cp_path.write_text(json.dumps(cp, indent=1))

    Vc = s * mesh.V @ R.T + t
    log(f"  fragment in the case frame: x {Vc[:, 0].min():.2f}..{Vc[:, 0].max():.2f}, y {Vc[:, 1].min():.2f}.."
        f"{Vc[:, 1].max():.2f}, z {Vc[:, 2].min():.2f}..{Vc[:, 2].max():.2f} mm; radius about the axis "
        f"{np.hypot(Vc[:, 0], Vc[:, 1]).max():.2f} mm")

    on_axis = Vc[np.abs(Vc[:, 0]) < 0.25, 2]
    if len(on_axis):
        log(f"  on the plane x = 0 the fragment spans z {on_axis.min():.2f}..{on_axis.max():.2f} mm")
    boxes = roi_boxes(rois, fid, Vc, log)
    cp["roi_boxes"] = [dict(lo=lo.tolist(), hi=hi.tolist()) for lo, hi in boxes]
    halves = [trimesh.load(CASES / fid / f"{fid}_{side}.stl") for side in ("left", "right")]
    case_tm = trimesh.util.concatenate(halves)
    case_ray = trimesh.ray.ray_pyembree.RayMeshIntersector(case_tm)
    # how the fragment sits in the printed parts: surface samples inside case material, and clearance
    rng = np.random.default_rng(0)
    fi_s = rng.choice(len(mesh.F), 20000, p=mesh.tm.area_faces / mesh.tm.area_faces.sum())
    Ps = s * mesh.tm.triangles_center[fi_s] @ R.T + t
    inside = np.zeros(len(Ps), bool)
    for h in halves:
        hr = trimesh.ray.ray_pyembree.RayMeshIntersector(h)
        votes = np.zeros(len(Ps), int)
        for _ in range(5):  # crossing parity along 5 random rays, majority vote (single rays graze edges)
            dirs = rng.normal(size=(len(Ps), 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            votes += np.bincount(hr.intersects_id(Ps, dirs, multiple_hits=True)[1], minlength=len(Ps)) % 2
        inside |= votes >= 3
    gap, _ = cKDTree(case_tm.sample(1500000, seed=7)).query(Ps)
    log(f"  fragment surface samples inside case material {int(inside.sum())}/{len(Ps)}; distance to the case "
        f"surface min {gap.min():.2f}, 1st percentile {np.quantile(gap, 0.01):.2f}, median {np.median(gap):.2f} mm")
    cp["fit"] = cp.get("fit", {})
    cp["in_case"] = dict(samples=len(Ps), inside_case_material=int(inside.sum()), clearance_min_mm=float(gap.min()),
                         clearance_p01_mm=float(np.quantile(gap, 0.01)), clearance_median_mm=float(np.median(gap)))
    cp_path.write_text(json.dumps(cp, indent=1))

    vis = ri.load_vis(folder)
    mask = ri.segment_fragment(vis)
    ir8, _ = ri.ir_tone(ri.load_ir_raw(folder), mask)

    # view directions: the IR face's outward normal, flattened to horizontal
    C_case = np.array(cp["ir_camera_in_case_frame"]["camera_centre"])
    cen = Vc.mean(0)
    n = R @ mesh.axes[2]
    n = n * np.sign((C_case - cen) @ n)
    tilt = np.degrees(np.arcsin(abs(n[2])))
    nh = np.array([n[0], n[1], 0.0])
    nh /= np.linalg.norm(nh)
    az = np.degrees(np.arctan2(nh[1], nh[0]))
    log(f"  IR face normal in the case frame {np.round(n, 3).tolist()} (azimuth {az:.1f} deg from +x, "
        f"{tilt:.1f} deg off horizontal)")
    z = np.array([0.0, 0.0, 1.0])
    cav = cavity_faces(case_tm, fid)
    log(f"  cavity outline: {len(cav)} case triangles within 2.7 mm of {fid}_scroll.stl")

    def fitted(name, right, up, px=PX_MM, margin=9.0):
        right, up = np.asarray(right, float), np.asarray(up, float)
        u, v = case_tm.vertices @ right, case_tm.vertices @ up
        return View(name, right, up, (u.min() - margin, v.min() - margin), (u.max() + margin, v.max() + margin), px)

    # Views are fixed in the case frame, so the arrow sits the same way down each column; the fragment's
    # faces are close to +-y (it is turned to be narrowest along y), and the titles say which view has IR.
    def tag(out):
        return " (IR face)" if nh @ out > 0 else " (back)"

    def oblique(name, out_h, el=np.radians(28)):
        out = np.cos(el) * out_h + np.sin(el) * z
        right = np.cross(z, out)
        right /= np.linalg.norm(right)
        return fitted(name + tag(out_h), right, np.cross(out, right))

    a35 = np.radians(35)
    ob = np.array([np.sin(a35), -np.cos(a35), 0.0])   # -y turned 35 deg towards +x
    my, py, px_ = np.array([0.0, -1, 0]), np.array([0.0, 1, 0]), np.array([1.0, 0, 0])
    views = [
        oblique("oblique from +y, arrow towards the viewer", -ob),
        oblique("oblique from -y, turned 180 deg", ob),
        fitted("from -y" + tag(my), np.cross(z, my), z),
        fitted("from +y" + tag(py), np.cross(z, py), z),
        fitted("edge-on from +x", np.cross(z, px_), z),
        fitted("top", [1, 0, 0], [0, 1, 0]),
    ]
    overlap = plan = cover = None
    if mosaic:
        views.append(fitted(f"top, mosaic centred: the tiles at least {MOSAIC_MIN_OVERLAP:.0%} over the fragment",
                            [1, 0, 0], [0, 1, 0]))
        overlap = mosaic_overlap(Vc, mesh.F)
        shown = np.nonzero(overlap > 0)[0]
        log(f"  mosaic centred: {len(shown)} of {len(overlap)} tiles lie over the fragment's projection along z, "
            f"{int((overlap[shown] < MOSAIC_MIN_OVERLAP).sum())} of them with under {MOSAIC_MIN_OVERLAP:.0%} of their "
            f"disc over it (not drawn)")
        for i in shown:
            log(f"    tile at x {MOSAIC_CENTRES[i, 0]:+.2f}, y {MOSAIC_CENTRES[i, 1]:+.2f} mm: {overlap[i]:.1%}")
        cp["mosaic_tiles"] = [dict(x=float(MOSAIC_CENTRES[i, 0]), y=float(MOSAIC_CENTRES[i, 1]),
                                   overlap=float(overlap[i])) for i in shown]
        plan_path = outdir / "mosaic_plan" / f"{fid}_mosaic_plan.json"
        if plan_path.exists():
            # the placement from optimise_mosaic.py: its tiles from above, then the two oblique viewpoints
            # again with the columns and the important surface tinted by its margin inside their union
            plan = json.loads(plan_path.read_text())
            plan["fragment_top_mm"] = float(Vc[:, 2].max())
            views.append(fitted(f"top, mosaic placed: {plan['tiles']} tiles, {plan['coverage']:.1%} of the volume, "
                                f"important surface {plan['mask_min_margin_mm']:.1f} mm or more inside",
                                [1, 0, 0], [0, 1, 0]))
            views.append(oblique("oblique from +y: important surface in the placed mosaic columns?", -ob))
            views.append(oblique("oblique from -y: important surface in the placed mosaic columns?", ob))
            fm = FaceMask(fid, mesh, pose, outdir / "face_ir_masked")
            cover = (plan, fm, (s, R, t))
            margin = column_margin((s * fm.points @ R.T + t)[:, :2], plan)
            share = np.bincount(cover_class(margin), minlength=3) / max(len(margin), 1)
            log(f"  mosaic placed: {plan['tiles']} tiles, {plan['coverage']:.2%} of the volume, mosaic centre at "
                f"{np.round(plan['mosaic_centre_in_case_frame_mm'], 2).tolist()} mm in the case frame")
            log(f"  important surface ({len(margin)} marked pixels on the fragment, {fm.off_fragment} off it) against "
                f"the union of the placed columns: at least {EDGE_MM:g} mm inside {share[0]:.2%}, nearer its edge "
                f"{share[1]:.2%}, outside {share[2]:.2%}; least margin {margin.min():+.2f} mm")
            cp["important_surface_in_mosaic_columns"] = dict(
                edge_mm=EDGE_MM, min_margin_mm=float(margin.min()), **{n: float(share[i]) for i, n in enumerate(C_COVER)})
        else:
            log(f"  no {plan_path.name}: run optimise_mosaic.py for the placed-mosaic views")
        cp_path.write_text(json.dumps(cp, indent=1))
    tiles = []
    for view in views:
        frag = render_fragment(view, mesh, s, R, t, pose_R, pose_t, ir8, mask)
        centred, placed = "mosaic centred" in view.name, "mosaic placed" in view.name
        covered = "placed mosaic columns" in view.name
        tiles.append(compose(view, case_tm, case_ray, frag, cav, boxes=() if centred or placed or covered else boxes,
                             occlude=view.name.startswith("oblique"), mosaic=overlap if centred else None,
                             plan=plan if placed else None, cover=cover if covered else None))
        if view.name.startswith("from") and "IR face" in view.name:
            log(f"  IR covers {frag[2].sum() / max(frag[1].sum(), 1):.1%} of the fragment in the IR-face view")
    sheet = hstack(tiles)
    cv2.imwrite(str(outdir / "case_views_ir" / f"{fid}_case_views.png"), sheet[..., ::-1])

    # close-up of the IR face in the case frame, with the cavity outline and the origin
    right = np.cross(z, nh)
    u, v = Vc @ right, Vc[:, 2]
    m = 9.0
    close = View("IR face, case frame", right, z, (min(u.min(), 0) - m, min(v.min(), BASE_TOP_Z) - m),
                 (max(u.max(), 0) + m, v.max() + m), CLOSE_PX_MM)
    frag = render_fragment(close, mesh, s, R, t, pose_R, pose_t, ir8, mask)
    img = compose(close, case_tm, case_ray, frag, cav, ghost=False, boxes=boxes)
    cv2.imwrite(str(outdir / "case_face_ir" / f"{fid}_case_face_ir.png"), img[..., ::-1])
    log(f"  wrote case_views_ir/{fid}_case_views.png ({sheet.shape[1]} x {sheet.shape[0]} px at {PX_MM:g} px/mm) and "
        f"case_face_ir/{fid}_case_face_ir.png ({img.shape[1]} x {img.shape[0]} px at {CLOSE_PX_MM:g} px/mm)")
    (outdir / "logs" / f"{fid}_case_render.log").write_text("\n".join(lines) + "\n")
    # where the three placed-mosaic columns begin in the sheet, if it has them
    return sheet.shape[1] - sum(t.shape[1] + 24 for t in tiles[-3:]) + 24 if plan is not None else None


def stack(rows, ids=None, gap=40, band=110):
    """Rows one above the other at half size, optionally each under a band naming its fragment."""
    w = max(r.shape[1] for r in rows)
    out = []
    for i, r in enumerate(rows):
        if ids is not None:
            head = np.full((band, w, 3), 255, np.uint8)
            name = "PHerc. " + ids[i] if ids[i].isdigit() else ids[i]
            cv2.putText(head, name, (30, band - 28), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 0, 0), 6, cv2.LINE_AA)
            out += [head]
        out += [np.pad(r, ((0, gap), (0, w - r.shape[1]), (0, 0)), constant_values=255)]
    return cv2.resize(np.concatenate(out, 0), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("ids", nargs="+", choices=IDS + ["all"])
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--work", required=True, type=Path, help="photogrammetry work folder (case axis files)")
    ap.add_argument("--cases", required=True, type=Path, help="scrollcase kit folders, one per id")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    ap.add_argument("--roi", type=Path, help="JSON file of regions of interest to draw, per id (see README.md)")
    ap.add_argument("--mosaic", action="store_true",
                    help="add top views with the 2026-12 session's 2.4 um mosaic tiles: centred, and as placed by "
                         "optimise_mosaic.py where it has written a plan")
    ap.add_argument("--refit", action="store_true", help="refit the mesh -> case transform even if case_poses has it")
    args = ap.parse_args()
    global CASES
    ri.MSI, ri.WORK, CASES = args.msi.resolve(), args.work.resolve(), args.cases.resolve()
    outdir = args.out or ri.MSI / "registration"
    for d in ("case_poses", "case_views_ir", "case_face_ir", "logs"):
        (outdir / d).mkdir(parents=True, exist_ok=True)
    ids = IDS if "all" in args.ids else args.ids
    rois = json.loads(args.roi.read_text()) if args.roi else {}
    unknown = set(rois) - set(IDS)
    if unknown:
        raise SystemExit(f"{args.roi}: unknown ids {sorted(unknown)}")
    cuts = {fid: run(fid, outdir, args.refit, rois, args.mosaic) for fid in ids}
    if "all" in args.ids:
        d = outdir / "case_views_ir"
        rows = {fid: cv2.imread(str(d / f"{fid}_case_views.png")) for fid in ids}
        cv2.imwrite(str(d / "stacked_case_views.jpg"), stack(list(rows.values())), [cv2.IMWRITE_JPEG_QUALITY, 90])
        # the placed mosaic alone: the right-hand three columns of the fragments that have a plan, each row named
        planned = [fid for fid in ids if cuts[fid] is not None]
        if planned:
            cv2.imwrite(str(d / "stacked_mosaic_views.jpg"),
                        stack([rows[fid][:, cuts[fid]:] for fid in planned], planned), [cv2.IMWRITE_JPEG_QUALITY, 90])

if __name__ == "__main__":
    main()
