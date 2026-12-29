#!/usr/bin/env python
"""
Register the multispectral (MegaVision) capture of a fragment to its photogrammetry mesh, then
render mesh views with the IR frame #17 (1050 nm, long exposure) in place of the photogrammetry
texture on the face the multispectral camera saw.

Per fragment:
  1. Segment the fragment in a visible multispectral frame (dark blob on the white foam block).
  2. Initial pose from silhouettes: the fragment lies flat, so the camera looks roughly along the
     mesh's thinnest principal axis. Both faces and all in-plane rotations are tried.
  3. Refine: render the textured mesh from the current pose on the multispectral pixel grid,
     match patches against the visible frame (normalised cross-correlation), solve PnP with
     fixed intrinsics, repeat with a shrinking search radius.
  4. Check the IR frame against the visible frame (they should already be pixel-registered).
  5. Project IR onto the mesh with a ray-cast visibility test, and render.

Camera model: pinhole, x_cam = R X + t, +z forward, image x right, y down, no distortion.
Intrinsics are fixed at the values derived in README.md.

Usage:
    register_ir.py ID [ID ...] | all  --msi DIR --work DIR [--out DIR]

--msi is the folder holding one multispectral capture folder per fragment (each with Raw/ and
Processed/); --work is the photogrammetry work folder the FRAGMENTS table's mesh paths are relative to.
Outputs go to --out (default MSI/registration).
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # photogrammetry-tools, for mesh_qa
from mesh_qa import read_ply, sample_surface, splat  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
MSI = None   # set from --msi: the folder of multispectral capture folders
WORK = None  # set from --work: the photogrammetry work folder

# The 2026-12 session's fragments.
# id -> (multispectral folder, OpenMVS mvs dir relative to WORK, textured PLY name)
FRAGMENTS = {
    "0525": ("PHerc0525Cass.29", "0525/recon/openmvs/o1-mid-dr2-rl2/mvs", "0525-high-r075-global-o1-mid-dr2-rl2.ply"),
    "0608": ("PHerc0608Cass.33", "0608/recon/openmvs/mm-dr2-rl2/mvs", "0608-joint-mm-dr2-rl2.ply"),
    "1482": ("PHerc1482Cass.82", "1482/split/merged/openmvs/mvs", "1482-split-merged-dr2-rl2.ply"),
    "1585": ("PHerc1585Cass.90", "1585/split/merged/openmvs/mvs", "1585-split-merged-dr2-rl2.ply"),
    "1592": ("PHerc1592Cass.91", "1592/recon/openmvs/mm-dr2-rl2/mvs", "1592-joint-mm-dr2-rl2.ply"),
    "1756": ("PHerc1756Cass.100", "1756/split/merged-s1.0/openmvs/mvs", "1756-split-s1.0-dr2-rl2.ply"),
    "sncass94": ("PHercSinenumeroCass.94", "sncass94/split/merged-o2x-s0.57/openmvs/mvs",
                 "sncass94-split-o2x-s0.57-dr2-rl2.ply"),
}

# Multispectral camera intrinsics (see README.md): 6.0 um pixels, 120 mm lens focused at 0.084x.
W_IMG, H_IMG = 8176, 6132
F_PX = 21690.0
K = np.array([[F_PX, 0, (W_IMG - 1) / 2], [0, F_PX, (H_IMG - 1) / 2], [0, 0, 1]])
Z0 = 1510.0  # mm, nominal lens-to-fragment distance used for the initial pose
VIS_BANDS = ["MB530GN_005", "MB590AM_007", "MB627RD_009"]
IR_BAND = "M1050IR_017"


# ---------------------------------------------------------------- multispectral images

def msi_path(folder, band, raw=False):
    sub, ext = ("Raw", "dng") if raw else ("Processed", "jpg")
    return MSI / folder / sub / f"{folder}+{band}.{ext}"


def load_vis(folder):
    """Mean of three visible processed frames, float32 0..255."""
    acc = None
    for b in VIS_BANDS:
        im = cv2.imread(str(msi_path(folder, b)), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        acc = im if acc is None else acc + im
    return acc / len(VIS_BANDS)


def load_ir_raw(folder):
    """IR frame #17 from the linear raw DNG, float32 in raw counts (12-bit)."""
    import rawpy
    with rawpy.imread(str(msi_path(folder, IR_BAND, raw=True))) as r:
        a = r.raw_image.astype(np.float32).copy()
    if a.shape != (H_IMG, W_IMG):
        raise SystemExit(f"{folder}: unexpected raw shape {a.shape}")
    return a


def segment_fragment(vis):
    """Fragment mask: the largest dark region enclosed by the bright foam block."""
    s = 4
    small = cv2.resize(vis, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (0, 0), 2).astype(np.uint8)
    thr, bright = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright)
    # the foam block is the largest bright component (the label and colour chart are smaller)
    foam_id = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    foam = (lab == foam_id).astype(np.uint8)
    filled = foam.copy()
    cnts, _ = cv2.findContours(foam, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    holes = ((filled == 1) & (foam == 0)).astype(np.uint8)
    holes = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes)
    if n < 2:
        raise SystemExit("no fragment found inside the foam block")
    frag_id = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    frag = (lab == frag_id).astype(np.uint8)
    frag_full = cv2.resize(frag, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST)
    # sharpen the boundary at full resolution with a local threshold between fragment and foam
    x, y, w, h = cv2.boundingRect(frag_full)
    pad = 40
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, vis.shape[1]), min(y + h + pad, vis.shape[0])
    crop = cv2.GaussianBlur(vis[y0:y1, x0:x1], (0, 0), 1.0)
    near = cv2.dilate(frag_full[y0:y1, x0:x1], np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    inner = cv2.erode(frag_full[y0:y1, x0:x1], np.ones((15, 15), np.uint8))
    outer = near & (1 - cv2.dilate(frag_full[y0:y1, x0:x1], np.ones((15, 15), np.uint8)))
    t = 0.5 * (np.median(crop[inner > 0]) + np.median(crop[outer > 0]))
    fine = ((crop < t) & (near > 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fine)
    fine = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnts, _ = cv2.findContours(fine, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(fine, cnts, -1, 1, -1)
    mask = np.zeros(vis.shape, np.uint8)
    mask[y0:y1, x0:x1] = fine
    return mask


def bilinear(img, x, y):
    """Bilinear sample of img (H,W[,C]) at float pixel positions x, y (1-D arrays), edges clamped."""
    H, W = img.shape[:2]
    x = np.clip(np.asarray(x, np.float64), 0, W - 1.001)
    y = np.clip(np.asarray(y, np.float64), 0, H - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - x0), (y - y0)
    if img.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x0 + 1].astype(np.float32)
    c = img[y0 + 1, x0].astype(np.float32)
    d = img[y0 + 1, x0 + 1].astype(np.float32)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ---------------------------------------------------------------- mesh

class TexturedMesh:
    def __init__(self, ply):
        self.V, self.F, self.T, head = read_ply(ply)
        if self.T is None:
            raise SystemExit(f"{ply}: no texcoord face property")
        name = re.search(r"comment TextureFile (\S+)", head).group(1)
        self.tex = np.array(Image.open(os.path.join(os.path.dirname(ply), name)).convert("RGB"))
        self.tm = trimesh.Trimesh(self.V, self.F, process=False)
        self.ray = trimesh.ray.ray_pyembree.RayMeshIntersector(self.tm)
        self.c = self.V.mean(0)
        _, _, self.axes = np.linalg.svd(self.V - self.c, full_matrices=False)  # rows: long, mid, thin

    def texture_at(self, fi, bary):
        uv = np.einsum("ij,ijk->ik", bary, self.T[fi])
        H, W = self.tex.shape[:2]
        return np.clip(bilinear(self.tex, uv[:, 0] * W - 0.5, (1 - uv[:, 1]) * H - 0.5) + 0.5, 0, 255).astype(np.uint8)

    def cast(self, origins, dirs):
        """First hits: (ray index, face index, location)."""
        fi, ri, loc = self.ray.intersects_id(origins, dirs, multiple_hits=False, return_locations=True)
        return ri, fi, loc

    def render(self, R, t, box):
        """Perspective render on the multispectral pixel grid over box=(x0,y0,x1,y1).
        Returns grey (float32), mask, xyz map."""
        x0, y0, x1, y1 = box
        u, v = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        C = -R.T @ t
        ri, fi, loc = self.cast(np.repeat(C[None], len(d), 0), d @ R)
        bary = trimesh.triangles.points_to_barycentric(self.V[self.F[fi]], loc)
        col = self.texture_at(fi, np.clip(bary, 0, 1)).astype(np.float32)
        h, w = y1 - y0, x1 - x0
        grey = np.zeros(h * w, np.float32)
        grey[ri] = col @ np.array([0.299, 0.587, 0.114], np.float32)
        mask = np.zeros(h * w, np.uint8)
        mask[ri] = 1
        xyz = np.full((h * w, 3), np.nan)
        xyz[ri] = loc
        return grey.reshape(h, w), mask.reshape(h, w), xyz.reshape(h, w, 3)


def project(P, R, t):
    Q = P @ R.T + t
    return Q[:, :2] / Q[:, 2:3] * F_PX + K[:2, 2], Q[:, 2]


def initial_pose(mesh, sign, theta, centre_px):
    """Camera looking along -sign*thin axis, in-plane angle theta, mesh centroid at centre_px."""
    a, b, n = mesh.axes[0], mesh.axes[1], sign * mesh.axes[2]
    r3 = -n
    r1 = np.cos(theta) * a + np.sin(theta) * b
    r2 = np.cross(r3, r1)
    R = np.stack([r1, r2, r3])
    ray = np.array([(centre_px[0] - K[0, 2]) / F_PX, (centre_px[1] - K[1, 2]) / F_PX, 1.0])
    t = ray * Z0 - R @ mesh.c
    return R, t


def silhouette_init(mesh, mask, log):
    """Best (sign, theta) by silhouette IoU at 1/8 resolution, using splatted surface points."""
    s = 8
    small = cv2.resize(mask, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(mask)
    centre = np.array([xs.mean(), ys.mean()])
    rng = np.random.default_rng(1)
    _, _, P, _ = sample_surface(mesh.V, mesh.F, 150000, rng)
    kern = np.ones((3, 3), np.uint8)

    def iou(sign, theta, shift=(0, 0)):
        R, t = initial_pose(mesh, sign, theta, centre + shift)
        uv, _ = project(P, R, t)
        ij = np.round(uv / s).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < small.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < small.shape[0])
        m = np.zeros(small.shape, np.uint8)
        m[ij[ok, 1], ij[ok, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)
        inter = (m & small).sum()
        return inter / max((m | small).sum(), 1), m

    best = []
    for sign in (1, -1):
        scores = [(iou(sign, th)[0], th) for th in np.deg2rad(np.arange(0, 360, 2.0))]
        sc, th = max(scores)
        # local refinement of angle and centre
        shift = np.zeros(2)
        for step_a, step_s in ((0.5, 8.0), (0.1, 2.0)):
            for _ in range(4):
                cands = [(iou(sign, th + np.deg2rad(da), shift + np.array([dx, dy]))[0], da, dx, dy)
                         for da in (-step_a, 0, step_a) for dx in (-step_s, 0, step_s) for dy in (-step_s, 0, step_s)]
                sc2, da, dx, dy = max(cands)
                if sc2 <= sc:
                    break
                sc, th, shift = sc2, th + np.deg2rad(da), shift + np.array([dx, dy])
        log(f"  silhouette: face {sign:+d}: IoU {sc:.4f} at {np.rad2deg(th) % 360:.1f} deg, shift {shift}")
        best.append((sc, sign, th, shift))
    cands = []
    for sc, sign, th, shift in sorted(best, reverse=True, key=lambda b: b[0]):
        cands.append((sc, sign, *initial_pose(mesh, sign, th, centre + shift)))
    return cands


# ---------------------------------------------------------------- patch matching and PnP

def local_norm(img, sigma=6.0):
    """Band-pass and contrast-normalise, to compare images taken under different lighting."""
    img = img.astype(np.float32)
    hp = cv2.GaussianBlur(img, (0, 0), 1.2) - cv2.GaussianBlur(img, (0, 0), sigma)
    sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 2 * sigma)) + 1e-3
    return hp / sd


def match_patches(ren, ren_mask, xyz, vis, vis_mask, radius, patch=48, step=16, min_ncc=0.35):
    """For grid points on the render, find the best-matching position in the visible frame.
    Returns 3D points, matched pixel positions (crop coordinates), NCC scores, displacements."""
    a = local_norm(ren)
    b = local_norm(vis)
    h = patch // 2
    valid = cv2.erode(ren_mask & vis_mask, np.ones((9, 9), np.uint8))
    H, W = ren.shape
    X, q, score, disp = [], [], [], []
    for cy in range(h + radius, H - h - radius, step):
        for cx in range(h + radius, W - h - radius, step):
            if not valid[cy - h:cy + h, cx - h:cx + h].all():
                continue
            tpl = a[cy - h:cy + h, cx - h:cx + h]
            win = b[cy - h - radius:cy + h + radius, cx - h - radius:cx + h + radius]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < min_ncc or not (0 < loc[0] < 2 * radius and 0 < loc[1] < 2 * radius):
                continue
            # distinctiveness: second-best peak away from the best one
            r2 = res.copy()
            cv2.circle(r2, loc, 6, -1.0, -1)
            if r2.max() > 0.85 * mx:
                continue
            # sub-pixel peak (parabola per axis)
            px, py = loc
            fx = res[py, px - 1], res[py, px], res[py, px + 1]
            fy = res[py - 1, px], res[py, px], res[py + 1, px]
            dx = 0.5 * (fx[0] - fx[2]) / (fx[0] - 2 * fx[1] + fx[2] - 1e-9)
            dy = 0.5 * (fy[0] - fy[2]) / (fy[0] - 2 * fy[1] + fy[2] - 1e-9)
            d = np.array([px + dx - radius, py + dy - radius])
            # the template's centre pixel is at index h, i.e. pixel (cx, cy)
            if not np.isfinite(xyz[cy, cx]).all():
                continue
            X.append(xyz[cy, cx])
            q.append([cx + d[0], cy + d[1]])
            score.append(mx)
            disp.append(d)
    return np.array(X), np.array(q), np.array(score), np.array(disp).reshape(-1, 2)


def solve_pose(X, uv, R, t, thr):
    rvec, _ = cv2.Rodrigues(R)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, rvec, t.reshape(3, 1).copy(), useExtrinsicGuess=True,
                                             iterationsCount=2000, reprojectionError=thr, confidence=0.999,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < 12:
        return None
    inl = inl[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rvec, tvec)
    R2, _ = cv2.Rodrigues(rvec)
    t2 = tvec[:, 0]
    err = np.linalg.norm(project(X[inl], R2, t2)[0] - uv[inl], axis=1)
    return R2, t2, inl, err


def refine(mesh, vis, mask, R, t, log, radii=(48, 24, 10, 6)):
    info = {}
    for it, radius in enumerate(radii):
        box = pose_box(mesh, R, t, mask, pad=radius + 40)
        ren, rmask, xyz = mesh.render(R, t, box)
        x0, y0, x1, y1 = box
        X, q, score, disp = match_patches(ren, rmask, xyz, vis[y0:y1, x0:x1], mask[y0:y1, x0:x1], radius)
        if len(X) < 20:
            log(f"  refine {it}: radius {radius}: only {len(X)} patch matches")
            return None
        uv = q + np.array([x0, y0])
        thr = 4.0 if it == 0 else 2.0
        sol = solve_pose(X, uv, R, t, thr)
        if sol is None:
            log(f"  refine {it}: radius {radius}: {len(X)} matches, PnP failed")
            return None
        R, t, inl, err = sol
        log(f"  refine {it}: radius {radius}: {len(X)} matches, {len(inl)} inliers (<{thr} px), "
            f"median |shift| before {np.median(np.linalg.norm(disp, axis=1)):.2f} px, "
            f"reprojection rms {np.sqrt((err ** 2).mean()):.2f} px, median NCC {np.median(score):.2f}")
        info = dict(matches=int(len(X)), inliers=int(len(inl)), reproj_rms_px=float(np.sqrt((err ** 2).mean())),
                    median_ncc=float(np.median(score)))
    # final residual check: re-render at the solved pose and measure what shift is left
    box = pose_box(mesh, R, t, mask, pad=50)
    ren, rmask, xyz = mesh.render(R, t, box)
    x0, y0, x1, y1 = box
    X, q, score, disp = match_patches(ren, rmask, xyz, vis[y0:y1, x0:x1], mask[y0:y1, x0:x1], 6)
    mag = np.linalg.norm(disp, axis=1)
    inter = (rmask & mask[y0:y1, x0:x1]).sum()
    union = (rmask | mask[y0:y1, x0:x1]).sum()
    info.update(final_patches=int(len(X)), residual_median_px=float(np.median(mag)) if len(mag) else None,
                residual_p90_px=float(np.percentile(mag, 90)) if len(mag) else None,
                silhouette_iou=float(inter / union))
    log(f"  final: {len(X)} patches, residual shift median {info['residual_median_px']:.2f} px, "
        f"p90 {info['residual_p90_px']:.2f} px; silhouette IoU {info['silhouette_iou']:.4f}")
    return R, t, info, (ren, rmask, box)


def pose_box(mesh, R, t, mask, pad):
    uv, _ = project(mesh.V, R, t)
    ys, xs = np.nonzero(mask)
    x0 = int(min(uv[:, 0].min(), xs.min())) - pad
    y0 = int(min(uv[:, 1].min(), ys.min())) - pad
    x1 = int(max(uv[:, 0].max(), xs.max())) + pad
    y1 = int(max(uv[:, 1].max(), ys.max())) + pad
    return max(x0, 0), max(y0, 0), min(x1, W_IMG), min(y1, H_IMG)


# ---------------------------------------------------------------- band check

def band_offset(vis, ir, mask, log):
    """Affine from the visible frame to the IR frame around the fragment (ECC on gradient magnitude)."""
    x, y, w, h = cv2.boundingRect(mask)
    pad = 120
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W_IMG), min(y + h + pad, H_IMG)

    def grad(im):
        im = cv2.GaussianBlur(im[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
        gx, gy = cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1)
        g = np.sqrt(gx * gx + gy * gy)
        return g / (np.percentile(g, 99.5) + 1e-6)

    a, b = grad(vis), grad(ir)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
    except cv2.error as e:
        log(f"  band check: ECC failed ({e.err})")
        return None
    # displacement this affine implies at the crop corners and centre (ir pixel = M @ vis pixel)
    pts = np.array([[0, 0], [x1 - x0, 0], [0, y1 - y0], [x1 - x0, y1 - y0], [(x1 - x0) / 2, (y1 - y0) / 2]], np.float32)
    d = (pts @ M[:, :2].T + M[:, 2]) - pts
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    log(f"  band check: visible -> IR#17 ECC cc {cc:.3f}; shift at centre ({d[4, 0]:+.2f}, {d[4, 1]:+.2f}) px, "
        f"max corner shift {np.linalg.norm(d[:4], axis=1).max():.2f} px, scale {scale:.5f}")
    return dict(ecc=float(cc), centre_shift_px=[float(d[4, 0]), float(d[4, 1])],
                max_corner_shift_px=float(np.linalg.norm(d[:4], axis=1).max()), scale=float(scale))


# ---------------------------------------------------------------- projection and renders

def ir_tone(ir, mask):
    """8-bit grey from linear raw: percentile stretch over the fragment, mild gamma."""
    vals = ir[cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0]
    lo, hi = np.percentile(vals, [0.5, 99.8])
    out = np.clip((ir - lo) / (hi - lo), 0, 1) ** (1 / 1.6)
    return (out * 255).astype(np.float32), (float(lo), float(hi))


def ir_colours(mesh, P, N, R, t, ir8, mask, min_cos=0.2):
    """IR grey value for surface points the multispectral camera saw; also the visibility flags."""
    C = -R.T @ t
    to_cam = C - P
    dist = np.linalg.norm(to_cam, axis=1)
    to_cam /= dist[:, None]
    facing = np.einsum("ij,ij->i", N, to_cam) > min_cos
    uv, _ = project(P, R, t)
    inside = (uv[:, 0] >= 1) & (uv[:, 0] < W_IMG - 2) & (uv[:, 1] >= 1) & (uv[:, 1] < H_IMG - 2)
    idx = np.nonzero(facing & inside)[0]
    hit = mesh.ray.intersects_any(P[idx] + 0.02 * to_cam[idx], to_cam[idx])
    idx = idx[~hit]
    grey = bilinear(ir8, uv[idx, 0], uv[idx, 1])
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(np.float32)
    on_frag = bilinear(inner, uv[idx, 0], uv[idx, 1]) > 0.99
    vis = np.zeros(len(P), bool)
    vis[idx[on_frag]] = True
    out = np.zeros(len(P), np.float32)
    out[idx] = grey
    return out, vis


def mesh_views(mesh, refine_ply, R, t, ir8, mask, out):
    """Same layout as mesh_qa.py --render: shaded row, then textured row, with IR on the seen face."""
    V, F, _, _ = read_ply(refine_ply)
    rng = np.random.default_rng(0)
    c = V.mean(0)
    _, _, R0 = np.linalg.svd(V - c, full_matrices=False)
    half = 1.08 * np.abs((V - c) @ R0.T).max()
    views = [np.stack([np.cross(R0[up], s * R0[ax]), R0[up], s * R0[ax]]) for ax, up in ((2, 1), (0, 1), (1, 2)) for s in (1, -1)]
    light = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])
    _, _, P, N = sample_surface(V, F, 3000000, rng)
    tiles = []
    for Rv in views:
        shade = (40 + 215 * np.clip(np.abs((N @ Rv.T) @ light), 0, 1)).astype(np.uint8)
        tiles.append(splat(P, np.repeat(shade[:, None], 3, 1), Rv, c, half))
    rows = [np.concatenate(tiles, 1)]
    fi, bary, P, N = sample_surface(mesh.V, mesh.F, 4000000, rng)
    col = mesh.texture_at(fi, bary)
    grey, seen = ir_colours(mesh, P, N, R, t, ir8, mask)
    col[seen] = np.clip(grey[seen], 0, 255).astype(np.uint8)[:, None]
    rows.append(np.concatenate([splat(P, col, Rv, c, half) for Rv in views], 1))
    img = np.concatenate(rows, 0)
    Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2), Image.LANCZOS).save(out)
    return float(seen.mean())


def face_ortho(mesh, R, t, ir8, mask, out, px_per_mm=20.0):
    """Orthographic ray-cast render of the seen face at higher resolution: IR where seen, texture elsewhere.
    Viewed along the mesh's thin axis from the camera's side, long axis horizontal."""
    C = -R.T @ t
    n = mesh.axes[2] * np.sign((C - mesh.c) @ mesh.axes[2])
    a = mesh.axes[0]
    b = np.cross(n, a)  # image up
    Q = (mesh.V - mesh.c)
    ext_a, ext_b = np.abs(Q @ a).max() * 1.04, np.abs(Q @ b).max() * 1.04
    w, h = int(2 * ext_a * px_per_mm), int(2 * ext_b * px_per_mm)
    xs = (np.arange(w) + 0.5) / px_per_mm - ext_a
    ys = ext_b - (np.arange(h) + 0.5) / px_per_mm
    gx, gy = np.meshgrid(xs, ys)
    far = np.abs(Q @ n).max() + 10
    origins = mesh.c + gx.reshape(-1, 1) * a + gy.reshape(-1, 1) * b + far * n
    ri, fi, loc = mesh.cast(origins, np.repeat(-n[None], len(origins), 0))
    bary = np.clip(trimesh.triangles.points_to_barycentric(mesh.V[mesh.F[fi]], loc), 0, 1)
    col = mesh.texture_at(fi, bary)
    grey, seen = ir_colours(mesh, loc, mesh.tm.face_normals[fi], R, t, ir8, mask)
    col[seen] = np.clip(grey[seen], 0, 255).astype(np.uint8)[:, None]
    img = np.full((h * w, 3), 255, np.uint8)
    img[ri] = col
    Image.fromarray(img.reshape(h, w, 3)).save(out)
    return w, h


def overlay(vis, mask, ren, rmask, box, out):
    """QA sheet: visible frame crop, render at the solved pose, and a red/cyan blend of the two."""
    x0, y0, x1, y1 = box
    a = vis[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1] > 0

    def stretch(im, mm):
        lo, hi = np.percentile(im[mm], [1, 99]) if mm.any() else (0, 255)
        return np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)

    A = stretch(a, m)
    B = stretch(ren, rmask > 0) * (rmask > 0)
    blend = np.stack([A, B, B], -1)
    edge = cv2.morphologyEx(rmask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    A3 = np.stack([A, A, A], -1)
    A3[edge] = [1, 1, 0]
    sheet = np.concatenate([A3, np.stack([B, B, B], -1), blend], 1)
    Image.fromarray((sheet * 255).astype(np.uint8)).save(out, quality=92)


# ---------------------------------------------------------------- driver

def run(fid, outdir):
    folder, mvs, tex_name = FRAGMENTS[fid]
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log(f"== {fid}: {folder} -> {mvs}/{tex_name}")
    mesh = TexturedMesh(str(WORK / mvs / tex_name))
    ext = np.ptp((mesh.V - mesh.c) @ mesh.axes.T, axis=0)
    log(f"  mesh: {len(mesh.V)} vertices, principal extents {np.round(ext, 2).tolist()} mm")
    vis = load_vis(folder)
    mask = segment_fragment(vis)
    x, y, w, h = cv2.boundingRect(mask)
    log(f"  fragment in multispectral frame: box x {x}..{x + w}, y {y}..{y + h} ({w} x {h} px), area {int(mask.sum())} px")

    results = []
    for sc, sign, R, t in silhouette_init(mesh, mask, log):
        log(f"  trying face {sign:+d} (silhouette IoU {sc:.4f})")
        r = refine(mesh, vis, mask, R, t, log)
        if r is not None:
            results.append((r[2]["inliers"] / max(r[2]["matches"], 1) * r[2]["inliers"], sign, sc, r))
    if not results:
        log("  FAILED: no face could be registered")
        (outdir / f"{fid}_registration.log").write_text("\n".join(lines) + "\n")
        return None
    results.sort(key=lambda r: -r[0])
    _, sign, sc, (R, t, info, (ren, rmask, box)) = results[0]
    if len(results) > 1:
        o = results[1][3][2]
        log(f"  chose face {sign:+d} ({info['inliers']} inliers, residual {info['residual_median_px']:.2f} px, "
            f"IoU {info['silhouette_iou']:.4f}); other face: {o['inliers']} inliers, residual "
            f"{o['residual_median_px']:.2f} px, IoU {o['silhouette_iou']:.4f}")
    C = -R.T @ t
    depth = (mesh.c @ R.T + t)[2]
    log(f"  camera centre (mesh frame, mm) {np.round(C, 1).tolist()}; distance to fragment centroid {depth:.1f} mm; "
        f"scale at fragment {F_PX / depth:.3f} px/mm")
    overlay(vis, mask, ren, rmask, box, outdir / "qa" / f"{fid}_overlay.jpg")

    ir = load_ir_raw(folder)
    band = band_offset(vis, ir, mask, log)
    ir8, (lo, hi) = ir_tone(ir, mask)
    log(f"  IR#17 tone: raw counts {lo:.0f}..{hi:.0f} stretched to 0..255, gamma 1.6")
    refine_ply = next(p for p in [WORK / mvs / "scene_dense_refine.ply", WORK / mvs / "scene_dense_refine-rl2.ply"] if p.exists())
    frac = mesh_views(mesh, str(refine_ply), R, t, ir8, mask, outdir / "mesh_views_ir" / f"{fid}_mesh_views.png")
    w2, h2 = face_ortho(mesh, R, t, ir8, mask, outdir / "face_ir" / f"{fid}_face_ir.png")
    log(f"  wrote mesh_views_ir/{fid}_mesh_views.png ({frac:.1%} of the surface carries IR) and "
        f"face_ir/{fid}_face_ir.png ({w2} x {h2} px at 20 px/mm)")
    pose = dict(id=fid, multispectral_folder=folder, mesh=str(WORK / mvs / tex_name), face_sign=int(sign),
                convention="x_cam = R @ X_mesh + t; +z forward, x right, y down; pixel = K @ x_cam / z; no distortion",
                K=K.tolist(), image_size=[W_IMG, H_IMG], R=R.tolist(), t=t.tolist(), camera_centre=C.tolist(),
                distance_mm=float(depth), px_per_mm_at_fragment=float(F_PX / depth), quality=info, band_check=band,
                ir_band=IR_BAND, ir_stretch_raw_counts=[lo, hi])
    (outdir / "poses" / f"{fid}_pose.json").write_text(json.dumps(pose, indent=1))
    (outdir / "logs" / f"{fid}_registration.log").write_text("\n".join(lines) + "\n")
    return pose


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("ids", nargs="+", choices=list(FRAGMENTS) + ["all"])
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--work", required=True, type=Path, help="photogrammetry work folder (holds the meshes)")
    ap.add_argument("--out", type=Path, help="output folder (default MSI/registration)")
    args = ap.parse_args()
    global MSI, WORK
    MSI, WORK = args.msi.resolve(), args.work.resolve()
    outdir = args.out or MSI / "registration"
    for d in ("qa", "mesh_views_ir", "face_ir", "poses", "logs"):
        (outdir / d).mkdir(parents=True, exist_ok=True)
    ids = list(FRAGMENTS) if "all" in args.ids else args.ids
    for fid in ids:
        run(fid, outdir)


if __name__ == "__main__":
    main()
