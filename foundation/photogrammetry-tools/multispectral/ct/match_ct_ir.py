"""Refine the multispectral camera's pose in the CT frame by matching a CT render to multispectral frames.

Reads OUT/ct/render/<id>_ct_view_<tag>.npz (render_ct_view.py) and writes, under OUT/ct,

  ct_poses/<id>_ct_pose_<out-tag>.json   camera in the CT frame, x_cam = R @ X_ct_mm + t
  ct_poses/<id>_matches_<out-tag>.npz    the patch matches and their residuals
  qa/<id>_matches_<out-tag>.jpg          IR, CT render, and the match displacements

--method outline   fits the CT outline to the multispectral outline (coarse: the CT rim carries film).
--method patches   matches patches of the render to three frames and fits the camera to them.

Needs rawpy, opencv, scipy; imports ../register_ir.py.
"""
import argparse, json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import cv2
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import register_ir as R          # noqa: E402
import ct_channels as C          # noqa: E402

REG = None   # set from --out: register_ir.py's output folder
# A patch of the render is compared with the same patch of four frames (1050 nm raw, 730, 530 and 365 nm:
# ink is strong in the first and all but absent in the third) by two measures:
#   R2: how much of the frame's local contrast a linear mix of a set of channels explains (the mix is
#       free per patch and frame, so no sign or weight is assumed);
#   MI: mutual information (joint histogram, MI_BINS equal-count bins) of each of a set of channels with
#       the frame;
# each for two sets of channels: the surface's shape, and the CT value in layers under a smoothed surface
# (the fibre weave, which is all a flat face has).  The four maps are each scaled and added.
# A fifth map is the correlation, with its sign, of the frame with the surface shaded as the frames are
# lit (from +x, from -x, or both: weights not negative).  It has one peak and no mirror-image lobe.
# Plain correlation of relief with the frames locks one fibre period (6 to 8 px) off on flat faces; these
# do not.
SETS = ((("relief", "pit9", "facing", "skin", "under", "gx", "gy"), ("relief", "pit9", "skin")),
        (("layer00", "layer03", "layer06", "layer09", "layer15", "layer24"), ("layer00", "layer03", "layer09")))
MI_BINS = 12
CLEAR = 7.5                                           # a patch whose summed map peaks this high has a clear peak
MS_BANDS = (None, "MB730IR_012", "MB530GN_005", "HP365UV_014")      # None: the 1050 nm raw frame


def load_frames(folder, box):
    x0, y0, x1, y1 = box
    return [R.load_ir_raw(folder)[y0:y1, x0:x1].astype(np.float32)] + [
        cv2.imread(str(R.msi_path(folder, b)), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1].astype(np.float32)
        for b in MS_BANDS[1:]]


def _quant(v):
    return np.searchsorted(np.quantile(v, np.linspace(0, 1, MI_BINS + 1)[1:-1]), v).astype(np.int32)


def _mi_map(a_img, b_img, cy, cx, h, rad, valid):
    """Mutual information of patch a (valid pixels, every second one each way) with b at each shift."""
    v = np.zeros((2 * h, 2 * h), bool)
    v[::2, ::2] = valid[cy - h:cy + h:2, cx - h:cx + h:2]
    ys, xs = np.nonzero(v)
    a = _quant(a_img[cy - h:cy + h, cx - h:cx + h][v]) * MI_BINS
    win = b_img[cy - h - rad:cy + h + rad, cx - h - rad:cx + h + rad]
    qb = _quant(win.ravel()).reshape(win.shape)
    out = np.zeros((2 * rad + 1, 2 * rad + 1), np.float32)
    for j in range(2 * rad + 1):
        for i in range(2 * rad + 1):
            p = np.bincount(a + qb[ys + j, xs + i], minlength=MI_BINS * MI_BINS).reshape(MI_BINS, MI_BINS) / len(a)
            nz = p > 0
            out[j, i] = (p[nz] * np.log(p[nz] / (p.sum(1, keepdims=True) @ p.sum(0, keepdims=True))[nz])).sum()
    return out


_G = {}


def _mi_patch(c):
    """Worker (numpy only: OpenCV does not survive a fork): one summed MI map per channel set."""
    cx, cy = c
    return [sum(_mi_map(_G["ch"][k], f, cy, cx, _G["h"], _G["rad"], _G["valid"]) for f in _G["fl"] for k in mic)
            for _, mic in SETS]


def _r2_patch(c):
    cx, cy = c
    cn, rad, h = _G["cn"], _G["rad"], _G["h"]
    sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    wl = (slice(cy - h - rad, cy + h + rad), slice(cx - h - rad, cx + h + rad))
    out = []
    for lin, _ in SETS:
        Si = np.linalg.inv(np.corrcoef(np.stack([cn[k][sl].ravel() for k in lin])) + 0.05 * np.eye(len(lin)))
        r2 = 0
        for f in _G["fl"]:
            n = np.stack([cv2.matchTemplate(f[wl], cn[k][sl], cv2.TM_CCOEFF_NORMED) for k in lin], -1)
            r2 = r2 + np.einsum("hwk,kl,hwl->hw", n, Si, n)
        out.append(r2)
    a, b = cn["shade_r"][sl], cn["shade_l"][sl]
    rho = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    sh = 0
    for f in _G["fl"]:
        ca, cb = (cv2.matchTemplate(f[wl], t, cv2.TM_CCOEFF_NORMED) for t in (a, b))
        wa, wb = ca - rho * cb, cb - rho * ca                 # signs of the least-squares weights
        both = np.sqrt(np.maximum((ca * ca - 2 * rho * ca * cb + cb * cb) / max(1 - rho * rho, 1e-3), 0))
        sh = sh + np.where((wa >= 0) & (wb >= 0), both, np.maximum(np.maximum(ca, cb), 0))
    out.append(sh)
    return out


def match(channels, frames, valid, radius, patch, step, workers=8):
    """Grid of patches of the render: for each, the score of every shift within `radius` of where the
    render puts it in the frames (the R2 and MI maps of each channel set and the shading map, each scaled
    to median 0 and 90th percentile 1, added).
    Returns patch centres (x, y) in crop coordinates and the maps (n, 2 radius + 1, 2 radius + 1)."""
    h = patch // 2
    H, W = valid.shape
    ch = {k: np.nan_to_num(channels[k], nan=float(np.nanmedian(channels[k]))).astype(np.float32)
          for k in {k for lin, mic in SETS for k in lin + mic} | {"shade_r", "shade_l"}}
    _G.update(ch=ch, cn={k: R.local_norm(v).astype(np.float32) for k, v in ch.items()},
              fl=[R.local_norm(f).astype(np.float32) for f in frames], valid=valid, rad=radius, h=h)
    centres = [(cx, cy) for cy in range(h + radius, H - h - radius, step) for cx in range(h + radius, W - h - radius, step)
               if valid[cy, cx] and valid[cy - h:cy + h, cx - h:cx + h].mean() >= 0.9]
    with get_context("fork").Pool(workers) as pool:
        mis = pool.map_async(_mi_patch, centres, chunksize=4)
        r2s = [_r2_patch(c) for c in centres]
        mis = mis.get()

    def z(a):
        return (a - np.median(a)) / (np.percentile(a, 90) - np.median(a) + 1e-9)
    maps = np.array([sum(z(m) for m in a + b) for a, b in zip(r2s, mis)], np.float32).reshape(-1, 2 * radius + 1, 2 * radius + 1)
    return np.array(centres, float).reshape(-1, 2), maps


class Votes:
    """The camera pose that the patches' score maps favour together.  A patch on a flat written face
    fixes the position across the fibre lines and not along them, and its best single shift is arbitrary
    along them; summing every patch's whole map at the shift a pose gives it uses what each one knows.

    The pose is the starting one moved by p = (shift x, shift y, growth, roll, tilt x, tilt y): shifts in
    px; growth and roll as px at the fragment's edge; tilts in degrees about the fragment's centre."""

    def __init__(self, X, uv0, maps, K, Rm, tm):
        self.X, self.uv0, self.K, self.Rm, self.tm = X, uv0, K, Rm, tm
        self.rad = maps.shape[1] // 2
        g = np.arange(-self.rad, self.rad + 1)
        self.maps = maps
        self.spl = [RectBivariateSpline(g, g, cv2.GaussianBlur(m, (0, 0), 0.7)) for m in maps]
        cam = X @ Rm.T + tm
        self.xc = cam.mean(0)
        self.Z = float(self.xc[2])
        self.ext = 0.5 * float(np.ptp(uv0, 0).max())

    def pose(self, p):
        """Roll, growth (the camera moved along the ray to the fragment's centre) and tilt all leave the
        centre's image where it is; the shift then moves it."""
        p = np.concatenate([p, np.zeros(6 - len(p))])
        f, Z, xc = self.K[0, 0], self.Z, self.xc
        th = p[3] / self.ext
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        Rn = Rz @ cv2.Rodrigues(np.radians([p[4], p[5], 0.0]))[0]
        return Rn @ self.Rm, Rn @ (self.tm - xc) + xc * (1 - p[2] / self.ext) + [p[0] * Z / f, p[1] * Z / f, 0.0]

    def shifts(self, p):
        return R.project(self.X, *self.pose(p))[0] - self.uv0

    def each(self, p):
        d = self.shifts(p)
        inside = np.abs(d).max(1) <= self.rad
        return np.array([s.ev(y, x).item() if i else 0.0 for s, (x, y), i in zip(self.spl, d, inside)])

    def score(self, p):
        return float(self.each(p).sum())

    def fit(self, n):
        """Best p over n parameters (4: in-plane and depth; 6: with tilt)."""
        tot = self.maps.sum(0)
        py, px = np.unravel_index(np.argmax(tot), tot.shape)
        best = None
        for gr in (-4, -2, 0, 2, 4):                       # several starts: the score has local maxima
            for ro in (-2, 0, 2):
                p0 = np.zeros(n)
                p0[:4] = [px - self.rad, py - self.rad, gr, ro]
                o = minimize(lambda p: -self.score(p), p0, method="Powell", options={"xtol": 0.02, "ftol": 1e-6})
                if best is None or o.fun < best.fun:
                    best = o
        return best.x, -best.fun

    def local(self, p):
        """For each patch: its score at the pose, its best score, and the offset (px) from the pose's
        shift to the local maximum next to it (NaN if that is on the border)."""
        d = self.shifts(p)
        at = self.each(p)
        off = np.full((len(d), 2), np.nan)
        for k, (m, (x, y)) in enumerate(zip(self.maps, d)):
            m = cv2.GaussianBlur(m, (0, 0), 0.7)
            i, j = int(round(y)) + self.rad, int(round(x)) + self.rad
            if not (0 <= i <= 2 * self.rad and 0 <= j <= 2 * self.rad):
                continue
            for _ in range(2 * self.rad):
                w = m[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
                a, b = np.unravel_index(np.argmax(w), w.shape)
                ni, nj = max(i - 1, 0) + a, max(j - 1, 0) + b
                if (ni, nj) == (i, j):
                    break
                i, j = ni, nj
            if 0 < i < 2 * self.rad and 0 < j < 2 * self.rad:
                sx = 0.5 * (m[i, j - 1] - m[i, j + 1]) / (m[i, j - 1] - 2 * m[i, j] + m[i, j + 1] - 1e-9)
                sy = 0.5 * (m[i - 1, j] - m[i + 1, j]) / (m[i - 1, j] - 2 * m[i, j] + m[i + 1, j] - 1e-9)
                off[k] = [j + sx - self.rad - x, i + sy - self.rad - y]
        return at, self.maps.reshape(len(d), -1).max(1), off


def outline_setup(cmask, xyz, fmask):
    """The CT outline as 3D points (taken a few pixels inside the mask, with the pixel offset back out to
    the outline) and the signed distance (px, positive inside) to the multispectral fragment outline."""
    m = cmask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    f = fmask.astype(np.uint8)
    sd = (cv2.distanceTransform(f, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - f, cv2.DIST_L2, 5)).astype(np.float32)
    sd = cv2.GaussianBlur(sd, (0, 0), 1.0)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=len)[:, 0, :]
    inner = cv2.erode(m, np.ones((7, 7), np.uint8)) & np.isfinite(xyz).all(2)
    _, idx = cv2.distanceTransformWithLabels(1 - inner, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    iy, ix = np.nonzero(inner)
    order = np.zeros(idx.max() + 1, int)
    order[idx[iy, ix]] = np.arange(len(iy))
    j = order[idx[c[:, 1], c[:, 0]]]
    return xyz[iy[j], ix[j]], (c - np.stack([ix[j], iy[j]], 1)).astype(float), sd


def outline_dist(setup, box, Rm, tm, grad=False):
    Xin, off, sd = setup
    uv = R.project(Xin, Rm, tm)[0] - box[:2] + off
    mx, my = uv[:, 0:1].astype(np.float32), uv[:, 1:2].astype(np.float32)
    v = cv2.remap(sd, mx, my, cv2.INTER_LINEAR)[:, 0]
    if not grad:
        return v
    g = np.stack([cv2.remap(cv2.Sobel(sd, cv2.CV_32F, 1, 0, ksize=3) / 8, mx, my, cv2.INTER_LINEAR)[:, 0],
                  cv2.remap(cv2.Sobel(sd, cv2.CV_32F, 0, 1, ksize=3) / 8, mx, my, cv2.INTER_LINEAR)[:, 0]], 1)
    return v, uv, g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)


def in_plane(src, dst, K, Rm, tm, Z):
    """Camera moved within the image plane (shift, and rotation about the optical axis) so that image
    points src (full-frame px) go to dst in the least-squares sense."""
    pp = np.array([K[0, 2], K[1, 2]])
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - cd).T @ (src - cs))
    Rt = U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    shift = Rt @ (pp - cs) + cd - pp                    # p' = Rt (p - pp) + pp + shift
    Rz = np.eye(3)
    Rz[:2, :2] = Rt
    return Rz @ Rm, Rz @ tm + np.array([shift[0] * Z / K[0, 0], shift[1] * Z / K[1, 1], 0.0])


def outline_fit(setup, box, K, Rm, tm, iters=20):
    """Move the camera in the image plane only (shift and rotation about the optical axis) so that the CT
    outline falls on the multispectral outline.  Outline points far off (film left on the CT, flakes) are
    left out."""
    Z = float((setup[0] @ Rm.T + tm)[:, 2].mean())
    for _ in range(iters):
        v, uv, g = outline_dist(setup, box, Rm, tm, grad=True)
        keep = np.abs(v) <= max(2.0, np.percentile(np.abs(v), 70))
        src = uv[keep] + box[:2]
        dst = src - (v[keep, None] * g[keep])           # nearest point of the multispectral outline
        Rm, tm = in_plane(src, dst, K, Rm, tm, Z)
    return Rm, tm


def draw(ir8, ct8, P, D, keep, out, scale=8):
    vis = np.hstack([cv2.cvtColor(ir8, cv2.COLOR_GRAY2BGR), cv2.cvtColor(ct8, cv2.COLOR_GRAY2BGR)])
    arrows = cv2.cvtColor(ir8, cv2.COLOR_GRAY2BGR) // 2
    for p, d, k in zip(P, D, keep):
        a = (int(p[0]), int(p[1]))
        bpt = (int(round(p[0] + scale * d[0])), int(round(p[1] + scale * d[1])))
        cv2.arrowedLine(arrows, a, bpt, (0, 255, 0) if k else (0, 0, 255), 1, cv2.LINE_AA, tipLength=0.3)
    cv2.imwrite(str(out), np.hstack([vis, arrows]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(fid, tag, out_tag, method, radius, patch, step, full=False, log=print):
    folder = R.FRAGMENTS[fid][0]
    r = C.load(REG / "ct" / "render" / f"{fid}_ct_view_{tag}.npz")
    x0, y0, x1, y1 = r["box"]
    box_f = np.array(r["box"], float)
    K, Rc, tc = r["K"], r["Rc"], r["tc"]
    R.K = K
    fmask = R.segment_fragment(R.load_vis(folder))[y0:y1, x0:x1].astype(bool)
    frames = load_frames(folder, r["box"])
    cmask = r["mask"]
    iou = (cmask & fmask).sum() / (cmask | fmask).sum()
    setup = outline_setup(cmask, r["xyz"], fmask)
    Xall = r["xyz"][cmask][::200]
    Zc = float((Xall @ Rc.T + tc)[:, 2].mean())
    q = {"silhouette_iou_before": float(iou)}
    P = D = np.zeros((0, 2))
    keep = np.zeros(0, bool)
    resid = np.zeros((0, 2))
    if method == "outline":
        R2, t2 = outline_fit(setup, box_f, K, Rc, tc)
        used = "outline"
        log(f"{fid} [{tag}]: silhouette IoU {iou:.4f}; outline fit")
    else:
        P, maps = match(r["channels"], frames, cmask & fmask, radius, patch, step)
        X = r["xyz"][P[:, 1].astype(int), P[:, 0].astype(int)]
        fin = np.isfinite(X).all(1)
        P, maps, X = P[fin], maps[fin], X[fin]
        n = len(P)
        log(f"{fid} [{tag}]: silhouette IoU {iou:.4f}; {n} patches (patch {patch}, step {step})")
        R2, t2, used = Rc, tc, "unchanged"
        D = np.zeros((n, 2))
        keep = np.zeros(n, bool)
        resid = np.full((n, 2), np.nan)
        if n >= 12:
            V = Votes(X, P + [x0, y0], maps, K, Rc, tc)
            p4, s4 = V.fit(4)
            o6 = minimize(lambda p: -V.score(p), np.concatenate([p4, [0, 0]]), method="Powell", options={"xtol": 0.02, "ftol": 1e-6})
            p6, s6 = o6.x, -o6.fun
            s0 = V.score(np.zeros(4))
            log(f"  summed patch score: as rendered {s0:.0f}; best in-plane-and-depth move {s4:.0f} at shift ({p4[0]:+.2f},{p4[1]:+.2f}) px, "
                f"growth {p4[2]:+.2f} px and roll {p4[3]:+.2f} px at the edge ({V.ext:.0f} px out); with tilt {s6:.0f} "
                f"(tilt {p6[4]:+.2f}, {p6[5]:+.2f} deg)")
            for nm, pp in (("in-plane and depth", p4), ("with tilt", p6)):
                at, top, off = V.local(pp)
                kk = (at >= 0.5 * top) & (top >= CLEAR) & np.isfinite(off).all(1)
                log(f"    {nm}: {kk.sum()} on their peak, offset rms {np.sqrt((off[kk] ** 2).sum(1).mean()):.2f} px")
            pbest = p6 if (full and s6 >= 1.03 * s4) else p4
            used = "patches, full pose" if len(pbest) == 6 else "patches, in-plane and depth"
            R2, t2 = V.pose(pbest)
            at, top, off = V.local(pbest)
            D = V.shifts(pbest)
            keep = (at >= 0.5 * top) & (top >= CLEAR)       # the pose sits on this patch's main peak, and it has one
            resid = off
            good = keep & np.isfinite(off).all(1)
            cx, cy = np.median(P, 0)
            quarters = {}
            for name, m in (("top-left", (P[:, 0] < cx) & (P[:, 1] < cy)), ("top-right", (P[:, 0] >= cx) & (P[:, 1] < cy)),
                            ("bottom-left", (P[:, 0] < cx) & (P[:, 1] >= cy)), ("bottom-right", (P[:, 0] >= cx) & (P[:, 1] >= cy))):
                quarters[name] = [float(v) for v in np.median(off[m & good], 0)] if (m & good).sum() >= 3 else None
            rms = float(np.sqrt((off[good] ** 2).sum(1).mean())) if good.any() else None
            q.update(patches=int(n), patches_with_a_clear_peak=int((top >= CLEAR).sum()), patches_on_their_peak=int(keep.sum()),
                     offset_to_local_peak_rms_px=rms, quarter_offset_median_px=quarters,
                     score_as_rendered=s0, score_in_plane_and_depth=s4, score_with_tilt=s6,
                     move_px={"shift": [float(p4[0]), float(p4[1])], "growth_at_edge": float(p4[2]), "roll_at_edge": float(p4[3]),
                              "edge_px": V.ext}, tilt_deg_if_free=[float(p6[4]), float(p6[5])],
                     depth_ratio=float((Xall @ R2.T + t2)[:, 2].mean() / Zc))
            log(f"  -> {used}; {keep.sum()} of {(top >= CLEAR).sum()} patches with a clear peak sit on it (offset to the peak rms "
                f"{rms if rms is not None else float('nan'):.2f} px); quarter medians " + "; ".join(
                    f"{k} ({v[0]:+.2f},{v[1]:+.2f})" if v else f"{k} -" for k, v in quarters.items())
                + f"; camera distance x {q['depth_ratio']:.5f}")
    move = np.linalg.norm(R.project(Xall, R2, t2)[0] - R.project(Xall, Rc, tc)[0], axis=1)
    log(f"  pose update ({used}) moves the fragment in the image by median {np.median(move):.2f} px, max {move.max():.2f} px")
    sb, sa = [outline_dist(setup, box_f, Rm, tm) for Rm, tm in ((Rc, tc), (R2, t2))]
    sil = {k: {"signed_median_px": float(np.median(v)), "abs_median_px": float(np.median(np.abs(v))),
               "abs_p75_px": float(np.percentile(np.abs(v), 75))} for k, v in (("before", sb), ("after", sa))}
    log("  outline of the CT against the multispectral outline (px): " + "; ".join(
        f"{k}: signed median {v['signed_median_px']:+.2f}, |d| median {v['abs_median_px']:.2f}, p75 {v['abs_p75_px']:.2f}"
        for k, v in sil.items()))
    res = {"id": fid, "from_render": tag, "convention": "x_cam = R @ X_ct_mm + t; pixel = K @ x_cam / z",
           "K": K.tolist(), "R": R2.tolist(), "t": t2.tolist(), "method": used,
           "quality": {**q, "outline": sil, "image_shift_median_px": float(np.median(move)),
                       "image_shift_max_px": float(move.max())}}
    (REG / "ct" / "ct_poses").mkdir(parents=True, exist_ok=True)
    (REG / "ct" / "qa").mkdir(exist_ok=True)
    (REG / "ct" / "ct_poses" / f"{fid}_ct_pose_{out_tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(REG / "ct" / "ct_poses" / f"{fid}_matches_{out_tag}.npz", P=P + [x0, y0], D=D, keep=keep, resid=resid,
             maps=maps if method == "patches" else np.zeros((0, 1, 1)))
    ct8 = C.to8(r["channels"]["relief"])
    draw(C.to8(frames[0]), ct8, P, D, keep, REG / "ct" / "qa" / f"{fid}_matches_{out_tag}.jpg")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    ap.add_argument("--tag", default="hull", help="render to read")
    ap.add_argument("--out-tag", default="r1")
    ap.add_argument("--method", choices=("outline", "patches"), default="patches")
    ap.add_argument("--radius", type=int, default=10, help="patch search radius, px")
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--step", type=int, default=32)
    ap.add_argument("--full", action="store_true", help="let the tilt move too, if that raises the score by 3%%")
    a = ap.parse_args()
    global REG
    R.MSI = a.msi
    REG = a.out or a.msi / "registration"
    ids = list(R.FRAGMENTS) if a.ids == ["all"] else a.ids
    for fid in ids:
        run(fid, a.tag, a.out_tag, a.method, a.radius, a.patch, a.step, a.full)


if __name__ == "__main__":
    main()
