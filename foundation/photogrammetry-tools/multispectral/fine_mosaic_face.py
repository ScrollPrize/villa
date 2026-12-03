#!/usr/bin/env python
"""
Which part of the IR-imaged face each column of the fine mosaic captures (after fine_mosaic_roi.py).

One sheet per fragment and cuboid, from OUT/fine_mosaic_roi/<id>[_box<n>]_fine_mosaic_<name>.json:
  * the IR face seen square-on along the case's y axis (so x runs across and z up), each pixel of the face
    within the columns' z range tinted by the column that holds it. Where columns overlap the pixel goes to
    the one it is deepest inside (farthest from the wall); surface in no column is hatched red; surface
    outside the z range is washed out. The pink line is the outline of the important (marked) surface.
  * directly below, at the same scale and with x aligned: the columns from above in the same colours, the
    sample's cross-section in the z range, and the face's surface as coloured dots, so each strip of the
    face sits above the disc that captures it.
  * one strip per column: all of the face inside that column (including what it shares with neighbours).

Usage:
    fine_mosaic_face.py ID [ID ...] --msi DIR [--out DIR] [--name roi95]

--msi and --out (default MSI/registration) are as for fine_mosaic_roi.py. --name is the end of that script's
output name: roi<target%>, after the coarse plan's tag where it was given one (e.g. 99pct_roi95).

Writes OUT/fine_mosaic_roi/<id>[_box<n>]_fine_mosaic_<name>_face.png and .txt (areas per column).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register_ir as ri  # noqa: E402
import render_case_ir as rc  # noqa: E402
from fine_mosaic_roi import material_in_slab  # noqa: E402

PX = 50.0        # px per mm, face and plan panels
STRIP_PX = 44.0  # px per mm, the per-column strips
PALETTE = [(0, 130, 200), (245, 130, 48), (60, 180, 75), (145, 30, 180), (240, 200, 0), (0, 160, 160), (240, 50, 230),
           (150, 100, 40), (120, 200, 20), (70, 100, 240), (255, 140, 170), (0, 110, 60), (170, 150, 255), (128, 128, 0),
           (255, 190, 120), (0, 0, 128), (110, 210, 230), (128, 0, 60), (190, 190, 60), (90, 60, 160)]
C_MISS = (225, 30, 30)
C_PINK = (235, 0, 140)
F = cv2.FONT_HERSHEY_SIMPLEX


def put(img, s, org, colour=(0, 0, 0), scale=0.8, thick=2, halo=True):
    org = (int(round(org[0])), int(round(org[1])))
    if halo:
        cv2.putText(img, s, org, F, scale, (255, 255, 255), thick + 7, cv2.LINE_AA)
    cv2.putText(img, s, org, F, scale, colour, thick, cv2.LINE_AA)


def centred(img, s, c, colour, scale, thick):
    (tw, th), _ = cv2.getTextSize(s, F, scale, thick)
    put(img, s, (c[0] - tw / 2, c[1] + th / 2), colour, scale, thick)


def run(fid, name, outdir):
    """Every cuboid's result for this fragment."""
    folder = outdir / "fine_mosaic_roi"
    found = sorted(p for p in folder.glob(f"{fid}*_fine_mosaic_{name}.json")
                   if re.fullmatch(rf"{fid}(_box\d+)?_fine_mosaic_{re.escape(name)}", p.stem))
    if not found:
        raise SystemExit(f"{folder}/{fid}_fine_mosaic_{name}.json is missing: run fine_mosaic_roi.py for {fid} first")
    for path in found:
        run_one(fid, path, outdir)


def run_one(fid, path, outdir):
    fine = json.loads(path.read_text())
    name = path.stem.split("_fine_mosaic_", 1)[1]
    box_no = path.stem.split("_fine_mosaic_", 1)[0][len(fid):].replace("_", " ")     # "" or " box<n>"
    r = fine["lattice"]["diameter_mm"] / 2
    box = fine["cuboid_case_frame_mm"]
    lo = np.array([box[a][0] for a in "xyz"])
    hi = np.array([box[a][1] for a in "xyz"])
    cols = fine["column_list"]
    nos = [c["no"] for c in cols]
    C = np.array([[c["x_case_mm"], c["y_case_mm"]] for c in cols])
    colour = np.array([PALETTE[i % len(PALETTE)] for i in range(len(cols))], np.float32)
    origin = np.array(fine["mosaic_origin_in_case_frame_mm"])

    pose = json.loads((outdir / "poses" / f"{fid}_pose.json").read_text())
    cp = json.loads((outdir / "case_poses" / f"{fid}_case_pose.json").read_text())
    s, R, t = cp["scale"], np.array(cp["R"]), np.array(cp["t"])
    mesh = ri.TexturedMesh(pose["mesh"])
    Vc = s * mesh.V @ R.T + t
    pose_R, pose_t = np.array(pose["R"]), np.array(pose["t"])
    folder = pose["multispectral_folder"]
    mask = ri.segment_fragment(ri.load_vis(folder))
    ir8, _ = ri.ir_tone(ri.load_ir_raw(folder), mask)
    fm = rc.FaceMask(fid, mesh, pose, outdir / "face_ir_masked")

    # the face square-on: looking along -out, out = +-y on the IR camera's side
    C_case = np.array(cp["ir_camera_in_case_frame"]["camera_centre"])
    nrm = R @ mesh.axes[2]
    nrm = nrm * np.sign((C_case - Vc.mean(0)) @ nrm)
    sy = 1.0 if nrm[1] > 0 else -1.0
    out = np.array([0.0, sy, 0.0])
    right = np.array([-sy, 0.0, 0.0])          # cross(right, z) = out
    z = np.array([0.0, 0.0, 1.0])
    cu = C @ right[:2]                           # the columns' centres along the view's horizontal axis
    u0 = min((cu - r).min(), min(lo[0] * right[0], hi[0] * right[0])) - 2.0
    u1 = max((cu + r).max(), max(lo[0] * right[0], hi[0] * right[0])) + 2.0
    view = rc.View("face", right, z, (u0, lo[2] - 3.5), (u1, hi[2] + 3.5), PX)
    rgb, hit, ir, depth = rc.render_fragment(view, mesh, s, R, t, pose_R, pose_t, ir8, mask)
    ys, xs = np.nonzero(hit)
    X = ((view.lo[0] + (xs + 0.5) / PX)[:, None] * right + (view.hi[1] - (ys + 0.5) / PX)[:, None] * z
         + depth[ys, xs][:, None] * out)
    inz = (X[:, 2] >= lo[2]) & (X[:, 2] <= hi[2])
    inbox = inz & (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0])     # in the cuboid (its y range spans the fragment)
    margin = r - np.sqrt(((X[:, None, :2] - C[None]) ** 2).sum(-1))     # (pixels, columns), > 0 inside
    held = (margin >= 0) & inz[:, None]
    owner = np.where(held.any(1), margin.argmax(1), -1)
    seen = ir[ys, xs]
    pink = fm.lookup((X - t) @ R / s)

    def grid(vals, fill):
        g = np.full(hit.shape, fill, np.asarray(vals).dtype)
        g[ys, xs] = vals
        return g

    own = grid(owner, -2)                # -2 off the fragment, -1 in no column or outside z
    inz_g = grid(inz, False)
    inbox_g = grid(inbox, False)
    grey = rgb.astype(np.float32)
    face = np.full(rgb.shape, 255, np.float32)
    off = hit & ~(inbox_g | (own >= 0))
    face[off] = 255 - 0.3 * (255 - grey[off])                                   # outside the z range: washed out
    for j in range(len(cols)):
        m = own == j
        face[m] = grey[m] / 255.0 * (255 * 0.42 + 0.58 * colour[j]) * 1.25
    miss = hit & inbox_g & (own == -1)
    yy, xx = np.nonzero(miss)
    face[miss] = grey[miss] * 0.5 + np.array(C_MISS) * 0.5
    stripe = ((xx + yy) // 7) % 2 == 0
    face[yy[stripe], xx[stripe]] = C_MISS
    face = np.clip(face, 0, 255).astype(np.uint8)
    # borders between the columns' shares, the marked surface's outline, the z range
    lab = own.copy()
    edge = np.zeros(hit.shape, bool)
    edge[:, 1:] |= (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] >= -1) & (lab[:, :-1] >= -1)
    edge[1:] |= (lab[1:] != lab[:-1]) & (lab[1:] >= -1) & (lab[:-1] >= -1)
    face[cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (25, 25, 25)
    cn, _ = cv2.findContours(grid(pink, False).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(face, [c for c in cn if cv2.contourArea(c) > 60], -1, C_PINK, 4, cv2.LINE_AA)
    for zc in (lo[2], hi[2]):
        y = int(round((view.hi[1] - zc) * PX))
        for x in range(0, view.w, 36):
            cv2.line(face, (x, y), (x + 18, y), (60, 60, 60), 2)
    for xc in (lo[0], hi[0]):
        x = int(round((xc * right[0] - u0) * PX))
        for y in range(0, view.h, 36):
            cv2.line(face, (x, y), (x, y + 18), (200, 0, 200), 3)
    for j in range(len(cols)):   # number each share at the middle of its largest piece
        n, cc, st, cen = cv2.connectedComponentsWithStats((own == j).astype(np.uint8))
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[k, cv2.CC_STAT_AREA] > 2500:
                d = cv2.distanceTransform((cc == k).astype(np.uint8), cv2.DIST_L2, 3)
                py, px_ = np.unravel_index(np.argmax(d), d.shape)
                centred(face, str(nos[j]), (px_, py), (0, 0, 0), 1.5, 4)

    # ---- plan, x aligned with the face: horizontal = right, viewer at the bottom
    d0, d1 = (C @ out[:2] - r).min() - 2.0, (C @ out[:2] + r).max() + 2.0
    ph = int(round((d1 - d0) * PX))
    plan = np.full((ph, view.w, 3), 255, np.uint8)

    def pp(xy):
        xy = np.atleast_2d(xy)
        return np.stack([(xy @ right[:2] - u0) * PX, (xy @ out[:2] - d0) * PX], 1)   # larger out = nearer = lower

    cell = 0.05
    gx, gy = np.meshgrid(np.arange(Vc[:, 0].min(), Vc[:, 0].max(), cell), np.arange(Vc[:, 1].min(), Vc[:, 1].max(), cell))
    mat, _, _ = material_in_slab(Vc, mesh.F, gx, gy, lo[2], hi[2])
    q = np.round(pp(np.stack([gx[mat], gy[mat]], 1))).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < view.w) & (q[:, 1] >= 0) & (q[:, 1] < ph)
    sil = np.zeros((ph, view.w), np.uint8)
    sil[q[ok, 1], q[ok, 0]] = 1
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    plan[sil > 0] = (222, 222, 222)
    layer = plan.copy()
    for j, c in enumerate(C):
        cv2.circle(layer, tuple(np.round(pp(c)[0] * 8).astype(int)), int(r * PX * 8), colour[j].tolist(), -1, cv2.LINE_AA, shift=3)
    plan = cv2.addWeighted(layer, 0.22, plan, 0.78, 0)
    use = inz & seen
    q = np.round(pp(X[use, :2])).astype(int)
    ocol = np.where(owner[use, None] >= 0, colour[np.maximum(owner[use], 0)] * 0.8,
                    np.where(inbox[use, None], np.array(C_MISS, np.float32), np.float32(150)))
    ok = (q[:, 0] >= 1) & (q[:, 0] < view.w - 1) & (q[:, 1] >= 1) & (q[:, 1] < ph - 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            plan[q[ok, 1] + dy, q[ok, 0] + dx] = ocol[ok]
    for j, c in enumerate(C):
        p = pp(c)[0]
        cv2.circle(plan, tuple(np.round(p * 8).astype(int)), int(r * PX * 8), (colour[j] * 0.85).tolist(), 4, cv2.LINE_AA, shift=3)
    for j, c in enumerate(C):
        centred(plan, str(nos[j]), pp(c)[0] - (0, r * PX * 0.55 * (1 if j % 1 == 0 else 1)), (0, 0, 0), 1.2, 3)
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    rp = pp(rect)
    for a, b in zip(rp, np.roll(rp, -1, 0)):
        n = max(int(np.linalg.norm(b - a) / 30), 1)
        for i in range(0, n, 2):
            cv2.line(plan, tuple(np.round(a + (b - a) * i / n).astype(int)), tuple(np.round(a + (b - a) * (i + 1) / n).astype(int)),
                     (200, 0, 200), 3, cv2.LINE_AA)
    m = pp(origin)[0]
    cv2.drawMarker(plan, tuple(np.round(m).astype(int)), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 34, 4, cv2.LINE_AA)

    # ---- frame the two panels: titles, x ticks between them, z ticks at the left
    L, T, MID, B = 150, 150, 120, 150
    W = L + view.w + 30
    left = np.full((T + view.h + MID + ph + B, W, 3), 255, np.uint8)
    left[T:T + view.h, L:L + view.w] = face
    left[T + view.h + MID:T + view.h + MID + ph, L:L + view.w] = plan
    for y0, h in ((T, view.h), (T + view.h + MID, ph)):
        cv2.rectangle(left, (L - 1, y0 - 1), (L + view.w, y0 + h), (120, 120, 120), 1)
    side = "+y" if sy > 0 else "-y"
    put(left, f"PHerc. {fid}{box_no}: IR face seen from {side}, coloured by the fine-mosaic column that captures it", (L, 55), scale=1.25, thick=3)
    put(left, f"columns {2 * r:g} mm across, z {lo[2]:g}..{hi[2]:g} mm; ROI cuboid dashed; where columns overlap, the one the surface is deepest inside",
        (L, 105), (70, 70, 70), 0.9, 2)
    for xv in np.arange(np.ceil(min(u0 * right[0], u1 * right[0]) / 5) * 5, max(u0 * right[0], u1 * right[0]), 5):
        px_ = L + (xv * right[0] - u0) * PX
        cv2.line(left, (int(px_), T + view.h), (int(px_), T + view.h + 14), (0, 0, 0), 2)
        cv2.line(left, (int(px_), T + view.h + MID - 14), (int(px_), T + view.h + MID), (0, 0, 0), 2)
        centred(left, f"{xv:g}", (px_, T + view.h + 42), (0, 0, 0), 0.85, 2)
    put(left, "x, mm (case frame)", (L + view.w - 290, T + view.h + 92), (0, 0, 0), 0.85, 2)
    for zv in np.arange(np.ceil(view.lo[1] / 5) * 5, view.hi[1], 5):
        py = T + (view.hi[1] - zv) * PX
        cv2.line(left, (L - 14, int(py)), (L, int(py)), (0, 0, 0), 2)
        put(left, f"{zv:g}", (L - 78, py + 10), (0, 0, 0), 0.85, 2)
    put(left, "z, mm", (20, T - 14), (0, 0, 0), 0.85, 2)
    for yv in np.arange(np.ceil(min(d0 * sy, d1 * sy) / 5) * 5, max(d0 * sy, d1 * sy), 5):
        py = T + view.h + MID + (yv * sy - d0) * PX
        cv2.line(left, (L - 14, int(py)), (L, int(py)), (0, 0, 0), 2)
        put(left, f"{yv:g}", (L - 78, py + 10), (0, 0, 0), 0.85, 2)
    put(left, "y, mm", (20, T + view.h + MID - 14), (0, 0, 0), 0.85, 2)
    yb = T + view.h + MID + ph
    put(left, f"from above (+z), same x scale: columns, sample's cross-section in the z range (grey), IR face (dots, coloured as above), "
              f"ROI cuboid (dashed), mosaic origin (x)", (L, yb + 45), (70, 70, 70), 0.8, 2)
    put(left, f"the viewer of the face is at the bottom of this panel, looking up the page", (L, yb + 85), (70, 70, 70), 0.8, 2)
    cv2.line(left, (L + view.w - 60 - int(5 * PX), yb + 110), (L + view.w - 60, yb + 110), (0, 0, 0), 5)
    put(left, "5 mm", (L + view.w - 60 - int(5 * PX) - 95, yb + 120), (0, 0, 0), 0.85, 2)

    # ---- one strip per column: everything of the face inside it
    area = lambda m: float(m.sum()) / PX ** 2      # face-on mm2
    stats, strips = [], []
    k = STRIP_PX / PX
    sw, sh = int(round(2 * r * STRIP_PX)), int(round((hi[2] - lo[2]) * STRIP_PX))
    y_top = int(round((view.hi[1] - hi[2]) * PX))
    for j in range(len(cols)):
        hg, og = grid(held[:, j], False), own == j
        stats.append(dict(no=nos[j], ir_mm2=area(held[:, j] & seen), owned_mm2=area((owner == j) & seen),
                          marked_mm2=area(held[:, j] & pink), any_surface_mm2=area(held[:, j])))
        im = np.full(rgb.shape, 255, np.float32)
        im[hit] = 255 - 0.16 * (255 - grey[hit])
        im[hg] = grey[hg]
        x_l = int(round((cu[j] - r - u0) * PX))
        crop = np.full((int(round((hi[2] - lo[2]) * PX)), int(round(2 * r * PX)), 3), 255, np.float32)
        xa, xb = max(x_l, 0), min(x_l + crop.shape[1], view.w)
        crop[:, xa - x_l:xb - x_l] = im[y_top:y_top + crop.shape[0], xa:xb]
        crop = cv2.resize(crop.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA)
        tile = np.full((sh + 150, sw + 20, 3), 255, np.uint8)
        tile[110:110 + sh, 10:10 + sw] = crop
        cj = tuple(int(v) for v in colour[j])
        cv2.rectangle(tile, (7, 107), (12 + sw, 112 + sh), cj, 5)
        cv2.rectangle(tile, (7, 12), (12 + sw, 62), cj, -1)
        centred(tile, f"#{nos[j]}", (10 + sw / 2, 37), (255, 255, 255), 1.2, 3)
        centred(tile, f"{stats[-1]['ir_mm2']:.0f} mm2 of IR face" if stats[-1]["ir_mm2"] >= 0.5 else "no IR face: volume only",
                (10 + sw / 2, 88), (0, 0, 0), 0.72, 2)
        centred(tile, f"x {C[j, 0]:+.1f}, y {C[j, 1]:+.1f}", (10 + sw / 2, 132 + sh), (70, 70, 70), 0.68, 2)
        strips.append((cu[j], tile))
    # in the order they stand across the face (left to right), rows by depth are mixed: sort by u
    order = np.argsort([u for u, _ in strips], kind="stable")
    per_row = int(np.ceil(len(strips) / 2))
    rows_ = [np.concatenate([strips[i][1] for i in order[a:a + per_row]]
                            + [np.full_like(strips[0][1], 255)] * (per_row - len(order[a:a + per_row])), 1)
             for a in range(0, len(strips), per_row)]
    head = np.full((T, rows_[0].shape[1], 3), 255, np.uint8)
    put(head, "each column alone: all of the face inside it (shared parts included), left to right across the face", (10, 55), scale=1.0, thick=2)
    put(head, f"each strip is the column's full width ({2 * r:g} mm) by the z range; the rest of the fragment is faint", (10, 105),
        (70, 70, 70), 0.9, 2)
    anyc = held.any(1)
    tot = dict(face=area(inbox & seen), held=area(inbox & anyc & seen), marked=area(inbox & pink), marked_held=area(inbox & anyc & pink),
               beyond=area(anyc & ~inbox & seen))
    none = [str(q_["no"]) for q_ in stats if q_["ir_mm2"] < 0.5]
    foot = np.full((330, rows_[0].shape[1], 3), 255, np.uint8)
    for i, (c_, s_) in enumerate([
            ((0, 0, 0), f"IR face within the ROI cuboid: {tot['face']:.0f} mm2 face-on, {tot['held']:.0f} mm2 "
                        f"({tot['held'] / max(tot['face'], 1e-9):.1%}) in some column; a further {tot['beyond']:.0f} mm2 captured beyond the cuboid's x range"),
            (C_PINK, f"pink outline: important surface; {tot['marked_held']:.0f} of its {tot['marked']:.0f} mm2 in the cuboid are in some column"),
            (C_MISS, "red hatching: face within the cuboid in no column"),
            ((70, 70, 70), "washed out: outside the cuboid and in no column"),
            ((0, 0, 0), f"columns holding no IR face (enabled for the volume behind it, or for the margin): {', '.join(none) or 'none'}")]):
        put(foot, s_, (10, 45 + 48 * i), c_, 0.9, 2)
    rightp = np.concatenate([head] + rows_ + [foot], 0)
    H = max(left.shape[0], rightp.shape[0])
    pad = lambda a: np.concatenate([a, np.full((H - a.shape[0], a.shape[1], 3), 255, np.uint8)], 0)
    sheet = np.concatenate([pad(left), np.full((H, 40, 3), 255, np.uint8), pad(rightp)], 1)
    dst = path.with_name(path.stem + "_face")
    cv2.imwrite(str(dst) + ".png", sheet[..., ::-1])
    lines = [f"== {fid}{box_no} ({name}): IR face seen from {side}; areas are face-on (projected along y), mm2",
             f"  IR face within the cuboid: {tot['face']:.1f}; in some column: {tot['held']:.1f}; important surface there: "
             f"{tot['marked']:.1f}, in some column: {tot['marked_held']:.1f}; IR face in a column beyond the cuboid's x range: {tot['beyond']:.1f}",
             "  col   IR face in it   of which its own share   important surface in it"]
    lines += [f"  {q_['no']:3d}   {q_['ir_mm2']:10.1f}   {q_['owned_mm2']:18.1f}   {q_['marked_mm2']:18.1f}" for q_ in stats]
    Path(str(dst) + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", str(dst) + ".png", sheet.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("ids", nargs="+", choices=rc.IDS)
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    ap.add_argument("--name", default="roi95", help="which fine_mosaic_roi.py result, e.g. roi95 or 99pct_roi95")
    a = ap.parse_args()
    ri.MSI = a.msi.resolve()
    for fid in a.ids:
        run(fid, a.name, a.out or ri.MSI / "registration")
