#!/usr/bin/env python
"""
xy cross-sections of the case and the fragment at heights up the sample, with the tiles of the coarse mosaic
plan (optimise_mosaic.py) and, with --fine, the columns of a fine mosaic (fine_mosaic_roi.py).

One panel per height, seen from +z (x right, y up): the case's and the fragment's sections, the plan's tiles
and the lattice's other tiles, the important (marked) surface at that height, the mosaic origin and the case
axis. The heights are --fractions (default 0.25 0.5 0.75) of the sample's height as recorded by
photogrammetry (Height (mm) in the scrollcase kit's scroll_summary.csv), measured up from
  * z = 0 of the case frame, the fragment's lowest point (default);
  * the inner face of the lower square end plate, z = -7 mm (--from-base); or
of the span between the two end plates' inner faces (--between-plates). A height that lands on a plate's
face is moved 0.25 mm inside.

With --fine NAME the panels also carry the numbered columns and the cuboid of the fine mosaic result
OUT/fine_mosaic_roi/<id>[_box<n>]_fine_mosaic_<NAME>.json (NAME as for mosaic_face.py, e.g. roi95), and the
heights are fractions of those columns' z range instead. That result must have been made with the same
coarse plan.

Usage:
    mosaic_sections.py ID [ID ...] --cases DIR --out DIR [--plans DIR] [--tag TAG] [--roi FILE]
                                   [--fractions F ...] [--from-base | --between-plates | --fine NAME]

--cases is as for render_case_ir.py and --out is register_ir.py's output folder, after render_case_ir.py has
written case_poses/ to it. --plans is the folder of <id>_mosaic_plan.json (default OUT/mosaic_plan); --tag
names the outputs after that plan, e.g. 99pct. With --roi (render_case_ir.py's file) each cuboid's rectangle
is drawn dashed on the panels whose height is within its z range.

Writes OUT/case_views_ir/<id>_mosaic_sections[_<tag>][_from_base|_between_plates].png, or with --fine
OUT/case_views_ir/<id>[_box<n>]_mosaic_sections_fine_<NAME>.png.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register_ir as ri  # noqa: E402
import render_case_ir as rc  # noqa: E402
from fine_mosaic_roi import C_COL, results  # noqa: E402

PX = 30.0
NUDGE = 0.25    # mm
F = cv2.FONT_HERSHEY_SIMPLEX
C_CASE, C_CASE_EDGE = (205, 212, 222), (90, 100, 115)
C_FRAG, C_FRAG_EDGE = (150, 110, 70), (70, 45, 20)
C_PINK = (235, 0, 140)
X_NOTE = ("x: mosaic origin (centre tile of the pattern)      ringed dot with arrows: case axis, x = y = 0 "
          "(the arrow on the base is at +y)")


def section(tm, z, to_px, h, w):
    """The mesh's section by the plane at height z: (filled mask, segments in px (N,2,2)). Filled by scanline parity
    over the section's segments, so holes stay empty and the segments need not be chained into loops."""
    seg = trimesh.intersections.mesh_plane(tm, [0, 0, 1.0], [0, 0, z])
    mask = np.zeros((h, w), bool)
    if not len(seg):
        return mask, np.zeros((0, 2, 2))
    P = to_px(seg.reshape(-1, 3)[:, :2]).reshape(-1, 2, 2)
    y0, y1 = np.minimum(P[:, 0, 1], P[:, 1, 1]), np.maximum(P[:, 0, 1], P[:, 1, 1])
    rows, xs = [], []
    for (a, b), lo_, hi_ in zip(P, y0, y1):
        r = np.arange(int(np.ceil(lo_ - 0.5)), int(np.ceil(hi_ - 0.5)))       # rows whose centre is in [lo, hi)
        r = r[(r >= 0) & (r < h)]
        if len(r):
            rows.append(r)
            xs.append(a[0] + (r + 0.5 - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
    if rows:
        rows, xs = np.concatenate(rows), np.concatenate(xs)
        order = np.lexsort((xs, rows))
        rows, xs = rows[order], xs[order]
        for r in np.unique(rows):
            x = xs[rows == r]
            for xa, xb in zip(x[0:len(x) - len(x) % 2:2], x[1::2]):
                mask[r, max(int(np.ceil(xa - 0.5)), 0):max(int(np.ceil(xb - 0.5)), 0)] = True
    return mask, P


def put(img, s, org, colour=(0, 0, 0), scale=0.8, thick=2):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, F, scale, (255, 255, 255), thick + 6, cv2.LINE_AA)
    cv2.putText(img, s, org, F, scale, colour, thick, cv2.LINE_AA)


def dashed(img, pts, colour, width, dash=16):
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        n = max(int(np.linalg.norm(b - a) / dash), 1)
        for i in range(0, n, 2):
            cv2.line(img, tuple(np.round(a + (b - a) * i / n).astype(int)), tuple(np.round(a + (b - a) * (i + 1) / n).astype(int)),
                     colour, width, cv2.LINE_AA)


def run(fid, a, outdir, plans, rois):
    """One sheet, or with --fine one per fine mosaic result of this fragment."""
    plan_path = plans / f"{fid}_mosaic_plan.json"
    if not plan_path.exists():
        raise SystemExit(f"{plan_path} is missing: run optimise_mosaic.py for {fid} first")
    with open(rc.CASES / fid / "scroll_summary.csv") as fh:
        height = float(next(csv.DictReader(fh))["Height (mm)"])
    plan = json.loads(plan_path.read_text())
    tiles = np.array(plan["tile_centres_in_case_frame_mm"])[:, :2]
    origin = np.array(plan["mosaic_centre_in_case_frame_mm"])
    r_in, r_out = rc.MOSAIC_RING_MM[0] / 2, rc.MOSAIC_RING_MM[1] / 2
    pose = json.loads((outdir / "poses" / f"{fid}_pose.json").read_text())
    cp = json.loads((outdir / "case_poses" / f"{fid}_case_pose.json").read_text())
    s, R, t = cp["scale"], np.array(cp["R"]), np.array(cp["t"])
    mesh = ri.TexturedMesh(pose["mesh"])
    frag = trimesh.Trimesh(s * mesh.V @ R.T + t, mesh.F, process=False)
    case = trimesh.util.concatenate([trimesh.load(rc.CASES / fid / f"{fid}_{x}.stl") for x in ("left", "right")])
    fm = rc.FaceMask(fid, mesh, pose, outdir / "face_ir_masked")
    Q = s * fm.points @ R.T + t
    # every tile of the lattice near the case, to show the ones not in the plan
    fv = frag.vertices
    lat = np.array([[origin[0] + (i + 0.5 * (row % 2)) * rc.MOSAIC_PITCH_MM[0], origin[1] + row * rc.MOSAIC_PITCH_MM[1]]
                    for row in range(-4, 5) for i in range(-4, 5)])
    lo = np.minimum(fv[:, :2].min(0) - 4, tiles.min(0) - r_out) - 3     # the tiles and the fragment with its lining
    hi = np.maximum(fv[:, :2].max(0) + 4, tiles.max(0) + r_out) + 3
    hi[1] += 5                                                              # room for the panel's title
    w, h = int((hi[0] - lo[0]) * PX), int((hi[1] - lo[1]) * PX)
    to_px = lambda xy: np.stack([(np.atleast_2d(xy)[:, 0] - lo[0]) * PX, (hi[1] - np.atleast_2d(xy)[:, 1]) * PX], 1)
    ip = lambda xy: np.round(to_px(xy) * 8).astype(np.int32)
    n, ar, zc = case.face_normals, case.area_faces, case.triangles_center[:, 2]
    down = (n[:, 2] < -0.999) & (zc > 0)
    zs = np.round(zc[down], 2)
    plate_top = float(max(np.unique(zs), key=lambda v: ar[down][zs == v].sum()))     # inner face of the upper end plate
    for path in results(outdir, fid, a.fine) if a.fine else [None]:
        fine = json.loads(path.read_text()) if path else None
        if fine and not np.allclose(fine["mosaic_origin_in_case_frame_mm"], origin, atol=1e-6):
            raise SystemExit(f"{path}: its mosaic origin is not {plan_path.name}'s: pass the coarse plan it was made with (--plans)")
        boxes = rc.roi_boxes({fid: [fine["cuboid_case_frame_mm"]]} if fine else rois, fid, frag.vertices, lambda msg: None)
        stem = path.stem if path else fid
        name = stem.split("_fine_mosaic_", 1)[1] if fine else ""
        stem = stem.split("_fine_mosaic_", 1)[0]                   # <id>, or <id>_box<n>
        cols = np.array([[c["x_case_mm"], c["y_case_mm"]] for c in fine["column_list"]]) if fine else np.zeros((0, 2))
        nos = [c["no"] for c in fine["column_list"]] if fine else []
        r_col = fine["lattice"]["diameter_mm"] / 2 if fine else 0.0
        cz = fine["column_z_case_frame_mm"] if fine else None
        if fine:
            z_lo, span, what, mode = cz[0], cz[1] - cz[0], f"the fine columns' z range ({cz[0]:g}..{cz[1]:g} mm)", f"_fine_{name}"
        elif a.between_plates:
            z_lo, span, what, mode = rc.BASE_TOP_Z, plate_top - rc.BASE_TOP_Z, f"the {plate_top - rc.BASE_TOP_Z:g} mm between the end plates' inner faces", "_between_plates"
        elif a.from_base:
            z_lo, span, what, mode = rc.BASE_TOP_Z, height, f"the recorded height ({height:g} mm) up from the lower plate's inner face", "_from_base"
        else:
            z_lo, span, what, mode = 0.0, height, f"the recorded height ({height:g} mm) up from z = 0", ""
        panels = []
        for f in a.fractions:
            z = z_lo + f * span
            nudged = ""
            for face, sign, nm in ((rc.BASE_TOP_Z, 1, "lower"), (plate_top, -1, "upper")):   # not in a plate's face: just inside it
                if abs(z - face) < NUDGE:
                    z, nudged = face + sign * NUDGE, f" (moved {NUDGE:g} mm off the {nm} plate's face)"
            img = np.full((h, w, 3), 255, np.uint8)
            for tm, fill, edge, wd in ((case, C_CASE, C_CASE_EDGE, 3), (frag, C_FRAG, C_FRAG_EDGE, 3)):
                m, P = section(tm, z, to_px, h, w)
                has_frag = bool(m.any())            # the fragment is the last of the two
                img[m] = fill
                for q0, q1 in np.round(P * 8).astype(np.int32):
                    cv2.line(img, tuple(q0), tuple(q1), edge, wd, cv2.LINE_AA, shift=3)
            near = Q[np.abs(Q[:, 2] - z) < 0.12, :2]                       # the important surface at this height
            for p in np.round(to_px(near)).astype(int):
                cv2.circle(img, tuple(p), 5, C_PINK, -1)
            for c in lat:
                if np.abs(tiles - c).sum(1).min() > 1e-3 and (c + r_out > lo).all() and (c - r_out < hi).all():
                    cv2.circle(img, tuple(ip(c)[0]), int(r_out * PX * 8), (190, 196, 235), 2, cv2.LINE_AA, shift=3)
            for c in tiles:
                for rr, wd in ((r_out, 5), (r_in, 2)):
                    cv2.circle(img, tuple(ip(c)[0]), int(rr * PX * 8), rc.C_MOSAIC, wd, cv2.LINE_AA, shift=3)
                cv2.circle(img, tuple(np.round(to_px(c)[0]).astype(int)), 5, rc.C_MOSAIC, -1, cv2.LINE_AA)
            for c, no in zip(cols, nos):
                cv2.circle(img, tuple(ip(c)[0]), int(r_col * PX * 8), C_COL, 3, cv2.LINE_AA, shift=3)
                (tw, th), _ = cv2.getTextSize(str(no), F, 0.8, 2)
                put(img, str(no), to_px(c)[0] + (-tw / 2, th / 2), (150, 0, 90), 0.8, 2)
            for b0, b1 in boxes:
                if b0[2] <= z <= b1[2]:
                    dashed(img, to_px(np.array([[b0[0], b0[1]], [b1[0], b0[1]], [b1[0], b1[1]], [b0[0], b1[1]]])), rc.C_BOX, 3)
            cv2.drawMarker(img, tuple(np.round(to_px(origin)[0]).astype(int)), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 26, 3, cv2.LINE_AA)
            o = np.round(to_px([0, 0])[0]).astype(int)
            cv2.circle(img, tuple(o), 9, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(img, tuple(o), 3, (0, 0, 0), -1, cv2.LINE_AA)
            for d, n, col in (((1, 0), "x", rc.C_AXES["x"]), ((0, 1), "y", rc.C_AXES["y"])):
                e = np.round(to_px(np.array(d) * 12.0)[0]).astype(int)
                cv2.arrowedLine(img, tuple(o), tuple(e), col, 3, cv2.LINE_AA, tipLength=0.2)
                put(img, n, e + (6, -6), col, 0.8, 2)
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (150, 150, 150), 1)
            put(img, f"{f:.0%} of {what}", (16, 48), scale=1.2, thick=3)
            put(img, f"z = {z:.2f} mm in the case frame = {z - rc.BASE_TOP_Z:.2f} mm above the lower plate's inner face{nudged}", (16, 92),
                (70, 70, 70), 0.95, 2)
            if not has_frag:
                put(img, "no fragment at this height", (16, 136), C_FRAG_EDGE, 0.95, 2)
            cv2.line(img, (w - 40 - int(10 * PX), h - 30), (w - 40, h - 30), (0, 0, 0), 4)
            put(img, "10 mm", (w - 40 - int(10 * PX) - 100, h - 22), scale=0.8)
            panels.append(img)
        sheet = rc.hstack(panels)
        head = np.full((250, sheet.shape[1], 3), 255, np.uint8)
        mv = plan["move_case_from_centred_mm"]
        put(head, f"PHerc. {fid}: xy cross-sections with the coarse mosaic ({a.tag + ' ' if a.tag else ''}plan: {plan['tiles']} tiles, {plan['coverage']:.1%} of the volume); "
                  f"heights as fractions of {what}; seen from +z; case translation from the mosaic origin ({mv[0]:+.2f}, {mv[1]:+.2f}) mm", (16, 50), scale=1.05, thick=2)
        if fine:
            put(head, f"fine mosaic {name}: {len(cols)} columns {2 * r_col:g} mm across, numbered", (16 + cv2.getTextSize(X_NOTE, F, 0.85, 2)[0][0] + 45, 165), C_COL, 0.85, 2)
        put(head, f"fragment mesh spans z {round(frag.vertices[:, 2].min(), 2) + 0.0:.2f}..{frag.vertices[:, 2].max():.2f} mm; end plates' inner faces at z {rc.BASE_TOP_Z:g} and {plate_top:g} mm", (16, 215), (70, 70, 70), 0.85, 2)
        x = 16
        for col, s_ in ((C_CASE_EDGE, "grey: case"), (C_FRAG_EDGE, "brown: fragment"), (rc.C_MOSAIC, f"blue: the plan's tiles ({2 * r_in:g} mm inside, "
                        f"{2 * r_out:g} mm outside)"), ((150, 155, 200), "pale: other tiles of the lattice"), (C_PINK, "pink: important (marked) surface at this height"),
                        ) + (((rc.C_BOX, ("dashed: the fine mosaic's cuboid" if fine else "dashed: region of interest") + " (" + "; ".join(f"z {b0[2]:g}..{b1[2]:g}" for b0, b1 in boxes) + " mm)"),) if boxes else ()):
            put(head, s_, (x, 110), col, 0.85, 2)
            x += cv2.getTextSize(s_, F, 0.85, 2)[0][0] + 45
        put(head, X_NOTE, (16, 165), (0, 0, 0), 0.85, 2)
        sheet = np.concatenate([head, sheet], 0)
        (outdir / "case_views_ir").mkdir(exist_ok=True)
        dst = outdir / "case_views_ir" / f"{stem}_mosaic_sections{mode if fine else ('_' + a.tag if a.tag else '') + mode}.png"
        cv2.imwrite(str(dst), sheet[..., ::-1])
        print("wrote", dst, sheet.shape)


def main():
    ap = argparse.ArgumentParser(description=" ".join(x.strip() for x in __doc__.strip().split("\n\n")[0].splitlines()))
    ap.add_argument("ids", nargs="+", choices=rc.IDS)
    ap.add_argument("--cases", required=True, type=Path, help="scrollcase kit folders, one per id")
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder")
    ap.add_argument("--plans", type=Path, help="folder of the coarse <id>_mosaic_plan.json (default OUT/mosaic_plan)")
    ap.add_argument("--tag", default="", help="names the outputs after the coarse plan, e.g. 99pct")
    ap.add_argument("--roi", type=Path, help="JSON file of cuboids per id (as for render_case_ir.py), drawn where the height is in their z range")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75], help="heights, as shares of the recorded height")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from-base", action="store_true",
                   help="measure the heights up from the inner face of the lower square end plate (z = -7 mm in the case "
                        "frame) instead of from z = 0; writes ..._from_base.png")
    g.add_argument("--fine", metavar="NAME",
                   help="also draw the columns of this fine_mosaic_roi.py result (e.g. roi95, or 99pct_roi95), at fractions of "
                        "their z range; writes ..._fine_<NAME>.png")
    g.add_argument("--between-plates", action="store_true",
                   help="fractions of the span between the inner faces of the two square end plates; writes "
                        "..._between_plates.png")
    a = ap.parse_args()
    rc.CASES = a.cases.resolve()
    rois = json.loads(a.roi.read_text()) if a.roi else {}
    for fid in a.ids:
        run(fid, a, a.out, a.plans or a.out / "mosaic_plan", rois)


if __name__ == "__main__":
    main()
