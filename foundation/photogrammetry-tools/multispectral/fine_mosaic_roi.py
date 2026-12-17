#!/usr/bin/env python
"""
Choose the columns of a fine CT mosaic that cover regions of interest, with the case left where a coarse
mosaic plan (optimise_mosaic.py) puts it.

The regions are the cuboids of render_case_ir.py's --roi file (case frame, mm). The fine mosaic is a regular
hex grid of circular fields of view (columns along z): --diameter (8 mm) across, centres --pitch-ratio (0.85)
of that apart (6.8 mm), rows along x and pitch * sqrt(3)/2 apart in y, odd rows shifted by half a pitch. One
column is centred on the mosaic origin, which sits where the coarse plan has its centre tile
(mosaic_centre_in_case_frame_mm). So the case translation from the mosaic origin is the plan's, unchanged:
minus that vector (the case axis, x = y = 0 of the case frame, seen from the mosaic origin).

Nothing is optimised about the placement. The only choice is which columns to enable: the fewest (exact set
cover) whose union holds, in the xy plane,
  A. at least --target (default 0.95) of the VOLUME of the sample within the cuboid: the fragment's material
     within the cuboid's z range, per xy cell of the cuboid's rectangle (so the cuboid intersected with the
     sample, not the whole rectangle). With --target 1 every such cell must be inside;
  B. the important surface (the pink marking of OUT/face_ir_masked, see optimise_mosaic.py) within the
     cuboid, with every such point at least --margin (1.5 mm) inside the union (its xy footprint grown by
     the margin is held).
Ties between equally small sets go to the set holding the most volume (at --target 1, to the columns nearest
the cuboid's centre). The columns span the cuboid's z range. Columns are numbered 0 at the mosaic origin, 1
towards +x, then anticlockwise ring by ring.

Usage:
    fine_mosaic_roi.py ID [ID ...] | all  --msi DIR --cases DIR --roi FILE [--out DIR] [--plans DIR] [--tag TAG]
                                          [--target 0.95] [--margin 1.5] [--diameter 8] [--pitch-ratio 0.85]

--msi and --cases are as for render_case_ir.py, and --out (default MSI/registration) is register_ir.py's
output folder, after render_case_ir.py has written case_poses/ to it. `all` is every id in the --roi file.
--plans is the folder of coarse <id>_mosaic_plan.json (default OUT/mosaic_plan); --tag names the outputs
after that plan, e.g. 99pct.

Writes OUT/fine_mosaic_roi/<id>_fine_mosaic[_<tag>]_roi<target%>.json, .png and .log (with _box<n> after the
id where it has several cuboids), and with `all` OUT/case_views_ir/stacked_fine_mosaic_views[_<tag>]_roi<target%>.jpg.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register_ir as ri  # noqa: E402
import render_case_ir as rc  # noqa: E402
from optimise_mosaic import grown  # noqa: E402

# the lattice and the margin; main() sets them from the command line
DIAMETER = 8.0
PITCH = 0.85 * DIAMETER
ROW = PITCH * np.sqrt(3) / 2
MARGIN = 1.5
CELL = 0.05
C_COL = (255, 60, 160)       # RGB, the enabled columns
C_OTHER = (165, 165, 165)    # neighbouring columns of the lattice, not enabled
C_NEED_A = (90, 0, 150)
C_NEED_B = (0, 150, 60)


def results(outdir, fid, name):
    """This fragment's result files OUT/fine_mosaic_roi/<id>[_box<n>]_fine_mosaic_<name>.json, one per cuboid."""
    folder = outdir / "fine_mosaic_roi"
    found = sorted(p for p in folder.glob(f"{fid}*_fine_mosaic_{name}.json")
                   if re.fullmatch(rf"{fid}(_box\d+)?_fine_mosaic_{re.escape(name)}", p.stem))
    if not found:
        raise SystemExit(f"{folder}/{fid}_fine_mosaic_{name}.json is missing: run fine_mosaic_roi.py for {fid} first")
    return found


def lattice_around(origin, lo, hi, reach):
    """(i, row, x, y) of the lattice's columns whose centres are within reach of the rectangle lo..hi."""
    out = []
    for row in range(int(np.floor((lo[1] - reach - origin[1]) / ROW)), int(np.ceil((hi[1] + reach - origin[1]) / ROW)) + 1):
        shift = 0.5 * PITCH if row % 2 else 0.0
        for i in range(int(np.floor((lo[0] - reach - origin[0] - shift) / PITCH)),
                       int(np.ceil((hi[0] + reach - origin[0] - shift) / PITCH)) + 1):
            out.append((i, row, origin[0] + i * PITCH + shift, origin[1] + row * ROW))
    return out


def spiral_numbers(rings=40):
    """Number of each lattice column, keyed by its (i, row): 0 at the mosaic origin, 1 its neighbour towards +x, on
    anticlockwise (seen from +z, x right and y up) round the first ring to 6; 7 the next column towards +x beyond 1,
    anticlockwise round the second ring to 18; and so on (ring k starts at 1 + 3k(k-1), on the +x axis)."""
    out, n = {(0, 0): 0}, 1
    for k in range(1, rings + 1):
        q, r = k, 0   # axial: centre = q * (pitch, 0) + r * (pitch / 2, row spacing)
        for dq, dr in ((-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0), (0, 1)):
            for _ in range(k):
                out[(q + r // 2, r)] = n
                n += 1
                q, r = q + dq, r + dr
    return out


def material_in_slab(Vc, F, gx, gy, z0, z1):
    """For vertical rays at (gx, gy): whether the fragment has material between z0 and z1 on the ray, and the length of
    that material (0 for the few rays with an odd hit count)."""
    tm = trimesh.Trimesh(Vc, F, process=False)
    ray = trimesh.ray.ray_pyembree.RayMeshIntersector(tm)
    o = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, Vc[:, 2].min() - 5.0)], 1)
    loc, idx, _ = ray.intersects_location(o, np.repeat([[0.0, 0.0, 1.0]], len(o), 0), multiple_hits=True)
    order = np.lexsort((loc[:, 2], idx))
    idx, z = idx[order], loc[order, 2]
    count = np.bincount(idx, minlength=len(o))
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    rank = np.arange(len(idx)) - first[idx]
    on = np.zeros(len(o), bool)
    # even counts: hits pair up as (enter, leave); material in the slab if a pair overlaps it
    ent = np.nonzero((rank % 2 == 0) & (count[idx] % 2 == 0))[0]
    ov = (z[ent] < z1) & (z[ent + 1] > z0)
    on[idx[ent[ov]]] = True
    length = np.bincount(idx[ent], weights=np.clip(np.minimum(z[ent + 1], z1) - np.maximum(z[ent], z0), 0, None),
                         minlength=len(o))
    # odd counts (grazing an edge): counted as material if the hits' span overlaps the slab
    odd = np.nonzero(count % 2 == 1)[0]
    zmin = np.full(len(o), np.inf)
    zmax = np.full(len(o), -np.inf)
    np.minimum.at(zmin, idx, z)
    np.maximum.at(zmax, idx, z)
    on[odd] = (zmin[odd] < z1) & (zmax[odd] > z0)
    return on.reshape(gx.shape), length.reshape(gx.shape), int(len(odd))


def fewest_share(P, W, w, target, cands, r):
    """Indices of the fewest candidate columns whose discs hold every point of P (may be empty) and at least `target`
    of the weight w (summing to 1) of the points W; among the fewest, the set holding the most weight."""
    C = np.array([c[2:] for c in cands])

    def held(X):
        out = np.zeros((len(X), len(C)), bool)
        for j, c in enumerate(C):
            out[:, j] = ((X - c) ** 2).sum(1) <= r * r
        return out

    pats, inv = np.unique(held(W), axis=0, return_inverse=True)
    pw = np.bincount(inv.ravel(), weights=w, minlength=len(pats))
    nc, npat = len(C), len(pats)
    # x_j: column j enabled; y_p: the cells with holding-pattern p are held (y_p <= sum of that pattern's x_j)
    cons = [LinearConstraint(np.hstack([-pats.astype(float), np.eye(npat)]), -np.inf, 0),
            LinearConstraint(np.r_[np.zeros(nc), pw][None], target - 1e-9, np.inf)]
    if len(P):
        hard = np.unique(held(P), axis=0).astype(float)
        if not hard.any(1).all():
            raise SystemExit("some required points are in no column of the lattice")
        cons.append(LinearConstraint(np.hstack([hard, np.zeros((len(hard), npat))]), 1, np.inf))
    res = milp(np.r_[np.ones(nc), -0.5 * pw], integrality=np.r_[np.ones(nc), np.zeros(npat)], bounds=Bounds(0, 1),
               constraints=cons)
    if res.x is None:
        raise SystemExit("no set of columns reaches the target: " + res.message)
    return np.nonzero(res.x[:nc] > 0.5)[0]


def fewest(P, cands, r, centre):
    """Indices of the fewest candidate columns whose discs hold every point of P; ties to those nearest centre."""
    C = np.array([c[2:] for c in cands])
    inside = np.zeros((len(P), len(C)), bool)
    for j, c in enumerate(C):
        inside[:, j] = ((P - c) ** 2).sum(1) <= r * r
    if not inside.any(1).all():
        raise SystemExit("some required points are in no column of the lattice")
    pats = np.unique(inside, axis=0).astype(float)
    d = np.linalg.norm(C - centre, axis=1)
    cost = 1.0 + 1e-3 * d / max(d.max(), 1e-9) / len(C)
    res = milp(cost, integrality=np.ones(len(C)), bounds=Bounds(0, 1), constraints=LinearConstraint(pats, 1, np.inf))
    if res.x is None:
        raise SystemExit("set cover failed: " + res.message)
    return np.nonzero(res.x > 0.5)[0]


def outline(view, mask, lo, z=0.0):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        xy = (c[:, 0, :] + 0.5) * CELL + lo
        out.append(np.round(view.to_px(np.column_stack([xy, np.full(len(xy), z)])) * 8).astype(np.int32))
    return out


def draw_cylinders(img, view, centres, r, z0, z1, width):
    a = np.linspace(0, 2 * np.pi, 181)
    side = np.cross(view.out, [0.0, 0.0, 1.0])
    for c in centres:
        for zc in (z0, z1):
            ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(len(a), zc)])
            cv2.polylines(img, [np.round(view.to_px(ring) * 8).astype(np.int32)], True, C_COL, width, cv2.LINE_AA, shift=3)
        if np.linalg.norm(side) > 1e-6:
            sd = side / np.linalg.norm(side) * r
            for sgn in (-1, 1):
                seg = np.array([[c[0] + sgn * sd[0], c[1] + sgn * sd[1], zc] for zc in (z0, z1)])
                cv2.polylines(img, [np.round(view.to_px(seg) * 8).astype(np.int32)], False, C_COL, width, cv2.LINE_AA,
                              shift=3)


def run(fid, rois, plan, tag, outdir, target=0.95):
    """Every cuboid given for this fragment; returns their sheets."""
    pose = json.loads((outdir / "poses" / f"{fid}_pose.json").read_text())
    cp = json.loads((outdir / "case_poses" / f"{fid}_case_pose.json").read_text())
    s, R, t = cp["scale"], np.array(cp["R"]), np.array(cp["t"])
    mesh = ri.TexturedMesh(pose["mesh"])
    Vc = s * mesh.V @ R.T + t
    boxes = rc.roi_boxes(rois, fid, Vc, lambda msg: None)
    fm = rc.FaceMask(fid, mesh, pose, outdir / "face_ir_masked")
    stem = "fine_mosaic" + (f"_{tag}" if tag else "") + f"_roi{round(target * 100)}"
    return [run_box(fid, lo, hi, plan, tag, outdir / "fine_mosaic_roi" / f"{fid}{f'_box{i}' if len(boxes) > 1 else ''}_{stem}",
                    target, pose, cp, mesh, Vc, fm) for i, (lo, hi) in enumerate(boxes)]


def run_box(fid, lo, hi, plan, tag, dst, target, pose, cp, mesh, Vc, fm):
    """One cuboid lo..hi (case frame): choose the columns, write dst.json, .log and .png; returns the sheet."""
    tag = tag or "mosaic_plan"
    r = DIAMETER / 2
    origin = np.array(plan["mosaic_centre_in_case_frame_mm"], float)
    s, R, t = cp["scale"], np.array(cp["R"]), np.array(cp["t"])

    # raster of the xy plane over the rectangle grown by the margin
    glo = lo[:2] - MARGIN - 6 * CELL
    n = np.ceil((hi[:2] + MARGIN + 6 * CELL - glo) / CELL).astype(int)
    gx, gy = np.meshgrid(glo[0] + (np.arange(n[0]) + 0.5) * CELL, glo[1] + (np.arange(n[1]) + 0.5) * CELL)
    in_rect = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
    # A: the sample within the cuboid, exactly as rastered (no growth)
    mat, thick, n_odd = material_in_slab(Vc, mesh.F, gx, gy, lo[2], hi[2])
    need_a = mat & in_rect
    Pa = np.stack([gx[need_a], gy[need_a]], 1)
    wa = thick[need_a] / thick[need_a].sum()      # each cell's share of the sample's volume within the cuboid
    # B: the important surface within the cuboid, grown by the margin
    Q = s * fm.points @ R.T + t
    Qb = Q[((Q >= lo - 0.05) & (Q <= hi + 0.05)).all(1)]
    need_b = np.zeros_like(in_rect)
    if len(Qb):
        ij = np.floor((grown(Qb[:, :2], MARGIN, CELL) - glo) / CELL + 1e-6).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < n[0]) & (ij[:, 1] < n[1])
        need_b[ij[ok, 1], ij[ok, 0]] = True

    need = need_a | need_b
    P = np.stack([gx[need], gy[need]], 1)
    near = [c for c in lattice_around(origin, P.min(0), P.max(0), r) if (((P - c[2:]) ** 2).sum(1) <= r * r).any()]
    if target >= 1:
        only_a = len(fewest(Pa, near, r, (lo[:2] + hi[:2]) / 2))
        chosen = fewest(P, near, r, (lo[:2] + hi[:2]) / 2)
    else:
        only_a = len(fewest_share(np.zeros((0, 2)), Pa, wa, target, near, r))
        chosen = fewest_share(np.stack([gx[need_b], gy[need_b]], 1), Pa, wa, target, near, r)
    number = spiral_numbers()
    cols = sorted((near[i] for i in chosen), key=lambda c: number[c[:2]])     # by spiral number from the origin
    nos = [number[c[:2]] for c in cols]
    centres = np.array([c[2:] for c in cols])
    dbox = np.linalg.norm(centres - np.clip(centres, lo[:2], hi[:2]), axis=1)
    reach = ", ".join(f"#{number[c[:2]]} by {r - d:.1f} mm" for c, d in zip(cols, dbox) if 0 < r - d < 1.0) or "none"

    # checks, independent of the cover's own bookkeeping
    ma = (r - np.sqrt(((Pa[:, None] - centres[None]) ** 2).sum(-1))).max(1)
    vol = float(wa[ma >= 0].sum())
    vol_cm3 = float(thick[need_a].sum() * CELL ** 2 / 1000)
    goal = "all of it" if target >= 1 else f"{target:.0%} of its volume"
    mb = rc.union_margin(Qb[:, :2], centres, r) if len(Qb) else np.zeros(0)
    cls = np.bincount(rc.cover_class(mb), minlength=3) / max(len(mb), 1)
    case_tm = trimesh.util.concatenate([trimesh.load(rc.CASES / fid / f"{fid}_{x}.stl") for x in ("left", "right")])
    case_bottom = float(case_tm.vertices[:, 2].min())
    lines = [
        f"== {fid}, sample placed as in plan {tag}: case translation from the mosaic origin ({-origin[0]:+.2f}, {-origin[1]:+.2f}) mm "
        f"(the mosaic origin is at ({origin[0]:+.2f}, {origin[1]:+.2f}) in the case frame)",
        f"  cuboid: x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f} mm (case frame)",
        f"  A, sample within the cuboid: {need_a.sum() * CELL ** 2:.0f} of the rectangle's {in_rect.sum() * CELL ** 2:.0f} mm2 "
f"({n_odd} of {gx.size} rays grazed), {vol_cm3:.2f} cm3; required inside the columns: {goal}",
        f"  B, important surface within the cuboid: {len(Qb)} of {len(Q)} marked pixels; grown by {MARGIN:g} mm: "
        f"{need_b.sum() * CELL ** 2:.0f} mm2, of which {(need_b & ~need_a).sum() * CELL ** 2:.0f} mm2 beyond A",
        f"  {len(cols)} columns enabled, of {len(near)} that touch A or B (A alone would need {only_a})",
        f"  check A, volume: {vol:.2%} of the sample-in-cuboid volume inside the union (required: {goal})",
        f"  check A: {(ma >= 0).mean():.2%} of the sample-in-cuboid footprint inside the union (least margin {ma.min():+.2f} mm)",
        f"  check B: {cls[0]:.2%} at least {MARGIN:g} mm inside, {cls[1]:.2%} nearer the edge, {cls[2]:.2%} outside "
        f"(least margin {mb.min() if len(mb) else float('nan'):+.2f} mm)",
        f"  columns' z: {lo[2]:.2f}..{hi[2]:.2f} mm in the case frame ({hi[2] - lo[2]:.1f} mm tall) = "
        f"{lo[2] - rc.BASE_TOP_Z:.2f}..{hi[2] - rc.BASE_TOP_Z:.2f} above the base's top face = "
        f"{lo[2] - case_bottom:.2f}..{hi[2] - case_bottom:.2f} above the case's underside",
        f"  enabled columns wholly outside the cuboid's xy rectangle: {int((dbox >= r).sum())}; reaching into it by under 1 mm: {reach}",
        "  columns (no., spiralling anticlockwise out from 0 at the mosaic origin, 1 towards +x: x, y from the mosaic origin, mm):",
    ] + [f"    {no:2d}: {c[2] - origin[0]:+7.2f}, {c[3] - origin[1]:+7.3f}" for no, c in zip(nos, cols)]
    print("\n".join(lines), flush=True)
    out = dict(
        id=fid, coarse_plan=tag, cuboid_case_frame_mm={n: [float(lo[i]), float(hi[i])] for i, n in enumerate("xyz")},
        case_translation_from_mosaic_origin_mm=(-origin).tolist(), mosaic_origin_in_case_frame_mm=origin.tolist(),
        lattice=dict(kind="hex; rows along x; odd rows shifted +pitch/2; a column centred on the mosaic origin",
                     diameter_mm=DIAMETER, pitch_mm=PITCH, row_spacing_mm=ROW),
        sample_in_cuboid_area_mm2=float(need_a.sum() * CELL ** 2), rectangle_area_mm2=float(in_rect.sum() * CELL ** 2),
        sample_in_cuboid_volume_cm3=vol_cm3, volume_target=target, sample_in_cuboid_volume_covered=vol,
        sample_in_cuboid_footprint_covered=float((ma >= 0).mean()), sample_in_cuboid_min_margin_mm=float(ma.min()),
        important_pixels_in_cuboid=int(len(Qb)), important_pixels_total=int(len(Q)), important_margin_required_mm=MARGIN,
        important_min_margin_mm=float(mb.min()) if len(mb) else None,
        important_share=dict(clear=float(cls[0]), near_edge=float(cls[1]), outside=float(cls[2])),
        columns=len(cols), columns_for_sample_alone=int(only_a), columns_touching=len(near),
        column_z_case_frame_mm=[float(lo[2]), float(hi[2])], column_height_mm=float(hi[2] - lo[2]),
        column_z_above_base_top_face_mm=[float(lo[2] - rc.BASE_TOP_Z), float(hi[2] - rc.BASE_TOP_Z)],
        column_z_above_case_underside_mm=[float(lo[2] - case_bottom), float(hi[2] - case_bottom)],
        numbering="0 at the mosaic origin, 1 towards +x, anticlockwise (from +z) round each ring, each ring starting on +x",
        column_list=[dict(no=no, i=int(c[0]), row=int(c[1]), x_from_origin_mm=round(c[2] - origin[0], 4),
                          y_from_origin_mm=round(c[3] - origin[1], 4), x_case_mm=round(c[2], 4), y_case_mm=round(c[3], 4))
                     for no, c in zip(nos, cols)])
    dst.with_name(dst.name + ".json").write_text(json.dumps(out, indent=1))
    dst.with_name(dst.name + ".log").write_text("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- views
    pose_R, pose_t = np.array(pose["R"]), np.array(pose["t"])
    folder = pose["multispectral_folder"]
    mask = ri.segment_fragment(ri.load_vis(folder))
    ir8, _ = ri.ir_tone(ri.load_ir_raw(folder), mask)
    case_ray = trimesh.ray.ray_pyembree.RayMeshIntersector(case_tm)
    cav = rc.cavity_faces(case_tm, fid)
    C_case = np.array(cp["ir_camera_in_case_frame"]["camera_centre"])
    nrm = R @ mesh.axes[2]
    nrm = nrm * np.sign((C_case - Vc.mean(0)) @ nrm)
    nh = np.array([nrm[0], nrm[1], 0.0])
    nh /= np.linalg.norm(nh)
    z = np.array([0.0, 0.0, 1.0])

    def fitted(name, right, up, margin=9.0):
        right, up = np.asarray(right, float), np.asarray(up, float)
        u, v = case_tm.vertices @ right, case_tm.vertices @ up
        return rc.View(name, right, up, (u.min() - margin, v.min() - margin), (u.max() + margin, v.max() + margin), rc.PX_MM)

    def oblique(name, out_h, el=np.radians(28)):
        o = np.cos(el) * out_h + np.sin(el) * z
        right = np.cross(z, o)
        right /= np.linalg.norm(right)
        return fitted(name + (" (IR face)" if nh @ out_h > 0 else " (back)"), right, np.cross(o, right))

    a35 = np.radians(35)
    ob = np.array([np.sin(a35), -np.cos(a35), 0.0])
    zr = f"z {lo[2]:.1f}..{hi[2]:.1f} mm"
    allc = np.array([c[2:] for c in near])
    zlo = np.minimum(allc.min(0) - r, lo[:2]) - np.array([2.5, 12.0])
    zhi = np.maximum(allc.max(0) + r, hi[:2]) + np.array([2.5, 6.5])
    zhi[0] = max(zhi[0], zlo[0] + 37.0)   # room for the panel's title
    views = [fitted(f"top: {len(cols)} fine columns ({DIAMETER:g} mm, {PITCH:g} mm pitch), {zr}", [1, 0, 0], [0, 1, 0]),
             rc.View("enabled columns", [1, 0, 0], [0, 1, 0], zlo, zhi, 30.0),
             oblique(f"oblique from +y: fine columns over the ROI, {zr}", -ob),
             oblique(f"oblique from -y: fine columns over the ROI, {zr}", ob)]
    legend = [(rc.C_COVER["clear"], f"important surface in the ROI, at least {MARGIN:g} mm inside the columns' union"),
              (rc.C_COVER["probable"], f"important surface in the ROI, within {MARGIN:g} mm of the union's edge"),
              (rc.C_COVER["outside"], "important surface in the ROI, outside every column")]
    tiles = []
    for vi, view in enumerate(views):
        k = view.px / 12.0
        w = max(int(round(2 * k)), 2)
        rgb, hit, ir, depth = rc.render_fragment(view, mesh, s, R, t, pose_R, pose_t, ir8, mask)
        if vi >= 2:
            # tint the important surface inside the cuboid by its margin in the union of the enabled columns
            ys, xs = np.nonzero(hit)
            u = view.lo[0] + (xs + 0.5) / view.px
            v = view.hi[1] - (ys + 0.5) / view.px
            X = u[:, None] * view.right + v[:, None] * view.up + depth[ys, xs][:, None] * view.out
            keep = ((X >= lo - 0.05) & (X <= hi + 0.05)).all(1) & fm.lookup((X - t) @ R / s)
            ys, xs, X = ys[keep], xs[keep], X[keep]
            if len(X):
                col = np.array(list(rc.C_COVER.values()), np.float32)[rc.cover_class(rc.union_margin(X[:, :2], centres, r))]
                rgb[ys, xs] = (rgb[ys, xs] * 0.5 + col * 0.5).astype(np.uint8)
        img = rc.compose(view, case_tm, case_ray, (rgb, hit, ir, depth), cav, boxes=[(lo, hi)], occlude=vi >= 2,
                         arrow_label=vi != 1)
        if vi < 2:
            if vi == 1:
                for c in near:
                    p = view.to_px([c[2], c[3], 0.0])[0]
                    cv2.circle(img, tuple(np.round(p * 8).astype(int)), int(round(r * view.px * 8)), C_OTHER, 1,
                               cv2.LINE_AA, shift=3)
                cv2.polylines(img, outline(view, need_a, glo), True, C_NEED_A, w, cv2.LINE_AA, shift=3)
                cv2.polylines(img, outline(view, need_b, glo), True, C_NEED_B, w, cv2.LINE_AA, shift=3)
                if (ma < 0).any():   # the sample in the cuboid left outside the columns: red
                    miss = np.zeros_like(need_a)
                    miss[need_a] = ma < 0
                    layer = img.copy()
                    cv2.fillPoly(layer, outline(view, miss, glo), (235, 30, 30), cv2.LINE_AA, shift=3)
                    img[:] = cv2.addWeighted(layer, 0.55, img, 0.45, 0)
            for c in centres:
                p = view.to_px([c[0], c[1], 0.0])[0]
                cv2.circle(img, tuple(np.round(p * 8).astype(int)), int(round(r * view.px * 8)), C_COL, w, cv2.LINE_AA,
                           shift=3)
                cv2.circle(img, tuple(np.round(p).astype(int)), max(int(round(2.5 * k)), 2), C_COL, -1, cv2.LINE_AA)
            m = view.to_px([*origin, 0.0])[0]
            cv2.drawMarker(img, tuple(np.round(m).astype(int)), (0, 0, 0), cv2.MARKER_TILTED_CROSS, int(round(22 * k)),
                           max(int(round(2 * k)), 2), cv2.LINE_AA)
            if vi == 1:
                for j, c in enumerate(centres):
                    p = view.to_px([c[0], c[1], 0.0])[0]
                    lab = str(nos[j])
                    (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, max(int(1.6 * k), 1))
                    rc.text(img, lab, (p[0] - tw / 2, p[1] - 5 * k), (150, 0, 90), 0.55 * k, max(int(1.6 * k), 1))
                notes = [((150, 0, 90), "numbers: 0 at the origin, 1 to its right, anticlockwise ring by ring"),
                         ((0, 0, 0), "x  mosaic origin (a column centre)"),
                         (C_NEED_A, f"sample within the ROI cuboid: {vol:.1%} of its volume inside (required: {goal})"),
                         (C_NEED_B, f"important surface in the ROI + {MARGIN:g} mm"),
                         (C_OTHER, "lattice columns not enabled")]
                if (ma < 0).any():
                    notes.insert(3, ((235, 30, 30), f"sample within the ROI cuboid left outside: {1 - vol:.1%} of its volume"))
                for j, (colr, s_) in enumerate(notes):
                    rc.text(img, s_, (int(8 * k), img.shape[0] - int((60 + 13 * (len(notes) - 1 - j)) * k)), colr, 0.36 * k,
                            max(int(k), 1))
            else:
                for j, s_ in enumerate([f"sample placed as in the coarse plan ({tag}): case translation from the mosaic origin (x) "
                                        f"({-origin[0]:+.2f}, {-origin[1]:+.2f}) mm",
                                        f"columns {zr} in the case frame = {lo[2] - rc.BASE_TOP_Z:.1f}.."
                                        f"{hi[2] - rc.BASE_TOP_Z:.1f} mm above the base's top face",
                                        f"sample in the ROI: {vol:.1%} of its volume inside (required: {goal}); important surface in the ROI: "
                                        f"{mb.min() if len(mb) else float('nan'):.1f} mm or more inside"]):
                    rc.text(img, s_, (int(16 * k), int((62 + 18 * j) * k)), (0, 0, 0), 0.5 * k, max(int(2 * k), 1))
        else:
            draw_cylinders(img, view, centres, r, lo[2], hi[2], w)
            y = int(62 * k)
            for colr, s_ in legend:
                cv2.rectangle(img, (int(18 * k), y), (int(46 * k), y + int(24 * k)), colr, -1)
                rc.text(img, s_, (int(56 * k), y + int(20 * k)), (0, 0, 0), 0.75 * k, max(int(2 * k), 1))
                y += int(34 * k)
        tiles.append(img)
    # the columns as a table, beside the numbered view
    rows = ["no.     x        y    (mm from the mosaic origin)"] + \
           [f"{no:2d}  {c[2] - origin[0]:+7.2f}  {c[3] - origin[1]:+7.2f}" for no, c in zip(nos, cols)] + \
           ["", f"z {lo[2]:.2f}..{hi[2]:.2f} mm (case frame)", f"  = {lo[2] - rc.BASE_TOP_Z:.2f}..{hi[2] - rc.BASE_TOP_Z:.2f} above base top",
            f"  = {lo[2] - case_bottom:.2f}..{hi[2] - case_bottom:.2f} above case underside"]
    table = np.full((40 * len(rows) + 50, 760, 3), 255, np.uint8)
    for j, s_ in enumerate(rows):
        cv2.putText(table, s_, (16, 50 + 40 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
    tiles.insert(2, table)
    sheet = rc.hstack(tiles)
    cv2.imwrite(str(dst.with_name(dst.name + ".png")), sheet[..., ::-1])
    return sheet


def main():
    global DIAMETER, PITCH, ROW, MARGIN
    ap = argparse.ArgumentParser(description=" ".join(x.strip() for x in __doc__.strip().split("\n\n")[0].splitlines()))
    ap.add_argument("ids", nargs="+", choices=rc.IDS + ["all"])
    ap.add_argument("--msi", required=True, type=Path, help="folder of multispectral capture folders")
    ap.add_argument("--cases", required=True, type=Path, help="scrollcase kit folders, one per id")
    ap.add_argument("--roi", required=True, type=Path, help="JSON file of the cuboids, per id (as for render_case_ir.py)")
    ap.add_argument("--out", type=Path, help="register_ir.py's output folder (default MSI/registration)")
    ap.add_argument("--plans", type=Path, help="folder of the coarse <id>_mosaic_plan.json (default OUT/mosaic_plan)")
    ap.add_argument("--tag", default="", help="names the outputs after the coarse plan, e.g. 99pct")
    ap.add_argument("--target", type=float, default=0.95,
                    help="share of the volume of the sample within the cuboid that the columns must hold (1 = all of it)")
    ap.add_argument("--margin", type=float, default=MARGIN,
                    help="how far inside the union of the columns the important surface in the cuboid must be, mm")
    ap.add_argument("--diameter", type=float, default=DIAMETER, help="a column's field of view, mm")
    ap.add_argument("--pitch-ratio", type=float, default=PITCH / DIAMETER, help="centre-to-centre distance over diameter")
    args = ap.parse_args()
    DIAMETER, MARGIN = args.diameter, args.margin
    PITCH = args.pitch_ratio * DIAMETER
    ROW = PITCH * np.sqrt(3) / 2
    rc.EDGE_MM = MARGIN   # the views tint the important surface by the same margin
    ri.MSI, rc.CASES = args.msi.resolve(), args.cases.resolve()
    outdir = args.out or ri.MSI / "registration"
    plans = args.plans or outdir / "mosaic_plan"
    (outdir / "fine_mosaic_roi").mkdir(parents=True, exist_ok=True)
    rois = json.loads(args.roi.read_text())
    unknown = set(rois) - set(rc.IDS)
    if unknown:
        raise SystemExit(f"{args.roi}: unknown ids {sorted(unknown)}")
    ids = sorted(rois) if "all" in args.ids else args.ids
    ids_out, rows = [], []
    for fid in ids:
        if not rois.get(fid):
            raise SystemExit(f"{fid}: no cuboid in {args.roi}")
        plan_path = plans / f"{fid}_mosaic_plan.json"
        if not plan_path.exists():
            raise SystemExit(f"{plan_path} is missing: run optimise_mosaic.py for {fid} first")
        sheets = run(fid, rois, json.loads(plan_path.read_text()), args.tag, outdir, args.target)
        rows += sheets
        ids_out += [fid] * len(sheets)
    if "all" in args.ids:
        (outdir / "case_views_ir").mkdir(exist_ok=True)
        dst = outdir / "case_views_ir" / ("stacked_fine_mosaic_views" + (f"_{args.tag}" if args.tag else "")
                                          + f"_roi{round(args.target * 100)}.jpg")
        cv2.imwrite(str(dst), rc.stack([x[..., ::-1] for x in rows], ids_out), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", dst)


if __name__ == "__main__":
    main()
