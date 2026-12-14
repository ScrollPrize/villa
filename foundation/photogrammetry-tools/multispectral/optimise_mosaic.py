#!/usr/bin/env python
"""
Place each fragment (with its case) on the CT mosaic so that the fewest tiles cover a required share of
its volume and, as a hard constraint, every point of its "important" surface is well inside a tile.

A tile is a column along z of the mosaic's circular field of view, taken as full height, so what a set
of tiles covers is the fragment's volume standing over the union of their discs. Per fragment:
  1. Thickness map: the length of fragment material along z over each cell of an xy grid, from vertical
     rays through the textured mesh in the case frame (case_poses/<id>_case_pose.json).
  2. Important surface: the marking painted on OUT/face_ir_masked/<id>_face_ir.png, a copy of
     face_ir/<id>_face_ir.png (same size) with the surface that must be scanned painted over in solid
     pink, about RGB (200, 24, 120). It is lifted onto the mesh (render_case_ir.FaceMask) and taken to
     the case frame. Every marked point must be at least --mask-margin (1.5 mm) inside the union of the
     chosen tiles' full-diameter discs, i.e. that far from the union's boundary: the marked points' xy
     footprint, grown by the margin, must lie in the union. No other surface is constrained.
  3. For every offset of the mosaic's centre from the case axis within one lattice cell (all others
     repeat it): the tiles that are the only one holding some marked point are forced; the rest of the
     set is found exhaustively, for k = 1, 2, ... tiles. The answer is the smallest k that holds all the
     marked surface and reaches the volume target somewhere; among those placements, the one most
     tolerant of position error.
  4. Tolerance: how far the case can be off that offset, in any direction, with the same tiles still
     reaching the target.

The mosaic geometry (tile diameter, pitches) is the 2.4 um protocol of the 2026-12 session, from
render_case_ir.py. Only the translation is searched: the pattern itself and its orientation (rows along
x) are fixed. The lattice is taken as unbounded: the fragments are far smaller than the 69-tile pattern,
so its edge never matters.

Usage:
    optimise_mosaic.py ID [ID ...] | all  --out DIR [--target 0.95] [--mask-margin 1.5] [--diameter MM]
                                          [--step MM]

--out is register_ir.py's output folder, after render_case_ir.py has written case_poses/ to it. Fragments
are independent, so several runs can go side by side. render_case_ir.py --mosaic then draws the plans.

Writes OUT/mosaic_plan/<id>_mosaic_plan.json: the offset (where the mosaic's centre tile sits in the case
frame; the case is moved by minus that from centred), the tiles' centres in the case frame, coverage,
the best coverage for each number of tiles, and the tolerance.
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register_ir as ri  # noqa: E402
import render_case_ir as rc  # noqa: E402

PITCH_X, PITCH_Y = rc.MOSAIC_PITCH_MM
CELL = 0.25  # mm, thickness map grid


def thickness_map(V, F, cell=CELL):
    """Cell centres (N,2) and material length along z (N,) of a closed mesh, for cells with any material."""
    tm = trimesh.Trimesh(V, F, process=False)
    ray = trimesh.ray.ray_pyembree.RayMeshIntersector(tm)
    lo = V[:, :2].min(0) - cell
    nx, ny = np.ceil((V[:, :2].max(0) + cell - lo) / cell).astype(int)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * cell, lo[1] + (np.arange(ny) + 0.5) * cell)
    o = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, V[:, 2].min() - 5.0)], 1)
    d = np.repeat([[0.0, 0.0, 1.0]], len(o), 0)
    loc, ri_, _ = ray.intersects_location(o, d, multiple_hits=True)
    order = np.lexsort((loc[:, 2], ri_))
    ri_, z = ri_[order], loc[order, 2]
    # alternate hits enter and leave: sum of (leave - enter) per ray; rays with an odd count are dropped
    count = np.bincount(ri_, minlength=len(o))
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    rank = np.arange(len(ri_)) - first[ri_]
    t = np.bincount(ri_, weights=np.where(rank % 2 == 1, z, -z), minlength=len(o))
    odd = count % 2 == 1
    t[odd] = 0
    keep = t > 1e-6
    return o[keep, :2], t[keep], abs(tm.volume), int(odd.sum())


def lattice_near(offset, P, r):
    """Centres of the (unbounded) mosaic lattice, shifted by offset, whose discs can reach the points P."""
    lo, hi = P.min(0) - r - offset, P.max(0) + r - offset
    out = []
    for row in range(int(np.floor(lo[1] / PITCH_Y)), int(np.ceil(hi[1] / PITCH_Y)) + 1):
        shift = 0.5 * PITCH_X if row % 2 else 0.0
        for i in range(int(np.floor((lo[0] - shift) / PITCH_X)), int(np.ceil((hi[0] - shift) / PITCH_X)) + 1):
            out.append((i * PITCH_X + shift, row * PITCH_Y))
    return np.array(out) + offset


def inside_any(C, P, r):
    return (((P[:, None, 0] - C[None, :, 0]) ** 2 + (P[:, None, 1] - C[None, :, 1]) ** 2) <= r * r)


def pattern_shares(inside, w):
    """Distinct combinations of tiles covering a point, as bitmasks, and the weight share of each."""
    bits = inside.astype(np.int64) @ (1 << np.arange(inside.shape[1], dtype=np.int64))
    u, inv = np.unique(bits, return_inverse=True)
    return u, np.bincount(inv, weights=w, minlength=len(u))


def patterns(offset, P, w, r, Q, rq):
    """At this offset: the tiles that touch the fragment, the covering patterns of the volume cells (P, w,
    radius r), and what the marked points Q (radius rq) demand: whether the whole lattice holds them all,
    the tiles forced (sole holder of some point), and the distinct sets of tiles (bitmasks) of which one
    must be chosen for the remaining points."""
    C = lattice_near(offset, P, r)
    a, b = inside_any(C, P, r), inside_any(C, Q, rq)
    used = a.any(0) | b.any(0)
    C, a, b = C[used], a[:, used], b[:, used]
    held = b.sum(1)
    forced = np.nonzero(b[held == 1].any(0))[0]
    rest = b[(held > 1) & ~b[:, forced].any(1)]
    need = np.unique(rest.astype(np.int64) @ (1 << np.arange(len(C), dtype=np.int64)))
    return C, pattern_shares(a, w), bool((held > 0).all()), forced, need, float((held > 0).mean())


def best_subset(pat, k, target, limit=400000):
    """The k tiles holding every marked point that cover most volume, if they reach the target:
    (volume coverage, tiles) or None."""
    C, vol, feasible, forced, need, _ = pat
    n = len(C)
    if not feasible or len(forced) > k or k > n:
        return None
    if k - len(forced) > n - len(forced):
        return None
    others = [i for i in range(n) if i not in set(forced.tolist())]
    extra = k - len(forced)
    if math.comb(len(others), extra) > limit:
        return None
    combos = (np.array(list(itertools.combinations(others, extra)), dtype=np.int64) if extra
              else np.zeros((1, 0), np.int64))
    masks = (1 << combos).sum(1) + int((1 << forced).sum())
    ok = ((need[None, :] & masks[:, None]) != 0).all(1)
    if not ok.any():
        return None
    cv = np.where(ok, ((vol[0][None, :] & masks[:, None]) != 0) @ vol[1], -1.0)
    j = int(np.argmax(cv))
    if cv[j] < target:
        return None
    return float(cv[j]), tuple(forced.tolist()) + tuple(int(x) for x in combos[j])


def marked_surface(fid, cp, outdir):
    """The important surface's points in the case frame, xy (one per marked pixel)."""
    pose = json.loads((outdir / "poses" / f"{fid}_pose.json").read_text())
    fm = rc.FaceMask(fid, ri.TexturedMesh(pose["mesh"]), pose, outdir / "face_ir_masked")
    return (cp["scale"] * fm.points @ np.array(cp["R"]).T + np.array(cp["t"]))[:, :2], fm.off_fragment


def grown(Q, margin, cell=0.1):
    """Cell centres of the points' xy footprint grown by margin: these must all lie in the tiles' union for
    every point to be that far inside it."""
    lo = Q.min(0) - margin - 2 * cell
    n = np.ceil((Q.max(0) + margin + 2 * cell - lo) / cell).astype(int)
    foot = np.zeros((n[1], n[0]), np.uint8)
    ij = np.floor((Q - lo) / cell).astype(int)
    foot[ij[:, 1], ij[:, 0]] = 1
    k = int(np.ceil(margin / cell)) + 1          # one cell over, to cover the raster's own rounding
    if margin > 0:
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        foot = cv2.dilate(foot, (xx * xx + yy * yy <= k * k).astype(np.uint8))
    ys, xs = np.nonzero(foot)
    return np.stack([xs, ys], 1) * cell + lo + cell / 2


def coverage(C, P, w, r):
    return float(w[inside_any(C, P, r).any(1)].sum())


def meets(tiles, P, w, r, target, Q, rq):
    return coverage(tiles, P, w, r) >= target and bool(inside_any(tiles, Q, rq).any(1).all())


def tolerance(tiles, P, w, r, target, Q, rq):
    """The largest position error, in any direction, at which these tiles still hold every marked point and
    reach the volume target (0.1 mm steps)."""
    tol = 0.0
    for rad in np.arange(0.1, 8.0, 0.1):
        if not all(meets(tiles + rad * np.array([np.cos(a), np.sin(a)]), P, w, r, target, Q, rq)
                   for a in np.linspace(0, 2 * np.pi, 36, endpoint=False)):
            break
        tol = float(rad)
    return tol


def run(fid, target, mask_margin, diameter, step, outdir, max_k=14):
    cp = json.loads((outdir / "case_poses" / f"{fid}_case_pose.json").read_text())
    V, F, _, _ = ri.read_ply(cp["mesh"])
    Vc = cp["scale"] * V @ np.array(cp["R"]).T + np.array(cp["t"])
    P, t, vol_mesh, odd = thickness_map(Vc, F)
    w = t / t.sum()
    r = diameter / 2
    Qall, off_fragment = marked_surface(fid, cp, outdir)
    # one lattice cell of offsets: every other offset repeats one of these
    offs = [np.array([x, y]) for y in np.arange(-PITCH_Y / 2, PITCH_Y / 2, step)
            for x in np.arange(-PITCH_X / 2, PITCH_X / 2, step)]
    # the lattice leaves gaps at a large margin; if the marked surface cannot avoid them, fall back to the
    # largest margin (0.1 mm steps) at which the whole lattice can hold it all somewhere
    requested = mask_margin
    share_at_requested = None
    while True:
        Q = grown(Qall, mask_margin)
        held = [inside_any(lattice_near(o, Q, r), Q, r).any(1).mean() for o in offs]
        if share_at_requested is None:
            share_at_requested = float(max(held))
        if max(held) == 1.0 or mask_margin <= 0:
            break
        mask_margin = round(mask_margin - 0.1, 1)
    rq = r   # the grown footprint against the full-diameter discs
    print(f"== {fid}: volume {t.sum() * CELL ** 2 / 1000:.2f} cm3 in {len(P)} cells; important surface {len(Qall)} marked "
          f"pixels ({off_fragment} off the fragment ignored), x {Qall[:, 0].min():.1f}..{Qall[:, 0].max():.1f}, y "
          f"{Qall[:, 1].min():.1f}..{Qall[:, 1].max():.1f} mm, searched as {len(Q)} points; tile diameter {diameter} mm; "
          f"targets: {target:.0%} of the volume, all the important surface at least {requested:g} mm inside the tiles' union",
          flush=True)
    if mask_margin != requested:
        print(f"  NOT POSSIBLE at {requested:g} mm: wherever the mosaic is put, the whole lattice holds at best "
              f"{share_at_requested:.2%} of the grown footprint. Planning for the largest margin that is possible, "
              f"{mask_margin:g} mm", flush=True)
    pats = [patterns(o, P, w, r, Q, rq) for o in offs]
    possible = np.array([p[2] for p in pats])
    held = np.array([p[5] for p in pats])
    print(f"  the whole lattice holds all the important surface at {possible.mean():.1%} of offsets (at best "
          f"{held.max():.2%} of it; at those offsets it forces {min((len(p[3]) for p in pats if p[2]), default=0)} tiles "
          f"or more)", flush=True)
    by_k, plan, spare = {}, None, None
    for k in range(1, max_k + 1) if possible.any() else []:
        res = [best_subset(p, k, target) for p in pats]
        ok = np.array([x is not None for x in res])
        by_k[k] = dict(share_of_offsets_meeting_both=float(ok.mean()),
                       best_volume_coverage=float(max((x[0] for x in res if x), default=0.0)))
        print(f"  {k:2d} tile{'s' if k > 1 else ' '}: {ok.mean():.1%} of offsets meet both"
              + (f", volume up to {by_k[k]['best_volume_coverage']:.2%}" if ok.any() else ""), flush=True)
        if ok.any():
            # of the placements meeting both, the most tolerant of position error (then most volume)
            cand = list(np.nonzero(ok)[0])
            cand = [cand[i] for i in np.unique(np.linspace(0, len(cand) - 1, 150).astype(int))]
            tols = [tolerance(pats[i][0][list(res[i][1])], P, w, r, target, Q, rq) for i in cand]
            j = max(zip(tols, [res[i][0] for i in cand], cand))[2]
            tiles = pats[j][0][list(res[j][1])]
            this = dict(tiles=int(k), coverage=res[j][0], tolerance_mm=float(max(tols)),
                        mask_min_margin_mm=float(rc.union_margin(Qall, tiles, r).min()),
                        mosaic_centre_in_case_frame_mm=offs[j].tolist(), move_case_from_centred_mm=(-offs[j]).tolist(),
                        tile_centres_in_case_frame_mm=tiles.tolist(), tiles_in_pattern_mm=np.round(tiles - offs[j], 4).tolist(),
                        share_of_offsets_meeting_targets=float(ok.mean()))
            if plan is None:
                plan = this
            else:
                spare = this
                break
    out = dict(id=fid, target=target, mask_margin_mm=mask_margin, requested_mask_margin_mm=requested,
               best_share_held_at_requested_margin=share_at_requested, tile_diameter_mm=diameter, pitch_mm=[PITCH_X, PITCH_Y],
               offset_step_mm=step, fragment_volume_cm3=float(t.sum() * CELL ** 2 / 1000), marked_pixels=int(len(Qall)),
               share_of_offsets_where_lattice_holds_all=float(possible.mean()), best_share_held_by_lattice=float(held.max()),
               by_tile_count={str(a): b for a, b in by_k.items()})
    if plan is None:
        print(f"  NO placement holds all the important surface {mask_margin:g} mm inside a tile"
              + ("" if possible.any() else ": the lattice itself leaves gaps at that margin wherever it is put"))
        (outdir / "mosaic_plan" / f"{fid}_mosaic_plan_failed.json").write_text(json.dumps(out, indent=1))
        return None
    for name, q in (("plan", plan), ("with one more tile", spare)):
        if q:
            o = q["mosaic_centre_in_case_frame_mm"]
            print(f"  {name}: {q['tiles']} tiles, {q['coverage']:.2%} of the volume, important surface at least "
                  f"{q['mask_min_margin_mm']:.2f} mm inside (all marked pixels); mosaic centre at ({o[0]:+.2f}, {o[1]:+.2f}) mm "
                  f"in the case frame (move the case by ({-o[0]:+.2f}, {-o[1]:+.2f}) mm from centred); holds for position "
                  f"errors up to {q['tolerance_mm']:.1f} mm; tiles in the pattern {q['tiles_in_pattern_mm']}")
    out.update(plan)
    out["one_more_tile"] = spare
    (outdir / "mosaic_plan" / f"{fid}_mosaic_plan.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("ids", nargs="+", choices=rc.IDS + ["all"])
    ap.add_argument("--target", type=float, default=0.95, help="share of the fragment's volume to cover")
    ap.add_argument("--mask-margin", type=float, default=1.5,
                    help="how far inside the union of the tiles every point of the important surface must be, mm")
    ap.add_argument("--diameter", type=float, default=rc.MOSAIC_RING_MM[1], help="tile diameter, mm")
    ap.add_argument("--step", type=float, default=0.25, help="offset search step, mm")
    ap.add_argument("--out", required=True, type=Path, help="register_ir.py's output folder")
    args = ap.parse_args()
    (args.out / "mosaic_plan").mkdir(parents=True, exist_ok=True)
    for fid in (rc.IDS if "all" in args.ids else args.ids):
        run(fid, args.target, args.mask_margin, args.diameter, args.step, args.out)


if __name__ == "__main__":
    main()
