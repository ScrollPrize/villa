"""FoldFix stage 2 — refill of the masked spans.

Method (adaptation of PR #3135's Scrollphase Repair, disclosed as such):
  - The #3135 pipeline code was fetched from sa6ag9/villa branch
    scrollphase-repair-1.0.0 (scripts/scrollphase-repair). Its full
    `offsets()` cannot run here: the depth-profile stage samples an M7
    surface-prediction VOLUME for PHerc. 1447, and no matching volume for
    PHercParis4 is in custody.
  - What runs verbatim from #3135 is its geometry stage, fit.geometry():
    the clamped plate (biharmonic L^2 solve) plus the bounded curvature
    extension. METHOD.md's own ablation: plate alone 73.34% within-3-
    voxels on the public benchmark, curvature extension alone 75.31%,
    vs 69.39% for the published M7 repair.
  - The profile stage is adapted to mesh evidence, following the
    published description's structure (transport a measured depth
    deviation through the patch): hold out the nearest traced
    (input-valid) knots in the gap columns (up to 3 rows above and 3
    below the mask band), solve the same plate with them held out, and
    measure the deviation D = true - plate_initial at those knots. D is
    interpolated along the row direction per column and added to the
    base fill at the mask knots. Where no traced knots exist within the
    window (component 902's stripe is filled for 152 rows), the refill
    is the geometry stage alone and the report says so.

Window rule (uniform): grow a symmetric collar around the region's mask
bbox from 4 upward until every hole knot H = mask + still-invalid knots
inside the window lies inside the window's 4-knot inset (fit.geometry's
requirement) and both window dims are within [9, 72]. Only mask knots
are written to the output; auxiliary hole knots are solved as unknowns
(boundary scaffolding) and remain -1 in the output, exactly as in the
Hermite output.

Output: june_fixed/{x,y,z}.npy (float32) + refill_report.json.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")

_FIT = HERE.parent / "vendor" / "scrollphase_repair_3135" / "fit.py"
if not _FIT.exists():
    _FIT = HERE / "scrollphase_repair_3135" / "fit.py"
spec = importlib.util.spec_from_file_location("fit3135", _FIT)
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


def load(source):
    if source == "input":
        planes = []
        for n in ("x.tif", "y.tif", "z.tif"):
            with Image.open(JUNE / n) as im:
                planes.append(np.asarray(im, dtype=np.float32))
        return np.stack(planes, axis=-1)
    rep = HERE / "june_repaired_47f03ad"
    return np.stack([np.load(rep / f"{n}.npy") for n in "xyz"], axis=-1)


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def find_window(mask, valid_h, r0, r1, c0, c1):
    """Smallest symmetric collar (4..40) such that H = mask + invalid
    knots in the window lies inside the window's 4-knot inset and dims
    are within [9, 72]. Returns (wa, wb, ca, cb, H_local)."""
    Hh, Ww = mask.shape
    for collar in range(4, 41):
        wa, wb = max(0, r0 - collar), min(Hh, r1 + collar + 1)
        ca, cb = max(0, c0 - collar), min(Ww, c1 + collar + 1)
        if not (9 <= wb - wa <= 72 and 9 <= cb - ca <= 72):
            continue
        hole = mask[wa:wb, ca:cb] | ~valid_h[wa:wb, ca:cb]
        ys, xs = np.nonzero(hole)
        if (ys.min() >= 4 and ys.max() <= (wb - wa) - 5
                and xs.min() >= 4 and xs.max() <= (cb - ca) - 5):
            return wa, wb, ca, cb, hole
    raise RuntimeError("no window satisfies the inset rule")


def refill_region(xyz_h, valid_h, valid_i, mask, region):
    r0, r1 = region["mask_vertex_rows"]
    c0, c1 = region["mask_vertex_cols"]
    wa, wb, ca, cb, hole = find_window(mask, valid_h, r0, r1, c0, c1)
    chart = xyz_h[wa:wb, ca:cb].astype(np.float64)
    mask_w = mask[wa:wb, ca:cb]
    aux = hole & ~mask_w
    chart_in = chart.copy()
    chart_in[hole] = -1.0
    plate, initial, normals = fit.geometry(chart_in, hole)

    # --- profile stage: hold out traced knots in the gap columns ---
    vi_w = valid_i[wa:wb, ca:cb]
    gap_cols = np.zeros(chart.shape[1], bool)
    gap_cols[c0 - ca:c1 - ca + 1] = True
    cand = vi_w & gap_cols[None, :] & ~hole
    band_lo, band_hi = r0 - wa, r1 - wa       # mask vertex rows, local
    rows_with = np.nonzero(cand.any(axis=1))[0]
    above = sorted([r for r in rows_with if r < band_lo], reverse=True)[:3]
    below = sorted([r for r in rows_with if r > band_hi])[:3]
    prof = np.zeros(chart.shape[:2], bool)
    for r in above + below:
        prof[r] = cand[r]
    fill = initial.copy()
    prof_info = {"profile_rows_above": [int(r + wa) for r in above],
                 "profile_rows_below": [int(r + wa) for r in below],
                 "profile_knots": int(prof.sum())}
    if prof.any():
        hole2 = hole | prof
        chart2 = chart.copy()
        chart2[hole2] = -1.0
        _, initial2, _ = fit.geometry(chart2, hole2)
        dev = chart - initial2            # deviation at profile knots
        mys, mxs = np.nonzero(mask_w)
        dists_a, dists_b = [], []
        for r, c in zip(mys, mxs):
            col = np.nonzero(prof[:, c])[0]
            a_rows = [q for q in col if q < r]
            b_rows = [q for q in col if q > r]
            da = dev[a_rows[-3:], c].mean(axis=0) if a_rows else None
            db = dev[b_rows[:3], c].mean(axis=0) if b_rows else None
            ra = float(np.mean(a_rows[-3:])) if a_rows else None
            rb = float(np.mean(b_rows[:3])) if b_rows else None
            if da is not None:
                dists_a.append(r - ra)
            if db is not None:
                dists_b.append(rb - r)
            if da is not None and db is not None:
                w = (r - ra) / (rb - ra)
                fill[r, c] = initial[r, c] + (1 - w) * da + w * db
            elif da is not None:
                fill[r, c] = initial[r, c] + da
            elif db is not None:
                fill[r, c] = initial[r, c] + db
        prof_info["bracket_dist_above"] = (
            [float(np.min(dists_a)), float(np.max(dists_a))] if dists_a else None)
        prof_info["bracket_dist_below"] = (
            [float(np.min(dists_b)), float(np.max(dists_b))] if dists_b else None)
    delta_profile = np.linalg.norm(fill[mask_w] - initial[mask_w], axis=-1)
    delta_hermite = np.linalg.norm(fill[mask_w] - chart[mask_w], axis=-1)
    return (wa, wb, ca, cb), mask_w, fill, {
        "component": region["component"],
        "window_rows": [wa, wb - 1], "window_cols": [ca, cb - 1],
        "hole_knots": int(hole.sum()), "aux_hole_knots": int(aux.sum()),
        "mask_knots": int(mask_w.sum()),
        **prof_info,
        "profile_stage_max_shift_vx": float(delta_profile.max()),
        "profile_stage_mean_shift_vx": float(delta_profile.mean()),
        "fill_vs_hermite_max_vx": float(delta_hermite.max()),
        "fill_vs_hermite_mean_vx": float(delta_hermite.mean()),
    }


def main():
    xyz_h = load("hermite")
    vh = valid_of(xyz_h)
    xyz_i = load("input")
    vi = valid_of(xyz_i)
    del xyz_i
    mask = np.load(HERE / "mask.npz")["mask"]
    report = json.loads((HERE / "mask_report.json").read_text())
    fixed = xyz_h.copy()
    out = {"regions": []}
    for region in report["regions"]:
        (wa, wb, ca, cb), mask_w, fill, info = refill_region(
            xyz_h, vh, vi, mask, region)
        fixed[wa:wb, ca:cb][mask_w] = fill[mask_w].astype(np.float32)
        out["regions"].append(info)
        print(f"component {info['component']}: window rows {info['window_rows']} "
              f"cols {info['window_cols']}, hole {info['hole_knots']} "
              f"(aux {info['aux_hole_knots']}), mask {info['mask_knots']}, "
              f"profile knots {info['profile_knots']}, "
              f"profile shift max {info['profile_stage_max_shift_vx']:.2f} vx, "
              f"fill vs hermite mean {info['fill_vs_hermite_mean_vx']:.2f} vx")
    outdir = HERE / "june_fixed"
    outdir.mkdir(exist_ok=True)
    for k, n in enumerate("xyz"):
        np.save(outdir / f"{n}.npy", fixed[..., k])
    (HERE / "refill_report.json").write_text(json.dumps(out, indent=2))
    print("wrote june_fixed/ + refill_report.json")


if __name__ == "__main__":
    main()
