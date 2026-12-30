"""Planted controls for the FoldFix localizer.

Synthetic tifxyz-style grids with:
  (a) planted mesh folds of known location (two mechanisms), and
  (b) clean, fold-free controls, including a tight-winding spiral sheet.

No June-derived data is used anywhere in this script. Detector operating
points are chosen from these controls only.

Run: python3 controls.py </dev/null   ->  writes control_results.json
"""

from __future__ import annotations

import json
import numpy as np

from localizer import quad_signals, flag_quads

rng = np.random.default_rng(20261229)
STEP = 20.0  # voxels, matching the June mesh step


def wavy_sheet(H=500, W=900):
    """Smooth height-graph sheet: folds are impossible by construction."""
    r, c = np.mgrid[0:H, 0:W].astype(np.float64)
    x = c * STEP + 30.0 * np.sin(r * 0.021)
    y = r * STEP + 30.0 * np.cos(c * 0.017)
    z = 120.0 * np.sin(c * 0.011) * np.cos(r * 0.013) + 60.0 * np.sin(r * 0.030)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def spiral_sheet(rows=1600, cols=400, pitch=26.0, r_in=60.0, dtheta=0.08):
    """Tight-winding Archimedean spiral sheet (scroll-like), fold-free.

    Rows run along the spiral, columns along the scroll axis. Windings are
    `pitch` voxels apart radially; inner radius 60 vx gives the tightest
    curvature. No folds by construction.
    """
    theta = dtheta * np.arange(rows, dtype=np.float64)
    radius = r_in + pitch * theta / (2.0 * np.pi)
    cx = radius * np.cos(theta)
    cy = radius * np.sin(theta)
    x = np.repeat(cx[:, None], cols, axis=1)
    y = np.repeat(cy[:, None], cols, axis=1)
    z = np.repeat((STEP * np.arange(cols, dtype=np.float64))[None, :], rows, axis=0)
    z = z + 6.0 * np.sin(theta)[:, None]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def plant_crease(xyz, r0, c0, c1, flip=0.92):
    """June-like crease: the strip row r0+1 across cols [c0, c1) is reflected
    back over row r0, so the strip doubles back across its shared edge.
    Returns the ground-truth quad mask."""
    out = xyz.copy()
    strip = out[r0 + 1, c0:c1].astype(np.float64)
    hinge = out[r0, c0:c1].astype(np.float64)
    out[r0 + 1, c0:c1] = (hinge - flip * (strip - hinge)).astype(np.float32)
    H, W = xyz.shape[:2]
    gt = np.zeros((H - 1, W - 1), bool)
    gt[r0:r0 + 2, c0 - 1:c1] = True   # quads touching flipped vertices
    return out, gt


def plant_reflect(xyz, r0, r1, c0, c1):
    """Reflect the patch rows [r0, r1) x cols [c0, c1) across the plane
    through column c0 along the local column direction: the patch doubles
    back over the columns before it. Returns the ground-truth quad mask
    (patch quads plus the 1-ring that shares their vertices)."""
    out = xyz.copy()
    patch = out[r0:r1, c0:c1].astype(np.float64)
    p0 = out[(r0 + r1) // 2, c0].astype(np.float64)
    u = out[(r0 + r1) // 2, c0 + 4].astype(np.float64) - out[(r0 + r1) // 2, c0 - 4].astype(np.float64)
    u /= np.linalg.norm(u)
    rel = patch - p0
    out[r0:r1, c0:c1] = (patch - 2.0 * np.einsum("...i,i->...", rel, u)[..., None] * u).astype(np.float32)
    H, W = xyz.shape[:2]
    gt = np.zeros((H - 1, W - 1), bool)
    gt[max(0, r0 - 1):r1, max(0, c0 - 1):c1] = True
    return out, gt


def summarise(name, signals, gt=None):
    det = signals["det_min"]
    intra = signals["intra_angle"]
    adj = signals["adj_angle"]
    complete = signals["complete"]
    res = {
        "grid_quads": int(complete.size),
        "complete_quads": int(complete.sum()),
        "det_min_over_complete": float(np.nanmin(det[complete])) if complete.any() else None,
        "det_le0_quads": int((np.isfinite(det) & (det <= 0)).sum()),
        "intra_max_deg": float(np.nanmax(intra)) if np.isfinite(intra).any() else None,
        "adj_max_deg": float(np.nanmax(adj)) if np.isfinite(adj).any() else None,
    }
    for th in (90, 100, 110, 120, 130, 140, 150):
        ang = (np.isfinite(intra) & (intra > th)) | (np.isfinite(adj) & (adj > th))
        res[f"angle_gt{th}_quads"] = int(ang.sum())
    if gt is not None:
        res["gt_quads"] = int(gt.sum())
        for label, fl in (
            ("det", np.isfinite(det) & (det <= 0)),
            ("angle120", (np.isfinite(intra) & (intra > 120)) | (np.isfinite(adj) & (adj > 120))),
            ("det_or_angle120", flag_quads(signals, 0.0, 120.0)),
        ):
            tp = int((fl & gt).sum())
            res[f"{label}_gt_recall"] = tp / max(int(gt.sum()), 1)
            res[f"{label}_flags_outside_gt"] = int((fl & ~gt).sum())
            res[f"{label}_flags_total"] = int(fl.sum())
    print(f"== {name}: " + json.dumps(res))
    return res


def main():
    results = {}

    clean = wavy_sheet()
    valid = np.ones(clean.shape[:2], bool)
    results["clean_wavy"] = summarise("clean_wavy", quad_signals(clean, valid))

    spiral = spiral_sheet()
    valid_s = np.ones(spiral.shape[:2], bool)
    results["clean_spiral_tight"] = summarise("clean_spiral_tight", quad_signals(spiral, valid_s))

    # Planted creases on a wavy sheet (June-like mechanism)
    folded = wavy_sheet()
    gt_any = np.zeros((folded.shape[0] - 1, folded.shape[1] - 1), bool)
    plants = []
    for (r0, c0, c1) in [(80, 100, 108), (200, 400, 408), (350, 700, 708),
                         (120, 600, 620), (420, 250, 262), (260, 60, 71)]:
        folded, gt = plant_crease(folded, r0, c0, c1)
        gt_any |= gt
        plants.append({"type": "crease", "row": r0, "cols": [c0, c1], "gt_quads": int(gt.sum())})
    sig = quad_signals(folded, valid)
    res = summarise("planted_crease", sig, gt_any)
    det_fl = np.isfinite(sig["det_min"]) & (sig["det_min"] <= 0)
    ang_fl = flag_quads(sig, 0.0, 120.0)
    for p in plants:
        r0, (c0, c1) = p["row"], p["cols"]
        region = np.zeros_like(gt_any); region[r0:r0 + 2, c0 - 1:c1] = True
        p["det_detected"] = bool((det_fl & region).any())
        p["rule_detected"] = bool((ang_fl & region).any())
    res["plants"] = plants
    results["planted_crease"] = res

    # Planted reflection patches on a fresh wavy sheet
    folded2 = wavy_sheet()
    gt_any2 = np.zeros_like(gt_any)
    plants2 = []
    for (r0, r1, c0, c1) in [(60, 90, 150, 190), (300, 345, 500, 560),
                             (150, 175, 750, 790), (400, 430, 80, 130)]:
        folded2, gt = plant_reflect(folded2, r0, r1, c0, c1)
        gt_any2 |= gt
        plants2.append({"type": "reflect", "rows": [r0, r1], "cols": [c0, c1], "gt_quads": int(gt.sum())})
    sig2 = quad_signals(folded2, valid)
    res2 = summarise("planted_reflect", sig2, gt_any2)
    det_fl2 = np.isfinite(sig2["det_min"]) & (sig2["det_min"] <= 0)
    ang_fl2 = flag_quads(sig2, 0.0, 120.0)
    for p in plants2:
        (r0, r1), (c0, c1) = p["rows"], p["cols"]
        region = np.zeros_like(gt_any2); region[max(0, r0 - 1):r1, max(0, c0 - 1):c1] = True
        p["det_detected"] = bool((det_fl2 & region).any())
        p["rule_detected"] = bool((ang_fl2 & region).any())
    res2["plants"] = plants2
    results["planted_reflect"] = res2

    with open("control_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("wrote control_results.json")


if __name__ == "__main__":
    main()
