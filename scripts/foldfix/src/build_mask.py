"""FoldFix stage 2 — mask construction.

MASK RULE (exact):
  1. Seed quads S = the 38 stage-1 flagged quads (committed threshold:
     det_min <= 0 OR intra > 120 deg OR adj > 120 deg) that touch a
     repair-filled vertex (invalid in the June input, valid in the
     regenerated #3120 Hermite output).
  2. Degenerate class D: seed quads whose determinant is exactly 0 AND
     whose intra/adj normals are undefined (NaN). These are excluded from
     the mask (disclosed in RESULTS2): they sit on the grid's last quad
     row, their component shows NO orientation-reversed quad row under an
     external frame (orientation_probe.json), and a profile-transport
     refill there would be one-sided extrapolation past the mesh edge.
  3. For every filled component (8-connected) touched by S \\ D, take the
     component's seed quad rows; grow the defect band [qa, qb] from them:
     extend qa down / qb up one quad row at a time while the next quad row
     is seed-flagged in this component or orientation-reversed (external-
     frame mean dot < 0, orientation_probe.json). Stop at the first quad
     row that is neither.
  4. Mask vertices = filled vertices of the component whose vertex row
     lies in [qa, qb + 1] (the vertex rows the band's quads touch), across
     the component's full column extent.

Writes mask.npz (bool mask over the full grid) and mask_report.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")


def load_valid(source):
    if source == "input":
        planes = []
        for n in ("x.tif", "y.tif", "z.tif"):
            with Image.open(JUNE / n) as im:
                planes.append(np.asarray(im, dtype=np.float32))
        xyz = np.stack(planes, axis=-1)
    else:
        rep = HERE / "june_repaired_47f03ad"
        xyz = np.stack([np.load(rep / f"{n}.npy") for n in "xyz"], axis=-1)
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def main():
    vi = load_valid("input")
    vh = load_valid("hermite")
    filled = (~vi) & vh

    h = np.load(HERE / "june_flags_hermite.npz")
    hf, hv = h["flags"], h["values"]
    touch = np.array([filled[r:r + 2, c:c + 2].any() for r, c in hf])
    seeds = hf[touch]
    svals = hv[touch]
    degenerate = (svals[:, 0] == 0) & ~np.isfinite(svals[:, 1]) & ~np.isfinite(svals[:, 2])
    print("seeds:", len(seeds), "| degenerate (excluded):", int(degenerate.sum()))

    lab, _ = nd.label(filled, structure=np.ones((3, 3), int))
    probe = json.loads((HERE / "orientation_probe.json").read_text())
    # reversed quad rows per component from the probe sign runs
    reversed_rows = {}
    for cid, data in probe.items():
        s = set()
        for a, b, sign in data["sign_runs"]:
            if sign == -1:
                s.update(range(a, b + 1))
        reversed_rows[int(cid)] = s

    mask = np.zeros(filled.shape, bool)
    report = {"excluded_degenerate_quads": [[int(r), int(c)] for r, c in seeds[degenerate]],
              "regions": []}
    active = seeds[~degenerate]
    comp_ids = sorted({int(lab[r:r + 2, c:c + 2][filled[r:r + 2, c:c + 2]][0])
                       for r, c in active})
    for cid in comp_ids:
        comp = lab == cid
        ys, xs = np.nonzero(comp)
        seed_rows = sorted({int(r) for r, c in active
                            if cid in lab[r:r + 2, c:c + 2]})
        flagged_rows = set(seed_rows)
        qa, qb = min(seed_rows), max(seed_rows)
        rev = reversed_rows.get(cid, set())
        while (qa - 1) in flagged_rows or (qa - 1) in rev:
            qa -= 1
        while (qb + 1) in flagged_rows or (qb + 1) in rev:
            qb += 1
        rows_mask = np.zeros(filled.shape[0], bool)
        rows_mask[qa:qb + 2] = True        # vertex rows qa .. qb+1
        region = comp & rows_mask[:, None]
        n_v = int(region.sum())
        mask |= region
        vys, vxs = np.nonzero(region)
        report["regions"].append({
            "component": cid,
            "component_vertices": int(comp.sum()),
            "seed_quad_rows": seed_rows,
            "reversed_quad_rows": sorted(rev),
            "band_quad_rows": [qa, qb],
            "mask_vertices": n_v,
            "mask_vertex_rows": [int(vys.min()), int(vys.max())],
            "mask_vertex_cols": [int(vxs.min()), int(vxs.max())],
        })
        print(f"component {cid}: band quad rows {qa}-{qb}, mask vertices {n_v}")

    assert not (mask & vi).any(), "mask touches an input-valid vertex"
    print("total mask vertices:", int(mask.sum()),
          "| mask touches input-valid:", int((mask & vi).sum()),
          "| mask subset of filled:", bool((mask <= filled).all()))
    np.savez(HERE / "mask.npz", mask=mask)
    (HERE / "mask_report.json").write_text(json.dumps(report, indent=2))
    print("wrote mask.npz + mask_report.json")


if __name__ == "__main__":
    main()
