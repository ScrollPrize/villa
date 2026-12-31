"""FoldFix stage 2 — rescan of the fixed output at the SAME pre-committed
threshold (det_min <= 0 OR intra > 120 OR adj > 120), reusing stage 1's
scanner. Classifies flags by provenance against the fixed output:
touching a filled vertex (invalid in input, valid in fixed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from scan_june import scan_full  # noqa: E402

JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")


def load(source):
    if source == "input":
        planes = []
        for n in ("x.tif", "y.tif", "z.tif"):
            with Image.open(JUNE / n) as im:
                planes.append(np.asarray(im, dtype=np.float32))
        return np.stack(planes, axis=-1)
    return np.stack([np.load(HERE / "june_fixed" / f"{n}.npy")
                     for n in "xyz"], axis=-1)


def valid_of(xyz):
    return np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)


def main():
    xi = load("input")
    vi = valid_of(xi)
    del xi
    xf = load("fixed")
    vf = valid_of(xf)
    filled_f = (~vi) & vf
    flags, vals, ncomp = scan_full(xf, vf, "fixed_output")
    np.savez(HERE / "june_flags_fixed.npz", flags=flags, values=vals)
    touch = np.array([filled_f[r:r + 2, c:c + 2].any() for r, c in flags]) \
        if len(flags) else np.empty(0, bool)
    rep_flags = flags[touch] if len(flags) else flags
    rep_vals = vals[touch] if len(flags) else vals

    def in_box(fs, r0, r1, c0, c1):
        if not len(fs):
            return 0
        return int(((fs[:, 0] >= r0) & (fs[:, 0] <= r1)
                    & (fs[:, 1] >= c0) & (fs[:, 1] <= c1)).sum())

    gt_span = [f for f in rep_flags if f[0] in (1610, 1611) and 6986 <= f[1] <= 6993]
    out = {
        "complete_quads": ncomp,
        "flags_total": int(len(flags)),
        "flags_touching_filled": int(touch.sum()),
        "gt_span_repair_flags": len(gt_span),
        "gt_quad_flagged": bool(any((f == [1610, 6987]).all() for f in rep_flags)),
        "repair_flags_in_902_bbox": in_box(rep_flags, 1613, 1616, 5909, 5915),
        "repair_flags_in_933_bbox": in_box(rep_flags, 1604, 1604, 8062, 8069),
        "repair_flags_last_row_2374": in_box(rep_flags, 2374, 2374, 0, 9267),
        "repair_flag_quads": [[int(r), int(c)] for r, c in rep_flags],
        "repair_flag_values": [[float(v) for v in row] for row in rep_vals],
    }
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("repair_flag_quads", "repair_flag_values")},
                     indent=2))
    print("remaining repair-touching quads:", out["repair_flag_quads"])
    (HERE / "rescan_report.json").write_text(json.dumps(out, indent=2))
    print("wrote june_flags_fixed.npz + rescan_report.json")


if __name__ == "__main__":
    main()
