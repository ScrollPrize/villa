"""June scans at the PRE-COMMITTED threshold (THRESHOLD.md, 2026-12-30T03:21:40Z).

Scans, all at the committed rule (det_min <= 0 OR intra_angle > 120 OR
adj_angle > 120):
  1. The regenerated PR #3120 original (47f03ad) Hermite output.
  2. The raw June INPUT mesh (informative only).
Plus a measurement cross-check: signal values at the ground-truth quad
(1610, 6987) on the Hermite output and on a linear-method regeneration,
against the reviewer-published 176.17 deg (Hermite) / 45.28 deg (linear).

Run: python3 scan_june.py </dev/null
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from localizer import quad_signals, iter_block_signals, flag_quads  # noqa: E402

DET_TH, ANG_TH = 0.0, 120.0
GT_ROW, GT_COL = 1610, 6987
SPAN_ROWS = range(1610, 1612)     # rows 1610-1611
SPAN_COLS = range(6986, 6994)     # gap starting col 6986, 8 wide

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")


def scan_full(xyz, valid, label):
    flags_all, det_all = [], []
    total_complete = 0
    for r0, sig in iter_block_signals(xyz, valid, block_rows=256):
        fl = flag_quads(sig, DET_TH, ANG_TH)
        total_complete += int(sig["complete"].sum())
        rows, cols = np.nonzero(fl)
        if rows.size:
            flags_all.append(np.stack([rows + r0, cols], axis=1))
            det_all.append(np.stack([
                sig["det_min"][fl], sig["intra_angle"][fl], sig["adj_angle"][fl]
            ], axis=1))
    flags = np.concatenate(flags_all) if flags_all else np.empty((0, 2), int)
    vals = np.concatenate(det_all) if det_all else np.empty((0, 3), float)
    print(f"[{label}] complete quads: {total_complete}, flags: {len(flags)}")
    return flags, vals, total_complete


def report_gt(flags, vals, label):
    in_span = np.array([r in SPAN_ROWS and c in SPAN_COLS for r, c in flags]) \
        if len(flags) else np.empty(0, bool)
    exact = np.array([(r == GT_ROW and c == GT_COL) for r, c in flags]) \
        if len(flags) else np.empty(0, bool)
    print(f"[{label}] flags in GT span rows1610-1611 x cols6986-6993: {int(in_span.sum())}")
    print(f"[{label}] flag at exact GT quad (1610, 6987): {bool(exact.any())}")
    if in_span.any():
        for (r, c), v in zip(flags[in_span], vals[in_span]):
            print(f"    span flag quad ({r}, {c}): det={v[0]:.2f} intra={v[1]:.2f} adj={v[2]:.2f}")
    return int(in_span.sum()), bool(exact.any())


def main():
    out = {}

    # ---- 1. regenerated Hermite output ----
    rep = HERE / "june_repaired_47f03ad"
    xyz = np.stack([np.load(rep / f"{n}.npy") for n in "xyz"], axis=-1)
    valid = np.isfinite(xyz).all(-1) & (xyz != -1.0).all(-1)
    flags, vals, ncomp = scan_full(xyz, valid, "hermite_output")
    n_span, exact = report_gt(flags, vals, "hermite_output")
    np.savez(HERE / "june_flags_hermite.npz", flags=flags, values=vals)
    out["hermite_output"] = {"complete_quads": ncomp, "flags_total": int(len(flags)),
                             "flags_in_gt_span": n_span, "flag_at_gt_quad": exact}

    # signal values at the GT quad, from a centred crop (frame window intact)
    crop = xyz[1560:1660, 6930:7050]
    cv = valid[1560:1660, 6930:7050]
    sig = quad_signals(crop, cv)
    gr, gc = GT_ROW - 1560, GT_COL - 6930
    gt_vals = {k: float(sig[k][gr, gc]) for k in ("det_min", "intra_angle", "adj_angle")}
    print("hermite GT quad signals:", gt_vals)
    out["hermite_gt_quad_signals"] = gt_vals

    # ---- 2. raw June input ----
    planes = []
    for n in ("x.tif", "y.tif", "z.tif"):
        with Image.open(JUNE / n) as im:
            planes.append(np.asarray(im, dtype=np.float32))
    xi = np.stack(planes, axis=-1)
    vi = np.isfinite(xi).all(-1) & (xi != -1.0).all(-1)
    del planes
    flags_i, vals_i, ncomp_i = scan_full(xi, vi, "june_input")
    n_span_i, exact_i = report_gt(flags_i, vals_i, "june_input")
    np.savez(HERE / "june_flags_input.npz", flags=flags_i, values=vals_i)
    out["june_input"] = {"complete_quads": ncomp_i, "flags_total": int(len(flags_i)),
                         "flags_in_gt_span": n_span_i, "flag_at_gt_quad": exact_i}
    del xi, vi, xyz, valid

    # ---- 3. linear cross-check at the GT quad ----
    stub = types.ModuleType("tifffile")
    stub.imread = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
    stub.imwrite = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
    sys.modules["tifffile"] = stub
    import stripe_repair_47f03ad as sr
    meta = json.loads((JUNE / "meta.json").read_text())
    step = 1.0 / float(meta["scale"][0])
    planes = []
    for n in ("x.tif", "y.tif", "z.tif"):
        with Image.open(JUNE / n) as im:
            planes.append(np.asarray(im, dtype=np.float32))
    xo, yo, zo, st = sr.repair_tifxyz_arrays(
        *planes, sr.RepairConfig(method="linear", expected_step=step))
    print("linear regen repaired_vertices:", st.repaired_vertices)
    lin = np.stack([xo, yo, zo], axis=-1)
    lv = np.isfinite(lin).all(-1) & (lin != -1.0).all(-1)
    sig_l = quad_signals(lin[1560:1660, 6930:7050], lv[1560:1660, 6930:7050])
    gt_lin = {k: float(sig_l[k][gr, gc]) for k in ("det_min", "intra_angle", "adj_angle")}
    print("linear GT quad signals:", gt_lin)
    out["linear_gt_quad_signals"] = gt_lin
    out["linear_repaired_vertices"] = int(st.repaired_vertices)

    (HERE / "june_scan_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
