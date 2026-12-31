"""FoldFix stage 3 — run one refill variant end to end:
refill -> save -> witness -> rescan -> GT-quad signals.

Usage:
  python3 run_variant.py --method harmonic --anchors A \
      --mask mask.npz --out out_harmA --tag harmA </dev/null
  python3 run_variant.py --method plate --anchors B \
      --mask mask.npz --out out_plateB --tag plateB </dev/null
  python3 run_variant.py --method harmonic --anchors A \
      --mask mask_d1.npz --out out_harmA_d1 --tag harmA_d1 </dev/null

Per-region infeasibility under the chosen configuration (e.g. the
plate's window rule cannot express a rule-B hole) is recorded and the
region falls back to anchor rule A with the same method, so the
variant's rescan is complete; fallbacks are explicit in the summary.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from harmonic import refill_region  # noqa: E402

_FIT = HERE.parent / "vendor" / "scrollphase_repair_3135" / "fit.py"
if not _FIT.exists():
    _FIT = HERE / "scrollphase_repair_3135" / "fit.py"
spec = importlib.util.spec_from_file_location("fit3135", _FIT)
fit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit)


def regions_from_mask(mask):
    lab, _ = nd.label(mask, structure=np.ones((3, 3), int))
    regs = []
    for cid in sorted(set(np.unique(lab)) - {0}):
        ys, xs = np.nonzero(lab == cid)
        regs.append({"component": int(cid),
                     "mask_vertex_rows": [int(ys.min()), int(ys.max())],
                     "mask_vertex_cols": [int(xs.min()), int(xs.max())],
                     "mask_vertices": int(len(ys))})
    return regs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["plate", "harmonic"])
    ap.add_argument("--anchors", required=True, choices=["A", "B"])
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    xyz_h = ev.load_hermite()
    vh = ev.valid_of(xyz_h)
    xi = ev.load_input()
    vi = ev.valid_of(xi)
    del xi
    mask = np.load(HERE / args.mask)["mask"]
    assert not (mask & vi).any(), "mask touches an input-valid vertex"

    if args.mask == "mask.npz":
        report = json.loads((HERE / "mask_report.json").read_text())
        regions = report["regions"]
    else:
        regions = regions_from_mask(mask)

    fixed = xyz_h.copy()
    infos = []
    for region in regions:
        try:
            (wa, wb, ca, cb), mask_w, fill, info = refill_region(
                xyz_h, vh, vi, mask, region, args.method, args.anchors, fit)
            info["fallback"] = None
        except (RuntimeError, ValueError) as e:
            if args.anchors == "A":
                raise
            (wa, wb, ca, cb), mask_w, fill, info = refill_region(
                xyz_h, vh, vi, mask, region, args.method, "A", fit)
            info["fallback"] = f"{args.anchors} infeasible: {type(e).__name__}: {e}"
            print(f"region {region.get('component')}: rule B infeasible "
                  f"({e}); fell back to A")
        fixed[wa:wb, ca:cb][mask_w] = fill[mask_w].astype(np.float32)
        infos.append(info)
        print(f"region {info['component']}: {args.method}/{info['anchors']} "
              f"window {info['window_rows']}x{info['window_cols']} "
              f"hole {info['hole_knots']} mask {info['mask_knots']} "
              f"fill-vs-hermite mean {info['fill_vs_hermite_mean_vx']:.3f} vx")

    outdir = HERE / args.out
    outdir.mkdir(exist_ok=True)
    for k, n in enumerate("xyz"):
        np.save(outdir / f"{n}.npy", fixed[..., k])
    wit = ev.witness([fixed[..., k] for k in range(3)], mask, hermite=xyz_h)
    print("witness:", json.dumps(wit, indent=2))
    res = ev.rescan(fixed, args.tag)
    gt = ev.gt_quad_signals(fixed)
    print("rescan:", json.dumps({k: v for k, v in res.items()
                                 if k not in ("repair_flag_quads",
                                              "repair_flag_values",
                                              "all_flag_quads")}, indent=2))
    print("gt quads:", json.dumps(gt, indent=2))
    summary = {"tag": args.tag, "method": args.method, "anchors": args.anchors,
               "mask_file": args.mask, "regions": infos, "witness": wit,
               "rescan": res, "gt_quads": gt}
    (HERE / f"variant_{args.tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {outdir}/ + variant_{args.tag}.json")


if __name__ == "__main__":
    main()
