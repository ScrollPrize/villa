"""FoldFix stage 3 — FINAL shipped refill: plate (PR #3135's
geometry stage, fit.geometry verbatim) at anchor rule A on the final
mask (mask_final.npz). Writes the canonical outputs: june_fixed/,
refill_final_report.json, witness_report.json, rescan_report.json,
june_flags_fixed.npz. Method choice and mask are the stage-3
pre-committed outcomes (STAGE3-RULES.md R1/R4, RESULTS3.md)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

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


def main():
    xyz_h = ev.load_hermite()
    vh = ev.valid_of(xyz_h)
    xi = ev.load_input()
    vi = ev.valid_of(xi)
    del xi
    mask = np.load(HERE / "mask_final.npz")["mask"]
    report = json.loads((HERE / "mask_final_report.json").read_text())
    fixed = xyz_h.copy()
    infos = []
    for region in report["regions"]:
        (wa, wb, ca, cb), mask_w, fill, info = refill_region(
            xyz_h, vh, vi, mask, region, "plate", "A", fit)
        fixed[wa:wb, ca:cb][mask_w] = fill[mask_w].astype(np.float32)
        infos.append(info)
        print(f"region {info['component']}: window {info['window_rows']}x"
              f"{info['window_cols']} hole {info['hole_knots']} "
              f"mask {info['mask_knots']} fill-vs-hermite mean "
              f"{info['fill_vs_hermite_mean_vx']:.3f} vx")
    outdir = HERE / "june_fixed"
    outdir.mkdir(exist_ok=True)
    for k, n in enumerate("xyz"):
        np.save(outdir / f"{n}.npy", fixed[..., k])
    (HERE / "refill_final_report.json").write_text(
        json.dumps({"method": "plate", "anchors": "A",
                    "mask": "mask_final.npz", "regions": infos}, indent=2))

    wit = ev.witness([fixed[..., k] for k in range(3)], mask, hermite=xyz_h)
    print("witness:", json.dumps(wit, indent=2))
    (HERE / "witness_report.json").write_text(json.dumps(wit, indent=2))
    res = ev.rescan(fixed, "final")
    vf = ev.valid_of(fixed)
    from scan_june import scan_full
    flags, vals, _ = scan_full(fixed, vf, "final_npz")
    np.savez(HERE / "june_flags_fixed.npz", flags=flags, values=vals)
    print("rescan:", json.dumps({k: v for k, v in res.items()
                                 if k not in ("repair_flag_quads",
                                              "repair_flag_values",
                                              "all_flag_quads")}, indent=2))
    print("remaining repair-touching quads:", res["repair_flag_quads"])
    (HERE / "rescan_report.json").write_text(json.dumps(res, indent=2))
    gt = ev.gt_quad_signals(fixed)
    print("gt quads:", json.dumps(gt, indent=2))
    (HERE / "gt_final.json").write_text(json.dumps(gt, indent=2))
    print("wrote june_fixed/ + refill_final_report.json + witness_report.json"
          " + rescan_report.json + gt_final.json")


if __name__ == "__main__":
    main()
