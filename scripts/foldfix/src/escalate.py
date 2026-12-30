"""FoldFix stage 3 — R3 cluster escalation (one shot, pre-committed in
STAGE3-RULES.md): if the shipped refill leaves repair-touching flags
in component 902, re-bridge the WHOLE filled component with a
harmonic solve anchored only on traced knots (bbox + 2 collar;
non-component, non-traced knots excluded from the stencil), on top of
the shipped stage-2 output. Adoption test (R3): component-902 repair
flags reach 0, no new flags anywhere versus the shipped rescan,
witness exact against the escalation mask."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from harmonic import harmonic_fill  # noqa: E402


def main():
    xyz_h = ev.load_hermite()
    vh = ev.valid_of(xyz_h)
    xi = ev.load_input()
    vi = ev.valid_of(xi)
    del xi
    filled = (~vi) & vh
    lab, _ = nd.label(filled, structure=np.ones((3, 3), int))
    cid = int(lab[1613, 5910])
    comp = lab == cid
    ys, xs = np.nonzero(comp)
    print(f"component at (1613,5910): id {cid}, knots {int(comp.sum())}, "
          f"rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()}")
    r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()
    wa, wb = max(0, r0 - 2), min(comp.shape[0], r1 + 3)
    ca, cb = max(0, c0 - 2), min(comp.shape[1], c1 + 3)
    chart = xyz_h[wa:wb, ca:cb].astype(np.float64)
    unk = comp[wa:wb, ca:cb]
    anc = vi[wa:wb, ca:cb]
    fill = harmonic_fill(chart, unk, anc)
    delta = np.linalg.norm(fill[unk] - chart[unk], axis=-1)
    print(f"escalation solve: window rows {wa}-{wb - 1} cols {ca}-{cb - 1}, "
          f"unknowns {int(unk.sum())}, anchors {int(anc.sum())}, "
          f"fill-vs-hermite mean {delta.mean():.3f} max {delta.max():.3f} vx")

    base = np.stack([np.load(HERE / "june_fixed" / f"{n}.npy")
                     for n in "xyz"], axis=-1)
    fixed = base.copy()
    fixed[wa:wb, ca:cb][unk] = fill[unk].astype(np.float32)

    mask2 = np.load(HERE / "mask.npz")["mask"]
    esc_mask = mask2 | comp
    outdir = HERE / "out_escalated"
    outdir.mkdir(exist_ok=True)
    for k, n in enumerate("xyz"):
        np.save(outdir / f"{n}.npy", fixed[..., k])
    np.savez(HERE / "mask_escalated.npz", mask=esc_mask)
    wit = ev.witness([fixed[..., k] for k in range(3)], esc_mask, hermite=xyz_h)
    print("witness:", json.dumps(wit, indent=2))
    res = ev.rescan(fixed, "escalated")
    sh = np.load(HERE / "june_flags_fixed.npz")
    shipped_all = [[int(r), int(c)] for r, c in sh["flags"]]
    shipped_rep = json.loads(
        (HERE / "rescan_report.json").read_text())["repair_flag_quads"]
    new_flags = [q for q in res["all_flag_quads"] if q not in shipped_all]
    new_rep = [q for q in res["repair_flag_quads"] if q not in shipped_rep]
    out = {"component": cid, "component_knots": int(comp.sum()),
           "component_rows": [int(r0), int(r1)],
           "component_cols": [int(c0), int(c1)],
           "window_rows": [int(wa), int(wb - 1)],
           "window_cols": [int(ca), int(cb - 1)],
           "anchors_in_window": int(anc.sum()),
           "fill_vs_hermite_mean_vx": float(delta.mean()),
           "fill_vs_hermite_max_vx": float(delta.max()),
           "witness": wit, "rescan": res,
           "new_flags_vs_shipped": new_flags,
           "new_repair_flags_vs_shipped": new_rep,
           "adopted": bool(res["repair_flags_in_902_bbox"] == 0
                           and not new_flags
                           and wit["input_valid_moved_in_fixed"] == 0
                           and wit["changed_outside_mask_vs_hermite"] == 0)}
    print("rescan:", json.dumps({k: v for k, v in res.items()
                                 if k not in ("repair_flag_quads",
                                              "repair_flag_values",
                                              "all_flag_quads")}, indent=2))
    print("new flags vs shipped:", new_flags)
    print("ADOPTED:", out["adopted"])
    (HERE / "escalation_report.json").write_text(json.dumps(out, indent=2))
    print("wrote out_escalated/ + escalation_report.json + mask_escalated.npz")


if __name__ == "__main__":
    main()
