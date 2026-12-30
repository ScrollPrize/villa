"""FoldFix witness proof.

Default pairing is the stage-3 final configuration behind the published
report (evidence/witness_report.json): mask_final.npz (112 knots) against
the dilated plate output in out_plateA_d1. (Earlier stage-2 defaults —
mask.npz and june_fixed — reproduce the superseded stage-2 report.)

Compares, vertex by vertex over the full grid:
  input vs fixed:  every vertex valid in the June INPUT must be
                   bit-identical in the fixed output (target: 0 moved).
  hermite vs fixed outside the mask: must be bit-identical (the refill
                   writes only mask knots).
Also reports validity bookkeeping: input-valid preserved, filled counts.
Plane-by-plane passes to bound memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")


def plane(source, name):
    if source == "input":
        with Image.open(JUNE / f"{name}.tif") as im:
            return np.asarray(im, dtype=np.float32)
    if source == "hermite":
        return np.load(HERE / "june_repaired_47f03ad" / f"{name}.npy")
    return np.load(HERE / "out_plateA_d1" / f"{name}.npy")


def main():
    mask = np.load(HERE / "mask_final.npz")["mask"]
    valid_in = np.ones(mask.shape, bool)
    valid_h = np.ones(mask.shape, bool)
    valid_f = np.ones(mask.shape, bool)
    diff_in = np.zeros(mask.shape, bool)     # fixed != input, any plane
    diff_h = np.zeros(mask.shape, bool)      # fixed != hermite, any plane
    for n in "xyz":
        pi, ph, pf = plane("input", n), plane("hermite", n), plane("fixed", n)
        for acc, p in ((valid_in, pi), (valid_h, ph), (valid_f, pf)):
            acc &= np.isfinite(p) & (p != -1.0)
        diff_in |= pf != pi
        diff_h |= pf != ph
        del pi, ph, pf
    filled_h = (~valid_in) & valid_h
    filled_f = (~valid_in) & valid_f
    moved_in = valid_in & diff_in
    changed_outside = (~mask) & diff_h
    changed_inside = mask & diff_h
    out = {
        "input_valid_vertices": int(valid_in.sum()),
        "input_valid_moved_in_fixed": int(moved_in.sum()),
        "input_valid_bit_identical": int((valid_in & ~diff_in).sum()),
        "changed_outside_mask_vs_hermite": int(changed_outside.sum()),
        "mask_vertices": int(mask.sum()),
        "mask_vertices_changed_vs_hermite": int(changed_inside.sum()),
        "filled_vertices_hermite": int(filled_h.sum()),
        "filled_vertices_fixed": int(filled_f.sum()),
        "still_invalid_fixed": int((~valid_f).sum()),
        "mask_subset_of_filled": bool((mask <= filled_h).all()),
    }
    print(json.dumps(out, indent=2))
    (HERE / "witness_report.json").write_text(json.dumps(out, indent=2))
    print("wrote witness_report.json")


if __name__ == "__main__":
    main()
