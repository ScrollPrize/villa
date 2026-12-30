"""FoldFix stage 3 — final mask: the stage-2 grown-band mask dilated
by one knot and intersected with the repair-filled set (Knights' d=1
span, adopted under STAGE3-RULES.md R4 after it strictly reduced
repair-touching flags 33 -> 18 with no new flags and an exact
witness). Dilation can never touch an input-valid vertex: the result
is a subset of the filled set by construction, and asserted."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402


def main():
    vh = ev.valid_of(ev.load_hermite())
    xi = ev.load_input()
    vi = ev.valid_of(xi)
    del xi
    filled = (~vi) & vh
    base = np.load(HERE / "mask.npz")["mask"]
    d1 = nd.binary_dilation(base, structure=np.ones((3, 3), bool)) & filled
    assert not (d1 & vi).any(), "final mask touches an input-valid vertex"
    lab, _ = nd.label(d1, structure=np.ones((3, 3), int))
    regions = []
    for cid in sorted(set(np.unique(lab)) - {0}):
        ys, xs = np.nonzero(lab == cid)
        regions.append({"component": int(cid),
                        "mask_vertices": int(len(ys)),
                        "mask_vertex_rows": [int(ys.min()), int(ys.max())],
                        "mask_vertex_cols": [int(xs.min()), int(xs.max())]})
    out = {"base_mask_vertices": int(base.sum()),
           "final_mask_vertices": int(d1.sum()),
           "extra_vertices_vs_stage2": int((d1 & ~base).sum()),
           "regions": regions}
    print(json.dumps(out, indent=2))
    np.savez(HERE / "mask_final.npz", mask=d1)
    (HERE / "mask_final_report.json").write_text(json.dumps(out, indent=2))
    print("wrote mask_final.npz + mask_final_report.json")


if __name__ == "__main__":
    main()
