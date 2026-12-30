"""Overlap / provenance analysis of the June flag sets (post-scan bookkeeping).

Classifies each Hermite-output flag by which signal fired and whether the
quad touches a repair-filled vertex; compares against the input flag set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
JUNE = Path.home() / ("workspace/vesuvius-builds/foldfix-gate/june-mesh/"
                      "20260623143441-on-20260411134726-2.4um.tifxyz")

h = np.load(HERE / "june_flags_hermite.npz")
i = np.load(HERE / "june_flags_input.npz")
hf, hv = h["flags"], h["values"]
inf, inv = i["flags"], i["values"]

hset = set(map(tuple, hf.tolist()))
iset = set(map(tuple, inf.tolist()))
print("hermite flags:", len(hset), "| input flags:", len(iset),
      "| shared:", len(hset & iset), "| hermite-only:", len(hset - iset),
      "| input-only:", len(iset - hset))

det_f = hv[:, 0] <= 0
intra_f = hv[:, 1] > 120
adj_f = hv[:, 2] > 120
print("hermite flags by signal: det<=0:", int(det_f.sum()),
      "| intra>120:", int(intra_f.sum()), "| adj>120:", int(adj_f.sum()))
idet = inv[:, 0] <= 0
iintra = inv[:, 1] > 120
iadj = inv[:, 2] > 120
print("input flags by signal:   det<=0:", int(idet.sum()),
      "| intra>120:", int(iintra.sum()), "| adj>120:", int(iadj.sum()))

# provenance: does the flagged quad touch a vertex the repair filled?
rep = HERE / "june_repaired_47f03ad"
xo = np.load(rep / "x.npy")
with Image.open(JUNE / "x.tif") as im:
    xi = np.asarray(im, dtype=np.float32)
filled = (xi == -1.0) & (xo != -1.0)   # invalid in input, valid in output
print("repair-filled vertices:", int(filled.sum()))
touch = np.zeros(len(hf), bool)
for k, (r, c) in enumerate(hf):
    touch[k] = filled[r:r + 2, c:c + 2].any()
print("hermite flags touching a filled vertex:", int(touch.sum()),
      "| not touching:", int((~touch).sum()))

# where are the hermite-only flags? coarse distribution
ho = np.array(sorted(hset - iset)) if hset - iset else np.empty((0, 2), int)
if len(ho):
    print("hermite-only flags: rows", ho[:, 0].min(), "-", ho[:, 0].max(),
          "| cols", ho[:, 1].min(), "-", ho[:, 1].max(), "| count", len(ho))
# input flag clustering: unique rows with many flags
rows, counts = np.unique(inf[:, 0], return_counts=True)
top = np.argsort(counts)[::-1][:5]
print("input flags, busiest rows:", [(int(rows[t]), int(counts[t])) for t in top])
rows, counts = np.unique(hf[:, 0], return_counts=True)
top = np.argsort(counts)[::-1][:5]
print("hermite flags, busiest rows:", [(int(rows[t]), int(counts[t])) for t in top])

json.dump({
    "hermite_flags": len(hset), "input_flags": len(iset),
    "shared": len(hset & iset), "hermite_only": len(hset - iset),
    "input_only": len(iset - hset),
    "hermite_by_signal": {"det": int(det_f.sum()), "intra": int(intra_f.sum()),
                          "adj": int(adj_f.sum())},
    "input_by_signal": {"det": int(idet.sum()), "intra": int(iintra.sum()),
                        "adj": int(iadj.sum())},
    "filled_vertices": int(filled.sum()),
    "hermite_flags_touching_filled": int(touch.sum()),
}, open(HERE / "june_flag_analysis.json", "w"), indent=2)
print("wrote june_flag_analysis.json")
