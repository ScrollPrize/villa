"""Real wrapper around Scrollphase Repair (PR #3135).

``fill`` runs the Repair geometry stage verbatim —
``vendor/repair_fit.py``'s ``geometry()``: the clamped plate plus the
bounded curvature extension, the stage FoldFix stage 2 shipped (its
METHOD.md ablation: plate alone 73.34% of hidden positions within 3
voxels vs the published M7 repair's 69.39%). The #3135 profile stage
(``offsets()``) is not run: it samples an M7 surface-prediction volume
for PHerc. 1447, and no matching volume for this data is in custody —
the same limitation FoldFix disclosed.

Holes are the invalid vertices of the reconnected surface, EXCLUDING
the rejected-join spans (``rejected_mask``): a join the ensemble's
reconnect stage refused is the operator's decision, and the repair
stage does not silently fill it. Each hole component is filled in a
window chosen by FoldFix's window rule (smallest symmetric collar
4..40 such that the hole set lies inside the window's 4-knot inset and
both window dimensions are within [9, 72] — `vendor/foldfix_refill.py`,
re-stated here because that file is not importable inside this
package). Components where no window satisfies the rule, or the
geometry stage raises, are **abstained**: left invalid and reported.
Only the component's own knots are written.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as nd

from ..vendor import repair_fit


def _find_window(mask, valid_h, r0, r1, c0, c1):
    """FoldFix refill.find_window, verbatim algorithm."""
    Hh, Ww = mask.shape
    for collar in range(4, 41):
        wa, wb = max(0, r0 - collar), min(Hh, r1 + collar + 1)
        ca, cb = max(0, c0 - collar), min(Ww, c1 + collar + 1)
        if not (9 <= wb - wa <= 72 and 9 <= cb - ca <= 72):
            continue
        hole = mask[wa:wb, ca:cb] | ~valid_h[wa:wb, ca:cb]
        ys, xs = np.nonzero(hole)
        if (ys.min() >= 4 and ys.max() <= (wb - wa) - 5
                and xs.min() >= 4 and xs.max() <= (cb - ca) - 5):
            return wa, wb, ca, cb, hole
    raise RuntimeError("no window satisfies the inset rule")


class RepairWrapper:
    def fill(self, volume_path: Path, reconnected: dict) -> dict:
        """Plate-fill residual holes (never the rejected-join spans)."""
        points = np.asarray(reconnected["points"], dtype=np.float32)
        valid = np.asarray(reconnected["valid"], dtype=bool)
        rejected = np.asarray(reconnected.get("rejected_mask", np.zeros_like(valid)), dtype=bool)
        out_points = points.copy()
        out_valid = valid.copy()

        holes = ~valid & ~rejected
        labels, ncomp = nd.label(holes)  # 4-connectivity: window rule is per-component
        filled_regions, abstained = [], []
        total_filled = 0
        effective_valid = valid & ~rejected
        for cid in range(1, ncomp + 1):
            m = labels == cid
            ys, xs = np.nonzero(m)
            r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            rec = {"component": int(cid), "knots": int(m.sum()),
                   "bbox_rows": [r0, r1], "bbox_cols": [c0, c1]}
            try:
                wa, wb, ca, cb, hole_w = _find_window(m, effective_valid, r0, r1, c0, c1)
                chart = out_points[wa:wb, ca:cb].astype(np.float64)
                chart_in = chart.copy()
                chart_in[hole_w] = -1.0
                _, fill, _ = repair_fit.geometry(chart_in, hole_w)
                mask_w = m[wa:wb, ca:cb]
                out_points[wa:wb, ca:cb][mask_w] = fill[mask_w].astype(np.float32)
                out_valid[wa:wb, ca:cb][mask_w] = True
                total_filled += int(mask_w.sum())
                rec.update({"window_rows": [wa, wb - 1], "window_cols": [ca, cb - 1],
                            "filled_knots": int(mask_w.sum())})
                filled_regions.append(rec)
            except Exception as e:  # window rule or geometry stage abstains
                rec["reason"] = f"{type(e).__name__}: {e}"
                abstained.append(rec)
        return {
            "points": out_points,
            "valid": out_valid,
            "surface_path": reconnected.get("surface_path"),
            "voxel_size_um": reconnected.get("voxel_size_um"),
            "grid_step_voxels": reconnected.get("grid_step_voxels"),
            "filled_vertices": total_filled,
            "regions_filled": filled_regions,
            "regions_abstained": abstained,
            "method": "scrollphase-repair geometry stage (plate + curvature extension), verbatim vendor/repair_fit.py",
        }
