"""Reconnect wrapper — SUBSTITUTION, stated plainly.

The real Scrollphase (PR #3136, sa6ag9/villa branch `scrollphase-0.5.0`)
estimates ordered surfaces in a sampled stack of aligned CT rays: its
solver consumes native CT volumes (uint16 ZYX crops) and label stacks.
**No CT volume is in custody** — the demo data is a traced tifxyz mesh —
so the Scrollphase solver cannot be run here, and this wrapper does not
pretend otherwise.

What runs instead is the closest real artifact for the same job on mesh
data: PR #3120's stripe repair at commit `47f03ad`
(`vendor/stripe_repair.py`, byte-identical), whose Hermite reconnection
across gap stripes is the code whose June-mesh output the villa reviewer
audited — including the folded repair FoldFix later fixed. It bridges
interior row gaps under its own committed safety gates (chord ratio,
tangent angles, arc/step ratios, rejection counts in its stats).

SheetKeeper's own contribution at this stage, all measured:

- each filled gap component is one proposed **join**;
- a join's score is its measured continuation smoothness on the filled
  surface: 1 − (max intra-quad angle over the join's seam quads)/180,
  from `vendor/mesh_geometry.py` signals;
- a join is accepted only if score >= ``threshold`` and, when a
  SheetIndex is supplied, the topology prior's `check_path` accepts a
  traced path across the join (measured layer indices along the path);
  a path verdict of `insufficient_evidence` does not auto-accept;
- rejected joins revert to invalid (still-human) and are recorded.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as nd


def _ensure_tifffile():
    """stripe_repair imports tifffile (not installed). Register a small
    PIL-backed shim so the vendored file stays byte-identical."""
    try:
        import tifffile  # noqa: F401
        return
    except ImportError:
        pass
    from PIL import Image

    shim = types.ModuleType("tifffile")

    def imread(path, *a, **k):
        with Image.open(path) as im:
            return np.asarray(im)

    def imwrite(path, data, *a, **k):
        Image.fromarray(data).save(path)

    shim.imread = imread
    shim.imwrite = imwrite
    sys.modules["tifffile"] = shim


class ScrollphaseWrapper:
    SUBSTITUTION = ("Scrollphase CT solver not runnable (no CT volume in custody); "
                    "reconnection by PR #3120 stripe_repair 47f03ad (Hermite), "
                    "the closest real artifact for mesh data")

    def reconnect(
        self,
        volume_path: Path,
        grown: dict,
        threshold: float,
        sheet_index: Any | None,
    ) -> dict:
        """Propose gap bridges via the real stripe repair; accept by measured score + prior."""
        _ensure_tifffile()
        from ..vendor import mesh_geometry, stripe_repair
        from ..core.topology import TopologyPrior

        points = np.asarray(grown["points"], dtype=np.float32)
        valid = np.asarray(grown["valid"], dtype=bool)
        step = float(grown.get("grid_step_voxels") or 20.0)
        cfg = stripe_repair.RepairConfig(method="hermite", expected_step=step)
        xo, yo, zo, stats = stripe_repair.repair_tifxyz_arrays(
            points[..., 0], points[..., 1], points[..., 2], cfg)
        filled_xyz = np.stack([xo, yo, zo], axis=-1).astype(np.float32)
        filled_valid = stripe_repair.valid_mask_from_xyz(xo, yo, zo)
        newly = filled_valid & ~valid

        # signals on the filled surface, for join smoothness scores
        intra = np.full((valid.shape[0] - 1, valid.shape[1] - 1), np.nan)
        for r0, sig in mesh_geometry.iter_block_signals(filled_xyz, filled_valid, block_rows=256):
            intra[r0:r0 + sig["intra_angle"].shape[0]] = sig["intra_angle"]

        labels, ncomp = nd.label(newly, structure=np.ones((3, 3), int))
        out_valid = filled_valid.copy()
        out_points = filled_xyz.copy()
        joins, rejected = [], []
        for cid in range(1, ncomp + 1):
            m = labels == cid
            ys, xs = np.nonzero(m)
            r0, r1, c0, c1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            # seam quads: quads touching at least one filled vertex of this join
            q_touch = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]
            # restrict to the join's neighbourhood to avoid counting other joins' quads
            nb = np.zeros_like(intra, dtype=bool)
            nb[max(0, r0 - 1):r1 + 1, max(0, c0 - 1):c1 + 1] = True
            vals = intra[q_touch & nb]
            vals = vals[np.isfinite(vals)]
            max_intra = float(vals.max()) if vals.size else 180.0
            score = float(min(1.0, max(0.0, 1.0 - max_intra / 180.0)))

            verdict = None
            boundary_steps = 0
            if sheet_index is not None:
                mid_row = int(np.median(ys))
                cols = range(max(0, c0 - 1), min(valid.shape[1], c1 + 2))
                path_pts, path_w = [], []
                for c in cols:
                    if filled_valid[mid_row, c]:
                        p = tuple(float(v) for v in filled_xyz[mid_row, c])
                        path_pts.append(p)
                        path_w.append(int(sheet_index.expected_winding_at(p)))
                chk = TopologyPrior.check_path(path_pts, path_w)
                verdict = chk["verdict"]
                boundary_steps = len(chk.get("boundary_steps", []))
            accepted = score >= threshold and verdict in (None, "accept")
            rec = {
                "component": int(cid),
                "vertices": int(m.sum()),
                "bbox_rows": [r0, r1],
                "bbox_cols": [c0, c1],
                "max_intra_angle_deg": max_intra,
                "score": score,
                "topology_verdict": verdict,
                "topology_boundary_steps": boundary_steps,
                "accepted": bool(accepted),
            }
            joins.append(rec)
            if not accepted:
                rejected.append(rec)
                out_valid[m] = False
                out_points[m] = np.float32(-1.0)
        rejected_mask = np.zeros_like(valid)
        topology_rejected_mask = np.zeros_like(valid)
        for rec in rejected:
            r0, r1 = rec["bbox_rows"]
            c0, c1 = rec["bbox_cols"]
            comp = (labels[r0:r1 + 1, c0:c1 + 1] == rec["component"])
            rejected_mask[r0:r1 + 1, c0:c1 + 1] |= comp
            if rec.get("topology_verdict") == "reject":
                topology_rejected_mask[r0:r1 + 1, c0:c1 + 1] |= comp
        return {
            "points": out_points,
            "valid": out_valid,
            "rejected_mask": rejected_mask,
            "topology_rejected_mask": topology_rejected_mask,
            "surface_path": grown.get("surface_path"),
            "voxel_size_um": grown.get("voxel_size_um"),
            "grid_step_voxels": step,
            "joins": joins,
            "rejected_joins": rejected,
            "joins_proposed": len(joins),
            "joins_accepted": len(joins) - len(rejected),
            "stripe_repair_stats": {
                "repaired_vertices": int(stats.repaired_vertices),
                "gaps_seen": int(stats.gaps_seen),
                "gaps_repaired": int(stats.gaps_repaired),
                "gaps_rejected_chord_ratio": int(stats.gaps_rejected_chord_ratio),
                "gaps_rejected_tangent_angle": int(stats.gaps_rejected_tangent_angle),
                "gaps_rejected_arc_or_step": int(stats.gaps_rejected_arc_or_step),
            },
            "substitution": self.SUBSTITUTION,
        }
