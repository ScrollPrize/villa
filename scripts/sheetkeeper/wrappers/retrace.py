"""Real wrapper around GrowPatch Retrace geometry validation (PR #3137).

``grow`` loads the traced tifxyz surface at ``volume_path`` and applies
the Retrace geometry rule — the projected-Jacobian fold criterion of
``vendor/geometry_ref.py`` (``inspect()``: "surface folds in its frame"),
implemented mesh-wide in ``vendor/mesh_geometry.py`` — under the
threshold committed by FoldFix (det_min <= 0 OR intra-quad angle > 120°
OR adjacent-quad angle > 120°). Vertices incident to a flagged quad are
quarantined (marked invalid): the retrace would not emit a folded patch,
so SheetKeeper does not trust one either. Quad components with fewer
than 4 complete quads — the Retrace minimum-support rule
(``geometry_ref.connected``: "insufficient face support") — are dropped
as specks; every supported component is kept, including surface on the
far side of a gap (the gap is the reconnect stage's problem, not a
reason to amputate traced surface). Traced vertices are never moved by
any stage: the reviewed center stays locked.

The seed-based CT growing of the original tool is not reimplemented:
the traced surface already exists for the demo data, and growing from a
CT volume is impossible here because no CT volume is in custody. What
runs is the tool's own geometry validation on its real output surface.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as nd

from ..vendor import geometry_ref, mesh_geometry

DET_TH, ANG_TH = 0.0, 120.0  # FoldFix committed threshold (THRESHOLD.md)


def voxel_size_um_of(path: Path) -> float | None:
    meta = Path(path) / "meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            if m.get("voxel_size_um"):
                return float(m["voxel_size_um"])
        except Exception:
            pass
    m = re.search(r"([\d.]+)um", str(path))
    return float(m.group(1)) if m else None


def grid_step_of(path: Path, xyz, valid) -> float:
    meta = Path(path) / "meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            if m.get("scale"):
                return 1.0 / float(m["scale"][0])
        except Exception:
            pass
    both = valid[:, 1:] & valid[:, :-1]
    if both.any():
        return float(np.median(np.linalg.norm(xyz[:, 1:][both] - xyz[:, :-1][both], axis=-1)))
    return 20.0


class RetraceWrapper:
    def grow(
        self,
        volume_path: Path,
        seed: tuple[float, float, float],
        reviewed_center: tuple[float, float, float] | None,
        sheet_index: Any | None,
    ) -> dict:
        """Load the traced surface, quarantine folded quads, drop unsupported specks."""
        volume_path = Path(volume_path)
        xyz, valid = mesh_geometry.load_tifxyz(str(volume_path))
        input_valid = int(valid.sum())

        # --- Retrace geometry validation (fold criterion), blockwise ---
        flags = np.zeros((valid.shape[0] - 1, valid.shape[1] - 1), bool)
        for r0, sig in mesh_geometry.iter_block_signals(xyz, valid, block_rows=256):
            fl = mesh_geometry.flag_quads(sig, DET_TH, ANG_TH)
            flags[r0:r0 + fl.shape[0]] = fl
        quarantined = geometry_ref.incident(flags) & valid
        grown_valid = valid & ~quarantined

        # --- minimum-support rule: drop quad components with < 4 faces ---
        anchor = np.asarray(reviewed_center or seed, dtype=float)
        pts = xyz[grown_valid]
        sr, sc = 0, 0
        if len(pts):
            d2 = np.einsum("ij,ij->i", pts - anchor, pts - anchor)
            flat_idx = np.nonzero(grown_valid.ravel())[0][int(np.argmin(d2))]
            sr, sc = (int(v) for v in np.unravel_index(flat_idx, valid.shape))
        complete = geometry_ref.cells(grown_valid)
        labels, ncomp = nd.label(complete)
        dropped = 0
        if ncomp:
            sizes = np.bincount(labels.ravel())
            keep_labels = np.nonzero(sizes >= 4)[0]
            keep_labels = keep_labels[keep_labels > 0]
            keep_vertices = geometry_ref.incident(np.isin(labels, keep_labels))
            dropped = int((grown_valid & ~keep_vertices).sum())
            grown_valid = grown_valid & keep_vertices

        out_points = np.where(grown_valid[..., None], xyz, np.float32(-1.0)).astype(np.float32)
        return {
            "points": out_points,
            "valid": grown_valid,
            "surface_path": str(volume_path),
            "voxel_size_um": voxel_size_um_of(volume_path),
            "grid_step_voxels": grid_step_of(volume_path, xyz, valid),
            "input_valid_vertices": input_valid,
            "quarantined_vertices": int(quarantined.sum()),
            "quarantined_quads": int(flags.sum()),
            "dropped_component_vertices": dropped,
            "seed_grid_vertex": [int(sr), int(sc)],
            "prior_applied_at_grow": False,  # the prior binds at reconnect, by design
        }
