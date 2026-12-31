"""Uncertainty-guided active review — real implementation (v0.2).

Compares the ensemble members' surfaces vertex by vertex:

- A position is **pre-accepted** when at least a fraction ``tau`` of the
  members are valid there AND agree with the ensemble median position
  within ``tol`` voxels (Savage's spec: agreement within 1 voxel). This
  is the surface analogue of Knights' agreement score (PROTOCOL.md §3:
  members agreeing with the modal label / total members — for continuous
  surfaces the ensemble median is the central label).
- Every other position where at least one member is valid is a
  **disagreement** — as is any position flagged by the topology prior
  (PROTOCOL.md §3: either trigger suffices). Disagreement positions
  group into connected regions under **4-connectivity** (PROTOCOL.md §3:
  edge-adjacency for mesh faces / 6-connectivity for voxels; our
  elements are grid vertices, so face-adjacency is 4-connectivity),
  minimum size 1, each ranked by the surface area it would unlock if
  resolved, tie-broken by region id (deterministic ranking, PROTOCOL
  §8.8). A region's identity is a hash of its sorted element ids
  (PROTOCOL §3).
- Areas are true 3D quad areas on the representative (median) surface,
  converted with the mesh's voxel size when known. With no voxel size,
  ``area_cm2`` is None — never a fabricated conversion.

``TAU_DEFAULT = 0.90`` is the agreement threshold proposed in Knights'
harness spec (PR #171: any dissent in a 3-member ensemble triggers
review). It is a named constant here, marked **pending Savage's freeze**;
with the orchestrator's 4-member ensemble, tau = 0.90 means a single
dissenting member sends a position to review.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import ndimage as nd

TAU_DEFAULT = 0.90          # pending Savage's freeze (Knights PR #171 proposal)
AGREEMENT_TOL_VOXELS = 1.0  # Savage's spec: agreement within 1 voxel


def _surface_of(hypothesis: dict) -> dict | None:
    for key in ("repaired", "reconnected", "grown"):
        s = hypothesis.get(key)
        if isinstance(s, dict) and "points" in s and "valid" in s:
            return s
    return None


def _quad_areas(rep: np.ndarray, quad_mask: np.ndarray) -> float:
    """Sum of 3D triangle-pair areas (voxel^2) over quads selected by mask."""
    a = rep[:-1, :-1][quad_mask]
    b = rep[:-1, 1:][quad_mask]
    c = rep[1:, 1:][quad_mask]
    d = rep[1:, :-1][quad_mask]
    if len(a) == 0:
        return 0.0
    area = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=-1)
                  + np.linalg.norm(np.cross(c - a, d - a), axis=-1))
    return float(area.sum())


class UncertaintyReview:
    def __init__(self, tau: float = TAU_DEFAULT, tol: float = AGREEMENT_TOL_VOXELS):
        self.tau = float(tau)
        self.tol = float(tol)

    def partition(self, hypotheses: list[dict],
                  topology_flagged: Any = None) -> tuple[dict, list[dict]]:
        """Return (agreement_stats, disagreement_regions).

        ``topology_flagged``: optional boolean grid mask of positions the
        topology prior flagged (PROTOCOL.md §3: a topology flag alone
        makes a position a disagreement element, whatever its agreement).
        """
        agreement, regions, _ = self.partition_with_masks(hypotheses, topology_flagged)
        return agreement, regions

    def partition_with_masks(self, hypotheses: list[dict],
                             topology_flagged: Any = None):
        """As partition(), plus the masks: {"pre", "representative",
        "frac", "any_valid"} — used by the demo's held-out evaluation."""
        surfaces = [s for s in (_surface_of(h) for h in hypotheses) if s is not None]
        if not surfaces:
            raise ValueError("no hypothesis carries a surface (points + valid)")
        shape = surfaces[0]["valid"].shape
        for s in surfaces:
            if s["valid"].shape != shape:
                raise ValueError("ensemble surfaces must share the grid shape")
        n = len(surfaces)
        voxel_um = next((s.get("voxel_size_um") for s in surfaces
                         if s.get("voxel_size_um")), None)
        cm2_per_vox2 = (voxel_um * 1e-4) ** 2 if voxel_um else None

        H, W = shape
        valid_stack = np.stack([s["valid"] for s in surfaces])          # (n, H, W)
        any_valid = valid_stack.any(axis=0)
        rep = np.zeros((H, W, 3), dtype=np.float64)                     # representative (median) surface
        agree_count = np.zeros((H, W), dtype=np.int64)
        BLOCK = 256
        for r0 in range(0, H, BLOCK):
            r1 = min(H, r0 + BLOCK)
            pts = np.stack([np.asarray(s["points"][r0:r1], dtype=np.float64)
                            for s in surfaces])                          # (n, b, W, 3)
            v = valid_stack[:, r0:r1]
            med = np.zeros((r1 - r0, W, 3))
            # median over valid members only: mask invalids with NaN
            masked = np.where(v[..., None], pts, np.nan)
            with np.errstate(all="ignore"):
                med = np.nanmedian(masked, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            rep[r0:r1] = med
            dist = np.linalg.norm(pts - med[None], axis=-1)              # (n, b, W)
            agree_count[r0:r1] = ((dist <= self.tol) & v).sum(axis=0)
        frac = agree_count / n
        pre = any_valid & (frac >= self.tau)
        if topology_flagged is not None:
            flagged = np.asarray(topology_flagged, dtype=bool) & any_valid
            pre &= ~flagged
        else:
            flagged = np.zeros_like(pre)

        pre_quads = pre[:-1, :-1] & pre[:-1, 1:] & pre[1:, :-1] & pre[1:, 1:]
        pre_area_vox2 = _quad_areas(rep, pre_quads)

        dis = any_valid & ~pre
        labels, nreg = nd.label(dis)  # 4-connectivity (PROTOCOL.md §3)
        # fallback quad area for regions with no complete quad of their own
        med_quad_area = (pre_area_vox2 / int(pre_quads.sum())) if pre_quads.any() else 0.0
        regions = []
        for rid in range(1, nreg + 1):
            m = labels == rid
            cnt = int(m.sum())
            # quads with at least 3 corners in the region
            corners = (m[:-1, :-1].astype(int) + m[:-1, 1:] + m[1:, :-1] + m[1:, 1:])
            qm = (corners >= 3)
            area_vox2 = _quad_areas(rep, qm) if qm.any() else cnt * med_quad_area
            estimated = not qm.any()
            ys, xs = np.nonzero(m)
            centroid = rep[m].mean(axis=0) if cnt else np.zeros(3)
            coverage_varies = bool((valid_stack[:, m].sum(axis=0) > 0).any()
                                   and (valid_stack[:, m].sum(axis=0) < n).any())
            if flagged[m].any():
                reason = "flagged by the topology prior (winding violation)"
            elif coverage_varies:
                reason = "coverage dissent: surface present in only some hypotheses (join/fill not accepted by all)"
            else:
                reason = "position spread across hypotheses exceeds 1 voxel"
            flat_ids = np.flatnonzero(m.ravel())
            ids_hash = hashlib.sha256(
                ",".join(str(int(i)) for i in flat_ids).encode()).hexdigest()
            regions.append({
                "region_id": ids_hash[:16],
                "element_ids_hash": ids_hash,
                "element_count": cnt,
                "xyz": tuple(float(c) for c in centroid),
                "area_cm2": (area_vox2 * cm2_per_vox2) if cm2_per_vox2 else None,
                "area_vox2": float(area_vox2),
                "area_estimated": bool(estimated),
                "vertex_count": cnt,
                "agreement_score_min": float(frac[m].min()),
                "agreement_score_mean": float(frac[m].mean()),
                "bbox_rows": [int(ys.min()), int(ys.max())],
                "bbox_cols": [int(xs.min()), int(xs.max())],
                "reason": reason,
            })

        agreement = {
            "area_cm2": (pre_area_vox2 * cm2_per_vox2) if cm2_per_vox2 else None,
            "area_vox2": float(pre_area_vox2),
            "voxels_agreed": int(pre.sum()),
            "vertices_valid_any": int(any_valid.sum()),
            "tau": self.tau,
            "tol_voxels": self.tol,
            "n_hypotheses": n,
            "voxel_size_um": voxel_um,
        }
        masks = {"pre": pre, "representative": rep, "frac": frac,
                 "any_valid": any_valid}
        return agreement, regions, masks

    def rank_by_unlocked_area(self, disagreements: list[dict]) -> list[dict]:
        """Area unlocked descending, region-id tie-break (PROTOCOL §8.8:
        the review queue order must be a deterministic function of the
        recorded scores, so a cold re-run presents the same order)."""
        def key(d):
            a = d.get("area_cm2")
            a = a if a is not None else d.get("area_vox2", 0.0)
            return (-a, d.get("region_id", ""))
        return sorted(disagreements, key=key)
