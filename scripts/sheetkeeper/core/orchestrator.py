"""SheetKeeper Orchestrator — main entry point.

Coordinates the global topology prior, the three local primitives,
the decision-to-data loop, and the uncertainty-guided review.

v0.2 edits to Savage's v0.1 skeleton (kept minimal, listed in
FIXES-v2.md): the hypothesis record also carries the reconnect stage's
rejected joins and the repair stage's abstained regions; the proposal
surfaces their union as ``still_human_sites`` and carries a harness
block whose verified-area fields are null in a bare run (no held-out
labels — see core/measurement.py); the partition receives the topology
prior's rejected-join mask (PROTOCOL.md §3: a topology flag alone makes
a disagreement element); the audit prints the still-human sites and
tolerates a null pre-accepted area (no voxel scale). Everything else —
flow, knobs, decision logging — is v0.1 as written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .topology import TopologyPrior
from .uncertainty import UncertaintyReview
from ..wrappers.retrace import RetraceWrapper
from ..wrappers.scrollphase import ScrollphaseWrapper
from ..wrappers.repair import RepairWrapper


class SheetKeeper:
    def __init__(self, volume_path: str | Path, decisions_path: str | Path | None = None):
        self.volume_path = Path(volume_path)
        self.decisions_path = Path(decisions_path) if decisions_path else None
        self.topology = TopologyPrior()
        self.retrace = RetraceWrapper()
        self.scrollphase = ScrollphaseWrapper()
        self.repair = RepairWrapper()
        self.review = UncertaintyReview()

    def run(
        self,
        seed: tuple[float, float, float],
        reviewed_center: tuple[float, float, float] | None = None,
        out_dir: str | Path = "proposal",
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # 1. Global topology prior
        sheet_index = self.topology.fit_or_load(self.volume_path, seed)

        # 2. Ensemble of local hypotheses
        hypotheses = []
        for use_prior in (True, False):
            for reconnect_thresh in (0.6, 0.75):
                h = self._run_hypothesis(
                    seed, reviewed_center, sheet_index, use_prior, reconnect_thresh
                )
                hypotheses.append(h)

        # 3. Uncertainty-guided review (positions flagged by the topology
        # prior are disagreement elements even at full agreement —
        # PROTOCOL.md §3, either trigger suffices)
        flagged = None
        for h in hypotheses:
            m = h["reconnected"].get("topology_rejected_mask")
            if m is not None:
                flagged = np.asarray(m, dtype=bool) if flagged is None else (flagged | np.asarray(m, dtype=bool))
        agreement, disagreements, masks = self.review.partition_with_masks(
            hypotheses, topology_flagged=flagged)
        self.last_partition_masks = masks  # for held-out evaluation (demo)
        self.last_hypotheses = hypotheses  # join-level detail for the audit trail
        ranked = self.review.rank_by_unlocked_area(disagreements)

        # 3b. Still-human sites: joins the reconnect stage refused and
        # hole regions the repair stage abstained on, in any hypothesis.
        still_human = self._still_human_union(hypotheses)

        # 4. Write proposal + audit
        proposal = {
            "seed": seed,
            "reviewed_center": reviewed_center,
            "pre_accepted_area_cm2": agreement.get("area_cm2"),
            "pre_accepted_area_vox2": agreement.get("area_vox2"),
            "disagreements": ranked,
            "intervention_count": len(ranked),
            "still_human_sites": still_human,
            "sheet_index_summary": sheet_index.summary() if sheet_index else None,
            "agreement": agreement,
            "harness": {
                # Knights' protocol: interventions = regions presented
                # for decision; verified area comes from held-out labels
                # only, and a bare run has none -> null, never invented.
                "interventions": len(ranked),
                "still_human": len(still_human),
                "verified_area_cm2": None,
                "interventions_per_cm2": None,
                "tau": agreement.get("tau"),
            },
            # The decision-to-data loop logs only; the bias is v0.2 work
            # and is never applied by this pipeline.
            "bias_applied": False,
            "bias_version": None,
        }
        (out / "proposal.json").write_text(json.dumps(proposal, indent=2))
        (out / "audit.txt").write_text(self._format_audit(proposal))

        return proposal

    @staticmethod
    def _still_human_union(hypotheses: list[dict]) -> list[dict]:
        seen: dict[tuple, dict] = {}
        for h in hypotheses:
            for j in h.get("rejected_joins", []):
                key = ("rejected_join", tuple(j.get("bbox_rows", [])),
                       tuple(j.get("bbox_cols", [])))
                if key in seen:
                    seen[key]["seen_in_hypotheses"] += 1
                else:
                    seen[key] = {"kind": "rejected_join", **j, "seen_in_hypotheses": 1}
            for r in h.get("abstained_regions", []):
                key = ("repair_abstained", tuple(r.get("bbox_rows", [])),
                       tuple(r.get("bbox_cols", [])))
                if key in seen:
                    seen[key]["seen_in_hypotheses"] += 1
                else:
                    seen[key] = {"kind": "repair_abstained", **r, "seen_in_hypotheses": 1}
        return sorted(seen.values(), key=lambda s: -s.get("seen_in_hypotheses", 0))

    def _run_hypothesis(
        self,
        seed,
        reviewed_center,
        sheet_index,
        use_prior: bool,
        reconnect_thresh: float,
    ) -> dict:
        # Thin wrappers; real calls go to the existing tools
        grown = self.retrace.grow(
            self.volume_path, seed, reviewed_center, sheet_index if use_prior else None
        )
        reconnected = self.scrollphase.reconnect(
            self.volume_path, grown, reconnect_thresh, sheet_index if use_prior else None
        )
        repaired = self.repair.fill(self.volume_path, reconnected)
        return {
            "grown": grown,
            "reconnected": reconnected,
            "repaired": repaired,
            "use_prior": use_prior,
            "rejected_joins": reconnected.get("rejected_joins", []),
            "abstained_regions": repaired.get("regions_abstained", []),
        }

    def record_decision(self, site: dict, verdict: str) -> None:
        """Persist an operator accept/reject to the decision log.

        Decisions are logged only. The bias that would consume this log
        is v0.2 work beyond this pipeline's scope, so every record
        states bias_applied: false, bias_version: null.
        """
        if self.decisions_path is None:
            return
        record = {
            "site": site,
            "verdict": verdict,
            "bias_applied": False,
            "bias_version": None,
        }
        with self.decisions_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def _format_audit(self, proposal: dict) -> str:
        area = proposal["pre_accepted_area_cm2"]
        area_s = f"{area:.2f} cm²" if area is not None else "n/a (no voxel scale in input metadata)"
        lines = [
            "SheetKeeper audit",
            f"Pre-accepted area: {area_s}",
            f"Disagreement sites requiring review: {proposal['intervention_count']}",
            f"Still-human sites (refused/abstained, reported, not counted as interventions): "
            f"{len(proposal['still_human_sites'])}",
            "Bias applied: false (pipeline logs operator decisions only; bias is v0.2)",
            "",
            "Ranked by area unlocked if resolved:",
        ]
        for i, d in enumerate(proposal["disagreements"][:20], 1):
            a = d.get("area_cm2")
            a_s = f"{a:.4f} cm²" if a is not None else f"{d.get('area_vox2', 0):.0f} vox²"
            lines.append(f"  {i}. {a_s} — {d.get('reason', 'depth/sheet conflict')}")
        if proposal["still_human_sites"]:
            lines.append("")
            lines.append("Still-human sites:")
            for s in proposal["still_human_sites"][:20]:
                lines.append(
                    f"  - {s['kind']} rows {s.get('bbox_rows')} cols {s.get('bbox_cols')}"
                    f" (in {s.get('seen_in_hypotheses')}/4 hypotheses)")
        return "\n".join(lines)
