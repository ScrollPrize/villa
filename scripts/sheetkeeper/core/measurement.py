"""Measurement harness — Knights' implementation governs (PR #173).

This module originally held a from-spec re-implementation of the
intervention protocol. Knights' harness then landed in-channel
(Savages-studios/savages-assistants PR #173,
``handoffs/1093-sheetkeeper-harness/``) and, per the reconciliation
rule, his code governs where the two differed. His package is vendored
byte-identical at ``harness/sheetkeeper_harness/`` (blob-hash verified
against the PR), and this module is now only an adapter:

- ``cube_record`` builds one of his ``CubeRecord`` dicts from a run's
  counted quantities (the counting itself is upstream, per
  harness/PROTOCOL.md — his harness deliberately does not count
  interventions from raw surfaces);
- ``build_audit`` / ``render_text`` / ``audit_to_json`` delegate to his
  ``build_audit`` with a ``ProtocolConfig`` carrying tau;
- the audit-schema validators are re-exported for the demo's records.

Differences found in reconciliation (all resolved in his favour, and
listed in FIXES-v2.md): headline aggregation and null rules are his
(per-cube rate null at zero verified area; area-weighted headline;
zero-area cubes still contribute interventions to the aggregate);
canonical arm ids are his exact strings; the terminal-state partition
(frozen + reconnected + still_human == total_regions) is enforced only
when declared — the demo does not declare it, because the partition
semantics are Savage's still-open decision (his README lists it too).
"""

from __future__ import annotations

from typing import Any

from .uncertainty import TAU_DEFAULT
from ..harness.sheetkeeper_harness import harness as _kh
from ..harness.sheetkeeper_harness.audit_schema import (
    validate_audit_record,
    validate_decision_log_entry,
    validate_proposal,
)

TAU = TAU_DEFAULT  # agreement threshold, pending Savage's freeze

ARM_BASELINE_A = _kh.ARM_BASELINE_A                    # "baseline_a_manual"
ARM_BASELINE_B = _kh.ARM_BASELINE_B                    # "baseline_b_tools_sequential"
ARM_SHEETKEEPER = _kh.ARM_SHEETKEEPER                  # "sheetkeeper"
CANONICAL_ARMS = _kh.CANONICAL_ARMS
PROTOCOL_VERSION = _kh.PROTOCOL_VERSION


def cube_record(cube_id: str, arm: str, interventions: int,
                verified_correct_area_cm2: float, **kw) -> dict:
    """One per-cube, per-arm record in Knights' CubeRecord shape.

    Extra keys (frozen_count, reconnected_count, still_human_count,
    total_regions, partition_declared) pass through; unknown keys fail
    loudly in his from_mapping validation, as they should.
    """
    rec = {"cube_id": cube_id, "arm": arm, "interventions": int(interventions),
           "verified_correct_area_cm2": float(verified_correct_area_cm2), **kw}
    _kh.CubeRecord.from_mapping(rec)  # validate eagerly
    return rec


def build_audit(records: list[dict], *, run_id: str | None = None,
                data_provenance: str = "unspecified",
                tau: float = TAU) -> dict[str, Any]:
    cfg = _kh.ProtocolConfig(agreement_threshold=float(tau))
    return _kh.build_audit(records, cfg, run_id=run_id,
                           data_provenance=data_provenance)


def render_text(audit: dict) -> str:
    return _kh.render_text(audit)


def audit_to_json(audit: dict) -> str:
    return _kh.audit_to_json(audit)
