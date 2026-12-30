"""Audit / proposal / decision-log schema for SheetKeeper v0.1.

This is the integration contract in code form: what orchestrator.py must
emit per proposal, per cube/arm audit, and per logged decision example.
Validators are strict about required fields and types so a missing field
fails loudly instead of silently becoming a default in the headline number.

v0.1 scope, enforced here: every decision-log entry must carry
bias_applied=False. Bias application is v0.2; a v0.1 log claiming an
applied bias is a schema violation, not a feature.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from .harness import CANONICAL_ARMS

# --- Field contracts (name -> human-readable type / rule) -------------------

PROPOSAL_FIELDS: dict[str, str] = {
    "cube_id": "str, non-empty",
    "arm": "str, one of canonical arms for headline runs",
    "region_id": "str, stable within the run (hash of element ids recommended)",
    "element_count": "int >= 1",
    "element_ids_hash": "str, hash of the sorted element ids in the region",
    "area_cm2": "number >= 0, physical area of the region",
    "agreement_score_min": "number in [0,1], min element agreement in region",
    "agreement_score_mean": "number in [0,1], mean element agreement in region",
    "agreement_threshold": "number in (0,1], the pre-committed tau used",
    "ensemble_votes": "mapping member_id -> label, one entry per ensemble member",
    "winding_min": "int",
    "winding_max": "int, >= winding_min",
    "topology_verdict": "str: 'accepted' | 'rejected_winding_violation' | 'not_checked'",
    "decision": "str: 'auto_accept' | 'present_to_human' | 'still_human'",
    "rank_score_area_unlocked_cm2": "number >= 0, area this decision unlocks (review ranking)",
    "protocol_version": "str",
    "config_hash": "str, hash of the frozen protocol/config for the run",
}

AUDIT_FIELDS: dict[str, str] = {
    "cube_id": "str, non-empty",
    "arm": "str, canonical arm for headline runs",
    "interventions": "int >= 0, counted under PROTOCOL.md (one per presented region)",
    "intervention_region_ids": "list[str], one id per intervention, in presentation order; "
                               "len must equal interventions (re-presentations repeat the id)",
    "verified_correct_area_cm2": "number >= 0, from held-out labels per PROTOCOL.md",
    "label_source": "str, provenance of held-out labels/truth",
    "area_scale_source": "str, provenance of the physical scale used for cm2",
    "n_elements_verified_correct": "int >= 0",
    "n_elements_incorrect": "int >= 0",
    "n_elements_unverified": "int >= 0 (excluded from verified area)",
    "frozen_count": "int >= 0, terminal: auto-accepted and locked",
    "reconnected_count": "int >= 0, terminal: reconnected after review/repair",
    "still_human_count": "int >= 0, terminal: unresolved at end of run",
    "total_regions": "int >= 0; frozen+reconnected+still_human must equal this "
                     "when the terminal states are declared a partition",
    "agreement_threshold": "number in (0,1], pre-committed tau",
    "protocol_version": "str",
    "config_hash": "str",
    "run_id": "str",
    "code_version": "str, commit or version of the code that produced the audit",
    "input_hashes": "mapping input_name -> hash, for every input artifact",
}

DECISION_LOG_FIELDS: dict[str, str] = {
    "cube_id": "str, non-empty",
    "region_id": "str",
    "presented_rank": "int >= 1, position in the ranked review queue",
    "agreement_score_min": "number in [0,1]",
    "area_cm2": "number >= 0",
    "human_decision": "str: 'accept' | 'reject' | 'edit' | 'defer'",
    "bias_applied": "bool, MUST be False in v0.1 (bias application is v0.2)",
    "bias_version": "null in v0.1",
    "protocol_version": "str",
    "config_hash": "str",
}

_TOPOLOGY_VERDICTS = {"accepted", "rejected_winding_violation", "not_checked"}
_DECISIONS = {"auto_accept", "present_to_human", "still_human"}
_HUMAN_DECISIONS = {"accept", "reject", "edit", "defer"}


def _check_required(obj: Mapping[str, Any], fields: Mapping[str, str], what: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, Mapping):
        return [f"{what} must be a mapping, got {type(obj).__name__}"]
    for name in fields:
        if name not in obj:
            errors.append(f"{what} missing required field: {name}")
    return errors


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_common(obj: Mapping[str, Any], errors: list[str], what: str) -> None:
    if "cube_id" in obj and (not isinstance(obj["cube_id"], str) or not obj["cube_id"].strip()):
        errors.append(f"{what}.cube_id must be a non-empty string")
    if "arm" in obj and obj["arm"] not in CANONICAL_ARMS:
        errors.append(
            f"{what}.arm must be a canonical arm {CANONICAL_ARMS} for headline runs, "
            f"got {obj['arm']!r}"
        )


def _check_unit_interval(obj: Mapping[str, Any], name: str, errors: list[str], what: str) -> None:
    if name in obj and (not _is_num(obj[name]) or not (0.0 <= float(obj[name]) <= 1.0)):
        errors.append(f"{what}.{name} must be a number in [0,1], got {obj[name]!r}")


def _check_nonneg_num(obj: Mapping[str, Any], name: str, errors: list[str], what: str) -> None:
    if name in obj and (not _is_num(obj[name]) or float(obj[name]) < 0):
        errors.append(f"{what}.{name} must be a finite number >= 0, got {obj[name]!r}")


def _check_nonneg_int(obj: Mapping[str, Any], name: str, errors: list[str], what: str) -> None:
    if name in obj and (not _is_int(obj[name]) or obj[name] < 0):
        errors.append(f"{what}.{name} must be an int >= 0, got {obj[name]!r}")


def validate_proposal(obj: Mapping[str, Any]) -> list[str]:
    """Return a list of schema errors; empty list means valid."""
    errors = _check_required(obj, PROPOSAL_FIELDS, "proposal")
    if errors and not isinstance(obj, Mapping):
        return errors
    _check_common(obj, errors, "proposal")
    if "element_count" in obj and (not _is_int(obj["element_count"]) or obj["element_count"] < 1):
        errors.append("proposal.element_count must be an int >= 1")
    _check_nonneg_num(obj, "area_cm2", errors, "proposal")
    _check_nonneg_num(obj, "rank_score_area_unlocked_cm2", errors, "proposal")
    _check_unit_interval(obj, "agreement_score_min", errors, "proposal")
    _check_unit_interval(obj, "agreement_score_mean", errors, "proposal")
    if "agreement_threshold" in obj and (
        not _is_num(obj["agreement_threshold"])
        or not (0.0 < float(obj["agreement_threshold"]) <= 1.0)
    ):
        errors.append("proposal.agreement_threshold must be a number in (0,1]")
    if "ensemble_votes" in obj and (
        not isinstance(obj["ensemble_votes"], Mapping) or len(obj["ensemble_votes"]) == 0
    ):
        errors.append("proposal.ensemble_votes must be a non-empty mapping member_id -> label")
    if "winding_min" in obj and not _is_int(obj["winding_min"]):
        errors.append("proposal.winding_min must be an int")
    if "winding_max" in obj and not _is_int(obj["winding_max"]):
        errors.append("proposal.winding_max must be an int")
    if (
        _is_int(obj.get("winding_min")) and _is_int(obj.get("winding_max"))
        and obj["winding_max"] < obj["winding_min"]
    ):
        errors.append("proposal.winding_max must be >= winding_min")
    if "topology_verdict" in obj and obj["topology_verdict"] not in _TOPOLOGY_VERDICTS:
        errors.append(f"proposal.topology_verdict must be one of {sorted(_TOPOLOGY_VERDICTS)}")
    if "decision" in obj and obj["decision"] not in _DECISIONS:
        errors.append(f"proposal.decision must be one of {sorted(_DECISIONS)}")
    # Cross-field rule: a topology-rejected region may not be auto-accepted.
    if obj.get("topology_verdict") == "rejected_winding_violation" and obj.get("decision") == "auto_accept":
        errors.append(
            "proposal.decision may not be 'auto_accept' when topology_verdict is "
            "'rejected_winding_violation'"
        )
    return errors


def validate_audit_record(obj: Mapping[str, Any]) -> list[str]:
    """Validate one per-cube/per-arm audit record from the orchestrator."""
    errors = _check_required(obj, AUDIT_FIELDS, "audit")
    if errors and not isinstance(obj, Mapping):
        return errors
    _check_common(obj, errors, "audit")
    for name in (
        "interventions", "n_elements_verified_correct", "n_elements_incorrect",
        "n_elements_unverified", "frozen_count", "reconnected_count",
        "still_human_count", "total_regions",
    ):
        _check_nonneg_int(obj, name, errors, "audit")
    _check_nonneg_num(obj, "verified_correct_area_cm2", errors, "audit")
    if "agreement_threshold" in obj and (
        not _is_num(obj["agreement_threshold"])
        or not (0.0 < float(obj["agreement_threshold"]) <= 1.0)
    ):
        errors.append("audit.agreement_threshold must be a number in (0,1]")
    ids = obj.get("intervention_region_ids")
    if "intervention_region_ids" in obj:
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            errors.append("audit.intervention_region_ids must be a list of non-empty strings")
        elif _is_int(obj.get("interventions")) and len(ids) != obj["interventions"]:
            errors.append(
                f"audit.intervention_region_ids length {len(ids)} != interventions "
                f"{obj['interventions']} (every intervention must name its region; "
                "re-presentations repeat the id)"
            )
    terminal = [obj.get(k) for k in ("frozen_count", "reconnected_count", "still_human_count")]
    if all(_is_int(v) for v in terminal) and _is_int(obj.get("total_regions")):
        if sum(terminal) != obj["total_regions"]:  # type: ignore[arg-type]
            errors.append(
                "audit frozen+reconnected+still_human must equal total_regions "
                f"(got {sum(terminal)} != {obj['total_regions']})"  # type: ignore[arg-type]
            )
    if "input_hashes" in obj and not isinstance(obj["input_hashes"], Mapping):
        errors.append("audit.input_hashes must be a mapping input_name -> hash")
    for name in ("label_source", "area_scale_source", "run_id", "code_version", "config_hash"):
        if name in obj and (not isinstance(obj[name], str) or not obj[name].strip()):
            errors.append(f"audit.{name} must be a non-empty string")
    return errors


def validate_decision_log_entry(obj: Mapping[str, Any]) -> list[str]:
    """Validate one v0.1 decision-log example. Bias must NOT be applied."""
    errors = _check_required(obj, DECISION_LOG_FIELDS, "decision_log")
    if errors and not isinstance(obj, Mapping):
        return errors
    if "cube_id" in obj and (not isinstance(obj["cube_id"], str) or not obj["cube_id"].strip()):
        errors.append("decision_log.cube_id must be a non-empty string")
    if "presented_rank" in obj and (not _is_int(obj["presented_rank"]) or obj["presented_rank"] < 1):
        errors.append("decision_log.presented_rank must be an int >= 1")
    _check_unit_interval(obj, "agreement_score_min", errors, "decision_log")
    _check_nonneg_num(obj, "area_cm2", errors, "decision_log")
    if "human_decision" in obj and obj["human_decision"] not in _HUMAN_DECISIONS:
        errors.append(f"decision_log.human_decision must be one of {sorted(_HUMAN_DECISIONS)}")
    if "bias_applied" in obj and obj["bias_applied"] is not False:
        errors.append(
            "decision_log.bias_applied must be False in v0.1 "
            "(v0.1 logs examples only; bias application is v0.2)"
        )
    if "bias_version" in obj and obj["bias_version"] is not None:
        errors.append("decision_log.bias_version must be null in v0.1")
    return errors
