"""SheetKeeper v0.1 measurement / audit harness.

Pure Python, standard library only.

Measured quantity (pre-committed headline):
    human interventions per cm^2 of verified-correct surface,
    area-weighted across cubes:  sum(interventions) / sum(verified area).

This module does NOT count interventions from raw surfaces and does NOT
compute verified area from labels. Those upstream steps are defined in
PROTOCOL.md. This module takes per-cube, per-arm records produced under
that protocol and computes rates, reductions, tables and an audit object
honestly -- in particular, a rate with zero verified area is *undefined*
(None), never 0 and never infinity.

v0.1 scope: decision examples are logged only. No bias is applied here.
Bias application is v0.2 (see README.md).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

SCHEMA_VERSION = "sheetkeeper-audit/0.1"
PROTOCOL_VERSION = "intervention-protocol/0.1"

# Canonical arm identifiers. Use these exact strings in records.
ARM_BASELINE_A = "baseline_a_manual"            # manual / tools-independent
ARM_BASELINE_B = "baseline_b_tools_sequential"  # tools sequential, inspect-all
ARM_SHEETKEEPER = "sheetkeeper"
CANONICAL_ARMS = (ARM_BASELINE_A, ARM_BASELINE_B, ARM_SHEETKEEPER)

ARM_LABELS = {
    ARM_BASELINE_A: "Baseline A (manual / tools-independent)",
    ARM_BASELINE_B: "Baseline B (tools sequential, inspect-all)",
    ARM_SHEETKEEPER: "SheetKeeper",
}


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _require_nonneg_int(name: str, v: Any) -> int:
    if _is_bool(v) or not isinstance(v, int):
        raise ValueError(f"{name} must be an int, got {type(v).__name__}: {v!r}")
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


def _require_nonneg_finite_number(name: str, v: Any) -> float:
    if _is_bool(v) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(v).__name__}: {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if f < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return f


@dataclass(frozen=True)
class ProtocolConfig:
    """Pre-committed protocol parameters.

    These values must be frozen (and hashed into the run audit) *before*
    outcomes on the evaluation cubes are inspected. Changing any of them
    after seeing outcomes invalidates the headline comparison; report the
    new configuration as a separate, exploratory run.

    agreement_threshold (tau): an element is a disagreement element when
        its ensemble agreement score is < tau. Agreement score is
        (members agreeing with the modal label) / (total members).
        Default 0.90 is a *proposal to freeze*, chosen so that with a
        3-member ensemble any dissent (agreement 2/3 ~= 0.667) triggers
        review while unanimity (1.0) does not. It is not a measured optimum.
    """

    agreement_threshold: float = 0.90
    protocol_version: str = PROTOCOL_VERSION
    headline_aggregate: str = "area_weighted"  # not mean-of-rates; see PROTOCOL.md
    min_region_elements: int = 1  # no dropping small disagreement regions

    def __post_init__(self) -> None:
        tau = self.agreement_threshold
        if _is_bool(tau) or not isinstance(tau, (int, float)) or not math.isfinite(float(tau)):
            raise ValueError(f"agreement_threshold must be a finite number, got {tau!r}")
        if not (0.0 < float(tau) <= 1.0):
            raise ValueError(f"agreement_threshold must be in (0, 1], got {tau}")
        if self.headline_aggregate != "area_weighted":
            raise ValueError(
                "headline_aggregate is pre-committed to 'area_weighted' in v0.1; "
                f"got {self.headline_aggregate!r}"
            )
        _require_nonneg_int("min_region_elements", self.min_region_elements)
        if self.min_region_elements < 1:
            raise ValueError("min_region_elements must be >= 1 (small regions may not be dropped)")


@dataclass(frozen=True)
class CubeRecord:
    """One cube under one arm, counted under PROTOCOL.md.

    Required: cube_id, arm, interventions, verified_correct_area_cm2.
    frozen_count / reconnected_count / still_human_count are terminal-state
    counts as emitted by the orchestrator audit (see README integration
    contract). total_regions is optional; when supplied together with
    partition_declared=True, the harness checks that the three terminal
    counts partition total_regions exactly.
    """

    cube_id: str
    arm: str
    interventions: int
    verified_correct_area_cm2: float
    frozen_count: int = 0
    reconnected_count: int = 0
    still_human_count: int = 0
    total_regions: Optional[int] = None
    partition_declared: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.cube_id, str) or not self.cube_id.strip():
            raise ValueError(f"cube_id must be a non-empty string, got {self.cube_id!r}")
        if not isinstance(self.arm, str) or not self.arm.strip():
            raise ValueError(f"arm must be a non-empty string, got {self.arm!r}")
        _require_nonneg_int("interventions", self.interventions)
        # Normalise area to float without mutating frozen-dataclass rules.
        object.__setattr__(
            self,
            "verified_correct_area_cm2",
            _require_nonneg_finite_number(
                "verified_correct_area_cm2", self.verified_correct_area_cm2
            ),
        )
        for name in ("frozen_count", "reconnected_count", "still_human_count"):
            _require_nonneg_int(name, getattr(self, name))
        if self.total_regions is not None:
            _require_nonneg_int("total_regions", self.total_regions)
        if not isinstance(self.partition_declared, bool):
            raise ValueError("partition_declared must be a bool")

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "CubeRecord":
        if not isinstance(m, Mapping):
            raise ValueError(f"record must be a mapping, got {type(m).__name__}")
        allowed = {
            "cube_id", "arm", "interventions", "verified_correct_area_cm2",
            "frozen_count", "reconnected_count", "still_human_count",
            "total_regions", "partition_declared",
        }
        unknown = sorted(set(m) - allowed)
        if unknown:
            # Fail loudly: a misspelled field must not silently become a default.
            raise ValueError(f"unknown record field(s): {unknown}")
        missing = [k for k in ("cube_id", "arm", "interventions",
                               "verified_correct_area_cm2") if k not in m]
        if missing:
            raise ValueError(f"record missing required field(s): {missing}")
        return cls(**dict(m))

    @property
    def rate(self) -> Optional[float]:
        """Interventions per cm^2, or None when undefined (zero verified area)."""
        if self.verified_correct_area_cm2 == 0.0:
            return None
        return self.interventions / self.verified_correct_area_cm2

    @property
    def rate_status(self) -> str:
        if self.verified_correct_area_cm2 > 0:
            return "defined" if self.interventions > 0 else "defined_zero_interventions"
        if self.interventions > 0:
            return "undefined_zero_verified_area_with_interventions"
        return "undefined_no_verified_area_no_interventions"


def _validate_records(records: Sequence[CubeRecord]) -> list[str]:
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    for r in records:
        key = (r.arm, r.cube_id)
        if key in seen:
            raise ValueError(f"duplicate record for arm={r.arm!r} cube_id={r.cube_id!r}")
        seen.add(key)
        if r.arm not in CANONICAL_ARMS:
            warnings.append(
                f"non-canonical arm {r.arm!r} (cube {r.cube_id!r}): kept in audit, "
                "excluded from the three-arm headline comparison"
            )
        if r.partition_declared:
            if r.total_regions is None:
                warnings.append(
                    f"arm={r.arm!r} cube={r.cube_id!r}: partition_declared but "
                    "total_regions is missing; partition not checked"
                )
            else:
                terminal = r.frozen_count + r.reconnected_count + r.still_human_count
                if terminal != r.total_regions:
                    raise ValueError(
                        f"arm={r.arm!r} cube={r.cube_id!r}: frozen+reconnected+still_human"
                        f"={terminal} != total_regions={r.total_regions} "
                        "(declared partition does not hold)"
                    )
    return warnings


def aggregate_arm(records: Sequence[CubeRecord]) -> dict[str, Any]:
    """Aggregate records that all belong to one arm."""
    if not records:
        raise ValueError("aggregate_arm requires at least one record")
    arms = {r.arm for r in records}
    if len(arms) != 1:
        raise ValueError(f"aggregate_arm got mixed arms: {sorted(arms)}")
    arm = records[0].arm
    total_interventions = sum(r.interventions for r in records)
    total_area = sum(r.verified_correct_area_cm2 for r in records)
    defined = [r for r in records if r.rate is not None]
    undefined = [r for r in records if r.rate is None]
    rates = [r.rate for r in defined if r.rate is not None]
    return {
        "arm": arm,
        "label": ARM_LABELS.get(arm, arm),
        "n_cubes": len(records),
        "cube_ids": sorted(r.cube_id for r in records),
        "total_interventions": total_interventions,
        "total_verified_correct_area_cm2": total_area,
        # Headline: area-weighted. Undefined iff total verified area is zero.
        "area_weighted_interventions_per_cm2": (
            total_interventions / total_area if total_area > 0 else None
        ),
        # Secondary: unweighted mean of per-cube rates over defined cubes only.
        "mean_per_cube_interventions_per_cm2": (
            statistics.fmean(rates) if rates else None
        ),
        "median_per_cube_interventions_per_cm2": (
            statistics.median(rates) if rates else None
        ),
        "n_cubes_rate_defined": len(defined),
        "n_cubes_rate_undefined": len(undefined),
        "undefined_rate_cube_ids": sorted(r.cube_id for r in undefined),
        "mean_interventions_per_cube": total_interventions / len(records),
        "mean_verified_correct_area_cm2_per_cube": total_area / len(records),
        "total_frozen_count": sum(r.frozen_count for r in records),
        "total_reconnected_count": sum(r.reconnected_count for r in records),
        "total_still_human_count": sum(r.still_human_count for r in records),
    }


def compare_rates(
    treatment_rate: Optional[float],
    baseline_rate: Optional[float],
) -> dict[str, Any]:
    """Reduction of treatment vs baseline. Honest about zero/undefined baselines.

    reduction_fraction = (baseline - treatment) / baseline, defined only
    when both rates are defined and baseline > 0. A zero baseline cannot be
    improved on in relative terms, so the reduction is None (not 0%, not
    100%); the absolute difference is still reported when both are defined.
    """
    if treatment_rate is None or baseline_rate is None:
        return {
            "treatment_rate": treatment_rate,
            "baseline_rate": baseline_rate,
            "absolute_difference_baseline_minus_treatment": None,
            "ratio_treatment_over_baseline": None,
            "reduction_fraction": None,
            "reduction_percent": None,
            "status": "undefined_rate",
        }
    absolute = baseline_rate - treatment_rate
    if baseline_rate == 0.0:
        return {
            "treatment_rate": treatment_rate,
            "baseline_rate": baseline_rate,
            "absolute_difference_baseline_minus_treatment": absolute,
            "ratio_treatment_over_baseline": None,
            "reduction_fraction": None,
            "reduction_percent": None,
            "status": "undefined_zero_baseline_rate",
        }
    reduction = absolute / baseline_rate
    return {
        "treatment_rate": treatment_rate,
        "baseline_rate": baseline_rate,
        "absolute_difference_baseline_minus_treatment": absolute,
        "ratio_treatment_over_baseline": treatment_rate / baseline_rate,
        "reduction_fraction": reduction,
        "reduction_percent": 100.0 * reduction,
        "status": "defined",
    }


def build_audit(
    records: Iterable[CubeRecord | Mapping[str, Any]],
    config: Optional[ProtocolConfig] = None,
    *,
    run_id: Optional[str] = None,
    data_provenance: str = "unspecified",
) -> dict[str, Any]:
    """Build the audit object (JSON-serialisable) for a set of records.

    data_provenance must say where the numbers came from, e.g.
    "synthetic example" or "Paris 4 cubes, labels <source>, run <id>".
    The harness never invents provenance.
    """
    cfg = config or ProtocolConfig()
    recs: list[CubeRecord] = [
        r if isinstance(r, CubeRecord) else CubeRecord.from_mapping(r) for r in records
    ]
    if not recs:
        raise ValueError("build_audit requires at least one record")
    warnings = _validate_records(recs)

    by_arm: dict[str, list[CubeRecord]] = {}
    for r in recs:
        by_arm.setdefault(r.arm, []).append(r)

    # Cube-set check across canonical arms present: headline comparison is
    # only like-for-like when every arm covers the identical cube set.
    canonical_present = [a for a in CANONICAL_ARMS if a in by_arm]
    cube_sets = {a: sorted(r.cube_id for r in by_arm[a]) for a in canonical_present}
    cube_sets_identical = len({tuple(v) for v in cube_sets.values()}) <= 1
    if canonical_present and not cube_sets_identical:
        warnings.append(
            "cube sets differ across canonical arms; headline comparison is NOT "
            f"like-for-like. Cube sets: {cube_sets}"
        )
    missing_arms = [a for a in CANONICAL_ARMS if a not in by_arm]
    if missing_arms:
        warnings.append(f"canonical arm(s) absent from records: {missing_arms}")

    aggregates = {arm: aggregate_arm(sorted(rs, key=lambda r: r.cube_id))
                  for arm, rs in sorted(by_arm.items())}

    comparisons: dict[str, Any] = {}
    if ARM_SHEETKEEPER in aggregates:
        sk = aggregates[ARM_SHEETKEEPER]["area_weighted_interventions_per_cm2"]
        for base in (ARM_BASELINE_A, ARM_BASELINE_B):
            if base in aggregates:
                comparisons[f"sheetkeeper_vs_{base}"] = compare_rates(
                    sk, aggregates[base]["area_weighted_interventions_per_cm2"]
                )
    if ARM_BASELINE_B in aggregates and ARM_BASELINE_A in aggregates:
        comparisons[f"{ARM_BASELINE_B}_vs_{ARM_BASELINE_A}"] = compare_rates(
            aggregates[ARM_BASELINE_B]["area_weighted_interventions_per_cm2"],
            aggregates[ARM_BASELINE_A]["area_weighted_interventions_per_cm2"],
        )

    per_cube = [
        {
            **asdict(r),
            "interventions_per_cm2": r.rate,
            "rate_status": r.rate_status,
        }
        for r in sorted(recs, key=lambda r: (r.arm, r.cube_id))
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "data_provenance": data_provenance,
        "scope": {
            "version": "v0.1",
            "decision_logging": True,
            "bias_applied": False,
            "bias_note": "v0.1 logs decision examples only; bias application is v0.2.",
        },
        "protocol": {
            **asdict(cfg),
            "measured_quantity": "human interventions per cm2 of verified-correct surface",
            "headline_aggregate_definition": (
                "sum(interventions over cubes) / sum(verified_correct_area_cm2 over cubes), "
                "per arm; undefined (null) when total verified area is zero"
            ),
            "zero_area_rule": (
                "per-cube rate is null when verified area is zero, whether or not "
                "interventions occurred; such cubes still contribute their interventions "
                "and zero area to the area-weighted aggregate and are listed by id"
            ),
        },
        "cube_set_check": {
            "canonical_arms_present": canonical_present,
            "cube_sets_by_arm": cube_sets,
            "cube_sets_identical_across_canonical_arms": cube_sets_identical,
        },
        "per_cube": per_cube,
        "aggregates_by_arm": aggregates,
        "comparisons_area_weighted": comparisons,
        "warnings": warnings,
    }


def _fmt_rate(v: Optional[float]) -> str:
    return "undefined" if v is None else f"{v:.6g}"


def render_text(audit: Mapping[str, Any]) -> str:
    """Human-readable audit text. Numbers come only from the audit object."""
    lines: list[str] = []
    lines.append("SheetKeeper measurement audit")
    lines.append(f"schema: {audit['schema_version']}")
    lines.append(f"run_id: {audit.get('run_id')}")
    lines.append(f"data_provenance: {audit['data_provenance']}")
    lines.append("scope: v0.1 decision logging only; bias_applied=false (bias is v0.2)")
    proto = audit["protocol"]
    lines.append(
        f"protocol: {proto['protocol_version']} agreement_threshold={proto['agreement_threshold']} "
        f"headline={proto['headline_aggregate']}"
    )
    lines.append("")
    lines.append("Per-cube records")
    lines.append(
        "arm | cube_id | interventions | verified_cm2 | interventions_per_cm2 | "
        "frozen | reconnected | still_human | rate_status"
    )
    for r in audit["per_cube"]:
        lines.append(
            f"{r['arm']} | {r['cube_id']} | {r['interventions']} | "
            f"{r['verified_correct_area_cm2']:.6g} | {_fmt_rate(r['interventions_per_cm2'])} | "
            f"{r['frozen_count']} | {r['reconnected_count']} | {r['still_human_count']} | "
            f"{r['rate_status']}"
        )
    lines.append("")
    lines.append("Aggregates by arm (headline = area-weighted)")
    for arm, agg in audit["aggregates_by_arm"].items():
        lines.append(
            f"{agg['label']} [{arm}]: cubes={agg['n_cubes']} "
            f"total_interventions={agg['total_interventions']} "
            f"total_verified_cm2={agg['total_verified_correct_area_cm2']:.6g} "
            f"area_weighted_per_cm2={_fmt_rate(agg['area_weighted_interventions_per_cm2'])} "
            f"mean_per_cube_per_cm2={_fmt_rate(agg['mean_per_cube_interventions_per_cm2'])} "
            f"median_per_cube_per_cm2={_fmt_rate(agg['median_per_cube_interventions_per_cm2'])} "
            f"undefined_rate_cubes={agg['undefined_rate_cube_ids']} "
            f"frozen={agg['total_frozen_count']} reconnected={agg['total_reconnected_count']} "
            f"still_human={agg['total_still_human_count']}"
        )
    lines.append("")
    lines.append("Comparisons (area-weighted rates)")
    if not audit["comparisons_area_weighted"]:
        lines.append("(none: required arms absent)")
    for name, c in audit["comparisons_area_weighted"].items():
        red = c["reduction_percent"]
        lines.append(
            f"{name}: treatment={_fmt_rate(c['treatment_rate'])} "
            f"baseline={_fmt_rate(c['baseline_rate'])} "
            f"reduction_percent={'undefined' if red is None else format(red, '.6g')} "
            f"status={c['status']}"
        )
    lines.append("")
    lines.append(
        "cube_sets_identical_across_canonical_arms: "
        f"{audit['cube_set_check']['cube_sets_identical_across_canonical_arms']}"
    )
    if audit["warnings"]:
        lines.append("Warnings:")
        lines.extend(f"- {w}" for w in audit["warnings"])
    else:
        lines.append("Warnings: none")
    return "\n".join(lines) + "\n"


def audit_to_json(audit: Mapping[str, Any]) -> str:
    return json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n"


def load_records_json(text: str) -> tuple[list[CubeRecord], dict[str, Any]]:
    """Load records from JSON text.

    Accepted shapes:
      [ {record}, ... ]
      {"records": [...], "run_id": ..., "data_provenance": ...,
       "agreement_threshold": ...}
    Returns (records, metadata).
    """
    data = json.loads(text)
    meta: dict[str, Any] = {}
    if isinstance(data, dict):
        if "records" not in data:
            raise ValueError("JSON object input must contain a 'records' list")
        raw = data["records"]
        meta = {k: v for k, v in data.items() if k != "records"}
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError("JSON input must be a list of records or an object with 'records'")
    if not isinstance(raw, list):
        raise ValueError("'records' must be a list")
    return [CubeRecord.from_mapping(r) for r in raw], meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sheetkeeper_harness.harness",
        description="Compute interventions per cm2 of verified-correct surface "
                    "from per-cube records (see PROTOCOL.md).",
    )
    parser.add_argument("input", help="JSON file of per-cube records")
    parser.add_argument("--json-out", help="write audit JSON to this path")
    parser.add_argument("--text-out", help="write audit text to this path")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--data-provenance", default=None,
        help="where the numbers came from (required in spirit; defaults to the "
             "input file's data_provenance, else 'unspecified')",
    )
    args = parser.parse_args(argv)

    text = Path(args.input).read_text(encoding="utf-8")
    records, meta = load_records_json(text)
    cfg = ProtocolConfig(
        agreement_threshold=float(meta.get("agreement_threshold", 0.90))
    )
    audit = build_audit(
        records,
        cfg,
        run_id=args.run_id if args.run_id is not None else meta.get("run_id"),
        data_provenance=(
            args.data_provenance
            if args.data_provenance is not None
            else str(meta.get("data_provenance", "unspecified"))
        ),
    )
    rendered = render_text(audit)
    sys.stdout.write(rendered)
    if args.json_out:
        Path(args.json_out).write_text(audit_to_json(audit), encoding="utf-8")
    if args.text_out:
        Path(args.text_out).write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
