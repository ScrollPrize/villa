"""Topology-prior falsification fixtures (synthetic).

Claim under test (v0.1, stated so it can fail):
    A local path whose winding index jumps by more than 1 in a single step
    (|w[i] - w[i-1]| > 1) violates sheet ordering and must be rejected,
    even if the path is geometrically continuous.
    A legitimate sharp geometric turn with winding step 0 or +/-1 must NOT
    be rejected on geometry alone.
    Boundary: a step of exactly |delta| == 1 is ACCEPTED by the prior
    (adjacent-sheet transition). It is recorded as a boundary step in the
    audit so its frequency is visible; acceptance by the prior is not proof
    the step is correct, and other uncertainty signals may still route the
    region to human review under the intervention protocol.

All fixtures in this module are SYNTHETIC. They test the decision rule,
not performance on Paris 4 or any real scroll data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

# Proposed-to-freeze geometric threshold, used only to *label* a turn as
# sharp in fixtures/audit. It never causes rejection by itself.
SHARP_TURN_THRESHOLD_DEGREES = 120.0


@dataclass(frozen=True)
class WindingCheck:
    accepted: bool
    n_steps: int
    max_abs_delta: Optional[int]  # None when there are no steps
    violations: tuple[dict[str, Any], ...]       # steps with |delta| > 1
    boundary_steps: tuple[dict[str, Any], ...]   # steps with |delta| == 1
    sharp_turns: tuple[dict[str, Any], ...]      # geometric turns >= threshold
    insufficient_evidence: bool  # True when n_steps == 0 (vacuous acceptance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "n_steps": self.n_steps,
            "max_abs_delta": self.max_abs_delta,
            "violations": list(self.violations),
            "boundary_steps": list(self.boundary_steps),
            "sharp_turns": list(self.sharp_turns),
            "insufficient_evidence": self.insufficient_evidence,
            "rule": "reject iff any |winding[i]-winding[i-1]| > 1; |delta|==1 accepted (boundary)",
        }


def _validate_windings(windings: Sequence[Any]) -> list[int]:
    out: list[int] = []
    for i, w in enumerate(windings):
        if isinstance(w, bool) or not isinstance(w, int):
            raise ValueError(
                f"winding[{i}] must be an int, got {type(w).__name__}: {w!r}"
            )
        out.append(w)
    return out


def _validate_positions(
    positions: Optional[Sequence[Sequence[Any]]], n: int
) -> Optional[list[tuple[float, ...]]]:
    if positions is None:
        return None
    if len(positions) != n:
        raise ValueError(
            f"positions length {len(positions)} != windings length {n}"
        )
    out: list[tuple[float, ...]] = []
    dim: Optional[int] = None
    for i, p in enumerate(positions):
        coords = tuple(float(c) for c in p)
        if dim is None:
            dim = len(coords)
            if dim < 2:
                raise ValueError("positions must have at least 2 coordinates")
        elif len(coords) != dim:
            raise ValueError(f"positions[{i}] has dimension {len(coords)}, expected {dim}")
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"positions[{i}] contains a non-finite coordinate: {p!r}")
        out.append(coords)
    return out


def _turning_angle_degrees(
    a: tuple[float, ...], b: tuple[float, ...], c: tuple[float, ...]
) -> Optional[float]:
    """Angle between segments a->b and b->c in degrees; None if degenerate."""
    v1 = tuple(b[i] - a[i] for i in range(len(a)))
    v2 = tuple(c[i] - b[i] for i in range(len(a)))
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 == 0.0 or n2 == 0.0:
        return None
    cosang = sum(v1[i] * v2[i] for i in range(len(a))) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


def check_winding_path(
    windings: Sequence[int],
    positions: Optional[Sequence[Sequence[float]]] = None,
    *,
    sharp_turn_threshold_degrees: float = SHARP_TURN_THRESHOLD_DEGREES,
) -> WindingCheck:
    """Apply the topology prior to one path.

    Rejection depends only on winding steps. Positions, when supplied, are
    used solely to label sharp turns; a sharp turn never rejects a path.
    An empty or single-point path is accepted vacuously and flagged
    insufficient_evidence=True -- it must not be counted as a passed test
    of the prior.
    """
    ws = _validate_windings(windings)
    pos = _validate_positions(positions, len(ws))

    violations: list[dict[str, Any]] = []
    boundary: list[dict[str, Any]] = []
    max_abs: Optional[int] = None
    for i in range(1, len(ws)):
        delta = ws[i] - ws[i - 1]
        max_abs = abs(delta) if max_abs is None else max(max_abs, abs(delta))
        step = {"index": i, "from_winding": ws[i - 1], "to_winding": ws[i], "delta": delta}
        if abs(delta) > 1:
            violations.append(step)
        elif abs(delta) == 1:
            boundary.append(step)

    sharp: list[dict[str, Any]] = []
    if pos is not None:
        for i in range(1, len(pos) - 1):
            angle = _turning_angle_degrees(pos[i - 1], pos[i], pos[i + 1])
            if angle is not None and angle >= sharp_turn_threshold_degrees:
                sharp.append({"index": i, "turning_angle_degrees": angle})

    return WindingCheck(
        accepted=not violations,
        n_steps=max(0, len(ws) - 1),
        max_abs_delta=max_abs,
        violations=tuple(violations),
        boundary_steps=tuple(boundary),
        sharp_turns=tuple(sharp),
        insufficient_evidence=len(ws) < 2,
    )


# ---------------------------------------------------------------------------
# Synthetic fixtures. Each returns a plain dict so fixtures can be serialised
# into an audit / test report with their expected verdict attached.
# ---------------------------------------------------------------------------

def fixture_winding_jump() -> dict[str, Any]:
    """SYNTHETIC: geometrically continuous path, winding jumps +2 in one step.

    Positions advance by one unit per step (locally continuous); the winding
    sequence 0,0,0,2,2,2 is globally wrong by the prior and must be rejected
    at index 3 with delta +2.
    """
    return {
        "name": "synthetic_winding_jump_plus2",
        "synthetic": True,
        "windings": [0, 0, 0, 2, 2, 2],
        "positions": [[float(i), 0.0] for i in range(6)],
        "expected_accepted": False,
        "expected_violation_indices": [3],
    }


def fixture_winding_jump_negative() -> dict[str, Any]:
    """SYNTHETIC: winding jumps -3 in one step; must be rejected."""
    return {
        "name": "synthetic_winding_jump_minus3",
        "synthetic": True,
        "windings": [3, 3, 0, 0],
        "positions": [[float(i), 0.0] for i in range(4)],
        "expected_accepted": False,
        "expected_violation_indices": [2],
    }


def fixture_sharp_turn() -> dict[str, Any]:
    """SYNTHETIC: legitimate sharp turn, no winding violation; must be accepted.

    Path goes east then reverses direction (180-degree turn at index 2)
    while winding stays constant. Geometry alone must not reject it.
    """
    return {
        "name": "synthetic_legitimate_sharp_turn",
        "synthetic": True,
        "windings": [1, 1, 1, 1, 1],
        "positions": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
        "expected_accepted": True,
        "expected_violation_indices": [],
    }


def fixture_boundary_step() -> dict[str, Any]:
    """SYNTHETIC: boundary case |delta| == 1; ACCEPTED, recorded as boundary.

    Winding 0,0,1,1,2 steps by exactly one winding twice. The prior accepts
    adjacent-sheet transitions; both steps must appear in boundary_steps.
    """
    return {
        "name": "synthetic_boundary_step_equals_1",
        "synthetic": True,
        "windings": [0, 0, 1, 1, 2],
        "positions": [[float(i), 0.0] for i in range(5)],
        "expected_accepted": True,
        "expected_violation_indices": [],
        "expected_boundary_indices": [2, 4],
    }


def fixture_sharp_turn_with_boundary_step() -> dict[str, Any]:
    """SYNTHETIC: sharp turn AND a |delta|==1 step; still accepted."""
    return {
        "name": "synthetic_sharp_turn_plus_boundary_step",
        "synthetic": True,
        "windings": [0, 0, 1, 1],
        "positions": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 0.0]],
        "expected_accepted": True,
        "expected_violation_indices": [],
        "expected_boundary_indices": [2],
    }


def all_fixtures() -> list[dict[str, Any]]:
    return [
        fixture_winding_jump(),
        fixture_winding_jump_negative(),
        fixture_sharp_turn(),
        fixture_boundary_step(),
        fixture_sharp_turn_with_boundary_step(),
    ]


def evaluate_fixtures(fixtures: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Run fixtures through the prior and summarise detection / false rejects.

    Rates are over the supplied fixtures only. With the built-in synthetic
    set these numbers describe the fixture set, not real-world performance.
    A rate with a zero denominator is None, never 0.
    """
    results: list[dict[str, Any]] = []
    tp = fn = tn = fp = 0  # positive = "should reject" (planted violation)
    for fx in fixtures:
        check = check_winding_path(fx["windings"], fx.get("positions"))
        expected_accepted = bool(fx["expected_accepted"])
        correct = check.accepted == expected_accepted
        if not expected_accepted and not check.accepted:
            tp += 1
        elif not expected_accepted and check.accepted:
            fn += 1
        elif expected_accepted and check.accepted:
            tn += 1
        else:
            fp += 1
        results.append({
            "name": fx["name"],
            "synthetic": bool(fx.get("synthetic", False)),
            "expected_accepted": expected_accepted,
            "actual_accepted": check.accepted,
            "correct": correct,
            "check": check.to_dict(),
        })
    return {
        "n_fixtures": len(fixtures),
        "all_synthetic": all(bool(fx.get("synthetic", False)) for fx in fixtures),
        "true_reject": tp,
        "missed_violation": fn,
        "true_accept": tn,
        "false_reject": fp,
        "detection_rate_on_planted_violations": (tp / (tp + fn)) if (tp + fn) > 0 else None,
        "false_reject_rate_on_legitimate_paths": (fp / (fp + tn)) if (fp + tn) > 0 else None,
        "results": results,
    }
