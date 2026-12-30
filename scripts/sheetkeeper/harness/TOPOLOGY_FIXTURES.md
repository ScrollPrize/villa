# Topology-prior falsification fixtures (v0.1)

All fixtures here are **synthetic**. They test whether the decision rule
does what the claim says; they measure nothing about Paris 4 or any real
scroll. Detection / false-reject rates computed over this fixture set
describe the fixture set only and must be labelled synthetic wherever
reported.

## Claim under test

SheetKeeper's global topology prior rejects local paths that violate sheet
ordering, without rejecting legitimate sharp turns:

- **Reject** a path if any single step changes the integer winding index by
  more than one: `|w[i] − w[i−1]| > 1`. Such a path can be locally
  (geometrically) continuous while being globally on the wrong sheet —
  exactly the planted failure the prior exists to catch.
- **Accept** a path whose winding steps are all `|Δw| ≤ 1`, regardless of
  geometric sharpness. A sharp turn is a property of the sheet's shape, not
  evidence of a winding violation.
- **Boundary behaviour, stated plainly: a step of exactly `|Δw| = 1` is
  ACCEPTED by the prior** (a transition to the adjacent sheet). It is
  recorded as a boundary step in the audit so boundary frequency is visible.
  Acceptance by the prior is not proof the step is correct; the uncertainty
  / agreement signal may still route such a region to human review under
  PROTOCOL.md. The prior's job at the boundary is to not reject; the review
  queue's job is to decide.

## Fixture suite (implemented in `sheetkeeper_harness/topology.py`)

| Fixture | Synthetic input | Expected verdict | Why |
|---|---|---|---|
| `synthetic_winding_jump_plus2` | windings `0,0,0,2,2,2`, positions advancing 1 unit/step | **Rejected**, violation at index 3, Δ=+2 | Locally continuous, globally wrong by >1 winding |
| `synthetic_winding_jump_minus3` | windings `3,3,0,0` | **Rejected**, violation at index 2, Δ=−3 | Sign does not matter; magnitude does |
| `synthetic_legitimate_sharp_turn` | windings `1,1,1,1,1`, path reverses direction (180° turn) | **Accepted**, sharp turn labelled | Geometry alone must not reject |
| `synthetic_boundary_step_equals_1` | windings `0,0,1,1,2` | **Accepted**, boundary steps at indices 2 and 4 | `|Δw| = 1` is the accepted boundary |
| `synthetic_sharp_turn_plus_boundary_step` | windings `0,0,1,1` with a 180° turn | **Accepted**, boundary step at index 2 | Sharp turn + boundary step together still accept |

Additional edge semantics, tested:

- Empty and single-point paths are accepted **vacuously** and flagged
  `insufficient_evidence=True`. They must never be counted as passed tests
  of the prior; `evaluate_fixtures` summaries are over named fixtures only.
- A two-point path with `|Δw| = 2` is rejected; with `|Δw| = 1` accepted as
  boundary.
- Non-integer or boolean winding values are invalid input and raise, rather
  than being rounded into a verdict. Non-finite positions raise. Position /
  winding length mismatch raises.
- Sharp-turn labelling threshold (proposed-to-freeze: turning angle
  ≥ 120°) is used **only to label** turns in fixtures/audit. It never causes
  rejection, so its exact value cannot game the accept/reject verdict.

## How to run

```bash
python3 -m unittest tests.test_topology -v
```

or programmatically:

```python
from sheetkeeper_harness.topology import all_fixtures, evaluate_fixtures
summary = evaluate_fixtures(all_fixtures())  # synthetic fixtures only
```

`evaluate_fixtures` reports true-reject / missed-violation / true-accept /
false-reject counts and rates over the supplied fixtures, with a zero
denominator yielding `None` (undefined), never 0.

## What this does not prove

Passing these fixtures proves the rule is implemented as stated on planted
cases. It does not prove the prior helps on real cubes, that real winding
estimates are accurate enough for the rule to bite, or that legitimate
real paths never step by >1 winding between sampled points. Those need the
Paris 4 run under PROTOCOL.md, with boundary-step frequency and
still-human counts reported beside the headline rate. If real sampling
spacing makes `|Δw| > 1` legitimate, the rule as stated is wrong for that
spacing and must be re-stated (and re-frozen) before the headline run —
not quietly relaxed after seeing rejections.
