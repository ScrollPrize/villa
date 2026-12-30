# REPORT — SheetKeeper measurement/audit harness (local build, 2026-12-29)

Built locally under `~/workspace/progress-hitters-2026-12-29/sheetkeeper-harness/`.
**No repo push, nobody contacted.** No Paris 4 data was used and no real
measurement is claimed anywhere in this folder; every number in examples,
fixtures, and tests is synthetic and labelled synthetic.

Scope honoured throughout: **v0.1 logs decision examples only; bias
application is v0.2**, stated in README, PROTOCOL, audit output
(`bias_applied: false`), and enforced by the decision-log schema validator.

## What was built

1. **`PROTOCOL.md`** — mechanical intervention protocol:
   - One intervention = one disagreement region presented to a human for one
     decision, counted at presentation; outcome/duration/clicks don't change
     it; re-presentations and post-split presentations count again;
     auto-accepted = 0; still-human = 0 interventions, 0 verified area,
     reported.
   - Agreement score = modal-label share of ensemble; proposed pre-committed
     threshold **τ = 0.90** (any dissent in a 3-member ensemble triggers
     review; labelled a proposal to freeze, not a measured optimum).
   - Disagreement region = maximal connected component of disagreement
     elements (agreement < τ or topology-flagged), edge-adjacency for mesh
     faces / 6-connectivity for voxels, minimum size 1 element (no dropping
     small regions).
   - Verified-correct area from held-out labels only, each element once;
     unverified / incorrect / unresolved / duplicate area excluded and
     counted; physical scale source required before claiming cm².
   - Per-cube table for all 58 Paris 4 cubes in every arm; headline =
     area-weighted aggregate, mean/median per-cube secondary; three-arm
     comparison (SheetKeeper vs A, vs B, B vs A).
   - Arm mapping stated pre-run, including Baseline B re-inspection counting
     per inspection and Baseline A labelled manual-proxy if no human run
     happens.
   - Anti-gaming: same protocol all arms, thresholds frozen + hashed before
     outcomes, no tuning on test cubes, no dropped cubes/regions, numerator
     traceability via region ids, deterministic ranking, operator-order /
     proxy labelling, scope honesty.
   - Falsification conditions for the headline claim.

2. **`sheetkeeper_harness/harness.py`** — pure-Python stdlib module + CLI
   (`python3 -m sheetkeeper_harness <records.json>`):
   - `CubeRecord` (arm, interventions, verified area cm²,
     frozen/reconnected/still-human, optional total_regions +
     partition_declared), strict validation (negatives, NaN/inf, bool/float
     counts, unknown/missing fields, duplicates all rejected loudly).
   - Per-cube interventions/cm²; per-arm area-weighted (headline) and
     mean/median per-cube aggregates; reductions vs baselines (absolute,
     ratio, percent); cube-set identity check across arms with warnings;
     audit JSON (`audit_to_json`, NaN/Infinity impossible) and text
     (`render_text`) emission with provenance and v0.1 scope block.
   - Honest zero handling: zero verified area → rate undefined (`null`),
     never 0/inf, interventions still counted in the aggregate numerator and
     cube named in `undefined_rate_cube_ids`; zero interventions on positive
     area → genuine 0.0; reduction vs zero/undefined baseline → undefined
     percent, absolute difference still reported; negative reductions not
     clipped.

3. **`TOPOLOGY_FIXTURES.md` + `sheetkeeper_harness/topology.py`** —
   falsification fixtures, all synthetic:
   - Planted winding jump `0,0,0,2,2,2` (geometrically continuous) rejected,
     violation at index 3, Δ=+2; negative jump Δ=−3 also rejected.
   - Legitimate sharp turn (180° reversal, constant winding) accepted;
     geometry alone never rejects (sharp-turn ≥120° label is audit-only).
   - **Boundary stated: `|Δw| = 1` is accepted** (adjacent sheet), recorded
     as a boundary step; acceptance is not proof of correctness and review
     may still be triggered by agreement.
   - Empty/singleton paths accepted vacuously but flagged
     `insufficient_evidence`; non-integer windings / non-finite positions
     raise. `evaluate_fixtures` reports detection/false-reject over the
     supplied fixtures with zero-denominator rates as `None`.

4. **`sheetkeeper_harness/audit_schema.py`** — integration contract in code:
   required fields + validators for proposal, per-cube audit record, and
   v0.1 decision-log entry, including cross-field rules (topology-rejected
   ⇒ not auto-accept; `len(intervention_region_ids) == interventions`;
   terminal counts sum to `total_regions`; `bias_applied` must be `false`,
   `bias_version` null in v0.1).

5. **`README.md`** — quick start, input format, full integration contract for
   `orchestrator.py` (proposal/audit/decision fields), and the current
   skeleton bugs to fix in `sa6ag9/sheetkeeper` as briefed (not re-verified
   against the live repo in this local build): missing
   topology/uncertainty/wrappers modules (imports fail); `..wrappers`
   relative import escaping the top-level package; `cli` module absent;
   README reproduce command vs repo layout (must be cold-tested from a fresh
   clone); README bias claim must be scoped to v0.2 with decision logging
   present but no closed loop in v0.1. Suggested fix order included.

6. **`examples/synthetic_records.json`** — synthetic, hand-computable:
   Baseline A area-weighted 2.0/cm², Baseline B 1.125/cm², SheetKeeper
   0.5/cm²; synthetic reductions 75% vs A and 55.555…% vs B. Labelled
   synthetic in-file and in emitted audit provenance; **not a result**.

## Test results (exact, run locally 2026-12-29, Python 3.12.3)

```
$ python3 -m unittest discover -s tests
...............................................................
----------------------------------------------------------------------
Ran 63 tests in 0.007s
OK
```

Per file: `tests.test_harness` 38 tests OK; `tests.test_topology` 12 tests
OK; `tests.test_audit_schema` 13 tests OK. (38 + 12 + 13 = 63.)

CLI verified on the synthetic example:
`python3 -m sheetkeeper_harness examples/synthetic_records.json` emits the
per-cube table, aggregates, and comparisons above with
`cube_sets_identical_across_canonical_arms: True`, `Warnings: none`, and
`bias_applied=false`. Fixture evaluation over the 5 built-in synthetic
fixtures: true-reject 2, missed-violation 0, true-accept 3, false-reject 0
(detection 1.0, false-reject 0.0 **on the synthetic fixture set only**).

## Open decisions (Savage's, before any headline run)

- Freeze τ (proposed 0.90); confirm element type and connectivity.
- Confirm `frozen / reconnected / still_human` are a disjoint partition of
  `total_regions` (harness enforces it only when declared).
- Baseline A: real manual run vs labelled manual-proxy, and its construction.
- Winding sampling spacing on real paths: confirm `|Δw| > 1` is truly a
  violation at that spacing, or re-state/re-freeze the rule before the run.
- Demo cube vs full 58-cube headline set; label source and area-scale source
  for verified cm².

## Not done / not claimed

- No integration into `sa6ag9/sheetkeeper`, no push, no contact.
- No Paris 4 run, no real intervention counts, no verified-area numbers.
- Skeleton-bug list is from the task brief, not a fresh live-repo audit.
