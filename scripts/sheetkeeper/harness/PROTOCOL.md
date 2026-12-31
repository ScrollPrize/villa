# SheetKeeper intervention protocol — mechanical counting spec (v0.1)

Status: **proposed protocol to freeze before the headline run.** Nothing in
this document is a measured result. Numbers named as thresholds are
pre-commitments to adopt or replace *before* outcomes are inspected, not
optima found in data.

Scope reminder: **v0.1 logs decision examples only. Bias application is
v0.2.** No v0.1 claim may state or imply a closed loop, learned bias, or
improvement from logged decisions.

## 1. Measured quantity

Headline quantity, per arm:

```
interventions per cm² of verified-correct surface
    = (sum over cubes of interventions)
      / (sum over cubes of verified-correct area in cm²)
```

This **area-weighted aggregate is the pre-committed headline**. The
unweighted mean of per-cube rates and the median per-cube rate are reported
as secondary diagnostics only, because a mean-of-rates weights a cube with a
sliver of verified area the same as a cube with a large verified surface.

Evaluation set: the **58 Paris 4 cubes**, identical cube set in every arm.
A run covering fewer cubes is a partial/demo run and must be labelled with
the exact cube ids it covers; it is not the headline number.

## 2. Arms

| Arm id (exact string in records) | Meaning |
|---|---|
| `baseline_a_manual` | Baseline A — manual / tools-independent workflow |
| `baseline_b_tools_sequential` | Baseline B — the tools run sequentially, operator inspects all tool outputs |
| `sheetkeeper` | SheetKeeper orchestrator (topology prior + uncertainty-guided active review) |

The same counting protocol (§3–§6) applies to all three arms. An arm may
differ in *which regions get presented*; it may not differ in *what counts
as an intervention* or *what counts as verified-correct area*.

## 3. Elements, agreement, disagreement regions

- **Element**: the smallest surface unit carrying a label assignment (mesh
  face or voxel, whichever the run uses). The element type is fixed for the
  whole run and recorded in the audit. Element types are never mixed within
  a run.
- **Agreement score** of an element:
  `(ensemble members agreeing with the modal label) / (total ensemble members)`.
  The ensemble membership is fixed for the run and recorded per proposal
  (`ensemble_votes`).
- **Agreement threshold τ (tau)**: pre-committed before the run. Proposed
  default **τ = 0.90**, chosen so that with a 3-member ensemble any dissent
  (agreement 2/3 ≈ 0.667) is disagreement and unanimity (1.0) is not. If
  Savage freezes a different τ, that value replaces 0.90 everywhere and is
  hashed into the run config *before* outcomes are seen.
- **Disagreement element**: agreement score **< τ**, OR flagged by the
  topology prior (winding violation, §7 / TOPOLOGY_FIXTURES.md). Either
  trigger suffices.
- **Disagreement region**: a maximal connected component of disagreement
  elements, where connectivity is **edge-adjacency for mesh faces** or
  **6-connectivity for voxels** (face neighbours only, not edge/corner
  diagonals). Agreement elements separate regions; Euclidean proximity alone
  does not merge regions.
- **Minimum region size: 1 element.** Small disagreement regions are never
  dropped, merged away, or thresholded out of the count. A region is either
  presented (counts, §4), auto-accepted under the rules below, or left
  still-human (excluded from verified area, reported).
- **Region identity** is frozen at presentation time and identified by a
  hash of its sorted element ids (`region_id`, `element_ids_hash`).

Auto-acceptance: a region may be auto-accepted (zero interventions) only if
every element in it has agreement ≥ τ **and** the topology prior accepts it.
Anything else that enters the verified surface must have been presented.

## 4. One intervention — exact definition

> **One intervention = one disagreement region presented to a human for one
> decision, counted at presentation time.**

Consequences, all pre-committed:

1. The outcome does not change the count: accept, reject, edit, and defer
   each count as the one intervention that was presented.
2. Duration, clicks, and keystrokes inside a presented region do not change
   the count. (If operator time is ever reported, it is a separate,
   secondary quantity — never folded into the intervention count.)
3. **Re-presentation counts again.** If a region is presented, edited, and
   presented again, that is 2 interventions, and the audit lists the region
   id twice, in presentation order.
4. **Splitting counts per presented piece.** If a region is split after
   presentation and the pieces are presented separately, each presented
   piece is a new intervention. Merging regions *before* any presentation
   yields one region and, if presented, one intervention.
5. Auto-accepted regions count **0**. Regions never presented and never
   auto-accepted are **still-human**: they count 0 interventions, contribute
   **0** to verified-correct area, and are reported in `still_human_count`.
   Leaving work unresolved therefore cannot improve the rate — it shrinks
   the denominator, and the unresolved count is printed next to the rate.
6. Every intervention must be traceable: the per-cube audit carries
   `intervention_region_ids` whose length equals the intervention count.

### How the definition maps onto each arm

- **SheetKeeper**: regions failing auto-acceptance are ranked (by area
  unlocked, descending, tie-broken by region id for determinism) and
  presented in that order. Each presentation counts 1.
- **Baseline B (tools sequential, inspect-all)**: the operator inspects each
  tool's output regions in sequence. Each inspection presentation counts 1,
  **including inspecting the same underlying region again for a second or
  third tool** — that repeated inspection is exactly the operator cost this
  baseline exists to measure. This rule is stated here, before the run, so
  it cannot be chosen afterwards to flatter either side.
- **Baseline A (manual / tools-independent)**: no tool pre-acceptance exists,
  so no region is auto-accepted. The candidate surface is partitioned into
  decision regions by the same region rules (§3) and every region requiring
  a human tracing/correction decision is presented and counts 1. If a fully
  human baseline cannot be run cold, Baseline A must be labelled a
  **manual-proxy** with its construction stated in the audit provenance —
  never presented as a measured human run that did not happen.

## 5. Verified-correct area

Verified-correct area for a cube/arm is computed from **held-out labels /
truth**, never from the arm's own confidence:

```
verified_correct_area_cm2
  = sum of physical areas of elements whose final label
    matches the held-out label exactly (sheet identity / winding),
    each element counted at most once
```

Rules:

1. An element with no held-out label is **unverified**: excluded from the
   denominator and counted in `n_elements_unverified`. Unverified is not
   correct.
2. An element whose final label disagrees with the held-out label is
   **incorrect**: excluded, counted in `n_elements_incorrect` — including
   auto-accepted elements that turn out wrong. Auto-acceptance is a bet;
   wrong bets shrink verified area.
3. Still-human / unresolved elements contribute 0 verified area.
4. Duplicate or overlapping claims on the same element count its area
   **once**; overlaps are flagged in the audit, not double-counted.
5. Physical scale: element area in cm² comes from a stated scale source
   (`area_scale_source` in the audit — e.g. voxel size or mesh units, with
   the conversion, e.g. mm² ÷ 100 = cm²). If the physical scale is unknown,
   the run may not claim cm²; report per-element or per-unit rates labelled
   as such.
6. The label source (`label_source`) and input hashes are recorded in every
   per-cube audit record. Labels used to tune τ or any other parameter are
   not held-out labels for the headline run.

## 6. Reporting: per-cube, aggregate, three-arm comparison

Every run emits, for **every** cube in **every** arm (no cherry-picking,
no dropped cubes):

- interventions, verified-correct area cm², interventions/cm²,
  frozen / reconnected / still-human counts;
- per-arm aggregate: total interventions, total verified area,
  **area-weighted rate (headline)**, mean and median per-cube rate,
  number of cubes whose per-cube rate is undefined, listed by cube id;
- three-arm comparison on area-weighted rates: SheetKeeper vs Baseline A,
  SheetKeeper vs Baseline B, and Baseline B vs Baseline A, each as absolute
  difference, ratio, and percent reduction
  `(baseline − treatment) / baseline × 100`.

### Zero and undefined cases (honest handling)

- Per-cube rate with **zero verified area is undefined** (JSON `null`,
  text `undefined`) — whether interventions were 0 or many. It is never
  reported as 0 and never as infinity.
- Zero interventions with positive verified area is a genuine rate of
  **0.0** and is reported as such.
- A cube with zero verified area still contributes its interventions (and
  zero area) to the area-weighted aggregate; it is excluded only from the
  mean/median of per-cube rates, and is named in
  `undefined_rate_cube_ids`.
- If an arm's total verified area is zero, its headline rate is undefined.
- Percent reduction against a **zero baseline rate is undefined** (a zero
  rate cannot be improved in relative terms); the absolute difference is
  still reported. Reduction against an undefined rate is undefined.
- Negative reductions (treatment worse than baseline) are reported as
  negative numbers, not clipped at zero.

### Terminal-state counts

`frozen_count` (auto-accepted and locked), `reconnected_count` (reconnected
after review/repair), and `still_human_count` (unresolved at end) are
reported per cube and per arm. The proposed semantics is a **disjoint
partition** of `total_regions`; the harness enforces
`frozen + reconnected + still_human == total_regions` when the orchestrator
declares that partition. **Savage to confirm these semantics match the
orchestrator's intent before the headline run** — if `reconnected` is a
subset of another state in his design, the schema must say so instead, and
the partition check must not be declared.

## 7. Topology prior (summary; full spec in TOPOLOGY_FIXTURES.md)

A local path is rejected if any single step changes winding index by more
than 1 (`|Δw| > 1`). A step of exactly `|Δw| = 1` is **accepted** (adjacent
sheet) and recorded as a boundary step. Geometric sharpness alone never
rejects a path. Rejected regions may not be auto-accepted.

## 8. Anti-gaming rules

1. **Same protocol, all arms.** One definition of intervention, one τ, one
   region rule, one verified-area rule, identical cube set, identical
   held-out labels.
2. **Pre-committed thresholds.** τ, region connectivity, minimum region
   size, headline aggregate, and the Baseline B re-inspection rule are
   frozen and hashed (`config_hash`) before outcomes on the evaluation
   cubes are inspected. Any change after seeing outcomes makes the run
   exploratory; it must be labelled as such and may not replace the
   headline.
3. **No tuning on the test cubes.** Parameters are not fitted on the 58
   Paris 4 cubes whose labels verify the headline. Tuning data, if any, is
   disjoint and named.
4. **No dropped cubes, regions, or interventions.** All 58 cubes appear in
   every arm's table, including zero-area and undefined-rate cubes. Small
   regions count. Re-presentations count. Deferrals count.
5. **Denominator integrity.** Verified area comes only from held-out labels
   (§5). Unverified, incorrect, unresolved, and duplicate area never enters
   it. Shrinking the claimed surface cannot help: it shrinks the
   denominator while presented interventions stay in the numerator, and
   still-human counts are printed beside every rate.
6. **Numerator integrity.** Every intervention names its region id;
   `len(intervention_region_ids) == interventions` is schema-enforced.
7. **Operator effects.** Where a human operates an arm, arm order is
   randomised or counterbalanced across cubes and the operator is not told
   which arm produced a region where that is feasible; operator identity
   and order are recorded. Where no human ran, the arm is labelled a proxy
   with its construction stated (§4).
8. **Deterministic ranking.** Review-queue order is a deterministic function
   of recorded scores (area unlocked descending, region-id tie-break), so a
   cold re-run presents regions in the same order.
9. **Traceability.** Every number in the headline table traces to a
   per-cube audit record carrying run id, code version, config hash, label
   source, area-scale source, and input hashes.
10. **Scope honesty.** v0.1 logs decision examples; it does not apply a
    learned bias. Decision-log entries carry `bias_applied: false` and
    `bias_version: null`, schema-enforced. Any bias claim is v0.2 and needs
    its own measurement under this protocol.

## 9. What would falsify the headline claim

- SheetKeeper's area-weighted rate is not below both baselines on the
  identical 58-cube set under the frozen protocol; or
- the apparent gain comes with a still-human count or unverified area large
  enough that verified area is not comparable across arms; or
- the topology prior rejects legitimate sharp turns or accepts planted
  winding jumps in the fixture suite (TOPOLOGY_FIXTURES.md).
