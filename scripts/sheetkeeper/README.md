# SheetKeeper Orchestrator

A single CPU pipeline that turns GrowPatch Retrace + Witness, Scrollphase reconnect, and Scrollphase Repair into one operator pass that produces more verified-correct surface with fewer human steps.

**Version 0.2** — the modules are real and the demo below is measured on real data. What is real, what is substituted, and what remains future work is stated plainly under Status.

## What it does

Input: a trusted seed + a traced surface mesh in tifxyz format (the June PHercParis4 mesh for the demo; Paris 4 cubes are the intended working data).

1. **Global topology prior** — a winding field fitted from the mesh itself: the scroll axis line is estimated from the mesh's own grid-step directions and a circle fit in the perpendicular plane; each vertex's polar angle around that axis is unwrapped continuously over the traced surface (BFS from the seed), giving a winding number in turns per vertex. A proposed join whose anchors' windings step by more than one winding is rejected before the operator sees it (Knights' rule: |Δw| > 1 rejects; |Δw| = 1 is accepted and recorded as a boundary step; sharp turns are labelled, never rejected).

2. **Local primitives** (thin wrappers around the tools already submitted — no reimplementations; sources and hashes in `vendor/VENDOR.md`):
   - GrowPatch Retrace wrapper: loads the mesh, quarantines vertices incident to fold-flagged quads (FoldFix's committed detection rule), drops sub-minimum components. Traced vertices are never moved.
   - Reconnect wrapper: **substituted, stated plainly** — the real Scrollphase consumes native CT volumes and no CT volume is in custody, so reconnection runs PR #3120's Cubic Hermite stripe repair (the closest real artifact; the code whose June output the villa reviewer audited). Each filled gap is a proposed join, scored by its worst seam-quad angle and checked against the topology prior; refused joins revert and are recorded.
   - Scrollphase Repair wrapper: PR #3135's geometry stage verbatim (clamped plate + curvature extension) fills residual holes per component under FoldFix's window rule; components with no valid window are abstained and reported, never silently filled. The #3135 profile stage is not run (it needs the PHerc. 1447 M7 volume; none in custody for this data — the same limitation FoldFix disclosed).

3. **Uncertainty-guided active review** — an ensemble of 4 hypotheses (prior on/off × reconnect threshold 0.6/0.75). Positions where at least τ = 0.90 of hypotheses agree within 1 voxel of the ensemble median are pre-accepted; the rest group into connected disagreement regions ranked by the area they would unlock. Positions the topology prior flagged are disagreement elements even at full agreement. Refused joins and repair abstentions join the ranked list as still-human sites.

4. **Decision-to-data loop (logging only)** — every operator accept/reject is written as a labeled record (site, human verdict) to a JSONL decisions file, each carrying `bias_applied: false` and `bias_version: null`. Records are **logged, never applied**: no run reads them back. Applying the logged bias remains future work; no text or output claims otherwise.

Output: a single proposal surface plus an audit — pre-accepted area, the ranked disagreement map, still-human sites, and the exact intervention count — and, for labelled runs, a measurement audit under Knights' intervention protocol (`harness/`).

## Measured quantity

**Human interventions per cm² of verified-correct surface**, under the intervention protocol in `harness/PROTOCOL.md` (one intervention = one region presented for one decision; verified-correct area from held-out labels only; zero verified area → undefined rate, never 0 or ∞).

## Demo — measured, June PHercParis4 window (2026-12-29)

One window (rows 1560–1660 × cols 5800–8150) of the public June mesh; full protocol and constructions in `demo/DEMO.md`, artifacts in `demo/output/`.

- Main window: SheetKeeper presents **16** regions (5 disagreement regions + 6 refused joins + 5 repair abstentions) and pre-accepts 5.28 cm²; the sequential tools chain presents 85; a labelled manual-proxy construction gives 62. No held-out labels on this cube → verified area 0 in every arm, rates undefined (not dressed up).
- Leave-out window (96 traced vertices carved out as held-out labels): SheetKeeper **16 interventions**, Baseline B (tools sequential) **91**, same verified-correct area 0.000737 cm² (79/96 elements within 1 voxel, 17 beyond, in both arms) → **21,715 vs 123,504 interventions per verified cm²** — a reduction of **82.4%** on the leave-out window alone (16 vs 91). Pooled across both cubes (the main cube adds interventions but zero verified area), the area-weighted headline reduction is **81.8%**.
- The reviewer-verified folded-repair span (PR #3120, quad (1610, 6987)) is refused in all 4 hypotheses and never pre-accepted — by the seam-smoothness score (0.021), not the topology prior: its anchors measure the same winding (0.972 / 0.975 turns), because a local fold is not a winding violation.

This is a partial/demo run in the protocol's sense (one window, not the 58 Paris 4 cubes) and must not be read as the headline benchmark.

## Status

Real in v0.2: topology prior (polar-unwrap field), uncertainty partition (τ agreement vs ensemble median, 4-connected regions, real 3D areas), all three wrappers (with the one substitution stated above), the measurement harness (Knights' code, vendored byte-identical in `harness/`), the decision log, and the demo. Still future work: applying the decision-log bias; the Scrollphase wrapper against a real CT volume; a vectorised winding unwrapper (the BFS fit is Python and window-scale); the full 58-cube Paris 4 measurement. τ = 0.90 is Knights' proposed freeze value, pending Savage's ruling. The terminal frozen/reconnected/still-human partition semantics are likewise pending Savage's decision; demo records declare `partition_declared: false`.

## Run it

Layout rule (inherited from villa): the package folder must be named `sheetkeeper` for imports to resolve. From a checkout named `sheetkeeper`:

```
python3 -m sheetkeeper.cli --volume <tifxyz-dir> --seed X,Y,Z --out proposal
python3 tests/run_all.py        # both test suites (ours + Knights' vendored)
python3 demo/run_demo.py        # regenerates demo/output from the June mesh in custody
```

Tests: 24 SheetKeeper tests pass; Knights' vendored harness suite runs 63 with 61 passing and 2 errors caused solely by `examples/synthetic_records.json`, which was not included in his PR #173 landing (documented in FIXES-v2.md; his code is byte-identical and unmodified).

CPU only. No new learned weights. MIT licensed.
