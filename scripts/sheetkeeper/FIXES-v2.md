# FIXES-v2 — every change from v0.1 to v0.2, and every reconciliation

v0.1 was an honest skeleton: real orchestrator + decision log, stub
topology/uncertainty/wrappers returning fixture values. v0.2 replaces
every stub with the real thing, vendors Knights' measurement harness,
and adds a measured demo. Nothing below is cosmetic; each entry says
what changed and on what evidence.

## core/topology.py — stub → real

- `check_path` now implements **Knights' semantics** (his
  `harness/sheetkeeper_harness/topology.py`, PR #173, the governing
  implementation): rejection iff some |Δw| > 1; |Δw| = 1 accepted and
  recorded as a boundary step (index = destination point); sharp turns
  (≥ 120°) labelled only; empty/single-point paths accepted vacuously
  with `insufficient_evidence`; invalid input (bool/float windings,
  non-finite positions, length mismatch, missing windings) raises.
  **Reconciliation:** my first spec-built version also rejected on
  positional discontinuity (a step longer than 2.5× the median). That
  rule is REMOVED — his spec governs; geometry never rejects.
  His full fixture set (`all_fixtures()` + TOPOLOGY_FIXTURES.md) is
  run against this implementation in tests/test_topology.py.
- The winding estimator went through three measured iterations:
  1. *Radial-bin medians of a stacking-depth layer index* — rejected
     72 of 74 real joins on the June window: bin medians jump by >1
     winding between anchors a few columns apart.
  2. *(x, y)-bucket stacking depth, median-smoothed* — same failure,
     softer: the raw index differs by up to 7 between grid neighbours.
     Both measure how the strip **projects**, not how it **winds**.
  3. *Polar-unwrap field (shipped)*: scroll axis = the grid step
     direction that does not wrap (chosen by coherent polar turning);
     axis line positioned by a Kasa circle fit in the perpendicular
     plane (a centroid origin puts the axis inside the sheet and
     manufactures a half-turn across a flat fragment — measured);
     atan2 branch cut rotated into the largest empty angular sector;
     angles unwrapped by BFS over the traced surface from the seed;
     unreachable components seeded from their 3D-nearest seeded vertex.
     On the June window: neighbour |Δw| median 0.0001 turns, max
     0.001; winding range −0.09..2.00 turns; GT-span anchors
     0.972/0.975 turns. Of 74 proposed joins the prior rejects 2.
  Scaling limit, stated: the BFS unwrapper is Python — window-scale.
  A vectorised unwrapper is future work before full-mesh fits.

## core/uncertainty.py — stub → real, reconciled to PROTOCOL.md

- Real partition: per-vertex agreement fraction = share of hypotheses
  valid AND within 1 voxel of the ensemble median surface (the
  surface analogue of Knights' modal-label share — the mapping is
  documented in the module, since his protocol is written for labelled
  elements and ours are surfaces). Pre-accepted iff fraction ≥ τ.
- **Reconciliation:** regions were 8-connected in my spec build;
  PROTOCOL §3 fixes edge-adjacency (4-connectivity on a grid), so
  regions are 4-connected. A regression test pins diagonal separation.
- **Reconciliation:** `partition(hypotheses, topology_flagged=...)` —
  a topology flag alone makes a position a disagreement element
  (PROTOCOL §3 either-trigger rule).
- Regions carry `region_id` (sha256 of the sorted flat element ids,
  first 16 hex — Knights' deterministic-id rule) and agreement
  min/mean; ranking is area-descending with region_id tie-break
  (PROTOCOL §8.8 determinism). Areas are true 3D quad areas; cm² only
  when a voxel scale exists, else null.

## core/measurement.py — replaced, not patched

- My from-spec event-log harness was **deleted** and replaced by a
  thin adapter over Knights' vendored harness (`harness/`), per the
  rule that his code governs. The adapter re-exports his canonical arm
  ids, audit builders/renderers and validators; `cube_record()`
  validates eagerly through his `CubeRecord`. His null rules govern:
  per-cube rate null at zero verified area; area-weighted headline;
  zero-area cubes still contribute interventions; terminal partition
  enforced only when declared.

## harness/ — Knights' code, vendored byte-identical

- All files from PR #173 (`handoffs/1093-sheetkeeper-harness/`) are
  vendored unmodified (git blob hashes verified against the PR:
  topology ebd1eb1b10, harness dba93124e8, audit_schema fbac191fef,
  __init__ c14e438005, __main__ d3ede7d557; docs and tests likewise).
  The only added file is `harness/__init__.py` (empty package marker).
- **Custody gap in his landing:** his suite references
  `examples/synthetic_records.json`, which was not included in
  PR #173. Run here: 63 tests, 61 pass, 2 errors — both solely that
  missing file. His code is kept byte-identical rather than patched
  around the gap; the file is his to add.
- **Reconciliation tension (recorded, not hidden):** his
  AUDIT_FIELDS require frozen/reconnected/still_human/total_regions.
  The partition semantics are Savage's still-open decision, so demo
  records set `partition_declared: false`, frozen/reconnected = 0, and
  total_regions = still_human_count (refused joins + abstentions) to
  satisfy his validator's arithmetic without inventing a partition.
- Partial coverage: disagreement regions carry his region_id and
  agreement statistics; emitting his full per-region proposal
  contracts is future work.

## wrappers/ — stubs → real calls into the real tools

Sources and SHA-256 pins: `vendor/VENDOR.md`. All vendored code is
byte-identical to its source; nothing was reimplemented.

- `retrace.py` (GrowPatch): loads the tifxyz, quarantines vertices
  incident to quads flagged by FoldFix's committed rule
  (det ≤ 0 | intra > 120° | adjacent > 120°), drops components with
  < 4 complete quads (Retrace's minimum-support rule — deliberately
  NOT a seed-component restriction, which would amputate the far side
  of a gapped sheet). Traced vertices never move.
- `scrollphase.py` (reconnect): **substitution, stated plainly** —
  real Scrollphase consumes native CT volumes; no CT volume is in
  custody. Reconnection therefore runs PR #3120's Cubic Hermite stripe
  repair (vendored; its June output is what the villa reviewer
  audited) behind a PIL-backed tifffile shim (tifffile is not
  installed here). Joins are scored by worst seam-quad angle
  (mesh_geometry signals) and checked with `check_path` against the
  fitted SheetIndex along the join's median row; refused joins revert
  to invalid and are recorded in `rejected_mask` /
  `topology_rejected_mask`.
- `repair.py` (Scrollphase Repair): #3135's `geometry()` verbatim
  (plate + curvature extension) per hole component, in a window chosen
  by FoldFix's window rule (re-stated because the original loads a
  sibling by path; algorithm verified identical). Holes exclude
  rejected-join spans — a refused join is the operator's, never
  silently filled. No-window components abstain with reasons.
  Measured behaviour: on the demo window the rule abstains on the
  residual components whose neighbourhoods are invalid-dense (5 in the
  main pass) — the rule needs a clean 4-knot inset; FoldFix stage 2
  filled its target on the full mesh where one exists. The #3135
  profile stage is not run (needs the PHerc. 1447 M7 volume; same
  disclosed FoldFix limitation). A mesh-profile substitute was
  considered and rejected on FoldFix's leave-out evidence
  (1.62 vx vs the plate's 0.31 vx).

## core/orchestrator.py — Savage's v0.1, minimal documented edits

- Hypotheses now feed the real partition (`partition_with_masks`);
  the run retains `last_partition_masks` and `last_hypotheses` for
  held-out evaluation and the audit trail.
- The proposal gains `still_human_sites` (deduped union of refused
  joins + repair abstentions with seen-in-hypotheses counts), a
  `harness` block whose rates are **null** in a bare run (no held-out
  labels → no verified area, per the harness rule), and `tau`.
- The audit text prints still-human sites and tolerates null areas;
  the CLI prints are None-safe. The decision log is unchanged
  (logging only; `bias_applied: false`, `bias_version: null`).

## Tests

- tests/test_topology.py — Knights' fixture set against `check_path`
  (verdicts, violation/boundary indices), sharp-turn labelling,
  vacuous and raise semantics, score bands, single-sheet fit.
- tests/test_uncertainty.py — known-agreement synthetic surfaces,
  τ sensitivity, coverage dissent, the 4-connectivity regression,
  topology-flag forcing, deterministic ranking, null area without a
  voxel scale.
- tests/test_harness.py — the adapter pinned to Knights' null rules
  (zero-area rate null with interventions counted; genuine 0.0 at
  zero interventions; area-weighted vs mean; cube-set mismatch
  warning; partition enforced only when declared; decision validator
  requires bias fields false/null).
- tests/test_smoke.py — rewritten: tiny synthetic tifxyz, full run,
  gap bridged, harness nulls present.
- tests/run_all.py runs both suites distinctly.
  **Counts: SheetKeeper 24/24 pass. Knights' vendored: 61 pass,
  2 errors (missing example file, above).**

## Demo (demo/DEMO.md, demo/run_demo.py, demo/output/)

- Protocol and arm constructions were written before the run; the
  first execution was discarded as an estimator artefact (see
  topology above) and the discard is recorded in DEMO.md.
- One construction correction at results time, recorded in DEMO.md:
  repair abstentions were added to SheetKeeper's intervention count
  (they are presented decisions); the correction only raises
  SheetKeeper's count (11 → 16 per cube).
- Results (June window, 2026-12-29): leave-out interventions
  **16 (SheetKeeper) vs 91 (Baseline B) vs 68 (Baseline A proxy)** at
  identical verified area 0.000737 cm² (79/96 elements correct, 17
  incorrect, both tool arms); leave-out reduction **82.4%** (16 vs 91);
  pooled two-cube area-weighted reduction **81.8%**.
  Main window: 16 vs 85 vs 62, verified area 0 in all arms (no
  labels), rates undefined. GT span refused in all hypotheses by the
  seam score (0.021), topology prior accepting — the honest split.

## Not changed

- Savage's orchestrator structure and the decision log format.
- `docs/MEASUREMENT.md` (v0.1's protocol note) is superseded by
  `harness/PROTOCOL.md`, which governs; the file is kept for history.
- FIXES.md (the v0.1 claims audit) is kept; this file supersedes it
  where they overlap.
