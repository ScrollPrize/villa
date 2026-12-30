# SheetKeeper v0.2 — June-mesh demo (protocol stated BEFORE the run)

This is a **partial/demo run** in the sense of harness/PROTOCOL.md §1:
it covers one window of one public mesh, not the 58 Paris 4 cubes, and
must not be read as the headline number. Everything below was written
before `run_demo.py` was executed; measured results are appended after
the line `## Results` at the end, labelled with the data they came from.

## Data

- The June PHercParis4 tifxyz mesh (public open data; SHA-256 pins in
  the FoldFix record), input surface as traced.
- Demo window: rows [1560, 1660) × cols [5800, 8150) of the input grid,
  materialized as a tifxyz directory by `run_demo.py`. The window
  contains the reviewer-verified folded-repair span (global rows
  1610–1611 × cols 6986–6993) and both other FoldFix repair sites
  (components 902 and 933).
- Cube ids: `june-window-main` (the window as traced) and
  `june-window-leaveout` (the same window with 6 holes of 2×8 vertices
  carved out of fully traced surface at evenly spaced sites across the
  window; the carved vertices are the held-out labels). Identical cube
  set in every arm.
- Element type: mesh vertex (grid knot). Connectivity: 4 (PROTOCOL §3
  face-adjacency analogue). Minimum region size: 1.
- Area scale source: voxel size 2.4 µm, from the segment directory name
  `20260623143441-on-20260411134726-2.4um.tifxyz`; cm² = vox² ×
  (2.4×10⁻⁴ cm)². Areas are true 3D quad areas on the relevant surface.
- τ = 0.90 (Knights' proposal, **pending Savage's freeze**), agreement
  tolerance 1 voxel, ensemble = the orchestrator's 4 hypotheses
  (prior on/off × reconnect threshold 0.6/0.75). Config is hashed into
  the audit (`config_hash` over the ProtocolConfig).

## Arms and intervention constructions (stated pre-run)

- **sheetkeeper**: interventions = disagreement regions from the
  uncertainty partition (presented in ranked order) **plus** joins the
  reconnect stage refused (score below threshold or topology-prior
  rejection): a refused join is a region failing auto-acceptance and is
  presented to the operator, per PROTOCOL §4. Each presentation counts
  1, at presentation time, whatever the outcome. The demo has **no
  human operator**: presentations are counted mechanically and
  presented regions are left unresolved (they contribute 0 verified
  area). No decision-log entries are emitted — no human decided
  anything, and fabricating verdicts would be worse than none. The
  pipeline's decision log itself is real and bias-stamped
  (`bias_applied: false`, `bias_version: null`; unit-tested).
  **Correction recorded at results time:** the pre-run text omitted
  repair-stage abstentions from the SheetKeeper count, although an
  abstained region is also presented for a decision (it is in the
  proposal's still-human sites). The counts below include them; the
  correction only raises SheetKeeper's intervention count.
- **baseline_b_tools_sequential** (proxy): one sequential run of the
  three stages (prior on, reconnect threshold 0.6). Interventions =
  every output region the operator inspects, per PROTOCOL §4's
  inspect-all mapping: quarantined fold sites at grow (connected
  components) + joins proposed at reconnect + repair regions (filled
  and abstained) at repair. Inspections are counted per stage even
  where regions overlap, as PROTOCOL pre-commits.
- **baseline_a_manual** (manual-proxy, labelled per PROTOCOL §4): no
  tool output exists; the candidate decision regions are the connected
  invalid components of the raw input window plus the connected
  fold-flagged quad sites under the committed FoldFix rule (det ≤ 0 or
  angle > 120°). Every such region is one human decision. The proxy
  produces no surface, so its verified-correct area is 0 and its rate
  is undefined — reported as such, never dressed as a human run.

## Verified-correct area (held-out labels only, PROTOCOL §5)

- `june-window-main`: no held-out labels are applied to the as-traced
  window, so verified-correct area is **0** in every arm and every
  per-cube rate is undefined. Interventions and pre-accepted area are
  still reported (pre-accepted area is NOT verified area and is never
  divided into).
- `june-window-leaveout`: labels = the 96 carved-out traced vertices.
  An element (carved vertex) is verified-correct for an arm when the
  arm's final surface has a position within 1 voxel of the held-out
  truth at that vertex **and** (SheetKeeper only) the vertex was
  pre-accepted — a presented-but-unresolved vertex has no final label
  and counts as unverified, per PROTOCOL §5.3's logic. Verified area =
  the true-surface quad area (cm²) of carved-hole quads whose four
  corners are all verified-correct. Elements are also counted as
  incorrect (pre-accepted / inspected-accepted but > 1 voxel from
  truth) and unverified (everything else), summing to 96.
- Reviewer labels for the GT span (villa review of PR #3120: Hermite
  intra-quad angle 176.17° at quad (1610, 6987), linear 45.28°) are
  used only as a qualitative check — the span must NOT be auto-accepted
  by SheetKeeper — never inside a rate. The results record which gate
  refused it (seam score vs topology prior) in each hypothesis.

## Execution note (estimator replacement, recorded before the final run)

The first execution of this demo (same protocol, same constructions)
was discarded as an estimator artefact: the topology prior's first two
winding estimators (radial-bin medians, then (x, y)-bucket stacking
depth) both measured how the strip projects rather than how it winds,
rejecting 72 of 74 real joins including every carved leave-out hole.
The prior now uses the polar-unwrap field described in
core/topology.py (axis line fitted by circle fit; BFS unwrapping;
neighbour |Δw| on this window: median 0.0001 turns, max 0.001; winding
range −0.09..2.00 turns; GT-span anchors at 0.972/0.975 turns — the
same winding). The final run below uses that field. Full detail in
FIXES-v2.md.

## Terminal counts

The `frozen / reconnected / still_human` partition semantics are
Savage's still-open decision (Knights' README lists it too), so the
demo records are emitted with `partition_declared: false`. To satisfy
the audit schema's required fields without inventing a partition,
`frozen_count` and `reconnected_count` are 0 and `still_human_count`
carries exactly the refused joins + abstained repair regions;
`total_regions` is set equal to `still_human_count`. The accepted-join
and filled-region counts are reported in the demo's own tables, not in
the terminal-count fields.

## Results

Measured 2026-12-29 by `demo/run_demo.py` on the data above (June
PHercParis4 window, rows 1560–1660 × cols 5800–8150; 213,656 valid of
235,000 vertices). Artifacts: `demo/output/` (audit.json, audit.txt,
records.json, demo_numbers.json, proposals). All six audit records
pass Knights' audit-schema validation; cube sets identical across
arms; no warnings.

**Main window (as traced; no held-out labels → verified area 0 in
every arm, rates undefined, as pre-committed):**

| arm | interventions | notes |
|---|---|---|
| sheetkeeper | **16** | 5 disagreement regions + 6 refused joins + 5 repair abstentions; 5.28 cm² pre-accepted |
| baseline_b (proxy) | 85 | 4 grow sites + 68 joins + 13 repair regions inspected |
| baseline_a (manual-proxy) | 62 | 58 invalid components + 4 fold-flag components |

**Leave-out window (96 held-out vertices at 6 carved 2×8 sites):**

| arm | interventions | elements correct / incorrect / unverified | verified area |
|---|---|---|---|
| sheetkeeper | **16** | 79 / 17 / 0 | 0.000737 cm² |
| baseline_b (proxy) | 91 | 79 / 17 / 0 | 0.000737 cm² |
| baseline_a (manual-proxy) | 68 | 0 / 0 / 96 (no surface) | 0 |

Per-cube rate (leave-out): SheetKeeper **21,715** interventions per
verified cm² vs Baseline B **123,504** — the arms verified exactly the
same area (same quads fully correct; areas are measured on the truth
surface), so the entire difference is presentation count. On the
leave-out cube alone that is a reduction of **82.4%** (16 vs 91).
Area-weighted headline across both cubes: 43,430 vs 238,864 per cm²,
a reduction of **81.8%** (Knights' harness comparison,
`status=defined`). The 17 incorrect elements are carved vertices both
arms filled more than 1 voxel from the held-out truth — counted
against both, not hidden.

**GT span (qualitative, reviewer labels):** the join covering the
folded-repair span was refused in all 4 hypotheses and the span is not
pre-accepted. The refusing gate is the seam-smoothness score (0.021;
the fill reproduces the fold's ~176° seam quad), not the topology
prior: the prior ACCEPTS the join (its anchors measure 0.972 / 0.975
turns — the same winding; a local fold is not a winding violation).
Per-hypothesis records are in `demo_numbers.json`.

**Topology prior on this window:** polar-unwrap field, winding range
−0.09..2.00 turns; of 74 joins proposed in the sequential chain, the
prior rejected 2 and the score gate refused 2 more (70 accepted).
