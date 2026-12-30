# FoldFix Stage 3 — Results: the improvement pass

**Date:** 2026-12-30 (UTC). **Scope:** four pre-committed improvement
tests (`STAGE3-RULES.md`, committed 2026-12-30T03:49Z, before any
stage-3 June run), each adopted or rejected on real-data evidence,
then a full-chain re-verification of the shipped configuration. The
stage-1 threshold did not move. Claims language as in stages 1–2:
**folded repair / mesh fold**, never a physical fold in the papyrus.

## Headline

- **Shipped refill stays the plate.** Knights' harmonic refill lost
  the head-to-head on the pre-committed decision measure — the
  stage-2 leave-out harness, unchanged: harmonic **1.314 vx** mean
  3D error vs plate **0.310 vx** (linear bridge 4.374 vx). Per rule
  R1 and the split-decision rule (leave-out decides), the plate
  ships. (§1)
- **Dilation d=1 adopted.** The mask grew from 72 to **112 knots**
  (+40, all repair-filled, zero input-valid touched). Repair-touching
  flags fell **33 → 18**, total flags 536 → **521**, the (1604,
  8066–8067) site **fully cleared**, no new flags anywhere, witness
  exact. (§4)
- **The candidate cluster is still not cleared and not promoted.**
  Under the shipped configuration 9 of its quads still flag. Two
  further principled attempts — traced-only anchors (inexpressible
  under the plate, §2) and a full-component traced-anchor re-bridge
  (cleared the interior, 21 → 3 in the seed bbox, but the adoption
  bar was 0; §3) — did not clear it. It remains a candidate: our
  finding, not reviewer-verified. (§3, §5)
- **Final witness is exact:** 19,554,616 input-valid vertices,
  **0 moved**, 100% bit-identical; 0 changes outside the 112-knot
  mask; filled-vertex count unchanged (718,376).

## 1. Harmonic vs plate — the head-to-head

Knights' refill contract (assistants-repo PR #171): harmonic primary
(discrete Laplace solve, Dirichlet anchors, no overshoot), tested on
the same stage-2 mask and the same leave-out harness.

**Leave-out** (`leaveout2.py`; same window rows 1602–1619 × cols
6970–6985, same 2×8 hole, same metrics; linear and plate re-measured
in-session and reproduce stage 2 to the last digit):

| Method | 3D err mean | 3D err max | Normal err mean | Normal err max |
|---|---|---|---|---|
| Linear bridge | 4.374 vx | 6.370 vx | 3.882 vx | 6.304 vx |
| **Plate (#3135 geometry)** | **0.310 vx** | **0.683 vx** | **0.083 vx** | **0.337 vx** |
| Harmonic | 1.314 vx | 3.267 vx | 0.631 vx | 2.168 vx |
| Harmonic, dilated hole (d=1) | 4.021 vx | 9.039 vx | 2.266 vx | 5.971 vx |
| Plate, dilated hole (d=1) | — infeasible in this window under `fit.geometry`'s own 4-knot collar rule — | | | |

**June rescan on the stage-2 mask** (`run_variant.py`, witness exact
for both): harmonic produced *fewer* detector flags than the plate —
total 518 vs 536, repair-touching **15 vs 33** (902 bbox 5 vs 21;
933 bbox 0 vs 3; GT span clean under both). The two measures split,
and the split is interpretable: the harmonic fill is the smoothest
possible bridge, and at the GT quad it irons the sheet's genuine
turn flat — intra **14.82°** against the reviewer's linear reference
of 45.28° and the plate's 46.31° — while the leave-out, the only
measure scored against traced ground truth, puts its positions
4.2× farther from the truth than the plate's. A refill tuned to
please the fold detector would be circular; the pre-committed rule
(leave-out decides a split) exists to prevent exactly that choice.
**Harmonic is rejected as the primary refill on evidence, and the
plate ships.** The harmonic numbers stand in this record because
they are real: as a flag-reducer it is stronger, as a surface
estimate it is worse, and FoldFix's claim is about the surface.

## 2. Anchor rule B under the plate — infeasible, recorded

Rule B (anchors = traced knots only; repair-filled knots inside the
window become unwritten auxiliary unknowns) cannot be expressed
under `fit.geometry` at **any** of the three regions: the rule-B
hole (mask + every non-traced knot in the window) reaches the edge
of every candidate window within the method's limits (dims in
[9, 72], hole inside the 4-knot inset), because non-traced knots —
the never-filled stripe runs and the long filled stripes — extend
past any such window. `find_window` exhausts its collar range and
raises at all three sites (`run_variant.py --method plate
--anchors B`; the run fell back to rule A per region and reproduced
stage 2 exactly: 536 total / 33 repair-touching, GT det +44.89,
intra 46.31° — a determinism check of the whole chain as a
by-product). Per R2 the infeasibility is recorded, not worked
around: **rule A stands.**

## 3. Cluster escalation (R3) — measured, not adopted

Trigger: under the shipped stage-2 configuration, component 902
still had repair-touching flags, so the pre-committed one-shot
escalation ran (`escalate.py`): mask := the full filled component
(**1,216 knots**, rows 1570–1721 × cols 5910–5917 — the complete
152-row filled stripe), refill := harmonic bridge anchored only on
traced knots (bbox + 2 collar; 656 anchors; non-component,
non-traced knots excluded from the stencil), on top of the stage-2
output. Witness exact (0 moved; 0 changes outside the 1,248-knot
union mask). Rescan: total flags 536 → 518, repair-touching 33 →
15, **no new flags anywhere**; in the seed bbox (rows 1613–1616 ×
cols 5909–5915) flags fell **21 → 3** — every interior quad cleared.

The 3 survivors are the seam quads (1614–1616, **5909**), one column
left of the component, whose left vertices are traced sheet. They
flagged in the shipped output too (det −84.5 / −102.6 / −70.6) and
flag under the escalation at larger magnitude (−94.4 / −128.0 /
−170.4): every fill tried — Hermite, plate, harmonic band, harmonic
full-component — leaves those three quads orientation-reversed
against their traced neighbours. The R3 adoption bar was 0 flags in
the component; 3 ≠ 0, so **the escalation is not adopted** and the
shipped configuration does not include it. The cluster remains a
**candidate** (our finding, not reviewer-verified). What stage 3
adds to its record: the reversal is not an artefact of one refill —
it persists across four fills and two anchor regimes, and it
concentrates at the component's left seam.

## 4. Dilation d=1 (R4) — adopted

mask_d1 = dilate(stage-2 mask, 1) ∩ filled = **112 knots** (+40 vs
stage 2; the price, paid in rewritten repair-filled vertices only).
Refill: plate, rule A (`run_variant.py --method plate --anchors A
--mask mask_d1.npz`). Adoption test, all four conditions met:

- repair-touching flags strictly decrease: **33 → 18** (total
  536 → **521**);
- GT span stays clean: 0 flags; GT quad (1610, 6987) det **+33.37**,
  intra **54.07°**, adj 38.10° (stage 2: +44.89 / 46.31° / 42.77° —
  the wider span re-bridges slightly differently, still far inside
  the committed threshold);
- **no new flags anywhere**: the dilated rescan's full flag set is a
  strict subset of the stage-2 rescan's;
- witness exact: 0 input-valid moved, 0 changes outside the mask,
  filled count unchanged.

Site outcomes under dilation: **933 fully cleared (3 → 0)** — the
remaining seed quad (1604, 8067) and both stage-2 top-edge flags
(1603, 8065–8066) are gone; the dilated mask includes the filled
row-1603 knots those quads touch, which is the mechanism. 902 bbox:
21 → **9** (rows 1614–1616 × cols 5909–5912 remain; §5). Degenerate
last-row class: 9, unchanged, excluded by design as in stage 2.

## 5. Final shipped configuration — full-chain re-verification

Configuration: localizer + committed threshold (unchanged) →
stage-2 grown-band mask → **dilate d=1 ∩ filled (112 knots)** →
plate refill (rule A) → witness → rescan. The entire chain was
re-run end-to-end in this configuration, in dependency order, and
every stage reproduced or improved its recorded numbers:

- `controls.py` — clean controls 0 flags on 1,086,602 quads (min
  det +399.71 / +96.08); planted folds as recorded in `RESULTS.md`.
- `regen_3120.py` — 19,554,616 previously valid vertices,
  bit-identical after repair: True.
- `scan_june.py` — Hermite output 541 flags, GT span 2, GT quad
  det −16.08 / intra 176.17° (digit-identical to the reviewer);
  input 505 flags; linear GT quad 45.28°.
- `orientation_probe.py` + `build_mask.py` — stage-2 mask rebuilt:
  72 knots, 0 input-valid touched.
- `finalize_mask.py` — final mask 112 knots (regions: 32 @ rows
  1603–1606 × cols 8062–8069; 24 @ rows 1609–1611 × cols 6986–6993;
  56 @ rows 1612–1618 × cols 5910–5917).
- `refill_final.py` — windows/holes: 933 site 16×20 window, hole 40;
  GT 55×60, hole 264; 902 15×16, hole 56. Fill displacement vs
  Hermite (mean/max): 3.85/7.74, 4.85/10.10, 4.07/11.66 vx.
- **Witness (`witness_report.json`): input-valid 19,554,616, moved
  0, bit-identical 19,554,616 (100%); changed outside mask 0;
  mask knots changed 112/112; filled 718,376 → 718,376;
  still-invalid 1,747,776.**
- **Rescan (`rescan_report.json`, `june_flags_fixed.npz`): 521
  total flags; 18 repair-touching — 9 cluster (§3/§5) + 9
  degenerate; GT span 0; GT quad not flagged (det +33.37, intra
  54.07°).**
- `geometry_eval.py` — GT-quad signals on the final output as
  above; leave-out reproduces plate 0.310 vx / linear 4.374 vx.

**Remaining flags, stated plainly:** of the 38 repair-introduced
flags in the original Hermite output, the shipped FoldFix removes
20 — the 2 reviewer-verified GT-span flags, both 933 seed flags,
and 16 of the cluster's 25 — leaving 9 cluster quads
(rows 1614–1616 × cols 5909–5912, det −18…−92, max angle 101.2°) and
the 9 excluded degenerate quads. The cluster is reported as a
candidate that FoldFix reduces but does not clear. (The stage-2
refill also created two edge-effect flags at the 933 site that were
never part of the 38; dilation removed those as well — across the
stage-2 → final rescans, repair-touching flags fell 33 → 18, and
the final flag set is a strict subset of the stage-2 set.)

## Addendum — vendoring (Knights' stage-2 review, PR #172)

Knights verified the entry ("FoldFix is a complete Progress Prize
entry: catch, correct, proof") and flagged one cold-reproduction
friction: the refill needed a second checkout for #3135's `fit.py`.
Adopted: `fit.py` — the only #3135 module FoldFix calls, and
self-contained (stdlib + NumPy + SciPy) — is vendored at
`vendor/scrollphase_repair_3135/fit.py`, byte-identical to
`sa6ag9/villa` branch `scrollphase-repair-1.0.0` (SHA-256
`d5c95b5f690dafbafe1d6e9308232d22068ea814db70ac2367aa4604ca6a49b7`;
attribution in `vendor/VENDOR.md`). All five loader sites
(`refill.py`, `refill_final.py`, `geometry_eval.py`, `leaveout2.py`,
`run_variant.py`) prefer the vendored copy and fall back to the
sibling checkout. Cold test: with the sibling checkout renamed
away, `refill_final.py` + `geometry_eval.py` reproduced every final
number exactly (521 / 18 flags, GT det 33.36604309082031, leave-out
plate 0.3103846463273031, witness 0 / 0).

**Correction (2026-12-30, honesty pass).** The cold test above ran
in the build directory, where the June intermediates exist. As
originally shipped, the five loader sites in fact pointed at
`src/vendor/…`, a path that does not exist in the package layout, so
the refill could not load the vendored `fit.py` from the shipped
tree at all; the loader paths were corrected on 2026-12-29 to
resolve `vendor/` at the package root (sibling-checkout fallback
kept). Even with the loaders fixed, the June sequence does not run
from the shipped tree alone: the regenerated intermediates are not
shipped, and the June scripts read the mesh from a hardcoded
build-directory path. What runs from the package alone is
`verify.py` and the synthetic `controls.py`. See README
"Reproduce".

## Files

The names below are the build directory's working files. The shipped
package carries the scripts (`src/`), the evidence JSONs (`evidence/`),
and these records; the mesh arrays and `.npz` intermediates named here
are build-directory artifacts and are not shipped — see README
"Reproduce" for exactly what runs from the package alone.

- `STAGE3-RULES.md` — the pre-comm