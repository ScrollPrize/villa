# FoldFix Stage 2 — Results: mask, refill, witness, rescan

**Date:** 2026-12-30 (UTC). **Scope:** mask the folded spans found in
stage 1, refill them with the Scrollphase Repair approach, prove zero
valid-vertex movement, rescan at the same pre-committed threshold.
Nothing submitted, no repo created, villa untouched. Claims language as
in stage 1: the June defect is a **folded repair / mesh fold** in a
repair output — not a physical fold in the papyrus.

## Headline

- **The reviewer-verified fold is fixed.** At the GT span (rows
  1610–1611 × cols 6986–6993) the rescan finds **0 repair-touching
  flags** (was 2); the GT quad (1610, 6987) now measures det **+44.89**,
  intra **46.31°** (Hermite: det −16.08, intra 176.17°; the reviewer's
  linear-interpolation reference at that quad: 45.28°).
- **Witness proof is exact:** all **19,554,616** input-valid vertices
  are **bit-identical** in the fixed output — **0 moved**. Nothing
  outside the 72-vertex mask changed versus the Hermite output either.
- **The unverified candidate cluster is NOT cleared and NOT promoted.**
  21 of its 25 quads still flag after the refill (severity reduced in
  rows 1614/1616; row 1615's fill remains orientation-reversed under
  both the local and the external frame). It stays a candidate — our
  finding, not reviewer-verified, exactly as labelled in stage 1.
- **The (1604, 8066–8067) site improved but did not fully clear** (see
  §4): one seed quad cleared, one remains at reduced magnitude, and two
  new local-det flags appeared on the mask's top edge.

## 1. The mask (`build_mask.py`, `mask.npz`, `mask_report.json`)

**Rule (exact).**
1. Seed quads S = the 38 stage-1 flagged quads (committed threshold:
   det_min ≤ 0 OR intra > 120° OR adj > 120°) that touch a repair-filled
   vertex (invalid in the June input, valid in the regenerated #3120
   Hermite output).
2. Degenerate class D: seed quads with determinant exactly 0 **and**
   undefined (NaN) intra/adj normals — the 9 last-row quads
   (2374, 5329–5337) of component 1205 — are **excluded** from the mask.
   Reasons: they are a weaker class than the negative-determinant folds
   (zero-area quads with undefined normals, not an orientation
   reversal); their component shows **no** orientation-reversed quad
   row under an external frame on any of its 333 measurable rows
   (`orientation_probe.json`); and they sit on the grid's last quad
   row, where a profile-transport refill has no bounding data below —
   it would be one-sided extrapolation past the mesh edge. They are
   left as-is and still flag in the rescan, disclosed in §4.
3. For every filled component (8-connected) touched by S ∖ D, grow the
   defect band [qa, qb] from the component's seed quad rows: extend one
   quad row at a time while the next quad row is seed-flagged in this
   component or orientation-reversed under an external frame (mean
   flank-referenced normal dot < 0; probe run before masking).
4. Mask vertices = filled vertices of the component in vertex rows
   [qa, qb + 1], across the component's full column extent.

**Resulting mask: 72 vertices, 108 quads touched.**

| Component | Seeds (quad rows) | Reversed quad rows | Band | Mask vertices |
|---|---|---|---|---|
| 934 (GT site) | 1610 | — | 1610–1610 | 16 (rows 1610–1611 × cols 6986–6993) |
| 902 (candidate cluster) | 1613–1616 | 1614–1616 | 1613–1616 | 40 (rows 1613–1617 × cols 5910–5917) |
| 933 | 1604 | — | 1604–1604 | 16 (rows 1604–1605 × cols 8062–8069) |
| 1205 (degenerate) | 2374 | — | excluded | 0 |

The mask touches **0** input-valid vertices (asserted in code) and is a
subset of the repair-filled set.

## 2. The refill (`refill.py`, `refill_report.json`, `june_fixed/`)

**Which repair code — plainly.** PR #3135's actual code was fetched
from `sa6ag9/villa` branch `scrollphase-repair-1.0.0`
(`scripts/scrollphase-repair`, saved under `scrollphase_repair_3135/`).
Its full `offsets()` **cannot run here**: the depth-profile stage
samples an M7 surface-prediction **volume** for PHerc. 1447 by
trilinear interpolation along normals, and no matching volume for
PHercParis4 is in custody. What runs **verbatim** from #3135 is its
geometry stage, `fit.geometry()` — the clamped plate (biharmonic
L² solve) plus the bounded curvature extension. #3135's own METHOD.md
ablation credits that stage alone with 73.34% within-3-voxels on the
public benchmark (curvature extension alone 75.31%), against 69.39%
for the published M7 repair; the volume-profile transport is what
raises it to 89.27%, and that stage is the part that does not
transfer.

**Profile stage — measured, then not shipped.** The mesh analogue
(transport the deviation measured at traced knots in the gap columns)
found **zero** usable profile knots: in all three regions the gap
columns' traced rows are a shared band at rows 1562–1569 (and
1722–1725), i.e. **35–48 rows from the mask bands, one-sided**, outside
any window satisfying `fit.geometry`'s limits (≤ 72 knots, 4-knot
collar). Rather than extrapolate a deviation field 41+ rows from
one-sided data, the shipped refill is the geometry stage alone. The
mesh-profile variant was still implemented and **measured in the
leave-out test (§5), where it made the plate worse** (mean 3D error
1.62 vx vs 0.31 vx for the plate alone, short brackets, in-window) —
so the decision not to ship it rests on a measurement, not only on
the missing volume.

**Windows and holes** (uniform rule: smallest symmetric collar ≥ 4
around the mask bbox such that every hole knot lies inside the
window's 4-knot inset, dims within [9, 72]; only mask knots are
written out — auxiliary hole knots are solved as plate unknowns and
remain −1 in the output, bit-identical to the Hermite output):

| Component | Window (rows × cols) | Hole knots | of which aux | Mask written |
|---|---|---|---|---|
| 902 | 1609–1621 × 5906–5921 | 40 | 0 | 40 |
| 933 | 1597–1612 × 8055–8076 | 24 | 8 | 16 |
| 934 (GT) | 1583–1638 × 6959–7020 | 256 | 240 | 16 |

(The GT window's 240 auxiliary knots are the never-filled stripe runs
in the same columns above/below the mask — rows 1587–1607 and
1612–1623 — which any collar around the mask necessarily contains.)

**Fill displacement vs the Hermite values it replaced:** mean / max
3D distance — 902: 5.08 / 11.23 vx; 933: 1.08 / 2.49 vx; GT: 5.54 /
13.51 vx. (Grid step is 20 vx.)

## 3. Witness proof (`witness.py`, `witness_report.json`)

Full-grid, vertex-by-vertex, all three planes:

- Input-valid vertices: **19,554,616** — moved in the fixed output:
  **0**. Bit-identical: **19,554,616 (100%)**.
- Vertices changed vs the Hermite output **outside** the mask: **0**.
- Mask vertices changed: **72 of 72**.
- Filled vertices (invalid in input, valid in output): 718,376 before
  and after — the refill replaced values, it did not add or remove
  filled vertices. Still-invalid vertices: 1,747,776, unchanged
  (auxiliary hole knots were not written).

## 4. Rescan at the committed threshold (`rescan.py`, `june_flags_fixed.npz`, `rescan_report.json`)

Same localizer, same threshold (det ≤ 0 OR intra > 120° OR adj > 120°),
no retuning. Total flags: 541 → **536**. Repair-touching flags (touch
a filled vertex): 38 → **33**.

- **GT span (target): CLEAN.** 0 repair-touching flags in rows
  1610–1611 × cols 6986–6993; the GT quad (1610, 6987) is not flagged.
  Signals at the span: (1610, 6987) det −16.08 → **+44.89**, intra
  176.17° → **46.31°**, adj 6.42° → 42.77°; (1610, 6986) det −5.75 →
  **+42.87**, intra 52.41° → 25.97°, adj 173.25° → 43.59°.
- **Candidate cluster (component 902): NOT cleared.** 21 of 25 seed
  quads still flag: row 1613, 5 quads (adj arm only, 121–137°, was
  126–141°); row 1614, 6 quads (det −84.5…−18.3, was −114.1…−42.7 —
  severity roughly halved); row 1615, 7 quads (det −109.5…−7.0, was
  −113.8…−8.4 — barely moved); row 1616, 3 of 7 quads (det −70.6,
  −49.2, −18.2; four cleared). External-frame orientation of the
  fixed fill: quad rows 1614 / 1615 / 1616 dot **−0.05 / −0.31 /
  +0.43** (1616 recovered from negative; 1614–1615 remain reversed).
  The plate is anchored on Hermite fill four rows above and below
  the band, and the reversal persists between those anchors: the
  anchors' positions themselves force a roll inside the band. A fix
  would have to re-bridge the stripe over a longer span and decide
  which anchor side is on the wrong sheet — that is a new method
  question, not a stage-2 refill. **The cluster remains a candidate**
  (our finding, not reviewer-verified); the refill neither promotes
  nor clears it.
- **Component 933 site: improved, not cleared, one new edge effect.**
  Seed (1604, 8066) cleared. Seed (1604, 8067) remains flagged at
  reduced magnitude (det −31.78 → −9.30, adj 105.63° → 99.66°). Two
  new flags appeared at (1603, 8065) det −17.0 and (1603, 8066)
  det −22.8 — quads on the mask's top edge, touching refilled
  row-1604 vertices; neither flagged in the Hermite output. The
  fixed fill's external-frame orientation at rows 1603–1604 is
  positive (+0.82, +0.84), and the traced sheet in this neighbourhood
  genuinely turns hard (flank normals turn 23–31° row-to-row at rows
  1605–1610). Net at the site: 2 flagged quads → 3, all at much
  smaller determinant magnitude than the original seeds.
- **Degenerate class (component 1205):** the 9 last-row quads still
  flag, unchanged — excluded from the mask by design (§1), reported
  here so the count is honest: 33 remaining = 21 (902) + 3 (933) +
  9 (degenerate) + 0 (GT).

## 5. Geometry quality where ground truth exists (`geometry_eval.py`, `geometry_report.json`)

**At the GT quad.** Fixed (1610, 6987): intra **46.31°** — against
Hermite 176.17° (the fold) and the reviewer's published linear value
45.28° at the same quad. The plate fill lands within 1.03° of the
linear bridge's quad angle there, with det +44.89 (linear regen:
+0.61 in stage 1's crop measurement).

**Leave-out test** (the GT mask's exact shape — 2 vertex rows × 8
cols — carved from fully traced data at the GT span's own rows
1610–1611, in the flank columns 6974–6981 left of the gap; window
rows 1602–1619 × cols 6970–6985, all traced; 16 held-out knots scored
against their traced positions):

| Method | 3D error mean | 3D error max | Normal error mean | Normal error max |
|---|---|---|---|---|
| Linear bridge (47f03ad) | 4.374 vx | 6.370 vx | 3.882 vx | 6.304 vx |
| #3135 geometry (plate + curvature) | **0.310 vx** | **0.683 vx** | **0.083 vx** | **0.337 vx** |
| #3135 geometry + mesh profile transport | 1.625 vx | 2.855 vx | 1.341 vx | 2.470 vx |

The shipped refill's method beats the linear bridge by **14×** on
mean 3D error (0.31 vs 4.37 vx) and 47× on mean normal error at
held-out traced knots adjacent to the span. The mesh-profile
transport variant is worse than the plate alone on every metric —
measured, and therefore not shipped (§2). Hole-quad localizer
signals for the plate fill (det_min 229.8, intra max 8.13°, adj max
10.78°) sit closest to the truth's own values (232.3, 8.77°,
11.87°); the linear fill is flatter inside the hole (intra 2.54°)
but misplaced (adj 31.74°, and the positional errors above).

## 6. Limits

- Precision of the fold criterion on real traced data is established
  only at the reviewer-verified GT site (stage 1, §6); the 902
  cluster remains a candidate after stage 2 — the refill+rescan
  evidence is genuinely ambiguous there (severity down, reversal
  persists), and this report does not resolve it by assertion.
- The refill is #3135's geometry stage, not its full method: the
  volume-profile transport (the stage that lifts #3135 from ~75% to
  89.27% on its benchmark) requires the M7 volume, which is not in
  custody for this scroll. The mesh-profile substitute was measured
  and rejected on evidence.
- One pass, one method, no threshold movement: remaining flags are
  reported, not tuned away.

## Files

The names below are the build directory's working files. The shipped
package carries the scripts (`src/`), the evidence JSONs (`evidence/`),
and these records; the mesh arrays and `.npz` intermediates named here
are build-directory artifacts and are not shipped — see README
"Reproduce" for exactly what runs from the package alone.

- `build_mask.py`, `mask.npz`, `mask_report.json` — the mask.
- `orientation_probe.py`, `orientation_probe.json` — external-frame
  orientation per component (mask growth + §4 diagnosis).
- `refill.py`, `refill_report.json`, `june_fixed/{x,y,z}.npy` — the
  refill and the fixed mesh.
- `witness.py`, `witness_report.json` — the zero-movement proof.
- `rescan.py`, `june_flags_fixed.npz`, `rescan_report.json` — the
  rescan. `diag_rescan.py` — before/after signal diagnosis.
- `geometry_eval.py`, `geometry_report.json` — GT-quad signals and
  the leave-out test.
- `scrollphase_repair_3135/` — PR #3135's code as fetched from
  sa6ag9/villa branch `scrollphase-repair-1.0.0`.
- `explore_mask.py`, `mask_explore.json`, `diag_windows.py`,
  `diag_profile.py`, `check_windows.py` — working diagnostics.
