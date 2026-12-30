# FoldFix Stage 1 — Results

**Date:** 2026-12-30 (UTC). **Scope:** full-mesh fold localizer + pre-committed
threshold + June scan. Nothing submitted, no repo created, villa untouched.
Claims language per the gate record: the June defect is a **folded repair / mesh
fold** in a repair output — the reviewer established it does **not** establish a
physical fold in the papyrus, and nothing here claims one.

## Headline

At the threshold pre-committed from synthetic controls alone
(`THRESHOLD.md`, committed 2026-12-30T03:21:40Z, before any June scan), the
localizer **flags the ground-truth quad (1610, 6987)** in PR #3120's original
repaired output, on two independent signals:

- projected-Jacobian determinant `det_min = -16.08` (<= 0), and
- intra-quad triangle-normal angle **176.17°** — identical to the
  villa-review[bot]'s published measurement for that quad (176.17°).

The same detector on a linear-interpolation regeneration at the same quad
measures **45.28°** — identical to the reviewer's published linear value
(45.28°) — and does **not** flag it (det = +0.61, adj = 18.64°).

## 1. The localizer (`localizer.py`)

Full-mesh adaptation of the custody criterion in
`growpatch_retrace/geometry.py::inspect` (projected Jacobian determinant per
quad; minimum <= 0 = fold). `inspect` uses one frame per small tangent-chart
patch; the localizer instead builds the frame at each quad from box-smoothed
(window 9) average column/row edge fields, and takes the determinant minimum
over the same four edge combinations `inspect` uses. Two further per-quad
signals: intra-quad triangle-normal angle (max over both diagonals) and
adjacent-quad face-normal angle. Scans run in row blocks with a halo so the
2376 x 9268 grid never sits in memory at float64.

## 2. Planted controls (run BEFORE the threshold was chosen)

Clean controls — fold-free by construction, 1,086,602 complete quads:

| Control | Quads | min det_min | max intra | max adj | Flags at committed rule |
|---|---|---|---|---|---|
| Wavy height-graph sheet | 448,601 | +399.71 | 0.07° | 0.21° | **0** |
| Tight-winding spiral (pitch 26 vx, inner radius 60 vx) | 638,001 | +96.08 | ~0.00° | 4.61° | **0** |

Zero false positives at det <= 0 and at every angle threshold 90°–150°.

Planted folds — 10 plants, two mechanisms (crease: strip doubled back over
its hinge row; reflection: patch doubled back over preceding columns):

- **Per-plant detection: 10/10** by the det criterion alone and by the full
  rule.
- Crease plants: det flags 73, **0 outside** the ground-truth sets; angle
  rule flags 134 with 61 outside GT (quads adjacent to a crease, flagged by
  the neighbour-comparison signal — expected, and reported, not hidden).
- Reflection plants: det flags 741, 2 outside GT; quad-level GT recall is
  low (det 11%) by construction — a reflected patch's interior is locally
  smooth, only its crease ring and frame-transition zone can flag. The
  localizer localizes creases; it does not paint whole reflected patches.

## 3. Pre-committed threshold (`THRESHOLD.md`)

Flag if `det_min <= 0` OR `intra_angle > 120°` OR `adj_angle > 120°`.
Committed 2026-12-30T03:21:40Z with the control numbers, before regeneration
or scanning of any June-derived data. The det arm is the custody criterion's
own sign test (untuned); 120° sits in the controls' empty band (clean max
4.61°, planted creases ~180°, published June references 176.17° vs 45.28°).

## 4. Regeneration of #3120's original output (`regen_3120.py`)

Original code fetched from ScrollPrize/villa at commit
`47f03ad60ae20030fb487fada033b59da41c1b04` (`stripe_repair_47f03ad.py`),
run on the gate-verified June input via the default-CLI path (Hermite,
max gap 12, expected step = 1/meta scale = 19.99999970; PIL I/O, tifffile
stubbed — the array API never calls it). Fidelity against the public record:

- Previously valid vertices: **19,554,616** — matches the reviewer's count
  exactly; all stayed **bit-identical** after repair, as the reviewer reported.
- Vertices filled: **718,376** (89,701 of 89,874 gaps repaired; rejections:
  9 chord-ratio, 160 tangent-angle, 4 arc/step). The review bot's later
  summary cites 718,240 filled for the *fixed* version; the 136 difference
  is consistent with the fix rejecting unsafe spans (inference, labelled as
  such — the original-code number here is measured, the fixed-code number is
  the bot's).
- Angle cross-checks at the ground-truth quad reproduce the reviewer's
  published values to both printed decimals on both methods (176.17°
  Hermite, 45.28° linear) — the regeneration and the angle convention are
  the reviewer's.

## 5. June scans at the committed threshold (`scan_june.py`)

| Scan | Complete quads | Flags | In GT span (rows 1610–1611 x cols 6986–6993) | At GT quad (1610, 6987) |
|---|---|---|---|---|
| #3120 original Hermite output | 20,258,925 | **541** | **2** | **YES** |
| Raw June input (informative) | 19,441,191 | 505 | 0 | no |

GT span flags, Hermite output:

- (1610, 6986): det = -5.75, intra = 52.41°, **adj = 173.25°**
- (1610, 6987): **det = -16.08, intra = 176.17°**, adj = 6.42°

Provenance split of the 541 Hermite-output flags (`analyze_flags.py`):

- **503 flags pre-exist in the raw input** at the same quads and do not touch
  any repair-filled vertex — features of the traced mesh itself (they
  concentrate on the boundary rows 0 and 2374 and a band at rows 1561–1573).
  The criterion is not silent on real traced data; it fires where local
  orientation reverses or normals swing past 120°, most of which pre-dates
  any repair. Precision against hand-verified ground truth is established
  only at the one reviewer-verified site — stated plainly.
- **38 flags are repair-introduced** (every one touches a repair-filled
  vertex; the repair also removed 2 input flags):
  - the 2 GT-span flags above — the reviewer-verified folded repair;
  - a 25-quad cluster at rows 1613–1616 x cols 5909–5915 (5 + 6 + 7 + 7
    by row; det down to -117.62, adj up to 140.77°) — a second candidate folded repair from the
    same original code, **not** reviewer-verified; reported as a candidate;
  - 2 quads at (1604, 8066–8067), det ~ -30 (adj ~105°, under the angle arm);
  - 9 quads on the last row (2374, cols 5329–5337) with det exactly 0.00 and
    undefined normals — degenerate boundary quads, a weaker class than the
    negative-determinant folds; listed so the count is honest.

## 6. Misses and limits

- No miss at the scored site: the GT quad and its span neighbour are both
  flagged; the linear control at the same site is correctly not flagged.
- The localizer finds creases, not regions: a smoothly reflected patch's
  interior does not flag (controls, §2). A stage-2 refill step must grow the
  mask from flagged creases, not expect the flags to tile the defect.
- Full-mesh flag precision on real data is verified only at the GT site;
  the 505 input flags show real traced meshes contain extreme local geometry
  the criterion fires on. Any prize claim should be scoped to folded
  *repairs* (flags touching filled vertices: 38, incl. the verified site),
  not to all 541.
- Frame smoothing window is 9 quads; folds much wider than the window in
  both dimensions would move the frame with them at their interior. The
  June-class defect (an 8-column gap, 2-row crease) is far inside the
  tested regime.

## Files

The names below are the build directory's working files. The shipped
package carries the scripts (`src/`), the evidence JSONs (`evidence/`),
and these records; the mesh arrays and `.npz` intermediates named here
are build-directory artifacts and are not shipped — see README
"Reproduce" for exactly what runs from the package alone.

- `localizer.py` — detector. `controls.py` + `control_results.json` —
  planted controls. `THRESHOLD.md` — pre-commitment.
- `regen_3120.py` + `june_repaired_47f03ad/` — regeneration + stats.
- `scan_june.py`, `june_scan_summary.json`, `june_flags_hermite.npz`,
  `june_flags_input.npz`, `analyze_flags.py`, `june_flag_analysis.json` —
  scans and provenance. `stripe_repair_47f03ad.py`, `geometry_ref.py` —
  fetched references.
