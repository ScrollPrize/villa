# FoldFix — Pre-committed operating threshold

**Committed:** 2026-12-30T03:21:40Z
**Status at commit time:** The localizer (`localizer.py`) and the planted
controls (`controls.py`, `control_results.json`) are complete. **No
June-derived data has been scanned, regenerated, or inspected with the
detector at this point.** The June input mesh has been loaded only to verify
file identity (shape/dtype/invalid count) during the gate stage. The
regeneration of PR #3120's output and every June scan happen after this
commit, at exactly the operating point below.

## Operating rule (the threshold)

A quad is flagged as a mesh fold if **any** of:

- `det_min <= 0` — the projected-Jacobian determinant (minimum over the four
  edge combinations, locally smoothed frame, window 9) is non-positive.
  This is the custody criterion from `growpatch_retrace/geometry.py`
  (`inspect`: minimum <= 0 = "surface folds in its frame"), unmodified.
- `intra_angle > 120 degrees` — angle between the quad's two triangle
  normals (max over both diagonal splits).
- `adj_angle > 120 degrees` — angle between the quad's face normal and the
  face normal of its right or bottom neighbour quad.

## Control evidence behind the choice (synthetic controls only)

Clean controls (fold-free by construction), 1,086,602 complete quads total:

| Control | Quads | min det_min | max intra | max adj | flags at rule |
|---|---|---|---|---|---|
| Wavy height-graph sheet | 448,601 | **+399.71** | 0.07° | 0.21° | 0 |
| Tight-winding spiral sheet (pitch 26 vx, inner radius 60 vx) | 638,001 | **+96.08** | ~0.00° | 4.61° | 0 |

Zero false positives on clean controls at det <= 0 and at every angle
threshold from 90° to 150°. The clean maxima sit far from the operating
point: smallest clean det is +96 (threshold 0), largest clean angle is
4.61° (threshold 120°, a 26x margin).

Planted-fold controls (10 plants, two mechanisms):

| Control | Plants detected (det) | Plants detected (full rule) | Flags outside GT (det) | Flags outside GT (rule) |
|---|---|---|---|---|
| Crease plants (June-like strip doubled back over its hinge row), 6 plants | 6/6 | 6/6 | 0 | 61 |
| Reflection plants (patch doubled back over preceding columns), 4 plants | 4/4 | 4/4 | 2 | 40 |

Quad-level recall inside the ground-truth sets is partial by design of the
plants (crease GT includes the merely-stretched row below the crease; a
reflected patch's interior is locally smooth — only its crease ring and
frame-transition zone can flag). Per-plant detection is 10/10 for both the
det criterion alone and the full rule. The angle signals' out-of-GT flags on
planted controls cluster on quads adjacent to a crease (adj_angle compares a
clean quad against its folded neighbour by construction); they are reported
as-is in RESULTS.md, not hidden.

120° was chosen because the controls show a wide empty band: no clean quad
exceeds 4.61° on either angle signal, planted creases reach ~180°, and the
published June reference values (folded repair 176.17°, linear interpolation
at the same quad 45.28°, from villa-review[bot] on PR #3120) also fall on
opposite sides of 120° with large margins. The det threshold is not tuned at
all: it is the custody criterion's own sign test.

## What would change this file

Nothing retroactively. If the June scan contradicts the controls, that is a
result to report, not a reason to move the threshold after seeing the data.
Any future threshold change gets a new dated commit and a stated reason.
