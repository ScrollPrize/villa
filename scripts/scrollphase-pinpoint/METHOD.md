# From a suspect surface to one review decision

A mesh knot is one XYZ position in a two-dimensional chart. A normal is the local direction perpendicular to the chart. A region can be completely populated while tracing the space between two sheets. An interpolation tool that only looks for missing coordinates never sees that problem.

## 1 · Find the suspect span

The read-only `scan` command samples the original CT at integer depths −24 through +24 along the local normal at each knot. It smooths only along depth with a Gaussian σ of 0.9 voxel. The default cutoff is the 10th percentile plus 27% of the difference between the 90th and 10th percentiles over those profiles. A fixed cutoff is also permitted. The command flags a knot when **none** of the nine samples from −4 through +4 reaches that cutoff. It reports all flagged knots and lists eight-connected groups of at least three. Clearance 25 means no crossing in the search interval. Required samples must have measured support.

This test looks for sustained low density, which can arise from a gap, a tear, weak contrast, a bad normal, a reconstruction artifact or a scan mismatch. Inspect [the issue #3076 result and cutoff sensitivity](evidence/issue3076/README.md) before choosing a window. The tool accepts a physical XYZ report and locates the nearest valid vertex within 32 voxels, or accepts an explicit box in knots. It does not change the chart.

## 2 · Ask where the boundary disagrees with itself

In `review`, suppress every coordinate in the selected rectangle, including any plausible-looking bridge. Use four complete surrounding rings as the fixed boundary. The original remains separately available to the reviewer. Scrollphase Repair 1.0.0 supplies a clamped plate P, an initial bounded extrapolation I and the repaired chart R from M7 depth profiles. Repeat the plate fit with one more ring hidden to produce W. This deliberately perturbs the boundary conditions.

At each knot, project P−R, I−R and W−R onto the smoothed normal of R. Call those signed fields a, e and r. Let d be the interior distance to the exterior in chart knots, T = 1 − exp[−(d/6)²], and Gσ a Gaussian smoothing operator. The automatic proposal moves R along that normal by

~~~text
−0.25 a − 0.5 T G₃(r − a).
~~~

If the update is unsafe, keep R. For 64 × 64 patches select the maximum of

~~~text
(1 − exp[−(d/12)²]) G₆(|a| + |e| + 2 |r − a|).
~~~

Use row-major order to break ties and a central fallback on a flat field. This ranking uses only observable inputs. The reference chart enters the evaluation after the location and proposal are fixed. For other sizes see [model.py](src/scrollphase_pinpoint/model.py). User-specified positions override the default only in live review.

## 3 · Move one point

Let Q be the automatic proposal and n its smoothed unit normal field. With a chosen knot j, depth t, and Gaussian width 11 knots for a 64 × 64 box, apply

~~~text
Kᵢⱼ = min(1, exp[−‖i − j‖² / (2 × 11²)] · Tᵢ / Tⱼ)
Qᵢ′ = float32(Qᵢ + nᵢ Kᵢⱼ t)       for −24 ≤ t ≤ 24.
~~~

The selected knot receives the full displacement. No point moves farther along its ray than the selected depth before rounding. K is zero on the exterior, which is also copied directly. A fresh normal fit is never performed during the same move. The interface exposes 97 half-voxel choices. The center button in the depth control resets displacement to zero. Request a different knot with `--pin`.

The software checks input shape and scale, finite coordinates, bounds, unchanged exterior, nondegenerate triangles and agreement of local orientation with the clamped plate. This local test cannot exclude a remote self-intersection, crossing a neighbor or assigning the wrong sheet. Review every slice. Refused geometry cannot be accepted as an adjustment. Keep or choose the old repair if appropriate.

## 4 · Prove an adjustment cannot resolve every low measurement

For review use unsmoothed trilinear CT, evaluated on the proposed mesh. For the default cutoff θ use the same percentile formula as scan but computed on the surrounding two rings selected by two iterations of four-neighbor dilation, along their normals at depths −12 through +12. The calibration stays fixed as the user moves the slider. Both automatic cutoff procedures decline inadequate contrast. The probe and review sample different spatial supports and must be interpreted separately.

For a fixed Q and n, **every possible positive adjustment of any single pin** puts each knot on its own positive half-ray of length 24 or less, because 0 ≤ K ≤ 1. The same holds for negative displacements. Include zero in each half. An upper bound on each half-ray suffices to rule out an entire direction.

1. Divide a half-ray into 48 intervals of length 0.5 voxel. On each interval every coordinate is monotone, including after rounding to float32. Each interpolator cell therefore lies in the coordinate box determined by the two rounded endpoints.
2. Include all eight neighbors of each possible interpolation cell in that box. A trilinear value is a convex combination of these measured intensities and cannot exceed their maximum. Treat an unavailable voxel as 255 for the ceiling. Missing data can only weaken this certificate. The displayed editable textures separately require actual support.
3. If the maximum for an entire half-ray is below θ, that direction cannot reach θ at that knot. The reverse implication is invalid. A high upper bound gives no assurance that the desired sheet exists there.

Partition the ruled-out positions into C, which cannot reach θ in either direction, N, which could only reach it with a negative move, and P, which could only reach it with a positive move. A positive move leaves at least C and N below threshold. A negative move leaves at least C and P. Staying still cannot escape the bound either. Thus

~~~text
minimum number below θ ≥ |C| + min(|N|, |P|).
~~~

For w058 at crop (160,640), θ = 76.444606, |C| = 13, |N| = 249 and |P| = 278. At least **262** remain low. Enumerating all displayed depths at the particular suggested knot gives a stronger, location-specific minimum of **1,532**. These quantities answer different questions. The result is conditional on the fixed mesh, normal field, depth range, cutoff, sampling convention and one nonnegative kernel. It does not extend to a second pin, a different proposal or a different threshold.

[Recompute the bound](evidence/support/README.md) or inspect [proof.py](src/scrollphase_pinpoint/proof.py).

## 5 · Make a reversible decision

The local page renders resampled CT on the mesh, axial sections with triangle intersections, and orthogonal profiles through the proposed knot. The displayed mesh texture is derived from the same float32 coordinates used on export. Slider choices are precomputed. No neural image reconstruction is applied. An editable page downloads a small JSON record bound to the inputs, proposal, action, depth and patch digest.

| Action | What the new segment contains |
| --- | --- |
| Keep the input | Original coordinates, including existing holes |
| Use Repair 1.0 | The baseline proposal |
| Use the preview | The automatic surface at zero or the chosen adjustment |
| Preview, leave unreachable knots open | Preview with only the C positions set to (−1,−1,−1) |
| Original, reopen only unreachable knots | Original with only the C positions set to (−1,−1,−1) |

The last two options appear only when C is nonempty. The lower bound alone cannot locate which additional points will stay low. It never authorizes deleting all N or P. Reopening is an explicit choice and can remove valid geometry. Treat the test export as a demonstration.

The CLI rebuilds the numerical record and HTML, checks both hashes and the chosen patch, stages a separate directory, reloads the output TIFFs and rechecks the input. It keeps selected volume metadata, recalculates the bounding box and UUID, and omits stale normals, masks and ancillary files. The common Repair writer identifies itself as `scrollphase-repair` in meta.json. The separate `pinpoint.json` identifies the Pinpoint decision. Retain the original and review folder. Checksums detect changes to a given record. They are not signatures or proof of an operator's identity.
