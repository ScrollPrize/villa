# Transporting depth profiles through a missing patch

A winding and the sheet above it often produce nearby peaks in a surface prediction. Picking the nearest peak independently at each hole vertex can change sheets. Copying only the boundary curvature can miss a fold. This fitter instead estimates the change in local depth across each mesh edge, anchors the boundary, then solves jointly for a displacement at every missing knot.

## Computation

1. **Geometry.** In the expanded window let `L` be the positive five-point grid Laplacian. For each of X, Y and Z, solve the unknown rows of `L² p = 0` with surviving positions fixed. This defines a clamped plate. Solve `L²(L + 0.20 I) c = 0` under the same conditions. Set `d = c − p` and start at `p + d / sqrt(1 + |d|² / 64)`. The curvature extension moves any point by less than eight voxels. The stored window includes four intact knots on all sides.
2. **Profiles.** Smooth XYZ across the lattice with a Gaussian of σ 2.5 knots and take the unit cross product of column and row derivatives. Sample normalized M7 by trilinear interpolation on these normals from −68 to +68 voxels, including a fixed ring of neighbors. Smooth the profile array by σ (0.48, 0.48, 0.83).
3. **Relative motion.** For every forward horizontal or vertical edge, compare neighboring profiles at each depth in [−48, 48]. Minimize the depth-local average of squared differences over integer shifts from −5 to +5, with Gaussian σ 4 and penalty `0.003 × shift²`. Use a three-point quadratic refinement at interior minima and downweight low variance, poor matches and flat minima. The precise weights and filters are in [fit.py](src/scrollphase_repair/fit.py).
4. **Integration.** Let `B` be the signed edge incidence matrix, `A = BᵀB` and `z` the shift field. At each step, aggregate measurements in a depth band around the current tail vertex. Let `g` be the resulting displacement times 1.18 and `W` diagonal confidence weights divided by `sqrt(1 + ((Bz − g) / 0.95)²)` with a small weight floor. Solve `(7 A² + 0.035 A + BᵀWB) z = BᵀWg` on the free knots with zero on the observed ring. Repeat at bandwidths 17, 12, 9, 6, 4 and 4 voxels. Clip iterates to ±48. Multiply the final displacement by `1 − exp(−(distance / 6)²)` using lattice distance to fixed points. This is a sequence of linear solves. It gives no global optimality or sheet identity guarantee.
5. **Review.** Move the unknown points along the starting normals. Preserve every other coordinate exactly. Reject locally degenerate or reversed triangles relative to the plate. This local check cannot rule out a jump between two nearly parallel layers. Inspect the CT before applying a change.

The fit uses only the surviving chart and the matching M7 volume. Review images, reference XYZ, ink labels, ink detector output and CT intensities are excluded from the fitter.

## Matched public benchmark

We tested the holes in the [salasana7/papyrus-repair benchmark](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d). The original test provides the masks, reference coordinates and comparison surfaces. The repair implementation in this directory is independent. Each 288 × 384 grid contains twelve missing 64 × 64 squares. Each missing patch is approximately 2.21 mm on a side at nominal scale. These are artificial omissions from two windings of **one** scroll, PHerc. 1447.

For a hidden reference point `r` and repaired point `x` at the same grid position, normal error is `|n(r) · (x − r)|` in voxels. A three-voxel limit is 25.92 µm at 8.64 µm per voxel. Euclidean error counts displacement along the surface too. Values below pool all 98,304 missing vertices.

| Surface | Within 3 normal voxels | Median normal error | 95th percentile | Over 10 normal voxels | Within 3 in 3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| VC3D inpaint | 46,900 (47.71%) | 3.248 | 14.62 | 12,100 | 38,987 |
| Published M7 repair | 68,214 (69.39%) | 1.659 | 9.52 | 4,604 | 55,696 |
| Scrollphase Repair | 87,757 (89.27%) | 0.691 | 4.35 | 393 | 78,442 |

Both M7-based methods use extra evidence unavailable to the inpaint comparator. The clamped plate alone reached 73.34%, and the curvature extension alone reached 75.31%. Adding measured profile shifts raised coverage to 89.27%. Reference-normal coverage was 90.95% on w058 and 87.59% on w060. No triangle reversed relative to the reference in the affected cells. Coverage here measures geometric agreement only.

**Where it failed.** Compared with the published M7 repair, coverage was higher in 20 gaps and tied in one. It was lower in w058 regions 1 and 3 and w060 region 11. Region IDs here start at one. The worst large-error cluster was in w060 region 1, with 303 of the 393 errors above ten voxels. Only 2,644 of its 4,096 points met the three-voxel target. Inspect this region even though its result improved on both controls. Short adjacent measurements are spatially correlated, so vertex counts do not give independent trials. Removing any one complete gap leaves a pooled gain of 17.72 to 20.97 percentage points over the published M7 repair.

We knew the public aggregate results and had studied this scroll before. Method development included 46 overlapping tests on visible strips between the gaps. The primary method and predicted surface arrays were fixed before retrieving these reference coordinates for scoring. This is an open comparison with known omissions. It does not establish performance on unseen scrolls, arbitrary tears or readable text.

## Check the effect on reading

The [matched ink experiment](INK.md) measures all 24 omissions under one fixed reader protocol. Pooled recall was 35.83% for the proposed fit, 36.44% for the published M7 repair and 23.98% for inpaint. The geometry test below generates per-region measurements. Use the included [prediction records](results/ink) and the [standalone verifier](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification) to check ink counts and the [separate two-scroll geometry check](https://github.com/sa6ag9/villa/blob/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification/transfer/README.md) for PHerc. 814 and 841.

## Repeat the geometry test

The installed tool works offline. The optional script below downloads missing files only with `--fetch`. Use a fresh directory and a trusted network. It checks the benchmark hash list against a fixed SHA-256, then the individual files against that list. Supply about 200 MB of free local space for the two-phase geometry test. Only the first command accesses M7, about 112 MB. The second obtains the comparison and reference meshes.

```sh
python examples/benchmark.py fit pinned-data fits --m7 cache/m7 --fetch
python examples/benchmark.py score pinned-data fits --fetch
scrollphase-repair review pinned-data/examples/w060/masked fits/w060 geometry.html
```

Omit `--fetch` with existing inputs. If you already have a checkout of the benchmark revision above, replace `pinned-data` with its path. For this script `--m7` names the **group** containing `0`. For `scrollphase-repair` itself, pass the **array** ending in `/0`. Each fit creates proposals and then verifies a fresh replay. The script checks a whole-array digest of both fits and prints a warning on a numerical mismatch. It writes `summary.csv` and `per-region.csv`. The region IDs in these tables are one-based. The original research tables use a zero-based `i`. These are the same holes in row-major order.

### Sources and terms

* Vesuvius Challenge and EduceLab, [open CT data and surface predictions](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), volume 20250521151220, model M7.
* Youssef Nader and collaborators, [ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), original surface data, CC BY-NC 4.0.
* [salasana7, papyrus-repair](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d), masked examples, published M7 repairs, VC3D output and measurement design. The example fetches data and computes its own comparison. No third-party code is downloaded or executed.
* [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). Downloads and their derivatives retain the applicable terms. All reported repairs and scoring calculations in this package were generated for research.
