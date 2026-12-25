# Repairing the right papyrus layer across a hole

**Scrollphase Repair 1.0.0   ·   Vesuvius Challenge Progress Prize**

On the public PHerc. 1447 repair benchmark, Scrollphase recovered 87,757 of 98,304 missing mesh vertices within three reference-normal voxels. The published M7 repair recovered 68,214 on the same gaps. The new fitter moved 19,543 additional positions inside that tolerance and cut the count of errors over ten voxels from 4,604 to 393.

## What a tracer can do

A hole on a folded sheet can have several plausible continuations. A smooth fill can bridge empty space. The brightest surface prediction may belong to a different winding. The operator needs a way to follow the intended layer across the hole and decline an uncertain result without disturbing the rest of the segment.

Scrollphase starts with a familiar tifxyz and a local M7 surface volume. It produces a new proposed mesh, a per-region report, and an offline review page. The operator can compare the original scan, intersections through the repair, surface textures and movement from the starting fit. Only the selected repairs are copied into a fresh tifxyz. A saved decision names the exact proposal it belongs to. Unselected XYZ values stay bit-identical. The original files are never edited.

## How the method works

The algorithm extends a smooth surface from the intact rim. At each missing vertex it looks along the local normal through 137 M7 depth samples. It estimates how the **whole profile shifts between neighbors**. In a stack of close surfaces, the spacings and shapes of several nearby peaks can stay informative even when the target peak fades.

The fit integrates the relative shifts across the hole, weighting reliable matches more heavily, limiting the effect of inconsistent edges and keeping the rim fixed. A taper reduces displacement at the boundary. The tool rejects local degeneracies and reversals. It records gaps it skips. Operators still inspect the original CT because a locally smooth surface can follow the wrong sheet.

Only surviving positions and M7 enter the repair. The original CT is for review. The package trains no model. It runs on a CPU and reads a local level-zero Zarr v2 array or an equivalent NumPy volume. It accepts float32 XYZ grids at one knot per four scan voxels. A gap must fit in 64 × 64 knots with an intact four-knot margin. Larger tears and holes at a chart edge are outside this release.

## Evidence on two windings

The independent implementation was tested on all 24 masked regions in [salasana7’s published benchmark](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d). The holes are artificial omissions approximately 2.21 mm square on one scroll. We compare each estimated vertex with the published position at the same mesh index. The primary geometry error is the absolute displacement projected onto the published normal. Three voxels equal 25.92 µm here.

| Method | Within 3 normal voxels | Median error in voxels | Errors over 10 | Within 3 in full 3D |
| --- | ---: | ---: | ---: | ---: |
| VC3D inpaint | 46,900 / 47.71% | 3.248 | 12,100 | 38,987 |
| Published M7 repair | 68,214 / 69.39% | 1.659 | 4,604 | 55,696 |
| Scrollphase Repair | 87,757 / 89.27% | 0.691 | 393 | 78,442 |

The two M7 fits have access to an additional volume that inpaint lacks. The smooth plate alone reached 73.34%, and adding the bounded curvature extension reached 75.31%. The full method reached 90.95% on w058 and 87.59% on w060. Removing any one gap leaves an advantage of 17.72 to 20.97 percentage points over the published M7 fit.

**Where to inspect.** Start at w058 gap 8. The method put 4,046 of 4,096 positions inside the tolerance, compared with 1,197 for the published M7 fit. Then examine w058 gaps 1 and 3 and w060 gap 11, the three cases in which Scrollphase lost. At w060 gap 1, 2,644 vertices met the tolerance and 303 errors exceeded ten voxels. That single gap accounts for 77% of the remaining large errors. One-based gap IDs are in row-major order within each winding. Compare the same CT cuts with the outlines hidden before checking any repair.

We knew the public aggregate results and had previously worked with PHerc. 1447. Development included 46 overlapping visible-strip experiments. Predicted coordinates were fixed before retrieving the intact coordinates for this comparison. Nearby vertices are correlated. The result establishes agreement on the stated benchmark. A [separate two-scroll geometry check](https://github.com/sa6ag9/villa/blob/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification/transfer/README.md) used 24 additional artificial gaps on PHerc. 814 and 841. Repair placed 81,352 of 98,304 positions within tolerance, compared with 48,359 for the published M7 method. It led that method in 24 of 24 gaps and bounded geometric continuation in 22 of 24. Both losses are included. These comparisons measure agreement with known mesh coordinates. Performance on natural tears remains unmeasured.

## Does the recovered surface help the reader?

At the same 5% background error budget per winding, the released fit recovered **134,367 of 375,004 annotated ink pixels** (35.83%). VC3D inpaint recovered 89,933 (23.98%). The published M7 repair recovered 136,653 (36.44%). All three made 53,818 false calls among 1,076,383 annotated background pixels. The stronger geometry recovered 44,434 more hits than inpaint but lost 2,286 against the other M7 fit. Recovery rose on w058 and fell on w060 against that fit.

The [full experiment](INK.md) covers 216 tiles on nine surfaces. We checked the complete detector outputs before obtaining the label files for this score. An alternative ridge fit gained 5,787 hits over M7. Removing a single gap reverses that lead at the recorded cutoffs. It remains experimental. On w058, gap 8 has a large improvement in shape on blank papyrus. Gaps 9 and 12 show the largest gain and loss in recovered ink. No new text is claimed here.

The [standalone verifier](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification) tests the saved binary maps against the published labels without importing Repair. It can also verify the original logit hashes, recover the 18 cutoffs and recompute average precision from a local detector replay. See the [gap table](results/ink/ink-by-gap.csv) and [paired pixel counts](https://github.com/sa6ag9/villa/blob/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification/paired.csv) to inspect where the methods disagree.

## Reproduce and use

The repository includes buildable source, a two-hole synthetic example, an offline review page and a pinned two-stage geometry benchmark that generates per-region measurements. The installed suite has 41 tests, including the separate-mask regression. The 15 ink tests include the measurement register. Both fitted arrays reproduced their recorded digests. Eight viewport checks covered the simulated CT review and a real mesh review. No operating speed or external adoption is claimed.

From `scripts/scrollphase-repair` in a fresh Python 3.10+ environment, run the following commands. Only the explicit benchmark fetches need scan access once dependencies are installed.

```sh
python -m pip install .
python examples/curved.py demo
scrollphase-repair propose demo/input.tifxyz demo/surface.npy trial
scrollphase-repair check demo/input.tifxyz trial --m7 demo/surface.npy
scrollphase-repair review demo/input.tifxyz trial review.html --ct demo/ct.npy
```

Open the generated page, compare the two sections, accept Region 2 only and save the decision as `choices.json`. Apply it into a new destination.

```sh
scrollphase-repair apply demo/input.tifxyz trial reviewed.tifxyz --review choices.json
python examples/benchmark.py fit pinned-data fits --m7 cache/m7 --fetch
python examples/benchmark.py score pinned-data fits --fetch
```

The first benchmark stage creates and checks both proposed surfaces. The second retrieves the control surfaces, checks the outputs and writes `summary.csv` and `per-region.csv`. See [the method](METHOD.md) for the algorithm, fixed revisions and limits. The [ink recount and detector replay](INK.md#study-records) use the included records and pinned public inputs. Downloaded source data and derivative images retain their own terms.

## Sources and credit

- Vesuvius Challenge and EduceLab, [scan and M7](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), PHerc. 1447 volume 20250521151220, 8.64 µm.
- Youssef Nader and collaborators, [original annotated surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- salasana7, [papyrus-repair](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d), masking design, published M7, VC3D control meshes, and comparison protocol. We implemented the new fit, replay, registered CT comparisons and measurements separately.
- Domenico Russo, [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46), and the [Vesuvius Challenge team](https://github.com/ScrollPrize/villa), model implementation. See the [ink study](INK.md) for the evaluation and source terms.
