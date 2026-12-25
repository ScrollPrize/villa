# What changed on real papyrus

**GrowPatch Retrace** grows a small mesh from one trusted start. **Span**, its optional second operation, fills a larger chart when a reviewer already knows its coarse geometry. The two operations answer different questions. A chart with a small geometric error can follow the wrong winding. A point on the correct winding can be several voxels from an archivist’s estimated surface. We measured these outcomes separately.

| Decision | Evidence | Result |
|---|---|---|
| Grow a local patch on P.Herc. Paris 4 | 16 published comparison cubes with manual sheet IDs | Passed the predeclared aggregate comparison against saved stock output. Three cases lost connected area. |
| Preserve a reviewed center during growth | 54 starts on six further cubes | All 54 kept the prior chart exactly and gained complete faces. Any initial mistake stays in the result. |
| Trust the default at every new start | Six further cubes from the same scroll | Failed the joint safety comparison. More connected coverage came with more other-sheet calls. |
| Couple two views across a cube boundary | 70 feasible directions | Failed. Keep this mechanism experimental. |
| Fill a pitch-64 survey on two other scrolls | Nine additional archived surfaces | Calibrated CT motion beat interpolation on all nine. Full comparison and limits in [Wide surfaces](WIDE.md). |

[Reproduce these results](REPRODUCE.md) · [Individual cases](evidence/results/paired.csv) · [Trials on six additional cubes](evidence/north/trials.csv) · [File hashes](SHA256SUMS)

## A start, a connected sheet and a competing layer

An accepted patch supplies a complete cell, or a reviewer supplies a point and frame. The code samples CT profiles normal to that frame, pairs rising and falling interfaces and considers multiple possible heights per location. A least-cost search travels from the seed through hypotheses with compatible local slopes. Once one depth wins a ray, the route cannot come back to the same lateral position at another depth. Three separately traced profiles vote for a consistent depth. The solver then limits steps and retains one patch of connected, complete quads. A reviewer receives separate maps of support, number of measurements, profile agreement, depth spread and height. Low support and disagreement deserve an XY check.

The distinctive intervention is closing the **entire ray** after its first accepted visit. A conventional graph search can revisit it at a different height and return through a neighboring turn. Closing the ray can also lock in an early mistake. The re-entry control changes that one rule. See [routing](src/growpatch_retrace/routes.py), [combination](src/growpatch_retrace/solver.py) and [geometric checks](src/growpatch_retrace/geometry.py).

## Local benchmark against stock GrowPatch

Use the 16 external locations defined in [Udeme Ekanem’s comparison](https://github.com/udemex10/vesuvius-surface-patches/tree/d3c61e784fad8b75001ce43e18de0d3cb8fb5856/growpatch-blend). All are previously used locations. “External” denotes the original split. We verified the saved native GrowPatch outputs against their recorded bytes and recomputed their metrics. We did not run the native Windows executable here. The best stock setting in these published results is threshold 1. Its signal is a midpoint transform of a **3D U-Net** foreground mask. Manual winding IDs supply evaluation targets. See the [source correction](study/PROVENANCE.md) to the original [plan](study/PROTOCOL.md).

The radius-96 test uses a two-voxel projected grid at 7.91 µm. Exclude the central radius 12 from area and restrict scoring to supported reference locations with unambiguous depth and acceptable slope. A correct point has the starting ID. To earn connected area it must be reachable along correct points from near the seed. Wrong named area lands on a different nonzero ID. The broader incorrect area includes other names, unassigned answers and ambiguous projections. Blank positions earn no coverage. The two error fractions divide by all named answers and all accepted answers respectively. The submitted operation returns a **new** mesh. Source files remain unchanged.

| Method at radius 96 | Accepted mm² | Connected mm² | Other ID mm² | Other / named | Incorrect / accepted |
|---|---:|---:|---:|---:|---:|
| Saved stock 1 | 24.9602 | 19.6409 | 0.6412 | 2.93% | 14.89% |
| Published tiled 1 | 24.9602 | 20.9766 | 0.8777 | 3.77% | 10.14% |
| CT with re-entry allowed | 23.6348 | 21.0698 | 0.3018 | 1.29% | 2.09% |
| CT with a single profile | 24.3680 | 22.0443 | 0.1848 | 0.77% | 1.72% |
| **Retrace from CT** | **24.3805** | **22.1197** | **0.1126** | **0.47%** | **1.36%** |
| Retrace on the stock midpoint signal | 24.4301 | 22.5386 | 0.1860 | 0.76% | 1.12% |
| Retrace from one stock cell and CT | 22.5598 | 20.5937 | 0.0581 | 0.26% | 1.10% |
| Scrollphase 0.5.0 from CT | 24.8312 | 22.7631 | 0.2447 | 1.00% | 2.63% |

The primary workflow gained **2.4788 mm² or 12.62%** with more connected area in 13 of 16 pairs. It returned 0.5797 mm² less total accepted area. Wrong named area fell by 82.45% in aggregate. On the same midpoint input as stock, connected area increased **14.75%** and 14 of 16 pairs improved. Comparing CT to a neural foreground is an end-to-end comparison. The midpoint experiment better isolates routing across equivalent input.

| Paired change in connected area | Wins / ties / losses | Spatial resampling interval in mm² |
|---|---:|---:|
| CT minus stock 1 | 13 / 0 / 3 | +0.476 to +5.355 |
| Same midpoint signal minus stock 1 | 14 / 0 / 2 | +0.869 to +5.665 |
| One stock cell plus CT minus stock 1 | 11 / 1 / 4 | +0.033 to +2.102 |
| CT minus re-entry | 14 / 0 / 2 | +0.246 to +2.091 |
| CT minus published tiled 1 | 7 / 0 / 9 | −0.822 to +4.260 |
| CT minus Scrollphase 0.5.0 | 2 / 0 / 14 | −1.069 to −0.312 |

Spatial intervals use the 2.5th and 97.5th percentiles of 100,000 paired resamples of **eight** connected groups of adjacent cube origins, seed 20261223. These are descriptive sensitivity checks on one roll. Other summaries use sites and recurring sheet IDs. The change in wrong named area versus stock has spatial interval **−1.714 to +0.129 mm²**, which includes zero.

**The most important caveat is external_10.** Stock has zero connected area there. Excluding it leaves a positive connected gain of 1.0481 mm². The named-error comparison reverses to about 0.0885 mm² for CT against 0.0460 for stock. Seven of eight group omissions retain the entire four-part comparison. The separate cell-import trial declines external_10 because it has no complete stock cell near enough. All 16 cases remain in that denominator. The installed CLI reconstructed 15 proposals with 212,614 complete faces, plus that one recorded decline. [Operator records](evidence/installed.csv)

The [reference bound](evidence/ceiling.csv) floods every eligible reference point from the seed, including the unscored center. At radius 96 the maximum reachable weighted reference area is 23.2850 mm². CT recovers 94.995% of that bound. It is a property of this reference mask and projection. The larger radius-128 comparison gives 37.4434 versus 30.4779 mm², up 22.85%. These disks overlap the primary disks. Four previously surveyed supplementary cases gain 12.13% over tiled 128. A separate relaxed site is also included in the tables. Do not pool these areas.

Across the external sites, median process CPU per method call was 1.616 s for CT and 20.167 s for Scrollphase. These timings exclude downloads and output review. The latter covers more connected area with higher error. No native GrowPatch runtime comparison was made.

![All 16 stock and Retrace comparisons, including errors and omissions](figures/identity.png)

[Upper middle gain](figures/external_01.png) · [Largest gain](figures/external_10.png) · [Largest loss](figures/external_14.png) · [Largest increase in wrong-sheet area](figures/external_06.png) · [Exact sections and display limits](figures/sections.csv)

Each pair shares its CT section and texture scale. Review the colored identities as well as the texture. High contrast alone cannot establish identity.

## Automatic starts and orientation

The other 37 historical locations had previously missed a site-selection rule. All 37 automatic starts received an ID. With a different, flat projected denominator, CT reached 51.9986 mm², Scrollphase 51.2132 and a tangent plane 14.3701. CT beat Scrollphase on 16 of 37, with 2.5120 versus 2.4256 mm² on other IDs. This is mixed evidence. See [case register](evidence/results/cases.csv), [aggregate](evidence/results/aggregate.csv) and [paired contrasts](evidence/results/contrasts.json).

The six remaining cubes were selected before opening their scans. An inconsistent NRRD header stopped the first attempt. We recorded a [correction](study/NORTH_AXES.md) and tested 48 signed axis permutations using two separate CT probes against the matching level-zero volume. Five earlier cases needed wider probes. All 74 earlier orientations were confirmed. **Five of the six additional arrays need X and Z exchanged.** Two of those have plausible conventional header order. The reader checks intensity alignment. The masks were handled separately after locking forecasts. [80 installed comparisons](evidence/registered-cli.csv) · [Initial checks](evidence/axes.csv) · [Wide checks](evidence/wider.csv)

![All six array-registration controls plus the registered routing comparison](figures/registration.png)

The raw layout control uses the same supplied world position and frame while skipping the array correction. It declined 33 of 53 assigned starts and recovered 32,236 attached sites, with 5,759 other IDs. This deliberately broken-input experiment measures the cost of misregistration. It does not measure how much a tracing algorithm improved.

After correction, take nine starts in each cube. One in 54 had no ID at the seed. Each remaining disk has 3,096 scored positions at radius 64. In this stricter test require a path of surface hits on the **same 26-connected component** of the starting winding. Count at most one answer per chart location. The 164,088 positions can overlap between disks.

| Registered method | Strictly attached | Other ID | Unassigned answers |
|---|---:|---:|---:|
| Retrace | 152,058 | 2,720 | 907 |
| Re-entry permitted | 149,313 | 1,098 | 724 |
| Single profile | 151,603 | 4,956 | 897 |
| Tangent plane | 94,832 | 6,791 | 62,591 |
| Scrollphase | 150,860 | 1,329 | 3,265 |
| Preserve center and expand | 150,728 | 2,605 | 997 |

Retrace gains 1.84% strict coverage over re-entry and improves it on **every cube**. It also returns 1,622 more other-ID sites. The joint safety gate fails, including all six leave-one-cube-out checks. Two cubes produce 2,630 of the 2,720 other-ID returns. Keep human review in the procedure. [Comparison by cube and omission](evidence/north/totals.csv) · [Gate results](evidence/north/summary.json)

### Preserve reviewed geometry

The practical protection is a separate expansion command. It copies the old center including its blanks, checks every protected XYZ value and diagnostic map, and trims conflicting new cells. All 54 expansions retained 56,230 prior vertices and added 503,420 complete faces across overlapping trials. A direct rerun at larger extent moved 37,452 old positions, including 5,594 over a quarter voxel and 1,933 over two voxels. It dropped 578 old positions and filled 1,102 earlier blanks. This operation assumes a trusted initial chart. New coverage still needs review. [Retention records](evidence/north/retention.csv)

## Negative results and independent checks

* **Paired boundary solver.** On 49 comparison cube pairs, 70 of 98 directions met the starting-angle condition. Two-view coupling reached 29.4668 mm² against 30.7980 for direct continuation, with 2.3793 versus 2.2882 mm² on other IDs. Reach fell from 36 to 32. No leave-one-cube-out comparison rescued it. The development improvement did not transfer. [Images](figures/crossings.png) · [All directions](evidence/boundaries/comparison/directions.csv) · [Paired results](evidence/boundaries/comparison/pair-totals.csv)
* **Learned contact model.** The 16,280-parameter model used 12 development locations and 1,800 steps. In the four remaining development locations, named error rose from 0.0370 to 0.3467 mm². A conservative mix gained only 0.0180 mm² connected area. Neither is part of the released solver. [Training record](evidence/training-repeat.txt) · [Results](evidence/contact.csv)
* **Simulation.** The fixed-start touching-sheet phantom returned all 2,401 positions within two voxels. Under occlusion 63 of 2,383 kept positions were nearer the other sheet. Both [fixed](evidence/fixed.jsonl) and [automatic](evidence/automatic.jsonl) records contain all six scenes.
* **Scoring.** Of 427 method slots, three declined. Two projection implementations agreed on 8,472 fields to within 1.34 × 10⁻¹⁵ mm². The 32 archived stock meshes supplied 768 comparison fields, maximum discrepancy 8.89 × 10⁻¹⁶ mm². Published summary rows are marked separately. [Checks](evidence/results/checks.json) · [Timing and geometry](evidence/results/performance.csv)

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. See [attribution, manual annotation scope and limitations](study/PROVENANCE.md). This package reports virtual unwrapping measurements only.
