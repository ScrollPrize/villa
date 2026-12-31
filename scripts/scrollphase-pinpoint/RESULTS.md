# What changed and where it failed

## The primary comparison

In 127 new artificial omissions on PHerc. 1447, the automatic proposal increased the proportion of positions within three reference-normal voxels from **85.71% to 86.93%**. Severe deviations fell by **9.19%**. A simulated exact point measurement took those outcomes to **88.90%** and **37.94% fewer severe deviations** than Repair. The automatic correction and simulated interaction answer separate questions. Only the automatic result is available without a reviewer or hidden reference.

A severe deviation is an absolute displacement greater than ten voxels along the intact chart's normal at the corresponding knot. It is a geometric proxy. A point can move tangentially, and a benchmark chart can itself be misplaced. The [full results](evidence/summary/scores.csv) include Euclidean counts, RMS normal error, maximum error and refusals. At 8.64 µm per voxel the primary thresholds represent 25.92 and 86.4 µm respectively.

| Winding | Regions | Within 3, Repair → auto → simulated point | Beyond 10, Repair → auto → simulated point |
| --- | ---: | ---: | ---: |
| w058 | 38 | 133,843 → 133,691 → 138,639 | 2,185 → 2,393 → 1,102 |
| w060 | 33 | 118,617 → 120,416 → 122,650 | 1,589 → 1,144 → 801 |
| w062 | 56 | 193,399 → 198,117 → 201,146 | 5,664 → 5,034 → 3,954 |

The automatic update got worse on w058. The simulated pin improved three-voxel coverage on 86 regions, tied on 19 and lost on 22 relative to Repair. The largest increase was 687 and the largest decrease was 540. Dropping the most favorable box still leaves 15,889 more positions within tolerance. Severe counts were lower on 26, tied on 94 and higher on seven. Removing the best severe-error case leaves 2,699 fewer severe deviations. One selected normal, w062-160-1040, lacked a unique in-range crossing. Its unassisted result stayed in the denominator.

The sample includes 38 + 33 + 56 new nonoverlapping boxes on the three respective charts. Of 736 eligible candidates, 40 intersected previous benchmark rectangles, and 569 lacked sufficient cached M7 support. The 520,192 positions are spatially dependent. The aggregate differences are descriptive, with no independence assumption or projected win probability. Neither this cohort nor the later extension is a new independent scroll acquisition.

## Does targeting beat simply asking at the center?

The same simulated measurement at the center produced 459,345 positions within three voxels and 5,944 above ten. Targeting added 3,090 positions and prevented another 87 severe errors. The latter advantage changes sign when one favorable region is removed. The center had the **better RMS** (2.618 versus 2.700) and better worst case (47.61 versus 52.49). A center override is useful. One well-chosen point helps in aggregate and does not always beat the obvious point.

Only a scalar travels from the reference mesh into each assisted prediction. The observation is a unique intersection along the frozen normal within ±24 voxels, evaluated by intersecting a line with every triangle of the intact patch. Two distinct crossings or no crossing cause abstention. The reference is also used after prediction for scoring. No real operator was timed or evaluated.

| Observation supplied | Within 3 | Above 10 |
| --- | ---: | ---: |
| None | 452,224 | 8,571 |
| Correct sign, fixed 3-voxel move | 456,541 | 7,372 |
| Opposite sign | 421,928 | 10,482 |
| Move −6, 0 or +6 with a 3-voxel dead zone | 457,634 | 6,746 |
| True displacement minus 2 | 456,478 | 5,975 |
| True displacement plus 2 | 457,871 | 5,927 |
| Rounded to the interface's half step | 462,411 | 5,850 |
| Exact selected displacement | 462,435 | 5,857 |

If the sign were correct with a common independent probability p, the expected coverage count would be 421,928 + 34,613p. Exceeding automatic coverage requires p > 0.87528. For severe deviations the count would be 10,482 − 3,110p, requiring p > 0.61447 to improve. This is a sensitivity calculation. Actual errors could concentrate on the most difficult charts.

With just 32 simulated interventions and automatic predictions elsewhere, ranking by Pinpoint priority yields 453,647 within tolerance and 7,037 severe. Ranking by Repair's largest departure from its plate yields 453,352 and 6,978. The simpler ranking prevents 59 more severe deviations. See [the reviewed IDs](evidence/summary/budget.csv).

## Do the other scrolls behave the same way?

| Cohort | Regions | Within 3, Repair → auto → simulated | Above 10, Repair → auto → simulated |
| --- | ---: | ---: | ---: |
| Development, three scrolls | 48 | 169,109 → 171,906 → 176,673 | 741 → 390 → 107 |
| Primary, 1447 | 127 | 445,859 → 452,224 → 462,435 | 9,438 → 8,571 → 5,857 |
| Previously annotated 814 and 841 | 12 | 41,284 → 43,177 → 44,325 | 5 → 0 → 0 |
| Additional 814 and 841 | 54 | 173,049 → 171,811 → 177,790 | 2,080 → 2,454 → 750 |

The 48 development regions informed method selection. The extension included 12 of 12 further PHerc. 814 positions and 42 of 119 further PHerc. 841 positions. [All 77 unavailable regions](evidence/extension/excluded.json) lacked required prediction blocks. On the 54 available cases, center measurement gave higher three-voxel coverage (179,690) than targeted measurement but left more severe deviations (1,026). The unassisted method alone lost ground. That is the clearest reason to offer review and fallbacks.

## Did better geometry help the ink model?

On 36 previously studied regions of three scrolls, every method made 69,518 false calls at a retrospective winding-specific budget. Automatic Pinpoint recovered **455,180 of 816,189** known ink pixels versus 443,313 for Repair. The net +11,867 consists of 30,215 gained and 18,348 lost. Its gain over Repair survives dropping any one winding, ranging from +4,226 to +13,127. The simulated pin added 487 over automatic, with the difference becoming negative for some winding omissions. The pin beat guided M7 by 27,827 overall but dropped behind by 1,725 when T031 was removed.

All 108 historical controls matched. These are retrospective pixel-ranking measurements and cannot establish letter identities, human decipherment or live operating thresholds. [Inspect all six windings](evidence/reading/README.md).

## Evidence trail

- [Protocol](verification/PROTOCOL.md) and [reading plan](verification/READING-PLAN.md). The correction was frozen before scoring the new cases (author-attested; the plan is recorded with the release and is not independently timestamped). The downstream check and support study are separate from the primary endpoints.
- [All per-case changes](evidence/summary/regions.csv), [paired sensitivity](evidence/summary/paired.csv), [sign thresholds](evidence/summary/sign.csv) and [comparison plates](evidence/plates/README.md).
- [Replay instructions](verification/REPLAY.md). All 3,615 score rows were matched on cached M7 inputs and archived guided coordinates. The original guided solver was not independently rerun across the entire collection during the final audit.
- [Known issue](evidence/issue3076/README.md) and [support bound](evidence/support/README.md). Both are diagnostic checks. Neither certifies the correct layer.

The next validation should ask tracers to choose a displacement without viewing the hidden surface, include abstentions and time spent, and evaluate the recorded choices against the masked reference. Freeze the numerical proposals first and include all failures.
