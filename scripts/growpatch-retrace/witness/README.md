# Where to inspect a possible jump between windings

**Use the return paths to choose the first 9 × 9 window. Keep the original disagreement map for a full review.** On 58 CT cubes from P.Herc. Paris 4, the first window contained 4,358 returns to a wrong named sheet, compared with 3,980 for the existing disagreement rule. It reached 117 of the 203 starts with a known error. The existing rule reached 106. The planned window test passed on this sample. The test for choosing an entire replacement surface failed.

[Try the viewer](USAGE.md) · [Step through 32 positions](WALK.md) · [Replay](REPLAY.md) · [Source and wheel](dist/) · [All results](evidence/) · [Decisions](evidence/decision.csv)

![One screen brought 4,358 errors into view with return paths, 4,214 with the matched model and 3,980 using disagreement. The rule for changing a complete chart left 30,573 wrong returns against 24,600 with the fixed bound.](evidence/review.svg)

## The test

A growth path can follow the wrong winding and still look locally smooth. From a proposed wall in the CT, ask whether the cheaper path back to the center reaches the trusted sheet or a different wall. The route can leave the proposed surface. The [return calculation](growpatch_witness/return_path.py) uses the first wall reached inside the seed disk, which stops a path from crossing the disk to change its answer.

Both models use the same observations and fitting procedure. The matched model uses twelve terms covering geometry, local quality, CT gradients and disagreements. The larger model adds six terms for return paths, including path cost and support. It estimates priorities. The study does not isolate the effect of a single rival wall.

* **Fit.** On 16 designated development cubes, 128 starts supplied 381,270 eligible ordinary returns and 6,978 observed wrong IDs. The 16 development boxes do not intersect the 58 evaluation boxes. Some boxes touch. See [fit counts](evidence/development.csv) and [weights](growpatch_witness/weights.json).
* **Evaluation.** The 58 evaluation cubes and earlier methods had been studied previously. The new plan and rankings were fixed before scoring these new decisions against hand labels. The trial attempted 464 starts, kept two with no seed on record and scored 462. It reproduced every forecast before loading that cube's identity volume in the grading step. All 8,316 method and budget selections reconcile with the recorded classes and historical controls.
* **Endpoint.** A wrong return lands on a different nonzero manual ID at the rounded world coordinate. A zero ID is unknown. A correct ID outside the connected seed component is detached. Each start contributes its own counts, including repeated probes of nearby sites. The experiment measures errors visible in a selected region. No human reading time, corrected area, text recovery or performance on another scroll was measured here.

[Plan at lock](https://github.com/sa6ag9/vesuvius-growpatch/blob/4eeb6e1e29b0dfa1cc31d96338347b227ffc8ca0/retrace/witness/PLAN.md) · [Sensitivity plan](SENSITIVITY.md) · [Forecasts at lock](https://github.com/sa6ag9/vesuvius-growpatch/blob/2e88df6c6f2b0448f8b5c93e5afb932f1a928390/retrace/witness/FORECAST.sha256) · [Full grading rows](evidence/scores.csv.gz)

## One window per start

The chart contains 3,096 test positions per start in a 12–64 voxel annulus. Each rule can open one square of 81 slots. Some slots fall outside the test region or have no ordinary vertex. The return rule showed 33,637 eligible positions compared with 35,316 for disagreement. Wrong-ID yield rose from 11.27% to 12.96%. The two rules reached 91 affected starts in common. Return paths added 26, lost 15 and missed 71 that disagreement also missed.

| Window rule | Wrong in view | Starts reached | Connected correct | Detached | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Return paths | 4,358 | 117 | 24,420 | 1,668 | 3,191 |
| Matched model | 4,214 | 114 | 24,238 | 1,392 | 3,766 |
| Disagreement | 3,980 | 106 | 27,019 | 763 | 3,554 |
| Quality | 2,334 | 51 | 29,779 | 857 | 3,852 |
| CT gradient | 3,307 | 74 | 28,353 | 1,444 | 3,836 |
| Outer radius | 904 | 21 | 34,620 | 387 | 1,321 |

**How stable was the gain?** Against disagreement, deleting any single cube left at least 305 extra wrong positions and nine extra starts. Across cubes the wrong-position count improved on 27, fell on 17 and tied on 14. The paired 95% percentile ranges from 20,000 resamples of cubes were −77 to +825 wrong positions and −1 to +23 affected starts. Using 32 spatial bins gave −16 to +802 and +1 to +21. The total passed the prespecified decision rule. Evidence for generalization beyond this roll remains weak. Against the matched model the gains were 144 positions and three starts. The cube intervals include zero for both.

**Where did the gains come from?** On the 251 starts with no disagreement flags, the old rule fell back to quality. The new window reached 23 of 66 affected starts there, compared with 13 before. On the other 211 starts the change was from 93 to 94. These are descriptive groups from the [same trial](evidence/inspection.csv).

## Reviewing individual sites

The operator can also step through the [individual ranking](WALK.md). Both alternatives below were specified before grading. Their costs differ from a single contiguous window.

| Rule | Up to 32 per start, wrong / starts reached | Same count as flags, wrong / starts reached |
| --- | ---: | ---: |
| Return paths | 2,337 / 149 | 14,846 / 111 |
| Matched model | 2,151 / 149 | 14,958 / 109 |
| Disagreement | 1,532 / 131 | 15,447 / 97 |
| Quality | 440 / 106 | 6,892 / 80 |
| CT gradient | 1,346 / 130 | 12,238 / 94 |
| Outer radius | 704 / 126 | 6,184 / 89 |

* **Short list.** On 14,754 positions per rule, return paths exposed 805 more errors than disagreement. The cube interval was +578 to +1,041.025 and the spatial interval was +539 to +1,089. Starts reached increased by 18, with respective intervals of +8 to +28 and +6 to +30. There were 25 starts gained and seven lost. Against the matched model, the increase was 186 errors with no net gain in starts. Individual review can require many more jumps between locations.
* **Complete flag budget.** On 34,939 positions each, the original flags exposed 601 more errors. Their advantage in counts persisted with cube and spatial resampling. The return rule still reached 14 more starts. When the goal is maximum error count at this budget, retain the flags.

[Per-start transitions](evidence/pairs.csv) · [All 102 contrasts](evidence/intervals.csv) · [Counts by cube](evidence/cases.csv) · [Historical control correction](../order/focus/README.md)

## Why chart selection stays experimental

The full model selected the bounded surface on 194 of 462 starts. Against the ordinary proposal it had 6,648 fewer wrong IDs and 3,945 more connected correct hits. Against always using the bound it had **5,973 more wrong IDs** despite 1,984 more connected correct hits. The matched choice also had fewer wrong IDs than the full model. Do not accept a chart on this score alone. The [whole-chart table](evidence/growth.csv) gives all five categories. The [96-voxel check](evidence/wider.csv) shows the same disadvantage against the bound for both vertices and triangles.

On [48 artificial contacts](evidence/synthetic.csv), 12 had wrong returns. Disagreement, the matched method and return paths each exposed at least one error on all 12, with 553, 551 and 547 wrong positions respectively. The chart selector retained all 3,947 ordinary mistakes. The bounded proposal removed these while leaving 3,404 more holes.

## Checks and limits

* An orientation check compared both halves of all 74 cubes, 65,536 samples per half. Direct alignment won on all 148 halves. The lowest winning correlation was 0.751077 and the smallest margin was 0.590490. A separate flat-index calculation recovered the best and runner-up correlations for every half. This checks CT against nonzero-ID occupancy. Individual labels and small shifts remain sources of error. [Every transform](evidence/orientations.csv.gz) · [Half-cube scores](evidence/alignment.csv).
* [Eight installed runs](evidence/installed.csv) matched the frozen records. The [navigation check](evidence/walk.csv) matched all 1,536 listed positions across eight starts and six rankings. No images from these real cases are stored here. The [viewer example](evidence/simulation-walk.jpg) is synthetic.
* [CPU logs](evidence/prediction_cpu.csv) sum to 3,261.60 process seconds for forecasting. [The repeat](evidence/grading_cpu.csv) used 3,484.05 process seconds through the prediction stage. This includes all growth controls. It excludes subsequent label grading and wall-clock overhead.
* [Build](evidence/build.txt) and [parent suite](evidence/legacy-tests.txt) cover 33 new operator tests and 172 earlier tests. The [offline checks](evidence/recount-tests.txt) add 16 evaluation and 10 navigation tests. [Browser checks](evidence/walk-ui.txt) cover four widths. [Hashes](MANIFEST.sha256) allow a local byte check.

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. See the [source and license notes](../study/PROVENANCE.md). Keep real CT inputs, views, exported locations and derivative images private. This private study makes no competition submission.
