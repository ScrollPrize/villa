# How much known ink did Reader V3 recover?

**Automatic Pinpoint recovered 11,867 more annotated ink pixels than Repair 1.0.0.** Adding one simulated depth measurement in each of 36 regions increased that gain to 12,354 pixels, or 1.51 percentage points of recall. Every method made exactly 69,518 false calls. The additional 487 hits from the simulated measurements depend on which windings are included.

![Per-winding annotated pixels recovered by the pin versus Repair and guided M7, with leave-one-winding-out totals.](windings.svg)

[Verify the results](REPLAY.md) · [Full winding table](winding.csv) · [All 216 region scores](regions.csv) · [Paired losses and gains](differences.csv)

## Each method on the same positions

| Surface | P.Herc. 1447 | P.Herc. 814 | P.Herc. 841 | Total hits | Recall | False calls | Mean AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Guided M7 | 136,653 | 92,841 | 198,346 | 427,840 | 52.42% | 69,518 | 0.7518 |
| Repair 1.0.0 | 134,367 | 81,275 | 227,671 | 443,313 | 54.31% | 69,518 | 0.7706 |
| Pinpoint automatic | 134,833 | 90,249 | 230,098 | 455,180 | 55.77% | 69,518 | 0.7782 |
| Simulated sign | 132,742 | 94,776 | 226,455 | 453,973 | 55.62% | 69,518 | 0.7718 |
| Simulated pin | 136,523 | 93,534 | 225,610 | 455,667 | 55.83% | 69,518 | 0.7777 |
| Intact reference | 148,270 | 86,702 | 231,336 | 466,308 | 57.13% | 69,518 | 0.7644 |

A hit is one correctly selected annotated ink pixel. Recall uses all 816,189 annotated positives. False calls count selections among 1,390,398 labelled background pixels. The last column averages the average precision (AP) of the 32 regions containing both classes, weighting each equally. The [pooled results](pooled.csv) also report the two strip controls together. These counts do not establish a character identification or a result on an unopened region.

## Where the result changes

* **Automatic Pinpoint versus Repair.** Hits increased on five of six windings and on all three scrolls. Omitting any one winding left a gain between 4,226 and 13,127 hits. The loss on P.Herc. 841 T036 was 1,260 hits.
* **Simulated pin versus Repair.** The pin gained 33,053 labelled positive positions and lost 20,699 others. Hit counts improved on four windings and fell on two. AP increased on all six. P.Herc. 814 T041 contributed 11,901 additional hits. Omitting T041 leaves +453 hits. Across all six such omissions the range is +453 to +14,403. At the region level there were 16 wins, 10 losses and 10 ties. Leaving out the largest individual gain, region PHerc0814-013, reduces the pooled improvement to 184 hits.
* **Simulated pin versus guided M7.** The pooled change is +27,827, with three of six windings higher. P.Herc. 841 T031 alone contributes +29,552. Omitting T031 leaves −1,725. On P.Herc. 1447 the pin trails guided M7 by 130 hits, with a gain on w058 and a loss on w060.
* **Simulated pin versus automatic Pinpoint.** The simulated measurements gained 16,969 annotated pixels and lost 16,482. Their small net gain changes sign under some omissions. The leave-one-winding-out range is −3,773 to +6,223. On T031 the automatic fit yields 85,585 hits and the pin 79,849.

The [complete comparison table](pairs.csv) includes all 15 pairings and repeats the omission check by region. A winding shares CT, annotation practice and threshold. Neighbouring pixels are correlated. The omission ranges describe sensitivity, with no claim of statistical independence, a confidence interval or a future success rate.

## What the intervention knows

The geometry trial hid a 64 × 64 knot square inside a four-ring collar. All six surfaces were evaluated on the same central footprint. Guided M7 uses the published comparator. Repair uses the unchanged 1.0.0 fit. Pinpoint automatic uses only the inputs available to the planner. The pin site is fixed by the geometry lock before accessing the reference interior. The simulated response uses one unique intersection with the intact triangulated reference within ±24 voxels. The sign variant uses only its sign to move ±3 voxels. Both are assisted estimates. No human reviewer performance was measured. The intact chart is a control, and reader output on it need not be maximal.

The earlier geometry and label experiments were known. The [frozen reading plan](../../verification/READING-PLAN.md) covers 24 development omissions on P.Herc. 1447 and 12 previously annotated regions on the other two scrolls. We retained all earlier exclusions. Of 31 strip boxes, 19 lacked required geometry support. The [coverage register](../../verification/sources/control-coverage.csv) names each one. No replacements were made. The surviving boxes favor well-preserved surfaces. Labels or their source data might overlap with the reader's training material.

## Measurement

1. At four render pixels per chart knot, interpolate the surface and normal at each pixel center. Sample 17 CT layers, spaced one voxel from +8.5 to −7.5 along the unit normal. The input is 17 × 384 × 384. Zero unsupported exterior points. Every evaluated center must have valid CT support.
2. Clip each stack at its first and 99th percentiles. Center by the median and divide by 1.4826 times the median absolute deviation, with a standard-deviation fallback and finally 1. Run the pinned Reader V3 on CPU. For w058 and w060 assemble 3 × 4 tiles before Gaussian smoothing at σ 4 render pixels. For the other four windings smooth each tile separately.
3. Score central 256 × 256 regions under the published certainty or box and supervision mask. Order valid scores by descending value and accept the largest prefix of **whole tied groups** with 20 × false calls ≤ labelled background. Fit this operating point separately on each winding and method. Each region inherits the winding cutoff. It is a retrospective ranking test. A production cutoff for unseen data would require separate calibration.
4. AP sums precision at each complete tied group weighted by that group's share of all positives. Region AP is undefined for w058 gaps 07, 08 and 10, which have only background, and w060 gap 09, which has no certain labels. The three background-only gaps still count toward false calls. All four remain in the 36-region accounting.

All 108 earlier guided, Repair and reference cases matched their original CT stack and reader output digests, hit counts, false calls and regional AP values. We recomputed the 216 surface hashes with the packaged geometry code, then checked the 216 stored raw reader outputs, all 36 thresholds and all 252 rank records against freshly retrieved annotations. The [replay instructions](REPLAY.md) distinguish the offline calculation, the original annotation cross-check and the full CT-to-logit replay.

## Sources and terms

* [Vesuvius Challenge and EduceLab](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) supplied M7 predictions and CT data. Scans 20250521151220, 20250804134230 and 20250821151531 correspond to P.Herc. 1447, 814 and 841. See [the original data terms](https://scrollprize.org/data).
* [Youssef Nader and collaborators](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) provided the P.Herc. 1447 surfaces. [salasana7's papyrus-repair](https://github.com/salasana7/papyrus-repair/tree/bae01dea0e894d54e7e5ff9cf4f21455c4dad67d) supplied the benchmark, labels, published guided grids and comparator.
* [GreenTomato5's Herculaneum strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips/tree/7c359aeee0cc6584ca9f2395c57f09da1185d6dc) supplied the winding charts, annotations and supervision for P.Herc. 814 and 841.
* [Domenico Russo's Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and the [Villa architecture](https://github.com/ScrollPrize/villa/tree/main/ink-detection) are separate external resources. Checkpoint SHA-256 is ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a.
* The [MIT license](../../LICENSE) covers the project software and includes the Scrollphase Repair notice. Preserve original licenses for all third-party data, code, model files and their derivatives. These derived research results retain applicable terms, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The project adds simulated omissions, fitted surfaces, new reader runs and summary calculations.
