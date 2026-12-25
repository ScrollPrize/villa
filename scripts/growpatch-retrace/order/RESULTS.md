# Where a neighboring winding helps and where it hurts

**Both prespecified Paris 4 checks passed after a [correction to the quality ranking](focus/README.md).** Constraining a trace using adjacent layers reduced hits on another named sheet from 37,221 to 24,600. A disagreement map found 15,447 of the original wrong-sheet hits by flagging 34,939 ordinary vertices, 2.55% of the available proposals. For practical use, retain both surfaces and examine the highlighted contacts. Automatic replacement would introduce errors.

[Transfer to P.Herc. 332](lines/README.md) · [Three real comparisons](CASES.md) · [Try the local viewer](REVIEW.md) · [Recount the evidence](REPLAY.md) · [Original plan](PLAN.md) · [Reproduce the correction](GRADING.md)

![Of 58 cubes, 42 returned fewer other-sheet sites, 11 tied and five returned more. The bounded trace returned 24,600 other-sheet hits versus 37,221 for ordinary growth and 24,169 for the simpler band.](focus/outcomes.png)

## What changed at the same position?

We replayed all predictions with a second component calculation, using constrained propagation from the start. Every per-start class total and disagreement count matched the original grader. The table below is retrospective. The unit is one evaluated ray in one attempt. These 1,430,352 positions overlap in the physical volume.

| Ordinary → bounded | Missing | Unknown | Other named | Same ID, detached | Connected correct |
|---|---:|---:|---:|---:|---:|
| Missing | 52,355 | 2,312 | 1,221 | 883 | 4,871 |
| Unknown | 1,387 | 66,852 | 236 | 235 | 1,702 |
| Other named | **6,326** | 1,163 | 21,939 | 1,013 | **6,780** |
| Same ID, detached | 1,213 | 337 | 277 | 11,429 | 921 |
| Connected correct | 7,456 | 1,673 | **927** | 2,257 | 1,234,587 |

Of 15,282 sites that left the wrong-sheet class, 6,780 became connected hits and 6,326 disappeared. Another 2,661 entered that class. The net change is −12,621. Of the new errors, 1,221 arose where there was no ordinary vertex to flag. A review of the original trace alone misses these. Check new coverage too.

Two individual starts illustrate the difference. On `blind_06` corner 3, 1,131 of the 1,141 wrong-sheet hits disappeared. Only two became connected correct. On `blind_08` corner 3, 675 of 759 became connected correct and only 28 disappeared. On `blind_01` corner 6, the bound introduced 568 wrong hits where there were none. The [examples](REVIEW.md) replay these exact cases and a zero-flag control. [All paired cells](evidence/transitions.csv.gz) · [Recount](transition_check.py)

## One decision with matched inputs

The unit of sampling is a previously used 256³ CT cube at 7.91 µm. Each of the 58 cubes had eight new attempted starts. Two lacked a seed, `blind_17` corner 6 and `blind_29` corner 7. Both stay in the denominators for yield per attempt. All 462 others had a named seed. The study does not establish independence of subjects. All data in this comparison are from P.Herc. Paris 4.

For a return to be **connected correct**, a hand label must match the seed ID, fall on its 26-connected 3D component, and have a four-connected path of such sites to within four voxels of the start in the chart disk. Zero ID means unknown. Count the annulus beyond 12 and through 64 native voxels after connectivity. Other among named divides wrong-sheet hits by all nonzero IDs. Adverse among accepted includes unknowns and wrong-sheet hits. Detached sites can still have the right ID.

| Frozen method | Connected correct | Other named | Unknown | Accepted | Other among named | Adverse among accepted |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary Retrace | 1,246,900 | 37,221 | 70,412 | 1,368,710 | 2.867% | 7.864% |
| Bounded | 1,248,861 | 24,600 | 72,337 | 1,361,615 | 1.908% | 7.119% |
| Band only | 1,248,473 | 24,169 | 72,350 | 1,360,505 | 1.876% | 7.094% |
| Re-entry | 1,196,010 | 33,891 | 61,590 | 1,312,320 | 2.710% | 7.276% |

The primary comparison is **bounded versus ordinary Retrace**, with the same profiles, seed and CT. A nearby fragment can block the flood from crossing it. The band control blocks only a four-voxel-wide strip. Re-entry permits revisits to the same ray. The band alone had 431 fewer errors than the full bound and 388 fewer connected hits. The cube intervals include zero for both of these differences. This study gives no strong preference between those two mechanisms. The [previous stock GrowPatch comparison](../RESULTS.md) uses a different baseline and set of sites.

| Stratum | Assigned / attempted | Connected change | Wrong-sheet change | Unknown change |
|---|---:|---:|---:|---:|
| External | 128 / 128 | +900 | −4,523 | +268 |
| Supplement | 32 / 32 | +444 | −1,745 | +136 |
| Relaxed | 8 / 8 | −19 | −56 | +35 |
| Stress | 294 / 296 | +636 | −6,297 | +1,486 |
| All | 462 / 464 | +1,961 | −12,621 | +1,925 |

On 42 cubes, other-ID counts fell. They tied on 11 and rose on five. The increases were `blind_01` (+568), `blind_31` (+132), `fresh_01` (+62), `external_03` (+24) and `blind_33` (+3). Connected counts improved on 30 cubes and fell on 27, with one tie. At the individual start level, 95 had fewer other-ID hits, 26 more and 341 tied.

* A paired bootstrap of 58 cubes (20,000 draws) gave a 95% interval of −18,074 to −7,547 for wrong-sheet counts and −3,750 to +7,929 for connected hits. Counts refer to a sample of the same size. Grouping into 32 spatial bins of width 512 voxels gave −18,631 to −7,394 and −3,999 to +8,152 respectively. The modest gain in connected coverage is uncertain.
* With any one cube removed the wrong-sheet reduction ranged from 11,386 to 13,189. Connected change ranged from +586 to +2,830. Omission consistency is compatible with a wide resampling interval.
* At radius 96, wrong-sheet returns fell from 120,688 to 74,070 and connected hits rose from 2,552,661 to 2,566,646. With triangle rasterization at radius 96 the respective counts were 110,508 to 66,883 and 2,482,995 to 2,495,370. Both reuse the same forecasts.

[Per cube](evidence/cubes.csv) · [All outcomes](evidence/totals.csv) · [Intervals and omissions](evidence/differences.csv) · [Starts](evidence/starts.csv.gz) · [Individual scores](evidence/scores.csv.gz)

## Spend the same review budget

A flag means that an ordinary position disappears from the bounded trace or changes by at least four voxels along the seed normal. Each alternative rule gets exactly as many positions on each start. The quality rule prioritizes low agreement, then high spread, then low support. The edge rule prioritizes distance from the center. Labels are consulted only to check those choices.

| Rule | Sites | Other named found | Connected correct flagged | Other named per flag | Share of original wrong hits found |
|---|---:|---:|---:|---:|---:|
| Disagreement | 34,939 | 15,447 | 14,091 | 44.21% | 41.50% |
| Low quality | 34,939 | 6,892 | 18,832 | 19.73% | 18.52% |
| Outer edge | 34,939 | 6,184 | 25,005 | 17.70% | 16.61% |

Against the stronger quality control, disagreement found 8,555 more wrong hits (95% cube interval +5,592 to +11,818) and flagged 4,741 fewer connected correct sites (−7,909 to −1,904). Disagreement found more wrong hits on 44 cubes, fewer on two and tied on 12. It also flagged 2,927 unknown and 2,474 detached sites. **A flag is a request for inspection.** This retrospective simulation of review does not measure staff time or actual operator corrections. [By group](focus/flags.csv) · [Same budgets on every start](focus/corrected.csv.gz)

A reviewer still has to look for errors when the two traces agree. In 251 starts with no flags there were 8,409 wrong-sheet hits. The [single-section trial](focus/README.md) exposed missed errors in more starts than the quality comparator, but it exposed five fewer wrong sites overall. It failed the planned adoption rule.

## Why the method exists

On six earlier cubes three starts accounted for 2,627 of 2,720 wrong named hits. The most promising changes on those three reduced them to 223. Across all 53 assigned starts the chosen rule reduced wrong hits to 378 but cost 1,279 connected hits. On 16 other development cases the same rule gained 583 connected hits and reduced wrong hits by 161. All 22 cubes were treated as development. [Selection results](evidence/development.csv) · [Development review comparison](evidence/northern_reviews.csv)

In 48 artificial tests with touching, thin, cut and missing sheets, the ordinary solver placed 117,293 positions within two voxels of the target and 3,722 on its neighbor. Both the bound and the band returned 117,826 and zero. Both still returned 1,544 sites over missing material. The real-volume failures above show the limits of this artificial control. [Simulation](simulate.py) · [All simulated conditions](evidence/synthetic.csv)

## Verification history

The [method](https://github.com/sa6ag9/vesuvius-growpatch/commit/bc865db920b0db0c896684a30da94128a70a6684) and [predictions](https://github.com/sa6ag9/vesuvius-growpatch/commit/dcfaf29b868eb754d642719902a8545102f24882) were recorded before grading. The first grading job stopped at an incorrect expectation for the unknown code. We [corrected the review counter](https://github.com/sa6ag9/vesuvius-growpatch/commit/941d3773729a1cacb74a06225210ac02cfe02bb4), added an end-to-end test and restarted from the same forecasts. The second pass regenerated the exact forecast file. A later constrained-propagation replay matched all class totals and review marginals. These are internal checks on the same data.

The forecast run used 2,350.41 process CPU seconds across all four methods and all attempts, including source reads and verification. Rebuilding the forecasts during grading took 2,526.37 process CPU seconds before identity scoring. The installed paired CLI took 4.26 to 5.91 seconds of wall time per start on the one example cube. These times depend on the host and available cache. [Prediction](evidence/prediction_cpu.csv) · [Grading replay](evidence/grade_cpu.csv) · [CLI](evidence/installed.csv)

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. [Attribution and scope](../study/PROVENANCE.md). The experiments measure geometry only.
