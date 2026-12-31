# Following a hand trace on P.Herc. 332

**The frozen comparison passed its planned checks.** Across 5,100 requested positions, the bounded proposal reached 2,272 within three voxels of the hand trace (44.55%). Ordinary Retrace reached 2,170 (42.55%). The gain was 102 positions, or **2.00 percentage points**. A single line accounted for 47 of the gain. The simplest band constraint recovered almost as many positions as the full bound.

[Plan](PLAN.md) · [Forecast receipts](forecasts.jsonl) · [All counts](outcomes.csv) · [Matched changes](changes.csv) · [Offline check](audit.py) · [Paris 4 comparison](../RESULTS.md)

## What the operator received

We used all 51 hand traces from the [P.Herc. 332 spiral study](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md). We used the masked CT acquisition 20251211183505 at level 2 (9.596 µm), a different acquisition of a scroll already studied with [Span](../../WIDE.md). Each of two starting locations per trace supplied a point and directions from a chord extending six voxels each way. All surface proposals were fixed before the evaluation points were passed to the sampler. The 50 required positions per start lie 16 to 64 voxels along the trace in both directions. We retained failed attempts and missing samples.

For every held position we projected the reference location onto the known local chart and measured the Euclidean distance from that chart's prediction. This tests local continuation from a known point and direction at a supplied in-plane location. The two starts on one line share its geometry. Adjacent lines can also be related. This is a separate benchmark from spiral fitting, dense sheet-ID evaluation and text recovery.

## What changed

The near threshold is inclusive at 3 voxels (28.788 µm). Far means over 7 voxels. Each row sums to 5,100 across near, middle, far and missing. The last column counts a subset of far returns that land near a different portion of the same polyline over 512 arc voxels from the start. Those are possible winding switches. The trace provides no complete sheet-ID labels.

| Method | Near | Middle | Far | Missing | Far / returned | Near a remote part |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary Retrace | 2,170 | 1,049 | 753 | 1,128 | 18.96% | 181 |
| Bounded | 2,272 | 1,081 | 726 | 1,021 | 17.80% | 146 |
| Band alone | 2,266 | 1,083 | 725 | 1,026 | 17.80% | 145 |
| Re-entry | 1,854 | 788 | 533 | 1,925 | 16.79% | 120 |
| Tangent plane | 1,858 | 1,494 | 1,748 | 0 | 34.27% | 296 |

| Ordinary → bounded | Missing | Near | Middle | Far |
|---|---:|---:|---:|---:|
| Missing | 990 | **71** | 24 | 43 |
| Near | 2 | 2,153 | 7 | 8 |
| Middle | 10 | **5** | 1,033 | 1 |
| Far | 19 | **43** | 17 | 674 |

Of 119 newly near results, 71 filled holes and 48 corrected inaccurate returns. Seventeen formerly near results left that class. The same expansion also created 43 far returns at previously empty sites. Counting only the improved locations would hide this cost.

At 18 starts at least one of the four CT operators could not produce a chart. Ordinary Retrace had 14 such starts and the bound had 13. On the 88 starts where both produced a chart, near yield increased by 55. The remaining 47 came from the recovered start on line 3. This breakdown is retrospective. Line 34 lost eight near positions. In all, 13 lines improved, 35 tied and three lost near positions. Relative to the band, the bound improved two lines, lost one and tied 48. Its edge of six near positions over the band is too small to recommend the extra complexity on this evidence.

## Prespecified decision

| Group | Near, ordinary → bounded | Far, ordinary → bounded | Missing, ordinary → bounded | Passed |
|---|---:|---:|---:|:---:|
| Earlier starts | 1,089 → 1,135 | 410 → 390 | 581 → 539 | Yes |
| Later starts | 1,081 → 1,137 | 343 → 336 | 547 → 482 | Yes |
| All | 2,170 → 2,272 | 753 → 726 | 1,128 → 1,021 | Yes |

The rule required no loss in near yield, strictly fewer far results and no increase in the fraction of returned positions that were far. It held in both groups, overall and when omitting each of 51 entire lines in turn. Among 20,000 paired resamples of lines, the central 95% interval for the near change was +17 to +220 sites. For the far change it was −107 to +52. A reduction in the far count remains uncertain, despite the observed improvement. Neither interval represents performance across new scrolls.

## Verify and replay in the private archive

Both the audit and CT replay require the original `order/lines/FIXED.sha256` manifest, absent from villa. The [local tests](../../REPRODUCE.md) exercise the line protocol without that archive.

The [plan and implementation](https://github.com/sa6ag9/vesuvius-growpatch/commit/7739e8e738324ef39411eea60c00e27e8ff41cf6) preceded the first solver run. The [prediction record](https://github.com/sa6ag9/vesuvius-growpatch/commit/469748e76b9e781b25d8667a9e03988c54b37683) preceded distance scoring. Its SHA-256 is `00f7039f05e8020d5982250fe9c6297f891a723db52fffe537aa888d060eb20c`. Run from `retrace/`. The offline check uses the standard library and the archived tables. It does not recompute the CT predictions.

```sh
sha256sum -c order/lines/FIXED.sha256
python3 order/lines/audit.py
```

For a fresh source replay, follow the [environment and wheel setup](../REPLAY.md). Point `RUN` outside the checkout. The code streams 128³ uncompressed byte blocks, checking 678 distinct CT addresses across 102 local crops and verifying the original metadata. Repeated reads are possible. Allow several GB of network transfer for traces and intensity. Keep the downloaded samples and local proposals private.

```sh
set -e
python -m order.lines.trial "$RUN/pred332" --workers 4 --download
cmp "$RUN/pred332/forecasts.jsonl" order/lines/forecasts.jsonl
python -m order.lines.grade "$RUN/pred332" "$RUN/count332" --workers 4 --download
cmp "$RUN/count332/outcomes.csv" order/lines/outcomes.csv
cmp "$RUN/count332/changes.csv" order/lines/changes.csv
python order/lines/audit.py --folder "$RUN/count332"
```

For a short replay, add `--only 3` to both module commands and inspect their rows separately. Skip full-file comparisons and the full-roster audit for a partial run. The grader requires exact agreement with the stored per-line receipts, including CT hashes and sampled outputs. It fetches the hand trace again. Public source availability and rights remain with the archive.

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. We thank the authors of the spiral data and the contributors who traced the papyrus. [Source terms](../../study/PROVENANCE.md)
