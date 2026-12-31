# One inspection per start

**Keep the disagreement map. Do not adopt the single-section shortcut.** The new check exposed an unflagged mistake on 67 starts versus 53 for the corrected quality ranking. Its rows covered only 482 wrong sites versus 487, missing the second part of the decision rule. This check was prompted by historical results. We did not retune it.

[Review plan](PLAN.md) · [Paired changes](paired.csv) · [Row and point totals](inspection.csv) · [Updated flags](flags.csv) · [All 462 records](actions.csv.gz)

## Correcting the comparison

The [original plan](../PLAN.md) called for low agreement first and, on ties, high spread and then **low support**. The [first implementation](../experiment.py) negated support and so prioritized high support on that final tie. Its test used constant support and missed the sign. We retained the historical implementation, its [original counts](../evidence/flags.csv) and the earlier [unrelated class correction](../GRADING.md). Use the [new replay](replay.py) and [these counts](corrected.csv.gz) for the planned control. The earlier development quality values are historical and never enter the claim.

Every one of 464 forecasts matched before scoring, including two starts without a seed. We repeated the original class totals and all three historical flag counts per scored start using a separate component traversal. We changed only the last support key in the quality ranking and compared NumPy's order with a second implementation using a literal sort. In eleven starts, 46 positions left the quality set and 46 replaced them. Wrong-sheet hits found by quality rose from 6,889 to **6,892**. Connected correct sites marked were unchanged at 18,832. The original disagreement and outer controls, geometry and all manual labels stayed fixed. See [differences](differences.csv) and [per-cube counts](cases.csv). A test now distinguishes equal agreement and spread with unequal support.

## What agreement missed

Among 462 assigned starts, 203 had at least one ordinary wrong-sheet return. The map flagged at least one vertex at 211 starts. Its flags included an actual wrong-sheet return on 97 starts. That leaves 114 starts where none of its flags landed on a wrong sheet. In the 251 starts without flags, 66 contained 8,409 wrong hits. The 2.55% figure measures vertices and cannot be used as an estimate of time saved.

To find errors outside the original flags, we measured whether the proposed papyrus surface passes through a large intensity change on the way back to the seed. For each edge we projected raw CT gradients along it. At each vertex we found the path whose largest such projection was smallest. A step into another layer can leave a high cost across an otherwise smooth area. The [implementation](paths.py) uses the same source scan as the original methods. Its gradients are a different measurement of that scan.

With every original flag excluded, 21,774 wrong-sheet sites remained on 190 starts. Each rule selected one chart row per start by voting among its top 32 sites. We counted every eligible position in that row. The rows differ in length. A start counts once if the row contains at least one wrong ID. The new-start column counts only starts in which the original flags exposed zero wrong sites.

| Row choice | Positions reviewed | Wrong sites | Starts reached / 190 | New starts | Quiet starts reached / 66 |
|---|---:|---:|---:|---:|---:|
| CT path | 20,508 | 482 | 67 | 33 | 20 |
| Low quality | 21,775 | 487 | 53 | 27 | 15 |
| Outer edge | 21,384 | 296 | 32 | 16 | 11 |

Against quality, the difference of +14 starts has a paired 95% interval of +1 to +27. For the −5 wrong sites the interval is −151 to +138, resampling 58 cubes 20,000 times. Physical overlap and the use of one roll limit generalization. A location with an error on the screen does not establish that the operator would identify it.

In the secondary equal-vertex comparison each method used 14,754 positions, up to 32 on each start. Path found 785 wrong sites, quality 297 and outer 473. They also selected 8,716, 7,289 and 12,957 connected correct sites. Scores for this second question cannot substitute for the failed primary decision. The inspection shortcut is research code only. The installed software and the viewer have not changed.

## Reproduction in the private archive

These checks require the original `order/focus/FIXED.sha256`, study roster and grading records, absent from villa. See the [local checks](../../REPRODUCE.md) for the supported commands.

The [plan and initial implementation](https://github.com/sa6ag9/vesuvius-growpatch/commit/b94dd357c2e4879787f36a53d094165cd33a537b) preceded the repeat study. An [indexing error](RESTART.md) stopped the first invocation before the first cube was scheduled. The [fixed runner](https://github.com/sa6ag9/vesuvius-growpatch/commit/901af8cfc470a6b85994a4ff4916923830fa63cb) preceded scoring. No weights, selections or thresholds were revised after the run.

The first command checks the counts and the 12 input digests without downloading data. It prints `Corrected review criterion True` and `One section criterion False`. From `retrace/` run the remaining commands in the [study environment](../REPLAY.md) using fresh external storage and the original data permissions. Keep all downloads and proposals local.

```sh
set -e
python3 -B -m order.focus.audit
python -B -m unittest order.focus.tests
python -B -m order.focus.replay "$RUN/focus" --cache "$CACHE" --download --jobs 4
cmp "$RUN/focus/actions.csv.gz" order/focus/actions.csv.gz
cmp "$RUN/focus/corrected.csv.gz" order/focus/corrected.csv.gz
python3 -B -m order.focus.audit --source "$RUN/focus"
```

The historical program `order.tally` intentionally reports the original control. Run this supplement as well. Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. [Source and access terms](../../study/PROVENANCE.md).
