# Reconnecting sheet labels through a missing block

**Scrollphase 0.5.0   ·   Vesuvius Challenge Progress Prize**

A block of missing segmentation can split one papyrus sheet into two labels even when the original X-ray data are intact. Scrollphase reconstructs the material inside a single gap and exports the connected voxels that support each proposed continuation. On 18 opposed omissions from PHerc. Paris 4, pooled opposite-side pair F1 increased from 0.0515 with the gap left open to 0.6341 with the connected method. Mean surviving-field instance Dice rose from 0.6407 to 0.6570.

## What the operator gets

The input is the CT for the missing block plus labeled neighbors on at least two faces. The tool can preserve supplied groups across a wider measured field. Each volume is an attached, axis-aligned NRRD in the same XYZ voxel coordinate system. Files may have raw or gzip payloads with 8-bit or 16-bit values. The missing volume contains CT, and positive numbers in the neighboring label volumes identify instances. Matching numerical labels across two independently numbered volumes need no special meaning.

The program estimates local surface order from the gap CT and finds connected components. The default requires a 26-connected component with a measured contact at both ends. A matched end must have a strict majority on one component and at least 24 contact voxels there. A consistency check prevents incompatible local IDs from being merged. If the supplied groups already contain conflicts, the tool withholds remapped tile files and reports the conflict.

A proposed path has a volume, two measured contacts, a label assignment and a record of how it was chosen. Operators can load `continuations.nrrd` alongside the remapped neighbors on the original scan. Zero means unassigned. The full local estimate is separately stored in `local-ranks.nrrd`. All input files remain unchanged. A command-line check repeats estimation, matching, conflict checks and export.

## Evidence from real CT

We removed one previously labeled 256 × 256 × 256 block at a time from a historical field at 7.91 µm, about 2.025 mm on a side. From 74 cubes, 58 were outside the 16 used for regional calibration. Eighteen of the 58 had opposite neighbors. For these omissions we removed incident links, retained the other assignments, and recomputed the missing block from CT alone. The test used no center labels, manual seeds or ink reader outputs in the proposal.

| Method | Mean instance Dice | Mean remote pair F1 | Pooled opposite pair F1 |
| --- | ---: | ---: | ---: |
| Leave open | 0.6407 | 0.4109 | 0.0515 |
| Straight match | 0.6396 | 0.3966 | 0.0731 |
| End-plane fit | 0.6407 | 0.4109 | 0.0540 |
| Rotate gap prediction by 180° | 0.6429 | 0.4138 | 0.2565 |
| Connected continuation | 0.6570 | 0.4482 | 0.6341 |
| Same rank, including disconnected pieces | 0.6585 | 0.4550 | 0.6548 |
| Original predicted links reinserted | 0.6631 | 0.4628 | 0.6852 |

The default connected method improved whole-field identity Dice in 15 cases and tied in three. The more permissive rank rule scores slightly higher but can join disconnected islands. We chose the connected method so a reviewer can follow the actual intervening component. Connectivity cannot exclude a switch onto an adjacent ply.

Opposite-side pair F1 counts pairs of surviving voxels on opposite sides that share the same positive identity. The pooled result weights large overlaps more heavily. Five omissions lacked any positive reference pairs across the gap and received no positive predicted pairs. Their per-case F1 is undefined. Across the remaining 13, mean opposing F1 increased from 0.0562 to 0.5483. Those outcomes describe identities in the surviving volumes.

## Checking the proposed voxels themselves

A separate two-neighbor exercise used 20 opposing pairs from the same study. The command saw independent IDs on the two sides. All path proposals were fixed before measuring the gap interiors. A separate traversal reached every voxel in each path from its contact and reproduced both contact counts.

- Eleven pairs yielded 65 components. In 62, the most frequent positive reference identity agreed at both ends and in the missing cube.
- Assigning identities from the two ends alone, 25,803,983 of 30,060,851 proposed gap voxels matched the reference. Precision was 85.84%. Recall was 25.17% against all labeled center voxels, including sheets that never span both sides. Fixed-identity Dice was 0.3892.
- Nine pairs yielded no path. Seven had no shared reference identity. The other two were misses. The difficult example had 54.70% voxel precision. The review should retain that failure.

The work targets a local interruption. We tested a larger extension across a 252-cube field and rejected it when identity Dice fell from 0.82085 to 0.77224. These are overlapping, exploratory omissions from a single historical scan. The results do not establish generalization across scrolls or an improvement in ink reading.


## Inspect the evidence

Start with [the original CT](results/reconnect/images/ct.png), [the two disconnected sides](results/reconnect/images/before.png), [one proposed path](results/reconnect/images/path.png) and [the reference check](results/reconnect/images/score.png). These are captures from the study viewer on one real case. The installed tool exports NRRD data for a volume viewer.

![The cyan path follows a layer across a masked block, with both neighbors visible](results/reconnect/images/path.png)

- In `external_08-x`, path 7 touches 2,547 voxels on left ID 10 and 625 on right ID 2. The end-only assignment picked reference ID 351. Inside, 780,588 of the 782,273 proposed voxels matched it. We selected this example using the earlier field metric before scoring the interior.
- In `blind_21-y`, both proposed paths change their most frequent reference identity between ends. Path 11 runs from 137 to 140. Path 14 runs from 36 to 37. Opposing pair F1 was 0.0087. Withhold these connections.
- In `blind_01-x`, there is no proposed crossing or shared reference. A blank F1 entry for this case means no positive pair on either side of the comparison.

The [65 paths](results/reconnect/two-sides/witnesses.csv) have 62 matching modes and 61 strict majorities across the three blocks. A mode test allows two predictions to favor the same reference ID. The one-to-one assignment is stricter. For example, `blind_02-y` paths 15 and 14 both favor ID 36, but only 14 receives that identity. The voxel precision calculation counts path 15 against the proposal.

## Build, run and recount

From the repository root in a fresh Python 3.12 environment with Python headers and a C++17 compiler, run these commands. No network or CT download is needed after installation. The executable example uses a simulated three-block field. The separate recount uses the measured partitions and contingency tables from the historical field.

```sh
sha256sum -c SCROLLPHASE.sha256
python -m pip install ./ordered-surfaces
python -m unittest discover -s ordered-surfaces/tests -v
out=$(mktemp -d)
python ordered-surfaces/examples/three_blocks.py "$out/synthetic"
python -m scrollphase.reconnect propose "$out/synthetic/study.json" "$out/result"
python -m scrollphase.reconnect check "$out/synthetic/study.json" "$out/result"
python ordered-surfaces/results/reconnect/recount.py
```

[Instructions for real inputs](reconnect.md) describe geometry, conflicts and what each output means. The installed suite has 113 tests. The [independent recount](results/reconnect/recount.py) checks all 975 whole-field rows, 78 summaries, 20 two-neighbor tests and the path totals. It reconstructs matched labels and pair counts from frozen assignments. The recount does not rerun segmentation on the raw scan or independently establish each component's connectivity.

## Read the tables

Use the [summary](results/reconnect/strand/summary.csv) rows with `dataset=nondev` and `category=opposed`. The other cohort includes calibration data. Some trials contribute to multiple summary groups. The key for the main table, in order, is `missing`, `straight`, `plane`, `turned`, `connected26`, `ct` and `intact`. The `open` method is a separate comparison. See [all per-omission results](results/reconnect/strand/metrics.csv) and [all two-neighbor cases](results/reconnect/two-sides/pairs.csv).

**Source.** The CT and reference volumes come from the [Vesuvius Challenge PHerc. Paris 4 archive](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/). The research data and derivative views retain the source providers' terms.
