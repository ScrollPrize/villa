# Reconnecting sheet labels through a missing block

**Scrollphase 0.5.0   ·   Vesuvius Challenge Progress Prize**

A block of missing segmentation can split one papyrus sheet into two labels even when the original X-ray data are intact. Scrollphase reconstructs the material inside a single gap and exports the connected voxels that support each proposed continuation. On 18 opposed omissions from PHerc. Paris 4, pooled opposite-side pair F1 increased from 0.0515 with the gap left open to 0.6341 with the connected method. Mean regional instance Dice rose from 0.6407 to 0.6570.

## What the operator gets

The input is the CT for the missing block plus labeled neighbors on at least two faces. The tool can preserve supplied groups across a wider measured field. Each volume is an attached, axis-aligned NRRD in the same XYZ voxel coordinate system. Files may have raw or gzip payloads with 8-bit or 16-bit values. The missing volume contains CT, and positive numbers in the neighboring label volumes identify instances. Matching numerical labels across two independently numbered volumes need no special meaning.

The program estimates local surface order from the gap CT and finds connected components. The default requires a 26-connected component with a measured contact at both ends. A matched end must have a strict majority on one component and at least 24 contact voxels there. A consistency check prevents incompatible local IDs from being merged. If the supplied groups already contain conflicts, the tool withholds remapped tile files and reports the conflict.

A proposed path has a volume, two measured contacts, a label assignment and a record of how it was chosen. Operators can load `continuations.nrrd` alongside the remapped neighbors on the original scan. Zero means unassigned. The full local estimate is separately stored in `local-ranks.nrrd`. All input files remain unchanged. A command-line check repeats estimation, matching, conflict checks and export.

## Evidence from real CT

We removed one previously labeled 256 × 256 × 256 block at a time from a historical field at 7.91 µm, about 2.025 mm on a side. From 74 cubes, 58 were outside the 16 used for regional calibration. Eighteen of the 58 had opposite neighbors. For these omissions we removed incident links, retained the other assignments, and recomputed the missing block from CT alone. The test used no center labels, manual seeds or ink reader outputs in the proposal.

We defined each region by following shared tile faces from the center block before removing it. The [per-omission table](results/reconnect/strand/metrics.csv) scores one-to-one instance Dice, voxel pairs and conflicts only on the surviving tiles in that region. In four cases the region included 10 of the 57 surviving tiles. In the other 14 it included 24. Remote pairs span tiles that do not share a face.

**Correction to the original Dice description.** The 0.64065 and 0.65698 scores in the submission measure the region around each gap. We repeated the same one-to-one assignment over all 57 surviving tiles. Mean full-field Dice rose from **0.72169 to 0.72802**. Both comparisons improved in 15 cases and tied in three. The [36 rows of integer counts](verification/paris/scope.csv) and [replay](verification/paris/scope.py) cover both definitions. Pooled opposite-side F1 uses the opposing neighbors in either case and stays at 0.05149 and 0.63407.

The export guard checks all 57 surviving tiles. All 18 starting assignments had 5–11 conflicts somewhere in the field, so the operator tool would withhold remapped tiles in every case. The connected method added no conflicts. Proposed paths and the mapping remain available for inspection.

| Method | Mean regional Dice | Mean remote pair F1 | Pooled opposite pair F1 |
| --- | ---: | ---: | ---: |
| Leave open | 0.6407 | 0.4109 | 0.0515 |
| Straight match | 0.6396 | 0.3966 | 0.0731 |
| End-plane fit | 0.6407 | 0.4109 | 0.0540 |
| Rotate gap prediction by 180° | 0.6429 | 0.4138 | 0.2565 |
| Connected continuation | 0.6570 | 0.4482 | 0.6341 |
| Same rank, including disconnected pieces | 0.6585 | 0.4550 | 0.6548 |
| Original predicted links reinserted | 0.6631 | 0.4628 | 0.6852 |

The default connected method improved regional instance Dice in 15 cases and tied in three. The more permissive rank rule scores slightly higher but can join disconnected islands. We chose the connected method so a reviewer can follow the actual intervening component. Connectivity cannot exclude a switch onto an adjacent ply.

Opposite-side pair F1 counts pairs of surviving voxels on opposite sides that share the same positive identity. The pooled result weights large overlaps more heavily. Five omissions lacked any positive reference pairs across the gap and received no positive predicted pairs. Their per-case F1 is undefined. Across the remaining 13, mean opposing F1 increased from 0.0562 to 0.5483. Those outcomes describe identities in the surviving volumes.

## Checking the proposed voxels themselves

A separate two-neighbor exercise used 20 opposing pairs from the same study. The command saw independent IDs on the two sides. All path proposals were fixed before measuring the gap interiors. A separate traversal reached every voxel in each path from its contact and reproduced both contact counts.

- Eleven pairs yielded 65 components. In 62, the most frequent positive reference identity agreed at both ends and in the missing cube.
- Assigning identities from the two ends alone, 25,803,983 of 30,060,851 proposed gap voxels matched the reference. Precision was 85.84%. Recall was 25.17% against all labeled center voxels, including sheets that never span both sides. Fixed-identity Dice was 0.3892.
- Nine pairs yielded no path. Seven had no shared reference identity. The other two were misses. The difficult example had 54.70% voxel precision. The review should retain that failure.

The work targets a local interruption. We tested a larger extension across a 252-cube field and rejected it when identity Dice fell from 0.82085 to 0.77224. These are overlapping, exploratory omissions from a single historical scan. The results do not establish generalization across scrolls or an improvement in ink reading.

## Inspect the evidence

**PHerc. Paris 4, `external_08-x`, path 7.** Each row uses the same XY plane at global Z 10,393. The proposed connection crosses the 256-voxel gap between ID 10 in `external_02` and ID 2 in `blind_14`. The neighboring blocks determined which identity to score. We held the center labels out of the prediction.

![Same registered CT section shown alone, with the gap open, with the proposed path, with reference labels and with overlap errors](results/reconnect/images/comparison.png)

Open one panel at a time · [CT](results/reconnect/images/ct.png) · [Open gap](results/reconnect/images/before.png) · [Continuation](results/reconnect/images/path.png) · [Reference labels](results/reconnect/images/reference.png) · [Overlap](results/reconnect/images/score.png)

| Measurement for path 7 | Display plane | Full volume |
| --- | ---: | ---: |
| Contact voxels, left / right | 15 / 15 | 2,547 / 625 |
| Proposed center voxels | 3,304 | 782,273 |
| Matching reference 351 | 3,304 | 780,588 |
| All center voxels of reference 351 | 4,249 | 1,067,869 |

Volume precision was **99.78%** and recall **73.10%** for this path. There were 1,685 incorrect proposed voxels. The plane shows one especially clear crossing. We selected this case using the earlier field result. To display both contacts, we searched the predicted path alone for a connected crossing in a single XY plane and maximized the smaller seam count. The [original opening plane](results/reconnect/images/opening.png) also shows why checking a single slice can miss a contact. These panels were regenerated from the registered volumes. [Recreate the views and count contacts](verification/README.md#one-real-example).

The full field has 871 surviving IDs for this omission. The opposite-side F1 was 0 with the center missing and 0.8571 after reconnection. That measure concerns pairs in the two surviving neighbors. The path precision above measures proposed voxels **inside** the missing center. The pooled result at the top uses all 18 omissions.

### Where the method fails

- In `blind_21-y`, both proposed paths change their most frequent reference identity between ends. Path 11 runs from 137 to 140. Path 14 runs from 36 to 37. Opposing pair F1 was 0.0087. Withhold these connections.
- In `blind_01-x`, there is no proposed crossing or shared reference. A blank F1 entry for this case means no positive pair on either side of the comparison.

The [65 paths](results/reconnect/two-sides/witnesses.csv) have 62 matching modes and 61 strict majorities across the three blocks. A mode test allows two predictions to favor the same reference ID. The one-to-one assignment is stricter. For example, `blind_02-y` paths 15 and 14 both favor ID 36, but only 14 receives that identity. The voxel precision calculation counts path 15 against the proposal.

## Reproduce the F1 improvement

From `scripts/scrollphase`, start with the [20 opposed axes at 18 omissions](results/reconnect/omissions.csv), the [15,623 starting and resulting assignments](results/reconnect/assignments.csv) and the [measured contacts](verification/paris/contacts.json). After installing the dependencies, these checks run offline.

```sh
sha256sum -c SCROLLPHASE.sha256
python -m pip install numpy scipy tifffile
python verification/paris/rejoin.py
python verification/paris/scope.py
python results/reconnect/recount.py
python verification/contacts.py
```

The first check reruns the guarded joins from the surviving assignments, then scores the resulting IDs. It must reproduce 107 joins without introducing new conflicts. The separate recount checks all 975 regional rows, 78 summaries and 20 two-neighbor cases. The last check traverses all four paths in the displayed example and measures their contacts.

[Full replay instructions](verification/README.md) cover rebuilding the assignments from public CT and recomputing the contingency tables from the reference volumes. See the [operator guide](reconnect.md) for real inputs and the [synthetic example](examples/three_blocks.py) for a small local trial.

## Read the tables

Use the [summary](results/reconnect/strand/summary.csv) rows with `dataset=nondev` and `category=opposed`. The other cohort includes calibration data. Some trials contribute to multiple summary groups. The key for the main table, in order, is `missing`, `straight`, `plane`, `turned`, `connected26`, `ct` and `intact`. The `open` method is a separate comparison. See [all per-omission results](results/reconnect/strand/metrics.csv) and [all two-neighbor cases](results/reconnect/two-sides/pairs.csv).

## Data and attribution

The CT and reference masks come from the [PHerc. Paris 4 archive](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/). Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset, © EduceLab / The University of Kentucky. See the [data terms](https://dl.ash2txt.org/LICENSE.txt). The software license covers the software. All third-party data retain their own terms.

Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
