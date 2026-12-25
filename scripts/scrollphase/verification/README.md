# Paris 4 reproducibility guide

[Study and figure](../PROGRESS.md) · [Omitted blocks](../results/reconnect/omissions.csv) · [Starting assignments](../results/reconnect/assignments.csv) · [All 65 proposed paths](../results/reconnect/two-sides/witnesses.csv)

Use `scripts/scrollphase` as the working directory for every command below. The short check uses the numeric records and one compressed predicted field. The full check regenerates those quantities from the public scan. Neither downloads a model.

## Start with the F1 result

Use a fresh Python 3.12 environment. On Linux, check the file manifest before installing.

```sh
sha256sum -c SCROLLPHASE.sha256
python -m pip install numpy scipy tifffile
python verification/paris/rejoin.py
python verification/paris/scope.py
python results/reconnect/recount.py
python verification/contacts.py
python verification/paris/dependence.py
```

**Which tiles contribute to Dice?** [scope.py](paris/scope.py) rebuilds both assignments and checks [36 rows of integer counts](paris/scope.csv). For each omission, double the one-to-one matched count and divide by the sum of reference and predicted foreground counts. Average the 18 ratios with equal weight. The original region follows shared faces from the center before exclusion. The full field includes every surviving tile. The omitted center contributes no voxels.

| Tiles scored per omission | Gap open | Connected | Improvements / ties |
| --- | ---: | ---: | ---: |
| Region, 10 or 24 tiles | 0.64065 | 0.65698 | 15 / 3 |
| Full field, 57 tiles | 0.72169 | 0.72802 | 15 / 3 |

1. [rejoin.py](paris/rejoin.py) removes the designated cube, validates the opposing neighbors, matches every surviving ID to its starting group and checks the 354 measured contact records. It runs `strand.project` with the all-tile conflict guard. It checks each resulting group against [the recorded group assignments](../results/reconnect/assignments.csv) before using the [voxel counts](../results/reconnect/drop/accounting.json) to score. The expected output is **107 joins, no new conflicts**. All 18 starting assignments had conflicts among the 57 surviving tiles, so the operator tool would withhold remapped neighbors in every case.
2. [recount.py](../results/reconnect/recount.py) computes the larger study tables from the [partitions](../results/reconnect/partitions.json.zlib) and counts. One-to-one instance Dice, pair scores and conflict counts cover only surviving tiles in the face-connected region that contained the center before removal. Select `nondev / opposed` in [summary.csv](../results/reconnect/strand/summary.csv). The two main rows are `missing` and `connected26`. The separately named `open` row is a different method.
3. [contacts.py](contacts.py) labels 26-connected components in the [predicted field](paths/external_08-x.xz) and compares their sizes and both seam counts with the recorded measurements. This file contains predictions and two automatically segmented contact faces. It contains no reference masks or CT.
4. [dependence.py](paris/dependence.py) recomputes the [leave-one-omission-out and regional results](paris/dependence.json). The pooled F1 gain after dropping any one omission ranges from 0.5671 to 0.6148. The two regions contribute four omissions with 10 surviving tiles each and 14 omissions with 24 surviving tiles each. Voxels, pairs and neighboring omissions are correlated. This range measures sensitivity to one omission. Statistical uncertainty across scrolls remains unknown.

### Count pairs without enumerating them

The [omission list](../results/reconnect/omissions.csv) gives the low and high neighbors for each axis. `blind_26` and `blind_36` each contribute both X and Y. All other centers contribute one axis. XYZ denotes the zero-based low corner. Arrays use ZYX. Each [assignment](../results/reconnect/assignments.csv) is keyed by omitted case, surviving block and local ID. Zero in a local or reference image means background. **Group 0 is a valid predicted group.** Group numbers are scoped to one omission.

On each side accumulate voxel counts by positive reference ID, by predicted group for positive local labels, and by their joint key where both labels exist. For each key multiply the left count by the right count. Sum products across keys, axes and omissions to obtain reference pairs R, predicted pairs P and correct pairs T. Pooled F1 is `2T / (R + P)`. Five omissions have no positive pairs on either side of the score. They contribute zero to each total, and their individual F1 is undefined.

| Method | R | P | T | Pooled F1 |
| --- | ---: | ---: | ---: | ---: |
| Missing | 18,149,441,369,273 | 794,994,161,227 | 487,738,085,079 | 0.051491435 |
| Connected 26 | 18,149,441,369,273 | 15,145,629,049,088 | 10,555,751,824,348 | 0.634072954 |

For `external_08` alone the reference count is 150,003,625,123. The connected run predicts 142,109,695,764 pairs, of which 125,189,778,820 are correct. Both predicted and correct counts start at zero. The missed center contributes no voxels to this metric.

## Install for the full replay

The native extension needs Python headers and a C++17 compiler. Use Linux with GCC and a 64-bit Python. Install DejaVu Sans regular and bold to draw the section labels. Plot rendering can differ across font and Pillow versions. Coordinates, array hashes and overlap counts are checked independently of rendering.

```sh
python -m pip install . requests pillow
python -m unittest discover -s tests -v
python verification/contacts.py --exact
v=verification/paris
out=$(mktemp -d)
python "$v/tomography.py" --check
```

The last command checks the plan offline. For a simulated trial, also run the following.

```sh
python examples/three_blocks.py "$out/synthetic"
python -m scrollphase.reconnect propose "$out/synthetic/study.json" "$out/result"
python -m scrollphase.reconnect check "$out/synthetic/study.json" "$out/result"
```

## One real example

[Archive and attribution](../PROGRESS.md#data-and-attribution) · [58 source blocks](paris/registered.json) · [Center chunks](paris/centers.json) · [Neighbor CT and label hashes](paris/sides.json) · [Path and assignment index](paths/index.json)

Commands with `--fetch` retrieve public data from the [Paris 4 archive](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/). Read the [source terms](https://dl.ash2txt.org/LICENSE.txt) before retrieving any data. Keep the same shell and output directory for the rest of this guide.

```sh
python "$v/tomography.py" "$out/runs" --only external_08-x --fields "$out/paths" --fetch
python "$v/truth.py" "$out/refs" --only external_08 --fetch
python "$v/section.py" "$out/images" --fetch
```

The first command estimates the center from 54 keV, 7.91 µm CT and fits each side independently. The second uses the included predicted field to check the central reference table. The third regenerates the [comparison](../results/reconnect/images/comparison.png) using the [registered arrays and display metadata](paris/examples.json). Each cube has 256 voxels on each axis.

| Position | Block | XYZ origin | Role for path 7 |
| --- | --- | --- | --- |
| Left | external_02 | 3280, 4560, 10192 | Local ID 10, 2,547 contacts |
| Gap | external_08 | 3536, 4560, 10192 | Rank 9, component 1 |
| Right | blind_14 | 3792, 4560, 10192 | Local ID 2, 625 contacts |

This two-neighbor test starts from separately numbered sides. The 18-omission benchmark starts with all surviving groups. Keep their assignments separate. In the two-neighbor run, paths 7, 8, 9 and 11 collectively match 2,215,092 of 2,223,534 proposed center voxels. For path 7, end-only matching selects reference 351. The center mask is reserved for scoring.

For visibility, the program finds the XY planes where an 8-connected piece of path 7 meets both interfaces. Local Z values 112, 201, 202 and 203 qualify. Maximizing the smaller seam count gives Z 201, with 15 contacts per end. The original opening view at Z 67 has 10 on the left and none on the right. All comparison rows use the same display filter, a Gaussian with σ 0.65 pixels, intensity window 12–227 and exponent 0.85. Measurements use the original labels. The full 3D contact count includes every Z plane.

## Rebuild the field and reference counts

Allow several GB of transfer for all stages. The first command starts from 58 historical CT volumes, regenerates automatic labels, projects the 52 interfaces, drops every incident interface at each omission and reconstructs four assignments per surviving ID. It checks the field contacts and compares the complete [field record](paris/field.json).

```sh
python "$v/field.py" "$out/field.json" --fetch --reference "$v/field.json"
python "$v/tomography.py" "$out/runs" --fields "$out/paths" --fetch --resume
python verification/contacts.py --exact --fields "$out/paths"
python "$v/truth.py" "$out/refs" --fields "$out/paths" --fetch --resume --reference "$v/annotations.json"
```

- The 20 isolated runs rebuild 29 distinct neighbors and 18 centers from 339 registered level-zero chunks, then check the [output digests](paris/replay.json). The contact check walks all 65 paths and counts 130 contacts, including the failures. The 58 reference volumes contribute 973,078,528 voxel positions to the [annotation checks](paris/annotations.json).
- `--resume` reuses earlier case receipts. Use a fresh `out` for a complete new run. Two historical CT headers, `blind_33` and `external_09`, lack an origin. Their registered coordinates come from the archive filenames and their matching reference files. All 18 omitted locations also have an alignment check against standardized CT at 27 offsets.
- If a source digest differs, investigate the archive version before interpreting the result. The benchmark is restricted to these registered data. A high pair score can coexist with undercoverage or a wrong-sheet continuation. Inspect the [failure cases](../PROGRESS.md#where-the-method-fails) before applying a join.
