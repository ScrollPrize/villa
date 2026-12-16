# Sign solve on a z range, fold-weighted crossings

`vc_fiber_sign` (local/build-vc/bin) on v3 pass 1 `classes.vcobj` (fibres, detected crossings, H/V classification)
with `classification: "run"`, `fixed_keep` (the reference stage's selection), `region` (z 18500-19500, full x/y)
and `consensus_output` (sign consensus per 256-voxel cell, minimum 1 crossing). Options: see the header of
`volume-cartographer/apps/src/vc_fiber_sign.cpp`.

| config | fold weighting | out |
|---|---|---|
| `z18500.json` | none (128-voxel cells, min 3 crossings) | `z18500_*`, `vis/z18500_*` |
| `z18500_c256.json` | none: the baseline | `z18500_c256_*`, `vis/z18500_c256_*` |
| `z18500_fold_d<k>.json` | weight x (1 - p), p = the largest fold probability (`fold` channel of `/data/shared/hendrik/PHercParis4-folds-2026-12-15/folds.zarr`) along the crossing's connector, the channel max-dilated by k = 0, 1, 2 cells of 32 voxels | `z18500_fold_d<k>_*`, `vis/z18500_fold_d<k>_*` |

Run: `../../../build-vc/bin/vc_fiber_sign <config>` (about 200 s, of which about 180 s is the whole-graph read).
Render (drawing only): `$PY render.py vis/<run>_cells.tsv vis/<run> 19000 3 256 [vis/z18500_c256_cells.tsv]`:
`vis/<run>_z19000.tif` (GIMP layers ct | fold | arrows) and `.jpg`; arrows white = the cell agrees, red =
contradiction (minority sign > 20 % of the weight), yellow = reversed against the baseline.

Results (74,640 fibres, 382,146 crossings; cells: 20,819 of 256 voxels):

| run | crossings with p >= 0.5 | mean factor | fibres flipped vs baseline | cells reversed | contradiction cells |
|---|---|---|---|---|---|
| baseline | - | 1 | - | - | 1.37 % |
| dilate 0 | 3.6 % | 0.92 | 1.14 % | 1.37 % | 1.23 % |
| dilate 1 | 10.9 % | 0.84 | 1.11 % | 1.31 % | 1.12 % |
| dilate 2 | 19.4 % | 0.76 | 1.11 % | 1.31 % | 1.23 % |

Next: an independent score (winding-solve contradictions on the same crossings and baseline weights) to tune
the dilation and the falloff.
