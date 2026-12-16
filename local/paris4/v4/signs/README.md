# Sign solve on a z range, fold-weighted crossings

The production GPU sign stage (`vesuvius.wgraph sign`) on v3 pass 1 `classes.vcobj` (fibres, detected crossings,
H/V classification) with the pass 1 sign settings plus `region` (z 18500-19500, all of x/y) and the consensus view
(256-voxel cells, minimum 1 crossing). Options: vesuvius/docs/wgraph.md, "Sign stage: region, fold weighting,
consensus view".

| config | fold weighting | out |
|---|---|---|
| `z18500_gpu_c256.json` | none: the baseline | `z18500_gpu_c256.vcobj`, `vis/z18500_gpu_c256_*` |
| `z18500_gpu_fold_d1.json` | weight x (1 - p), p = the largest fold probability (`fold` channel of `/data/shared/hendrik/PHercParis4-folds-2026-12-15/folds.zarr`) along the crossing's connector, max-dilated by 1 cell of 32 voxels | `z18500_gpu_fold_d1.vcobj`, `vis/z18500_gpu_fold_d1_*` |

Run: `. ../../../env.sh; $PY -m vesuvius.wgraph sign <config> -i ../../v3/pass1/classes.vcobj -o <out>.vcobj`
(about 210 s: the whole-graph read and the crossing points dominate, the solve takes 6 s).
Render (drawing only): `$PY render.py vis/<run>_cells.tsv vis/<run> 19000 3 256 [vis/<baseline>_cells.tsv]`:
`vis/<run>_z19000.tif` (GIMP layers ct | fold | arrows) and `.jpg`; arrows white = the cell agrees, red =
contradiction (minority sign > 20 % of the weight), yellow = reversed against the baseline.

Results (74,640 fibres, 382,146 crossings, 20,819 cells), first taken with the CPU solver (`vc_fiber_sign`,
now sparse-only), the GPU stage giving the same signs and cells for the baseline and dilate 1:

| run | crossings with p >= 0.5 | mean factor | fibres flipped vs baseline | cells reversed | contradiction cells |
|---|---|---|---|---|---|
| baseline | - | 1 | - | - | 1.37 % |
| dilate 0 | 3.6 % | 0.92 | 1.14 % | 1.37 % | 1.23 % |
| dilate 1 | 10.9 % | 0.84 | 1.11 % | 1.31 % | 1.12 % |
| dilate 2 | 19.4 % | 0.76 | 1.11 % | 1.31 % | 1.23 % |

Next: an independent score (winding-solve contradictions on the same crossings and baseline weights) to tune
the dilation and the falloff.
