# Sign solve on a z range, fold-weighted crossings

The production stages (`vesuvius.wgraph sign`, `winding`, `crossings`) on v3 pass 1 `classes.vcobj` (fibres,
detected crossings, H/V classification) with `region` z 18500-19500, all of x/y (options: vesuvius/docs/wgraph.md,
"Sign stage: region, fold weighting, consensus view"). Sign settings: v3 pass 1; winding settings: v3 pass 2
(crossing filter off). Consensus view: 256-voxel cells, minimum 1 crossing.

`run_region.sh <name>...`: per variant `r_<name>.json` the sign stage (`r_<name>_sign.vcobj`), the winding stage on
its signs (`r_<name>_winding.vcobj`) and the crossing eval of that solve (`r_<name>_crossings_config.json` ->
`r_<name>_crossings.json`); variants run in parallel (one invocation per name). About 2 minutes per stage.

| variant | fold weighting |
|---|---|
| `base` | none |
| `d0`, `d1`, `d2` | weight x (1 - p), p = the largest fold probability (`fold` channel of `/data/shared/hendrik/PHercParis4-folds-2026-12-15/folds.zarr`) along the crossing's connector, max-dilated by 0, 1, 2 cells of 32 voxels |

Results (2026-12-16; 78,566 fibres, 2.27 M constraints of which 413,734 perpendicular; 20,819 cells). Exact =
share of crossings whose rounded winding residual is 0, per distance cut (about 12,100 / 138,900 / 247,900
crossings); contradiction cells use each run's own weights (fold factor included), so they are not a fair score:

| variant | crossings with p >= 0.5 | fibres flipped vs base | contradiction cells | exact d<=0 | d<=1 | d<=2 | winding weighted L1 |
|---|---|---|---|---|---|---|---|
| base | - | - | 1.37 % | 94.1 % | 73.1 % | 66.2 % | 95,456 |
| d0 | 2.7 % | 1.08 % | 1.23 % | 94.1 % | 73.1 % | 66.2 % | 95,419 |
| d1 | 9.5 % | 1.06 % | 1.12 % | 94.2 % | 73.2 % | 66.2 % | 95,429 |
| d2 | 18.0 % | 1.05 % | 1.23 % | 94.2 % | 73.1 % | 66.2 % | 95,429 |

The flipped fibres are one compact block between two fold planes; the whole-region eval does not separate the
settings. Render (drawing only): `$PY render.py vis/<run>_cells.tsv vis/<run> 19000 3 256 [vis/<base>_cells.tsv]`
(`vis/<run>_z19000.tif`: GIMP layers ct | fold | arrows; white agrees, red contradiction, yellow reversed against
the base).
