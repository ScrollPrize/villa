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
| `fused1` (= pass 1 normals), `geometry`, `fiber`, `fused2` | normals-only passes in `renormal/` (configs `renormal/<name>_config.json`), sign stage with dilate 1 |
| `d0`, `d1`, `d2` | weight x (1 - p), p = the largest fold probability (`fold` channel of `/data/shared/hendrik/PHercParis4-folds-2026-12-15/folds.zarr`) along the crossing's connector, max-dilated by 0, 1, 2 cells of 32 voxels |

Results (2026-12-16, all on 382,146 raw perpendicular crossings):

| variant | normals disagree | \|dot\|-weighted | sides met: both / one / none | contradiction cells | exact d<=0 / d<=1 | twist total / net (deg per 100 voxels) |
|---|---|---|---|---|---|---|
| fused pass 1, no fold weighting | 0.22 % | 0.16 % | 99.5 / 0.2 / 0.3 % | 1.37 % | 94.1 / 73.1 % | 2.33 / 0.88 |
| fused pass 1, dilate 0 | 0.24 % | 0.18 % | 99.5 / 0.2 / 0.2 % | 1.23 % | 94.1 / 73.1 % | 2.33 / 0.88 |
| fused pass 1, dilate 1 | 0.24 % | 0.18 % | 99.5 / 0.2 / 0.3 % | 1.12 % | 94.2 / 73.2 % | 2.33 / 0.88 |
| fused pass 1, dilate 2 | 0.24 % | 0.18 % | 99.5 / 0.2 / 0.3 % | 1.23 % | 94.2 / 73.1 % | 2.33 / 0.88 |
| geometry normals, dilate 1 | 0.64 % | 0.21 % | 99.2 / 0.5 / 0.3 % | 1.00 % | 93.7 / 73.1 % | 1.70 / 0.26 |
| fiber normals, dilate 1 | 0.22 % | 0.17 % | 99.6 / 0.2 / 0.2 % | 1.23 % | 94.3 / 73.1 % | 14.94 / 1.53 |
| fused pass 2 (fold-aware neighbours, dilate 1), dilate 1 | 0.20 % | 0.14 % | 99.6 / 0.2 / 0.3 % | 1.11 % | 94.1 / 73.0 % | 2.73 / 1.11 |

Normals disagree: raw perpendicular crossings (382,146) whose two signed normals point opposite ways. Sides met:
per crossing, whether the winding solve puts the other fiber on the side each fiber's signed normal states (partly
circular: the winding solve uses those sign constraints). Contradiction cells use each run's own weights (fold factor
included), so they are no fair score across fold settings. Exact: crossings the winding solve satisfies exactly per
distance cut. Twist: the normals' rotation about the fiber axis (crossing eval `raw_signs`, normals-only pass
statistics). The normal variants are normals-only passes (`vc_fiber_constraints` `renormal_database`) over the pass 1
extraction; fused pass 2 = the neighbours stage (`vc_fiber_neighbours`, `folds`) on the dilate-1 signs, then the
fused normals with `neighbour_normals`.

Render (drawing only): `$PY render.py vis/<run>_cells.tsv vis/<run> 19000 3 256 [vis/<base>_cells.tsv]`
(`vis/<run>_z19000.tif`: GIMP layers ct | fold | arrows; white agrees, red contradiction, yellow reversed against
the base).
