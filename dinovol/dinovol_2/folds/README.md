# Fold labels and fold probes

Folds are labelled by hand on CT slices, fitted as fold planes (axial surfaces), exported as a training table, and
learned by a probe on the stored embedding (`fold_rotated.py`, `fold_probe.py`, `fold_infer.py`, `fold_render.py`).

## From a painted slice to the training export

The three tools are built with volume-cartographer (`VC_BUILD_FIBERLETS`); `vc_fold_planes` needs Ceres 2.1 or newer.
Each tool's source header describes its model, data and outputs.

1. Labelling slices: `vc_fold_slices <sign store> <ct root> <ct level> <out dir> <name> z|fit<sigma> <x,y,z | random:<seed>>`
   writes `<name>.tif` (grey layers `ct` | `fold` | `nofold` | `undefined`; black, paint white), `<name>.json` (the
   plane: pixel -> voxel) and `<name>.jpg` (the CT). `fit<sigma>` cuts the sheets at right angles around the centre.
   About 1 minute per slice at CT level 3.
2. Paint the fold traces white on the `fold` layer (e.g. in GIMP); one connected line per fold.
3. Crossing connectors, once per extraction: `vc_fold_crossing_cache <constraints store> crossings.bin`.
4. Fold planes: `vc_fold_planes <strip store> crossings.bin <name>.json <name>.tif <out dir> [R 500] [extent 1024]`
   writes per slice `<name>_planes.obj` (one grid mesh per trace), `<name>_planes.tsv` (per vertex: position, frame,
   turn and the curve / limbs model columns) and `<name>_planes.jpg` (CT panels with the mesh cut by each plane).
   `... <out dir> slices` writes only the CT planes as textured quads. About 5 minutes for 16 traces.
5. Previews: `python -m dinovol_2.folds.fold_slice_render <name>.json <name>.jpg <fit dir>/<name>_model --planes
   <fit dir>/<name>_planes.tsv [--fibres fibres.obj] [--spiral <winding map dir>]` draws the fitted models (and,
   optionally, fibre polylines and winding-map lines) on the slice as a layered TIFF and JPGs.
6. Export: `python -m dinovol_2.folds.fold_label_export <fit dir> <slices dir> <export dir> <commit> <name>...`
   writes the combined `fold_planes.tsv` and `fold_planes3.tsv` (the three-plane model of `fold_model_geometry.py`)
   that `fold_probe.load_planes` reads, plus per-slice copies of the inputs and previews.
