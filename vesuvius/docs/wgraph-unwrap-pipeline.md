# Fiber winding pipeline: from a CT volume to solved windings

The stages, commands and settings are those of the PHercParis4 run. Stages 5-16 and the inspection part were run
as written on the z slab; the commands of stages 1-4 are from the tools' documentation.

This document describes the whole workflow in the order it runs, with the commands for a full scroll and for a
small z slab that exercises every stage in under an hour. The pipeline ends with the winding solve: every traced
fiber gets its winding number. Part 2, inspection, is optional: it shows the solved windings on the flattened
spiral and unwraps a short section. It does not yet unwrap a full scroll. Each stage is a separate command that reads the outputs
of the stages before it and writes a new one; nothing is modified in place.

Related documents: [wgraph.md](wgraph.md) (winding graph stages and settings),
[wgraph-quickstart.md](wgraph-quickstart.md) (`vc_wgraph`), `lasagna/docs/manager.md` (inference manager),
`volume-cartographer/docs/fiber_chunk_tracing.md` (fiber tracer), `dinovol/README.md` (the embedding backbone and its
training), `dinovol/dinovol_2/eval/README.md` (volume embedding), `dinovol/dinovol_2/folds/README.md` (fold probe).

Configs and the run script are in [examples/wgraph_unwrap_pipeline](examples/wgraph_unwrap_pipeline):

| File | Use |
|---|---|
| `paris4.env` | Settings of the PHercParis4 run: data locations, GPU, threads. Copy and set the local paths. |
| `run.sh` | Runs stages 5-16 below from the settings file, with `inspect` also part 2; resumable. |
| `trace.json` | Fiber tracer config (stage 2). |
| `stream_import.json`, `pass1/`, `neighbours.json`, `pass2/`, `listing.json`, `winding.json` | Stage config templates; `${NAME}` is filled from the settings file. |
| `slab/` | The two configs that differ for the z slab run: `trace.json`, `stream_import.json`. |
| `inspection/` | Part 2: fiber cache, winding map, spiral fibers and section unwrap configs, `draw_spiral_fibers.py`. |

## Overview

| # | Stage | Command | Writes |
|---|---|---|---|
| 1 | Fiber and Lasagna inference | `las_manager inference run` | fiber prediction Zarr, Lasagna prediction |
| 2 | Fiber tracing | `run_fiber_stream_volume.py trace.json OUT` | tracer tiles |
| 3 | Scan embedding | `dinovol_2.eval.embed_volume` | embedding Zarr (token grid) |
| 4 | Fold detection | `dinovol_2.folds.fold_infer` | `folds.zarr` (fold probability and geometry) |
| 5 | Import | `vc_wgraph import` | `fibers.vcobj` |
| 6 | Pass 1 extraction | `vc_fiber_constraints pass1/extract.json` | `pass1/constraints.vcobj`, `priors.json` |
| 7 | Pass 1 H/V classification | `vc_wgraph hvb` | `pass1/classes.vcobj` |
| 8 | Pass 1 normal signs | `vc_wgraph sign` | `pass1/signs.vcobj` |
| 9 | Neighbour normals | `vc_fiber_neighbours neighbours.json` | `neighbours.vcobj` |
| 10 | Pass 2 extraction | `vc_fiber_constraints pass2/extract.json` | `pass2/constraints.vcobj` with crossing findings |
| 11 | Pass 2 H/V classification | `vc_wgraph hvb` | `pass2/classes.vcobj` |
| 12 | Pass 2 normal signs | `vc_wgraph sign` | `pass2/signs.vcobj` |
| 13 | Crossing listings | `fiber_winding_labels --order sign` | `perpendicular/`, `parallel/` |
| 14 | Classifier inference | `dinovol_2.winding.infer_crossings` | `inference/<kind>.npz` |
| 15 | Distance override | `fiber_winding_labels --winding-override` | `override.npz` |
| 16 | Winding solve | `vc_wgraph winding` | `winding.vcobj` |

Inputs that this pipeline does not produce:

| Input | Used by |
|---|---|
| CT volume (OME-Zarr, open-data catalog or local) | 1, 2, 3, 14, inspection; its grid in 6-12 |
| Embedding backbone checkpoint | 3 |
| Trained fold probe (`probe.pt`) | 4 |
| Umbilicus (scroll axis) and the winding direction | 6, 7, 10, 11, 13, 16, inspection |
| Trained winding-distance classifier heads (perpendicular, parallel) | 14 |

Published models (Hugging Face, `hf download <repo> --local-dir <dir>`):

| Model | Repository | Used by |
|---|---|---|
| Fiber model `20261018133330` | [scrollprize/lasagna-fiber](https://huggingface.co/scrollprize/lasagna-fiber) (`mixed_reviewed_coarse_selected_tube_stride2_128_sd1_bs128_ema_20261018_133330/snapshots/best_reviewed_trace.pt`) | 1 |
| Lasagna model `20260419180421` | [scrollprize/lasagna](https://huggingface.co/scrollprize/lasagna) (`model_current.pt`) | 1 |
| Embedding backbone | [scrollprize/g256_compassrope_qknorm_step_781000](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000) | 3 |
| Fold probe | [scrollprize/fold_probe](https://huggingface.co/scrollprize/fold_probe) | 4 |
| Winding-distance classifier | [scrollprize/fiber_winding_distance_classifier](https://huggingface.co/scrollprize/fiber_winding_distance_classifier) (`perpendicular/`, `parallel/`) | 14 |

Published data of PHercParis4 (`s3://vesuvius-challenge-open-data/PHercParis4/`), usable in place of stages 1-2 and
as the umbilicus:

| Data | Location |
|---|---|
| Umbilicus | `representations/umbilicus/20260411134726-umbilicus-20260524235033.json` |
| Fiber prediction and its `inference.json` | `representations/predictions/fibers/20260411134726-fibers-20261018133330-L1/` |
| Lasagna prediction and its `inference.json` | `representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/` |

`inference.json` is the provenance record the inference writes beside every prediction: model checkpoint and its
hash, the input volume and level, tile settings and the code revision. The extraction (stages 6 and 10) takes the
one of each prediction (`NORMAL_PROVENANCE`, `WINDING_PROVENANCE`) and stores it in the constraint store, so a
store names the exact predictions it was built from.

Remote data is read through the global VC3D cache root; the tools take no per-run cache directory.

**Volume shape.** No config states the volume's shape. A stage that needs it takes the CT volume's locator
(`volume_locator`, the settings file's `VOLUME_S3`), reads the level-0 grid from the volume's own metadata, and
stops when another input states a different grid:

| Stage | Compared with the volume's grid |
|---|---|
| Extraction (6, 10) | base shape of the fiber prediction manifest and of the Lasagna manifest; the umbilicus is placed on the volume's grid |
| H/V classification (7, 11) | the umbilicus is placed on the volume's grid |
| Signs (8, 12), neighbour normals (9) | the fold grid: one cell per 32 voxels over the volume |
| Classifier inference (14) | the level shape the embedding records for the volume it was computed from |

The umbilicus is a published umbilicus document (`control_points`) or a `vc_umbilicus` file (`points`).

**Winding direction.** The listing, the winding solve and the fiber cache take the scroll's winding direction
from a store's umbilicus record or, without one, from the open-data catalog's orientation of the volume; it is
never guessed from the geometry. For a volume the catalog does not orient (PHerc0332), set `HANDEDNESS=1` or
`HANDEDNESS=-1` in the settings file: `run.sh` then states it once, after the pass 2 signs, on a store over them
(`vc_winding_handedness pass2/signs-directed.vcobj --base pass2/signs.vcobj --volume <id> --import <umbilicus>
--set <direction>`), and the listing and the solve read that store. No stage config carries the direction.

## 1. Fiber and Lasagna inference

Two predictions are needed, both run through `las_manager` (`lasagna/docs/manager.md`):

- **Fiber prediction** (presence, fiber direction, width, sheet normal): input of the tracer and of the fused
  normals in the extraction. PHercParis4: model `20261018133330` on volume level 1.
- **Lasagna prediction** (winding distance): sampled at fiber crossings by the extraction. PHercParis4: model
  `20260419180421` on volume level 2.

```bash
las_manager config init                      # once: snapshot_dirs, cache_dir, output_dir, venv
las_manager inference run <fiber snapshot>   PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr 1 \
  --input-disk-cache-gib 10240 --input-connections 512
las_manager inference run <lasagna snapshot> PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr 2 \
  --input-connections 512
las_manager inference ls                     # wait for "completed"
```

Each run writes `<output_dir>/<run-name>/artifacts/` with the prediction Zarr and `inference.json`. The later
stages take the prediction's manifest (`NORMAL_MANIFEST`, `WINDING_MANIFEST`: a local path or the published URL)
and its `inference.json` (`NORMAL_PROVENANCE`, `WINDING_PROVENANCE`).

**Limited range:** both backends take a crop in base voxels after `--`:
`las_manager inference run <snapshot> <volume> <level> -- --crop X Y Z W H D`.

## 2. Fiber tracing

The stream tracer traces fibers continuously through the fiber prediction (CPU only):

```bash
VC_BUILD_DIR=<volume-cartographer build> python volume-cartographer/scripts/run_fiber_stream_volume.py trace.json <trace dir>
```

`trace.json` holds the tracer settings of the PHercParis4 run. `prediction_manifest` is the fiber prediction Zarr,
`source_identity` is `<run id>:<sha256 of inference.json>`, `stream.ct_locator` the CT volume, `stream.workers`
the worker threads and `stream.active_fibers` the fibers traced at once (ten per worker). The run is resumable;
`<trace dir>/progress.json` reports progress and `<trace dir>/tiles` is the output.

**Limited range:** `stream.box_base_xyz` (`[[x0, y0, z0], [x1, y1, z1]]`, base voxels) bounds the traced region;
`slab/trace.json` sets it to z 19,000-21,000. Fibers end at the box, so a slab traced this way has shorter fibers
at its top and bottom than the same slab cut from a full trace.

## 3. Scan embedding

The fold detection and the winding-distance classifier both work on a frozen embedding of the scan, computed once
per volume (PHercParis4: level 2, one token per 8 level-2 voxels = 32 base voxels):

```bash
python -m dinovol_2.eval.embed_volume --checkpoint <backbone>/g256_compass_qknorm_checkpoint_step_781000.pt --volume $VOLUME_S3 --level 2 \
  --cache-dir $CACHE_ROOT --full-volume --devices <gpus> --output <embedding.zarr>
```

**Limited range:** `--z-start` and `--depth` (and
`--y-range`) embed a region; the values do not depend on the region requested.

## 4. Fold detection

A small probe on the embedding predicts, per token, the fold probability and the fold's geometry (axial plane,
limb planes, turn, distance to the apex). The sign stages and the neighbour normals use the `fold` channel to
lower the weight of sign relations inside folds (`folds.path`):

```bash
python -m dinovol_2.folds.fold_infer --probe <fold_probe> --embedding $EMBEDDING --out <folds.zarr> --device cuda:$GPU
```

`FOLDS` in the settings file is `<folds.zarr>/fold`. `<fold_probe>` is the downloaded `scrollprize/fold_probe`; it
was trained with `dinovol_2.folds.fold_rotated` on
hand-annotated fold planes (`dinovol/dinovol_2/folds/README.md`). **Limited range:** `--z-range` (token z).

## 5-16. From traced fibers to solved windings

```bash
cp vesuvius/docs/examples/wgraph_unwrap_pipeline/paris4.env my.env      # set the local paths
vesuvius/docs/examples/wgraph_unwrap_pipeline/run.sh my.env             # full scroll
vesuvius/docs/examples/wgraph_unwrap_pipeline/run.sh my.env slab        # z slab test
```

`run.sh` renders the config templates into `$RUN` and runs the commands below in order. Stage times are appended
to `$RUN/times.log`; a rerun skips the stages that finished. The same commands can be run by hand on the rendered
configs:

```bash
# 5 import
vc_wgraph import $RUN/stream_import.json -i <trace dir>/tiles -o $RUN/fibers.vcobj
# 6-8 pass 1
vc_fiber_constraints $RUN/pass1/extract.json
vc_wgraph hvb  $RUN/pass1/stages.json -i $RUN/pass1/constraints.vcobj -o $RUN/pass1/classes.vcobj
vc_wgraph sign $RUN/pass1/stages.json -i $RUN/pass1/classes.vcobj     -o $RUN/pass1/signs.vcobj
# 9 neighbour normals
vc_fiber_neighbours $RUN/neighbours.json
# 10-12 pass 2
vc_fiber_constraints $RUN/pass2/extract.json
vc_wgraph hvb  $RUN/pass2/stages.json -i $RUN/pass2/constraints.vcobj -o $RUN/pass2/classes.vcobj
vc_wgraph sign $RUN/pass2/stages.json -i $RUN/pass2/classes.vcobj     -o $RUN/pass2/signs.vcobj
# 13 crossing listings
for kind in perpendicular parallel; do
  python -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels --order sign --kind $kind \
    --config $RUN/listing.json --root $RUN --out $RUN/$kind --workers 32
done
# 14 classifier, one process per listing
python -m dinovol_2.winding.infer_crossings $HEAD_PERPENDICULAR --crossings $RUN/perpendicular \
  --embedding $EMBEDDING --volume $VOLUME_HTTPS --cache-dir $CACHE_ROOT --out $RUN/inference/perpendicular.npz \
  --device cuda:$GPU --slab-chunk-rows 2 --workers 24 --reader-threads 16 --batch 8192 --gpu-pooling
#   ... the same with $HEAD_PARALLEL and "parallel"
# 15 distance override
python -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels --out $RUN/override.npz \
  --winding-override $RUN/perpendicular $RUN/inference/perpendicular.npz \
  --winding-override $RUN/parallel $RUN/inference/parallel.npz
# 16 winding solve
vc_wgraph winding $RUN/winding.json -i $RUN/pass2/signs.vcobj -o $RUN/winding.vcobj
```

`vc_wgraph` is `python -m vesuvius.wgraph`.

### Stage notes

- **Import.** `vc_wgraph import` takes the tracer's `tiles` directory. `z_range` in `stream_import.json` selects whole fibers that intersect that z range. The extraction
  has no region option of its own: the import decides what the run covers.
- **Two passes.** Pass 1 gives every fiber a normal sign from the fused normals alone. From those signed fibers
  the neighbour-normals stage infers each fiber's normal along its length from the fibers around it. Pass 2
  repeats the extraction with those neighbour normals (`neighbour_normals`, `neighbour_weight`, `neighbour_sigma`)
  and stores the crossing findings (`crossing_findings`) that the crossing filter needs.
- **Extraction memory.** `normal_cache_fraction` is the share of host memory the normal cache may take (0.5 here);
  the peak does not shrink with the number of fibers.
- **GPU stages.** `devices` selects the GPU; `gpu_manager.vram_bytes_per_gpu` is the stage's VRAM budget and is
  required.
- **Signs.** `folds` (`path`, `dilate`) lowers the weight of sign relations inside labelled folds.
  `crossing_filter` is off in pass 1 (no findings yet) and on in pass 2.
- **Listings.** `--order sign` lists every crossing ordered by the pass 2 signs. `listing.json` names the signs
  store as `database`.
- **Classifier.** `HEAD_PERPENDICULAR` and `HEAD_PARALLEL` are classifier snapshots (the `perpendicular/` and
  `parallel/` folders of `scrollprize/fiber_winding_distance_classifier`): a directory with `heads.pt`, written by
  training (`dinovol_2.winding.train`) or, for a run trained before the weights carried their feature
  settings, by `python -m dinovol_2.winding.snapshot RUN OUT`. The five-class heads predict integer winding distances 0, 1, 2, 3 and "4 or more" for every
  crossing. The classifier reads the whole embedding once per process, so each listing is one process.
- **Override.** The classifier replaces the measured winding distances of the solve. Classes 0-3 become distances in the graph's convention (perpendicular d + 0.5 turns, parallel d).
  Class "4 or more" gives no distance but a lower bound (`at_least` 4.5 / 4, with `at_least_bounds`). Crossings
  whose anchors are closer than 5 voxels are direct / same. `farther` is all false.
- **Winding solve.** IRLS with weights parallel 0.1, perpendicular 1, sign 3; `crossing_filter` on;
  `distance_calibration` rescales the Lasagna distance of farther crossings only. Each round's CG runs to
  convergence. This is the solve without a manual scaffold; a solve fixed to a scaffold additionally takes
  `scaffold_reference` from `vc_scaffold_solve`.

## Full scroll and z slab

| | Full scroll | z slab test |
|---|---|---|
| Inference | whole volume | optional `--crop`; the published predictions can be used instead |
| Tracing | `trace.json` | `slab/trace.json` (`stream.box_base_xyz`), or reuse a full trace |
| Import | `stream_import.json` | `slab/stream_import.json`: `z_range` [19000, 21000] |
| Embedding, fold detection | whole volume | optional z range; the full-volume outputs can be used instead |
| Stages 6-16 | same configs | same configs |
| Inspection | same configs | same configs |

### Measured: PHercParis4

Full scroll, 3.32 million fibers (wall time of the past full runs; different hosts and thread counts, so only an
order of magnitude):

| Stage | Wall time |
|---|---|
| Fiber tracing (112 workers) | 81.8 h |
| Import | 255 s |
| Pass 1 extraction, H/V, signs | 7,389 s, 1,275 s, 371 s |
| Neighbour normals | 2,928 s |
| Pass 2 extraction, H/V, signs | 7,251 s, 1,038 s, 296 s |
| Listings, perpendicular and parallel | 230 s, 275 s |
| Winding solve | 1,678 s |

z slab 19,000-21,000 cut from the full trace, 135,163 fibers (4.1 %); one run, 32 threads allowed, one GPU. Wall
time, average CPU cores used, peak host memory, peak GPU memory and output size per stage:

| Stage | Wall s | Avg cores | Peak RAM GiB | Peak VRAM GiB | Output GB |
|---|---|---|---|---|---|
| Import | 151 | 0.7 | 4.8 | 0 | 0.93 |
| Pass 1 extraction | 112 | 17.4 | 257.6 | 0 | 1.21 |
| Pass 1 H/V | 61 | 2.3 | 6.0 | 1.2 | 0.12 |
| Pass 1 signs | 46 | 5.9 | 11.1 | 0.6 | 0.12 |
| Neighbour normals | 139 | 27.4 | 13.6 | 0 | 0.53 |
| Pass 2 extraction | 127 | 16.0 | 259.2 | 0 | 1.21 |
| Pass 2 H/V | 62 | 2.3 | 6.2 | 1.2 | 0.12 |
| Pass 2 signs | 47 | 5.8 | 11.1 | 0.6 | 0.12 |
| Listing, perpendicular | 31 | 3.3 | 7.6 | 0 | 0.40 |
| Listing, parallel | 36 | 3.3 | 7.6 | 0 | 0.78 |
| Classifier, perpendicular | 69 | 10.3 | 70.2 | 4.8 | 0.04 |
| Classifier, parallel | 299 | 13.6 | 71.1 | 5.4 | 0.25 |
| Override | 6 | 1.1 | 0.8 | 0 | 0.14 |
| Winding solve | 45 | 3.3 | 8.6 | 0.7 | 0.12 |

Total 21 minutes with the prediction chunks already in the local cache; the pass 1 extraction took 797 s when it
had to download them.

The slab's windings agree with the full-scroll solve: of the slab fibers in the largest component of both solves
(98.9 % of the slab), 96.0 % are on the same winding after one constant offset, 2.2 % are off by one.

# Part 2: inspection (optional)

Not needed for the windings and not a full unwrap: these steps make the solve visible. They are run by
`run.sh <settings> [full|slab] inspect` after the pipeline, into `$RUN/inspection/`.

| Step | Command | Writes |
|---|---|---|
| Fiber caches | `vc_fiber_cache inspection/cache-s128.json`, `.../cache-s16.json` | `cache-s128.vcfc`, `cache-s16.vcfc` |
| Winding map | `vc_winding_map inspection/map.json` | `map/levels/map_<cell>.npz` |
| Fibers on the flattened spiral | `vc_winding_unwrap inspection/spiral_fibers.json`, `draw_spiral_fibers.py` | `spiral/spiral_fibers_<h\|v>.tif`, `..._turns_<low>-<high>.jpg` |
| Short section unwrap | `vc_winding_unwrap inspection/section.json` | `section/`: OBJ meshes, flattened render, tifxyz |

- **Fiber caches.** The solved fibers resampled at a fixed spacing with their windings: 128 voxels for the winding
  map, 16 voxels for the unwrap.
- **Winding map.** A smooth winding field over the volume fitted to the cached fibers, coarse to fine (`cells`,
  8000 down to 250 voxels). The flattened spiral and the section surfaces are read from it.
- **Fibers on the flattened spiral.** `fibers: true` with `sections.only: []` solves no section; it places every
  cached fiber point on the flattened spiral, on the sheet of its solved winding. `draw_spiral_fibers.py <out>
  [turn range]` draws one picture per family (H, V), the whole spiral as TIFF and the turn range (`PREVIEW_TURNS`)
  as JPG: columns along the spiral from the inside out, rows along the scroll axis, a
  pixel grey where one fiber passes and white where two or more do. Structure that follows the sheet over many
  turns, such as a kollesis, shows as a line across the picture.
- **Short section unwrap.** Three sections of the spiral over a limited height (`z_range`) and turn range
  (`turn_range`; the settings file's `SECTION_Z_RANGE` and `SECTION_TURNS`), each fitted to its fibers. With `obj: true` every section gets `obj/section_<k>/`: `stage_<cell>.obj`
  is the surface after the fit at that cell size (the smallest cell is the final one, coloured by its distance from
  the level set), `fibers_h_sheet.obj`, `fibers_h_other.obj` and `fibers_v.obj` its fibers. With `render`,
  `sections/<k>/surface.jpg` is the CT sampled at the surface, one pixel per surface point: the section flattened.
  `surface/` is the tifxyz of the sections together, `report.json` the share of surface points on the sheet.

Measured on the PHercParis4 slab (wall time, average cores, peak host memory, peak GPU memory, output size):

| Step | Wall s | Avg cores | Peak RAM GiB | Peak VRAM GiB | Output GB |
|---|---|---|---|---|---|
| Fiber cache, 128 voxels | 24 | 5.2 | 5.3 | 0.4 | 0.03 |
| Fiber cache, 16 voxels | 27 | 4.9 | 5.5 | 0.4 | 0.19 |
| Winding map | 320 | 2.0 | 1.6 | 4.4 | 1.00 |
| Fibers on the flattened spiral | 200 | 23.8 | 1.7 | not recorded | 0.64 |
| Section unwrap, 3 sections, with OBJ | 87 | 2.4 | 1.1 | 1.0 | 0.75 |

Full scroll: fiber caches 201 s and 209 s, spiral fibers 323 s.
