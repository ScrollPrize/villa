# Ink Detection

This package provides ink-model training, flat surface-volume
inference, native tifxyz-guided 3D inference, label conversion, and aligned
21-slice input preparation.

For the complete config and CLI reference, see
[`docs/ink_detection.md`](../../../docs/ink_detection.md). For sparse 3D scribble training, pseudo-scribble growth, and 3D inference (`vesuvius.ink_detection.stos`), see
[`stos/README.md`](stos/README.md).

## Environment

From `villa/vesuvius`:

```bash
uv sync --extra models --extra tests
```

## Data

Each labeled segment is one directory holding its label zarrs beside its
surface volume, for example:

```text
/data/ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016/
├── pherc0139-w016_inklabels.zarr
├── pherc0139-w016_supervision_mask.zarr
├── pherc0139-w016_validation_mask.zarr
└── surface-volume.zarr
```

Runtime code is layout-agnostic: JSON supplies the segment and volume paths,
and label assets are discovered beside each segment. Sampling identifiers are
free strings and do not encode paths.

Paste volume paths in their correct local, `s3://`, or `https://` form; the
package does not rewrite URLs. The optional compressed-chunk disk cache requires
Zarr 3; uncached reads support Zarr 2.18.7 and Zarr 3. Its budget is per volume:
an over-budget volume subdirectory is swept oldest-first to 90% when opened,
then Zarr CacheStore applies a process-local LRU. Concurrent workers use atomic
LocalStore installs, but their independent accounting can cause a brief shared
cache-directory overshoot.

## Shipped configs

```text
configs/aligned21_hybrid_3d2d.json
configs/aligned21_fixed_scroll_prior.json
configs/dino_guided_teacher.json
configs/dino_guided_v1.json
configs/dino_guided_v2.json
configs/dino_guided_v3.json
configs/dino_guided_v3_fullsup.json
```

The hybrid recipe uses a 17-of-21 Z window, robust-MAD normalization, a local
3D stem feeding a 2D U-Net, and fixed per-batch scroll quotas. Its `datasets`
block lists the full 29-representation corpus; replace the `/path/to/ink_9um`
placeholder with a local copy of the ink_9um dataset and set `out_dir` before
training. The fixed-prior manifest describes the same 29 representations and
the 29/22/11/2 batch counts.

DINOv2-backed ink training is supported through the shared model builder. Use
`model_type: "vesuvius_unet"` and set
`model_config.pretrained_backbone` to `dinov2_ps8`,
`dinov2_ps16_crop256`, or a compatible local DINOv2/Dinovol checkpoint. The
optional `model_config.pretrained_decoder_type`, `freeze_encoder`, and
`encoder_lr_mult` fields control its decoder and fine-tuning policy.

The five `dino_guided_*` configs reconstruct the frozen-teacher,
DINO-intersection, intensity-gated, and self-distillation phases of the 2026
3D ink experiment. They contain local path placeholders and never fetch data
or checkpoints. See
[`docs/dino_guided_ink_reproduction.md`](../../../docs/dino_guided_ink_reproduction.md)
for the input contract, checkpoint lineage, and run commands.

## Commands

Prepare a 2.399 µm surface volume as a 21-slice approximately 9.6 µm input:

```bash
uv run --extra models python -m \
  vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input \
  /data/raw/pherc0139-w016.ome.zarr \
  /data/ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016/surface-volume.zarr \
  --level 2
```

Convert edited label images into OME-Zarr pyramids:

```bash
uv run --extra models python -m \
  vesuvius.ink_detection.preprocessing.create_label_zarrs \
  /data/ink_9um/labels/aligned-scrollprizeorg-21slices
```

Curation commands use the same preprocessing module namespace:

```bash
uv run --extra models python -m vesuvius.ink_detection.preprocessing.validate_segments ROOT
uv run --extra models python -m vesuvius.ink_detection.preprocessing.clean_labels ROOT
uv run --extra models python -m vesuvius.ink_detection.preprocessing.merge_predictions ROOT
uv run --extra models python -m vesuvius.ink_detection.preprocessing.composite_from_zarr --input-root ROOT --method max
uv run --extra models python -m vesuvius.ink_detection.preprocessing.download_required_zarr_chunks --datasets-root DATASETS --volumes-json VOLUMES.json --output-root OUTPUT --dry-run
```

The downloader always creates an explicit Zarr-v2 store and records its source,
array schemas, exact chunk plan, and completed chunks in root attributes before
allowing resume. Prediction merging aggregates every non-merged prediction
image per direction and fails when it produces no output. Label cleaning and
composite TIFF publication are transactional.
Every long option also accepts the opposite hyphen/underscore spelling.

Train:

```bash
uv run --extra models python -m vesuvius.ink_detection.training.train \
  /path/to/aligned21_hybrid_3d2d.json
```

Train with two Accelerate workers:

```bash
uv run --extra models accelerate launch --num_processes 2 --module \
  vesuvius.ink_detection.training.train /path/to/aligned21_hybrid_3d2d.json
```

Run flat inference:

```bash
uv run --extra models python -m vesuvius.ink_detection.inference.infer \
  /data/ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016/surface-volume.zarr \
  /data/ink_9um/checkpoints/hybrid-best.pth \
  /data/predictions/pherc0139-w016.tif
```

Run native inference:

```bash
uv run --extra models python -m vesuvius.ink_detection.inference.infer_full3d_tifxyz \
  /data/segments/w035 \
  /data/ink_9um/checkpoints/native-best.pth \
  /data/predictions/w035.ome.zarr
```

The native tifxyz directory must contain `x.tif`, `y.tif`, `z.tif`, and
`volume_source.txt`. Use `--plan-only` to inspect occupied-chunk and patch
counts without creating output.

## Live preview server

`preview_server` runs flat inference on the part of a segment a viewer is
showing. The Live preview group in VC3D's Ink Detection dock can show its
output: VC3D samples the layer stack under the visible canvas rectangle,
posts it to the server, and draws the reply over the segment. The preview is
model output, like any flat inference map. Its reversed-layer view is a
control: it shows how much of the output depends on the order of the layers.

```bash
uv run --extra models python -m vesuvius.ink_detection.inference.preview_server \
  --checkpoint /data/ink_9um/checkpoints/hybrid-best.pth --voxel-um 9.36 \
  --device auto --port 8765
```

`--voxel-um` states the model's training voxel size, which flat checkpoints do
not record. VC3D's Auto level picks the volume level whose voxel size is
nearest to it; without it the server reports `voxel_um` as null and Auto uses
level 0.

The server listens on 127.0.0.1 only. It uses flat inference's own checkpoint
loading, normalization, patch grid (`--overlap`, `--stride`), layer selection,
blend window (`--blend-mode`), CUDA autocast dtype (`--amp-dtype`) and uint8
truncation, so a preview pixel equals the pixel `infer.py --roi` writes for the
same input array and settings, edges included, with two exceptions. With a
pyramid input or `--mask-path`, `infer.py` skips patches that are empty in a
low-resolution occupancy scan, and the server does not, so the two can differ
there. Patches computed in different batches can round differently, so with
`--batch-size` above 1 a preview can differ from the TIFF, or from an earlier
preview of the same view, by a gray level at a few pixels. The default of 1 has
no such difference. On CUDA it still sends 8 patches at a time: at startup the
server records 8 separate batch-1 forward calls as one CUDA graph, and it uses
the graph only if its output equals plain batch-1 calls bit for bit on that
card. Otherwise it logs a warning and makes plain calls, which is slower.
`torch.compile` is off unless `--compile` is given. `--cache-mb` caps the patch cache (default 256 MiB),
`--max-view-px` the view size and `--max-upload-mb` (default 1024 MiB) the
layer upload a view may need: every patch that touches the view, at 2 bytes
per voxel (1 for a checkpoint that needs uint8 layers). A preview equals a map only where the uploaded
layers equal the map's input array; the 9 µm preparer pools a 2.4 µm volume
(level 2, a mean of 4 planes), so on 2.4 µm scans a preview of single sampled
layers approximates the map.

Protocol (ink preview api 1; coordinates are canvas pixels, and the patch grid
starts at canvas pixel (0, 0)):

- `GET /health` returns JSON with `service`, `api`, `backend`
  (`torch:<device>`), `model` (the checkpoint file stem, or `--name`), `patch`,
  `stride`, `depth`, `voxel_um` (null unless `--voxel-um` is given),
  `max_view_px`, `max_upload_mb`, `blend_mode` and cache statistics.
- `POST /preview?key=K&cw=CW&ch=CH&x=X&y=Y&w=W&h=H&variant=f&format=u8` asks
  for the view `x, y, w, h` on a `cw` by `ch` canvas (each side at most
  16777216 pixels). `key` (at most 200
  characters) names what decides the voxels under the canvas: surface, edit
  state, volume, level and layer offsets; the client changes it when any of
  them changes. `variant` is `f`, or `r` for the layers reversed as
  `--direction reverse` does. `format` is `u8` (floor(255 p), as in the TIFF),
  `f32` (little-endian float32) or `png` (8-bit gray).
  - `200`: the view, with headers `X-Shape: h,w`, `X-Backend` and
    `X-Tiles: computed,cached`. Pixels that no nonempty patch covers are 0.
  - `409`: `{"need": {"x", "y", "w", "h"}, "depth": D, "missing": N}` when some
    patches that overlap the view are neither cached nor inside the upload.
    Nothing is computed. The client posts again with `sx`, `sy`, `sw`, `sh`
    set to that rectangle, `dtype` (`uint8` or `uint16`) and a body of
    `D * sh * sw` voxels, layers first, C order, little-endian. Patches are
    cached by `(key, variant, row, column)`, so a pan uploads only the new
    strip. If an upload still leaves patches missing, for example because the
    cache evicted them, the 409 asks for every patch that touches the view, so
    the next upload completes it.
  - `400`, `404`, `413` (a view over `max_view_px`, a view whose patches could
    need an upload over `max_upload_mb`, or an upload larger than the view
    plus one patch on each side) and `500` return JSON `{"error": TEXT}`; the
    server keeps running. Both size checks come before the body is read.

## Checkpoints and metrics

Training embeds the resolved JSON config in each checkpoint. Inference
rebuilds the model, normalization, and input geometry from that embedded config
and prefers EMA weights when present.

Training writes periodic checkpoints, append-only `validation_metrics.jsonl`,
and train/validation TIFF previews below `out_dir`. Online `val_loss` is the
smoothed objective. Use `val_bce_unsmoothed` from the JSONL file for
calibration-comparable BCE.

Flat inference writes a tiled LZW uint8 TIFF. Native inference writes a sparse
six-level uint8 OME-Zarr pyramid in scroll coordinates. Label conversion writes
65-plane, six-level OME-Zarr labels with the flat label at Z=32. The 9 µm
preparer writes one `(21,Y,X)` array tagged `level2-zmean4-21slice-v1` and
refuses to overwrite either a destination or its `.partial` path.

## Labeling loop

Train, infer, inspect the probability TIFF, extend the segment's ink and
supervision images, run `create_label_zarrs`, and retrain. Versioned label
assets use `_v<N>` before the extension; an explicit `label_version` requires
matching ink and supervision versions.

## Tests

```bash
uv run --no-sync pytest tests/ink_detection -q
```

The supported modes are `flat`, `full_3d`, and `full_3d_single_wrap`.
ResNet3D/container inference, `normal_pooled_3d`, mean-teacher, and Betti
matching are outside this package. Positive native dilation uses vc_reader's
exact distance transform on the batch's device (CPU or CUDA).
