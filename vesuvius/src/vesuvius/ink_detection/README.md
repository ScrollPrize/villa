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

On a GPU too small for the model's trained patch, `--stream-activations-above
EDGE` keeps activations larger than `EDGE`³ voxels in host memory and runs the
convolutions that touch them in depth slabs. The model still sees the full
trained patch and computes whole-patch normalisation statistics, so the output
matches a plain run up to floating-point order. Smaller patches are not
equivalent: they change the context and normalisation statistics.

Host activations are kept in the dtype the GPU computed them in
(`--stream-host-precision compute`, the default), so under `--amp-dtype fp16`
they take half the host RAM of float32; normalisation still computes in
float32. `--stream-host-precision float32` keeps the original float32 storage.
For the 256³ `ink_3d_dino_guided` model in float16 on a 3 GB GTX 1060,
`--stream-activations-above 64` used 0.9 GB of GPU memory, 8.4 GB of process
RAM and 31-44 s per patch; float32 host storage needed over 12.7 GB of RAM.
Leave at least that much RAM free: when it runs short, transfers slow down
sharply. A threshold close to the GPU's capacity (128 on a 3 GB GPU) can stall
on Windows, where the driver pages GPU memory to host RAM instead of failing.
Where the GPU shares system memory, as on Apple silicon, streaming moves
activations from GPU allocations into process memory in the same physical
RAM, so it is not expected to lower total memory use. In one test reported
on PR #2785 (Mac mini M4, 16 GB, torch 2.12.1, MPS, a randomly initialised
4-level U-Net at 160^3), Metal allocations fell from 5.1 to 1.4 GB, but the
peak process footprint stayed about the same (5.68 vs 5.62 GB) and inference
was about 30% slower. The published checkpoints were not measured there.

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
