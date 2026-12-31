# Inference Pipeline Overview

The Vesuvius tooling exposes three command-line stages plus a convenience orchestrator:

1. `vesuvius.predict` — run a trained model and write patch logits.
2. `vesuvius.blend_logits` — merge overlapping patches with Gaussian weighting.
3. `vesuvius.finalize_outputs` — convert logits into probabilities or masks and build a multiscale Zarr.

All commands honour local paths and remote storage backed by `fsspec` (for example S3). Remote scroll volumes are covered by the [data licence](../README.md#data-licence).

## Stage 1 — `vesuvius.predict`

`vesuvius.predict` loads a checkpoint (nnU-Net v2 compatible or a `vesuvius.train` checkpoint) and produces tiled logits. It supports distributed execution by splitting the volume into `num_parts` and assigning each process a unique `part_id`.

```bash
vesuvius.predict \
  --model_path /path/to/model \
  --input_dir /path/to/input.zarr \
  --output_dir /tmp/logits \
  --num_parts 4 \
  --part_id 0 \
  --device cuda:0
```

### Key Arguments

| Argument | Description |
|----------|-------------|
| `--model_path` (required) | Path to a model directory, a `.pth` checkpoint, or `hf://` repository.
| `--input_dir` (required) | Volume input: Zarr root, TIFF stack, or a directory understood by the `Volume` helper. For open data use the `s3://` access root the catalog publishes, together with `--input_anon`.
| `--input_anon` | Read the input bucket anonymously. Required for `s3://vesuvius-challenge-open-data/...`, which is public but unsigned.
| `--output_dir` (required) | Destination folder for logits (`logits_part_{id}.zarr`) and coordinates.
| `--input_format` | Force `zarr`, `tiff`, or `volume` detection. Usually optional.
| `--tta_type` / `--disable_tta` | Choose `mirroring` (default), `rotation` or `alternating`, or disable test-time augmentation. See [Alternating mirroring](#alternating-mirroring).
| `--num_parts` / `--part_id` | Partition inference so multiple machines can process different chunks.
| `--bbox` | Restrict inference to a region of interest: `"z0:z1,y0:y1,x0:x1"` in global voxel coordinates, half-open. Omit a bound to reach the volume edge (`"1000:1400,:,2000:"`). See [Region-of-interest inference](#region-of-interest-inference).
| `--blend_in_memory OUTPUT_PATH` | Blend the patches in RAM and write the finalized output (what `blend_and_finalize` would write) to `OUTPUT_PATH`, with no per-patch logits on disk. Takes `--mode`, `--threshold`/`--threshold_value`, `--blend_sigma_scale`, `--blend_chunk_size` and `--blend_compression_level`. See [Blending in memory](#blending-in-memory).
| `--chunk_cache_mb` | Keep up to this many MB of fetched input chunks in an in-memory LRU cache (zarr 3), so overlapping patches do not download the same chunks again. Each DataLoader worker keeps its own cache. Default `0` (off).
| `--overlap` | Fractional patch overlap (0–1, default `0.5`).
| `--batch_size` | Inference batch size (default `1`).
| `--patch_size` | Override the model patch size using a comma-separated list (e.g. `192,192,192`).
| `--mode` | `binary`/`multiclass` (default segmentation) or `surface_frame` to keep 9-channel tangent frames.
| `--tif-activation` | When writing TIFF outputs, pick `softmax`, `argmax`, or `none`.
| `--save_softmax` | Legacy flag for saving softmax logits (consider `--tif-activation`).
| `--normalization` | Runtime normalization (`instance_zscore`, `global_zscore`, `instance_minmax`, `ct`, `none`).
| `--intensity-properties-json` | nnU-Net style JSON with intensity stats for CT normalization.
| `--device` | Device string such as `cuda`, `cuda:1`, or `cpu`.
| `--skip_empty_patches` / `--no_skip_empty_patches` | Toggle automatic removal of homogeneous patches.
| `--zarr_compressor` / `--zarr_compression_level` | Configure output compression (`zstd` with level `3` by default).
| `--scroll_id`, `--segment_id`, `--energy`, `--resolution` | Metadata when reading remote scrolls via the `Volume` helper.
| `--hf_token` | Hugging Face token for private repositories.
| `--config-yaml` | Training YAML to resolve model architecture when the checkpoint lacks embedded metadata.
| `--verbose` | Print detailed progress information.

Distributed execution simply repeats the command with different `part_id` values. All workers must share the same `output_dir`:

```bash
# machine 1
vesuvius.predict --model_path ... --num_parts 4 --part_id 0 --device cuda:0
# machine 2
vesuvius.predict --model_path ... --num_parts 4 --part_id 1 --device cuda:0
```

Each worker writes `logits_part_<id>.zarr` and `coordinates_part_<id>.zarr` into the output directory.

### Alternating mirroring

With the default overlap of `0.5`, most voxels away from the volume border are predicted by 8
patches, and without test-time augmentation all 8 see them in the same orientation. `--tta_type
alternating` mirrors each patch on the axes where its index in the patch grid is odd and mirrors the
output back before blending, so the 8 patches see 8 different orientations. Each patch still runs
through the network once, where `--tta_type mirroring` runs it 8 times.

```bash
vesuvius.predict --model_path /path/to/model --input_dir /path/to/input.zarr \
    --output_dir /tmp/logits --tta_type alternating
vesuvius.blend_logits /tmp/logits /tmp/merged_logits.zarr --sigma_scale 4
```

Use it with a wider blending window: `--sigma_scale 4` as above, or `--blend_sigma_scale 4` with
`--blend_in_memory`. With the default window (sigma = patch size / 8) one or two of the 8 patches
decide most voxels, and mirroring them in turn changes little.

`surface_m7_nnunet` on twelve boxes of about 384 voxels per side from the 9.4 um scans of PHerc. 0139
and PHerc. 0814, with the probabilities cut at 0.2. The reference is the surface that a model
predicts on the registered 2.4 um scan (a separate model on PHerc. 0139, the same model on
PHerc. 0814), not a hand label:

| Test-time augmentation | Sigma scale | Network runs | Merged sheets per cm² | Holes per cm² | Missed surface | False surface |
| --- | --- | --- | --- | --- | --- | --- |
| none (`--disable_tta`) | 8 | 1x | 22.2 | 179.0 | 15.3% | 13.9% |
| none (`--disable_tta`) | 4 | 1x | 12.2 | 169.0 | 16.0% | 12.2% |
| `alternating` | 4 | 1x | 10.3 | 163.7 | 15.6% | 10.9% |
| `mirroring` (default) | 8 | 8x | 10.4 | 156.5 | 15.7% | 10.9% |

Missed surface is reference with no prediction within 2 voxels, a hole is one connected piece of it,
and false surface is prediction more than 4 voxels from the reference. One box holds most of the drop
in merged sheets. If eight runs per patch are affordable, use `mirroring` with a sigma scale of 4: in a
separate implementation it had the fewest merged sheets, holes and false surface.

At the same cut the other three rows mark 8% to 11% fewer voxels than the first, so choose
`--threshold_value` again after changing these settings. With the default cut of 0.5 they miss more
surface unless the cut is lowered.

On 24 boxes of the public surface labels (six scrolls) the gain was smaller: missed surface, false
surface and filled gaps together fell by about 3% at the same number of marked voxels, and nearly all
of that came from the wider window.

The index is counted in the grid of the whole volume, so `--num_parts`, `--bbox` and
`--batch_size` do not change which way a patch is mirrored. Alternating only helps where patches
overlap: with `--overlap 0` most voxels are predicted once, in one orientation.

Mirroring moves the voxels of a direction output, such as surface normals, but does not turn the
directions. `alternating` therefore refuses models with a target whose name or `task_type` contains
`normals`, `inplane_direction`, `nearest_component`, `structure_tensor`, `surface_frame` or `mutex_`.
Other direction outputs are not recognized, and `--tta_type mirroring` does not check for them.

### Region-of-interest inference

`--bbox` restricts the sliding window to one region of the volume, given in **global voxel
coordinates** as `"z0:z1,y0:y1,x0:x1"`. Ranges are half-open (`z0` included, `z1` excluded),
and either bound may be omitted to reach the volume edge:

```bash
vesuvius.predict --model_path hf://scrollprize/surface_recto \
    --input_dir s3://vesuvius-challenge-open-data/PHercParis4/volumes/<volume>.zarr --input_anon \
    --output_dir /tmp/logits \
    --bbox "2000:2200,1000:1200,1000:1200"

# open bounds: from z=1000 to the end, all of y, up to x=2000
vesuvius.predict ... --bbox "1000:,:,:2000"
```

Patch coordinates stay in the global frame, so `blend_logits` and `finalize_outputs` need no
extra flags — the merged output lands at the same absolute position it would have had in a
full-volume run. The requested ROI is recorded in the logits store's `bbox` attribute.

This matters most when streaming a remote volume: only the chunks intersecting the ROI are
ever fetched, so a small region of a multi-terabyte scroll costs seconds of network instead
of hours. It is also the practical way to iterate on a model, inspect one column of text, or
reproduce a result on a laptop.

Notes:
- `--num_parts`/`--part_id` split the ROI's Z extent (not the whole volume), so distributed
  runs stay balanced when a bbox is active.
- An ROI smaller than the model patch size along an axis is grown to the patch size and
  shifted back inside the volume, so the model always sees a full patch.
- Bounds are clamped to the volume; a bbox entirely outside it is an error.

### Blending in memory

For a region that fits in RAM, `--blend_in_memory` replaces stages 1 and 2 (or
`blend_and_finalize`) with one command. Instead of writing every patch's logits and reading
them back, `predict` keeps the two running sums the blend needs, sum(w * logits) and sum(w),
over the region the patches cover, and writes the finalized output when inference ends:

```bash
vesuvius.predict --model_path /path/to/model \
    --input_dir s3://vesuvius-challenge-open-data/<scroll>/volumes/<volume>.zarr --input_anon \
    --output_dir /tmp/unused --bbox "2000:2512,1000:1512,1000:1512" \
    --blend_in_memory /tmp/final.zarr
```

The output has the same shape, chunks, dtype and values as
`vesuvius.blend_and_finalize <output_dir> /tmp/final.zarr` on the logits the staged run would have
written. Where patches overlap, the float32 sums are added in patch order rather than in the
order the chunked blend visits them, so a voxel can occasionally differ by one uint8 step.

Memory: `(num_classes + 1) * 4` bytes per voxel of the region the patches cover, which is the
bbox grown by up to one patch on each side. For a 512³ bbox and the 2-class m7 surface model
(192³ patches) that region is 862 × 863 × 863 voxels, 7.2 GiB. `predict` checks this against the
available memory before inference starts.

With `--num_parts N --part_id I`, each part blends one Z slab of that region instead: the chunk
rows the patches cover are divided between the parts (the same chunk-row split
`blend_and_finalize --num_parts` uses), part `I` runs every patch that reaches into its slab,
including the ones that start in the slab below, and writes only the chunks of its slab. The parts
are independent jobs writing disjoint chunks of the same output. Part 0 creates the output before
inference; the others wait for it before starting inference. No part recreates the array when it
finishes, so they can finish in any order and together write exactly what a single process would.
Memory per part is
`(num_classes + 1) * 4` bytes per voxel of its slab, so more parts need less RAM each; the cost is
that a patch crossing a slab boundary is run by both parts.

Split in-memory runs require `--blend_run_id`: generate it once and pass the same value to every
part, including jobs submitted separately on other machines. Use a **new ID for every fresh run**.
Part 0 publishes that ID only after output creation succeeds; an existing array from an older run
does not release waiting parts. Do not run different runs concurrently against the same output.

`--blend_wait_timeout SECONDS` controls how long a part waits for initialization (default: 300).
Increase it for scheduler delays. It does not limit inference time, and a timeout stops that part
before inference begins. Wait for all parts to finish before consuming the output; the run marker
indicates initialization, not completion.

```bash
blend_run_id=$(python -c 'import uuid; print(uuid.uuid4())')
for i in 0 1 2 3; do
  vesuvius.predict ... --blend_in_memory /tmp/final.zarr --num_parts 4 --part_id "$i" \
    --blend_run_id "$blend_run_id" --blend_wait_timeout 3600 &
done; wait
```

## Stage 2 — `vesuvius.blend_logits`

Combine the partial logits by weighting overlaps with a Gaussian window. The command scans the `parent_dir` for matching `logits_part_*.zarr` and `coordinates_part_*.zarr` pairs.

```bash
vesuvius.blend_logits /tmp/logits /tmp/merged_logits.zarr \
  --num_workers 16 \
  --chunk_size 256,256,256
```

### Options

| Argument | Description |
|----------|-------------|
| `parent_dir` | Folder containing the per-part logits and coordinates Zarr stores.
| `output_path` | Destination Zarr for the merged logits.
| `--sigma_scale` | Controls Gaussian falloff (`patch_size / sigma_scale`, default `8.0`).
| `--chunk_size` | Spatial chunk size (`Z,Y,X`) for the merged Zarr. Leave unset to auto-pick.
| `--num_workers` | Number of worker processes. Defaults to `CPU_COUNT - 1`.
| `--compression_level` | Zarr compression level (0–9, default `1`).
| `--quiet` | Suppress verbose logging.
| `--patch_cache_mb` | Memory (MiB) each worker may use to reuse decoded patches across neighbouring chunks, e.g. `256` (default `0`, off). The output is the same either way.

The merged logits retain the same class/channel dimension as the individual parts.

## Stage 3 — `vesuvius.finalize_outputs`

Finalize logits into probabilities or masks and optionally build a multiscale pyramid. The command writes OME-NGFF metadata and (when requested) deletes the intermediate logits directory.

```bash
vesuvius.finalize_outputs /tmp/merged_logits.zarr /tmp/final_output.zarr \
  --mode binary \
  --threshold --threshold_value 0.3 \
  --delete_intermediates
```

`--threshold` toggles binarization on (default cutoff `0.5`). `--threshold_value T` overrides the cutoff with any value in `(0, 1)` and requires `--threshold`. The right cutoff is model-dependent and should come from validation — `0.3` above is illustrative, not a recommendation.

### Options

| Argument | Description |
|----------|-------------|
| `input_path` | Path to the blended logits Zarr (level `0` is the logits array).
| `output_path` | Destination multiscale Zarr root.
| `--mode` | `binary` (default), `multiclass`, or `surface_frame` (keeps 9-channel frame outputs; no thresholding).
| `--threshold` | Binarize the probability map. In `binary` mode cuts at the probability given by `--threshold_value` (default `0.5`). In `multiclass` mode emits the argmax channel. Ignored in `surface_frame` mode.
| `--threshold_value T` | Override the `--threshold` cutoff with `T` in `(0, 1)`. Requires `--threshold`. Binary mode only — rejected in `multiclass` since argmax ignores the cutoff.
| `--delete_intermediates` | Remove the source logits after a successful run.
| `--chunk_size` | Spatial chunk size for the output store (`Z,Y,X`). Defaults to the logits chunking.
| `--num_workers` | Worker processes for finalization (defaults to half of CPU cores).
| `--quiet` | Suppress verbose logging.

Without `--threshold`, binary mode outputs a single softmax foreground channel; multiclass mode writes one channel per class plus an argmax channel. `surface_frame` mode bypasses thresholding entirely and stores orthonormal 9-channel frames in float32.

## Full Remote Workflow Example

```bash
# 1. Run prediction on four machines (part IDs 0–3)
vesuvius.predict --model_path hf://scrollprize/surface_recto \
    --input_dir s3://vesuvius/input/Scroll1.zarr \
    --output_dir s3://vesuvius/tmp/logits \
    --num_parts 4 \
    --part_id 0 \
    --device cuda:0 \
    --zarr_compressor zstd \
    --zarr_compression_level 3 \
    --skip_empty_patches

# ...repeat for part_id 1,2,3 on other hosts...

# 2. Blend logits once all parts finish
vesuvius.blend_logits s3://vesuvius/tmp/logits s3://vesuvius/tmp/merged_logits.zarr \
    --num_workers 32 \
    --chunk_size 256,256,256

# 3. Finalize outputs (bare --threshold cuts at 0.5; add --threshold_value 0.3 for a different cutoff)
vesuvius.finalize_outputs s3://vesuvius/tmp/merged_logits.zarr s3://vesuvius/output/final.zarr \
    --mode binary \
    --threshold \
    --delete_intermediates
```

After finalization the destination Zarr contains a multiscale hierarchy (`0/`, `1/`, …) and a `metadata.json` file describing the inference run. Rechunk the output if you plan to serve it through a viewer that expects different chunk sizes.
