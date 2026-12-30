# stos

`stos` trains and runs a 3D U-Net that predicts ink directly in 3D CT volumes from sparse 3D scribble labels.

## Pretrained checkpoint and labels

- Checkpoint: [`scrollprize/stos`](https://huggingface.co/scrollprize/stos) (`stos-25.57m-linear-fs4.pt`)
- 6-scroll training labels and manifest: [`hf://buckets/scrollprize/datasets/stos`](https://huggingface.co/buckets/scrollprize/datasets/tree/stos)
- `PHerc1667` two-faced boundary and face dataset: [`hf://buckets/scrollprize/datasets/pherc1667-two-faced`](https://huggingface.co/buckets/scrollprize/datasets/tree/pherc1667-two-faced)

## Label format

Ink labels are stored as a Parquet file with one row per scribble in each scroll's native level-0 `zyx` coordinates:

| Column | Type | Description |
|---|---|---|
| `scroll` | `string` (optional) | Scroll name when one file holds several scrolls |
| `scribble_id` | `string` (optional) | Unique ID per scribble (used to link grown pseudo-scribbles) |
| `label` | `string` | `ink` (positive) or `no_ink`, `verso`, `verso_fibre`, `air` (negative); alternatively pass a boolean or float `[0, 1]` `ink` column |
| `grown` | `bool` (optional) | `false` for seed scribbles (default), `true` for grown pseudo-scribbles (never tube-expanded) |
| `parent_id` | `string` (optional) | Parent `scribble_id` for `grown = true` rows, `null` for non-grown rows |
| `points_zyx` | `list<list<float32>[3]>` | 3D scribble points `[z, y, x]` in level-0 voxels |

For multi-scroll training, pass a JSON manifest mapping each scroll to its volume and Parquet file:

```json
[
	{
		"name": "PHerc1667",
		"scroll": "PHerc1667",
		"volume": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
		"labels": "/path/to/ink_scribbles.parquet",
		"resolution": 0,
		"weight": 0.5,
		"cache_dir": "/tmp/vc_cache/PHerc1667",
		"cache_max_gb": 50
	}
]
```

## Train

Train on one scroll:

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.train \
	--run /path/to/run \
	--volume /path/to/volume.zarr \
	--labels /path/to/ink_scribbles.parquet \
	--scroll PHerc1667
```

Train on several scrolls with DDP across eight GPUs, preloading labeled CT chunks once into shared RAM per host:

```bash
uv run --extra models torchrun --nproc_per_node=8 -m vesuvius.ink_detection.stos.train \
	--run /path/to/run \
	--manifest /path/to/scrolls.json \
	--batch-size 8 \
	--parts 1 \
	--workers 4 \
	--preload-ram \
	--compile
```

Key flags:

- `--stem strided --field-stride 4` (default) or `--stem unet --field-stride 1` for native resolution readout.
- `--ink-head prototypes` (default) or `--ink-head linear`.
- `--tube-radius 1.0` (default) deterministically rasterizes non-grown polylines into 1-voxel-radius 3D tubes on load and drops contested voxels between opposite labels. Pass `--tube-radius 0` to use raw points.
- `--papyrus-threshold 0.25` (default) drops query voxels below that normalized CT intensity for papyrus categories (`ink`, `no_ink`, `verso`, `verso_fibre`) so tubes on a sheet edge do not supervise air voxels. Labels with `label = "air"` are kept. Pass `--papyrus-threshold 0` to disable this filter.
- `--init-from /path/to/checkpoint.pt` loads the checkpoint's EMA teacher weights into both student and teacher with a fresh optimizer and schedule starting at update `0`. Use `--resume` instead to continue an interrupted run with its saved optimizer state and update counter.
- `--ink-anchor-share 0.50` and `--ink-loss-share 0.50` set the positive (`ink`) share separately for crop anchoring and per-crop query loss weighting (remaining share is split across present negative categories `no_ink`, `verso`, `verso_fibre`, and `air`).
- Anchor sampling weights each scribble by `sqrt(min(count, 100))` across all seed and grown scribbles, and per-crop loss weighting uses per-scribble `1 / count` weights with the configured `--ink-loss-share` and negative category shares (`30 : 10 : 5 : 5` across `no_ink`, `verso`, `verso_fibre`, and `air`, renormalized over present categories).
- `--preload-ram` (with optional `--preload-max-gb` and `--preload-threads`) preloads every Zarr chunk around the labeled points once on `local_rank=0` into shared memory so all ranks and workers read from RAM without duplicating memory.

## Grow pseudo-scribbles

Grow oriented-face, half-sheet-bounded pseudo-scribbles around seed scribbles from a trained checkpoint and write a single combined Parquet file:

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.grow \
	--checkpoint /path/to/checkpoint.pt \
	--volume /path/to/volume.zarr \
	--labels /path/to/scribbles.parquet \
	--scroll PHerc1667 \
	--radius 64 \
	--per-band-limit 512 \
	--out /path/to/scribbles_and_grown.parquet
```

Growth walks sideways along one oriented CT face (normal change `<= 30°`, within `60°` of the scribble's median face normal), steps inward opposite the normal up to `--column-depth 12` voxels without crossing the sheet midline, gates by teacher probability (`--high-threshold 0.8` for ink, `--low-threshold 0.1` for non-ink), enforces a `--veto-radius 4` voxel veto around opposite-label seed voxels, assigns shared voxels to the nearer parent, and caps each geodesic band (`16`, `32`, `64`, ...) at `--per-band-limit 512` voxels (`1,536` at `R = 64`). Pass `--exclude /path/to/heldout.parquet --exclude-margin 256` to keep grown voxels away from held-out regions, or `--grown-only` to save only the grown rows.

## Run inference

Predict a 3D OME-Zarr probability volume over a `zyx` bounding box (pass `--output-stride 4` to write directly on the CT level-2 pyramid grid, centered at `4j + 1.5` via a `+3/8`-cell trilinear shift):

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
	--checkpoint /path/to/checkpoint.pt \
	--volume /path/to/volume.zarr \
	--bbox 1000 1000 1000 1512 1512 1512 \
	--out /path/to/pred.ome.zarr
```

Predict onto a `.tifxyz` surface:

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
	--checkpoint /path/to/checkpoint.pt \
	--volume /path/to/volume.zarr \
	--tifxyz /path/to/segment \
	--out /path/to/pred.tif
```

## Large boxes: tiled inference

`--bbox` normally keeps float32 sum and weight arrays for the whole box in RAM. With `--max-ram-gb` the same windows are evaluated in the same batches, but the result is streamed z-slab by z-slab into an OME-Zarr (`stos/tiled.py`), so the buffers it holds depend on the tile and slab size, not on the box (two overnight boxes of 345 and 339 GVox from S3 with `--max-ram-gb 12`: peak RSS 11.6 and 10.4 GiB). `--bbox` is given in voxels of `--resolution`, as without `--max-ram-gb`. Before anything is created, replaced or read, the run checks that its planned buffers (open float32 slabs and buffered input rows, including batches that span several window z rows, plus a fixed 1.5 GB for model and interpreter) fit the budget, and refuses otherwise. The budget sizes these buffers; it is not a cap on process memory: the model's activations for a batch are covered only by the fixed 1.5 GB, so with small budgets peak RSS can exceed `--max-ram-gb` (leave headroom, more with larger batches).

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
	--checkpoint /path/to/stos-25.57m-linear-fs4.pt \
	--volume s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \
	--bbox 37248 5120 7552 38016 24832 30336 \
	--output-stride 4 --precision float32 \
	--max-ram-gb 8 --skip-empty --frame volume \
	--out /path/to/paris4_ink.zarr
```

**Exactness.** The output is bit-identical to `--bbox` without `--max-ram-gb` (same precision, same batch size), whatever the slab and tile sizes, with and without `--skip-empty`, and after an interrupted run is resumed. Checked on PHercParis4 (CPU and RTX 3080, fp32 and bf16, forced seams with ≥ 4 slab and tile boundaries, and on the GPU with 9 and 16 forced y/x tiles that read 1 848 and 2 814 windows of neighbouring tiles: max |Δ| 0; a 345 GVox run killed with `kill -9` after 25 min and resumed matched an uninterrupted control bit for bit over 10 slabs, 0.7 GVox) and by the tests in `tests/ink_detection/test_stos_tiled_infer.py`. Bit-identity across y/x tiles holds because each tile evaluates exactly the batches the untiled run forms and keeps its share; with other batch compositions CPU kernels may round the last bit differently (≤ 1 grey level).

**Options.**

- `--frame box` (default) writes an array of the box size; `--frame volume` writes the full shape of the CT level the output lies on (level `--resolution` + 2 for stride 4), sparse (only chunks under the box are stored). In both, the OME transforms (CT units and axes) place every voxel at the centre of the input it was computed from: stride-4 voxel `j` covers input voxels `4j … 4j+3`, so its centre is `4j + 1.5`, and pyramid level `k` (block means) is centred at `4·2^k·j + (4·2^k − 1)/2` (plus the box origin for `--frame box`). vc_reader places every level of the output correctly, and so does VC3D since [#2894](https://github.com/ScrollPrize/villa/pull/2894) (merged 2026-12-10), which maps an overlay into the base view through both volumes' OME transforms. Older VC3D builds (before #2894) place an overlay volume by the overlay's own level-0 voxel grid and ignore the absolute scale and translation of its first dataset, so over a full-resolution CT a stride-4 output appears four times too small. Workaround for those older builds (checked on PHercParis4 for a `--frame volume` output from input level 0; a `--frame box` output also needs its box origin, so use `--frame volume` for VC3D): open the volume package (e.g. *Open Sample* PHercParis4), attach the CT as a remote zarr with `#vc-base-scale=2` appended to its URL, which makes its level 2 the working level 0, the same grid as the output's level 0; then attach the output and choose it as overlay. Coordinates (Focus) are then level-2 voxels, i.e. level-0 coordinates divided by 4.
- Tools that ignore OME transforms sample index `x / 4` for a level-0 position `x`, 1.5 level-0 voxels (3.6 µm at 2.4 µm) before the true centre `(x − 1.5) / 4`. For example, `vc_render_tifxyz --volume pred.zarr --group-idx 0 --scale-segmentation 0.25` on a `--frame volume` output: to sample exactly, render a copy of the tifxyz mesh with 1.5 subtracted from its x, y and z coordinates (invalid vertices stay −1).
- `--checkpoint-um 2.4` (default) is the CT voxel size the checkpoint was trained on. The run warns when the level `--resolution` of `--volume` (voxel size read from the volume name) differs from it by more than 1/6, e.g. the released 2.4 µm checkpoint on a 9 µm volume. For weights trained on another resolution, pass it (e.g. `--checkpoint-um 9.362`); it only controls this warning and changes no output.
- `--skip-empty` (S3 only) lists which input chunks the bucket holds (through vc_reader's `ObjectStore`: one prefix per (z, y) chunk row of the box in parallel, or one paged listing per z row for wide boxes, whichever a cost estimate says is cheaper; the next z row is listed while the current one is read) and does not request the absent ones. Open Data CT stores no empty chunk, and an absent chunk reads as the fill value anyway, so the output is unchanged; what it saves is the request for each absent chunk: on a box at the scroll edge (192 × 384 × 768 at x 8800, 41 of 84 chunks absent) the run took 7.0 instead of 11.8 s from S3 (median of three, same bytes, same output). It does not use a coarse pyramid level: a block mean rounds sparse voxels to zero, so a coarse map cannot prove that the fine input is empty. Local stores are always read in full (a local listing can be incomplete after a filesystem error without saying so), as are stores that cannot be listed; the log says which mode is active.
- The output records what it was created for (input store and level, box, grid, batch, precision, model weights, frame, and the physical frame its metadata states: transforms per level, axes and units) in its `.zattrs` (`stos_tiled`). A URL is recorded without credentials (user info and query are removed, e.g. a token) plus a SHA-256 of the full URL, so sources that differ only in their query stay distinct; logs, retry and error messages are redacted the same way. `--resume` checks that record first and refuses a different input, box, setting or physical frame. The output is created in a sibling directory of its own and renamed into place once group, arrays and journal exist, so a start interrupted while creating leaves no output.
- `--resume` continues an interrupted run into the same `--out` (same command otherwise). A journal in the output records every finished slab; the run restarts at the first batch that reaches the first open slab, so the result equals an uninterrupted run. Slabs whose windows are all masked are recorded as finished too.
- `--retries 5` (default) repeats a read after a network error with backoff.
- `--read-workers` and `--prefetch-rows` read a chunk row in parallel requests and further ahead. On a home connection they did not help (below), so the defaults are 1.

**Precision.** The CLI default `--precision bfloat16` on CUDA is fast, but on PHercParis4 its ink probability differs from float32 by up to 0.16 (mean 0.0016; 4.5 % of voxels by more than 0.01), concentrated at ink edges, while being only 1.36× faster. Use `--precision float32` when the output is used as labels.

**Speed and memory (RTX 3080, 10 GB, PHercParis4 2.4 µm, `--output-stride 4`).**

| Input | Precision, batch | MVox/s (level-0 voxels of the box) | VRAM peak | Host RAM |
|---|---|---|---|---|
| local copy | float32, 8 | 19.8 (`--bbox` without tiling: 20.6) | 0.93 GB | ≤ 3.5 GB (peak RSS) |
| local copy | bfloat16, 16 | 23.3 | 1.59 GB | |
| S3, two overnight boxes (345 and 339 GVox, 69 % occupied), absent chunks skipped¹, `--max-ram-gb 12` | float32, 8 | 20.2 and 21.6 over the box, 14.0 and 14.7 over its occupied chunks | 0.93 GB | 11.6 and 10.4 GiB (peak RSS) |

¹ Measured before `--skip-empty` switched from a coarse pyramid map to the store listing. On these boxes both skip exactly the same chunks: none of the 101,398 chunks the map skipped exists on S3. The speed over the whole box is higher than over the occupied chunks only because the inference skips windows without input anyway.

The tiled run is about 4 % slower than `--bbox` from a local copy (19.8 vs 20.6 MVox/s). Not measured separately; most likely the uint8 conversion, compression and write of each finished slab, which run in the main thread between batches. Batch 16 or 32 in float32 is not faster and differs from batch 8 by ≤ 1 grey level in 0.18 % of voxels; `cudnn.benchmark` changes nothing.

**Network use.** The public 2.4 µm volumes are stored uncompressed (`"compressor": null`, 1 byte per voxel; empty chunks are absent). On a 192 × 384 × 384 box at (37800, 15488, 15488) (float32, batch 8, no disk cache, each run in its own process, median of three rounds; bytes from vc_reader's own counter; time includes opening the volume; all runs bit-identical):

| Mode | Time | Downloaded |
|---|---|---|
| `--bbox` without `--max-ram-gb` (every window reads its own region) | 28.2 s | 411 MB |
| `--max-ram-gb` (each chunk read once per tile) | 7.5 s | 101 MB |
| `--max-ram-gb --skip-empty` | 6.5 s | 101 MB, plus 1 MB for 16 listing requests |

This box is fully occupied, so `--skip-empty` has nothing to skip; it shows the cost of the listing (the reader waited 1.4–1.6 s for it). On the edge box above it did not request 41 of 84 chunks and took 7.0 instead of 11.8 s.

On the two overnight boxes (896 × 19200 × 19712 and 768 × 19712 × 22784 level-0 voxels, absent chunks skipped¹, 4.4 and 4.8 h) the tiled run downloaded 1.20 and 1.27 bytes per level-0 voxel of the box, or 1.75 and 1.83 per voxel of the occupied chunks (the box plus the window margin; the second box includes the part recomputed after the kill test), at 25.9 and 25.6 MB/s with 0 retried reads (machine-wide counter, nothing else used the network; on the small box above the machine counter was 2–3 % above the process count). The GPU was busy 72 % of the time. So each MVox/s over occupied chunks needs about 1.75 MB/s, and a home connection of about 25 MB/s, not the GPU, sets the speed from S3. Parallel requests (4, 8 or 16) changed neither speed (14.8 to 15.1 MVox/s) nor GPU load (62 to 64 %) on a smaller box (measured with the earlier `--skip-empty`).

**Whole scrolls.** Time over the occupied chunks only (windows without input are not computed; occupancy from the level-5 pyramid) on one RTX 3080, from a local copy at 19.8 MVox/s and from S3 at the 14.7 MVox/s measured overnight (≈ 25 MB/s), and the download at 1.75 bytes per occupied voxel:

| Volume (2.4 µm) | Level-0 shape | Occupied | 1 GPU, local copy | 1 GPU, S3 at 25 MB/s | Download |
|---|---|---|---|---|---|
| PHerc1667 | 37076 × 15229 × 15229 | 24 % | ≈ 29 h | ≈ 39 h | ≈ 3.6 TB |
| PHerc0332 | 33592 × 15761 × 15761 | 24 % | ≈ 28 h | ≈ 37 h | ≈ 3.5 TB |
| PHercParis4 | 75784 × 32693 × 32693 | 26 % | ≈ 12 days | ≈ 16 days | ≈ 36 TB |

The stride-4 output compresses well: each overnight box (≈ 340 GVox of input) wrote 1.2 GB (all levels).

**Harvesting labels.** stos output is a natural source of pseudo-labels for 2D and 3D ink models. Regions reserved by the current prize rules must not be used for that. The [3D Ink Detection Prize terms](https://scrollprize.org/prizes#3d-ink-detection-prize) reserve the highest-z third of each 8–9 µm volume listed under the 2027 Grand Prize, plus any other scan, at any resolution, covering the same physical region, and no data from them may be used for training in any form, including pseudo-labels. This tool does not enforce it; check the current terms before harvesting.
