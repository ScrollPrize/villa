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

`--bbox` normally keeps float32 sum and weight arrays for the whole box in RAM. With `--max-ram-gb` the same windows are evaluated in the same batches, but the result is streamed z-slab by z-slab into an OME-Zarr (`stos/tiled.py`), so a box of any size runs in bounded memory. `--bbox` is then given in level-0 voxels.

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
	--checkpoint /path/to/stos-25.57m-linear-fs4.pt \
	--volume s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr \
	--bbox 37248 5120 7552 38016 24832 30336 \
	--output-stride 4 --precision float32 \
	--max-ram-gb 8 --skip-empty --frame volume \
	--out /path/to/paris4_ink.zarr
```

**Exactness.** The output is bit-identical to `--bbox` without `--max-ram-gb` (same precision, same batch size), whatever the slab and tile sizes, with and without `--skip-empty`, and after an interrupted run is resumed. Checked on PHercParis4 (CPU and RTX 3080, fp32 and bf16, forced seams with ≥ 4 slab and tile boundaries: max |Δ| 0) and by the tests in `tests/ink_detection/test_stos_tiled_infer.py`. Bit-identity across y/x tiles holds because each tile evaluates exactly the batches the untiled run forms and keeps its share; with other batch compositions CPU kernels may round the last bit differently (≤ 1 grey level).

**Options.**

- `--frame box` (default) writes an array of the box size whose OME transforms place it over the CT (scale of the CT level, translation = box origin). `--frame volume` writes the full shape of the CT level the output lies on (level `--resolution` + 2 for stride 4), sparse (only chunks under the box are stored), with the CT's own transforms and no translation. Use `--frame volume` for tools that ignore OME translations, for example `vc_render_tifxyz --volume pred.zarr --group-idx 0 --scale-segmentation 0.25` to sample the prediction along a tifxyz mesh traced on the 2.4 µm volume.
- `--skip-empty` does not read input chunks whose voxels are all zero on CT level `--resolution` + 3 (masked air around the scroll). Exact for mean or max pyramids; on a box at the edge of PHercParis4 it read 27 of 84 chunks with the same output.
- `--resume` continues an interrupted run into the same `--out` (same command otherwise). A journal in the output records every finished slab; the run restarts at the first batch that reaches the first open slab, so the result equals an uninterrupted run. A resume with other settings is refused.
- `--retries 5` (default) repeats a read after a network error with backoff.
- `--shard I/N` computes the I-th of N z ranges into the same output (one process per GPU or machine, any order, no `--overwrite`); afterwards run the same command once with `--pyramid-only`. The result equals a single run.
- `--read-workers` and `--prefetch-rows` read a chunk row in parallel requests and further ahead. On a home connection they did not help (below), so the defaults are 1.

**Precision.** The CLI default `--precision bfloat16` on CUDA is fast, but on PHercParis4 its ink probability differs from float32 by up to 0.16 (mean 0.0016; 4.5 % of voxels by more than 0.01), concentrated at ink edges, while being only 1.36× faster. Use `--precision float32` when the output is used as labels.

**Speed and memory (RTX 3080, 10 GB, PHercParis4 2.4 µm, `--output-stride 4`).**

| Input | Precision, batch | MVox/s (level-0 voxels of the box) | VRAM peak | Host RAM |
|---|---|---|---|---|
| local copy | float32, 8 | 19.8 (`--bbox` without tiling: 20.6) | 0.93 GB | ≤ 3.5 GB |
| local copy | bfloat16, 16 | 23.3 | 1.59 GB | |
| S3, no disk cache, `--skip-empty` | float32, 8 | 14.8 | 0.93 GB | 6.7 GB (`--max-ram-gb 8`) |
| S3, overnight run, 345 GVox | float32, 8 | <!-- NACHT: MVox/s --> | | <!-- NACHT --> |

Batch 16 or 32 in float32 is not faster and differs from batch 8 by ≤ 1 grey level in 0.18 % of voxels; `cudnn.benchmark` changes nothing.

**Network use.** The public 2.4 µm volumes are stored uncompressed (`"compressor": null`, 1 byte per voxel; empty chunks are absent). On a 192 × 384 × 384 box (median of three rounds, each mode in its own process, no disk cache):

| Mode | Time | Downloaded |
|---|---|---|
| `--bbox` without `--max-ram-gb` (every window reads its own region) | 55.0 s | 880 MB |
| `--max-ram-gb` (each chunk read once per tile) | 4.4 s | 104 MB |
| `--max-ram-gb --skip-empty` | 4.9 s | 86 MB |

On a large box the tiled run reads about 1.6 bytes per level-0 voxel of the box (the box plus the window margin), so each MVox/s needs about 1.6 MB/s: at 15 MVox/s the run downloads about 23 MB/s. Parallel requests (4, 8 or 16) changed neither speed (14.8 to 15.1 MVox/s) nor GPU load (62 to 64 %), so the connection, not the GPU, was the limit.

**Whole scrolls.** Time on one RTX 3080 at 18 MVox/s over the occupied chunks only (`--skip-empty`; occupancy from the level-5 pyramid), and the download that implies:

| Volume (2.4 µm) | Level-0 shape | Occupied | 1 GPU | 4 GPUs (`--shard`) | Download |
|---|---|---|---|---|---|
| PHerc1667 | 37076 × 15229 × 15229 | 24 % | ≈ 32 h | ≈ 8 h | ≈ 2.1 TB |
| PHerc0332 | 33592 × 15761 × 15761 | 24 % | ≈ 30 h | ≈ 8 h | ≈ 2.0 TB |
| PHercParis4 | 75784 × 32693 × 32693 | 26 % | ≈ 13 days | ≈ 3.4 days | ≈ 21 TB |

The stride-4 output compresses well: a 3.6 GVox box with ink wrote 19 MB (all levels).

**Harvesting labels.** stos output is a natural source of pseudo-labels for 2D and 3D ink models. Regions reserved by the current prize rules must not be used for that (see the 3D Ink Detection Prize terms on scrollprize.org, which reserve the highest-z third of the Grand Prize volumes); this tool does not enforce it.

<!-- E: Bild der Ausgabe in VC3D über dem CT (Screenshot So 06.12.) -->
<!-- E: Abschnitt "Harvesting: from tiled inference to surface images" (End-to-End-Beleg: vc_render_tifxyz vs --tifxyz, Korrelation/IoU/Versatz) -->
