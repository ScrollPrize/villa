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

## Held-out surface benchmark (PHerc0841)

`surface_benchmark` scores a checkpoint against the organisers' human ink labels for PHerc0841. The scroll is not in stos's training data or among the 3D Ink Detection Prize's reserved scrolls, and inkbench's training-exposure table lists no reader trained on it. It has a 2.403 µm and a 9.366 µm scan, so one run measures how a model reads ink at both resolutions on the same papyrus:

- The evaluation points are the 2.403 µm mesh grid points (one every 48 µm) of the three labelled segments where both the supervision and validation masks are set. This is inkbench's `p0841` `human_strict_exact` region. The same uv point on each segment's 9.366 µm mesh places it in the 9.366 µm scan.
- The model is read at the mesh point, and as the maximum over offsets along the mesh normal: −16 to +16 voxels in steps of 4 at 2.403 µm, and −4 to +4 at 9.366 µm. That is about 0.4 of the sheet spacing either side. No labels are used to choose an offset.
- AUC is computed per segment and averaged. The three segments overlap on one patch, so they are three meshes of one region rather than independent samples.

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.surface_benchmark \
	--checkpoint stos-25.57m-linear-fs4.pt \
	--out scores.json
```

The default points are six 5 mm tiles (60,213 points; about 12 GB read from the 2.403 µm scan). `--tiles all` scores every labelled point (about 26 GB). `--reference-dir` adds a 2D reader's predictions on the 9.366 µm renders to the same table, and `--volume SCAN=PATH` reads a local copy of a scan.

For `stos-25.57m-linear-fs4.pt`, with Reader V3 on its 9.366 µm renders as the 2D reference, the mean AUC over the three segments is:

| | AUC |
|---|---:|
| stos @ 2.403 µm, mesh point | 0.571 |
| stos @ 2.403 µm, band max | 0.610 |
| stos @ 9.366 µm, mesh point | 0.541 |
| stos @ 9.366 µm, band max | 0.536 |
| Reader V3 (2D, 9.366 µm renders) | 0.877 |
