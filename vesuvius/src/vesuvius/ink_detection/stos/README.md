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

Add `--output-stride 4` to predict the 3D ink around that surface instead, as a sparse OME-Zarr over the whole volume (`--surface-margin`, default 32, selects the cells of `--step` voxels that come within that many voxels, along each axis, of a surface vertex; they are computed and stored whole, so the ink ends unevenly, usually beyond the margin, but sooner where vertices lie far apart):

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.infer \
	--checkpoint /path/to/checkpoint.pt \
	--volume /path/to/volume.zarr \
	--tifxyz /path/to/segment \
	--output-stride 4 --surface-margin 32 \
	--out /path/to/ink.zarr
```

Opened as an overlay volume in VC3D, the ink follows the surface while it is edited, as long as it stays within the margin. The CT must declare OME transforms, as the open data does, and the overlay sampling should be trilinear. With `--resolution` above 0, `--scale` and `--surface-margin` are in voxels of that level. Voxels hold logits, not probabilities: `128` is probability 0.5, `12.7` levels are one logit, `0` means that nothing was computed there or that the CT is missing, not that there is no ink. Voxel `j` lies on CT voxel `4j`, the model's own lattice.
