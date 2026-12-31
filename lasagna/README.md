# 2D TIFF layer UNet trainer

## Installation

Lasagna requires [`uv`](https://docs.astral.sh/uv/) and currently targets
Python 3.14. The recommended installer creates an editable virtual environment,
selects a driver-compatible official PyTorch build, and installs the fit
service, downloader, and full 2D/3D preprocessing stack.

The bootstrap compiles the sibling `volume-cartographer`, `vc_reader` and
`vc_object_store` packages from C++ source, and `uv` does not install system
C++ libraries. Install them first. On Ubuntu 24.04, with the Universe
component enabled (as root, for example in a container, run the commands
without `sudo`):

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential ca-certificates \
  curl git ninja-build pkg-config python3 libblosc-dev libblosc2-dev \
  libboost-dev libceres-dev libconcurrentqueue-dev libcurl4-openssl-dev \
  libeigen3-dev libjpeg-dev liblz4-dev libopencv-contrib-dev libopencv-dev \
  libpng-dev libsqlite3-dev libssl-dev libsuitesparse-dev libtiff-dev \
  libzstd-dev nlohmann-json3-dev qt6-base-dev zlib1g-dev
```

The C++ build takes about half an hour on a 16-thread CPU, and one compiler
process can use more than 4 GiB of memory. If the build is killed for lack of
memory, set `CMAKE_BUILD_PARALLEL_LEVEL` to a lower job count (for example `6`)
in the environment before running the bootstrap.

```bash
cd /path/to/villa/lasagna
python3 scripts/bootstrap_venv.py --venv .venv
source .venv/bin/activate
```

The bootstrap uses `nvidia-smi` to select a pinned official PyTorch build for
CUDA 12.8, CUDA 13.0, or CPU, then installs Lasagna. Override detection with
`--backend cpu`, `--backend cu128`, `--backend cu130`, or `--backend rocm`, for example:

```bash
python3 scripts/bootstrap_venv.py --venv .venv --backend cu128
```

AMD GPUs use the ROCm 7.2 build, which detection never selects: pass
`--backend rocm` (Linux x86_64 only). It needs read/write access to `/dev/kfd`
and `/dev/dri` (usually membership of the `render` and `video` groups), and
runs a smoke kernel on the default GPU, reporting GPU and wheel gfx targets
if the kernel fails.

Verify the selected PyTorch build and GPU access:

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

The install exposes these commands, including the native Fiberlet processor
packaged by the sibling Volume Cartographer Python distribution:

```bash
lasagna-fit-service --help
lasagna-prefill --help
lasagna-prefill-list --help
lasagna-preprocess --help
lasagna-preprocess integrate --help
lasagna-preprocess predict3d --help
las_manager --help
vc_fiberlets --help
```

The bootstrap installs Lasagna with `-e`, so changes in this checkout are
immediately visible in the environment without reinstalling. The distribution
also exposes the sibling Vesuvius Fiber packages and canonical `lasagna.*`
modules; direct and managed inference do not require `PYTHONPATH`.

### Inference manager

For Qualzz AFV V2 models and plain V/H probability Zarr output, see
[Qualzz AFV inference](docs/qualzz_afv_inference.md). This uses the same tiled
engine and GPU manager without writing Lasagna-schema metadata.

`las_manager` provides configuration, discovery, prefetch, and durable tmux
execution for managed Fiber and Lasagna inference. Initialize its XDG configuration, fill
in `cache_dir`, `output_dir`, `venv`, and one or more `snapshot_dirs`, then:

```bash
las_manager config init
${EDITOR:-vi} "${XDG_CONFIG_HOME:-$HOME/.config}/las_manager/config.toml"
las_manager fetch
las_manager volume ls --sample PHerc0332
las_manager snapshot ls
las_manager snapshot import /path/to/RUN/snapshots/best.pt --model-identifier OWNER/REPOSITORY
las_manager volume prefetch <volume> 1 --workers 512
las_manager inference run <snapshot> <volume> [scale]
las_manager las-inference <snapshot> <volume> [scale]
las_manager fiber-inference <snapshot> <volume> [scale]
las_manager inference ls
las_manager fiberlet run <completed-fiber-inference>
```

Fresh configs use `params` for Fiber inference defaults. Regular Lasagna uses
its checkpoint and CLI defaults, with `--devices all` supplied by the separate
`lasagna_params` array. The snapshot and volume remain required, while the
input scale defaults to OME-Zarr group 2. `las-inference` and
`fiber-inference` are backend-forcing aliases for `inference run`; all three
share the same launch path. Arguments after `--` remain available for
deliberate per-run overrides.

`inference run` returns as soon as its run directory and detached tmux session
are created. The tmux workflow performs automatic prefetch first and inference
second; use `las_manager run ls`, `las_manager tmux attach <run>`, or follow the
printed run directory's `run.log`. Passing `--no-prefetch` writes only the
source descriptor and lets the inference backend download missing chunks on
demand for its crop; this download belongs to the inference lifecycle.

### Cooperative full-volume GPUs

`las_manager` inference jobs automatically use the local cooperative GPU manager
(`incremental_release` capability required). Prefetch does not reserve GPUs.
The GPU phase uses one tile per forward pass and varies the **number of GPUs**,
not batch size or tile geometry. `--devices` limits the eligible devices; it is
not itself a reservation. CUDA ordinals are resolved to UUIDs before requesting
resources. An older manager fails capability negotiation; it is never bypassed
or restarted behind existing clients' backs.

CPU readers, caches, bounded queues, accumulators and output state persist when
the allocation changes. Removed GPU workers finish submitted tiles, return their
results and exit before release is acknowledged. Retained workers stay loaded;
only newly granted GPUs load a model. Full pause unloads all GPU workers; work
continues automatically after a new grant. Pyramid generation runs after GPU
workers have exited and release has been reported. A manager restart still
requires a GPU-only drain; the CPU pipeline remains intact. Communication errors
are logged and stop new tile admission, drain GPU workers and retry every five
seconds. No full-volume rescan is needed for these transitions.

Until a one-tile peak is measured, the conservative default requests a full
selected GPU's memory (the largest selected capacity on heterogeneous hosts).
To share GPUs, pass a **measured budget including CUDA overhead and reserve**
through `LASAGNA_GPU_MEMORY_GIB`, for example `46` only if that budget has been
verified for the chosen model/tile size. `LASAGNA_GPU_PRIORITY` defaults to `0`;
`VILLA_GPU_MANAGER_SOCKET` optionally selects a socket. These variables are
inherited by the inference runner. The worker limits Torch's allocator to the
grant minus 1 GiB reserved for non-allocator CUDA use; this is not a memory
calibration and an undersized user budget may still fail with OOM. Normalization
calibration must be performed separately, not inside cooperative inference.
Direct API/CLI callers can opt into the same behavior with `LASAGNA_COOPERATIVE=1`;
the manager launcher always sets it for volume inference, not Fiberlet jobs.

Current Fiber checkpoints carry their authoritative inference config, so no
separate config argument is needed. Direct inference uses the same rule:

```bash
python -m vesuvius.neural_tracing.fiber_trace_3d.infer \
  --input /path/to/volume.ome.zarr/1 \
  --output /path/to/artifacts/fiber.zarr \
  --checkpoint /path/to/snapshots/best.pt
```

Pass a config JSON as the optional positional argument only for a legacy
checkpoint without embedded config. Every run writes portable
`inference.json` next to the output manifest, including the exact Villa Git
commit in `inference.code_commit`.

Direct Lasagna checkpoints are listed under `lasagna/...` selectors and use
the same command shape:

```bash
las_manager inference run lasagna/<run>/<checkpoint.pt> <volume> 1 -- --devices all
```

The manager dispatches these to `preprocess_cos_omezarr predict3d`; both direct
and managed Lasagna inference write portable provenance.

New Fiber and Lasagna outputs default to the [compact schema v3](docs/volume_schema_v3.md):
one Zarr store, an embedded manifest, and resolution-based full-channel chunks.
Existing sidecar outputs remain resumable. For both Fiber and Lasagna, if any
populated store lacks a tiling marker, verify the original tile settings before
passing `--adopt-unrecorded-tiling` to resume. Fiber output declares
`validity_channel: chunks` (every stored chunk is a complete prediction; the
input region is widened to the output chunk grid) and rounds/clamps width to
uint8 base-volume voxels; `--blank-invalid` additionally zeroes the other
channels at zero presence, and `--no-width-uint8-base` keeps float widths.

Atlas/catalogue publication and manager Fiberlet discovery still require
legacy output until their v3 integration is available. For those workflows,
append `-- --output-format legacy` to the manager command. Direct inference
uses `--output-format legacy --output /path/to/fiber.lasagna.json`.

Commands and subcommands accept unique prefixes, so `las_manager sn l` is the
same as `las_manager snapshot ls`. Install path-aware Bash completion once with
`las_manager completion install`; it follows whichever registered venv's
`las_manager` is currently selected by `PATH`. Configuration, cache semantics,
and selector details are documented in [`docs/manager.md`](docs/manager.md).
Cached volumes, snapshots, runs, option values, and locally known OME scale
indices are completed contextually. A final `help` token shows help for the
longest recognized command prefix, for example `las_manager vol pre help`.

Managed Fiberlet preprocessing automatically resolves compatible published
regular Lasagna normals from the open-data catalogue and caches their manifest
and on-demand chunks under the configured manager cache. See
[`docs/manager.md`](docs/manager.md#whole-volume-fiberlet-jobs) for explicit
Atlas/local normal overrides and compatibility rules.

This installation currently expects the `villa` monorepo layout: Lasagna
packages the sibling `vesuvius/src` implementation, installs its declared
model dependencies, and installs the sibling Volume Cartographer Python
distribution with its `vc_fiberlets` command and the sibling `vc_object_store`
Python package, through which surfaces are exchanged. Copying only the `lasagna/`
directory is therefore not yet a supported standalone installation. On Linux,
the bootstrap selects an available GCC 13 or newer for that C++23 build unless
`CC` or `CXX` is already set.

### Prefill the PHerc scale-0 volumes

Volumes are not copied; their chunks are fetched into the vc_reader disk cache
that inference and the manager read through (`<cache_dir>/volumes` for a
managed setup). Pass a one-S3-URI-per-line list and the cache directory:

```bash
lasagna-prefill-list /ephemeral/hendrik/las_volumes/pherc_volumes.txt /path/to/cache/volumes
```

This processes one volume at a time with 64 parallel reads inside each volume
(`--connections`). A cancelled run resumes. The cache layout is vc_reader's:

```text
cache/volumes/
  s3/vesuvius-challenge-open-data/PHerc0125/volumes/
    20250821151825-9.362um-1.2m-113keV-masked.zarr/0/...
```

`lasagna-prefill` does the same for one volume, any set of levels and an
optional base-voxel region (`--bbox`, `--center`/`--radius`, `--zrange`).
Use `--dry-run` to inspect a list run without fetching:

```bash
lasagna-prefill-list /path/to/other-volumes.txt /path/to/cache/volumes --dry-run
lasagna-prefill s3://vesuvius-challenge-open-data/PHerc0125/volumes/example.zarr /path/to/cache/volumes --scales 0,1 --anon
```

CuPy remains an optional acceleration path and is not required for the
preprocessing commands above.

## Apple-silicon Macs (MPS) and CPU-only machines

The 3D fit runs on CUDA, on Apple-silicon GPUs and on the CPU. Pass `--device mps` or `--device cpu` to `fit.py`; for
the fit service, set `device` in the job config's `args`. The default stays `cuda`. Without CUDA the fit stops rather
than fall back silently; on a Mac its error names `--device mps`. PyPI's macOS PyTorch wheels include MPS. The
service's `/export_vis` takes `device` from its request body, also defaulting to `cuda`; VC3D's vis export doesn't set
it, so that export still needs a CUDA service.

How the volumes are read:
- **CUDA and ROCm** (`device.type == "cuda"`) keep the device-pointer chunk cache and its `.cu` kernels, unchanged.
- **Every other device** uses `sparse_pool_cache.PooledChunkGroupCache`:
  - it reads the same padded 34³ chunks into one pooled tensor, with an int32 slot table;
  - it samples them with Metal kernels on MPS;
  - otherwise it uses torch ops that follow the `.cu` kernels term by term.
  - On MPS the Metal and torch-ops samplers give bitwise identical results.

`LASAGNA_METAL` picks the MPS samplers, both the chunk cache's and the dense `grid_sample_3d_u8*`:

| value | MPS samplers |
|---|---|
| unset | Metal when the kernels compile (the chunk cache's must also pass a known-answer self-check); otherwise torch ops, with the reason printed once |
| `0` | torch ops |
| `1` | Metal, or an error |
| anything else | an error |

- The cache's start-up line names what runs: `sampler=metal`, `sampler=metal (contraction: compiler default)` (the
  compiler rejected the no-contraction pragma, so Metal isn't bitwise equal to torch ops), `sampler=torch
  (LASAGNA_METAL=0)` or `sampler=torch (metal unavailable: ...)`.
- A chunk-cache call its Metal kernels can't take, such as a dispatch beyond their size limits, falls back to torch
  ops with a warning. Under `LASAGNA_METAL=1` it raises instead.
- The dense Metal samplers have neither the self-check nor a size fallback: they run whenever their shader compiles.
  `LASAGNA_METAL=0` gives their torch ops.
- On the CPU only the chunk cache reads the variable: `1` raises there, as does an invalid value. The dense samplers
  ignore it off MPS, and CUDA never reads it.

What to expect:
- **Memory.** Nothing is evicted: every chunk a fit touches stays loaded until the fit ends, as with the CUDA cache.
  - A loaded chunk costs 39 KB per channel (34³ uint8 with its halo).
  - On a Mac this is the machine's RAM.
  - The cylinder initialisation (`configs/init_cyl.json`) keeps touching new chunks as its shells move. On PHerc0826
    with `--model-h 300` (on the CPU) it loaded about 20 chunks per channel per iteration, reaching about 10,500
    chunks per channel and a 1.9 GB process footprint after 250 iterations. Its full step counts keep growing past
    that.
  - A 1,500-step refine with the cos data loss on a 17×553 mesh peaked at 1.7 GB on the CPU and 3.5 GB on MPS
    (process footprint, which on MPS includes the GPU's buffers). 60-iteration runs of the same refine, on meshes up
    to 33×1105, stayed at or below 1.5 GB on the CPU and 2.4 GB on MPS.
- **Speed.** On MPS the fit is bound by per-operation overhead across the whole optimisation, not only by sampling.
  It pays off on larger meshes. On a 64 GB M5 Pro, a refine with the cos data loss ran faster on MPS (Metal) than on
  4 CPU threads at about 144k samples per call (31 vs 46 ms per iteration) and 4.8x faster at about 583k (33 vs
  157 ms). At about 23k the CPU was faster (14 vs 29 ms), and so is the cylinder initialisation.
- **`cyl_outside`.** It builds a C++ extension that needs the Eigen headers and libigl 2.6 or newer (for
  `WindingNumberAABB<Scalar, Index>`; volume-cartographer pins commit ae8f959e in `cmake/FetchLibigl.cmake`), on every
  platform. Point `LIBIGL_INCLUDE_DIR` and `EIGEN_INCLUDE_DIR` at them. The build needs more than 5.6 GB of RAM.

## Fitting published predictions without downloading them

`fit.py --input` takes a local `.lasagna.json` or the `https://` / `s3://` URL of a published one. Group paths that
are relative resolve against the manifest's own directory, as in VC3D's loader. A local manifest may also give a
group as an absolute URL. Chunks are streamed through `vc_reader` and cached, and no AWS credentials are needed for
the open-data bucket. For example, an Offset fit from a start surface on the published PHerc0139 predictions:

```bash
python fit.py configs/offset.json ext.json --device cpu \
  --input https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/representations/predictions/lasagna/20260102150214-lasagna-20260419180421-L2/PHerc0139-20260102150214-lasagna-20260724.lasagna.json \
  --tifxyz-init start.tifxyz --out-dir out --model-output out/model.pt
```

`ext.json` names the external surface and its offset, for example
`{"args": {"model-init": "ext"}, "external_surfaces": [{"path": "start.tifxyz", "offset": 1.0}]}`.
The fit saves `--input` in its checkpoint and tifxyz metadata, so a manifest URL with embedded credentials or a
query string (such as a presigned URL) is refused before anything is fetched. A remote manifest can't be saved back,
and it can't use paths that only make sense next to a local copy.

## Design decisions

- Minimal dependencies: PyTorch, tifffile, TensorBoard, single in-repo U-Net implementation.
- Use multi-layer TIFF stacks where each layer is treated as an independent 2D sample.
- Supervision from label TIFFs with three-valued encoding:
  - `0` → target intensity 0, contributes to loss.
  - `1` → target intensity 1, contributes to loss.
  - `2` → ignored (no loss contribution).
- Train on random 256×256 crops (patches) sampled per layer to normalize varying input sizes; the patch size is configurable in [`TiffLayerDataset`](train_unet.py:11).

## Project structure

- [`train_unet.py`](train_unet.py)
  - [`TiffLayerDataset`](train_unet.py:11): iterates over all layers in each multi-layer TIFF pair from `images/` and `labels/`, returning a random square patch (default `256×256`) per sample.
  - [`UNet`](train_unet.py:94): small 2D U-Net for single-channel input and output (values in `[0, 1]`).
  - [`masked_mse_loss`](train_unet.py:143): implements the label semantics (0 → 0, 1 → 1, 2 → ignore).
  - [`train`](train_unet.py:170): basic training loop with Adam, masked MSE, and TensorBoard logging.
  - [`main`](train_unet.py:215): CLI entry point for configuring paths and hyperparameters.

Expected data layout (relative to the project root):

```text
images/
  sample_001.tif
  sample_002.tif
labels/
  sample_001_surface.tif
  sample_002_surface.tif
```

Each image TIFF in `images/` must have a matching label TIFF in `labels/` with identical number of layers and filename pattern:

- image: `sample_XYZ.tif`
- label: `sample_XYZ_surface.tif`

## Supervision utilities (gen_post_data)

- [`gen_post_data.py`](gen_post_data.py) provides:
  - A CLI tool to generate various TIFF visualizations (`vis.tif`, `vis_monotone*.tif`, `vis_labels_cc*.tif`, `vis_frac_pos*.tif`) for a single label layer, useful for debugging geometry and supervision.
  - A planned importable API that computes the same fractional-order supervision used in `vis_frac_pos.tif`, plus connected-component masks, directly from tensors.

Planned module API (for later integration into training):

- A single function (name TBD) that, given a batch of label maps as a PyTorch tensor of shape `(N, H, W)` (values in `{0, 1, 2}` with `2` = ignore), will compute:

  - `frac_pos`: float32 tensor of shape `(N, H, W)`
    - Per-pixel fractional order along the inferred chain inside each valid large CC.
    - Pixels not participating in a valid chain are set to a negative sentinel (e.g. `-1`), matching the current `frac_pos` TIFF semantics.

  - `outer_cc_idx`: integer tensor of shape `(N, H, W)`
    - Encodes the *large outer* connected components that passed the current validity checks.
    - Each such CC is eroded by 16 pixels (in the 2D plane) before being written into `outer_cc_idx`.
    - Outside these eroded outer CCs, `outer_cc_idx` is `0`.
    - Inside them, `outer_cc_idx` takes values `1..K`, where indices are strictly increasing with no gaps: if a candidate CC is skipped by the geometric checks, its index is not used and the next valid CC reuses the next consecutive index.

  - `max_cc_idx`: integer scalar
    - The maximum CC index used across the entire batch, i.e. `max(outer_cc_idx)` over all `N` samples.
    - This allows downstream code to reason about the global number of outer CCs present in the batch.

The existing CLI behavior of [`gen_post_data.py`](gen_post_data.py) (reading a single TIFF, computing all intermediate fields, and writing visualization TIFFs next to the input) will be preserved by calling this function internally when the module is executed as a script.

## Dependencies

- `torch`
- `tifffile`
- `tensorboard` (via `torch.utils.tensorboard`)

## Running training

Example command:

```bash
python train_unet.py \
  --images-dir images \
  --labels-dir labels \
  --log-dir runs/unet \
  --run-name unet_baseline
```

Logs and checkpoints will be written into a timestamped subdirectory of `--log-dir`, for example:

```text
runs/unet/20251124_121207_unet_baseline/
```

## Exporting tifxyz (one per winding)

Export a fitted model snapshot (state_dict) into a directory of tifxyz surfaces:

```bash
python fit2tifxyz.py --input path/to/model_*.pt --output out_tifxyz/
```

This writes `out_tifxyz/winding_XXXX.tifxyz/` directories containing `x.tif`, `y.tif`, `z.tif`, and `meta.json`.

Notes:

- `x/y` are written in **original pixel units** by multiplying by `--downscale` (default 4.0).
- `--offset x y z` adds a global translation in original pixel/voxel units (for crop & z-start alignment).
- `meta.json` contains required `uuid` (a fresh random UUID per output surface, never derived from the dirname) and `type="seg"`.


## Exporting PLY (one per winding)

- Written automatically during visualization to: `vis/ply/winding_XXXX/<postfix>.ply`
- Connected grid mesh along the winding direction for every z slice (no skipping)


## Preprocessing: `preprocess_cos_omezarr.py`

Runs tiled UNet inference on an OME-Zarr volume and writes an 8-bit OME-Zarr with
cos, gradient-magnitude, direction, and validity channels.

The `predict3d` subcommand is the Lasagna cos/normal wrapper around the shared
3D tiled inference code in `tiled_predict3d.py`. It keeps the existing CLI,
manifest, fixed-depth circular Z accumulation, chunk-resume, and OME-Zarr pyramid
behavior; product-specific Lasagna logic remains in
`preprocess_cos_omezarr.py`.

To resume, use the same input location and checkpoint. The CLI checks the
resolved local path or remote URL and the checkpoint file digest before
reusing prediction chunks. A symlink to the original input works. Use a
new output path if the input data changes in place, since the location
check cannot detect that. If any populated store lacks a checkpoint or
input marker, use a new output path or pass `--adopt-unrecorded-identity`
only after verifying both the original checkpoint and input location.

Keep the same `--tile-size`, `--overlap` and `--border` when resuming,
even for a different crop. Overlap must cover both discarded borders
and be smaller than the tile size. For example, a border of 16 needs
at least 32 voxels of overlap. If any populated store lacks a tiling
marker, use a new output path or pass `--adopt-unrecorded-tiling` only
after verifying the original settings.

If both the identity and tiling markers are missing, both flags are
required. A later run can replace `inference.json` without writing
chunks, so a match there is insufficient. Neither flag overrides a
recorded mismatch.

Keep the original base dimensions when resuming. If you change
`--base-ref` or `--base-scale`, the resulting base shape and the shapes
of existing pyramid levels must still match. To change dimensions, use
a new output path.

Keep `--cos-scaledown` and `--scaledown` at their original values when
adding crops. A coarser pyramid level can contain pooled values that
differ from predictions made directly at that level. Use a new output
path to change a channel's native level.

For compact output, keep the same `--source-to-base` value and channel
set when resuming. To add or remove `--pred-dt`, use a new output path.
Omit `--ome-compressor` to keep each packed group's original compressor.
All levels of a group must use the same encoding. Rejected changes leave
the previous `inference.json` and pyramid levels intact.

Keep the same pyramid depth when adding crops. Reducing `--levels`
would leave stale values in coarser levels. Compact output can add
levels on resume, but legacy output and the `--pred-dt` staging store
require the original depth. The minimum depth imposed by the channel
scales still applies.

Keep the original `--ome-chunk` when resuming. A different value is safe
only if it gives the same spatial chunk sizes at every existing level
after clipping to the array dimensions. To change the grid, write to a
new output path.

Whole-volume predict3d can use every visible CUDA device through the shared
runner:

```bash
lasagna-preprocess predict3d ... --devices all
```

New packed Fiber and Lasagna `predict3d` uint8 arrays use lossless Delta3D
(`vc-delta3d`, its `fast` preset) at every pyramid level. It is smaller but
slower to write and read than Blosc/Zstd (`clevel=3`, byte shuffle), which
float32 arrays (Fiber `--no-width-uint8-base`) and `--output-format legacy`
use unless `--ome-compressor` says otherwise. Existing arrays keep their
compressor when inference resumes; for unpacked arrays a mismatch with
`--ome-compressor` is reported, and a packed output rejects it. Use
`--ome-compressor none` only when uncompressed compatibility output is
required.

Use a subset with `--devices cuda:0,cuda:2`. Input tiles are read in the
background through `vc_reader` outside GPU workers. The tile Cartesian product
is generated lazily and read-ahead is bounded independently from reusable GPU
shared-memory slots. `--slots-per-gpu` (default 2) controls GPU input/result
buffers; `--prefetch-tiles-per-gpu` (default 4) controls outstanding/ready input
tiles. The reader defaults to a 4 GiB memory cache and 16 threads, configurable
with `--input-cache-gib` and `--input-io-threads`. `--prefetch-workers` overrides
how many tile reads run at once. Existing `--device` selects single-device
inference, which also maintains bounded read-ahead during GPU forwards.

Add `--profile-pipeline` to a multi-device run for bounded loader/worker
diagnostics. It reports backend read service, active wall span, throughput and
effective outstanding-request concurrency, completion polling and ready-queue delay, shared-memory copy, CPU
conversion, compact integer H2D, CUDA conversion, adapter preprocessing, model inference, output/D2H, result
receipt, and commit time. Stage sums overlap across tiles/workers and are not
elapsed wall time. CUDA events add diagnostic overhead, so disable the flag for
final throughput measurements.

CUDA inference transfers source `uint8`/`uint16` tiles without CPU float
expansion and performs the historical normalization on-device in FP32. The CPU
fallback retains the NumPy conversion path. Model-specific AMP remains owned by
the model adapter; shared weighting, pyramid filtering, D2H results, and
accumulation remain FP32.

The same shared runner overlaps output flushing with subsequent inference using
one enlarged circular mmap ring and persistent spawned writer processes. Each
worker reopens the frozen mmap read-only and handles one output chunk, so no
band-sized RAM snapshot crosses process boundaries and each worker has an
independent Python GIL. `--flush-workers` defaults to the available CPU count
capped at 64; use
`--flush-workers 0` for the synchronous, immediate-release A/B baseline. Only
one flush batch may be outstanding, so the next frontier waits if writers fall
behind. The final `flush stats workers=... chunks=... work_sum=... wait=...`
line reports that backpressure.

Raw product rings default to float16, intentionally permitting small rounding
differences while halving product-ring backing. The shared geometric weight
ring and flush normalization remain float32; pass
`--product-accumulator-dtype float32` when float32 accumulation is required.

On multi-device runs, chunk accumulation is itself process-parallel. Persistent
workers add directly from retained result shared-memory slots into the rolling
mmap, with deterministic per-chunk ownership and FIFO update order.
`--accumulator-workers` defaults to the CPU count capped at 32; zero restores
the synchronous A/B baseline. The native `accumulator_add` module runtime-
dispatches an AVX-512F+F16C row kernel where available and uses a portable
fallback elsewhere; the package is never globally compiled for AVX-512.

The input is opened through `vc_reader`, so `--input` may be a local level
directory or a remote OME-Zarr level URL (`s3://bucket/volume.zarr/1`,
`https://.../volume.zarr/1`); there is no separate download step. A remote
level's chunks are cached decoded in `--input-disk-cache-dir` and reused by
later runs. `--input-disk-cache-gib` bounds that cache (least recently used
chunks are removed), which is how a full volume too large to keep is processed:

```bash
lasagna-preprocess predict3d ... --input s3://bucket/volume.zarr/0 \
  --input-disk-cache-dir /cache --input-disk-cache-gib 10240
python -m vesuvius.neural_tracing.fiber_trace_3d.infer ... \
  --input s3://bucket/volume.zarr/0 --input-disk-cache-dir /cache
```

Remote tiles are read ahead into the caches on `--input-connections` parallel
reads (default 64), up to `--read-ahead-tiles` (default 10,000) canonical tiles
ahead of the GPU; this read-ahead is separate from the much smaller
`--prefetch-tiles-per-gpu` array window. Sparse volumes are handled from a
per-z-plane chunk listing of the level (local directories and S3 alike), so
empty regions are skipped without reading them. Crops work with remote input;
only the crop's chunks are read. Interrupted runs keep the cache and can be
rerun directly.

### Multi-axis processing

The `--axis` flag controls which dimension is sliced through:

| `--axis` | Slice dim | 2D plane fed to UNet |
|----------|-----------|----------------------|
| `z` (default) | Z | Y x X |
| `y` | Y | Z x X |
| `x` | X | Z x Y |

`--scaledown` (default 4) applies **uniformly in all three dimensions** — both
the slice stepping and the plane downscale use the same factor. This means
1 output voxel = scaledown fullres voxels in every direction.

The crop (`--crop-xyzwhd`) is always in absolute input coordinates regardless of
axis.

Each per-axis output zarr has shape `(5, out_Z, out_Y, out_X)` with uniform
resolution: `full_size // scaledown` in every dimension.

Channels (identical for all axes):

| Index | Name | Encoding |
|-------|------|----------|
| 0 | `cos` | `clip(cos * 255, 0, 255)` uint8 |
| 1 | `grad_mag` | `clip(grad_mag * 1000, 0, 255)` uint8 |
| 2 | `dir0` | `clip(dir0 * 255, 0, 255)` uint8 |
| 3 | `dir1` | `clip(dir1 * 255, 0, 255)` uint8 |
| 4 | `valid` | 255 where processed, 0 otherwise |

Note: `dir0`/`dir1` represent gradient directions in the 2D plane perpendicular
to the slice axis. For axis=z these are YX-plane directions; for axis=y, ZX-plane;
for axis=x, ZY-plane.

### Fusion and integration (`integrate` subcommand)

After running preprocessing for all three axes, the `integrate` subcommand fuses
cos and grad_mag using estimated 3D surface normal weights, and copies per-axis
dir channels into a single output volume:

```bash
python preprocess_cos_omezarr.py integrate \
    --z-volume <Z_PREPROC>.zarr \
    --y-volume <Y_PREPROC>.zarr \
    --x-volume <X_PREPROC>.zarr \
    --output <FUSED>.zarr \
    --pred-dt <PRED_SURFACE>.zarr    # optional: distance-to-skeleton channel
```

Output channels:

| Index | Name | Source |
|-------|------|--------|
| 0 | `cos` | **fused** — normal-weighted average of z/y/x cos |
| 1 | `grad_mag` | **fused** — sum of z/y/x grad_mag / weight_sum |
| 2 | `dir0` | z-volume (YX-plane directions) |
| 3 | `dir1` | z-volume (YX-plane directions) |
| 4 | `valid` | z-volume |
| 5 | `dir0_y` | y-volume (ZX-plane directions, resized) |
| 6 | `dir1_y` | y-volume (ZX-plane directions, resized) |
| 7 | `dir0_x` | x-volume (ZY-plane directions, resized) |
| 8 | `dir1_x` | x-volume (ZY-plane directions, resized) |
| 9 | `pred_dt` | distance to skeleton (only if `--pred-dt` given) |

If only two axis volumes are provided the fusion falls back to z-only
cos/grad_mag (no normal estimation).

### Full pipeline example

```bash
VOLUME=<INPUT_VOLUME>.zarr/0
CKPT=<UNET_CHECKPOINT>.pt
CROP="<X> <Y> <Z> <W> <H> <D>"   # fullres coordinates

# 1. Preprocess each axis (same crop, same scaledown)
for ax in z y x; do
    python preprocess_cos_omezarr.py \
        --axis $ax \
        --input $VOLUME \
        --output ${ax}_cos.zarr \
        --unet-checkpoint $CKPT \
        --crop $CROP
done

# 2. Fuse into single volume (optionally with pred-dt)
python preprocess_cos_omezarr.py integrate \
    --z-volume z_cos.zarr \
    --y-volume y_cos.zarr \
    --x-volume x_cos.zarr \
    --output fused.zarr \
    --pred-dt <PRED_SURFACE>.zarr

# 3. Convert to VC3D OME-Zarr for visualization
python convert_fit_zarr_to_vc3d_omezarr.py \
    --input fused.zarr \
    --output-prefix vc3d
```

Step 3 produces one OME-Zarr pyramid per channel: `vc3d_cos.ome.zarr`,
`vc3d_grad_mag.ome.zarr`, etc. Each pyramid has 5 levels (configurable via
`--levels`) and reads `scaledown` from the input zarr metadata to place the
crop at the correct absolute position in the pyramid.
