# Atlas Surface Training & Inference

Run from the Vesuvius Python environment with the matching `dinovol` source on
`PYTHONPATH`. Update `out`, `index_path`, `cache_dir`, and `resume`/`warm_start`
paths for your host.

## Active Config

- **`atlas30k_coarse_pyramid_18k_coarse48_10k.json`** — Atlas v15 shared-backbone
  coarse-to-fine 2× residual phase pyramid (`coarse_pyramid_2x=true`,
  `coarse_48_heads=true`) trained on ATLAS-30K with 48³ coarse `phi` and `Q`
  heads, coarse integer-locking, 192³ `PooledPhasorHead (16³)` + `SheetSnapHead`,
  and exact CUDA quad targets.

### Architecture & Objectives (v15 Coarse Pyramid)

- **Coarse scale (384³ @ 2× spacing -> 192³ input):** runs the shared DINOvol
  backbone with `coarse_scale_embed` to predict a globally unwrapped coarse phase
  field (`phi_coarse` at 24³ + bounded `delta_phi_coarse_48` at 48³) and 48³
  surface-normal tensor `Q_coarse`.
- **Fine scale (192³ @ native spacing):** crops `phi_global` with halo at the
  fine origin, applies bounded residuals (`delta_phi_24`, `delta_phi_48`),
  circular phase alignment, `PooledPhasorHead (16³)`, and `SheetSnapHead` to
  produce `phi_192`, `band`, and `Q`.
- **Losses:** global winding loss on certified relative IDs, voxel-scaled
  surface placement + two-sided ±1/±2 voxel crossing margin, integer slope floor
  + snap slope cap, band/orientation supervision, coarse Siamese consistency,
  coarse `Q`, and coarse integer-locking.
- **Checkpoints & selection:** ranks checkpoints by `cert_anchor_recall`
  (selection v4) and validates 50%-overlap stitching via `val_overlap`.

## Training (DDP)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/vesuvius/src:$PWD/dinovol:${PYTHONPATH:-}"
d=vesuvius/src/vesuvius/neural_tracing/winding_models/wsm

python -u -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m vesuvius.neural_tracing.winding_models.wsm.train \
  --config "$d/configs/atlas30k_coarse_pyramid_18k_coarse48_10k.json"
```

Pass `--resume /path/to/run/last.pt` to resume (config speed keys are re-read on
resume). Use `--reset-opt` (`resume_reset_opt: true`) to resume weights/EMA/step
with a fresh AdamW optimizer, or `resume_reset_best: true` when branching into a
new output directory.

### Single-GPU (RTX 5090 / 32 GB) & Performance Options

All performance options below preserve parameter names and checkpoint layout
(small BF16/FP32 reduction differences apply; all Triton/CUDA paths fall back
automatically in deterministic mode or when unavailable):

- `grad_checkpointing`, `coarse_grad_checkpointing`, `checkpoint_save_attention`:
  checkpoint shared backbone blocks; saving fused attention outputs skips
  recomputing attention in backward when dropout is zero.
- `checkpoint_save_projections`: `"none"` (default), `"outputs"` (good for 32 GB
  5090), `"outputs_qkv"`, or `"mlp"`.
- `decoder_grad_checkpointing`: `false` (fastest), `"selective"`, `"spatial"`,
  or `true` (default).
- Triton kernels (all off by default except `phase_snap_triton` in the A100
  config): `triton_attention_48`, `triton_stem_grad`, `triton_encoder_grad`,
  `triton_decoder_grad`, `triton_head_projection`, `phase_snap_triton`.
- `cuda_winograd` (`false` by default): compiles `kernels/winograd.cu` once on
  Linux SM 12.0 (RTX 5090) with `nvcc` for selected bias-free 3³ BF16
  convolutions; warns once and falls back if unavailable.
- `compile_model` / `compile_phasor`: enable `torch.compile` during training
  (keep `compile_phasor: false` under DDPOptimizer).
- `quad_backend`: `"cuda"` (Linux CUDA + C++17 + `nvcc`) or `"cpu"`. Validation
  always uses CPU.
- Validation visuals: `val_async_figures: true` renders PNGs in separate CPU
  processes; `n_vis_cubes` / `n_vis_rotating` control fixed vs rotating cubes.

## Inference

### Full-volume inference (`wsm_v2` to `wsm_v4`, and plain `AtlasV9Model`)

`infer_volume` defaults to `--tta axis_up_3_median` (Z-up, Y-up, X-up views with
voxelwise median phase and 3-view average band/Q). Use `--tta z_plus_side_2`,
`--tta axis_up_3`, or `--tta none` to override.

```bash
python -m vesuvius.neural_tracing.winding_models.wsm.infer_volume \
  --ckpt /path/to/winding_surface_model_v3.pt \
  --volume /path/to/volume.zarr --volume-scale 2 \
  --out /path/to/out_dir
```

`wsm_v4` also reads the next pyramid level (`--volume-scale` + 1). Every tile gets its coarse
input from there, with the same middle and twice the field of view.

### Region inference (`v15`)

```bash
python -m vesuvius.neural_tracing.winding_models.wsm.infer_v15 \
  --ckpt /path/to/best.pt --volume /path/to/volume.zarr --level 0 \
  --origin 0 0 0 --shape 320 320 320 --scratch /path/to/scratch --out /path/to/new_fields.zarr
```

### 3-sheet coarse-only surface decoder

Uses the frozen coarse branch of the `coarse_48_heads` winding model with
`wsm/surface_decoder/PromptedMeshCoarse3Head`:

- Cache coarse features: `python -m vesuvius.neural_tracing.winding_models.wsm.surface_decoder.build_coarse_cache ...`
- Train 3-sheet decoder: `python -m vesuvius.neural_tracing.winding_models.wsm.surface_decoder.train ...`
- Multi-tile mesh growth: `python -m vesuvius.neural_tracing.winding_models.wsm.surface_decoder.grow ...`

## Tests

Run the eager-only test suite (no `torch.compile`):

```bash
python -m pytest -v vesuvius/src/vesuvius/neural_tracing/winding_models/
```
