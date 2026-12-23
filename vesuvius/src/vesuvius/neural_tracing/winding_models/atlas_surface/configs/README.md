# Atlas Surface v14 Training & Inference

Run from the Vesuvius Python environment with the matching DINOvol source on
`PYTHONPATH`. Update `out`, `index_path`, `cache_dir`, and manifest paths for
your training host.

## Active Configs

- **`atlas_joint_192_v14_phasor.json`** — Full `192³` decoder + `PooledPhasorHead (16³)` on human-certified windows.
- **`atlas_joint_192_v14_pseudo.json`** — Full `192³` v14 model with densified human windows + balanced pseudo-sheet cubes (`pseudo_prob=0.20`).
- **`atlas_joint_192_v14_slim.json`** — Slim high-throughput v14 architecture: `plane_axial_g3_369_pkv2` ViT attention + `decoder_96_only=true` (3D pixel-shuffle `band`, `Q @ 96³`, `PooledPhasorHead @ 96³`) + `freeze_down_projection=true`.

## Optional Sheet Snap Head

A small 192³ head (`SheetSnapHead`) that adds a bounded correction to `phi_192`. It is built when
`phase_snap_width` > 0, starts at zero (a model warm-started without it keeps its outputs), and is trained with its own
learning rate. Keys (all off by default):

- `phase_snap_width` (0 = no head), `phase_snap_max_turns` (bound of the correction, 0.3 wraps), `snap_lr` (3e-4).
- `sheet_int_192_weight`: every label point of a sheet on one integer of `phi_192` (`sheet_integer_loss`).
- `phase_gt_192_weight`: `phase_gt_loss` also on `phi_192`, in its direct mode (sheets with known wrap ids share one
  integer offset).
- `band_ridge_int_weight`: integers of `phi_192` on the ridge of the predicted band (`band_ridge_integer_loss`).
- `snap_slope_weight`, `snap_slope_ratio`: limits how much the correction changes the phase slope across sheets
  (`snap_slope_loss`; without it the correction flattens the phase at the sheets into a staircase).
- `phase_snap_triton` (false): run the head's 3x3x3 convolutions through `triton_kernels.conv333_cl` (channels-last
  Triton kernels, same weights and checkpoints) instead of cuDNN; about 1.7x faster for these 16-channel layers.

`infer_volume` builds the head from the checkpoint's config; the stored 96³ phase includes the correction pooled 2×.

## Optional Fibre Head (dense AFV labels)

A 192³ head (`heads["fiber"]`, 12 channels) predicting, per voxel, the probability of a horizontal and of a vertical
fibre and one traceless axis tensor per family (the Q layout). It is trained on dense labels from the AFV v2 fibre model
and touches no other objective: its loss never enters the band, phase, integer-step or snap losses, because vertical
fibres do not lie on the sheet surface. The head has its own optimizer group, so warm starts and old optimizer states
load without it.

Labels: `build_fiber_labels.py` runs the AFV v2 model (`Qualzz20/afv_fiber_9um_v2`; its `checkpoint_final.pth` and
`plans.json` in `--afv-dir`) over the 192³ core of every training/validation window and every 224³ pseudo cube, with
64 voxels of context, and writes 4 uint8 channels per voxel (encoding in `fiber_labels.py`) with vc-delta3d. Only the
model's horizontal and vertical classes are used; voxels where its 'intersection' class wins are left unlabelled:

```bash
python -m vesuvius.neural_tracing.winding_models.atlas_surface.build_fiber_labels \
  --index <window_index.json> --pseudo-manifest <pseudo_manifest.json> [--pseudo-manifest ...] \
  --afv-dir <afv_fiber_9um_v2> --out <fiber_label_dir> --cache-dir <volume_cache>
```

It resumes (finished tiles are skipped) and prints progress with an ETA. Window crops jittered past their window's core
read the uncovered voxels as unlabelled.

Keys (all off by default):

- `fiber_label_dir`: the `--out` folder above; the datasets then return `fiber_code` with each crop.
- `fiber_head`: build the head. `fiber_lr` (default `head_lr`).
- `fiber_loss_weight` (0 = off), with `fiber_bce_weight`, `fiber_dice_weight`, `fiber_dir_weight` inside
  `fiber_label_loss` (presence BCE and soft Dice per family; axis-tensor error weighted by the family's label).
- `fiber_bce_pos_weight_max` (1 = plain BCE): balance the presence BCE per cube and family, with positives weighted by
  negatives/positives up to this cap. Needed with `fiber_thin`: centre lines are ~0.3% of voxels, and plain BCE is then
  met by predicting no fibre anywhere (Dice 0 at step 500 in the first thin run). Not needed with `fiber_thin_tent`.
- `fiber_thin` (false), `fiber_thin_sigma` (2.0), `fiber_thin_half_width` (0.6), `fiber_thin_min_voxels` (5): train
  presence on ~1-voxel centre lines instead of the AFV model's thick fibre bodies (`fiber_labels.thin_fiber_masks`,
  computed on the GPU for the batch after the O_h transform). A body voxel is on the line where the offset to the local
  Gaussian centroid of the body changes sign within the half-width in both directions across the fibre axis; nothing
  is compared along the axis, so lines keep the fibre's length. Line pieces under `fiber_thin_min_voxels` (26-connected,
  vc_reader components) are ignored. The axis loss stays weighted by the whole body.
- `fiber_thin_heat_sigma` (0 = hard lines): with `fiber_thin`, the presence target is a Gaussian ridge
  `exp(-d²/2σ²)` of the distance `d` to the centre line (vc_reader EDT), inside the fibre body.
- `fiber_thin_tent` (0 = off; not with `fiber_thin_heat_sigma`): with `fiber_thin`, the presence target is the tent
  `max(0, 1 - d/T)` around the centre lines, with no body mask: a truncated distance transform scaled to [0, 1], so
  `T (1 - p)` reads as the distance to the nearest line. Voxels where a line in an unlabelled voxel, an ignored tiny
  piece or outside the crop could be nearer than `min(d, T)` are ignored. Used with `fiber_bce_pos_weight_max: 1` and
  `fiber_dice_weight: 0` (plain BCE is then minimised by p = target, so peaks sit below 1 where the line's position
  or presence is uncertain). Validation extracts predicted lines as ridges of the presence (`losses.predicted_fiber_ridges`:
  p > 0.1 and not lower than the samples 1 vx away across the predicted axis) and adds `fiber_ridge_prec_h/v` (share of
  ridge voxels within 2 vx of a label line), `fiber_ridge_rec_h/v` (share of label line voxels within 2 vx of a ridge),
  and the median presence on label lines (`fiber_ridge_peak_h/v`) and 4-5 vx from them (`fiber_ridge_ring_h/v`).
  T = 5 is used.
- `fiber_presence_loss` ("bce"; "l1" needs `fiber_thin_tent`): "l1" trains presence with the L1 error of the truncated
  distance, `T * |sigmoid(logit) - tent|` in voxels, in place of the BCE. Its optimum is the median target rather than
  the mean, so uncertainty about a line's exact position does not flatten the peak; where the head is less than even
  odds that a line is there at all, the optimum is no line. The train log shows `fib(l1=...)` instead of `fib(bce=...)`.
- `fiber_head_extra_dilations` ([]): residual 3³ convolutions `x + silu(conv(x))` added to the fibre head before its
  1x1 output (`model.FiberHead`), e.g. `[1, 2]` (receptive field of the head 3 -> 9 voxels). They start at zero, so a
  checkpoint without them resumes with unchanged outputs: `--resume` loads the model, EMA and optimizer state of all
  other parameters, and the new layers start without Adam state.
- `fiber_decoder` (false), `fiber_decoder_checkpoint` (true): replaces the single-scale 32-ch `FiberHead` with a
  parallel multi-scale 96³→192³ `FiberDecoder` tapping shared `y_96`, `skip1`, `skip0` and normalized CT (`ct_std`)
  directly without sharing the 32-ch `block_192` sheet bottleneck. Outputs 14 channels (`FIBER_V2_CHANNELS`: 12
  standard channels + H/V dense body logits at 12:14). Gradients flow
  into the shared trunk/decoder (`y_96`, `skip1`, `skip0`, `down_projection`, ViT backbone).
- `fiber_fg_weight` (0): per-voxel presence BCE weighting `1 + fg_weight * target` (keeps exact optimum `p = target`
  where deterministic without sigmoid gradient vanishing or L1 collapse).
- `fiber_body_weight` (0), `fiber_body_dice_weight` (0.5): supervises channels 12:14 against fibre bodies
  (`p_h`, `p_v`) with BCE + soft Dice on each family's independent validity mask.
- `fiber_ortho_weight` (0): dense O(3)-equivariant orthogonality loss tying predicted sheet normal `Q` to predicted
  H-fibre axis `Q_h` (`(n · t_H)^2 -> 0` via scale-invariant Frobenius cosine) weighted by detached `fg * bp * p_h_body`.
- `decoder_width_96` (64), `decoder_width_192` (32), `decoder_ctx_48` (false), `decoder_ctx_96` (false),
  `fiber_out_channels` (null): unified shared-decoder setup widening `CleanTrilinearDecoder` at `96³` (e.g. `128` ch
  with `GroupNorm(16, 128)` `ctx_96`) and `192³` (e.g. `64` ch with `GroupNorm(16, 64)` `block_192`) plus zero-init
  `ctx_48` so winding heads and a 1×1 fibre head share all `96³` and `192³` features directly; `_warm_start_from_ema`
  block-diagonal-merges `64/32`-ch decoder + `FiberDecoder` checkpoints with exact step-0 parity for both winding and
  all 15 fibre channels.
- `phase_head_res` (false): upgrades `heads["phi_24"]` and `heads["delta_phi_48"]` from bare 1×1 projections to
  `ResidualPhaseHead` (original 1×1 `linear` + private dilated 3³ `DilatedResBlock` + zero-init 1×1 `res_out`) so
  global phase decouples from shared decoder rotations with exact step-0 warm-start parity.
- `extra_vit_blocks` (0), `extra_backbone_lr` (null -> `decoder_lr`): appends identity-init (`attn.proj=0`,
  `mlp.fc2=0`, `gamma_1=gamma_2=1.0`) `EvaBlock`s after the pretrained 10-block ViT in their own `extra_backbone`
  parameter group.
- `grad_clip_norm` (1.0): per-parameter-group L2 gradient clip norm (`0` disables clipping).
- `--reset-opt` (CLI) / `resume_reset_opt` (false): resume model, EMA, step, and best score with a fresh AdamW optimizer.

Validation reports `fiber_dice_h`, `fiber_dice_v` (against the presence targets, so the centre lines with `fiber_thin`)
and `fiber_axis_deg_h/v` (median axis error over the bodies); they are not part of the selection score. With a fibre
head, validation and train visuals add `*_fibers.png`: targets and predicted presence as maximum projections over
+-4 slices, and the label and predicted axes.

## Training (DDP)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$PWD/src:$DINOVOL_ROOT"
d=src/vesuvius/neural_tracing/winding_models/atlas_surface

python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29595 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v14_slim.json"
```

Pass `--resume /path/to/run/last.pt` to resume an interrupted run. A resume reads the config file again, so keys
that do not change the model or the objective (the speed keys below) can be switched on at a resume. To branch a run,
resume one of its checkpoints with a config whose `out` is a new folder (and `resume_reset_best: true`); the step, LR
schedule position, EMA and optimizer carry on. A branch of a `wsd` run from a checkpoint before its decay continues the
constant phase up to the new `steps`.

Speed and memory keys (none changes the model):

- `cudnn_benchmark` (false): `torch.backends.cudnn.benchmark`; cuDNN times its algorithms for each convolution shape
  on first use (crops are a fixed size, so once).
- `compile_mode` (default): `torch.compile` mode for the model (`max-autotune` measured no faster).
- `cuda_memory_fraction`: cap PyTorch's share of the GPU so that vc_reader's CUDA transforms (which allocate outside
  PyTorch's cache) keep room; 0.94 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 80 GB A100s.

Profiling: with `ATLAS_PROFILE_DIR=<dir>` (single process) the trainer runs the PyTorch profiler after
`ATLAS_PROFILE_WAIT` steps (25) for 5 steps, writes `table_*.txt` and `trace.json` to the folder, and stops;
`ATLAS_PROFILE_SHAPES=1` records input shapes. Steps are annotated `atlas/model_forward`, `atlas/forward_and_losses`,
`atlas/backward` and `atlas/fiber_loss`.

## Air as Background

`air_labels.py` marks voxels that are certainly air and trains the sheet band and the H/V fibre presence and body towards 0
there. The mask is built on the GPU in each training step (vc_reader distance transforms), so it needs no stored labels;
the exact rule is in the module's docstring. Validation targets do not change.

- `air_levels` ({} = off): `{scroll: [air, papyrus]}` grey levels of the uint8 CT; scrolls that are not listed get no air.
  Print them for an index with `python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.air_labels --index
  <window_index.json> --cache-dir <volume_cache>`.
- `air_afv_dir`: `build_fiber_labels.py` output covering the training windows. Air stays 4 voxels away from any AFV fibre
  (P > 0.1), and there is none where AFV has no output.
- `air_weight` (0.15): weight of an air voxel relative to a labelled voxel. All air of a crop together weighs at most as
  much as the crop's labels, and the label losses keep their own normalisation.

The log shows `air(share=…, band=loss/mean P in air, fib=loss/mean P in air)`.

## Full-Volume Tiled Inference

```bash
python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \
  --ckpt /path/to/ckpt.pt \
  --volume /path/to/volume.zarr \
  --out /path/to/output_dir \
  --gpus 0,1,2
```

By default `infer_volume` writes:
- `fields.zarr/band` (`uint8` @ native resolution)
- `fields.zarr/Q` (`5 × int8` @ half resolution)
- `fields.zarr/phase` (`float32` @ half resolution, globally Z₂ + offset synchronized)
- `tifxyz/` per-tile extracted sheet surfaces

## Legacy Inference Models

Inference-only support for published Hugging Face checkpoints
(`scrollprize/winding_surface_model` and `scrollprize/winding_model_9um`) lives
under `vesuvius.neural_tracing.winding_models.legacy` (see `../legacy/README.md`).
