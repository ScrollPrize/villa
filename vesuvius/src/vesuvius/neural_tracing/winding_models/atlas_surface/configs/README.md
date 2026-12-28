# Atlas Surface Training & Inference

Run from the Vesuvius Python environment with the matching DINOvol source on
`PYTHONPATH`. Update `out`, `index_path`, `cache_dir`, and manifest paths for
your training host.

## Full-volume test-time augmentation

`infer_volume` and `run_volume_inference` default to `--tta axis_up_3_median`.
Each tile uses Z-up, Y-up and X-up predictions. After spatial, sign and
whole-turn alignment, phase takes the voxelwise median. Band probability and
Q retain their three-view averages. Every integer crossing on a grid edge
has support from an aligned input on that edge before rounding, pooling and
cross-tile stitching. This local property does not guarantee sheet connectivity.

Use `--tta z_plus_side_2` for the previous two-pass default or `--tta axis_up_3`
for three views with the previous inlier average. `--tta none` runs one view
and remains the default for direct `predict_tile_batch` calls. Start from
stage 1 when changing TTA, since stage 2 reuses the stored phase tiles.

## ATLAS-30K v15

`atlas30k_v15.json` uses the 24³ and 48³ phase projections, band alignment, pooled phasor and sheet snap.
The shared 96³ decoder features still feed the full-resolution stage. Warm starting from the matching
ATLAS-30K no-fiber EMA drops `heads.delta_phi_96.weight` and adds a zero-initialized neighbor
projection. All other weights must match.
The supplied `warm_start` follows the source run's `best.pt` at launch. Pin it to a saved checkpoint for
an exactly repeatable start. Use a separate output directory and resume only from a v15 checkpoint.

The global winding loss fits relative certified IDs in turns with a shared sign and continuous offset.
Uncertified patches train constancy and conservative pairwise bounds. The detached global field orients
normal probes for final placement and crossings at ±1 and ±2 voxels. Certified groups share an integer
shift and sign. Other patches use their rounded median when at least 75% of valid samples fall within
0.4 turns of it. Otherwise the final field learns constancy on that patch.

For monotone probes inside the supervised band, placement divides phase error by the detached normal
slope, capped at `placement_slope_max`, and uses Smooth L1 in voxels. Below `placement_slope_min`,
at reversals and on unsafe probes the loss falls back to Smooth L1 in turns. The crossing margin uses
turns per voxel and still applies to flat or reversed final fields when the global orientation is reliable
and all probes have code 1. The log's `scaled` reports the fraction using voxel units and `bracket1`
measures correct two-sided crossings at ±1 voxel among eligible probes. Both average over patches then cubes.
The remaining terms train band, Q, the final integer slope floor and the snap slope limit.
No fiber labels or pseudo manifests are needed. V15 ranks checkpoints by
`cert_anchor_recall` (selection v4) and requires validation cubes with distinct certified winding IDs.

From the `vesuvius/` directory using three available GPUs and the environment described above, run

```bash
export PYTHONPATH="$PWD/src:$PWD/../dinovol:$PYTHONPATH"
d=src/vesuvius/neural_tracing/winding_models/atlas_surface
python -m pytest -q "$d/test_atlas_v15.py"
python -u -m torch.distributed.run --standalone --nproc_per_node=3 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train --config "$d/configs/atlas30k_v15.json"
```

### Training the coarse pyramid on one GPU

For a 32 GB RTX 5090, start with `atlas30k_coarse_pyramid.json`, set the local paths
and use the following overrides in a copy of the config. Keep the 192³ crop, full
attention, BF16 autocast and `phase_snap_triton` enabled.

```json
{
  "batch": 1,
  "grad_checkpointing": true,
  "checkpoint_save_attention": true,
  "checkpoint_save_projections": "outputs",
  "decoder_grad_checkpointing": false,
  "triton_attention_48": true,
  "triton_stem_grad": true,
  "triton_encoder_grad": true,
  "triton_decoder_grad": true,
  "triton_head_projection": true,
  "compile_phasor": true
}
```

With `grad_checkpointing` enabled, both scales checkpoint the shared backbone.
`checkpoint_save_attention` keeps fused attention outputs for backward when dropout
is zero, so the checkpoint replay can skip the attention calculation. It also applies
to the coarse branch when only `coarse_grad_checkpointing` is enabled.

`checkpoint_save_projections` controls which linear layer outputs the checkpointed
transformer blocks retain for backward. It applies to both scales and works with
standard attention as well as `triton_attention_48`.

- `"none"` (default) recomputes the projections.
- `"outputs"` retains the attention and MLP output projections, each 480 values
  per token. This is a good starting point for the 5090.
- `"outputs_qkv"` also retains the packed query, key and value projection.
  At batch one with 14 blocks, 13,829 tokens and both scales, the extra
  BF16 tensors use about 1.04 GiB compared with `"outputs"`. This skips
  one matrix multiplication per block and scale during backward.
- `"mlp"` retains both SwiGLU projections, including the 6,912-wide gate and
  value tensor. This saves more compute but takes about 5.3 GiB extra versus
  `"none"` at batch 1 with 14 blocks and both scales. It can exceed the memory
  limit during warmup. Check peak allocation including startup before long runs.

Choose how much of the 96³ and 192³ decoder stages to retain for backward
with `decoder_grad_checkpointing` when `grad_checkpointing` is enabled.

- `false` keeps activations for the fastest steps.
- `"selective"` keeps convolution outputs and recomputes operations such as
  normalization and upsampling. Use this to reduce peak training memory.
- `"spatial"` retains the 3×3×3 convolution outputs and recomputes 1×1×1 projections
  along with normalization and upsampling.
- `true` (default) checkpoints both stages without explicitly saving convolution outputs.

These Triton options are off by default. `triton_attention_48` requires
`vit_attention_mode: "full"`. It uses tiled full attention for unmasked BF16
training with 48 channels per head and zero dropout. It keeps all prefix
and spatial tokens. SM 8.0 uses a 128-query Triton tile and PyTorch FlashAttention
backward when PyTorch includes FlashAttention. SM 12.0 uses Triton
in both directions. Query gradients can vary slightly between runs due to
the order of FP32 additions. `triton_stem_grad` computes the weight gradient
of the 1-to-32 channel CT convolution directly from the channels-last output
gradient during CUDA BF16 autocast. On SM 8.0 with widths divisible by 64,
it also computes the forward pass for contiguous CT inputs, including EMA
inputs. The kernel packs the 27 spatial taps into a 32-column product.

`triton_encoder_grad` specializes gradients of the 32- and 64-channel residual
convolutions and the first stride-two convolution. `triton_decoder_grad` computes
weight gradients for 3³ convolutions from 128 to 64, 64 to 64 and 64 to 32
channels in the decoder and orientation head. SM 12.0 uses all these paths.
SM 8.0 uses the stride-two input gradient and the 64-to-32 weight gradient.
Both options require CUDA BF16
autocast, channels-last activations and spatial dimensions divisible by 32.
The 32-input path also requires width divisible by 64. The wider paths require
height at least 96. The weight gradient kernel reuses neighboring rows across
three taps and sums partial products in FP32. Its temporary storage grows
with the number of tiles. The same reduction also runs on eligible
`phase_snap_triton` convolutions. On SM 12.0 the snap input kernel reuses
rows for either 32 or 64 feature channels plus three detached channels.
Only the feature channels need an input gradient.

`triton_head_projection` fuses the final 1³ projection gradients of the band,
orientation and snap heads on eligible channels-last BF16 features. The
orientation projection uses FP32 weights and output.

The attention, stem, encoder, decoder and head projection options fall back
to the original operations when deterministic algorithms are requested or
Triton is unavailable. Expect
small numerical differences from convolution and attention rounding.

`cuda_winograd` is off by default. Set `"cuda_winograd": true` for batch-one
BF16 autocast training on Linux with an SM 12.0 GPU (e.g. RTX 5090). The
first eligible call builds `kernels/winograd.cu` with `nvcc` from `CUDA_HOME`
(default `/usr/local/cuda`) or `PATH`. Use a toolkit that supports `sm_120`.
The kernel handles selected bias-free stride-one 3³ convolutions on 48³,
96³ and 192³ cubes, including their input and weight gradients. See
`kernels/winograd.py` for the supported channel counts and dilations.
Unsupported cases, no-grad evaluation and deterministic mode keep the
existing convolution path, including any enabled Triton gradient kernels.
A build failure warns once and also falls back. BF16 rounding in the
Winograd transforms can change the loss and gradients.

With `compile_model`, `compile_phasor` lets PyTorch compile the full-resolution
pooled phasor head together with the other heads during training. This lets the
compiler combine feature gradients. It defaults to false. Keep it off with
DDPOptimizer, which can fail when subgraph boundaries carry Python integers.
Evaluation and the chunked pooling fallback still run the head eagerly.

These settings preserve parameter names and shapes. Batch size is per GPU.
Account for the number of GPUs and `accum` when choosing the number of crops
per optimizer step.

### Siamese coarse U-Net on a single A100 or RTX 5090

`atlas30k_coarse_unet_siamese.json` uses two 192³ student crops per update.
Each has a 2× context crop for the ViT and an independently augmented, shifted
fine crop for the EMA U-Net. The teacher reuses the detached regional phase
and phase offset. It skips the ViT and orientation head. The paired loss ramps
from zero at step 500 to its full weight at step 1000.

The config pins `warm_start` to the coarse pyramid step-4000 checkpoint. Set `index_path`,
`cache_dir` and `out` for the host. The trainer loads the EMA backbone, scale
embedding, token features and coarse phase head. The fine U-Net and fine heads
start fresh. Run from the repository root in the training environment with
the native CUDA reader available.

```bash
export PYTHONPATH="$PWD/vesuvius/src:$PWD/dinovol:${PYTHONPATH:-}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m vesuvius.neural_tracing.winding_models.atlas_surface.train --config /path/to/local-config.json
```

The 80 GB A100 config disables gradient checkpointing throughout. On SM 8.0,
`phase_snap_triton` reuses input rows across the dilated 16-channel convolutions
and accumulates weight gradients in FP32. Allow for a higher first-update peak
while cuDNN selects convolution algorithms.

On a 32 GB RTX 5090, set `grad_checkpointing`, `decoder_grad_checkpointing`,
`coarse_grad_checkpointing` and `checkpoint_save_attention` to `true` and set
`checkpoint_save_projections` to `"outputs"` for batch two.
The fine U-Net checkpoints the 192³ encoder and both high-resolution decoder
stages. The orientation head retains its spatial convolution and recomputes
the FP32 projection input. The snap head keeps its activations. The 5090
kernels specialize the bias-free fine stem, 32-channel residual and orientation
gradients, and the snap input with three detached channels. Parameter names,
shapes and BF16 autocast are unchanged.

For this U-Net, `coarse_grad_checkpointing: true` also recomputes the coarse
CT encoder convolutions in backward. Set it to `false` for maximum throughput
if memory permits. With `grad_checkpointing: true` the ViT still uses
checkpointing in both cases.

### Fine-resolution training with 2× context

`atlas30k_context.json` keeps the original 192³ targets, decoder and fine CT crop. A second,
centered 192³ crop at twice each scan's voxel spacing covers 384³ fine voxels. At 9.6 µm
this gives 19.2 µm context. A separate CNN creates 12³ context tokens. All 14 blocks attend
jointly to these tokens and the 24³ fine tokens, with rotary positions in fine-crop units.
Only the fine tokens and fine skips reach the decoder.

Use the original fine-resolution index with explicit holdout boxes, even validation origins
and a block-centered 2× mean pyramid level after each fine level. The training loader snaps
jittered origins to the 2× grid and rejects the entire crop if its context touches a validation
box or crosses the training Z limit. Both views share flips and axis permutations. The context
uses a direct `vc_reader` region read, including fill outside the scan. For a single-level scan,
create a separate group with a link to level 0, run
`vc_reader.reader.write_pyramid(root, levels=1, reduction="mean")` once and point that scan
in a copy of the index at the new group. The supplied index does this for PHerc1756p.

The `native_ct_aug` section enables native `vc_reader` transforms for training on paired uint8
crops. Workers sample the orientation and two seeds from the existing rank and sample stream.
Each rank runs the transforms on its own device before the student forward. The two CT crops
share the exact flips and axis permutation of the labels. Intensity draws are independent
between views, and each transform's `p` is its probability per view. Two-element ranges are
uniform draws. Local filter widths are in voxels of the corresponding view.

The trainer scales CT to [0, 1], applies Gaussian blur with foreground normalization, then
gamma, local contrast, bias field, local smoothing, oriented blur, unsharp masking, reduced
resolution, local gamma and Gaussian noise. The native gamma uses each crop's intensity range.
The trainer restores uint8 and preserves the original zero mask. Validation remains unaugmented.
Omit `native_ct_aug` to use the previous worker augmentations. Custom training loops must call
`NativeCTAugment` on batches with `ct_aug_plan` before using their CT with the transformed labels.

Training logs show `ctx` in the `gn(...)` group, the mean pre-clipping context encoder gradient
norm over the log interval. Set `context_val_cubes` to a positive count for paired EMA evaluation
on startup or resume and after each validation checkpoint. Zero disables the extra evaluation.
The supplied config samples 96 fixed, distinct validation origins with at least two certified
wrap IDs, excluding auxiliary holdouts. The same fine crops and EMA weights run with and
without the coarse tokens. Checkpoint selection still uses the ordinary full validation pass.
Both probe predictions run in eager mode so the attention measurement can observe the
post-RoPE queries and keys. Compare the two probe scores with each other. Compiled validation
can differ on individual crops, particularly when the predicted winding number changes.

`context.jsonl` stores per-step means. `context/val_cubes/` holds individual crop scores.
`ctx_attention` measures the share of fine-query attention assigned to coarse keys, averaged
over fine positions, heads and blocks. The softmax includes prefix keys. Each block also logs
its own mean. `ctx_anchor_gain` and `ctx_wrap_gain` are differences in recall and exact winding
accuracy with context minus without. `ctx_error_gain` is the decrease in surface extraction
error in fine voxels. Positive values favor context in all three comparisons. Each metric
includes only pairs with finite scores on both passes and records its own cube count.

The config initializes the existing weights from the pinned step-24,500 EMA of `atlas30k_full`.
The new encoder uses `context_lr`. Training starts a fresh 5,000-step schedule with validation
at step zero. Keep neighbor batches and paired validation disabled. To resume an interrupted
context run, pass `--resume /path/to/atlas30k_context/last.pt`. Standalone inference would
also need to supply the centered context crop.

From the same environment as the v15 example above, run

```bash
python -m pytest -q "$d/test_context.py" "$d/test_atlas_v15.py"
CUDA_VISIBLE_DEVICES=5,6,7 python -m torch.distributed.run --standalone --nproc_per_node=3 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train --config "$d/configs/atlas30k_context.json"
```

### Shifted EMA supervision at crop faces

`atlas30k_face_10k.json` resumes the 7,500-step context checkpoint including the EMA and
optimizer. It starts a separate checkpoint selection history. Run the context command above
with `--config "$d/configs/atlas30k_face_10k.json"`. Set `face_consistency_weight`,
`face_count_weight` and `context_winding_weight` to zero to disable the extra view. These losses require 2× context
and native CT augmentation.

`atlas30k_face_15k.json` continues from `atlas30k_face_10k/ckpt_010000.pt` at a face
consistency weight of 0.25. The original ramp is already complete. Full validation and
checkpoint saves occur every 1,000 steps from 11,000 through 15,000. The context probe
also runs once on resume. The learning rates return to the same base rates as the
10,000-step run and decay over the final 1,500 steps.

`atlas30k_face_30k.json` resumes `atlas30k_face_15k/ckpt_012000.pt` with a target
of 30,000 steps. It retains the 0.25 face weight and 1,000-step validation and
checkpoint intervals. Polynomial decay starts at the step 12,000 learning rates.
It runs for all 18,000 updates with exponent 0.9 and ends at 5% of those rates at step 30,000.

`atlas30k_face_30k_w05.json` continues the same run from `atlas30k_face_30k/ckpt_020000.pt`.
The face weight is 0.5 from step 20,001. This config keeps the optimizer, EMA,
best score and original learning rate schedule. It writes into the existing
`atlas30k_face_30k` directory. For later restarts, pass `--resume` with the current
`last.pt` so the trainer continues from the latest saved step.

The first student in each local batch gets one randomly chosen face. A half-side translation
places that face at the teacher's center. The dataset tries the six directions in random order,
checking the complete teacher context against the training Z limit and validation boxes. If
none is available the student still trains on its labels. Separate random streams preserve
the original student samples and generate independent EMA orientations and intensities.

Both predictions are mapped back to the same voxels. For side 192 the loss compares the
outer 24 voxels of the selected student face to the teacher interior, omitting 16 voxels along
the four rim edges. It measures absolute differences in `cos(2πφ)` at native resolution,
weighted by squared teacher band probability and masked to common nonzero CT. This leaves
phase sign and integer winding offsets unconstrained. The teacher supplies targets only.

`face_paired` logs the fraction of local batches with a usable teacher crop. `face_loss` is
the unscaled batch mean including zeros for missing views. `face_weight` ramps linearly from
zero at `face_start_step` to the configured weight over `face_ramp_steps`. These metrics are
averaged across ranks. Evaluate adjacent predictions separately using touching cubes with
stride 192, since the training loss compares two views of shared voxels.

### Relative winding counts

`atlas30k_face_30k_count.json` resumes the latest saved `atlas30k_face_30k/last.pt` in
the same output directory. It keeps the 0.5 position weight and adds `face_count_weight`
of 0.1. The count term defaults to zero in older configs. Both weights use the existing
face ramp, which has already completed for this continuation.

The count loss compares `|φ(a) − φ(b)|` in the student and EMA predictions before wrapping
or rounding. A fixed, seeded permutation pairs each voxel in the aligned slab with another
index. The mean absolute error in turns uses the product of both endpoints' confidence and
validity weights. This preserves sign and offset invariance while detecting a whole-turn
slip between endpoints. Count gradients reach the global phase pyramid and the local
refinements. The periodic term still trains only the refinements and shared features.
Both use one EMA forward. Training logs report `face_count_loss` in turns and the effective
`face_count_weight` averaged over ranks. Missing views contribute zero loss.

### Shared winding prediction over the context

`atlas30k_face_34k.json` resumes `atlas30k_face_30k/ckpt_024000.pt` into a separate
`atlas30k_face_34k` directory. It keeps optimizer, EMA, selection history and the
0.5 face position weight. Run the context command above with
`--config "$d/configs/atlas30k_face_34k.json"`. For a subsequent restart pass
`--resume /scratch/sean/winding_atlas/runs/atlas30k_face_34k/last.pt`.

The 10,000 new updates continue polynomial decay through step 34,000. The scheduler
uses absolute step numbers. Setting `lr_decay_steps` to 30,000 puts step 24,000
two thirds through the polynomial, exactly matching the previous schedule at
12,000 of 18,000 decay steps. The final multiplier is 0.05.

The student applies the same token projection, bottom blocks and `phi_24` head to
the 12³ context tokens over the full 384³ field. This adds no parameters. The
existing shifted EMA view supervises one face per local batch, including the
region outside the fine crop. Its unwrapped predictions are averaged over 8³
native voxels with squared band probability and nonzero CT support. The loss
compares relative turns on this lattice against the trilinearly interpolated
context prediction in world coordinates. It masks missing context and omits
the outer 16 voxels where interpolation would require extrapolation. Validation
and standard inference still return the original central prediction.

`winding_aux_start_step` and `winding_aux_ramp_steps` apply an additional linear
multiplier to the count and context losses. Both effective weights rise from
zero at 24,000 to 0.1 at 24,500. Logs include `context_winding_loss` in turns
and `context_winding_weight` alongside the corresponding face metrics.

With context winding supervision enabled, the usual training and validation
figures include a separate `*_context.png` in `vis_train` or `vis_val`. A
resume with the context probe enabled also writes one EMA preview in `vis_val`
at the restored step. The rows show XY, XZ and YZ slices. Each includes the
full context CT, the interpolated coarse field, its integer contours and a
2× view of the boxed fine crop with final contours. The fine and coarse
contours use a common color scale. For display only, the coarse field takes
the sign correlated with the fine prediction and a median offset over the
valid center. The contours show relative turns, with no absolute wrap ID.

### Direct context labels and directional supervision

`atlas30k_face_34k_labels.json` resumes the same 34k run from `ckpt_026000.pt`.
It restores the student, EMA, AdamW state and best score. The schedule and
previous loss weights continue unchanged. Use the training command above with
`--config "$d/configs/atlas30k_face_34k_labels.json"`. On a later restart pass
`--resume /scratch/sean/winding_atlas/runs/atlas30k_face_34k/last.pt`.

The loader joins training windows by shared numbered patches, checking that
relative winding offsets agree around every cycle. It skips held-out patches
and ignored links. The surface positions are annotations and the relative
IDs come from the index's certified patch graph. For each student it samples
up to 1,024 pairs of valid surface vertices within connected components in
the context field. Points outside the outer token centers or in missing CT
are excluded. `context_label_loss` compares absolute differences in turns.
It can be active even without an EMA view. `context_labeled` is the fraction
of student crops with usable pairs.

With probability `face_diagonal_prob` (0.25), the loader first tries an edge
or corner translation before falling back to faces. It retains the holdout
checks, independent orientations and one teacher pass. `face_diagonal` reports
the realized fraction of local batches. The position and count losses use
the common face region. The directional term estimates one relative sign
for the whole overlap, then compares signed changes along each shifted axis
across the boundary and within the outer region. `outer_pred` and `outer_ref`
report mean absolute span along lines from 4 to 76 native voxels outside a
192³ crop, in turns. They use teacher confidence and CT validity at both ends.
The reference is the shifted EMA prediction. These training diagnostics vary
with the sampled views.

Only the new label and direction weights ramp, to 0.1 and 0.05 respectively,
over steps 26,000 to 26,500. The two new terms and diagonal shifts default to
zero in previous configs.

`atlas30k_face_40k.json` extends the labeled run for 6,000 steps in the same
output directory. Use the training command above with
`--config "$d/configs/atlas30k_face_40k.json"` after the 34k evaluation exits.
It restores the numbered 34k checkpoint, including AdamW, EMA and best score.
The 34k polynomial decay ends at 5% of each base rate. This config sets the
eight rates to those final values and holds them constant through 40k using
`lr_decay_steps: 0`. For a later restart add
`--resume /scratch/sean/winding_atlas/runs/atlas30k_face_34k/last.pt`.

### Fine-tuning at 19 µm

`atlas30k_19um.json` warm-starts a v15 EMA from the last full-resolution run checkpoint, pinned
as `atlas30k_full_024500.pt`. It uses 192³ crops with the next coarser CT pyramid level on scans
with 9.35–9.61 µm input voxels. The original tifxyz files stay in place. Build the index once from
the block-held-out source index, changing the three paths in the config for other hosts.

```bash
root=/scratch/sean/winding_atlas
python -m vesuvius.neural_tracing.winding_models.atlas_surface.coarse_index \
  "$root/wraps_v2/window_index_wraps2c.json" "$root/atlas30k_19um/window_index.json" \
  --cache-dir /scratch/sean/volume_cache
```

Each new crop contains its source window. Validation stays inside the same block and uses held-out
ATLAS surfaces only. Small side-validation windows are excluded. Training windows that would touch
a holdout or exceed the training Z limit are dropped. Group tags and sampling counts refer to the
source window. Only that window supplies relative winding IDs. Additional visible surfaces have
no assigned ID. The index records `surface_downsample: 2` for block-centred surface coordinates.
The matching `geometry_scale: 0.5` scales the sheet targets and probe spacing. The probes are at
±0.5 and ±1 voxel. Slope and placement settings in the JSON are already in coarse voxel units.

For an EMA baseline use a separate output directory, `steps: 0`, `workers: 0`, and `val_on_start: true`.
Run the v15 command above with that config. Check that `val_batches * batch` covers the full validation
index. Selection still uses 1.5 voxels. The additional `cert_anchor_recall_half_tol` and
`extract_recall_half_tol` use 0.75 voxels, matching the original physical tolerance per scan.
Use the unmodified fine-tuning config in a fresh directory to train. Run
`python -m pytest -q "$d/test_coarse_index.py" "$d/test_atlas_v15.py"` for the geometry and split checks.

### Exact quad targets

The v15 JSON selects `"quad_backend": "cuda"` for training on Linux with CUDA, a C++17 compiler
and `nvcc` (from CUDA_HOME, /usr/local/cuda or PATH). Use `"cpu"` on other hosts. Existing configs
that omit this option and all validation datasets use the CPU implementation. The CUDA path
supports the human sheets used by v15. It does not train from pseudo surfaces.

DataLoader workers pack nearby native quads in their original order for each 4 × 4 × 8 block.
Each training process evaluates its own voxels on the GPU selected by LOCAL_RANK. The CUDA
kernel compiles once per process on first use. Both backends use the same point-to-triangle
projection, nearest and second-sheet rules, and band and cavity masks. Apply flips and axis
permutations after distance evaluation to preserve tie breaking. The small coarse EDT used to
find cavity candidates still runs in loader workers. For direct dataset consumers, call
`dataset.materialize_quad_targets(batch, device)` when a collated batch contains `quad_inputs`.

To check nearest-sheet IDs, distances, signed normal components, tie handling and partial blocks,
run `python -m pytest -q "$d/test_atlas_v15.py" -k quad` on a CUDA host. The synthetic parity test
uses the last visible GPU. Compiled v15 DDP runs keep ordinary gradient synchronization and disable
Dynamo's bucket-based graph splitting to avoid an AOTAutograd failure during the first step.

### Neighbor conditioning and inference

The 30,000-step config requests one neighbor for the first crop of 60% of two-crop minibatches
on each rank. This gives up to 30% conditioned crops. A separate seeded stream chooses the neighbor,
with a 128-voxel shift on one axis and 64 voxels of overlap. The neighbor must pass both the spatial
and high-Z holdouts. Missing neighbors leave the input zero. Both crops receive the same spatial
transform and independent intensity augmentation. The frozen EMA predicts the neighbor from CT alone.

`neighbors.prediction_features` gives the mean cosine of the final phase in turns, band probability
and validity at half resolution. These features are invariant to sign and whole-turn changes.
`neighbors.add_neighbor` uses the source origin minus the target origin in native ZYX voxels.
The bias-free projection feeds the 48³ decoder. `model(ct)` is always available. Validation and
checkpoint ranking use CT alone. The overlap loss compares periodic position weighted by squared
teacher band probability. Logs report the observed conditioned crop fraction and the overlap loss
averaged over all crops (including zero for CT-only crops), across ranks.

Run inference from the same environment, supplying the pyramid level at training resolution.
The region origin and shape are in ZYX voxels at that level. Omit both for the entire volume.

```bash
python -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_v15 \
  --ckpt /path/to/best.pt --volume /path/to/volume.zarr --level 0 \
  --origin 0 0 0 --shape 320 320 320 --scratch /path/to/scratch --out /path/to/new_fields.zarr
```

The first pass predicts each nonempty tile from CT. The second pass averages valid overlapping
inputs from up to six face neighbors, using only first-pass results. Use `--ct-only` for a single
pass. Both paths estimate relative signs and integer offsets on common predicted bands, reject
ambiguous edges, and propagate the strongest links through a maximum spanning forest. Blending
excludes predictions from other components or differing by 0.35 turns or more from the most
central tile. The output group stores native-resolution float32 `phase`, `band` (probability),
`Q` (five channels), and int32 `component` (0 for unknown). Winding numbers are comparable only
within a component. Inspect `conflicting_edges` for inconsistent cycles and `complete` for a
successful write. Use a new output path. This single-device implementation uses about 200 MiB of
temporary disk per nonempty 192³ tile in two-pass mode. Size the region to fit available scratch.

## Active v14 Configs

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
- `phase_snap_triton` (false): run the head's 3x3x3 convolutions through `kernels.convolution.conv333_cl` (channels-last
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

To start decaying a `wsd` run from its current learning rate, resume it with `lr_schedule: "wsd_poly"` and
`lr_decay_steps` set to `steps` minus the checkpoint's step. The rate then falls as `(1 - progress) ** lr_decay_power`
(0.9 by default) from the full rate to 5% of it at `steps`.

Validation uses the same `val_windows` every time, so scores are comparable between checkpoints. To use more of the
held-out pool, write a larger index with `python -m vesuvius.neural_tracing.winding_models.atlas_surface.expand_val_windows
INDEX OUT --count 500`, point `index_path` at it, and set `val_batches` to `count / batch`. The current windows stay first,
and the training windows and Z cutoffs do not change. Scores on different window sets do not compare, so resume with
`resume_reset_best: true` (this overwrites `best.pt`; keep a copy). Every validation writes its per-cube metrics to
`val_cubes/<step>.json`.

`expand_val_windows INDEX OUT --by-labels --per-scroll 150` picks by label content instead of at random: it drops added
windows with almost no label and adds the densest, most curved and most tightly packed certified windows. It tags windows
with `val_groups` (`dense`, `curved`, `tight`, `many_wraps`, `unnumbered`), and validation then logs a `[GROUPS ...]` line and
`<group>_cert_anchor_recall` / `<group>_extract_recall`. Only certified windows enter the selection score.

An index can hold out chosen blocks instead of the hashed tiles. A scroll entry with `holdout_boxes` (a list of
`[low_xyz, high_xyz]`, high exclusive) replaces the 1024³ tile rule there: jitter stops at the boxes, neighbor crops that would
touch one are skipped, and reading a training crop that overlaps one is an error. The unjittered training windows must be
clear of the boxes. Set each scroll's `z_cut` to its reserved height, or to the volume depth where nothing is reserved.
Patches with `held_out: true` are never training labels, even where they continue outside a box. Such an index does not
support `pseudo_manifests`. Validation windows in a group listed in the index's `side_val_groups` report only
`<group>_cert_anchor_recall` / `<group>_extract_recall`, and do not affect any other metric or the selection score.

`n_val_pairs` (0) predicts that many certified high-Z validation cubes again given a neighbor crop and logs their overlap
agreement; `n_vis_pairs` (3) of them are drawn (`pair*` files).

Speed and memory keys (none changes the model):

- `n_vis_cubes` (4) and `n_vis_rotating` (0): with `n_vis_rotating` above 0, each validation draws the first `n_vis_cubes`
  certified windows every time (`cube*` files) and that many others in turn from the whole set (`other*` files).
- `val_async_figures` (true): render the validation figures in separate CPU processes instead of holding the GPUs.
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
