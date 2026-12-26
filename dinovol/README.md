# Dinovol

Dinovol is an implementation of DINO-style self-supervised pretraining on 3D
volumes.

The canonical source is
[`ScrollPrize/villa/dinovol`](https://github.com/ScrollPrize/villa/tree/main/dinovol).
Run project commands from the monorepository's `dinovol/` directory.

- `dinov2_eva` is adapted from [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/main/dynamic_network_architectures/architectures/dinov2_eva.py), with minimal changes.
- Volume reads, normalization, resampling and augmentations use [vc_reader](../vc_reader) with CUDA.
- RoPE is adapted from the [DINOv3 implementation](https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/rope_position_encoding.py) and extended to support 3D.

This implementation is still incomplete. Pretraining works, but finetuning has
not yet been implemented.

DINO uses the current v3 defaults automatically: plain SwiGLU with a 2x hidden
width, no query/key/value projection biases, axial 3D RoPE, separate local/global
CLS output normalization, constant LR after warmup, constant weight decay and
teacher momentum, and KoLeo groups of up to 16. No `model_type` is needed.
Architecture options and training schedules can be overridden independently.

Recipes now separate five concerns:

| Section | Settings |
| --- | --- |
| `data` | `dataset`, `val_dataset`, `monitor_dataset`, batch size and loader workers |
| `backbone` | CNN/ViT architecture, patch size, RoPE and crop sizes |
| `method` | `name` (default `dino`), loss weights, teachers, masks, auxiliary supervision; `heads` holds projection-head settings |
| `optimizer` | LR/weight-decay schedules, AdamW, clipping and parameter-group multipliers |
| `runtime` | Device/DDP, precision, compilation, iteration count, accumulation, logging, evaluation and output paths |

```json
{
  "backbone": {
    "embedding_type": "default",
    "global_crops_size": [96, 96, 96],
    "local_crops_size": [48, 48, 48]
  },
  "method": {"name": "dino"},
  "optimizer": {"lr": 0.0001},
  "runtime": {"max_iterations": 1000000}
}
```

Add volume sources under `data.dataset` as in the complete recipes below. Crop
sizes can be inferred from `data.dataset` when omitted from `backbone`.
`training.config.normalize_config` also accepts existing flat JSON configs;
explicit section values take precedence. Legacy explicit `model_type: "v2"`
settings are expanded by that adapter. Newly supplied unnamed configs now use
current defaults; old unnamed checkpoint configurations are interpreted using
their historical defaults when loading for inference. Detailed setting names
below also retain their legacy flat spelling for compatibility.

## Pretraining on 8–9 µm scroll volumes

`dinovol_2/configs/pretrain_8_9um_heads32768.json` uses only volume data:
surface/fiber predictions, metadata meshes, and auxiliary object losses are
disabled. Its sampling mask is derived from the volume itself.
Despite its original filename, this recipe now uses only the next coarser
resolution: level 1 for native 8–9 µm scans and level 3 for roughly 2.4 µm
scans. All 39 entries have doubled `pixel_size_um` (15.82–19.208 µm across
the scans); the original level-0/2 entries are replaced. The occupancy/mask
level remains 5, and prefetch selects the new training levels automatically.
This recipe uses a 384-wide backbone, two `16×192×192` global crops and four
`16×64×64` local crops (Z, Y, X), with `16×8×8` patches: 576 global tokens
and 64 local tokens. The CNN strides are `[2,1,1]`, then three `[2,2,2]`
stages. The source sampling window is `24×288×288`; random resized crop scales
remain unchanged. Its output directory identifies the new crop and patch sizes
and CNN initialization. This recipe starts a fresh run (`resume` and
`auto_resume` are false), initializing the CNN stem and stages from
`/mnt/raid_nvme/dinovol_ckpts/teacher_615k.pt`. The final CNN projection,
transformer, and heads start randomly initialized; optimizer and schedules
start at step zero. Enable auto-resume when restarting this new run.
A short RTX 5090 check with larger `16×384×384` global and `16×128×128`
local crops, the same embedding, and random initialization at batch 12 with
two accumulation
microbatches measured 16.12 GiB peak allocated VRAM and 1.58 s mean per optimizer
step (three measured steps after three warmups, BF16, compilation and
checkpointing enabled). It used synthetic volume data passed through the crop
pipeline, then GPU-resident batches for full teacher/student forward, backward,
AdamW, and EMA. Timings exclude data loading, augmentation, monitoring, and
compilation; this checks feasibility, not training quality or maximum batch size.
`data.dataset.volume_cache_dir` is `/mnt/raid_nvme/volume_cache`; the reader
appends `s3/vesuvius-challenge-open-data/<volume path>/<level>/`, reuses existing
cached chunks, and fetches missing chunks into the same layout. Newly created
training caches use lossless VC-Delta3D compression (`quant=1`), including
occupancy/mask levels. Existing caches retain their recorded format. Keep the S3
volume URLs so partial caches can be filled. Remote metadata is still checked
when opening a volume.

To prefetch the configured volume levels, run from the repository root:

```bash
# Metadata only: report chunk counts and dense, uncompressed size.
.venv/bin/python -m dinovol_2.prefetch_volumes \
  --config dinovol_2/configs/pretrain_8_9um_heads32768.json --dry-run

# Fill the same cache used by training, with lossless compression for new stores.
.venv/bin/python -m dinovol_2.prefetch_volumes \
  --config dinovol_2/configs/pretrain_8_9um_heads32768.json \
  --connections 32 --compress-cache
```

To keep a progress log that can be followed later, add `--log-file PATH`.
This appends output and timestamped progress lines instead of terminal bars;
`--log-interval` controls the update interval in seconds (default 30). The log
includes per-level counts, percentage, rate, ETA, GETs, fetched bytes, and exit
status. Completed counts include cached and absent chunks, so the rate and ETA
measure planned positions processed, not only downloads.

```bash
.venv/bin/python -m dinovol_2.prefetch_volumes \
  --config dinovol_2/configs/pretrain_8_9um_heads32768.json \
  --connections 64 --compress-cache --log-file /tmp/prefetch.log
# In another terminal:
tail -f /tmp/prefetch.log
```

All configured occupancy/mask levels (level 5 in this recipe) are cached first,
across every selected volume. The script then reads those cached volumes in
bounded slabs and selects training-level chunks overlapping their nonzero mask,
with a one-coarse-voxel boundary margin. Filtering is enabled by default. Each
volume reports its selected/skipped chunk counts and has a progress bar sized
to the selected chunks. No labels are downloaded.

`--mask-padding N` changes that boundary margin; `--no-mask-filter` restores
full-level downloads. A coarse zero is a heuristic, not proof that finer data
is absent: skipped chunks are never recorded as missing, and training can fetch
them normally. This is a nonzero occupancy mask, not the closed/eroded sampling
envelope used by `object_mask`. Some selected chunks may still be absent.
`--dry-run` reads metadata only and reports **unfiltered** sizes; filtered counts
require the coarse cache to be populated and read. Size estimates include cached
data and absent chunks, and are not download or compressed disk-size predictions.
Configs without an occupancy level fall back to full training-level downloads.

`--scope occupancy` stops after the coarse levels; `--scope training` includes
the coarse prerequisites when filtering is enabled. Repeat
`--sample-id ID` to select individual datasets. `--cache-dir` overrides the
cache root (the directory above `s3/`).
Direct execution from `dinovol_2/` also works:
`python prefetch_volumes.py --config configs/pretrain_8_9um_heads32768.json --connections 32 --compress-cache`.
It imports the current checkout even when an older package copy is installed.

Downloads use vc_reader's cache prefill with a configurable connection limit,
`--batch-chunks` (default 512) chunks at a time. The progress bar counts
completed chunk positions, including cache hits and cached absent-chunk markers;
its GET and fetched-byte counters refer to the current level. Interrupt and rerun
the same command to resume: completed chunks are reused. Remote metadata is still
checked when opening stores.

`--compress-cache` uses vc_reader's native lossless `vc-delta3d` codec for newly
created 3D uint8/uint16 stores. Training reads these automatically with identical
voxel values. Existing stores retain their current codec, including raw caches;
this option does not convert existing stores. Omit the flag for new raw stores.
Cache path structure remains unchanged. Local HTTP regression tests cover cache
reuse, missing chunks, failed-download recovery, dry-run behavior, and Delta3D
round trips (`python -m unittest discover -s tests -p 'test_prefetch_volumes.py'`).

[`dinovol_2/configs/pretrain_8_9um.json`](dinovol_2/configs/pretrain_8_9um.json)
is a standalone pretraining config with 128³ global crops and 64³ local crops.
Volumes use pyramid level 0 or 2 to target roughly 8–9 µm voxels, as listed below.
It uses a CNN feeding a width-480 `v3` backbone with 10 full-attention transformer
blocks, a 3,456-wide SwiGLU FFN, 10 attention heads, and mixed RoPE. The recipe uses
batch size 12 per GPU, two gradient-accumulation steps, gradient checkpointing,
two global views, and four local views. Pseudo-object losses are enabled; Gram
and point supervision are disabled.
The FFN uses `mlp_ratio: 7.2` (3,456 / 480); its packed input projection produces
two 3,456-wide branches before gating.

When `use_amp` is enabled, autocast defaults to BF16 (`"amp_dtype": "bfloat16"`).
Training, monitoring, validation, and task evaluation use the same setting.
Parameters remain FP32, and BF16 runs disable gradient scaling. Set `runtime.amp_dtype` to `"float16"` to use FP16 autocast with CUDA gradient scaling, or
`"use_amp": false` to disable autocast. The aliases `bf16` and `fp16` are accepted.
Resuming uses the current config's precision setting; old configs without
`amp_dtype` now select BF16. Saved FP16 scaler state is ignored when resuming in
BF16. The FP16 performance measurements below predate this default change.

Compilation is enabled for this recipe with this setting in `runtime`:

```json
"compile": {"enabled": true, "backend": "inductor", "mode": "default", "dynamic": {"backbone": false}}
```

The trainer compiles the student and teacher backbones (CNN plus transformer)
and DINO/iBOT projection heads in place using `nn.Module.compile`. A Gram teacher
backbone is also compiled if present. Losses, token selection, optimizer/EMA
updates, and data loading remain eager. Parameter names and optimizer references
are unchanged, so checkpoints can be resumed with compilation enabled or disabled.
Compilation does not add CNN checkpointing or change precision settings.
Compiled backward graphs are captured with autocast disabled for backward,
matching the trainer's existing AMP forward / non-autocast backward sequence.

Other configs default to compilation disabled; `"compile": false` disables it.
Under DDP, `optimize_ddp` (default `false`) keeps Dynamo from splitting compiled
graphs at gradient-bucket boundaries: the split graphs drop the checkpoint
save-attention policy, so every student attention forward ran again in backward
(g256 crops on 3× H100: 5.75 → 4.47 s/step with it off). `"python_reducer"`
traces DDP's reducer into compiled autograd instead; it measured the same as `false`.
Optional settings are `backend`, `mode`, `dynamic` (default `null`, automatic
dynamic-shape handling), and `fullgraph` (default `false`, allowing graph breaks).
`dynamic` may also map `backbone`, `dino_head`, and `ibot_head` to `true`,
`false`, or `null`; unlisted modules use `null`. This recipe compiles backbones
statically, giving one graph per global/local crop shape instead of a slower
dynamic-shape recompile, while the iBOT head keeps automatic handling for its
varying number of masked tokens. With the inductor backend the trainer disables
Inductor's mix-order reduction, which in torch 2.10 returns the mask-token
gradient with the wrong shape in channels-last CNN backward graphs (8+ masked
128³ crops); disabling it had no measurable throughput cost.
Initial calls compile lazily; global/local shapes and training/evaluation paths
can each require warmup. Compilation failures are not silently suppressed.
The default mode avoids explicitly enabling CUDA-graph modes that reserve extra
workspace memory. Measure throughput and peak VRAM after warmup on the target GPU;
compiled execution can change floating-point rounding and random-number streams.
For compiler diagnostics, run with `TORCH_LOGS=graph_breaks,recompiles`.

The recipe uses these throughput and memory settings. Defaults are noted below:

- `method.ibot_fused_last_layer`: the heads return the iBOT bottleneck
  features and last-layer weight, and the loss forms the
  `[n_masked, ibot_out_dim]` logits, Sinkhorn-Knopp targets, and gradients one
  chunk of `ibot_masked_loss_chunk_size` rows at a time. Sinkhorn-Knopp reduces to
  per-prototype scales `b` with targets `softmax(teacher_logits / T + log b)`, so
  three passes over recomputed teacher logits replace the stored matrices. The
  math is unchanged; only floating-point rounding differs.
- `ibot_kernel_backend: "triton"` (optional, default `"torch"`): with
  `ibot_fused_last_layer: true` and Sinkhorn centering, tile the projection and
  Sinkhorn/soft-target-loss reductions without storing FP32 logit or target
  matrices. Backward retains a row chunk of FP16/BF16 logit gradients for cuBLAS
  feature/weight-gradient GEMMs. FP32 accumulation and the AMP logit rounding
  boundary are retained; reduction order changes rounding. No prototype sampling,
  gradient filtering, or precision reduction is used. CUDA devices with compute
  capability 8+ and contiguous FP16/BF16 features use the kernel; other inputs and
  installations without Triton use the existing PyTorch path. This setting does
  not change checkpoint parameter names or shapes. Sinkhorn reuses partial
  reduction buffers bounded by `ibot_masked_loss_chunk_size` rows (4,096 when
  unset), accumulating prototype sums in chunk order before each distributed
  reduction. This bounds scratch memory as the masked batch grows; the final
  per-row scales still grow with the batch. On SM120 GPUs, the measured
  256-wide / 131,072-prototype head uses 64-row projection tiles; other devices
  and head shapes retain 32-row tiles. Backward adds half-precision GEMM results
  directly into the FP32 weight-gradient accumulator without a separate FP32
  conversion buffer. Precision and the backward row chunk size are unchanged.
- `backbone.deeper_embed_channels_last`: CNN activations and weights use the
  channels-last 3D layout, which cuDNN's tensor-core convolutions use natively.
  Weights are converted after initialization; checkpoints are layout-independent.
- `backbone.checkpoint_save_attention: true` (default): when gradient checkpointing
  is enabled, retain fused SDPA results and their backward auxiliaries while
  recomputing the rest of each transformer block. This also supports block
  chunking. The math-attention fallback retains the original recomputation
  policy, avoiding saved quadratic attention matrices. Set this to `false`
  to restore the original transformer checkpoint policy. Fused attention with
  nonzero attention dropout is also recomputed so that replay preserves the RNG
  stream for subsequent dropout operations.
- `backbone.deeper_embed_norm_backend: "auto"` (default): use a Triton CNN channel
  normalization on supported CUDA inputs, including fused ReLU and residual/ReLU
  where applicable. The custom backward finishes input and affine gradients
  together, preventing cross-stage compiler fusion from extending full-volume
  buffer lifetimes. It recomputes statistics and uses bounded FP32 affine-gradient
  scratch space, with no atomic reductions. FP32 statistics and affine arithmetic
  and the original FP16/BF16 activation rounding boundaries are preserved;
  reduction order can change rounding. Outputs use channels-last 3D layout.
  NVIDIA compute capability 8+, up to 256 channels, FP16/BF16/FP32 5D activations,
  and FP32 affine parameters are supported. CPU, other shapes/dtypes, and
  installations without Triton fall back to PyTorch. `"triton"` has the same
  compatibility fallback; `"torch"` disables the custom path. Use `"torch"` for
  higher-order differentiation. Parameter names and shapes are unchanged.
  An isolated full-resolution forward/backward comparison is available with
  `AGENTS_AGENT_MODE=1 .venv/bin/python -m dinovol_2.bench_kernels channel_norm
  --dim 32 --spatial-size 192 --batch-size 2 --backend triton --compile`;
  use `--backend torch --compile` for the compiled reference. This microbenchmark
  uses synthetic activations and does not predict whole-model peak memory.
- `backbone.attention_backend: "flash"` (default): prefer FlashAttention, retaining
  the other SDPA kernels as fallbacks when it is unavailable.
- `backbone.deeper_embed_batch_chunk_size: 1` (default): embed one view at a time
  through the CNN to lower peak VRAM, while preserving every view. Set `null`
  to embed the whole batch together.
- `runtime.num_threads` (optional positive integer): set PyTorch CPU intra-op
  threads before model and data-loader setup. This is independent of
  `data.num_workers`; omitted or `null` retains the current PyTorch setting.
  `pretrain_8_9um_heads32768.json` uses `num_threads: 1` to avoid excessive
  threading overhead when stacking raw crops, and CNN batch chunk size 4.
  Run it with the usual `python pretrain.py configs/pretrain_8_9um_heads32768.json`
  from `dinovol_2/`; no `OMP_NUM_THREADS` environment variable is needed.
- `fused_optimizer`: fused CUDA AdamW.
- `cuda_expandable_segments`: the CUDA caching allocator uses expandable
  segments, avoiding fragmentation-driven cache flushes near full memory.
- `cudnn_benchmark`: cuDNN autotunes each convolution's algorithm for the
  (fixed) crop shapes on first use. On the H100 this cut the
  `pretrain_8_9um.json` step from 1.65 s to 1.53 s. Algorithm choice can change
  floating-point rounding.
- `compile.mode: "default"` (used by `pretrain_8_9um.json`) uses regular
  Inductor compilation without maximum autotuning. This reduces startup time
  when testing changes. Maximum autotuning remains an explicit opt-in; the
  historical measurements below used it.

On an RTX 5090 with PyTorch 2.10/CUDA 12.8, the `teacher_585k.pt` configuration
(depth 10, width 480, 10 heads, patch size 8) was measured on one fixed real
PHerc0125 sample with two 192³ global and two 64³ local views. Both branches
were initialized from the teacher checkpoint. With FP16 autocast, cuDNN attention,
and `max-autotune-no-cudagraphs`, three warmups followed by ten forward/backward
iterations gave:

| checkpoint / CNN normalization | mean ms | median [min–max] ms | peak allocated GiB |
| --- | ---: | ---: | ---: |
| original / PyTorch | 622 | 617 [611–641] | 11.44 |
| save attention / PyTorch | 572 | 569 [564–596] | 11.44 |
| save attention / Triton | 559 | 557 [548–576] | 9.25 |

These exclude compilation, data loading/augmentation, optimizer steps/moments,
and EMA. The fixture has unlabeled object points and no surface/fiber/ink labels.
The custom CNN path reduces overlapping full-resolution backward buffers and
layout conversions; this whole-model result is distinct from the isolated
normalization benchmark above. All 160.7M gradient elements were compared:
the combined implementation had 0.61% relative L2 error and 0.99998 cosine
similarity to the original path on this batch, with finite gradients throughout.
The switches above retain the original paths for comparison.

A separate comparison with both optimizations and `backbone.attention_backend:
"flash"` took 523 ms mean, 519 ms median [516–546], with the same 9.25 GiB
allocated peak. The profiler confirmed FlashAttention forward and backward.
Compared with the optimized cuDNN run, full gradients differed by 0.56% relative
L2 with 0.99998 cosine similarity. These historical single-batch checks do not
assess training convergence.

With BF16 and regular compilation (`mode: "default"`), the same four-view
workload measured 557 ms mean and 9.25 GiB peak allocated with cuDNN attention
and whole-batch CNN embedding. FlashAttention plus CNN chunk size 1 measured
526 ms mean and 8.72 GiB peak allocated over ten steps after three warmups.
Those are now the model defaults and the settings in `pretrain_8_9um.json`.
The timing and memory exclusions listed above still apply.

Historical optimizer-step measurements used an earlier version of
`pretrain_8_9um.json` with width 288, a 2,048-wide FFN, a 16-channel CNN stem,
and two local views. They do not measure the current recipe. On one H100
(batch 16, 2 accumulation steps, `train_step` on real batches preloaded into
memory so there is no data wait; median of 10 steps after 6 warmup steps):

| setting | s/step | samples/s |
| --- | --- | --- |
| previous config | 1.649 | 19.4 |
| + `cudnn_benchmark` | 1.527 | 21.0 |
| + `backbone.attention_backend: "cudnn"` | 1.389 | 23.0 |
| + `compile.mode: "max-autotune-no-cudagraphs"` | 1.350 | 23.7 |

In those measurements, the GPU was the bottleneck (97–100% utilization in
training; the loaders supplied about 46 samples/s). The largest cost was the CNN embedding's
full-resolution layers: with 16 channels, a 16→16 3×3×3 convolution at 128³ runs
at about 87 TFLOPS, against about 600 TFLOPS for 128→128 at 32³ with the same
arithmetic, because the narrow channel dimension leaves tensor-core tiles
mostly empty.
- `dataset.occupancy_level`: the pyramid level (5 here, 32× coarser) whose
  nonzero voxels, dilated by one cell, bound each source window's nonzero
  fraction. Windows that cannot reach `nonzero_threshold` are rejected before any
  read, so the accepted windows and their distribution are unchanged. Masked-out
  chunks are absent from the S3 stores, so these reads were otherwise wasted.
  The coarse masks are read once at startup and only cover the usable bounding box.
- `dataset.object_mask` (`enabled`, `gap_um` 2000, `z_trim_pct` 0.05): source
  windows lie entirely inside the scanned object, replacing the central
  `vol_trim_pct` box (which both reached past flattened scrolls and cut off
  interior of wide ones). The published volumes are SAM2-masked with a dilated
  margin of air, so at startup the `occupancy_level` cells (32× coarser; the
  2.4 µm volumes mean-pool their 8× level, streamed in z slabs) are split into
  tissue and air by an Otsu threshold, closed over `gap_um` so the space between
  wraps and interior air chambers (open to the outside through gaps narrower than
  2 mm) count as inside, hole-filled per z slice and in 3D, intersected with the
  SAM2 mask (so the closing cannot spread into real exterior air), with components
  under 1% of the largest dropped. A window may start in a cell only if a window
  starting anywhere in that cell covers only object cells (conservative by up to
  one cell), and only outside the bottom and top `z_trim_pct` of z slices.
  Objects thinner than a window (fragments, flattened pieces) set
  `object_mask_min_inside` (e.g. 0.5) in their dataset entry: at least that
  fraction of the window's cells must be inside instead of all of them.
  `object_mask_source: "sam2"` in a dataset entry uses the published SAM2 mask
  itself (nonzero cells, eroded by one cell so windows stay off its edge, air
  margin included) instead of the tissue envelope; PHercMAN5, a box of fragments
  with large air chambers, uses it.
  Starts are uniform over those cells; volume weights follow their counts. Every
  crop is cut from inside its window, so no crop reaches outside the object.
  Both nonzero checks are skipped (the occupancy pre-check and the post-read
  `nonzero_threshold` check): every drawn window is used. Needs `pixel_size_um` per dataset.
  Measured before the change by simulating the old sampler on these masks: on
  average 9% of global crops were less than half inside the object (up to 23%
  on PHerc0826). Startup reads ~13 GB nominal (less in practice: masked-out
  chunks are absent from S3), most of it the twelve 2.2–2.4 µm volumes' 8× levels.
- `dataset.read_ahead`: each loader process reads this many future source
  windows in background threads while it prepares crop and point metadata. Window
  locations are still drawn in the loader process, so sampling stays
  deterministic, but enabling it changes the order of random draws.
- `dataset.global_crop_scale: [0.18, 0.45]` /
  `dataset.local_crop_scale: [0.023, 0.057]`: views are resampled only 0.87–1.18×
  from the 192³ source window (global 108–147 → 128 voxels, local 55–74 → 64)
  with Gaussian blur enabled as part of the augmentation. The zoom range
  covers the 7.9–9.4 µm spread in voxel size between scans.
- `num_workers: 24`, `prefetch_factor: 2`, `persistent_workers: true`:
  workers read source windows and prepare crop plans ahead of batched CUDA processing.

The teacher forward now runs before the student forward, so its no-grad
intermediates are freed before student activations accumulate.

The model option `attention_type` accepts `"full"` (the default, used in this recipe)
or `"axial"`. Each axial block has three sequential attention
sublayers along D, H, and W, each with its own normalization, projections, and
residual update, followed by one FFN. Patch queries attend to their spatial
line plus CLS/register tokens; CLS/register queries attend to all tokens on
each pass. Thus global crop representations remain available for DINO, and
spatial outputs remain available for iBOT. RoPE is applied using the original
grid coordinates before grouping lines. `rope_type` independently selects the
positional encoding and does not select the attention pattern.

Axial attention supports variable crop grids and gradient checkpointing. It
reduces attention interactions but adds two sets of attention projections per
3D block; runtime and training quality should be measured on the target GPU.
Full-attention checkpoints keep their existing parameter layout when
`attention_type` is omitted. Switching to axial adds parameters and requires
a matching checkpoint or a new training run.

The CNN uses the existing `deeper` embedding with a 32-channel full-resolution
stem: one 3×3×3 stride-1 convolution, normalization, and activation. Four residual
stages follow, with 32, 64, 128, and 256 channels, strides 1, 2, 2, and 2, and
1, 2, 2, and 1 basic residual blocks (two 3×3×3 convolutions per block).
The first stage operates entirely at full resolution; subsequent stages
downsample in the first convolution of their first block. This gives three
convolutions before the first downsampling, enough to resolve one-voxel
structure while keeping full-resolution activations small. Capacity sits in the
64³ and 32³ stages; a single 256-channel block at token resolution is followed
by a 1×1×1 projection to the 480-wide EVA tokens. Residual skip connections
retain their channel projections. Total stride is 8, giving 4,096 global
tokens and 512 local tokens, before CLS/register tokens. The CNN trains at the full learning rate
(`patch_embed_lr_mult: 1.0`).

The recipe uses a 192³ source sampling window, from which augmented crops are
drawn. CNN convolutions use zero padding, and the model receives exactly the
128³ global and 64³ local crops. There is no halo expansion, extra context read,
or cropping of the embedded grid. The recipe retains the historical output-directory
name `dinovol_pretrain_8_9um_cnn192proj_10blocks_ffn2048_full_g128_p8_stem16/`;
that name no longer describes its architecture. Since automatic resume is enabled,
use a fresh output directory for a new architecture unless its checkpoint is compatible.

The configurable CNN options under `model` are:

```json
{
  "embedding_type": "deeper",
  "embed_dim": 480,
  "num_heads": 10,
  "patch_size": [8, 8, 8],
  "deeper_embed_stage_channels": [32, 64, 128, 256],
  "deeper_embed_stage_strides": [1, 2, 2, 2],
  "deeper_embed_depth_per_level": [1, 2, 2, 1],
  "deeper_embed_use_stem": true,
  "deeper_embed_stem_channels": 32,
  "deeper_embed_stem_type": "conv",
  "deeper_embed_final_projection": true
}
```

Without a final projection, the last stage must have `embed_dim` channels.
Stage channel/depth counts must match the stride list, whose per-axis product
must equal `patch_size`. Each stride entry can be a scalar or a per-axis list
of 1s and 2s. When omitted, strides are derived from `patch_size` as before.
Stem width defaults to 32, and stem type defaults to the embedding block style
(a residual stem for the standard deeper embedding); `"conv"` selects a single
convolution with normalization and activation.
Omitted CNN architecture options preserve the existing deeper embedding's
parameter layout. All CNN embeddings now use zero padding; older checkpoints
can load with matching architecture, but their boundary behavior changes.
Spatial CNN chunking and the separate `*_view_size` dataset settings have been
removed; use `*_crop_size` and optionally `deeper_embed_batch_chunk_size`.

The volume list is pinned from the public
[scan metadata](https://vesuvius-challenge-open-data.s3.amazonaws.com/metadata.json),
retrieved on 2026-10-11. It contains one masked intensity OME-Zarr per eligible
scroll sample (32 in total):

- 24 ESRF volumes at 8.640–9.366 µm and two Diamond volumes at 7.910 µm
  (PHerc0172 and PHerc1667, treated as approximately 8 µm), at scale 0.
- Five scrolls whose 2.4 µm ESRF scans carry fiber predictions, used at pyramid
  level 2 (9.6 µm): PHerc0139, PHerc0332, PHerc1451 and PHercParis4 (replacing
  their 7.9–9.4 µm volumes) and PHerc1299 (no other volume near this resolution).
  Their fiber and surface predictions are on the same grid, so no registration
  is needed.

`sample_id`, `pixel_size_um`, and `scan_location` in each entry document the
selection; the loader uses `volume_path`, `volume_scale`, and (with
`object_mask`) `pixel_size_um`. Sampling retains the
existing weighting by valid crop starts, rather than equal weight per scroll.
Occupancy cells cover 2^`occupancy_level` selected-scale voxels on every volume:
level-2 volumes read the same pyramid level and max-pool it.

PHerc0172 uses the newer cropped export `20241024131839`. PHercMAN5, PHercMANB,
PHercMANBp, PHercParis3, PHerc0009B, PHerc0343P and PHerc0500P2 (all ESRF BM18) are
read from their 2.2–2.4 µm masked scans at scale 2 (8.9–9.6 µm), like PHerc0139,
PHerc0332, PHerc1451, PHerc1299 and PHercParis4. PHercParis3 has no surface or fiber
predictions in this format and trains without object labels. MANBp, 0343P and 0500P2
are thinner than a source window and use `object_mask_min_inside: 0.5`.

### Interpolation and iBOT kernel validation

Cross-view teacher interpolation selects the valid masked coordinates before
sampling. On CUDA with Triton it accumulates the eight neighbours directly into
the output, avoiding copied source grids and `[points, 8, channels] intermediates.
CPU, differentiable callers, and installations without Triton use the shared
PyTorch sampler. Point supervision's differentiable sampler is unchanged.

The real-volume validator checks that every required cached Zarr chunk exists,
reads four overlapping 192³ crops, applies the checkpoint's normalization, and
encodes masked/unmasked views with its teacher weights. It compares interpolation,
Sinkhorn scales, loss, and feature/classifier gradients. New fixtures use BF16
autocast without gradient scaling. The saved fixture allows both backends to benchmark identical real features without I/O or
backbone time in the measurement. It is an operator validation, not a full
training throughput or downstream-quality measurement.

```bash
AGENTS_AGENT_MODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m dinovol_2.validate_real_kernels \
  --checkpoint /mnt/raid_nvme/dinovol_ckpts/teacher_585k.pt \
  --volume /mnt/raid_nvme/volume_cache/s3/vesuvius-challenge-open-data/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 \
  --start 10240 3840 3840 --features /tmp/dinovol-real-kernel-features.pt
```

Recheck that fixture with `--reuse --features /tmp/dinovol-real-kernel-features.pt`
instead of the checkpoint/volume arguments. To benchmark, run each command below
with both `--backend torch` and `--backend triton`, sequentially on an idle GPU:

```bash
AGENTS_AGENT_MODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m dinovol_2.bench_kernels interpolation \
  --backend torch --dtype float32 --features /tmp/dinovol-real-kernel-features.pt \
  --warmup 6 --iterations 20 --profile

AGENTS_AGENT_MODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m dinovol_2.bench_kernels ibot \
  --backend torch --compile --features /tmp/dinovol-real-kernel-features.pt \
  --warmup 6 --iterations 20 --profile
```

`--compile` uses regular Inductor compilation (`mode="default"`) for the iBOT
baseline; the Triton backend supplies its own kernels. Omitting `--features`
benchmarks seeded synthetic inputs (BF16 by default); `--rows`, `--dim`,
`--prototypes`, and `--chunk-size` control the iBOT workload. No dependencies are installed by these
commands. CUDA access is required for benchmarks and real-volume validation.

Measured on an RTX 5090, PyTorch 2.10.0+cu128 / Triton 3.6.0, using the above real
crops (origins ZYX: `(10240,3840,3840)`, `(10368,3968,3968)`,
`(10272,3857,3863)`, `(10387,3997,3979)`), 6,007 selected rows, 131,072 prototypes,
256-wide FP16 bottlenecks, and 4,096-row chunks. Timings are synchronized wall time
after six warmups, over twenty iterations, excluding compilation and profiling.
Interpolation uses FP32 token features; iBOT includes all three Sinkhorn
iterations, loss forward, and backward.

| Operation | Backend | Mean / median ms | Min–max ms | Peak allocated MiB |
| --- | --- | --- | --- | --- |
| Cross-view interpolation + selection | Original PyTorch | 3.192 / 3.004 | 2.988–3.699 | 1940.4 |
| Cross-view interpolation + selection | Selected Triton | 0.036 / 0.034 | 0.032–0.052 | 113.7 |
| iBOT including backward | Compiled PyTorch | 36.005 / 35.867 | 34.768–37.802 | 4378.1 |
| iBOT including backward | Tiled Triton | 30.399 / 30.228 | 29.300–31.929 | 1490.1 |

These peaks include the operator inputs and outputs, not the model or CUDA
allocator reservation. The interpolation profile was dominated by indexing,
weighted products, and reductions; tiled iBOT is dominated by projection/reduction
kernels and gradient GEMMs. The real-data loss differed by at most `4.77e-7` across
validation runs; gradient relative L2 differences were below `3.7e-5` and interpolation maximum
absolute error was `9.54e-7`. This is floating-point agreement, not bitwise
equivalence. Benchmark on the training GPU before enabling the optional iBOT
backend, especially for different prototype counts or bottleneck widths.

The subsequent iBOT tile/scratch changes were checked on one real 192³ global
crop and one 64³ local crop from the same PHerc0125 array and checkpoint, at
ZYX origins `(10240,3840,3840)` and `(10305,3901,3897)`. The global view had 4,182
masked tokens, with 131,072 prototypes, 256-wide FP16 bottlenecks, and 4,096-row
chunks. The local view had 512 tokens; local tokens do not enter the iBOT loss.
On the same RTX 5090 / PyTorch 2.10.0 / Triton 3.6.0 environment, synchronized
operator timings over 30 iterations after six warmups were:

| iBOT including Sinkhorn and backward | Mean / median ms | Min–max ms | Peak allocated MiB |
| --- | --- | --- | --- |
| Initial tiled kernels | 20.921 / 20.628 | 20.222–22.201 | 1588.1 |
| Tuned tiles, bounded Sinkhorn, no FP32 conversion buffer | 17.424 / 17.365 | 16.654–18.541 | 1460.1 |

Isolated Sinkhorn scratch/output overhead fell from 67.0 to 34.0 MiB.
The final loss matched the PyTorch reference on this fixture; feature and weight
gradient relative L2 errors were `3.73e-5` and `2.78e-5` or less, using an upstream
AMP gradient scale of 1,024. These peaks include the retained fixture tensors,
not the backbone, and timings exclude data loading, encoding, compilation, and
profiling. This is not a full training-step measurement: cross-view training
requires two global views. The kernel regression command above checks both
projection tiles, FP16/BF16 gradients, a bounded allocation budget for all three
Sinkhorn reduction modes, and distributed reductions with an empty local shard.

### Local benchmark launcher

`dinovol_2/bench_speed.py` is a machine-specific launcher using the paths defined
in that file and GPU 6. On the configured benchmark host, run:

```bash
python -m dinovol_2.bench_speed launch
python -m dinovol_2.bench_speed status
```

Each launch creates a fresh `run-*` directory under `BENCH_ROOT`, next to the
source `RUN_DIR`, with its own config, checkpoints, log, and PID file. It resumes
explicitly from `RUN_DIR/checkpoint_step_160000.pt`; the source checkpoint is read
in place, and the source config, logs, and other checkpoints are preserved.
The seed checkpoint must exist before launch. `status` reads the latest launch
recorded in `BENCH_ROOT/latest-run.txt`. Earlier benchmark directories are kept,
including when a later launch fails. The launcher does not stop existing GPU
processes; choose a free GPU before running it.

### CUDA data pipeline

Dinovol requires the sibling `../vc_reader` package built with CUDA, a CUDA-capable
PyTorch installation, and an NVIDIA GPU. `pyproject.toml` resolves vc_reader from
that checkout and enables its CUDA build. Follow [vc_reader's build requirements](../vc_reader/README.md)
for the native libraries and CUDA toolkit, then run `uv sync` from `dinovol/`.
The default build targets the visible GPU (`CMAKE_CUDA_ARCHITECTURES=native`).
For a build machine without a visible GPU, specify the deployment architecture,
for example `uv sync --config-setting-package vc-reader:cmake.define.CMAKE_CUDA_ARCHITECTURES=120-real`.
Rebuild vc_reader after changing its native sources.

`BatchDataLoader` workers use the native reader and sample raw crop windows plus
point metadata. The parent process (`BatchProcessor`) normalizes each crop
**before** native affine resampling, then applies scanner, geometry and intensity
transforms. Processing runs on the training device's backend: batched on CUDA, or
per view on CPU with the same seeded native plans (CPU runs are for tests and
references).
Images remain CUDA tensors through collation and the model. Point coordinates,
object labels and cross-view token targets share the image geometry. Paired
Gram-teacher crops share that geometry and optionally the augmentation seed.
Inference normalization also uses CUDA.

Each DDP rank's loader
draws its worker seeds from its own generator (one global torch draw mixed with the
rank): resuming from a checkpoint with a single RNG state restores identical states
on every rank, which previously gave all ranks identical samples.
`data.gpu_prefetch: true` processes the next batch on a side CUDA stream in a
background thread; with the GPU saturated by training it measured slower on one
H100 (4.45 vs 4.34 s/step), so it is off by default.

All image stages use `Pipeline.batch()`. For the batch-12 recipe with two global
and four local views per sample, intensity transforms process all 24 global
crops together and all 48 local crops together. Preparation groups variable input
sizes; geometry groups matching output shapes and sampled operations. Per-axis
affine scales support anisotropic crops. Every view has its own random seed;
`augmentation: "dino"` selects the lighter contrast/brightness recipe.

To benchmark only data delivery using the local partial volume cache:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dinovol_2.bench_data_pipeline --prepare
.venv/bin/python -m dinovol_2.bench_data_pipeline --warmup 48 --batches 120 --tag run1 --profile
.venv/bin/python -m unittest discover -s tests -p 'test_cuda_pipeline.py' -v
```

The default config is `dinovol_2/configs/pretrain_8_9um_heads32768.json`; the cache
is `/mnt/raid_nvme/volume_cache/s3/vesuvius-challenge-open-data`. Preparation
inventories files locally and samples only complete chunk neighborhoods, with
nonzero rejection. Missing occupancy masks and mesh/surface/fiber label sources
are excluded from this benchmark; unlabeled object points and cross-view token
targets remain enabled. No model or optimizer is timed. The exact inventory,
resolved configuration, batch latencies and optional CUDA trace are written to
`perf_results/cuda_pipeline/`. Warmup and profiling are excluded from throughput.

### Pseudo-object losses

To encourage object-centric features (each papyrus sheet and each fiber a
distinct object) without full supervision, the recipe adds small point and
object losses on pseudo-labels derived from published predictions:

- Sheets: the binary `surface-m7` recto surface prediction (29 volumes;
  `surface_path`, `surface_level`). Connected components are found inside 48³
  blocks and kept only if they are a single layer: every line along the sheet
  normal crosses them once (the normal from PCA and, for thin slabs, within the
  y-x plane). Pieces in adjacent blocks are joined only when the joined piece is
  still a single layer locally and no block would hold two pieces of the group.
  A sheet may therefore be split into several objects, but neighbouring wraps,
  which touch almost everywhere, are never merged into one.
- Fibers: the `fibers-20260915212757` presence prediction (5 volumes; 19.2 µm, so
  `fiber_level: 3` and `fiber_factor: 2` relative to the 9.6 µm image),
  thresholded at 0.5. Neighbouring voxels are joined only if their decoded fiber
  directions agree (|cos| ≥ 0.85), keeping the crossing fibers of the two papyrus
  layers apart.
- Two objects are marked as different only when that is provable: sheets whose
  union clearly fails the single-layer test near their closest approach (stacked
  layers), and fibers at a large angle. Other pairs are ignored by the losses.

`dataset.object_points` controls sampling. Both global crop regions are drawn
first; labels are computed on one `slab_thickness`-voxel (16) z slab inside
their overlap, so every labeled object is visible in both views. Up to
`max_labeled_points` (512) points, `points_per_object` (16) per object and
`max_objects` (64) objects, are taken from the labels, and the rest of the
`points_per_sample` (1024) are drawn uniformly in the overlap. Points travel into
each view through the crop/resize mapping and the spatial augmentations like
keypoints. On real data a sample carries about 110 labeled points on 7 objects,
68% of samples have at least one provably different pair, and labeling costs
about 0.3 s per sample in a loader worker.

`object_losses` adds, for each view, a point embedding from a small MLP over the
trilinearly interpolated ViT tokens and CNN stage outputs (32, 64 and 128
channels at full, 1/2 and 1/4 resolution), and compares the student with the EMA
teacher's other view:

- `point_weight`: the embedding at each point should agree (1 − cosine) with the
  teacher's at the same physical point in the other view. This term needs no
  labels and has no negatives: an unlabeled point nearby may lie on the same
  sheet or fiber, so only the object terms push embeddings apart. (A first
  version contrasted every point against all others; the monitor's dense panel
  then showed per-voxel fingerprints, even in air.)
- `object_weight`: points on the same object are positives, points on provably
  different objects negatives (InfoNCE, `object_temperature` 0.1).
- `region_weight`: the same at object level on averaged token features with a
  projection head (DetCon-style).

Student points in iBOT-masked tokens are skipped, since their voxels are hidden.
Each weight is 0.1 relative to the DINO loss, and all three ramp up linearly over
`ramp_steps` (2000) from the step the heads were added. A checkpoint without the
heads can be resumed: the heads are initialized (the teacher's copied from the
student) and the optimizer state of existing parameters is kept.

`grad_accumulation_steps: 2` runs two batches of 12 per optimizer step
(effective batch 24 per GPU). The configured learning rate is `1.768e-4`.

`dataset.augmentation: "full"` is the default. Geometry chooses uniformly among
all 48 cube orientations: six axis permutations and independent 50% flips on
each axis. This includes every right-angle rotation and reflection without a
second, duplicate mirror operation. Noncubic views use only permutations that
preserve both student and paired teacher shapes.

Intensity probabilities below are independent per view, with all image channels
participating when an effect is selected. These are moderate starting settings;
training quality should guide subsequent tuning.

| Probability | Transforms |
| --- | --- |
| 25% | contrast, gamma |
| 15% | bias field, brightness gradient, local contrast, local gamma, brightness add, invert, slice illumination |
| 10% | CLAHE, low resolution, plasma brightness/contrast, Rician noise, sharpen, unsharp mask, vignetting, smear |
| 8% | Gaussian blur, Gibbs ringing |
| 5% | defocus, median filter |

Rician noise uses a standard deviation of 1–4 raw uint8 intensity levels before
normalization; magnitude noise requires nonnegative source intensities. Smear
and slice illumination run before orientation changes, so artifacts follow scan
axes. Gaussian blur uses sigma 0.3–0.8 voxels. The full recipe has no FDA or pixel
distribution adaptation: each crop's augmentation depends on its own image and
seed, independent of its batch companions. This also applies to existing DINO
recipes using `augmentation: "full"`; continuing an older run uses the revised
augmentation distribution.

Only geometry applies to supervision: label IDs and values are unchanged;
point coordinates, object points and token correspondences follow their image's
geometry. Worker point metadata uses vc_reader's native `Pipeline.map_points()`
with the same spatial operations as CUDA images, without allocating an image.
Intensity stages receive images only. Dense masks supplied to vc_reader should
be declared `Label()` for geometry with nearest-neighbor sampling and exclusion
from intensity transforms. `"dino"` uses the same geometry with contrast and
brightness jitter. Paired Gram views share geometry and, when enabled, intensity
seeds and reference crops.

`ibot_targets: "cross_view"` (used by `pretrain_8_9um.json`; default
`"same_view"`) takes the teacher's iBOT target for a masked student token from the
other global view, at the same physical location (the teacher's patch tokens
interpolated there), instead of from the same token of the same unmasked view.
With same-view targets, anything in the target that depends on the token's place in
the crop can be predicted from that place alone, which the network can read from
the crop borders (zero padding, attention range). This "positional collapse" is a
known failure of masked-token objectives (CAPI, arXiv:2502.08769). Here it took
over tokens without tissue: from about 110k steps the teacher's tokens in empty
regions encoded their distance to the crop faces along y (the horizontal bars),
grew through the transformer blocks (on a blank input the per-position token
variance rose from 8.7 at 110k to 85 at 135k, 96% of it along y), and persisted
after adding rotations; RoPE was not involved (shifting the teacher's RoPE
coordinates did not move it). Centering the targets per position did not remove
it, because the code was present only in empty tokens. The two global crops have
independent offsets, scales and orientations, so a token's place in the student's
crop says almost nothing about the teacher's position in its own crop. Only masked
tokens inside the other view get a target (about 58% on average); their weights are
renormalized per view, and the kept fraction is logged as `ibot_target_fraction`
(`ibot_tgt` in the progress bar). Validation batches keep same-view targets.

Run from `dinovol/` with the existing environment:

```bash
AGENTS_AGENT_MODE=1 .venv/bin/python -m dinovol_2.pretrain dinovol_2/configs/pretrain_8_9um.json
```

The URLs are public and require no credentials file. Volume selection and
scale-0 array metadata were checked; GPU memory requirements and training quality
have not been measured for this recipe. Adjust `batch_size` for the available GPU.

## License

Original Dinovol code is available under the [MIT License](LICENSE).
Third-party code retains its upstream terms; see
[Third-Party Notices](THIRD_PARTY_NOTICES.md).

## Backbone and learning-rate options

The following settings can be added to a training config:

```json
{
  "optimizer": {"lr_schedule": "constant", "warmup_steps": 1000},
  "method": {"koleo_distributed": true, "koleo_loss_group_size": 16},
  "backbone": {
    "rope_type": "axial",
    "scale_mlp": false,
    "mlp_ratio": 2.0,
    "qkv_bias": false,
    "untie_cls_and_patch_norms": false,
    "untie_global_and_local_cls_norm": true
  }
}
```

- `optimizer.lr_schedule` defaults to `constant`. `constant` uses the existing linear
  warmup and then holds the configured `lr`, including beyond `max_iterations`;
  it ignores `min_lr`. Last-layer freezing and parameter-group LR multipliers
  still apply. Weight decay, teacher momentum, and temperature retain their
  own schedules. Weight decay defaults to a constant `0.04` and teacher
  momentum to a constant `0.994`; overriding their initial values also changes
  their default final values. Set `weight_decay_end` equal to `weight_decay` and
  `final_momentum_teacher` equal to `momentum_teacher` to hold those constant too.
  `warmup_steps: 0` disables LR warmup; otherwise the default is 10% of the run.
- `scale_mlp`, `mlp_ratio`, and `qkv_bias` default to `false`, `2.0`, and
  `false`, following the DINOv3 7B pretraining block. `scale_mlp: false`
  removes the extra normalization inside SwiGLU; the usual pre-attention and
  pre-MLP norms remain. Our ratio specifies the effective hidden width directly:
  DINOv3's `ffn_ratio: 3` applies an internal two-thirds adjustment. Older presets
  retain `true`, `8/3`, and `true`. To load checkpoints from the earlier `v3`
  architecture, preserve their saved model configuration or explicitly set all
  three old values (`mlp_ratio: 2.6666666666666665` in JSON); changing these
  settings changes parameter shapes and state-dict keys.
- `qk_norm` (default `false` for all presets) applies separate learned RMSNorms
  to Q and K over each head's channels after projection and before RoPE, for
  both full and axial attention. Each norm shares its channel scales across
  heads and uses epsilon `1e-6`; V and the attention scaling are unchanged.
  `pretrain_8_9um_heads32768.json` enables it. Enabling it adds Q/K norm weights
  and changes attention behavior: use a fresh run/output directory rather than
  auto-resuming a checkpoint trained without it. Leave it disabled to preserve
  existing checkpoint layouts and behavior.
- `attention_backend` (default `"flash"`) names the preferred
  fused attention kernel: `cudnn`, `flash`, `efficient` or `math`, with the others
  as fallbacks. Each attention call applies it, so compiled graphs record the
  choice when traced (a process-wide setting would not reach graphs reloaded from
  the compile cache). Set `null` to use PyTorch's kernel selection, or set
  `"cudnn"` to prefer cuDNN. Performance depends on the GPU and token shape;
  `pretrain_8_9um.json` uses `"flash"`.
- `rope_type` selects 3D `axial`, learnable per-block `mixed`, or `compass`
  implementation. The default is `axial` for `v3`, `mixed` for `v2`, and `axial`
  for the original unversioned model. All support variable crop sizes and coordinate rescaling.
  The attention head dimension must be divisible by six for axial/mixed 3D RoPE;
  Compass only requires an even head dimension.
- `rope_type: "compass"` implements [Compass-RoPE](https://openreview.net/pdf?id=kbIXDF7PD0)
  (Section 5 and Appendix F): signed learnable radii, stratified angular
  initialization, and unitary Fourier mixing within each head, independently
  per block. Its 2D path implements the paper's complex DFT exactly using real
  matrix products. The paper does not define a 3D version: Dinovol extends it
  with spherical directions (independently shuffled stratified azimuth and
  stratified cos(polar)) and a real orthogonal Hartley transform across pairs,
  applied identically to all three frequency components. This preserves frequency
  energy and commutes with spatial rotations. It is an unvalidated 3D adaptation,
  not a reproduction of the paper's 2D results.
  Phases use Cartesian dot products, equivalent to the polar formula without
  singularities at the origin, and retain Dinovol's normalized coordinates,
  `2*pi` frequency convention and coordinate augmentations. Radii initialize
  from the configured geometric period schedule over all pairs, with 1% uniform
  multiplicative jitter (the paper leaves the noise amplitude unspecified).
  In both 2D and 3D, azimuth assignments are independently shuffled per head to
  avoid coupling direction to the ordered radii. This removes that source of
  initialization bias; learned frequencies are not constrained to be isotropic.
  Saved radii and angles are restored as usual when loading a checkpoint.
  Set `rope_kwargs: {"use_dft": false}` for the no-mixing ablation, or
  `rope_kwargs: {"radial_jitter": 0.0}` to disable initialization noise.
  Phase computation disables autocast and requires FP32 (default) or FP64;
  radii and angles receive no weight decay, as with mixed frequencies.
  `pretrain_8_9um_heads32768.json` enables Compass. Start a fresh run when switching
  from axial/mixed: their frequency tensors and optimizer states cannot be
  resumed as Compass parameters. Existing Compass checkpoints resume normally.
- `rope_shift_coords`, `rope_jitter_coords` and `rope_rescale_coords` augment the
  student's RoPE coordinates during training (the EMA teacher always uses the
  plain grid): a uniform shift in `[-shift, shift]` per axis (coordinates span
  `[-1, 1]`), an independent log-uniform stretch in `[1/jitter, jitter]` per axis,
  and one log-uniform isotropic scale in `[1/rescale, rescale]`. Only rescaling
  (`2.0`) is on by default. `pretrain_8_9um.json` uses mixed RoPE with shift `1.5`,
  jitter `1.5` and rescale `2.5`: with axial RoPE that run's teacher drifted, from
  about 110k steps, to patch tokens that vary along one axis only (horizontal bars
  in the token PCA, first in crops with little tissue), while iBOT loss dropped
  sharply. The run was resumed from 110k with these settings. Axial RoPE lets a head attend
  by the offset along a single axis, which averages whole planes of tokens.
  Mixed RoPE with these settings did not stop the drift (share of patch-token
  variance explained by y in low-tissue crops: 0.090 at 110k, 0.107 axial and 0.103
  mixed at 115k), nor did adding rotations and transposes from 115k. The cause was
  the same-view iBOT targets (see `ibot_targets`); the run was resumed from 140k with
  cross-view targets and the full augmentation.
- `untie_cls_and_patch_norms` gives CLS/register tokens their own output norm;
  patch tokens keep the original `norm`.
- `untie_global_and_local_cls_norm` adds a separate CLS/register output norm for
  local crops during student training. Evaluation and the EMA teacher use the
  global norm. This flag defaults to `true` for `v3` and `false` for older presets;
  `untie_cls_and_patch_norms` remains `false` in all presets.
- `koleo_distributed` defaults to `true`: with DDP, KoLeo compares each view's
  embeddings across ranks, with gradients through gathered embeddings. This
  expects equal per-rank batch sizes, as supplied by the training loaders.
  Set it to `false` for local-only comparisons. A comparison batch with fewer
  than two samples produces zero loss and gradient.
- `koleo_loss_group_size` defaults to `16` for `v3`, and `null` (the whole
  comparison batch) for older presets. Groups are contiguous in rank-major order,
  independently for each global view. If fewer than 16 samples are available,
  all available samples are used. Larger comparison batches must be divisible
  by the requested group size; choose a divisor or `null` otherwise. Grouping
  limits neighbour selection; the current implementation still gathers all ranks.

Model head dimensions and `pretrained_weights` are preserved in the resolved
training config. When enabling separate norms on an older checkpoint, missing
norm weights are initialized from its trained shared norm (or its existing CLS
norm for the new local norm). Use `backbone.pretrained_weights` to start a new run
when changing normalization options; resuming optimizer state requires the same
parameter layout. A checkpoint written with axial RoPE can be resumed with
`rope_type: "mixed"`: each block's mixed frequencies start at the axial layout, so
outputs are unchanged at the resume step, and they then train (without weight
decay); optimizer state of all existing parameters is kept, matched by name.
Other switches between mixed and axial RoPE are architecture changes, not exact
checkpoint conversions.

For CNN-only initialization, set `method.pretrained_cnn_weights` to a teacher
export or training checkpoint. This requires `embedding_type: "deeper"` and
loads only `down_projection.stem` and `down_projection.stages` from the preferred
teacher backbone. All CNN keys and tensor shapes must match; strides may differ.
The final projection, transformer, and heads retain their random initialization,
then the complete student is copied into the frozen EMA teacher. This option is
mutually exclusive with `pretrained_weights` and does not restore training state.

## Training monitor

Every `train_monitor_every_n` steps the trainer writes
`monitor/monitor_step_NNNNNN.jpg` from the first `monitor_batch_size` samples of
the current batch (one row each, at least 5; `pretrain_8_9um.json` uses 12). For
each global view a row shows the center slice of the input, then
`monitor_pca_sets` (default 4) RGB images of the student's patch tokens on that
slice from principal components 1-3, 4-6, 7-9 and 10-12, and, with the object
losses, the same for the dense point head at every voxel of the slice. PCA is fit
per panel, so colors are comparable only within one panel.

## Masking

Masked student views always zero the selected voxel regions before patch
embedding, then replace the selected embeddings with the learned mask token.
Each loss-mask position covers one `patch_size` region on the output grid.
Masking happens on the prepared model input, before convolution. The original
crop remains unchanged for the unmasked teacher.

For `embedding_type: "default"`, this is mathematically equivalent to the former
token-only masking, including parameter gradients. For `"deeper"`, it prevents
neighboring embeddings from observing the hidden voxel values and changes
training behavior, including when resuming an older checkpoint. There is no
legacy masking mode or configuration switch; checkpoint parameter shapes stay
unchanged.

## Gram Anchoring And HR Adaptation

`pretrain.py` now supports the three-stage DINOv3-style workflow:

- base pretraining with DINO + iBOT + KoLeo
- late dense-feature refinement with Gram anchoring
- short mixed-resolution HR adaptation with Gram anchoring kept on

The new config surface is:

- top-level `gram`
  - `enabled`
  - `loss_weight`
  - `teacher_checkpoint`
  - `teacher_refresh_every`
  - `teacher_refresh_start_step`
  - `normalized`
  - `img_level`
  - `remove_neg`
  - `remove_only_teacher_neg`
- dataset keys
  - `gram_teacher_crop_size`
  - `gram_teacher_no_augmentations`
  - `variants`

When `gram.enabled=true`, the trainer builds a frozen Gram teacher backbone, loads it from `gram.teacher_checkpoint` when provided, refreshes it from the live EMA teacher on the configured cadence, and adds an image-level Gram loss on patch features. Gram-teacher crops are paired with each global crop from the exact same sampled 3D region. With `gram_teacher_no_augmentations=true`, they receive normalization and the same geometric transforms as the student, but no intensity/noise augmentation. Shared rotations, flips, and transpositions preserve patch correspondence even at different crop resolutions.

Mixed-resolution HR adaptation is enabled by adding `dataset.variants`, where each variant defines its own crop sizes and sampling ratio. The trainer builds one dataloader per variant and samples them with the configured weights. All embedding types consume the configured crop sizes directly.

`dinovol_2/example_config.json` remains runnable as a base-pretraining config and also includes a `recipes` object with three complete examples:

- `recipes.base_pretrain`
- `recipes.gram_refinement`
- `recipes.hr_adaptation`

The important stage-specific overrides are:

```json
{
  "gram": {
    "enabled": true,
    "loss_weight": 2.0,
    "teacher_checkpoint": "/path/to/previous/checkpoint.pt",
    "teacher_refresh_every": 10000
  },
  "model": {
    "pretrained_weights": "/path/to/previous/checkpoint.pt",
    "pretrained_backbone_only": false
  }
}
```

For HR adaptation, add weighted crop variants:

```json
{
  "dataset": {
    "variants": [
      {
        "ratio": 0.3,
        "global_crop_size": [128, 128, 128],
        "local_crop_size": [48, 48, 48],
        "gram_teacher_crop_size": [160, 160, 160]
      },
      {
        "ratio": 0.7,
        "global_crop_size": [160, 160, 160],
        "local_crop_size": [80, 80, 80],
        "gram_teacher_crop_size": [192, 192, 192]
      }
    ]
  }
}
```

To sanity-check one batch end to end:

```bash
uv run python -m dinovol_2.verify dinovol_2/example_config.json --no-amp
```

## Point-supervised pretraining

Pretraining can optionally reinforce patch embeddings with sparse annotated points while DINO, iBOT, KoLeo, and Gram remain active. The top-level defaults are:

```json
{
  "point_supervision": {
    "enabled": true,
    "sampling_probability": 0.1,
    "loss_weight": 0.05,
    "different_type_margin": 0.0,
    "max_points_per_view": 64
  }
}
```

Attach annotations to each applicable volume (paths are intentionally omitted from the runnable example config):

```json
{
  "volume_path": "/path/to/volume.zarr",
  "volume_scale": 1,
  "point_collections": [
    {"path": "~/points/fibers.json", "type": "fiber"},
    {"path": "annotations/surface.json", "type": "surface"}
  ]
}
```

Each annotation file must be version 1 and contain a `collections` array whose entries contain `points` arrays with `p: [x, y, z]`. The configured `type` applies to every point in that file; equal type strings have equal meaning across volumes. `~` is expanded, while other relative paths remain relative to the process working directory.

Coordinates are scale-0 voxel centers in XYZ order. Dinovol converts them to ZYX and maps voxel centers to the selected pyramid level using the co-registered level-shape ratio. Point-centered sampling and the point loss are inactive when the feature is disabled or no volume has `point_collections`. Only training samples and the two global views are supervised; validation, monitor batches, and local views keep their existing sampling behavior.

## Optional Task Eval During Pretraining

`pretrain.py` can optionally run small downstream segmentation trainings during pretraining.

- set `task_eval_every` to a positive step cadence to enable it
- choose `eval_task` as `both`, `surfaces`, or `ink`
- set `eval_task_train_iters` to control the mini-training length, default `500`
- set `eval_task_decoder_type` to `simple` or `patch_encode_decode`

The task data is downloaded with `python -m dinovol_2.eval.download_data --task both`.

- `both` now means `surfaces` plus `ink`
- `surfaces` is resized 2x before crops are drawn
- `surfaces` and `ink` each use the first 10 sorted samples as the deterministic validation set
- `ink` is not resized before crops are drawn
- train and validation crops are taken from precomputed chunks that contain some foreground and at least 50% background in supervised voxels
- the saved validation image contains one row per validation sample, with image / label / prediction panels
- for `ink`, voxels with `supervision_mask == 0` are ignored and supervised unlabeled voxels are treated as background
- for `ink`, loss/metrics and saved previews use a max projection across Z to match the flat ink trainer

## Napari visualizer

There is a small napari helper for checkpoint inspection at `dinovol_2/eval/napari_visualizer.py`.

Run it with:

```bash
python -m dinovol_2.eval.napari_visualizer
```

Workflow:

- open an OME-Zarr from the widget, click `Load Scales`, choose the desired scale, and click `Open Zarr`
- draw a rectangle in the generated `*_bbox` shapes layer; this 2D YX bbox is applied across the full Z span of the selected scale
- add one or more points in a `Points` layer
- choose a `pretrain.py` checkpoint, image layer, and points layer in the dock widget
- click `Cache Embeddings`
- click `Show Feature PCA` to render a 3-channel PCA view of the cached patch embeddings
- optionally enable `Otsu Foreground Mask` and set `Mask Dilation` before creating the PCA layer
- click `Similarity For Selected Points` or `Similarity For All Points`

The widget rebuilds the teacher backbone from the saved checkpoint config, computes a patch embedding grid only inside the active bbox for the selected OME-Zarr scale, and limits the PCA and cosine-similarity outputs to that same crop. The dock widget opens on the bottom of the napari window.

## Embedding a volume region

`dinovol_2/eval/embed_volume.py` embeds a z slab (optionally restricted in y/x)
with a checkpoint's teacher backbone and writes a zarr v2 group (channel-last,
Zstd) with three outputs:

| Array | Grid step | Values |
| --- | --- | --- |
| `tokens` | patch size | blended backbone `x_norm_patchtokens` |
| `tokens_unit` | patch size | the same tokens L2-normalized (dot product = cosine) |
| `dense` | `--dense-stride` voxels | `PointDenseHead` object embedding, unit length |
| `ink` | `--dense-stride` voxels | `PointDenseHead` ink embedding, unit length |

```bash
.venv/bin/python -m dinovol_2.eval.embed_volume \
  --checkpoint /mnt/raid_nvme/dinovol_ckpts/checkpoint_step_640000.pt \
  --volume s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/ \
  --level 2 --cache-dir /mnt/raid_nvme/volume_cache --z-start 14000 --depth 192 \
  --output outputs/PHercParis4_L2_z14000-14192.zarr
```

Tiles use the training global crop size (192³ for the 640k checkpoint) on one
global lattice per axis: tile `k` starts at `k*stride - margin`, and contributes
on `[k*stride, k*stride + stride + ramp)` with linear ramps whose overlaps sum to
one. The `margin` voxels at each face are context only. Every output is
therefore a fixed blend of the tiles covering its global position: any slab or
y/x range reproduces the same values (`--y-range`/`--x-range` select whole
lattice cells). Margin and ramp default to `tile/6` (32 voxels, stride 96): with
the 640k checkpoint, token agreement with a centered view is 0.88 at a tile face
and 0.98 six tokens in. Larger `--tile` values run (RoPE is trained with
coordinate rescaling), but the embedding itself changes with tile size: at the
same voxel, 192³ and 384³ tiles agree at cosine 0.71 (tokens) and 0.70 (dense),
and the drift does not converge up to 448³. Keep one tile size for outputs
that will be compared; the default matches training.

`--devices 0,1,2` runs one worker process per GPU on the same output. Each worker
claims its next slab in the output's manifest (`claimed_slabs` in `.zattrs`, under
a file lock) and commits it there, so no slab is embedded twice; slabs cover whole
chunks of every output, so workers never write the same chunk. The read, writer
and torch thread counts apply per worker. An interrupted run continues with
`--resume`, on any set of devices.

Volume reads and normalization use vc_reader. Training normalized each crop with
its own statistics, which would make adjacent tiles disagree, so the
checkpoint's scheme is applied with fixed statistics. They come from the nonzero
voxels of every 8th chunk along each axis of the whole volume. Robust
normalization clips only the upper percentile, so masked zeros stay below scroll
air. The statistics are saved in `.zattrs`. Pass that file to
`--normalization-stats` to reuse them for other slabs. Outputs whose patch or
stride block has no nonzero voxel are not embedded (zero vectors, chunks not
written), and tiles without such outputs are skipped.

`--dtype int8` (default) stores a symmetric per-vector quantization:
`value = q * <name>_scale`. On real tiles it keeps cosine similarity ≥ 0.9998
against fp32; `--dtype float16` stores values directly. `read_embeddings(path,
name, selection)` returns dequantized float32 arrays. To add `tokens_unit` to a
group written without it, run `.venv/bin/python -m dinovol_2.eval.embed_volume
--add-unit-tokens <group.zarr>`. It derives the array from the stored `tokens`
(cosine ≥ 0.99999 against computing it during the run). At `--dense-stride 1` the
full PHercParis4 level-2 slab is roughly 345 GB (dense 220, ink 120, tokens 3).

## Rendering embeddings on a segment

`dinovol_2/eval/render_surface_embeddings.py` renders the embeddings on a tifxyz
segment as a mesh intersection. vc_reader bilinearly interpolates the stored
grid at every output pixel and samples each volume there trilinearly on CUDA.
`render_surface(..., step=)` sets one pixel per embedding-level voxel by default.
Only the lattice cells near the surface are embedded: the voxels it passes
through, dilated by two. They go to a sparse zarr using the same globally
consistent tiling as `embed_volume`, one worker process per GPU, and are
deleted after rendering unless `--keep-embeddings` is given.

```bash
.venv/bin/python -m dinovol_2.eval.render_surface_embeddings \
  --volume s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/ \
  --level 2 --cache-dir /ephemeral/zarr_cache --no-cache-writes \
  --tifxyz <segment>/mesh/<id>-on-<volume>-level2.tifxyz \
  --checkpoint checkpoint_step_640000.pt --out renders/1531 --gpus 5,6,7 \
  --labels <segment.tifxyz>/ink-labels/<labels>
```

Outputs (uint8 TIFFs at render resolution):

- `_ct`: the CT on the surface.
- `_{tokens,dense,ink}_pca`: the top three principal components of each unit embedding, as RGB.
- `_inklabels`, `_supervision`: the labels upsampled to the render.
- `_inkfocus_{ink,tokens}`: cos(e, ink) − cos(e, non-ink) against reference embeddings.

The ink references come from the labels. Ink is labelled ink pixels. Non-ink is
only supervised pixels labelled zero: unlabelled pixels are unknown, never
background. Segments without labels can reuse `--ink-prototypes` saved by
another render. References from a segment's own labels make its ink-focus
image a visualisation, not a held-out test.

`--no-cache-writes` reads uncached chunks remotely without adding them to the
cache, and `--offline` refuses them instead. `_render.json` records the
normalization, lattice, timings and files.

## JEM pretraining

`method.name: "jem"` trains the patch-level objective of *Scalable Patch-Level
Self-Supervised Learning* (Seitzer et al.) adapted to volumes; the design and every
adopted convention are in [plans/JEM_impl.md](plans/JEM_impl.md). The recipe is
`dinovol_2/configs/pretrain_jem_3d.json`:

```bash
.venv/bin/python -m dinovol_2.pretrain dinovol_2/configs/pretrain_jem_3d.json
torchrun --nproc_per_node=7 -m dinovol_2.pretrain dinovol_2/configs/pretrain_jem_3d.json --ddp  # set data.batch_size to 84/world size, e.g. 12 on 7 GPUs
```

One optimizer step uses `method.global_batch_size` (84) sources, which must equal
`data.batch_size` x world size. Each rank accumulates gradients over its sources in
minibatches of `method.source_chunk_size` (6) sources (gradient accumulation when a
rank has more sources than one minibatch); JEM does this itself rather than through the
trainer's `grad_accumulation_steps` because the collapse term's per-position counts span
the whole step. The peak LR is resolved once from the global batch by
`optimizer.lr_scaling` (`3e-4 * sqrt(84/64)` = 3.4e-4), reached after a
5,000-step linear warmup (`optimizer.warmup_steps`).

**Views.** Each independent source yields two view sets of one teacher global,
one student global and four student locals (ZYX 128×224×224 / 64×128×128 voxels,
16×8×8 token cells: 8×28×28 = 6,272 / 4×16×16 = 1,024 tokens) at the level's native spacing. vc_reader
(`views.plan_view_sets`) places all crops on the 320³ window's patch lattice and
accepts a student only when at least 10% of its tokens (and two) overlap its own
teacher on valid support; contained and coincident crops are allowed.
`views.student_scale: [0.8, 1.25]` (recipe; default `[1, 1]`, no resizing) gives every
student view an isotropic scale `s`, log-uniform in that range: the student covers
`round(s * size)` voxels per axis, placed at a uniform voxel offset inside the token box the
planner places for it (one planner call per set), and is resized to its size with
vc_reader's Affine (trilinear, voxel centers aligned, FP32). Teachers are never resized.
Without it, crops sit on one patch lattice and a visible student token holds exactly its
teacher token's voxels: a run with the 0.2 visible weight drove visible KL to 0.23 while
masked KL stayed flat (worse than predicting the marginal) and its features became a
token-scale hash of voxel content (speckled PCA). Scaling alone is not enough with
`visible_weight: 0`: resumed from that run at step 19k for 10k steps, the visible tokens,
held by the collapse term alone, stayed one-hot hashes (teacher entropy 0.04 nats,
visible argmax agreement 1%), so masked KL stayed within 0.3-0.8 nats of the trivial
marginal predictor (`kl_masked_marginal_*`). The recipe keeps the paper's 0.2 / 0.8, so
the visible term demands codes that survive the rescale. The union
box is read once. Every crop then gets an independent uniform orientation, applied by
exact Transpose/Flip reindexing, and its own intensity seed: `views.orientations:
"z_preserving"` (recipe) draws from the 16 signed permutations that keep z in place
(y/x transpose and flips), which anisotropic patches and crops require (equal y and x
sizes keep every crop's shape); `"all"` draws from all 48 and needs cubic patches and
crops. Sizes and the patch are one integer or three ZYX integers. `views.correspondence` gives each final student token its teacher
token (or -1) through both orientations with integer arithmetic only; a resized student
token maps to the teacher token containing its center (`student_boxes`), at most half a
token from the student token's center along each axis. Masks are
seeded per view (`views.patch_masks`): globals 3D multiblock with cyclic shift,
locals uniform random, each applied with probability 0.7 to 55% / 40% of tokens;
masked cells are zero-filled by `views.mask_patch_cells` before the patch embedding
and replaced by the learned mask token after it. The recipe embeds tokens DINOv3-style
(`embedding_type: "default"`: one non-overlapping 16×8×8 convolution, no padding, so no
token sees the crop border; the earlier residual CNN stem's zero padding marked edge
tokens, and a collapsed run's features turned into a pure position map). RoPE
coordinates use `normalize_coords: "max"`, which scales every axis of a crop by its
largest token count, so global and local crops differ by one uniform scale. Teachers are never masked. The JEM
intensity recipe drops Defocus, GaussianBlur and LowResolution (DINO keeps them).

**Model.** A CLS-free backbone (four registers) feeds one categorical head per
alignment depth {4, 8, 12} (MLP 512-1024-1024-256, L2 bottleneck, bias-free
linear layer to K=512, teacher copies by EMA 0.994 of the plain weights) and one
structural head per target depth {0, 4, 8} on the final student features.
Categorical inputs reuse the backbone patch LayerNorm per tap; structural targets
are raw teacher taps after a non-affine LayerNorm and L2 normalization. RoPE
coordinate augmentation is disabled for JEM. The recipe has no LayerScale
(`backbone.init_values: null`).

**Objective.** `L = L_align + w_global(t) R_global + w_struct(t) R_struct` with
FP32 reductions:
- alignment: per view and depth, `visible_weight * mean visible KL + masked_weight * mean
  masked KL` (paper and recipe 0.2 / 0.8)
  over valid overlapping tokens (teacher and student temperatures 0.1), depth
  weights {0.25, 0.25, 1} unnormalized, the ten student views equally weighted;
- global collapse: per depth, crop type (`entropy_view_scope: "crop_type"`, or
  `"slot"` for the ablation) and **final student position**, mean conditional
  entropy minus entropy of the marginal over the whole logical batch (all ranks
  and chunks), 0.2 global / 0.8 local;
- structural collapse: per view, mean over ordered off-diagonal overlap pairs of
  `(a_i.a_j - b_i.b_j)^2`, averaged over target depths. `structural_pair_weighting:
  "distance_stratified"` weights near / intermediate / far bands (edges 2 and 8 token
  cells, in physical units) equally instead.
- schedules over successful updates: `w_global` 1 -> 0.1 over 12.5k updates;
  `w_struct` 0 -> 0.05 over 12.5k, then -> 1 at the final update.

**Gradient accumulation.** `method.source_chunk_size` sources run per forward (minibatch).
With several chunks, a statistics pass runs the student without gradients on every
chunk (saving each chunk's RNG state) and the marginal statistics are all-reduced;
the gradient pass then replays each chunk with the same drop-path draws, adds the
teacher, and backpropagates `W/M * (C + S . stop_grad(log mu + 1))`, whose DDP
average is the exact first-order gradient of the full-batch objective. Only the last
chunk's backward synchronizes DDP. The logged `global_collapse_loss` is the true
objective; `surrogate_value` only carries gradients. `batch_storage: "host"` keeps
processed crops (in the autocast dtype) in pinned host memory between passes.

That is `method.global_marginal.mode: "exact"`. The recipe default, `"running"`, skips the
statistics pass: each chunk runs once with `d = log r + 1` from the running marginal `r` of
past updates (`momentum: 0` uses the previous update's marginal; `m > 0` an exponential
average of its sufficient statistics `S`, `M`). This also holds when each rank runs its
sources as a single chunk, which would otherwise use the current batch's marginal. The coefficients `W/M` come from this
batch's validity masks (all-reduced before any forward) and stay exact, and the same pass
accumulates this batch's statistics for the logged `global_collapse_loss` (still the true
objective) and the next `r`. This is the gradient of the variational form
`max_r [C/M + Σ mu log r]` at a stale `r`, not the exact gradient. The first update and
evaluation use the exact scheme; `r` is saved in checkpoints. `marginal_lag_kl` logs the
mean KL(mu ‖ r) over present positions, a staleness measure.

Measured on a briefly trained model (1,200 updates of 8 sources with a 200-step warmup,
then 48-source updates at LR 2.6e-4; `outputs/jem_marginal/`), the exact batch gradient
was within a median 5% (in units of the collapse-term gradient) of the gradient with a
population marginal from four further batches at the same parameters, while the
previous-update marginal was off by a median 144% (EMA 0.9: 160%, 0.99: 181%): there, the
marginal drifted more per update than batches differ. Whether that settles later in
training is untested; `marginal_lag_kl` and the exact mode allow checking it.
A run with 14 sources per step and `momentum: 0.9` collapsed at step ~1,800 (every token
the same near-uniform distribution, MI 0), with the residual CNN stem.

`mode: "mixed"` (recipe) keeps the exact scheme's current-batch statistics but takes
`d = log mu_hat + 1` with `mu_hat = batch_weight * mu + (1 - batch_weight) * r`, `r` the
running marginal (`momentum`). The current batch keeps the feedback immediate (as in exact
mode); `r` adds samples from past updates, reducing the plug-in entropy's small-batch bias.
`d` is not scaled by `batch_weight`: past vectors come from (nearly) the same model, so the
batch's gradient stands for the whole pool, as with a population marginal. `batch_weight: 1`
is the exact gradient and `0` the running one. `exact_updates` runs the exact scheme for that
many successful updates first (`running` honors it too); `r` is updated from every training
update, so it is ready at the switch. With one minibatch per rank neither exact nor mixed
needs a statistics pass. The recipe runs `mode: "mixed"` (`batch_weight` 0.5, momentum 0.9,
exact for the first 1,000 updates). The diagnostics, logged per depth and entropy group, show
whether mixing is worth it:
`marginal_entropy_ema` vs `marginal_entropy` (H(r) - H(mu): the small-batch entropy bias mixing
reduces, plus drift), `marginal_lag_kl` KL(mu || r) vs `marginal_step_kl` KL(mu || previous
update's mu) (sampling noise alone gives a lag about half the step value; a much larger lag means
`r` trails the model's drift), and `mixed_d_rms` (how far mixing at `batch_weight` would move
`d`). `runtime.metrics_jsonl: true` writes every logged step's metrics to
`output_dir/metrics.jsonl`; `runtime.log_metrics` names metrics appended to the printed step line.
`kl_masked_marginal_d{k}_{type}` is the masked KL of a trivial predictor, the source chunk's mean
teacher distribution: masked prediction works only where `kl_masked` sits clearly below it.
On the 28-source exact run (gpu-2, step 17.7k) these read H(r) - H(mu) = 0.49 nats and lag/step
KL 0.56 / 1.0: a large small-batch bias and noise rather than drift, which is the case mixing
addresses.
Each loader worker assembles a whole batch, so the recipe uses 4 workers with
`prefetch_factor: 1`.

Measured on one RTX 5090 (real 8–9 µm volumes, BF16, eager, three steps each):

| Crops (teacher/global / local) | Sources per chunk | Time per source, both passes | Peak allocated |
| --- | --- | --- | --- |
| 160³ / 88³ | 1 | 0.49 s | 5.8 GiB |
| 160³ / 88³ | 4 | 0.54 s | 20.3 GiB |
| 256³ / 144³ | 1 | 3.5 s (167–176 s per 48-source update) | 21.6 GiB |

Per 48-source update of the 160³ recipe on one 5090 (steady state; `data` is the
parent-side view processing the step waits for):

| Configuration | Model step | Data wait | Update wall time |
| --- | --- | --- | --- |
| eager | 23.9 s | 4.1 s | 28.0 s |
| `runtime.compile` | 16.5 s | 4.2 s | 20.7 s |
| compile + `data.gpu_prefetch` | 15.4 s | 0 s | 15.4 s |
| … + no gradient, head or loss checkpointing | 14.3 s | 0 s | 14.3 s |
| … + compiled objective and statistics, unchunked CNN embedding | 13.1 s | 0 s | 13.1 s |
| … + overlap-token compaction (`global_marginal.mode: "exact"`) | 13.0 s | 0 s | 13.0 s |
| … running marginal, no statistics pass, no LayerScale | 10.4 s | 0 s | 10.4 s |

The current recipe then shrank the crops and the step (one 5090, compiled,
`data.gpu_prefetch`, steady-state medians over 5 or 14 steps; `outputs/jem_crop128/`):

| Crops / source window / sources per step | Per optimizer step | Per 48 sources | Peak allocated |
| --- | --- | --- | --- |
| 160³ / 88³, 512³, 48 | 10.41 s | 10.41 s | 18.5 GiB |
| 128³ / 72³, 512³, 48 | 5.18 s | 5.18 s | 10.4 GiB |
| 128³ / 72³, 512³, 16 | 1.76 s | 5.29 s | 10.3 GiB |
| 128³ / 72³, 320³, 16 (recipe) | 1.76 s | 5.27 s | 10.5 GiB |

Data wait was 0 s in every row. 128³ crops have 4,096 tokens instead of 8,000, so
full attention costs about a quarter as much; FLOPs per source fall about 2.6x and time 2x.

`data.gpu_prefetch` processes the next batch on a side stream while the step runs
(the JEM processor draws only from per-view seeds, so drop-path replay is unaffected).
The third row also includes asynchronous chunk uploads from pinned storage and
channels-last strides for the one-channel CNN input (cuDNN otherwise converted the
first convolutions' full-resolution gradients every backward).

The recipe turns off `backbone.grad_checkpointing`, `method.checkpoint_heads` and
`method.checkpoint_losses`: one source per chunk then peaks at about 19 GiB allocated
(20.5 GiB reserved) instead of 6.7 GiB. Measured on 8-source updates (s per update):

| Checkpointing | Time | Peak allocated |
| --- | --- | --- |
| backbone, heads, losses | 2.57 | 6.7 GiB |
| heads and losses off | 2.50 | 8.0 GiB |
| … and transformer blocks off (CNN embedding still checkpointed) | 2.42 | 15.4 GiB |
| … and CNN embedding off, blocks checkpointed | 2.44 | 10.9 GiB |
| none | 2.36 | 18.3 GiB |
| none, compiled objective and statistics | 2.22 | 17.8 GiB |
| none, compiled objective, `deeper_embed_batch_chunk_size: null` | 2.18 | 18.0 GiB |
| … and overlap-token compaction (recipe) | 2.16 | 17.9–19.0 GiB |
| heads and losses off, `source_chunk_size: 2` | 2.46 | 14.0 GiB |

Where memory is short, re-enable `grad_checkpointing` first (2.50 s at 8.0 GiB). A
chunk size of 2 draws different drop-path masks per chunk, so it is not a pure speed
setting. The objective and the marginal statistics have static shapes (masked dense
gathers instead of per-row `nonzero` loops, so no host synchronization per chunk) and
compile with the model (`compile.dynamic` key `objective`); the full-batch surrogate
coefficients are formed once per update. Alignment KL and structural terms read only
each row's teacher-overlapping tokens, compacted (stable sort) to the chunk's largest
overlap count rounded up to 64; the processor counts overlaps per row on the host
(`{kind}_overlap_count`), so sizing needs no GPU sync, and the compacted width is
compiled as a dynamic dimension (`compile.dynamic.objective` cannot be false). On
recipe batches this keeps 35–40% of global and 87–92% of local token positions (one
high-overlap local per chunk sets the width). Running the CNN embedding over all views of a
chunk at once (`deeper_embed_batch_chunk_size: null`) is about 1.5% faster without
checkpointing (chunk sizes 2 and 4 are not). Also measured without gain: the Torch channel norm instead of the custom
Triton op, cuDNN attention (slower backward than FlashAttention-2 at these shapes), a
no-gradient statistics pass without structural heads (the cheaper forward is offset by
a slower backward), and zero-padding the one-channel input for tensor-core
convolutions. `compile.mode: "max-autotune-no-cudagraphs"` saves another 1% (2.34 s)
for about five more minutes of compilation per launch.

160³ placement in the 512³ window rejects about 35–40 student proposals per source
(versus about 5 at 256³), and 128³ about 100; 128³ in the recipe's 320³ window rejects
about 17, all without source redraws. `pretrain_jem_3d_large.json` is the L-style preset (1024 wide,
24 blocks, 16 heads, GELU MLP 4096, LayerScale 1e-5, drop-path 0.3, Compass RoPE,
alignment {8, 16, 24}, structural {0, 8, 16}, heads 2048 / 256 / 1024) at 256³ /
144³; one source per chunk does not fit in 32 GB.

**Diagnostics.** Per depth and crop type: alignment, visible/masked KL, global
collapse, MI, marginal/conditional entropy, marginal perplexity, minimum valid
vectors and distinct sources per position; structural loss per depth; overlap,
validity and mask fractions; placement attempts/rejections; whole-view mask-status
contributions (`contrib_*_masked/unmasked`, which add up to each weighted loss and
use the full-batch marginal). Monitor images show, for two student globals and three
locals of one source, the oriented student and teacher slices (masked tokens red,
tokens without correspondence dimmed) next to their final patch features projected
onto the top three principal components of that source's teacher tokens as RGB (one
basis and color scale for all panels).

Auxiliary object/ink/region/point objectives are not implemented for JEM; nonzero
`method.auxiliaries` weights are rejected.

**Compilation.** `runtime.compile` (the DINO settings; `compile.dynamic` may map
`student` and `teacher`) compiles the student and teacher forwards, backbone and
heads; the losses stay eager. Random ops fall back to ATen
(`torch._inductor.config.fallback_random`), so compiled drop-path draws come from
the CUDA generator exactly as in eager mode and the gradient pass replays them.
Compiled, the statistics pass runs the gradient pass's graph with gradients on: the
no-gradient graph fuses differently and its BF16 logits differ in the last bits,
while the shared graph keeps `replay_max_abs_diff` exactly zero at no measured cost.
The first update compiles for about two minutes.

Tests: `tests/test_jem_losses.py` (fixed reduction fixtures, dense references) and
`tests/test_jem_training.py` (exact correspondence through the processor on CPU and
CUDA, masks and withheld voxels, view replay, chunked/single/dense gradients, EMA,
config validation, fit and resume).

## Extending the training method

`dinovol_2.pretrain` is the CLI. `training/trainer.py` owns iteration, AMP,
gradient accumulation, backward, AdamW, logging and checkpoint cadence.
`methods/dino.py` owns the DINO/iBOT model, teachers, loss state, schedules and
optional point/object supervision. Training and validation share one objective
implementation. Validation retains same-view, unfused iBOT and excludes object
losses; it consumes pending centers without enqueuing further updates. Rendering and pipeline diagnostics live in
`training/monitoring.py` and `training/diagnostics.py`.

Implement `TrainingMethod` and add a construction branch in `methods.build_method`
to introduce another method. `Trainer(config, method=...)` also accepts an
already constructed method. Its forward returns `StepOutput(loss, metrics)`;
metrics are scalar tensors, and `loss` retains its gradient. By default the
trainer runs forward once per microbatch and handles backward; a method that
needs several backward passes per microbatch overrides `forward_backward`, which
receives the autocast context, a DDP `sync_context(sync)` and the scaled
`backward`. `optimizer_step_skipped` replaces `after_optimizer_step` when the AMP
scaler skipped an update, and `build_processor` supplies the batch processor. Method hooks before/after the
optimizer step run once per accumulated step. Trainable forwards must pass
through the method's DDP-wrapped model. DINO keeps its region-head gradient
reduction in `before_optimizer_step` and EMA/Gram updates in
`after_optimizer_step`. `evaluation_backbone()` selects the encoder supplied to
downstream evaluation. `model.build_backbone()` constructs a standalone encoder
without projection heads or a teacher.

The shared `MultiCropBatch` contract is defined in `ops/collate.py`. Global and
local crops have independent spatial sizes and view-major rows:
`row = view_index * batch_size + sample_index`. The same sample index across
views refers to the same source. Zero local views is supported. Crops and
annotations are collated independently of the method; `methods/dino_data.py`
adds iBOT masks and preserves labeled-point interpolation support. Shared data
loading supports arbitrary positive global-view counts. DINO and paired
cross-view token correspondences require exactly two.

New checkpoints use `format_version: 2`. The trainer saves optimizer/scaler and
per-rank runtime state; the method supplies its own named state. DINO includes
student/teacher weights, centers, the Gram teacher and auxiliary-head ramp state.
Pending center reductions are completed before saving. Ink queues and RNG state
are saved per rank. An evaluation-backbone export is included for other methods.
Legacy DINO checkpoints remain readable by training and inference adapters.
A checkpoint from a different method is rejected before loading model weights.

Checkpoint saving is collective under DDP: every rank must call
`save_checkpoint`, and rank zero writes the file atomically. Resuming restores
saved RNG streams, sampler epochs and monitor selection state. Worker prefetch
queues and the exact position within a dataset iterator are not serialized, so
resuming a live data pipeline does not promise the exact next batch. Changing
world size also changes rank streams. Fixed-batch optimizer continuation is
covered by tests, including centering and auxiliary state.

Run the regression and CUDA integration suite from this directory:

```bash
AGENTS_AGENT_MODE=1 .venv/bin/python -m unittest discover -s tests -v
```

The suite includes a teacher-free method, shared crop ordering/geometry,
legacy/new checkpoints, and two-rank CPU/Gloo coverage for the region head and
rank-local resume. CUDA tests require GPU access; run outside a restrictive
sandbox when necessary.
