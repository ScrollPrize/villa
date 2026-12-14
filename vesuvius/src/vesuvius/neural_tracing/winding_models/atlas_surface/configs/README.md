# Atlas surface training

Run from the Vesuvius Python environment with the matching DINOvol source on
`PYTHONPATH`. The 192³ configs use the certified v9 index. Set the index, cache,
output and checkpoint paths for the training host.

```bash
export AGENTS_AGENT_MODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$PWD/src:$DINOVOL_ROOT"
d=src/vesuvius/neural_tracing/winding_models/atlas_surface
python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29592 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v11.json"
```

The v10 and v11 configs load the v9 step-12,000 EMA into both models. The
192³ output projection starts at zero. Optimizer, schedule, sample sequence
and checkpoint selection start fresh. Use a new output directory. To continue
an interrupted run, append `--resume /path/to/run/last.pt` to the command.
This overrides the configured warm start and restores the training state. Use
the matching config to restore the correct head and optimizer groups.

## Aligned phase crossings (v9.2)

Use the v9 model and its circular phase alignment. Set `warm_start` to the v9.1
step-12,000 EMA checkpoint and choose a fresh output directory. The config
keeps all v9 losses active, starts all four parameter groups at step one
with a 200-step warmup to one tenth of their original peak rates, and
validates every 500 steps. Use the environment above and run

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29595 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v9_2.json"
```

`phase_crossing_weight` defaults to zero. At weight 1 the training objective
adds the sum of the mean center and side losses. Both sample the 96³ field
upsampled to 192³ and circularly aligned exactly as for extraction. Certified
sheets in each crop share a sign and integer shift. Other sheets use their
rounded median phase. A sheet needs at least eight valid points.

* `cross_center` is Smooth L1 with beta 0.02 turns at the assigned integer.
* `cross_side` is the mean hinge shortfall at ±1 and ±2 voxels, with margins
  of 0.02 and 0.04 turns. The detached 24³ phase orients each label normal
  locally. Only the center is used when probes leave the cube, the coarse
  phase changes direction, or its absolute secant slope is below 0.001 turns
  per voxel.
* `bracket1` is the fraction of eligible training points whose ±1 voxel
  probes straddle the assigned integer in the expected direction. It does
  not measure uniqueness or apply the extraction band mask.

### Local phase alignment during training

The v9.2 config ramps `phase_local_alignment_weight` from zero after step
4,500 to 0.25 at step 5,000. The default for other configs is zero. Set
this weight to zero to reproduce the original crossing-only continuation.
The start and ramp are absolute optimizer steps, including on resume.

Each nonoverlapping 32³ block measures its circular phase offset on the
globally aligned field. Detached ridge weights are `max(p - 0.5, 0)²`.
Known negatives are excluded from the circular sum but remain in the total
ridge mass. Blocks need mass ≥ 4 and resultant magnitude divided by mass
≥ 0.2. Squared agreement times `min(mass / 32, 1)` gives the detached
confidence. The target moves toward zero by at most 0.15 turns per update.
Smooth L1 with beta 0.15 trains the phase, averaging over all blocks.
Validation and extraction retain their original single crop-wide alignment.

The training log reports the mean effective weight (`local_w`), loss before
that weight (`local_loss`), confidence-weighted absolute offset in turns
(`drift`), mean confidence (`trust`) and fraction of eligible blocks
(`coverage`).

Run the CPU regression tests from the Vesuvius directory with the same
environment.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" \
  python -B -m pytest -q -p no:cacheprovider --tb=short -m 'not network and not cuda' \
  "$d/test_atlas_v9.py" "$d/test_atlas_v10.py" "$d/test_atlas_v12.py" \
  "$d/test_atlas_v13.py" "$d/test_atlas_v9_2.py"
```

## Shared integer targets (v9.3)

`atlas_joint_192_v9_3.json` continues the existing v9.2 directory at
step 6,000. To resume later, specify the latest checkpoint explicitly.

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29595 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v9_3.json" --resume /path/to/run/last.pt
```

The decoder combines features through skip connections. Separate phase
heads predict a 24³ field and additive 48³ and 96³ residuals. The 192³
features predict surface probability and orientation. Training and
extraction both upsample the final 96³ phase and use one predicted
circular offset per crop.

With `phase_shared_integer_targets`, each eligible sheet receives one
detached level from that aligned field. Two or more certified patches
share one sign and integer translation of their winding IDs, including
repeated IDs. Other sheets use their rounded median. The center and side
probes, sheet-balanced phase loss, coarse supervision and slope-normalized
fine loss all use this assignment. The coarse prediction uses the final
field's offset. Only residual heads receive the fine loss directly.

This replaces the separate continuous fits, within-sheet mean targets,
uncertified pairwise bounds, fractional term and regional alignment loss.
Set the fractional and local alignment weights to zero. Geometry and
multiview losses remain active. The training log's `integer_mae` reports
absolute phase error in turns averaged over eligible sheets and crops.
Validation, extraction and checkpoint selection are unchanged.

## Single 192³ phase head

`atlas_joint_192_single.json` uses one trainable 1×1×1 convolution on the
32 output channels of the U-Net decoder. Its last block fuses the upsampled
96³ features with a projection of the full-resolution stem and standardized
CT. The other phase projections are absent. The band and orientation heads
still train. The model keeps v9's single circular offset per crop. Pass
`phi_192` directly to `infer_cube_all_windings` for unmasked extraction.
The second-difference, tangential alignment and gradient-floor penalties act
on `phi_192` with one-voxel spacing. They use full-resolution CT support,
band probabilities and orientation tensors. The weights are 20, 0.5 and
0.3 respectively. The pooled `phi_96` remains available for validation
diagnostics. Both `multiview_every_n_batches` and `multiview_loss_weight`
are zero, so the loader skips paired crops and the EMA is used for
validation only. Other model configs can still opt into multiview.
The side probes use the detached, pooled 24³ field to orient label normals.
The localization loss updates the entire phase field.

The log reports unweighted `d2`, `tan` and `gf` terms. Values from the
earlier half-resolution objective use different spatial samples. Compare
checkpoints using unmasked validation metrics. The single-head tests in
`test_atlas_single.py` include a phase perturbation that cancels under pooling.

For the first switch, point `resume` and `phase_teacher_checkpoint` at the
same v9.3 checkpoint and use a fresh output directory. Use the environment
above and run

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29596 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_single.json"
```

The student retains shared weights, Adam moments, sample position and step.
The new head starts fresh. EMA decay warms up again and checkpoint selection
starts a new series. A separate copy of the original EMA supplies centered
phase targets on the same crops for `phase_teacher_hold` steps. Its weight
then falls linearly to zero over `phase_teacher_fade` steps as the integer
and geometry objectives take over. The decoder and head learning
rates use a multiplier of 1 + 9 times the teacher weight. The logged
`teacher_mae` is in turns. The teacher is never used in extraction or validation.
Keep its checkpoint available when restarting with `--resume /path/to/single_phase/last.pt`.

### Separate distillation and placement runs

Both stages use the same raw single head. Each has a fresh AdamW optimizer,
sample stream, cosine schedule and output directory. To restart within a stage
pass its own `--resume /path/to/last.pt`. Switching stages uses `warm_start`
to copy only EMA weights. Neither training loop runs a teacher network.

The configured index stores
all training components in `train_patch_graph`. To create it from the original
certification shards and their `repartitioned_base.json`, use the same solver
settings as the original merge. For the default settings, run

```bash
root=/scratch/sean/winding_atlas
python -Bu -m vesuvius.neural_tracing.winding_models.atlas_surface.certify_wrap_ids \
  --merge-only --index-path "$root/window_index_192_fixed.json" \
  --shard-dir "$root/window_index_192_v9_highz_cert_shards" \
  --out-index "$root/window_index_192_v9_highz_cert_graph.json"
```

#### Prepare fixed teacher targets once

With the environment above, set `distill_cache` to a new directory. Skip this
command when the cache already exists. The preparation job runs inference only.

```bash
CUDA_VISIBLE_DEVICES=5,6,7 python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29632 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.prepare_distillation \
  --config "$d/configs/atlas_joint_192_distill.json" --pooled-p90 5
```

Use `--limit 1536` for a smaller initial draw. To extend that draw, set
`distill_cache` to a fresh directory, then append `--extend-from /path/to/initial_cache`
without a limit. The old cache stays intact. The preparation job copies its
approved targets and checks every previously unseen origin. The seed, index,
side and teacher must match the initial draw.

Each new pass writes per-sheet diagnostics for the candidates it scored to
`scores.json`. The manifest covers the entire resulting target pool. For a
standalone review, use `--scores-only /path/to/new.json` with the desired
limit to compute diagnostics without creating a cache. To change selection
without repeating the label checks, choose a new output directory in the
config and pass `--reselect-from /path/to/cache --pooled-p90 5`. The source
needs a complete set of candidate scores in manifest order, in `scores.json`
or `all_scores.json` for a pool built in parts. The job copies retained
fields and runs v9 on CT alone for newly admitted windows.

The candidate pool contains distinct training origins with at least two
different certified levels. Sampling uses a fixed seed, no replacement and
inverse square-root scroll counts. A failed read drops that candidate without
substitution. The original v9.1 step-12,000 EMA predicts the canonical CT.
Fit a single translation using the mean residual of the linked sheets against
their signed integer levels, with one vote per sheet. Check crossings along
sampled label normals on every retained sheet, including unlinked sheets at
their own nearest integer. Each certified sheet must have median phase within
0.25 turns of its integer, at least 50% of points within 1.5 voxels and a
90th percentile distance at most 4 voxels. With `--pooled-p90 5`, also require
50% within 1.5 voxels and 90th percentile at most 5 voxels across all sampled
points in the crop. Omitting the flag instead enforces the strict per-sheet
checks on every sheet. No predicted band is involved.

Each accepted window gets a float32 96³ NumPy phase target including the
translation. The manifest records origins, scores, teacher path and source
index digest. Keep the source index, volumes and checkpoint unchanged for
this cache. To rebuild, configure a new cache directory.

#### Distill the field

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29597 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_distill.json"
```

Initialize the shared trunk from the original EMA and the phase MLP from
scratch. For 1,500 updates sample directly from the manifest and apply the
same flips and axis permutations to CT and target. Only CT receives intensity
augmentation. Compare the raw 192³ student prediction to the trilinearly
upsampled target using smooth L1 with a 0.1-turn transition. Both directional
regularizers run from the first update. Validation uses the usual held-out
windows and extraction score. The cached batches omit surface annotations,
so only validation produces labeled plots in this stage.

#### Train placement

Run after distillation completes. The placement config starts from the
EMA in `atlas_joint_192_distill/ckpt_001500.pt` and trains for 4,500 updates on the full training pool with
placement, linear gap targets and both directional geometry losses. It writes
to `atlas_joint_192_fractional`. To continue an older bounds-only experiment,
use that run's `resolved_config.json` and `--resume` with its checkpoint.
The target cache
and original v9 checkpoint are unnecessary for this stage.

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29597 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_placement.json"
python -B -m pytest -q "$d/test_atlas_placement.py"
```

With `phase_head_width: 120`, the head maps 32 decoder features through a
biased 1×1×1 convolution, SiLU and a biased 1×1×1 output convolution, for
4,081 trainable parameters. The head applies these pointwise convolutions
as tiled linear maps over voxel rows, without activation checkpointing.
The saved weights retain their original 1×1×1 convolution shapes.
Width zero selects the original linear head. Use the width saved in the
checkpoint for subsequent training and inference.

Both stages set `fp32_block_192_second: true`. This disables autocast for
the second 3×3×3 convolution in the last decoder block. Its normalization,
residual sum and SiLU retain FP32. The first convolution and skip projection
still use autocast. Existing TF32 settings apply. Older configs default to false.

With `raw_single_phase: true` and no `phase_origin_weights`, the full-resolution
projection retains its mean and fractional offset. Both training and validation
use this field directly. Older single-head checkpoints default to centering
and band-weighted alignment. Switching them to raw phase can shift all crossings.

With `predict_band: false` and `predict_orientation: false`, the only learned
output is phase. The model still returns a pooled copy of phase as `phi_96`.
On resume from a single-phase checkpoint, the trainer discards disabled auxiliary heads
from the model, EMA and optimizer in memory. The original checkpoint stays
intact. For inference, construct the single-phase model with `single_phase_head=True`,
`phase_head_width=ck["cfg"].get("phase_head_width", 0)`,
`fp32_block_192_second=ck["cfg"].get("fp32_block_192_second", False)`,
`raw_single_phase=ck["cfg"].get("raw_single_phase", False)`,
`phase_origin_weights=ck["cfg"].get("phase_origin_weights")`,
`predict_band=ck["cfg"].get("predict_band", True)` and
`predict_orientation=ck["cfg"].get("predict_orientation", True)`. For the placement model,
use `infer_cube_all_windings(phi_192=out["phi_192"][i])` for cube i. This omits
vertex band probabilities and circular concentration. The legacy full-volume
stitcher still requires a predicted band.

Positive `phase_placement_weight` replaces the four previous placement terms
and selects two directional regularizers. For placement, certified winding IDs
specify the gaps between sheets in a crop. The trend of median predicted phase
against ID sets the direction. Subtract those signed IDs from the mean phase
on each sheet, average the differences equally across sheets and round once.
Add that integer to every signed ID. For example, IDs 0, 1, 3 with predicted
phases 2.2, 3.2, 5.2 get targets 2, 3, 5. The remaining 0.2 turns are an
error the network must learn. Integer assignment is detached and changes no
field values. The default checkpoint selection rule remains v3.

Dense training fits the direction and shift separately for each connected
group of at least two sheets. Only training observations contribute to the
graph. Older indices expose only the original window's component. A crop
with one sheet uses its rounded median, as does each unlinked sheet in the
legacy sparse objective.

In a dense crop with multiple sheets, groups with at least two distinct
certified winding IDs can vote on unlinked sheets. Each anchor votes for
its fitted integer plus the rounded difference between the candidate and
anchor median phases. All votes must agree and every difference must be
within 0.20 turns of an integer. Inferred targets never vote. Without
consensus, the same regression loss uses the sheet's own differentiable mean phase
as its reference. This supervises local shape while leaving a uniform shift
of the sheet unconstrained. `integer_sheets` reports the share of sheets
with integer targets. `inferred` reports the share of all sheets assigned by
voting. Only integer targets contribute to `integer_mae`.

The placement config draws 70% of training windows from those with at least
two distinct certified winding IDs. The remaining 30% come from all other
training windows, including single sheets. Scroll balancing applies within
each pool. If either pool is empty the sampler uses the available pool.
`certified_window_prob` controls the draw before filtering and merging.
Omitting it retains the older `multi_sheet_prob` sampler based on patch counts.
Window origins stay fixed (`jitter_vx: 0`). Flips, axis permutations and CT
intensity augmentation remain active. Validation uses its original fixed list.

With `dense_placement: true`, training uses all in-crop positions on a 2×
bilinear tifxyz grid. Each accepted cell contributes positions and normals
at row and column offsets 0 and 0.5. Half-open cells avoid double counting
shared edges. Dense training trusts the tifxyz validity mask and skips
edge-length filtering. Validation retains the six-voxel cutoff.
The points are packed by sheet. Within a crop, each sheet's mean placement loss gets weight
proportional to the square root of its annotated area. The area estimate sums
native quad areas with centroids inside the crop across all member patches.
Overlapping annotations can contribute more than once. Crops retain equal
weight across ranks. Integer assignment and metrics keep their existing
weighting. The fixed-size `points_per_sheet` samples still drive validation and training
plots, preserving the augmentation RNG sequence. They do not contribute
to dense placement.

The initial weights are experimental. The log reports each term before weighting.

* `placement` (0.2) samples the full-resolution phase at each labeled point.
  It divides the phase residual by the detached spatial gradient magnitude
  clamped to 0.03–0.20 turns per voxel, then applies Huber loss with a one-voxel
  transition. Placement needs no local direction or band target.
* `interval` (1.0 via `phase_interval_weight`) requires dense placement. With
  `phase_interval_mode: "linear"`, a sample at fraction t from sheet A to B
  has target `kA + t * (kB - kA)`, using the same fitted integers as the
  surface labels. Smooth L1 acts on the unwrapped residual in turns with a
  0.1-turn transition. Linear spacing is an assumption between annotations.
  Reversing the phase direction reverses the ramp. Each crop with samples
  contributes its mean penalty equally. Crops without gaps keep their surface
  supervision. This changes only training.
  The legacy mode `"bounds"` (default when the key is absent) penalizes
  squared distance outside the interval inset by `0.2 * min(t, 1-t)` turns.
  Both modes log `gap_mae` in turns against the linear targets, `gap_viol`
  as the fraction of samples outside the inset bounds, and `gap_crops` as
  the fraction of crops with samples. In linear mode the bounds are only a
  diagnostic.
* `interp` (6) penalizes the second derivative along the phase gradient.
  This favors fractional ramps between crossings.
* `surface` (0.25) penalizes the tangent-plane Hessian divided by the bounded
  gradient magnitude. Its weight tapers with estimated distance from the
  nearest integer, reaching zero at two voxels. Both geometric terms use
  native one-voxel differences, including mixed partials, on valid CT support.

Interval labels come only from adjacent certified IDs in the same training
component. A stride-four grid proposes midpoints between interior quads. Both
surfaces must face the gap, up to normal sign. Spans of 3–40 voxels are sampled
from quad to quad at spacing of at most one voxel, excluding the endpoints.
Padding, ambiguous contacts and evidence of intervening geometry in the
nearest-surface distance field veto the span. At most one sample per nearest voxel
survives, with competing sheet pairs excluded. The same crop transforms apply
to surface and interval points. Coverage is partial and depends on the available
annotations. The interval term alone cannot guarantee monotonicity or exclude
extra crossings outside sampled regions.

## Single phase with a learned fractional origin

With the training environment above, use

```bash
CUDA_VISIBLE_DEVICES=5,6,7 TORCHINDUCTOR_COMPILE_THREADS=3 \
  python -Bu -m torch.distributed.run --nproc_per_node=3 --master_port=29605 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_origin.json"
```

The raw phase projection `p` describes the shape and spacing of windings.
An affine map of the final decoder features gives one signed score `s` per
voxel. The model computes `z = mean(s * exp(2πi p))` over the crop, then
returns `phi_192 = p - arg(z) / (2π)`. For |z| ≤ 1e-6 the origin defaults
to zero. The operation preserves spatial phase differences, including
reversals and skips. The unwrapped training targets still enforce the
signed winding gaps. Gradients flow through both the scores and the phase.
Inference uses only CT and checkpoint parameters. Extract directly from
`phi_192` without any further alignment.

`phase_origin_weights` stores the initial bias followed by one coefficient
per decoder channel. These 33 parameters are specific to the step-1,500
distilled EMA. They initialize a trainable projection in the heads group.
Fit them on training crops only by regressing the two components of the
circular mean of labeled phases (equal weight per sheet) on the cosine and
sine moments of the features and a constant. Use one real coefficient per
channel shared by both components. A resumed checkpoint restores its own
learned weights.

`select_anchored: true` uses selection v4. Lower is better for
`1 - cert_anchor_recall`. Each crop can choose a single sign and one
integer translation of the certified IDs. This only names the levels.
For each pair of distinct certified IDs, both rounded sheet medians must
match that numbering. Taking each sheet in turn as reference, the other
sheet earns the fraction of points with exactly one crossing of the
expected integer within 1.5 voxels along the label normal. Average over
directions, pairs and then crops. Only crops with at least two distinct
certified IDs participate. `cert_signed_acc` checks just the signed
differences of rounded medians. `cert_all_ids` counts crops where every
certified sheet has the expected rounded median. These measures test
relative winding identity within the crop. They cannot recover an absolute
scroll-wide ID or rule out extra crossings elsewhere in a gap.

## Joint normal displacement (v13)

From the Vesuvius environment above, point `warm_start` at the v9.1 step-12,000
EMA checkpoint and choose a fresh output directory. For a restart, use the same
config with `--resume /path/to/run/last.pt`.

```bash
CUDA_VISIBLE_DEVICES=5,6,7 python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29594 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v13.json"
```

`normal_displacement=true` selects the centered v9 phase, its original circular
alignment and a zero-initialized displacement projection. Leave the v10–12
flags off. The pretrained groups train from the first step at one tenth of
their v9 peak rates. The localizer has its own rate and clipping group.

The 3D U-Net takes standardized CT, decoder features, surface probability,
orientation tensor, aligned phase, periodic phase and its spatial gradient.
It processes all windings together, down to a 6³ grid for a 192³ input.
At each voxel p it predicts a signed distance d in voxels. The refined field
samples the aligned base at p − d(p) n(p), with n along increasing base phase.
Positive d moves a planar level toward increasing phase. No local band
correction is supplied.

At each labeled point, a detached ray search finds the corresponding base
level within 12 voxels in either direction. Certified sheets share a sign
and integer translation. Other sheets use one rounded median each. The loss
skips missing or ambiguous matches, including rays whose closer crossing is
the opposite leg of a fold. Smooth L1 fits the signed distance. Tangential
variation and one-sided phase reversals incur soft penalties. A winding can
cross a CT line repeatedly, but the raster has no hard topology guarantee.

The v13 configuration validates every 500 steps. It weights the phase
monotonicity loss by 0.5. A separate term, `displacement_normal_weight`
(1.0 in v13, zero by default), penalizes both one-sided displacement slopes
along the local direction of increasing coarse phase. Each side contributes
half the squared excess above 0.8 voxels per voxel. For a planar level the
inverse map collapses at slope 1. Uniform shifts and negative slopes incur
no normal penalty. The term uses the same CT and gradient mask as the
phase penalty. Training and validation report the unweighted mean as
`disp_normal`.

Training reports `disp_mae` on accepted points, `matched` as their fraction
of valid points, and `disp_tan` as the mean squared tangential gradient.
Validation compares the refined field with the same model's aligned base in
`fine_gain_vx`. Monitor `reverse192`, `cert_extract_err` and winding accuracy
alongside recall. For single-cube inference construct
`AtlasV9Model(init_backbone="none", normal_displacement=True)`, load the EMA,
and pass `out["phi_192"]` to `infer_cube_all_windings` as in v10.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q \
  -m 'not network and not cuda' "$d/test_atlas_v9.py" "$d/test_atlas_v10.py" "$d/test_atlas_v12.py" "$d/test_atlas_v13.py"
```

## Ordered deformation (v11)

`atlas_joint_192_v11.json` keeps the detached inputs and global attention
of v10.2. It replaces the additive residual with four controls for a material
coordinate system. The signed axis with the largest summed phase difference
across valid CT edges initializes depth `s`. The other coordinates are `i,j`.

* The midpoint of the upper and lower monotone envelopes repairs any initial
  reversals after removing a minimum slope. The head predicts column shift
  and positive interval stretch. Cubic spline smoothing preserves order.
  Even with zero controls, the repaired phase may differ from the teacher.
* Two transverse controls bend the stack through the spatial map
  `(s,i,j) -> (s,U(s,i),V(s,i,j))`. Normalized positive interval widths
  anchor both endpoints. Winding paths at fixed `i,j` can curve, so a straight
  CT line can meet one winding multiple times at a hairpin or S-turn.
* The grid is split into six tetrahedra per cell with consistent diagonals.
  Inside each tetrahedron the spatial map is affine with triangular Jacobian
  and positive diagonal. The inverse solves for `i` then `j`. Along each
  material path the signed phase increases strictly, giving at most one
  crossing of each integer. The sampled warp is continuous and piecewise
  affine. Derivatives can jump at cell faces.

Use the matching flags and extract from the material chart for one cube.

```python
import torch
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import extract_ordered_windings

model = AtlasV9Model(init_backbone="none", direct_phase_192=True,
                     split_phase_supervision=True, phase_refinement_width=32,
                     ordered_phase=True).eval()
model.load_state_dict(checkpoint["ema_model"])
with torch.inference_mode():
    out = model(ct)
    result = extract_ordered_windings(out, index=0)
```

Each returned mesh has a winding index, ZYX vertices, faces and per-vertex
`band_p`. Confidence is metadata on the whole connected graph. Low-confidence
spans can bridge missing data.
Disconnected levels after cube clipping are listed in `rejected_levels`.
The model assumes a common ordered stack within a cube. The deformation
family cannot express every possible fold or branching surface.

`phi_192` is a resampled CT-grid view for losses and existing diagnostics.
Recontouring it, moving vertices independently, masking the mesh or
blending tiles can break the ordering or connectivity guarantees. Use
the chart extractor for geometry. Validation logs the minimum signed phase
step (`axis_min_step`), minimum transverse step (`warp_min_step`), material
reversal fraction (`axis_reverse`) and coarse disagreement with straight
columns (`coarse_axis_reverse`). Nonpositive steps fail validation.

## Full-cube phase refinement (v10.2)

`atlas_joint_192_v10_2.json` sets `phase_refinement_width=32` and uses
the split supervision below. The head detaches the decoder features,
upsampled phase and band logits. A learned 8³ patch projection embeds
the centered phase, sine and cosine of 2π times phase, and band probability.
Two attention layers compare all 24³ spatially positioned tokens within
each 192³ cube. Eight context channels are interpolated back to 192³.

The local branch concatenates that context with 32 decoder channels, the
two periodic phase channels and band probability. Two 3×3×3 convolutions
with 32 channels and SiLU activations feed a zero-initialized 1×1×1
projection. The complete head has 593,801 trainable parameters. The hidden
layers use the decoder's autocast context. Phase encoding, output projection
and residual addition use FP32. Attention lets distant regions influence
each other without imposing a hard separation constraint.

For inference pass `phase_refinement_width=32` along with both flags below.
An omitted or zero width keeps the original 32-weight 1×1×1 refinement.

### Local monotonicity

The v10.2 config adds a soft constraint on the final phase along the
direction of increasing coarse phase. It evaluates both one-sided slopes
at each full-resolution voxel so that a narrow dip followed by a recovery
can incur a penalty. The reference direction comes from central differences
of the detached, upsampled 96³ phase. The loss skips CT padding and its
immediate neighbors, and locations where the coarse gradient magnitude
falls below the margin.

For each slope `s` in wraps per voxel, the penalty is
`(max(0, margin - s) / 0.035)²`. The denominator uses the coarse gradient
floor scale. The margin defaults to 0.01. The weight is 0.25 in v10.2
and defaults to zero elsewhere. Only the refinement head receives these
gradients. To continue a run with the penalty enabled, pass the updated
config and `--resume /path/to/run/ckpt_001000.pt` together.

`mono192` reports the mean penalty before weighting. `reverse192` reports
the fraction of eligible voxels with a negative slope on either side.
Training pools eligible voxels across ranks and displays the reversal rate
as a percentage. Validation averages per-cube fractions in `log.jsonl`.
This is a local diagnostic and does not count closed surfaces.

## Split supervision (v10.1 and v10.2)

Both configurations enable `direct_phase_192` and
`split_phase_supervision`. The centered 96³ phase retains v9's continuous
offset fit. The 192³ field adds a learned residual to the upsampled 96³
phase. Both the base phase and the shared decoder features are detached
for this branch. Only the residual weights receive integer alignment and
full-resolution localization gradients. Their gradients are clipped separately.

In training logs, `pgt` and `loc` report the 96³ losses. `int192` includes
the weighted localization term, `loc192` reports that term before weighting,
and `grad192` is the whole refinement head's gradient norm after clipping. For inference,
construct the model with **both** flags enabled to preserve centering and
use the `phi_192` extraction call below.

## Direct phase (v10)

`atlas_joint_192_v10.json` enables only `direct_phase_192`. This extends
`AtlasV9Model` with an uncentered full-resolution
phase. Certified sheets share one sign and integer shift per cube. Other
sheets each use one rounded median phase. Localization samples the final
field along label normals. Coarse supervision retains its continuous offset,
and dense geometry and multiview consistency still use the 96³ field.

## Extraction and validation (v9 and v10)

Use the model flags from the checkpoint config. For a single v9 cube call
`infer_cube_all_windings(out["band"].sigmoid(), out["Q"], out["phi_96"])`.
For v10 and v13 pass `phi_192=out["phi_192"]` in place of the last argument.
V9 uses one probability-weighted circular phase offset per cube. Tiled
stitching keeps probability-weighted sign synchronization and a single global
alignment. Direct 192³ fields preserve their predicted integer levels.

Meshes cover the full integer level sets subject to the geometric size filter.
Each mesh includes a `band_p` array sampled at its ZYX vertices. The legacy
mask and snapping options are ignored. Unsupported spans through air and
cavities can now appear in the mesh. Review confidence alongside the CT.

### Checkpoint selection version 3

Validation uses the nearest crossing of the assigned integer within ±12
voxels along each labeled normal. Misses cost 12 voxels. `extract_err` and
`extract_recall` use the full phase field and a hit tolerance of 1.5 voxels.
`fine_gain_vx` compares the coarse and final fields without a mask.
`cert_extract_err` and `cert_extract_recall` preserve certified winding
relationships using one sign and integer shift per cube. The continuous
offset oracle `err_true_cert` and legacy `masked_*` measures are diagnostics.

Errors and recalls are averaged over eligible cubes. `sheet_median_p50` and
`sheet_median_p90` are percentiles over individual sheet patches across
deduplicated cubes, each represented by its median point error.

The lower-is-better score averages unmasked mean and certified error when
both are available. It adds four times the recall deficit and twice each of
the supervised crossing precision deficit, wrap count MAE and collision rate.
Supervised precision uses ground-truth labels. Predicted band Dice and
near-band precision do not enter the score. For a version 2 checkpoint,
resume into a fresh output directory so the same EMA is reevaluated before
training continues. Compare scores only within a selection version.

Check `gt_k_coll_rate` and `gt_order_viol` alongside recall. The first
measures how often distinct labeled sheets share a rounded median phase.
The second checks phase order on certified point pairs close to the same
normal line. These sample the labeled regions and cannot rule out conflicts
elsewhere in the cube.

Run both regression suites from the same environment.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider "$d/test_atlas_v9.py" "$d/test_atlas_v10.py" --tb=short
```

The optional CPU fit test trains the v11 head on a synthetic folded stack.
It checks for three crossings on a straight CT line and one connected mesh
at the corresponding level.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python -m pytest -q -m slow "$d/test_atlas_v10.py" -k fit_folded_stack
```

## Invertible velocity refinement (v12)

Use the same environment as above, with the v12 config and a new output directory.

```bash
CUDA_VISIBLE_DEVICES=5,6,7 python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29593 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v12.json"
```

The v12 config warm-starts all shared weights from the same v9 step-12,000 EMA.
It keeps the full-cube attention head with a zero-initialized three-channel
projection. Use `flow_phase=True` in place of `ordered_phase=True` in the
v11 loading example. Use `extract_ordered_windings` for the mesh.

The head predicts one stationary velocity in CT coordinates. Each network
unit represents 12 voxels of velocity over unit time. Overlapping 4³ averages
at stride two and cubic B-spline smoothing produce half-resolution knots.
The velocity normal to each cube face tapers to zero at that face. The
integer objective includes `velocity_gradient_weight` times the mean squared
spatial gradient of velocity (logged as `vel_grad2`). This discourages shear.
The gradient penalty is separate from the hard invertibility bound.

Each CT voxel travels through eight Euler steps to the ordered v9 reference.
The residual in each step has Lipschitz constant at most 0.65. The distance
between distinct points after one update is at least 0.35 times their original
distance. The bounds use the actual trilinear knot interpolant. The full
composition is evaluated at the moving points. No intermediate displacement
is resampled onto a grid. In v12 `warp_min_step` is the lower bound on
distance scaling for one step. `axis_min_step` measures the reference phase
increment along the signed material axis.

For export, the extractor solves the inverse of each step at material
vertices, checks the cube faces and every tetrahedron of the resulting
piecewise affine map, then carries the integer sheets through this map.
It raises on a failed inverse or invalid mesh grid. It reports disconnected
levels in `rejected_levels`, as in v11. The resulting within-cube guarantee
applies to the accepted meshes. A straight CT ray may cross the same folded
sheet several times. Raster phase, validation ray scores and stitched volumes
are approximations and do not carry the mesh guarantee.

Run the CPU geometry and training regression tests from the Vesuvius directory
with the same PYTHONPATH. The slow tests include fitting an S-turn from
integer supervision.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  -m 'not network and not cuda' "$d/test_atlas_v9.py" "$d/test_atlas_v10.py" "$d/test_atlas_v12.py"
```
