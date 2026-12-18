# atlas_lite: lightweight winding model

A small winding + surface model with no pretrained backbone, trained on labels, on the outputs of an
`atlas_surface` checkpoint (distillation), or both. It takes a CT cube
and predicts a sheet band and a winding phase whose integer level sets are the sheets. It reads the same data,
and is validated with the same metrics and figures, as [`atlas_surface`](../atlas_surface/).

## Model

`model.py`, `AtlasLiteModel`: a residual 3D U-Net (full resolution down to 1/16) with attention blocks at the
bottleneck and four small heads.

| Head | Resolution | Role |
|---|---|---|
| `band` | full | logits: is this voxel on a sheet |
| `Q` | full, 5 channels | symmetric orientation tensor `n n^T - I/3` of the sheet normal (as in `atlas_surface`) |
| ramp | 1/8, upsampled trilinearly | which wrap each region is on (order, count, direction) |
| detail | full, bounded to ±`lite_detail_max` wraps | exact sheet position |

`phi_192 = ramp + detail`, in wraps. Capacity is set by `lite_width` (channels at full resolution, doubled per
level; a multiple of 8), `lite_depth` (residual blocks per level) and `lite_bottleneck_blocks`.

## Loss

`losses.py`, `lite_loss`: the band and orientation labels plus the phase terms.

| Term | What it asks |
|---|---|
| `band` | weighted BCE against the band labels; fiber points are band positives (`fib_band`) |
| `orient` | `Q` matches the labelled sheet normals (`atlas_surface`'s `orientation_sums`, weight `orient_loss_weight`) |
| `known` | sheets with certified wrap numbers sit on the integers those numbers give (one sign and one integer offset per cube) |
| `apart` | two distinct sheets of a cube with no known wrap relation are at least one wrap apart |
| `iso`, `fib_iso` | the phase is constant along every other sheet, and along every fiber |
| `snap`, `fib_snap` | that constant is an integer: the one nearest the curve's mean phase |
| `slope` | the phase is not flat where an integer level passes (`integer_crossing_slope_loss`) |
| `smooth` | second differences of the phase stay under `smooth_ceiling` |

The snap terms pull a sheet to whichever integer is closest, right or wrong, so the trainer scales them by
`1 - known_error / snap_gate` (clamped to 0..1), where `known_error` is the running mean distance, in wraps,
of certified sheets from their integers.

## Training

```
python -m vesuvius.neural_tracing.winding_models.atlas_lite.train --config configs/atlas_lite_w16_5090.json [--resume <ckpt>]
```

The config is flat JSON: `atlas_surface` keys for data, batch, steps, validation, EMA and seed, plus the keys in
`train.py: LITE_DEFAULTS`. `accum` must be 1 and `multiview_every_n_batches` 0. The model is compiled with
`torch.compile` unless `lite_compile` is false.

Several GPUs: `python -m torch.distributed.run --nproc_per_node=N -m vesuvius.neural_tracing.winding_models.atlas_lite.train --config ...`.
Each process trains `batch` cubes per step and validates its share of the validation cubes; the first process
writes the run folder.

### Distillation

`distill.py`. With `distill_ckpt` set to an `atlas_surface` checkpoint, that model (EMA weights, frozen) labels
every voxel of each training cube and the student is trained towards it:

| Term | What it asks |
|---|---|
| `d_band` | band: KL divergence from the teacher's band probability |
| `d_q` | orientation tensor: squared error |
| `d_phi` | phase: Huber error after removing one whole number of wraps per cube, so the integer level sets coincide |

`distill_weight` scales the three together and `label_weight` scales the label losses above; `label_weight: 0`
trains on the teacher alone (the label losses are still reported). `distill_teacher_chunk` is the number of cubes
per teacher forward and must divide `batch`. `distill_direction` sets which way the student's
phase must increase in each cube: `"teacher"` (as the teacher's does, which the teacher reads from the cube's content),
`"frame"` (toward + on the axis the teacher's phase changes along most, so the direction follows from the sheet
orientation in the cube's frame) or `"free"` (either way, whichever is closer); `d_flip` is the share of cubes scored
against the reversed teacher phase. `distill_grad_weight` adds `d_grad`, the error in phase differences between
neighbouring 4³-voxel cells. The log adds
`d_phi_mae` (wraps) and `d_band_iou`.
`configs/atlas_lite_w16_a100_distill.json` is a distillation-only run.

`lite_init` starts a new run from the EMA weights of an `atlas_lite` checkpoint, for example label training after
distillation. `--resume` continues a run with its optimizer and step.

The run folder (`out`) has the layout of an `atlas_surface` run: `train.log`, `log.jsonl` (validation rows),
`resolved_config.json`, `vis_train/`, `vis_val/`, `ckpt_NNNNNN.pt`, `last.pt`, `best.pt`. Checkpoints carry
`arch: "lite"` and the model's constructor arguments under `lite`.

## Tests

`test_atlas_lite.py` checks the model's outputs and each loss term on small synthetic fields.
