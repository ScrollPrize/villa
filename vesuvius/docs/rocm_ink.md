# Faster FP16 ink training on a Radeon RX 7900 XTX

The [ink tutorial](https://scrollprize.org/tutorial5) uses a 3D U-Net to produce a
2D ink map from a surface volume. On the tested card, 30 measured training
steps took **19.63 seconds** with these optional kernels, at the tutorial's
full 64 × 256 × 256 patch size and batch size 2.

## Try it

Start in `vesuvius/` with the tutorial data and a working ROCm PyTorch
environment. The measured setup used Ubuntu 24.04 under WSL2, Python 3.14.11,
PyTorch 2.12.1+rocm7.2 and Triton 3.7.1. Use the environment's Python directly
to preserve the installed ROCm wheels.

Set a fresh `out_dir` in the tutorial JSON before training.

```bash
VESUVIUS_ROCM_TRITON=1 .venv/bin/python -m vesuvius.ink_detection.training.train configs/ink_tutorial.json
```

To try inference without changing how you train, set the flag only on the
inference command. Use a single GPU, `--no-compile` and an existing tutorial
checkpoint. This example writes a 512 × 512 crop with its original patch grid.

```bash
segment=/path/to/ink-dataset/phercparis4/w00_20231016151002
checkpoint=runs/ink_tutorial/ckpt_007000.pth
VESUVIUS_ROCM_TRITON=1 .venv/bin/python -m vesuvius.ink_detection.inference.infer \
  "$segment/w00_20231016151002.zarr/0" "$checkpoint" ink-triton.tif \
  --batch-size 4 --num-workers 0 --overlap 0.5 --blend-mode hann \
  --direction forward --roi 3584 4096 25600 26112 --no-compile
```

- The switch is off by default. Set `VESUVIUS_ROCM_NATIVE_CONV3D=1` before
  starting the process to force native convolution even if both flags are set.
- The opt-in targets ROCm `gfx1100` and eager FP16. Training uses flat mode.
  The supported batch range is 1–2 with gradients and 1–4 without. Only
  the [listed layer shapes](../src/vesuvius/ink_detection/models/rocm_ink.py)
  qualify. An out-of-range call on a converted layer uses native PyTorch.
- Triton loads only on opt-in on the target architecture. An unavailable
  import leaves the layers unchanged. A compiler or runtime failure after
  activation propagates to the caller. Unset the switch and restart to recover.
- The kernels tile 3 × 3 × 3 convolution and its first derivatives, accumulating
  products in FP32. The 1 × 1 × 1 ink head uses a custom backward pass only.
  Use native PyTorch for higher derivatives. Weight shapes, optimizer parameter
  identities and checkpoint keys stay unchanged. Summation order changes, so
  training trajectories can diverge.

## Reproduce the short training measurement

Use the tutorial JSON with an absolute `segments_path` for PHerc. Paris 4,
`w00_20231016151002`, FP16, four workers and seed 42. Each run below gets a
new output directory. Set `mode` to `native` or `triton` on this branch.
For the depth-slab comparison, run the same block with `mode=slabs` on
[the standalone PyTorch implementation](https://github.com/ScrollPrize/villa/pull/3073)
at `e3cfc61`.

```bash
mode=triton
run=$(mktemp -d "$PWD/ink-bench.XXXXXXXX")
.venv/bin/python - "$run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
cfg = json.loads(Path("configs/ink_tutorial.json").read_text())
cfg.update(out_dir=str(run / "output"), num_iterations=40, val_every=100000,
           save_every=100000, benchmark={"enabled": True, "warmup_steps": 10})
(run / "config.json").write_text(json.dumps(cfg))
PY
unset VESUVIUS_ROCM_TRITON VESUVIUS_ROCM_NATIVE_CONV3D
case "$mode" in
  native) export VESUVIUS_ROCM_NATIVE_CONV3D=1 ;;
  triton) export VESUVIUS_ROCM_TRITON=1 ;;
  slabs)  ;;
esac
.venv/bin/python -m vesuvius.ink_detection.training.train "$run/config.json"
cat "$run/output/benchmark_summary.json" "$run/output/gradient_health.json"
```

## Measurements on this card

The trainer sampled from the same 2,710 patches. Each fresh process ran
10 warm-up steps and 30 timed steps. The six comparison runs were ordered
slabs, Triton, Triton, slabs, slabs, Triton. The native run was a separate
single control. Times exclude initial compilation and startup.

![Matched training and prediction times on the RX 7900 XTX](images/rocm-ink-tutorial.svg)

| Training | Seconds for 30 steps, in run order | Mean s/step | Median s/step | Peak allocated / reserved (GiB) |
| --- | --- | ---: | ---: | ---: |
| Native PyTorch | 821.555 | 27.385 | 27.385 | 12.07 / 15.26 |
| Depth slabs | 90.185, 88.271, 89.337 | 2.975 | 2.978 | 12.07 / 17.29 |
| Triton | 19.202, 19.627, 19.643 | 0.650 | 0.654 | 11.58 / 13.67 |

Each run logged one skipped optimizer update at step index 8 during AMP
warm-up. Two additional instrumented runs matched all 40 batch hashes,
learning rates and skipped updates. The largest absolute loss difference
between depth slabs and Triton was 0.000387. Paris 4 has no validation mask
on this segment.

Inference used the same step-7,000 checkpoint for both methods. In a separate
process for each method, warm up once with the example ROI above, then
call `infer.main` once per region with distinct output paths. Each region uses
25 patches. Synchronize before and after each call, and reset peak memory
stats before each call. The prediction interval wraps `run_block_inference`
and includes patch loading and accumulation. CLI times also include checkpoint
loading and TIFF output.

| Inference, nine regions per method | Prediction s, min / median / max | CLI s, min / median / max | Peak allocated / reserved (GiB) |
| --- | ---: | ---: | ---: |
| Depth slabs | 12.855 / 12.910 / 13.030 | 13.809 / 13.865 / 13.980 | 10.34 / 14.18 |
| Triton | 3.077 / 3.089 / 3.181 | 3.916 / 4.006 / 4.035 | 6.17 / 7.68 |

For the example Paris 4 crop alone, a separate native PyTorch control
took 86.45 seconds after one warm-up, compared to 13.98 with slabs and
4.03 with Triton, including checkpoint loading and TIFF output. The native
and slab calls both peaked at 10.34 GiB allocated and 14.18 GiB reserved.
These are whole-call allocator peaks. They do not measure a single layer's
workspace. The native control covered just that region.

The regions were chosen by mask coverage before comparing predictions.
For each top-left corner below, pass `--roi row row+512 col col+512` with
the sums evaluated. Use level 0 and the forward direction.

| Segment | Mask | Top-left corners (row, column) |
| --- | --- | --- |
| PHerc. Paris 4 · `w00_20231016151002` | supervision | (3584, 25600), (3584, 20480), (3584, 24576) |
| PHerc. 139 · `w035_2026031718` | supervision | (3072, 5120), (3584, 6144), (4096, 5120) |
| PHerc. 1667 · `w031_2025122323_2um` | validation v2 | (7168, 23040), (7168, 24064), (8192, 23040) |

Of 2,359,296 uint8 scores, 7,917 differed, all by one level. At a threshold
of 128, 32 pixels changed class. This measures agreement on selected regions.
It cannot establish improved ink detection or predict performance on other GPUs.

### What happens if the model is trained again?

The close agreement above depends on **holding the weights fixed**. A separate
1,000-step Triton run saved a checkpoint with the same model and optimizer
structure. All 1,000 gradient checks completed, with one AMP update skipped
at index 8. The comparison used an earlier slab run configured for 20,000
steps. Both step-1,000 checkpoints were evaluated with Triton inference.
On the six regions from 139 and 1667, pooled Dice at 128 fell from
0.463 to 0.425 and average precision from 0.407 to 0.376. Recall fell from
0.594 to 0.450 while precision rose from 0.379 to 0.402.

This is one seed and two different training jobs. The earlier run used a
local slab prototype. The jobs also differed in validation frequency,
benchmark logging and gradient check duration. These selected regions are
highly imbalanced. They cannot isolate the cause of the difference. Check
held-out performance for your task before relying on newly trained weights.

Data from the [Vesuvius Challenge ink dataset](https://scrollprize.org/data_datasets#ink-labels-2026-07)
and [CT scans](https://scrollprize.org/data#how-to-cite).
