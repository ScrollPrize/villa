# STOS Stream

Opt-in CUDA/Triton streaming inference for the 25.57M strided linear STOS model (`stos_config(ink_head="linear")`). It visits the same 128³ CT windows at step 64 as `vesuvius.ink_detection.stos.infer` for in-range points (excluding negative or nonfinite shifted points, with coordinates rounded to float32), sharing windows across requested depths, caching decoded CT chunks on the host, staging batches asynchronously, keeping activations in channels-last order, fusing InstanceNorm3d + residual/LeakyReLU in Triton, and collapsing the final field projection and linear ink head before trilinear interpolation.

`stos.stream` leaves `vesuvius.ink_detection.stos.infer` untouched. Because operation order and precision change, outputs are **approximate** relative to `stos.infer` (even in `fp32`). Use `stos.infer` when exact arithmetic parity with the reference path is required.

## Usage

```bash
uv run --extra models python -m vesuvius.ink_detection.stos.stream \
    --checkpoint /path/to/stos-25.57m-linear-fs4.pt \
    --volume /path/to/volume.zarr \
    --resolution 0 \
    --tifxyz /path/to/segment \
    --surface-offsets -2 -1 0 1 2 \
    --precision bf16 \
    --out /path/to/scores.npz
```

Output is an `.npz` archive with `offsets` (`float64`) and `prob_DHW` (`float32`, NaN at unseen or excluded positions).

## Measured performance (RTX PRO 6000 Blackwell, warmed mean of 2 runs)

All methods visited the exact same distinct CT window sets (zero pruning).

| Query | Distinct windows | Original per-depth (s) | Shared-window (s) | Stream BF16 (s) | Speedup vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 841 full mask (9.366 µm, 9 depths) | 3,861 | 108.167 | 20.246 | 2.763 | 39.14× |
| PHerc. 306B rectangle (8.64 µm, 5 depths) | 2,304 | 47.955 | 18.628 | 1.887 | 25.41× |
| PHerc. 841 six tiles (9.366 µm, 9 depths) | 1,694 | 49.035 | 8.971 | 1.239 | 39.58× |
| PHerc. 841 six tiles (2.403 µm, 9 depths) | 21,367 | 510.277 | 99.129 | 14.957 | 34.12× |

- **Same-process repeat (BF16, cuDNN benchmark on for all)**: 9.90× over shared-window on 306B (1.877 s vs 18.580 s) and 7.23× on 841 full (2.761 s vs 19.976 s).
- **Single depth (offset 0 only)**: 5.73× over original on 306B (1.666 s vs 9.536 s) and 4.46× on 841 coarse tile group 0 (0.591 s vs 2.637 s).
- **Numerical drift**: Stream BF16 mean absolute probability change vs original BF16 was `0.00058–0.00227` (max single-point change up to `0.2102` on fine 841 tiles); pooled AUC and AP stayed within `0.001` across all four queries. Use `bf16` by default; `fp16` tracked an `fp32` reference more closely (`MAE 0.00004–0.00016`) but drifted slightly above `0.001` on two ranking subsets relative to the original BF16 benchmark.

## Requirements and constraints

- Ampere or newer NVIDIA CUDA GPU (compute capability >= 8.0) and Triton.
- Fixed to `stos_config(ink_head="linear")`, step 64, 128³ windows, uint8 ZYX volumes.
- Coordinates must be finite and in `[0, 134_217_728)` voxels after scaling and shifting (negative or nonfinite shifted points are excluded as NaN).
