# CT-Refit and Learned Local Acceptance for 7-Point Sheet Tracing

Post-rollout verification for `scrollprize/sheet_tracer_7pt_gap60` over short (12-step, ~240 voxel) extensions:

1. Run Villa's 7-point sheet tracer at a permissive rollout threshold (`0.10`).
2. Run an independent 61-column local 2D CT-section front tracer (`local.safetensors`) from the same 7 seed points and combine agreeing regions (`consensus.combine`).
3. Sample oriented `41 x 9 x 9` normal CT sections around the proposed surface, predict normal offsets with `SurfaceNet` (`profile.safetensors`), and shift along local normals (`refit.correct`).
4. Score every vertex on the `13 x 37` lattice with an ensemble of three lightweight residual networks (`trust1..3.safetensors`, 1.8 MB total) trained on 6 scrolls (`PHerc0139`, `175A`, `306B`, `814`, `846A`, `846B`) using only local geometry and CT diagnostics (translation-invariant, no scroll IDs or ink scores), then retain only faces edge-connected to the seed row (`accept.choose`).

## Held-Out Evaluation (439 Fresh Starts Across 7 Unseen Scrolls)

Evaluated blind on 439 fresh starts (`19,893` distinct CT blocks, `0` missing) spaced ≥320 voxels from earlier tests across `PHerc0125`, `0800`, `0826`, `1203`, `1218`, `1447`, and `1545` (equal scroll weighting; 80–200 voxel test band):

| Method | Mean Coverage | Reverse Precision | Usable Starts (/439) | Distant Faces (≥8 vx) | Distant Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Villa 0.50 (default) | 23.82% | 86.90% | 176 | 190 / 18,831 | 1.009% |
| Villa 0.30 (matched cov.) | 41.12% | 82.34% | 296 | 885 / 34,961 | 2.531% |
| CT-refit (`--mode refit`) | 31.86% | 94.82% | 292 | 78 / 22,828 | 0.342% |
| Simple risk rule (`risk < 10`) | 46.33% | 89.19% | 373 | 512 / 34,520 | 1.483% |
| **Learned acceptance (`--mode accepted`)** | **42.11%** | **94.96%** | **366** | **174 / 29,495** | **0.590%** |

- **+18.29 pp** mean coverage over Villa default (95% paired patch CI `[+15.42, +21.14]`; every scroll up `+13.6` to `+26.4 pp`) and **+10.25 pp** over CT-refit (`[+8.57, +11.96]`), while doubling usable starts (`366` vs `176`).
- **Failure audit**: pooled distant-face rate (`0.590%`) narrowly missed our strict `<0.50%` pre-registered target (still nearly half of Villa default's `1.009%`). One start (`PHerc0125-x06227-y04355-z10721`) accounts for 48 of the 174 distant faces where permissive tracers stepped across a pinch onto a parallel sheet ~10–14 voxels away. Use `--mode refit` when minimizing distant faces (`0.342%`) matters more than coverage.

## Usage

Supply a level-0 uint8 OME-Zarr volume and a 7-point seed front with adjacent points spaced ~60 voxels apart (35–85 voxels; a polyline passed via `--seed-patch` or `--seed-json` is resampled at 60 voxels and must yield 7 points, ~360–420 voxels long).

```bash
uv run --extra models python -m vesuvius.neural_tracing.tracers.sheets.tracing.ct_accept \
    --checkpoint scrollprize/sheet_tracer_7pt_gap60 \
    --weights CanadaApollo6/sheet-tracer-ct-accept \
    --volume /path/to/volume.zarr \
    --seed-json /path/to/seed.json \
    --mode accepted \
    --compare \
    --out /path/to/out
```
