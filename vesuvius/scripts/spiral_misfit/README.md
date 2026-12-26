# Spiral-misfit score per fibre

These scripts produce one calibrated number per fibre: **p = P(the spiral fit places this fibre ≥ 1 turn away from its
winding-solve position)**. The score is predicted from the winding solve alone. A spiral fit can use it to set a
threshold for dropping fibres, or to down-weight them (for example w = min(1, p0 / p), with p0 the base rate).

## What the classification does

- **Label:** a fibre is off when the mean signed offset over its accepted points is ≥ 1 turn. The offsets come from
  the spiral run's `fiber_satisfied_fitted.npz` (spiral position minus target winding).
- **Features:** 18 per-fibre features from the winding solve, in three groups:
  - **Attachment:** how strongly the fibre is held to the well-connected bulk of the constraint graph:
    - the local min cut over met equation, met, and all arcs;
    - the global core level from `vc_fiber_sign` `winding_core_*`, i.e. the largest k at which the fibre lies in
      the k-edge-connected core;
    - the sign-support cut and the bridge score.
  - **Weight:** equation and sign arc counts and weights, and met weight split by target (same / next / far winding).
  - **Mismatch:** residual mean and shares off, sign violations, and the cost of shifting the fibre by ±1 turn.
- **Model:** plain logistic regression (standardised features, no class weights), fitted on every spiral fibre of the
  largest component and applied to every graph fibre. It is calibrated out-of-fold: predicted p matches the observed
  misfit rate per bin up to p ≈ 0.3.
- **No ground truth:** p predicts disagreement between this spiral fit and this winding solve. It does not say which
  of the two is wrong.

## Pipeline

All paths are relative to one work directory. `run` is the spiral run directory, `store` the fibre store, and
`solve.json` the resolved winding-solve config from `<store>.work/`. Link the pass-2 sign store as `signs.vcobj`.

| Step | Command | Output |
|---|---|---|
| 1 | `python outliers.py run store outliers_0.5.npz 0.5` | Fibres > 0.5 turn off (kept whole by `arcs.py`) |
| 2 | `python arcs.py solve.json outliers_0.5.npz arcs.npz wcut/links core/arcs-all.npz` | Per-fibre arc stats, VCWLNK1 link files, every arc with its residual |
| 3 | `vc_fiber_sign configs/support.json`, then `python support_eval.py support/support.bin arcs.npz run` | `support/per_fibre.npz` (sign-support cut, bridge score) |
| 4 | `vc_fiber_sign configs/cut-{all,met,met-eq}.json` | Local min cut per fibre, `wcut/cut-*` |
| 5 | `vc_fiber_sign configs/core-met-eq.json` | Core levels k = 4, 2, 1, 0.5, `core/met-eq` |
| 6 | `python calibrate.py arcs.npz run core/arcs-all.npz` | `core/misfit_p.npz` (ids, p), `core/misfit_model.json`, calibration and threshold tables on stdout |
| 7 | `python write_store.py store core/misfit_p.npz core/misfit_model.json offsets.npz out.vcobj` | Overlay store on `store` with table `ext_fiber_spiral_misfit` (`fiber_uuid`, `p`) |

Step 7's `offsets.npz` is used only to report coverage of the spiral's fibres (`fiber_uuid` as uint8[N, 16]).
`vc_fiber_sign` builds with volume-cartographer. Its `winding_core_*` mode is `fiberCoreGroups` in
`core/src/fiber_tracer/FiberSignSupport.cpp`.
