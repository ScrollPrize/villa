# Scrollphase · Trace, repair and review papyrus surfaces

Grow a single local patch from a survey point or fit multiple surfaces together, then show a reviewer where several placements cost exactly the same. A choice at one crossing can narrow positions on other rays and neighboring sheets. Replay the decisions on the original evidence to export a set of mutually compatible tifxyz meshes.

[Inspect the Paris 4 comparison](PROGRESS.md#inspect-the-evidence) · [Reproduce the benchmark](verification/README.md) · [Install](#install)

On 18 Paris 4 omissions, pooled opposite-side pair F1 rose from **0.0515 to 0.6341**. The [omissions](results/reconnect/omissions.csv), [starting assignments](results/reconnect/assignments.csv) and [join replay](verification/paris/rejoin.py) let you check the result without downloading CT. The example below shows the same section before and after proposing a path, with reference labels for comparison.

![Paris 4 example on one registered section, including the reference and overlap](results/reconnect/images/comparison.png)

## Repair a single missing block

Version 0.5 includes a [reconnection command](reconnect.md). Start with the CT in a gap and two or more measured label volumes on the same grid. It computes a local segmentation, tests which contacts belong to the same connected component and exports the surviving labels in a shared ID space plus a separate volume of proposed continuations. The originals stay untouched. Replaying the study checks both the outputs and the decisions.

```sh
python -m scrollphase.reconnect propose study.json result
python -m scrollphase.reconnect check study.json result
```

The [volume guide](reconnect.md#make-a-labeled-neighbor) describes creating a label volume from a CT crop, exporting tifxyz patches and inspecting proposed corrections. This software processes geometry. Readability and ink detection require separate evidence.

## Choose a workflow

| Starting evidence | Action |
|---|---|
| Two labeled neighbors and raw CT in a hole | Use `python -m scrollphase.reconnect`. |
| A local CT crop without a seed | Use `scrollphase-volume trace`, then `scrollphase-volume check`. |
| One point, normal and a local CT crop | Run `scrollphase-ct` for a middle surface with three competing depth estimates. |
| One point, normal and a recto or medial score volume | Run `scrollphase-grow`. Use CT wall refinement only for medial data. |
| Several ordered surfaces in one recto volume | Run `scrollphase`, inspect in `scrollphase-review` and replay decisions with `scrollphase-apply`. |
| Existing approved VC3D vertices | Use the separate native resume patch at the bottom of this page. |

For the two single-surface modes, see the [growth guide](growth.md) and [reproducible contact test](examples/touching.py). The guide explains physical units, clipping, confidence, wrong-sheet risks and tifxyz export. Each method can be run independently.

## Install

Use a 64-bit machine, Python 3.10 or later, Python development headers and a C++17 compiler. Development was tested on Linux x86-64 with Python 3.12 and GCC. From this directory run the following in a fresh environment.

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

If your Python installation names an unavailable compiler, set `CC=gcc CXX=g++` before installing. The solver includes its own integer minimum cut. It requires no GPU, remote inference or PyMaxflow installation. Scan data can stay local. For the ordered solver, start with fewer than 600,000 sampled ray depths. Runtime depends on geometry and evidence. A four-million-sample safeguard limits the CLI fit, and editor export has its own size limits.

## Fit, inspect and replay several ordered surfaces

The first input is a higher-is-better **recto surface score volume** registered to the scan. Use the measured CT separately for visual inspection. Both inputs must be trusted local 3D uint8 ZYX arrays with isotropic voxels at the same resolution. Use a `.npy` file or a Zarr v2 array directory. For OME-Zarr, select the actual level, often `0`. Zarr reads support C order, no filters, and ordinary raw, Blosc, Zstd, gzip, zlib or LZ4 chunks. A missing chunk stops the read. Do not point this workflow at a sparse store whose omitted chunks represent valid background.

Choose a box where each transverse ray crosses the same number of sheets in a consistent order. Inspect several sections first. Use a smaller patch if the layers fold back, change count, split or turn parallel to the ray. The example uses a cropped 337 × 191 × 521 array at local origin zero.

```sh
scrollphase scores.zarr fit --box 0 0 0 337 191 521 \
  --volume-id example --voxel-um 8.64 --depth y --layers 10 --gap 7 \
  --pitch 8 --penalty 19 17 --max-spread 2 --max-jump 12
scrollphase-review fit ct.zarr comparison.html
scrollphase-apply fit scores.zarr decisions.json reviewed-fit
```

1. `--box` takes half-open Z0 Y0 X0 Z1 Y1 X1 bounds. `--origin` gives the world ZYX offset of the score array's first voxel. For a separately cropped CT use the corresponding `--ct-origin` with `scrollphase-review`. Coordinates in all meshes are world XYZ. The surface model operates on every depth sample and a grid of transverse rays spaced by `--pitch` voxels. The two integer penalties weight row and column displacements. The CLI uses a depth-only Gaussian with sigma 0.8 samples, followed by rounding. Costs are 255 minus smoothed evidence.
2. `--depth` chooses the transverse axis. Sheet 0 always has the smallest coordinate on that axis. `--reverse` reverses the order of exported rows to flip the normal. It preserves the sheet numbering. `--gap` limits separation along the rays. Near tangencies, a ray gap can overstate actual physical separation.
3. Open the standalone HTML in a browser. Inspect raw CT and toggle the proposed traces. The bars and lines show two extreme solutions. A fixed position has a single model-optimal depth. The controls offer two mutually exclusive sides of a threshold. The impact preview counts affected positions, newly fixed depths and the net change in exportable vertices. There is no need to choose either side. Use **Next unresolved crossing** when uncertain. Save the decisions as JSON, one file per region. Keep the original fit and scores.
4. The review step only displays CT. The apply step rechecks the score digest, the fit identifier, prior decisions, hard constraints and the primary energy of both limiting solutions. It refuses contradictions or an existing output directory. To force a change outside the original optimum family, supply a surveyed crossing to a fresh fit and compare that result independently.

### Surveyed crossings

Pass `--anchors anchors.json` when a measured point should constrain the fit from the start. Use a list of records such as the one below, with zero-based sheet index, integer world XYZ coordinates on an actual sampled ray and optional tolerance in the depth direction. Off-grid clicks and contradictory intervals are rejected.

```json
[{"sheet": 1, "xyz": [160, 32, 64], "radius": 2}]
```

### Outputs and limitations

- Each `sheet-NNN` directory contains float32 `x.tif`, `y.tif`, `z.tif` and `meta.json`. Missing vertices are −1 in all three channels. Entirely unsupported sheets are reported and skipped. The chart uses projected grid pitch and may be distorted along steep slopes. Apply a separate isometric flattening step before using it as a reading surface.
- `fit.npz` includes coordinates, export validity, raw selected scores and tight world depths. The export uses the shallowest joint minimizer. Raw scores below the threshold, ranges wider than `--max-spread`, and optionally both endpoints of neighboring depth jumps over `--max-jump` are masked. The lower and upper arrays still include unsupported positions so that an operator can inspect the model's interpolation.
- `choices.npz` encodes the original family of primary optima. `fit.json` records settings, world origin, fit identifier, discrete energy, decisions, masks and sheet summaries. Treat the whole fit directory as a unit and use trusted local files. When decisions are added, compile-time measurements in the report still refer to the original optimization.
- Identical energy is a mathematical guarantee for the specified model. An incorrect count or poor detector may produce a unique wrong answer. An unresolved span is neither a physical error bar nor a probability of ink. Check neighboring CT planes, actual fibers, discontinuities and nearby sheets.

## A minimal joint fit

Each column of the following cost array represents one available depth. The two peaks at depths 3 and 4 are too close to represent separate layers under a four-sample gap.

```python
import numpy as np
from scrollphase import Phase, count, grid, heights

cost = np.zeros((8, 11), dtype=int)
cost[:, [3, 4, 8]] = [-120, -110, -90]
seed = count(np.tile([1, 9], (len(cost), 1)), cost.shape[-1])
model = Phase(cost, k=2, gap=4, couplings=grid(seed.shape, [8]))
fit, report = model.solve(seed)
assert report["certified"]
np.testing.assert_array_equal(heights(fit, 2), np.tile([3, 8], (8, 1)))
```

See [the optimization note](phase.md) for costs, constraints and the meaning of the stopping test. The caller chooses the layer count. A smooth answer may pass through air when the detector provides little evidence. Verify the CT and retain an explicit support mask before using a region for ink detection.

## Preserve approved points in VC3D

Apply [the native patch](native/lock-approved.patch) to a clean checkout of [ScrollPrize/villa at adbc99a](https://github.com/ScrollPrize/villa/tree/adbc99a). The patch includes the inpainting margin correction, its C++ test and the resume-lock option. It was tested with a local source build against matching released dependencies.

```sh
git apply --check /absolute/path/to/native/lock-approved.patch
git apply /absolute/path/to/native/lock-approved.patch
```

Build VC3D using the upstream instructions. For an approved unscaled level-zero surface, add `"lock_resume_points": true` to the resume settings and use `--resume-opt skip`. Leave corrections, cell reoptimization, neural socket, rewind and inpainting off. Edits that can intentionally move an anchor are incompatible. The option defaults to off. It preserves imported float32 coordinates, including any mistakes in that input. Use it only after examining the starting patch.

Run `python native/audit.py SEED_FOLDER OUTPUT_FOLDER --require-lock` from this directory to check the grid offset, generation-one identities and exact bit patterns of approved points on a 20-voxel grid. The verifier reports any loss of precision at import. The verifier makes no changes. The lock allows growth beyond the available data when the upstream grower extrapolates. Exclude out-of-bounds vertices from all measurements of recovered paper.

## License and attribution

Nick Savage releases the original Scrollphase software under the [MIT License](LICENSE). This applies to the original software and its accompanying documentation. External scans, datasets, masks, model weights, images, third-party code and upstream material in patches retain their respective licenses and attribution requirements. See the [data and source credits](PROGRESS.md) and the [Vesuvius Challenge data terms](https://scrollprize.org/data). No third-party rights are granted by this notice.
