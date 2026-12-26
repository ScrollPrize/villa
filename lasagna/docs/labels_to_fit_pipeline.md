# Label TIFF → lasagna fit pipeline

## Input

A label TIFF (ZYX, uint8): 0=background, 1=prediction, 2=ignore.

## Before you start: two native tools

Steps 1, 3 and 4 need only the Lasagna Python environment (see `lasagna/README.md`).
Step 2 also calls two programs from volume-cartographer, `vc_gen_normalgrids` and
`vc_ngrids`, and finds them on `PATH`. The Python environment does not build them.
On Debian/Ubuntu, from the repository root:

```bash
(cd volume-cartographer && sudo ./scripts/install_build_deps.sh minimal-build)
cmake -S volume-cartographer -B build-vc -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVC_BUILD_APPS=ON -DVC_BUILD_FLATBOI=OFF -DVC_BUILD_PYTHON=OFF -DVC_TESTING=OFF
ninja -C build-vc vc_gen_normalgrids vc_ngrids
export PATH="$PWD/build-vc/bin:$PATH"
```

Run Step 2 in the same shell, or repeat the `export` line first.

Building only these two targets takes about 10 minutes on 8 cores. Without them, Step 2
stops with `FileNotFoundError: ... 'vc_gen_normalgrids'`.

## Step 1 — Winding volume

```bash
python lasagna/labels_to_winding_volume.py \
    --input labels.tif \
    --output winding.zarr
```

Computes a per-voxel winding number volume from the label TIFF:

1. Extracts foreground (`==1`) and runs 3D connected components.
2. Computes pairwise average distances between CCs via distance transforms.
3. Orders CCs into a winding chain (greedy: start with most isolated, append nearest unused).
4. Interpolates per-voxel winding numbers from the two nearest CCs (inverse-distance weighting).
5. Downsamples via mean-pooling and writes a float32 zarr with attrs `scaledown`, `n_components`, `winding_map`.

The output zarr has smooth values ranging from 1 to N (number of CCs), with integer values at CC centers and fractional values in between.

Optional flags: `--step` (default 4), `--connectivity` (6 or 26), `--min-voxels` (default 0), `--chunk-size` (default 64).

## Step 2 — Preprocessing (labels → lasagna normals zarr)

```bash
python lasagna/labels_to_lasagna_normals.py \
    --input labels.tif \
    --work-dir work \
    --output normals.zarr
```

This runs five substeps internally:

1. **Read TIFF, write binary zarr** — extracts the `==1` mask into a zarr Group with dataset `"0"`, consumed by vc_gen_normalgrids.
2. **vc_gen_normalgrids** — generates normal grid volumes from the binary mask.
3. **vc_ngrids --fit-normals** — fits local 3D normals, writes ngrids zarr with `x/0`, `y/0`, `z/0` (hemisphere-encoded uint8 normals).
4. **Compute pred_dt** — euclidean distance transform of inverted binary mask at full resolution (distance from each voxel to nearest foreground surface; 0 on surface, increasing away), mean-pooled to step resolution, raw distance clamped to 255 uint8.
5. **Assemble lasagna zarr** — Python reads ngrids `x/0`, `y/0` + binary prediction + pred_dt, writes a flat `zarr.Array` (5, Z, Y, X) uint8 (4 with `--no-pred-dt`, one more with `--export-normal-valid`):

This flat CZYX array is an older Lasagna preprocessing/fit intermediate. It is
consumed by the Python fitting workflow below; it is not a VC3D project volume.
Use `convert_fit_zarr_to_vc3d_omezarr.py` to produce separate per-channel 3D
OME-Zarr volumes before attaching the data to a VC3D project.

| Channel | Name     | Value                                              |
|---------|----------|----------------------------------------------------|
| 0       | cos      | 255 where binary pred at step resolution, 0 elsewhere |
| 1       | grad_mag | density (default 128) at every voxel             |
| 2       | nx       | ngrids `x/0` (hemisphere-encoded)                  |
| 3       | ny       | ngrids `y/0` (hemisphere-encoded)                  |
| 4       | pred_dt  | distance to nearest foreground surface in voxels, clamped to 255 |
| last    | normal_valid | only with `--export-normal-valid`: 255 where vc_ngrids produced a normal, 0 where it wrote none (128, 128, 128); read by `--normal-mask-zero 1` |

`normal_valid` is opt-in because it is only useful with `--normal-mask-zero 1`, and it has to be
written by the converter: once nz is dropped, a missing normal and a valid normal along z both store
`(nx, ny) = (128, 128)`. Without the channel, `--normal-mask-zero 1` falls back to dropping stored
`(nx, ny) = (0, 0)`, which also drops valid normals along z. The fitter samples and prefetches the
channel only when `--normal-mask-zero 1` is set, so declaring it costs nothing otherwise.

`normal_valid` is always the last channel, so a manifest written for the older layout still reads
`cos` ... `pred_dt` correctly; it just does not see `normal_valid`. To use the channel, add
`"normal_valid"` as the last entry of that group's `channels` in the manifest.

This holds only while the regenerated volume keeps the same `--no-pred-dt` setting. The converter
records its channel order in the array's `preprocess_params.channels`, and both loaders compare the
manifest against it: a manifest that is that list or a leading part of it loads, and any other
declaration stops before fitting with the list to put in the manifest.

Optional flags: `--step` (default 4), `--density` (default 128), `--skip-gen-normalgrids`, `--skip-fit-normals`, `--no-pred-dt`, `--export-normal-valid`. The converter has no `--winding-volume` option; the winding volume from Step 1 is passed to `fit.py` and the visualizer below.

### Fitting the converter output with `normal_valid`

`fit.py --input` takes a `.lasagna.json` manifest (or a compact volume with an embedded one), not
the bare array, so write one next to the converter's output. For the default `--step 4` and
`--density 128`:

```bash
python lasagna/labels_to_lasagna_normals.py \
    --input labels.tif --work-dir work --output normals.zarr --export-normal-valid
```

`normals.lasagna.json`, in the same directory as `normals.zarr`:

```json
{
  "version": 2,
  "source_to_base": 1.0,
  "grad_mag_encode_scale": 128,
  "groups": {
    "normals": {
      "zarr": "normals.zarr",
      "scaledown": 2,
      "channels": ["cos", "grad_mag", "nx", "ny", "pred_dt", "normal_valid"]
    }
  }
}
```

- `scaledown` is a pyramid level: the array has one voxel per `2^scaledown` label voxels, so
  `--step 4` is `scaledown` 2 (and `--step 2` is 1).
- `grad_mag_encode_scale` is the converter's `--density`, so `grad_mag` reads as 1 inside the prediction.
- `channels` is the array's `preprocess_params.channels`; with `--no-pred-dt`, drop `"pred_dt"`.

Then refit a model already placed on this region against the labels, with masking on. Copy the model to
refit to `model.pt`, for example `work/fit_output/model.pt` from Step 3. `normal_fit.json` is a single stage
driven by the normal loss:

```json
{
  "args": {"model-init": "model"},
  "base": {"normal": 1.0, "step": 10.0, "smooth": 10.0},
  "stages": [
    {"name": "normal", "steps": 500, "lr": 0.01, "params": ["mesh_ms"]}
  ]
}
```

```bash
python lasagna/fit.py normal_fit.json \
    --input normals.lasagna.json --normal-mask-zero 1 \
    --model-input model.pt --model-output work/fit_masked/model_masked.pt \
    --out-dir work/fit_masked --device cpu
```

Use `--device cuda` on a GPU. With `--normal-mask-zero 0` the same command fits without reading
`normal_valid`.

The other examples on this page that pass `--input normals.zarr` need the same manifest.

## Step 3 — Fitting

This fits one sheet. It starts from a small flat surface placed on the labels, which
`--model-init ext` reads as a tifxyz directory. Save this as `make_plane.py` and run it next to
`labels.tif`; it fits a plane to the labelled piece nearest `seed`:

```python
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

seed = (96, 96, 96)  # x, y, z of a point on or near the sheet, in label voxels
size, step, radius = 128, 16, 24  # plane width, vertex spacing, radius of the labels used

pieces, _ = ndimage.label(tifffile.imread("labels.tif") == 1)
labelled = np.argwhere(pieces > 0)  # z, y, x
near = labelled[np.argmin(((labelled - seed[::-1]) ** 2).sum(1))]
patch = np.argwhere(pieces == pieces[tuple(near)])
patch = patch[((patch - near) ** 2).sum(1) <= radius**2].astype(float)
center = patch.mean(0)
_, s, vt = np.linalg.svd(patch - center, full_matrices=False)
if len(s) < 3 or s[1] < 0.1 * s[0]:
    raise SystemExit(f"the labels nearest seed {seed} do not span a sheet; choose another seed")
v, u = vt[:2]  # the two in-sheet directions
t = np.arange(-size / 2, size / 2 + 1, step)
plane = center + t[:, None, None] * v + t[None, :, None] * u

out = Path("start.tifxyz")
out.mkdir(exist_ok=True)
for name, axis in (("x", 2), ("y", 1), ("z", 0)):
    tifffile.imwrite(out / f"{name}.tif", plane[..., axis].astype(np.float32))
(out / "meta.json").write_text(json.dumps(
    {"type": "seg", "format": "tifxyz", "uuid": "start", "scale": [1 / step, 1 / step]}))
```

Choose `seed` and `size` so that the plane stays inside the label volume.

`labels_fit.json`:

```json
{
  "args": {"model-init": "ext"},
  "base": {"normal": 1.0, "step": 10.0, "smooth": 10.0, "winding_vol": 1.0},
  "stages": [
    {"name": "normal", "steps": 500, "lr": 0.1, "params": ["mesh_ms"], "w_fac": {"winding_vol": 0.0}},
    {"name": "winding", "steps": 1000, "lr": 0.01, "params": ["mesh_ms"],
     "args": {"winding_offset_autocrop": true}}
  ]
}
```

```bash
python make_plane.py && \
python lasagna/fit.py labels_fit.json \
    --input normals.lasagna.json \
    --winding-volume winding.zarr \
    --tifxyz-init start.tifxyz \
    --out-dir work/fit_output \
    --model-output work/fit_output/model.pt \
    --device cpu
```

`normals.lasagna.json` is the manifest from Step 2. If the converter ran without
`--export-normal-valid`, leave `"normal_valid"` out of its `channels`.

1. **normal** (500 steps) turns and bends the plane to follow the label normals.
2. **winding** (1000 steps) adds the `winding_vol` loss, which pulls the sheet to one whole winding
   number. `winding_offset_autocrop` picks the number closest to where the sheet already is.

Step 1 numbers the components by chaining each to its nearest unused one, so the numbers follow the
sheets only when each sheet is exactly one component. Its `--step` must equal Step 2's, because the fit
samples the winding volume on the grid of `normals.zarr`.

To fit without winding numbers, skip Step 1, drop the `winding` stage and leave out `--winding-volume`.
Do this when the labels are one connected piece (Step 1 stops with `need at least 2 components`) or
when the sheets are broken into many pieces.

The result is `work/fit_output/model.pt`, which the refit in Step 2 can start from, and a tifxyz surface
in `work/fit_output/tifxyz/`.

## Step 4 — Visualization (model → OBJ for MeshLab)

```bash
python lasagna/lasagna_analyze.py \
    --model work/fit_output/model.pt \
    --input normals.lasagna.json \
    --output-dir work/vis \
    --winding-volume winding.zarr \
    --losses normal step
```

`--input` takes the manifest from Step 2. `--losses normal step` leaves out the `pred_dt` loss map,
which the default list includes and which currently stops with
`TypeError: pred_dt_loss() got an unexpected keyword argument 'sqrt'`.

This writes to `work/vis/`:
- `mesh.obj` — fitted surface mesh
- `connections.obj` — inter-winding connection lines (only if the model has more than one winding)
- `slice_xy_cos.obj` + `.png`, `slice_xz_cos.obj` + `.png` — volume cross-sections (not written
  when the data is read through a manifest, as here: the log says `skipping slice xy/cos (not in data)`)
- `loss_normal.obj` + `.png`, `loss_step.obj` + `.png` — loss heatmaps on mesh

When `--winding-volume` is provided, additional diagnostic layers are generated:
- `slice_{plane}_winding.obj` + `.png` — center-plane slices of the winding volume field (viridis colormap)
- `winding_value.obj` + `.png` — mesh colored by sampled winding volume value at each vertex (viridis, full range)
- `winding_mask.obj` + `.png` — mesh colored by winding validity mask (green = valid, dark red = invalid)
- `--losses winding_vol` becomes available — shows per-vertex `(sampled - target)^2` loss

Open all `.obj` files as layers in MeshLab. Textured slices and loss maps use accompanying `.mtl`/`.png` files (loaded automatically).

Optional flags: `--slices` (default: xy xz yz), `--channels` (default: cos pred_dt), `--losses` (default: normal step pred_dt), `--winding-volume` (path to winding zarr), `--no-mesh`, `--no-connections`, `--device` (default: cpu).

## Arguments

- `--tifxyz-init`: starting surface for `--model-init ext`, in full-resolution voxel coordinates.
- `--seed`, `--model-w`, `--model-h`, `--depth`: position and size of a new model with `--model-init seed`; not used in Step 3.
- `--device`: compute device (default cpu, use `cuda` for GPU).
- `--downscale`: should match `--step` from preprocessing (default 4).
