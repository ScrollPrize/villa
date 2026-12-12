# Label TIFF → lasagna fit pipeline

## Input

A label TIFF (ZYX, uint8): 0=background, 1=prediction, 2=ignore.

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
    --output normals.zarr \
    --winding-volume winding.zarr
```

This runs five substeps internally:

1. **Read TIFF, write binary zarr** — extracts the `==1` mask into a zarr Group with dataset `"0"`, consumed by vc_gen_normalgrids.
2. **vc_gen_normalgrids** — generates normal grid volumes from the binary mask.
3. **vc_ngrids --fit-normals** — fits local 3D normals, writes ngrids zarr with `x/0`, `y/0`, `z/0` (hemisphere-encoded uint8 normals).
4. **Compute pred_dt** — euclidean distance transform of inverted binary mask at full resolution (distance from each voxel to nearest foreground surface; 0 on surface, increasing away), mean-pooled to step resolution, raw distance clamped to 255 uint8.
5. **Assemble lasagna zarr** — Python reads ngrids `x/0`, `y/0` + binary prediction + pred_dt, writes a flat `zarr.Array` (6, Z, Y, X) uint8 (5 with `--no-pred-dt`):

This flat CZYX array is an older Lasagna preprocessing/fit intermediate. It is
consumed by the Python fitting workflow below; it is not a VC3D project volume.
Use `convert_fit_zarr_to_vc3d_omezarr.py` to produce separate per-channel 3D
OME-Zarr volumes before attaching the data to a VC3D project.

| Channel | Name     | Value                                              |
|---------|----------|----------------------------------------------------|
| 0       | cos      | 255 where binary pred at step resolution, 0 elsewhere |
| 1       | grad_mag | density (default 128) where valid, 0 where ignore or outside winding volume |
| 2       | nx       | ngrids `x/0` (hemisphere-encoded)                  |
| 3       | ny       | ngrids `y/0` (hemisphere-encoded)                  |
| 4       | pred_dt  | distance to nearest foreground surface in voxels, clamped to 255 |
| last    | normal_valid | 255 where vc_ngrids produced a normal, 0 where it wrote none (128, 128, 128); read by `--normal-mask-zero 1` |

`normal_valid` is always the last channel, so a manifest written for the older layout still reads
`cos` ... `pred_dt` correctly; it just does not see `normal_valid`, and `--normal-mask-zero 1` then
falls back to dropping stored `(nx, ny) = (0, 0)`, which also drops valid normals along z. To use the
channel, add `"normal_valid"` as the last entry of that group's `channels` in the manifest.

This holds only while the regenerated volume keeps the same `--no-pred-dt` setting. The converter
records its channel order in the array's `preprocess_params.channels`, and both loaders compare the
manifest against it: a manifest that is that list or a leading part of it loads, and any other
declaration stops before fitting with the list to put in the manifest.

Optional flags: `--step` (default 4), `--density` (default 128), `--skip-gen-normalgrids`, `--skip-fit-normals`, `--no-pred-dt`, `--winding-volume` (path to winding zarr at `--step` resolution; zeroes grad_mag where wv < 1).

## Step 3 — Fitting

```bash
python lasagna/fit.py \
    lasagna/vc3d_configs/vc3d_labels_3d_straight.json \
    --input normals.zarr \
    --winding-volume winding.zarr \
    --seed <cx> <cy> <cz> \
    --model-w <width> --model-h <height> \
    --depth <n> \
    --out-dir work/fit_output \
    --model-output work/fit_output/model.pt
```

The `winding_vol` loss (weight 1.0 in the config) penalizes deviation of each mesh depth layer from its expected winding number (depth d → winding d+1). The weight can be adjusted in the stages JSON `base` or per-stage `w_fac`.

The straight config models the sheet as a line in XY (center + angle + half-width) with perpendicular winding offsets — appropriate for small or flat regions. It runs two stages:
1. **straight_only** (100 steps) — fits straight parameters (cx, cy, angle, half_w).
2. **opt** (2000 steps) — optimizes mesh and connectivity offsets.

The straight representation is baked into the mesh on save, so downstream steps are identical regardless of init mode.

For scroll-like geometry with significant curvature, use `vc3d_labels_3d.json` instead (arc init).

## Step 4 — Visualization (model → OBJ for MeshLab)

```bash
python lasagna/lasagna_analyze.py \
    --model work/fit_output/model.pt \
    --input normals.zarr \
    --output-dir work/vis \
    --winding-volume winding.zarr
```

This writes to `work/vis/`:
- `mesh.obj` — fitted surface mesh
- `connections.obj` — inter-winding connection lines
- `slice_xy_cos.obj` + `.png`, `slice_xz_cos.obj` + `.png` — volume cross-sections
- `loss_normal.obj` + `.png`, `loss_step.obj` + `.png` — loss heatmaps on mesh

When `--winding-volume` is provided, additional diagnostic layers are generated:
- `slice_{plane}_winding.obj` + `.png` — center-plane slices of the winding volume field (viridis colormap)
- `winding_value.obj` + `.png` — mesh colored by sampled winding volume value at each vertex (viridis, full range)
- `winding_mask.obj` + `.png` — mesh colored by winding validity mask (green = valid, dark red = invalid)
- `--losses winding_vol` becomes available — shows per-vertex `(sampled - target)^2` loss

Open all `.obj` files as layers in MeshLab. Textured slices and loss maps use accompanying `.mtl`/`.png` files (loaded automatically).

Optional flags: `--slices` (default: xy xz yz), `--channels` (default: cos pred_dt), `--losses` (default: normal step), `--winding-volume` (path to winding zarr), `--no-mesh`, `--no-connections`, `--device` (default: cpu).

## Arguments

- `--seed`: center of the region to fit, in full-resolution voxel coordinates.
- `--model-w`, `--model-h`: mesh dimensions in fullres voxels.
- `--depth`: number of sheet windings / model depth layers to model.
- `--device`: compute device (default cpu, use `cuda` for GPU).
- `--downscale`: should match `--step` from preprocessing (default 4).
