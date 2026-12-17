# Reconstruct a slice

Run these Bash examples from the `vc_tomography` directory. The single HA and HA/TA examples
read directly from the open-data bucket and automatically calibrate geometry, row timing and
intensity for slice 4000. Each scan has its own calibration cache and output directory.

## Single HA helix — PHerc1592p

Calibration uses this helix alone. It measures row timing from views a full turn apart.

```bash
.venv/bin/vc_tomography_reconstruct \
    https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1592p/projections/20261204164353 \
    --cache_dir CACHE/PHerc1592p --out_root OUT/PHerc1592p --tag z04000 \
    --z 4000 4001 --chunk 1 --uint8 --format tiff --device cuda \
    --set 'filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)'
```

The TIFF is written to `OUT/PHerc1592p/z04000/`.

## HA/TA pair — PHerc0125

The reconstruction finds both scans in the acquisition folder and merges them into one slice.
It checks the pair for 3D motion automatically. The `motion_3d` entry in `manifest.json`
records the correction used for each eligible slice. Add `--set motion_3d=false` to
use the previous HA/TA geometry.

```bash
.venv/bin/vc_tomography_reconstruct \
    https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/projections/20250720091415 \
    --cache_dir CACHE/PHerc0125 --out_root OUT/PHerc0125 --tag z04000 \
    --z 4000 4001 --chunk 1 --uint8 --format tiff --device cuda \
    --set 'filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)'
```

The TIFF is written to `OUT/PHerc0125/z04000/`.

## Four-tile mosaic — PHerc0608

Replace `RAW_DATA` with the local directory or S3 listing URL containing the complete
2.396 µm tiles from ESRF BM18 on 2026-12-01. The public PHerc0608p HA scan is a separate acquisition.

`--mosaic` selects the folders ending in `_T0-01`, `_T1-01`, `_T1-02` and `_T1-04` for this scan.
The first run calibrates the tiles together, measures row timing and merges their projections
into one full-width slice using exposure-weighted FBP.

```bash
.venv/bin/vc_tomography_reconstruct RAW_DATA \
    --mosaic mosaic_2.396um_PHerc_0608 \
    --cache_dir CACHE/PHerc0608_mosaic --out_root OUT/PHerc0608_mosaic --tag z06220 \
    --z 6220 6221 --chunk 1 --uint8 --format tiff --device cuda \
    --u8_window -0.044501 0.26513 --set margin=40 \
    --set 'filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)'
```

Open `OUT/PHerc0608_mosaic/z06220/slice_06220_uint8.tif` for the fixed display window.
The float32 data are in `OUT/PHerc0608_mosaic/z06220/slice_06220.tiff`.
For another slice, change `--z` and `--tag`. Keep the same `--cache_dir` to reuse the calibration.
