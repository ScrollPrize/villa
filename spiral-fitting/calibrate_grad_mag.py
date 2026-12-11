"""Measure dense_grad_mag_factor for a scroll: how many windings Lasagna grad_mag puts between neighbouring sheets.

The grad_mag spacing loss (dense_spacing_mode "grad_mag") reads Lasagna grad_mag as a winding density. On the scrolls
checked it reads about 1.4 windings between neighbouring sheets of the surface prediction where there is one, which
pulls a fit toward windings that are too tight. This walks outwards from the umbilicus at every angle on a few
slices, finds the centres of neighbouring predicted sheets, and integrates grad_mag between each neighbouring pair,
counting only its component along the line (|normal . line| with the Lasagna normals), decoded as the loss decodes
it. A correct density gives 1 per pair. It prints the median per slice and the factor that makes it 1:

    .venv/bin/python calibrate_grad_mag.py \\
        --predictions /path/to/surface-prediction.zarr/0 --umbilicus /path/to/dataset/umbilicus.json \\
        --z 10150 10400 10650 --lasagna-scale 4 \\
        --grad-mag .../X_grad_mag.ome.zarr/4 --nx .../X_nx.ome.zarr/4 --ny .../X_ny.ome.zarr/4

prints e.g. {"dense_grad_mag_factor": 0.176}. Coordinates are the fit's voxels: give --prediction-scale when the
prediction is not on the fit's grid, --umbilicus-scale when the umbilicus is not, and --lasagna-scale as the dataset's
lasagna_scale (fit voxels per Lasagna voxel of the arrays given). Arrays may be local paths, http(s) or s3:// URLs.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from extract_surface_tracks import open_predictions
from umbilicus import json_umbilicus_z_to_yx


def sheet_centres(line):
    """Centres (in samples) of the runs of True in a boolean line."""
    edges = np.diff(np.concatenate([[0], line.astype(np.int8), [0]]))
    return (np.flatnonzero(edges == 1) + np.flatnonzero(edges == -1) - 1) / 2


def windings_between_sheets(sheet_mask, mask_scale, grad_mag, nx, ny, lasagna_scale, centre_yx, decode,
                            angles=360):
    """grad_mag windings (along each radial line) between every neighbouring pair of sheet centres.

    sheet_mask is a 2-D plane of the binarized prediction (mask_scale fit voxels per pixel); grad_mag, nx, ny are
    2-D uint8 planes of the Lasagna arrays (lasagna_scale fit voxels per pixel); centre_yx is in fit voxels; decode
    converts stored grad_mag to windings per fit voxel. Pairs whose path leaves the valid fields are skipped."""
    reach = np.hypot(*np.array(sheet_mask.shape, dtype=float) * mask_scale)
    radius = np.arange(0.0, reach, 1.0)
    pairs = []
    for angle in np.arange(angles) * (2 * np.pi / angles):
        y = centre_yx[0] + radius * np.sin(angle)
        x = centre_yx[1] + radius * np.cos(angle)
        my, mx = np.rint(y / mask_scale).astype(np.int64), np.rint(x / mask_scale).astype(np.int64)
        inside = (my >= 0) & (my < sheet_mask.shape[0]) & (mx >= 0) & (mx < sheet_mask.shape[1])
        line = np.zeros(len(radius), dtype=bool)
        line[inside] = sheet_mask[my[inside], mx[inside]]
        centres = sheet_centres(line)
        if len(centres) < 2:
            continue
        ly, lx = np.rint(y / lasagna_scale).astype(np.int64), np.rint(x / lasagna_scale).astype(np.int64)
        lin = (ly >= 0) & (ly < grad_mag.shape[0]) & (lx >= 0) & (lx < grad_mag.shape[1])
        g = np.zeros(len(radius))
        nxu = np.zeros(len(radius))
        nyu = np.zeros(len(radius))
        g[lin], nxu[lin], nyu[lin] = grad_mag[ly[lin], lx[lin]], nx[ly[lin], lx[lin]], ny[ly[lin], lx[lin]]
        n_x, n_y = (nxu - 128.0) / 127.0, (nyu - 128.0) / 127.0
        n_z = np.sqrt(np.clip(1.0 - n_x ** 2 - n_y ** 2, 0.0, None))
        along = np.abs(n_y * np.sin(angle) + n_x * np.cos(angle)) / (np.sqrt(n_x ** 2 + n_y ** 2 + n_z ** 2) + 1e-9)
        valid = (g > 0) & ((nxu > 0) | (nyu > 0))
        crossed = np.concatenate([[0.0], np.cumsum(g * decode * along)])
        invalid = np.concatenate([[0], np.cumsum(~valid)])
        for r0, r1 in zip(centres[:-1], centres[1:]):
            i0, i1 = int(round(r0)), int(round(r1))
            if i1 > i0 and invalid[i1] == invalid[i0]:
                pairs.append(crossed[i1] - crossed[i0])
    return np.asarray(pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", required=True, help="binarized surface-prediction zarr array")
    parser.add_argument("--prediction-scale", type=float, default=1.0, help="fit voxels per prediction voxel")
    parser.add_argument("--umbilicus", required=True, help="the fit's umbilicus.json")
    parser.add_argument("--umbilicus-scale", type=float, default=1.0,
                        help="fit voxels per umbilicus.json unit: umbilicus.coordinate_scale / 2^fit_volume_level")
    parser.add_argument("--z", type=int, nargs="+", required=True, help="slices to read, in the fit's voxels")
    parser.add_argument("--grad-mag", required=True, help="Lasagna grad_mag zarr array (the level the fit reads)")
    parser.add_argument("--nx", required=True, help="Lasagna nx zarr array, same level")
    parser.add_argument("--ny", required=True, help="Lasagna ny zarr array, same level")
    parser.add_argument("--lasagna-scale", type=float, required=True, help="the dataset's lasagna_scale")
    parser.add_argument("--factor", type=float, default=0.25, help="dense_grad_mag_factor now in use (default 0.25)")
    parser.add_argument("--encode-scale", type=float, default=1000.0, help="dense_grad_mag_encode_scale")
    parser.add_argument("--angles", type=int, default=360)
    args = parser.parse_args(argv)

    predictions = open_predictions(args.predictions)
    fields = [open_predictions(path) for path in (args.grad_mag, args.nx, args.ny)]
    z_to_yx = json_umbilicus_z_to_yx(args.umbilicus, coordinate_scale=args.umbilicus_scale)
    decode = args.factor / args.encode_scale * args.lasagna_scale
    medians = []
    for z in args.z:
        sheet_mask = np.asarray(predictions[int(round(z / args.prediction_scale))]) > 0
        grad_mag, nx, ny = (np.asarray(f[int(round(z / args.lasagna_scale))]) for f in fields)
        pairs = windings_between_sheets(sheet_mask, args.prediction_scale, grad_mag, nx, ny, args.lasagna_scale,
                                        np.asarray(z_to_yx(z), dtype=np.float64), decode, args.angles)
        if len(pairs) == 0:
            print(f"z {z}: no neighbouring sheets with valid grad_mag, skipped")
            continue
        medians.append(float(np.median(pairs)))
        print(f"z {z}: {len(pairs)} sheet pairs, grad_mag windings per pair median {medians[-1]:.2f} "
              f"(25th-75th percentile {np.percentile(pairs, 25):.2f}-{np.percentile(pairs, 75):.2f})")
    if not medians:
        parser.error("no slice had neighbouring predicted sheets inside the Lasagna fields")
    print(json.dumps({"dense_grad_mag_factor": round(args.factor / float(np.median(medians)), 4)}))


if __name__ == "__main__":
    main()
