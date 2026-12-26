"""Opt-in real-data check: a reference_surface reaches GrowPatch's reference losses (#1914).

Usage:
  python check_growpatch_reference_surface.py /path/to/vc_grow_seg_from_seed --output /new/output/directory

Needs network access (public PHerc0211 surface prediction, its normal grids,
streamed with range reads, and one public segment; tens of MB). Grows 10 generations from a seed that lies on the public segment, once
without and once with that segment as reference_surface (min_clearance 4,
clearance_weight 1). gen_reference_ray_loss used to look the candidate up on
the reference with pointTo(..., threshold = FLT_MAX), which returns the local
minimum of the first search from the reference's centre: here every candidate
looked about 700 voxels away, max_distance (250) dropped it, and the reference
changed nothing. With a finite threshold the lookups are kept, but many land
on a wrong part of the sheet, so many vertices stay on the reference.

Checks:
  - both runs exit with status 0 and save a surface;
  - the reference changes the surface, and its clearance moves it away from the
    reference (median distance to the densified reference grows by > 0.5 voxel);
  - at most 5% of the vertices grown with the reference lie within 2 voxels of
    it (main: 64%; a threshold-only fix: 36%).
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.request

import numpy as np
from PIL import Image

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/"
VOLUME = (BUCKET + "representations/predictions/surfaces/"
          "20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr")
REFERENCE = (BUCKET + "segments/20261028201525-crop1711-lines123-v9/mesh/"
             "20261028201525-on-20250821151803-9.362um.tifxyz/")
NORMAL_GRIDS = ("representations/predictions/surfaces/"
                "20250821151803-surface-20260413222639-surface-m7-L0-th0.2.normal-grids")
SEED = ["3515", "3359", "8329"]


def read_xyz(directory):
    xyz = np.stack([np.array(Image.open(directory / f"{axis}.tif"), dtype=np.float64)
                    for axis in "xyz"], axis=-1)
    valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 0] != -1)
    return xyz, valid


def densified(xyz, valid, factor=10):
    """Reference points sampled bilinearly inside every fully valid quad."""
    t = (np.arange(factor) + 0.5) / factor
    u, v = np.meshgrid(t, t, indexing="ij")
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    r, c = np.nonzero(q)
    p00, p10, p01, p11 = (xyz[r, c], xyz[r + 1, c], xyz[r, c + 1], xyz[r + 1, c + 1])
    u = u.reshape(1, -1, 1); v = v.reshape(1, -1, 1)
    pts = ((1 - u) * (1 - v) * p00[:, None] + u * (1 - v) * p10[:, None]
           + (1 - u) * v * p01[:, None] + u * v * p11[:, None])
    return pts.reshape(-1, 3)


def distances(points, reference):
    from scipy.spatial import cKDTree
    return cKDTree(reference).query(points)[0]


def grow(binary, output, name, params):
    params_path = output / f"{name}.json"
    params_path.write_text(json.dumps(params, indent=2) + "\n")
    command = [str(binary.resolve()), "-v", VOLUME, "-t", str(output / name),
               "-p", str(params_path), "--segment-name", name, "-s", *SEED, "--rng-seed", "42"]
    log_path = output / f"{name}.log"
    with log_path.open("w") as log:
        result = subprocess.run(command, timeout=1800, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "OMP_NUM_THREADS": "1",
                                     "VC_NORMAL_GRID_RANGE_READS": "1"})
    assert result.returncode == 0, f"exit status {result.returncode}, see {log_path}"
    xyz, valid = read_xyz(output / name)
    assert valid.sum() > 0, f"no surface saved by {name}"
    return xyz[valid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    reference = args.output / "reference.tifxyz"
    reference.mkdir()
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        urllib.request.urlretrieve(REFERENCE + name, reference / name)

    # Streamed normal grids live at <cache root>/s3/<bucket>/<key> beside their marker.
    grids = (args.output / "cache" / "s3" / "vesuvius-challenge-open-data" / "PHerc0211"
             / NORMAL_GRIDS)
    grids.mkdir(parents=True)
    (grids / "normal-grids-remote.json").write_text(json.dumps(
        {"url": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/"
                + NORMAL_GRIDS}))
    params = {"mode": "seed", "generations": 10, "step_size": 20, "voxelsize": 9.362,
              "min_area_cm": 0.0, "thread_limit": 1, "normal_grid_path": str(grids.resolve())}
    plain = grow(args.binary, args.output, "plain", params)
    with_reference = grow(args.binary, args.output, "with_reference", {
        **params,
        "reference_surface": {"path": str(reference), "penalty_weight": 1.0,
                              "min_clearance": 4.0, "clearance_weight": 1.0}})

    ref_points = densified(*read_xyz(reference))
    d_plain = float(np.median(distances(plain, ref_points)))
    near = distances(with_reference, ref_points) < 2.0
    d_ref = float(np.median(distances(with_reference, ref_points)))
    print(f"median distance to the reference: without {d_plain:.3f}, with {d_ref:.3f} voxels; "
          f"with the reference, {near.mean():.3f} of the vertices lie within 2 voxels of it")
    assert plain.shape != with_reference.shape or not np.array_equal(plain, with_reference), \
        "reference_surface changed nothing"
    assert d_ref > d_plain + 0.5, "the reference's clearance did not move the surface away from it"
    assert near.mean() <= 0.05, "many vertices stay on the reference: wrong reference lookups?"


if __name__ == "__main__":
    main()
