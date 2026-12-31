"""Synthetic tifxyz fixtures for the SheetKeeper tests (real format)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def make_sheet(path, H=30, W=40, gap_cols=None, z0=3000.0):
    """A smooth single sheet, optionally with an invalid stripe gap.

    Returns (dir_path, xyz, valid). Grid step 20 voxels, voxel 2.4 µm.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rows, cols = np.mgrid[0:H, 0:W]
    x = 1000.0 + cols * 20.0
    y = 2000.0 + rows * 20.0
    z = z0 + 30.0 * np.sin(cols / 10.0) + 10.0 * np.cos(rows / 7.0)
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    valid = np.ones((H, W), bool)
    if gap_cols is not None:
        c0, c1 = gap_cols
        xyz[:, c0:c1] = -1.0
        valid[:, c0:c1] = False
    for k, name in enumerate(("x.tif", "y.tif", "z.tif")):
        Image.fromarray(xyz[..., k]).save(path / name)
    (path / "meta.json").write_text(json.dumps(
        {"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05],
         "voxel_size_um": 2.4, "uuid": "synthetic-test"}))
    return path, xyz, valid
