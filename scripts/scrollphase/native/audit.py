"""Verify generation-1 anchor retention after a VC3D continuation. Never edits a mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


def xyz(path):
    a = np.stack([tifffile.imread(path / (k + ".tif")) for k in "xyz"], axis=-1)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite floating-point XYZ channels")
    return a


def tracked(path):
    p = xyz(path)
    g = tifffile.imread(path / "generations.tif")
    if g.shape != p.shape[:2] or g.dtype.kind not in "iu" or (g < 0).any():
        raise ValueError("generation map")
    if not np.array_equal(g > 0, ~(p == -1).all(-1)):
        raise ValueError("occupied cells")
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("format") != "tifxyz" or not np.array_equal(
        np.array(meta.get("scale"), dtype="f"), np.full(2, 0.05, dtype="f")
    ):
        raise ValueError("expected native 20-voxel grid")
    return p, g, meta


def measure(a, b, force=False):
    x, g, _ = a
    y, h, meta = b
    if g.max() != 1 or int((g == 1).sum()) == 0:
        raise ValueError("input must use generation one")
    i, j = np.where(g == 1)
    dx, dy = meta["grid_offset"]
    if (
        type(dx) != int
        or type(dy) != int
        or min(dx, dy) < 0
        or dx + x.shape[1] > y.shape[1]
        or dy + x.shape[0] > y.shape[0]
    ):
        raise ValueError("offset does not map the seed to the output")
    ok = np.zeros(h.shape, bool)
    ok[i + dy, j + dx] = True
    if not np.array_equal(h == 1, ok):
        raise ValueError("generation-1 identity changed")
    before = x[i, j]
    # The pinned tool imports points as float32. Record any source precision lost in that conversion.
    feed = before.astype("<f4")
    z = y[i + dy, j + dx]
    if z.dtype.kind != "f" or z.dtype.itemsize != 4:
        raise ValueError("expected float32 output")
    d = np.linalg.norm(z.astype(float) - feed.astype(float), axis=-1)
    raw = np.linalg.norm(z.astype(float) - before.astype(float), axis=-1)
    unseen = np.linalg.norm(feed.astype(float) - before.astype(float), axis=-1)
    same = np.all(z.astype("<f4").view("<u4") == feed.view("<u4"), axis=1)
    s = {
        "n": len(d),
        "exact": int((d == 0).sum()),
        "bit_exact": int(same.sum()),
        "exact_at_input_precision": int((raw == 0).sum()),
        "rounded_on_import": int((unseen > 0).sum()),
        "rounding_max": float(unseen.max()),
        "over8": int((d > 8).sum()),
        "maximum": float(d.max()),
        "mean": float(d.mean()),
        "offset": [dx, dy],
        "reported_fixed": meta.get("resume_points_fixed"),
    }
    if force and (not same.all() or s["reported_fixed"] != len(d)):
        raise ValueError("anchor contract violation")
    return s, zip(i, j, i + dy, j + dx, *before.T, *z.T, raw, d, same)


def compare(seed, output, force=False):
    return measure(tracked(seed), tracked(output), force)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("seed", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--require-lock", action="store_true")
    args = c.parse_args()
    print(json.dumps(compare(args.seed, args.output, args.require_lock)[0], indent=2))
