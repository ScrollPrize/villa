"""Two synthetic missing islands in a curved sheet. No scroll data required."""

import argparse
from pathlib import Path

import numpy as np

from scrollphase_repair.mesh import save


def make(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    y, x = np.indices((180, 252))
    # Non-planar height and one more, brighter return 25 voxels behind it.
    h = 88 + 4 * np.sin(x / 17) * np.cos((y - 80) / 20) + 0.024 * x
    z = np.arange(192, dtype="f")[:, None, None]
    v = np.maximum(
        218 * np.exp(-0.5 * ((z - h) / 2) ** 2),
        255 * np.exp(-0.5 * ((z - h - 25) / 2.5) ** 2),
    )
    np.save(dest / "surface.npy", np.rint(v).astype("u1"))
    ct = 130 * np.exp(-0.5 * ((z - h) / 3.0) ** 2) + 128 * np.exp(
        -0.5 * ((z - h - 25) / 3.0) ** 2
    )
    ct += 35 + np.random.default_rng(23).normal(0, 4, size=ct.shape)
    np.save(dest / "ct.npy", np.clip(ct, 0, 255).astype("u1"))
    p = np.stack([x, y, h], -1)[8:-8:4, 8:-8:4].astype("f")
    m = dict(scale=[0.25, 0.25], voxel_size_um=8.64, target_volume="simulation")
    save(dest / "truth.tifxyz", p, m)
    p[9:30, 6:27] = -1
    p[8:32, 36:53] = -1
    save(dest / "input.tifxyz", p, m)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output")
    make(cli.parse_args().output)
