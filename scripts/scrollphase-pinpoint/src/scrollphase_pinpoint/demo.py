"""Deterministic synthetic fibrous sheet and a continuous bridge into a gap."""

from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from ._repair import mesh
from .case import inspect_case


def make(folder, review=True):
    dest = Path(folder)
    dest.mkdir(parents=True)
    shape = (190, 192, 156)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    rng = np.random.default_rng(613)

    def face(x, z):
        return (
            89
            + 4 * np.sin(x / 28)
            + 0.05 * z
            + 2 * np.cos(z / 24)
            + 7 * np.exp(-((x - 74) ** 2 + (z - 85) ** 2) / 850)
        )

    h = face(x, z)
    dz = y - h
    neighbor = dz - 23 - 3 * np.sin(z / 23)
    a = np.exp(-np.square(dz / 3))
    b = np.exp(-np.square(neighbor / 3))
    m7 = 154 * a + 237 * b
    m7 *= 1 - 0.92 * np.exp(-((x - 74) ** 2 + (z - 85) ** 2) / 960)
    fibers = nd.gaussian_filter(rng.normal(size=(shape[0], 1, shape[2])), (12, 0, 0.55))
    fibers /= np.std(fibers)
    cross = nd.gaussian_filter(rng.normal(size=(shape[0], 1, shape[2])), (0.55, 0, 11))
    cross /= np.std(cross)
    ct = 42 + (96 + 21 * fibers + 12 * cross) * np.exp(-np.square((dz - 0.3) / 4.2))
    ct = ct + (89 + 13 * cross) * b + rng.normal(scale=5, size=shape)
    np.save(dest / "ct.npy", np.clip(np.rint(ct), 0, 255).astype("u1"))
    np.save(dest / "m7.npy", np.clip(np.rint(m7), 0, 255).astype("u1"))
    zz, xx = np.meshgrid(np.arange(20, 172, 4), np.arange(20, 140, 4), indexing="ij")
    yy = face(xx, zz)
    ref = np.stack([xx, yy, zz], -1).astype("f")
    meta = dict(scale=[0.25, 0.25], voxel_size_um=8.64, target_volume="simulation")
    mesh.save(dest / "target.tifxyz", ref, meta)
    original = ref.copy()
    v, u = np.indices(original.shape[:2])
    wrong = np.clip(1 - ((v - 19) / 12) ** 2 - ((u - 15) / 9) ** 2, 0, 1)
    original[..., 1] += np.float32(15 * wrong**2)
    mesh.save(dest / "synthetic-bridge.tifxyz", original, meta)
    if review:
        return inspect_case(
            dest / "synthetic-bridge.tifxyz",
            dest / "m7.npy",
            dest / "ct.npy",
            dest / "session",
            [7, 5, 24, 20],
        )
    return dest
