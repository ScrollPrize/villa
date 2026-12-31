"""Sampling in 0.2.0. The original research sampler remains frozen in surface.py."""

import numpy as np
from scipy import ndimage as nd
from .surface import tiles


def snap_roundoff(points, dims):
    """A tile chosen in world coordinates may have a tiny negative local coordinate."""
    upper = np.asarray(dims, dtype=float) - 1
    if (
        not np.isfinite(points).all()
        or np.any(points < -1e-9)
        or np.any(points > upper + 1e-9)
    ):
        raise ValueError("interpolation outside scan")
    return np.clip(points, 0.0, upper)


def sample(q, normals, source):
    d = np.arange(-24, 25)
    out = np.empty((*q.shape[:2], 49), np.float32)
    for sl, low, high in tiles(q, normals, 24):
        ct = source(low, high)
        if ct.shape != tuple(high - low) or ct.dtype != np.uint8:
            raise ValueError("need uint8 voxel box")
        coords = (q[sl][..., None, ::-1] - low) + normals[sl][..., None, ::-1] * d[
            :, None
        ]
        coords = snap_roundoff(coords, ct.shape)
        out[sl] = nd.map_coordinates(
            ct,
            coords.transpose(3, 0, 1, 2),
            order=1,
            prefilter=False,
            mode="constant",
            cval=-1,
            output=np.float32,
        )
        if out[sl].min() < 0:
            raise ValueError("interpolation outside scan")
    return out
