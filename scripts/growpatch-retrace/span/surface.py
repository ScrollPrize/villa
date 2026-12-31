"""Build a fine chart solely from sparse Cartesian points and measured CT."""

from __future__ import annotations
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy import ndimage as nd


def interpolate(sparse, scale):
    a = np.asarray(sparse, float)
    if not (
        a.ndim == 3
        and a.shape[-1] == 3
        and 4 <= min(a.shape[:2])
        and np.isfinite(a).all()
        and (a >= 0).all()
        and (a <= 2**18).all()
    ):
        raise ValueError("complete nonnegative sparse XYZ grid required, at least 4x4")
    if (
        type(scale) != int
        or not 2 <= scale <= 96
        or (a.shape[0] - 1) * (a.shape[1] - 1) * scale**2 > 4_000_000
    ):
        raise ValueError("resampling factor or area")
    row, col = map(np.arange, a.shape[:2])
    y, x = [np.arange((i - 1) * scale + 1) / scale for i in a.shape[:2]]
    spl = [RectBivariateSpline(row, col, a[..., j], kx=3, ky=3, s=0) for j in range(3)]

    def field(dy, dx):
        return np.stack([f(y, x, dx=dy, dy=dx) for f in spl], -1)

    q = field(0, 0)
    u, v = field(0, 1) / scale, field(1, 0) / scale
    normals = np.cross(u, v)
    lengths = np.linalg.norm(normals, axis=-1)
    if np.any(lengths < 0.15) or np.max(lengths) > 90:
        raise ValueError("singular or stretched sparse grid")
    normals /= lengths[..., None]
    if any(
        np.min(
            np.sum(
                np.take(normals, range(1, n), axis=d)
                * np.take(normals, range(n - 1), axis=d),
                axis=-1,
            )
        )
        <= 0
        for d, n in enumerate(normals.shape[:2])
    ):
        raise ValueError("flipped normals")
    if not np.allclose(q[::scale, ::scale], a, atol=1.0e-7, rtol=0):
        raise ValueError("anchor drift")
    q[::scale, ::scale] = a
    return q, normals


def tiles(q, normals, half, tile=32):
    """Enumerate the sampling volume required by every ray in a tile."""
    for i in range(0, q.shape[0], tile):
        for j in range(0, q.shape[1], tile):
            sl = np.s_[i : i + tile, j : j + tile]
            shift = abs(normals[sl] * half)
            low = np.floor((q[sl] - shift).min((0, 1))[::-1]).astype(int)
            high = np.floor((q[sl] + shift).max((0, 1))[::-1]).astype(int) + 2
            if (low < 0).any() or np.prod(high - low) > 128**3 * 3:
                raise ValueError("sampling box")
            yield sl, low, high


def sample(q, normals, source, half=24):
    """The callback must support the entire 3D box, including a trilinear halo."""
    if type(half) != int or not 6 <= half <= 48:
        raise ValueError("depth")
    d = np.arange(-half, half + 1)
    out = np.empty((*q.shape[:2], len(d)), np.float32)
    for sl, low, high in tiles(q, normals, half):
        ct = source(low, high)
        if ct.shape != tuple(high - low) or ct.dtype != np.uint8:
            raise ValueError("need uint8 voxel box")
        coords = (q[sl][..., None, ::-1] - low) + normals[sl][..., None, ::-1] * d[
            :, None
        ]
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
