"""Sparse native CT sampling with exact readback from unwrapped tifxyz coordinates."""

import ctypes as C
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as nd

from .native import library


@lru_cache(maxsize=1)
def backend():
    d = library()
    i = C.c_int
    p = C.c_void_p
    d.raster.argtypes = [i, i, p, p, p, i, i, C.c_double, p, p]
    d.raster.restype = i
    d.read_sparse.argtypes = [i, i, i, i, p, p, p, i, i, p, p]
    d.read_sparse.restype = i
    return d


def raster(pos, uv, tri, pitch=1.0, size=None):
    pos = np.ascontiguousarray(pos, "d")
    uv = np.ascontiguousarray(uv, "d")
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or uv.shape != (len(pos), 2)
        or not np.all(np.isfinite(pos))
        or not np.all(np.isfinite(uv))
    ):
        raise ValueError("vertices")
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or tri.size == 0
        or int(tri.min()) < 0
        or int(tri.max()) >= len(pos)
    ):
        raise ValueError("faces")
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch")
    tri = np.ascontiguousarray(tri, "i4")
    if size is None:
        hi = uv.max(0) / pitch
        if np.any(hi > 1.0e7):
            raise ValueError("large chart")
        size = tuple(np.floor(hi + 1.0e-8).astype(int)[::-1] + 1)
    h, w = map(int, size)
    if min(h, w) < 1 or h * w > 100_000_000:
        raise ValueError("image size")
    out = np.empty((h, w, 3), "f")
    mask = np.empty((h, w), "u1")
    status = backend().raster(
        len(pos),
        len(tri),
        pos.ctypes.data,
        uv.ctypes.data,
        tri.ctypes.data,
        h,
        w,
        pitch,
        out.ctypes.data,
        mask.ctypes.data,
    )
    if status:
        raise ValueError(f"raster error {status}")
    return out, mask


def coarsen(pos, visible, step=4):
    if not isinstance(step, int) or step < 1 or step > 128:
        raise ValueError("grid step")
    coarse = pos[::step, ::step].copy()
    m = visible[::step, ::step].copy()
    # Reject a part of the export if a hole could fall between four valid corners.
    h, w = m.shape
    support = np.ones((h - 1, w - 1), bool)
    for i in range(step + 1):
        for j in range(step + 1):
            support &= visible[
                i : i + (h - 1) * step : step, j : j + (w - 1) * step : step
            ]
    cells = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    m[:-1, :-1] &= ~(cells & ~support)
    coarse[~m] = -1
    return coarse, m


def read_tif(path):
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    xyz = np.stack([tifffile.imread(p / (k + ".tif")) for k in "xyz"], -1)
    if (
        meta["format"] != "tifxyz"
        or xyz.ndim != 3
        or xyz.dtype != np.float32
        or len(meta["scale"]) != 2
    ):
        raise ValueError("unsupported mesh")
    step = int(round(1.0 / meta["scale"][0]))
    if (
        step < 1
        or step > 128
        or np.max(np.abs(step * np.array(meta["scale"]) - 1)) > 1.0e-7
    ):
        raise ValueError("isotropic integer sampling required")
    invalid = (xyz == -1.0).all(-1)
    if not np.isfinite(xyz).all() or (xyz[~invalid] < 0).any():
        raise ValueError("invalid sentinel")
    return xyz, ~invalid, step


def densify(q, m, step, margin=1.4):
    if q.shape != (*m.shape, 3) or m.ndim != 2 or m.dtype != bool or min(m.shape) < 2:
        raise ValueError("mesh shape")
    if (
        not isinstance(step, int)
        or step < 1
        or step > 128
        or q.size * step**2 > 300000000
    ):
        raise ValueError("pitch")
    sq = step**2 * margin**2
    ex = (np.diff(q, axis=1) ** 2).sum(2) <= sq
    ey = (np.diff(q, axis=0) ** 2).sum(2) <= sq
    ok = (
        m[:-1, :-1]
        & m[1:, :-1]
        & m[:-1, 1:]
        & m[1:, 1:]
        & ex[1:]
        & ex[:-1]
        & ey[:, 1:]
        & ey[:, :-1]
    )
    r, c = np.nonzero(ok)
    if len(r) == 0:
        raise ValueError("empty mesh")
    world = np.full(
        ((m.shape[0] - 1) * step + 1, (m.shape[1] - 1) * step + 1, 3), np.nan, "f"
    )
    for i in range(step + 1):
        f = i / step
        a = q[r, c] * (1 - f) + q[r + 1, c] * f
        b = q[r, c + 1] * (1 - f) + q[r + 1, c + 1] * f
        for j in range(step + 1):
            t = j / step
            world[r * step + i, c * step + j] = a * (1.0 - t) + b * t
    return world


def normals(pos, sigma=1.8):
    if pos.ndim != 3 or pos.shape[2] != 3 or min(pos.shape[:2]) < 3:
        raise ValueError("XYZ field")
    r, c = np.gradient(pos, axis=(0, 1))
    n = np.cross(c, r)
    norm = np.linalg.norm(n, axis=2)
    ok = np.isfinite(norm) & (norm > 0.3)
    n = np.where(ok[..., None], n / np.maximum(0.001, norm[..., None]), 0.0)
    if sigma > 0:
        n = nd.gaussian_filter(n, (sigma, sigma, 0), mode="constant")
    strength = np.linalg.norm(n, axis=2)
    use = ok & (strength > 0.38)
    return np.where(
        use[..., None], n / np.maximum(0.001, strength[..., None]), np.nan
    ).astype("f")


def sparse(shape, b, blocks, xyz, norm, radius=12):
    x, n = [np.ascontiguousarray(t, "f") for t in (xyz, norm)]
    if x.ndim != 3 or x.shape[-1] != 3 or n.shape != x.shape:
        raise ValueError("dense XYZ and normal fields required")
    if (
        not 0 <= radius <= 256
        or not isinstance(radius, int)
        or not isinstance(b, int)
        or not 1 <= b <= 512
    ):
        raise ValueError("block dimensions")
    if len(shape) != 3 or min(shape) < 1 or max(shape) > 1000000:
        raise ValueError("shape")
    dims = tuple((int(q) + b - 1) // b for q in shape)
    if np.prod(dims) > 100000000:
        raise ValueError("large block table")
    table = np.zeros(dims, np.uintp)
    keep = []
    for k, data in blocks.items():
        if len(k) != 3 or any(not 0 <= j < s for j, s in zip(k, dims)):
            raise ValueError("chunk address")
        a = np.asarray(data)
        if a.shape != (b, b, b) or a.dtype != np.uint8 or not a.flags.c_contiguous:
            raise ValueError("chunk shape or type")
        keep.append(a)
        table[k] = a.ctypes.data
    h, w = x.shape[:2]
    if h * w < 1 or h * w > 100000000 or (2 * radius + 1) * h * w > 3000000000:
        raise ValueError("ray array size")
    out = np.empty((radius * 2 + 1, h, w), "u1")
    status = np.empty((h, w), "u1")
    code = backend().read_sparse(
        *map(int, shape),
        b,
        table.ctypes.data,
        x.ctypes.data,
        n.ctypes.data,
        h * w,
        radius,
        out.ctypes.data,
        status.ctypes.data,
    )
    if code:
        raise ValueError("native sampling error " + str(code))
    return out, status
