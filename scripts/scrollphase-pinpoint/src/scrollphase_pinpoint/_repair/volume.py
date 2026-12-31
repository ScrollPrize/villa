"""Bounded reads of local Zarr v2 and NumPy volumes, in ZYX order.

No network access. A block missing outside a tilted patch is permitted only
when none of the measured samples requires it for interpolation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(a):
    return sha(np.ascontiguousarray(a).view("u1"))


def triple(x):
    if (
        not isinstance(x, (list, tuple))
        or len(x) != 3
        or not all(type(i) == int and 0 < i < 2**31 for i in x)
    ):
        raise ValueError("expected positive sizes in ZYX order")
    return tuple(x)


def segment(start, end):
    return tuple(slice(int(x), int(y)) for x, y in zip(start, end))


class Volume:
    """Any local volume matching the M7 or CT geometry of the tifxyz input."""

    def __init__(self, path):
        self.path = Path(path)
        self.reads = {}
        self.npy = None
        self.codec = None
        if self.path.is_file() and self.path.suffix == ".npy":
            a = np.load(self.path, mmap_mode="r", allow_pickle=False)
            self.shape = triple(a.shape)
            if a.dtype != np.uint8:
                raise ValueError("expected uint8 NPY")
            self.npy = a
            self.header = {"shape": list(self.shape), "format": "NPY"}
            return
        p = self.path / ".zarray"
        if not p.is_file() or p.stat().st_size > 2**20:
            raise ValueError("point to the local level-0 Zarr array or an NPY")
        h = json.loads(p.read_bytes())
        if (
            not isinstance(h, dict)
            or h.get("zarr_format") != 2
            or h.get("order") != "C"
            or h.get("dtype") not in ("|u1", "u1", "<u1")
            or h.get("filters")
        ):
            raise ValueError("expected C-order Zarr v2 uint8 without filters")
        self.shape = triple(h.get("shape"))
        self.chunks = triple(h.get("chunks"))
        self.sep = h.get("dimension_separator", ".")
        if self.sep not in (".", "/") or math.prod(self.chunks) > 256**3:
            raise ValueError("unsupported chunk layout")
        c = h.get("compressor")
        if c is not None:
            if not isinstance(c, dict) or c.get("id") not in (
                "blosc",
                "zstd",
                "zlib",
                "gzip",
                "lz4",
            ):
                raise ValueError("unsupported codec")
            import numcodecs

            self.codec = numcodecs.get_codec(c)
        self.header = dict(
            format="Zarr v2", shape=list(self.shape), metadata=sha(p.read_bytes())
        )

    def chunk(self, key):
        p = self.path / key
        if not p.is_file():
            return None
        if p.stat().st_size > 2 * math.prod(self.chunks) + 65536:
            raise ValueError("oversized chunk " + key)
        b = p.read_bytes()
        check = sha(b)
        if self.reads.setdefault(key, check) != check:
            raise ValueError("chunk changed " + key)
        raw = self.codec.decode(b) if self.codec is not None else b
        a = np.frombuffer(raw, np.uint8)
        if a.size != math.prod(self.chunks):
            raise ValueError("chunk size " + key)
        return a.reshape(self.chunks)

    def read(self, low, high):
        shape = high - low
        if (
            np.any(shape <= 0)
            or np.any(low < 0)
            or np.any(high > self.shape)
            or math.prod(map(int, shape)) > 512**3
        ):
            raise ValueError("voxel request out of bounds or too large")
        if self.npy is not None:
            crop = self.npy[segment(low, high)].copy(order="C")
            key = ":".join(map(str, [*low, *high]))
            h = digest(crop)
            if self.reads.setdefault(key, h) != h:
                raise ValueError("array changed")
            return crop, None
        out = np.empty(shape, "u1")
        support = None
        start = low // self.chunks
        stop = (high - 1) // self.chunks + 1
        if math.prod(map(int, stop - start)) > 8192:
            raise ValueError("too many chunks in local sample")
        for idx in itertools.product(*(range(x, y) for x, y in zip(start, stop))):
            origin = np.array(idx) * self.chunks
            a = np.maximum(origin, low)
            b = np.minimum(origin + self.chunks, high)
            dest = segment(a - low, b - low)
            val = self.chunk(self.sep.join(map(str, idx)))
            if val is None:
                if support is None:
                    support = np.ones(shape, "u1")
                support[dest] = 0
                out[dest] = 0
            else:
                out[dest] = val[segment(a - origin, b - origin)]
        return out, support

    def planes(self, xyz, normal, offsets):
        q = np.asarray(xyz, "d")
        n = np.asarray(normal, "d")
        t = np.asarray(offsets, "d")
        if (
            q.shape != n.shape
            or q.ndim != 3
            or q.shape[-1] != 3
            or t.ndim != 1
            or not t.size
            or q.size * t.size > 24_000_000
        ):
            raise ValueError("bad ray request")
        if (
            not np.isfinite(q).all()
            or not np.isfinite(n).all()
            or not np.isfinite(t).all()
        ):
            raise ValueError("invalid ray")
        endpoints = np.stack([q + n * t.min(), q + n * t.max()]).reshape(-1, 3)
        if np.any(endpoints < 0) or np.any(endpoints >= np.array(self.shape[::-1]) - 1):
            raise ValueError("ray outside volume")
        low = np.floor(endpoints.min(0)).astype(int)[::-1]
        high = np.floor(endpoints.max(0)).astype(int)[::-1] + 2
        image, mask = self.read(low, high)
        points = (q - low[::-1])[..., None, :] + n[..., None, :] * t[..., None]
        ix = np.moveaxis(points[..., ::-1], -1, 0)
        if mask is not None:
            w = map_coordinates(mask, ix, order=1, mode="constant", output="d")
            if np.min(w) < 1.0 - 1e-10:
                raise ValueError("a required volume chunk is missing")
        return map_coordinates(image, ix, order=1, mode="nearest", output="f")

    def sample(self, q, n, radius):
        return self.planes(q, n, np.arange(-radius, radius + 1)) / 255
