"""Pinned historical challenge volume source. Use only for reproduction."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
from itertools import product
import numcodecs
import numpy as np
from .base import sha
from .surface import tiles

ROOT = "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/"


def keys(lo, hi):
    for key in product(*(range(i // 128, (j - 1) // 128 + 1) for i, j in zip(lo, hi))):
        yield tuple(map(int, key))


class Field:
    def __init__(self, fetch, known=None):
        self.fetch = fetch
        spec = fetch(ROOT + ".zarray", 1000)
        f = json.loads(spec)
        if not (
            f["chunks"] == [128, 128, 128]
            and f["shape"] == [14376, 7888, 8096]
            and f["dtype"] == "|u1"
            and f["compressor"]["id"] == "blosc"
            and f["dimension_separator"] == "/"
            and f["order"] == "C"
        ):
            raise ValueError("different CT level")
        self.receipts = {".zarray": sha(spec)}
        self.data = {}
        self.known = known
        self.bytes = 0

    def obtain(self, key):
        name = "/".join(map(str, key))
        if self.known is not None and name not in self.known:
            raise ValueError("outside locked input set")
        raw = self.fetch(ROOT + name, 4200000)
        digest = sha(raw)
        if self.known is not None and self.known[name] != digest:
            raise ValueError("changed CT input")
        a = np.frombuffer(numcodecs.Blosc().decode(raw), np.uint8).reshape((128,) * 3)
        return key, name, digest, a, len(raw)

    def plan(self, q, n, half=24):
        return set(key for _, lo, hi in tiles(q, n, half) for key in keys(lo, hi))

    def load(self, requested, workers=3):
        new = sorted(requested - set(self.data))
        if len(requested) > 640:
            raise ValueError("large source request, use smaller windows")
        if not (1 <= workers <= 4):
            raise ValueError("workers")
        for key in set(self.data) - requested:
            del self.data[key]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (k, name, digest, a, count) in enumerate(pool.map(self.obtain, new)):
                self.data[k] = a
                self.receipts[name] = digest
                self.bytes += count
                if (i + 1) % 40 == 0 or i + 1 == len(new):
                    print(
                        "reference CT",
                        i + 1,
                        "/",
                        len(new),
                        "total bytes",
                        self.bytes,
                        flush=True,
                    )
        if self.known is not None and self.receipts[".zarray"] != self.known[".zarray"]:
            raise ValueError("metadata drift")

    def __call__(self, lo, hi):
        a = np.empty(tuple(hi - lo), np.uint8)
        for k in keys(lo, hi):
            base = np.asarray(k) * 128
            low = np.maximum(lo, base)
            high = np.minimum(hi, base + 128)
            a[tuple(map(slice, low - lo, high - lo))] = self.data[k][
                tuple(map(slice, low - base, high - base))
            ]
        return a
