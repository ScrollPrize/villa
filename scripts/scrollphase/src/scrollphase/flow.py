"""Integer cuts for binary subset moves, using the adjacent C++ implementation."""

from __future__ import annotations

import ctypes as C
import importlib.machinery
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(1)
def backend():
    base = Path(__file__).resolve().parent
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = base / ("_discharge" + suffix)
        if path.is_file():
            fn = C.CDLL(str(path)).sp_minimum
            fn.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 7 + [C.c_int, C.c_void_p]
            fn.restype = C.c_int
            return fn
    return None


def cut(delta, same, hard, inf, *, largest=False, closure=False):
    d = np.ascontiguousarray(delta, np.int64).ravel()
    n = d.size
    if n == 0 or n >= 2**31:
        raise ValueError("invalid vertex count")
    fn = backend()
    if fn is None:
        raise RuntimeError("Build the bundled C++ backend with pip install .")
    parts = [(a, b, c, c) for a, b, c in same if len(a)]
    for a, b in hard:
        if len(a):
            parts.append(
                (a, b, np.full(len(a), inf, np.int64), np.zeros(len(a), np.int64))
            )
    for a, b, u, v in parts:
        if not all(t.ndim == 1 and t.size == a.size for t in (a, b, u, v)):
            raise ValueError("edge dimensions")
        if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= n:
            raise ValueError("edge range")
    m = sum(len(q[0]) for q in parts)
    if m > 10**9:
        raise ValueError("too many arcs")
    arrays = [
        np.ascontiguousarray(
            np.concatenate([t[k] for t in parts]) if parts else [], kind
        )
        for k, kind in enumerate((np.int32, np.int32, np.int64, np.int64))
    ]
    sel = np.empty(n, np.uint8)
    opt = np.empty(1, np.int64)
    flags = np.zeros(max(1, m), np.uint8) if closure else None
    r = fn(
        n,
        m,
        *(v.ctypes.data for v in (d, *arrays, sel, opt)),
        int(largest),
        flags.ctypes.data if closure else None,
    )
    if r:
        raise RuntimeError(f"native minimum cut failed with code {r}")
    if closure:
        if opt[0] != 0:
            raise ValueError("endpoints are not both optimal")
        x, y = arrays[:2]
        a = (flags[:m] & 1) > 0
        b = (flags[:m] & 2) > 0
        return np.concatenate((x[a], y[b])), np.concatenate((y[a], x[b]))
    return int(opt[0]), sel.view(bool)
