"""Assign supported voxels to anisotropic nearest measured centers."""

import ctypes as C
from functools import lru_cache

import numpy as np

from .native import library


@lru_cache()
def kernel():
    f = library().nearest_level
    f.argtypes = (
        [C.c_int] * 4 + [C.c_void_p] * 3 + [C.c_int, C.c_float, C.c_void_p, C.c_void_p]
    )
    f.restype = C.c_int
    return f


def spread(shape, v, a, radius=8, k=1.3):
    if (
        len(shape) != 3
        or not all(isinstance(j, (int, np.integer)) and 1 <= j <= 100000 for j in shape)
        or np.prod(shape, dtype=np.int64) > 512**3
    ):
        raise ValueError("volume size")
    if (
        not isinstance(radius, int)
        or not 1 <= radius <= 100
        or not np.isfinite(k)
        or not 0 <= k <= 400
    ):
        raise ValueError("invalid search")
    n = np.empty(shape, "f")
    ind = np.empty(shape, "i4")
    d = 4.0 - 2.0 * (a.conf + v.coherence)
    args = [
        np.ascontiguousarray(x, "f") for x in (v.points, v.normal, np.maximum(0.0, d))
    ]
    if (
        args[0].shape != args[1].shape
        or args[0].shape != (a.size, 3)
        or args[2].shape != (a.size,)
    ):
        raise ValueError("dimensions")
    status = kernel()(
        *shape,
        a.size,
        *(x.ctypes.data for x in args),
        radius,
        k,
        n.ctypes.data,
        ind.ctypes.data,
    )
    if status:
        raise ValueError(status)
    return ind, n
