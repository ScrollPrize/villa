"""Find and check a signed axis permutation against two independent spatial regions.

Match only registered, same-resolution CT crops. No image warps or offsets
are fitted. Both regions must independently identify the same unique map.
"""

from __future__ import annotations

from itertools import permutations, product
from dataclasses import dataclass
import numpy as np
from .geometry import Unsupported


@dataclass(frozen=True)
class Alignment:
    order: tuple[int, int, int]
    flips: tuple[bool, bool, bool]
    best: tuple[float, float]
    runner: tuple[float, float]

    def apply(self, source):
        axes = tuple(k for k, v in enumerate(self.flips) if v)
        return np.ascontiguousarray(
            np.flip(np.asarray(source).transpose(self.order), axis=axes)
        )

    def info(self):
        return dict(
            order=list(self.order),
            flips=list(self.flips),
            best=list(self.best),
            runner=list(self.runner),
        )


def trials(volume, points, target):
    """Compare unsigned CT values to a reference. Points are local ZYX."""
    p = np.asarray(points)
    raw = np.asarray(volume)
    if (
        raw.ndim != 3
        or len(set(raw.shape)) != 1
        or raw.dtype.kind != "u"
        or raw.dtype.itemsize not in (1, 2)
        or p.ndim != 2
        or p.shape[0] != 3
        or p.dtype.kind not in "iu"
        or len(target) != p.shape[1]
        or np.any(p >= len(raw))
        or np.any(p < 0)
    ):
        raise ValueError(
            "expected a uint8/uint16 cube and in-bounds integer ZYX sample locations"
        )
    values = np.asarray(target, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("scalar intensity samples required")

    def unit(z):
        z = z.astype(float) - np.mean(z, dtype=float)
        size = np.sqrt(np.sum(z * z))
        return z / size if size > 1.0e-7 else None

    ref = unit(values)
    if ref is None:
        raise Unsupported("constant reference")
    scores = []
    for order in permutations(range(3)):
        data = raw.transpose(order)
        for flips in product((False, True), repeat=3):
            ix = np.where(np.array(flips)[:, None], len(raw) - 1 - p, p)
            q = unit(data[tuple(ix)])
            scores.append(
                (float(np.sum(q * ref)) if q is not None else -1.0, order, flips)
            )
    return sorted(scores, reverse=True)


def align(source, first, second):
    """Require two disjoint reference samples. No tie-breaking with sheet labels."""
    if np.ndim(source) != 3 or len(set(source.shape)) != 1:
        raise ValueError("cubic source required")
    results = [trials(source, *probe) for probe in (first, second)]
    sets = [np.ravel_multi_index(probe[0], source.shape) for probe in (first, second)]
    if any(len(s) < 1024 or len(np.unique(s)) != len(s) for s in sets):
        raise ValueError("provide at least 1024 unique samples in each region")
    if np.intersect1d(*sets, assume_unique=True).size:
        raise ValueError("overlapping samples")
    if any(r[0][0] < 0.70 or r[0][0] - r[1][0] < 0.20 for r in results):
        raise Unsupported("registration is weak or ambiguous")
    if results[0][0][1:] != results[1][0][1:]:
        raise Unsupported("spatial regions disagree")
    return Alignment(
        *results[0][0][1:],
        tuple(r[0][0] for r in results),
        tuple(r[1][0] for r in results),
    )


def points(center, radius=16):
    """Return nonrepeating, cubic unit-voxel samples centered in the destination frame."""
    if type(radius) != int or not 6 <= radius <= 32:
        raise ValueError("block radius")
    loc = np.asarray(center)
    if loc.shape != (3,) or loc.dtype.kind not in "iu":
        raise ValueError("center")
    return (np.indices((2 * radius,) * 3).reshape(3, -1) - radius) + loc[:, None]
