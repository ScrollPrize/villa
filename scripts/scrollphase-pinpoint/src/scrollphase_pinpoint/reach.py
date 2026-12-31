"""Measure every permitted half-voxel adjustment against the local scan.

A ceiling on measured support is a warning about this family of edits. Weak
signal can also mean a faint sheet, a real break or an inappropriate threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd

from ._repair.volume import digest
from .model import RANGE

STEPS = np.arange(-2 * RANGE, 2 * RANGE + 1, dtype="d") / 2


@dataclass
class Envelope:
    threshold: float
    ij: tuple
    minimum: np.ndarray
    maximum: np.ndarray
    blocked: np.ndarray
    weak: np.ndarray
    levels: np.ndarray
    count: list
    possible: np.ndarray
    largest: int
    center: np.ndarray
    missing: np.ndarray

    def summary(self):
        return dict(
            cutoff=self.threshold,
            weak=int(self.weak.sum()),
            unreachable=int(self.blocked.sum()),
            largest=self.largest,
            excluded=int(self.missing.sum()),
            observed=int(self.possible.size),
            index=list(self.ij),
            levels=digest(self.levels),
            mask=digest(self.blocked),
            counts=self.count,
        )


def half_step(t):
    if (
        type(t) not in (float, int)
        or not np.isfinite(t)
        or abs(t) > RANGE
        or 2 * t != round(2 * t)
    ):
        raise ValueError("choose a half-voxel increment in the displayed range")
    return int(2 * (RANGE + t))


def measured(plan, ct, anchor=None, threshold=None):
    """Score the exported float32 XYZ, for all 97 selectable movements.

    A single read covers the hull of both extreme offsets. Unsupported samples
    inside the selection raise. No sparse fill is treated as measured intensity.
    """
    pin = plan.pin if anchor is None else anchor
    kernel = plan.influence(pin)
    direction = plan.rays * kernel[..., None]
    m = plan.mask
    q = plan.base.astype("d")
    # Invariant collar profiles set a common, auditable display threshold.
    border = ~m & nd.binary_dilation(m, iterations=2)
    edge = q[border].reshape(-1, 1, 3)
    rays = plan.rays[border].reshape(-1, 1, 3)
    calibration = ct.planes(edge, rays, np.arange(-12, 13))
    lo, hi = np.percentile(calibration, [10, 90])
    if threshold is None:
        if hi - lo < 5:
            raise ValueError("insufficient collar contrast for a support warning")
        threshold = float(lo + 0.27 * (hi - lo))
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold < 0 or threshold > 255:
        raise ValueError("CT threshold must lie between 0 and 255")
    aa = (q - RANGE * abs(direction)).astype("f")
    bb = (q + RANGE * abs(direction)).astype("f")
    low = np.floor(aa.min((0, 1))).astype(int)[::-1]
    high = np.floor(bb.max((0, 1))).astype(int)[::-1] + 2
    data, support = ct.read(low, high)
    levels = np.empty((len(STEPS), *m.shape), dtype="f")
    for j, step in enumerate(STEPS):
        # Compute with the same operation order as Plan.apply.
        t = (q + plan.rays * (kernel * step)[..., None]).astype("f")
        ids = np.moveaxis(t[..., ::-1].astype("d") - low, -1, 0)
        if support is not None:
            w = nd.map_coordinates(support, ids, order=1, output="d")
            if np.min(w) < 1 - 1e-10:
                raise ValueError("an allowed edit needs a missing CT chunk")
        nd.map_coordinates(data, ids, order=1, output=levels[j])
    weak = (levels[half_step(0)] < threshold) & m
    peak = levels.max(0)
    blocked = (peak < threshold) & m
    groups, count = nd.label(blocked, np.ones((3, 3), bool))
    largest = int(np.bincount(groups.ravel())[1:].max()) if count else 0
    masks = (levels < threshold) & m
    return Envelope(
        threshold,
        tuple(map(int, pin)),
        levels.min(0),
        peak,
        blocked,
        weak,
        levels,
        masks.sum((1, 2)).tolist(),
        peak[m],
        largest,
        levels[:, pin[0], pin[1]],
        np.zeros_like(m),
    )
