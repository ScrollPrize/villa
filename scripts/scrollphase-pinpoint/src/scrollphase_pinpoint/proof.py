"""Conservative support bounds for any one-point edit of a fixed proposal.

The half-lines can require mutually incompatible signs. We prove impossibility
only when the trilinear CT value is uniformly below the chosen cutoff. This is
a statement about an editing rule and a numerical threshold, not papyrus truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd

from ._repair.volume import digest
from .model import RANGE, Plan


@dataclass
class Bound:
    ceiling_minus: np.ndarray
    ceiling_plus: np.ndarray
    impossible: np.ndarray
    needs_minus: np.ndarray
    needs_plus: np.ndarray
    threshold: float

    @property
    def minimum(self):
        return int(
            self.impossible.sum() + min(self.needs_minus.sum(), self.needs_plus.sum())
        )

    def summary(self):
        groups, n = nd.label(self.impossible, np.ones((3, 3), bool))
        return dict(
            cutoff=self.threshold,
            neither=int(self.impossible.sum()),
            must_decrease=int(self.needs_minus.sum()),
            must_increase=int(self.needs_plus.sum()),
            min_unresolved=self.minimum,
            largest=int(np.bincount(groups.ravel())[1:].max()) if n else 0,
            negative=digest(self.ceiling_minus),
            positive=digest(self.ceiling_plus),
            blocked=digest(self.impossible),
        )


def ceilings(p: Plan, ct):
    """Upper bounds over both closed half-rays, including any choice of pin.

    Over each 1/2-voxel interval each XYZ component is monotone. Rounding to
    float32 is monotone too. The integer support of trilinear interpolation
    therefore lies in the rectangular box from floor(min) to floor(max)+1.
    The maximum over its measured voxel centers is a conservative upper bound.
    The maximum-filter uses a shifted neighborhood covering [i,i+1] per axis.
    """
    q, n = p.base[p.mask].astype("d"), p.rays[p.mask]
    if (
        not np.isfinite(q).all()
        or not np.isfinite(n).all()
        or (abs(n) > 1.000001).any()
    ):
        raise ValueError("invalid ray geometry")
    minimum = np.floor((q - RANGE * abs(n)).astype("f").min(0)).astype(int)[::-1]
    maximum = np.floor((q + RANGE * abs(n)).astype("f").max(0)).astype(int)[::-1] + 2
    if np.prod(maximum - minimum, dtype=object) > 80_000_000:
        raise ValueError("local scan is too large for support proof")
    block, valid = ct.read(minimum, maximum)
    # Unknown voxels are assigned the highest possible ceiling. They can
    # weaken the result and can never create a low-support certificate.
    if valid is not None:
        block = np.where(valid > 0, block, np.uint8(255))
    upper = nd.maximum_filter(block, size=2, origin=-1, mode="nearest")

    def one(sign):
        offsets = np.arange(2 * RANGE + 1, dtype="d") * 0.5 * sign
        coords = (q[:, None, :] + n[:, None, :] * offsets[None, :, None]).astype("f")
        cells = np.floor(coords).astype(np.int64)[..., ::-1] - minimum
        left, right = cells[:, :-1], cells[:, 1:]
        if (
            (np.abs(right - left) > 1).any()
            or np.any(cells < 0)
            or np.any(cells + 1 >= block.shape)
        ):
            raise ArithmeticError("interval support outside the scan")
        peak = np.zeros(len(q), "u1")
        # Eight choices of endpoint cells cover the full box, including
        # off-line corners required when several axes cross cell boundaries.
        for z in (left, right):
            for y in (left, right):
                for x in (left, right):
                    v = upper[z[..., 0], y[..., 1], x[..., 2]].max(axis=1)
                    np.maximum(peak, v, out=peak)
        out = np.full(p.mask.shape, 255, "u1")
        out[p.mask] = peak
        return out

    return one(-1), one(1)


def bound(p, ct, cutoff):
    threshold = float(cutoff)
    if not np.isfinite(threshold) or not 0 <= threshold <= 255:
        raise ValueError("invalid cutoff")
    a, b = ceilings(p, ct)
    # Any admissible nonzero scalar has a single sign throughout the chart.
    # A weak maximum on the positive ray requires a negative move or none works.
    neg = (a < threshold) & p.mask
    pos = (b < threshold) & p.mask
    return Bound(a, b, neg & pos, pos & ~neg, neg & ~pos, threshold)
