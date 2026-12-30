"""One normal measurement per proposed repair.

All coordinates and signed depths are native CT voxels. A chart is a rectangular
target with four complete, immutable rings. No reference mesh enters this file.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage as nd

from ._repair import fit, mesh
from ._repair.volume import digest

RANGE = 24
BIT = 3
METHOD = "pinpoint-01"


def interior(shape):
    if len(shape) != 2 or min(shape) < 24 or max(shape) > 72:
        raise ValueError("choose a rectangle from 16 to 64 knots per side plus four rings")
    m = np.zeros(shape, dtype=bool)
    m[4:-4, 4:-4] = True
    return m


def hidden(chart):
    mesh.inspect(chart)
    m = interior(chart.shape[:2])
    if (chart[~m] < 0).any():
        raise ValueError("the four surrounding rings must be complete")
    h = chart.copy()
    h[m] = -1
    return h


def normals(b):
    return fit.normal(b.astype("d"), 1.4)


def signed(a, b, n):
    return np.einsum("ijk,ijk->ij", a.astype("d") - b, n)


def extremum(score):
    return tuple(map(int, np.unravel_index(np.argmax(score), score.shape)))


def safe(base, plate, candidate, mask, shape=None):
    if not np.array_equal(base[~mask], candidate[~mask]):
        raise ValueError("moved an exterior knot")
    if not np.isfinite(candidate).all() or candidate.min() < 0:
        raise ValueError("invalid proposal coordinates")
    if shape is not None and (candidate >= np.array(shape[::-1])).any():
        raise ValueError("outside volume")
    return mesh.change(plate, candidate, mask)


@dataclass(frozen=True)
class Plan:
    repair: np.ndarray
    plate: np.ndarray
    base: np.ndarray
    rays: np.ndarray
    mask: np.ndarray
    priority: np.ndarray
    pin: tuple[int, int]
    width: float
    shape: tuple | None
    fallback: str | None

    def influence(self, pin=None):
        """A unit displacement at the chosen point, tapered to zero at the rim."""
        if pin is None:
            pin = self.pin
        h, w = self.mask.shape
        if (not isinstance(pin, (list, tuple)) or len(pin) != 2
                or any(type(t) is not int for t in pin)):
            raise ValueError("pin must have an integer row and column")
        i, j = pin
        if not (4 <= i < h-4 and 4 <= j < w-4):
            raise ValueError("pin outside selection")
        r, c = np.ogrid[:h, :w]
        d = nd.distance_transform_edt(self.mask)
        edge = 1 - np.exp(-np.square(d / 6))
        bell = np.exp(-0.5 * ((r-i)**2 + (c-j)**2) / self.width**2)
        # Saturate near an edge so that no point moves farther than the pin.
        return np.minimum(1.0, bell * edge / edge[i, j])

    def apply(self, depth, pin=None):
        if (type(depth) not in (int, float) or not math.isfinite(depth)
                or abs(depth) > RANGE):
            raise ValueError("signed depth must be between -24 and +24 voxels")
        delta = self.influence(pin) * depth
        a = (self.base + self.rays * delta[..., None]).astype("f")
        a[~self.mask] = self.repair[~self.mask]
        safe(self.repair, self.plate, a, self.mask, self.shape)
        return a

    def receipt(self):
        return dict(method=METHOD, baseline=digest(self.repair),
                    proposal=digest(self.base), rays=digest(self.rays),
                    mask=digest(self.mask), pin=list(self.pin), width=self.width,
                    priority=float(self.priority[self.pin]), fallback=self.fallback)


def plan(h, repair, plate, initial, shape=None, *, refine=True):
    """Construct the unassisted proposal and request one scalar observation.

    The original chart interior must already be hidden. The second clamped fit
    discards one additional ring, including corner knots.
    """
    mask = interior(h.shape[:2])
    if not np.array_equal(h, hidden(h)):
        raise ValueError("the target interior must be hidden")
    for q in (repair, plate, initial):
        if (q.shape != h.shape or q.dtype != np.float32
                or not np.array_equal(q[~mask], h[~mask])
                or (q < 0).any() or not np.isfinite(q).all()):
            raise ValueError("invalid or inconsistent local fit")
    safe(h, plate, repair, mask, shape)
    extended = nd.binary_dilation(mask, structure=np.ones((3, 3), bool))
    outer = fit.forecast(h, extended)
    n = normals(repair)
    a = signed(plate, repair, n)
    e = signed(initial, repair, n)
    r = signed(outer, repair, n)
    d = nd.distance_transform_edt(mask)
    taper = 1 - np.exp(-np.square(d / 6))
    correction = -0.25 * a - 0.5 * nd.gaussian_filter(r - a, 3) * taper
    base, reason = repair, None
    if refine:
        trial = (repair + n * correction[..., None]).astype("f")
        trial[~mask] = h[~mask]
        try:
            safe(repair, plate, trial, mask, shape)
        except ValueError as exc:
            reason = str(exc)
        else:
            base = trial
    scale = min(np.array(mask.shape) - 8) / 64
    central = 1 - np.exp(-np.square(d / (12 * scale)))
    priority = central * nd.gaussian_filter(abs(a) + abs(e) + 2 * abs(r-a), 6*scale)
    # A strictly flat example has many ties, including points outside the hole.
    pin = extremum(priority) if priority.max() > 1e-8 else tuple((v-1)//2 for v in mask.shape)
    return Plan(repair, plate, base, normals(base), mask, priority, pin,
                float(max(3, 11*scale)), shape, reason)


def prepare(chart, m7):
    h = hidden(chart)
    mask = interior(h.shape[:2])
    b, p, c, _ = fit.offsets(h, mask, m7)
    return plan(h, b, p, c, tuple(m7.shape))
