"""Calibrate depth correction using motion at trusted survey points.

This extension uses no object coordinates outside the sparse survey, no
mesh triangles, hand IDs, known text or learned weights. The smoothness
and calibration curve are development choices, not noise-model identities.
"""

import numpy as np
from scipy import ndimage as nd
from .transport import condition, moving, integrate
from .proposal import propose, make


def released(ct, step):
    """Re-solve while letting every interior knot move, measuring residual motion."""
    x, c = condition(ct, step)
    h = np.zeros(x.shape[:2])
    for i, sigma in enumerate((6, 5, 4, 4, 3, 3)):
        if i == 0:
            z = nd.gaussian_filter(x, (0.55, 0.55, 1.1))
        if i == 2:
            z = nd.gaussian_filter(x, (0.38, 0.38, 0.65))
        link = moving(z, h, sigma, c)
        # Stride beyond the chart leaves just the near corner pinned.
        delta, _, _ = integrate(link, 0.0, 0.0004, h, max(h.shape) + 1, reg=0.5)
        h = np.clip(h + 0.85 * delta.clip(-4, 4), -13.0, 13.0)
    return h


def estimate(ct, step):
    if (
        step != 32
        or min(ct.shape[:2]) < 161
        or any((i - 1) % step for i in ct.shape[:2])
    ):
        raise ValueError("calibration needs a full 6 by 6 or larger chart, step 32")
    free = nd.gaussian_filter(released(ct, step), step / 8)
    anchors = free[step:-step:step, step:-step:step]
    margin = step // 2
    interior = free[margin:-margin, margin:-margin]
    a = float(np.mean(anchors**2))
    b = float(np.mean(interior**2))
    fraction = (b - a) / max(b, 1e-8)
    strength = np.sqrt(np.clip(2 * fraction, 0.0, 1.0))
    gain = float(0.25 * 0.5 + 0.75 * strength)
    return dict(
        anchor_power=a,
        inner_power=b,
        residual_fraction=fraction,
        calibration_sites=int(anchors.size),
        gain=gain,
    )


def prepare(h, step):
    # Keep the pinned solver's phase. Suppress high-frequency motion, then
    # bring the smoothed result back to zero continuously at the knots.
    if step != 32:
        raise ValueError("calibrated for step 32")
    y, x = np.indices(h.shape)
    dist = lambda u: np.minimum(u % step, step - u % step)
    d2 = dist(y) ** 2 + dist(x) ** 2
    return nd.gaussian_filter(h, step / 8) * (1 - np.exp(-0.5 * d2 / 9))


def balance(q, n, ct, step, sparse, base=None):
    if base is None:
        base = propose(q, n, ct, step, sparse, "transport")
    if base.report["method"] != "transport" or base.offset.shape != q.shape[:2]:
        raise ValueError("expected registered depth proposal")
    cal = estimate(ct, step)
    depth = prepare(base.offset, step)
    return make(q, n, depth * cal["gain"], step, sparse, "balance", cal)


def matched(q, n, ct, step, sparse, base):
    depth = prepare(base.offset, step)
    return make(q, n, depth * 0.5, step, sparse, "half", dict(gain=0.5))
