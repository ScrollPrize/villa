"""Ask which layer a local CT contact leads back to, given one accepted anchor."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra

from growpatch_retrace import geometry, routes

WIDTH = 65
CENTER = WIDTH // 2
HALF = 4
EXT = np.s_[32:97, 32:97]
Y, X = np.mgrid[-64:66:2, -64:66:2]
R2 = Y ** 2 + X ** 2
RING = (R2 > 12 ** 2) & (R2 <= 64 ** 2)


def distances(network, starts):
    """Cost of a cheapest path to any seed of a given class on the symmetric graph."""
    if not len(starts):
        return np.full(network.shape[0], np.inf)
    return dijkstra(network, indices=starts, min_only=True, directed=True)


def profile(z, shape, local, axes, size, reference, good):
    ray, d, *_ = z
    h, w, depth = shape
    half = h // 2
    c = depth // 2
    x, y = ray % w - half, ray // w - half
    points = np.column_stack((2 * x, 2 * y, d - c)) @ axes + local
    inside = ((points >= 0) & (points <= np.array(size[::-1]) - 1)).all(1)
    z = [v[inside] for v in z]
    ray, d, *_ = z
    network = routes.graph(z, shape)
    # Each wall that reaches the central disk terminates its return there.
    anchor = (ray % w - half) ** 2 + (ray // w - half) ** 2 <= 6 ** 2
    depth_error = np.abs(d - c - reference.ravel()[ray])
    known = good.ravel()[ray] & anchor
    primary = np.flatnonzero(known & (depth_error <= 3))
    rival = np.flatnonzero(known & (depth_error >= 9))
    # Paths computed OUTWARD. A reverse path stops on its first disk vertex.
    network.data[anchor[network.indices]] = 0
    network.eliminate_zeros()
    a = distances(network, primary)
    b = distances(network, rival)
    shape2 = (h, w)
    # Compare the closest CT state to the proposed surface with each source.
    r = np.arange(len(d))
    choice = np.full(h * w, -1, dtype=int)
    perm = np.lexsort((r, depth_error, ray))
    ii = perm[(depth_error[perm] <= 4.0) & good.ravel()[ray[perm]]]
    if len(ii):
        jj = ii[np.r_[True, ray[ii[1:]] != ray[ii[:-1]]]]
        choice[ray[jj]] = jj
    picked = np.flatnonzero(choice >= 0)
    values = np.zeros((5, h * w))
    ia, ib = a[choice[picked]], b[choice[picked]]
    both = np.isfinite(ia) & np.isfinite(ib)
    values[0, picked[both]] = ((ia[both] - ib[both]) / (ia[both] + ib[both] + 0.5))
    values[0, picked[np.isinf(ia) & np.isfinite(ib)]] = 1
    values[0, picked[np.isfinite(ia) & np.isinf(ib)]] = -1
    values[1, picked] = np.isfinite(ia) | np.isfinite(ib)
    values[2, picked] = (ib < ia)
    values[3, picked] = np.minimum(ia, 40.0)
    values[4, picked] = 1
    return values.reshape((5, *shape2))


def layers(volume, origin, chart):
    """Compute three return comparisons. The reference is the unmodified proposal."""
    if chart.xyz.shape != (129, 129, 3) or not chart.valid[64, 64]:
        raise ValueError("expected a centered 129 by 129 chart")
    point = chart.xyz[64, 64].astype(float)
    axes = chart.axes
    local, _, _ = geometry.survey(volume, point, origin, axes[2], axes[0], axes[1], 80)
    stack = geometry.rays(volume, local, axes, 80, "ct")
    select = np.s_[24:105, 24:105]
    ref = (chart.xyz[select].astype(float) - point) @ axes[2]
    out = []
    for blur, level, half, limit in routes.PROFILES:
        blur_stack = nd.gaussian_filter(stack, (blur, blur, 0.74))
        z = routes.walls(blur_stack, level, half, limit)
        out.append(profile(z, stack.shape, local, axes, volume.shape, ref, chart.valid[select]))
    return np.asarray(out)[:, :, 8:-8, 8:-8]


def block(arr):
    """Sums of clipped 9 by 9 windows at each possible center, with zero exterior."""
    a = np.pad(arr.astype(np.int64), ((HALF + 1, HALF),) * 2)
    b = a.cumsum(0).cumsum(1)
    d = HALF * 2 + 1
    return b[d:, d:] + b[:-d, :-d] - b[d:, :-d] - b[:-d, d:]


def choose(scores, eligible):
    """Select one valid center. We break ties by row then column."""
    support = np.flatnonzero(eligible)
    if not len(support):
        return None
    keys = [block(np.where(eligible, s, 0)).ravel()[support] for s in scores]
    winner = np.lexsort([support] + [-v for v in keys[::-1]])[0]
    return tuple(map(int, np.unravel_index(support[winner], eligible.shape)))


def square(center):
    if center is None:
        return np.zeros(RING.shape, bool)
    row, col = center
    return (abs(Y // 2 + CENTER - row) <= HALF) & (abs(X // 2 + CENTER - col) <= HALF)
