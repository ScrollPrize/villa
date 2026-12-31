"""Paired interfaces and a priority flood which closes a ray on its first visit."""

from __future__ import annotations
import heapq
import numpy as np
from scipy import sparse as sp, ndimage as nd

PROFILES = ((0.53, 0.43, 3.48, 10.2), (0.69, 0.385, 3.7, 10.8), (0.50, 0.485, 3.0, 9.0))
PULSES = ((0.48, 0.125), (0.92, 0.07), (0.30, 0.28))


def walls(g, level, half, limit):
    """Locate a single band midpoint or both inward-facing proposals in a fused band."""
    h, w, D = g.shape
    on = g.reshape(h * w, D) > level
    sol = np.pad(on, ((0, 0), (1, 1)))
    rows, low = np.nonzero(sol[:, 1:] & ~sol[:, :-1])
    high = np.nonzero(sol[:, :-1] & ~sol[:, 1:])[1] - 1
    sel = (low > 0) & (high < D - 1) & (high - low >= 1)
    r0 = rows[sel]
    low = low[sel]
    high = high[sel]
    a = g.reshape(-1, D)

    def edge(p, sign):
        dy = a[r0, p] - a[r0, p - sign]
        t = (a[r0, p] - level) / dy
        d = p - sign * t

        def angle(j):
            withinx = r0 % w if j == 1 else r0 // w
            pos = np.where(withinx < (w if j == 1 else h) - 1, r0 + j, r0)
            neg = np.where(withinx > 0, r0 - j, r0)
            slope = 0
            for k in [0, 1]:
                pp = p - k * sign
                slope -= (
                    sign
                    * (a[pos, pp] - a[neg, pp])
                    * 0.5
                    * (t if k else 1 - t)
                    * dy
                    / (dy**2 + 0.003)
                )
            return slope.clip(-3.4, 3.4)

        return d, np.stack([angle(w), angle(1)], 1), dy

    l, gl, sl = edge(low, 1)
    r, gr, sr = edge(high, -1)
    lnorm = np.sqrt(1 + 0.25 * (gl**2).sum(1))
    rnorm = np.sqrt(1 + 0.25 * (gr**2).sum(1))
    length = (r - l) * 2 / (lnorm + rnorm)
    many = length > limit
    pos = np.r_[
        np.where(many, l + half * lnorm, (l + r) * 0.5), (r - half * rnorm)[many]
    ]
    grad = np.r_[np.where(many[:, None], gl, (gl + gr) * 0.5), gr[many]]
    ray = np.r_[r0, r0[many]].astype("i4")
    side = np.r_[many.astype("i4"), -np.ones(many.sum(), "i4")]
    conf = np.r_[np.where(many, sl, 0.5 * (sl + sr)), sr[many]]
    q = np.r_[np.clip(abs(length - 2 * half) - 2.25, 0, 2), np.full(many.sum(), 2)]
    y = ray // w
    x = ray % w
    ok = np.abs(pos - D // 2) < (10 + np.hypot(y - h // 2, x - w // 2) * 2.0)
    ok &= conf > 0.006
    return [u[ok] for u in (ray, pos, grad, side, conf, q)]


def peaks(stack, blur, level):
    """Peak centers and local derivatives in a supplied scalar midpoint volume."""
    h, w, D = stack.shape
    g = nd.gaussian_filter(stack, (blur, blur, 0.65))
    b = g.reshape(-1, D)
    r, k = np.nonzero(
        (b[:, 1:-1] >= b[:, :-2]) & (b[:, 1:-1] > b[:, 2:]) & (b[:, 1:-1] > level)
    )
    k += 1
    ok = abs(k - D // 2) < 10 + 2 * np.hypot(r // w - h // 2, r % w - w // 2)
    r, k = r[ok], k[ok]
    c = b[r, k]
    p = k + 0.5 * (b[r, k + 1] - b[r, k - 1]) / np.maximum(
        2 * c - b[r, k + 1] - b[r, k - 1], 1.0e-6
    )
    grads = np.gradient(g)
    factors = []
    for a in grads:
        product = a * grads[-1]
        f = nd.gaussian_filter(product, (0.78, 0.78, 2.2), truncate=2.5)
        factors.append(f.reshape(-1, D)[r, k])
    grad = -np.stack(factors[:2], 1) / (factors[2][:, None] + 0.00018)
    return (
        r.astype("i4"),
        p,
        grad.clip(-3.4, 3.4),
        np.zeros(len(r), "i4"),
        c,
        2 * (1.0 - c),
    )


def graph(z, shape):
    """Link to a nearby height extrapolated from the first ray, then symmetrize."""
    (ray, d, grad, side, conf, q) = z
    h, w, D = shape
    # depth lookup, nearest state in each column.
    idx = np.full((h * w, D), -1, dtype="i4")
    p = d.round().astype(int)
    np.maximum.at(idx, (ray, p), np.arange(len(ray), dtype="i4"))
    offs = (0, -1, 1, -2, 2, -3, 3)
    near = idx.copy()
    for j in offs[1:]:
        m = near[:, max(0, j) : min(D, D + j)]
        jj = idx[:, max(0, -j) : min(D, D - j)]
        np.copyto(m, jj, where=m < 0)
    rows = []
    cols = []
    energy = []
    dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for vy, vx in dirs:
        length = np.hypot(vy, vx)
        dest = ray + vy * w + vx
        dot = grad[:, 0] * vy + grad[:, 1] * vx
        y = (d + dot).round().astype(int).clip(0, D - 1)
        ib = near[dest.clip(0, h * w - 1), y]
        keep = (ib >= 0) & (dest < h * w) & (np.abs(dest % w - ray % w) <= 1)
        ia = np.nonzero(keep)[0]
        ib = ib[ia]
        jump = d[ib] - d[ia]
        slope = grad[ia] - grad[ib]
        turn = np.sqrt((slope * slope).sum(1)) / length
        error = (jump - 0.5 * (dot[ia] + dot[ib])) / length
        cost = (
            error**2
            + 0.16 * turn**2
            + (0.16 * (jump / length) ** 2)
            + 0.03 * q[ia]
            + 0.03 * q[ib]
        )
        # prefer paired contacts and a persistent slope
        switch = side[ia] * side[ib] < 0
        price = length * (0.12 + np.minimum(cost * 0.5, 10.0) ** 1.4 + switch)
        sel = np.abs(jump) < 3.8 * length
        rows.append(ia[sel])
        cols.append(ib[sel])
        energy.append(price[sel])
    a = sp.coo_matrix(
        (np.concatenate(energy), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(d), len(d)),
    ).tocsr()
    return a + a.T


def flood(network, ray, shape, start, *, allow_reentry=False):
    """Retain one depth per ray. In the control, paths may tunnel under visited rays."""
    n = int(np.prod(shape[:2]))
    ids = np.full(n, -1, np.int32)
    price = np.full(n, np.inf)
    visited = np.zeros(len(ray), dtype=bool)
    pending = [(0.0, int(start), -1)]
    # Edge priority and tie ordering are identical in both runs. Only the set
    # of permitted visits changes, even when the center depth is already stored.
    head, other, wt = network.indptr, network.indices, network.data
    left = n
    while pending and left:
        value, i, _ = heapq.heappop(pending)
        r = ray[i]
        if visited[i] or (not allow_reentry and ids[r] >= 0):
            continue
        visited[i] = True
        if ids[r] < 0:
            ids[r] = i
            price[r] = value
            left -= 1
        for j in range(int(head[i]), int(head[i + 1])):
            dst = other[j]
            if not visited[dst] and (allow_reentry or ids[ray[dst]] < 0):
                heapq.heappush(pending, (float(wt[j]), int(dst), i))
    return ids.reshape(shape[:2]), price.reshape(shape[:2])


def follow(z, shape, local, axes, size, *, allow_reentry=False):
    """Discard every candidate center outside the actual recorded volume."""
    ray, p, *_ = z
    h, w, D = shape
    y, x = ray // w - h // 2, ray % w - w // 2
    depth = p - D // 2
    centers = np.column_stack((2 * x, 2 * y, depth)) @ axes + local
    use = ((centers >= 0) & (centers <= np.array(size[::-1]) - 1)).all(1)
    z = tuple(t[use] for t in z)
    ray, d, slope, side, conf, q = z
    if len(ray) == 0:
        return None
    score = (
        (d - D // 2) ** 2
        + 0.6 * ((ray // w - h // 2) ** 2 + (ray % w - w // 2) ** 2)
        + 0.25 * q
    )
    start = score.argmin()
    if score[start] > 16.0:
        return None
    G = graph(z, shape)
    ids, price = flood(G, ray, shape, start, allow_reentry=allow_reentry)
    ok = ids >= 0
    return np.where(ok, d[ids] - D // 2, 0.0), ok, price, np.where(ok, side[ids], 0)


def layers(stack, kind, local, axes, size, *, allow_reentry=False):
    """Return all usable, separately traced depth maps on the same grid."""
    rr = []
    for pars in PROFILES if kind == "ct" else PULSES:
        if kind == "ct":
            blur, level, half, limit = pars
            g = nd.gaussian_filter(stack, (blur, blur, 0.74))
            z = walls(g, level, half, limit)
        else:
            z = peaks(stack, *pars)
        rec = follow(z, stack.shape, local, axes, size, allow_reentry=allow_reentry)
        rr.append(rec)
    return rr
