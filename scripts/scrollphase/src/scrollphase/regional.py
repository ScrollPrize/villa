"""Project the integer CT partition to strong connected regions and rejoin weak islands."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

from .frames import dot, length, unit
from .levels import Edge, Layers


def connected(n, x, y):
    a = coo_matrix((np.ones(len(x), bool), (x, y)), shape=(n, n))
    return connected_components(a, directed=False)[1]


def select(e, q, tau=162, small=16):
    inside = (q[e.i] == q[e.j]) & (e.m == 0)
    keep = inside & (e.w >= tau)
    ids = connected(len(q), e.i[keep], e.j[keep])
    if small <= 1:
        return ids
    repair = inside & (ids[e.i] != ids[e.j])
    x = e.i[repair]
    y = e.j[repair]
    w = e.w[repair]
    for _ in range(50):
        size = np.bincount(ids)
        i, j = ids[x], ids[y]
        use = (i != j) & ((size[i] < small) | (size[j] < small))
        if not use.any():
            break
        x, y, w = x[use], y[use], w[use]
        i, j = ids[x], ids[y]
        a = np.r_[i, j]
        b = np.r_[j, i]
        val = np.r_[w, w]
        v = size[a] < small
        ids1 = np.flatnonzero(v)
        score = val[v] * 1000 + np.minimum(size[b[v]], 999)
        best = np.zeros(len(size), "i8")
        np.maximum.at(best, a[v], score)
        k = ids1[score == best[a[v]]]
        p, t = np.unique(a[k], return_index=True)
        other = b[k[t]]
        # Each small component selects a single neighbor. Larger ones are sinks.
        updated = connected(len(size), p, other)
        ids = updated[ids]
    return ids


def image(vol):
    l, h = np.percentile(vol[::3, ::3, ::3], [1.0, 99.5])
    return gaussian_filter(
        (vol.astype("f") - np.float32(l)) / np.float32(h - l), 0.89, mode="nearest"
    )


def extract(field, a, v, i, j):
    # Features are symmetric under exchange of endpoints. No ID, pose or position.
    x = v.points[i]
    y = v.points[j]
    n = v.normal[i]
    m = v.normal[j]
    delta = y - x
    r1 = np.abs(dot(delta, n))
    r2 = np.abs(dot(delta, m))
    flip = dot(n, m) < 0
    mean = unit(n + np.where(flip[:, None], -m, m))
    height = np.abs(dot(delta, mean))
    dist = length(delta)

    def sample(z):
        return map_coordinates(field, z.T, order=1, mode="nearest", prefilter=False)

    middle = (x + y) * 0.5
    core = sample(middle)
    a0 = sample(x)
    a1 = sample(y)
    b0 = sample(x * 0.75 + y * 0.25)
    b1 = sample(x * 0.25 + y * 0.75)
    avg = 0.5 * (a0 + a1)
    valley = np.minimum(core, np.minimum(b0, b1))
    hills = np.maximum(core, np.maximum(b0, b1))
    nearA = sample(middle + mean * 3)
    nearB = sample(middle - mean * 3)
    farA = sample(middle + mean * 6)
    farB = sample(middle - mean * 6)
    state = [
        dist,
        height,
        np.minimum(r1, r2),
        np.maximum(r1, r2),
        height / np.maximum(dist, 0.25),
        np.abs(dot(n, m)),
        a.ray[i] == a.ray[j],
        a.dir[i] == a.dir[j],
    ]
    for k in [a.width, a.conf, v.coherence]:
        state.extend([np.minimum(k[i], k[j]), np.maximum(k[i], k[j])])
    state.extend(
        [
            avg,
            np.abs(a0 - a1),
            core,
            valley,
            hills,
            avg - valley,
            avg - core,
            np.abs(b0 - b1),
            core - 0.5 * (nearA + nearB),
            np.abs(nearA - nearB),
            core - 0.5 * (farA + farB),
            np.abs(farA - farB),
        ]
    )
    return np.column_stack(state).astype("f", copy=False)


def geometry(v, i, j):
    n = v.normal
    xyz = v.points
    d = xyz[j] - xyz[i]
    dist = length(d)
    along = dot(n[i], n[j])
    rise = dot(unit(n[i] + n[j]), d)
    across = np.sqrt(np.maximum(0.0, dist * dist - rise * rise))
    return dist, along, rise, across


def contacts(a, v, e, q):
    ids = select(e, q)
    size = np.bincount(ids)
    n = len(size)
    ranks = np.zeros(n, "i4")
    ranks[ids] = q
    if (ranks[ids] != q).any() or (size < 1).any():
        raise ValueError("discontinuous")
    across = ids[e.i] != ids[e.j]
    k = e.i[across]
    t = e.j[across]
    flip = ids[t] < ids[k]
    i, j = np.where(flip, t, k), np.where(flip, k, t)
    m = e.m[across] * np.where(flip, -1, 1)
    w = e.w[across].astype("f")
    pair, idx, count = np.unique(
        ids[i].astype("i8") * n + ids[j], return_counts=True, return_inverse=True
    )
    u, z = (pair // n).astype("i4"), (pair % n).astype("i4")
    if len(idx) > 2_500_000 or len(u) > 120000:
        raise ValueError("too many contacts, use a smaller image")
    dist, along, rise, lateral = geometry(v, i, j)

    def total(x):
        return np.bincount(idx, x, minlength=len(count))

    raw = total(rise) / count
    expected = total(m)
    sign = np.where(np.abs(expected) < 1, np.sign(raw), np.sign(expected))
    estimate = np.clip(np.round(total(m) / np.maximum(total(m != 0), 1)), -4, 4)
    delta = np.where(np.abs(estimate) < 1, sign, estimate)
    return dict(
        ids=ids,
        size=size,
        ranks=ranks,
        u=u,
        v=z,
        count=count,
        direction=delta,
        signal=np.abs(raw),
    ), (i, j, m, w, idx, dist, along, rise, lateral)


def features(a, v, vol, pairs, links):
    ids, size, u, z, count = [pairs[k] for k in ("ids", "size", "u", "v", "count")]
    n = len(size)
    i, j, m, w, idx, dist, along, rise, lateral = links
    columns = {}

    def field(tag, s):
        columns[tag] = s

    def both(tag, x, y):
        field("lo_" + tag, np.minimum(x, y))
        field("hi_" + tag, np.maximum(x, y))

    def extend(tag, x):
        both(tag, x[u], x[z])

    def avg(x):
        return np.bincount(ids, x, minlength=n) / size

    def info(x):
        return np.stack([avg(xx) for xx in x.T], axis=1)

    def total(x):
        return np.bincount(idx, x, minlength=len(count))

    def detail(key, x):
        sm = total(x) / count
        field(key + "_mean", sm)
        field(
            key + "_sd",
            np.sqrt(np.maximum(0, total(x.astype("d") ** 2) / count - sm**2)),
        )
        l = np.full(len(count), np.inf)
        r = np.full(len(count), -np.inf)
        np.minimum.at(l, idx, x)
        np.maximum.at(r, idx, x)
        field(key + "_min", l)
        field(key + "_max", r)

    def scalew(tag, y):
        x = total(y)
        field(tag + "_mass", x)
        field(tag + "_share", x / count)
        both(tag + "_norm", x / size[u], x / size[z])

    extend("size", size)
    field("num", count)
    both("num_ratio", count / size[u], count / size[z])
    for name, r in [
        ("same", m == 0),
        ("other", m != 0),
        ("ray", a.ray[i] == a.ray[j]),
        ("near", w >= 80),
        ("strong", w >= 135),
        ("weak", w < 12),
    ]:
        scalew(name, r)
        scalew(name + "weight", r * w)
    center = info(v.points)
    normals = info(v.normal)
    l = length(normals)
    extend("coherence", avg(v.coherence))
    extend("conf", avg(a.conf))
    extend("width", avg(a.width))
    extend("concentration", l)
    normals = unit(normals)
    cd = center[z] - center[u]
    field("dist", length(cd))
    field("parallel", dot(normals[u], normals[z]))
    both("shift", np.abs(dot(normals[u], cd)), np.abs(dot(normals[z], cd)))
    local = v.points - center[ids]
    field("midrise", np.abs(dot(unit(normals[u] + normals[z]), cd)))
    extend("scatter", np.sqrt(avg(dot(local, local))))
    extend("thickness", np.sqrt(avg(dot(local, normals[ids]) ** 2)))
    dir0 = info(np.eye(3)[a.dir])
    field("view_cos", dot(unit(dir0[u]), unit(dir0[z])))

    # Number of distinct points in contact, ignoring repeated samples.
    def distinct(g):
        b = np.unique(idx.astype("i8") * a.size + g) // a.size
        return np.bincount(b, minlength=len(count))

    c, d = distinct(i), distinct(j)
    both("border", c, d)
    both("fraction", c / size[u], d / size[z])
    both("links", count / c, count / d)
    mid = (v.points[i] + v.points[j]) * 0.5
    cen = np.stack([total(k) / count for k in mid.T], 1)
    span = mid - cen[idx]
    detail("reach", length(span))
    detail("weight", w)
    detail("step", np.abs(m))
    detail("rise", np.abs(rise))
    detail("along", along)
    detail("lateral", lateral)
    for bn, x in [
        ("alignment", np.abs(rise) <= 2.5),
        ("middle", np.abs(rise) > 5),
        ("apart", np.abs(rise) >= 9),
    ]:
        scalew(bn, x)
    vals = extract(image(vol), a, v, i, j)
    for k, x in enumerate(vals.T):
        detail("p" + str(k), x)
    X = np.column_stack(list(columns.values())).astype("f")
    if not np.isfinite(X).all():
        raise ValueError("nonfinite")

    return X, list(columns)


def load_model():
    with Path(__file__).with_name("paris4-links.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def probability(x, labels, model=None):
    """Run an exported binary tree ensemble with no training dependency."""
    if model is None:
        model = load_model()
    if list(labels) != model["features"] or x.shape != (len(x), len(labels)):
        raise ValueError("region feature order")
    value = np.full(len(x), model["intercept"], "d")
    for tree in model["trees"]:
        stack = [(0, np.arange(len(x)))]
        visited = set()
        while stack:
            i, rows = stack.pop()
            if i in visited or i < 0 or i >= len(tree):
                raise ValueError("invalid tree")
            visited.add(i)
            node = tree[i]
            if len(node) == 1:
                value[rows] += node[0]
            else:
                j, threshold, left, right = node
                if j < 0 or j >= x.shape[1]:
                    raise ValueError("invalid feature")
                choose = x[rows, j].astype("d") <= threshold
                if np.any(choose):
                    stack.append((left, rows[choose]))
                if not np.all(choose):
                    stack.append((right, rows[~choose]))
    if not np.isfinite(value).all():
        raise ValueError("regional scores")
    return expit(value).astype("f")


def reweight(h, p, anchor):
    """A second integer graph on regions. Fit is specific to the Paris 4 convention."""
    if (
        p.shape != h["u"].shape
        or p.dtype != np.float32
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("invalid region affinities")
    u, v, c = h["u"], h["v"], h["count"].astype("d")
    ranks = h["ranks"]
    diff = ranks[v] - ranks[u]
    delta = np.where(diff != 0, diff, h["direction"])
    contrast = p - np.float32(0.60)
    mass = 350 * c**0.35
    strength = np.maximum(contrast, 0.0)
    other = np.maximum(-contrast, 0.0)
    signal = np.clip(h["signal"] / 7.0, 0.0, 1.0)
    w = mass * (strength + 0.45 * other * signal)
    use = w >= 0.5
    edges = Edge(
        u[use],
        v[use],
        np.rint(w[use]).astype("i4"),
        np.where(contrast > 0, 0, delta)[use].astype("i4"),
    )
    lo, hi = ranks - 4, ranks + 4
    ref = int(h["ids"][anchor])
    lo[ref] = hi[ref] = 0
    return Layers(lo, hi, [edges]), ranks, ref
