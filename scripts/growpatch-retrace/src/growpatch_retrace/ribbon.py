"""A measured strip across a shared tile face from a single departure seed."""

import numpy as np
from scipy import ndimage as nd
from growpatch_retrace.geometry import unit, Unsupported, bounded, inspect, triple
from growpatch_retrace import propose, retrace
from growpatch_retrace.routes import graph, flood, walls, PROFILES
from growpatch_retrace.solver import clean, voter

WIDTH = 20
BACK = 8
LENGTH = 120
DEPTH = 144


def start(tiles, origin, axis, sign):
    # tiles always in increasing spatial coordinate order
    a = tiles[0 if sign == 1 else 1]
    off = np.full(3, 64)
    off[axis] = (176 if sign > 0 else 79) - 64
    small = a[tuple(slice(o, o + 128) for o in off[::-1])]
    pos, fr, obs = propose(
        small,
        np.asarray(origin)
        + off
        + (0 if sign == 1 else np.eye(3, dtype=int)[axis] * 256),
    )
    return pos, fr[2], obs


def frame(axis, sign, n):
    e = np.eye(3)[axis] * sign
    d = unit(n - n.dot(e) * e)
    v = np.cross(d, e)
    return np.stack((e, v, d))


def axes():
    row, col = np.mgrid[-WIDTH : WIDTH + 1, -BACK : LENGTH + 1] * 2
    return row, col


def sample(a, p, f):
    # position expressed relative to paired origin.
    lo, hi = np.percentile(a[::4, ::4, ::4], [1, 99.5])
    if hi - lo < 1:
        raise Unsupported("insufficient CT contrast")
    mat = f[[1, 0, 2], ::-1].T * np.array([2.0, 2.0, 1.0])
    offset = p[::-1] - mat @ [WIDTH, BACK, DEPTH]
    b = nd.affine_transform(
        a,
        mat,
        offset,
        output_shape=(2 * WIDTH + 1, BACK + LENGTH + 1, 2 * DEPTH + 1),
        order=1,
        mode="nearest",
        output="f",
        prefilter=False,
    )
    return ((b - np.float32(lo)) / np.float32(hi - lo)).clip(-0.2, 1.2)


def candidates(b, pars, p, f, shape, *, broad):
    blur, level, half, limit = pars
    hh, ww, D = b.shape
    g = nd.gaussian_filter(b, (blur, blur, 0.74))
    # Retain the original narrow profile envelope for the plain control.
    # Offsetting the profile origin by 34 normal-ray pitches widens that
    # envelope by up to 68 voxels for oblique layers approaching a seam.
    extra = LENGTH - BACK + (68 if broad else 0)
    pad = np.pad(g, ((0, 0), (extra, 0), (0, 0)))
    r, h, *q = walls(pad, level, half, limit)
    j = r // (ww + extra)
    i = r % (ww + extra) - extra
    center = np.column_stack([2 * (i - BACK), 2 * (j - WIDTH), h - DEPTH]) @ f + p
    keep = (i >= 0) & ((center >= 0) & (center <= np.array(shape[::-1]) - 1)).all(1)
    return tuple(t[keep] for t in [j * ww + i, h, *q])


def detour(network):
    # Energy-decreasing similarity. No contribution from the edge itself
    # in a 2- or non-backtracking 3-hop path between its endpoints.
    if network.nnz == 0:
        return network
    g = network.copy().astype("f")
    g.data = np.exp(-g.data / np.float32(0.75))
    ii = np.repeat(np.arange(g.shape[0]), np.diff(g.indptr))
    jj = g.indices
    g2 = g @ g
    norm = g2.diagonal()

    def on(mat):
        return np.asarray(mat[ii, jj]).reshape(-1)

    two = on(g2)
    # Extract entries of g2@g on original edges, with immediate reversal removed.
    three = np.maximum(0, on(g2 @ g) - g.data * (norm[ii] + norm[jj] - g.data * g.data))
    out = network.copy()
    score = two + 0.32 * three
    out.data += 1.2 / (1.0 + 2.0 * score)
    return out


def tilt(g, z, shape):
    r, d, grad, side, _, q = z
    w = shape[1]
    ii = np.repeat(np.arange(g.shape[0]), np.diff(g.indptr))
    jj = g.indices
    dy = r[jj] // w - r[ii] // w
    dx = r[jj] % w - r[ii] % w
    length = np.hypot(dx, dy)
    h = d[jj] - d[ii]
    dv = (grad[ii] + grad[jj]) * 0.5
    scale = 1.0 + 0.2 * np.sum(dv * dv, axis=1)
    turn = np.sum((grad[ii] - grad[jj]) ** 2, 1)
    err = h - dy * dv[:, 0] - dx * dv[:, 1]
    cost = (
        (err**2 + 0.16 * turn) / (length * length * scale)
        + 0.015 * (h / length) ** 2
        + 0.03 * (q[ii] + q[jj])
    )
    w = g.copy()
    w.data = length * (
        0.12 + np.minimum(cost * 0.5, 10.0) ** 1.4 + (side[ii] * side[jj] < 0)
    )
    return w


def tangent_view(a, p, n, f):
    corner = np.minimum(
        np.asarray(a.shape[::-1]) - 256, np.maximum(0, np.floor(p).astype(int) - 128)
    )
    roi = a[tuple(slice(k, k + 256) for k in corner[::-1])]
    try:
        return retrace(roi, p, n, origin=corner, tangent=f[0], guide=f[1], extent=96)
    except Unsupported:
        return None


def penalty(z, sh, f, view):
    r, d, *_ = z
    if view is None:
        return np.zeros(len(r))
    xyz = (
        np.stack([2 * (r % sh[1] - BACK), 2 * (r // sh[1] - WIDTH), d - DEPTH], -1) @ f
    )
    uvw = xyz @ view.axes.T
    xy = uvw[:, [1, 0]].T * 0.5 + len(view.heights) // 2

    def sm(a):
        return nd.map_coordinates(a.astype("f"), xy, order=1, mode="constant")

    agreement = sm(view.valid & (view.agreement >= 2))
    deviation = abs(sm(view.heights) - uvw[:, 2])
    return np.clip((deviation - 1.6) / 2.0, 0.0, 1.0) * np.maximum(
        0, agreement * 2.0 - 1.0
    )


def adjusted(g, pen):
    ii = np.repeat(np.arange(g.shape[0]), np.diff(g.indptr))
    z = g.copy()
    z.data += 3.0 * np.maximum(pen[ii], pen[g.indices])
    return z


def relay(z, sh, f, view, modes):
    r, d, grad, side, conf, q = z
    h, w, D = sh
    if not len(r):
        return [None] * len(modes)
    rank = (
        (d - DEPTH) ** 2
        + 0.6 * ((r // w - WIDTH) ** 2 + (r % w - BACK) ** 2)
        + 0.25 * q
    )
    init = rank.argmin()
    if rank[init] > 16:
        return [None] * len(modes)
    g = graph(z, sh)
    if not g.nnz:
        return [None] * len(modes)
    if modes == ("bare",):
        weights = {"bare": g}
    else:
        weights = {}
        if "wide" in modes:
            weights["wide"] = g
        affine = tilt(g, z, sh)
        weights["tilt"] = affine
        biased = detour(affine)
        weights["round"] = biased
        weights["coupled"] = adjusted(biased, penalty(z, sh, f, view))
    # Equal support from a visited node of each contrast profile.
    # The value 0.2 yields 0.902.. before the one-sided interface discount.
    # Costs across the different graph variants have incompatible scales.
    result = []
    for mode in modes:
        costs = weights[mode]
        ids, price = flood(costs, r, sh, init)
        ok = ids >= 0
        result.append(
            (
                np.where(ok, d[ids] - DEPTH, 0.0),
                ok,
                np.where(ok, 0.2, np.inf),
                np.where(ok, side[ids], 0),
            )
        )
    return result


def coordinates(h, p, f, shape):
    row, col = axes()
    v = np.stack([col, row, h], -1) @ f + p
    return v, ((v >= 0) & (v <= np.asarray(shape[::-1]) - 1)).all(-1)


def merge(choices, p, f, shape, origin):
    seen = [q for q in choices if q is not None]
    if not seen:
        raise Unsupported("no candidate near seed")
    z, w, ds, valid = voter(seen)
    h, den, _, _ = clean(z, w, 0.95)
    if den[WIDTH, BACK] < 0.12 or abs(h[WIDTH, BACK]) > 4:
        raise Unsupported("no supported starting surface")
    i, j = axes()
    h -= h[WIDTH, BACK] * np.exp(-0.075 * (i * i + j * j))
    h[WIDTH, BACK] = 0.0
    pos, inside = coordinates(h, p, f, shape)
    keep = inside & (den > 0.58 * len(seen) / 3) & (abs(h) < DEPTH - 1)
    keep[WIDTH, BACK] = True
    score = den + 0.2 * (valid & (abs(ds - h) < 2.5)).sum(0)
    pad = ((LENGTH - WIDTH,) * 2, (LENGTH - BACK, 0))
    ok = bounded(*[np.pad(t, pad) for t in [h, keep, score]])[
        LENGTH - WIDTH : LENGTH + WIDTH + 1, LENGTH - BACK :
    ]
    return np.where(ok[..., None], pos + origin, -1).astype("<f4")


METHODS = ("bare", "wide", "tilt", "round", "coupled")


def inputs(tiles, origin, axis, sign):
    if (
        type(axis) is not int
        or axis not in (0, 1, 2)
        or type(sign) is not int
        or sign not in (-1, 1)
    ):
        raise ValueError("use axis 0,1,2 and sign -1,+1")
    if len(tiles) != 2 or not all(
        isinstance(t, np.ndarray)
        and t.dtype.kind == "u"
        and t.dtype.itemsize in (1, 2)
        and t.shape == (256,) * 3
        for t in tiles
    ):
        raise ValueError("use two adjacent 256³ uint8 or uint16 cubes")
    o = triple(origin, "origin")
    if np.any(o < 0) or np.any(o != np.floor(o)) or np.max(o) + 512 > 2**18:
        raise ValueError("invalid tile origin")
    return o.astype(int)


def join(tiles, axis):
    """Assemble two scans, preserving every input bit at mixed 8/16-bit faces.

    Paris 4 mixed pairs have compatible high bytes. Check adjacent-voxel
    correlation and residual first. An unrelated calibration requires a
    caller-supplied common scale before use.
    """
    a, b = tiles
    dim = 2 - axis
    if a.dtype.itemsize == b.dtype.itemsize:
        return np.concatenate(tiles, axis=dim), "native"

    def bytescale(t, side):
        plane = t.take(side, dim).astype(float)
        return plane / 256 if t.dtype.itemsize == 2 else plane

    x, y = bytescale(a, -1), bytescale(b, 0)
    if (
        min(x.std(), y.std()) < 1.0
        or np.corrcoef(x.ravel(), y.ravel())[0, 1] < 0.75
        or np.mean(abs(x - y)) > 32.0
    ):
        raise ValueError("incompatible mixed CT scales at shared face")
    stack = [
        t.astype("u2") * np.uint16(256) if t.dtype.itemsize == 1 else t for t in tiles
    ]
    return np.concatenate(stack, axis=dim), "uint8 times 256"


def inspect_strip(xyz, point, f, shape, origin):
    if xyz.shape != (2 * WIDTH + 1, BACK + LENGTH + 1, 3):
        raise ValueError("strip coordinates")
    padded = np.pad(
        xyz,
        ((LENGTH - WIDTH, LENGTH - WIDTH), (LENGTH - BACK, 0), (0, 0)),
        constant_values=-1.0,
    )
    return inspect(padded, point, f, shape, origin)


def variants(a, point, normal, origin, axis, sign, modes=("coupled",)):
    """Compute all requested treatments on the same sampled CT.

    Axes are XYZ. Paired arrays are ZYX, in increasing spatial order.
    A measured start in the departure tile is mandatory. No endpoint
    information or instance labels enter the estimator.
    """
    if not modes or set(modes) - set(METHODS) or len(set(modes)) != len(modes):
        raise ValueError("invalid traversal variants")
    n = unit(triple(normal, "normal"))
    p = triple(point, "seed") - origin
    start_min = np.eye(3, dtype="i")[axis] * (0 if sign == 1 else 256)
    if np.any(p < start_min + 4) or np.any(p > start_min + 251):
        raise ValueError("start must be in departure cube")
    if abs(n[axis]) > 0.80:
        raise Unsupported("steep")
    f = frame(axis, sign, n)
    b = sample(a, p, f)
    view = tangent_view(a, p, n, f) if "coupled" in modes else None
    evidence = {k: [] for k in modes}
    for broad in (False, True):
        requested = tuple(k for k in modes if (k != "bare") == broad)
        if not requested:
            continue
        for profile in PROFILES:
            z = candidates(b, profile, p, f, a.shape, broad=broad)
            if len(z[0]) > 130000:
                raise Unsupported("too many candidate layers")
            for k, v in zip(requested, relay(z, b.shape, f, view, requested)):
                evidence[k].append(v)
    out = {}
    meta = {}
    for k in modes:
        try:
            xyz = merge(evidence[k], p, f, a.shape, origin)
            metrics = inspect_strip(xyz, point, f, a.shape, origin)
            out[k] = xyz
            meta[k] = dict(
                profiles=sum(v is not None for v in evidence[k]), geometry=metrics
            )
            if k == "coupled":
                meta[k]["tangent_view_available"] = view is not None
        except Unsupported as e:
            meta[k] = dict(failure=str(e))
    return out, meta, f


def strip(tiles, origin, axis, sign, *, point=None, normal=None):
    """Propose an axial strip, optionally from one operator-supplied point."""
    o = inputs(tiles, origin, axis, sign)
    if (point is None) != (normal is None):
        raise ValueError("provide both seed and normal")
    auto = None
    if point is None:
        point, normal, auto = start(tiles, o, axis, sign)
    a, scale = join(tiles, axis)
    pred, notes, f = variants(a, point, normal, o, axis, sign)
    info = notes["coupled"]
    if "failure" in info:
        raise Unsupported(info["failure"])
    xyz = pred["coupled"]
    return xyz, dict(
        **info,
        alignment=scale,
        axis=axis,
        sign=sign,
        origin=o.tolist(),
        shape=list(a.shape),
        seed=triple(point, "seed").tolist(),
        normal=unit(triple(normal, "normal")).tolist(),
        auto=auto,
        frame=f.tolist(),
    )
