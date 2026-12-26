"""Corrected development variants. No new-case inference depends on this module.

Only the 16 development examples and the three named failures were used to
inspect these alternatives. The prototype's invalid early union routine is
excluded. Use the checked partition and the original control for comparisons.
"""

import time
import numpy as np
from scipy import ndimage as nd
from growpatch_retrace import geometry as geo, routes, solver
from growpatch_retrace_order.trace import partition as groups, prepare as engine


def process(
    z,
    shape,
    local,
    axes,
    size,
    modes=("ct", "forest", "union", "ban", "veto", "mix"),
    *,
    debug=False,
):
    prep = engine(z, shape, local, axes, size)
    if prep is None:
        return dict.fromkeys(modes), ()
    z, G, start = prep
    ray, d, grad, side, conf, q = z
    h, w, D = shape

    def upper(ids, price):
        ok = ids >= 0
        return np.where(ok, d[ids] - D // 2, 0.0), ok, price, np.where(ok, side[ids], 0)

    def run(H, re=False):
        return routes.flood(H, ray, shape, start, allow_reentry=re)

    before = time.monotonic()
    lab = groups(G, ray)
    root = lab[start]
    sel = lab == root
    at = np.full(h * w, -1, "i4")
    at[ray[sel]] = np.flatnonzero(sel)
    assert (at >= 0).sum() == sel.sum()
    alt = at[ray]
    votes = np.bincount(lab[(alt >= 0) & (abs(d - d[alt]) >= 6)], minlength=len(lab))
    others = votes[lab]
    timing = (
        len(ray),
        G.nnz,
        sel.sum(),
        (others >= 64).sum(),
        round(time.monotonic() - before, 3),
    )
    if debug:
        print(timing, flush=True)
    ids, price = run(G)
    result = {}
    for key in modes:
        if key == "ct":
            result[key] = upper(ids, price)
        elif key == "reentry":
            result[key] = upper(*run(G, True))
        elif key == "forest":
            v = at.reshape(h, w)
            # Give all forest points the same cost as a well-supported edge.
            result[key] = upper(v, np.where(v >= 0, 0.18, np.inf))
        elif key in ("union", "mix"):
            v = at.reshape(h, w)
            take = v >= 0
            if key == "mix":
                take &= (ids < 0) | (others[ids] >= 64)
            result[key] = upper(np.where(take, v, ids), np.where(take, 0.18, price))
        elif key in ("ban", "veto"):
            exclude = others >= (64 if key == "veto" else 12)
            if not np.any(exclude[ids[ids >= 0]]):
                result[key] = upper(ids, price)
            else:
                H = G.copy()
                H.data[exclude[H.indices]] = 0
                H.eliminate_zeros()
                result[key] = upper(*run(H))
        else:
            raise ValueError(key)
    return result, timing


def fragments(
    a, p, f, o, modes=("ct", "forest", "union", "ban", "veto", "mix"), *, debug=False
):
    local, org, axes = geo.survey(a, p, o, f[2], f[0], f[1], 128)
    b = geo.rays(a, local, axes, 128, "ct")
    obs = []
    for blur, level, half, limit in routes.PROFILES:
        g = nd.gaussian_filter(b, (blur, blur, 0.74))
        z = routes.walls(g, level, half, limit)
        profile, _ = process(z, b.shape, local, axes, a.shape, modes, debug=debug)
        obs.append(profile)
    out = {}
    for key in modes:
        try:
            out[key] = solver.assemble([s[key] for s in obs], a.shape, local, axes, org)
        except geo.Unsupported:
            out[key] = None
    return out


def exclude(
    G,
    lab,
    z,
    shape,
    pick,
    source,
    *,
    gap=13.5,
    radius=32,
    quota=0.60,
    limit=64,
    beyond=True,
):
    h, w, D = shape
    ray, d, slope, side, conf, q = z
    near = ((ray // w - h // 2) ** 2 + (ray % w - w // 2) ** 2) <= (radius / 2) ** 2
    lower = np.full(h * w, -np.inf)
    upper = np.full(h * w, np.inf)
    for sign in (1, -1):
        ref = pick.ravel()[ray]
        overlap = near & (ref >= 0)
        enough = overlap & ((d - d[ref]) * sign >= gap)
        count = np.bincount(lab[overlap], minlength=len(ray))
        support = np.bincount(lab[enough], minlength=len(ray))
        cond = (support >= limit) & (support >= quota * count)
        cond[lab[source]] = False
        if sign > 0:
            np.minimum.at(upper, ray[cond[lab]], d[cond[lab]] - 2.0)
        else:
            np.maximum.at(lower, ray[cond[lab]], d[cond[lab]] + 2.0)
    ban = (d >= upper[ray]) | (d <= lower[ray])
    protected = lab == lab[source]
    if not beyond:
        ban = ((d >= upper[ray]) & (d <= upper[ray] + 4)) | (
            (d <= lower[ray]) & (d >= lower[ray] - 4)
        )
    return ban & ~protected


def profile(z, shape, local, axes, size, modes):
    prep = engine(z, shape, local, axes, size)
    if prep is None:
        return dict.fromkeys(("ct", *modes))
    z, G, start = prep
    ray, d, grad, side, conf, q = z
    h, w, D = shape

    def upper(ids, price):
        ok = ids >= 0
        return np.where(ok, d[ids] - D // 2, 0.0), ok, price, np.where(ok, side[ids], 0)

    def run(H):
        return routes.flood(H, ray, shape, start)

    lab = groups(G, ray)
    root = lab[start]
    sel = lab == root
    at = np.full(h * w, -1, "i4")
    at[ray[sel]] = np.flatnonzero(sel)
    assert (at >= 0).sum() == sel.sum()
    ids, price = run(G)
    result = {"ct": upper(ids, price)}
    cache = {}
    for key, opts in modes.items():
        opts = dict(opts)
        ref = at if opts.pop("root", False) else ids
        ban = exclude(G, lab, z, shape, ref, start, **opts)
        if not np.any(ban[ids[ids >= 0]]):
            result[key] = result["ct"]
        else:
            ix = np.packbits(ban).tobytes()
            if ix not in cache:
                H = G.copy()
                H.data[ban[H.indices]] = 0
                H.eliminate_zeros()
                cache[ix] = upper(*run(H))
            result[key] = cache[ix]
    return result


MODES = dict(
    rank={},
    guard=dict(root=True),
    loose=dict(gap=10),
    simple=dict(beyond=False),
    strict=dict(quota=0.8, radius=24),
    wall=dict(root=True, gap=15, radius=40),
)


def choices(a, p, f, o, modes=MODES):
    local, org, axes = geo.survey(a, p, o, f[2], f[0], f[1], 128)
    b = geo.rays(a, local, axes, 128, "ct")
    obs = []
    for blur, level, half, limit in routes.PROFILES:
        g = nd.gaussian_filter(b, (blur, blur, 0.74))
        z = routes.walls(g, level, half, limit)
        obs.append(profile(z, b.shape, local, axes, a.shape, modes))
    out = {}
    for key in ["ct", *modes]:
        try:
            out[key] = solver.assemble([s[key] for s in obs], a.shape, local, axes, org)
        except geo.Unsupported:
            out[key] = None
    return out
