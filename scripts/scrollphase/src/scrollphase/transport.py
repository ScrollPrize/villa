"""Integrate the slope of a stack of nearby papyrus sheets, then follow one seeded interface."""

from __future__ import annotations

import ctypes as C
import importlib.machinery
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve


def basis(normal, tangent=None, guide=None):
    """Orthonormal rows [u, v, n] in XYZ. A guide may reverse v."""

    def unit(x):
        x = np.asarray(x, dtype=float)
        if (
            x.shape != (3,)
            or not np.isfinite(x).all()
            or not 1e-8 < np.linalg.norm(x) < 1e8
        ):
            raise ValueError("nonzero finite XYZ vector required")
        return x / np.linalg.norm(x)

    n = unit(normal)
    if tangent is None:
        tangent = np.eye(3)[int(np.argmin(abs(n)))]
    x = np.asarray(tangent, dtype=float)
    if x.shape != (3,):
        raise ValueError("tangent must be XYZ")
    x = unit(x - (n @ x) * n)
    y = np.cross(n, x)
    if guide is not None:
        agreement = y @ unit(guide)
        if abs(agreement) < 0.75:
            raise ValueError("tangent axes disagree")
        if agreement < 0:
            y = -y
    return np.stack([x, y, n])


def raster(data, seed, axes, span=96, step=2, depth=126):
    u = np.arange(-span, span + 1, step)
    r, c = np.meshgrid(u, u, indexing="ij")
    base = np.stack([c, r], axis=-1) @ axes[:2] + seed
    h = np.arange(-depth, depth + 1, dtype=np.float32)
    coords = [
        np.asarray(base[..., i, None], np.float32) + np.float32(axes[2, i]) * h
        for i in (2, 1, 0)
    ]
    a = nd.map_coordinates(
        data, coords, order=1, prefilter=False, output="f", mode="constant", cval=0.0
    ) * (1 / 255.0)
    return a, base


@lru_cache(None)
def graph(shape):
    h, w = shape
    x = np.arange(h * w).reshape(h, w)
    i = np.r_[x[:-1].ravel(), x[:, :-1].ravel()]
    j = np.r_[x[1:].ravel(), x[:, 1:].ravel()]
    m = i.size
    D = sp.coo_matrix(
        (
            np.tile([-1.0, 1.0], m),
            (np.repeat(np.arange(m), 2), np.stack([i, j], axis=-1).reshape(-1)),
        ),
        shape=(m, x.size),
    ).tocsr()
    L = D.T @ D
    return D, L, L @ L


def smooth(a, sigma):
    return nd.gaussian_filter(a, sigma, mode="nearest")


def sample(a, h):
    if (
        a.ndim != 3
        or a.shape[:2] != np.shape(h)
        or a.shape[2] < 2
        or not np.isfinite(h).all()
    ):
        raise ValueError("one finite index per depth profile required")
    x = np.clip(np.asarray(h, float), 0, a.shape[2] - 1)
    ix = np.minimum(x.astype(int), a.shape[2] - 2)
    b = np.arange(x.size)
    q = a.reshape(-1, a.shape[-1])
    a0 = q[b, ix.ravel()].reshape(x.shape).astype(float)
    a1 = q[b, ix.ravel() + 1].reshape(x.shape).astype(float)
    return a0 + (a1 - a0) * (x - ix)


@lru_cache(1)
def component_kernel():
    folder = Path(__file__).resolve().parent
    for ext in importlib.machinery.EXTENSION_SUFFIXES:
        path = folder / ("_discharge" + ext)
        if path.is_file():
            fn = C.CDLL(str(path)).sp_components
            fn.argtypes = [C.c_int] * 3 + [C.c_void_p] * 8
            fn.restype = C.c_int
            return fn
    raise RuntimeError("Build the bundled C++ backend with pip install .")


def split(
    cue,
    step=2,
    maxs=1.5,
    sw=0.18,
    pw=0.68,
    gw=0.35,
    dia=1,
    gap=2,
    gcost=0.05,
    bar=2.6,
    cut=0.18,
    blur=0.40,
    slope=1.14,
):
    r, c, d = cue.shape
    a = smooth(cue, (blur, blur, 0.5))
    b = a.reshape(-1, d)
    sel = (b[:, 1:-1] > b[:, :-2]) & (b[:, 1:-1] >= b[:, 2:]) & (b[:, 1:-1] >= cut)
    ray, idx = np.nonzero(sel)
    if not ray.size or ray.size > 500000:
        raise ValueError("empty or too dense a peak set")
    idx += 1
    p = b[ray, idx]
    dx = (
        0.5
        * (b[ray, idx + 1] - b[ray, idx - 1])
        / np.maximum(1e-5, 2 * p - b[ray, idx - 1] - b[ray, idx + 1])
    )
    h = (idx + dx.clip(-0.5, 0.5) - d // 2).astype("f")
    ptr = np.r_[0, np.cumsum(np.count_nonzero(sel, axis=1))].astype("i4")
    ids = np.zeros_like(ray, "i4")
    gy, gx, dd = np.gradient(a)

    def sample(x):
        return smooth(x, (0.87, 0.87, 2.6)).reshape(-1, d)[ray, idx]

    den = sample(dd * dd) + 0.00026
    x = np.clip(-slope * sample(gx * dd) / den, -3.0 * step, 3.0 * step)
    y = np.clip(-slope * sample(gy * dd) / den, -3.0 * step, 3.0 * step)
    opts = np.array([step, maxs, sw, pw, gw, dia, gap, gcost, bar], float)
    ray = ray.astype("i4")
    raw = [ptr, ray, h, p, x, y, opts, ids]
    for z, kind in zip(raw, ("i4", "i4", "f", "f", "f", "f", "d", "i4")):
        if z.ndim != 1 or not z.flags.c_contiguous or z.dtype != np.dtype(kind):
            raise ValueError("component array layout")
    n = component_kernel()(r, c, len(ray), *(z.ctypes.data for z in raw))
    if n <= 0:
        raise RuntimeError(f"component assembly failed ({n})")
    return {"h": h, "id": ids, "p": p, "x": x, "y": y, "ray": ray}


def group(
    pk, shape, step=2, radius=3.0, height=2.35, reward=0.5, offset=(0.0, 0.0, 0.0)
):
    r, c = shape
    ray, ids, h, p = [pk[k] for k in ["ray", "id", "h", "p"]]
    d2 = ((ray // c - r // 2) * step - offset[0]) ** 2 + (
        (ray % c - c // 2) * step - offset[1]
    ) ** 2
    votes = np.exp(-0.5 * (d2 / radius**2 + ((h - offset[2]) / height) ** 2)) * (
        0.5 + p * 0.5
    )
    sizes = np.bincount(ids)
    score = np.bincount(ids, weights=votes) * np.minimum(
        1.0, (sizes / (r * c * 0.55)) ** reward
    )
    if not np.any(score > 1.0e-3):
        raise ValueError("no credible crossing near the seed")
    winner = score.argmax()
    ix = ids == winner
    raw = np.zeros((r * c, 4), "f")
    for j, k in enumerate(["h", "p", "x", "y"]):
        raw[ray[ix], j] = pk[k][ix]
    return raw.reshape(r, c, 4).transpose(2, 0, 1)


def gradients(cue):
    a = smooth(cue, (0.52, 0.52, 0.58))
    gy, gx, gz = np.gradient(a)
    return [gz * gz, -gx * gz, -gy * gz]


def recover(
    cue,
    raw,
    init=None,
    step=2,
    plane=0.0001,
    slope=1.2,
    curv=0.28,
    weight=2.0,
    snap=0.36,
    range_z=3.55,
    base_w=0.07,
    clip=6.0,
    rounds=1,
):
    t, p, _, _ = raw
    h, w, d = cue.shape
    y, x = np.mgrid[:h, :w]
    rr = ((y - h // 2) ** 2 + (x - w // 2) ** 2) * step**2
    D, _L, H = graph((h, w))
    lock = 11.0 * np.exp(-0.5 * rr / 1.6**2) + 0.13 * np.exp(-0.5 * rr / 6.5**2)
    main = np.clip(p / 0.62, 0, 1) ** 1.25
    base = d // 2
    r = np.arange(d, dtype="f")[None, None, :] - base
    a = smooth(cue, (0.42, 0.42, 0.63))
    terms = gradients(cue)
    q = np.zeros_like(x, dtype=float) if init is None else init
    prior = np.minimum(1, main)
    bottom = curv * H

    # D if q is y,x then edge flux = (drow, dcol).
    def edges(t1, t2):
        return np.r_[
            ((t1[1:] + t1[:-1]) * 0.5).ravel(), ((t2[:, 1:] + t2[:, :-1]) * 0.5).ravel()
        ]

    zvar = np.zeros_like(x, dtype=float)
    for z, k, n, cons, hold in (
        (17, 3.0, 2, 0, 0.26),
        (8, 1.7, 2, 0.28, 0.73),
        (4, 1.0, 3, 1, 1),
    ):
        coef = [smooth(b, (k, k, z)) for b in terms]
        for j in range(n):
            den = sample(coef[0], q + base)
            conf = den / (den + 0.00085)
            gx, gy = [
                np.clip(slope * sample(b, q + base) / (den + 0.00021), -clip, clip)
                for b in coef[1:]
            ]
            w = base_w + (1.0 - base_w) * conf
            w0 = edges(w, w)
            g = edges(gy, gx)
            value = q
            lam = zvar
            if cons > 0:
                dz = r - q.astype("f")[..., None]
                sel = a * a * np.exp(-0.5 * (dz / range_z) ** 2)
                winner = sel.argmax(2)
                peak = winner - base
                best = sample(sel, winner)
                close = (
                    np.exp(-0.5 * ((r - peak.astype("f")[..., None]) / 2.0) ** 2)
                    * cue
                    * cue
                )
                zsum = close.sum(2)
                value = np.divide(
                    (close * r).sum(2), zsum, where=zsum > 1e-5, out=q.copy()
                )
                lam = cons * snap * np.clip(best / 0.37, 0, 1)
            fixed = hold * weight * prior
            M = (
                D.T @ D.multiply(w0[:, None])
                + bottom
                + sp.diags((lock + plane + lam + fixed).ravel())
            )
            rhs = D.T @ (w0 * g) + (lam * value + fixed * t).ravel()
            q = spsolve(M.tocsc(), rhs).reshape(h, -1)
            q = np.clip(q, -base + 1, base - 1)
    return q, {"pressure": conf, "snap": lam, "observed": sample(cue, q + base)}


def ramps(q, obs):
    val = nd.gaussian_filter(np.clip(obs * 1.8, 0, 1), 1.1)
    signs = []
    for sigma in (0.82, 2.0):
        z = nd.gaussian_filter(q, sigma)
        signs.append(np.hypot(*np.gradient(z)) / 2)
    rough = np.abs(q - nd.gaussian_filter(q, 1.25))
    return np.maximum(signs[1], signs[0] * 0.88) + rough * 0.12, val


def fence(q, obs, slope=1.45, limit=0.35, buffer=1, expand=4, info=None):
    if info is None:
        info = ramps(q, obs)
    ramp, val = info
    gate = (ramp <= slope) & (val >= limit)
    h, w = q.shape
    i, j = np.indices(q.shape)
    seed = (i - h // 2) ** 2 + (j - w // 2) ** 2 <= 2**2
    if buffer:
        gate = nd.minimum_filter(gate, size=buffer * 2 + 1)
    land = nd.binary_propagation(seed, mask=gate | seed)
    if expand > 0:
        land = nd.binary_dilation(land, iterations=expand)
    return land
