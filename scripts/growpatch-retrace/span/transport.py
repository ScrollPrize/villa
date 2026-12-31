"""Estimate a common signed depth correction from overlapping CT profiles.

The sparse survey determines a smooth starting frame. Fit relative shifts
of neighboring CT profiles and integrate the measured motion, with exact
zero motion at every survey point. An optional weak absolute correction is
calibrated from the survey points alone. Coordinates are in voxels.
"""

import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn, idctn


def shift(z, h, w):
    """Sample at corrected depths by linear interpolation within the stored columns."""
    c = z.shape[-1] // 2
    lo = np.floor(h).astype(int)
    if c - w + lo.min() < 0 or c + w + lo.max() + 1 >= z.shape[-1]:
        raise ValueError("out of scan")
    f = (h - lo).astype("f")
    ix = lo[..., None] + np.arange(c - w, c + w + 2, dtype=int)
    t = np.take_along_axis(z, ix, axis=-1)
    return t[..., :-1] * (1 - f[..., None]) + t[..., 1:] * f[..., None]


def lap(v):
    return -nd.laplace(v, mode="nearest")


def integrate(links, target, trust, h, step, reg=0.24, tol=0.0003, maximum=50):
    """Solve the frozen quadratic with a cosine preconditioner on a Neumann grid."""

    def scatter(vec, out, dim):
        if dim == 0:
            out[1:, :] += vec
            out[:-1, :] -= vec
        else:
            out[:, 1:] += vec
            out[:, :-1] -= vec

    anchors = np.s_[::step, ::step]
    b = trust * (target - h) - reg * lap(lap(h))
    for dim, (g, w) in enumerate(links):
        scatter(w * g, b, dim)
    b[anchors] = 0.0

    def op(u):
        t = trust * u + reg * lap(lap(u))
        for dim, (g, w) in enumerate(links):
            scatter(w * np.diff(u, axis=dim), t, dim)
        t[anchors] = 0.0
        return t

    y, x = [2 - 2 * np.cos(np.pi * np.arange(n) / n) for n in h.shape]
    l = y[:, None] + x[None, :]
    winv = 1.0 / (
        np.mean(trust)
        + 0.0004
        + 0.5 * (np.mean(links[0][1]) + np.mean(links[1][1])) * l
        + reg * l * l
    )

    def pre(r):
        q = idctn(dctn(r, norm="ortho") * winv, norm="ortho")
        q[anchors] = 0.0
        return q

    out = np.zeros_like(h)
    r = b.copy()
    z = pre(r)
    p = z.copy()
    energy = float((r * z).sum())
    goal = max(tol * tol * energy, 1.0e-12)
    for i in range(maximum):
        if energy <= goal:
            break
        q = op(p)
        alpha = energy / max(float((p * q).sum()), 1.0e-20)
        out += alpha * p
        r -= alpha * q
        z = pre(r)
        num = float((r * z).sum())
        p = z + (num / energy) * p
        energy = num
    return out, i, float(energy / goal)


def moving(stack, h, sigma, center=0.0, width=9):
    """Local optical flow in the depth direction. Estimate relative, never absolute, height."""
    g = shift(stack, h, width)
    b = np.gradient(g, axis=-1)
    window = np.exp(
        -0.5 * ((np.arange(-width, width + 1) - center) / sigma) ** 2
    ).astype("f")
    out = []
    for dim in range(2):
        i, j = (np.s_[:-1], np.s_[1:]) if dim == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        a = 0.5 * (b[i] + b[j])
        error = g[j] - g[i]
        power = (a * a * window).sum(-1)
        residual = (error * a * window).sum(-1)
        shift0 = -residual / (power + 0.003)
        cost = ((error + shift0[..., None] * a) ** 2 * window).sum(-1)
        weight = 0.10 + 0.9 * (power / (power + 0.015)) / (1 + cost / 0.25)
        prediction = shift0.clip(-2.0, 2.0)
        out.append((prediction.astype(float), weight.astype(float)))
    return out


def condition(ct, step):
    data = ct.astype("f") / np.float32(248.0)
    anchor = data[::step, ::step].mean((0, 1))
    c = len(anchor) // 2
    pref = nd.gaussian_filter1d(anchor, 1.0)
    mean = np.clip(float(pref[c - 4 : c + 5].argmax() - 4), -3, 3)
    return data, mean


def snap(ct, center, h, scale):
    smooth = nd.gaussian_filter(ct, (0.55, 0.55, 1.6))
    g = shift(smooth, h, 9)
    steps = (np.arange(-9, 10) - center).astype("f")
    likelihood = g - 0.36 * (steps / scale) ** 2
    k = likelihood.argmax(-1)
    return h + k - 9 - center


def solve(
    raw,
    step,
    *,
    pin=0.002,
    measure=0.0,
    bend=0.35,
    stages=(5.0, 4.0, 3.5, 3.5),
    report=None,
):
    data, center = condition(raw, step)
    h = np.zeros(raw.shape[:2], float)
    coarse = nd.gaussian_filter(data, (0.55, 0.55, 1.1))
    fine = nd.gaussian_filter(data, (0.38, 0.38, 0.65))
    for itr, sigma in enumerate(stages):
        stack = coarse if itr < 2 else fine
        link = moving(stack, h, sigma, center)
        if measure:
            w = pin + measure
            t = snap(data, center, h, 5.0)
            prior = t * measure / w
        else:
            w = pin
            prior = 0
        upd, n, res = integrate(link, prior, w, h, step, reg=bend)
        h = np.clip(h + 0.85 * upd.clip(-4.0, 4.0), -13.0, 13.0)
        h[::step, ::step] = 0
        if report is not None:
            report.append(dict(cg=n, res=res, update=float(np.max(abs(upd)))))
    return h
