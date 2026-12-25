"""Infer a small local normal correction from CT texture alone.

The caller supplies a tangent chart sampled at voxel spacing. Every supported
control field contributes the same weight to a symmetric through-plane
template. Estimates are equivariant to reversal of depth order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter as blur
from scipy.ndimage import map_coordinates

STEP = 16
RADIUS = 5
NAMES = ("level", "square", "energy", "alignment", "cross")


@dataclass
class Section:
    features: np.ndarray
    valid: np.ndarray
    cover: np.ndarray


def measure(ct, valid):
    a = np.asarray(ct)
    v = np.asarray(valid)
    if (
        a.ndim != 3
        or len(a) % 2 == 0
        or len(a) < 11
        or a.shape[1:] != v.shape
        or v.dtype != bool
        or not v.any()
        or min(v.shape) < STEP
        or a.dtype not in (np.uint8, np.uint16)
    ):
        raise ValueError("odd stack of at least 11 unsigned planes and boolean support")
    size = STEP
    h, w = ((n + size - 1) // size for n in v.shape)
    padding = ((0, h * size - v.shape[0]), (0, w * size - v.shape[1]))

    def pool(a):
        return np.pad(a, padding).reshape(h, size, w, size).sum((1, 3), dtype="d")

    # No differences across gaps, even if invalid pixels contain nonzero data.
    ok = np.pad(v, (1, 1), mode="constant")
    core = v & ok[1:-1, :-2] & ok[1:-1, 2:] & ok[:-2, 1:-1] & ok[2:, 1:-1]
    cover = pool(core) / (size**2)
    support = blur(cover, 1.5, mode="constant")
    good = (cover > 0.5) & (support > 0.17)
    if not good.any():
        raise ValueError("insufficient supported surface")

    def avg(z):
        return blur(pool(z * core), 1.5, mode="constant") / np.maximum(
            1.0, support * size**2
        )

    planes = []
    for p in a:
        gray = p.astype("f") / np.iinfo(p.dtype).max
        dy, dx = np.gradient(gray)
        z = dy + 1j * dx
        theta = z * z
        weight = dy * dy + dx * dx
        four = theta * theta / (weight + 1.0e-10)
        planes.append(
            [
                avg(q)
                for q in (
                    gray,
                    gray**2,
                    weight,
                    theta.real,
                    theta.imag,
                    four.real,
                    four.imag,
                )
            ]
        )
    ff = np.stack(planes, axis=-1).transpose(1, 2, 3, 0)
    u = ff[..., 3] + 1j * ff[..., 4]
    z = ff[..., 5] + 1j * ff[..., 6]
    # Choose the one local fiber axis closest to chart horizontal.
    phi = np.angle(z.sum(-1))[..., None] / 4
    mass = ff[..., 2] + 1e-10
    f = np.stack(
        [
            ff[..., 0],
            ff[..., 1],
            np.sqrt(mass),
            np.real(np.exp(-2j * phi) * u) / mass,
            np.real(np.exp(-4j * phi) * z) / mass,
        ],
        axis=-1,
    )
    f[~good] = 0
    return Section(f, good, cover)


def band(sec, offset=0):
    ff = sec.features
    reach = ff.shape[2] // 2
    t = np.asarray(offset)
    if (
        t.shape not in ((), sec.valid.shape)
        or not np.isfinite(t).all()
        or np.max(abs(t)) > reach - RADIUS
    ):
        raise ValueError("band outside chart")
    if t.ndim == 0 and t == int(t):
        j = reach + int(t)
        return ff[:, :, j - RADIUS : j + RADIUS + 1]
    y, x = np.ogrid[: ff.shape[0], : ff.shape[1]]
    p = reach + np.broadcast_to(t, sec.valid.shape)
    u = np.floor(p).astype("i4")[..., None] + np.arange(-RADIUS, RADIUS + 1)
    f = (p - np.floor(p))[..., None, None]
    l = ff[y[:, :, None], x[:, :, None], u]
    r = ff[y[:, :, None], x[:, :, None], np.minimum(u + 1, 2 * reach)]
    return (1 - f) * l + f * r


def centered(a):
    return a - a.mean(-2, keepdims=True)


def fit(sections):
    """Learn depth-even contrasts. No scores, coordinates or annotations required."""
    table = []
    for sec in sections:
        x = centered(band(sec)[sec.valid])
        table.append([x.mean(0), np.square(x).mean(0)])
    if not table:
        raise ValueError("empty training set")
    mean, power = np.mean(table, axis=0)
    f = 0.5 * (mean + mean[::-1])
    scale = np.sqrt(power.mean(0) + 1e-10)
    if np.linalg.norm(f / scale) < 1e-4:
        raise ValueError("template has no contrast")
    return np.stack([f, np.broadcast_to(scale, f.shape)])


def scores(sec, model, search, injected=0):
    if (
        type(search) != int
        or search < 1
        or model.shape != (2, 2 * RADIUS + 1, len(NAMES))
        or not np.isfinite(model).all()
        or model[1].min() <= 0
    ):
        raise ValueError("model or search")
    mean, scale = model
    if not np.array_equal(mean, mean[::-1]) or not np.array_equal(scale, scale[::-1]):
        raise ValueError("asymmetric signature")
    tmpl = mean / scale
    length = np.linalg.norm(tmpl)
    if length <= 0:
        raise ValueError("empty signature")
    rows = []
    for d in range(-search, search + 1):
        b = band(sec, np.asarray(injected) + d)
        z = centered(b) / scale
        den = np.sqrt(1.0 + np.square(z).sum((-2, -1))) * length
        rows.append(np.stack([(z * tmpl).sum((-2, -1)) / den, b[..., RADIUS, 0]]))
    scores = np.stack(rows, axis=1)
    scores[:, :, ~sec.valid] = 0
    return scores


def estimate(sec, v):
    """Posterior mean under smoothness and a weak zero-displacement preference."""
    if (
        v.ndim != 3
        or v.shape[1:] != sec.valid.shape
        or len(v) % 2 == 0
        or not np.isfinite(v).all()
    ):
        raise ValueError("score dimensions")
    r = len(v) // 2
    d = np.arange(-r, r + 1)[:, None, None]
    w = sec.cover * sec.valid
    l = blur(w, 1.1, mode="constant")
    average = blur(v * w, (0, 1.1, 1.1), mode="constant") / np.maximum(1.0e-6, l)
    value = average - 0.004 * d * d
    q = np.exp((value - value.max(0)) * 16)
    u = (q * d).sum(0) / q.sum(0)
    s = blur(u * w, 0.7, mode="constant") / np.maximum(
        1.0e-6, blur(w, 0.7, mode="constant")
    )
    return np.where(sec.valid, np.clip(s, -r, r), 0.0)


def interpolate(field, valid, shape):
    if (
        field.shape != valid.shape
        or valid.dtype != bool
        or any((n + STEP - 1) // STEP != u for n, u in zip(shape, field.shape))
        or not np.isfinite(field).all()
    ):
        raise ValueError("shape or field")
    x = (np.indices(shape, dtype="f") + 0.5) / STEP - 0.5

    def interp(a):
        return map_coordinates(a.astype("f"), x, order=1, mode="nearest")

    den = interp(valid)
    return interp(field * valid) / np.maximum(den, 0.5)
