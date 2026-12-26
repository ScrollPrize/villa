"""Build a seed-connected medial chart. Coordinates and all returned distances are voxels."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from .geometry import Unsupported, survey, rays, grid, bounded, inspect
from .routes import layers


@dataclass(frozen=True)
class Result:
    xyz: np.ndarray
    valid: np.ndarray
    axes: np.ndarray
    measured: np.ndarray
    agreement: np.ndarray
    spread: np.ndarray
    support: np.ndarray
    heights: np.ndarray
    geometry: dict
    profiles: int


def avg(a, w, sig):
    return nd.gaussian_filter(a * w, sig) / (nd.gaussian_filter(w, sig) + 1e-8)


def voter(seen):
    """Choose a depth mode before combining. Incompatible votes have little influence."""
    ds = np.stack([e[0] for e in seen])
    valid = np.stack([e[1] for e in seen])
    costs = np.stack([e[2] for e in seen])
    side = np.stack([e[3] for e in seen])
    # The depth mode is computed separately on each ray.
    tally = np.zeros_like(ds)
    for j in range(len(ds)):
        scores = 0
        for i in range(len(ds)):
            scores += np.exp(-0.5 * ((ds[j] - ds[i]) / 2.1) ** 2) * valid[i]
        tally[j] = scores
    trusted = valid * (0.2 + 0.8 * np.exp(-0.65 * costs)) * (1 - 0.11 * abs(side))
    j = np.where(valid, tally + 0.16 * trusted, -1.0).argmax(axis=0)
    mode = np.take_along_axis(ds, j[None], axis=0)[0]
    mass = trusted * np.exp(-0.5 * ((ds - mode) / 1.75) ** 2)
    weight = mass.sum(0)
    z = (ds * mass).sum(0) / np.maximum(weight, 1.0e-6)
    return z, weight, ds, valid


def clean(z, weight, scale=1.0):
    """Downweight isolated excursions, then compensate part of the smoothing bias."""
    w = weight.copy()
    for _ in range(3):
        sm = avg(z, w, scale)
        w = weight / (1 + ((z - sm) / 1.5) ** 4)
    sm = avg(z, w, scale)
    den = nd.gaussian_filter(w, scale)
    n2 = avg(sm, den, scale)
    fit = sm + 0.58 * (sm - n2).clip(-1.0, 1.0)
    jitter = np.abs(fit - z)
    return fit, den, jitter, w


def assemble(candidates, shape, local, axes, origin, *, minimum=0.58):
    seen = [t for t in candidates if t is not None]
    if not seen:
        raise Unsupported("no material close to the start")
    depth, w, ds, valid = voter(seen)
    h, den, jitter, robust = clean(depth, w, 0.95)
    c = len(h) // 2
    if den[c, c] < 0.12 or abs(h[c, c]) > 4.0:
        raise Unsupported("anchor outside the supported layer")
    # Keep the survey point exact and taper its displacement within two grid cells.
    y, x = np.indices(h.shape)
    h -= h[c, c] * np.exp(-0.3 * ((y - c) ** 2 + (x - c) ** 2))
    h[c, c] = 0.0
    pos, inside = grid(shape, h, local, axes, origin)
    valid_count = valid.sum(0)
    stable = (valid & (abs(ds - h) < 2.5)).sum(0)
    span = np.max(np.where(valid, ds, -np.inf), 0) - np.min(
        np.where(valid, ds, np.inf), 0
    )
    span[valid_count < 2] = 0.0
    keep = inside & (den > minimum * len(seen) / 3) & (abs(h) < 127.0)
    keep[c, c] = True
    ok = bounded(h, keep, den + 0.2 * stable)
    xyz = np.where(ok[..., None], pos, np.float32(-1))
    metrics = inspect(xyz, local + origin, axes, shape, origin)
    return Result(
        xyz,
        ok,
        axes,
        valid_count.astype("u1"),
        stable.astype("u1"),
        span.astype("f"),
        den.astype("f"),
        h.astype("f"),
        metrics,
        len(seen),
    )


def retrace(
    a,
    point,
    normal,
    *,
    tangent=None,
    guide=None,
    origin=(0, 0, 0),
    kind="ct",
    extent=128,
    control=None,
):
    """Supply ZYX data, XYZ world coordinates and directions, and an even radius in voxels.

    control='one' or 'reentry' are research ablations. None is the default method.
    """
    if control not in (None, "one", "reentry"):
        raise ValueError("unknown control")
    local, origin, axes = survey(a, point, origin, normal, tangent, guide, extent)
    b = rays(a, local, axes, extent, kind)
    observed = layers(b, kind, local, axes, a.shape, allow_reentry=control == "reentry")
    if control == "one":
        observed = observed[:1]
    return assemble(observed, a.shape, local, axes, origin)
