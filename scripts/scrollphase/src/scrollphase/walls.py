"""Track the medial plane even at contact with another sheet.

Only apply to a medial surface with voxels and local contrast similar to
the historical Paris 4 cubes. A recto boundary has a different phase.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from .flow import cut as integer_cut
from .transport import sample, smooth


def normalize(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-4)


def raw_rays(ct, q, seed, frame, step=2, rad=20, local=1.0, sig=0.90):
    h, w = q.shape
    y, x = np.mgrid[:h, :w]
    center = seed + np.stack(((x - w // 2) * step, (y - h // 2) * step, q), -1) @ frame
    gy, gx = np.gradient(smooth(q, 1.6) / step)
    axis = normalize(np.stack((-gx * local, -gy * local, np.ones_like(q)), -1))
    normal = axis @ frame
    z = np.arange(-rad, rad + 1, dtype="f")
    ix = [center[..., i, None] + normal[..., i, None] * z for i in (2, 1, 0)]
    a = nd.map_coordinates(ct, ix, order=1, prefilter=False, output="f", mode="nearest")
    mask = 1.0
    for u, n in zip(ix, ct.shape):
        mask = mask * (
            (u[..., rad - 7] >= 0)
            & (u[..., rad + 7] >= 0)
            & (u[..., rad - 7] < n - 1)
            & (u[..., rad + 7] < n - 1)
        )
    aa = np.percentile(ct[::3, ::3, ::3], [1.0, 99.5])
    a = (a - np.float32(aa[0])) / max(1, float(np.ptp(aa)))
    # approximate displacement at fixed tangent coordinates
    factor = (1 + (gx**2 + gy**2) * local) / np.sqrt(1 + (gx**2 + gy**2) * local**2)
    return smooth(a, (sig, sig, 0.85)), np.minimum(2.0, factor), mask


def sides(a, level=0.40):
    rad = a.shape[-1] // 2

    def distance(s):
        dark = s < level
        o = np.argmax(dark, -1)
        q0 = sample(s, o)
        q1 = sample(s, o - 1)
        val = np.where(
            dark.any(-1),
            o - np.clip((level - q0) / (q1 - q0 + 1.0e-5), 0, 1),
            rad + 0.5,
        )
        return np.maximum(val, 0.0)

    return distance(a[..., rad::-1]), distance(a[..., rad:])


def links(h, w, scales):
    a = np.arange(h * w).reshape(h, w)
    src = []
    dst = []
    weights = []
    for d, m in scales:
        if not isinstance(d, int) or d < 1 or not np.isfinite(m) or m < 0:
            raise ValueError("expected positive offsets and nonnegative link costs")
        for orientation, (u, v) in enumerate(
            [
                (a[:-d], a[d:]),
                (a[:, :-d], a[:, d:]),
                (a[:-d, :-d], a[d:, d:]),
                (a[:-d, d:], a[d:, :-d]),
            ]
        ):
            src.append(u.ravel())
            dst.append(v.ravel())
            weights.append(
                np.full(u.size, m * (0.62 if orientation >= 2 else 1), float)
            )
    if not src:
        return np.empty(0, int), np.empty(0, int), np.empty(0, float)
    return np.concatenate(src), np.concatenate(dst), np.concatenate(weights)


def cut(unary, a, b, wt):
    # objective sum_i U_i(L_i) + sum_ij wt * ((a_i + L_i b_i) - (a_j + L_j b_j))^2
    # b_i >= 0, so each mixed term is submodular.
    if a.ndim != 2 or not a.size or b.shape != a.shape or unary.shape != a.shape:
        raise ValueError("matching nonempty arrays required")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (b < 0).any():
        raise ValueError("unordered")
    shape = a.shape
    h, w = shape
    a = a.ravel().astype(float)
    b = b.ravel().astype(float)
    i, j, e = links(h, w, wt)
    d = a[i] - a[j]
    c = e * b[i] * b[j]
    u = unary.ravel().astype(float).copy()
    np.add.at(u, i, e * b[i] * (2 * d + b[i]) - c)
    np.add.at(u, j, e * b[j] * (-2 * d + b[j]) - c)

    if (
        not np.isfinite(u).all()
        or not np.isfinite(c).all()
        or max(abs(u).max(), abs(c).max(initial=0)) > 1e6
    ):
        raise ValueError("non-finite or excessively large surface cost")
    scale = 10_000_000
    unary = np.rint(u * scale).astype(np.int64)
    boundary = np.rint(c * scale).astype(np.int64)
    _, selection = integer_cut(unary, [(i, j, boundary)], [], 0)
    return selection.reshape(shape)


def medial(q, ct, seed, frame, level=0.39, thick=6.4, maxwall=9.5):
    """Anchor each side to the nearest material boundary. Couple the alternatives.

    Two coincident choices cost the same. At a split surface the absolute
    continuation and a weak displacement penalty decide which side to keep.
    Returns a proposed surface and the raw amount of movement for auditing.
    """
    v, fac, ok = raw_rays(ct, q, seed, frame, sig=0.5)
    rad = v.shape[-1] // 2
    left, right = sides(v, level)
    y, x = np.indices(q.shape)
    rr = ((y - q.shape[0] // 2) ** 2 + (x - q.shape[1] // 2) ** 2) * 4.0
    band = left + right
    common = np.clip((band - thick - 2.0) / 1.45, 0, 1)
    split = 0.5 * np.maximum(0, band - thick) * common
    middle = 0.5 * (right - left)
    trust = (
        np.clip((band - 2) / 2, 0, 1)
        * np.clip((v[..., rad] - 0.24) / 0.17, 0, 1)
        * ok
        * (-np.expm1(-0.5 * rr / 3.2**2))
    )
    trust *= np.clip((maxwall + 2.0 - np.minimum(left, right)) / 2.0, 0, 1)
    a = middle - split
    b = middle + split
    # A single visible wall is useful in very thick bands.
    sure = np.clip((maxwall + 0.85 - np.maximum(left, right)) / 2.0, 0, 1)
    close = np.where(left <= right, a, b)
    atten = trust * fac * (0.74 + 0.26 * common)
    weight = common * (1.0 - sure)
    a = np.clip((a * (1.0 - weight) + weight * close) * atten, -7, 7)
    b = np.clip((b * (1.0 - weight) + weight * close) * atten, -7, 7)
    base = q - 0.12 * smooth(q, 2.0)
    target = 0.14 * (b**2 - a**2)
    bit = cut(target, base + a, np.maximum(0, b - a), [(1, 1.0), (2, 0.24), (4, 0.04)])
    delta = smooth(np.where(bit, b, a) * trust, 0.69)
    return q + delta, delta
