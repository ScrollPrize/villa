"""Context diagnostic for reader response near low-signal regions of a CT render.

Gap indicators are relative to each input, not ground truth or a classifier.
Grid distances are in eight-pixel cells. A shift never wraps at a boundary.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def average(x):
    """Crop incomplete margins, returning the mean per full eight-pixel cell."""
    a = np.asarray(x)
    if a.ndim < 2 or min(a.shape[-2:]) < 8:
        raise ValueError("grid")
    h, w = a.shape[-2] // 8, a.shape[-1] // 8
    return (
        a[..., : 8 * h, : 8 * w]
        .reshape(*a.shape[:-2], h, 8, w, 8)
        .mean((-3, -1), dtype=np.float64)
    )


def fields(ct, valid):
    if (
        ct.ndim != 3
        or ct.dtype not in (np.uint8, np.uint16)
        or len(ct) < 15
        or len(ct) % 2 != 1
        or ct.shape[1:] != valid.shape
        or valid.dtype != bool
    ):
        raise ValueError("native centered stack")
    k = len(ct) // 2
    slices = average(ct[k - 7 : k + 8])
    area = average(valid) == 1
    if not np.any(area):
        raise ValueError("no support")
    data = {}
    for name, image in [("seven", slices[4:11].mean(0)), ("maximum", slices.max(0))]:
        threshold = float(np.quantile(image[area], 0.1))
        low = area & (image <= threshold)
        distance = distance_transform_edt(~low)
        distance[~area] = np.nan
        data[name] = dict(
            image=image, threshold=threshold, distance=distance, count=int(low.sum())
        )
    return area, data


def fraction(x, share=0.1):
    """Give each tie at the boundary an equal share of the remaining pixels."""
    if not 0 < share <= 1 or x.ndim != 1 or x.size < 1 or not np.isfinite(x).all():
        raise ValueError("sample")
    mass = x.size * share
    cut = np.partition(x, x.size - int(np.ceil(mass)))[x.size - int(np.ceil(mass))]
    out = (x > cut).astype(float)
    equal = x == cut
    out[equal] = (mass - out.sum()) / equal.sum()
    return out, float(cut)


def _pair(m, dy, dx):
    h, w = m.shape
    if abs(dy) >= h or abs(dx) >= w:
        return None
    s = np.s_[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)]
    t = np.s_[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)]
    return s, t, m[s] & m[t]


def check(signal, m, field, step=12):
    d = field["distance"]
    if (
        signal.shape != m.shape
        or d.shape != m.shape
        or m.dtype != bool
        or m.ndim != 2
        or not m.any()
        or not np.isfinite(d[m]).all()
        or type(step) != int
        or step < 1
    ):
        raise ValueError("domain")
    x = signal[m]
    q, cut = fraction(x)
    near = d <= 2
    z = near[m]

    def mean(y):
        return float(y.mean()) if y.size else None

    def weighted(y, w):
        return float(np.sum(y * w) / np.sum(w)) if np.sum(w) > 0 else None

    top = weighted(z, q)
    at = weighted(z, x) if np.all(x >= 0) else None
    row = dict(
        n=len(x),
        threshold=field["threshold"],
        troughs=field["count"],
        low=mean(d[m] == 0),
        near=mean(z),
        top=top,
        decile=cut,
        weighted=at,
        enrichment=float(top - z.mean()),
        mean=mean(x),
        on=mean(x[d[m] == 0]),
        rim=mean(x[z & (d[m] > 0)]),
        mid=mean(x[~z & (d[m] <= 5)]),
        far=mean(x[d[m] > 5]),
    )
    changes = []
    for dy, dx in [(0, step), (0, -step), (step, 0), (-step, 0)]:
        pair = _pair(m, dy, dx)
        if pair is None:
            continue
        a, b, p = pair
        if not p.any():
            continue
        t = near[a][p]
        v, w = signal[a][p], signal[b][p]
        same = weighted(t, fraction(v)[0])
        other = weighted(t, fraction(w)[0])
        changes.append(
            dict(
                dx=dx, dy=dy, n=len(t), actual=same, shifted=other, effect=same - other
            )
        )
    row.update(
        shifts=len(changes), delta=mean(np.asarray([v["effect"] for v in changes]))
    )
    return row, changes
