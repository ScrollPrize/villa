"""Build a portable CT review. Write only into a private local folder."""

from __future__ import annotations

import base64
import json

import numpy as np
from scipy import ndimage as ndi

from .page import TEMPLATE

FIELD = np.s_[24:105, 24:105]


def sections(a, point, origin, axes):
    # row, signed normal, column. Grayscale 0 is reserved for missing CT.
    matrix = axes[[1, 2, 0], ::-1].T * [2.0, 1.0, 2.0]
    offset = (point - origin)[::-1] - matrix @ [40, 128, 40]
    stack = ndi.affine_transform(
        a, matrix, offset, output_shape=(81, 257, 81), order=1,
        mode="constant", cval=np.nan, prefilter=False, output=np.float32,
    )
    low, high = np.percentile(a[::3, ::3, ::3], [1, 99.5])
    if high <= low or not np.isfinite([low, high]).all():
        raise ValueError("invalid display range")
    present = np.isfinite(stack)
    out = np.zeros(stack.shape, dtype="u1")
    scaled = (stack[present].astype(float) - low) / (high - low)
    out[present] = 1 + np.rint(254 * np.clip(scaled, 0, 1)).astype("u1")
    return out, [float(low), float(high)]


def heights(chart, point, axes):
    if chart is None:
        return []
    signed = (chart.xyz[FIELD].astype(float) - point) @ axes[2]
    return [round(float(x), 5) if v else None
            for x, v in zip(signed.flat, chart.valid[FIELD].flat, strict=True)]


def ranks(item):
    out = {}
    for k, v in item.decisions.items():
        priority = np.zeros((65, 65), int)
        priority.flat[v.order] = np.arange(len(v.order), 0, -1)
        out[k] = priority.ravel().tolist()
    return out


def document(record, a, origin, point, base, other, first):
    stack, limits = sections(a, point, origin, base.axes)
    data = {
        "record": record, "point": point.tolist(), "frame": base.axes.tolist(),
        "ct": heights(base, point, base.axes), "order": heights(other, point, base.axes),
        "flags": first.measurements.conflict.astype(int).ravel().tolist(),
        "rank": ranks(first), "range": limits,
        "data": base64.b64encode(stack).decode("ascii"),
    }
    if TEMPLATE.count("__PAYLOAD__") != 1:
        raise RuntimeError("invalid viewer template")
    raw = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return TEMPLATE.replace("__PAYLOAD__", raw.replace("<", r"\u003c")).encode("utf8")
