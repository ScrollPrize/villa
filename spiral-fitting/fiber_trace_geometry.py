"""Fiber geometry shared by VC3D annotation preprocessing and spiral fitting."""

import numpy as np


def nearest_fiber_line_indices(line_xyz, control_xyz):
    """Return each control's first nearest trace vertex under squared Euclidean distance."""
    result = np.empty(len(control_xyz), dtype=np.intp)
    unresolved = np.ones(len(control_xyz), dtype=bool)
    dtype = np.result_type(line_xyz, control_xyz)
    if (len(line_xyz) and len(control_xyz) > 1 and dtype in (np.float32, np.float64)
            and np.isfinite(line_xyz).all() and np.isfinite(control_xyz).all()):
        # Most recorded controls are exact vertices. Index the widest axis so
        # vertical traces are as easy to look up as horizontal ones.
        axis = np.argmax(np.ptp(line_xyz, axis=0))
        order = np.argsort(line_xyz[:, axis], kind='stable')
        ordered = line_xyz[order, axis]
        # Include every coordinate whose squared difference might underflow.
        # An exact vertex alone in this interval is the unique zero-distance hit.
        margin = np.sqrt(np.finfo(dtype).tiny)
        left = np.searchsorted(ordered, control_xyz[:, axis] - margin, side='left')
        right = np.searchsorted(ordered, control_xyz[:, axis] + margin, side='right')
        result[:] = order[np.minimum(left, len(order) - 1)]
        unresolved = (right - left != 1) | (line_xyz[result] != control_xyz).any(axis=1)

    # Keep NumPy's input-dtype distance and first-index ties for every other
    # control, using scratch for one trace rather than all control/vertex pairs.
    for i in np.flatnonzero(unresolved):
        result[i] = ((line_xyz - control_xyz[i]) ** 2).sum(axis=1).argmin()
    return result


def classify_fiber_hv(hv_classification, zyxs, *, min_z_fraction,
                      min_auto_certainty):
    """Return 'V', 'H', or None for one fiber polyline.

    Precedence: VC3D's manual H/V tag, then its automatic tag when the
    recorded certainty (0..1) reaches ``min_auto_certainty``, then a geometric
    fallback on the polyline itself: the strip is vertical when its z extent
    covers at least ``min_z_fraction`` of its path length, horizontal when the
    z extent covers at most ``1 - min_z_fraction`` of it, and untagged
    otherwise. These tags drive radial offsets.
    """
    hv = hv_classification if isinstance(hv_classification, dict) else {}
    manual = str(hv.get('manual_tag') or '').strip().upper()
    if manual in ('H', 'V'):
        return manual
    automatic = str(hv.get('automatic_tag') or '').strip().upper()
    if automatic in ('H', 'V'):
        try:
            certainty = float(hv.get('automatic_certainty', 0.0))
        except (TypeError, ValueError):
            certainty = 0.0
        if certainty >= min_auto_certainty:
            return automatic
    zyxs = np.asarray(zyxs, dtype=np.float64)
    if zyxs.ndim != 2 or len(zyxs) < 2:
        return None
    path_length = float(np.linalg.norm(np.diff(zyxs, axis=0), axis=-1).sum())
    if path_length <= 0.0:
        return None
    z_fraction = float(zyxs[:, 0].max() - zyxs[:, 0].min()) / path_length
    if z_fraction >= min_z_fraction:
        return 'V'
    if z_fraction <= 1.0 - min_z_fraction:
        return 'H'
    return None
