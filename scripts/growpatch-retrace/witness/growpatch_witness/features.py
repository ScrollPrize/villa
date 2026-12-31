"""Bounded features computed wholly from the query CT and ordinary paired growth."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from growpatch_retrace_order import flags

from . import gradient
from .return_path import R2, RING, EXT, layers

BASIC = (
    "constant", "radius", "weak", "spread", "thin", "step", "bottleneck",
    "rough", "displaced", "absent", "near_conflict", "strong_conflict",
)
RETURN = (
    "competitor", "margin", "unreachable", "outward_cost", "near_competitor",
    "isolated_competitor",
)
NAMES = BASIC + RETURN


@dataclass(frozen=True)
class Measurements:
    valid: np.ndarray
    conflict: np.ndarray
    x: np.ndarray
    bottleneck: np.ndarray
    step: np.ndarray


def smooth(x, valid):
    def blur(a):
        return nd.gaussian_filter(a.astype(float), 2.0, mode="constant")
    return blur(np.where(valid, x, 0)) / np.maximum(blur(valid), 1e-9)


def measure(volume, origin, base, other):
    valid = base.valid[EXT] & RING
    conflict = flags(base, other)[EXT] & valid
    xy = base.xyz[EXT]
    cost, step = gradient.measure(volume, origin, base.axes[2], xy)
    cost1 = np.clip(np.nan_to_num(cost), 0, 1)
    step1 = np.clip(np.nan_to_num(step), 0, 1)
    absent = valid if other is None else (valid & ~other.valid[EXT])
    separated = conflict & ~absent
    high = np.zeros_like(cost)
    if separated.any():
        depth = (xy[separated].astype(float) - other.xyz[EXT][separated]) @ base.axes[2]
        high[separated] = np.minimum(abs(depth) / 16.0, 1.0)

    wave = layers(volume, origin, base)
    margin, reach, wins, travel, present = wave.mean(0)
    fields = [
        np.ones_like(cost), np.sqrt(R2) / 64.0,
        1 - base.agreement[EXT].astype(float) / 3.0,
        np.minimum(base.spread[EXT].astype(float) / 10.0, 1.0),
        1 - np.minimum(base.support[EXT].astype(float) / 2.5, 1.0),
        step1, cost1, smooth(step1, valid),
        separated, absent, smooth(conflict, valid), high,
        wins, margin, 1 - reach, travel / 40.0, smooth(wins, valid),
        wins * (1 - conflict.astype(float)),
    ]
    x = np.stack(fields, axis=-1)
    if x.shape != (*RING.shape, len(NAMES)) or not np.isfinite(x[valid]).all():
        raise ValueError("invalid return diagnostics")
    x[~valid] = 0
    return Measurements(valid, conflict, x, cost, step)
