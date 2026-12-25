"""Paired artificial contact, thinning, missing material and separated controls.

No scan-derived textures, language, inscription or real annotation is used.
Distances are voxel units of this hypothetical acquisition.
"""

from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from growpatch_retrace_order import compare, flags


def phantom(seed, reversed_depth, separation, condition):
    """Return CT, both analytic center surfaces, and the physical hole mask."""
    rng = np.random.default_rng(seed)
    n = 120
    z, y, x = np.ogrid[:n, :n, :n]
    u = x - n // 2
    v = z - n // 2
    sign = -1 if reversed_depth else 1
    noise = 0.7 * np.sin(0.14 * v) * np.sin(0.075 * u)
    mid = n // 2 + sign * (0.10 * u - 0.04 * v + 1.4 * (np.cos(u / 13) - 1) + noise)
    distance = u - 24 + 0.24 * v + 3 * np.sin(v / 15)
    # Each slab is approximately seven voxels thick. The spacing reaches
    # its minimum along a shallow diagonal, then opens back to 19 voxels.
    close = np.maximum(abs(distance) - 3, 0)
    spacing = separation + (19 - separation) * (1 - np.exp(-np.square(close / 6.5)))
    near = mid + sign * spacing
    span = (distance > -3) & (distance < 8)
    weak = span & (abs(v) < 35)
    missing = np.zeros_like(weak)
    amp = np.ones_like(mid)
    if condition == "thin":
        amp = np.where(weak, 0.33, 1.0)
    elif condition == "gap":
        missing = weak
    elif condition == "cut":
        missing = distance > 1.0
    elif condition != "intact":
        raise ValueError("condition")

    def slab(h):
        return np.clip(4.0 - abs(y - h), 0, 1)

    texture = 168 + 9 * np.cos(v * 0.8) + 8 * np.cos(u * 0.65 + v * 0.11)
    mu = (slab(mid) * amp * ~missing + slab(near)).clip(max=1) * texture
    ct = nd.gaussian_filter(mu, 0.94) + 24
    ct += rng.normal(0, 13, ct.shape)
    return (
        np.clip(np.rint(ct), 0, 255).astype("u1"),
        mid[:, 0],
        near[:, 0],
        missing[:, 0],
    )


def trial(seed, reverse, sep, condition):
    a, mid, other, hole = phantom(seed, reverse, sep, condition)
    s = -1 if reverse else 1
    out = compare(
        a,
        [60] * 3,
        [0, s, 0],
        tangent=[1, 0, 0],
        guide=[0, 0, 1],
        extent=52,
        controls=True,
    )
    i, j = np.indices((53, 53)) * 2 + 8
    region = (i - 60) ** 2 + (j - 60) ** 2 > 12**2
    absent = hole[i, j]
    for name, t in out.charts.items():
        selected = np.zeros_like(region) if t is None else t.valid & region
        height = 0 if t is None else t.xyz[:, :, 1].astype(float)
        good = selected & ~absent & (abs(height - mid[i, j]) <= 2.0)
        wrong = selected & (abs(height - other[i, j]) <= 2.0)
        if (good & wrong).any():
            raise RuntimeError("ambiguous targets")
        if name == "ct" and t is not None:
            mark = flags(t, out.charts["order"]) & region
        else:
            mark = np.zeros_like(region)
        yield dict(
            seed=seed,
            reverse=int(reverse),
            minimum=sep,
            condition=condition,
            method=name,
            known=int((region & ~absent).sum()),
            missing=int((region & absent).sum()),
            accepted=int(selected.sum()),
            correct=int(good.sum()),
            other=int(wrong.sum()),
            between=int((selected & ~good & ~wrong).sum()),
            over_hole=int((selected & absent).sum()),
            reviewed=int(mark.sum()),
            flagged_correct=int((mark & good).sum()),
            flagged_other=int((mark & wrong).sum()),
        )


def main():
    from .experiment import write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    rows = []
    for t in product(
        (144, 217), (False, True), (7, 9, 15), ("intact", "thin", "gap", "cut")
    ):
        rows.extend(trial(*t))
    print(len(rows), write(opt.output, rows))


if __name__ == "__main__":
    main()
