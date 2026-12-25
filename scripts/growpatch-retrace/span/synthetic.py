"""Surrogate only. No public mesh, intensity or historical labels are required."""

import json
import numpy as np
from .surface import interpolate
from .proposal import propose, METHODS
from .measure import compare_geometry


def case(name):
    if name not in ("bend", "contact", "shadow", "flat", "wider", "contrast"):
        raise ValueError(name)
    step = 32
    size = 6 * step + 1
    y, x = np.indices((size, size))
    truth = 2.3 * np.sin(x * 0.12) * np.cos(y * 0.085) + 1.20 * np.sin(
        (x - 2 * y) * 0.046
    )
    if name == "flat":
        truth *= 0.0
    truth += 0.0008 * (x - 80) ** 2 + 0.003 * x + 0.004 * y
    actual = np.stack((2 * x + 24, 2 * y + 24, 45 + truth), axis=-1)
    survey = actual[::step, ::step].astype("<f4")
    q, n = interpolate(survey, step)
    delta = ((actual - q) * n).sum(-1)
    gap = 8.0 if name == "contact" else 14.0
    width = 4.4 if name == "wider" else 3.2
    spacing = gap + 4.5 * (np.sin(0.035 * y + 0.04 * x) ** 2)
    d = np.arange(-24, 25) - delta[..., None]
    strength = 170 + 27 * np.sin(0.11 * x) + 18 * np.cos(0.23 * y)
    if name == "shadow":
        strength[(abs(x - 88) < 9) & (abs(y - 75) < 50)] *= 0.08
    if name == "contrast":
        strength *= 0.50

    def profile(s):
        return 1.0 / (1.0 + np.exp((abs(s) - width) / 0.74))

    target = profile(d) * strength[..., None]
    other = (profile(d + spacing[..., None]) + profile(d - spacing[..., None])) * 154
    rng = np.random.default_rng(313)
    ct = (target + other + 17 + rng.normal(0, 6, d.shape)).clip(0, 248).astype("f")
    return q, n, ct, step, survey, actual


def measurements():
    for kind in ("bend", "contact", "shadow", "flat", "wider", "contrast"):
        q, n, ct, step, a, real = case(kind)
        for method in METHODS:
            surf = propose(q, n, ct, step, a, method)
            r, _ = compare_geometry(surf.xyz, real, n, method, step)
            yield dict(
                scenario=kind,
                **r,
                scale=surf.report["scale"],
                max_normal_step=surf.report["max_normal_step"],
            )


if __name__ == "__main__":
    for r in measurements():
        print(json.dumps(r, sort_keys=True), flush=True)
