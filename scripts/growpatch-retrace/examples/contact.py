"""A reproducible surrogate, deliberately without any historical ink or scan data."""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from growpatch_retrace import retrace, Unsupported
from growpatch_retrace.mesh import write
from growpatch_retrace.geometry import cells

ORIGIN = np.array([100, 200, 300])
NORMAL = [0, 1, 0]
COLUMN = [1, 0, 0]
ROW = [0, 0, 1]


def sample(seed=7, gap=0.0, shadow=False, noise=9.0, size=112, reverse=False):
    """Two wavy sheets. Their CT bands fuse near x=0.73*size at zero gap.

    Both thicknesses are 7 voxels. Mid-surfaces at a normal separation of
    7+gap have no air at zero gap. The compressed band runs diagonally.
    """
    rng = np.random.default_rng(seed)
    c = size // 2
    z, y, x = np.ogrid[:size, :size, :size]
    u = (x - c) * (1 - 2 * int(reverse))
    v = z - c
    top = (
        c
        + 0.09 * u
        + 0.07 * v
        + 2.6 * (1 - np.cos(0.085 * u))
        + 1.35 * np.sin(0.087 * v) * np.sin(0.11 * u)
    )
    dist = np.abs(u - 0.23 * size - 0.24 * v)
    spacing = (
        7.0 + gap + 10.0 * (1.0 - np.exp(-((np.maximum(dist - 5.0, 0) / 11.0) ** 2)))
    )
    bottom = top + spacing
    layer = lambda h: np.clip(4.0 - abs(y - h), 0, 1).astype("f")
    base = layer(top)
    if shadow:
        base = base * np.where((u > 18) & (u < 27) & (abs(v) < 21), 0.13, 1)
    # A faint longitudinal texture changes along x. CT blur, quantization and
    # white noise follow sheet construction. Truth is analytic, never fitted.
    contrast = 181 + 12 * np.sin(v * 0.87) + 6 * np.sin(0.63 * u + 0.28 * v)
    ct = gaussian_filter((base + layer(bottom)).clip(0, 1) * contrast, 0.92) + 22
    ct += rng.normal(0, noise, ct.shape)
    return (
        np.clip(np.rint(ct), 0, 255).astype("u1"),
        ORIGIN + c,
        top[:, 0, :],
        bottom[:, 0, :],
    )


def check(variant, **options):
    a, point, t, b = sample(**options)
    c = len(a) // 2
    extent = c - 8
    mask = np.ones((extent + 1, extent + 1), bool)
    z, x = np.indices(mask.shape) * 2 + c - extent
    truth = t[z, x]
    other = b[z, x]
    for control in ("plane", "one", "reentry", None):
        try:
            if control == "plane":
                h = np.ones_like(truth) * c
                retain = mask
            else:
                out = retrace(
                    a,
                    point,
                    NORMAL,
                    origin=ORIGIN,
                    tangent=COLUMN,
                    guide=ROW,
                    extent=extent,
                    control=control,
                )
                h = out.xyz[..., 1] - ORIGIN[1]
                retain = out.valid
            err = abs(h - truth)
            yield dict(
                scenario=variant,
                method=control or "retrace",
                total=mask.size,
                keep=int(retain.sum()),
                quads=int(cells(retain).sum()),
                within2=int(((err <= 2.0) & retain).sum()),
                nearer_other=int(((abs(h - other) < err) & retain).sum()),
                mae=float(np.mean(err[retain])),
                p95=float(np.quantile(err[retain], 0.95)),
            )
        except Unsupported as e:
            yield dict(
                scenario=variant,
                method=control or "retrace",
                total=mask.size,
                keep=0,
                quads=0,
                within2=0,
                nearer_other=0,
                mae=None,
                p95=None,
                reason=str(e),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", type=Path, help="create a fresh demonstration directory")
    ns = p.parse_args()
    if ns.demo is not None:
        ns.demo.mkdir(parents=True, exist_ok=False)
        a, pt, t, b = sample()
        np.save(ns.demo / "contact.npy", a)
        trace = retrace(
            a, pt, NORMAL, origin=ORIGIN, tangent=COLUMN, guide=ROW, extent=48
        )
        digest = write(ns.demo / "example", trace, a, pt, ORIGIN, "ct", "demo", 7.91)
        print(digest)
        return
    for name, params in [
        ("open", dict(gap=6.0)),
        ("touch", dict()),
        ("reversed", dict(reverse=True)),
        ("occluded", dict(shadow=True)),
        ("noisy", dict(noise=30.0)),
        ("overlap", dict(gap=-2.0)),
    ]:
        for rec in check(name, **params):
            print(json.dumps(rec, sort_keys=True))


if __name__ == "__main__":
    main()
