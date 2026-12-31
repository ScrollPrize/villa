"""Grow a surface directly from CT, a seed and its local orientation.

Estimate medial planes with three choices of CT bandwidth and wall spacing.
Select a group that agrees in depth before combining the proposals. This is a
local surface estimator. It has no learned model and does not identify ink.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from .grow import trace, write
from .io import digest, read_box
from .transport import basis, smooth

PROFILES = (
    {"level": 0.425, "step": 3.35, "mix": 0.8, "blur": 0.85, "split": 2.0},
    {"level": 0.38, "step": 3.7, "mix": 0.95, "blur": 1.16, "split": 2.0},
    {"level": 0.50, "step": 2.91, "mix": 0.83, "blur": 0.68, "split": 1.2},
)


def ridge(a, level=0.425, step=3.35, mix=0.80, blur=0.85, split=2.0):
    # Signed profile crosses the wall at t1/t2. Move each interface inward
    # by the same *normal* distance projected to the column, not a fixed Y gap.
    lo, hi = np.percentile(a[::3, ::3, ::3], [1, 99.5])
    if hi - lo < 1:
        raise ValueError("no raw contrast")
    v = smooth(a.astype("f") / np.float32(hi - lo), (blur, 0.79, blur))
    threshold = lo / (hi - lo) + level
    d = np.ascontiguousarray(v.transpose(0, 2, 1))
    ok = np.pad(d > threshold, ((0, 0), (0, 0), (1, 1)))
    z, x, y1 = np.where(~ok[:, :, :-1] & ok[:, :, 1:])
    y2 = np.where(ok[:, :, :-1] & ~ok[:, :, 1:])[2] - 1
    first = d[z, x, y1]
    last = d[z, x, y2]
    d1 = first - d[z, x, np.maximum(0, y1 - 1)]
    d2 = last - d[z, x, np.minimum(a.shape[1] - 1, y2 + 1)]
    s1 = y1.astype("f") - np.clip((first - threshold) / np.maximum(0.001, d1), 0, 1)
    s2 = y2.astype("f") + np.clip((last - threshold) / np.maximum(0.001, d2), 0, 1)

    def half(h):
        k = np.clip(h, 1, a.shape[1] - 2)
        dz = 0.5 * (
            d[(z + 1).clip(max=a.shape[0] - 1), x, k] - d[(z - 1).clip(min=0), x, k]
        )
        dx = 0.5 * (
            d[z, (x + 1).clip(max=a.shape[2] - 1), k] - d[z, (x - 1).clip(min=0), k]
        )
        dy = 0.5 * (d[z, x, k + 1] - d[z, x, k - 1])
        return step * np.sqrt(
            1 + np.minimum(2.2, (dx * dx + dz * dz) / (dy * dy + 0.003))
        )

    h1, h2 = half(y1), half(y2)
    mid = (s1 + s2) * 0.5
    span = s2 - s1
    together = np.clip((span - h1 - h2 - split) / 2.0, 0, 1)
    terms = [(mid, (1.0 - together) * np.clip((span - 1.5) / 2.8, 0, 1))]
    for wall, strength in [(s1 + h1, d1), (s2 - h2, d2)]:
        terms.append(
            (wall, together * mix * np.clip((strength + 0.02) * 12, 0.35, 1.0))
        )
    image = np.zeros_like(a, "f")
    for y, p in terms:
        y = np.clip(y, 0, a.shape[1] - 1.001)
        j = y.astype(int)
        for k, val in enumerate([1 - (y - j), y - j]):
            np.add.at(image, (z, j + k, x), val * p)
    return np.rint(
        np.clip(
            2.89 * nd.gaussian_filter(image, (0.65, 1.15, 0.65), mode="constant"), 0, 1
        )
        * 255
    ).astype("u1")


def combine(sheets):
    """Multi-scale vote. Avoid averaging across a gap between sheet hypotheses."""
    if len(sheets) != 3:
        raise ValueError("three traces required")

    def stack(k):
        return np.stack([a[k] for a in sheets])

    q = stack("depth").astype("f")
    valid = stack("valid")
    slope = np.hypot(*np.gradient(q, axis=(1, 2))) * 0.5
    bend = np.abs(q - smooth_grid(q, 1.7))
    fast = smooth_grid(np.clip(bend - 0.4, 0, 8), 2.0)
    slow = smooth_grid(np.clip(bend - 0.7, 0, 8), 7.0)
    ramp = smooth_grid(np.clip(slope - 0.75, 0, 4.0), 3.0)
    coherent = np.exp(-fast - slow - ramp)
    linked = smooth_grid(np.clip(stack("linked") * 1.6, 0, 1), 2.3)
    local = smooth_grid(np.clip(stack("observed") * 1.6, 0, 1), 1.6)
    reliability = (
        (0.31 + 0.69 * valid)
        * (0.15 + 0.85 * linked)
        * (0.24 + 0.76 * local)
        * (0.3 + 0.7 * coherent)
    )
    # Vote for a mode first, then average close supporters of this mode.
    echo = np.exp(-0.5 * ((q[:, None] - q[None, :]) / 3.0) ** 2)
    support = (echo * (0.12 + 0.88 * reliability[None]) ** 1.55).sum(1)
    winner = support.argmax(0)
    mode = np.take_along_axis(q, winner[None], axis=0)[0]
    difference = np.abs(q - mode)
    w = np.exp(-0.5 * (difference / 2.0) ** 2) * (0.08 + 0.92 * reliability)
    consensus = (w * q).sum(0) / np.maximum(w.sum(0), 1.0e-6)
    result = 0.5 * consensus + 0.5 * nd.gaussian_filter(consensus, 1.0)
    return result, valid.sum(0) >= 2, np.ptp(q, axis=0), winner.astype("u1")


def smooth_grid(q, sigma):
    return nd.gaussian_filter(q, (0, sigma, sigma))


def grow(
    ct,
    seed,
    normal,
    *,
    tangent=None,
    guide=None,
    origin=(0, 0, 0),
    extent=96,
    axis="auto",
):
    """Estimate a local medial surface from similar-resolution isotropic CT."""
    if (
        ct.ndim != 3
        or min(ct.shape) < 32
        or max(ct.shape) > 320
        or ct.size > 288**3
        or ct.dtype.str not in ("|u1", "<u2", ">u2")
    ):
        raise ValueError("supply a local 3D uint8 or uint16 CT crop near 256 cubed")
    if axis not in ("auto", "x", "y", "z"):
        raise ValueError("choose the column axis or auto")
    frame = basis(normal, tangent, guide)
    depth = int(np.argmax(np.abs(frame[2]))) if axis == "auto" else "xyz".index(axis)
    ax = 2 - depth
    stack = np.swapaxes(ct, 1, ax)
    sheets = []
    for p in PROFILES:
        scores = np.swapaxes(ridge(stack, **p), 1, ax)
        result = trace(
            scores,
            seed,
            normal,
            tangent=tangent,
            guide=guide,
            origin=origin,
            ct=ct,
            extent=extent,
        )
        sheets.append(result)
    q, valid, spread, winner = combine(sheets)
    mid = extent // 2
    q[mid, mid] = 0.0
    r, c = np.indices(q.shape)
    scale = np.stack(((c - mid) * 2, (r - mid) * 2, q), -1)
    pts = scale @ frame + np.asarray(seed)
    coords = pts - np.asarray(origin)
    valid &= ((coords >= 0) & (coords <= np.asarray(ct.shape[::-1]) - 1)).all(-1)
    comp, _ = nd.label(valid)
    lab = comp[mid, mid]
    if lab <= 0:
        raise ValueError("seed unavailable in majority of traces")
    valid &= comp == lab
    if valid.sum() < 25:
        raise ValueError("insufficient agreement around seed")
    return {
        "xyz": pts.astype("f"),
        "valid": valid,
        "frame": frame,
        "depth": q.astype("f"),
        "span": spread,
        "winner": winner,
        "depths": np.stack([s["depth"] for s in sheets]),
        "supports": np.stack([s["valid"] for s in sheets]),
        "column_xyz": np.int8(depth),
    }


def run(args):
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    scan = read_box(args.ct, args.box, max_voxels=288**3, allow_u16=True)
    origin = [a + b for a, b in zip(args.origin, args.box[:3])][::-1]
    result = grow(
        scan,
        args.seed,
        args.normal,
        tangent=args.tangent,
        guide=args.guide,
        origin=origin,
        extent=args.extent,
        axis=args.axis,
    )
    report = {
        "kind": "ct-medial",
        "seed_xyz": args.seed,
        "frame_xyz": result["frame"].tolist(),
        "box_zyx": args.box,
        "origin_xyz": origin,
        "ct_sha256": digest(scan),
        "ct_dtype": scan.dtype.str,
        "extent": args.extent,
        "pitch": 2,
        "axis": "xyz"[int(result["column_xyz"])],
        "profiles": PROFILES,
        "spread_over_6": int(((result["span"] > 6) & result["valid"]).sum()),
    }
    return write(
        args.output,
        result,
        report=report,
        volume_id=args.volume_id,
        voxel_um=args.voxel_um,
    )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ct", help="registered uint8 or uint16 CT (.npy or local Zarr v2)")
    p.add_argument("output", help="fresh folder")
    p.add_argument(
        "--box",
        type=int,
        nargs=6,
        required=True,
        help="half-open local ZYX bounds, low then high",
    )
    p.add_argument(
        "--origin", type=int, nargs=3, default=[0, 0, 0], help="world ZYX origin of CT"
    )
    p.add_argument(
        "--seed",
        type=float,
        nargs=3,
        required=True,
        help="surveyed medial point in world XYZ",
    )
    p.add_argument(
        "--normal", type=float, nargs=3, required=True, help="local normal in XYZ"
    )
    p.add_argument(
        "--tangent", type=float, nargs=3, help="optional column direction in XYZ"
    )
    p.add_argument("--guide", type=float, nargs=3, help="optional row direction in XYZ")
    p.add_argument(
        "--axis",
        choices=["auto", "x", "y", "z"],
        default="auto",
        help="material profile axis before projection to the local frame",
    )
    p.add_argument(
        "--extent", type=int, default=96, help="half width in voxels, even, 16 to 128"
    )
    p.add_argument("--volume-id", required=True)
    p.add_argument("--voxel-um", type=float, required=True)
    return p


def main():
    result = run(options().parse_args())
    print(
        "Retained",
        result["sheet"]["vertices"],
        "vertices. Review",
        result["spread_over_6"],
        "positions with disagreement above 6 voxels.",
    )
