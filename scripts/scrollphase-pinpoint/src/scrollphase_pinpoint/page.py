"""Offline, measured surface textures, fixed axial CT sections and reviewed choices."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from .reach import STEPS


def image(a):
    buf = BytesIO()
    Image.fromarray(np.ascontiguousarray(a, dtype="u1")).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def cut(q, height, origin):
    """Triangle intersections with constant physical Z, at native pixel centers."""
    a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
    t = np.stack([np.stack([a, b, c], -2), np.stack([a, c, d], -2)], axis=2).reshape(
        -1, 3, 3
    )
    t = t[
        (t >= 0).all((1, 2))
        & (t[..., 2].min(1) <= height)
        & (t[..., 2].max(1) > height)
    ].astype("d")
    u = np.roll(t, -1, axis=1)
    active = (t[..., 2] <= height) != (u[..., 2] <= height)
    one, two = t[active], u[active]
    z = ((height - one[:, 2]) / (two[:, 2] - one[:, 2]))[:, None]
    xy = one[:, :2] + z * (two[:, :2] - one[:, :2]) - origin
    return xy.reshape(-1, 4).round(3).tolist()


def sections(r, ct):
    a = r.plan.base
    xy = a[..., :2].reshape(-1, 2)
    center = a[r.envelope.ij]
    zz = int(np.rint(center[2]))
    low = np.maximum(0, np.floor(xy.min(0) - 24).astype(int))
    high = np.minimum(ct.shape[:0:-1], np.ceil(xy.max(0) + 25).astype(int))
    if max(high - low) > 768 or min(high - low) < 3:
        raise ValueError("unexpected section size")
    h = np.quantile(a[r.plan.mask, 2], [0.22, 0.78])
    items = []
    for z in dict.fromkeys([zz, *np.rint(h).astype(int).tolist()]):
        v, valid = ct.read(np.array([z, *low[::-1]]), np.array([z + 1, *high[::-1]]))
        frame = v[0]
        if valid is not None:
            if not valid.any():
                raise ValueError("no support on selected axial section")
            frame = np.stack([frame, frame, frame], axis=-1)
            frame[~valid[0].astype(bool)] = [30, 47, 61]
        items.append(
            dict(
                z=z,
                origin=low.tolist(),
                w=int(high[0] - low[0]),
                h=int(high[1] - low[1]),
                png=image(frame),
                source=cut(r.chart, z, low),
                original=cut(r.plan.repair, z, low),
                partial=bool(valid is not None and not valid.all()),
            )
        )
    return items


def dense(a, step=4):
    yy, xx = np.indices(tuple((n - 1) * step for n in a.shape[:2]), dtype="d")
    ids = [(yy + 0.5) / step, (xx + 0.5) / step]
    return np.stack(
        [
            nd.map_coordinates(v.astype("d"), ids, order=1)
            for v in np.moveaxis(a, -1, 0)
        ],
        -1,
    )


def texture(q, ct, step=4):
    xyz = dense(q, step)
    return np.rint(ct.planes(xyz, np.zeros_like(xyz), [0])[..., 0]).astype("u1")


def render_bank(r, ct):
    """Each tile samples original CT at the bilinear XYZ of the actual float32 mesh."""
    p = r.plan
    k = p.influence(r.envelope.ij)
    direction = p.rays * k[..., None]
    lo = np.floor((p.base - 24 * abs(direction)).astype("f").min((0, 1))).astype(int)[
        ::-1
    ]
    hi = (
        np.floor((p.base + 24 * abs(direction)).astype("f").max((0, 1))).astype(int)[
            ::-1
        ]
        + 2
    )
    block, ok = ct.read(lo, hi)
    if np.prod(block.shape) > 80_000_000:
        raise ValueError("section too large")
    step = 4
    h, w = [(s - 1) * step for s in p.mask.shape]
    atlas = np.zeros((h * 10, w * 10), "u1")
    for i, t in enumerate(STEPS):
        a = (p.base + p.rays * (k * t)[..., None]).astype("f")
        xyz = dense(a, step)
        coords = np.moveaxis(xyz[..., ::-1] - lo, -1, 0)
        if ok is not None:
            support = nd.map_coordinates(ok, coords, order=1, output="d")
            if support.min() < 1 - 1e-10:
                raise ValueError("a texture needs missing CT data")
        layer = nd.map_coordinates(block, coords, order=1, output="d")
        y, x = divmod(i, 10)
        atlas[y * h : (y + 1) * h, x * w : (x + 1) * w] = np.rint(layer).astype("u1")
    return dict(w=w, h=h, png=image(atlas))


def packet(r, ct):
    p, e, g = r.plan, r.envelope, r.limits
    sl = r.crop
    cuts = sections(r, ct)
    kernel = p.influence(e.ij)
    frames = []
    for j, step in enumerate(STEPS):
        depth = float(step)
        try:
            q = p.apply(depth, e.ij)
        except ValueError as exc:
            frames.append(dict(error=str(exc)))
            continue
        dist = np.linalg.norm(q.astype("d") - p.base, axis=2)
        frames.append(
            dict(
                depth=depth,
                low=int(e.count[j]),
                moved=int((dist[p.mask] >= 1).sum()),
                choices={
                    k: r.decision(k, depth)
                    for k in (
                        ["adjust", "leave-open"] if g.impossible.any() else ["adjust"]
                    )
                },
                curves=[cut(q, o["z"], o["origin"]) for o in cuts],
            )
        )
    support = np.zeros(p.mask.shape, "u1")
    support[p.mask] = 1
    support[g.needs_minus] = 2
    support[g.needs_plus] = 3
    support[g.impossible] = 4
    profile = ct.planes(p.base, p.rays, STEPS)
    i, j = e.ij
    ident = str(r.metadata.get("name") or r.metadata.get("uuid") or "Local chart")[:100]
    return dict(
        version="0.1",
        key=r.key,
        name=ident,
        box=r.record["box"],
        pin=list(e.ij),
        origin=[u.start for u in sl],
        size=list(p.mask.shape),
        ready=frames,
        atlas=render_bank(r, ct),
        cuts=cuts,
        cutoff=e.threshold,
        scale=r.metadata.get("voxel_size_um"),
        curve=image(np.rint(profile[i].T[::-1])),
        column=image(np.rint(profile[:, j, :].T[::-1])),
        kernel=kernel.round(6).tolist(),
        profile=e.center.round(4).tolist(),
        support=support.tolist(),
        limits=g.summary(),
        baseline=e.count[48],
        input_count=int((r.chart[p.mask, 0] >= 0).sum()),
        total=int(p.mask.sum()),
        selected=r.record["selected"],
        xyz=p.base[e.ij].tolist(),
        ray=p.rays[e.ij].tolist(),
        fallback=p.fallback,
        other={
            k: r.decision(k, 0)
            for k in (
                ["keep", "repair", "reopen"]
                if g.impossible.any()
                else ["keep", "repair"]
            )
        },
        at_pin=[float(p.base[e.ij][k]) for k in range(3)],
        unavailable=int(sum("error" in o for o in frames)),
    )


def compile_review(r, ct):
    source = Path(__file__).with_name("desk.html").read_text("utf8")
    if source.count("__REVIEW__") != 1:
        raise ValueError("review template")
    raw = json.dumps(
        packet(r, ct), ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return source.replace("__REVIEW__", raw.replace("<", "\\u003c")).encode("utf8")
