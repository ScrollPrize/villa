"""Make a portable review with measured CT and intersections at the same physical z."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from .fit import geometry, normal, unit
from .mesh import encode, write
from .pipeline import separate, verify
from .volume import Volume, digest, sha


def png(pixels):
    b = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype="u1")).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def flatten(q, ct):
    rows, cols = np.indices(((q.shape[0] - 1) * 4, (q.shape[1] - 1) * 4), dtype=float)
    coords = [(rows + 0.5) / 4, (cols + 0.5) / 4]

    def interpolate(v):
        return np.stack(
            [nd.map_coordinates(x, coords, order=1) for x in v.transpose(2, 0, 1)], -1
        )

    a = q.astype(float)
    loc = interpolate(a)
    ray = unit(interpolate(normal(a)))
    layers = ct.planes(loc, ray, [-0.5, 0.5])
    return png(np.rint(layers.mean(-1)))


def cut(q, z, origin):
    """Triangle / axial-plane intersection. XY paths are in local voxel coordinates."""
    a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
    tri = (
        np.concatenate((np.stack((a, b, c), 2), np.stack((a, c, d), 2)), 0)
        .reshape(-1, 3, 3)
        .astype(float)
    )
    u = tri[:, [0, 1, 2]]
    v = tri[:, [1, 2, 0]]
    use = (u[..., 2] <= z) != (v[..., 2] <= z)
    first = u[use]
    next_ = v[use]
    if np.any(use.sum(1) % 2):
        raise ArithmeticError("open triangle")
    factor = (z - first[:, 2]) / (next_[:, 2] - first[:, 2])
    pts = first[:, :2] + factor[:, None] * (next_[:, :2] - first[:, :2])
    return (pts - origin).reshape(-1, 4).round(3).tolist()


def sections(meshes, mask, ct):
    # Same XY grid under every chart. Integer z is always a voxel center.
    curves = np.concatenate([q.reshape(-1, 3) for q in meshes.values()])
    xy = curves[:, :2]
    low = np.maximum(0, np.floor(xy.min(0)).astype(int) - 8)
    high = np.minimum(ct.shape[:0:-1], np.ceil(xy.max(0)).astype(int) + 9)
    if min(high - low) < 1 or max(high - low) > 768:
        raise ValueError("section too large")
    q = meshes["repair"]
    zs = sorted(
        set(np.rint(np.quantile(q[mask, 2], [0.22, 0.50, 0.78])).astype(int).tolist())
    )
    items = []
    for z in zs:
        planes, present = ct.read(
            np.array([z, *low[::-1]]), np.array([z + 1, *high[::-1]])
        )
        if present is not None and not present.all():
            raise ValueError("missing data on CT section")
        item = dict(
            z=z,
            origin=low.tolist(),
            image=png(planes[0]),
            curves={k: cut(v, z, low) for k, v in meshes.items()},
        )
        items.append(item)
    return items


def packet(original, output, regions, report, ct=None, ids=None):
    selected = sorted(regions.keys()) if ids is None else ids
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - regions.keys()
    ):
        raise ValueError("select at least one distinct proposed region")
    if len(selected) > 80:
        raise ValueError("review up to 80 proposals per page with --ids")
    data = []
    for key in selected:
        sl, mask, row = regions[key]
        q = original[sl].copy()
        q[mask] = -1
        p, initial, n = geometry(q, mask)
        a = output[sl]
        if (
            digest(p[mask].astype("f")) != row["plate"]
            or digest(initial[mask].astype("f")) != row["initial"]
        ):
            raise ValueError("plate changed")
        shift = ((a.astype(float) - p) * normal(p)).sum(-1)
        xyz = a[mask]
        rec = dict(
            region=row,
            shape=list(mask.shape),
            shift=shift.round(3).tolist(),
            mask=mask.astype("i").tolist(),
            bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()],
        )
        if ct is not None:
            versions = {"plate": p, "repair": a}
            rec["layers"] = {k: flatten(v, ct) for k, v in versions.items()}
            rec["sections"] = sections(versions, mask, ct)
        data.append(rec)
    return dict(
        sha=sha(encode(report)),
        items=data,
        ct=ct is not None,
        shape=report["input"]["shape"],
        total=report["proposals"],
    )


def compile_page(data):
    text = json.dumps(
        data, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    if template.count("{{PAYLOAD}}") != 1:
        raise ValueError("review template")
    return template.replace("{{PAYLOAD}}", text).encode("utf-8")


def review(folder, result, output, ct=None, ids=None):
    output = separate(output, folder, result, ct)
    original, _, out, regions, report = verify(folder, result)
    data = packet(
        original, out, regions, report, Volume(ct) if ct is not None else None, ids
    )
    write(output, compile_page(data))
    return dict(regions=len(data["items"]), report=data["sha"], ct=data["ct"])
