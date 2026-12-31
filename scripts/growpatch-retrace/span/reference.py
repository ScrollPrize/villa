"""Public OBJ archive reader, texture-coordinate sampling and area checks.

This module belongs to the comparison only. The reconstruction algorithm
receives a sparse XYZ grid and CT only. No OBJ, dense UVs or identity masks.
"""

import numpy as np
import math
from .base import sha
from dataclasses import dataclass

HISTORIC = "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/paths/"
DEV = "20230601201143"
TEST = "20240301161650"
MESHES = {
    DEV: (
        4606497,
        "ed2ca0385543ce6fcab8112170df193f6ac8e55f7541f40922734b6b71de6e59",
        4030.0,
        2347.0,
    ),
    TEST: (
        15655830,
        "060c4b59b73b197b6cb51d1de77e1333501eac248725af919ca4252482c8e075",
        23231.0,
        2322.0,
    ),
}


@dataclass(frozen=True)
class Window:
    name: str
    mesh: str
    start: tuple
    span: tuple


WINDOWS = [
    Window("development", DEV, (3200, 320), (512, 512)),
    Window("first", TEST, (3456, 576), (1024, 704)),
    Window("second", TEST, (11648, 640), (2816, 640)),
]


def parse(data, name):
    size, digest, u, v = MESHES[name]
    if len(data) != size or sha(data) != digest:
        raise ValueError("public mesh checksum")
    points = []
    uv = []
    faces = []
    for row in data.splitlines():
        if row.startswith(b"v "):
            points.append(list(map(float, row.split()[1:4])))
        if row.startswith(b"vt "):
            uv.append(list(map(float, row.split()[1:3])))
        if row.startswith(b"f "):
            idx = []
            for text in row.split()[1:]:
                i, j = map(int, text.split(b"/")[:2])
                if i != j or i <= 0:
                    raise ValueError("texture coordinates")
                idx.append(i - 1)
            if len(idx) != 3:
                raise ValueError("triangle soup expected")
            faces.append(idx)
    xyz = np.asarray(points)
    param = np.asarray(uv) * [u, v]
    tri = np.array(faces)
    if len(points) != len(uv) or tri.max() >= len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("mesh")
    return param, xyz, tri


def get_object(fetch, name):
    url = HISTORIC + name + "/" + name + ".obj"
    return parse(fetch(url, MESHES[name][0]), name)


def sample(mesh, win, pitch):
    """Only produce samples on actual triangles, including seam and rim checks."""
    if not all(d % pitch == 0 for d in win.span):
        raise ValueError("pitch")
    uv, xyz, face = mesh
    puv = (uv - win.start) / pitch
    w, h = (np.array(win.span) // pitch) + 1
    v = puv[face]
    lower = np.ceil(v.min(1) - 1e-7).astype(int).clip(0)
    upper = np.minimum(np.floor(v.max(1) + 1e-7).astype(int), [w - 1, h - 1])
    active = np.all(upper >= lower, axis=-1)
    f = face[active]
    lo = lower[active]
    hi = upper[active]
    positions = v[active]
    out = np.full((h * w, 3), np.nan)
    other = np.zeros(h * w, dtype=int)
    for begin in range(0, len(f), 512):
        sl = slice(begin, begin + 512)
        pv = positions[sl]
        basis = np.linalg.inv(pv[:, 1:] - pv[:, :1])
        ij = hi[sl] - lo[sl] + 1
        area = ij.prod(1)
        rank = np.repeat(np.arange(len(pv)), area)
        offset = np.arange(len(rank)) - np.repeat(np.cumsum(area) - area, area)
        coords = lo[sl][rank] + np.column_stack(
            (offset % ij[rank, 0], offset // ij[rank, 0])
        )
        b = ((coords - pv[rank, 0])[:, None, :] @ basis[rank])[:, 0]
        bc = np.column_stack((1.0 - b.sum(1), b))
        valid = (bc >= -1.0e-7).all(1)
        index = coords[valid, 1] * w + coords[valid, 0]
        q = (bc[valid, None, :] @ xyz[f[sl][rank[valid]]])[:, 0, :]
        if len(index):
            out[index] = q
            if np.max(abs(q - out[index])) > 0.02:
                raise ValueError("ambiguous reference")
            np.add.at(other, index, 1)
    return out.reshape(h, w, 3)


def area(xyz):
    a, b, c, d = (xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:])
    norm = lambda a: np.linalg.norm(a, axis=-1)
    return 0.5 * (norm(np.cross(b - a, c - a)) + norm(np.cross(b - d, c - d)))
