"""Build span proposals. Retain sparse anchors and bound adjacent depth changes."""

from dataclasses import dataclass
import numpy as np
from .base import digest
from .transport import condition, snap, solve

METHODS = ("spline", "peak", "transport")
STEP_LIMIT = 3.85


def below(f, L):
    """Minimum over sources of value plus Manhattan distance times L."""
    out = f.astype(float).copy()
    for axis in [out, out.T]:
        for j in range(1, len(axis)):
            np.minimum(axis[j], axis[j - 1] + L, out=axis[j])
        for j in range(len(axis) - 2, -1, -1):
            np.minimum(axis[j], axis[j + 1] + L, out=axis[j])
    return out


def constrain(z, step):
    """Midpoint of the two slope envelopes, intersected with hard anchor cones."""
    cap = STEP_LIMIT
    lo = below(z, cap)
    hi = -below(-z, cap)
    v, u = np.indices(z.shape) % step
    margin = cap * (np.minimum(v, step - v) + np.minimum(u, step - u))
    h = (0.5 * (lo + hi)).clip(-margin, margin)
    h[::step, ::step] = 0.0
    if max(np.max(abs(np.diff(h, axis=a))) for a in (0, 1)) > cap + 1.0e-8:
        raise RuntimeError("step envelope")
    return h


def geom(xyz, normals):
    """Minimum signed projected corner area against one constant normal per cell."""
    if not (np.isfinite(xyz).all() and np.min(xyz) >= 0):
        raise ValueError("invalid positions")
    p = xyz.astype(float)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    cross = np.cross
    norm = lambda a: np.sqrt(np.sum(a * a, -1))
    minimal = np.inf
    for u in (b - a, d - c):
        for v in (c - a, d - b):
            det = (cross(u, v) * normals[:-1, :-1]).sum(2)
            minimal = min(minimal, float(det.min()))
    longest = max(np.max(norm(np.diff(p, axis=d))) for d in (0, 1))
    shortest = min(np.min(norm(np.diff(p, axis=d))) for d in (0, 1))
    area = 0.5 * (norm(cross(b - a, c - a)) + norm(cross(b - d, c - d)))
    return dict(
        min_projected=minimal,
        shortest_edge=float(shortest),
        longest_edge=float(longest),
        mesh_area_voxels2=float(area.sum()),
        vertices=int(xyz.shape[0] * xyz.shape[1]),
        quads=int(area.size),
    )


def safe(g):
    return (
        g["min_projected"] > 0.1
        and g["longest_edge"] < 8.0
        and g["shortest_edge"] > 0.35
    )


@dataclass(frozen=True)
class Surface:
    xyz: np.ndarray
    offset: np.ndarray
    report: dict


def make(q, n, init, step, sparse, method, extra):
    z = init.copy()
    z[::step, ::step] = 0.0
    h = constrain(z, step)
    for scale in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        offset = h * scale
        pos = (q + n * offset[..., None]).astype("<f4")
        if pos[::step, ::step].tobytes() != sparse.astype("<f4").tobytes():
            raise ValueError("anchor coordinates changed")
        metrics = geom(pos, n)
        if safe(metrics):
            return Surface(
                pos,
                offset,
                dict(
                    method=method,
                    nominal_anchor_step=step,
                    scale=scale,
                    envelope_edits=int((abs(h - z) > 1.0e-6).sum()),
                    difference_max=float(abs(offset - z).max()),
                    max_normal_step=float(
                        max(abs(np.diff(offset, axis=k)).max() for k in (0, 1))
                    ),
                    at_cap=int((abs(offset) >= 13.0).sum()),
                    xyz_sha256=digest(pos),
                    **metrics,
                    **extra,
                ),
            )
    raise ValueError("no valid geometry even with no motion")


def propose(q, n, ct, step, sparse, method="transport"):
    if ct.shape != (*q.shape[:2], 49) or not np.isfinite(ct).all():
        raise ValueError("depth stack")
    if ct.std() < 1.0 and method != "spline":
        raise ValueError("no measurable contrast")
    if not safe(geom(q.astype("<f4"), n)):
        raise ValueError("unsafe interpolation")
    extra = {}
    if method == "spline":
        field = np.zeros(q.shape[:2])
    elif method == "peak":
        x, center = condition(ct, step)
        field = snap(x, center, np.zeros(q.shape[:2]), 7.0)
        extra["center"] = float(center)
    elif method == "transport":
        extra["path"] = []
        field = solve(
            ct,
            step,
            pin=0.0004,
            bend=0.5,
            stages=[6, 5, 4, 4, 3, 3],
            report=extra["path"],
        )
    else:
        raise ValueError("method")
    return make(q, n, field, step, sparse, method, extra)
