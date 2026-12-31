"""Recover an integer level function over 3D papyrus observations."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .levels import Edge, Layers


def length(x):
    return np.sqrt((x * x).sum(-1))


def unit(x):
    return x / np.maximum(1.0e-7, length(x))[..., None]


def dot(x, y):
    return (x * y).sum(-1)


def orient(z, points, scale=5.5, stride=2, smoothing=0.65):
    # Structure tensor. Integrate over neighborhoods at the scale of one wall.
    if not len(points):
        raise ValueError("no measured walls")
    data = gaussian_filter(z.astype("f"), smoothing)[::stride, ::stride, ::stride]
    g = np.gradient(data)
    q = np.zeros((len(points), 3, 3), "f")
    for i in range(3):
        for j in range(i + 1):
            e = gaussian_filter(
                g[i] * g[j], scale / stride, mode="nearest", truncate=3.25
            )
            q[:, i, j] = q[:, j, i] = map_coordinates(
                e, points.T / stride, order=1, mode="nearest"
            )
    values, vecs = np.linalg.eigh(q)
    # Orient the axial eigenvectors with a common reference.
    n = vecs[:, :, 2]
    conf = np.clip(
        (values[:, 2] - values[:, 1]) / np.maximum(0.00001, values[:, 2]), 0.025, 1.0
    )
    glob = np.linalg.eigh((n.T * conf) @ n.astype("d"))[1][:, 2].astype("f")
    if glob[1] < 0:
        glob *= -1
    n[n @ glob < 0] *= -1
    return n, conf, glob


@dataclass
class Map:
    points: np.ndarray
    normal: np.ndarray
    coherence: np.ndarray
    axis: np.ndarray


def graph(
    a,
    v,
    radius=10.5,
    pitch=17.0,
    sd=2.1,
    confidence=0.45,
    factor=0.3,
    floor=0.18,
    gap=0.39,
    *,
    edge_limit=9000000,
):
    # Horizontal links in each local frame. Points can be on different rays
    # or on the same ray if a section is nearly parallel to that ray.
    xyz = v.points
    n = v.normal
    if len(xyz) == 0 or len(xyz) != a.size:
        raise ValueError("no usable observations")
    if min(radius, pitch, sd, gap) <= 0 or not np.all(
        np.isfinite([radius, pitch, sd, gap, confidence, factor, floor])
    ):
        raise ValueError("invalid graph settings")
    i, j = np.zeros((2, 0), dtype="i4")
    if radius:
        tree = cKDTree(xyz)
        if len(xyz) > max(10000, edge_limit // 80) and tree.count_neighbors(
            tree, radius
        ) > 2 * edge_limit + len(xyz):
            raise ValueError("too many links, use a smaller box or larger stride")
        i, j = tree.query_pairs(radius, output_type="ndarray").astype("i4").T
    sizes = np.flatnonzero(a.ray[:-1] == a.ray[1:]).astype("i4")
    far = sizes[length(xyz[sizes + 1] - xyz[sizes]) > radius]
    i = np.r_[i, far]
    j = np.r_[j, far + 1]
    if len(i) > edge_limit:
        raise ValueError("link limit exceeded, use a smaller box")
    d = xyz[j] - xyz[i]
    l = length(d)
    along = dot(n[i], n[j])
    avg = unit(n[i] + n[j])
    rise = dot(avg, d)
    offset = np.abs(rise)
    across = np.sqrt(np.maximum(0.0, l * l - rise * rise))
    rel = np.clip(along, 0.01, 1.0) ** (1.45)
    quality = (np.sqrt(v.coherence[i] * v.coherence[j])) ** confidence
    joint = np.sqrt(a.conf[i] * a.conf[j]) ** 0.4 * quality
    nearby = offset < pitch * gap
    tangent = np.exp(-0.5 * (offset / sd) ** 2 - 0.5 * (l / 8.2) ** 2)
    step = np.maximum(1.0, np.rint(offset / pitch))
    correct = np.maximum(floor, 1 - 1.6 * np.abs(step - offset / pitch))
    bridge = np.exp(-0.5 * (across / 10.0) ** 2) * correct * factor
    cost = joint * rel * np.where(nearby, tangent, bridge)
    count = np.where(nearby, 0, np.sign(rise) * step).astype("i4")
    weight = np.rint(250 * cost).astype("i4")
    live = weight > 0
    pairs = [Edge(i[live], j[live], weight[live], count[live])]
    anchor = int(np.argmin(((xyz - (xyz.max(0) + xyz.min(0)) * 0.5) ** 2).sum(-1)))
    start = np.rint((xyz - xyz[anchor]) @ v.axis / pitch).astype("i4")
    order = []
    low = start - 36
    hi = start + 36
    low[anchor] = hi[anchor] = 0
    return Layers(low, hi, pairs, order), start, anchor
