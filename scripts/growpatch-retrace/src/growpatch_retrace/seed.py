"""Propose one survey point from CT contrast. A bright ridge is not an identity label."""

import numpy as np
from scipy import ndimage as nd
from .geometry import Unsupported, basis, triple


def propose(a, origin=(0, 0, 0)):
    """Use the center 65³ and a 16 voxel halo. Return XYZ point, frame and diagnostics."""
    if (
        not isinstance(a, np.ndarray)
        or a.ndim != 3
        or a.dtype.kind != "u"
        or a.dtype.itemsize not in (1, 2)
    ):
        raise ValueError("CT must be 3D unsigned 8-bit or 16-bit")
    if min(a.shape) < 98 or max(a.shape) > 512 or a.size > 320**3:
        raise ValueError("use a local crop at least 98 voxels across")
    origin = triple(origin, "origin")
    if (
        np.any(origin < 0)
        or np.any(np.floor(origin) != origin)
        or np.max(origin + a.shape[::-1]) > 2**18
    ):
        raise ValueError("invalid origin")
    center = np.array(a.shape) // 2
    roi = a[tuple(slice(i - 48, i + 49) for i in center)].astype("f")
    lo, hi = np.percentile(roi[::2, ::2, ::2], [1, 99.5])
    if hi - lo < 1:
        raise Unsupported("flat central crop")
    smooth = nd.gaussian_filter(((roi - lo) / (hi - lo)).astype("f"), 1.05)
    # Inward and outward gradients have opposite signs. Their outer products
    # point along the same depth axis, even if the band center is flat.
    grad = np.gradient(smooth)
    pos = np.indices((33, 33, 33)).reshape(3, -1).T * 2 + 16
    sample = tuple(pos.T)
    take = smooth[sample] > 0.48
    pos = pos[take]
    if not len(pos):
        raise Unsupported("no central ridge")
    tensor = np.empty((len(pos), 3, 3), float)
    index = tuple(pos.T)
    for i in range(3):
        for j in range(i, 3):
            tensor[:, i, j] = tensor[:, j, i] = nd.gaussian_filter(
                grad[i] * grad[j], 3.25
            )[index]
    values, vectors = np.linalg.eigh(tensor)
    n = vectors[:, :, -1]
    confidence = (values[:, 2] - values[:, 1]) / np.maximum(values[:, 2], 1e-7)
    # Sample ±10 native voxels. Choose the center of the two half-height
    # crossings, and reward equally well separated flanks.
    axis = np.arange(-10, 11)
    profiles = nd.map_coordinates(
        smooth,
        (pos[:, :, None] + n[:, :, None] * axis).transpose(1, 0, 2),
        order=1,
        mode="nearest",
    )
    left = profiles[:, :6].min(1)
    right = profiles[:, -6:].min(1)
    peak = profiles[:, 8:13].max(1)
    amp = peak - np.maximum(left, right)

    def edge(samples, bg):
        below = samples < (0.5 * (peak + bg))[:, None]
        ix = np.clip(below.argmax(1), 1, 10)
        i = np.arange(len(ix))
        x, y = samples[i, ix - 1], samples[i, ix]
        u = np.clip((x - 0.5 * (peak + bg)) / np.maximum(x - y, 1.0e-5), 0, 1)
        return np.where(below.any(1), ix - 1 + u, np.nan)

    back = edge(profiles[:, 10::-1], left)
    front = edge(profiles[:, 10:], right)
    width = front + back
    offset = 0.5 * (front - back)
    displacement = np.linalg.norm(pos - 48, axis=1)
    eligible = (
        (confidence > 0.58)
        & (amp > 0.28)
        & (width > 3.25)
        & (width < 11)
        & (abs(offset) < 1.5)
    )
    if not eligible.any():
        raise Unsupported("no isolated two-sided central ridge")
    support = (
        confidence**1.5
        * amp
        * np.exp(-0.5 * ((width - 7.0) / 3.0) ** 2 - 0.5 * (displacement / 20.0) ** 2)
    )
    i = np.where(eligible, support, -1).argmax()
    point = (pos[i] + n[i] * offset[i] + center - 48)[::-1] + origin
    normal = n[i, ::-1].copy()
    if normal[np.argmax(abs(normal))] < 0:
        normal = -normal
    col = np.eye(3)[0 if abs(normal[0]) < 0.80 else 2]
    frame = basis(normal, col)
    return (
        point,
        frame,
        dict(
            ridges=int(eligible.sum()),
            contrast=float(amp[i]),
            width=float(width[i]),
            coherence=float(confidence[i]),
            distance=float(np.linalg.norm(point - origin - center[::-1])),
        ),
    )
