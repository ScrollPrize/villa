"""Oriented sparse 3D materials. The only input is a regular CT volume."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .frames import Map, orient


@dataclass
class Cloud:
    ray: np.ndarray
    dir: np.ndarray
    width: np.ndarray
    conf: np.ndarray

    @property
    def size(self):
        return len(self.ray)


def walls(
    vol,
    orientations=(1, 2, 0),
    step=4,
    cut=0.42,
    minimum=2,
    fill=False,
    blur=0.9,
    split=1,
    half=3.7,
):
    if not isinstance(step, int) or not 2 <= step <= 24 or not 0 < cut < 1 or blur <= 0:
        raise ValueError("sampling settings")
    if vol.ndim != 3 or min(vol.shape) < 8 or vol.dtype not in (np.uint8, np.uint16):
        raise ValueError("expected unsigned CT ZYX")
    if vol.size > 512**3:
        raise ValueError("work on boxes up to 512 cubed voxels")
    lo, hi = np.percentile(vol[::3, ::3, ::3], [1.0, 99.5])
    if hi - lo <= 1:
        raise ValueError("insufficient contrast")
    x = gaussian_filter(
        (vol.astype("f") - np.float32(lo)) / np.float32(hi - lo), blur, mode="nearest"
    )
    data = []
    start = 0
    for dim in orientations:
        b, c = (i for i in range(3) if i != dim)
        samples = x.transpose(b, c, dim)[::step, ::step]
        h, w, n = samples.shape
        raster = samples.reshape(-1, n)
        runs = np.diff(np.pad((raster > cut).astype("i1"), ((0, 0), (1, 1))))
        ray, j = np.nonzero(runs == 1)
        end, k = np.nonzero(runs == -1)
        k -= 1
        if not np.array_equal(ray, end):
            raise ValueError("edges")
        a = raster[ray, j]
        b0 = raster[ray, k]
        up = a - raster[ray, np.maximum(j - 1, 0)]
        dn = b0 - raster[ray, np.minimum(n - 1, k + 1)]
        first = (j - np.clip((a - cut) / np.maximum(up, 0.001), 0.0, 1.0)).astype("f")
        last = (k + np.clip((b0 - cut) / np.maximum(dn, 0.001), 0.0, 1.0)).astype("f")
        width = last - first
        ok = k - j + 1 >= minimum
        if not fill:
            ok &= (j > 0) & (k < n - 1)
        positions = np.zeros((len(j), 3), "f")
        positions[:, b] = (ray // w) * step
        positions[:, c] = (ray % w) * step
        dir = np.full(len(j), dim, dtype="i4")
        conf = np.clip((width - 1.0) / 2.5, 0.04, 1.0)
        if split:

            def project(l):
                l = np.clip(l, 1, n - 2)
                # Neighboring physical voxels, not neighboring grid points.
                z = ray % w * step
                y = ray // w * step
                im = x.transpose(b, c, dim)
                dy = (
                    im[np.minimum(y + 1, im.shape[0] - 1), z, l]
                    - im[np.maximum(0, y - 1), z, l]
                ) * 0.5
                dz = (
                    im[y, np.minimum(z + 1, im.shape[1] - 1), l]
                    - im[y, np.maximum(z - 1, 0), l]
                ) * 0.5
                normal = (im[y, z, l + 1] - im[y, z, l - 1]) * 0.5
                return half * np.sqrt(
                    1.0 + np.minimum(2.2, (dy * dy + dz * dz) / (0.003 + normal**2))
                )

            l1 = project(j)
            l2 = project(k)
            double = width > l1 + l2 + 2.5
        else:
            double = np.zeros(len(j), bool)
        if fill:
            double |= (j == 0) | (k == n - 1)
        best = np.where(double, first + (l1 if split else half), (first + last) * 0.5)
        ids = ray + start
        q = ok & (~double | (j > 0))
        positions[:, dim] = best
        data.append(
            (ids[q], positions[q], dir[q], width[q], np.where(double, 0.65, conf)[q])
        )
        if split or fill:
            q = ok & double & (k < n - 1)
            positions[:, dim] = last - (l2 if split else half)
            data.append(
                (ids[q], positions[q], dir[q], width[q], np.minimum(conf[q], 0.65))
            )
        start += h * w
    ray, points, axis, width, conf = map(np.concatenate, zip(*data))
    key = np.lexsort((points[np.arange(len(axis)), axis], ray))
    return (
        Cloud(ray[key].astype("i4"), axis[key], width[key], conf[key].astype("f")),
        points[key],
        x,
    )


def measure(
    vol,
    step=4,
    ratio=0.88,
    power=1.5,
    cut=0.425,
    reorient=False,
    scale=5.5,
    smoothing=0.85,
    **kw,
):
    a, points, x = walls(vol, step=step, cut=cut, **kw)
    n, c, axis = orient(vol, points, scale=scale, smoothing=smoothing)
    incl = np.abs(n[np.arange(len(n)), a.dir]) / np.max(np.abs(n), axis=1)
    ok = incl >= ratio
    a0 = Cloud(a.ray[ok], a.dir[ok], a.width[ok], a.conf[ok] * incl[ok] ** power)
    if not ok.any():
        raise ValueError("no consistent normal direction")
    z = points[ok]
    p = n[ok]
    q = c[ok]
    if reorient:
        axis = np.linalg.eigh((p.T * q) @ p.astype("d"))[1][:, 2].astype("f")
        if axis[1] < 0:
            axis *= -1
        p[p @ axis < 0] *= -1
    return a0, Map(z, p, q, axis), x
