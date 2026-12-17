"""Perpendicular crossings as the winding classifier sees them.

Input: a crossing set `fiber_winding_labels` writes (villa
``vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels``, a directory of
memory-mapped ``.npy`` columns): per crossing the inner and outer fiber
(positions in its fiber table), their anchors and arc positions, the head
(index into its heads) and the class the solve put it in; its ``meta.json``
names the heads and classes (perpendicular: ``hv``/``vh`` with direct, one
over, farther; parallel: ``h``/``v`` with same, one over, farther).

Canonical frame of one crossing, in level-0 voxels (XYZ):

* centre: the inner fiber's anchor, which lands on crop voxel (128, 128, 128);
* +z: from the inner anchor to the outer anchor, so only the outer fiber's
  distance along crop z varies;
* +x: the inner fiber's tangent at its anchor, made orthogonal to z;
* +y: z cross x.

The crop is read at one pyramid level (level 2 = 9.6 um for the 2.4 um scan),
``size`` voxels per side. Fiber masks live on the backbone's token grid: a
Gaussian of the distance from each token centre to the fiber's polyline.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Crossings:
    labels: dict
    fibers: dict
    meta: dict

    @classmethod
    def load(cls, path):
        from vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels import read_crossings
        return cls(*read_crossings(path))

    @property
    def heads(self):
        return tuple(self.meta['heads'])

    @property
    def classes(self):
        return tuple(self.meta['classes'])

    def __len__(self):
        return len(self.labels['row'])

    def distance(self):
        """Per crossing the integer winding distance the solve put between its two fibers: 0 direct neighbours
        (perpendicular) or the same winding (parallel), one more per sheet between (the label's ``separation``
        without the perpendicular half-turn offset)."""
        offset = 0.5 if self.meta['kind'] == 'perpendicular' else 0.0
        return np.rint(np.asarray(self.labels['separation']) - offset).astype(np.int64)

    def polyline(self, fiber):
        """Points and arc lengths of fiber `fiber` (a position in the fiber table)."""
        lo, hi = self.fibers['offset'][fiber], self.fibers['offset'][fiber + 1]
        return self.fibers['xyz'][lo:hi].astype(np.float64), self.fibers['arc'][lo:hi].astype(np.float64)

    def frame(self, k, tangent_reach=16.0):
        """(centre, axes) of crossing `k`: axes rows are crop x, y, z as level-0 XYZ unit vectors."""
        centre = self.labels['anchor_inner'][k].astype(np.float64)
        ez = self.labels['anchor_outer'][k] - centre
        if not np.linalg.norm(ez) > 0:
            raise ValueError(f'Crossing {k}: the anchors coincide, no direction for crop z')
        ez = ez / np.linalg.norm(ez)
        xyz, arc = self.polyline(self.labels['inner'][k])
        at = float(self.labels['arc_inner'][k])
        ahead = np.array([np.interp(at + tangent_reach, arc, xyz[:, i]) for i in range(3)])
        behind = np.array([np.interp(at - tangent_reach, arc, xyz[:, i]) for i in range(3)])
        t = ahead - behind
        ex = t - np.dot(t, ez) * ez
        norm = np.linalg.norm(ex)
        if norm < 1e-6:
            raise ValueError(f'Crossing {k}: the inner fiber runs along the connector')
        ex /= norm
        ey = np.cross(ez, ex)
        return centre, np.stack([ex, ey, ez])


def crop_grid(centre, axes, placement, size):
    """``(shape, origin, axes)`` for ``ZarrReader.read_affine``: the crop of a frame at one level.

    `placement` is the level's ``(scale, offset)`` in ZYX (``level0 = scale * index + offset``),
    isotropic. Crop voxel (z, y, x) = size // 2 sits on the centre.
    """
    scale, offset = (np.asarray(v, np.float64) for v in placement)
    if not np.allclose(scale, scale[0]) or not np.allclose(offset, offset[0]):
        raise ValueError('Crops need an isotropic level placement')
    s, o = scale[0], offset[0]
    half = size // 2
    # Level-0 XYZ of crop voxel (z, y, x) = centre + s * ((x-h) ex + (y-h) ey + (z-h) ez).
    origin_xyz = (centre - s * half * axes.sum(axis=0) - o) / s
    columns = np.stack([axes[2][::-1], axes[1][::-1], axes[0][::-1]], axis=1)  # ZYX steps along crop z, y, x
    return (size, size, size), origin_xyz[::-1].copy(), columns


def to_crop(points, centre, axes, scale, size):
    """Level-0 XYZ points -> crop (z, y, x) voxel coordinates."""
    local = (np.asarray(points, np.float64) - centre) @ axes.T / scale + size // 2
    return np.ascontiguousarray(local[:, ::-1])


def segments_near(crossings, fiber, centre, axes, scale, size):
    """The fiber's polyline segments in crop coordinates, as (n, 2, 3) ZYX, cut to the crop's ball."""
    xyz, _ = crossings.polyline(fiber)
    p = to_crop(xyz, centre, axes, scale, size)
    reach = size * np.sqrt(3) / 2 + 8
    inside = np.linalg.norm(p - size / 2, axis=1) <= reach
    keep = inside[:-1] | inside[1:]
    return np.stack([p[:-1][keep], p[1:][keep]], axis=1)


def token_masks(segment_sets, grid, patch, sigma, device):
    """Per segment set, a Gaussian of the distance from every token centre to its polyline.

    Returns (len(segment_sets), *grid) float32 on `device`, each normalized to sum 1.
    """
    axes = [torch.arange(n, device=device, dtype=torch.float32) * patch + (patch - 1) / 2 for n in grid]
    centres = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(-1, 3)
    out = []
    for segments in segment_sets:
        if len(segments) == 0:
            raise ValueError('A fiber has no segment inside its crop')
        seg = torch.as_tensor(np.asarray(segments), dtype=torch.float32, device=device)
        a, b = seg[:, 0], seg[:, 1]
        ab = b - a
        t = ((centres[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[None]
        nearest = a[None] + t.clamp(0, 1)[..., None] * ab[None]
        d2 = ((centres[:, None] - nearest) ** 2).sum(-1).min(dim=1).values
        w = torch.exp(-d2 / (2 * sigma * sigma))
        out.append((w / w.sum()).reshape(grid))
    return torch.stack(out)


def distance_classes(count):
    """Names of `count` distance classes: distances 0 .. count - 2, then ``count-1+`` (that distance or more)."""
    return tuple(map(str, range(count - 1))) + (f'{count - 1}+',)


def z_band_split(crossings, band, margin):
    """Test: inner anchors with level-0 z in [band); train: anchors at least `margin` outside it."""
    z = crossings.labels['anchor_inner'][:, 2]
    lo, hi = band
    test = (z >= lo) & (z < hi)
    train = (z < lo - margin) | (z >= hi + margin)
    return train, test


def balanced(indices, labels, heads, per_class, seed, head_count, classes, keep=()):
    """Up to `per_class` crossings of each (head, class), drawn reproducibly from `indices`.

    The crossings of `keep` (a subset of `indices`) stay chosen; only the rest of each
    (head, class) is drawn, from the crossings not in `keep`.
    """
    rng = np.random.default_rng(seed)
    keep = np.asarray(keep, np.int64)
    if not np.isin(keep, indices).all():
        raise ValueError('Kept crossings must lie in the eligible set')
    picked = []
    for head in range(head_count):
        for k in range(classes):
            group = (heads[indices] == head) & (labels[indices] == k)
            kept = keep[(heads[keep] == head) & (labels[keep] == k)]
            if len(kept) > per_class:
                raise ValueError('More crossings kept than asked for')
            pool = np.setdiff1d(indices[group], kept)
            picked += [kept, rng.choice(pool, size=min(per_class - len(kept), len(pool)), replace=False)]
    return np.sort(np.concatenate(picked))
