"""Opt-in input resampling for vesuvius.predict (``--input_scale S``, default 1.0 = off).

A surface model sees a scan at the voxel size it was given. Where the sheets of a scan are packed more tightly
than in the model's training data, enlarging the input first can keep neighbouring sheets apart. With
``--input_scale S`` the raw input is resampled by ``S`` before normalization, the model tiles and predicts on that
resampled grid as usual, and blend / finalize map the finalized probability back onto the input voxel grid, so the
final output has the input's shape and frame.

Frame, per axis: resampled voxel ``j`` sits at input coordinate ``x = lo + (j + 0.5) / S - 0.5`` (cell-centred, the
``align_corners=False`` convention), where ``lo`` is the ``--bbox`` start, or 0 without a bbox. The resampled grid
has ``round((hi - lo) * S)`` voxels per axis and is tiled on its own, so a bbox run at ``S != 1`` is not a sub-region
of a full-volume run at the same ``S``. Interpolation is separable linear (trilinear), reads the input voxels just
outside the bbox, and clamps only at the volume edge. The back-map uses the inverse of the same map,
``j = (x - lo + 0.5) * S - 0.5``, on the finalized uint8 values, then rounds to the nearest uint8 (or applies
``--threshold`` after the back-map). Voxels outside the bbox stay 0.

Nothing here runs at ``S == 1.0``: the dataset, the stored attributes and the outputs are those of a run without the flag.
"""
import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

SCALE_ATTR = 'input_scale'
FRAME_ATTR = 'input_scale_frame'


def validate_input_scale(scale):
    """The scale as a float; it must be finite and positive."""
    value = float(scale)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"--input_scale must be a finite number > 0, got {scale}")
    return value


def _axis_map(coords, n_source):
    """Clamp float source coordinates into [0, n_source - 1]; return the two neighbours and the float32 weight."""
    x = np.clip(coords, 0.0, float(n_source - 1))
    i0 = np.floor(x).astype(np.int64)
    w = (x - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, n_source - 1)
    return i0, i1, w


def _interp(block, maps, first_axis):
    """Separable linear interpolation of `block` along its spatial axes, in Z, Y, X order (float32 throughout).
    `maps` holds (i0, i1, w) per spatial axis, indices relative to the block."""
    for k, (i0, i1, w) in enumerate(maps):
        ax = first_axis + k
        shape = [1] * block.ndim
        shape[ax] = len(w)
        w = w.reshape(shape)
        block = np.take(block, i0, axis=ax) * (1 - w) + np.take(block, i1, axis=ax) * w
    return block


class ScaledReader:
    """Read-only view of a (Z, Y, X) array resampled by `scale` over an ROI.

    Indexing reads only the source voxels the requested region needs (one voxel of margin) and interpolates them,
    so the resampled volume is never held in memory. Used by VCDataset in place of its reader when
    ``input_scale != 1``; everything downstream sees an ordinary float32 array of shape `shape`.
    """

    def __init__(self, reader, scale, bbox=None):
        source_shape = tuple(int(n) for n in reader.shape)
        if len(source_shape) != 3:
            raise ValueError(f"--input_scale supports single-channel (Z, Y, X) inputs only, got shape {source_shape}")
        self.reader = reader
        self.scale = validate_input_scale(scale)
        lo, hi = [], []
        for axis, dim in enumerate(source_shape):
            a = None if bbox is None else bbox[2 * axis]
            b = None if bbox is None else bbox[2 * axis + 1]
            a = 0 if a is None else min(max(int(a), 0), dim)
            b = dim if b is None else min(max(int(b), 0), dim)
            if b <= a:
                raise ValueError(f"bbox axis {axis} range [{a}, {b}) lies outside the volume (size {dim})")
            lo.append(a)
            hi.append(b)
        self.source_shape = source_shape
        self.origin = tuple(lo)
        self.roi_shape = tuple(b - a for a, b in zip(lo, hi))
        self.shape = tuple(max(1, int(round(n * self.scale))) for n in self.roi_shape)
        self.dtype = np.dtype(np.float32)
        self.chunks = self.shape  # a virtual array has no chunk index

    def frame(self):
        """What blend / finalize need to map the result back (stored in the logits attrs)."""
        return {
            'origin': list(self.origin),
            'roi_shape': list(self.roi_shape),
            'input_volume_shape': list(self.source_shape),
            'scaled_shape': list(self.shape),
        }

    def source_coords(self, axis, start, stop):
        """Input coordinates of resampled voxels start..stop-1 along one axis."""
        j = np.arange(start, stop, dtype=np.float64)
        return j / self.scale + (self.origin[axis] + (1.0 / self.scale - 1.0) / 2.0)

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 3 or not all(isinstance(s, slice) for s in key):
            raise TypeError("ScaledReader supports a (Z, Y, X) tuple of slices only")
        slab, maps = [], []
        for axis, sl in enumerate(key):
            start, stop, step = sl.indices(self.shape[axis])
            if step != 1:
                raise ValueError("ScaledReader does not support strided reads")
            i0, i1, w = _axis_map(self.source_coords(axis, start, stop), self.source_shape[axis])
            a = int(i0.min()) if len(i0) else 0
            b = int(i1.max()) + 1 if len(i1) else 0
            slab.append(slice(a, b))
            maps.append((i0 - a, i1 - a, w))
        if any(len(w) == 0 for _, _, w in maps):
            return np.zeros(tuple(len(w) for _, _, w in maps), np.float32)
        block = np.asarray(self.reader[tuple(slab)]).astype(np.float32)
        return np.ascontiguousarray(_interp(block, maps, 0))


# --- blend / finalize side ---------------------------------------------------------------------------------------

def parts_input_scale(attrs_list):
    """The scale shared by every logits part (1.0 when none carries one); parts that disagree are an error."""
    scales = {float(a.get(SCALE_ATTR, 1.0)) for a in attrs_list}
    if len(scales) > 1:
        raise ValueError(f"The logits parts were predicted with different --input_scale values {sorted(scales)}")
    return scales.pop() if scales else 1.0


def validate_backmap_threshold(threshold):
    """With --input_scale the cut is made after the back-map, on (u + 0.5) / 255 of the interpolated uint8 values,
    which is never below 0.5 / 255: a lower threshold would mark every voxel of the ROI. None (no cut) passes."""
    if threshold is None:
        return
    value = float(threshold)
    if not (0.002 <= value < 1.0):
        raise ValueError(f"With --input_scale, --threshold_value must be in [0.002, 1) (the cut is made after the "
                         f"back-map, where a value below about 0.5/255 marks every voxel), got {threshold}")


def check_finalize_supported(mode, num_parts):
    """Refuse the finalize settings whose output cannot be mapped back to the input grid."""
    if mode != 'binary':
        raise ValueError("Outputs predicted with --input_scale can be finalized in binary mode only: class indices "
                         "and per-class softmax channels cannot be mapped back by interpolation.")
    if num_parts > 1:
        raise ValueError("Outputs predicted with --input_scale are mapped back to the input grid in one pass; run "
                         "blend / finalize with --num_parts 1 (vesuvius.predict itself may still use --num_parts).")


def scaled_output_path(output_path):
    """Where the finalized output on the resampled grid is written before the back-map (removed afterwards)."""
    base = os.fspath(output_path).rstrip('/\\')
    if base.endswith('.zarr'):
        base = base[:-len('.zarr')]
    return base + '.input_scale_tmp.zarr'


def remove_path(path):
    path = os.fspath(path).rstrip('/\\')
    if path.startswith('s3://'):
        from vc_reader.reader import ObjectStore
        ObjectStore(path).remove_all()
    elif os.path.exists(path):
        shutil.rmtree(path)


def backmap_axis(n_roi, scale, n_scaled):
    """For input voxels 0..n_roi-1 of the ROI along one axis: neighbours and weight on the resampled grid."""
    j = (np.arange(n_roi, dtype=np.float64) + 0.5) * scale - 0.5
    return _axis_map(j, n_scaled)


def backmap_block(scaled_block, maps, threshold=None):
    """Map a (C, z, y, x) block of finalized uint8 values back by separable linear interpolation, then round to the
    nearest uint8, or binarize at `threshold` (probability (u + 0.5) / 255, as finalize's uint8 bins)."""
    values = _interp(np.asarray(scaled_block).astype(np.float32), maps, 1)
    if threshold is None:
        return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)
    return np.where((values + 0.5) / 255.0 > threshold, 255, 0).astype(np.uint8)


def backmap_to_input_lattice(scaled_path, output_path, threshold=None, chunk_size=None, compression_level=1,
                             num_workers=None, verbose=True):
    """Write `output_path` on the input voxel grid from the finalized output on the resampled grid."""
    from vc_reader.reader import ZarrWriter, open_zarr

    validate_backmap_threshold(threshold)
    source = open_zarr(scaled_path)
    attrs = dict(source.attrs)
    scale = float(attrs[SCALE_ATTR])
    frame = attrs[FRAME_ATTR]
    origin = [int(v) for v in frame['origin']]
    roi = [int(v) for v in frame['roi_shape']]
    input_shape = [int(v) for v in frame['input_volume_shape']]
    channels, scaled_shape = int(source.shape[0]), [int(v) for v in source.shape[1:]]
    chunks = tuple(int(c) for c in (chunk_size or source.chunks[1:]))
    codec = {'cname': 'zstd', 'level': compression_level, 'shuffle': 1} if compression_level > 0 else {'compressor': None}
    print(f"Mapping the x{scale:g} output {scaled_shape} back onto the input grid {input_shape} "
          f"(ROI origin {origin}, size {roi}){'' if threshold is None else f', threshold {threshold}'}")
    ZarrWriter.create(output_path, shape=(channels, *input_shape), chunks=(1, *chunks), dtype=np.uint8,
                      fill_value=0, overwrite=True, skip_empty=True, **codec)
    axis_maps = [backmap_axis(roi[a], scale, scaled_shape[a]) for a in range(3)]

    starts = [range((origin[a] // chunks[a]) * chunks[a], origin[a] + roi[a], chunks[a]) for a in range(3)]

    def work(start):
        lo = [max(start[a], origin[a]) for a in range(3)]
        hi = [min(start[a] + chunks[a], origin[a] + roi[a]) for a in range(3)]
        slab, maps = [slice(None)], []
        for a in range(3):
            rel = slice(lo[a] - origin[a], hi[a] - origin[a])
            i0, i1, w = (m[rel] for m in axis_maps[a])
            j0, j1 = int(i0.min()), int(i1.max()) + 1
            slab.append(slice(j0, j1))
            maps.append((i0 - j0, i1 - j0, w))
        block = open_zarr(scaled_path, threads=1)[tuple(slab)]
        result = backmap_block(block, maps, threshold)
        if not result.any():
            return 0
        ZarrWriter.open(output_path, skip_empty=True)[(slice(None),) + tuple(slice(lo[a], hi[a]) for a in range(3))] = result
        return 1

    workers = num_workers or max(1, min(8, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        written = sum(pool.map(work, product(*starts)))

    output = ZarrWriter.open(output_path)
    output.attrs.update(attrs)
    output.attrs['original_volume_shape'] = input_shape
    output.attrs['threshold_applied'] = threshold
    output.attrs['input_scale_backmapped'] = True
    if verbose:
        print(f"Wrote {written} non-empty chunks of the back-mapped output to {output_path}")
    return output_path
