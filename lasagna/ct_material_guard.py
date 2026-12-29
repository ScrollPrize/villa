"""Check and, where possible, reseat delivered vertices on native CT material.

Coordinates are absolute XYZ in voxels. CT is a complete uint8 ZYX crop. The
input state encodes the candidate mesh; this step never activates a vertex.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
import os
import sys

import numpy as np
from scipy import ndimage


RADII = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
DIRECTIONS = np.asarray([d for d in product((-1, 0, 1), repeat=3) if any(d)], float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))
# Each triplet uses the same winding and diagonal as the exported grid mesh.
TRIANGLES = (((0, 0), (1, 0), (0, 1)), ((1, 1), (0, 1), (1, 0)))


_HISTOGRAM_BATCH = 128 ** 3  # at most one native acquisition tile per worker


@lru_cache(maxsize=1)
def _vimage_counter():
    """Optional 64-bit Planar8 counter shipped with macOS Accelerate."""
    if sys.platform != "darwin":
        return None
    import ctypes
    from ctypes.util import find_library
    library = find_library("Accelerate")
    if not library:
        return None
    try:
        fn = ctypes.CDLL(library).vImageHistogramCalculation_Planar8
    except (AttributeError, OSError):
        return None

    class Buffer(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p), ("height", ctypes.c_ulong),
                    ("width", ctypes.c_ulong), ("rowBytes", ctypes.c_size_t)]
    fn.argtypes = [ctypes.POINTER(Buffer), ctypes.POINTER(ctypes.c_ulong), ctypes.c_uint32]
    fn.restype = ctypes.c_long

    def count(image):
        # vImage supports positive row padding, but not strided columns.
        height, width = image.shape
        if image.strides[1] != 1 or image.strides[0] < width:
            image = np.ascontiguousarray(image)
        # NumPy may report an arbitrary stride on a singleton dimension.
        row_bytes = max(width, image.strides[0]) if height == 1 else image.strides[0]
        src = Buffer(image.ctypes.data, height, width, row_bytes)
        h = (ctypes.c_ulong * 256)()
        # kvImageDoNotTile=16: independent outer tasks already run in parallel.
        status = fn(ctypes.byref(src), h, 16)
        if status:
            raise ValueError(f"Planar8 histogram failed with vImage error {status}")
        return np.asarray(h, dtype=np.int64)
    return count


def _histogram_bands(volume):
    """Views of at most one native tile; do not copy or flatten a noncompact ROI."""
    _, ylen, xlen = volume.shape
    if volume.flags.c_contiguous or volume.flags.f_contiguous:
        flat = volume.ravel(order="K")
        for start in range(0, len(flat), _HISTOGRAM_BATCH):
            yield flat[start:start+_HISTOGRAM_BATCH].reshape(1,-1)
    else:
        # A cropped plane retains its true row stride. Negative strides,
        # transposes and very long input rows need only bounded temporary memory.
        rows = max(1, _HISTOGRAM_BATCH // xlen)
        for plane in volume:
            for y in range(0, ylen, rows):
                for x in range(0, xlen, _HISTOGRAM_BATCH):
                    yield plane[y:y+rows, x:x+_HISTOGRAM_BATCH]


def _native_histogram(volume):
    """Exact counts of all native uint8 values, including zero padding."""
    if volume.ndim != 3 or volume.dtype != np.uint8 or volume.size == 0:
        raise ValueError("expected a non-empty uint8 ZYX scan")
    vimage = _vimage_counter()
    try:
        from PIL import Image
    except ImportError:
        Image = None

    def count(band):
        # A true XYZ ROI is not necessarily a packed array. Native vImage
        # can traverse these XY pixels directly using the pitch of each row.
        if (vimage is not None and not band.flags.c_contiguous
                and band.strides[1] == 1 and band.strides[0] >= band.shape[1]):
            return vimage(band)
        data = np.ascontiguousarray(band).reshape(-1)
        end = data.size - data.size % 128
        runs = data[:end].reshape(-1, 128)
        occupied = runs.any(axis=1)
        n_live = np.count_nonzero(occupied)
        counts = np.bincount(data[end:], minlength=256).astype(np.int64, copy=False)
        counts[0] += (len(runs) - n_live) * 128
        if n_live:
            live = runs if n_live == len(runs) else runs[occupied]
            if vimage is not None:
                counts += vimage(live)
            elif Image is not None:
                with Image.frombuffer("L", (128, len(live)), live, "raw", "L", 0, 1) as image:
                    counts += image.histogram()
            else:
                counts += np.bincount(live.reshape(-1), minlength=256)
        return counts

    bands = _histogram_bands(volume)
    if volume.size <= _HISTOGRAM_BATCH:
        return sum(map(count, bands))
    with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, 12)) as pool:
        return sum(pool.map(count, bands))


def otsu_nonzero(volume):
    """Between-class variance on 8-bit native voxels, with zero background excluded."""
    histogram = _native_histogram(volume)
    histogram[0] = 0
    p = histogram / max(1, int(histogram.sum()))
    weight = np.cumsum(p)
    moment = np.cumsum(p * np.arange(256))
    with np.errstate(invalid="ignore", divide="ignore"):
        variance = (moment[-1] * weight - moment) ** 2 / (weight * (1 - weight))
    return float(np.nanargmax(np.nan_to_num(variance, nan=-1.0)))


def _inside(xyz, origin, shape_xyz, roi):
    valid = np.isfinite(xyz).all(-1)
    valid &= ((xyz >= origin) & (xyz <= origin + shape_xyz - 1)).all(-1)
    if roi is not None:
        valid &= ((xyz >= roi[0]) & (xyz < roi[1])).all(-1)
    return valid


def _grey(volume, origin, points, dtype):
    # Callers pass only points with complete trilinear support inside the scan.
    coords = np.moveaxis((points - origin)[..., ::-1], -1, 0)
    return ndimage.map_coordinates(volume, coords, order=1, mode="constant",
                                  output=dtype, prefilter=False)


def _neighbour(rows, cols, offset, valid):
    i, j = rows + offset[0], cols + offset[1]
    h, w = valid.shape
    exists = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    idx = np.clip(i, 0, h - 1), np.clip(j, 0, w - 1)
    return idx, exists & valid[idx]


def _geometry_ok(original, current, valid, rows, cols, candidates):
    centre = original[rows, cols]
    good = np.ones(candidates.shape[:2], bool)
    for offset in NEIGHBOURS:
        idx, exists = _neighbour(rows, cols, offset, valid)
        base_dist_sq = np.sum((original[idx] - centre) ** 2, axis=-1)
        new_dist_sq = np.sum((current[idx][:, None, :] - candidates) ** 2, axis=-1)
        good &= ~exists[:, None] | (new_dist_sq <= np.maximum(8.0**2, base_dist_sq)[:, None])
    for triangle in TRIANGLES:
        for k, at in enumerate(triangle):
            offsets = [(vertex[0] - at[0], vertex[1] - at[1])
                       for vertex in (triangle[(k + 1) % 3], triangle[(k + 2) % 3])]
            (a, has_a), (b, has_b) = [_neighbour(rows, cols, offset, valid)
                                      for offset in offsets]
            original_normal = np.cross(original[a] - centre, original[b] - centre)
            new_normal = np.cross(current[a][:, None, :] - candidates,
                                  current[b][:, None, :] - candidates)
            orientation = np.einsum("ij,ikj->ik", original_normal, new_normal)
            # On a degenerate reference triangle a local orientation is unavailable.
            good &= ~(has_a & has_b)[:, None] | (orientation > 1e-12)
    return good


def _reseat_batch(original, current, valid, rows, cols, vol, org, roi,
                  physical_threshold, internal_threshold, segment_minimum, repairs):
    """Vertices in a batch share no triangle or edge. Other batches see committed edits."""
    shape_xyz = np.asarray(vol.shape[::-1])
    remaining = np.arange(len(rows))
    for radius in RADII:
        if not len(remaining):
            break
        i, j = rows[remaining], cols[remaining]
        start = original[i, j]
        candidates = (start[:, None, :] + radius * DIRECTIONS).astype(np.float32).astype(float)
        possible = _inside(candidates, org, shape_xyz, roi)
        possible &= _geometry_ok(original, current, valid, i, j, candidates)
        brightness = np.full(possible.shape, -np.inf)
        brightness[possible] = _grey(vol, org, candidates[possible], np.float64)
        quantized = np.zeros(possible.shape, dtype=np.uint8)
        quantized[possible] = _grey(vol, org, candidates[possible], np.uint8)
        possible &= (quantized > physical_threshold) & (
            brightness > max(internal_threshold, physical_threshold + 0.5))
        initial_grey = _grey(vol, org, start, np.float64)
        placed = np.zeros(len(i), bool)
        while possible.any():
            active = np.flatnonzero(possible.any(1))
            direction = np.argmax(np.where(possible[active], brightness[active], -np.inf), axis=1)
            end = candidates[active, direction]
            minimum = segment_minimum(start[active], end, vol, org)
            safe = minimum >= initial_grey[active] - 1e-8
            accepted = active[safe]
            current[i[accepted], j[accepted]] = end[safe]
            placed[accepted] = True
            possible[active, direction] = False
            possible[accepted] = False
        repairs[str(radius)] += int(placed.sum())
        remaining = remaining[~placed]
    return rows[remaining], cols[remaining]


def secure_material(xyz, state, vol, org, threshold, *, roi=None, segment_minimum=None):
    """Return (exported XYZ, state, diagnostics), without writing or using trace labels.

    The physical threshold is measured on the supplied scan; the independent
    8-bit CT check uses the actual exported float32 vertices. The native
    (unrounded) trilinear grey must also exceed the engine's own threshold.
    To use this inside a dynamically loaded rc6 pass its segment_min_ct function.
    """
    vol = np.asarray(vol)
    original = np.asarray(xyz, dtype=np.float32).astype(float)
    state_out = np.array(state, copy=True)
    org = np.asarray(org, float)
    if vol.ndim != 3 or vol.dtype != np.uint8 or vol.size == 0:
        raise ValueError("expected a non-empty uint8 ZYX scan")
    if (original.ndim != 3 or original.shape[-1] != 3 or state_out.shape != original.shape[:2]
            or org.shape != (3,) or not np.isfinite(org).all() or not np.isfinite(threshold)):
        raise ValueError("expected XYZ mesh, matching vertex states, finite origin and threshold")
    if roi is not None:
        roi = np.asarray(roi, float).reshape(2, 3)
        if not np.isfinite(roi).all() or not (roi[1] > roi[0]).all():
            raise ValueError("expected finite increasing half-open XYZ ROI")
    current = original.copy()
    entered = state_out > 0
    shape_xyz = np.asarray(vol.shape[::-1])
    valid = entered & _inside(original, org, shape_xyz, roi)
    invalid_support = int((entered & ~valid).sum())
    state_out[entered & ~valid] = 0
    # Only native centres inside the requested half-open ROI contribute to
    # its histogram. The one-voxel interpolation halo is used only for sampling.
    native = vol
    if roi is not None:
        lo, hi = np.ceil(np.clip(roi - org, 0, shape_xyz)).astype(np.intp)
        native = vol[tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))]
    repairs = {str(r): 0 for r in RADII}
    if not native.size or not valid.any():
        # A sub-voxel ROI can contain an interpolated point but no native centre.
        # Record that distinction instead of borrowing an exterior threshold.
        uncalibrated = int(valid.sum())
        state_out[valid] = 0
        return current, state_out, {
            "paper_threshold_uint8": None, "engine_threshold_float64": float(threshold),
            "input_delivered": int(entered.sum()), "invalid_support_or_roi": invalid_support,
            "dark_uint8_before": None, "required_reseat": 0, "reseated_by_radius_vox": repairs,
            "withheld_no_threshold": uncalibrated, "withheld_material": 0,
            "final_delivered": 0, "dark_uint8_after": 0,
        }
    physical = otsu_nonzero(native)
    rows, cols = np.nonzero(valid)
    starts = original[rows, cols]
    grey = _grey(vol, org, starts, np.float64)
    grey8 = _grey(vol, org, starts, np.uint8)
    dark8 = grey8 <= physical
    flaws = dark8 | (grey <= threshold)
    rows, cols = rows[flaws], cols[flaws]
    if len(rows) and segment_minimum is None:
        if __package__:
            from .mesh_integrity import segment_min_ct
        else:
            from mesh_integrity import segment_min_ct
        segment_minimum = segment_min_ct
    # Four grid colours prevent simultaneous relocations in the same triangle.
    for colour in range(4):
        group = np.flatnonzero((2 * (rows % 2) + cols % 2) == colour)
        for lo in range(0, len(group), 128):
            batch = group[lo:lo + 128]
            i, j = _reseat_batch(original, current, valid, rows[batch], cols[batch],
                                 vol, org, roi, physical, threshold, segment_minimum, repairs)
            state_out[i, j] = 0
            valid[i, j] = False
    delivered = current[state_out > 0]
    if not _inside(delivered, org, shape_xyz, roi).all():
        raise RuntimeError("published coordinate outside scan support or ROI")
    final_grey8 = _grey(vol, org, delivered, np.uint8)
    final_grey = _grey(vol, org, delivered, np.float64)
    if np.any(final_grey8 <= physical) or np.any(final_grey <= threshold):
        raise RuntimeError("published coordinate without CT material support")
    return current, state_out, {
        "paper_threshold_uint8": physical, "engine_threshold_float64": float(threshold),
        "input_delivered": int(entered.sum()), "invalid_support_or_roi": invalid_support,
        "dark_uint8_before": int(dark8.sum()), "required_reseat": len(rows),
        "reseated_by_radius_vox": repairs, "withheld_no_threshold": 0,
        "withheld_material": len(rows) - sum(repairs.values()),
        "final_delivered": len(delivered), "dark_uint8_after": int((final_grey8 <= physical).sum()),
    }
