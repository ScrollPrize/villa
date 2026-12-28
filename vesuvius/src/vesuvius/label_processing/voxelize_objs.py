#!/usr/bin/env python
import math
import numpy as np
import os
import shutil
import signal
import threading
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import logging
from functools import partial
from itertools import repeat, product
from vc_reader.reader import ZarrWriter, create_group, open_zarr, write_pyramid_level
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import sys
import argparse
from numba import njit
from tqdm import tqdm  # Progress bar

from vc_reader.affine import Affine
from vc_reader.geometry import transform_points
from vc_reader.resident import GridField
from vc_reader.reader import output_pool_stats, set_output_pool_bytes
from vc_reader.reader.auth import is_remote
from vc_reader import tifxyz

# Determine default number of workers: half of CPU count (at least 1)
default_workers = max(1, multiprocessing.cpu_count() // 2)

PYRAMID_LEVELS = 6
PYRAMID_MEMORY_BYTES = 2**30
MERGE_VOXELS = 2**22
SLAB_VOXELS = 2**26
LOAD_ROWS = 512  # a multiple of the 8 rows of a block

# Shared immutable voxel data and output handles for slice worker threads.
_SLICE_STATE = {}
_DOWNSAMPLE_STATE = {}
_DOWNSAMPLE_DATASETS = {}

logger = logging.getLogger(__name__)


def _set_slice_state(state):
    global _SLICE_STATE
    _SLICE_STATE = state


def _write_tif_slice(output_dir, slice_index, slice_data, digits, compression):
    from vc_reader import images

    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"{slice_index:0{digits}d}.tif")
    images.write_tiff(filename, slice_data, compression=compression)


def _write_occupied_tiles(zslice, state):
    """Write the chunks that surfaces touch in one slice, and in the levels that keep it.

    The levels are stride-2 decimations, so level ``n`` holds the voxels whose three
    coordinates are multiples of ``2 ** n``: they are written here, without reading back.
    """
    h, w = state["h"], state["w"]
    z = int(zslice)
    start, stop = z * h * w, (z + 1) * h * w
    spans = [(ids, *np.searchsorted(ids, (start, stop)), normals, frames)
             for ids, normals, frames in state["surfaces"]]
    pixels = np.concatenate([ids[lo:hi] - start for ids, lo, hi, _, _ in spans])
    if not len(pixels):
        return
    # In overlaps the last surface wins, as in process_slice.
    values = [np.repeat(np.arange(1, len(spans) + 1, dtype=state["label_dtype"]),
                        [hi - lo for _, lo, hi, _, _ in spans]), None, None]
    if state["write_normals"]:
        values[1] = np.concatenate([normals[lo:hi] for _, lo, hi, normals, _ in spans])
    if state["include_surface_frame"]:
        values[2] = np.concatenate([frames[lo:hi] for _, lo, hi, _, frames in spans])
    y, x = np.divmod(pixels, w)
    for level, datasets in enumerate(state["levels"]):
        if level:
            if z % 2 ** level:
                return
            keep = (y % 2 == 0) & (x % 2 == 0)
            y, x = y[keep] // 2, x[keep] // 2
            values = [None if value is None else value[keep] for value in values]
        height, width = datasets[0].shape[1:3]
        tile_h, tile_w = datasets[0].chunks[1:3]
        tiles = y // tile_h * (width // tile_w + 1) + x // tile_w
        order = np.argsort(tiles, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(tiles[order])) + 1):
            if not len(group):
                continue
            y0 = int(y[group[0]]) // tile_h * tile_h
            x0 = int(x[group[0]]) // tile_w * tile_w
            shape = (min(tile_h, height - y0), min(tile_w, width - x0))
            inside = (y[group] - y0) * shape[1] + x[group] - x0
            for dataset, value in zip(datasets, values):
                if value is None:
                    continue
                tile = np.zeros((shape[0] * shape[1], *value.shape[1:]), dtype=dataset.dtype)
                tile[inside] = value[group]
                if tile.any():
                    # A complete chunk needs no fill buffer or region copy.
                    if (1, *shape, *value.shape[1:]) == dataset.chunks:
                        key = (z >> level, y0 // tile_h, x0 // tile_w) + (0,) * (value.ndim - 1)
                        dataset.write_chunk(key, tile.reshape(dataset.chunks))
                        continue
                    dataset[z >> level, y0:y0 + shape[0], x0:x0 + shape[1]] = (
                        tile.reshape(*shape, *value.shape[1:]))


def _process_zslice(zslice):
    state = _SLICE_STATE
    if not state:
        raise RuntimeError("Slice processing state is not initialized in the worker.")

    if state["format"] == "zarr":
        _write_occupied_tiles(zslice, state)
    else:
        _, label_img, _, _ = process_slice(zslice, state)
        _write_tif_slice(state["label_store_path"], int(zslice), label_img,
                         state["tif_slice_digits"], state["tif_compression"])
    return zslice


def _set_downsample_state(state):
    global _DOWNSAMPLE_STATE
    global _DOWNSAMPLE_DATASETS
    _DOWNSAMPLE_STATE = state
    _DOWNSAMPLE_DATASETS = {}


def _get_downsample_datasets():
    state = _DOWNSAMPLE_STATE
    if not state:
        raise RuntimeError("Downsample state is not initialized in the worker.")

    datasets = _DOWNSAMPLE_DATASETS.get("datasets")
    if datasets is None:
        # The process pool already reads chunks in parallel.
        parent_ds = open_zarr(state["parent_dataset_path"], threads=1)
        target_ds = ZarrWriter.open(state["target_dataset_path"], skip_empty=True, auth=None)
        datasets = (parent_ds, target_ds)
        _DOWNSAMPLE_DATASETS["datasets"] = datasets
    return datasets


def _iter_chunk_starts(shape, chunks):
    if len(shape) < 3 or len(chunks) < 3:
        raise ValueError("Chunk iteration requires at least three dimensions (z, y, x).")

    z_chunk = max(1, chunks[0])
    y_chunk = max(1, chunks[1])
    x_chunk = max(1, chunks[2])

    for z_start in range(0, shape[0], z_chunk):
        for y_start in range(0, shape[1], y_chunk):
            for x_start in range(0, shape[2], x_chunk):
                yield (z_start, y_start, x_start)


def _downsample_chunk_worker(chunk_start):
    state = _DOWNSAMPLE_STATE
    if not state:
        raise RuntimeError("Downsample state is not initialized in the worker.")

    parent_ds, target_ds = _get_downsample_datasets()

    target_shape = state["target_shape"]
    target_chunks = state["target_chunks"]
    parent_shape = state["parent_shape"]
    down_axes = state["downsample_axes"]
    ndim = target_ds.ndim

    if len(chunk_start) != 3:
        raise ValueError("Chunk start must contain three axes (z, y, x).")

    z_start, y_start, x_start = chunk_start

    z_chunk = max(1, target_chunks[0])
    y_chunk = max(1, target_chunks[1])
    x_chunk = max(1, target_chunks[2])

    z_stop = min(z_start + z_chunk, target_shape[0])
    y_stop = min(y_start + y_chunk, target_shape[1])
    x_stop = min(x_start + x_chunk, target_shape[2])

    target_slices = [
        slice(z_start, z_stop),
        slice(y_start, y_stop),
        slice(x_start, x_stop),
    ]

    parent_slices = []
    for axis, (target_slice, parent_dim) in enumerate(zip(target_slices, parent_shape)):
        start = target_slice.start
        stop = target_slice.stop
        if axis in down_axes:
            parent_start = start * 2
            parent_stop = min(parent_dim, stop * 2)
        else:
            parent_start = start
            parent_stop = min(parent_dim, parent_start + (stop - start))
        parent_slices.append(slice(parent_start, parent_stop))

    if ndim > 3:
        for axis in range(3, ndim):
            target_slices.append(slice(0, target_shape[axis]))
            parent_slices.append(slice(0, parent_shape[axis]))

    target_slices = tuple(target_slices)
    parent_slices = tuple(parent_slices)

    source = np.asarray(parent_ds[parent_slices])
    downsampled = downsample_2x(source, axes=down_axes)

    expected_shape = tuple(s.stop - s.start for s in target_slices)
    if downsampled.shape != expected_shape:
        raise ValueError(
            f"Downsampled chunk shape {downsampled.shape} does not match target chunk shape {expected_shape}."
        )

    target_ds[target_slices] = np.ascontiguousarray(downsampled, dtype=target_ds.dtype)
    return chunk_start


def _rechunk(zarr_array, chunk_size, desc, num_workers):
    if zarr_array is None or chunk_size <= 0:
        return zarr_array

    # Only adjust the spatial axes (z, y, x) to keep channel chunking intact.
    current_chunks = list(zarr_array.chunks)
    target_chunks = list(current_chunks)
    ndim = zarr_array.ndim
    changed = False

    for axis in range(min(3, ndim)):
        desired = min(chunk_size, zarr_array.shape[axis])
        if target_chunks[axis] != desired:
            target_chunks[axis] = desired
            changed = True

    if not changed:
        print(f"{desc} already uses requested chunk size; skipping rechunk.", flush=True)
        return zarr_array

    target_chunks = tuple(target_chunks)
    print(f"Rechunking {desc} to chunks {target_chunks}", flush=True)

    path = zarr_array.path
    tmp_path = f"{path}__rechunk_tmp"
    tmp_array = ZarrWriter.create_like(
        tmp_path, zarr_array, chunks=target_chunks, overwrite=True, skip_empty=True, auth=None
    )
    tmp_array.attrs.put(dict(zarr_array.attrs))

    def copy_chunk(start):
        region = tuple(slice(s, min(s + c, n)) for s, c, n in zip(start, target_chunks, zarr_array.shape))
        tmp_array[region] = zarr_array[region]

    starts = list(product(*(range(0, n, c) for n, c in zip(zarr_array.shape, target_chunks))))
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as executor:
        for _ in tqdm(executor.map(copy_chunk, starts), total=len(starts), desc=f"Rechunk {desc}", leave=False):
            pass

    shutil.rmtree(path)
    os.rename(tmp_path, path)
    return ZarrWriter.open(path, auth=None)


def downsample_2x(array, axes):
    """Downsample array by a factor of 2 along the provided axes."""
    ndim = array.ndim
    norm_axes = [(axis + ndim) % ndim for axis in axes]
    slices = [slice(None)] * ndim
    for axis in norm_axes:
        slices[axis] = slice(0, None, 2)
    return array[tuple(slices)]


def build_pyramid(array, levels, axes):
    """Return a list of arrays representing a 2x pyramid for the input array."""
    outputs = [array]
    for _ in range(1, levels):
        next_level = downsample_2x(outputs[-1], axes)
        outputs.append(next_level)
    return outputs


def find_surfaces(folder, recursive=False):
    """Accept a bundle itself, its parent, or (with --recursive) a directory tree."""
    path = Path(folder)
    if all((path / name).is_file() for name in ("meta.json", "x.tif", "y.tif", "z.tif")):
        return [str(path)]
    return sorted(entry.location for entry in tifxyz.list_surfaces(path, recursive=recursive))


def _map_geometry(values, transform_info, *, vectors=False):
    if transform_info is None or not len(values):
        return values
    perm = transform_info["perm"]
    return transform_points(
        np.ascontiguousarray(values[:, perm]), transform_info["matrix"], vectors=vectors,
    )[:, np.argsort(perm)]


def _unit_vectors(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 1e-12)


def _nearest_samples(ids, distances):
    """Rows of the nearest sample of every voxel, in voxel order; ties keep the first."""
    # The ids arrive as sorted runs, which a stable sort merges much faster than lexsort.
    order = np.argsort(ids, kind="stable")
    ids, distances = ids[order], distances[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    voxel = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ids)]))
    nearest = np.flatnonzero(distances == np.minimum.reduceat(distances, starts)[voxel])
    voxel = voxel[nearest]
    return order[nearest[np.r_[True, voxel[1:] != voxel[:-1]]]]


@njit(cache=True, nogil=True)
def _nearest_in_tile(xyz, depth, height, width, z_start, z_stop):
    """Voxel id, squared distance and row of the sample nearest to each voxel center.

    One pass over the samples with a hash table, in voxel order; ties keep the first
    sample. Samples outside the volume or the z range, or not finite, are dropped.
    """
    bits = 4
    while (1 << bits) < 2 * len(xyz):
        bits += 1
    slots = np.full(1 << bits, -1, dtype=np.int64)
    ids = np.empty(len(xyz), dtype=np.int64)
    distances = np.empty(len(xyz), dtype=np.float64)
    rows = np.empty(len(xyz), dtype=np.int64)
    found = 0
    half = np.float32(0.5)
    for row in range(len(xyz)):
        x, y, z = xyz[row, 0], xyz[row, 1], xyz[row, 2]
        if not (x >= 0 and y >= 0 and z >= 0
                and np.float64(x) < width - 0.5 and np.float64(y) < height - 0.5
                and np.float64(z) < depth - 0.5):
            continue
        i, j, k = int(np.floor(x + half)), int(np.floor(y + half)), int(np.floor(z + half))
        # The sum can round up to the volume edge in float32.
        if i >= width or j >= height or not z_start <= k < min(z_stop, depth):
            continue
        dx, dy, dz = np.float64(x) - i, np.float64(y) - j, np.float64(z) - k
        distance = dx * dx + dy * dy + dz * dz
        voxel = (k * height + j) * width + i
        slot = (np.uint64(voxel) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - bits)
        slot = np.int64(slot)
        while slots[slot] >= 0 and ids[slots[slot]] != voxel:
            slot = (slot + 1) & ((1 << bits) - 1)
        entry = slots[slot]
        if entry < 0:
            entry = slots[slot] = found
            found += 1
        elif distance >= distances[entry]:
            continue
        ids[entry], distances[entry], rows[entry] = voxel, distance, row
    order = np.argsort(ids[:found])
    return ids[:found][order], distances[:found][order], rows[:found][order]


def _block_reduce(values, reduce, size=8):
    """Reduce the two leading axes of ``values`` over blocks of ``size`` rows and columns."""
    for axis in (0, 1):
        values = reduce.reduceat(values, np.arange(0, values.shape[axis], size), axis=axis)
    return values


def _sampling_blocks(grid, low=None, high=None, fast=False):
    """Blocks of cells to sample, as (first row, first column, rows, columns, steps per cell),
    with the number of stretched cells.

    Quarter-voxel spacing needs four steps per voxel of the longest edge, for the whole surface.
    A few long edges make that far too dense everywhere else, so with ``fast`` every block gets
    its own density when that saves most of the samples. That misses some voxels and can add a few.
    Blocks that cannot reach the box from ``low`` to ``high`` (XYZ) are dropped.
    """
    rows, cols = grid.shape[0] - 1, grid.shape[1] - 1
    cells, longest, some_edges = [], [], []
    for axis in (0, 1):
        length = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
        length[~np.isfinite(length)] = 0  # a missing vertex leaves the opposite edges finite
        longest.append(float(length.max()))
        some = length[::max(1, length.shape[0] // 2048), ::max(1, length.shape[1] // 2048)]
        some_edges.append(some[some > 0])
        cells.append(np.maximum(length[:, :-1], length[:, 1:]) if axis == 0
                     else np.maximum(length[:-1], length[1:]))
    some_edges = np.concatenate(some_edges)
    limit = 8 * max(float(np.median(some_edges)) if some_edges.size else 0.0, 1.0)
    peaks = [_block_reduce(edges, np.maximum) for edges in cells]
    steps = [max(1, int(math.ceil(length * 4))) for length in longest]
    # Samples needed block by block, with stretched blocks cell by cell.
    by_block = np.where(np.maximum(*peaks) <= limit, 64 * np.ceil(peaks[0] * 4) * np.ceil(peaks[1] * 4),
                        _block_reduce(np.ceil(cells[0] * 4) * np.ceil(cells[1] * 4), np.add)).sum()
    occupied = np.maximum(*peaks) > 0  # blocks of missing vertices cost nothing either way
    cell_longest = np.maximum(*cells)
    stretched = int((cell_longest > limit).sum())
    if not fast or 64 * int(occupied.sum()) * steps[0] * steps[1] <= 8 * by_block:
        return [(0, 0, rows, cols, *steps)], stretched

    keep = occupied
    if low is not None:
        # Vertices of the block and of the blocks around it hold every bicubic control point.
        mins = _block_reduce(np.where(np.isfinite(grid), grid, np.inf), np.minimum)
        maxs = _block_reduce(np.where(np.isfinite(grid), grid, -np.inf), np.maximum)
        padding = ((1, 1), (1, 1), (0, 0))
        mins, maxs = np.pad(mins, padding, constant_values=np.inf), np.pad(maxs, padding, constant_values=-np.inf)
        shifts = [np.s_[a:mins.shape[0] - 2 + a, b:mins.shape[1] - 2 + b] for a in range(3) for b in range(3)]
        near_low = np.minimum.reduce([mins[shift] for shift in shifts])
        near_high = np.maximum.reduce([maxs[shift] for shift in shifts])
        with np.errstate(invalid="ignore"):
            margin = (near_high - near_low) / 2 + 1
            reaches = ((near_high + margin >= low) & (near_low - margin <= high)).all(axis=-1)
        keep &= reaches[:keep.shape[0], :keep.shape[1]]
    alike = np.maximum(*peaks) <= limit
    blocks = []
    for r, c in np.argwhere(keep & alike).tolist():
        blocks.append((8 * r, 8 * c, min(8, rows - 8 * r), min(8, cols - 8 * c),
                       *(max(1, int(math.ceil(float(peak[r, c]) * 4))) for peak in peaks)))
    for r, c in np.argwhere(keep & ~alike).tolist():
        for row in range(8 * r, min(8 * r + 8, rows)):
            for col in range(8 * c, min(8 * c + 8, cols)):
                if cell_longest[row, col] > 0:
                    blocks.append((row, col, 1, 1, *(max(1, int(math.ceil(float(edges[row, col]) * 4)))
                                                     for edges in cells)))
    return blocks, stretched


def _voxels_per_slice(surface_path, transform_info, spatial_shape):
    """Rough count of the voxels a surface fills in each slice, from the area of its cells."""
    surface = tifxyz.read(surface_path)
    depth, height, width = spatial_shape
    grid = np.full(surface.xyz.shape, np.nan, dtype=np.float32)
    grid[surface.valid] = _map_geometry(surface.xyz[surface.valid], transform_info)
    if min(surface.shape) < 2:
        return np.zeros(depth)
    filled = np.zeros(depth)
    for row in range(0, len(grid) - 1, 64):  # a whole-scroll surface has tens of millions of cells
        part = grid[row:row + 65]
        area = np.linalg.norm(np.cross(part[1:, 1:] - part[:-1, :-1], part[1:, :-1] - part[:-1, 1:]), axis=-1) / 2
        x, y, z = np.moveaxis((part[1:, 1:] + part[:-1, :-1]) / 2, -1, 0)
        inside = ((x >= 0) & (x < width) & (y >= 0) & (y < height) & (z >= 0) & (z < depth)
                  & np.isfinite(area))
        filled += np.bincount(z[inside].astype(np.int64), weights=area[inside], minlength=depth)
    return filled


def process_surface(surface_path, include_normals, include_surface_frame,
                    transform_info, spatial_shape, map_tiles=map, z_range=None, fast=False):
    """Sample bicubic patches into sparse voxels, without constructing a mesh.

    Sample each stored axis at quarter-voxel spacing estimated from its longest
    transformed grid edge. ``fast`` may do so block by block, for drafts.
    This is point-based coverage, not an exact voxel/patch intersection test. UV
    metadata scale does not rescale XYZ coordinate values.
    Each voxel keeps its nearest sample (stable ties); optional directions come
    from that same bicubic patch. Work on at most 256 x 256 queries at a time;
    ``map_tiles`` may run those tiles in parallel but must keep their order.
    ``z_range`` limits the result to some slices of the volume.
    """
    surface = tifxyz.read(surface_path)
    shape = tuple(spatial_shape)
    z_start, z_stop = z_range or (0, shape[0])
    need_frame = include_normals or include_surface_frame
    empty = (np.empty(0, np.int64), np.empty((0, 3), np.float32),
             np.empty((0, 3, 3), np.float32))
    if min(surface.shape) < 2 or not surface.valid.any():
        return empty

    # Transform only valid coordinates: missing vertices remain missing even
    # when an affine translates the sentinel into the output volume.
    grid = np.full(surface.xyz.shape, np.nan, dtype=np.float32)
    points = surface.xyz[surface.valid]
    grid[surface.valid] = _map_geometry(points, transform_info)
    # Samples are transformed after the interpolation, so far from the origin they round away from these vertices.
    size = np.maximum(points.max(axis=0), -points.min(axis=0)).astype(np.float64)
    del points  # a copy of every vertex
    if transform_info is not None:
        perm, matrix = transform_info["perm"], np.abs(transform_info["matrix"].astype(np.float64))
        size = (matrix[:3, :3] @ size[list(perm)] + matrix[:3, 3])[np.argsort(perm)]
    rounding = size * 2.0 ** -19  # as in _cell_bounds
    box_low, box_high = (0, 0, z_start) - rounding, (shape[2], shape[1], z_stop) + rounding
    blocks, stretched = _sampling_blocks(grid, box_low, box_high, fast)
    if stretched and z_start == 0:
        print(f"{surface_path}: {stretched} cells have edges over 8 times the median and may join "
              "vertices across a gap; without --fast they set the density of the whole surface", flush=True)

    def outside(first_row, last_row, first_col, last_col):
        # The bicubic patch stays near the vertices of its cells and their neighbours.
        nearby = grid[max(0, int(first_row) - 1):int(last_row) + 3,
                      max(0, int(first_col) - 1):int(last_col) + 3].reshape(-1, 3)
        nearby = nearby[np.isfinite(nearby[:, 0])]
        if not len(nearby):
            return True
        low, high = nearby.min(axis=0), nearby.max(axis=0)
        margin = (high - low) / 2 + 1
        return bool((high + margin < box_low).any() or (low - margin > box_high).any())

    def sample_tile(start):
        (row, col, rows, cols, row_steps, col_steps), row_start, col_start = start
        if outside(row + row_start / row_steps, row + min(rows, (row_start + 255) / row_steps),
                   col + col_start / col_steps, col + min(cols, (col_start + 255) / col_steps)):
            return None
        rows, cols = np.meshgrid(
            np.arange(row_start, min(row_start + 256, rows * row_steps + 1), dtype=np.float32) / row_steps + row,
            np.arange(col_start, min(col_start + 256, cols * col_steps + 1), dtype=np.float32) / col_steps + col,
            indexing="ij",
        )
        sampled = surface.points_at(rows, cols, interpolation="bicubic", tangents=need_frame)
        xyz, valid = sampled[:2]
        xyz = _map_geometry(xyz[valid], transform_info)
        # Reject out-of-volume samples rather than flattening the surface
        # onto the volume boundary by clamping its control points.
        ids, distances, take = _nearest_in_tile(np.ascontiguousarray(xyz), *shape, z_start, z_stop)
        if not len(ids):
            return None
        normal = frame = None
        if need_frame:
            du = _map_geometry(sampled[2][valid][take], transform_info, vectors=True)
            dv = _map_geometry(sampled[3][valid][take], transform_info, vectors=True)
            normal = _unit_vectors(np.cross(du, dv))
            if include_surface_frame:
                tangent = _unit_vectors(du)
                bitangent = _unit_vectors(np.cross(normal, tangent))
                frame = np.stack((tangent, bitangent, normal), axis=1)
        return ids, distances, normal, frame

    def tile_starts():
        for block in blocks:
            row, col, rows, cols, row_steps, col_steps = block
            for group_row in range(0, rows * row_steps + 1, 4096):
                # Equal distances must keep the first tile in row-major order.
                group_cols = []
                for group_col in range(0, cols * col_steps + 1, 4096):
                    if not outside(row + group_row / row_steps, row + min(rows, (group_row + 4095) / row_steps),
                                   col + group_col / col_steps, col + min(cols, (group_col + 4095) / col_steps)):
                        group_cols.append(group_col)
                for row_start in range(group_row, min(group_row + 4096, rows * row_steps + 1), 256):
                    for group_col in group_cols:
                        for col_start in range(group_col, min(group_col + 4096, cols * col_steps + 1), 256):
                            yield block, row_start, col_start

    parts = [part for part in map_tiles(sample_tile, tile_starts()) if part is not None]
    if not parts:
        return empty

    # Merge one range of voxel ids at a time: the working memory of a merge is many times
    # its result, and every tile is already sorted.
    total = sum(len(part[0]) for part in parts)
    some_ids = np.sort(np.concatenate([part[0][::64] for part in parts]))
    limits = np.unique(some_ids[::max(1, len(some_ids) * MERGE_VOXELS // total)][1:])
    cuts = [np.r_[0, np.searchsorted(part[0], limits), len(part[0])] for part in parts]

    def merge(index):
        pieces = [[array[cut[index]:cut[index + 1]] if array is not None else None for array in part]
                  for part, cut in zip(parts, cuts) if cut[index] < cut[index + 1]]
        if not pieces:
            return empty
        ids, distances, normals, frames = (
            np.concatenate(arrays) if arrays[0] is not None else None for arrays in zip(*pieces))
        take = _nearest_samples(ids, distances)
        return (ids[take], normals[take] if normals is not None else empty[1],
                frames[take] if frames is not None else empty[2])

    ids, normals, frames = map(np.concatenate, zip(*map_tiles(merge, range(len(limits) + 1))))
    if need_frame and (not np.isfinite(normals).all() or
                       np.any(np.linalg.norm(normals, axis=1) < 1e-12)):
        raise ValueError(f"Degenerate surface normal in {surface_path}; check the surface and affine.")
    return ids, normals, frames


@njit(nogil=True, cache=True)
def _position(k, steps):
    """Grid position of sample ``k``, rounded as ``np.arange(..., dtype=np.float32) / steps`` by tiles of 256."""
    tile = k & ~255
    start = np.float32(tile)
    return np.float32(start + np.float32(k - tile) * np.float32(np.float32(tile + 1) - start)) / np.float32(steps)


@njit(nogil=True, cache=True)
def _first_samples(steps, size):
    """First sample of every cell of an axis, and the end of the last cell."""
    firsts = np.arange(size) * steps
    for cell in range(1, size - 1):
        while _position(firsts[cell] - 1, steps) >= cell:
            firsts[cell] -= 1
        while _position(firsts[cell], steps) < cell:
            firsts[cell] += 1
    firsts[-1] += 1
    while _position(firsts[-1] - 1, steps) > size - 1:  # points_at has no patch there
        firsts[-1] -= 1
    return firsts


@njit(nogil=True, cache=True)
def _cell_bounds(patches, row, col, matrix, bounds, nets):
    """For XYZ in the volume, one row each: low, high, most change along a row and a column, rounding, and most
    bending along a row, along a column and across. False if a vertex is missing.

    ``nets`` takes the Bezier points of the cell. They hold it in their hull, and their first and second
    differences hold its slopes and bending.
    """
    origin = patches[row, col]
    for axis in range(3):
        m, net, size = matrix[axis], nets[axis], 0.0
        for i in range(4):
            for j in range(4):
                v = patches[row + i // 2, col + j // 2]
                down, right = (i % 3 != 0) * (3 - 2 * i) / 3, (j % 3 != 0) * (3 - 2 * j) / 3
                net[i, j], total = m[3], 0.0
                for k in range(3):
                    net[i, j] += m[k] * (v[k] + right * v[3 + k] + down * v[6 + k] + down * right * v[9 + k])
                    total += abs(m[k]) * (abs(v[k] - origin[k]) + abs(v[3 + k]) + abs(v[6 + k]) + abs(v[9 + k]))
                size = max(size, total)
        # The most that rounding moves one sample from another. The weights of the vertices sum to one within
        # a rounding, so whole coordinates count for 30 roundings of 2 ** -24 and differences for 180.
        rounding = size * 2.0 ** -16 + abs(m[3]) * 2.0 ** -19
        for k in range(3):
            rounding += abs(m[k] * origin[k]) * 2.0 ** -19
        if not np.isfinite(rounding + net.sum()):
            return False
        bounds[0, axis], bounds[1, axis] = net.min() - rounding, net.max() + rounding
        bounds[2, axis] = 3 * np.abs(net[:, 1:] - net[:, :-1]).max()
        bounds[3, axis] = 3 * np.abs(net[1:] - net[:-1]).max()
        bounds[4, axis] = rounding
        bounds[5, axis] = 6 * np.abs(net[:, 2:] - 2 * net[:, 1:-1] + net[:, :-2]).max()
        bounds[6, axis] = 6 * np.abs(net[2:] - 2 * net[1:-1] + net[:-2]).max()
        bounds[7, axis] = 9 * np.abs(net[1:, 1:] - net[1:, :-1] - net[:-1, 1:] + net[:-1, :-1]).max()
    return True


@njit(nogil=True, cache=True)
def _block_boxes(patches, matrix):
    """Bounds (low and high XYZ) of every block of 8 x 8 cells."""
    rows, cols = patches.shape[0] - 1, patches.shape[1] - 1
    boxes = np.empty(((rows + 7) // 8, (cols + 7) // 8, 6))
    bounds, nets = np.empty((8, 3)), np.empty((3, 4, 4))
    boxes[:, :, :3], boxes[:, :, 3:] = np.inf, -np.inf
    for row in range(rows):
        for col in range(cols):
            if _cell_bounds(patches, row, col, matrix, bounds, nets):
                box = boxes[row // 8, col // 8]
                box[:3], box[3:] = np.minimum(box[:3], bounds[0]), np.maximum(box[3:], bounds[1])
    return boxes


@njit(nogil=True, cache=True)
def _weights(t):
    t2 = t * t
    t3 = t2 * t
    one, two, three = np.float32(1), np.float32(2), np.float32(3)
    return two * t3 - three * t2 + one, t3 - two * t2 + t, -two * t3 + three * t2, t3 - t2


@njit(nogil=True, cache=True)
def _frame(nets, u, w, frame):
    """The plane of a cell at ``u`` along a row and ``w`` down a column.

    Its centre, slopes along the row and the column, normal, and two axes in the plane, each across one slope.
    """
    a, b = 1 - u, 1 - w
    across = (a * a * a, 3 * a * a * u, 3 * a * u * u, u * u * u)
    down = (b * b * b, 3 * b * b * w, 3 * b * w * w, w * w * w)
    slope_across = (-3 * a * a, 3 * a * (a - 2 * u), 3 * u * (2 * a - u), 3 * u * u)
    slope_down = (-3 * b * b, 3 * b * (b - 2 * w), 3 * w * (2 * b - w), 3 * w * w)
    frame[:3] = 0
    for k in range(3):
        for i in range(4):
            for j in range(4):
                v = nets[k, i, j]
                frame[0, k] += down[i] * across[j] * v
                frame[1, k] += down[i] * slope_across[j] * v
                frame[2, k] += slope_down[i] * across[j] * v
    for n, p, q in ((3, 1, 2), (4, 2, 3), (5, 3, 1)):
        for k in range(3):
            x, y = (k + 1) % 3, (k + 2) % 3
            frame[n, k] = frame[p, x] * frame[q, y] - frame[p, y] * frame[q, x]


@njit(nogil=True, cache=True)
def _paint_sample(brick, low, label, patches, corner, row, col, matrix, steps, sample_row, sample_col):
    """Label the voxel of ``brick`` (from ZYX ``low``) that holds one sample, if empty.

    The position of the sample is that of ``Surface.points_at`` to the last bit.
    """
    a, b, c, d = _weights(_position(sample_col, steps[1]) - np.float32(col))
    e, f, g, h = _weights(_position(sample_row, steps[0]) - np.float32(row))
    row, col = row - corner[0], col - corner[1]
    x = y = z = np.float32(0)
    for k in range(3):
        v = ((patches[row, col, k] * a + patches[row, col, 3 + k] * b
              + patches[row, col + 1, k] * c + patches[row, col + 1, 3 + k] * d) * e
             + (patches[row, col, 6 + k] * a + patches[row, col, 9 + k] * b
                + patches[row, col + 1, 6 + k] * c + patches[row, col + 1, 9 + k] * d) * f
             + (patches[row + 1, col, k] * a + patches[row + 1, col, 3 + k] * b
                + patches[row + 1, col + 1, k] * c + patches[row + 1, col + 1, 3 + k] * d) * g
             + (patches[row + 1, col, 6 + k] * a + patches[row + 1, col, 9 + k] * b
                + patches[row + 1, col + 1, 6 + k] * c + patches[row + 1, col + 1, 9 + k] * d) * h)
        x, y, z = y, z, v
    i = j = k = 0
    for axis in range(3):
        value = matrix[axis, 0] * x + matrix[axis, 1] * y + matrix[axis, 2] * z + matrix[axis, 3]
        place = np.floor(value + np.float32(0.5)) - low[2 - axis]
        # Samples below zero are outside, not on the first voxel.
        if not (value >= 0 and 0 <= place < brick.shape[2 - axis]):
            return
        i, j, k = int(place), i, j
    if brick[i, j, k] == 0:
        brick[i, j, k] = label


@njit(nogil=True, cache=True)
def _paint_cell(brick, low, label, patches, corner, row, col, matrix, bounds, nets, steps, rects, frame, finest):
    """Label the empty voxels of ``brick`` (from ZYX ``low``) that hold a sample of one cell.

    Not every sample is visited. A small rectangle of samples is a plane and some bending, which leaves few
    voxels it can reach. Each empty one gets the sample that should fall deepest inside it. If some stay empty,
    the rectangle is halved while it extends more than ``finest`` voxels, or down to single samples. Return whether some may be missing.
    """
    centre, slope_across, slope_down, normal, side, other = frame
    slack, first, last = np.empty(3), np.empty(3, np.int64), np.empty(3, np.int64)
    count, unknown = 1, False
    while count:
        count -= 1
        top, bottom, left, right = rects[count]
        if (bottom - top + 1) * (right - left + 1) <= 8:  # sooner tried than ruled out
            for i in range(top, bottom + 1):
                for j in range(left, right + 1):
                    _paint_sample(brick, low, label, patches, corner, row, col, matrix, steps, i, j)
            continue
        middle, between = (top + bottom) // 2, (left + right) // 2
        u, w = _position(between, steps[1]) - np.float64(col), _position(middle, steps[0]) - np.float64(row)
        high = max(_position(bottom, steps[0]) - row - w, w - (_position(top, steps[0]) - row))
        wide = max(_position(right, steps[1]) - col - u, u - (_position(left, steps[1]) - col))
        _frame(nets, u, w, frame)
        meets, extent = True, 0.0
        for k in range(3):
            # The most a sample leaves the plane, by bending and by its own rounding, half of that between two samples.
            slack[k] = (bounds[5, k] * wide * wide / 2 + bounds[7, k] * wide * high + bounds[6, k] * high * high / 2
                        + bounds[4, k] / 2)
            far = min(abs(slope_across[k]) * wide + abs(slope_down[k]) * high + slack[k],
                      bounds[2, k] * wide + bounds[3, k] * high + bounds[4, k])
            start, size = low[2 - k], brick.shape[2 - k]
            begin, end = np.floor(centre[k] - far + 0.5) - start, np.floor(centre[k] + far + 0.5) - start
            meets &= begin < size and end >= 0 and centre[k] + far >= 0
            if not meets:
                break
            first[k], last[k], extent = int(max(begin, 0)), int(min(end, size - 1)), max(extent, far)
            centre[k] -= start
        if not meets:
            continue
        small, flat, left_empty = extent <= 2, True, False
        if small:
            total = reach = reach_side = reach_other = along = beyond = rise = fall = 0.0
            for k in range(3):
                total += abs(normal[k])
                rise, fall = rise + abs(slope_across[k]), fall + abs(slope_down[k])
                reach += abs(normal[k]) * (0.5 + slack[k])
                reach_side += abs(side[k]) * (0.5 + slack[k])
                reach_other += abs(other[k]) * (0.5 + slack[k])
                beyond += side[k] * slope_across[k]
                along += other[k] * slope_down[k]
            # Parallel slopes leave a normal made of rounding, about 1e-15 of their product, which rules out nothing.
            flat = beyond != 0 and along != 0 and total > 1e-6 * rise * fall
            if not flat:  # folded onto a line, there is nothing to aim at
                _paint_sample(brick, low, label, patches, corner, row, col, matrix, steps, middle, between)
            reach_side, reach_other = reach_side + abs(beyond) * wide, reach_other + abs(along) * high
            nx, ny, nz = normal
            for z in range(first[2], last[2] + 1):
                for y in range(first[1], last[1] + 1):
                    level = ny * (y - centre[1]) + nz * (z - centre[2])
                    begin, end = first[0], last[0]
                    if flat and abs(nx) > 1e-9 * total:
                        at, half = centre[0] - level / nx, reach / abs(nx) + 1e-6
                        if at + half < begin or at - half > end:
                            continue
                        begin, end = int(np.ceil(max(at - half, begin))), int(np.floor(min(at + half, end)))
                    for x in range(begin, end + 1):
                        if brick[z, y, x]:
                            continue
                        dx, dy, dz = x - centre[0], y - centre[1], z - centre[2]
                        if flat:
                            if (abs(side[0] * dx + side[1] * dy + side[2] * dz) > reach_side * (1 + 1e-9)
                                    or abs(other[0] * dx + other[1] * dy + other[2] * dz) > reach_other * (1 + 1e-9)):
                                continue
                            # The point of the plane deepest inside the voxel, and the sample nearest to it.
                            deep = -(nx * dx + level) / total
                            dx, dy, dz = dx + deep * np.sign(nx), dy + deep * np.sign(ny), dz + deep * np.sign(nz)
                            s = u + (side[0] * dx + side[1] * dy + side[2] * dz) / beyond
                            t = w + (other[0] * dx + other[1] * dy + other[2] * dz) / along
                            i = int(np.rint(min(max((row + t) * steps[0], top), bottom)))
                            j = int(np.rint(min(max((col + s) * steps[1], left), right)))
                            _paint_sample(brick, low, label, patches, corner, row, col, matrix, steps, i, j)
                        left_empty |= brick[z, y, x] == 0
        unknown |= left_empty
        if not small or (left_empty and (extent > finest or (not flat and extent > 0.25))):
            if left == right or (top < bottom and high * bounds[3].max() >= wide * bounds[2].max()):
                rects[count], rects[count + 1] = (top, middle, left, right), (middle + 1, bottom, left, right)
            else:
                rects[count], rects[count + 1] = (top, bottom, left, between), (top, bottom, between + 1, right)
            count += 2
    return unknown


@njit(nogil=True, cache=True)
def _paint(brick, low, label, patches, corner, blocks, fast, matrix, steps, first_rows, first_cols):
    """Paint the cells of ``blocks``, the first row and column of 8 x 8 cells. ``patches`` starts at ``corner``."""
    bounds, nets, frame = np.empty((8, 3)), np.empty((3, 4, 4)), np.empty((6, 3))
    rects, unknown = np.empty((130, 4), np.int64), np.ones((len(blocks), 64), np.bool_)
    # Cells next to each other fill most of what the first pass leaves. The fast mode stops there.
    for finest in (np.inf, 0.0):
        if fast and finest == 0:
            break
        for n in range(len(blocks)):
            for cell in range(64):
                row, col = blocks[n, 0] + cell // 8, blocks[n, 1] + cell % 8
                if (unknown[n, cell] and row < len(first_rows) - 1 and col < len(first_cols) - 1
                        and first_rows[row] < first_rows[row + 1] and first_cols[col] < first_cols[col + 1]
                        and _cell_bounds(patches, row - corner[0], col - corner[1], matrix, bounds, nets)):
                    rects[0] = first_rows[row], first_rows[row + 1] - 1, first_cols[col], first_cols[col + 1] - 1
                    unknown[n, cell] = _paint_cell(
                        brick, low, label, patches, corner, row, col, matrix, bounds, nets, steps, rects, frame, finest)
                else:
                    unknown[n, cell] = False


def _patches(vertices, rows, cols):
    """A window of a grid of vertices, NaN where one is missing, with the slopes that ``points_at`` takes.

    A slope depends on the vertices up to two away, so the window is computed with that margin.
    """
    window = tuple(slice(max(0, some.start - 2), some.stop + 2) for some in (rows, cols))
    field = GridField(vertices[window], ~np.isnan(vertices[window][..., 0]))
    inside = tuple(slice(some.start - wide.start, some.stop - wide.start) for some, wide in zip((rows, cols), window))
    return np.concatenate((field.xyz, field.derivatives[0]))[(slice(None), *inside)].transpose(1, 2, 0, 3).reshape(
        rows.stop - rows.start, cols.stop - cols.start, 12)


def _load_surface(surface_path, transform_info):
    """A surface with its sampling, and the bounds of its blocks of cells.

    Only the vertices stay in memory, 12 bytes each. Their slopes take 36 more and are computed where they are used.
    """
    surface = tifxyz.read(surface_path)
    if min(surface.shape) < 2:
        return None, np.empty((0, 2), np.int64), np.empty((0, 6))
    height, width = surface.shape
    vertices = np.full((height, width, 3), np.nan, dtype=np.float32)
    perm, matrix = [0, 1, 2], np.eye(3, 4, dtype=np.float32)
    if transform_info is not None:
        perm = list(transform_info["perm"])
        matrix = np.ascontiguousarray(transform_info["matrix"][np.argsort(perm)])
    longest, filled = [0.0, 0.0], []
    for start in range(0, height - 1, LOAD_ROWS):
        rows = slice(start, min(start + LOAD_ROWS + 1, height))
        valid = surface.valid[rows]
        vertices[rows][valid] = surface.xyz[rows][valid][:, perm]
        grid = np.full((*valid.shape, 3), np.nan, dtype=np.float32)
        grid[valid] = _map_geometry(surface.xyz[rows][valid], transform_info)
        for axis in (0, 1):
            length = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
            longest[axis] = max(longest[axis], float(np.max(length, initial=0, where=np.isfinite(length))))
        filled.append(rows)
    steps = tuple(max(1, int(math.ceil(4 * length))) for length in longest)
    boxes = np.concatenate([_block_boxes(_patches(vertices, rows, slice(0, width)), matrix) for rows in filled])
    blocks = np.argwhere(np.isfinite(boxes[:, :, 0]))
    firsts = [_first_samples(step, size) for step, size in zip(steps, surface.shape)]
    return (vertices, matrix, steps, *firsts), 8 * blocks, boxes[tuple(blocks.T)]


def _warn_outside(boxes, spatial_shape):
    """Say so when surfaces miss the volume: usually the shape or the affine is of another scan level."""
    size = np.array(spatial_shape[::-1])
    outside = sum(not np.any(np.all((box[:, :3] <= size) & (box[:, 3:] >= -1), axis=1)) for box in boxes)
    if outside:
        print(f"WARNING: {outside} of {len(boxes)} surfaces are outside the volume and get no voxels. "
              "Check --spatial-shape and --transform.")
        every = np.concatenate(boxes)
        if len(every):
            low, high = every[:, 2::-1].min(axis=0).round().astype(int), every[:, :2:-1].max(axis=0).round().astype(int)
            print(f"The surfaces span (z, y, x) = {tuple(low.tolist())} to {tuple(high.tolist())}.")


def _paint_labels(surfaces, spatial_shape, levels, workers, fast):
    """Write the label levels brick by brick: a brick is one chunk wide and as deep as the coarsest step."""
    depth, height, width = spatial_shape
    surfaces, blocks, boxes = zip(*surfaces)
    labels = np.repeat(np.arange(len(blocks)) + 1, [len(some) for some in blocks])
    blocks, boxes = np.concatenate(blocks), np.concatenate(boxes)
    # Slabs start at slices that every level keeps; huge chunks alone make them thinner.
    step = min(2 ** (PYRAMID_LEVELS - 1),
               max(2 ** (len(levels) - 1), SLAB_VOXELS // math.prod(levels[0].chunks)))

    def meeting(near, axis, low, size):
        return near[(boxes[near, axis] <= low + size) & (boxes[near, axis + 3] >= low - 1)]

    class Windows(dict):
        """The patches that one slab needs of each surface, made when a chunk first asks for them."""
        def __init__(self, near):
            self.near, self.waiting = near, np.ones(len(near), np.bool_)
            self.left = np.bincount(labels[near], minlength=len(surfaces) + 1)

        def __missing__(self, label):
            vertices = surfaces[label - 1][0]
            some = blocks[self.near[labels[self.near] == label]]
            low, high = some.min(axis=0), np.minimum(some.max(axis=0) + 9, vertices.shape[:2])
            window = _patches(vertices, slice(low[0], high[0]), slice(low[1], high[1]))
            self[label] = window, (int(low[0]), int(low[1]))
            return self[label]

        def painted(self, label, some):
            """Drop the patches of a surface with its last block: they take four times its vertices."""
            places = np.searchsorted(self.near, some)
            self.left[label] -= np.count_nonzero(self.waiting[places])
            self.waiting[places] = False
            if not self.left[label]:
                del self[label]  # a chunk that only shares a block with an earlier one makes them again

    def paint(level, z, row, col, near, windows):
        """One chunk of a level through the slab at ``z``, made of up to four of the level below."""
        chunk = levels[level].chunks[1:]
        size, low = [side << level for side in chunk], (z, row * chunk[0] << level, col * chunk[1] << level)
        near = meeting(meeting(near, 1, low[1], size[0]), 0, low[2], size[1])
        if not len(near) or low[1] >= height or low[2] >= width:
            return None
        thick = min(step, depth - z)
        brick = np.zeros((-(-thick >> level), *chunk), dtype=levels[0].dtype)
        if level == 0:
            inside = brick[:, :height - low[1], :width - low[2]]
            for label in np.unique(labels[near])[::-1]:  # later surfaces win: they go first
                some = near[labels[near] == label]
                _paint(inside, low, label, *windows[label], blocks[some], fast, *surfaces[label - 1][1:])
                if len(surfaces) > 1:  # the slab drops the patches of a single surface anyway
                    windows.painted(label, some)
        else:
            for r, c in product(range(2), repeat=2):
                finer = paint(level - 1, z, 2 * row + r, 2 * col + c, near, windows)
                if finer is not None:
                    finer = finer[::2, ::2, ::2]
                    part = brick[:, r * finer.shape[1]:, c * finer.shape[2]:][:, :finer.shape[1], :finer.shape[2]]
                    part[:] = finer[:, :part.shape[1], :part.shape[2]]
        for index, tile in enumerate(brick, start=z >> level):
            if tile.any():
                levels[level].write_chunk((index, row, col), tile[None])
        return brick

    def paint_slab(z):
        near = meeting(np.arange(len(boxes)), 2, z, step)
        top = len(levels) - 1
        size = [side << top for side in levels[top].chunks[1:]]
        windows = Windows(near)
        for row in range(-(-height // size[0])):
            beside = meeting(near, 1, row * size[0], size[0])
            if len(beside):  # with small chunks most are empty
                first, last = max(boxes[beside, 0].min(), 0), min(boxes[beside, 3].max() + 1, width - 1)
                for col in range(int(first // size[1]), int(last // size[1]) + 1):
                    paint(top, z, row, col, beside, windows)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        starts = range(0, depth, step)
        for _ in tqdm(executor.map(paint_slab, starts), total=len(starts), desc="Slabs painted"):
            pass


def process_slice(zslice, state):
    """Write sorted surfaces in label order; later surfaces win overlaps."""
    h, w = state["h"], state["w"]
    label_img = np.zeros((h, w), dtype=state["label_dtype"])
    normals_img = np.zeros((h, w, 3), np.float32) if state["include_normals"] else None
    frame_img = np.zeros((h, w, 3, 3), np.float32) if state["include_surface_frame"] else None
    start, stop = int(zslice) * h * w, (int(zslice) + 1) * h * w
    for label, (ids, normals, frames) in enumerate(state["surfaces"], start=1):
        lo, hi = np.searchsorted(ids, (start, stop))
        pixels = ids[lo:hi] - start
        label_img.reshape(-1)[pixels] = label
        if normals_img is not None:
            normals_img.reshape(-1, 3)[pixels] = normals[lo:hi]
        if frame_img is not None:
            frame_img.reshape(-1, 3, 3)[pixels] = frames[lo:hi]
    return zslice, label_img, normals_img, frame_img


def main():
    parser = argparse.ArgumentParser(
        description="Voxelize tifxyz surfaces using bicubic interpolation into OME-Zarr volumes or TIFF stacks."
    )
    parser.add_argument("folder",
                        help="Path to a tifxyz directory or a folder containing tifxyz directories")
    parser.add_argument(
        "--spatial-shape",
        required=True,
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="Total output spatial shape as integers in the order (z, y, x)",
    )
    parser.add_argument(
        "--transform",
        help="Path to JSON file containing an affine transform (3x4 or 4x4, row-major)",
    )
    parser.add_argument(
        "--transform-axis-order",
        default="xyz",
        choices=["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"],
        help="Axis order used by the affine transform definition (default: xyz)",
    )
    parser.add_argument(
        "--transform-invert",
        action="store_true",
        help="Invert the provided affine before applying",
    )
    parser.add_argument("--output_path", default="mesh_labels.zarr",
                        help="Path to the label OME-Zarr store (default: mesh_labels.zarr)")
    parser.add_argument("--fast", action="store_true",
                        help="Sample less, for drafts: some voxels are missing or get the label of another surface")
    parser.add_argument("--num_workers", type=int, default=default_workers,
                        help="Number of workers to use (default: half of CPU count)")
    parser.add_argument("--recursive", action="store_true",
                        help="Search recursively for tifxyz directories below the input folder")
    parser.add_argument("--chunk_size", type=int, default=0,
                        help="Override chunk edge length for Zarr datasets (use 0 for auto)")
    parser.add_argument("--label-dtype", default="uint16",
                        choices=["uint8", "uint16"],
                        help="Unsigned integer dtype for the label volume (default: uint16)")
    parser.add_argument("--format", default="zarr", choices=["zarr", "tifs"],
                        help="Output format for the label volume (default: zarr)")
    parser.add_argument("--output_normals", action="store_true",
                        help="Also export per-voxel surface normals as an OME-Zarr pyramid")
    parser.add_argument("--normals_output_path", default="mesh_normals.zarr",
                        help="Path to the normals OME-Zarr store (default: mesh_normals.zarr)")
    parser.add_argument("--normals_dtype", default="float16",
                        help="Floating point dtype for the normals pyramid (must be <= float16)")
    parser.add_argument("--output_surface_frame", action="store_true",
                        help="Export per-voxel surface frames (t_u, t_v, n) as an OME-Zarr pyramid")
    parser.add_argument("--surface_frame_output_path", default="mesh_surface_frame.zarr",
                        help="Path to the surface frame OME-Zarr store (default: mesh_surface_frame.zarr)")
    parser.add_argument("--surface_frame_dtype", default="float16",
                        help="Floating point dtype for the surface frame pyramid (must be <= float16)")
    args = parser.parse_args()

    with ExitStack() as stack:
        stack.callback(set_output_pool_bytes, output_pool_stats()["max_bytes"])  # _voxelize can turn the pool off
        staged = {}

        def stage(*paths):
            targets = {}
            for path in paths:
                if path and not is_remote(path):
                    target = Path(path)
                    targets[path] = target.parent.resolve() / target.name
            outputs = {}
            for path, target in sorted(targets.items(), key=lambda item: len(item[1].parts)):
                for root, store in staged.items():
                    if target.is_relative_to(root):
                        outputs[path] = store / target.relative_to(root)
                        break
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    directory = stack.enter_context(TemporaryDirectory(dir=target.parent))
                    outputs[path] = staged[target] = Path(directory) / "store"
            return tuple(outputs.get(path, path) for path in paths)

        _voxelize(args, parser, stage)
        _publish(staged)

    if args.format == "zarr":
        print("Completed OME-Zarr export.")
    else:
        print("Completed TIFF slice export.")


def _publish(staged):
    """Move every finished store onto its target, or leave all the previous outputs in place."""
    # Ctrl+C waits for the renames to end, or it could come between a rename and the record of it.
    handler = signal.getsignal(signal.SIGINT)
    defer = callable(handler) and threading.current_thread() is threading.main_thread()
    interrupts = []
    if defer:
        signal.signal(signal.SIGINT, lambda *call: interrupts.append(call))
    backups = {}
    try:
        try:
            for target in staged:
                if os.path.lexists(target):
                    # Not in the temporary directory of the store, which is deleted whatever happens.
                    backups[target] = Path(mkdtemp(prefix=f"{target.name}-previous-", dir=target.parent)) / target.name
                    target.rename(backups[target])
            for target, store in staged.items():
                store.rename(target)
            if interrupts:
                handler(*interrupts[0])
        except BaseException:
            for target, store in staged.items():
                try:
                    if not os.path.lexists(store):
                        target.rename(store)
                    if target in backups and os.path.lexists(backups[target]):
                        backups[target].rename(target)
                except OSError as exc:
                    print(f"ERROR: could not restore {target}: {exc}")
            raise
        for target, backup in backups.items():
            backup.rename(staged[target].parent / "previous")  # deleted with the temporary directory
    finally:
        try:
            for target, backup in backups.items():
                if os.path.lexists(backup):
                    print(f"WARNING: the previous {target} is in {backup}")
                else:
                    backup.parent.rmdir()
        finally:
            if defer:
                signal.signal(signal.SIGINT, handler)


def _voxelize(args, parser, stage):
    label_dtype = np.dtype(args.label_dtype)
    if label_dtype.kind != "u":
        print("ERROR: label dtype must be an unsigned integer type.")
        sys.exit(1)
    if label_dtype.itemsize > 2:
        print("ERROR: label dtype cannot exceed 16 bits per voxel.")
        sys.exit(1)
    args.label_dtype = label_dtype
    print(f"Label output dtype: {label_dtype}")

    if args.format == "tifs":
        if args.output_normals or args.output_surface_frame:
            print("ERROR: TIFF output format does not support normals or surface frame volumes.")
            sys.exit(1)
        if args.chunk_size > 0:
            print("Warning: chunk_size is ignored when using TIFF output.")
            args.chunk_size = 0

    if args.chunk_size < 0:
        print("ERROR: chunk_size must be non-negative.")
        sys.exit(1)

    transform_info = None
    if args.transform:
        transform_path = args.transform
        if not os.path.exists(transform_path):
            print(f"ERROR: transform file '{transform_path}' does not exist.")
            sys.exit(1)
        try:
            transform = Affine.load_transform_json(str(transform_path), allow_singular=True)
        except Exception as exc:
            print(f"ERROR: failed to load transform: {exc}")
            sys.exit(1)

        if args.transform_invert:
            try:
                transform = transform.inverse()
                print("Applying inverse of provided affine (--transform-invert).")
            except ValueError:
                print("ERROR: Provided affine transform is non-invertible.")
                sys.exit(1)

        try:
            order = args.transform_axis_order.lower()
            if sorted(order) != ["x", "y", "z"]:
                raise ValueError("Transform axis order must be a permutation of xyz")
            perm = tuple("xyz".index(c) for c in order)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)

        transform_info = {
            "matrix": np.asarray(transform.matrix, dtype=np.float32),
            "perm": perm,
            "axis_order": args.transform_axis_order,
        }

        print(f"Loaded affine transform from {transform_path}")
        print(f"Affine axis order: {args.transform_axis_order}")

    normals_dtype = None
    if args.output_normals:
        normals_dtype = np.dtype(args.normals_dtype)
        if normals_dtype.kind != 'f':
            print("ERROR: normals dtype must be a floating point type.")
            sys.exit(1)
        if normals_dtype.itemsize * 8 > 16:
            print("ERROR: normals dtype cannot exceed 16 bits per component.")
            sys.exit(1)

    surface_frame_dtype = None
    if args.output_surface_frame:
        surface_frame_dtype = np.dtype(args.surface_frame_dtype)
        if surface_frame_dtype.kind != 'f':
            print("ERROR: surface frame dtype must be a floating point type.")
            sys.exit(1)
        if surface_frame_dtype.itemsize * 8 > 16:
            print("ERROR: surface frame dtype cannot exceed 16 bits per component.")
            sys.exit(1)

    # Use the provided number of workers.
    N_PROCESSES = args.num_workers
    if N_PROCESSES < 1:
        parser.error("num_workers must be positive")
    print(f"Using {N_PROCESSES} workers")

    # Folder containing tifxyz surfaces.
    folder_path = args.folder
    print(f"Using surface folder: {folder_path}")

    z_dim, y_dim, x_dim = args.spatial_shape
    if z_dim <= 0 or y_dim <= 0 or x_dim <= 0:
        print("ERROR: spatial shape dimensions must be positive integers.")
        sys.exit(1)

    h = y_dim
    w = x_dim
    print(
        f"Using spatial shape (z, y, x)=({z_dim}, {y_dim}, {x_dim}) -> (height, width)=({h}, {w})"
    )

    out_path = args.output_path
    print(f"Label output ({args.format}) path: {out_path}")
    if args.format == "tifs":
        if os.path.exists(out_path):
            if not os.path.isdir(out_path):
                print(f"ERROR: TIFF output path '{out_path}' must be a directory.")
                sys.exit(1)
            if any(os.scandir(out_path)):
                print(f"ERROR: TIFF output directory '{out_path}' must be empty.")
                sys.exit(1)
        else:
            os.makedirs(out_path, exist_ok=True)

    normals_out_path = None
    if args.output_normals:
        normals_out_path = args.normals_output_path
        print(f"Normals OME-Zarr output path: {normals_out_path}")

    surface_frame_out_path = None
    if args.output_surface_frame:
        surface_frame_out_path = args.surface_frame_output_path
        print(f"Surface frame OME-Zarr output path: {surface_frame_out_path}")

    surface_paths = find_surfaces(folder_path, args.recursive)
    if not surface_paths:
        parser.error(f"No tifxyz surfaces found in {folder_path}")
    if len(surface_paths) > np.iinfo(label_dtype).max:
        parser.error(f"label dtype {label_dtype} cannot represent {len(surface_paths)} surfaces")
    print(f"Found {len(surface_paths)} surfaces to process")
    # Labels alone are painted brick by brick, without a list of voxels per surface.
    painted = args.format == "zarr" and not (args.output_normals or args.output_surface_frame)
    if args.fast:
        print("WARNING: --fast samples less than the default, so the output differs from it: "
              "some voxels are missing or get the label of another surface, "
              "and TIFFs, normals and frames can gain a few.")
    if painted:  # read before an existing output is replaced
        if len(surface_paths) > 1:
            set_output_pool_bytes(0)  # it would keep the read buffers of every surface, up to 1 GiB, and nothing reads later
        with ThreadPoolExecutor(max_workers=N_PROCESSES) as executor:
            surfaces = list(executor.map(_load_surface, surface_paths, repeat(transform_info)))
        _warn_outside([boxes for _, _, boxes in surfaces], args.spatial_shape)
    # Surfaces that fill more voxels than fit in memory are done in slabs of slices.
    filled = np.zeros(z_dim)
    for surface_path in () if painted else surface_paths:
        filled += _voxels_per_slice(surface_path, transform_info, args.spatial_shape)
    slab_of_slice = (np.cumsum(filled) // SLAB_VOXELS).astype(np.int64)
    # Slabs start at slices that every level keeps, so no coarse voxel is shared by two.
    step = 2 ** (PYRAMID_LEVELS - 1)
    limits = sorted({0, z_dim, *(np.flatnonzero(np.diff(slab_of_slice)) // step * step).tolist()})
    slabs = [] if painted else list(zip(limits[:-1], limits[1:]))
    if len(slabs) > 1:
        print(f"About {filled.sum():.2g} voxels: working in {len(slabs)} slabs of slices.")

    def sample_surfaces(z_range):
        # Native surface sampling releases the GIL; threads also avoid copying the
        # sparse results through process pipes and work with every start method.
        # Tiles have their own pool, so that one large surface also uses every worker.
        with ThreadPoolExecutor(max_workers=N_PROCESSES) as executor, \
                ThreadPoolExecutor(max_workers=N_PROCESSES) as tile_executor:
            surfaces = list(tqdm(executor.map(
                process_surface, surface_paths, repeat(args.output_normals),
                repeat(args.output_surface_frame), repeat(transform_info), repeat(args.spatial_shape),
                # Bounded: a large surface has millions of tiles, too many to queue at once.
                repeat(partial(tile_executor.map, buffersize=4 * N_PROCESSES)), repeat(z_range), repeat(args.fast),
            ), total=len(surface_paths), desc="Surfaces sampled"))
        occupied = [ids for ids, _, _ in surfaces if len(ids)]
        if not occupied:
            return surfaces, np.empty(0, dtype=np.int64)
        z_min = min(int(ids[0] // (h * w)) for ids in occupied)
        z_max = max(int(ids[-1] // (h * w)) for ids in occupied)
        return surfaces, np.arange(z_min, z_max + 1)

    num_levels = PYRAMID_LEVELS
    codec = {"cname": "zstd", "level": 3, "shuffle": 2}

    def compute_level_shape(base_shape, level, downsample_axes):
        shape = list(base_shape)
        factor = 2 ** level
        for axis in downsample_axes:
            shape[axis] = int(math.ceil(shape[axis] / factor))
        return tuple(shape)

    def compute_chunks(shape, chunk_size, level):
        if chunk_size > 0:
            spatial_axes = min(3, len(shape))
            chunks = []
            for axis, dim in enumerate(shape):
                if axis == 0 and level == 0:
                    chunks.append(1)
                elif axis < spatial_axes:
                    chunks.append(min(chunk_size, dim))
                else:
                    chunks.append(dim)
        else:
            chunks = list(shape)
            if chunks:
                chunks[0] = 1
            if len(chunks) > 1:
                chunks[1] = min(512, chunks[1])
            if len(chunks) > 2:
                chunks[2] = min(512, chunks[2])
            for axis in range(3, len(chunks)):
                chunks[axis] = shape[axis]
        return tuple(chunks)

    # Sampling can fail or be interrupted even in the last slab.
    if args.format == "zarr" or args.output_normals or args.output_surface_frame:
        out_path, normals_out_path, surface_frame_out_path = stage(out_path, normals_out_path, surface_frame_out_path)

    label_datasets = []
    if args.format == "zarr":
        label_root = create_group(out_path, overwrite=True, auth=None)
        label_base_shape = (z_dim, h, w)
        label_axes = [
            {"name": "z", "type": "space", "unit": "index"},
            {"name": "y", "type": "space", "unit": "pixel"},
            {"name": "x", "type": "space", "unit": "pixel"},
        ]
        label_translation = [0.0, 0.0, 0.0]
        label_datasets_meta = []

        for level in range(num_levels):
            level_shape = compute_level_shape(label_base_shape, level, (0, 1, 2))
            level_chunks = compute_chunks(level_shape, args.chunk_size, level)
            dataset_name = f"{level}"
            ds = label_root.create_array(
                dataset_name,
                shape=level_shape,
                chunks=level_chunks,
                dtype=label_dtype,
                overwrite=True,
                **codec,
            )
            label_datasets.append(ds)
            scale_vector = [float(2 ** level), float(2 ** level), float(2 ** level)]
            label_datasets_meta.append(
                {
                    "path": dataset_name,
                    "coordinateTransformations": [
                        {"type": "scale", "scale": scale_vector},
                        {"type": "translation", "translation": list(label_translation)},
                    ],
                }
            )

        label_root.attrs["multiscales"] = [
            {
                "version": "0.4",
                "name": "labels",
                "axes": label_axes,
                "datasets": label_datasets_meta,
            }
        ]
        label_root.attrs["image-label"] = {
            "version": "0.4",
            "colors": [],
        }


    normals_datasets = []
    if args.output_normals:
        normals_root = create_group(normals_out_path, overwrite=True, auth=None)
        normals_base_shape = (z_dim, h, w, 3)
        normals_axes = [
            {"name": "z", "type": "space", "unit": "index"},
            {"name": "y", "type": "space", "unit": "pixel"},
            {"name": "x", "type": "space", "unit": "pixel"},
            {"name": "c", "type": "channel"},
        ]
        normals_translation = [0.0, 0.0, 0.0, 0.0]
        normals_datasets_meta = []

        for level in range(num_levels):
            level_shape = compute_level_shape(normals_base_shape, level, (0, 1, 2))
            level_chunks = compute_chunks(level_shape, args.chunk_size, level)
            dataset_name = f"{level}"
            ds = normals_root.create_array(
                dataset_name,
                shape=level_shape,
                chunks=level_chunks,
                dtype=normals_dtype,
                overwrite=True,
                **codec,
            )
            normals_datasets.append(ds)
            scale_vector = [float(2 ** level), float(2 ** level), float(2 ** level), 1.0]
            normals_datasets_meta.append(
                {
                    "path": dataset_name,
                    "coordinateTransformations": [
                        {"type": "scale", "scale": scale_vector},
                        {"type": "translation", "translation": list(normals_translation)},
                    ],
                }
            )

        normals_root.attrs["multiscales"] = [
            {
                "version": "0.4",
                "name": "normals",
                "axes": normals_axes,
                "datasets": normals_datasets_meta,
            }
        ]


    surface_frame_datasets = []

    if args.output_surface_frame:
        surface_frame_root = create_group(surface_frame_out_path, overwrite=True, auth=None)
        surface_frame_base_shape = (z_dim, h, w, 3, 3)
        surface_frame_axes = [
            {"name": "z", "type": "space", "unit": "index"},
            {"name": "y", "type": "space", "unit": "pixel"},
            {"name": "x", "type": "space", "unit": "pixel"},
            {"name": "f", "type": "parametric", "description": ["t_u", "t_v", "n"]},
            {"name": "c", "type": "space", "unit": "direction"},
        ]
        surface_frame_translation = [0.0, 0.0, 0.0, 0.0, 0.0]
        surface_frame_datasets_meta = []

        for level in range(num_levels):
            level_shape = compute_level_shape(surface_frame_base_shape, level, (0, 1, 2))
            level_chunks = compute_chunks(level_shape, args.chunk_size, level)
            dataset_name = f"{level}"
            ds = surface_frame_root.create_array(
                dataset_name,
                shape=level_shape,
                chunks=level_chunks,
                dtype=surface_frame_dtype,
                overwrite=True,
                **codec,
            )
            surface_frame_datasets.append(ds)
            scale_vector = [float(2 ** level), float(2 ** level), float(2 ** level), 1.0, 1.0]
            surface_frame_datasets_meta.append(
                {
                    "path": dataset_name,
                    "coordinateTransformations": [
                        {"type": "scale", "scale": scale_vector},
                        {
                            "type": "translation",
                            "translation": list(surface_frame_translation),
                        },
                    ],
                }
            )

        surface_frame_root.attrs["multiscales"] = [
            {
                "version": "0.4",
                "name": "surface_frame",
                "axes": surface_frame_axes,
                "datasets": surface_frame_datasets_meta,
            }
        ]

    levels = [
        (labels, normals_datasets[level] if normals_datasets else None,
         surface_frame_datasets[level] if surface_frame_datasets else None)
        for level, labels in enumerate(label_datasets)
    ]
    slice_state = {
        "w": w,
        "h": h,
        "include_normals": bool(args.output_normals or args.output_surface_frame),
        "write_normals": bool(args.output_normals),
        "include_surface_frame": bool(args.output_surface_frame),
        # With one-slice chunks every level is written slice by slice; z chunks are disjoint.
        # Cubic chunks span slices, so there only level 0 is, before it is rechunked.
        "levels": levels if args.chunk_size <= 0 else levels[:1],
        "label_store_path": out_path,
        "format": args.format,
        "label_dtype": label_dtype,
        "tif_slice_digits": max(5, len(str(z_dim - 1))) if z_dim > 0 else 1,
        "tif_compression": "deflate",
    }

    if painted:
        _paint_labels(surfaces, args.spatial_shape, [labels for labels, _, _ in slice_state["levels"]], N_PROCESSES, args.fast)

    written_slices = set()
    try:
        for z_range in slabs:
            surfaces, z_slices = sample_surfaces(z_range)
            print(f"Processing {len(z_slices)} slices with surface bounds.")
            _set_slice_state({**slice_state, "surfaces": surfaces})
            with ThreadPoolExecutor(max_workers=N_PROCESSES) as executor:
                for _ in tqdm(executor.map(_process_zslice, z_slices),
                              total=len(z_slices), desc="Slices processed"):
                    pass
            written_slices.update(z_slices.tolist())
            _set_slice_state({})
            del surfaces
    finally:
        _set_slice_state({})

    # A TIFF stack needs a file per slice; absent Zarr chunks already read as zero.
    if args.format == "tifs":
        missing_slices = sorted(set(range(z_dim)) - written_slices)
        if missing_slices:
            print(f"Writing {len(missing_slices)} empty slices outside the surface bounds.")
            zero_label = np.zeros((h, w), dtype=label_dtype)
            for z in tqdm(missing_slices, desc="Empty slices", leave=False):
                _write_tif_slice(
                    out_path,
                    z,
                    zero_label,
                    slice_state["tif_slice_digits"],
                    slice_state["tif_compression"],
                )

    if args.format == "zarr" and args.chunk_size > 0:
        label_datasets[0] = _rechunk(
            label_datasets[0], args.chunk_size, "Labels level 0", N_PROCESSES
        )
        if args.output_normals:
            normals_datasets[0] = _rechunk(
                normals_datasets[0], args.chunk_size, "Normals level 0", N_PROCESSES
            )
        if args.output_surface_frame:
            surface_frame_datasets[0] = _rechunk(
                surface_frame_datasets[0], args.chunk_size, "Surface frame level 0", N_PROCESSES
            )

    def populate_downsampled_levels(datasets, store_path, axes, desc):
        if not datasets:
            return
        for level in range(1, len(datasets)):
            parent = datasets[level - 1]
            target = datasets[level]
            level_desc = f"{desc} level {level}"

            use_parallel = False
            mp_context = None
            if N_PROCESSES > 1:
                try:
                    mp_context = multiprocessing.get_context("fork")
                    use_parallel = True
                except ValueError:
                    mp_context = None

            try:
                chunk_tasks = list(_iter_chunk_starts(target.shape, target.chunks))
            except ValueError as exc:
                raise RuntimeError(
                    f"Unable to prepare chunk iteration for {level_desc}: {exc}"
                ) from exc

            if not chunk_tasks:
                continue

            logger.debug(
                "Prepared %d chunk tasks for %s (parent chunks=%s, target chunks=%s)",
                len(chunk_tasks),
                level_desc,
                parent.chunks,
                target.chunks,
            )

            down_axes = tuple(axes)
            for axis in down_axes:
                if axis >= target.ndim:
                    raise ValueError(
                        f"Invalid downsample axis {axis} for dataset with {target.ndim} dimensions."
                    )

            if use_parallel and mp_context is not None:
                state = {
                    "store_path": store_path,
                    "parent_dataset_path": parent.path,
                    "target_dataset_path": target.path,
                    "downsample_axes": down_axes,
                    "target_shape": target.shape,
                    "target_chunks": target.chunks,
                    "parent_shape": parent.shape,
                }
                _set_downsample_state(state)
                try:
                    with ProcessPoolExecutor(
                        max_workers=N_PROCESSES,
                        mp_context=mp_context,
                    ) as executor:
                        for _ in tqdm(
                            executor.map(_downsample_chunk_worker, chunk_tasks, chunksize=1),
                            total=len(chunk_tasks),
                            desc=level_desc,
                            leave=False,
                        ):
                            pass
                finally:
                    _set_downsample_state({})
            else:
                state = {
                    "store_path": store_path,
                    "parent_dataset_path": parent.path,
                    "target_dataset_path": target.path,
                    "downsample_axes": down_axes,
                    "target_shape": target.shape,
                    "target_chunks": target.chunks,
                    "parent_shape": parent.shape,
                }
                _set_downsample_state(state)
                try:
                    for chunk_start in tqdm(chunk_tasks, desc=level_desc, leave=False):
                        _downsample_chunk_worker(chunk_start)
                finally:
                    _set_downsample_state({})

    if args.format == "zarr" and args.chunk_size > 0:
        if args.output_normals:
            populate_downsampled_levels(normals_datasets, normals_out_path, axes=(0, 1, 2), desc="Normals")

        if args.output_surface_frame:
            populate_downsampled_levels(
                surface_frame_datasets,
                surface_frame_out_path,
                axes=(0, 1, 2),
                desc="Surface frame",
            )

        # Stride-2 decimation like the channel volumes above; all-zero chunks are not stored.
        # The native writer is far faster but holds about ten output chunks per thread.
        chunk_bytes = int(np.prod(label_datasets[0].chunks)) * label_datasets[0].dtype.itemsize
        threads = min(N_PROCESSES, PYRAMID_MEMORY_BYTES // (10 * chunk_bytes))
        if threads:
            for level in range(1, num_levels):
                print(f"Downsampling labels level {level}", flush=True)
                write_pyramid_level(out_path, level, reduction="nearest", threads=threads)
        else:  # chunks too large for that
            populate_downsampled_levels(label_datasets, out_path, axes=(0, 1, 2), desc="Labels")


if __name__ == "__main__":
    main()
