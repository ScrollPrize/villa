#!/usr/bin/env python3
"""Extract sparse OME-Zarr containing only chunks near tifxyz surfaces.

This tool creates a sparse copy of an OME-Zarr volume, including only
chunks that are within a specified distance (default 64 voxels) of
tifxyz surface points. This provides a tight fit around the surface,
not a simple bounding box.

Usage:
    python extract_sparse_ome_zarr.py source.zarr output.zarr \
        --tifxyz /path/to/surfaces_folder/ --margin 64

    python extract_sparse_ome_zarr.py source.zarr output.zarr \
        --tifxyz /path/to/surfaces_folder/ --margin 128 --workers 16
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from vc_reader.reader import ZarrWriter, create_group, ome_multiscales, open_node
from tqdm import tqdm

from vc_reader import tifxyz

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Cap dense boolean occupancy grid at 32M entries (~32 MB); larger chunk grids
# fall back cleanly to deduplicated unique-box expansion with bounded RAM.
_MAX_DENSE_GRID_CHUNKS = 32_000_000
_POINT_BATCH_SIZE = 250_000

# Per-process caches initialized once per worker in copy_sparse_chunks so source
# and destination Zarr handles are not reopened on every individual chunk.
_WORKER_SOURCE_PATH: Optional[str] = None
_WORKER_DEST_PATH: Optional[str] = None
_WORKER_SOURCE_NODE = None
_WORKER_SRC_ARRAYS: Dict[int, object] = {}
_WORKER_DEST_ARRAYS: Dict[int, object] = {}


def discover_tifxyz_dirs(folder: Path) -> List[Path]:
    """Find all tifxyz directories by looking for meta.json files.

    Parameters
    ----------
    folder : Path
        Root folder to search.

    Returns
    -------
    List[Path]
        List of directories containing meta.json (tifxyz directories).
    """
    tifxyz_dirs = [p.parent for p in folder.rglob("meta.json")]
    if not tifxyz_dirs:
        raise ValueError(f"No tifxyz directories found in {folder}")
    return sorted(tifxyz_dirs)


def load_surface_points(tifxyz_paths: List[Path]) -> Tuple[np.ndarray, List[str]]:
    """Load all valid surface points from tifxyz directories.

    Parameters
    ----------
    tifxyz_paths : List[Path]
        List of tifxyz directory paths.

    Returns
    -------
    Tuple[np.ndarray, List[str]]
        - Array of shape (N, 3) containing (x, y, z) voxel coordinates
        - List of surface names
    """
    all_points = []
    surface_names = []

    for path in tqdm(tifxyz_paths, desc="Loading surfaces"):
        surface = tifxyz.read(path)
        points = surface.xyz[surface.valid]
        all_points.append(points)
        surface_names.append(path.name)
        logger.info(f"  {path.name}: {len(points):,} valid points")

    return np.vstack(all_points), surface_names


def _unique_chunk_boxes(
    boxes: np.ndarray,
    max_cz: int,
    max_cy: int,
    max_cx: int,
) -> np.ndarray:
    """Return unique rows of a contiguous (N, 6) int32 array.

    Uses single-word uint64 bit-packing when all 6 coordinates fit in 10 bits
    (< 1024 chunks per axis, covering standard 64^3/128^3 OME-Zarr scrolls),
    falling back to a 24-byte void view for arbitrary grid sizes.
    """
    if boxes.shape[0] <= 1:
        return boxes
    if max_cz < 1024 and max_cy < 1024 and max_cx < 1024:
        b64 = boxes.astype(np.uint64)
        packed = (
            (b64[:, 0] << np.uint64(50))
            | (b64[:, 1] << np.uint64(40))
            | (b64[:, 2] << np.uint64(30))
            | (b64[:, 3] << np.uint64(20))
            | (b64[:, 4] << np.uint64(10))
            | b64[:, 5]
        )
        u = np.unique(packed)
        mask = np.uint64(1023)
        out = np.empty((u.size, 6), dtype=np.int32)
        out[:, 0] = (u >> np.uint64(50)) & mask
        out[:, 1] = (u >> np.uint64(40)) & mask
        out[:, 2] = (u >> np.uint64(30)) & mask
        out[:, 3] = (u >> np.uint64(20)) & mask
        out[:, 4] = (u >> np.uint64(10)) & mask
        out[:, 5] = u & mask
        return out
    c_boxes = np.ascontiguousarray(boxes, dtype=np.int32)
    row_view = c_boxes.view(np.dtype((np.void, c_boxes.strides[0]))).ravel()
    _, uniq_idx = np.unique(row_view, return_index=True)
    return c_boxes[uniq_idx]


def _accumulate_relevant_chunks(
    points: np.ndarray,
    chunk_size: Tuple[int, int, int],
    volume_shape: Tuple[int, int, int],
    margin_voxels: int,
    occupied: Optional[np.ndarray],
    sparse_chunks: Optional[Set[Tuple[int, int, int]]],
    batch_size: int = _POINT_BATCH_SIZE,
) -> None:
    """Accumulate affected chunk coordinates for *points* in bounded-RAM batches."""
    n_points = len(points)
    if n_points == 0:
        return

    cz_size, cy_size, cx_size = chunk_size
    max_cz = (volume_shape[0] - 1) // cz_size
    max_cy = (volume_shape[1] - 1) // cy_size
    max_cx = (volume_shape[2] - 1) // cx_size
    m = margin_voxels

    for start in range(0, n_points, batch_size):
        batch = points[start : start + batch_size]
        px = batch[:, 0]
        py = batch[:, 1]
        pz = batch[:, 2]

        cz_min = np.clip(np.floor((pz - m) / cz_size).astype(np.int32), 0, max_cz)
        cz_max = np.clip(np.floor((pz + m) / cz_size).astype(np.int32), 0, max_cz)
        cy_min = np.clip(np.floor((py - m) / cy_size).astype(np.int32), 0, max_cy)
        cy_max = np.clip(np.floor((py + m) / cy_size).astype(np.int32), 0, max_cy)
        cx_min = np.clip(np.floor((px - m) / cx_size).astype(np.int32), 0, max_cx)
        cx_max = np.clip(np.floor((px + m) / cx_size).astype(np.int32), 0, max_cx)

        # Fast O(batch) zero-sort path: when every point has 0 <= max - min <= 1 along
        # each axis (always true when 0 <= 2*margin <= chunk_size, e.g. default margin=64
        # on 128^3), the 8 box corners exhaust every affected chunk in [min..max]^3 exactly.
        if occupied is not None:
            dz = cz_max - cz_min
            dy = cy_max - cy_min
            dx = cx_max - cx_min
            if (
                int(dz.min()) >= 0 and int(dz.max()) <= 1
                and int(dy.min()) >= 0 and int(dy.max()) <= 1
                and int(dx.min()) >= 0 and int(dx.max()) <= 1
            ):
                occupied[cz_min, cy_min, cx_min] = True
                occupied[cz_min, cy_min, cx_max] = True
                occupied[cz_min, cy_max, cx_min] = True
                occupied[cz_min, cy_max, cx_max] = True
                occupied[cz_max, cy_min, cx_min] = True
                occupied[cz_max, cy_min, cx_max] = True
                occupied[cz_max, cy_max, cx_min] = True
                occupied[cz_max, cy_max, cx_max] = True
                continue

        boxes = np.empty((len(batch), 6), dtype=np.int32)
        boxes[:, 0] = cz_min
        boxes[:, 1] = cz_max
        boxes[:, 2] = cy_min
        boxes[:, 3] = cy_max
        boxes[:, 4] = cx_min
        boxes[:, 5] = cx_max

        uniq = _unique_chunk_boxes(boxes, max_cz, max_cy, max_cx)
        if occupied is not None:
            single = (
                (uniq[:, 0] == uniq[:, 1])
                & (uniq[:, 2] == uniq[:, 3])
                & (uniq[:, 4] == uniq[:, 5])
            )
            if np.any(single):
                s_rows = uniq[single]
                occupied[s_rows[:, 0], s_rows[:, 2], s_rows[:, 4]] = True
            multi = uniq[~single]
            for z0, z1, y0, y1, x0, x1 in multi.tolist():
                if z0 <= z1 and y0 <= y1 and x0 <= x1:
                    occupied[z0 : z1 + 1, y0 : y1 + 1, x0 : x1 + 1] = True
        else:
            assert sparse_chunks is not None
            for z0, z1, y0, y1, x0, x1 in uniq.tolist():
                for cz in range(z0, z1 + 1):
                    for cy in range(y0, y1 + 1):
                        for cx in range(x0, x1 + 1):
                            sparse_chunks.add((cz, cy, cx))


def _finalize_chunk_accumulator(
    occupied: Optional[np.ndarray],
    sparse_chunks: Optional[Set[Tuple[int, int, int]]],
) -> Set[Tuple[int, int, int]]:
    if occupied is not None:
        coords = np.argwhere(occupied)
        if coords.size == 0:
            return set()
        return set(map(tuple, coords.tolist()))
    assert sparse_chunks is not None
    return sparse_chunks


def _create_chunk_accumulator(
    chunk_size: Tuple[int, int, int],
    volume_shape: Tuple[int, int, int],
) -> Tuple[Optional[np.ndarray], Optional[Set[Tuple[int, int, int]]], int]:
    n_cz = (volume_shape[0] - 1) // chunk_size[0] + 1
    n_cy = (volume_shape[1] - 1) // chunk_size[1] + 1
    n_cx = (volume_shape[2] - 1) // chunk_size[2] + 1
    total_chunks = n_cz * n_cy * n_cx
    if total_chunks <= _MAX_DENSE_GRID_CHUNKS:
        return np.zeros((n_cz, n_cy, n_cx), dtype=bool), None, total_chunks
    return None, set(), total_chunks


def compute_relevant_chunks(
    points: np.ndarray,
    chunk_size: Tuple[int, int, int],
    volume_shape: Tuple[int, int, int],
    margin_voxels: int = 64,
) -> Set[Tuple[int, int, int]]:
    """Compute chunk indices within margin of surface points.

    For each surface point, directly computes which chunks have any voxel
    within margin_voxels distance. This is exact - no conservative buffer.

    Parameters
    ----------
    points : np.ndarray
        Array of shape (N, 3) containing (x, y, z) voxel coordinates.
    chunk_size : Tuple[int, int, int]
        Chunk size as (z, y, x).
    volume_shape : Tuple[int, int, int]
        Volume shape as (z, y, x).
    margin_voxels : int
        Distance in voxels from surface to include.

    Returns
    -------
    Set[Tuple[int, int, int]]
        Set of chunk indices (cz, cy, cx) that are within margin of surface.
    """
    occupied, sparse_chunks, total_chunks = _create_chunk_accumulator(chunk_size, volume_shape)
    logger.info(f"Computing affected chunks for {len(points):,} points with {margin_voxels} voxel margin...")
    _accumulate_relevant_chunks(
        points,
        chunk_size,
        volume_shape,
        margin_voxels,
        occupied,
        sparse_chunks,
    )
    relevant_chunks = _finalize_chunk_accumulator(occupied, sparse_chunks)
    logger.info(f"Found {len(relevant_chunks):,} relevant chunks (from {total_chunks:,} total)")
    return relevant_chunks


def compute_chunks_for_level(
    level0_chunks: Set[Tuple[int, int, int]],
    level: int,
) -> Set[Tuple[int, int, int]]:
    """Map level-0 chunks to corresponding chunks at lower resolution.

    Parameters
    ----------
    level0_chunks : Set[Tuple[int, int, int]]
        Set of level-0 chunk indices.
    level : int
        Target resolution level (1, 2, 3, ...).

    Returns
    -------
    Set[Tuple[int, int, int]]
        Set of chunk indices at the target level.
    """
    if level <= 0:
        return set(level0_chunks)
    return {(cz >> level, cy >> level, cx >> level) for cz, cy, cx in level0_chunks}


def _copy_single_chunk(
    chunk_idx: Tuple[int, int, int],
    src_arr,
    dest_arr,
    level: int,
    chunk_size: Tuple[int, int, int],
    level_shape: Tuple[int, int, int],
) -> Tuple[Tuple[int, int, int], bool]:
    cz, cy, cx = chunk_idx
    z_start = cz * chunk_size[0]
    y_start = cy * chunk_size[1]
    x_start = cx * chunk_size[2]
    z_end = min(z_start + chunk_size[0], level_shape[0])
    y_end = min(y_start + chunk_size[1], level_shape[1])
    x_end = min(x_start + chunk_size[2], level_shape[2])

    try:
        chunk_data = src_arr[z_start:z_end, y_start:y_end, x_start:x_end]
        if chunk_data.max() == 0:
            return (chunk_idx, False)
        dest_arr[z_start:z_end, y_start:y_end, x_start:x_end] = chunk_data
        return (chunk_idx, True)
    except Exception as e:
        logger.warning(f"Failed to copy chunk {chunk_idx} at level {level}: {e}")
        return (chunk_idx, False)


def _init_copy_worker(source_path: str, dest_path: str) -> None:
    """Initialize per-worker cached Zarr handles once per worker process."""
    global _WORKER_SOURCE_PATH, _WORKER_DEST_PATH, _WORKER_SOURCE_NODE
    global _WORKER_SRC_ARRAYS, _WORKER_DEST_ARRAYS
    _WORKER_SOURCE_PATH = source_path
    _WORKER_DEST_PATH = dest_path
    _WORKER_SOURCE_NODE = None
    _WORKER_SRC_ARRAYS = {}
    _WORKER_DEST_ARRAYS = {}


def _copy_chunk_cached_worker(
    args: Tuple[Tuple[int, int, int], int, Tuple[int, int, int], Tuple[int, int, int]],
) -> Tuple[Tuple[int, int, int], bool]:
    """Copy one chunk reusing per-process cached source and destination handles."""
    global _WORKER_SOURCE_NODE
    chunk_idx, level, chunk_size, level_shape = args
    try:
        if _WORKER_SOURCE_NODE is None:
            assert _WORKER_SOURCE_PATH is not None
            _WORKER_SOURCE_NODE = open_node(_WORKER_SOURCE_PATH)
        src_arr = _WORKER_SRC_ARRAYS.get(level)
        if src_arr is None:
            src_arr = _WORKER_SOURCE_NODE[str(level)]
            _WORKER_SRC_ARRAYS[level] = src_arr
        dest_arr = _WORKER_DEST_ARRAYS.get(level)
        if dest_arr is None:
            assert _WORKER_DEST_PATH is not None
            dest_arr = ZarrWriter.open(f"{_WORKER_DEST_PATH}/{level}", skip_empty=True, auth=None)
            _WORKER_DEST_ARRAYS[level] = dest_arr
    except Exception as e:
        logger.warning(f"Failed to open zarr arrays for chunk {chunk_idx} at level {level}: {e}")
        return (chunk_idx, False)

    return _copy_single_chunk(chunk_idx, src_arr, dest_arr, level, chunk_size, level_shape)


def _copy_chunks_cached_worker(
    args: Tuple[List[Tuple[int, int, int]], int, Tuple[int, int, int], Tuple[int, int, int]],
) -> int:
    chunk_idxs, level, chunk_size, level_shape = args
    return sum(
        _copy_chunk_cached_worker((chunk_idx, level, chunk_size, level_shape))[1]
        for chunk_idx in chunk_idxs
    )


def _shard_shape(dest_path: str, level: int) -> Optional[Tuple[int, ...]]:
    """Outer shard shape of a local Zarr v3 destination level, or None when unsharded."""
    metadata_path = Path(dest_path) / str(level) / "zarr.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(codec["name"] == "sharding_indexed" for codec in metadata["codecs"]):
        return tuple(metadata["chunk_grid"]["configuration"]["chunk_shape"])
    return None


def copy_chunk_worker(args: Tuple) -> Tuple[Tuple[int, int, int], bool]:
    """Copy a single chunk from source to destination.

    Parameters
    ----------
    args : Tuple
        (chunk_idx, source_path, dest_path, level, chunk_size, level_shape)

    Returns
    -------
    Tuple[Tuple[int, int, int], bool]
        (chunk_idx, success) where success indicates if chunk was non-empty.
    """
    chunk_idx, source_path, dest_path, level, chunk_size, level_shape = args
    try:
        source = open_node(source_path)
        src_arr = source[str(level)]
        dest_arr = ZarrWriter.open(f"{dest_path}/{level}", skip_empty=True, auth=None)
    except Exception as e:
        logger.warning(f"Failed to copy chunk {chunk_idx} at level {level}: {e}")
        return (chunk_idx, False)
    return _copy_single_chunk(chunk_idx, src_arr, dest_arr, level, chunk_size, level_shape)


def copy_sparse_chunks(
    source_path: str,
    dest_path: str,
    chunks_by_level: Dict[int, Set[Tuple[int, int, int]]],
    num_workers: int = 8,
) -> Dict[int, int]:
    """Copy relevant chunks from source to destination in parallel.

    Parameters
    ----------
    source_path : str
        Path to source OME-Zarr.
    dest_path : str
        Path to destination OME-Zarr.
    chunks_by_level : Dict[int, Set[Tuple[int, int, int]]]
        Chunks to copy for each level.
    num_workers : int
        Number of parallel workers.

    Returns
    -------
    Dict[int, int]
        Number of non-empty chunks copied per level.
    """
    source = open_node(source_path)
    copied_counts: Dict[int, int] = {}
    sorted_levels = sorted(chunks_by_level.keys())
    has_work = any(chunks_by_level[lv] for lv in sorted_levels)

    if num_workers > 1 and has_work:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_copy_worker,
            initargs=(source_path, dest_path),
        ) as executor:
            for level in sorted_levels:
                chunks_to_copy = chunks_by_level[level]
                if not chunks_to_copy:
                    copied_counts[level] = 0
                    continue

                src_arr = source[str(level)]
                level_shape = src_arr.shape
                chunk_size = src_arr.chunks

                # Destination shards and chunks are read-modify-written without a
                # cross-process lock, so chunks that may share one go to one process.
                unit = _shard_shape(dest_path, level) or ZarrWriter.open(
                    f"{dest_path}/{level}", skip_empty=True, auth=None
                ).chunks
                groups: Dict[Tuple[int, ...], List[Tuple[int, int, int]]] = {}
                for chunk_idx in sorted(chunks_to_copy):
                    key = tuple(
                        c * s // n if n % s == 0 else (c if s % n == 0 else 0)
                        for c, s, n in zip(chunk_idx, chunk_size, unit)
                    )
                    groups.setdefault(key, []).append(chunk_idx)
                tasks = [(group, level, chunk_size, level_shape) for group in groups.values()]
                logger.info(f"Level {level}: copying {len(chunks_to_copy)} chunks")

                copied = 0
                map_chunksize = max(1, min(64, len(tasks) // max(1, num_workers * 4)))
                with tqdm(total=len(chunks_to_copy), desc=f"Level {level}") as progress:
                    for task, n_copied in zip(
                        tasks,
                        executor.map(_copy_chunks_cached_worker, tasks, chunksize=map_chunksize),
                    ):
                        copied += n_copied
                        progress.update(len(task[0]))

                copied_counts[level] = copied
                logger.info(f"  Copied {copied} non-empty chunks")
    else:
        for level in sorted_levels:
            chunks_to_copy = chunks_by_level[level]
            if not chunks_to_copy:
                copied_counts[level] = 0
                continue

            src_arr = source[str(level)]
            level_shape = src_arr.shape
            chunk_size = src_arr.chunks
            dest_arr = ZarrWriter.open(f"{dest_path}/{level}", skip_empty=True, auth=None)

            ordered = sorted(chunks_to_copy)
            logger.info(f"Level {level}: copying {len(ordered)} chunks")

            copied = 0
            for chunk_idx in tqdm(ordered, desc=f"Level {level}"):
                _, success = _copy_single_chunk(
                    chunk_idx, src_arr, dest_arr, level, chunk_size, level_shape
                )
                if success:
                    copied += 1

            copied_counts[level] = copied
            logger.info(f"  Copied {copied} non-empty chunks")

    return copied_counts


def _stream_surface_chunks(
    tifxyz_paths: Iterable[Path],
    chunk_size: Tuple[int, int, int],
    volume_shape: Tuple[int, int, int],
    margin_voxels: int,
) -> Tuple[Set[Tuple[int, int, int]], List[str], int]:
    """Stream tifxyz surfaces one at a time directly into the chunk accumulator."""
    occupied, sparse_chunks, total_chunks = _create_chunk_accumulator(chunk_size, volume_shape)
    surface_names: List[str] = []
    total_points = 0

    for path in tqdm(list(tifxyz_paths), desc="Loading surfaces"):
        surface = tifxyz.read(path)
        points = surface.xyz[surface.valid]
        surface_names.append(path.name)
        total_points += len(points)
        logger.info(f"  {path.name}: {len(points):,} valid points")
        _accumulate_relevant_chunks(
            points,
            chunk_size,
            volume_shape,
            margin_voxels,
            occupied,
            sparse_chunks,
        )
        del points, surface

    relevant_chunks = _finalize_chunk_accumulator(occupied, sparse_chunks)
    logger.info(f"Found {len(relevant_chunks):,} relevant chunks (from {total_chunks:,} total)")
    return relevant_chunks, surface_names, total_points


def extract_sparse_ome_zarr(
    source_zarr: str,
    output_zarr: Path,
    tifxyz_folder: Path,
    margin_voxels: int = 64,
    num_levels: int = 6,
    num_workers: int = 8,
) -> None:
    """Extract sparse OME-Zarr containing only chunks near tifxyz surfaces.

    Parameters
    ----------
    source_zarr : str
        Path or URI to source OME-Zarr volume.
    output_zarr : Path
        Path to output sparse OME-Zarr volume.
    tifxyz_folder : Path
        Folder containing tifxyz surface directories.
    margin_voxels : int
        Distance in voxels from surface to include.
    num_levels : int
        Number of pyramid levels to extract.
    num_workers : int
        Number of parallel workers for chunk copying.
    """
    # Discover tifxyz directories
    logger.info(f"Discovering tifxyz directories in {tifxyz_folder}")
    tifxyz_dirs = discover_tifxyz_dirs(tifxyz_folder)
    logger.info(f"Found {len(tifxyz_dirs)} tifxyz directories")

    # Open source zarr to get metadata before streaming surfaces
    logger.info(f"Opening source zarr: {source_zarr}")
    source = open_node(source_zarr)
    src_arr = source["0"]
    volume_shape = src_arr.shape
    chunk_size = src_arr.chunks
    dtype = src_arr.dtype

    logger.info(f"Source volume: shape={volume_shape}, chunks={chunk_size}, dtype={dtype}")

    # Stream surface points directly into relevant chunk set (avoids full vstack RAM)
    logger.info(f"Loading surfaces and computing relevant chunks (margin={margin_voxels} voxels)...")
    level0_chunks, surface_names, total_points = _stream_surface_chunks(
        tifxyz_dirs, chunk_size, volume_shape, margin_voxels
    )
    logger.info(f"Loaded {total_points:,} total points from {len(surface_names)} surfaces")

    # Compute chunks for all levels
    chunks_by_level: Dict[int, Set[Tuple[int, int, int]]] = {0: level0_chunks}
    for level in range(1, num_levels):
        chunks_by_level[level] = compute_chunks_for_level(level0_chunks, level)
        logger.info(f"Level {level}: {len(chunks_by_level[level])} chunks")

    # Create output zarr
    logger.info(f"Creating output zarr: {output_zarr}")
    if output_zarr.exists():
        import shutil
        logger.warning(f"Removing existing {output_zarr}")
        shutil.rmtree(output_zarr)

    root = create_group(output_zarr, overwrite=True, auth=None)

    # Create arrays for all levels
    for level in range(num_levels):
        scale = 2 ** level
        level_shape = tuple((s + scale - 1) // scale for s in volume_shape)
        level_chunks = tuple(min(c, s) for c, s in zip(chunk_size, level_shape))

        ZarrWriter.create_like(
            output_zarr / str(level),
            src_arr,
            shape=level_shape,
            chunks=level_chunks,
            fill_value=0,
            auth=None,
        )
        logger.info(f"Created level {level}: shape={level_shape}")

    # Write OME-Zarr metadata
    root.attrs["multiscales"] = [ome_multiscales(name="volume", levels=num_levels - 1, unit="micrometer")]
    logger.info("Wrote OME-Zarr metadata")

    # Copy chunks
    logger.info("Copying chunks from source...")
    copied_counts = copy_sparse_chunks(
        source_zarr,
        str(output_zarr),
        chunks_by_level,
        num_workers,
    )

    # Write chunks manifest
    total_chunks = sum(len(chunks) for chunks in chunks_by_level.values())
    total_copied = sum(copied_counts.values())

    chunks_manifest = {
        "surfaces": surface_names,
        "margin_voxels": margin_voxels,
        "chunks_by_level": {
            str(level): [list(chunk) for chunk in sorted(chunks)]
            for level, chunks in chunks_by_level.items()
        },
        "total_chunks": total_chunks,
        "total_copied": total_copied,
        "source_zarr": str(source_zarr),
        "volume_shape": list(volume_shape),
        "chunk_size": list(chunk_size),
    }

    manifest_path = output_zarr / "chunks.json"
    with open(manifest_path, "w") as f:
        json.dump(chunks_manifest, f, indent=2)
    logger.info(f"Wrote chunks manifest: {manifest_path}")

    logger.info(f"Complete! Extracted {total_copied} non-empty chunks to {output_zarr}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract sparse OME-Zarr containing only chunks near tifxyz surfaces",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "source_zarr",
        type=str,
        help="Path or URI to source OME-Zarr volume",
    )
    parser.add_argument(
        "output_zarr",
        type=Path,
        help="Path to output sparse OME-Zarr",
    )
    parser.add_argument(
        "--tifxyz",
        type=Path,
        required=True,
        help="Folder containing one or more tifxyz directories",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=64,
        help="Distance in voxels from surface to include",
    )
    parser.add_argument(
        "--num-levels",
        type=int,
        default=6,
        help="Number of pyramid levels",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel workers",
    )

    args = parser.parse_args()

    extract_sparse_ome_zarr(
        source_zarr=args.source_zarr,
        output_zarr=args.output_zarr,
        tifxyz_folder=args.tifxyz,
        margin_voxels=args.margin,
        num_levels=args.num_levels,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
