#!/usr/bin/env python3
"""Convert a folder of 2D TIFFs to an OME-Zarr pyramid (6 levels by default).

Stream one chunk-deep slab and one chunk-high band per task. Full-width bands
avoid decoding the same compressed TIFF strips for adjacent x chunks.

Usage:
    python tifs_to_ome_zarr.py /path/to/tiff/folder /path/to/output.zarr
    python tifs_to_ome_zarr.py /path/to/tiff/folder /path/to/output.zarr --workers 16
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from vc_reader import images
from vc_reader.reader import create_group, ome_multiscales, write_pyramid
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
DEFAULT_MEMORY_BUDGET = 2 * 1024**3


def parse_chunk_size(value: str) -> Tuple[int, int, int]:
    """Parse chunk size: either single int or comma-separated z,y,x."""
    parts = value.split(",")
    if len(parts) == 1:
        size = int(parts[0])
        return (size, size, size)
    elif len(parts) == 3:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    else:
        raise argparse.ArgumentTypeError(
            f"chunk-size must be single int or z,y,x (got {value})"
        )


def natural_sort_key(path: Path) -> Tuple:
    """Sort key for natural ordering of numbered files."""
    parts = re.split(r"(\d+)", path.stem)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def discover_tiffs(folder: Path) -> List[Path]:
    """Discover and sort TIFF files in folder."""
    patterns = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    tiffs = []
    for pattern in patterns:
        tiffs.extend(folder.glob(pattern))
    tiffs = sorted(set(tiffs), key=natural_sort_key)
    if not tiffs:
        raise ValueError(f"No TIFF files found in {folder}")
    return tiffs


def get_tiff_info(tiff_path: Path) -> Tuple[Tuple[int, int], np.dtype]:
    """Get shape and dtype of a TIFF's first page."""
    with images.open(str(tiff_path)) as reader:
        shape = reader.shape[1:] if reader.axes[0] == "z" else reader.shape
        return tuple(shape), np.dtype(reader.dtype)


def scan_tiff_minmax(tiff_path: str) -> Tuple[float, float]:
    """Scan a single TIFF to find min/max values."""
    data = images.read(tiff_path, page=0)
    return float(data.min()), float(data.max())


def scan_global_minmax(tiff_paths: List[str], num_workers: int) -> Tuple[float, float]:
    """Parallel scan of all TIFFs to find global min/max."""
    global_min = float('inf')
    global_max = float('-inf')

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(scan_tiff_minmax, p) for p in tiff_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Scanning min/max"):
            file_min, file_max = future.result()
            global_min = min(global_min, file_min)
            global_max = max(global_max, file_max)

    return global_min, global_max


def rescale_to_uint8(data: np.ndarray, global_min: float, global_max: float) -> np.ndarray:
    """Rescale data from [global_min, global_max] to uint8 [0, 255]."""
    if global_max == global_min:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data.astype(np.float32) - global_min) / (global_max - global_min) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _plan_bands(shape, chunks, dtype, output_dtype, workers, budget):
    """Return the in-flight limit and a lazy stream of disjoint write regions."""
    depth, height, width = shape
    cz, cy, cx = chunks
    if min(cz, cy, cx, workers, budget) < 1:
        raise ValueError("chunk dimensions, num_workers and memory_budget_bytes must be positive")

    # Reserve the output slab plus four scratch bands at the widest working
    # dtype (uint16 rescaling has float32 intermediates).
    scratch = 4 * (np.dtype(np.float32).itemsize if dtype == np.uint16 else dtype.itemsize)

    def column_bytes(nz, ny):
        return ny * (nz * output_dtype.itemsize + scratch)

    largest_column = column_bytes(min(depth, cz), min(height, cy))
    minimum = largest_column * min(cx, width)
    if budget < minimum:
        raise ValueError(f"memory_budget_bytes must be at least {minimum} for one x chunk")
    slots = min(workers, max(1, budget // (largest_column * width)))

    def units():
        for z0 in range(0, depth, cz):
            z1 = min(z0 + cz, depth)
            for y0 in range(0, height, cy):
                y1 = min(y0 + cy, height)
                max_width = budget // column_bytes(z1 - z0, y1 - y0)
                step = width if width <= max_width else (max_width // cx) * cx
                for x0 in range(0, width, step):
                    yield z0, z1, y0, y1, x0, min(x0 + step, width)

    return slots, units()


def _write_bands(arr, paths, shape, dtype, output_dtype, scale_range, units, slots):
    def write_band(unit):
        z0, z1, y0, y1, x0, x1 = unit
        band_shape = (y1 - y0, x1 - x0)
        buf = np.empty((z1 - z0, *band_shape), dtype=output_dtype)
        for z in range(z0, z1):
            with images.open(paths[z], decoded_cache_bytes=0) as reader:
                # A larger slice would otherwise appear to have the right shape
                # after cropping to the window from the first TIFF.
                if tuple(reader.shape) != shape:
                    raise ValueError(f"{paths[z]}: expected TIFF shape {shape}, got {reader.shape}")
                band = reader[y0:y1, x0:x1]
            if band.shape != band_shape:
                raise ValueError(f"{paths[z]}: expected band shape {band_shape}, got {band.shape}")
            if band.dtype != dtype:
                raise ValueError(f"{paths[z]}: expected band dtype {dtype}, got {band.dtype}")
            buf[z - z0] = band if scale_range is None else rescale_to_uint8(band, *scale_range)
            del band
        arr[z0:z1, y0:y1, x0:x1] = buf
        return buf.size

    with tqdm(total=len(paths) * shape[0] * shape[1], desc="Level 0", unit="vox", unit_scale=True) as progress:
        if slots == 1:
            for unit in units:
                progress.update(write_band(unit))
            return
        with ThreadPoolExecutor(max_workers=slots) as executor:
            pending = set()
            for unit in units:
                if len(pending) == slots:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        progress.update(future.result())
                pending.add(executor.submit(write_band, unit))
            for future in as_completed(pending):
                progress.update(future.result())


def convert_tifs_to_ome_zarr(
    input_folder: Path,
    output_path: Path,
    num_levels: int = 6,
    chunk_shape: Tuple[int, int, int] = (64, 256, 256),
    num_workers: int = 8,
    compressor_level: int = 3,
    memory_budget_bytes: Optional[int] = None,
) -> None:
    """Convert folder of 2D TIFFs to OME-Zarr pyramid.

    Parameters
    ----------
    input_folder : Path
        Folder containing 2D TIFF files (one per z-slice).
    output_path : Path
        Output .zarr path.
    num_levels : int
        Number of pyramid levels (default 6).
    chunk_shape : Tuple[int, int, int]
        Chunk shape for zarr (z, y, x). Default (64, 256, 256).
    num_workers : int
        Maximum number of worker threads.
    compressor_level : int
        Blosc compression level (1-9).
    memory_budget_bytes : Optional[int]
        Combined level-0 slab and band buffer budget (default 2 GiB). Excludes
        native TIFF/codec scratch, the min/max scan, and the pyramid.
    """
    # Discover TIFFs
    logger.info(f"Discovering TIFFs in {input_folder}")
    tiff_paths = discover_tiffs(input_folder)
    num_z = len(tiff_paths)
    logger.info(f"Found {num_z} TIFF files")

    # Convert to strings for thread safety
    tiff_path_strs = [str(p) for p in tiff_paths]

    # Get image dimensions from first TIFF
    shape_2d, dtype = get_tiff_info(tiff_paths[0])
    height, width = shape_2d
    logger.info(f"TIFF shape: {shape_2d}, dtype: {dtype}")

    # Detect if we need uint16→uint8 conversion
    output_dtype = dtype
    scale_range = None
    if dtype == np.uint16:
        logger.info("Detected uint16 input, will convert to uint8 with full-range rescaling")
        logger.info("Scanning all TIFFs to find global min/max...")
        global_min, global_max = scan_global_minmax(tiff_path_strs, num_workers)
        logger.info(f"Global range: [{global_min}, {global_max}]")
        output_dtype = np.dtype(np.uint8)
        scale_range = (global_min, global_max)

    # Volume shape (z, y, x)
    volume_shape = (num_z, height, width)
    logger.info(f"Volume shape: {volume_shape}")

    budget = DEFAULT_MEMORY_BUDGET if memory_budget_bytes is None else memory_budget_bytes
    slots, units = _plan_bands(volume_shape, chunk_shape, dtype, output_dtype, num_workers, budget)

    # Create output zarr
    logger.info(f"Creating OME-Zarr at {output_path}")
    if output_path.exists():
        logger.warning(f"Removing existing {output_path}")
        shutil.rmtree(output_path)

    root = create_group(output_path, overwrite=True, auth=None)

    # Create level 0 array
    arr_0 = root.create_array(
        "0",
        shape=volume_shape,
        chunks=chunk_shape,
        dtype=output_dtype,
        cname="zstd",
        level=compressor_level,
        shuffle=2,
        skip_empty=True,
    )

    # Write OME-Zarr metadata
    root.attrs["multiscales"] = [
        ome_multiscales(name="volume", levels=num_levels - 1, unit="micrometer", reduction="nearest")
    ]
    logger.info("Wrote OME-Zarr metadata")

    logger.info(f"Processing level 0 with at most {slots} band(s) in flight")
    _write_bands(arr_0, tiff_path_strs, shape_2d, dtype, output_dtype, scale_range, units, slots)
    logger.info("Level 0 complete")

    # Generate pyramid levels
    if num_levels > 1:
        logger.info(f"Generating {num_levels - 1} pyramid levels")
        write_pyramid(output_path, num_levels - 1, reduction="nearest", threads=num_workers, overwrite=True)

    logger.info(f"Conversion complete: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert 2D TIFFs to OME-Zarr pyramid",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_folder",
        type=Path,
        help="Folder containing 2D TIFF files (one per z-slice)",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="Output .zarr path",
    )
    parser.add_argument(
        "--num-levels",
        type=int,
        default=6,
        help="Number of pyramid levels",
    )
    parser.add_argument(
        "--chunk-size",
        type=parse_chunk_size,
        default="64,256,256",
        help="Chunk size: single int (e.g. 128) or z,y,x (e.g. 64,256,256)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Maximum number of worker threads",
    )
    parser.add_argument(
        "--memory-budget-bytes",
        type=int,
        default=DEFAULT_MEMORY_BUDGET,
        help="Combined level-0 slab and band buffer budget in bytes",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=3,
        choices=range(1, 10),
        help="Blosc compression level (1-9)",
    )

    args = parser.parse_args()

    convert_tifs_to_ome_zarr(
        input_folder=args.input_folder,
        output_path=args.output_path,
        num_levels=args.num_levels,
        chunk_shape=args.chunk_size,
        num_workers=args.workers,
        compressor_level=args.compression_level,
        memory_budget_bytes=args.memory_budget_bytes,
    )


if __name__ == "__main__":
    main()
