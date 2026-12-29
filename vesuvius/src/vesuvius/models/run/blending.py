import json
import multiprocessing as mp
import os
import re
import time
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm.auto import tqdm

from vc_reader.reader import ObjectStore, ZarrWriter, open_zarr
from vesuvius.utils.io.zarr_utils import mark_zarr_ready, wait_for_zarr_creation
from vesuvius.utils.k8s import get_tqdm_kwargs
from vesuvius.utils.cli import HyphenUnderscoreParser


class SpatialPatchGrid:
    """
    Unified spatial index for fast patch lookup.

    Handles loading coordinates, computing bounding boxes, detecting non-empty patches,
    and building a spatial grid for O(1) chunk-to-patches lookup.
    """

    def __init__(self, patch_size, grid_size=1000):
        """
        Initialize spatial grid.

        Args:
            patch_size: (pZ, pY, pX) patch dimensions
            grid_size: Size of each grid cell (default 1000^3)
        """
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.grid = defaultdict(list)  # (gz, gy, gx) -> [(part_id, patch_idx), ...]
        self.coords_cache = {}  # part_id -> coordinates array
        self.non_empty_cache = {}  # part_id -> non-empty mask
        self.bbox_cache = {}  # part_id -> bbox dict
        self.stats = {
            'total_patches': 0,
            'skipped_empty': 0,
            'num_cells': 0
        }
        self._cell_arrays = {}  # grid cell -> NumPy view of its entries, see _cell_candidates

    def _validate_zarr_format(self, logits_path):
        """Validate zarr v2 format with expected 5D chunk layout (1, C, Z, Y, X).

        Raises ValueError if the format doesn't match expectations.
        """
        zarray = json.loads(ObjectStore(logits_path).read('.zarray'))

        zarr_format = zarray.get('zarr_format')
        if zarr_format != 2:
            raise ValueError(f"Expected zarr_format=2, got {zarr_format} in {logits_path}")

        chunks = zarray.get('chunks', [])
        if len(chunks) != 5:
            raise ValueError(f"Expected 5D chunks (N,C,Z,Y,X), got {len(chunks)}D in {logits_path}")
        if chunks[0] != 1:
            raise ValueError(f"Expected chunks[0]=1, got {chunks[0]} in {logits_path}")

    def _compute_non_empty_from_chunks(self, logits_path, total_patches):
        """Compute non-empty mask by listing zarr v2 chunk files (N.C.Z.Y.X format)."""
        self._validate_zarr_format(logits_path)

        non_empty_indices = set()

        def _parse_chunk_files(filenames):
            for filename in filenames:
                if not filename or not filename[0].isdigit():
                    continue
                parts = filename.split('.')
                if len(parts) != 5:
                    warnings.warn(f"Unexpected chunk filename '{filename}' in {logits_path}, expected N.C.Z.Y.X")
                    continue
                try:
                    patch_idx = int(parts[0])
                    non_empty_indices.add(patch_idx)
                except ValueError:
                    warnings.warn(f"Non-integer patch index in chunk filename '{filename}' in {logits_path}")

        _parse_chunk_files(ObjectStore(logits_path).keys())

        non_empty_mask = np.zeros(total_patches, dtype=bool)
        if non_empty_indices:
            non_empty_mask[list(non_empty_indices)] = True

        return non_empty_mask

    def _load_or_compute_non_empty(self, logits_path):
        """Load or compute non-empty patch mask."""
        cache_name = '.non_empty_patch_idxs.json'
        store = ObjectStore(logits_path)

        # Try to load from cache
        try:
            data = store.read(cache_name)
            if data:
                data = json.loads(data)
                non_empty_mask = np.zeros(data['num_patches'], dtype=bool)
                non_empty_mask[data['non_empty_indices']] = True
                return non_empty_mask
        except Exception as e:
            warnings.warn(f"Failed to load non-empty cache from {logits_path}/{cache_name}: {e}")

        # Compute it
        logits_store = open_zarr(logits_path)
        total_patches = logits_store.shape[0]

        non_empty_mask = self._compute_non_empty_from_chunks(logits_path, total_patches)

        # Save as compact index list
        try:
            data = {
                'num_patches': int(total_patches),
                'non_empty_indices': np.where(non_empty_mask)[0].tolist()
            }
            store.write(cache_name, json.dumps(data))
        except Exception as e:
            warnings.warn(f"Failed to save non-empty cache to {logits_path}/{cache_name}: {e}")

        return non_empty_mask

    def _compute_bbox(self, coords_np, patch_size):
        """Compute bounding box from coordinates."""
        if len(coords_np) == 0:
            return None

        pZ, pY, pX = patch_size
        return {
            'z_min': int(coords_np[:, 0].min()),
            'z_max': int(coords_np[:, 0].max()) + pZ,
            'y_min': int(coords_np[:, 1].min()),
            'y_max': int(coords_np[:, 1].max()) + pY,
            'x_min': int(coords_np[:, 2].min()),
            'x_max': int(coords_np[:, 2].max()) + pX
        }

    def _bbox_intersects_chunk(self, bbox, chunk):
        """Check if bbox intersects with chunk."""
        return (bbox['z_max'] > chunk['z_start'] and bbox['z_min'] < chunk['z_end'] and
                bbox['y_max'] > chunk['y_start'] and bbox['y_min'] < chunk['y_end'] and
                bbox['x_max'] > chunk['x_start'] and bbox['x_min'] < chunk['x_end'])

    def _load_aggregate_bbox_cache(self, parent_dir):
        """Load aggregate bbox cache from parent directory."""
        cache_path = os.path.join(parent_dir, '.bbox_cache.json')
        try:
            cache_data = ObjectStore(parent_dir).read('.bbox_cache.json')
            if cache_data is None:
                return None
            cache_data = json.loads(cache_data)
            return {int(k): v for k, v in cache_data.items()}
        except Exception as e:
            warnings.warn(f"Failed to load bbox cache from {cache_path}: {e}")
            return None

    def _save_aggregate_bbox_cache(self, parent_dir):
        """Save aggregate bbox cache to parent directory."""
        cache_path = os.path.join(parent_dir, '.bbox_cache.json')
        try:
            cache_data = {str(k): v for k, v in self.bbox_cache.items()}
            ObjectStore(parent_dir).write('.bbox_cache.json', json.dumps(cache_data, indent=2))
        except Exception as e:
            warnings.warn(f"Failed to save bbox cache to {cache_path}: {e}")

    def build(self, parent_dir, part_files, part_ids, patch_size, chunks=None, tqdm_kwargs=None, verbose=False):
        """
        Build complete spatial index.

        Args:
            parent_dir: Directory containing part files
            part_files: Dict mapping part_id to {'logits': path, 'coordinates': path}
            part_ids: List of part IDs to process
            patch_size: (pZ, pY, pX) patch dimensions
            chunks: Optional list of chunks to filter relevant parts (for efficiency)
            tqdm_kwargs: Optional kwargs for tqdm progress bars
            verbose: Print progress messages
        """
        if tqdm_kwargs is None:
            tqdm_kwargs = {}

        print(f"\n--- Building Spatial Patch Index ---")

        # Step 1: Load bboxes from aggregate cache or compute them
        cached_bboxes = self._load_aggregate_bbox_cache(parent_dir)
        if cached_bboxes and all(pid in cached_bboxes for pid in part_ids):
            print(f"  Using cached bounding boxes for {len(part_ids)} parts")
            self.bbox_cache = {pid: cached_bboxes[pid] for pid in part_ids}
        else:
            print(f"  Loading/computing bounding boxes for {len(part_ids)} parts...")
            for part_id in tqdm(part_ids, desc="Loading bboxes", **tqdm_kwargs):
                coords_path = part_files[part_id]['coordinates']
                coords_store = open_zarr(coords_path)

                if 'bbox' in coords_store.attrs:
                    self.bbox_cache[part_id] = dict(coords_store.attrs['bbox'])
                else:
                    coords_np = coords_store[:]
                    self.coords_cache[part_id] = coords_np  # reuse in step 3
                    self.bbox_cache[part_id] = self._compute_bbox(coords_np, patch_size)

            self._save_aggregate_bbox_cache(parent_dir)

        # Step 2: Filter to only relevant parts if chunks provided
        if chunks:
            print(f"  Filtering to relevant parts based on {len(chunks)} chunks...")
            # One vectorized bbox test per part instead of a Python loop over
            # every (chunk, part) pair.
            bounds = np.array(
                [(c['z_start'], c['z_end'], c['y_start'], c['y_end'], c['x_start'], c['x_end'])
                 for c in chunks], dtype=np.int64)
            relevant_parts = set()
            for part_id in part_ids:
                bbox = self.bbox_cache.get(part_id)
                if bbox and bool(np.any(
                        (bbox['z_max'] > bounds[:, 0]) & (bbox['z_min'] < bounds[:, 1]) &
                        (bbox['y_max'] > bounds[:, 2]) & (bbox['y_min'] < bounds[:, 3]) &
                        (bbox['x_max'] > bounds[:, 4]) & (bbox['x_min'] < bounds[:, 5]))):
                    relevant_parts.add(part_id)

            relevant_parts = sorted(relevant_parts)
            print(f"  Reduced from {len(part_ids)} to {len(relevant_parts)} relevant parts")
        else:
            relevant_parts = part_ids

        # Step 3: Load coordinates and non-empty masks for relevant parts
        print(f"  Loading coordinates and non-empty masks for {len(relevant_parts)} relevant parts...")
        for part_id in tqdm(relevant_parts, desc="Loading metadata", **tqdm_kwargs):
            if part_id not in self.coords_cache:
                coords_path = part_files[part_id]['coordinates']
                coords_store = open_zarr(coords_path)
                self.coords_cache[part_id] = coords_store[:]

            logits_path = part_files[part_id]['logits']
            self.non_empty_cache[part_id] = self._load_or_compute_non_empty(logits_path)

        # Drop coords for non-relevant parts that were loaded during bbox computation
        relevant_set = set(relevant_parts)
        for part_id in list(self.coords_cache.keys()):
            if part_id not in relevant_set:
                del self.coords_cache[part_id]

        # Build spatial grid
        print(f"  Building spatial grid (cell size {self.grid_size}^3, non-empty patches only)...")
        self._build_grid(patch_size)

        self.stats['num_cells'] = len(self.grid)

        if verbose:
            avg = sum(len(v) for v in self.grid.values()) / self.stats['num_cells'] if self.stats['num_cells'] > 0 else 0
            print(f"  ✓ Grid complete: {self.stats['num_cells']} cells, {self.stats['total_patches']} non-empty patches")
            print(f"    Skipped {self.stats['skipped_empty']} empty patches, avg {avg:.1f} patches/cell")

    def _build_grid(self, patch_size):
        """Fill `self.grid` from `coords_cache` / `non_empty_cache`.

        Vectorized, but the grid it produces is the one the per-patch loop built:
        same cells, in the same insertion order, each listing the same
        (part_id, patch_idx) entries in the same order.
        """
        gs = self.grid_size
        size = np.asarray(patch_size, dtype=np.int64)
        cells, entries = [], []
        for part_id, coords_np in self.coords_cache.items():
            non_empty_mask = self.non_empty_cache.get(part_id, None)
            coords = np.asarray(coords_np)
            if coords.ndim != 2 or coords.shape[1] != 3 or coords.dtype.kind not in 'iu':
                # Flush what is pending so insertion order is kept, then take the scalar path.
                self._insert_cells(cells, entries)
                cells, entries = [], []
                self._build_grid_scalar(part_id, coords_np, non_empty_mask, patch_size)
                continue

            n = len(coords)
            if non_empty_mask is None:
                keep = np.arange(n)
            else:
                mask = np.asarray(non_empty_mask[:n], dtype=bool)
                if len(mask) < n:
                    raise IndexError(
                        f"non-empty mask of part {part_id} has {len(mask)} entries for {n} patches")
                keep = np.flatnonzero(mask)
                self.stats['skipped_empty'] += n - len(keep)
            self.stats['total_patches'] += len(keep)
            if len(keep) == 0:
                continue

            origin = coords[keep].astype(np.int64)
            first = origin // gs
            span = (origin + size) // gs - first + 1          # cells per axis, >= 1
            per_patch = span.prod(axis=1)
            owner = np.repeat(np.arange(len(keep)), per_patch)
            # Position of each (patch, cell) pair inside its patch, in gz, gy, gx order.
            local = np.arange(len(owner)) - np.repeat(np.cumsum(per_patch) - per_patch, per_patch)
            sy, sx = span[owner, 1], span[owner, 2]
            offset = np.stack([local // (sy * sx), (local // sx) % sy, local % sx], axis=1)
            cells.append(first[owner] + offset)
            patch_idx = keep[owner].tolist()
            entries.extend(zip([part_id] * len(patch_idx), patch_idx))
        self._insert_cells(cells, entries)

    def _insert_cells(self, cells, entries):
        """Append `entries[i]` to grid cell `cells[i]`, creating cells in first-seen order."""
        if not entries:
            return
        cells = np.concatenate(cells, axis=0)
        low = cells.min(axis=0)
        dims = (cells.max(axis=0) - low + 1).tolist()
        if dims[0] * dims[1] * dims[2] < 2 ** 62:
            # One integer per cell sorts much faster than rows do.
            shifted = cells - low
            keys = (shifted[:, 0] * dims[1] + shifted[:, 1]) * dims[2] + shifted[:, 2]
            _, first_seen, inverse = np.unique(keys, return_index=True, return_inverse=True)
        else:
            _, first_seen, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        unique_cells = cells[first_seen]
        order = np.argsort(inverse, kind='stable')            # keeps entry order inside a cell
        bounds = np.concatenate([[0], np.cumsum(np.bincount(inverse, minlength=len(unique_cells)))])
        entry_array = np.empty(len(entries), dtype=object)
        entry_array[:] = entries
        unique_cells = unique_cells.tolist()
        for cell in np.argsort(first_seen, kind='stable').tolist():
            members = order[bounds[cell]:bounds[cell + 1]]
            self.grid[tuple(unique_cells[cell])].extend(entry_array[members].tolist())

    def _build_grid_scalar(self, part_id, coords_np, non_empty_mask, patch_size):
        """Per-patch grid insertion, for coordinates the vectorized path does not take."""
        pZ, pY, pX = patch_size
        for patch_idx in range(len(coords_np)):
            # Skip empty patches
            if non_empty_mask is not None and not non_empty_mask[patch_idx]:
                self.stats['skipped_empty'] += 1
                continue

            z, y, x = coords_np[patch_idx].tolist()

            # Find grid cells this patch intersects
            gz_min, gy_min, gx_min = z // self.grid_size, y // self.grid_size, x // self.grid_size
            gz_max = (z + pZ) // self.grid_size
            gy_max = (y + pY) // self.grid_size
            gx_max = (x + pX) // self.grid_size

            # Add to all overlapping cells
            for gz in range(gz_min, gz_max + 1):
                for gy in range(gy_min, gy_max + 1):
                    for gx in range(gx_min, gx_max + 1):
                        self.grid[(gz, gy, gx)].append((part_id, patch_idx))

            self.stats['total_patches'] += 1

    def _cell_candidates(self, cell):
        """Arrays for one grid cell: (parts, part_number, patch_idx, coords), or None.

        Built from `self.grid` on first use and rebuilt when the cell's list is replaced
        or changes length; entries are not expected to be swapped in place after that.
        None means the cell has to be scanned entry by entry (non-integer coordinates).
        """
        entries = self.grid.get(cell)
        if not entries:
            return ()
        cache = self._cell_arrays
        cached = cache.get(cell)
        if cached is not None and cached[0] is entries and cached[1] == len(entries):
            return cached[2]

        parts = list(dict.fromkeys(entry[0] for entry in entries))
        number = {part_id: i for i, part_id in enumerate(parts)}
        part_number = np.fromiter((number[entry[0]] for entry in entries), dtype=np.int64, count=len(entries))
        patch_idx = np.fromiter((entry[1] for entry in entries), dtype=np.int64, count=len(entries))
        coords = np.empty((len(entries), 3), dtype=np.int64)
        arrays = (parts, part_number, patch_idx, coords)
        for i, part_id in enumerate(parts):
            part_coords = np.asarray(self.coords_cache[part_id])
            if part_coords.ndim != 2 or part_coords.shape[1] != 3 or part_coords.dtype.kind not in 'iu':
                arrays = None
                break
            selected = part_number == i
            coords[selected] = part_coords[patch_idx[selected]]
        cache[cell] = (entries, len(entries), arrays)
        return arrays

    def get_chunk_patches(self, chunk_info):
        """
        Get patches that intersect a chunk, grouped by part_id with coords.

        Performs coarse grid lookup then exact intersection filtering.

        Args:
            chunk_info: Dict with z_start, z_end, y_start, y_end, x_start, x_end

        Returns:
            Dict {part_id: [(patch_idx, z, y, x), ...]} for intersecting patches
        """
        z_start, z_end = chunk_info['z_start'], chunk_info['z_end']
        y_start, y_end = chunk_info['y_start'], chunk_info['y_end']
        x_start, x_end = chunk_info['x_start'], chunk_info['x_end']
        pZ, pY, pX = self.patch_size

        # Find overlapping grid cells
        gz_min, gy_min, gx_min = z_start // self.grid_size, y_start // self.grid_size, x_start // self.grid_size
        gz_max = (z_end - 1) // self.grid_size
        gy_max = (y_end - 1) // self.grid_size
        gx_max = (x_end - 1) // self.grid_size

        # Per overlapping cell, in the order the scalar scan visits them: the
        # entries that really intersect the chunk (grid cells are coarse).
        hits = []
        for gz in range(gz_min, gz_max + 1):
            for gy in range(gy_min, gy_max + 1):
                for gx in range(gx_min, gx_max + 1):
                    arrays = self._cell_candidates((gz, gy, gx))
                    if arrays is None:
                        return self._get_chunk_patches_scalar(chunk_info)
                    if not arrays:
                        continue
                    parts, part_number, patch_idx, coords = arrays
                    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
                    keep = np.flatnonzero(
                        (z + pZ > z_start) & (z < z_end) &
                        (y + pY > y_start) & (y < y_end) &
                        (x + pX > x_start) & (x < x_end))
                    if len(keep):
                        hits.append((parts, part_number[keep], patch_idx[keep], coords[keep]))

        result = {}
        if not hits:
            return result
        seen = set()  # a patch spanning several cells is listed in each of them
        for parts, part_number, patch_idx, coords in hits:
            rows = zip(part_number.tolist(), patch_idx.tolist(), *coords.T.tolist())
            for number, idx, z, y, x in rows:
                part_id = parts[number]
                if (part_id, idx) in seen:
                    continue
                seen.add((part_id, idx))
                patches = result.get(part_id)
                if patches is None:
                    patches = result[part_id] = []
                patches.append((idx, z, y, x))
        return result

    def _get_chunk_patches_scalar(self, chunk_info):
        """Entry-by-entry `get_chunk_patches`, for coordinates that are not integer arrays."""
        z_start, z_end = chunk_info['z_start'], chunk_info['z_end']
        y_start, y_end = chunk_info['y_start'], chunk_info['y_end']
        x_start, x_end = chunk_info['x_start'], chunk_info['x_end']
        pZ, pY, pX = self.patch_size

        gz_min, gy_min, gx_min = z_start // self.grid_size, y_start // self.grid_size, x_start // self.grid_size
        gz_max = (z_end - 1) // self.grid_size
        gy_max = (y_end - 1) // self.grid_size
        gx_max = (x_end - 1) // self.grid_size

        # Collect unique patches from overlapping grid cells
        seen = set()
        result = defaultdict(list)
        for gz in range(gz_min, gz_max + 1):
            for gy in range(gy_min, gy_max + 1):
                for gx in range(gx_min, gx_max + 1):
                    for entry in self.grid.get((gz, gy, gx), []):
                        if entry in seen:
                            continue
                        seen.add(entry)

                        part_id, patch_idx = entry
                        z, y, x = self.coords_cache[part_id][patch_idx].tolist()

                        # Exact intersection check (grid cells are coarse)
                        if (z + pZ <= z_start or z >= z_end or
                            y + pY <= y_start or y >= y_end or
                            x + pX <= x_start or x >= x_end):
                            continue

                        result[part_id].append((patch_idx, z, y, x))

        return dict(result)

def generate_gaussian_map(patch_size: tuple, sigma_scale: float = 8.0, dtype=np.float32) -> np.ndarray:
    """Blend weights of shape (1, *patch_size); 2D and 3D patches."""
    tmp = np.zeros(patch_size, dtype=dtype)
    center_coords = [i // 2 for i in patch_size]
    sigmas = [i / sigma_scale for i in patch_size]

    tmp[tuple(center_coords)] = 1

    gaussian_map_np = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)

    gaussian_map_np /= max(gaussian_map_np.max(), 1e-12)
    gaussian_map_np = gaussian_map_np.reshape(1, *patch_size)
    gaussian_map_np = np.clip(gaussian_map_np, a_min=0, a_max=None)
    
    print(
        f"Generated Gaussian map with shape {gaussian_map_np.shape}, min: {gaussian_map_np.min():.4f}, max: {gaussian_map_np.max():.4f}")
    return gaussian_map_np


def _normalize_logits(logits, weights, epsilon=1e-8):
    """Divide sum(w * logits) by sum(w) in place."""
    # Voxels with weight==0 had no contributions so logits is already 0 there,
    # and `where=...` leaves them untouched.
    weights_b = weights[np.newaxis, :, :, :]
    np.divide(logits, weights_b + epsilon, out=logits, where=weights_b > 0)


def _write_blended_chunk(output_store, chunk_info, chunk_logits, chunk_weights, num_classes,
                         finalize_config=None, epsilon=1e-8):
    """Normalise one chunk's weighted logit sum and write it to the output store.

    `chunk_logits` (C, Z, Y, X) holds sum(w * logits) and `chunk_weights` (Z, Y, X) holds
    sum(w); `chunk_logits` is divided in place. With `finalize_config` the chunk is
    finalized (softmax + uint8) before writing, otherwise it is written as float16 logits.
    """
    z_start, z_end = chunk_info['z_start'], chunk_info['z_end']
    y_start, y_end = chunk_info['y_start'], chunk_info['y_end']
    x_start, x_end = chunk_info['x_start'], chunk_info['x_end']
    output_slice = (
        slice(None),
        slice(z_start, z_end),
        slice(y_start, y_end),
        slice(x_start, x_end)
    )

    _normalize_logits(chunk_logits, chunk_weights, epsilon)

    if finalize_config is not None:
        from vesuvius.models.run.finalize_outputs import apply_finalization
        result, is_empty = apply_finalization(chunk_logits, num_classes, finalize_config)
        if not is_empty:
            # Finalized output may have different channel count than blended logits;
            # the channel slice is open so it matches the finalized shape.
            output_store[output_slice] = result
    else:
        output_store[output_slice] = chunk_logits.astype(np.float16)


# --- Worker Process State ---
_worker_state = {}


# Off by default: the cache adds up to its budget of memory per worker.
DEFAULT_PATCH_CACHE_BYTES = 0


class _PatchCache:
    """Decoded logit patches a batch of chunks still needs, bounded in bytes.

    With overlapping patches every patch is blended into several output chunks. When
    those chunks are processed as one batch, the patch is read and decompressed once
    and kept until its last chunk in the batch has used it; `expect` counts those uses
    up front. A patch that does not fit under `max_bytes` is simply not kept and is
    read again by its next chunk, so the cache never grows past its budget.
    """

    def __init__(self, max_bytes):
        self.max_bytes = int(max_bytes)
        self.nbytes = 0
        self.patches = {}    # (part_id, patch_idx) -> decoded patch
        self.remaining = {}  # (part_id, patch_idx) -> uses left in the batch
        self.hits = 0

    def expect(self, key):
        self.remaining[key] = self.remaining.get(key, 0) + 1

    def fetch(self, key, read):
        """The patch for `key` and whether `read()` had to be called for it."""
        patch = self.patches.get(key)
        was_read = patch is None
        if was_read:
            patch = read()
        else:
            self.hits += 1
        left = self.remaining.get(key, 0) - 1
        if left > 0:
            self.remaining[key] = left
            if was_read and self.nbytes + patch.nbytes <= self.max_bytes:
                self.patches[key] = patch
                self.nbytes += patch.nbytes
        else:
            self.remaining.pop(key, None)
            if not was_read:
                self.nbytes -= self.patches.pop(key).nbytes
        return patch, was_read

    def skip(self, key):
        """Count a use that turned out not to need the patch."""
        left = self.remaining.get(key, 0) - 1
        if left > 0:
            self.remaining[key] = left
        else:
            self.remaining.pop(key, None)
            patch = self.patches.pop(key, None)
            if patch is not None:
                self.nbytes -= patch.nbytes


def _init_worker(part_files, output_path, gaussian_map, patch_size, num_classes, is_s3,
                 finalize_config=None, patch_cache_bytes=DEFAULT_PATCH_CACHE_BYTES):
    """Initialize per-worker process state with cached zarr stores.

    Called once when each worker process starts. Zarr stores (and their
    underlying S3/HTTP connections) are reused across all chunks the worker
    processes, avoiding repeated metadata reads and connection setup.

    Args:
        finalize_config: Optional FinalizeConfig. When set, chunks are finalized
            (softmax + uint8) inline instead of writing float16 blended logits.
        patch_cache_bytes: Budget of the patch cache `process_chunk_batch` uses; 0 disables it.
    """
    _worker_state.update({
        'part_files': part_files,
        'gaussian_map': gaussian_map,
        'patch_size': patch_size,
        'num_classes': num_classes,
        'is_s3': is_s3,
        'logits_stores': {},
        'output_store': ZarrWriter.open(output_path, skip_empty=True),
        'finalize_config': finalize_config,
        'patch_cache_bytes': patch_cache_bytes,
        'scratch': None,
    })


def process_chunk(chunk_info, chunk_patches, epsilon=1e-8, patch_cache=None):
    """
    Process a single chunk using worker-cached zarr stores.

    Must be called from a worker initialized with _init_worker.

    Args:
        chunk_info: Dictionary with chunk boundaries
        chunk_patches: Dict {part_id: [(patch_idx, z, y, x), ...]} precomputed
                       for this chunk (non-empty, intersecting patches only)
        epsilon: Small value for numerical stability
        patch_cache: Optional _PatchCache shared by the chunks of a batch (see
                     process_chunk_batch). Without it every patch is read from its store.
    """
    part_files = _worker_state['part_files']
    gaussian_map = _worker_state['gaussian_map']
    patch_size = _worker_state['patch_size']
    num_classes = _worker_state['num_classes']
    is_s3 = _worker_state['is_s3']
    logits_stores = _worker_state['logits_stores']
    output_store = _worker_state['output_store']

    z_start, z_end = chunk_info['z_start'], chunk_info['z_end']
    y_start, y_end = chunk_info['y_start'], chunk_info['y_end']
    x_start, x_end = chunk_info['x_start'], chunk_info['x_end']

    pZ, pY, pX = patch_size

    gaussian_map_spatial_np = gaussian_map[0]  # Shape (pZ, pY, pX)

    chunk_shape = (num_classes, z_end - z_start, y_end - y_start, x_end - x_start)
    weights_shape = (z_end - z_start, y_end - y_start, x_end - x_start)

    chunk_logits = np.zeros(chunk_shape, dtype=np.float32)
    chunk_weights = np.zeros(weights_shape, dtype=np.float32)

    # The largest patch overlap is bounded by both the patch and the output chunk.
    max_overlap = min(pZ, weights_shape[0]) * min(pY, weights_shape[1]) * min(pX, weights_shape[2])
    scratch_size = num_classes * max_overlap
    scratch = _worker_state.get('scratch')

    patches_processed = 0
    patches_skipped_empty = 0
    num_patch_reads = 0
    bytes_per_read = num_classes * pZ * pY * pX * 4  # uncompressed float32

    for part_id, patches in chunk_patches.items():
        if part_id not in logits_stores:
            logits_path = part_files[part_id]['logits']
            storage_opts = {'anon': False} if is_s3 else None
            # The worker pool already reads patches in parallel.
            logits_stores[part_id] = open_zarr(logits_path, threads=1)
        logits_store = logits_stores[part_id]

        for patch_idx, z, y, x in patches:
            if (z + pZ <= z_start or z >= z_end or
                y + pY <= y_start or y >= y_end or
                x + pX <= x_start or x >= x_end):
                if patch_cache is not None:
                    patch_cache.skip((part_id, patch_idx))
                continue

            iz_start = max(z, z_start) - z_start
            iz_end = min(z + pZ, z_end) - z_start
            iy_start = max(y, y_start) - y_start
            iy_end = min(y + pY, y_end) - y_start
            ix_start = max(x, x_start) - x_start
            ix_end = min(x + pX, x_end) - x_start

            pz_start = max(z_start - z, 0)
            pz_end = pZ - max(z + pZ - z_end, 0)
            py_start = max(y_start - y, 0)
            py_end = pY - max(y + pY - y_end, 0)
            px_start = max(x_start - x, 0)
            px_end = pX - max(x + pX - x_end, 0)

            patch_slice = (
                slice(None),  # All classes
                slice(pz_start, pz_end),
                slice(py_start, py_end),
                slice(px_start, px_end)
            )

            if patch_cache is None:
                logit_patch = logits_store[patch_idx][patch_slice]
                num_patch_reads += 1
            else:
                full_patch, was_read = patch_cache.fetch(
                    (part_id, patch_idx), lambda: logits_store[patch_idx])
                logit_patch = full_patch[patch_slice]
                num_patch_reads += was_read

            # Skip patches with no values - don't let empty patches contribute to weights
            if not np.any(logit_patch):
                patches_skipped_empty += 1
                continue

            weight_patch = gaussian_map_spatial_np[
                slice(pz_start, pz_end),
                slice(py_start, py_end),
                slice(px_start, px_end)
            ]

            if np.result_type(logit_patch.dtype, weight_patch.dtype) == np.float32:
                if scratch is None or scratch.size < scratch_size:
                    scratch = _worker_state['scratch'] = np.empty(scratch_size, dtype=np.float32)
                dz, dy, dx = pz_end - pz_start, py_end - py_start, px_end - px_start
                weighted_patch = scratch[:num_classes * dz * dy * dx].reshape(num_classes, dz, dy, dx)
                np.multiply(logit_patch, weight_patch[np.newaxis, :, :, :], out=weighted_patch)
            else:
                weighted_patch = logit_patch * weight_patch[np.newaxis, :, :, :]

            chunk_logits[
                :,  # All classes
                iz_start:iz_end,
                iy_start:iy_end,
                ix_start:ix_end
            ] += weighted_patch

            chunk_weights[
                iz_start:iz_end,
                iy_start:iy_end,
                ix_start:ix_end
            ] += weight_patch

            patches_processed += 1

    if patches_processed > 0:
        _write_blended_chunk(output_store, chunk_info, chunk_logits, chunk_weights, num_classes,
                             _worker_state.get('finalize_config'), epsilon)

    return {
        'chunk': chunk_info,
        'patches_processed': patches_processed,
        'patches_skipped_empty': patches_skipped_empty,
        'num_patch_reads': num_patch_reads,
        'bytes_read_uncompressed': num_patch_reads * bytes_per_read,
    }


def process_chunk_batch(work_items, epsilon=1e-8):
    """Process neighbouring chunks in one task, reading each shared patch once.

    Every chunk is blended by `process_chunk` exactly as when it is submitted alone,
    with its patches in the same order, so the output is the same bit for bit. The
    only difference is where a patch comes from: one the batch needs again is kept
    in a bounded `_PatchCache` instead of being read and decompressed per chunk.

    Must be called from a worker initialized with _init_worker.

    Args:
        work_items: List of {'chunk_info': ..., 'chunk_patches': ...} as process_chunk takes them
        epsilon: Small value for numerical stability
    """
    cache_bytes = _worker_state.get('patch_cache_bytes', DEFAULT_PATCH_CACHE_BYTES)
    patch_cache = None
    if cache_bytes and len(work_items) > 1:
        patch_cache = _PatchCache(cache_bytes)
        for item in work_items:
            for part_id, patches in item['chunk_patches'].items():
                for patch in patches:
                    patch_cache.expect((part_id, patch[0]))

    totals = {
        'chunks': len(work_items),
        'patches_processed': 0,
        'patches_skipped_empty': 0,
        'num_patch_reads': 0,
        'bytes_read_uncompressed': 0,
        'patch_cache_hits': 0,
    }
    for item in work_items:
        result = process_chunk(item['chunk_info'], item['chunk_patches'], epsilon, patch_cache)
        for key in ('patches_processed', 'patches_skipped_empty', 'num_patch_reads', 'bytes_read_uncompressed'):
            totals[key] += result[key]
    if patch_cache is not None:
        totals['patch_cache_hits'] = patch_cache.hits
    return totals


def group_chunk_work_items(chunk_work_items, output_chunks, num_workers):
    """Split per-chunk work items into batches of neighbouring chunks.

    Chunks are grouped into blocks of the output chunk grid, at most 2 x 2 x 4 chunks
    (Z, Y, X), which is where overlapping patches are shared. The block shrinks when
    there is too little work to keep every worker busy with several batches, down to
    one chunk per batch. Batches and the chunks inside them keep the input order.

    Args:
        chunk_work_items: List of {'chunk_info': ..., 'chunk_patches': ...}
        output_chunks: Spatial chunk size (Z, Y, X) of the output
        num_workers: Number of worker processes that will take the batches
    """
    if not chunk_work_items:
        return []
    wanted = min(len(chunk_work_items), 4 * max(1, int(num_workers)))
    batches = []
    for block in ((2, 2, 4), (2, 2, 2), (1, 2, 2), (1, 1, 2), (1, 1, 1)):
        grouped = {}
        for item in chunk_work_items:
            info = item['chunk_info']
            key = (info['z_start'] // output_chunks[0] // block[0],
                   info['y_start'] // output_chunks[1] // block[1],
                   info['x_start'] // output_chunks[2] // block[2])
            grouped.setdefault(key, []).append(item)
        batches = list(grouped.values())
        if len(batches) >= wanted:
            break
    return batches

# --- Utility Functions ---
def calculate_chunks(volume_shape, output_chunks=None, z_range=None):

    Z, Y, X = volume_shape

    if output_chunks is None:
        z_chunk, y_chunk, x_chunk = 256, 256, 256
    else:
        z_chunk, y_chunk, x_chunk = output_chunks
    
    chunks = []
    for z_start in range(0, Z, z_chunk):
        for y_start in range(0, Y, y_chunk):
            for x_start in range(0, X, x_chunk):
                z_end = min(z_start + z_chunk, Z)
                y_end = min(y_start + y_chunk, Y)
                x_end = min(x_start + x_chunk, X)

                # Apply Z-range filtering if specified. z_range is chunk-aligned
                # (see merge_inference_outputs), so each chunk's z_start uniquely
                # identifies its owning partition.
                if z_range is not None:
                    range_z_start, range_z_end = z_range
                    if not (range_z_start <= z_start < range_z_end):
                        continue

                chunks.append({
                    'z_start': z_start, 'z_end': z_end,
                    'y_start': y_start, 'y_end': y_end,
                    'x_start': x_start, 'x_end': x_end
                })

    return chunks


def _blend_output_chunks(patch_size, chunk_size):
    # we use the patch size as the default chunk size throughout the pipeline
    # so that the chunk size is consistent , to avoid partial chunk read/writes
    # given that we write the logits with aligned chunk/patch size, we continue that here
    if chunk_size is None or any(c == 0 for c in (chunk_size if chunk_size else [0, 0, 0])):
        return (1, patch_size[0], patch_size[1], patch_size[2])
    return (1, *chunk_size)


def create_blend_output(output_path, original_volume_shape, num_classes, patch_size, chunk_size=None,
                        compression_level=1, finalize_config=None, verbose=True):
    """Create the blended (or blended and finalized) output array and return its chunks.

    Shared by `merge_inference_outputs` and `InMemoryBlender`, so both write the same layout.
    """
    if finalize_config is not None:
        from vesuvius.models.run.finalize_outputs import compute_finalized_shape
        output_shape = compute_finalized_shape(original_volume_shape, num_classes, finalize_config)
        output_dtype = np.uint8
        print(f"  Finalized output shape: {output_shape}")
    else:
        output_shape = (num_classes, *original_volume_shape)  # (C, D, H, W)
        output_dtype = np.float16

    output_chunks = _blend_output_chunks(patch_size, chunk_size)
    if verbose:
        print(f"  Using chunk_size {output_chunks[1:]}" + ("" if chunk_size else " based directly on patch_size"))

    if compression_level > 0:
        codec = {'cname': 'zstd', 'level': compression_level, 'shuffle': 1}
    else:
        codec = {'compressor': None}

    print(f"Creating final output store: {output_path}")
    print(f"  Shape: {output_shape}, Chunks: {output_chunks}")
    ZarrWriter.create(
        output_path,
        shape=output_shape,
        chunks=output_chunks,
        dtype=output_dtype,
        fill_value=0,
        overwrite=True,
        **codec,
    )
    return output_chunks


def part_z_range(patch_coords, patch_size, volume_shape, z_chunk, num_parts, part_id):
    """Chunk-aligned Z slab [z0, z1) that part `part_id` of `num_parts` blends in memory.

    Like the split in `merge_inference_outputs`, the parts divide output chunk rows, not Z
    coordinates, so a boundary never cuts a chunk. Only the chunk rows the patches cover are
    divided, so a `--bbox` run does not leave most parts empty.
    """
    origin, shape = InMemoryBlender.extent(patch_coords, patch_size, volume_shape)
    first = origin[0] // z_chunk
    last = -(-(origin[0] + shape[0]) // z_chunk)  # exclusive
    rows = max(last - first, 0)
    start = first + (part_id * rows) // num_parts
    end = first + ((part_id + 1) * rows) // num_parts
    return start * z_chunk, min(end * z_chunk, int(volume_shape[0]))


def patches_in_z_range(patch_coords, patch_size_z, z_range):
    """Indices of the patches whose Z extent overlaps [z0, z1): the ones a part has to run."""
    z = np.asarray(patch_coords, dtype=np.int64).reshape(-1, 3)[:, 0]
    return np.flatnonzero((z < z_range[1]) & (z + int(patch_size_z) > z_range[0]))


class InMemoryBlender:
    """Gaussian-blend patch logits in RAM while inference produces them.

    The staged pipeline writes every patch's logits to disk (`vesuvius.predict`), reads them
    back to blend (`vesuvius.blend_logits` / `vesuvius.blend_and_finalize`) and only then
    finalizes. This class keeps the two running sums that blending needs, sum(w * logits) and
    sum(w), only where patches are still to come, and writes the same output array that
    `merge_inference_outputs` would.

    The sums are held in blocks of half a patch. A block is allocated when the first patch
    reaches it, and normalised, finalized and freed once every patch that overlaps it has been
    passed; an output chunk is written once, when its last block is finished. Memory therefore
    follows the front of the sliding window instead of the size of the region.

    Patches are weighted exactly like `process_chunk` weights the float16 logits it reads back,
    and all-zero (skipped) patches add no weight, as there. Where several patches overlap, the
    float32 sums are accumulated in the order `add()` is called rather than in the order the
    chunked blend visits them, which can move a value by one float32 rounding step.

    With `z_range=(z0, z1)` only that Z slab is kept and written: patches reaching into it from
    above or below add their overlapping part, so every output chunk inside the slab gets the
    same sums as when the whole region is blended at once. A split run gives each part its own
    chunk-aligned slab (see `part_z_range`), so the parts write disjoint chunks.

    Call `prepare_output()`, then `add()` every patch in index order, then `write()`.
    """

    def __init__(self, patch_coords, patch_size, num_classes, volume_shape, sigma_scale=8.0, z_range=None):
        self.patch_size = tuple(int(p) for p in patch_size)
        self.num_classes = int(num_classes)
        self.volume_shape = tuple(int(v) for v in volume_shape)
        self.coords = np.asarray(patch_coords, dtype=np.int64).reshape(-1, 3)
        self.z_range = None if z_range is None else (int(z_range[0]), int(z_range[1]))
        self.gaussian = generate_gaussian_map(self.patch_size, sigma_scale=sigma_scale)[0]
        self.patches_added = 0
        self.patches_skipped_empty = 0
        self.chunks_written = 0
        self._scratch = None
        self._output = None  # the open output array, once prepared
        self._sums = {}      # block -> its (logits, weights) sums
        self._finished = {}  # block -> its output values and what `_is_constant` needs to know of its logits
        self._passed = -1    # blocks no patch after this one overlaps are finished
        self._failed = False

    @staticmethod
    def extent(patch_coords, patch_size, volume_shape, z_range=None):
        """Origin and shape of the volume region the patches cover, clipped to the volume
        (and to the Z slab `z_range`, if given)."""
        coords = np.asarray(patch_coords, dtype=np.int64).reshape(-1, 3)
        if len(coords) == 0:
            return (0, 0, 0), (0, 0, 0)
        lo = np.maximum(coords.min(axis=0), 0)
        hi = np.minimum(coords.max(axis=0) + np.asarray(patch_size), np.asarray(volume_shape))
        if z_range is not None:
            lo[0], hi[0] = max(lo[0], z_range[0]), min(hi[0], z_range[1])
        return tuple(int(v) for v in lo), tuple(int(v) for v in np.maximum(hi - lo, 0))

    @staticmethod
    def _layout(patch_coords, patch_size, volume_shape, chunk, z_range=None):
        """The block size, and the first and last patch to overlap each block.

        A block is half a patch along the axes where that divides the output chunk, else the chunk.
        """
        size = tuple(p // 2 if p > 1 and c % (p // 2) == 0 else c for p, c in zip(patch_size, chunk))
        coords = np.asarray(patch_coords, dtype=np.int64).reshape(-1, 3)
        lo, hi = np.maximum(coords, 0), np.minimum(coords + np.asarray(patch_size), np.asarray(volume_shape))
        if z_range is not None:
            lo[:, 0], hi[:, 0] = np.maximum(lo[:, 0], z_range[0]), np.minimum(hi[:, 0], z_range[1])
        first, last = {}, {}
        for index in np.flatnonzero((hi > lo).all(axis=1)).tolist():
            spans = [range(a // s, (b - 1) // s + 1) for a, b, s in zip(lo[index].tolist(), hi[index].tolist(), size)]
            for block in product(*spans):
                first.setdefault(block, index)
                last[block] = index
        return size, first, last

    @staticmethod
    def _chunk_of(block, size, chunk):
        return tuple(b * s // c for b, s, c in zip(block, size, chunk))

    @staticmethod
    def _bounds(cell, size, volume_shape):
        return [(i * s, min((i + 1) * s, v)) for i, s, v in zip(cell, size, volume_shape)]

    @classmethod
    def required_bytes(cls, patch_coords, patch_size, num_classes, volume_shape, z_range=None, chunk_size=None):
        """The most memory the blend holds at once if no patch is empty: float32 sums, one array per
        class plus the weights, and the output values of finished blocks whose chunk is not complete."""
        chunk = _blend_output_chunks(patch_size, chunk_size)[1:]
        size, first, last = cls._layout(patch_coords, patch_size, volume_shape, chunk, z_range)
        chunk_last = {}
        for block, index in last.items():
            key = cls._chunk_of(block, size, chunk)
            chunk_last[key] = max(chunk_last.get(key, -1), index)
        change = np.zeros(max(last.values(), default=0) + 2, dtype=np.int64)
        for block, index in last.items():
            voxels = int(np.prod([b - a for a, b in cls._bounds(block, size, volume_shape)], dtype=np.int64))
            sums = (int(num_classes) + 1) * 4 * voxels
            values = int(num_classes) * 2 * voxels  # float16 logits; finalized values take no more
            change[first[block]] += sums
            change[index + 1] += values - sums
            change[chunk_last[cls._chunk_of(block, size, chunk)] + 1] -= values
        return int(np.cumsum(change).max())

    @contextmanager
    def _stop_on_error(self):
        if self._output is None:
            raise RuntimeError("prepare_output() must be called before blending.")
        if self._failed:
            raise RuntimeError("An earlier error stopped this blend; nothing more is written.")
        try:
            yield
        except BaseException:
            self._failed = True
            self._workers.shutdown(cancel_futures=True)
            raise

    def add(self, patch_index, patch_logits):
        """Accumulate one patch, (C, pZ, pY, pX), placed at `patch_coords[patch_index]`.

        Not thread-safe: call it from one thread at a time, in index order, so the sums are
        reproducible (`vesuvius.predict` uses a single writer thread). Indices may be left out: a
        later one means those before it are not coming. A patch arriving after a block it overlaps
        was finished is an error.
        """
        with self._stop_on_error():
            patch_index = int(patch_index)
            self._finish_blocks(patch_index - 1)
            if np.any(patch_logits != 0):
                self._accumulate(patch_index, patch_logits)
            else:
                self.patches_skipped_empty += 1
            self._finish_blocks(patch_index)

    def _accumulate(self, patch_index, patch_logits):
        start = self.coords[patch_index].tolist()
        low, high = [0, 0, 0], list(self.volume_shape)
        if self.z_range is not None:
            low[0], high[0] = self.z_range
        region = [(max(s, a), min(s + p, b)) for s, p, a, b in zip(start, self.patch_size, low, high)]
        if any(hi <= lo for lo, hi in region):
            return
        blocks = list(product(*(range(lo // s, (hi - 1) // s + 1) for (lo, hi), s in zip(region, self._block_size))))
        if any(self._last_patch[block] <= self._passed for block in blocks):
            raise ValueError(f"Patch {patch_index} was added after patch {self._passed}, when part of its region "
                             "was already finished; patches must be added in index order.")
        patch = tuple(slice(lo - s, hi - s) for (lo, hi), s in zip(region, start))
        weight = self.gaussian[patch]
        # Same float32 product as process_chunk computes, written into a reused buffer.
        if self._scratch is None:
            self._scratch = np.empty((self.num_classes, *self.patch_size), dtype=np.float32)
        weighted = self._scratch[(slice(None), *(slice(0, hi - lo) for lo, hi in region))]
        np.multiply(patch_logits[(slice(None), *patch)], weight[np.newaxis], out=weighted)
        for block in blocks:
            bounds = self._bounds(block, self._block_size, self.volume_shape)
            if block not in self._sums:
                shape = [b - a for a, b in bounds]
                self._sums[block] = (np.zeros((self.num_classes, *shape), dtype=np.float32),
                                     np.zeros(shape, dtype=np.float32))
            logits, weights = self._sums[block]
            overlap = [(max(lo, a), min(hi, b)) for (lo, hi), (a, b) in zip(region, bounds)]
            here = tuple(slice(lo - a, hi - a) for (lo, hi), (a, _) in zip(overlap, bounds))
            there = tuple(slice(lo - r, hi - r) for (lo, hi), (r, _) in zip(overlap, region))
            logits[(slice(None), *here)] += weighted[(slice(None), *there)]
            weights[here] += weight[there]
        self.patches_added += 1

    def __setitem__(self, patch_index, patch_logits):
        """`blender[i] = logits` adds a patch, so the blender can stand in for the logits store."""
        self.add(patch_index, patch_logits)

    def _output_chunks(self, chunk_size):
        output_chunks = _blend_output_chunks(self.patch_size, chunk_size)
        if self.z_range is not None:
            z_chunk = output_chunks[1]
            z0, z1 = self.z_range
            if z0 % z_chunk or (z1 % z_chunk and z1 != self.volume_shape[0]):
                raise ValueError(f"z_range {self.z_range} is not aligned to the output chunk size {z_chunk}; "
                                 "parts would overwrite each other's chunks.")
        return output_chunks

    def prepare_output(self, output_path, chunk_size=None, compression_level=1, finalize_config=None,
                       verbose=True, create=True, part_id=0, run_id=None, wait_timeout=300, num_workers=None):
        """Create or wait for the shared output before any part starts inference, and open it.

        Split jobs must share a fresh run_id, so an old output cannot release waiting parts.
        Part 0 publishes readiness only after creation completes, including on an empty slab.
        Blocks and chunks are finished by `num_workers` threads (default: the CPUs this process
        may use, at most 8). Only this blender's chunks are ever written.
        """
        chunk = self._output_chunks(chunk_size)[1:]  # Validate the slab before replacing an existing output.
        if self.z_range is not None and (not run_id or not run_id.strip()):
            raise ValueError("Split in-memory blending requires a non-empty run_id shared by all parts.")
        if create:
            create_blend_output(output_path, self.volume_shape, self.num_classes, self.patch_size,
                                chunk_size, compression_level, finalize_config, verbose)
            if run_id is not None:
                mark_zarr_ready(output_path, run_id)
        else:
            wait_for_zarr_creation(output_path, max_wait_time=wait_timeout, verbose=verbose,
                                   part_id=part_id, run_id=run_id)
        self._output, self._chunk, self._finalize_config = ZarrWriter.open(output_path, skip_empty=True), chunk, finalize_config
        self._block_size, _, self._last_patch = self._layout(self.coords, self.patch_size, self.volume_shape,
                                                             chunk, self.z_range)
        self._chunk_blocks = defaultdict(list)
        for block in self._last_patch:
            self._chunk_blocks[self._chunk_of(block, self._block_size, chunk)].append(block)
        # What is still to be finished, the soonest at the end.
        self._pending_blocks = sorted(self._last_patch, key=self._last_patch.get, reverse=True)
        chunk_last = {c: max(self._last_patch[b] for b in blocks) for c, blocks in self._chunk_blocks.items()}
        self._pending_chunks = sorted(((last, c) for c, last in chunk_last.items()), reverse=True)
        if num_workers is None:
            # process_cpu_count (Python 3.13+) honours CPU affinity, e.g. a Slurm allocation.
            num_workers = min(8, getattr(os, 'process_cpu_count', os.cpu_count)() or 1)
        self._workers = ThreadPoolExecutor(max_workers=num_workers)

    def _finish_blocks(self, passed):
        """Finish the blocks no patch after `passed` overlaps, and write the chunks they complete."""
        if passed <= self._passed:
            return
        self._passed = passed
        blocks = []
        while self._pending_blocks and self._last_patch[self._pending_blocks[-1]] <= self._passed:
            block = self._pending_blocks.pop()
            if block in self._sums:
                blocks.append(block)
        sums = [self._sums.pop(block) for block in blocks]
        self._finished.update(zip(blocks, self._workers.map(self._finish, sums)))
        chunks = []
        while self._pending_chunks and self._pending_chunks[-1][0] <= self._passed:
            chunk = self._pending_chunks.pop()[1]
            held = {b: self._finished.pop(b) for b in self._chunk_blocks.pop(chunk) if b in self._finished}
            if held:
                chunks.append((chunk, held))
        self.chunks_written += sum(self._workers.map(self._write_chunk, chunks))

    def _finish(self, sums):
        """A block's output values, whether it has any weight, and the first, lowest and highest of its logits."""
        logits, weights = sums
        covered = bool(np.any(weights > 0))
        _normalize_logits(logits, weights)
        if self._finalize_config is None:
            return logits.astype(np.float16), covered, None
        from vesuvius.models.run.finalize_outputs import finalize_values
        extremes = [logits.flat[0], logits.min(), logits.max()]
        values = finalize_values(logits, self.num_classes, self._finalize_config, bool(np.isfinite(extremes).all()))
        return values, covered, extremes

    def _write_chunk(self, item):
        """Join a chunk's blocks and write it, unless `apply_finalization` would call the chunk empty.

        Returns whether the patches gave the chunk any weight.
        """
        chunk, held = item
        if not any(covered for _, covered, _ in held.values()):
            return False
        bounds = self._bounds(chunk, self._chunk, self.volume_shape)
        channels = next(iter(held.values()))[0]
        output = np.empty((len(channels), *(b - a for a, b in bounds)), dtype=channels.dtype)
        extremes = []
        # Every block of the chunk, in order, so that the first holds the chunk's first voxel.
        for block in product(*(range(a // s, (b - 1) // s + 1) for (a, b), s in zip(bounds, self._block_size))):
            inside = self._bounds(block, self._block_size, self.volume_shape)
            if block not in held:  # no patch wrote here
                zeros = np.zeros((self.num_classes, *(b - a for a, b in inside)), dtype=np.float32)
                held[block] = self._finish((zeros, zeros[0]))
            values, _, block_extremes = held.pop(block)
            output[(slice(None), *(slice(a - o, b - o) for (a, b), (o, _) in zip(inside, bounds)))] = values
            extremes.append(block_extremes)
        if self._finalize_config is not None:
            from vesuvius.models.run.finalize_outputs import _is_constant, is_uniform_multiclass
            first, lowest, highest = extremes[0][0], *np.array(extremes).T[1:]
            if (_is_constant(np.array([first, lowest.min(), highest.max()]))[0]
                    or is_uniform_multiclass(output, self._finalize_config)):
                return True
        self._output[(slice(None), *(slice(a, b) for a, b in bounds))] = output
        return True

    def write(self, verbose=True):
        """Finish and write what is left once the last patch was added.

        This never creates or clears the array: other parts may already have written their slabs.
        """
        with self._stop_on_error():
            self._finish_blocks(len(self.coords))
        self._workers.shutdown()
        if verbose:
            print(f"Blended {self.patches_added} patches in memory ({self.patches_skipped_empty} empty) "
                  f"and wrote {self.chunks_written} chunks to {self._output.path}")
        return self._output.path

# --- Main Merging Function ---
def merge_inference_outputs(
        parent_dir: str,
        output_path: str,
        sigma_scale: float = 8.0,
        chunk_size: tuple = None,  # Spatial chunk size (Z, Y, X) for output
        num_workers: int = None,  # Number of worker processes to use
        compression_level: int = 1,  # Compression level (0-9, 0=none)
        verbose: bool = True,
        num_parts: int = 1,  # Number of parts to split processing into
        global_part_id: int = 0,  # Part ID for this process (0-indexed)
        finalize_config=None,  # Optional FinalizeConfig — fuse finalization when set
        patch_cache_mb: int = DEFAULT_PATCH_CACHE_BYTES // (1024 * 1024)):  # Per-worker patch cache
    """
    Args:
        parent_dir: Directory containing logits_part_X.zarr and coordinates_part_X.zarr.
        output_path: Path for the final merged Zarr store.
        sigma_scale: Determines the sigma for the Gaussian map (patch_size / sigma_scale).
        chunk_size: Spatial chunk size (Z, Y, X) for output Zarr stores.
                    If None, will use patch_size as a starting point.
        num_workers: Number of worker processes to use.
                     If None, defaults to CPU_COUNT - 1.
        compression_level: Zarr compression level (0-9, 0=none)
        verbose: Print progress messages.
        num_parts: Number of parts to split the blending process into.
        global_part_id: Part ID for this process (0-indexed). Used for Z-axis partitioning.
        finalize_config: Optional FinalizeConfig. When provided, softmax + uint8 quantization
            is applied inline after blending (fused mode), skipping the intermediate float16 array.
        patch_cache_mb: Memory each worker may use to keep decoded patches that several
            neighbouring chunks share, so they are read once per batch. 0 submits every
            chunk on its own and reads each patch once per chunk. The output is the same.
    """

    tqdm_kwargs = get_tqdm_kwargs()
    if not verbose:
        tqdm_kwargs['disable'] = True

    # blosc has an issuse with threading , so we disable it
    if num_workers is None:
        # just use half the cpu count 
        num_workers = max(1, mp.cpu_count() // 2)
    
    print(f"Using {num_workers} worker processes (half of CPU count for memory efficiency)")

    # Add partitioning information
    if num_parts > 1:
        print(f"Partitioned blending: Processing part {global_part_id}/{num_parts}")

    # --- 1. Discover Parts ---
    part_files = {}
    part_pattern = re.compile(r"(logits|coordinates)_part_(\d+)\.zarr")
    print(f"Scanning for parts in: {parent_dir}")
    
    file_list = ObjectStore(parent_dir).children()

    for filename in file_list:
        match = part_pattern.match(filename)
        if match:
            file_type, part_id_str = match.groups()
            part_id = int(part_id_str)
            if part_id not in part_files:
                part_files[part_id] = {}
            part_files[part_id][file_type] = os.path.join(parent_dir, filename)

    part_ids = sorted(part_files.keys())
    if not part_ids:
        raise FileNotFoundError(f"No inference parts found in {parent_dir}")
    print(f"Found {len(part_ids)} parts (IDs {part_ids[0]}..{part_ids[-1]})")

    for part_id in part_ids:
        if 'logits' not in part_files[part_id] or 'coordinates' not in part_files[part_id]:
            raise FileNotFoundError(f"Part {part_id} is missing logits or coordinates Zarr.")

    # --- 2. Read Metadata (from first available part) ---
    first_part_id = part_ids[0]  
    print(f"Reading metadata from part {first_part_id}...")
    part0_logits_path = part_files[first_part_id]['logits']
    try:
        part0_logits_store = open_zarr(part0_logits_path)

        input_chunks = part0_logits_store.chunks
        print(f"Input zarr chunk size: {input_chunks}")

        meta_attrs = part0_logits_store.attrs
        patch_size = tuple(meta_attrs['patch_size'])
        original_volume_shape = tuple(meta_attrs['original_volume_shape'])  # MUST exist
        num_classes = part0_logits_store.shape[1]  # (N, C, pZ, pY, pX) -> C

    except Exception as e:
        traceback.print_exc()
        raise RuntimeError(f"Failed to read metadata from {part0_logits_path}: {e}")
        
    print(f"  Patch Size: {patch_size}")
    print(f"  Num Classes: {num_classes}")
    print(f"  Original Volume Shape (Z,Y,X): {original_volume_shape}")

    # --- 3. Prepare Output Stores ---
    # When fused mode is active, populate finalize_config with multi-task metadata
    # from the logits zarr attrs and use the finalized shape/dtype.
    if finalize_config is not None:
        if hasattr(part0_logits_store, 'attrs'):
            finalize_config.is_multi_task = part0_logits_store.attrs.get('is_multi_task', False)
            finalize_config.target_info = part0_logits_store.attrs.get('target_info', None)

        print(f"Fused blend+finalize mode: {finalize_config.mode}, threshold={finalize_config.threshold}")

    # --- 3. Create or Open Output Arrays ---
    if global_part_id == 0:
        # Part 0 creates the arrays
        output_chunks = create_blend_output(output_path, original_volume_shape, num_classes, patch_size,
                                            chunk_size, compression_level, finalize_config, verbose)
    else:
        output_chunks = _blend_output_chunks(patch_size, chunk_size)
        # Other parts wait for part 0 to create the arrays, then open them in r+ mode
        print(f"Waiting for part 0 to create output arrays...")

        wait_for_zarr_creation(output_path, verbose=verbose, part_id=global_part_id)

        print(f"Arrays found! Opening in r+ mode for part {global_part_id}")

    # --- 4. Generate Gaussian Map ---
    gaussian_map = generate_gaussian_map(patch_size, sigma_scale=sigma_scale)

    # --- 5. Calculate Z-range for this part ---
    # Partition by chunk index (not by Z coordinate) so boundaries always fall
    # on chunk boundaries. Otherwise the `(range_z_start, range_z_end]` filter
    # on z_end drifts against the chunk grid and the clamped partial last chunk
    # can land in the same partition as the preceding full chunk — doubling the
    # last partition's work and leaving part 0 empty.
    z_range = None
    if num_parts > 1:
        total_z = original_volume_shape[0]
        z_chunk = output_chunks[1]
        total_z_chunks = (total_z + z_chunk - 1) // z_chunk
        start_chunk = (global_part_id * total_z_chunks) // num_parts
        end_chunk = ((global_part_id + 1) * total_z_chunks) // num_parts
        z_start = start_chunk * z_chunk
        z_end = min(end_chunk * z_chunk, total_z)
        z_range = (z_start, z_end)
        print(f"Part {global_part_id} processing Z-range: {z_start} to {z_end} "
              f"(chunks {start_chunk}..{end_chunk} of {total_z_chunks}, total_z={total_z})")

    # --- 6. Calculate Processing Chunks ---
    chunks = calculate_chunks(
        original_volume_shape,
        output_chunks=output_chunks[1:],  # Skip the class dimension from output_chunks
        z_range=z_range
    )

    print(f"Divided volume into {len(chunks)} chunks for parallel processing")

    # --- 7. Build Spatial Patch Index ---
    spatial_index = SpatialPatchGrid(patch_size=patch_size, grid_size=1000)
    spatial_index.build(
        parent_dir=parent_dir,
        part_files=part_files,
        part_ids=part_ids,
        patch_size=patch_size,
        chunks=chunks,  # Pass chunks for filtering
        tqdm_kwargs=tqdm_kwargs,
        verbose=verbose
    )

    # --- 8. Precompute Patch Assignments per Chunk ---
    print("\n--- Precomputing Patch Assignments per Chunk ---")
    chunk_work_items = []
    total_patch_assignments = 0
    skipped_empty_chunks = 0

    for chunk in chunks:
        chunk_patches = spatial_index.get_chunk_patches(chunk)

        if not chunk_patches:
            skipped_empty_chunks += 1
            continue

        chunk_work_items.append({
            'chunk_info': chunk,
            'chunk_patches': chunk_patches
        })
        total_patch_assignments += sum(len(v) for v in chunk_patches.values())

    print(f"Total chunks: {len(chunks)}")
    print(f"  Skipped (no patches): {skipped_empty_chunks}")
    print(f"  To process: {len(chunk_work_items)}")
    print(f"  Total patch assignments: {total_patch_assignments}")

    patch_cache_bytes = max(0, int(patch_cache_mb)) * 1024 * 1024
    if patch_cache_bytes:
        work_batches = group_chunk_work_items(chunk_work_items, output_chunks[1:], num_workers)
    else:
        work_batches = [[item] for item in chunk_work_items]
    print(f"  Batches of neighbouring chunks: {len(work_batches)}")

    # --- 9. Process Chunks in Parallel ---
    print("\n--- Accumulating Weighted Patches ---")

    is_s3 = parent_dir.startswith('s3://')

    total_patches_processed = 0
    total_patches_skipped_empty = 0
    total_patch_reads = 0
    total_bytes_read = 0
    total_patch_cache_hits = 0
    chunks_completed = 0
    wall_start = time.perf_counter()

    def print_progress_stats():
        elapsed = time.perf_counter() - wall_start
        print(f"\n=== Stats after {chunks_completed}/{len(chunk_work_items)} chunks ({elapsed:.1f}s wall) ===")
        print(f"  Patches processed: {total_patches_processed}")
        if total_patches_skipped_empty:
            print(f"  Patches skipped (empty after load): {total_patches_skipped_empty}")
        if chunks_completed > 0:
            rate = chunks_completed / elapsed
            remaining = (len(chunk_work_items) - chunks_completed) / rate if rate > 0 else 0
            print(f"  Rate: {rate:.1f} chunks/s, ETA: {remaining:.0f}s")
        if total_patch_reads > 0:
            gb_read = total_bytes_read / (1024**3)
            print(f"  Zarr reads: {total_patch_reads} patches, {gb_read:.2f} GB uncompressed")
            print(f"  Wall throughput: {gb_read / elapsed:.2f} GB/s aggregate")

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(part_files, output_path, gaussian_map, patch_size, num_classes, is_s3, finalize_config,
                  patch_cache_bytes)
    ) as executor, tqdm(total=len(chunk_work_items), desc="Processing Chunks", **tqdm_kwargs) as progress:
        # Submit the heaviest batches first (LPT) so lighter boundary batches fill the tail.
        ordered_batches = sorted(
            work_batches,
            key=lambda b: sum(len(v) for item in b for v in item['chunk_patches'].values()),
            reverse=True,
        )
        futures = [executor.submit(process_chunk_batch, batch) for batch in ordered_batches]

        for future in as_completed(futures):
            try:
                result = future.result()
                total_patches_processed += result['patches_processed']
                total_patches_skipped_empty += result.get('patches_skipped_empty', 0)
                total_patch_reads += result.get('num_patch_reads', 0)
                total_bytes_read += result.get('bytes_read_uncompressed', 0)
                total_patch_cache_hits += result.get('patch_cache_hits', 0)

                reported = chunks_completed // 100
                chunks_completed += result['chunks']
                progress.update(result['chunks'])

                if chunks_completed // 100 > reported:
                    print_progress_stats()
            except Exception as e:
                print(f"Error processing chunk: {e}")
                raise e

    wall_elapsed = time.perf_counter() - wall_start
    print(f"\n{'='*60}")
    print(f"=== FINAL STATISTICS ===")
    print(f"{'='*60}")
    print(f"  Wall time: {wall_elapsed:.1f}s")
    print(f"  Chunks processed: {chunks_completed}")
    print(f"  Chunks skipped (empty): {skipped_empty_chunks}")
    print(f"  Patches processed: {total_patches_processed}")
    if total_patches_skipped_empty:
        print(f"  Patches skipped (empty after load): {total_patches_skipped_empty}")
    print(f"  Workers: {num_workers}")
    if chunks_completed > 0:
        print(f"  Avg rate: {chunks_completed / wall_elapsed:.1f} chunks/s")
    if total_patch_reads > 0:
        gb_read = total_bytes_read / (1024**3)
        avg_bytes = total_bytes_read / total_patch_reads
        print(f"  Zarr chunk reads: {total_patch_reads}")
        print(f"  Patches reused from the batch cache: {total_patch_cache_hits}")
        print(f"  Avg chunk size (uncompressed): {avg_bytes / 1024:.1f} KB")
        print(f"  Total data (uncompressed): {gb_read:.2f} GB")
        print(f"  Wall throughput: {gb_read / wall_elapsed:.2f} GB/s ({num_workers} workers)")
    print(f"{'='*60}")

    # --- 10. Save Metadata ---
    output_zarr = ZarrWriter.open(output_path)
    # Copy all attributes from the input part, then update/add specific ones
    output_zarr.attrs.update(part0_logits_store.attrs)
    output_zarr.attrs['patch_size'] = patch_size
    output_zarr.attrs['original_volume_shape'] = original_volume_shape
    output_zarr.attrs['sigma_scale'] = sigma_scale

    # Add finalization metadata when in fused mode
    if finalize_config is not None:
        output_zarr.attrs['processing_mode'] = finalize_config.mode
        output_zarr.attrs['threshold_applied'] = finalize_config.threshold
        output_zarr.attrs['fused_blend_finalize'] = True

    print(f"\n--- Merging Finished ---")
    print(f"Final merged output saved to: {output_path}")


# --- Command Line Interface ---
def build_parser():
    """Build the blend_logits CLI parser (separate from main so it can be tested)."""
    parser = HyphenUnderscoreParser(description='Merge partial inference outputs with Gaussian blending using fsspec.')
    parser.add_argument('parent_dir', type=str,
                        help='Directory containing the partial inference results (logits_part_X.zarr, coordinates_part_X.zarr)')
    parser.add_argument('output_path', type=str,
                        help='Path for the final merged Zarr output file.')
    parser.add_argument('--sigma_scale', type=float, default=8.0,
                        help='Sigma scale for Gaussian map (patch_size / sigma_scale). Default: 8.0')
    parser.add_argument('--chunk_size', type=str, default=None,
                        help='Spatial chunk size (Z,Y,X) for output Zarr. Comma-separated. If not specified, optimized size will be used.')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Number of worker processes. Default: CPU_COUNT - 1')
    parser.add_argument('--compression_level', type=int, default=1, choices=range(10),
                        help='Compression level (0-9, 0=none). Default: 1')
    parser.add_argument('--quiet', action='store_true',
                        help='Disable verbose progress messages (tqdm bars still show).')
    parser.add_argument('--num_parts', type=int, default=1,
                        help='Number of parts to split the blending process into. Default: 1')
    parser.add_argument('--part_id', type=int, default=0,
                        help='Part ID for this process (0-indexed). Default: 0')
    parser.add_argument('--patch_cache_mb', type=int, default=DEFAULT_PATCH_CACHE_BYTES // (1024 * 1024),
                        help='Memory (MiB) each worker may use to reuse decoded patches across neighbouring '
                             'chunks, e.g. 256. 0 disables the cache; the output is the same. '
                             'Default: %(default)s')
    return parser


def main():
    """Entry point for the vesuvius.blend command line tool."""
    parser = build_parser()
    args = parser.parse_args()

    # Validate partitioning arguments
    if args.part_id < 0 or args.part_id >= args.num_parts:
        parser.error(f"Invalid part_id {args.part_id} for num_parts {args.num_parts}. part_id must be 0 <= part_id < num_parts")

    chunks = None
    if args.chunk_size:
        try:
            chunks = tuple(map(int, args.chunk_size.split(',')))
            if len(chunks) != 3: raise ValueError()
        except ValueError:
            parser.error("Invalid chunk_size format. Expected 3 comma-separated integers (Z,Y,X).")

    try:
        merge_inference_outputs(
            parent_dir=args.parent_dir,
            output_path=args.output_path,
            sigma_scale=args.sigma_scale,
            chunk_size=chunks,
            num_workers=args.num_workers,
            compression_level=args.compression_level,
            verbose=not args.quiet,
            num_parts=args.num_parts,
            global_part_id=args.part_id,
            patch_cache_mb=args.patch_cache_mb,
        )
        return 0
    except Exception as e:
        print(f"\n--- Blending Failed ---")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

def build_blend_and_finalize_parser():
    """Build the blend_and_finalize CLI parser (separate from main so it can be tested)."""
    parser = HyphenUnderscoreParser(
        description='Blend partial inference outputs and finalize (softmax + uint8) in a single pass.')
    parser.add_argument('parent_dir', type=str,
                        help='Directory containing the partial inference results (logits_part_X.zarr, coordinates_part_X.zarr)')
    parser.add_argument('output_path', type=str,
                        help='Path for the final output Zarr file (uint8, finalized).')
    # Blending args
    parser.add_argument('--sigma_scale', type=float, default=8.0,
                        help='Sigma scale for Gaussian map (patch_size / sigma_scale). Default: 8.0')
    parser.add_argument('--chunk_size', type=str, default=None,
                        help='Spatial chunk size (Z,Y,X) for output Zarr. Comma-separated.')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Number of worker processes. Default: CPU_COUNT // 2')
    parser.add_argument('--compression_level', type=int, default=1, choices=range(10),
                        help='Compression level (0-9, 0=none). Default: 1')
    parser.add_argument('--quiet', action='store_true',
                        help='Disable verbose progress messages.')
    parser.add_argument('--num_parts', type=int, default=1,
                        help='Number of parts to split the blending process into. Default: 1')
    parser.add_argument('--part_id', type=int, default=0,
                        help='Part ID for this process (0-indexed). Default: 0')
    parser.add_argument('--patch_cache_mb', type=int, default=DEFAULT_PATCH_CACHE_BYTES // (1024 * 1024),
                        help='Memory (MiB) each worker may use to reuse decoded patches across neighbouring '
                             'chunks, e.g. 256. 0 disables the cache; the output is the same. '
                             'Default: %(default)s')
    # Finalization args
    parser.add_argument('--mode', type=str, choices=['binary', 'multiclass'], default='binary',
                        help='Finalization mode. Default: binary')
    from vesuvius.models.run.finalize_outputs import add_threshold_arguments
    add_threshold_arguments(parser)
    return parser


def blend_and_finalize_main():
    """Entry point for vesuvius.blend_and_finalize — fused blend + finalize in one pass."""
    from vesuvius.models.run.finalize_outputs import resolve_threshold

    parser = build_blend_and_finalize_parser()
    args = parser.parse_args()

    if args.part_id < 0 or args.part_id >= args.num_parts:
        parser.error(f"Invalid part_id {args.part_id} for num_parts {args.num_parts}.")

    effective_threshold = resolve_threshold(parser, args)

    chunks = None
    if args.chunk_size:
        try:
            chunks = tuple(map(int, args.chunk_size.split(',')))
            if len(chunks) != 3:
                raise ValueError()
        except ValueError:
            parser.error("Invalid chunk_size format. Expected 3 comma-separated integers (Z,Y,X).")

    from vesuvius.models.run.finalize_outputs import FinalizeConfig
    finalize_config = FinalizeConfig(mode=args.mode, threshold=effective_threshold)

    try:
        merge_inference_outputs(
            parent_dir=args.parent_dir,
            output_path=args.output_path,
            sigma_scale=args.sigma_scale,
            chunk_size=chunks,
            num_workers=args.num_workers,
            compression_level=args.compression_level,
            verbose=not args.quiet,
            num_parts=args.num_parts,
            global_part_id=args.part_id,
            finalize_config=finalize_config,
            patch_cache_mb=args.patch_cache_mb,
        )
        return 0
    except Exception as e:
        print(f"\n--- Blend and Finalize Failed ---")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
