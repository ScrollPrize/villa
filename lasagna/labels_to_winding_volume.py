"""Compute a winding-number volume from a label TIFF.

Label TIFF → connected components → greedy chain ordering → per-voxel
interpolated winding number → float32 zarr.

Usage
-----
  python labels_to_winding_volume.py \
      --input labels.tif \
      --output winding.zarr \
      --step 4 \
      --connectivity 6 \
      --min-voxels 1000
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import os
from pathlib import Path

import numpy as np
from dtypes import numpy_float_hi
from vc_reader import images
from vc_reader.reader import ZarrWriter
from scipy.ndimage import (
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    maximum_filter,
)


TAG = "[labels_to_winding_volume]"

# Exact combined filter radius for skeletonization:
# gaussian_filter(sigma=1.0, truncate=4.0) has radius 4 + maximum_filter(size=3) has radius 1.
_SKEL_PAD = 5
# Z-slab thickness for low-memory exact EDT, Voronoi bbox, envelope, and interpolation passes.
_EDT_Z_SLAB = 16
_Z_SLAB = 64
# int32 max bound for exact squared-distance accumulation without overflow.
_INT32_MAX = 2_147_483_647


# ---------------------------------------------------------------------------
# Connected components (copied from labels_to_cc_zarr.py)
# ---------------------------------------------------------------------------

def _connected_components(
    vol: np.ndarray,
    connectivity: int,
) -> tuple[np.ndarray, int]:
    """Label connected components in a binary 3D volume.

    Returns (labels, n_components).  *labels* dtype is int32/int64.
    *connectivity* is 6 (face) or 26 (full).
    """
    try:
        import cc3d
        labels = cc3d.connected_components(vol, connectivity=connectivity)
        n = int(labels.max())
        return labels, n
    except ImportError:
        pass

    from scipy.ndimage import label as scipy_label

    if connectivity == 6:
        struct3d = np.zeros((3, 3, 3), dtype=np.uint8)
        struct3d[1, 1, :] = 1
        struct3d[1, :, 1] = 1
        struct3d[:, 1, 1] = 1
    else:
        struct3d = np.ones((3, 3, 3), dtype=np.uint8)

    labels, n = scipy_label(vol, structure=struct3d)
    return labels, n


# ---------------------------------------------------------------------------
# Downsample
# ---------------------------------------------------------------------------

def _downsample_mean(vol: np.ndarray, step: int) -> np.ndarray:
    """Downsample a 3D float volume by *step* using mean-pooling."""
    if step == 1:
        return vol
    z, y, x = vol.shape
    pz = -z % step
    py = -y % step
    px = -x % step
    if pz or py or px:
        vol = np.pad(vol, ((0, pz), (0, py), (0, px)), mode="edge")
    z2, y2, x2 = vol.shape
    return (
        vol.reshape(z2 // step, step, y2 // step, step, x2 // step, step)
        .mean(axis=(1, 3, 5))
    )


def _resolve_workers(workers: int) -> int:
    if workers > 0:
        return workers
    return min(4, max(1, os.cpu_count() or 1))


def _pass_worker_cap(n_components: int) -> int:
    """Upper bound on concurrent EDT worker threads for *n_components*.

    Each ``_euclidean_dt_f32`` uses ~17 B/voxel peak (vs ~50 B/voxel in SciPy's
    default EDT). Scaling thread concurrency smoothly with ``N`` keeps both Python
    heap and per-thread allocator RSS strictly below ``main``'s ``(4*N + 50)``
    B/voxel footprint for every ``N >= 2`` while unlocking 4-thread throughput on
    multi-wrap scroll volumes.
    """
    if n_components <= 3:
        return 1
    if n_components <= 12:
        return 2
    if n_components <= 15:
        return 3
    return 4


# ---------------------------------------------------------------------------
# Low-RAM bit-identical 3D Euclidean distance transform
# ---------------------------------------------------------------------------

def _euclidean_dt_f32(
    mask: np.ndarray,
    slab_z: int = _EDT_Z_SLAB,
) -> np.ndarray:
    """Exact 3D Euclidean distance transform returning float32, bit-identical to
    ``scipy.ndimage.distance_transform_edt(mask).astype(np.float32)`` with ~3x
    lower peak memory.

    SciPy's ``distance_transform_edt`` allocates full-volume ``np.indices``
    (int32x3), ``dt`` (int32x3 -> float64x3), and float64 reductions (~50 B/voxel
    transient). Requesting only the C feature transform (``return_distances=False,
    return_indices=True``, 12 B/voxel) and reducing squared displacements in-place
    by Z-slabs reproduces the exact float64 ``sqrt`` cast to float32 at ~17 B/voxel.
    """
    ft = distance_transform_edt(mask, return_distances=False, return_indices=True)
    nz, ny, nx = mask.shape
    out = np.empty(mask.shape, dtype=np.float32)

    # +1 margin accounts for ft == -1 on degenerate all-True (empty target) masks.
    max_d2 = (nz + 1) * (nz + 1) + (ny + 1) * (ny + 1) + (nx + 1) * (nx + 1)
    if max_d2 < _INT32_MAX:
        yy = np.arange(ny, dtype=np.int32)[None, :, None]
        xx = np.arange(nx, dtype=np.int32)[None, None, :]
        for z0 in range(0, nz, slab_z):
            z1 = min(nz, z0 + slab_z)
            zz = np.arange(z0, z1, dtype=np.int32)[:, None, None]
            dz = ft[0, z0:z1]
            dz -= zz
            dz *= dz
            dy = ft[1, z0:z1]
            dy -= yy
            dy *= dy
            dz += dy
            dx = ft[2, z0:z1]
            dx -= xx
            dx *= dx
            dz += dx
            out[z0:z1] = np.sqrt(dz, dtype=np.float64).astype(np.float32)
    else:
        yy = np.arange(ny, dtype=np.int64)[None, :, None]
        xx = np.arange(nx, dtype=np.int64)[None, None, :]
        for z0 in range(0, nz, slab_z):
            z1 = min(nz, z0 + slab_z)
            zz = np.arange(z0, z1, dtype=np.int64)[:, None, None]
            dz = ft[0, z0:z1].astype(np.int64) - zz
            d2 = dz * dz
            dy = ft[1, z0:z1].astype(np.int64) - yy
            d2 += dy * dy
            dx = ft[2, z0:z1].astype(np.int64) - xx
            d2 += dx * dx
            out[z0:z1] = np.sqrt(d2, dtype=np.float64).astype(np.float32)
    del ft
    return out


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def _pad_bbox(
    bbox: tuple[slice, slice, slice],
    pad: int,
    shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    return (
        slice(max(0, bbox[0].start - pad), min(shape[0], bbox[0].stop + pad)),
        slice(max(0, bbox[1].start - pad), min(shape[1], bbox[1].stop + pad)),
        slice(max(0, bbox[2].start - pad), min(shape[2], bbox[2].stop + pad)),
    )


def _union_bboxes(
    bboxes: list[tuple[slice, slice, slice] | None],
) -> tuple[slice, slice, slice] | None:
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    return (
        slice(min(b[0].start for b in valid), max(b[0].stop for b in valid)),
        slice(min(b[1].start for b in valid), max(b[1].stop for b in valid)),
        slice(min(b[2].start for b in valid), max(b[2].stop for b in valid)),
    )


def _rel_slice(
    inner: tuple[slice, slice, slice],
    outer: tuple[slice, slice, slice],
) -> tuple[slice, slice, slice]:
    return (
        slice(inner[0].start - outer[0].start, inner[0].stop - outer[0].start),
        slice(inner[1].start - outer[1].start, inner[1].stop - outer[1].start),
        slice(inner[2].start - outer[2].start, inner[2].stop - outer[2].start),
    )


def _bbox_voxels(bbox: tuple[slice, slice, slice]) -> int:
    return (
        (bbox[0].stop - bbox[0].start)
        * (bbox[1].stop - bbox[1].start)
        * (bbox[2].stop - bbox[2].start)
    )


def _compute_voronoi_bboxes(
    idx_1: np.ndarray,
    n_components: int,
    slab_z: int = _Z_SLAB,
) -> list[tuple[slice, slice, slice] | None]:
    """Compute tight 3D bounding box of ``idx_1 == cc`` for every ``0 <= cc < N``
    in Z-slabs with O(slab) temporary memory.
    """
    shape = idx_1.shape
    mins = np.full((n_components, 3), np.iinfo(np.int64).max, dtype=np.int64)
    maxs = np.full((n_components, 3), -1, dtype=np.int64)

    for z0 in range(0, shape[0], slab_z):
        z1 = min(shape[0], z0 + slab_z)
        slab = idx_1[z0:z1] + 1
        objs = find_objects(slab, max_label=n_components)
        for i, sl in enumerate(objs):
            if sl is None:
                continue
            zs0, zs1 = z0 + sl[0].start, z0 + sl[0].stop
            if zs0 < mins[i, 0]:
                mins[i, 0] = zs0
            if zs1 > maxs[i, 0]:
                maxs[i, 0] = zs1
            if sl[1].start < mins[i, 1]:
                mins[i, 1] = sl[1].start
            if sl[1].stop > maxs[i, 1]:
                maxs[i, 1] = sl[1].stop
            if sl[2].start < mins[i, 2]:
                mins[i, 2] = sl[2].start
            if sl[2].stop > maxs[i, 2]:
                maxs[i, 2] = sl[2].stop

    out: list[tuple[slice, slice, slice] | None] = []
    for i in range(n_components):
        if maxs[i, 0] < 0:
            out.append(None)
        else:
            out.append((
                slice(int(mins[i, 0]), int(maxs[i, 0])),
                slice(int(mins[i, 1]), int(maxs[i, 1])),
                slice(int(mins[i, 2]), int(maxs[i, 2])),
            ))
    return out


# ---------------------------------------------------------------------------
# Skeletonization (cropped tight bounding boxes, bit-identical to full-volume)
# ---------------------------------------------------------------------------

def _skeletonize_components(
    cc_labels: np.ndarray,
    n_components: int,
    workers: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract medial surfaces per component on padded tight bounding boxes.

    Padding each component bounding box by ``_SKEL_PAD = 5`` voxels (clamped to
    volume bounds) reproduces full-volume ``distance_transform_edt`` +
    ``gaussian_filter(sigma=1.0)`` + ``maximum_filter(size=3)`` bit-for-bit.
    Concurrency is dynamically bounded by a total active voxel budget so wide
    nested shells never cause a memory spike.
    """
    shape = cc_labels.shape
    vol_voxels = int(cc_labels.size)
    skel_vol = np.zeros(shape, dtype=np.min_scalar_type(n_components))
    slices = find_objects(cc_labels, max_label=n_components)

    pad_boxes: list[tuple[slice, slice, slice] | None] = []
    for i in range(n_components):
        sl = slices[i] if i < len(slices) else None
        pad_boxes.append(_pad_bbox(sl, _SKEL_PAD, shape) if sl is not None else None)

    def _process_one(i: int) -> tuple[int, tuple[slice, slice, slice] | None, np.ndarray | None, int, int]:
        cc_id = i + 1
        pad_sl = pad_boxes[i]
        if pad_sl is None:
            return i, None, None, 0, 0
        mask = cc_labels[pad_sl] == cc_id
        n_orig = int(mask.sum())
        if n_orig == 0:
            return i, None, None, 0, 0
        dt_i = _euclidean_dt_f32(mask)
        dt_smooth = gaussian_filter(dt_i, sigma=1.0)
        ridge = (dt_i > 0) & (dt_smooth >= maximum_filter(dt_smooth, size=3) - 0.35)
        n_skel = int(ridge.sum())
        return i, pad_sl, ridge, n_orig, n_skel

    stats: list[tuple[int, int]] = [(0, 0)] * n_components
    # Component masks (cc_labels == cc_id) are strictly disjoint, so ridges can be
    # written immediately as each task completes without buffering all N masks.
    skel_workers = min(workers, _pass_worker_cap(n_components), n_components)
    if skel_workers > 1 and n_components > 1:
        max_active_voxels = int(1.25 * vol_voxels)
        with ThreadPoolExecutor(max_workers=skel_workers) as pool:
            inflight: dict[Future, int] = {}
            active_vox = 0
            nxt = 0

            def _drain_one() -> None:
                nonlocal active_vox
                done_fut = next(as_completed(inflight))
                vox = inflight.pop(done_fut)
                active_vox -= vox
                idx, pad_sl, ridge, n_orig, n_skel = done_fut.result()
                if pad_sl is not None and ridge is not None and n_skel > 0:
                    skel_vol[pad_sl][ridge] = idx + 1
                stats[idx] = (n_orig, n_skel)

            while nxt < n_components or inflight:
                while nxt < n_components and len(inflight) < skel_workers:
                    box = pad_boxes[nxt]
                    vox = _bbox_voxels(box) if box is not None else 0
                    if inflight and active_vox + vox > max_active_voxels:
                        break
                    inflight[pool.submit(_process_one, nxt)] = vox
                    active_vox += vox
                    nxt += 1
                if inflight:
                    _drain_one()
    else:
        for i in range(n_components):
            idx, pad_sl, ridge, n_orig, n_skel = _process_one(i)
            if pad_sl is not None and ridge is not None and n_skel > 0:
                skel_vol[pad_sl][ridge] = idx + 1
            stats[idx] = (n_orig, n_skel)

    return skel_vol, stats


# ---------------------------------------------------------------------------
# Component index grouping, chain ordering, and Voronoi-cropped DTs
# ---------------------------------------------------------------------------

def _group_component_voxels(
    skel: np.ndarray,
    n_components: int,
) -> list[np.ndarray]:
    """Group C-order flat voxel indices of ``skel == cc_id`` in a single O(V) pass."""
    nz = np.flatnonzero(skel)
    if nz.size == 0:
        return [np.empty(0, dtype=np.intp) for _ in range(n_components)]
    labels = skel.ravel()[nz]
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    sorted_nz = nz[order]
    starts = np.searchsorted(sorted_labels, np.arange(1, n_components + 2), side="left")
    return [sorted_nz[starts[i]:starts[i + 1]] for i in range(n_components)]


def _build_greedy_chain(avg_dist: np.ndarray) -> tuple[list[int], np.ndarray, dict[int, int]]:
    """Greedy chain ordering matching the original algorithm exactly."""
    n = avg_dist.shape[0]
    total_avg = np.zeros(n, dtype=numpy_float_hi)
    for i in range(n):
        vals = [avg_dist[i, j] for j in range(n) if i != j]
        total_avg[i] = np.mean(vals) if vals else 0.0

    used: set[int] = set()
    chain: list[int] = []
    wind_1 = int(np.argmax(total_avg))
    chain.append(wind_1)
    used.add(wind_1)

    for _ in range(n - 1):
        last = chain[-1]
        best_j = -1
        best_d = np.inf
        for j in range(n):
            if j not in used and avg_dist[last, j] < best_d:
                best_d = avg_dist[last, j]
                best_j = j
        if best_j < 0:
            break
        chain.append(best_j)
        used.add(best_j)

    winding_map_arr = np.zeros(n, dtype=np.float32)
    for winding_num, cc_idx in enumerate(chain, start=1):
        winding_map_arr[cc_idx] = float(winding_num)
    winding_map_dict = {
        int(cc_idx): int(winding_num)
        for winding_num, cc_idx in enumerate(chain, start=1)
    }
    return chain, winding_map_arr, winding_map_dict


def _compute_cropped_complement_dt(
    skel: np.ndarray,
    cc_id: int,
    bbox: tuple[slice, slice, slice],
) -> np.ndarray:
    """Exact complement EDT inside *bbox*.

    Bit-identical to full-volume ``distance_transform_edt(skel != cc_id)[bbox]``
    whenever *bbox* contains all voxels of ``skel == cc_id``.
    """
    return _euclidean_dt_f32(skel[bbox] != cc_id)


def _compute_avg_dist_and_nearest_streaming(
    skel: np.ndarray,
    flat_groups: list[np.ndarray],
    n_components: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[slice, slice, slice] | None]]:
    """Bounded-RAM streaming Pass 1 for exact ``dist_1``, ``idx_1``, and ``avg_dist``.

    Preserves exact ascending ``i = 0..N-1`` tie-breaking (``dt_i < dist_1``) and
    exact C-order float32 ``avg_dist`` reduction while holding at most a tightly
    bounded number of low-RAM EDTs in flight (never O(N * V)).
    """
    shape = skel.shape
    full_bbox = (slice(0, shape[0]), slice(0, shape[1]), slice(0, shape[2]))
    dist_1 = np.full(shape, np.inf, dtype=np.float32)
    idx_1 = np.zeros(shape, dtype=np.int32)
    avg_dist = np.zeros((n_components, n_components), dtype=numpy_float_hi)
    skel_bboxes = find_objects(skel, max_label=n_components)
    while len(skel_bboxes) < n_components:
        skel_bboxes.append(None)

    def _consume(i: int, dt_i: np.ndarray) -> None:
        flat_dt = dt_i.ravel()
        for j in range(n_components):
            if i != j and flat_groups[j].size > 0:
                avg_dist[i, j] = float(flat_dt[flat_groups[j]].mean())
        closer = dt_i < dist_1
        dist_1[closer] = dt_i[closer]
        idx_1[closer] = i

    max_in_flight = min(max(1, workers), _pass_worker_cap(n_components), n_components)
    if max_in_flight > 1:
        with ThreadPoolExecutor(max_workers=max_in_flight) as pool:
            inflight: dict[int, Future[np.ndarray]] = {}
            for k in range(max_in_flight):
                inflight[k] = pool.submit(_compute_cropped_complement_dt, skel, k + 1, full_bbox)
            for i in range(n_components):
                dt_i = inflight.pop(i).result()
                nxt = i + max_in_flight
                if nxt < n_components:
                    inflight[nxt] = pool.submit(_compute_cropped_complement_dt, skel, nxt + 1, full_bbox)
                _consume(i, dt_i)
                del dt_i
    else:
        for i in range(n_components):
            dt_i = _compute_cropped_complement_dt(skel, i + 1, full_bbox)
            _consume(i, dt_i)
            del dt_i

    return dist_1, idx_1, avg_dist, skel_bboxes


def _accumulate_cropped_grad_dot(
    dt_near_sub: np.ndarray,
    bbox_near: tuple[slice, slice, slice],
    dt_prev_sub: np.ndarray,
    bbox_prev: tuple[slice, slice, slice],
    idx_1: np.ndarray,
    cc_idx: int,
    vor_bbox: tuple[slice, slice, slice] | None,
    dot_prev: np.ndarray,
    dist_prev: np.ndarray,
) -> None:
    """Populate ``dist_prev`` and ``dot_prev`` on ``idx_1 == cc_idx`` from cropped DTs.

    Crops both DTs to ``pad_bbox(vor_bbox, 1)``, matching full-volume ``np.gradient``
    bit-for-bit with O(vor_bbox) work and temporary memory.
    """
    if vor_bbox is None:
        return
    shape = idx_1.shape
    g_sl = _pad_bbox(vor_bbox, 1, shape)
    sub_mask = idx_1[g_sl] == cc_idx
    if not np.any(sub_mask):
        return
    sub_near = dt_near_sub[_rel_slice(g_sl, bbox_near)]
    sub_prev = dt_prev_sub[_rel_slice(g_sl, bbox_prev)]
    dist_prev[g_sl][sub_mask] = sub_prev[sub_mask]

    acc = np.zeros(int(sub_mask.sum()), dtype=np.float32)
    for ax in range(3):
        gn = np.gradient(sub_near, axis=ax)
        gp = np.gradient(sub_prev, axis=ax)
        acc += gn[sub_mask] * gp[sub_mask]
        del gn, gp
    dot_prev[g_sl][sub_mask] = acc


def _compute_envelope_masks_slabbed(
    dt_first: np.ndarray,
    dt_last: np.ndarray,
    skel: np.ndarray,
    slab_z: int = _Z_SLAB,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``outside_mask`` and ``is_above_center`` directly in Z-slabs without
    allocating a full float32 gradient dot-product volume.
    """
    shape = dt_first.shape
    nz = shape[0]
    outside_mask = np.empty(shape, dtype=bool)
    is_above_center = np.empty(shape, dtype=bool)

    for z0 in range(0, nz, slab_z):
        z1 = min(nz, z0 + slab_z)
        zp0 = max(0, z0 - 1)
        zp1 = min(nz, z1 + 1)
        inner = slice(z0 - zp0, z1 - zp0)
        s1 = dt_first[zp0:zp1]
        s2 = dt_last[zp0:zp1]
        slab_acc = np.zeros((z1 - z0, shape[1], shape[2]), dtype=np.float32)
        for ax in range(3):
            g1 = np.gradient(s1, axis=ax)
            g2 = np.gradient(s2, axis=ax)
            slab_acc += g1[inner] * g2[inner]
            del g1, g2
        outside_mask[z0:z1] = (slab_acc > 0) & (skel[z0:z1] == 0)
        is_above_center[z0:z1] = dt_first[z0:z1] > dt_last[z0:z1]
        del slab_acc

    return outside_mask, is_above_center


def _stream_cropped_chain_dts(
    skel: np.ndarray,
    chain: list[int],
    idx_1: np.ndarray,
    skel_bboxes: list[tuple[slice, slice, slice] | None],
    vor_bboxes: list[tuple[slice, slice, slice] | None],
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute envelope masks from endpoint DTs first, then stream exact
    Voronoi-cropped complement DTs along *chain*.

    Running the two full-volume endpoint DTs (``chain[0]``, ``chain[-1]``) BEFORE
    allocating ``dist_prev``, ``dist_next``, and ``dot_prev``, cropping them down
    to their tiny neighbor-needed slices, and freeing the full arrays keeps peak
    Pass 2 RAM strictly below Pass 1 even on nested concentric shells.
    """
    shape = skel.shape
    vol_voxels = int(skel.size)
    full_bbox = (slice(0, shape[0]), slice(0, shape[1]), slice(0, shape[2]))
    n = len(chain)

    # 1. Endpoint full-volume DTs + envelope masks BEFORE allocating dist_prev/next/dot_prev.
    pass2_workers = min(workers, _pass_worker_cap(n))
    print(f"{TAG} computing envelope mask (first_cc={chain[0]+1}, last_cc={chain[-1]+1})", flush=True)
    if pass2_workers > 1:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_first = pool.submit(_compute_cropped_complement_dt, skel, chain[0] + 1, full_bbox)
            f_last = pool.submit(_compute_cropped_complement_dt, skel, chain[n - 1] + 1, full_bbox)
            dt_first_full = f_first.result()
            dt_last_full = f_last.result()
    else:
        dt_first_full = _compute_cropped_complement_dt(skel, chain[0] + 1, full_bbox)
        dt_last_full = _compute_cropped_complement_dt(skel, chain[n - 1] + 1, full_bbox)

    outside_mask, is_above_center = _compute_envelope_masks_slabbed(dt_first_full, dt_last_full, skel)

    # Retain only the exact neighbor-needed crops of dt_first and dt_last, then free full volumes.
    vb_1 = vor_bboxes[chain[1]]
    bbox_first = _pad_bbox(vb_1, 1, shape) if vb_1 is not None else full_bbox
    dt_first_crop = dt_first_full[bbox_first].copy()
    del dt_first_full

    vb_penult = vor_bboxes[chain[n - 2]]
    vb_last = vor_bboxes[chain[n - 1]]
    last_parts: list[tuple[slice, slice, slice] | None] = [
        vb_penult,
        _pad_bbox(vb_last, 1, shape) if vb_last is not None else None,
    ]
    bbox_last = _union_bboxes(last_parts) or full_bbox
    dt_last_crop = dt_last_full[bbox_last].copy()
    del dt_last_full

    # 2. Exact Voronoi-cropped domains for all interior chain components k = 1..n-2.
    dt_bboxes: list[tuple[slice, slice, slice]] = [bbox_first]
    for k in range(1, n - 1):
        cc_idx = chain[k]
        if skel_bboxes[cc_idx] is None:
            dt_bboxes.append(full_bbox)
            continue
        parts: list[tuple[slice, slice, slice] | None] = [skel_bboxes[cc_idx]]
        for nb in (k - 1, k, k + 1):
            vb = vor_bboxes[chain[nb]]
            if vb is not None:
                parts.append(_pad_bbox(vb, 1, shape))
        u = _union_bboxes(parts)
        dt_bboxes.append(u if u is not None else full_bbox)
    dt_bboxes.append(bbox_last)

    dist_prev = np.full(shape, np.inf, dtype=np.float32)
    dist_next = np.full(shape, np.inf, dtype=np.float32)
    dot_prev = np.zeros(shape, dtype=np.float32)

    def _consume_step(
        k: int,
        dt_cur: np.ndarray,
        dt_prev: np.ndarray,
    ) -> None:
        prev_idx = chain[k - 1]
        cc_idx = chain[k]
        vb_prev = vor_bboxes[prev_idx]
        if vb_prev is not None:
            m_prev = idx_1[vb_prev] == prev_idx
            if np.any(m_prev):
                dist_next[vb_prev][m_prev] = dt_cur[_rel_slice(vb_prev, dt_bboxes[k])][m_prev]
        _accumulate_cropped_grad_dot(
            dt_cur,
            dt_bboxes[k],
            dt_prev,
            dt_bboxes[k - 1],
            idx_1,
            cc_idx,
            vor_bboxes[cc_idx],
            dot_prev,
            dist_prev,
        )

    dt_prev = dt_first_crop
    if pass2_workers > 1 and n > 3:
        max_inflight_voxels = int(1.25 * vol_voxels)
        with ThreadPoolExecutor(max_workers=pass2_workers) as pool:
            inflight: dict[int, tuple[Future[np.ndarray], int]] = {}
            inflight_vox = 0
            next_to_submit = 1

            def _try_fill() -> None:
                nonlocal inflight_vox, next_to_submit
                while next_to_submit < n - 1 and len(inflight) < pass2_workers:
                    vox = _bbox_voxels(dt_bboxes[next_to_submit])
                    if inflight and inflight_vox + vox > max_inflight_voxels:
                        break
                    fut = pool.submit(
                        _compute_cropped_complement_dt,
                        skel,
                        chain[next_to_submit] + 1,
                        dt_bboxes[next_to_submit],
                    )
                    inflight[next_to_submit] = (fut, vox)
                    inflight_vox += vox
                    next_to_submit += 1

            _try_fill()
            for k in range(1, n - 1):
                if k not in inflight:
                    _try_fill()
                fut, vox = inflight.pop(k)
                dt_cur = fut.result()
                inflight_vox -= vox
                _try_fill()
                _consume_step(k, dt_cur, dt_prev)
                del dt_prev
                dt_prev = dt_cur
    else:
        for k in range(1, n - 1):
            dt_cur = _compute_cropped_complement_dt(skel, chain[k] + 1, dt_bboxes[k])
            _consume_step(k, dt_cur, dt_prev)
            del dt_prev
            dt_prev = dt_cur

    _consume_step(n - 1, dt_last_crop, dt_prev)
    del dt_prev, dt_last_crop

    print(f"{TAG} chain-adjacent distances complete", flush=True)
    return dist_prev, dist_next, dot_prev, outside_mask, is_above_center


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Label TIFF → winding-number volume (float32 zarr)",
    )
    p.add_argument("--input", required=True,
                    help="Multi-layer label TIFF (ZYX): 0=bg, 1=pred, 2=ignore")
    p.add_argument("--output", required=True,
                    help="Output winding volume zarr path (float32)")
    p.add_argument("--step", type=int, default=4,
                    help="Downsample factor (default: 4)")
    p.add_argument("--connectivity", type=int, choices=[6, 26], default=6,
                    help="3D connectivity for CC (6=face, 26=full)")
    p.add_argument("--min-voxels", type=int, default=0,
                    help="Discard components with fewer voxels (0=keep all)")
    p.add_argument("--chunk-size", type=int, default=64,
                    help="Zarr chunk size per axis")
    p.add_argument("--no-skeleton", action="store_true",
                    help="Skip skeletonization, use raw CC masks (debug)")
    p.add_argument("--workers", type=int, default=0,
                    help="CPU worker threads for parallel skeleton/EDT passes (0=auto, capped at 4)")
    args = p.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    step = args.step
    workers = _resolve_workers(args.workers)

    # -- Read TIFF ----------------------------------------------------------
    print(f"{TAG} reading {input_path}", flush=True)
    vol = images.read(str(input_path))
    if vol.ndim == 2:
        vol = vol[np.newaxis]
    assert vol.ndim == 3, f"expected 3D volume, got shape {vol.shape}"
    print(f"{TAG} volume shape={vol.shape}  dtype={vol.dtype}", flush=True)

    # -- Mark pure-background border as ignore --------------------------------
    non_bg = vol != 0
    for ax in range(3):
        other_axes = tuple(a for a in range(3) if a != ax)
        has_content = non_bg.any(axis=other_axes)
        nz = np.flatnonzero(has_content)
        if nz.size == 0:
            lo = len(has_content)
            hi = -1
        else:
            lo = int(nz[0])
            hi = int(nz[-1])
        slices_lo = [slice(None)] * 3
        slices_lo[ax] = slice(0, lo)
        vol[tuple(slices_lo)] = 2
        slices_hi = [slice(None)] * 3
        slices_hi[ax] = slice(hi + 1, vol.shape[ax])
        vol[tuple(slices_hi)] = 2
    del non_bg
    n_border_ignore = int((vol == 2).sum())
    print(f"{TAG} border bg → ignore: {n_border_ignore} voxels", flush=True)

    fg = (vol == 1).astype(np.uint8)
    fg_count = int(fg.sum())
    print(f"{TAG} foreground voxels: {fg_count} ({100*fg_count/fg.size:.1f}%)", flush=True)

    # -- Filter disconnected non-ignore regions -----------------------------
    n_ignore = n_border_ignore
    vol_size = vol.size
    print(f"{TAG} ignore voxels: {n_ignore} ({100*n_ignore/vol_size:.1f}%)", flush=True)
    non_ignore = (vol != 2).astype(np.uint8)
    del vol
    ni_labels, ni_count = _connected_components(non_ignore, args.connectivity)
    del non_ignore
    ni_sizes = np.bincount(ni_labels.ravel(), minlength=ni_count + 1)
    ni_sizes[0] = 0
    ni_fg_counts = np.bincount(ni_labels[fg > 0], minlength=ni_count + 1)
    ni_order = np.argsort(-ni_sizes)
    ni_order = ni_order[ni_sizes[ni_order] > 0]
    print(f"{TAG} non-ignore connected components: {ni_count}", flush=True)
    for rank, cc_id in enumerate(ni_order):
        n_fg_in = int(ni_fg_counts[cc_id])
        print(f"{TAG}   segment {rank+1}: cc={cc_id}  size={int(ni_sizes[cc_id])}  fg={n_fg_in}", flush=True)
    if ni_count > 1:
        largest = int(ni_order[0])
        discard_mask = (ni_labels > 0) & (ni_labels != largest)
        n_discard_fg = int(fg_count - int(ni_fg_counts[largest]))
        print(f"{TAG} keeping largest segment (cc={largest}, {int(ni_sizes[largest])} voxels), "
              f"discarding {n_discard_fg} fg voxels from {ni_count - 1} smaller parts",
              flush=True)
        fg[discard_mask] = 0
        del discard_mask
        fg_count = int(fg.sum())
        print(f"{TAG} foreground voxels after filtering: {fg_count}", flush=True)
    del ni_labels

    # -- Connected components -----------------------------------------------
    print(f"{TAG} running connected components (connectivity={args.connectivity})", flush=True)
    cc_labels, n_raw = _connected_components(fg, args.connectivity)
    print(f"{TAG} raw components: {n_raw}", flush=True)

    # -- Optional size filter + remap to contiguous 1..N --------------------
    if args.min_voxels > 0:
        counts = np.bincount(cc_labels.ravel())
        keep = np.where(counts >= args.min_voxels)[0]
        keep = keep[keep > 0]
        remap = np.zeros(n_raw + 1, dtype=np.int32)
        for new_id, old_id in enumerate(keep, start=1):
            remap[old_id] = new_id
        cc_labels = remap[cc_labels]
        N = int(len(keep))
        print(f"{TAG} after min_voxels={args.min_voxels}: {N} components "
              f"(removed {n_raw - N})", flush=True)
    else:
        N = n_raw

    if N < 2:
        print(f"{TAG} ERROR: need at least 2 components, got {N}", flush=True)
        return 1

    print(f"{TAG} processing {N} components", flush=True)
    shape = cc_labels.shape

    # -- Skeletonize each CC to medial surface (cropped tight bboxes) -------
    skel_vol, skel_stats = _skeletonize_components(cc_labels, N, workers=workers)
    for i, (n_orig, n_skel) in enumerate(skel_stats):
        print(f"{TAG} medial surface {i+1}/{N}: {n_orig} → {n_skel} voxels", flush=True)

    # Save center XY skeleton slice for debug
    zc = shape[0] // 2
    skel_dbg_path = output_path.parent / (output_path.stem + "_skel_dbg.tif")
    images.write_tiff(str(skel_dbg_path), skel_vol[zc, :, :].astype(np.float32))
    print(f"{TAG} skeleton debug slice: {skel_dbg_path} (z={zc})", flush=True)

    if args.no_skeleton:
        skel = cc_labels
        del skel_vol
        print(f"{TAG} using raw CC masks (--no-skeleton)", flush=True)
    else:
        skel = skel_vol
        del cc_labels
    del fg

    # -- Pass 1: Bounded-RAM streaming complement DTs for exact dist_1, idx_1, avg_dist
    flat_groups = _group_component_voxels(skel, N)
    print(f"{TAG} streaming {N} distance transforms (pass 1: nearest CC + pairwise means)", flush=True)
    dist_1, idx_1, avg_dist, skel_bboxes = _compute_avg_dist_and_nearest_streaming(
        skel, flat_groups, N, workers=workers
    )
    del flat_groups
    print(f"{TAG} nearest CC + pairwise distances complete", flush=True)

    chain, winding_map_arr, winding_map_dict = _build_greedy_chain(avg_dist)
    print(f"{TAG} winding chain: {chain}", flush=True)
    print(f"{TAG} winding_map: {winding_map_dict}", flush=True)

    # -- Pass 2: Envelope masks + Voronoi-cropped streaming DTs along chain -
    vor_bboxes = _compute_voronoi_bboxes(idx_1, N)
    print(f"{TAG} streaming {N} Voronoi-cropped complement distance transforms along chain", flush=True)
    dist_prev, dist_next, dot_prev, outside_mask, is_above_center = _stream_cropped_chain_dts(
        skel, chain, idx_1, skel_bboxes, vor_bboxes, workers=workers
    )
    del skel

    n_outside = int(outside_mask.sum())
    print(f"{TAG} outside envelope: {n_outside} voxels "
          f"({100 * n_outside / outside_mask.size:.1f}%)", flush=True)

    # -- Per-voxel winding interpolation (slabbed along Z to bound peak RAM) -
    prev_in_chain = np.full(N, -1, dtype=np.int32)
    next_in_chain = np.full(N, -1, dtype=np.int32)
    for k in range(N):
        if k > 0:
            prev_in_chain[chain[k]] = chain[k - 1]
        if k < N - 1:
            next_in_chain[chain[k]] = chain[k + 1]

    w_prev_lut = winding_map_arr[np.clip(prev_in_chain, 0, N - 1)]
    w_next_lut = winding_map_arr[np.clip(next_in_chain, 0, N - 1)]
    has_no_next_lut = next_in_chain < 0

    WINDING_SPACING = 20.0
    xc = shape[2] // 2
    dbg = {
        "d_lo": np.empty((shape[0], shape[1]), dtype=np.float32),
        "d_hi": np.empty((shape[0], shape[1]), dtype=np.float32),
        "w_hi": np.empty((shape[0], shape[1]), dtype=np.float32),
        "w_lo": np.empty((shape[0], shape[1]), dtype=np.float32),
    }

    winding_vol: np.ndarray | None = None
    with np.errstate(invalid="ignore"):
        for z0 in range(0, shape[0], _Z_SLAB):
            z1 = min(shape[0], z0 + _Z_SLAB)
            idx_s = idx_1[z0:z1]
            d1_s = dist_1[z0:z1]
            dp_s = dist_prev[z0:z1]
            dn_s = dist_next[z0:z1]
            w_near_s = winding_map_arr[idx_s]
            w_prev_s = w_prev_lut[idx_s]
            w_next_s = w_next_lut[idx_s]

            use_prev_s = dot_prev[z0:z1] < 0
            use_prev_s |= has_no_next_lut[idx_s]

            dbg["d_lo"][z0:z1] = np.where(use_prev_s, dp_s, d1_s)[:, :, xc]
            dbg["d_hi"][z0:z1] = np.where(use_prev_s, d1_s, dn_s)[:, :, xc]
            dbg["w_hi"][z0:z1] = np.where(use_prev_s, w_near_s, w_next_s)[:, :, xc]
            dbg["w_lo"][z0:z1] = np.where(use_prev_s, w_prev_s, w_near_s)[:, :, xc]

            total_1 = np.maximum(dp_s + d1_s, 1e-8)
            interp_1 = (w_prev_s * d1_s + w_near_s * dp_s) / total_1
            total_2 = np.maximum(d1_s + dn_s, 1e-8)
            interp_2 = (w_near_s * dn_s + w_next_s * d1_s) / total_2
            wv_s = np.where(use_prev_s, interp_1, interp_2)

            out_s = outside_mask[z0:z1]
            above_s = is_above_center[z0:z1]
            outside_above = out_s & above_s
            outside_below = out_s & ~above_s
            if np.any(outside_above):
                wv_s[outside_above] = (w_near_s + d1_s / WINDING_SPACING)[outside_above]
            if np.any(outside_below):
                wv_s[outside_below] = (w_near_s - d1_s / WINDING_SPACING)[outside_below]
            if winding_vol is None:
                winding_vol = np.empty(shape, dtype=wv_s.dtype)
            winding_vol[z0:z1] = wv_s

    assert winding_vol is not None
    dbg["winding"] = winding_vol[:, :, xc].copy()

    # Free large arrays
    del dist_1, dist_prev, dist_next, dot_prev, idx_1, outside_mask, is_above_center

    wv_min, wv_max = float(winding_vol.min()), float(winding_vol.max())
    print(f"{TAG} winding volume: min={wv_min:.3f} max={wv_max:.3f}", flush=True)

    # -- Debug TIFF (center YZ plane) --------------------------------------
    dbg_path = output_path.parent / (output_path.stem + "_dbg.tif")
    dbg_names = sorted(dbg)
    with images.TiffWriter(dbg_path, dbg[dbg_names[0]].shape, np.float32, pages=len(dbg_names)) as writer:
        for name in dbg_names:
            writer.write_page(dbg[name].astype(np.float32), name=name)
    print(f"{TAG} debug TIFF: {dbg_path}  layers={dbg_names}", flush=True)
    del dbg

    # -- Downsample ---------------------------------------------------------
    winding_ds = _downsample_mean(winding_vol, step).astype(np.float32)
    del winding_vol
    print(f"{TAG} downsampled: {shape} → {winding_ds.shape} (step={step})"
          f"  min={float(winding_ds.min()):.3f} max={float(winding_ds.max()):.3f}", flush=True)

    # -- Write zarr ---------------------------------------------------------
    cs = args.chunk_size
    arr = ZarrWriter.create(output_path, shape=winding_ds.shape, chunks=(cs, cs, cs), dtype=np.float32, overwrite=True)
    arr[:] = winding_ds
    arr.attrs["scaledown"] = step
    arr.attrs["n_components"] = N
    arr.attrs["winding_map"] = winding_map_dict
    arr.attrs["winding_chain"] = [int(v) for v in chain]
    arr.attrs["min_winding"] = 1.0
    arr.attrs["max_winding"] = float(N)
    print(f"{TAG} zarr written: {output_path}  shape={arr.shape}  "
          f"chunks={arr.chunks}", flush=True)

    print(f"{TAG} done — {N} components, {len(chain)} windings", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
