"""Whole-object DT target determination.

The DT losses (patch, unattached-pcl strip, track) pull every sampled point towards a
single integer-winding target per object. Historically that target was
round(median(this step's sampled strip) / dr): recomputed from a small fresh sample
every step, so an object sitting roughly halfway between two windings flip-flops its
target across the rounding boundary from step to step -- a symmetric tug-of-war that
can freeze the fit with the object stuck between windings (unless neighbouring DT
constraints happen to break the tie).

This module instead determines each object's target winding from a sparse, no-grad
sample of the WHOLE object.  Normally its median is snapped to the nearest winding. If
a majority of its points are genuinely away from every winding, however, it is treated
as floating in a gap and targets the outward candidate: the DT loss then pulls a
more-outward spiral winding inward onto the object. Targets are cached and refreshed
on the shared theta-crossing-map cadence (the target-determination pass transforms
every object's sample points, so recomputing it each step would roughly duplicate the
loss forward cost).

Frames: unwrapped shifted radii are only defined up to an integer number of windings
(the choice of unwrap reference point). Patches reuse the shared theta map's root
frame directly; their target cache is invalidated whenever that map refreshes.
Every ordered strip cache retains the same two endpoint anchors. Tracks transfer
through the first endpoint, which their sampler always includes. PCL component walks
carry whichever endpoint they started from through the forward transform, without
including that anchor in the loss samples.
"""

import math
from collections import Counter

import numpy as np
import torch

from spiral_sampling import load_spiral_sampling
from sample_spiral import get_radial_normal_stretch, get_theta_and_radii


_spiral_sampling = load_spiral_sampling()


class DtTargetCacheManager:
    """Refresh independently keyed DT-target caches at a fixed step interval."""

    def __init__(self, update_interval, on_first_update=None):
        self.update_interval = max(1, int(update_interval))
        self.on_first_update = on_first_update
        self._caches = {}
        self._last_updates = {}

    def reset(self):
        # Invalidate everything (e.g. after interactive input appends change the
        # object pools the caches index into); next get() recomputes.
        self._caches.clear()
        self._last_updates.clear()

    def get(self, kind, iteration, compute_fn):
        last_update = self._last_updates.get(kind)
        if last_update is None or iteration - last_update >= self.update_interval:
            cache = compute_fn()
            self._caches[kind] = cache
            self._last_updates[kind] = iteration
            if last_update is None and self.on_first_update is not None:
                self.on_first_update(kind, cache)
        return self._caches[kind]


def _transform_in_chunks(transform, zyxs, chunk_size):
    if zyxs.shape[0] <= chunk_size:
        return transform(zyxs)
    return torch.cat(
        [transform(zyxs[start:start + chunk_size]) for start in range(0, zyxs.shape[0], chunk_size)],
        dim=0,
    )


def _smallest_signed_dtype(minimum, maximum, *, prefer_int16=True):
    """Return the smallest practical signed dtype covering an integer range."""
    candidates = (torch.int16, torch.int32, torch.int64) if prefer_int16 \
        else (torch.int32, torch.int64)
    for dtype in candidates:
        bounds = torch.iinfo(dtype)
        if minimum >= bounds.min and maximum <= bounds.max:
            return dtype
    raise OverflowError(f'integer range [{minimum}, {maximum}] exceeds int64')


def _compact_integer_tensor(values, name, *, prefer_int16=True):
    """Losslessly convert an integer-valued tensor to a compact tensor."""
    values = values.detach()
    if values.numel() == 0:
        dtype = torch.int16 if prefer_int16 else torch.int32
        return values.to(dtype=dtype)
    if values.is_floating_point():
        rounded = torch.round(values)
        error = (values - rounded).abs().max()
        if float(error) > 1.e-4:
            raise ValueError(
                f'{name} is not integer-valued (maximum rounding error '
                f'{float(error):.6g})')
        values = rounded
    minimum = int(values.min())
    maximum = int(values.max())
    dtype = _smallest_signed_dtype(
        minimum, maximum, prefer_int16=prefer_int16)
    return values.to(dtype=dtype)


def snap_dt_target(sample_median, dr_per_winding):
    # Legacy per-sample DT target: round the sampled strip's median shifted-radius to
    # the nearest integer winding, in the sample's own unwrap frame.
    return torch.round(sample_median / dr_per_winding) * dr_per_winding


def _select_target_from_medians(median, median_distance_to_sheet, floating_threshold):
    """Apply the shared attached/floating whole-object target policy."""
    floating = median_distance_to_sheet > float(floating_threshold)
    nearest = torch.floor(median + 0.5)
    return torch.where(floating, torch.ceil(median), nearest)


def select_whole_object_target(values, dr_per_winding, floating_threshold):
    """Select one winding from a whole object's unwrapped shifted radii.

    ``floating_threshold`` is in winding units.  The median distance of the points to
    their nearest integer winding determines whether the object is floating, so a
    minority tail touching the outer sheet cannot pull an otherwise attached object
    outward.  Floating objects choose ceil(median), explicitly grabbing the outer
    sheet; attached objects use nearest-half-up rather than ties-to-even.
    """
    normalised = values / dr_per_winding
    median = normalised.median()
    distance_to_sheet = (normalised - torch.round(normalised)).abs()
    return _select_target_from_medians(
        median, distance_to_sheet.median(), floating_threshold,
    )


def _sample_median_target(sample_radii, sample_mask, dr_per_winding):
    if sample_mask is None:
        sample_mask = torch.ones_like(sample_radii, dtype=torch.bool)
    else:
        sample_mask = torch.as_tensor(
            sample_mask, dtype=torch.bool, device=sample_radii.device)
    counts = sample_mask.sum(dim=-1).clamp(min=1)
    sortable = torch.where(
        sample_mask, sample_radii, torch.full_like(sample_radii, torch.inf))
    sorted_radii = sortable.sort(dim=-1).values
    median_idx = torch.div(counts - 1, 2, rounding_mode='floor')
    sample_median = torch.gather(sorted_radii, -1, median_idx[..., None])
    return snap_dt_target(sample_median, dr_per_winding), sample_mask


def _target_through_strip_endpoint(
        sample_radii, dr_per_winding, cache, cache_idx,
        sample_anchor_theta, sample_anchor_adjustment, anchor_at_end):
    """Transfer cached targets through one of the two retained endpoints."""
    device = sample_radii.device
    if cache.get('frame') != 'strip_endpoints':
        raise ValueError('expected a strip-endpoint DT target cache')
    if cache['target_relative'].device != device:
        raise ValueError('strip DT target cache must reside on the loss device')
    cache_idx = torch.as_tensor(cache_idx, dtype=torch.int64, device=device)
    anchor_side = torch.as_tensor(
        anchor_at_end, dtype=torch.int64, device=device)
    target_winding = _transfer_target_through_anchor(
        cache['target_relative'][cache_idx].to(sample_radii.dtype),
        torch.as_tensor(sample_anchor_theta, device=device).detach(),
        torch.as_tensor(
            sample_anchor_adjustment, device=device) / dr_per_winding.detach(),
        cache['anchor_theta'][cache_idx, anchor_side].to(sample_radii.dtype),
        cache['anchor_adjustment'][cache_idx, anchor_side].to(
            sample_radii.dtype),
    )
    return target_winding[:, None] * dr_per_winding, cache['valid'][cache_idx]


def strip_dt_target_in_sample_frame(
    sample_radii, sample_local_idx, sample_theta, sample_adjustments,
    dr_per_winding, cache, cache_idx, sample_mask=None,
):
    """Per-track target, transferred through its sampled first endpoint.

    With no whole-object cache, retain the legacy sampled-median target. The track
    sampler guarantees source-local point zero in the first column; an invalid row
    falls back to that same sampled median.
    """
    median_target, sample_mask = _sample_median_target(
        sample_radii, sample_mask, dr_per_winding)
    if cache is None:
        return median_target
    device = sample_theta.device
    sample_local_idx = torch.as_tensor(
        sample_local_idx, dtype=torch.int64, device=device)
    if sample_local_idx.dim() == 1:
        sample_local_idx = sample_local_idx[:, None]
        sample_theta = sample_theta[:, None]
        sample_adjustments = sample_adjustments[:, None]
        sample_mask = sample_mask[:, None]
    target, valid = _target_through_strip_endpoint(
        sample_radii, dr_per_winding, cache, cache_idx,
        sample_theta[:, 0], sample_adjustments[:, 0],
        torch.zeros(sample_local_idx.shape[0], dtype=torch.bool, device=device),
    )
    valid = valid & (sample_local_idx[:, 0] == 0) & sample_mask[:, 0]
    return torch.where(valid[:, None], target, median_target)


def endpoint_strip_dt_target_in_sample_frame(
    sample_radii, dr_per_winding, cache, cache_idx,
    sample_anchor_theta, sample_anchor_adjustment, anchor_at_end,
    sample_mask=None,
):
    """Choose a strip target, transferring a cached one through its endpoint.

    PCL component walks begin at either endpoint of one member strip. The
    endpoint is transformed alongside the loss samples but is not itself a
    loss position. ``sample_anchor_adjustment`` expresses that walk origin in
    the unchanged first-loss-pick unwrap frame. With no whole-object cache,
    retain the sampled-median target; carrying the endpoint is harmless.
    """
    median_target, _ = _sample_median_target(
        sample_radii, sample_mask, dr_per_winding)
    if cache is None:
        return median_target
    target, valid = _target_through_strip_endpoint(
        sample_radii, dr_per_winding, cache, cache_idx,
        sample_anchor_theta, sample_anchor_adjustment, anchor_at_end,
    )
    return torch.where(valid[:, None], target, median_target)


def patch_dt_target_in_sample_frame(
    sample_radii, sample_ijs, sample_theta, sample_adjustments,
    dr_per_winding, cache, patch_indices, sample_mask=None,
):
    """Per-patch DT target winding for padded uniform 2D samples.

    ``sample_mask`` excludes padding from both the median fallback and cache
    anchor selection. ``patch_indices`` has one cache row per sampled patch and
    is broadcast over any leading sample dimensions."""
    if sample_mask is None:
        sample_mask = torch.ones_like(sample_radii, dtype=torch.bool)
    else:
        sample_mask = torch.as_tensor(
            sample_mask, dtype=torch.bool, device=sample_radii.device)
    counts = sample_mask.sum(dim=-1).clamp(min=1)
    sortable = torch.where(
        sample_mask, sample_radii, torch.full_like(sample_radii, torch.inf))
    sorted_radii = sortable.sort(dim=-1).values
    median_idx = torch.div(counts - 1, 2, rounding_mode='floor')
    sample_median = torch.gather(
        sorted_radii, -1, median_idx[..., None])
    median_target = snap_dt_target(sample_median, dr_per_winding)
    if cache is None:
        return median_target
    if cache.get('frame') == 'theta_potential':
        # Patch loss samples have already been lifted into the shared
        # ThetaCrossingMap's per-patch root frame. Whole-patch targets are
        # cached in that same frame, so no sparse anchor search is necessary.
        device = sample_theta.device
        if cache['target_relative'].device != device:
            raise ValueError('patch DT target cache must reside on the loss device')
        cache_idx = torch.as_tensor(
            patch_indices, dtype=torch.int64, device=device)
        target = cache['target_relative'][cache_idx].to(sample_radii.dtype)
        valid = cache['valid'][cache_idx]
        target = torch.broadcast_to(target, sample_theta.shape[:-1])
        valid = torch.broadcast_to(valid, sample_theta.shape[:-1])
        return torch.where(
            valid[..., None], target[..., None] * dr_per_winding,
            median_target)
    cache_idx = torch.as_tensor(patch_indices, dtype=torch.int64, device=sample_theta.device)
    cache_idx = torch.broadcast_to(cache_idx, sample_theta.shape[:-1])
    target, valid = snap_patch_dt_target(
        sample_ijs, sample_theta, sample_adjustments, dr_per_winding, cache,
        cache_idx, sample_mask=sample_mask,
    )
    return torch.where(valid[..., None], target, median_target)


def _transfer_target_through_anchor(
    target_relative, sample_anchor_theta, sample_anchor_adjustment,
    cache_anchor_theta, cache_anchor_adjustment,
):
    # Move a cached integer target winding into the sample's unwrap frame: apply the
    # anchor's integer adjustments in the two frames, plus a +/-1 correction when its
    # wrapped theta has crossed the theta=0 seam between cache time and sample time.
    theta_delta = sample_anchor_theta - cache_anchor_theta
    local_crossing = (
        (theta_delta > np.pi).to(theta_delta.dtype)
        - (theta_delta < -np.pi).to(theta_delta.dtype)
    )
    return target_relative + sample_anchor_adjustment - cache_anchor_adjustment - local_crossing


def snap_patch_dt_target(
    sample_ijs, sample_theta, sample_adjustments,
    dr_per_winding, cache, cache_idx, sample_mask=None,
):
    """Express cached patch targets in sampled-set unwrap frames.

    Each sampled set is anchored to its closest valid sparse cache point in UV
    space.  Only integer unwrap adjustments establish the frame correspondence;
    radii deliberately appear nowhere among the inputs, so real radial variation
    cannot shift the target by a winding.  Returns (target (..., 1), valid (...,));
    valid is False where the cache holds no usable entry for the patch, or where the
    nearest usable anchor is farther than the patch's anchor_dist_sq_limit in UV --
    e.g. a sample from a fragment disconnected from the main component --
    since the transfer's |dtheta| < pi assumption may fail across such a gap
    (patch_dt_target_in_sample_frame then falls back to the snapped sample median).
    """
    cache_ijs = cache['ijs'][cache_idx]
    cache_valid_points = cache['point_valid'][cache_idx]
    # (..., P, K): find the closest sample/cache pair, rather than committing to a
    # particular point in the randomly sampled set.
    distances_sq = ((sample_ijs[..., :, None, :] - cache_ijs[..., None, :, :]) ** 2).sum(dim=-1)
    distances_sq = distances_sq.masked_fill(~cache_valid_points[..., None, :], float('inf'))
    if sample_mask is not None:
        sample_mask = torch.as_tensor(
            sample_mask, dtype=torch.bool, device=distances_sq.device)
        distances_sq = distances_sq.masked_fill(
            ~sample_mask[..., :, None], float('inf'))
    num_cache_points = cache_ijs.shape[-2]
    anchor_dist_sq, nearest_flat = distances_sq.flatten(start_dim=-2).min(dim=-1)
    sample_anchor_idx = torch.div(nearest_flat, num_cache_points, rounding_mode='floor')
    cache_anchor_idx = nearest_flat % num_cache_points

    def gather_at(values, anchor_idx):
        return torch.gather(values, -1, anchor_idx[..., None]).squeeze(-1)

    target_winding = _transfer_target_through_anchor(
        cache['target_relative'][cache_idx],
        gather_at(sample_theta.detach(), sample_anchor_idx),
        gather_at(sample_adjustments, sample_anchor_idx) / dr_per_winding.detach(),
        gather_at(cache['theta'][cache_idx], cache_anchor_idx),
        gather_at(cache['relative_adjustment'][cache_idx], cache_anchor_idx),
    )
    valid = cache['valid'][cache_idx] & (anchor_dist_sq <= cache['anchor_dist_sq_limit'][cache_idx])
    return target_winding[..., None] * dr_per_winding, valid


def prepare_patch_dt_target_samples(patches, num_points, max_stride_voxels):
    # For every patch, precompute a sparse whole-grid sample for DT target
    # determination: split the in-ROI valid-quad bounding box into ~num_points blocks
    # (denser when needed so no block exceeds max_stride_voxels in physical voxel
    # coordinates, keeping |dtheta| between neighbouring samples small enough for the
    # unwrap flood fill), and in
    # each block keep the valid quad nearest the block centre, sampled at its quad
    # centre so the atlas bilinear lookup stays on a valid quad. Choosing one
    # representative per BLOCK (rather than a strict subgrid of quads) means small
    # holes in the valid mask don't disconnect the sample. Stores per patch:
    #   _dt_target_ijs         (K, 2) float32 fractional grid coords
    #   _dt_target_block_rc    (K, 2) int32 block-grid coords (for the unwrap flood fill)
    #   _dt_target_block_shape (nr, nc)
    # Requires patch._sampling_valid_quad_mask_np (set by prepare_patch_sampling_cache).
    # Sampling is deterministic so caches stay identical across DDP ranks.
    # Also stores _dt_target_anchor_max_dist_sq: the squared UV distance (~2 block
    # diagonals) beyond which a loss sample must not anchor to a cache point. A healthy
    # anchor lies in the sample's own or an adjacent block; anything farther sits across
    # a hole or disconnected fragment where the |dtheta| < pi transfer assumption may
    # fail, so snap_patch_dt_target reports the strip invalid (median fallback) instead.
    for patch in patches:
        mask = patch._sampling_valid_quad_mask_np
        scale = np.asarray(
            patch.scale.detach().cpu() if hasattr(patch.scale, 'detach') else patch.scale,
            dtype=np.float64,
        ).reshape(-1)
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        c0, c1 = int(cols[0]), int(cols[-1]) + 1
        box_h, box_w = r1 - r0, c1 - c0
        target = max(1, int(num_points))
        nr = int(round(np.sqrt(target * box_h / box_w)))
        nr = min(max(nr, 1), box_h)
        nc = min(max(int(round(target / nr)), 1), box_w)
        if max_stride_voxels and max_stride_voxels > 0:
            # patch.scale is grid cells per voxel, so convert the shared physical
            # stride to independent row/column grid-cell bounds.
            row_stride = max(1, int(np.floor(float(max_stride_voxels) * scale[0])))
            col_stride = max(1, int(np.floor(float(max_stride_voxels) * scale[1])))
            nr = min(max(nr, -(-box_h // row_stride)), box_h)
            nc = min(max(nc, -(-box_w // col_stride)), box_w)
        row_edges = np.linspace(r0, r1, nr + 1)
        col_edges = np.linspace(c0, c1, nc + 1)
        patch._dt_target_anchor_max_dist_sq = 4.0 * ((box_h / nr) ** 2 + (box_w / nc) ** 2)
        if _spiral_sampling is not None:
            prepared = _spiral_sampling.prepare_dt_samples(
                np.ascontiguousarray(mask, dtype=bool),
                np.ascontiguousarray(row_edges, dtype=np.int64),
                np.ascontiguousarray(col_edges, dtype=np.int64),
            )
            patch._dt_target_ijs = np.asarray(
                prepared['ijs'], dtype=np.float32)
            patch._dt_target_block_rc = np.asarray(
                prepared['block_rc'], dtype=np.int32)
            patch._dt_target_block_shape = (nr, nc)
            continue
        ijs = []
        block_rc = []
        for bi in range(nr):
            row_lo = int(row_edges[bi])
            row_hi = max(int(row_edges[bi + 1]), row_lo + 1)
            for bj in range(nc):
                col_lo = int(col_edges[bj])
                col_hi = max(int(col_edges[bj + 1]), col_lo + 1)
                sub = mask[row_lo:row_hi, col_lo:col_hi]
                if not sub.any():
                    continue
                ii, jj = np.nonzero(sub)
                centre_i = (row_hi - row_lo - 1) / 2
                centre_j = (col_hi - col_lo - 1) / 2
                k = int(np.argmin((ii - centre_i) ** 2 + (jj - centre_j) ** 2))
                ijs.append((row_lo + ii[k] + 0.5, col_lo + jj[k] + 0.5))
                block_rc.append((bi, bj))
        patch._dt_target_ijs = np.asarray(ijs, dtype=np.float32).reshape(-1, 2)
        patch._dt_target_block_rc = np.asarray(block_rc, dtype=np.int32).reshape(-1, 2)
        patch._dt_target_block_shape = (nr, nc)


def _unwrap_block_samples(theta, block_rc, block_shape):
    # 2D theta-unwrap over the sparse block grid: flood fill across 4-neighbouring
    # blocks, accumulating an integer winding adjustment per sample from theta=0
    # crossings (same sign convention as get_theta_crossing_step_adjustments; assumes
    # |dtheta| < pi between neighbouring blocks, so any spanning tree gives the same
    # adjustments). Returns (adjustments, main_component_mask):
    # samples outside the largest connected component have an unknown integer frame
    # offset relative to it, so callers must exclude them from pooling.
    num_samples = len(theta)
    nr, nc = block_shape
    if _spiral_sampling is not None:
        result = _spiral_sampling.unwrap_block_samples(
            np.ascontiguousarray(theta, dtype=np.float32),
            np.ascontiguousarray(block_rc, dtype=np.int32),
            int(nr),
            int(nc),
        )
        return (
            np.asarray(result['adjustments'], dtype=np.int64),
            np.asarray(result['main'], dtype=bool),
        )
    idx_grid = np.full((nr, nc), -1, dtype=np.int64)
    idx_grid[block_rc[:, 0], block_rc[:, 1]] = np.arange(num_samples)
    adjustments = np.zeros(num_samples, dtype=np.int64)
    component = np.full(num_samples, -1, dtype=np.int64)
    num_components = 0
    for seed in range(num_samples):
        if component[seed] >= 0:
            continue
        component[seed] = num_components
        queue = [seed]
        while queue:
            cur = queue.pop()
            r, c = block_rc[cur]
            for nb_r, nb_c in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if not (0 <= nb_r < nr and 0 <= nb_c < nc):
                    continue
                nb = idx_grid[nb_r, nb_c]
                if nb < 0 or component[nb] >= 0:
                    continue
                dtheta = theta[nb] - theta[cur]
                step = int(dtheta > np.pi) - int(dtheta < -np.pi)
                adjustments[nb] = adjustments[cur] + step
                component[nb] = num_components
                queue.append(nb)
        num_components += 1
    sizes = np.bincount(component, minlength=max(num_components, 1))
    main = int(np.argmax(sizes)) if num_components > 0 else 0
    return adjustments, component == main


def _weighted_median_1d(values, weights):
    """Deterministic weighted median over a non-empty 1D array."""
    values_np = np.asarray(values, dtype=np.float64).reshape(-1)
    weights_np = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values_np.size == 0:
        raise ValueError('expected at least one value for weighted median')
    if values_np.size == 1:
        return float(values_np[0])
    weights_np = np.where(np.isfinite(weights_np) & (weights_np > 0.0), weights_np, 1.0)
    order = np.argsort(values_np, kind='mergesort')
    v_sorted = values_np[order]
    w_sorted = weights_np[order]
    cum_w = np.cumsum(w_sorted)
    half_w = 0.5 * cum_w[-1]
    idx = int(np.searchsorted(cum_w, half_w, side='left'))
    idx = min(max(idx, 0), v_sorted.size - 1)
    if idx + 1 < v_sorted.size and abs(cum_w[idx] - half_w) <= 1.e-12 * max(1.0, cum_w[-1]):
        return float(0.5 * (v_sorted[idx] + v_sorted[idx + 1]))
    return float(v_sorted[idx])


def _deterministic_indices(length, cap):
    """Deterministically pick up to ``cap`` evenly spaced indices without touching RNG."""
    if length <= cap:
        return range(length)
    return [int(round(pos)) for pos in np.linspace(0, length - 1, cap)]


def _resolve_patch_quad_node(patches_dict, patch_atlas, id_to_idx, pid, ij):
    """Resolve an attached point's patch ID and (i, j) coordinates to (patch_idx, node_id)."""
    if pid not in id_to_idx:
        return None
    patch_idx = id_to_idx[pid]
    patch = patches_dict[pid] if patches_dict is not None and pid in patches_dict else None
    mask = getattr(patch, '_sampling_valid_quad_mask_np', None) if patch is not None else None
    if mask is not None:
        i_q = min(max(int(ij[0]), 0), mask.shape[0] - 1)
        j_q = min(max(int(ij[1]), 0), mask.shape[1] - 1)
        if not mask[i_q, j_q]:
            return None
    else:
        i_q, j_q = max(int(ij[0]), 0), max(int(ij[1]), 0)
    node_id = int(patch_atlas.theta_node_ids(
        np.asarray([patch_idx], dtype=np.int64),
        np.asarray([[i_q, j_q]], dtype=np.float32),
    )[0])
    return patch_idx, node_id


def extract_patch_winding_constraints(
    patches, patch_atlas, crossing_map, cross_patch_pcls,
    patches_dict=None, max_samples_per_patch_attachment=4,
):
    """Extract integer winding constraints in the ``theta_potential`` frame.

    Returns ``(relative_edges, absolute_anchors)`` where:
      - ``relative_edges`` is a list of ``(patch_a, patch_b, delta_ab)`` tuples
        meaning ``u_b - u_a == delta_ab`` in the root-relative ``theta_potential``
        frame of ``compute_patch_dt_target_cache``;
      - ``absolute_anchors`` is a list of ``(patch_a, target_a)`` tuples from
        explicit ``winding_is_absolute`` point collections.
    """
    if not cross_patch_pcls or not patches:
        return [], []

    id_to_idx = {}
    if hasattr(patch_atlas, 'id_to_idx') and isinstance(patch_atlas.id_to_idx, dict):
        id_to_idx = dict(patch_atlas.id_to_idx)
    elif patches_dict is not None:
        for idx, pid in enumerate(patches_dict.keys()):
            if idx < len(patches):
                id_to_idx[pid] = idx

    node_theta_np = None
    node_pot_np = None
    if hasattr(crossing_map, 'node_theta') and hasattr(crossing_map, 'node_winding_potential'):
        node_theta_np = crossing_map.node_theta.detach().cpu().numpy()
        node_pot_np = crossing_map.node_winding_potential.detach().cpu().numpy()

    relative_edges = []
    absolute_anchors = []
    pending_chain_rows = []

    for item in cross_patch_pcls:
        if not isinstance(item, dict):
            continue
        points_by_patch = item.get('points_by_patch') or {}
        if not points_by_patch or node_theta_np is None or node_pot_np is None:
            continue

        is_abs = bool(item.get('metadata', {}).get('winding_is_absolute', False))
        if is_abs:
            for pid, entries in points_by_patch.items():
                for pos in _deterministic_indices(len(entries), max_samples_per_patch_attachment):
                    entry = entries[pos]
                    ij = entry['on_patch']['ij']
                    phys = entry.get('physical', entry)
                    w_val = float(phys.get('winding_annotation', float('nan')))
                    if not math.isfinite(w_val) or abs(w_val - round(w_val)) > 1.e-3:
                        continue
                    ref_node = phys.get('_theta_node_id')
                    if ref_node is None:
                        continue
                    resolved = _resolve_patch_quad_node(
                        patches_dict, patch_atlas, id_to_idx, pid, ij)
                    if resolved is None:
                        continue
                    patch_idx, q_node = resolved
                    d_theta = float(node_theta_np[q_node] - node_theta_np[int(ref_node)])
                    ref_step = int(d_theta > np.pi) - int(d_theta < -np.pi)
                    pot_q = int(node_pot_np[q_node])
                    # S / dr = u_a - pot_q + ref_step == w_val  =>  u_a == w_val + pot_q - ref_step
                    absolute_anchors.append((patch_idx, int(round(w_val)) + pot_q - ref_step))
            continue

        patch_ids = [pid for pid in points_by_patch if pid in id_to_idx]
        if len(patch_ids) < 2:
            continue
        chain_obj = item.get('chain')
        if chain_obj is None:
            continue

        # Pair consecutive patches along the chain, plus all pairs on small multi-patch
        # chains so branch junctions and skipped invalid boundary quads remain connected.
        candidate_pairs = list(zip(patch_ids[:-1], patch_ids[1:]))
        if 2 < len(patch_ids) <= 8:
            seen_pairs = { (min(a, b), max(a, b)) for a, b in candidate_pairs }
            for idx_a in range(len(patch_ids)):
                for idx_b in range(idx_a + 1, len(patch_ids)):
                    key = (min(patch_ids[idx_a], patch_ids[idx_b]), max(patch_ids[idx_a], patch_ids[idx_b]))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        candidate_pairs.append((patch_ids[idx_a], patch_ids[idx_b]))

        for pid1, pid2 in candidate_pairs:
            if pid1 == pid2:
                continue
            entries1 = points_by_patch[pid1]
            entries2 = points_by_patch[pid2]
            picks1 = list(_deterministic_indices(len(entries1), max_samples_per_patch_attachment))
            picks2 = list(_deterministic_indices(len(entries2), max_samples_per_patch_attachment))
            num_pair_samples = min(max(len(picks1), len(picks2)), max_samples_per_patch_attachment)
            for s_idx in range(num_pair_samples):
                e1 = entries1[picks1[s_idx % len(picks1)]]
                e2 = entries2[picks2[s_idx % len(picks2)]]
                p1 = e1.get('physical', e1)
                p2 = e2.get('physical', e2)
                ref1 = p1.get('_theta_node_id')
                ref2 = p2.get('_theta_node_id')
                if ref1 is None or ref2 is None:
                    continue
                w1 = float(p1.get('winding_annotation', 0.0))
                w2 = float(p2.get('winding_annotation', 0.0))
                if not math.isfinite(w1):
                    w1 = 0.0
                if not math.isfinite(w2):
                    w2 = 0.0
                w_diff_f = w2 - w1
                if abs(w_diff_f - round(w_diff_f)) > 1.e-3:
                    continue
                res1 = _resolve_patch_quad_node(
                    patches_dict, patch_atlas, id_to_idx, pid1, e1['on_patch']['ij'])
                res2 = _resolve_patch_quad_node(
                    patches_dict, patch_atlas, id_to_idx, pid2, e2['on_patch']['ij'])
                if res1 is None or res2 is None:
                    continue
                chain_nodes = np.fromiter(
                    (pt['_theta_node_id'] for pt in chain_obj.points_between(p1, p2)),
                    dtype=np.int64,
                )
                d1 = float(node_theta_np[res1[1]] - node_theta_np[int(ref1)])
                d2 = float(node_theta_np[res2[1]] - node_theta_np[int(ref2)])
                ref_step1 = int(d1 > np.pi) - int(d1 < -np.pi)
                ref_step2 = int(d2 > np.pi) - int(d2 < -np.pi)
                frame_term = (int(node_pot_np[res2[1]]) - ref_step2) - (int(node_pot_np[res1[1]]) - ref_step1)
                pending_chain_rows.append((
                    res1[0], res2[0], int(round(w_diff_f)) + frame_term, chain_nodes,
                ))

    if pending_chain_rows:
        edge_counts = np.fromiter(
            (max(len(row[3]) - 1, 0) for row in pending_chain_rows),
            dtype=np.int64, count=len(pending_chain_rows),
        )
        seam_sums = np.zeros(len(pending_chain_rows), dtype=np.int64)
        if edge_counts.sum() > 0:
            pairs = np.concatenate([
                np.stack([row[3][:-1], row[3][1:]], axis=-1)
                for row in pending_chain_rows if len(row[3]) > 1
            ])
            if hasattr(crossing_map, 'resolve_edges') and hasattr(crossing_map, 'crossings'):
                edge_ids, directions = crossing_map.resolve_edges(pairs)
                crossings_cpu = crossing_map.crossings.detach().cpu().numpy().astype(np.int64)
                edge_ids_np = edge_ids.detach().cpu().numpy()
                dirs_np = directions.detach().cpu().numpy().astype(np.int64)
                steps = crossings_cpu[edge_ids_np] * dirs_np
            else:
                d_theta = node_theta_np[pairs[:, 1]] - node_theta_np[pairs[:, 0]]
                steps = (d_theta > np.pi).astype(np.int64) - (d_theta < -np.pi).astype(np.int64)
            row_ids = np.repeat(np.arange(len(pending_chain_rows), dtype=np.int64), edge_counts)
            np.add.at(seam_sums, row_ids, steps)
        for row_idx, (idx_a, idx_b, base_delta, _) in enumerate(pending_chain_rows):
            if idx_a != idx_b:
                relative_edges.append((idx_a, idx_b, int(base_delta - seam_sums[row_idx])))

    return relative_edges, absolute_anchors


def snap_component_patch_targets(
    patch_medians, patch_sheet_dists, patch_weights, patch_valid,
    relative_edges, *, floating_threshold, absolute_anchors=(),
    edge_max_residual=0.45, min_edge_agreement=0.67,
):
    """Snap whole-patch DT targets once per connected component of linked patches.

    Independent per-patch rounding splits connected components whenever the
    component's continuous winding estimate sits near a rounding or floating
    threshold. Ambiguous, high-residual, and cycle-inconsistent links are gated
    out before solving component tree offsets so a bad link cannot shift a
    component.
    """
    num_patches = len(patch_medians)
    targets = np.zeros(num_patches, dtype=np.int64)
    component_ids = np.arange(num_patches, dtype=np.int64)
    component_offsets = np.zeros(num_patches, dtype=np.int64)

    grouped_obs = {}
    for raw_a, raw_b, raw_delta in relative_edges:
        a, b, delta = int(raw_a), int(raw_b), int(raw_delta)
        if a == b or not (0 <= a < num_patches and 0 <= b < num_patches):
            continue
        if not (patch_valid[a] and patch_valid[b]):
            continue
        if a < b:
            u, v, d_uv = a, b, delta
        else:
            u, v, d_uv = b, a, -delta
        grouped_obs.setdefault((u, v), []).append(d_uv)

    gated_ambiguous = 0
    gated_residual = 0
    gated_cycle = 0
    candidate_edges = []

    for (u, v), deltas in sorted(grouped_obs.items()):
        counts = Counter(deltas)
        # Deterministic tie-break: highest count, then smallest continuous residual.
        best_delta, best_count = min(
            counts.items(),
            key=lambda kv: (-kv[1], abs((patch_medians[v] - patch_medians[u]) - kv[0]), abs(kv[0])),
        )
        agreement = best_count / float(len(deltas))
        if agreement < float(min_edge_agreement):
            gated_ambiguous += 1
            continue
        residual = abs((patch_medians[v] - patch_medians[u]) - best_delta)
        if residual > float(edge_max_residual):
            gated_residual += 1
            continue
        candidate_edges.append((residual, -best_count, u, v, int(best_delta)))

    # Maximum-confidence spanning forest: add lowest-residual, highest-support edges first.
    candidate_edges.sort()

    parent = list(range(num_patches))
    # potential[x] stores integer offset relative to parent[x]: O_x = O_{parent[x]} + potential[x]
    potential = [0] * num_patches
    rank = [0] * num_patches

    def find(x):
        if parent[x] == x:
            return x, 0
        root, parent_off = find(parent[x])
        total_off = parent_off + potential[x]
        parent[x] = root
        potential[x] = total_off
        return root, total_off

    accepted_edges = []
    for _residual, _neg_count, u, v, d_uv in candidate_edges:
        ru, ou = find(u)
        rv, ov = find(v)
        if ru == rv:
            if ov - ou == d_uv:
                accepted_edges.append((u, v, d_uv))
            else:
                gated_cycle += 1
            continue
        if rank[ru] < rank[rv]:
            # Attach ru under rv: we need O_v - O_u == d_uv => (ov) - (potential[ru] + ou) == d_uv
            parent[ru] = rv
            potential[ru] = ov - ou - d_uv
        else:
            # Attach rv under ru: we need (potential[rv] + ov) - ou == d_uv
            parent[rv] = ru
            potential[rv] = ou + d_uv - ov
            if rank[ru] == rank[rv]:
                rank[ru] += 1
        accepted_edges.append((u, v, d_uv))

    # Group valid patches by connected component root.
    members_by_root = {}
    for i in range(num_patches):
        if not patch_valid[i]:
            continue
        r_i, o_i = find(i)
        component_ids[i] = r_i
        component_offsets[i] = o_i
        members_by_root.setdefault(r_i, []).append(i)

    # Index gated absolute anchors per component root when consistent with continuous estimate.
    abs_by_root = {}
    for patch_idx, abs_target in absolute_anchors:
        p_idx = int(patch_idx)
        if not (0 <= p_idx < num_patches and patch_valid[p_idx]):
            continue
        if abs(patch_medians[p_idx] - float(abs_target)) > float(edge_max_residual):
            continue
        r_p, o_p = find(p_idx)
        abs_by_root.setdefault(r_p, []).append(int(abs_target) - o_p)

    num_linked_patches = 0
    for root, members in members_by_root.items():
        if len(members) == 1 and root not in abs_by_root:
            idx = members[0]
            selected = _select_target_from_medians(
                torch.tensor(patch_medians[idx], dtype=torch.float64),
                torch.tensor(patch_sheet_dists[idx], dtype=torch.float64),
                floating_threshold,
            )
            targets[idx] = int(torch.round(selected).item())
            continue

        if len(members) > 1:
            num_linked_patches += len(members)

        if root in abs_by_root:
            anchor_counts = Counter(abs_by_root[root])
            root_target = min(
                anchor_counts.items(),
                key=lambda kv: (-kv[1], abs((patch_medians[root] - component_offsets[root]) - kv[0])),
            )[0]
        else:
            aligned_medians = np.array(
                [patch_medians[m] - component_offsets[m] for m in members],
                dtype=np.float64,
            )
            weights = np.array([patch_weights[m] for m in members], dtype=np.float64)
            comp_median = _weighted_median_1d(aligned_medians, weights)
            # Distance of the component's aligned sheet locus from its nearest integer sheet.
            aligned_dists = np.abs(aligned_medians - np.round(aligned_medians))
            comp_dist = _weighted_median_1d(aligned_dists, weights)
            selected = _select_target_from_medians(
                torch.tensor(comp_median, dtype=torch.float64),
                torch.tensor(comp_dist, dtype=torch.float64),
                floating_threshold,
            )
            root_target = int(torch.round(selected).item())

        for m in members:
            targets[m] = int(root_target + component_offsets[m])

    tears = sum(
        1 for u, v, d_uv in accepted_edges
        if (targets[v] - targets[u]) != d_uv
    )
    stats = {
        'num_components': len(members_by_root),
        'num_multi_patch_components': sum(1 for m in members_by_root.values() if len(m) > 1),
        'num_linked_patches': num_linked_patches,
        'num_accepted_edges': len(accepted_edges),
        'num_gated_edges': gated_ambiguous + gated_residual + gated_cycle,
        'num_gated_ambiguous': gated_ambiguous,
        'num_gated_residual': gated_residual,
        'num_gated_cycle': gated_cycle,
        'intra_component_tears': tears,
        'component_ids': component_ids,
        'component_offsets': component_offsets,
    }
    return targets, stats


@torch.no_grad()
def compute_patch_dt_target_cache(
    slice_to_spiral_transform, dr_per_winding, patches, patch_atlas,
    crossing_map, floating_threshold, chunk_size=65536, *,
    cross_patch_pcls=None, patches_dict=None,
    component_snap_enabled=False, edge_max_residual=0.45,
    min_edge_agreement=0.67,
):
    """Choose one target per patch in the shared theta-potential frame.

    The ordinary patch loss path already lifts every sampled point with
    ``ThetaCrossingMap.adjustments_from_potentials``. Reusing that frame here
    avoids retaining a second UV/theta/adjustment atlas. The caller invalidates
    this cache whenever the theta map refreshes.

    When ``component_snap_enabled`` is True and ``cross_patch_pcls`` provides
    cross-patch constraints, connected components snap jointly through
    ``snap_component_patch_targets`` so linked patches keep consistent integer
    winding offsets.
    """
    device = dr_per_winding.device
    num_patches = len(patches)
    counts = np.array([len(p._dt_target_ijs) for p in patches], dtype=np.int64)
    total = int(counts.sum())
    target_relative = torch.zeros(
        num_patches, dtype=torch.int64, device=device)
    valid = torch.from_numpy(counts > 0).to(device=device)
    component_stats = None
    if total > 0:
        ijs_np = np.concatenate([p._dt_target_ijs for p in patches], axis=0)
        patch_idx_np = np.repeat(np.arange(num_patches, dtype=np.int64), counts)
        node_ids_np = patch_atlas.theta_node_ids(patch_idx_np, ijs_np)
        # The atlas is host-resident: the gather runs on CPU and only the
        # interpolated points land on the device.
        zyxs = patch_atlas.lookup(
            torch.from_numpy(patch_idx_np), torch.from_numpy(ijs_np))
        spiral_zyxs = _transform_in_chunks(slice_to_spiral_transform, zyxs, chunk_size)
        theta, _, shifted = get_theta_and_radii(
            spiral_zyxs[..., 1:], dr_per_winding)
        node_ids = torch.as_tensor(
            node_ids_np, dtype=torch.int64, device=theta.device)
        adjustments = crossing_map.winding_potentials(
            node_ids, theta).to(shifted.dtype)
        values = shifted + adjustments * dr_per_winding.detach()
        theta_cpu = theta.float().cpu().numpy()
        values_cpu = values.float().cpu()
        dr = float(dr_per_winding.detach().cpu())
        offsets = np.concatenate([[0], np.cumsum(counts)])
        use_component_snap = bool(component_snap_enabled and cross_patch_pcls)
        if use_component_snap:
            patch_medians = np.zeros(num_patches, dtype=np.float64)
            patch_sheet_dists = np.zeros(num_patches, dtype=np.float64)
            patch_weights = np.ones(num_patches, dtype=np.float64)
        for n, patch in enumerate(patches):
            lo, hi = int(offsets[n]), int(offsets[n + 1])
            if hi == lo:
                continue
            # Each connected island in the theta atlas has an independent root
            # potential. As in the original patch-cache implementation, choose
            # the target only from the largest connected block component so
            # unrelated unwrap frames are never pooled together.
            _, main = _unwrap_block_samples(
                theta_cpu[lo:hi], patch._dt_target_block_rc,
                patch._dt_target_block_shape)
            # select_whole_object_target already returns winding units. Store
            # that integer directly; dividing by dr here would scale twice.
            selected = select_whole_object_target(
                values_cpu[lo:hi][main], dr, floating_threshold)
            target_relative[n] = torch.round(selected).to(torch.int64)
            if use_component_snap:
                normalised = (values_cpu[lo:hi][main] / dr).to(torch.float64)
                patch_medians[n] = float(normalised.median().item())
                patch_sheet_dists[n] = float(
                    (normalised - torch.round(normalised)).abs().median().item())
                main_count = float(max(1, int(main.sum())))
                raw_area = float(getattr(
                    patch, '_sampling_area', getattr(patch, 'area', 0.0)) or 0.0)
                if math.isfinite(raw_area) and raw_area > 0.0:
                    patch_weights[n] = raw_area * (main_count / max(1, hi - lo))
                else:
                    patch_weights[n] = main_count
        if use_component_snap:
            rel_edges, abs_anchors = extract_patch_winding_constraints(
                patches, patch_atlas, crossing_map, cross_patch_pcls,
                patches_dict=patches_dict,
            )
            snapped_np, component_stats = snap_component_patch_targets(
                patch_medians, patch_sheet_dists, patch_weights, counts > 0,
                rel_edges,
                floating_threshold=floating_threshold,
                absolute_anchors=abs_anchors,
                edge_max_residual=edge_max_residual,
                min_edge_agreement=min_edge_agreement,
            )
            target_relative = torch.from_numpy(snapped_np).to(
                dtype=torch.int64, device=device)
    result = {
        'frame': 'theta_potential',
        'target_relative': _compact_integer_tensor(
            target_relative, 'patch target winding'),
        'valid': valid,
        'num_points': total,
    }
    if component_stats is not None:
        result['component_stats'] = component_stats
    return result


def _strip_endpoint_cache(cache, starts):
    """Discard refresh samples while retaining both endpoints of every strip."""
    valid = cache['valid'].detach()
    anchor_theta = torch.zeros(
        (*valid.shape, 2), dtype=torch.float32, device=valid.device)
    anchor_adjustment = torch.zeros(
        (*valid.shape, 2), dtype=torch.int32, device=valid.device)
    if cache['theta'].numel():
        first = starts[:-1][valid]
        last = starts[1:][valid] - 1
        anchor_theta[valid, 0] = cache['theta'].detach()[first].to(torch.float32)
        anchor_theta[valid, 1] = cache['theta'].detach()[last].to(torch.float32)
        anchor_adjustment[valid, 0] = cache['adjustment'].detach()[first].to(
            torch.int32)
        anchor_adjustment[valid, 1] = cache['adjustment'].detach()[last].to(
            torch.int32)
    return {
        'frame': 'strip_endpoints',
        'anchor_theta': anchor_theta,
        'anchor_adjustment': _compact_integer_tensor(
            anchor_adjustment, 'strip endpoint unwrap adjustment'),
        'target_relative': _compact_integer_tensor(
            cache['target_relative'], 'strip target winding'),
        'valid': valid,
        'num_points': int(cache['num_points']),
    }


def _widest_integer_dtype(caches, field):
    rank = {torch.int16: 0, torch.int32: 1, torch.int64: 2}
    return max((cache[field].dtype for cache in caches), key=rank.__getitem__)


def _merge_endpoint_strip_caches(caches):
    """Join endpoint caches from independently refreshed strip chunks."""
    if not caches:
        raise ValueError('expected at least one strip cache chunk')
    target_dtype = _widest_integer_dtype(caches, 'target_relative')
    adjustment_dtype = _widest_integer_dtype(caches, 'anchor_adjustment')
    return {
        'frame': 'strip_endpoints',
        'anchor_theta': torch.cat([
            cache['anchor_theta'] for cache in caches]),
        'anchor_adjustment': torch.cat([
            cache['anchor_adjustment'].to(adjustment_dtype)
            for cache in caches]),
        'target_relative': torch.cat([
            cache['target_relative'].to(target_dtype) for cache in caches]),
        'valid': torch.cat([cache['valid'] for cache in caches]),
        'num_points': sum(cache['num_points'] for cache in caches),
    }


@torch.no_grad()
def compute_strip_dt_target_cache(
    slice_to_spiral_transform, dr_per_winding, zyxs, starts,
    windings=None, floating_threshold=0.25, num_points_per_strip=None, max_stride=None,
    chunk_size=65536, max_total_points=None, radial_offsets=None,
):
    # Whole-strip DT target determination for ordered point strips (unattached-pcl
    # strips and tracks), given their flat concatenated bundle: zyxs (N, 3) and
    # starts (T+1,) both on device, plus per-point winding-annotation offsets
    # `windings` (N,; None => zeros, i.e. tracks) and per-point radial target
    # offsets `radial_offsets` in input-frame voxels along the sheet normal (N,;
    # None => zeros; vertical fiber strips sit on the sheet's back face, so a
    # positive offset places the fiber outside its winding), which
    # are converted to spiral radius per point by the transform's local normal
    # stretch (sample_spiral.get_radial_normal_stretch). Long strips are decimated to at
    # approximately num_points_per_strip evenly-spaced points. max_stride is a hard
    # upper bound, in voxels, on the gap between retained points; strip points are
    # nominally at ~voxel spacing, so it is applied directly as an index stride, and
    # long strips get more than the target count when necessary. Both endpoints are
    # retained. This bounds the sampling distance underlying the theta-unwrap
    # adjacency assumption in the same way patch sampling bounds its grid stride
    # (there converted to grid cells via patch.scale). Values are unwrapped per
    # strip (segmented cumsum) and
    # annotation-normalised. The returned cache always has the same representation:
    # one target and two endpoint frame anchors per strip on the loss device. All
    # interior refresh samples are discarded.
    device = dr_per_winding.device
    lengths = starts[1:] - starts[:-1]
    num_strips = int(lengths.numel())
    empty_cache = {
        'theta': torch.zeros(0, dtype=torch.float32, device=device),
        'adjustment': torch.zeros(0, dtype=torch.int32, device=device),
        'target_relative': torch.zeros(num_strips, dtype=torch.float32, device=device),
        'valid': torch.zeros(num_strips, dtype=torch.bool, device=device),
        'num_points': 0,
    }
    total = int(starts[-1]) if num_strips > 0 else 0
    if total == 0:
        return _strip_endpoint_cache(empty_cache, starts)

    # Production-scale track sets (tens of millions of points) make the
    # single-shot segmented sorts below spike tens of GB (observed OOM at
    # z8500-16500, 2026-07-19). Split the strips into contiguous groups of at
    # most max_total_points, build each group's cache independently, and
    # discard its refresh samples immediately, then concatenate its tiny endpoint
    # cache. Group boundaries respect strip boundaries and ascend by strip id.
    if max_total_points and total > int(max_total_points) and num_strips > 1:
        starts_cpu = starts.detach().cpu()
        subcaches = []
        s0 = 0
        while s0 < num_strips:
            limit = int(starts_cpu[s0]) + int(max_total_points)
            s1 = int(torch.searchsorted(starts_cpu, torch.tensor(limit),
                                        right=False))
            s1 = max(s0 + 1, min(s1, num_strips))
            p0, p1 = int(starts_cpu[s0]), int(starts_cpu[s1])
            sub = compute_strip_dt_target_cache(
                slice_to_spiral_transform, dr_per_winding,
                zyxs[p0:p1], starts[s0:s1 + 1] - starts[s0],
                windings=windings[p0:p1] if windings is not None else None,
                radial_offsets=(radial_offsets[p0:p1]
                                if radial_offsets is not None else None),
                floating_threshold=floating_threshold,
                num_points_per_strip=num_points_per_strip,
                max_stride=max_stride, chunk_size=chunk_size,
                max_total_points=None,
            )
            subcaches.append(sub)
            s0 = s1
        return _merge_endpoint_strip_caches(subcaches)

    target_counts = lengths.clone()
    if num_points_per_strip and int(num_points_per_strip) > 0:
        target_counts = torch.clamp(target_counts, max=int(num_points_per_strip))
    if max_stride and int(max_stride) > 0:
        # max_stride is in voxels; strip points are nominally at ~voxel spacing, so it
        # is applied directly as an index stride (patches instead convert theirs to
        # grid cells via patch.scale).
        # ceil((length - 1) / stride) intervals require one more endpoint.
        min_counts_for_stride = torch.div(
            (lengths - 1).clamp(min=0) + int(max_stride) - 1,
            int(max_stride), rounding_mode='floor',
        ) + 1
        target_counts = torch.maximum(target_counts, min_counts_for_stride)
    counts = torch.minimum(target_counts, lengths)

    if not torch.equal(counts, lengths):
        new_starts = torch.zeros(num_strips + 1, dtype=torch.int64, device=device)
        torch.cumsum(counts, dim=0, out=new_starts[1:])
        strip_id = torch.repeat_interleave(torch.arange(num_strips, device=device), counts)
        local = torch.arange(int(new_starts[-1]), device=device) - new_starts[:-1][strip_id]
        denominators = (counts[strip_id] - 1).clamp(min=1)
        local_idx = torch.div(
            local * (lengths[strip_id] - 1), denominators, rounding_mode='floor',
        )
        src = starts[:-1][strip_id] + local_idx
        # zyxs may live in host RAM (tracks keep the full point cloud on CPU);
        # gather there, then move only the decimated sample to the device.
        zyxs = zyxs[src.to(zyxs.device)].to(device)
        if windings is not None:
            windings = windings[src.to(windings.device)].to(device)
        if radial_offsets is not None:
            radial_offsets = radial_offsets[src.to(radial_offsets.device)].to(device)
        starts = new_starts
        lengths = counts
    else:
        strip_id = torch.repeat_interleave(torch.arange(num_strips, device=device), lengths)
        zyxs = zyxs.to(device)
        if windings is not None:
            windings = windings.to(device)
        if radial_offsets is not None:
            radial_offsets = radial_offsets.to(device)

    spiral_zyxs = _transform_in_chunks(slice_to_spiral_transform, zyxs, chunk_size)
    if radial_offsets is not None and bool((radial_offsets != 0).any()):
        radial_offsets = radial_offsets * get_radial_normal_stretch(
            slice_to_spiral_transform, zyxs, spiral_zyx=spiral_zyxs,
            chunk_size=chunk_size)
    theta, _, shifted = get_theta_and_radii(spiral_zyxs[..., 1:], dr_per_winding)
    dr = dr_per_winding.detach()

    if shifted.numel() > 1:
        same_strip = strip_id[1:] == strip_id[:-1]
        theta_diffs = torch.diff(theta.detach())
        step_adjustments = (
            (theta_diffs > np.pi).to(torch.int32)
            - (theta_diffs < -np.pi).to(torch.int32))
        step_adjustments = torch.where(
            same_strip, step_adjustments,
            torch.zeros_like(step_adjustments))
        cumsum_flat = torch.cat([
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.cumsum(step_adjustments, dim=0),
        ], dim=0)
        adjustments = cumsum_flat - cumsum_flat[starts[:-1][strip_id]]
    else:
        adjustments = torch.zeros_like(shifted, dtype=torch.int32)
    values = shifted + adjustments.to(shifted.dtype) * dr
    if windings is not None:
        values = values - windings * dr
    if radial_offsets is not None:
        values = values - radial_offsets

    # Determine the same ambiguity-aware whole-object target as patches, using
    # segmented sorts to obtain per-strip medians without a GPU-synchronising loop.
    valid = lengths > 0
    normalised = values / dr
    distance_to_sheet = (normalised - torch.round(normalised)).abs()

    def segmented_median(v):
        order = torch.argsort(v)
        order = order[torch.argsort(strip_id[order], stable=True)]
        median_idx = starts[:-1] + torch.div((lengths - 1).clamp(min=0), 2, rounding_mode='floor')
        median_idx = median_idx.clamp(max=v.numel() - 1)
        return v[order][median_idx]

    selected = _select_target_from_medians(
        segmented_median(normalised),
        segmented_median(distance_to_sheet),
        floating_threshold,
    )
    target_relative = torch.where(valid, selected, torch.zeros_like(selected))
    result = {
        'theta': theta,
        'adjustment': adjustments,
        'target_relative': target_relative,
        'valid': valid,
        'num_points': int(values.numel()),
    }
    return _strip_endpoint_cache(result, starts)
