"""Reciprocal native-CT witnesses for the default one-winding gap vote.

Each path starts on an independently snapped surface and projects the other
surface on its own normal. Only resolved air separators with observed paper on
both sides carry ordinal information. A compact unseparated packet is unknown.
"""
from __future__ import annotations

import numpy as np


UNKNOWN, COINCIDENT, ONE, MULTIPLE = -1, 0, 1, 2


def _native_profiles(points, normals, volume, origin, distance, roi):
    """Trilinear native values; every positive-weight contributor must exist."""
    shape = np.asarray(volume.shape[::-1])
    sites = points[:, None, :] + distance[None, :, None] * normals[:, None, :]
    origin = np.asarray(origin)
    local = sites - origin
    known = np.isfinite(local).all(-1) & ((local >= 0) & (local <= shape - 1)).all(-1)
    if roi is not None:
        low, high = roi
        known &= ((sites >= low) & (sites < high)).all(-1)
    local = np.where(known[..., None], local, 0.)
    lower = local.astype(np.intp)
    upper = np.minimum(lower + 1, shape - 1)
    fraction = local - lower
    value = np.zeros(known.shape, dtype=float)
    for dz in (0, 1):
        z = (lower, upper)[dz][..., 2]
        wz = fraction[..., 2] if dz else 1. - fraction[..., 2]
        for dy in (0, 1):
            y = (lower, upper)[dy][..., 1]
            wy = fraction[..., 1] if dy else 1. - fraction[..., 1]
            for dx in (0, 1):
                x = (lower, upper)[dx][..., 0]
                wx = fraction[..., 0] if dx else 1. - fraction[..., 0]
                weight = wx * wy * wz
                native = volume[z, y, x]
                # Native zero is also used for unavailable CT. Withholding a
                # witness here cannot introduce a mistaken counted air layer.
                present = np.isfinite(native) & (native > 0)
                if roi is not None:
                    present &= ((x + origin[0] >= low[0]) & (x + origin[0] < high[0])
                                & (y + origin[1] >= low[1]) & (y + origin[1] < high[1])
                                & (z + origin[2] >= low[2]) & (z + origin[2] < high[2]))
                known &= (weight == 0) | present
                value += np.where(present, native, 0.) * weight
    return np.where(known, value, np.nan)


def _gap_order(profile, height, threshold, air_length, anchor_radius):
    """Ordinal of the fitted height from the anchor, sampled at one native voxel."""
    if not np.isfinite(height) or height < 0 or height > len(profile) - 1:
        return UNKNOWN
    missing = np.flatnonzero(~np.isfinite(profile))
    if missing.size:
        profile = profile[:missing[0]]
    if not profile.size or profile[0] <= threshold or height > len(profile) - 1:
        return UNKNOWN
    paper = profile > threshold
    sites = np.flatnonzero(paper & (np.abs(np.arange(len(profile)) - height) <= anchor_radius))
    if not sites.size:
        return UNKNOWN
    end = int(sites[np.argmin(np.abs(sites - height))])

    # The endpoints of a dark run must lie a full air_length apart. Runs
    # ending at the crop boundary cannot certify the next bright sheet.
    changes = np.diff((~paper).astype(np.int8), prepend=np.int8(0), append=np.int8(0))
    left, right = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    complete = (left > 0) & (right < len(paper)) & (right - left - 1 >= air_length)
    left, right = left[complete], right[complete]
    if not right.size:
        return UNKNOWN
    reached = right[right <= end]
    if len(reached) >= 2:
        # A single bright centre inside one dark band can be acquisition
        # noise. A second resolved air layer needs measured material of its
        # own: two consecutive bright native samples span one full voxel.
        for previous_stop, next_start in zip(reached[:-1], left[1:len(reached)]):
            bridge = paper[previous_stop:next_start]
            if np.any(bridge[:-1] & bridge[1:]):
                return MULTIPLE
        return UNKNOWN
    if len(reached) == 1:
        return ONE
    # Zero counted air in a thick bright packet does not identify the sheet.
    # Only actual coincidence within one native sample, before a resolved
    # separator, witnesses that the requested move did not leave the start.
    if height <= 1. and end <= 1 and left[0] > end:
        return COINCIDENT
    return UNKNOWN


def path_orders(points, normals, heights, volume, origin, threshold, params, roi=None):
    """Read only the sparse witness rays. Unsupported parts remain unknown."""
    orders = np.full(len(heights), UNKNOWN, dtype=np.int8)
    distance = np.arange(int(params["march_max_vox"]) + 1, dtype=float)
    for first in range(0, len(heights), 128):
        sl = slice(first, first + 128)
        profiles = _native_profiles(points[sl], normals[sl], volume, origin, distance, roi)
        for n, (profile, height) in enumerate(zip(profiles, heights[sl]), first):
            orders[n] = _gap_order(profile, height, threshold, params["air_min_run_vox"],
                                   params["anchor_snap_vox"])
    return orders


def _independent_cells(points, footprint_radius):
    """Require two consistently oriented, independently resolved native triangles."""
    origin, end = points[:-1, :-1], points[1:, 1:]
    lower, upper = points[1:, :-1], points[:-1, 1:]
    # Approximate a candidate surface quad by two triangles on its cross
    # diagonal. A triangle's smallest altitude is twice its area divided
    # by its longest edge. This is independent of translation and rotation.
    diagonal = np.linalg.norm(lower - upper, axis=-1)
    normals, independent = [], np.ones(origin.shape[:2], dtype=bool)
    for first, second in ((lower - origin, upper - origin), (upper - end, lower - end)):
        normal = np.cross(first, second)
        normals.append(normal)
        twice_area = np.linalg.norm(normal, axis=-1)
        longest = np.maximum(diagonal, np.maximum(np.linalg.norm(first, axis=-1),
                                                  np.linalg.norm(second, axis=-1)))
        independent &= np.isfinite(twice_area) & (twice_area > 0)
        independent &= twice_area >= footprint_radius * longest
    return independent & (np.sum(normals[0] * normals[1], axis=-1) > 0)


def _connected_regime(mask, domain, independent_cells):
    """Count sheet patches joined along edges of fully supported four-ray cells."""
    rows, cols = mask.shape
    square = (independent_cells & mask[:-1, :-1] & mask[1:, :-1]
              & mask[:-1, 1:] & mask[1:, 1:])
    visited = np.zeros_like(square)
    largest = 0
    spanning = False
    for y, x in np.argwhere(square):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        vertices = set()
        top = bottom = left = right = False
        while stack:
            i, j = stack.pop()
            vertex = i * cols + j
            vertices.update((vertex, vertex + 1, vertex + cols, vertex + cols + 1))
            top |= i == 0
            bottom |= i == rows - 2
            left |= j == 0
            right |= j == cols - 2
            for ri, cj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if (0 <= ri < rows - 1 and 0 <= cj < cols - 1
                        and square[ri, cj] and not visited[ri, cj]):
                    visited[ri, cj] = True
                    stack.append((ri, cj))
        # Traversing a window requires at least two edge-adjacent cells in
        # the direction crossed. One cell may still cover a majority of a
        # genuinely small domain.
        spanning |= (rows >= 3 and top and bottom) or (cols >= 3 and left and right)
        largest = max(largest, len(vertices))
    return {"sites": int(mask.sum()), "largest_patch": largest, "spanning": spanning,
            "dominant": bool(2 * largest > int(domain.sum()))}


def spatial_verdict(forward, reverse, domain, independent_cells=None):
    """Abstain on a resolved, connected disagreement about the winding ordinal."""
    if independent_cells is None:
        independent_cells = np.ones(domain[:-1, :-1].shape, dtype=bool)
    both = domain & (forward >= 0) & (reverse >= 0)
    agreement = both & (forward == ONE) & (reverse == ONE)
    far = both & ((forward == MULTIPLE) | (reverse == MULTIPLE))
    same = both & ((forward == COINCIDENT) | (reverse == COINCIDENT))
    # A far/stayed disagreement has no signed ordinal and is recorded separately.
    regimes = {"extra_separator": _connected_regime(far & ~same, domain, independent_cells),
               "same_origin": _connected_regime(same & ~far, domain, independent_cells),
               "opposed_orders": _connected_regime(same & far, domain, independent_cells)}
    veto = any(v["spanning"] or v["dominant"] for v in regimes.values())
    return {"method": "reciprocal_native_ct", "refused": bool(veto),
            "status": "spatial_contradiction" if veto else ("no_spanning_contradiction" if both.any() else "no_resolved_pair"),
            "independent_cells": int(independent_cells.sum()),
            "eligible_sites": int(domain.sum()), "paired_orders": int(both.sum()),
            "one_separator_both": int(agreement.sum()),
            "forward_multiple": int((both & (forward == MULTIPLE)).sum()),
            "reverse_multiple": int((both & (reverse == MULTIPLE)).sum()),
            "regimes": regimes}


def assess(start, fitted, start_axis, fit_axis, start_mask, fit_mask, domain, fit_height,
           volume, origin, threshold, params, project):
    """Trace opposing normal rays at distinct local projection footprints."""
    spacing = max(1, int(np.ceil(2. * params["proj_radius_vox"] / params["dense_step_vox"])))
    indices = [np.arange(min(spacing // 2, s // 2), s, spacing) for s in domain.shape]
    ix = np.ix_(*indices)
    eligible = domain[ix]
    seeds = start_mask[ix] & fit_mask[ix] & eligible & np.isfinite(fit_height[ix])
    cf = np.full(eligible.shape, UNKNOWN, dtype=np.int8)
    cr = cf.copy()
    if seeds.any() and min(eligible.shape) >= 2:
        selected = np.zeros_like(domain)
        selected[ix] = seeds
        alignment = np.sum(start_axis * fit_axis, axis=-1)
        reverse_axis = np.where((alignment < 0)[..., None], fit_axis, -fit_axis)
        back_height, _ = project(fitted, reverse_axis, selected, start, start_mask,
                                 params["proj_radius_vox"])
        # Only centres whose local forward and reverse projected heights can
        # both be observed are allowed to support a topological veto.
        usable = selected & np.isfinite(back_height)
        local = usable[ix]
        roi = params.get("_roi_bounds_xyz")
        cf[local] = path_orders(start[usable], start_axis[usable], fit_height[usable],
                                volume, origin, threshold, params, roi)
        cr[local] = path_orders(fitted[usable], reverse_axis[usable], back_height[usable],
                                volume, origin, threshold, params, roi)
    cells = (_independent_cells(start[ix], params["proj_radius_vox"])
             & _independent_cells(fitted[ix], params["proj_radius_vox"]))
    evidence = spatial_verdict(cf, cr, eligible, cells)
    evidence["grid_stride"] = spacing
    return evidence


def check_default_vote(outcome, allow_march_fallback, start, fitted, start_axis, fit_axis,
                       start_mask, fit_mask, domain, fit_height, volume, origin, threshold,
                       params, project):
    """Add reciprocal evidence only to an accepted default-mode fit, before delivery."""
    if allow_march_fallback or not outcome["accepted"]:
        return
    spatial = assess(start, fitted, start_axis, fit_axis, start_mask, fit_mask, domain, fit_height,
                     volume, origin, threshold, params, project)
    outcome["evidence"]["reciprocal_winding"] = spatial
    if spatial["refused"]:
        reasons = [name.replace("_", " ") for name, entry in spatial["regimes"].items()
                   if entry["spanning"] or entry["dominant"]]
        outcome.update(accepted=False, verdict=-1,
                       refusal_reason="Reciprocal native CT paths contradict a single winding over "
                                      "a connected sheet patch (" + ", ".join(reasons) + ").")
