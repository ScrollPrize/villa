#!/usr/bin/env python3
"""snap_to_sheet.py CONCAT OUT --fields FIELDS.zarr --inputs MANIFEST: move a fitted spiral onto the papyrus sheet.

A fit follows the sheet where horizontal fibers hold it and can wander off it in between, by less than a
winding. This post-processing moves every vertex of the full-scroll concat (render_ink's concat/wLLL-HHH, with
half_in / half_out) along its own normal by a smooth scalar shift d, onto the sheet predicted by the winding
surface model (the ``band`` probability of its output store), and writes the result as a tifxyz of the same grid.

  * targets: the band ridges (local maxima above --ridge-min of the band, smoothed along the ray) on each
    vertex's normal ray. Which ridge a vertex takes is decided in rounds: the ridge nearest the current
    solution, weighted by its band value and by a Gaussian of its distance whose width shrinks round by round
    (--sigmas, in windings), so a vertex far from every ridge follows its neighbours rather than a wrong sheet.
  * patches (optional, --spliced-meshes): where a patch splice (splice_patches.py) replaced the fit, the normal
    component of its move is the target instead, with weight --patch-weight. The in-sheet part of the patch's
    move is not taken, and no step is left at patch borders.
  * anchors: vertices at horizontal fibers of the winding solve (within --anchor-near voxels, at most
    --anchor-off voxels off the surface) do not move.
  * limits, as penalties weighted --rho: the gap to the next winding outward stays above --gap-min of the fitted
    gap (no crossing), |d| stays below --shift-max windings, and d changes by at most --slope voxels between
    adjacent vertices. Membrane and thin-plate terms (--membrane, --thin-plate) keep d smooth.

The energy is minimised with L-BFGS in double precision (single precision stalls: the loss is ~1e10) on
overlapping row slabs, blended linearly across the overlaps: a per-vertex convex blend of two solutions that
both satisfy the limits. The limits are re-measured on the blended shift and written to OUT/snap.json.

Stages are cached in --work (default OUT.work) and skipped when present: geom.npz (lattice, normals, neighbours,
anchors, patch targets), rays/ (ridges per row block), d_slab_NN.npy, d.npy. OUT gets x/y/z, half_in / half_out
adjusted by the change of the gap, and the channels ``shift`` (voxels along the outward normal) and ``patched``.

All lengths are in the concat's voxels (the fit volume's base voxels). --rows A B restricts the run to a row
range (for trials); the output then holds only those rows.

  CUDA_VISIBLE_DEVICES=6 $PY snap_to_sheet.py MESHES/concat/w002-080 OUT/w002-080 --fields fields.zarr \
      --inputs spiral-inputs.json [--spliced-meshes SPLICE_RUN/meshes/fitted_TAG]
"""
import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

T0 = time.time()
RAY_ROWS = 8          # rows per cached ray block


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time() - T0:7.0f}s] {msg}', flush=True)


# ---------------------------------------------------------------- geometry

def masked_difference(p, axis):
    """Central difference of ``p`` (NaN where invalid) along ``axis``, one-sided where one neighbour is missing."""
    fwd = np.full_like(p, np.nan)
    bwd = np.full_like(p, np.nan)
    lo = [slice(None)] * p.ndim
    hi = [slice(None)] * p.ndim
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    step = p[tuple(hi)] - p[tuple(lo)]
    fwd[tuple(lo)] = step
    bwd[tuple(hi)] = step
    has_fwd, has_bwd = np.isfinite(fwd[..., 0]), np.isfinite(bwd[..., 0])
    return np.where((has_fwd & has_bwd)[..., None], fwd + bwd, np.where(has_fwd[..., None], fwd, bwd))


def outward_normals(p, axis_zyx):
    """Unit normals of the lattice ``p`` (R, C, 3 ZYX, NaN where invalid), pointing away from the umbilicus
    ``axis_zyx`` (N, 3, sorted by z) in the yx plane; NaN where undefined."""
    n = np.cross(masked_difference(p, 1), masked_difference(p, 0))
    with np.errstate(invalid='ignore', divide='ignore'):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    centre = np.stack([np.interp(p[..., 0], axis_zyx[:, 0], axis_zyx[:, k]) for k in (1, 2)], -1)
    return n * np.sign(((p[..., 1:] - centre) * n[..., 1:]).sum(-1))[..., None]


def read_concat(concat, rows):
    """The concat's vertices (ZYX float64, NaN where invalid), half_in, half_out, validity and the surface."""
    from vc_reader import images, tifxyz
    surface = tifxyz.read(concat, mask=False)
    p = np.asarray(surface.xyz, np.float64)[..., ::-1]
    half = [np.asarray(images.read(os.path.join(concat, f'{name}.tif')), np.float64) for name in ('half_in', 'half_out')]
    r0, r1 = rows
    p, half = np.array(p[r0:r1]), [h[r0:r1] for h in half]
    valid = np.asarray(surface.valid)[r0:r1] & (half[0] > 0) & (half[1] > 0)
    p[~valid] = np.nan
    return p, half[0], half[1], valid, surface


def winding_of(name):
    m = re.match(r'w(\d+)_', name)
    return int(m.group(1)) if m else None


def patch_targets(spliced_meshes, concat, p, n, valid, rows):
    """Normal component of (spliced - plain) per vertex, NaN where the splice left the fit alone. The splice
    run's plain winding meshes must be the concat's columns, outermost winding first (render_ink's order)."""
    from vc_reader import tifxyz
    m = re.fullmatch(r'w(\d+)-(\d+)', os.path.basename(concat.rstrip('/')))
    if not m:
        raise SystemExit(f'{concat}: cannot tell the windings from the name (expected wLLL-HHH)')
    lo, hi = int(m.group(1)), int(m.group(2))
    plain, spliced = {}, {}
    for name in sorted(os.listdir(spliced_meshes)):
        w = winding_of(name)
        if w is not None and lo <= w <= hi:
            (spliced if '_spliced' in name else plain)[w] = os.path.join(spliced_meshes, name)
    target = np.full(valid.shape, np.nan, np.float32)
    column = 0
    for w in range(hi, lo - 1, -1):
        if w not in plain or w not in spliced:
            raise SystemExit(f'{spliced_meshes}: winding {w} lacks a plain or a _spliced mesh')
        a = np.asarray(tifxyz.read(plain[w], mask=False).xyz, np.float64)[rows[0]:rows[1], :, ::-1]
        b_surface = tifxyz.read(spliced[w], mask=False)
        b = np.asarray(b_surface.xyz, np.float64)[rows[0]:rows[1], :, ::-1]
        cols = slice(column, column + a.shape[1])
        column += a.shape[1]
        if column > valid.shape[1]:
            break
        v = valid[:, cols]
        if not np.allclose(a[v], p[:, cols][v], atol=1e-3):
            raise SystemExit(f'{plain[w]} is not columns {cols.start}-{cols.stop} of {concat}')
        move = b - p[:, cols]
        moved = v & np.asarray(b_surface.valid)[rows[0]:rows[1]] & (np.linalg.norm(move, axis=-1) > 0)
        target[:, cols] = np.where(moved, (move * n[:, cols]).sum(-1), np.nan)
    if column != valid.shape[1]:
        raise SystemExit(f'{spliced_meshes}: windings {lo}-{hi} have {column} columns, the concat {valid.shape[1]}')
    return target


def read_h_fiber_points(inputs, fit_scale, z_range, work):
    """Points of the winding solve's horizontal fibers (N, 3 ZYX in base voxels, sorted by z) and the umbilicus."""
    from fiber_solve_inputs import read_winding_solve
    from fit_session import load_input_manifest
    from umbilicus import json_umbilicus_zyx
    scroll, paths = load_input_manifest(inputs, cache_directory=os.path.join(work, 'cache'))
    axis = json_umbilicus_zyx(paths.umbilicus) * float(scroll.umbilicus_coordinate_scale)
    solve = read_winding_solve(
        fibers_path=paths.winding_solve_fibers, run_store_path=paths.winding_solve_run_store,
        run_uuid=paths.winding_solve_run_uuid, volume_uuid=paths.volume_uuid, fit_scale=fit_scale,
        axis_xyz=axis[:, ::-1], spiral_outward_sense=scroll.spiral_outward_sense,
        z_window=(z_range[0] / fit_scale - 10, z_range[1] / fit_scale + 10), min_point_spacing=4.0,
        constraint_cut_turns=None)
    for line in solve.report():
        log(line)
    points = np.asarray(solve.zyx, np.float64)[np.asarray(solve.family)[np.asarray(solve.point_fiber)] == 0] * fit_scale
    return points[np.argsort(points[:, 0])], axis


def neighbours_and_anchors(p, n, half_in, half_out, valid, h_points, a, workers):
    """Per vertex: the flat index of the vertex one winding outward / inward (-1: none), the gap the crossing
    limit uses, and whether a horizontal fiber anchors it.

    Strict rule (also used to adjust half_in / half_out): a vertex within --neighbour-near of
    p +- n * 2 * half. Where that finds no outward vertex, the crossing limit falls back to the nearest vertex
    within half a gap of that point and at least 0.3 gap outward, with its measured normal distance as the gap."""
    from scipy.spatial import cKDTree
    rows, cols = valid.shape
    out_idx = np.full((rows, cols), -1, np.int32)
    in_idx = out_idx.copy()
    limit_idx = out_idx.copy()
    limit_gap = np.where(valid, 2 * half_out, 1.0)
    anchor = np.zeros((rows, cols), bool)
    block, margin = 96, 12
    for r0 in range(0, rows, block):
        r1 = min(r0 + block, rows)
        m0, m1 = max(r0 - margin, 0), min(r1 + margin, rows)
        v = valid[m0:m1]
        if not v.any() or not valid[r0:r1].any():
            continue
        ids = (np.arange(m0, m1)[:, None] * cols + np.arange(cols)[None, :])[v]
        points, normals = p[m0:m1][v], n[m0:m1][v]
        tree = cKDTree(points)
        inner = valid[r0:r1]
        q, qn = p[r0:r1][inner], n[r0:r1][inner]
        gap_out, gap_in = 2 * half_out[r0:r1][inner], 2 * half_in[r0:r1][inner]

        dist, j = tree.query(q + qn * gap_out[:, None], workers=workers)
        strict = dist < a.neighbour_near
        measured = ((points[j] - q) * qn).sum(-1)
        loose = ~strict & (dist < np.maximum(a.neighbour_near, 0.5 * gap_out)) & (measured > 0.3 * gap_out)
        out_idx[r0:r1][inner] = np.where(strict, ids[j], -1)
        limit_idx[r0:r1][inner] = np.where(strict | loose, ids[j], -1)
        limit_gap[r0:r1][inner] = np.where(loose, measured, gap_out)
        dist, j = tree.query(q - qn * gap_in[:, None], workers=workers)
        in_idx[r0:r1][inner] = np.where(dist < a.neighbour_near, ids[j], -1)

        z0, z1 = np.nanmin(p[r0:r1, :, 0]) - 20, np.nanmax(p[r0:r1, :, 0]) + 20
        h = h_points[np.searchsorted(h_points[:, 0], z0):np.searchsorted(h_points[:, 0], z1)]
        if len(h):
            dist, j = tree.query(h, workers=workers)
            off = ((h - points[j]) * normals[j]).sum(-1)
            hit = ids[j[(dist < a.anchor_near) & (np.abs(off) < a.anchor_off)]]
            hit = hit[(hit // cols >= r0) & (hit // cols < r1)]
            anchor.reshape(-1)[hit] = True
    return out_idx, in_idx, limit_idx, limit_gap, anchor


# ---------------------------------------------------------------- band ridges along the normal rays

def find_ridges(band, t, count, ridge_min):
    """The ``count`` ridges of ``band`` (N, len(t): band probability along each ray at offsets ``t``) nearest
    t = 0: offsets and smoothed band values (N, count), NaN-padded. A ridge is a local maximum above
    ``ridge_min`` of the band smoothed with a 5-tap triangle."""
    k = np.array([1, 2, 3, 2, 1], np.float32)
    k /= k.sum()
    padded = np.pad(band, ((0, 0), (2, 2)), mode='edge')
    smooth = sum(k[i] * padded[:, i:i + band.shape[1]] for i in range(5))
    peak = (smooth[:, 1:-1] > smooth[:, :-2]) & (smooth[:, 1:-1] >= smooth[:, 2:]) & (smooth[:, 1:-1] > ridge_min)
    ray, sample = np.nonzero(peak)
    sample += 1
    order = np.lexsort((np.abs(t[sample]), ray))
    ray, sample = ray[order], sample[order]
    first = np.r_[0, np.flatnonzero(np.diff(ray)) + 1]
    rank = np.arange(len(ray)) - np.repeat(first, np.diff(np.r_[first, len(ray)]))
    keep = rank < count
    offsets = np.full((len(band), count), np.nan, np.float32)
    values = offsets.copy()
    offsets[ray[keep], rank[keep]] = t[sample[keep]]
    values[ray[keep], rank[keep]] = smooth[ray[keep], sample[keep]]
    return offsets, values


def ray_block(job):
    """Ridges for one block of rows, written to the cache; rays of invalid vertices stay NaN."""
    path, p, n, fields, a = job
    if os.path.exists(path):
        return path
    from vc_reader.reader import ZarrReader
    with open(os.path.join(fields, '.zattrs')) as stream:
        factor = 2.0 ** json.load(stream)['volume_scale']
    band = ZarrReader.open(os.path.join(fields, 'band'), threads=a.reader_threads)
    t = np.arange(-a.ray_half, a.ray_half + 0.1, a.ray_step)
    ok = np.isfinite(p).all(-1) & np.isfinite(n).all(-1)
    offsets = np.full((len(p), a.ridges), np.nan, np.float32)
    values = offsets.copy()
    pv, nv = p[ok], n[ok]
    for c in range(0, len(pv), 100000):
        q = pv[c:c + 100000, None, :] + t[None, :, None] * nv[c:c + 100000, None, :]
        # band voxel centres: index = (base + 0.5) / factor - 0.5
        sampled = band.sample((q + 0.5) / factor - 0.5, order=1) / 255.0
        o, v = find_ridges(sampled.astype(np.float32), t, a.ridges, a.ridge_min)
        idx = np.flatnonzero(ok)[c:c + 100000]
        offsets[idx], values[idx] = o, v
    np.savez(path + '.tmp.npz', offsets=offsets, values=values)
    os.replace(path + '.tmp.npz', path)
    return path


def ray_path(work, k):
    return os.path.join(work, 'rays', f'b{k:04d}.npz')


def cast_rays(work, p, n, a):
    rows = p.shape[0]
    os.makedirs(os.path.join(work, 'rays'), exist_ok=True)
    jobs = [(ray_path(work, k), p[r:r + RAY_ROWS].reshape(-1, 3), n[r:r + RAY_ROWS].reshape(-1, 3), a.fields, a)
            for k, r in enumerate(range(0, rows, RAY_ROWS)) if not os.path.exists(ray_path(work, k))]
    log(f'rays: {len(jobs)} row blocks to sample')
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(ray_block, jobs)):
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                log(f'rays: {i + 1}/{len(jobs)}')


def load_rays(work, r0, r1, cols):
    blocks = [np.load(ray_path(work, k)) for k in range(r0 // RAY_ROWS, (r1 - 1) // RAY_ROWS + 1)]
    off = r0 - (r0 // RAY_ROWS) * RAY_ROWS
    stack = lambda key: np.concatenate([b[key] for b in blocks]).reshape(-1, cols, blocks[0][key].shape[-1])
    return stack('offsets')[off:off + r1 - r0], stack('values')[off:off + r1 - r0]


# ---------------------------------------------------------------- solve

def solve_slab(ridge_t, ridge_v, gap_out, gap_in, limit_gap, anchor, limit_idx, patch, a, device, say=None):
    """The shift (R, C float64 numpy) of one slab. ``limit_idx`` holds slab-local flat indices (-1: none);
    ``patch`` is NaN where no patch target applies. Vertices with no ridge and no patch carry no data term."""
    import torch
    as_t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)
    ridge_t, ridge_v, gap_out, gap_in, patch = map(as_t, (ridge_t, ridge_v, gap_out, gap_in, patch))
    limit_gap = as_t(limit_gap).reshape(-1)
    pitch = 0.5 * (gap_out + gap_in)
    free = ~torch.as_tensor(np.asarray(anchor), dtype=torch.bool, device=device)
    idx = torch.as_tensor(np.asarray(limit_idx), dtype=torch.long, device=device).reshape(-1)
    has_limit = idx >= 0
    idx = idx.clamp(min=0)
    usable = torch.isfinite(ridge_t) & (ridge_t.abs() <= a.shift_max * pitch[..., None])
    patched = torch.isfinite(patch)

    def select(current, sigma):
        cost = torch.where(usable, (ridge_t - current[..., None]).abs(), torch.full_like(ridge_t, 1e9))
        c, k = cost.min(-1)
        target = torch.nan_to_num(torch.gather(ridge_t, -1, k[..., None])[..., 0])
        value = torch.nan_to_num(torch.gather(ridge_v, -1, k[..., None])[..., 0])
        weight = torch.where(c < 1e8, value * torch.exp(-0.5 * (c / (sigma * pitch)) ** 2), torch.zeros_like(c))
        return torch.where(patched, patch, target), torch.where(patched, torch.full_like(weight, a.patch_weight), weight)

    def terms(d, target, weight):
        data = (weight * (d - target) ** 2).sum()
        dc, dr = d[:, 1:] - d[:, :-1], d[1:] - d[:-1]
        membrane = (dc ** 2).sum() + (dr ** 2).sum()
        plate = (((dc[:, 1:] - dc[:, :-1]) ** 2).sum() + ((dr[1:] - dr[:-1]) ** 2).sum()
                 + 2 * ((dc[1:] - dc[:-1]) ** 2).sum())
        flat = d.reshape(-1)
        room = limit_gap + flat[idx] - flat
        order = (torch.relu(a.gap_min * limit_gap - room)[has_limit] ** 2).sum()
        bound = (torch.relu(d.abs() - a.shift_max * pitch) ** 2).sum()
        slope = (torch.relu(dc.abs() - a.slope) ** 2).sum() + (torch.relu(dr.abs() - a.slope) ** 2).sum()
        return data, membrane, plate, order, bound, slope

    u = torch.zeros(pitch.shape, device=device, dtype=torch.float64, requires_grad=True)
    for round_index, sigma in enumerate(a.sigmas):
        with torch.no_grad():
            target, weight = select(u * free, sigma)
        opt = torch.optim.LBFGS([u], lr=1.0, max_iter=a.iterations, history_size=30, line_search_fn='strong_wolfe',
                                tolerance_grad=1e-6, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            data, membrane, plate, order, bound, slope = terms(u * free, target, weight)
            energy = data + a.membrane * membrane + a.thin_plate * plate + a.rho * (order + bound + slope)
            energy.backward()
            return energy

        opt.step(closure)
        if say:
            with torch.no_grad():
                v = [float(x) for x in terms(u * free, target, weight)]
            say('  round %d sigma %.2f: data %.3g membrane %.3g plate %.3g order %.3g bound %.3g slope %.3g'
                % (round_index, sigma, *v))
    return (u * free).detach().cpu().numpy()


def slab_starts(rows, length, overlap):
    if rows <= length:
        return [0], rows
    count = math.ceil((rows - overlap) / (length - overlap))
    return [int(round(s)) for s in np.linspace(0, rows - length, count)], length


def blend_weights(start, length, rows, overlap):
    """Per-row weight of a slab: a linear ramp over ``overlap`` rows at each side that meets another slab."""
    r = np.arange(length)
    up = (r + 0.5) / overlap if start > 0 else np.ones(length)
    down = (length - r - 0.5) / overlap if start + length < rows else np.ones(length)
    return np.clip(np.minimum(up, down), 0, 1)


def solve(work, g, a, device):
    valid = g['valid']
    rows, cols = valid.shape
    gap_out = np.where(valid, 2 * g['half_out'], 1.0)
    gap_in = np.where(valid, 2 * g['half_in'], 1.0)
    starts, length = slab_starts(rows, a.slab_rows, a.slab_overlap)
    log(f'solve: {len(starts)} slabs of {length} rows at {starts}')
    for s, r0 in enumerate(starts):
        path = os.path.join(work, f'd_slab_{s:02d}.npy')
        if os.path.exists(path):
            continue
        r1 = r0 + length
        ridge_t, ridge_v = load_rays(work, r0, r1, cols)
        idx = g['limit_idx'][r0:r1].astype(np.int64)
        idx = np.where((idx >= r0 * cols) & (idx < r1 * cols), idx - r0 * cols, -1)
        log(f'slab {s}: rows {r0}-{r1}')
        d = solve_slab(ridge_t, ridge_v, gap_out[r0:r1], gap_in[r0:r1], g['limit_gap'][r0:r1], g['anchor'][r0:r1],
                       idx, g['patch'][r0:r1], a, device, say=log)
        np.save(path + '.tmp.npy', d.astype(np.float32))
        os.replace(path + '.tmp.npy', path)
    total = np.zeros((rows, cols))
    weight = np.zeros((rows, 1))
    for s, r0 in enumerate(starts):
        w = blend_weights(r0, length, rows, a.slab_overlap)[:, None]
        total[r0:r0 + length] += w * np.load(os.path.join(work, f'd_slab_{s:02d}.npy'))
        weight[r0:r0 + length] += w
    d = total / weight
    d[~valid] = 0
    return d


def report(g, d):
    """The limits and the patch agreement, measured on the final shift."""
    valid, anchor, patch = g['valid'], g['anchor'], g['patch']
    flat = d.reshape(-1)
    idx = g['limit_idx'].reshape(-1)
    has = (idx >= 0) & valid.reshape(-1)
    gap = g['limit_gap'].reshape(-1)[has].astype(np.float64)
    room = (gap + flat[idx[has]] - flat[has]) / gap
    pitch = np.where(valid, g['half_out'] + g['half_in'], 1.0)
    relative = (np.abs(d) / pitch)[valid]
    dc = np.abs(np.diff(d, axis=1))[valid[:, 1:] & valid[:, :-1]]
    dr = np.abs(np.diff(d, axis=0))[valid[1:] & valid[:-1]]
    pct = lambda x, q: [float(v) for v in np.percentile(x, q)] if len(x) else []
    rep = {
        'vertices_valid': int(valid.sum()),
        'anchored_share': float(anchor[valid].mean()),
        'patch_target_share': float(np.isfinite(patch)[valid].mean()),
        'crossing_limit_share': float(has.sum() / max(valid.sum(), 1)),
        'shift_voxels_abs_pct_50_90_99_100': pct(np.abs(d[valid]), [50, 90, 99, 100]),
        'shift_windings_abs_pct_50_90_99_99.9_100': pct(relative, [50, 90, 99, 99.9, 100]),
        'shift_over_one_winding_share': float((relative > 1).mean()),
        'remaining_gap_fraction_pct_0_0.01_0.1_1': pct(room, [0, 0.01, 0.1, 1]),
        'crossings': int((room <= 0).sum()),
        'adjacent_change_voxels_max_columns_rows': [float(dc.max()) if len(dc) else 0.0, float(dr.max()) if len(dr) else 0.0],
        'adjacent_change_over_10_voxels_share': float((dc > 10).mean()) if len(dc) else 0.0,
        'anchor_max_abs_shift': float(np.abs(d[anchor]).max()) if anchor.any() else 0.0,
    }
    at_patch = np.isfinite(patch) & ~anchor & valid
    if at_patch.any():
        rep['distance_to_patch_voxels_pct_50_90_99'] = pct(np.abs(d - patch)[at_patch], [50, 90, 99])
    return rep


# ---------------------------------------------------------------- output

def adjusted_half(half, idx, d, valid, sign):
    """half_in / half_out after the shift: the gap to the neighbour winding changes by the difference of shifts."""
    half = np.where(valid, half, -1.0)
    m = (idx >= 0) & valid
    half[m] = np.maximum(half[m] + 0.5 * sign * (d.reshape(-1)[idx[m]] - d[m]), 0.05)
    return half.astype(np.float32)


def write_output(out, surface, g, d, a):
    from vc_reader import tifxyz
    valid = g['valid']
    q = np.where(valid[..., None], g['p'].astype(np.float64) + d[..., None] * g['n'].astype(np.float64), -1.0)
    extra = dict(surface.extra or {})
    extra['snap_to_sheet'] = {'concat': os.path.abspath(a.concat), 'fields': os.path.abspath(a.fields),
                              'spliced_meshes': os.path.abspath(a.spliced_meshes) if a.spliced_meshes else None,
                              'rows': list(a.rows) if a.rows else None}
    name = os.path.basename(out.rstrip('/'))
    if 'name' in extra:
        extra['name'] = name
    snapped = tifxyz.Surface(np.ascontiguousarray(q[..., ::-1], np.float32), None, surface.scale, name, None, None, extra, '')
    tifxyz.write(out, snapped, compression='none', mask=False, channels={
        'half_in': adjusted_half(g['half_in'].astype(np.float64), g['in_idx'], d, valid, -1.0),
        'half_out': adjusted_half(g['half_out'].astype(np.float64), g['out_idx'], d, valid, 1.0),
        'shift': np.where(valid, d, 0).astype(np.float32),
        'patched': (np.isfinite(g['patch']) & valid).astype(np.float32)})


# ---------------------------------------------------------------- main

def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('concat', help='full-scroll concat tifxyz with half_in / half_out')
    ap.add_argument('out', help='tifxyz to write (refused if it exists)')
    ap.add_argument('--fields', required=True, help="winding surface model output store (its 'band' array)")
    ap.add_argument('--inputs', required=True, help='the fit\'s input manifest (umbilicus, winding solve)')
    ap.add_argument('--fit-scale', type=float, default=4.0, help='base voxels per fit voxel of the winding solve read')
    ap.add_argument('--spliced-meshes', default=None, help='meshes dir of a splice run of the same fit: patch targets')
    ap.add_argument('--work', default=None, help='stage cache (default OUT.work)')
    ap.add_argument('--rows', type=int, nargs=2, default=None, metavar=('A', 'B'), help='only concat rows A..B-1')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=8, help='processes sampling the band')
    ap.add_argument('--reader-threads', type=int, default=2, help='reader threads per sampling process')
    ap.add_argument('--ray-half', type=float, default=120.0, help='ray half length, voxels')
    ap.add_argument('--ray-step', type=float, default=2.0)
    ap.add_argument('--ridges', type=int, default=5, help='ridges kept per ray (nearest first)')
    ap.add_argument('--ridge-min', type=float, default=0.5, help='smoothed band probability a ridge needs')
    ap.add_argument('--neighbour-near', type=float, default=15.0)
    ap.add_argument('--anchor-near', type=float, default=15.0)
    ap.add_argument('--anchor-off', type=float, default=6.0)
    ap.add_argument('--membrane', type=float, default=0.08)
    ap.add_argument('--thin-plate', type=float, default=1.6)
    ap.add_argument('--rho', type=float, default=3000.0, help='weight of the limits')
    ap.add_argument('--slope', type=float, default=12.0, help='largest change of the shift between adjacent vertices, voxels')
    ap.add_argument('--gap-min', type=float, default=0.4, help='smallest remaining gap, as a fraction of the fitted gap')
    ap.add_argument('--shift-max', type=float, default=0.9, help='largest shift, in windings')
    ap.add_argument('--patch-weight', type=float, default=30.0)
    ap.add_argument('--sigmas', type=lambda s: tuple(float(x) for x in s.split(',')), default=(0.5, 0.35, 0.25, 0.15, 0.15),
                    help='comma list: ridge selection width per round, in windings')
    ap.add_argument('--iterations', type=int, default=400, help='L-BFGS iterations per round')
    ap.add_argument('--slab-rows', type=int, default=224)
    ap.add_argument('--slab-overlap', type=int, default=64)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.concat, a.out = a.concat.rstrip('/'), a.out.rstrip('/')
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists; remove it first')
    work = a.work or a.out + '.work'
    os.makedirs(work, exist_ok=True)
    geom = os.path.join(work, 'geom.npz')
    from vc_reader import tifxyz
    if not os.path.exists(geom):
        rows = tuple(a.rows) if a.rows else (0, tifxyz.stored_shape(a.concat)[0])
        p, half_in, half_out, valid, surface = read_concat(a.concat, rows)
        log(f'concat: {valid.shape[0]} x {valid.shape[1]} vertices, {valid.mean():.1%} valid')
        h_points, axis = read_h_fiber_points(a.inputs, a.fit_scale, (np.nanmin(p[..., 0]), np.nanmax(p[..., 0])), work)
        n = outward_normals(p, axis)
        valid &= np.isfinite(n).all(-1)
        patch = (patch_targets(a.spliced_meshes, a.concat, p, n, valid, rows) if a.spliced_meshes
                 else np.full(valid.shape, np.nan, np.float32))
        out_idx, in_idx, limit_idx, limit_gap, anchor = neighbours_and_anchors(p, n, half_in, half_out, valid, h_points, a, a.workers)
        log(f'anchored {anchor.sum() / valid.sum():.1%}, patch targets {np.isfinite(patch).sum() / valid.sum():.1%}, '
            f'crossing limit on {(limit_idx >= 0).sum() / valid.sum():.1%} of valid vertices')
        np.savez(geom + '.tmp.npz', p=p.astype(np.float32), n=n.astype(np.float32), half_in=half_in.astype(np.float32),
                 half_out=half_out.astype(np.float32), valid=valid, out_idx=out_idx, in_idx=in_idx, limit_idx=limit_idx,
                 limit_gap=limit_gap.astype(np.float32), anchor=anchor, patch=patch)
        os.replace(geom + '.tmp.npz', geom)
    else:
        surface = tifxyz.read(a.concat, mask=False)
    g = dict(np.load(geom))
    cast_rays(work, g['p'].astype(np.float64), g['n'].astype(np.float64), a)
    d_path = os.path.join(work, 'd.npy')
    if os.path.exists(d_path):
        d = np.load(d_path).astype(np.float64)
    else:
        import torch
        d = solve(work, g, a, torch.device(a.device))
        np.save(d_path, d.astype(np.float32))
    rep = report(g, d)
    log(json.dumps(rep, indent=1))
    write_output(a.out, surface, g, d, a)
    with open(os.path.join(a.out, 'snap.json'), 'w') as stream:
        json.dump(rep, stream, indent=1)
    log(f'done: {a.out}')


if __name__ == '__main__':
    main()
