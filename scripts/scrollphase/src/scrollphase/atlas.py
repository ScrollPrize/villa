"""Export connected tifxyz surfaces, with explicit omissions at holes and crossings."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from .chart import chart
from .io import digest, save_sheet
from .sampling import coarsen, densify, normals, raster, read_tif
from .voxel_io import origin_xyz


def safe_grid(mesh, uv, pitch=3):
    """Make an integer-pitch grid while preserving gaps in the flattened chart."""
    dense, mask = raster(mesh.space, uv, mesh.faces)
    overlap = mask == 2
    readable = mask == 1
    breaks = np.zeros_like(readable)
    for axis in (0, 1):
        keep = np.moveaxis(readable, axis, 0)
        xyz = np.moveaxis(dense, axis, 0)
        bad = np.moveaxis(breaks, axis, 0)
        jump = keep[1:] & keep[:-1] & ((np.diff(xyz, axis=0) ** 2).sum(2) > 1.42**2)
        bad[1:] |= jump
        bad[:-1] |= jump
    safe = readable & ~nd.maximum_filter(
        overlap | breaks, size=pitch * 2 + 1, mode="constant"
    )
    g, m = coarsen(dense, safe, pitch)
    old = m.copy()
    # A slit projected between adjacent vertices can close without inverting a
    # triangle. Reject both endpoints if the intervening pixels are unsupported.
    for axis in (0, 1):
        keep = np.moveaxis(m, axis, 0)
        diff = np.diff(np.moveaxis(g, axis, 0), axis=0)
        track = np.moveaxis(safe, axis, 0)
        middle = np.ones((len(keep) - 1, keep.shape[1]), bool)
        for k in range(pitch + 1):
            middle &= track[k : k + pitch * len(middle) : pitch, ::pitch]
        bad = keep[:-1] & keep[1:] & (~middle | ((diff**2).sum(2) > (1.4 * pitch) ** 2))
        keep[1:] &= ~bad
        keep[:-1] &= ~bad
    # A point outside every remaining quad cannot contribute to trilinear rays.
    use = np.zeros_like(m)
    cells = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
    for i in (0, 1):
        for j in (0, 1):
            use[i : i + len(cells), j : j + cells.shape[1]] |= cells
    m &= use
    g[~m] = -1.0
    world = densify(g, m, pitch)
    ok = np.isfinite(world[..., 0])
    cover = safe[: len(world), : world.shape[1]]
    ref = dense[: len(world), : world.shape[1]]
    if not np.all(cover[ok]):
        raise RuntimeError("projection covers a missing sample")
    err = np.linalg.norm(ref[ok] - world[ok], axis=1)
    rec = dict(
        conflicting_pixels=int(overlap.sum()),
        jump_banks=int(breaks.sum()),
        omitted_pixels=int((readable & ~safe).sum()),
        removed_endpoints=int((old & ~m).sum()),
        dense_supported=int(ok.sum()),
        dense_shape=list(ok.shape),
        interpolation_error_p50_p95_p99_max=np.percentile(
            err, [50, 95, 99, 100]
        ).tolist(),
    )
    return g, m, rec


def export(folder, xyz, cells, voxel_um, volume_id, *, pitch=3, minimum=8, steps=22):
    """Flatten the largest edge-connected component and verify its written coordinates."""
    mesh, uv, rec = chart(xyz, cells, minimum=minimum, steps=steps)
    g, m, checks = safe_grid(mesh, uv, pitch)
    row = save_sheet(folder, g, m, pitch, voxel_um, volume_id)
    xyz2, mask, p = read_tif(folder)
    if p != pitch or not (np.array_equal(m, mask) and np.array_equal(g, xyz2)):
        raise OSError("saved mesh does not match the chart")
    for axis in (0, 1):
        ay = np.moveaxis(mask, axis, 0)
        dy = np.diff(np.moveaxis(xyz2, axis, 0), axis=0)
        if np.any(ay[1:] & ay[:-1] & ((dy**2).sum(2) > (1.4 * p) ** 2)):
            raise OSError("exported edge length exceeds limit")
    rec.update(
        **checks,
        **row,
        pitch=pitch,
        grid_shape=list(mask.shape),
        files={
            f.name: digest(np.frombuffer(f.read_bytes(), np.uint8))
            for f in folder.iterdir()
            if f.is_file()
        },
    )
    return rec


def intervals(labels, axis, ambiguous=None):
    """Find contiguous nonzero runs along an axis. Return sorted codes and their intervals."""
    if labels.dtype.kind not in "ui" or labels.ndim != 3 or axis not in (0, 1, 2):
        raise ValueError("expected a labeled 3D volume and a spatial axis")
    axes = [i for i in range(3) if i != axis]
    # Contiguous array of rays, one row per unique projected pixel.
    s = tuple(labels.shape[d] for d in axes)
    arr = np.ascontiguousarray(np.moveaxis(labels, axis, -1)).reshape(
        -1, labels.shape[axis]
    )
    fg = arr != 0
    start = fg.copy()
    start[:, 1:] &= arr[:, 1:] != arr[:, :-1]
    fg[:, :-1] &= arr[:, 1:] != arr[:, :-1]
    i, x = np.where(start)
    j, y = np.where(fg)
    if not (np.array_equal(i, j) and np.all(arr[i, x] == arr[i, y])):
        raise RuntimeError("interval alignment")
    u = arr[i, x]
    avail = np.ones(len(i), bool)
    if ambiguous is not None:
        if ambiguous.shape != labels.shape or ambiguous.dtype != bool:
            raise ValueError("ambiguity mask")
        if np.any(ambiguous):
            z = np.ascontiguousarray(np.moveaxis(ambiguous, axis, -1)).reshape(
                arr.shape
            )
            sums = z.cumsum(1, dtype="i4")
            avail = sums[i, y] == np.where(x > 0, sums[i, x - 1], 0)
    index = np.argsort(u, kind="stable")
    names, first = np.unique(u[index], return_index=True)
    prev = np.r_[first, len(index)]
    for k, name in enumerate(names):
        sub = index[prev[k] : prev[k + 1]]
        cols = i[sub]
        one = np.ones(len(cols), bool)
        one[1:] &= cols[1:] != cols[:-1]
        one[:-1] &= cols[1:] != cols[:-1]
        yield int(name), s, cols, x[sub], y[sub], one & avail[sub]


def projection(s, cols, first, last, unique, *, face="mid", step=3, max_width=28):
    """A coarse cell requires full coverage on the fine grid, including its interior."""
    if face not in ("low", "high", "mid"):
        raise ValueError("unknown face")
    if type(step) is not int or not 1 <= step <= 16:
        raise ValueError("grid step")
    keep = unique & (last > first) & (last - first + 1 <= max_width)
    surface = (
        first if face == "low" else last if face == "high" else (first + last) * 0.5
    )
    valid = np.zeros(s, bool)
    height = np.zeros(s, "f")
    valid.flat[cols[keep]] = True
    height.flat[cols[keep]] = surface[keep]
    denom = nd.gaussian_filter(valid.astype("f"), 1.45)
    target = nd.gaussian_filter(height, 1.45) / np.maximum(1.0e-6, denom)
    # Cap departure from each measured interval midpoint or selected face.
    data = np.where(valid, height + np.clip(target - height, -0.9, 0.9), np.nan).astype(
        "f"
    )
    a, b, c, d = data[:-1, :-1], data[1:, :-1], data[:-1, 1:], data[1:, 1:]
    fine = (
        (np.abs(a - b) <= 3.2)
        & (np.abs(a - c) <= 3.2)
        & (np.abs(d - b) <= 3.2)
        & (np.abs(d - c) <= 3.2)
    )
    grid = data[::step, ::step]
    h, w = grid.shape
    cells = (
        fine[: (h - 1) * step, : (w - 1) * step]
        .reshape(h - 1, step, w - 1, step)
        .all((1, 3))
    )
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]
    limit = step * 1.65
    cells &= (
        (np.abs(a - b) <= limit)
        & (np.abs(a - c) <= limit)
        & (np.abs(d - b) <= limit)
        & (np.abs(d - c) <= limit)
    )
    # Do not interpolate across contacts even if both endpoint heights are similar.
    for i in range(step + 1):
        alpha = i / step
        for j in range(step + 1):
            beta = j / step
            pred = (a * (1.0 - alpha) + b * alpha) * (1.0 - beta) + (
                c * (1.0 - alpha) + d * alpha
            ) * beta
            truth = data[i : i + (h - 1) * step : step, j : j + (w - 1) * step : step]
            cells &= np.abs(truth - pred) <= 1.75
    return grid, cells


def charts(
    labels,
    origin=(0, 0, 0),
    ambiguous=None,
    *,
    face="mid",
    step=3,
    minimum=20,
    limit=32,
):
    """Choose the strongest of three edge-connected projections for each code."""
    origin = origin_xyz(origin)
    if (
        labels.ndim != 3
        or min(labels.shape) < 4
        or labels.size > 512**3
        or labels.dtype not in (np.uint8, np.uint16)
    ):
        raise ValueError("unsigned label volume")
    if not 1 <= limit <= 2048 or minimum < 1:
        raise ValueError("surface count or size")
    sizes = np.bincount(labels.ravel())
    codes = np.arange(1, len(sizes))
    active = set(codes[np.argsort(-sizes[1:], kind="stable")[:limit]].tolist())
    best = {}
    for axis in (0, 1, 2):
        for code, shape, cols, left, right, unique in intervals(
            labels, axis, ambiguous
        ):
            if code not in active or int(unique.sum()) < minimum:
                continue
            grid, cells = projection(
                shape, cols, left, right, unique, face=face, step=step
            )
            cc, n = nd.label(cells)
            if not n:
                continue
            mass = np.bincount(cc.ravel())
            count = int(mass[1:].max())
            if count < minimum or (code in best and count <= best[code][0]):
                continue
            best[code] = (count, axis, grid, cells)
    for code, (count, axis, grid, cells) in sorted(
        best.items(), key=lambda r: (-r[1][0], r[0])
    ):
        z = np.empty((*grid.shape, 3), "f")
        z[..., axis] = grid
        r, c = (d for d in range(3) if d != axis)
        z[..., r] = np.arange(grid.shape[0])[:, None] * step
        z[..., c] = np.arange(grid.shape[1])[None, :] * step
        yield (
            code,
            axis,
            np.ascontiguousarray(z[..., ::-1] + np.asarray(origin, "f")),
            cells,
        )


def rays(path, vol, origin, *, radius=5):
    """Render the reopened mesh from the actual CT, dropping partial rays."""
    if not isinstance(radius, int) or not 0 <= radius <= 64:
        raise ValueError("ray radius")
    source, ok, pitch = read_tif(path)
    pos = densify(source, ok, pitch)
    real = pos - np.array(origin_xyz(origin), "f")
    n = normals(real)
    if vol.ndim != 3 or vol.dtype not in (np.uint8, np.uint16):
        raise ValueError("CT volume")
    good = np.isfinite(real).all(2) & np.isfinite(n).all(2)
    for side in [-radius, radius]:
        x = real + side * n
        good &= (x >= 0).all(2) & (x < np.array(vol.shape[::-1]) - 1).all(2)
    if not np.any(good):
        raise ValueError("no complete rays within the volume")
    out = np.zeros((2 * radius + 1, *good.shape), vol.dtype)
    q = real[good, ::-1]
    d = n[good, ::-1]
    for t in range(-radius, radius + 1):
        out[t + radius, good] = nd.map_coordinates(
            vol, (q + t * d).T, order=1, mode="constant", prefilter=False
        )
    return out, good
