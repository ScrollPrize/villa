"""The Stage 2 worker of `infer_volume.py` against a plain reference that keeps every tile in memory."""
from __future__ import annotations

import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as IV


def _stage2_pairs_reference(args):
    """Stage 2 edges in the plain way: every tile stays in memory, and the pairs keep their order."""
    z_keys, prev, tids, pairs, orig, local, tile_dir, s2, overlap, thresh, _, min_conf, *_ = args
    tiles = {}
    for t in {t for k in ([] if prev is None else [prev]) + z_keys for t in tids.get(k, ())}:
        phi, band, fg = IV._load_phase_tile(Path(tile_dir) / f"t{t:07d}.bin")
        tiles[t] = phi, band.astype(np.float16), fg, np.stack(np.gradient(phi)).astype(np.float16).astype(np.float32)
    taper = IV._raised_cosine_taper_3d((s2, s2, s2), margin=max(2, overlap // 2))
    signs, offsets = [], []
    for ti, tj in (p for k in z_keys for p in pairs.get(k, ())):
        ov = IV._tile_overlap_slices(orig[ti], (s2, s2, s2), orig[tj], (s2, s2, s2))
        w = np.zeros(1, np.float32)
        if ov is not None:
            (pi, bi, fi, gi), (pj, bj, fj, gj) = (
                [a[(..., *sl)] for a in tiles[t]] for t, sl in zip((ti, tj), ov)
            )
            tap = taper[ov[0]] * taper[ov[1]]
            w = (fi & fj).astype(np.float32) * tap
        if float(w.sum()) < 4.0:
            continue
        w_band = ((bi > thresh) & (bj > thresh) & fi & fj).astype(np.float32) * tap
        w_band = w_band if float(w_band.sum()) >= 4.0 else w
        signed = float((w_band * (gi * gj).sum(axis=0)).sum())
        norm = np.sqrt((gi * gi).sum(axis=0) * (gj * gj).sum(axis=0)) + 1e-8
        sign = 1 if signed >= 0.0 else -1
        if abs(signed) / max(float((w_band * norm).sum()), 1e-8) >= min_conf:
            signs.append((local[ti], local[tj], sign, abs(signed)))
        st = (slice(None, None, 2 if pi.size >= 16384 else 1),) * 3
        diff = pi[st].astype(np.float64) - float(sign) * pj[st].astype(np.float64)
        offsets.append((ti, tj, local[ti], local[tj], sign, IV._weighted_huber_offset(diff, w[st]), float(w.sum())))
    return signs, offsets


def _stage2_stats_reference(args, t):
    """Band-weighted phase sums and binned gradient directions of one tile."""
    *_, local, tile_dir, s2, overlap, thresh, align, _, need_umb, step, n = args
    phi, band, fg = IV._load_phase_tile(Path(tile_dir) / f"t{t:07d}.bin")
    taper = IV._raised_cosine_taper_3d((s2, s2, s2), margin=max(2, overlap // 2))
    m = fg & (band > align)
    wt, ang = (band[m] * taper[m]).astype(np.float64), (2.0 * math.pi) * phi[m].astype(np.float64)
    sums = [float(v.sum()) for v in (wt * np.cos(ang), wt * np.sin(ang), wt)] if m.any() else [0.0] * 3
    if not need_umb:
        return [local[t], *sums, None]
    _, gy, gx = np.gradient(phi)
    size = np.hypot(gy, gx)
    m = fg & (band > thresh) & (size > 0.02)
    w = np.where(m, band * taper, 0.0).astype(np.float32)
    inv = np.where(m, w / np.maximum(size, 1e-6), 0.0).astype(np.float32)
    lim = (slice(None), slice(0, n * step), slice(0, n * step))
    bins = [a[lim].reshape(s2, n, step, n, step).sum(axis=(0, 2, 4)) for a in (gy * inv, gx * inv, w)]
    return [local[t], *sums, [b.astype(np.float32).tolist() for b in bins]]


def _random_stage2_args(rng, tile_dir):
    """Worker arguments for a small random layout: odd overlaps, missing tiles, empty foreground, any band of slabs."""
    s2, (nz, ny, nx) = int(rng.integers(12, 28)), rng.integers(2, 5, size=3)
    if rng.random() < 0.2:  # overlaps of 16,384 voxels and more use every second voxel for the offset
        s2, nz, ny, nx = 40, 2, 2, 2
    step = int(rng.integers(s2 // 2, s2 + 3))
    orig, grid = {}, {}
    for t, (z, y, x) in zip(rng.permutation(nz * ny * nx).tolist(), np.ndindex(nz, ny, nx)):
        if rng.random() < 0.15:
            continue
        grid[t] = z, y, x
        orig[t] = tuple(int(v) for v in np.array([z, y, x]) * step + [0, *rng.integers(0, 3, size=2)])
        zz, yy, xx = np.meshgrid(*[np.arange(s2, dtype=np.float32) + o for o in orig[t]], indexing="ij")
        phi = rng.choice([-1, 1]) * (np.hypot(yy, xx) / 5 + zz / 40)
        phi += rng.normal(0, 0.05, zz.shape) + rng.uniform(-3, 3)
        fg = (rng.random(zz.shape) < rng.choice([0.0, 0.02, 0.9])) if rng.random() < 0.5 else np.ones(zz.shape, bool)
        IV._save_phase_tile(tile_dir / f"t{t:07d}.bin", phi, rng.integers(0, 256, zz.shape), fg)
    tids, pairs = {}, {}
    for t, (z, *_) in grid.items():
        tids.setdefault(z, []).append(t)
    for ti in grid:
        for tj in grid:
            if ti < tj and max(abs(a - b) for a, b in zip(grid[ti], grid[tj])) == 1:
                pairs.setdefault(max(grid[ti][0], grid[tj][0]), []).append((ti, tj) if rng.random() < 0.5 else (tj, ti))
    first = int(rng.integers(0, nz))
    local = {t: i for i, t in enumerate(sorted(grid))}
    z_keys = [z for z in range(first, nz) if z in tids]
    prev = first - 1 if first > 0 else None
    # A threshold can be equal to a stored band value (a step of 1 / 255).
    band, align = (float(rng.choice([rng.uniform(0.1, 0.8), 0.35, rng.integers(20, 200) / 255])) for _ in range(2))
    overlap, min_conf, g_step = int(rng.integers(2, s2 // 2)), float(rng.uniform(0, 0.9)), int(rng.integers(1, 5))
    need_umb = bool(rng.random() < 0.7)
    geometry = [z_keys, prev, tids, pairs, orig, local, str(tile_dir), s2, overlap]
    return [*geometry, band, align, min_conf, need_umb, g_step, s2 // g_step]


def test_stage2_worker_matches_a_plain_reference(tmp_path, monkeypatch):
    """Exactly the same edges in the same order, and no tile is read twice."""
    rng = np.random.default_rng(0)
    read, load, n_edges = [], IV._load_phase_tile, 0
    for case in range(60):
        (tmp_path / str(case)).mkdir()
        args = _random_stage2_args(rng, tmp_path / str(case))
        if case % 5 == 0 and args[0] and args[2].get(args[0][0]):  # a tile paired with itself is an ordinary pair
            t = args[2][args[0][0]][0]
            args[3].setdefault(args[0][0], []).insert(0, (t, t))
        repeated = case % 7 == 0 and bool(args[0]) and bool(args[2].get(args[0][-1]))
        if repeated:  # a tile listed twice gives its statistics twice
            args[2][args[0][-1]].append(args[2][args[0][-1]][0])
        expected = _stage2_pairs_reference(args)
        with monkeypatch.context() as m:
            if not repeated:
                m.setattr(IV, "_load_phase_tile", lambda path: read.append(path) or load(path))
            stats, *edges = IV._stage2_zband_worker(*args)
        assert tuple(edges) == expected
        stats = [[*s[:4], None if s[4] is None else [b.tolist() for b in s[4]]] for s in stats]
        assert stats == [_stage2_stats_reference(args, t) for z in args[0] for t in args[2].get(z, ())]
        n_edges += len(expected[0]) + len(expected[1])
    assert len(read) == len(set(read)) and n_edges > 1000


def test_stage2_worker_reports_a_lost_pair(tmp_path):
    """A pair whose tile is in no loaded slab raises an error. Without tiles or slabs, the result is empty."""
    zero = np.zeros((16,) * 3)
    for t in range(2):
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", zero, zero, zero == 0)
    tids, pairs, orig, local = {0: [0], 1: [1]}, {1: [(0, 1)]}, {0: (0, 0, 0), 1: (8, 0, 0)}, {0: 0, 1: 1}
    args = [[1], None, tids, pairs, orig, local, str(tmp_path), 16, 4, 0.35, 0.45, 0.25, False, 1, 16]
    with pytest.raises(RuntimeError, match="0 of 1 tile pairs"):
        IV._stage2_zband_worker(*args)
    edges = IV._stage2_zband_worker(args[0], 0, *args[2:])[2]
    assert [e[4] for e in edges] == [1]  # two constant tiles have no direction, and they get the sign 1
    assert not any(IV._stage2_zband_worker([], 0, *args[2:]))


def test_stage2_worker_holds_little_memory(tmp_path, monkeypatch):
    """The worker keeps only the parts of tiles that it still needs, not whole layers of tiles."""
    s2, step, (nz, ny, nx) = 32, 26, (3, 8, 8)
    rng = np.random.default_rng(2)
    IV._save_phase_tile(tmp_path / "tile.bin", rng.random((s2,) * 3), np.full((s2,) * 3, 200), np.ones((s2,) * 3, bool))
    grid = dict(enumerate(np.ndindex(nz, ny, nx)))
    tids, pairs = {}, {}
    for t, (z, *_) in grid.items():
        tids.setdefault(z, []).append(t)
    for ti in grid:
        for tj in range(ti + 1, len(grid)):
            if max(abs(a - b) for a, b in zip(grid[ti], grid[tj])) == 1:
                pairs.setdefault(grid[tj][0], []).append((ti, tj))
    orig = {t: tuple(step * v for v in zyx) for t, zyx in grid.items()}
    load, held = IV._load_phase_tile, []

    def spy(_path):
        held.append(tracemalloc.get_traced_memory()[0])  # the arrays that are alive when the next tile is read
        return load(tmp_path / "tile.bin")

    monkeypatch.setattr(IV, "_load_phase_tile", spy)
    tracemalloc.start()
    try:
        geometry = [list(range(nz)), None, tids, pairs, orig, {t: t for t in grid}, str(tmp_path), s2, 12]
        IV._stage2_zband_worker(*geometry, 0.35, 0.45, 0.25, True, 2, 16)
    finally:
        tracemalloc.stop()
    layer = 13 * s2**3 * ny * nx  # one layer of complete tiles: phase, band, foreground, and gradient
    assert max(held) - held[0] < 0.3 * layer
