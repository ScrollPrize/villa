"""FiberCrossingStream against a direct NumPy evaluation and against FiberCrossingSampler's crops."""
import json
import multiprocessing

import numpy as np
import pytest

vc = pytest.importorskip("vc_object_store")

PATCH, CHANNELS, SCALE, OFFSET = 4, 8, 2.0, 0.5
SHAPE = (30, 18, 20)  # ZYX tokens
CHUNKS = (5, 6, 7)


def write_array(path, data, chunks):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps(dict(
        zarr_format=2, shape=list(data.shape), chunks=list(chunks), dtype=data.dtype.str, compressor=None,
        fill_value=0, order="C", filters=None, dimension_separator=".")))
    grid = [range(0, s, c) for s, c in zip(data.shape, chunks)]
    for start in np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, data.ndim):
        block = np.zeros(chunks, data.dtype)
        part = data[tuple(slice(a, a + c) for a, c in zip(start, chunks))]
        block[tuple(slice(0, s) for s in part.shape)] = part
        (path / ".".join(str(a // c) for a, c in zip(start, chunks))).write_bytes(block.tobytes())


@pytest.fixture(scope="module")
def embedding(tmp_path_factory):
    root = tmp_path_factory.mktemp("emb") / "e.zarr"
    root.mkdir()
    (root / ".zgroup").write_text(json.dumps(dict(zarr_format=2)))
    (root / ".zattrs").write_text(json.dumps({"format": "dinovol-embeddings/1", "level": 2, "outputs": {
        "tokens": {"step_zyx": [PATCH] * 3, "origin_zyx": [0, 0, 0], "shape_zyxc": [*SHAPE, CHANNELS]}}}))
    rng = np.random.default_rng(0)
    tokens = rng.integers(-127, 128, (*SHAPE, CHANNELS), dtype=np.int8)
    scale = rng.uniform(0.5, 2.0, SHAPE).astype(np.float32)
    write_array(root / "tokens", tokens, (*CHUNKS, CHANNELS))
    write_array(root / "tokens_scale", scale, CHUNKS)
    return str(root), tokens, scale


def crossings(count=60, seed=1, samples=7):
    """Short H and V fibers (level-0 XYZ) through random crossing points, anchors on them."""
    rng = np.random.default_rng(seed)
    extent = np.array(SHAPE[::-1]) * PATCH * SCALE  # level-0 XYZ
    xyz, offset, inner, outer, a_in, a_out = [], [0], [], [], [], []
    for k in range(count):
        centre = rng.uniform(0.15, 0.85, 3) * extent
        for f, direction in enumerate((rng.normal(size=3), rng.normal(size=3))):
            direction /= np.linalg.norm(direction)
            t = np.linspace(-24, 24, samples)[:, None] * SCALE
            points = centre + t * direction + f * rng.normal(size=3) * 6 * SCALE
            xyz.append(points)
            offset.append(offset[-1] + len(points))
        inner.append(2 * k)
        outer.append(2 * k + 1)
        a_in.append(xyz[-2][samples // 2])
        a_out.append(xyz[-1][samples // 2])
    return dict(fiber_offset=np.array(offset, np.int64), fiber_xyz=np.concatenate(xyz).astype(np.float32),
                inner=np.array(inner, np.int64), outer=np.array(outer, np.int64),
                anchor_inner=np.array(a_in, np.float64), anchor_outer=np.array(a_out, np.float64))


def window_start(level_xyz, side):
    return np.clip(np.floor(level_xyz[::-1] / PATCH).astype(np.int64) - side // 2, 0, np.array(SHAPE) - side)


def segment_d2(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip((ap @ ab) / max(ab @ ab, 1e-12), 0, 1) if ab @ ab > 1e-12 else np.zeros(len(p))
    return ((ap - t[:, None] * ab) ** 2).sum(1)


def reference_pools(c, i, masks, window, reach, tokens, scale):
    level = lambda xyz: (np.asarray(xyz, np.float64) - OFFSET) / SCALE
    first = window_start(level(c["anchor_inner"][i]), window)
    local = lambda xyz: level(xyz)[..., ::-1] - first * PATCH
    size = window * PATCH
    ball, centre = size * np.sqrt(3) / 2 + 8, np.full(3, size / 2)
    def polyline(f):
        p = local(c["fiber_xyz"][c["fiber_offset"][f]:c["fiber_offset"][f + 1]].astype(np.float64))
        inside = np.linalg.norm(p - centre, axis=1) <= ball
        return [(p[k - 1], p[k]) for k in range(1, len(p)) if inside[k - 1] or inside[k]]
    a, b = local(c["anchor_inner"][i]), local(c["anchor_outer"][i])
    grid = np.stack(np.meshgrid(*[np.arange(window)] * 3, indexing="ij"), -1).reshape(-1, 3)
    centres = grid * PATCH + (PATCH - 1) / 2
    out = []
    for kind, sigma_tokens, t in masks:
        segments = dict(inner=lambda: polyline(c["inner"][i]), outer=lambda: polyline(c["outer"][i]),
                        connector=lambda: [(a, b)], connector_point=lambda: [(a + t * (b - a),) * 2])[kind]()
        d2 = np.min([segment_d2(centres, s0, s1) for s0, s1 in segments], axis=0)
        sigma = sigma_tokens * PATCH
        w = np.where(d2 <= (reach * sigma) ** 2, np.exp(-d2 / (2 * sigma ** 2)), 0)
        w /= w.sum()
        z, y, x = (grid + first).T
        out.append(((w * scale[z, y, x])[:, None] * tokens[z, y, x].astype(np.float64)).sum(0))
    return np.array(out)


def drain(stream, batch, fill):
    got = {}
    while True:
        index = np.zeros(batch, np.int64)
        buffers = fill(batch)
        n = stream.next_pools(index, *buffers) if len(buffers) == 1 else stream.next_crops(index, *buffers)
        if n == 0:
            return got
        assert 0 < n <= batch
        for j in range(n):
            assert index[j] not in got
            got[int(index[j])] = [b[j].copy() for b in buffers]


MASKS = [("inner", 1.0, 0.0), ("outer", 1.0, 0.0), ("connector", 1.0, 0.0), ("inner", 2.5, 0.0),
         ("connector_point", 1.0, 0.25)]


# 7 points: segments longer than a token; 97: many segments per token, bounded in runs by the distance search.
@pytest.mark.parametrize("slab_chunk_rows,points", [(1, 7), (8, 7), (8, 97)])
def test_pools_match_direct_evaluation(embedding, slab_chunk_rows, points):
    path, tokens, scale = embedding
    c = crossings(samples=points)
    subset = np.arange(0, len(c["inner"]), 2, dtype=np.int64)[::-1].copy()
    window, reach = 8, 4.0
    stream = vc.FiberCrossingStream(path, **c, crossings=subset, level_scale=SCALE, level_offset=OFFSET,
                                    masks=MASKS, window=window, reach=reach, workers=4, reader_threads=2,
                                    slab_chunk_rows=slab_chunk_rows)
    assert len(stream) == len(subset) and stream.channels == CHANNELS
    got = drain(stream, 7, lambda b: [np.zeros((b, len(MASKS), CHANNELS), np.float32)])
    assert sorted(got) == sorted(subset.tolist()) and stream.remaining == 0
    for i, (pools,) in got.items():
        np.testing.assert_allclose(pools, reference_pools(c, i, MASKS, window, reach, tokens, scale), rtol=1e-5, atol=1e-3)


def test_cuda_pools_match_cpu_pools(embedding):
    path, tokens, scale = embedding
    c = crossings(samples=97)
    subset = np.arange(len(c["inner"]), dtype=np.int64)
    window, reach = 8, 4.0
    def pools(**device):
        stream = vc.FiberCrossingStream(path, **c, crossings=subset, level_scale=SCALE, level_offset=OFFSET,
                                        masks=MASKS, window=window, reach=reach, workers=4, reader_threads=2,
                                        slab_chunk_rows=1, **device)
        got = drain(stream, 7, lambda b: [np.zeros((b, len(MASKS), CHANNELS), np.float32)])
        return np.stack([got[int(i)][0] for i in subset])
    try:
        on_device = pools(cuda_device=0)
    except (ValueError, RuntimeError) as error:
        if "CUDA" not in str(error):
            raise
        pytest.skip(f"no CUDA pooling here: {error}")
    np.testing.assert_allclose(on_device, pools(), rtol=1e-4, atol=1e-3)


def sampler_crops(path, c, subset, crop):
    """FiberCrossingSampler's crops. It configures the process-wide memory cache, which an earlier test of the same
    process may already have set up, so it runs in a fresh process."""
    sampler = vc.FiberCrossingSampler(path, c["fiber_offset"], c["fiber_xyz"], c["inner"], c["outer"],
                                      c["anchor_inner"], c["anchor_outer"], SCALE, OFFSET, workers=4,
                                      reader_threads=2, memory_fraction=0.01)
    return {k: np.asarray(v) for k, v in sampler.token_crops(subset, crop, 1.0).items()}


def test_crops_match_sampler(embedding):
    path, tokens, scale = embedding
    c = crossings(seed=2)
    crop, cells = 6, 6 ** 3
    subset = np.arange(len(c["inner"]), dtype=np.int64)
    stream = vc.FiberCrossingStream(path, **c, crossings=subset, level_scale=SCALE, level_offset=OFFSET, crop=crop,
                                    sigma_tokens=1.0, workers=4, reader_threads=2, slab_chunk_rows=1)
    got = drain(stream, 5, lambda b: [np.zeros((b, cells, CHANNELS), np.int8), np.zeros((b, cells), np.float32),
                                      np.zeros((b, cells, 6), np.float32)])
    assert sorted(got) == subset.tolist()
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        expected = pool.apply(sampler_crops, (path, c, subset, crop))
    for i, (t, s, g) in got.items():
        np.testing.assert_array_equal(t, expected["tokens"][i])
        np.testing.assert_array_equal(s, expected["scale"][i])
        np.testing.assert_array_equal(g, expected["geometry"][i])
        mid = ((c["anchor_inner"][i] + c["anchor_outer"][i]) / 2 - OFFSET) / SCALE
        z, y, x = window_start(mid, crop)
        np.testing.assert_array_equal(t.reshape(crop, crop, crop, CHANNELS), tokens[z:z + crop, y:y + crop, x:x + crop])


def test_rejects_bad_buffers_and_duplicates(embedding):
    path, _, _ = embedding
    c = crossings(count=4)
    with pytest.raises(ValueError):
        vc.FiberCrossingStream(path, **c, crossings=np.array([1, 1], np.int64), level_scale=SCALE,
                               level_offset=OFFSET, masks=MASKS, window=8)
    with pytest.raises(ValueError):
        vc.FiberCrossingStream(path, **c, crossings=np.array([0], np.int64), level_scale=SCALE,
                               level_offset=OFFSET, masks=MASKS, crop=6)
    stream = vc.FiberCrossingStream(path, **c, crossings=np.array([0, 1], np.int64), level_scale=SCALE,
                                    level_offset=OFFSET, masks=MASKS, window=8)
    with pytest.raises(ValueError):
        stream.next_pools(np.zeros(2, np.int64), np.zeros((1, len(MASKS), CHANNELS), np.float32))
