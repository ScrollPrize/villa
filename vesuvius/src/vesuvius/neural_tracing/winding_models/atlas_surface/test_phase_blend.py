"""Regression checks for the ordered sheet-graph phase writer."""

import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as sg


def test_packed_blend_matches_numpy_on_strided_crops(tmp_path):
    pytest.importorskip("numba")
    from vesuvius.neural_tracing.winding_models.atlas_surface._phase_blend import blend

    rng = np.random.default_rng(42)
    labels = rng.integers(-100, 100, 10, dtype=np.int32)
    trust = np.linspace(0, 1, len(labels), dtype=np.float32)
    tiles = []
    for i, origin in enumerate([(0, 0, 0), (2, 1, 4), (0, 2, 1), (3, 0, 3)]):
        size = (9 - i, 7 + i, 8)
        phase = rng.uniform(-90, 90, size).astype(np.float32)
        quality = rng.random(size, dtype=np.float32)
        nodes = rng.integers(-1, 4, size=size, dtype=np.int16)
        sg._save_cache_tile(tmp_path / f"t{i:07d}.sgt", phase, quality, nodes)
        bounds = [n for o, d in zip(origin, size) for n in (o, o + d)]
        tiles.append((i, *origin, *size, (True,) * 6, *bounds, i, 4))

    def records(load):
        return sg._phase_tiles(tiles, (1, 8, 2, 9, 3, 10), load, tmp_path, 1, 6)

    args = (7, 7, 7), labels, trust
    expected = sg._blend_numpy(records(sg._load_cache_tile), *args)
    result = blend(records(sg._load_cache_tile_packed), *args)
    assert np.any(expected)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_writer_ties_partial_blocks_and_empty_chunks(tmp_path, monkeypatch, dtype):
    size = (2, 2, 5)
    labels = np.array([3, -9], dtype=np.int32)
    nodes = np.zeros(size, dtype=np.int16)
    nodes[..., -1] = -1
    quality = np.ones(size, dtype=np.float32)
    quality[..., 3] = 0
    phase = np.broadcast_to(np.array([0.5, 1.5, -1.5, 0, 0], np.float32), size)
    tiles = []
    for i in (0, 1):
        sg._save_cache_tile(tmp_path / f"t{i:07d}.sgt", phase, quality, nodes)
        tiles.append((i, 0, 0, 0, *size, (False,) * 6, 0, 2, 0, 2, 0, 5, i, 1))

    for order in (tiles, tiles[::-1]):
        path = str(tmp_path / f"phase-{order[0][0]}")
        sg.ZarrWriter.create(path, shape=size, chunks=(2, 2, 2), dtype=dtype, version=2)
        ctx = dict(
            cache_tiles_dir=tmp_path,
            out_shape=size,
            chunk_size=2,
            phase_zarr_path=path,
            border_trim=0,
            ov_half=2,
            phase_dtype=dtype,
            zchunk_tiles=[order, []],
            W_n=labels,
            n_trust=np.ones(2, dtype=np.float32),
        )
        monkeypatch.setattr(sg, "_F_CTX", ctx)
        assert sg._worker_step5_write_zchunk(0) == 2
        assert sg._worker_step5_write_zchunk(1) == 0
        actual = np.asarray(sg.open_zarr(path)[:])
        expected = np.asarray(labels[order[0][0]] + (phase - np.rint(phase)), dtype=dtype)
        expected[..., 3:] = 0
        np.testing.assert_array_equal(actual, expected)


def test_blend_quantized_inliers_and_invalid_nodes():
    pytest.importorskip("numba")
    from vesuvius.neural_tracing.winding_models.atlas_surface._phase_blend import blend

    # Include adjacent representable phases on either side of the 0.35 gate,
    # every quality code, low-trust clamping and nonzero sub-epsilon weights.
    shape = (1, 1, 256)
    spans = tuple(slice(0, d) for d in shape)
    tapers = tuple(np.zeros(d, np.float32) for d in shape)
    labels = np.array([-3], np.int32)
    trust = np.array([0], np.float32)
    nodes = np.zeros(shape, np.int16)
    packed, decoded = [], []
    for i, delta in enumerate([0, 89, -89, 90, -90]):
        u = np.full(shape, delta, np.int16)
        q = np.arange(256, dtype=np.uint8).reshape(shape)
        if i:
            q = q // 2
        packed.append((spans, (u, q, nodes), tapers, 0))
        data = (u.astype(np.float32) / 256.0, q.astype(np.float32) / 255.0, nodes)
        decoded.append((spans, data, tapers, 0))
    expected = sg._blend_numpy(decoded, shape, labels, trust)
    actual = blend(packed, shape, labels, trust)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    nodes[..., -1] = 1
    with pytest.raises(IndexError):
        blend(packed, shape, labels, trust)


def test_writer_uses_numpy_when_numba_cannot_find_a_cache(monkeypatch):
    numba = pytest.importorskip("numba")
    monkeypatch.setattr(numba.config, "DISABLE_JIT", False)
    real_import = __import__
    error = "cannot cache function '_select': no locator available for file '/readonly/_phase_blend.py'"

    def import_without_cache(name, *args, **kwargs):
        if name == "_phase_blend":
            raise RuntimeError(error)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_cache)
    assert sg._phase_blender() == (sg._blend_numpy, sg._load_cache_tile)

    error = "unexpected compiler failure"
    with pytest.raises(RuntimeError, match=error):
        sg._phase_blender()
