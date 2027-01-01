"""Offline tests for chunk-grouped Zarr intensity sampling and exact uint8 stats."""
from __future__ import annotations

import numpy as np
import pytest

from vesuvius.models.datasets import intensity_properties as ip
from vesuvius.models.datasets import intensity_sampling as isamp

zarr = pytest.importorskip("zarr")


class _CountingZarr:
    """Thin Zarr wrapper that counts __getitem__ calls and optionally forbids [:]."""

    def __init__(self, arr, *, forbid_full_slice: bool = False, fail_chunk_origin=None):
        self._arr = arr
        self.shape = arr.shape
        self.chunks = arr.chunks
        self.dtype = arr.dtype
        self.reads = 0
        self.forbid_full_slice = forbid_full_slice
        self.fail_chunk_origin = fail_chunk_origin

    def __getitem__(self, key):
        self.reads += 1
        if self.forbid_full_slice and (key == slice(None) or (isinstance(key, tuple) and all(isinstance(k, slice) and k.start is None and k.stop is None for k in key))):
            raise AssertionError("Full-volume slice [:] is forbidden for chunked Zarr fallback")
        if self.fail_chunk_origin is not None and isinstance(key, tuple) and all(isinstance(k, slice) for k in key):
            if tuple(k.start for k in key) == self.fail_chunk_origin:
                raise ValueError("simulated corrupt chunk")
        return self._arr[key]


def test_sample_from_zarr_3d_matches_pointwise_and_groups_chunks(tmp_path):
    rng = np.random.default_rng(7)
    # Non-multiple shape exercises partial edge chunks across 2x2x2 = 8 chunks
    data = rng.integers(0, 256, size=(20, 22, 24), dtype=np.uint8)
    z = zarr.open_array(str(tmp_path / "vol3d.zarr"), mode="w", shape=data.shape, chunks=(12, 12, 12), dtype=np.uint8)
    z[:] = data

    wrapper = _CountingZarr(z)
    np.random.seed(123)
    got = ip.sample_from_zarr_with_progress(wrapper, 500, vol_idx=0)

    np.random.seed(123)
    zs = np.random.randint(0, data.shape[0], size=500)
    ys = np.random.randint(0, data.shape[1], size=500)
    xs = np.random.randint(0, data.shape[2], size=500)
    want = [float(data[a, b, c]) for a, b, c in zip(zs, ys, xs)]

    assert got == want
    assert wrapper.reads <= 8


def test_sample_from_zarr_2d_and_missing_chunk_warning(tmp_path, capsys):
    rng = np.random.default_rng(11)
    data = rng.integers(0, 256, size=(20, 20), dtype=np.uint8)
    z = zarr.open_array(str(tmp_path / "vol2d.zarr"), mode="w", shape=data.shape, chunks=(10, 10), dtype=np.uint8)
    z[:] = data

    wrapper = _CountingZarr(z, fail_chunk_origin=(0, 0))
    np.random.seed(99)
    vals = ip.sample_from_zarr_with_progress(wrapper, 200, vol_idx=1)

    assert len(vals) > 0
    assert len(vals) < 200
    assert wrapper.reads <= 4
    assert "Warning: Skipping" in capsys.readouterr().out


def test_sparse_foreground_fallback_never_loads_full_volume(tmp_path):
    rng = np.random.default_rng(5)
    img_data = rng.integers(0, 256, size=(16, 16, 16), dtype=np.uint8)
    lbl_data = np.zeros_like(img_data)
    # Very sparse foreground forces fallback path after random proposals
    lbl_data[1, 2, 3] = 1
    lbl_data[10, 11, 12] = 1

    img_z = zarr.open_array(str(tmp_path / "img.zarr"), mode="w", shape=img_data.shape, chunks=(8, 8, 8), dtype=np.uint8)
    lbl_z = zarr.open_array(str(tmp_path / "lbl.zarr"), mode="w", shape=lbl_data.shape, chunks=(8, 8, 8), dtype=np.uint8)
    img_z[:] = img_data
    lbl_z[:] = lbl_data

    img_w = _CountingZarr(img_z, forbid_full_slice=True)
    lbl_w = _CountingZarr(lbl_z, forbid_full_slice=True)
    vals = ip._sample_foreground_from_zarr(img_w, lbl_w, num_samples=20, vol_idx=0)

    expected_set = {float(img_data[1, 2, 3]), float(img_data[10, 11, 12])}
    assert len(vals) == 20
    assert set(vals).issubset(expected_set)


def _store(path, data, chunks):
    z = zarr.open_array(str(path), mode="w", shape=data.shape, chunks=chunks, dtype=data.dtype)
    z[:] = data
    return z


def _one_proposal_at_a_time(img, lbl, num_samples):
    """Reference for the batched sampler: draw a voxel, keep it if labelled, stop at the quota."""
    rs = np.random.RandomState(1234)
    sampled = []
    for _ in range(max(num_samples * 20, 20000)):
        if len(sampled) == num_samples:
            break
        at = tuple(int(rs.randint(0, dim)) for dim in lbl.shape)
        if lbl[at] > 0:
            sampled.append(float(img[at]))
    return sampled


def test_foreground_quota_is_not_filled_from_the_first_chunk(tmp_path):
    # Two equal, fully labelled chunks; the image value tells which chunk a sample came from.
    img_data = np.zeros((16, 16, 32), dtype=np.uint8)
    img_data[..., 16:] = 1
    lbl_data = np.ones_like(img_data)
    img_z = _store(tmp_path / "img.zarr", img_data, (16, 16, 16))
    lbl_z = _store(tmp_path / "lbl.zarr", lbl_data, (16, 16, 16))

    vals = ip._sample_foreground_from_zarr(img_z, lbl_z, num_samples=1024, vol_idx=0)

    assert vals == _one_proposal_at_a_time(img_data, lbl_data, 1024)
    assert 400 < sum(vals) < 624


@pytest.mark.parametrize("num_samples", [150, 1024, 6000])
@pytest.mark.parametrize("shape, img_chunks, lbl_chunks", [
    ((20, 22, 24), (12, 12, 12), (8, 8, 8)),
    ((60, 70), (32, 32), (25, 25)),
])
def test_foreground_matches_one_proposal_at_a_time(tmp_path, shape, img_chunks, lbl_chunks, num_samples):
    rng = np.random.default_rng(3)
    img_data = rng.integers(0, 256, size=shape, dtype=np.uint8)
    lbl_data = (rng.random(shape) < 0.3).astype(np.uint8)
    img_w = _CountingZarr(_store(tmp_path / "img.zarr", img_data, img_chunks), forbid_full_slice=True)
    lbl_w = _CountingZarr(_store(tmp_path / "lbl.zarr", lbl_data, lbl_chunks), forbid_full_slice=True)

    vals = ip._sample_foreground_from_zarr(img_w, lbl_w, num_samples=num_samples, vol_idx=0)

    assert len(vals) == num_samples
    assert vals == _one_proposal_at_a_time(img_data, lbl_data, num_samples)


def test_sparse_foreground_fallback_matches_full_volume_sampling(tmp_path):
    rng = np.random.default_rng(13)
    img_data = rng.integers(0, 256, size=(32, 32, 32), dtype=np.uint8)
    lbl_data = np.zeros_like(img_data)
    lbl_data.reshape(-1)[rng.choice(lbl_data.size, size=40, replace=False)] = 1
    img_w = _CountingZarr(_store(tmp_path / "img.zarr", img_data, (12, 12, 12)), forbid_full_slice=True)
    lbl_w = _CountingZarr(_store(tmp_path / "lbl.zarr", lbl_data, (16, 16, 16)), forbid_full_slice=True)

    vals = ip._sample_foreground_from_zarr(img_w, lbl_w, num_samples=200, vol_idx=0)

    assert vals == ip._sample_foreground_from_numpy(img_data, lbl_data, 200)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compute_intensity_stats_uint8_matches_numpy_exactly(seed):
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 256, size=10000, dtype=np.uint8).astype(np.float32)
    got = ip._compute_intensity_stats(vals)
    want = {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "median": float(np.median(vals)),
        "percentile_00_5": float(np.percentile(vals, 0.5)),
        "percentile_99_5": float(np.percentile(vals, 99.5)),
    }
    assert got == want


def test_compute_intensity_stats_float_fallback():
    rng = np.random.default_rng(17)
    vals = rng.normal(10.0, 3.5, size=4096).astype(np.float32)
    got = ip._compute_intensity_stats(vals)
    p005, med, p995 = np.percentile(vals, [0.5, 50.0, 99.5])
    assert got["mean"] == float(np.mean(vals))
    assert got["std"] == float(np.std(vals))
    assert got["median"] == float(med)
    assert got["percentile_00_5"] == float(p005)
    assert got["percentile_99_5"] == float(p995)
    assert got["percentile_00_5"] == pytest.approx(float(np.percentile(vals, 0.5)), abs=1e-7)
    assert got["percentile_99_5"] == pytest.approx(float(np.percentile(vals, 99.5)), abs=1e-7)


def test_intensity_sampling_reexports():
    assert isamp.sample_from_zarr_with_progress is ip.sample_from_zarr_with_progress
    assert isamp.sample_volume_task is ip.sample_volume_task
    assert isamp.compute_intensity_properties_parallel is ip.compute_intensity_properties_parallel
