"""Regression and parity tests for BG-only patch filtering, sparse Zarr v2/v3
and vc_reader chunk skipping, non-isotropic/non-divisible shapes, and
deterministic multi-worker scanning in find_valid_patches."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from vesuvius.models.datasets.find_valid_patches import (
    _build_zero_fill_chunk_occupancy,
    _region_has_stored_chunk,
    check_patch_chunk,
    find_valid_patches,
)


class _ChunkedArrayView:
    """In-memory chunked array wrapper compatible across Zarr v2 and v3."""

    def __init__(self, data: np.ndarray, chunks: tuple[int, ...], fill_value=0):
        self._data = np.asarray(data)
        self.shape = self._data.shape
        self.dtype = self._data.dtype
        self.ndim = self._data.ndim
        self.chunks = tuple(int(c) for c in chunks)
        self.fill_value = fill_value

    def __getitem__(self, idx):
        return self._data[idx]


def _pos_list(entries: list[dict]) -> list[tuple[int, ...]]:
    return [tuple(int(v) for v in item["start_pos"]) for item in entries]


def _write_raw_zarr_v2_array(
    array_dir: Path,
    arr: np.ndarray,
    chunks: tuple[int, ...],
    *,
    fill_value: int | float = 0,
    dimension_separator: str = ".",
    write_empty: bool = False,
) -> Path:
    """Write an uncompressed Zarr v2 array directly on disk so tests work
    identically under both zarr 2.x and zarr 3.x without version-specific kwargs."""
    array_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "zarr_format": 2,
        "shape": [int(s) for s in arr.shape],
        "chunks": [int(c) for c in chunks],
        "dtype": np.dtype(arr.dtype).str,
        "compressor": None,
        "fill_value": fill_value,
        "order": "C",
        "filters": None,
        "dimension_separator": dimension_separator,
    }
    (array_dir / ".zarray").write_text(json.dumps(meta), encoding="ascii")

    grid_ranges = [range((s + c - 1) // c) for s, c in zip(arr.shape, chunks)]
    for ck_idx in itertools.product(*grid_ranges):
        slices = tuple(
            slice(i * c, min(s, (i + 1) * c))
            for i, c, s in zip(ck_idx, chunks, arr.shape)
        )
        sub = arr[slices]
        if not write_empty and np.all(sub == fill_value):
            continue
        padded = np.full(chunks, fill_value, dtype=arr.dtype)
        pad_slices = tuple(slice(0, sub.shape[ax]) for ax in range(arr.ndim))
        padded[pad_slices] = sub
        rel_key = dimension_separator.join(str(i) for i in ck_idx)
        chunk_file = array_dir / rel_key
        chunk_file.parent.mkdir(parents=True, exist_ok=True)
        chunk_file.write_bytes(np.ascontiguousarray(padded).tobytes())
    return array_dir


def _write_sparse_zarr_v2_group(
    root_path: Path,
    levels: dict[str, np.ndarray],
    chunks: tuple[int, ...],
    dimension_separator: str = ".",
):
    root_path.mkdir(parents=True, exist_ok=True)
    (root_path / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="ascii")
    for key, arr in levels.items():
        _write_raw_zarr_v2_array(
            root_path / key,
            arr,
            chunks,
            fill_value=0,
            dimension_separator=dimension_separator,
            write_empty=False,
        )
    return zarr.open_group(str(root_path), mode="r")


def test_bg_patches_excludes_foreground_when_valid_patch_values_is_none():
    data = np.zeros((32, 32, 64), dtype=np.uint8)
    data[0:24, :, 0:32] = 1
    data[24:28, :, 0:32] = 2
    data[0:16, :, 32:64] = 2

    arr = _ChunkedArrayView(data, chunks=(32, 32, 64))
    res = find_valid_patches(
        label_arrays=[arr],
        label_names=["mixed_chunk"],
        patch_size=(32, 32, 32),
        bbox_threshold=0.5,
        label_threshold=0.1,
        num_workers=1,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        valid_patch_values=None,
        collect_bg_only=True,
    )

    assert _pos_list(res["fg_patches"]) == [(0, 0, 0)]
    assert _pos_list(res["bg_patches"]) == [(0, 0, 32)]


def test_bg_patches_2d_per_patch_filtering():
    data = np.zeros((16, 48), dtype=np.uint8)
    data[:, 0:16] = 2
    data[0:8, 16:32] = 2
    data[0:8, 32:48] = 2
    data[12, 40] = 5

    arr = _ChunkedArrayView(data, chunks=(16, 48))
    res = find_valid_patches(
        label_arrays=[arr],
        label_names=["vol2d"],
        patch_size=(16, 16),
        bbox_threshold=0.5,
        label_threshold=0.1,
        num_workers=2,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        valid_patch_values=None,
        collect_bg_only=True,
    )

    assert _pos_list(res["bg_patches"]) == [(0, 16)]


def test_bg_patches_nan_ignore_and_explicit_valid_patch_value():
    data = np.zeros((16, 16, 32), dtype=np.float32)
    data[0:8, :, 0:16] = np.nan
    data[0:8, :, 16:32] = np.nan
    data[10, 4, 20] = 1.0

    res_nan = find_valid_patches(
        label_arrays=[data],
        label_names=["nan_vol"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.5,
        label_threshold=0.1,
        num_workers=1,
        valid_patch_find_resolution=0,
        ignore_labels=[float("nan")],
        valid_patch_values=None,
        collect_bg_only=True,
    )
    assert _pos_list(res_nan["bg_patches"]) == [(0, 0, 0)]

    int_data = np.zeros((16, 16, 32), dtype=np.uint8)
    int_data[0:6, :, 0:16] = 2
    int_data[6:8, :, 0:16] = 3
    int_data[0:6, :, 16:32] = 2
    int_data[8:16, :, 16:32] = 7

    res_val = find_valid_patches(
        label_arrays=[int_data],
        label_names=["custom_val"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.2,
        label_threshold=0.1,
        num_workers=1,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        valid_patch_values=[7],
        collect_bg_only=True,
    )
    assert _pos_list(res_val["bg_patches"]) == [(0, 0, 0)]
    assert _pos_list(res_val["fg_patches"]) == [(0, 0, 16)]

    with pytest.raises(ValueError, match="valid_patch_values"):
        find_valid_patches(
            label_arrays=[int_data],
            label_names=["bad_len"],
            patch_size=(16, 16, 16),
            valid_patch_values=[],
        )


@pytest.mark.parametrize("dim_sep", [".", "/"])
def test_sparse_zarr_group_matches_dense_and_parallel_workers(tmp_path, dim_sep):
    rng = np.random.default_rng(20261210)
    lbl_l1 = np.zeros((48, 48, 48), dtype=np.uint8)
    img_l1 = np.zeros((48, 48, 48), dtype=np.uint8)

    lbl_l1[0:16, 0:16, 0:16] = 1
    img_l1[0:16, 0:16, 0:16] = rng.integers(20, 200, size=(16, 16, 16), dtype=np.uint8)
    lbl_l1[16:32, 16:32, 0:16] = 2
    img_l1[16:32, 16:32, 0:16] = rng.integers(30, 220, size=(16, 16, 16), dtype=np.uint8)
    lbl_l1[32:40, 32:40, 32:40] = 1
    lbl_l1[32:36, 32:40, 40:48] = 2
    lbl_l1[40, 40, 32] = 1
    img_l1[32:48, 32:48, 32:48] = rng.integers(40, 240, size=(16, 16, 16), dtype=np.uint8)

    lbl_l0 = np.repeat(np.repeat(np.repeat(lbl_l1, 2, axis=0), 2, axis=1), 2, axis=2)
    img_l0 = np.repeat(np.repeat(np.repeat(img_l1, 2, axis=0), 2, axis=1), 2, axis=2)

    lbl_group = _write_sparse_zarr_v2_group(
        tmp_path / f"lbl_{dim_sep.replace('/', 'slash')}.zarr",
        {"0": lbl_l0, "1": lbl_l1},
        chunks=(16, 16, 16),
        dimension_separator=dim_sep,
    )
    img_group = _write_sparse_zarr_v2_group(
        tmp_path / f"img_{dim_sep.replace('/', 'slash')}.zarr",
        {"0": img_l0, "1": img_l1},
        chunks=(16, 16, 16),
        dimension_separator=dim_sep,
    )

    occ = _build_zero_fill_chunk_occupancy(lbl_group["1"], spatial_ndim=3)
    assert occ is not None
    bitmap, spatial_chunks = occ
    assert spatial_chunks == (16, 16, 16)
    assert int(bitmap.sum()) == 3

    dense_lbl = {
        "0": _ChunkedArrayView(lbl_l0, chunks=(16, 16, 16)),
        "1": _ChunkedArrayView(lbl_l1, chunks=(16, 16, 16)),
    }
    dense_img = {
        "0": _ChunkedArrayView(img_l0, chunks=(16, 16, 16)),
        "1": _ChunkedArrayView(img_l1, chunks=(16, 16, 16)),
    }

    common_kwargs = dict(
        label_names=["scroll_vol"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.8,
        label_threshold=0.2,
        valid_patch_find_resolution=1,
        ignore_labels=[2],
        collect_bg_only=True,
        collect_unlabeled_fg=True,
        unlabeled_fg_threshold=0.05,
        unlabeled_fg_bbox_threshold=0.15,
    )

    res_dense = find_valid_patches(
        label_arrays=[dense_lbl],
        image_arrays=[dense_img],
        num_workers=1,
        **common_kwargs,
    )
    res_sparse_w1 = find_valid_patches(
        label_arrays=[lbl_group],
        image_arrays=[img_group],
        num_workers=1,
        **common_kwargs,
    )
    res_sparse_w4 = find_valid_patches(
        label_arrays=[lbl_group],
        image_arrays=[img_group],
        num_workers=4,
        **common_kwargs,
    )

    assert res_sparse_w1 == res_dense
    assert res_sparse_w4 == res_dense


def test_zarr_v3_sharded_and_vcreader_location_occupancy(tmp_path):
    # 1) Sharded Zarr v3 layout: inner chunks (8, 8, 8), outer shard (16, 16, 16) at c/0/1/1
    v3_dir = tmp_path / "sharded_v3.zarr"
    (v3_dir / "c" / "0" / "1").mkdir(parents=True)
    (v3_dir / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [32, 32, 32],
                "data_type": "uint8",
                "fill_value": 0,
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [16, 16, 16]},
                },
            }
        ),
        encoding="ascii",
    )
    (v3_dir / "c" / "0" / "1" / "1").write_bytes(b"\x01")

    # Simulate Zarr v3 Array with LocalStore(root=...) and inner chunks=(8, 8, 8)
    v3_stub = SimpleNamespace(
        shape=(32, 32, 32),
        chunks=(8, 8, 8),
        fill_value=np.uint8(0),
        store=SimpleNamespace(root=tmp_path),
        path="sharded_v3.zarr",
    )
    occ_v3 = _build_zero_fill_chunk_occupancy(v3_stub, spatial_ndim=3)
    assert occ_v3 is not None
    bmap_v3, ck_v3 = occ_v3
    assert ck_v3 == (16, 16, 16)
    assert bmap_v3.shape == (2, 2, 2)
    assert bool(bmap_v3[0, 1, 1]) is True
    # Inner sub-chunk [8:16, 24:32, 24:32] lies inside shard (0, 1, 1) -> must be True
    assert _region_has_stored_chunk(occ_v3, (8, 24, 24), (16, 32, 32)) is True
    assert _region_has_stored_chunk(occ_v3, (16, 0, 0), (32, 16, 16)) is False
    # Out-of-bounds / negative start safety
    assert _region_has_stored_chunk(occ_v3, (-8, 24, 24), (8, 32, 32)) is True
    assert _region_has_stored_chunk(occ_v3, (64, 0, 0), (80, 16, 16)) is False

    # 2) vc_reader.ZarrReader-style object (.location + 0-d ndarray fill_value)
    v2_dir = _write_raw_zarr_v2_array(
        tmp_path / "vcr_array",
        np.pad(np.ones((4, 4, 4), dtype=np.uint8), ((0, 12), (12, 0), (0, 12))),
        chunks=(8, 8, 8),
        dimension_separator="/",
    )
    vcr_stub = SimpleNamespace(
        location=str(v2_dir),
        shape=(16, 16, 16),
        chunks=(8, 8, 8),
        fill_value=np.array(0, dtype=np.uint8),
    )
    occ_vcr = _build_zero_fill_chunk_occupancy(vcr_stub, spatial_ndim=3)
    assert occ_vcr is not None
    assert int(occ_vcr[0].sum()) == 1
    assert bool(occ_vcr[0][0, 1, 0]) is True


def test_non_isotropic_patches_and_non_divisible_tail_chunks(tmp_path):
    # Shape (37, 45, 53) and chunks (13, 17, 19) are mutually non-divisible with
    # anisotropic patch_size=(8, 12, 20).
    rng = np.random.default_rng(31415)
    lbl = np.zeros((37, 45, 53), dtype=np.uint8)
    img = np.zeros((37, 45, 53), dtype=np.uint8)

    lbl[0:8, 12:24, 20:40] = 1
    img[0:8, 12:24, 20:40] = rng.integers(10, 200, size=(8, 12, 20), dtype=np.uint8)
    # BG-only anisotropic patch at (16:24, 24:36, 0:20)
    lbl[16:20, 24:36, 0:20] = 2
    # Ignore-only patch with image data at (24:32, 0:12, 20:40)
    lbl[24:32, 0:12, 20:40] = 2
    img[24:32, 0:12, 20:40] = rng.integers(30, 220, size=(8, 12, 20), dtype=np.uint8)

    lbl_dir = _write_raw_zarr_v2_array(tmp_path / "aniso_lbl.zarr", lbl, chunks=(13, 17, 19))
    img_dir = _write_raw_zarr_v2_array(tmp_path / "aniso_img.zarr", img, chunks=(13, 17, 19))
    z_lbl = zarr.open_array(str(lbl_dir), mode="r")
    z_img = zarr.open_array(str(img_dir), mode="r")
    dense_lbl = _ChunkedArrayView(lbl, chunks=(13, 17, 19))
    dense_img = _ChunkedArrayView(img, chunks=(13, 17, 19))

    for collect_unl in (False, True):
        for collect_bg in (False, True):
            kw = dict(
                label_names=["aniso_tail"],
                patch_size=(8, 12, 20),
                bbox_threshold=0.7,
                label_threshold=0.2,
                valid_patch_find_resolution=0,
                ignore_labels=[2],
                collect_bg_only=collect_bg,
                collect_unlabeled_fg=collect_unl,
            )
            r_dense = find_valid_patches(
                label_arrays=[dense_lbl],
                image_arrays=[dense_img] if collect_unl else None,
                num_workers=1,
                **kw,
            )
            r_sparse = find_valid_patches(
                label_arrays=[z_lbl],
                image_arrays=[z_img] if collect_unl else None,
                num_workers=4,
                **kw,
            )
            assert r_sparse == r_dense


def test_completely_empty_and_completely_dense_volumes(tmp_path):
    empty_dir = _write_raw_zarr_v2_array(
        tmp_path / "empty.zarr",
        np.zeros((32, 32, 32), dtype=np.uint8),
        chunks=(16, 16, 16),
    )
    dense_dir = _write_raw_zarr_v2_array(
        tmp_path / "dense.zarr",
        np.ones((32, 32, 32), dtype=np.uint8),
        chunks=(16, 16, 16),
    )
    z_empty = zarr.open_array(str(empty_dir), mode="r")
    z_dense = zarr.open_array(str(dense_dir), mode="r")

    r_empty = find_valid_patches(
        label_arrays=[z_empty],
        label_names=["empty"],
        patch_size=(16, 16, 16),
        num_workers=4,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        collect_bg_only=True,
    )
    assert r_empty == {"fg_patches": [], "bg_patches": [], "unlabeled_fg_patches": []}

    r_dense = find_valid_patches(
        label_arrays=[z_dense],
        label_names=["dense"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.95,
        label_threshold=0.95,
        num_workers=4,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        collect_bg_only=True,
    )
    assert len(r_dense["fg_patches"]) == 8
    assert r_dense["bg_patches"] == []


def test_nonzero_fill_value_disables_sparse_skip(tmp_path):
    store_dir = _write_raw_zarr_v2_array(
        tmp_path / "nonzero_fill.zarr",
        np.ones((32, 32, 32), dtype=np.uint8),
        chunks=(16, 16, 16),
        fill_value=1,
        write_empty=False,
    )
    arr = zarr.open_array(str(store_dir), mode="r")
    assert _build_zero_fill_chunk_occupancy(arr, spatial_ndim=3) is None

    res = find_valid_patches(
        label_arrays=[arr],
        label_names=["filled_ones"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.9,
        label_threshold=0.9,
        num_workers=2,
        valid_patch_find_resolution=0,
    )
    assert len(res["fg_patches"]) == 8


def test_unlabeled_image_only_sparse_and_parallel_determinism(tmp_path):
    img_l1 = np.zeros((48, 32, 32), dtype=np.uint8)
    img_l1[0:16, 0:16, 0:16] = 100
    img_l1[32:48, 16:32, 16:32] = 180
    img_l0 = np.repeat(np.repeat(np.repeat(img_l1, 2, axis=0), 2, axis=1), 2, axis=2)

    img_group = _write_sparse_zarr_v2_group(
        tmp_path / "unlabeled_img.zarr",
        {"0": img_l0, "1": img_l1},
        chunks=(16, 16, 16),
    )
    dense_img = {
        "0": _ChunkedArrayView(img_l0, chunks=(16, 16, 16)),
        "1": _ChunkedArrayView(img_l1, chunks=(16, 16, 16)),
    }

    res_dense = find_valid_patches(
        label_arrays=[None],
        label_names=["unlabeled_only"],
        patch_size=(32, 32, 32),
        num_workers=1,
        valid_patch_find_resolution=1,
        image_arrays=[dense_img],
        collect_unlabeled_fg=True,
    )
    res_w4 = find_valid_patches(
        label_arrays=[None],
        label_names=["unlabeled_only"],
        patch_size=(32, 32, 32),
        num_workers=4,
        valid_patch_find_resolution=1,
        image_arrays=[img_group],
        collect_unlabeled_fg=True,
    )
    assert res_w4 == res_dense
    assert _pos_list(res_w4["unlabeled_fg_patches"]) == [(0, 0, 0), (64, 32, 32)]


@pytest.mark.parametrize("selector", [None, 1, (1,)])
def test_multichannel_selector_matches_check_patch_chunk(selector):
    rng = np.random.default_rng(77)
    vol = np.zeros((32, 32, 32, 3), dtype=np.float32)
    vol[0:16, 0:16, 0:16, 1] = rng.uniform(0.5, 2.0, size=(16, 16, 16)).astype(np.float32)
    vol[16:32, 0:16, 0:16, :] = 9.0
    vol[16:32, 16:32, 16:32, 0] = 1.0

    candidates = [
        (z, y, x)
        for z in (0, 16)
        for y in (0, 16)
        for x in (0, 16)
    ]
    ref = check_patch_chunk(
        candidates,
        vol,
        patch_size=(16, 16, 16),
        bbox_threshold=0.5,
        label_threshold=0.2,
        channel_selector=selector,
        ignore_label=9.0,
    )
    got = find_valid_patches(
        label_arrays=[vol],
        label_names=["mc_vol"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.5,
        label_threshold=0.2,
        num_workers=2,
        valid_patch_find_resolution=0,
        channel_selectors=[selector],
        ignore_labels=[9.0],
    )
    assert _pos_list(got["fg_patches"]) == ref


def test_symlinked_chunk_dir_is_not_skipped(tmp_path):
    data = np.zeros((32, 32, 32), dtype=np.uint8)
    data[16:32] = 1
    array_dir = _write_raw_zarr_v2_array(
        tmp_path / "a.zarr", data, (16, 16, 16), dimension_separator="/"
    )
    (array_dir / "1").rename(tmp_path / "moved")
    (array_dir / "1").symlink_to(tmp_path / "moved", target_is_directory=True)

    res = find_valid_patches(
        label_arrays=[zarr.open_array(str(array_dir), mode="r")],
        label_names=["linked"],
        patch_size=(16, 16, 16),
        bbox_threshold=0.5,
        label_threshold=0.1,
        num_workers=1,
        valid_patch_find_resolution=0,
    )
    assert len(res["fg_patches"]) == 4


def test_bg_patches_multichannel_use_foreground_scan_rule():
    data = np.zeros((4, 4, 2), dtype=np.uint8)
    data[0, 0] = [2, 1]
    common = dict(
        label_names=["mc"],
        patch_size=(4, 4),
        bbox_threshold=0.5,
        label_threshold=0.1,
        num_workers=1,
        valid_patch_find_resolution=0,
        ignore_labels=[2],
        collect_bg_only=True,
    )
    res = find_valid_patches(label_arrays=[data], valid_patch_values=[1], **common)
    assert res["bg_patches"] == []

    data[0, 0] = [2, 2]
    res = find_valid_patches(label_arrays=[data], **common)
    assert _pos_list(res["bg_patches"]) == [(0, 0)]
