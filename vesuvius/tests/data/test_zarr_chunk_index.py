import json
import os

import numpy as np
import pytest
from vc_reader.reader import ZarrWriter

from vesuvius.data.vc_dataset import VCDataset
from vesuvius.data.zarr_chunk_index import ENV_OVERRIDE_URL, build_chunk_occupancy, compute_patch_non_empty_mask


def test_sidecar_cache_hit_is_materialized_to_override(tmp_path, monkeypatch):
    array_path = tmp_path / "volume.zarr" / "0"
    array_path.mkdir(parents=True)
    (array_path / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": [4, 4, 4],
                "chunks": [2, 2, 2],
                "dtype": "|u1",
                "compressor": None,
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
            }
        ),
        encoding="ascii",
    )
    (array_path / "0.0.0").write_bytes(b"non-empty")

    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    first = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )
    assert first is not None
    assert (array_path / ".chunk_occupancy.npz").exists()

    override = tmp_path / "shared" / "chunk-occupancy.npz"
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(override))
    second = build_chunk_occupancy(
        str(array_path),
        chunks=(2, 2, 2),
        shape=(4, 4, 4),
        use_cache=True,
    )

    assert second is not None
    assert second.shape == first.shape
    assert override.exists()


SHAPE = (20, 12, 16)  # the last shard along each axis is cut by the volume's edge
CHUNK = (2, 2, 2)


def _v3_volume(path, *, shards=(8, 8, 8), shape=SHAPE, fill_value=0, separator="/"):
    """A volume with data in four chunks: one alone in its shard, two in one shard, one at the far corner."""
    array = ZarrWriter.create(path, shape=shape, chunks=(1,) * (len(shape) - 3) + CHUNK, dtype=np.uint8, version=3,
                              shards=shards, separator=separator, fill_value=fill_value)
    volume = np.full(shape, fill_value, dtype=np.uint8)
    for z, y, x in ((0, 0, 0), (8, 2, 10), (10, 6, 8), (18, 10, 14)):
        volume[..., z, y, x] = 7
        array[..., z, y, x] = 7
    return array, volume


def _index(path, shape=SHAPE, **kwargs):
    chunks = (1,) * (len(shape) - 3) + CHUNK
    return build_chunk_occupancy(str(path), chunks=chunks, shape=shape, **{"use_cache": False, **kwargs})


def _blocks_with_data(volume):
    z, y, x = (n // c for n, c in zip(SHAPE, CHUNK))
    return volume.reshape(-1, z, 2, y, 2, x, 2).any(axis=(0, 2, 4, 6))


@pytest.mark.parametrize("shards", [None, (8, 8, 8)])
@pytest.mark.parametrize("separator", ["/", "."])
def test_v3_occupancy_marks_exactly_the_stored_chunks(tmp_path, shards, separator):
    _, volume = _v3_volume(tmp_path / "0", shards=shards, separator=separator)
    occupancy = _index(tmp_path / "0")
    assert occupancy.sum() == 4
    np.testing.assert_array_equal(occupancy, _blocks_with_data(volume))


def test_v3_occupancy_joins_the_channels(tmp_path):
    shape = (2, *SHAPE)
    array, volume = _v3_volume(tmp_path / "0", shards=(1, 8, 8, 8), shape=shape)
    array[1, 4, 4, 4] = volume[1, 4, 4, 4] = 7  # in one channel only
    np.testing.assert_array_equal(_index(tmp_path / "0", shape), _blocks_with_data(volume))


def test_v3_mask_keeps_every_patch_with_data(tmp_path):
    _, volume = _v3_volume(tmp_path / "0")
    patch = (5, 4, 6)  # not a multiple of the chunk: patches straddle stored and absent chunks
    positions = [(z, y, x) for z in (*range(0, 15, 3), 15) for y in range(0, 9, 2) for x in range(0, 11, 2)]
    mask = compute_patch_non_empty_mask(_index(tmp_path / "0"), positions, patch, CHUNK)
    with_data = np.array([volume[z:z + 5, y:y + 4, x:x + 6].any() for z, y, x in positions])
    assert with_data.any() and not mask.all()
    assert not (with_data & ~mask).any()


def test_v3_chunk_stored_as_zeros_counts_as_occupied(tmp_path):
    array, _ = _v3_volume(tmp_path / "0")
    array.write_chunk((5, 5, 5), np.zeros(CHUNK, np.uint8))
    assert _index(tmp_path / "0")[5, 5, 5]


@pytest.mark.parametrize("shards", [None, (8, 8, 8)])
def test_v3_index_is_not_used_when_absent_chunks_are_not_zero(tmp_path, shards):
    _v3_volume(tmp_path / "0", shards=shards, fill_value=3)
    with pytest.warns(UserWarning, match="do not read as 0"):
        assert _index(tmp_path / "0") is None


@pytest.mark.parametrize("damage", ["checksum", "truncated", "entry", "empty", "unreadable"])
def test_v3_index_that_cannot_be_trusted_is_not_used(tmp_path, damage):
    _v3_volume(tmp_path / "0")
    shard = tmp_path / "0" / "c" / "1" / "0" / "1"
    data = bytearray(shard.read_bytes())
    if damage == "checksum":
        data[-1] ^= 1
    elif damage == "truncated":
        del data[:-100]
    elif damage == "empty":
        data.clear()
    elif damage == "entry":  # one pointing past the shard, under a valid checksum
        index = bytearray(data[-(64 * 16 + 4):-4])
        index[:16] = np.array([1 << 40, 5], "<u8").tobytes()
        data[-(64 * 16 + 4):] = index + np.uint32(_crc32c(bytes(index))).tobytes()
    shard.write_bytes(data)
    if damage == "unreadable":
        shard.chmod(0)
        if os.access(shard, os.R_OK):
            pytest.skip("this user can read everything")
    with pytest.warns(UserWarning, match="Failed to index the chunks"):
        assert _index(tmp_path / "0") is None


def _crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


@pytest.mark.parametrize("problem", ["link", "unreadable"])
def test_v3_listing_that_would_miss_chunks_is_not_used(tmp_path, problem):
    _v3_volume(tmp_path / "0")
    directory = tmp_path / "0" / "c" / "1"
    if problem == "link":
        directory.rename(tmp_path / "elsewhere")
        directory.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    else:
        directory.chmod(0)
        if os.access(directory, os.R_OK):
            pytest.skip("this user can read everything")
    try:
        with pytest.warns(UserWarning, match="Failed to index the chunks"):
            assert _index(tmp_path / "0") is None
    finally:
        directory.chmod(0o755)


def test_v3_array_unlike_the_one_asked_for_is_not_indexed(tmp_path):
    _v3_volume(tmp_path / "0")
    with pytest.warns(UserWarning, match="Failed to index the chunks"):
        assert build_chunk_occupancy(str(tmp_path / "0"), chunks=(4, 4, 4), shape=SHAPE, use_cache=False) is None


def test_v3_array_with_nothing_stored_is_not_indexed(tmp_path):
    ZarrWriter.create(tmp_path / "0", shape=SHAPE, chunks=CHUNK, dtype=np.uint8, version=3, shards=(8, 8, 8))
    with pytest.warns(UserWarning, match="No chunks found"):
        assert _index(tmp_path / "0") is None


@pytest.mark.parametrize("shards", [None, (8, 8, 8)])
def test_local_v3_index_sees_new_chunks_without_metadata_changes(tmp_path, shards):
    path = tmp_path / "0"
    array, _ = _v3_volume(path, shards=shards)
    assert not _index(path, use_cache=True)[2, 2, 2]
    array[4, 4, 4] = 7
    assert _index(path, use_cache=True)[2, 2, 2]


def test_remote_v3_cache_is_specific_to_the_array(tmp_path, monkeypatch):
    monkeypatch.setenv("VESUVIUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv(ENV_OVERRIDE_URL, str(tmp_path / "shared.npz"))
    monkeypatch.setattr("vesuvius.data.zarr_chunk_index.is_remote", lambda url: True)
    a, b = tmp_path / "a", tmp_path / "b"
    _v3_volume(a)
    array, _ = _v3_volume(b)
    array[4, 4, 4] = 7
    assert not _index(a, use_cache=True)[2, 2, 2]
    assert _index(b, use_cache=True)[2, 2, 2]
    monkeypatch.setattr(ZarrWriter, "stored_chunks", lambda self: pytest.fail("cache miss"))
    assert _index(b, use_cache=True)[2, 2, 2]


def test_dataset_reads_only_the_patches_the_v3_index_leaves(tmp_path):
    _, volume = _v3_volume(tmp_path / "0")
    for num_parts in (1, 2):
        kept = []
        for part_id in range(num_parts):
            dataset = VCDataset(input_path=str(tmp_path / "0"), patch_size=(4, 4, 4), step_size=0.5, mode="infer",
                                num_parts=num_parts, part_id=part_id, skip_empty_patches=True, verbose=False)
            mask = dataset.non_empty_mask
            assert mask is not None and not mask.all()
            for (z, y, x), keep in zip(dataset.all_positions, mask):
                assert keep == volume[z:z + 4, y:y + 4, x:x + 4].any()
            kept += [tuple(p) for p, keep in zip(dataset.all_positions, mask) if keep]
        assert len(kept) == len(set(kept))
        if num_parts == 1:
            single = set(kept)
        else:
            assert set(kept) == single
