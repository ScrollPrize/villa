"""pack_resident_pools reads Zarr v3 arrays as it reads Zarr v2 ones."""
import json
import struct

import google_crc32c
import numpy as np
import pytest
import zarr
from zarr.codecs import (BloscCodec, BytesCodec, GzipCodec, ShardingCodec, TransposeCodec,
                         ZstdCodec)

from pack_resident_pools import CtMasker, open_pool, pack_arrays, verify_pool

vc_delta3d_zarr3 = pytest.importorskip('vc_delta3d.zarr3')

CHUNK = (32, 32, 32)
SHARD = (64, 64, 64)


@pytest.fixture()
def data():
    """Occupied in a corner of the first shard and in the last one only, so
    whole shards and chunks within stored shards are absent."""
    data = np.zeros((130, 70, 100), dtype=np.uint8)
    z, y, x = np.indices((40, 30, 50))
    data[:40, :30, :50] = (z * 3 + y * 5 + x) % 200 + 1
    data[128:, 64:, 96:] = 9
    return data


def write_v2(path, data, chunks=CHUNK):
    zarr.create_array(str(path), shape=data.shape, chunks=chunks, dtype='u1', zarr_format=2,
                      compressors=None, fill_value=0)[:] = data
    return str(path)


def write_v3(path, data, compressor=None, **kwargs):
    zarr.create_array(str(path), shape=data.shape, chunks=CHUNK, dtype='u1', zarr_format=3,
                      compressors=compressor, fill_value=0, **kwargs)[:] = data
    return str(path)


def pool_contents(array, out, **kwargs):
    _, table, coords, (pool,) = open_pool(
        pack_arrays([array], str(out), label=out.name, **kwargs))
    return table, coords, np.asarray(pool)


def assert_same_pool(got, expected):
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('kwargs', [{}, {'shards': SHARD}], ids=['chunks', 'shards'])
@pytest.mark.parametrize('compressor', [
    None, BloscCodec(cname='lz4'), GzipCodec(), ZstdCodec(), vc_delta3d_zarr3.Delta3DCodec(),
], ids=['raw', 'blosc', 'gzip', 'zstd', 'vc-delta3d'])
def test_a_v3_array_packs_like_its_v2_copy(tmp_path, data, compressor, kwargs):
    v2 = pool_contents(write_v2(tmp_path / 'v2', data), tmp_path / 'v2.pool')
    v3 = pool_contents(write_v3(tmp_path / 'v3', data, compressor, **kwargs),
                       tmp_path / 'v3.pool')
    assert_same_pool(v3, v2)
    assert len(v3[1]) - 1 < v3[0].size  # absent chunks have no brick
    verify_pool(str(tmp_path / 'v3.pool'), 500)  # against zarr-python's own reader


@pytest.mark.parametrize('separator', ['/', '.'])
def test_v2_chunk_keys_in_a_v3_array(tmp_path, data, separator):
    v2 = pool_contents(write_v2(tmp_path / 'v2', data), tmp_path / 'v2.pool')
    v3 = write_v3(tmp_path / 'v3', data,
                  chunk_key_encoding={'name': 'v2', 'separator': separator})
    assert_same_pool(pool_contents(v3, tmp_path / 'v3.pool'), v2)


def test_a_shard_index_at_the_start(tmp_path, data):
    v2 = pool_contents(write_v2(tmp_path / 'v2', data), tmp_path / 'v2.pool')
    path = tmp_path / 'v3'
    zarr.create_array(
        str(path), shape=data.shape, chunks=SHARD, dtype='u1', fill_value=0, compressors=None,
        serializer=ShardingCodec(chunk_shape=CHUNK, codecs=[BytesCodec(), ZstdCodec()],
                                 index_location='start'))[:] = data
    assert_same_pool(pool_contents(str(path), tmp_path / 'v3.pool'), v2)


def test_a_sharded_ct_masks_like_its_v2_copy(tmp_path, data):
    values = write_v2(tmp_path / 'values', np.full(data.shape, 7, dtype=np.uint8), (16,) * 3)
    write_v2(tmp_path / 'ct_v2' / '2', data)
    write_v3(tmp_path / 'ct_v3' / '2', data, vc_delta3d_zarr3.Delta3DCodec(), shards=SHARD)
    packs = [pool_contents(values, tmp_path / f'{name}.pool',
                           ct_masker=CtMasker(tmp_path / name, '2', data.shape))
             for name in ('ct_v2', 'ct_v3')]
    assert_same_pool(packs[1], packs[0])
    assert (packs[1][2] != 0).sum() == np.count_nonzero(data)
    verify_pool(str(tmp_path / 'ct_v3.pool'), 500)


def test_a_truncated_shard_is_named(tmp_path, data):
    array = write_v3(tmp_path / 'v3', data, ZstdCodec(), shards=SHARD)
    shard = tmp_path / 'v3' / 'c' / '0' / '0' / '0'
    shard.write_bytes(shard.read_bytes()[:-100])
    with pytest.raises(RuntimeError, match='shard index is corrupt') as excinfo:
        pack_arrays([array], str(tmp_path / 'pool'), label='truncated')
    assert str(shard) in str(excinfo.value)


def test_a_truncated_start_indexed_shard_is_named(tmp_path, data):
    path = tmp_path / 'v3'
    zarr.create_array(
        str(path), shape=data.shape, chunks=SHARD, dtype='u1', fill_value=0, compressors=None,
        serializer=ShardingCodec(chunk_shape=CHUNK, codecs=[BytesCodec(), ZstdCodec()],
                                 index_location='start'))[:] = data
    shard = path / 'c' / '0' / '0' / '0'
    shard.write_bytes(shard.read_bytes()[:-10])
    with pytest.raises(RuntimeError, match='past file bounds') as excinfo:
        pack_arrays([str(path)], str(tmp_path / 'pool'), label='truncated-start')
    assert str(shard) in str(excinfo.value)


def test_a_corrupt_shard_span_with_valid_crc_is_refused(tmp_path, data):
    array = write_v3(tmp_path / 'v3', data, ZstdCodec(), shards=SHARD)
    shard = tmp_path / 'v3' / 'c' / '0' / '0' / '0'
    raw = shard.read_bytes()
    index_size = 16 * 8
    body = raw[:-index_size - 4]
    index = np.frombuffer(raw[-index_size - 4:-4], dtype='<u8').copy().reshape(2, 2, 2, 2)
    # Half-missing sentinel (valid offset, missing length) with a valid CRC.
    index[0, 0, 0] = (0, 2 ** 64 - 1)
    idx_bytes = index.tobytes()
    shard.write_bytes(body + idx_bytes + struct.pack('<I', google_crc32c.value(idx_bytes)))
    with pytest.raises(RuntimeError, match='shard index is corrupt'):
        pack_arrays([array], str(tmp_path / 'pool'), label='half-missing')

    # Offset + length pointing past payload end with a valid CRC.
    index[0, 0, 0] = (len(body) + 1, 16)
    idx_bytes = index.tobytes()
    shard.write_bytes(body + idx_bytes + struct.pack('<I', google_crc32c.value(idx_bytes)))
    with pytest.raises(RuntimeError, match='past file bounds'):
        pack_arrays([array], str(tmp_path / 'pool'), label='oob-span')


def test_out_of_bounds_inner_chunks_in_edge_shards_are_ignored(tmp_path, data):
    v2 = pool_contents(write_v2(tmp_path / 'v2', data), tmp_path / 'v2.pool')
    array = write_v3(tmp_path / 'v3', data, None, shards=SHARD)
    # In edge shard (2, 1, 1) of shape (130, 70, 100), inner chunk (1, 0, 0) starts at z=160 > 130.
    shard = tmp_path / 'v3' / 'c' / '2' / '1' / '1'
    raw = shard.read_bytes()
    index_size = 16 * 8
    body = raw[:-index_size - 4]
    index = np.frombuffer(raw[-index_size - 4:-4], dtype='<u8').copy().reshape(2, 2, 2, 2)
    extra = np.full(CHUNK, 42, dtype=np.uint8).tobytes()
    index[1, 0, 0] = (len(body), len(extra))
    idx_bytes = index.tobytes()
    shard.write_bytes(body + extra + idx_bytes + struct.pack('<I', google_crc32c.value(idx_bytes)))
    assert_same_pool(pool_contents(array, tmp_path / 'v3.pool'), v2)


def test_empty_v3_ct_and_empty_shards_mask_everything_out(tmp_path):
    shape = (64, 64, 64)
    zarr.create_array(str(tmp_path / 'ct' / '2'), shape=shape, chunks=CHUNK, shards=SHARD,
                      dtype='u1', zarr_format=3, compressors=None, fill_value=0)
    masker = CtMasker(tmp_path / 'ct', '2', shape)
    assert not masker.occupied_block((0, 0, 0), shape).any()

    # An all-missing shard file on disk also masks everything out.
    shard = tmp_path / 'ct' / '2' / 'c' / '0' / '0' / '0'
    shard.parent.mkdir(parents=True, exist_ok=True)
    idx_bytes = np.full((2, 2, 2, 2), 2 ** 64 - 1, dtype='<u8').tobytes()
    shard.write_bytes(idx_bytes + struct.pack('<I', google_crc32c.value(idx_bytes)))
    masker = CtMasker(tmp_path / 'ct', '2', shape)
    assert not masker.occupied_block((0, 0, 0), shape).any()


def test_ct_masker_scales_cache_for_small_chunks_and_skips_absent_entries(tmp_path):
    # Default 1 GiB budget gives 512 slots for 128^3 and 4096 slots for 64^3.
    zarr.create_array(str(tmp_path / 'ct128' / '2'), shape=(128, 128, 128),
                      chunks=(128, 128, 128), dtype='u1', zarr_format=2,
                      compressors=None, fill_value=0)
    zarr.create_array(str(tmp_path / 'ct64' / '2'), shape=(128, 128, 128),
                      chunks=(64, 64, 64), shards=(128, 128, 128), dtype='u1',
                      zarr_format=3, compressors=None, fill_value=0)
    assert CtMasker(tmp_path / 'ct128', '2', (128, 128, 128))._cache_chunks == 512
    assert CtMasker(tmp_path / 'ct64', '2', (128, 128, 128))._cache_chunks == 4096

    # Absent chunks must not evict cached occupied chunks from the LRU.
    ct = np.zeros((128, 64, 64), dtype=np.uint8)
    ct[:32, :32, :32] = 5
    write_v3(tmp_path / 'ct_lru' / '2', ct, shards=SHARD)
    masker = CtMasker(tmp_path / 'ct_lru', '2', ct.shape, cache_chunks=1)
    reads = []
    orig_read = masker._read
    masker._read = lambda key: (reads.append(key), orig_read(key))[1]
    assert masker.ct_value_at((0, 0, 0)) == 5
    assert masker.ct_value_at((96, 32, 32)) == 0
    assert masker.ct_value_at((64, 32, 32)) == 0
    assert masker.ct_value_at((1, 1, 1)) == 5
    assert reads == [(0, 0, 0)]


def test_a_directory_without_an_array_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match='neither .zarray nor zarr.json'):
        pack_arrays([str(tmp_path)], str(tmp_path / 'pool'), label='empty')
    zarr.create_group(str(tmp_path / 'group'), zarr_format=3)
    with pytest.raises(ValueError, match='not an array'):
        pack_arrays([str(tmp_path / 'group')], str(tmp_path / 'pool'), label='group')


@pytest.mark.parametrize('change, message', [
    ({'zarr_format': 4}, 'expected zarr_format 3'),
    ({'data_type': 'uint16'}, 'expected uint8'),
    ({'fill_value': 1}, 'expected fill_value 0'),
    ({'fill_value': False}, 'expected fill_value 0'),
    ({'codecs': []}, 'missing codecs'),
    ({'codecs': [TransposeCodec(order=(2, 1, 0)).to_dict(), BytesCodec().to_dict()]},
     'unsupported codecs'),
    ({'codecs': [BytesCodec().to_dict(), {'name': 'crc32c'}]}, 'unsupported codecs'),
    ({'shape': [130, 70, 100, 3]}, 'expected a 3-D array'),
])
def test_what_the_packer_cannot_read_is_refused(tmp_path, data, change, message):
    array = write_v3(tmp_path / 'v3', data)
    meta = tmp_path / 'v3' / 'zarr.json'
    meta.write_text(json.dumps(json.loads(meta.read_text()) | change))
    with pytest.raises(ValueError, match=message):
        pack_arrays([array], str(tmp_path / 'pool'), label='refused')


def test_an_unknown_shard_index_location_is_refused(tmp_path, data):
    array = write_v3(tmp_path / 'v3', data, shards=SHARD)
    meta_path = tmp_path / 'v3' / 'zarr.json'
    meta = json.loads(meta_path.read_text())
    meta['codecs'][0]['configuration']['index_location'] = 'middle'
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='unsupported shard index_location'):
        pack_arrays([array], str(tmp_path / 'pool'), label='bad-loc')
