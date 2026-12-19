"""Value-exact v3 chunks/shards through the existing C++ reader and caches."""

import copy
import ctypes
import ctypes.util
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import struct
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
import zlib

import numpy as np

from test_source_storage import FixtureCase, RemoteFixtureCase, process_read
from build_support import load_build
load_build()

from vc_reader import Affine, Encoding, Selection, Source, Storage, VolumeRegistration, CacheMissError
from vc_reader.reader import MemoryCache, ZarrReader, ZarrGroup, ZarrWriter
from vc_reader.reader.zarr_meta import ArrayMeta
from vc_reader.reader import S3Credentials


def crc32c(data):
    crc = 0xffffffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


def fork_read(reader, connection):
    try:
        connection.send(process_read(reader))
    except BaseException as error:
        connection.send(error)
    finally:
        connection.close()


def fill_disk_cache(url, cache_dir, read_mode, chunk, compress=False):
    """Caches inner chunk `chunk` of a 4x4xN array in `cache_dir`, from another process."""
    with ZarrReader.open(url, cache_dir=cache_dir, memory_cache=None, read_mode=read_mode, compress_cache=compress,
                         threads=1) as reader:
        reader[:, :, 4 * chunk:4 * chunk + 4]
        reader.flush()


def fill_disk_cache_chunks(url, cache_dir, read_mode, chunks, compress=False, chunk_x=4):
    """Caches multiple inner chunks of a 4x4xN array in `cache_dir`, from one other process."""
    with ZarrReader.open(url, cache_dir=cache_dir, memory_cache=None, read_mode=read_mode, compress_cache=compress,
                         threads=1) as reader:
        for chunk in chunks:
            reader[:, :, chunk_x * chunk:chunk_x * chunk + chunk_x]
        reader.flush()


def blosc(data):
    library = ctypes.CDLL(ctypes.util.find_library('blosc'))
    library.blosc_compress_ctx.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    output = ctypes.create_string_buffer(len(data)+16)
    size = library.blosc_compress_ctx(3, 2, 8, len(data), data, output, len(output), b'zstd', 0, 1)
    if size <= 0:
        raise RuntimeError('fixture Blosc compression failed')
    return output.raw[:size]


def write_v3(path, *, sharded=True, index_end=True, compressed=False, endian='little', missing=(1, 2)):
    path.mkdir(parents=True)
    dtype = np.dtype('<u8' if endian == 'little' else '>u8')
    data = np.arange(12*20, dtype=np.uint64).reshape(12, 20).astype(dtype)+np.array(2**40, dtype=dtype)
    data = data.astype(dtype)
    shape, chunk = data.shape, (3, 5)
    outer = (6, 10) if sharded else chunk
    codecs = [dict(name='bytes', configuration=dict(endian=endian))]
    if compressed:
        codecs.append(dict(name='blosc', configuration=dict(typesize=8, cname='zstd', clevel=3, shuffle='bitshuffle', blocksize=0)))
    if sharded:
        codecs = [dict(name='sharding_indexed', configuration=dict(chunk_shape=chunk, codecs=codecs,
            index_codecs=[dict(name='bytes', configuration=dict(endian='little')), dict(name='crc32c')],
            index_location='end' if index_end else 'start'))]
    metadata = dict(zarr_format=3, node_type='array', shape=shape, data_type='uint64',
        chunk_grid=dict(name='regular', configuration=dict(chunk_shape=outer)),
        chunk_key_encoding=dict(name='default', configuration=dict(separator='/')),
        fill_value=7, codecs=codecs, attributes={}, dimension_names=['y', 'x'])
    (path/'zarr.json').write_text(json.dumps(metadata))
    for sy, sx in np.ndindex(tuple(n//c for n, c in zip(shape, outer))):
        body = bytearray()
        index = []
        for iy, ix in np.ndindex((2, 2) if sharded else (1, 1)):
            cy, cx = sy*(2 if sharded else 1)+iy, sx*(2 if sharded else 1)+ix
            if (cy, cx) == missing:
                index.extend([2**64-1, 2**64-1])
                continue
            payload = data[cy*3:(cy+1)*3, cx*5:(cx+1)*5].tobytes()
            if compressed:
                payload = blosc(payload)
            index.extend([len(body)+(68 if sharded and not index_end else 0), len(payload)])
            body.extend(payload)
        if not body:
            continue
        if sharded:
            encoded = np.array(index, dtype='<u8').tobytes()
            encoded += crc32c(encoded).to_bytes(4, 'little')
            body = body+encoded if index_end else encoded+body
        target = path/'c'/str(sy)/str(sx)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    if missing is not None:
        cy, cx = missing
        data[cy*3:(cy+1)*3, cx*5:(cx+1)*5] = 7
    return data, metadata


class V3Tests(FixtureCase):
    @unittest.skipUnless('fork' in multiprocessing.get_all_start_methods(), 'fork is unavailable')
    def test_inherited_chunk_reader_reopens_after_fork(self):
        path = self.root/'fork'
        expected, _ = write_v3(path, compressed=True)
        with Source('fork', Storage(str(path), 'zarr')).open(memory_cache=4096) as reader:
            reader.read((0, 0), (3, 4))
            context = multiprocessing.get_context('fork')
            parent, child = context.Pipe()
            process = context.Process(target=fork_read, args=(reader, child))
            process.start()
            child.close()
            try:
                self.assertTrue(parent.poll(20), 'forked C++ reader did not return')
                result = parent.recv()
                if isinstance(result, BaseException):
                    raise result
                np.testing.assert_array_equal(result, expected[:3, :4])
            finally:
                parent.close()
                process.join(5)
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.assertEqual(process.exitcode, 0)
            np.testing.assert_array_equal(reader.read((0, 0), (3, 4)), expected[:3, :4])

    def test_local_shards_layouts_codecs_endian_missing_and_padding(self):
        self.assertEqual(crc32c(b'123456789'), 0xe3069283)
        for sharded, index_end, compressed, endian in ((False, True, False, 'little'),
                (True, True, False, 'little'), (True, False, True, 'little'), (True, True, True, 'big')):
            with self.subTest(sharded=sharded, index_end=index_end, compressed=compressed, endian=endian):
                path = self.root/f'{sharded}-{index_end}-{compressed}-{endian}'
                expected, metadata = write_v3(path, sharded=sharded, index_end=index_end, compressed=compressed, endian=endian)
                with ZarrReader.open(path, threads=2) as reader:
                    np.testing.assert_array_equal(reader.read_region((0, 0), expected.shape), expected)
                    padded = np.full((6, 7), 7, dtype=expected.dtype)
                    padded[1:, 2:] = expected[:5, :5]
                    np.testing.assert_array_equal(reader.read_region((-1, -2), (6, 7)), padded)
                with Source('v3', Storage(str(path), 'zarr')).open() as reader:
                    np.testing.assert_array_equal(reader.read((2, 4), (8, 11)), expected[2:10, 4:15])
                    restored = pickle.loads(pickle.dumps(reader))
                    np.testing.assert_array_equal(restored.read((0, 0), (3, 4)), expected[:3, :4])
                    restored.close()

    def test_group_metadata_selection_and_invalid_pipelines(self):
        group = self.root/'group'
        expected, metadata = write_v3(group/'0')
        attrs = dict(ome=dict(version='0.5', multiscales=[dict(axes=[dict(name=a, type='space', unit='micrometer') for a in 'yx'],
            datasets=[dict(path='0', coordinateTransformations=[dict(type='scale', scale=[2., 2.])])])]))
        (group/'zarr.json').write_text(json.dumps(dict(zarr_format=3, node_type='group', attributes=attrs)))
        with ZarrGroup.open(group) as reader:
            self.assertEqual(reader.keys(), ['0'])
            np.testing.assert_array_equal(reader.level(0).read_region((0, 0), expected.shape), expected)
        source = Source('group', Storage(str(group), 'zarr', selection=Selection(level=0)),
            registration=VolumeRegistration('s', 'v', mode='storage', storage_frame='physical',
                                             storage_units='micrometer', affine=Affine.identity()))
        with source.open() as reader:
            self.assertEqual(reader.registration.affine.linear, ((2., 0., 0.), (0., 2., 0.), (0., 0., 1.)))
        for mutate in (lambda m: m['codecs'][0]['configuration'].update(index_codecs=[dict(name='gzip')]),
                       lambda m: m['codecs'][0]['configuration'].update(chunk_shape=[4, 5]),
                       lambda m: m.update(storage_transformers=[dict(name='unknown')]),
                       lambda m: m.update(codecs=[dict(name='unknown')])):
            invalid = copy.deepcopy(metadata)
            mutate(invalid)
            with self.assertRaises(ValueError):
                ArrayMeta.from_zarray(invalid)

    def test_corrupt_index_and_invalid_offsets_fail(self):
        path = self.root/'corrupt'
        write_v3(path)
        shard = path/'c/0/0'
        original = shard.read_bytes()
        corrupt = bytearray(original)
        corrupt[-1] ^= 1
        shard.write_bytes(corrupt)
        with ZarrReader.open(path) as reader:
            with self.assertRaisesRegex(RuntimeError, 'CRC32C'):
                reader.read_region((0, 0), (1, 1))
        corrupt = bytearray(original)
        corrupt[-68:-60] = (2**63).to_bytes(8, 'little')
        corrupt[-4:] = crc32c(corrupt[-68:-4]).to_bytes(4, 'little')
        shard.write_bytes(corrupt)
        with ZarrReader.open(path) as reader:
            with self.assertRaisesRegex(RuntimeError, 'offset/length'):
                reader.read_region((0, 0), (1, 1))


def write_custom_shard_array(path, data, chunk_shape, shard_shape, missing_chunks=()):
    path.mkdir(parents=True, exist_ok=True)
    missing_set = set(missing_chunks)
    dtype = np.dtype(data.dtype)
    endian = 'big' if dtype.byteorder == '>' else 'little'
    if dtype.itemsize == 1:
        inner_codecs = [dict(name='bytes')]
    else:
        inner_codecs = [dict(name='bytes', configuration=dict(endian=endian))]
    codecs = [dict(name='sharding_indexed', configuration=dict(
        chunk_shape=list(chunk_shape),
        codecs=inner_codecs,
        index_codecs=[dict(name='bytes', configuration=dict(endian='little')), dict(name='crc32c')],
        index_location='end',
    ))]
    dtype_name = {
        np.dtype('u1'): 'uint8',
        np.dtype('<u8'): 'uint64',
    }[dtype]
    metadata = dict(
        zarr_format=3,
        node_type='array',
        shape=list(data.shape),
        data_type=dtype_name,
        chunk_grid=dict(name='regular', configuration=dict(chunk_shape=list(shard_shape))),
        chunk_key_encoding=dict(name='default', configuration=dict(separator='/')),
        fill_value=7,
        codecs=codecs,
        attributes={},
        dimension_names=[f'd{i}' for i in range(data.ndim)],
    )
    (path / 'zarr.json').write_text(json.dumps(metadata))
    shard_grid = tuple(s // sh for s, sh in zip(data.shape, shard_shape))
    inner_grid = tuple(sh // ch for sh, ch in zip(shard_shape, chunk_shape))
    expected = data.copy()
    for s_idx in np.ndindex(shard_grid):
        body = bytearray()
        index = []
        for i_idx in np.ndindex(inner_grid):
            c_idx = tuple(si * ig + ii for si, ig, ii in zip(s_idx, inner_grid, i_idx))
            slices = tuple(slice(ci * ch, (ci + 1) * ch) for ci, ch in zip(c_idx, chunk_shape))
            if c_idx in missing_set:
                index.extend([2**64 - 1, 2**64 - 1])
                expected[slices] = 7
                continue
            payload = data[slices].tobytes()
            index.extend([len(body), len(payload)])
            body.extend(payload)
        encoded = np.array(index, dtype='<u8').tobytes()
        encoded += crc32c(encoded).to_bytes(4, 'little')
        body.extend(encoded)
        target = path / 'c' / '/'.join(str(x) for x in s_idx)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(body))
    return expected


class V3RemoteTests(RemoteFixtureCase):
    def test_nan_fill_cache_reopens(self):
        path = self.root/'nan'
        path.mkdir()
        metadata = dict(zarr_format=3, node_type='array', shape=[2, 2], data_type='float32',
            chunk_grid=dict(name='regular', configuration=dict(chunk_shape=[1, 2])),
            chunk_key_encoding=dict(name='default', configuration=dict(separator='/')),
            fill_value='NaN', codecs=[dict(name='bytes', configuration=dict(endian='little'))], attributes={})
        (path/'zarr.json').write_text(json.dumps(metadata))
        (path/'c/0').mkdir(parents=True)
        (path/'c/0/0').write_bytes(np.array([1., 2.], dtype='<f4').tobytes())
        url = self.url+'/nan'
        for offline in (False, False, True):
            with ZarrReader.open(url, cache_dir=self.cache, offline=offline) as reader:
                np.testing.assert_array_equal(reader[:], [[1., 2.], [np.nan, np.nan]])
        # A cache without the provenance record still compares decoded fills.
        from vc_reader.reader.disk_cache import decoded_cache_path
        attrs = Path(decoded_cache_path(self.cache, url))/'.zattrs'
        saved = attrs.read_bytes()
        attrs.unlink()
        with ZarrReader.open(url, cache_dir=self.cache) as reader:
            np.testing.assert_array_equal(reader[:], [[1., 2.], [np.nan, np.nan]])
        attrs.write_bytes(saved)
        # The store is read once: it is immutable to its readers.
        (path/'zarr.json').write_text(json.dumps(dict(metadata, fill_value=0)))
        with ZarrReader.open(url, cache_dir=self.cache) as reader:
            np.testing.assert_array_equal(reader[:], [[1., 2.], [np.nan, np.nan]])

    def test_cache_from_another_tool_serves_any_readable_codec(self):
        data = np.arange(8, dtype='u1').reshape(2, 2, 2)
        path = self.root/'foreign'
        path.mkdir()
        zarray = dict(zarr_format=2, shape=[2, 2, 4], chunks=[2, 2, 2], dtype='|u1', fill_value=0,
            compressor=None, filters=None, order='C', dimension_separator='/')
        (path/'.zarray').write_text(json.dumps(zarray))
        for key, chunk in (('0/0/0', data), ('0/0/1', data+100)):
            (path/key).parent.mkdir(parents=True, exist_ok=True)
            (path/key).write_bytes(chunk.tobytes())
        from vc_reader.reader.disk_cache import decoded_cache_path
        url = self.url+'/foreign'
        cache = Path(decoded_cache_path(self.cache, url))
        (cache/'0/0').mkdir(parents=True)
        (cache/'.zarray').write_text(json.dumps(dict(zarray, compressor=dict(id='zlib', level=1))))
        (cache/'.zattrs').write_text(json.dumps(dict(remote_url=url, level=0)))
        (cache/'0/0/0').write_bytes(zlib.compress((data+50).tobytes()))
        with ZarrReader.open(url, cache_dir=self.cache) as reader:
            np.testing.assert_array_equal(reader[:, :, :2], data+50)  # the cache served it
            np.testing.assert_array_equal(reader[:, :, 2:], data+100)  # fetched, not cached as raw bytes
        self.assertFalse((cache/'0/0/1').exists())
        # A codec vc_reader cannot read is still refused.
        (cache/'.zarray').write_text(json.dumps(dict(zarray, compressor=dict(id='no-such-codec'))))
        with self.assertRaisesRegex(ValueError, 'holds a different array'):
            ZarrReader.open(url, cache_dir=self.cache)

    def test_rejected_ranges_and_changed_shards(self):
        write_v3(self.root/'v3')
        for prefix, message in (('ignore-range', 'ignored HTTP Range'), ('bad-range', 'Content-Range')):
            with ZarrReader.open(self.url+f'/{prefix}/v3') as reader:
                with self.assertRaisesRegex(RuntimeError, message):
                    reader.read_region((0, 0), (1, 1))
        with ZarrReader.open(self.url+'/v3') as reader:
            reader.read_region((0, 0), (1, 1))
            shard = self.root/'v3/c/0/0'
            data = bytearray(shard.read_bytes())
            data[1] ^= 1
            shard.write_bytes(data)
            with self.assertRaisesRegex(RuntimeError, '412'):
                reader.read_region((4, 0), (1, 1))


    def test_remote_ranges_auth_offline_and_workers(self):
        expected, _ = write_v3(self.root/'v3', compressed=True)
        source = Source('remote-v3', Storage(self.url+'/basic/v3', 'zarr'))
        with source.open(cache_dir=self.cache, cache_max_bytes=2048, auth=('user', 'password')) as reader:
            crop = reader.read((1, 1), (2, 3))
            np.testing.assert_array_equal(crop, expected[1:3, 1:4])
            stats = reader.stats()['zarr']
            self.assertEqual(stats['remote_fetches'], 2)  # One index and one compressed inner chunk.
            self.assertLess(stats['remote_bytes'], (self.root/'v3/c/0/0').stat().st_size)
            reader.read((4, 1), (2, 3))
            self.assertEqual(reader.stats()['zarr']['remote_fetches'], 3)  # Reused index.
        before = dict(self.counts)
        with source.open(cache_dir=self.cache, offline=True) as reader:
            np.testing.assert_array_equal(reader.read((1, 1), (2, 3)), crop)
            with self.assertRaises(CacheMissError):
                reader.read((10, 15), (1, 1))
            with multiprocessing.get_context('spawn').Pool(2) as pool:
                for result in pool.map(process_read, [reader, reader]):
                    np.testing.assert_array_equal(result, expected[:3, :4])
        self.assertEqual(before, self.counts)
        s3 = Source('s3-v3', Storage('s3://bucket/v3', 'zarr'))
        keys = S3Credentials('example', 'test-secret', region='us-east-1', endpoint_url=self.url)
        with s3.open(auth=keys) as reader:
            np.testing.assert_array_equal(reader.read((0, 0), expected.shape), expected)

    def test_remote_group_companions_offline(self):
        attrs = dict(multiscales=[dict(axes=['y', 'x'], datasets=[dict(path='0')])])
        for name in ('labels', 'mask'):
            write_v3(self.root/name/'0')
            (self.root/name/'zarr.json').write_text(json.dumps(dict(zarr_format=3, node_type='group', attributes=attrs)))
        from vc_reader import Companion
        mask = Source('mask', Storage(self.url+'/mask', 'zarr', selection=Selection(level=0)), role='label')
        source = Source('labels', Storage(self.url+'/labels', 'zarr', selection=Selection(level=0)),
                         companions=(Companion('supervision', mask, True),))
        with source.open(cache_dir=self.cache) as reader:
            expected = reader.read((0, 0), (3, 4))
            np.testing.assert_array_equal(reader.companions['supervision'].read((0, 0), (3, 4)), expected)
        before = dict(self.counts)
        with source.open(cache_dir=self.cache, offline=True) as reader:
            np.testing.assert_array_equal(reader.read((0, 0), (3, 4)), expected)
            np.testing.assert_array_equal(reader.companions['supervision'].read((0, 0), (3, 4)), expected)
        self.assertEqual(before, self.counts)


    def test_revisiting_replaced_shard_refreshes_cached_index(self):
        for missing in (None, (0, 0)):
            for batched in (False, True):
                with self.subTest(missing=missing, batched=batched):
                    name = f'replaced-{missing is not None}-{batched}'
                    root = self.root/name
                    write_v3(root, missing=missing)
                    expected, _ = write_v3(self.root/(name+'-new'), missing=None)
                    replacement = bytearray((self.root/(name+'-new')/'c'/'0'/'0').read_bytes())
                    if missing is None:
                        replacement[0] ^= 1
                        expected[0, 0] = int(expected[0, 0]) ^ 1
                    with ZarrReader.open(self.url+'/'+name, threads=2) as reader:
                        reader[0, 5]
                        reader[0, 10]
                        (root/'c'/'0'/'0').write_bytes(replacement)
                        selection = np.s_[:3, :10] if batched else np.s_[:1, :1]
                        np.testing.assert_array_equal(reader[selection], expected[selection])

    def test_rejects_signed_and_overflowing_content_range(self):
        name = 'malformed-range'
        write_v3(self.root/name, missing=None)
        shard = (self.root/name/'c'/'0'/'0').read_bytes()
        for header in (f'bytes +0-+119/+{len(shard)}', f'bytes 0-119/{2**64}',
                       f'bytes 0-119/{len(shard)} trailing'):
            with self.subTest(header=header):
                def answer(handler):
                    if handler.path != f'/{name}/c/0/0' or handler.headers.get('Range') != 'bytes=0-119':
                        return False
                    handler.send_response(206)
                    handler.send_header('Content-Range', header)
                    handler.send_header('Content-Length', '120')
                    handler.end_headers()
                    handler.wfile.write(shard[:120])
                    return True
                self.server.request_hook = answer
                with ZarrReader.open(self.url+'/'+name, threads=2) as reader:
                    with self.assertRaisesRegex(RuntimeError, 'Content-Range'):
                        reader[:1, :1]

    def test_batch_only_fetches_missing_chunks_and_reuses_each_index(self):
        expected, _ = write_v3(self.root/'batch', missing=None)
        ranges = []

        def capture(handler):
            if handler.headers.get('Range'):
                ranges.append((handler.path, handler.headers['Range']))
            return False

        self.server.request_hook = capture
        uri = self.url + '/batch'
        with ZarrReader.open(uri, cache_dir=self.cache, threads=4, memory_cache=4096) as reader:
            np.testing.assert_array_equal(reader[:3, :5], expected[:3, :5])
            selections = [np.s_[0:6, 10:20], np.s_[0:6, 0:10], np.s_[:3, :5], np.s_[:0, :5]]
            for actual, selection in zip(reader.read_many(selections), selections):
                np.testing.assert_array_equal(actual, expected[selection])
            self.assertCountEqual(ranges, [
                ('/batch/c/0/0', 'bytes=-68'), ('/batch/c/0/0', 'bytes=0-119'),
                ('/batch/c/0/1', 'bytes=-68'), ('/batch/c/0/0', 'bytes=120-479'),
                ('/batch/c/0/1', 'bytes=0-479'),
            ])
        ranges.clear()
        with ZarrReader.open(uri, cache_dir=self.cache, offline=True) as reader:
            np.testing.assert_array_equal(reader[:6, :], expected[:6, :])
        self.assertEqual(ranges, [])

        with ZarrReader.open(uri, threads=2) as reader:
            for selection in (np.s_[:3, :5], np.s_[:3, 10:15], np.s_[3:6, :5]):
                np.testing.assert_array_equal(reader[selection], expected[selection])
        self.assertEqual(sum(value == 'bytes=-68' for _, value in ranges), 2)

    def test_batch_sorts_and_reconstructs_overlapping_payloads_without_gap_bytes(self):
        path = self.root/'overlap'
        expected, _ = write_v3(path, missing=None)
        shard = path/'c/0/0'
        body = shard.read_bytes()[:-68]
        positions = [112, 0, 240, 240]
        index = np.array([(offset, 120) for offset in positions], dtype='<u8').tobytes()
        shard.write_bytes(body + index + crc32c(index).to_bytes(4, 'little'))
        for (y, x), offset in zip(np.ndindex(2, 2), positions):
            expected[3*y:3*y+3, 5*x:5*x+5] = np.frombuffer(body[offset:offset+120], '<u8').reshape(3, 5)
        ranges = []

        def capture(handler):
            if handler.path == '/overlap/c/0/0':
                ranges.append(handler.headers['Range'])
            return False

        self.server.request_hook = capture
        with ZarrReader.open(self.url + '/overlap', threads=4) as reader:
            np.testing.assert_array_equal(reader[:6, :10], expected[:6, :10])
            self.assertEqual(reader.stats()['remote_bytes'], 68 + 232 + 120)
        self.assertCountEqual(ranges, ['bytes=-68', 'bytes=0-231', 'bytes=240-359'])

    def test_overlapping_callers_share_batch_producers(self):
        expected, _ = write_v3(self.root/'shared', missing=None)
        index_requested = threading.Event()
        release_index = threading.Event()
        ranges = []

        def hold_index(handler):
            if handler.path != '/shared/c/0/0':
                return False
            value = handler.headers['Range']
            ranges.append(value)
            if value == 'bytes=-68':
                index_requested.set()
                release_index.wait(5)
            return False

        self.server.request_hook = hold_index
        uri = self.url + '/shared'
        storage = MemoryCache(4096)
        with ZarrReader.open(uri, threads=2, memory_cache=storage) as one, \
                ZarrReader.open(uri, threads=2, memory_cache=storage) as two, \
                ThreadPoolExecutor(2) as pool:
            a = pool.submit(lambda: one[:6, :10])
            try:
                self.assertTrue(index_requested.wait(5))
                b = pool.submit(lambda: two[:6, :10])
            finally:
                release_index.set()
            np.testing.assert_array_equal(a.result(timeout=10), expected[:6, :10])
            np.testing.assert_array_equal(b.result(timeout=10), expected[:6, :10])
        self.assertCountEqual(ranges, ['bytes=-68', 'bytes=0-479'])

    def test_batch_caps_merged_range_bytes(self):
        data = np.arange(3 * 512 * 512, dtype=np.uint32).astype(np.uint8).reshape(3, 512, 512)
        writer = ZarrWriter.create(self.root/'bounded', shape=data.shape, chunks=(1, 512, 512),
                                   dtype='u1', version=3, shards=data.shape, compressor=None, separator='/')
        writer[:] = data
        ranges = []

        def capture(handler):
            if handler.path == '/bounded/c/0/0/0' and handler.headers['Range']:
                ranges.append(handler.headers['Range'])
            return False

        self.server.request_hook = capture
        with ZarrReader.open(self.url + '/bounded', threads=4) as reader:
            np.testing.assert_array_equal(reader[:], data)
            self.assertEqual(reader.stats()['remote_fetches'], 3)
        self.assertCountEqual(ranges, ['bytes=-52', 'bytes=0-524287', 'bytes=524288-786431'])

    def test_batched_read_splits_requests_only_at_shard_boundaries(self):
        """32 chunks across three 16-chunk shards: chunks 8-15 of shard 0, all of shard 1 and 0-7
        of shard 2, in two groups of 16 that share shard 1. The reader has no cache, so no group
        leaves a chunk to the other: each sends one range per shard, and the read sends four
        payload ranges, one per shard and group."""
        name = 'straddle'
        data = np.arange(48 * 4, dtype=np.uint8).reshape(48, 1, 4)
        write_custom_shard_array(self.root / name, data, (1, 1, 4), (16, 1, 4))
        chunks = range(8, 40)
        for threads in (1, 4):
            with self.subTest(threads=threads):
                payloads = []

                def capture(handler):
                    if handler.path.startswith(f'/{name}/c/') and self._range_start(handler) is not None:
                        payloads.append(handler.path)
                    return False

                self.server.request_hook = capture
                try:
                    with ZarrReader.open(self.url + '/' + name, threads=threads, memory_cache=None) as reader:
                        out = reader.read_many([np.s_[z:z + 1, 0:1, 0:4] for z in chunks])
                finally:
                    self.server.request_hook = None
                for z, values in zip(chunks, out):
                    np.testing.assert_array_equal(values, data[z:z + 1])
                self.assertEqual(sorted(payloads), [f'/{name}/c/0/0/0', f'/{name}/c/1/0/0', f'/{name}/c/1/0/0',
                                                    f'/{name}/c/2/0/0'])

    def test_batch_retry_rejection_and_invalid_range(self):
        expected, _ = write_v3(self.root/'reject', missing=None)
        shard = (self.root/'reject/c/0/0').read_bytes()
        for mode in ('retry', 'fallback', 'invalid', 'truncated'):
            with self.subTest(mode=mode):
                attempts = []

                def respond(handler):
                    if handler.path != '/reject/c/0/0' or handler.headers.get('Range') != 'bytes=0-479':
                        return False
                    attempts.append(mode)
                    if mode == 'retry':
                        if len(attempts) > 1:
                            return False
                        handler.send_error(503)
                    elif mode == 'fallback':
                        handler.send_error(416)
                    else:
                        handler.send_response(206)
                        trailer = ' trailing' if mode == 'invalid' else ''
                        size = 480 if mode == 'invalid' else 100
                        handler.send_header('Content-Range', f'bytes 0-479/{len(shard)}{trailer}')
                        handler.send_header('Content-Length', str(size))
                        handler.end_headers()
                        handler.wfile.write(shard[:size])
                    return True

                self.server.request_hook = respond
                with ZarrReader.open(self.url + '/reject', threads=4) as reader:
                    if mode in ('invalid', 'truncated'):
                        message = 'Content-Range' if mode == 'invalid' else 'requested HTTP byte range'
                        with self.assertRaisesRegex(RuntimeError, message):
                            reader[:6, :10]
                    else:
                        np.testing.assert_array_equal(reader[:6, :10], expected[:6, :10])
                        self.assertEqual(reader.stats()['remote_fetches'], 6 if mode == 'fallback' else 2)
                self.assertEqual(len(attempts), 2 if mode == 'retry' else 1)

    def test_shard_visit_safety_pending_late_invalid_and_offline(self):
        # 1a. Unconfirmed retained index must not trust stale missing entries or persist .missing.
        with self.subTest(case='unconfirmed_retained_missing_to_present'):
            name = 'visit-unconfirmed'
            root = self.root/name
            write_v3(root, missing=(0, 0))
            expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
            replacement = bytearray((self.root/(name+'-new')/'c/0/0').read_bytes())
            replacement[0] ^= 1
            expected_new[0, 0] = int(expected_new[0, 0]) ^ 1

            cond_started = threading.Event()
            cond_release = threading.Event()
            hold = False

            def hook(handler):
                if hold and handler.path == f'/{name}/c/0/0' and handler.headers.get('If-Match'):
                    cond_started.set()
                    cond_release.wait(5)
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            cache = self.cache/'visit-1a'
            with ZarrReader.open(uri, cache_dir=cache, threads=2, memory_cache=None) as reader:
                _ = reader[0, 5]   # Visit A: chunk (0,0) is missing in A's index.
                _ = reader[0, 10]  # Visit B.
                (root/'c/0/0').write_bytes(replacement)
                hold = True
                with ThreadPoolExecutor(2) as pool:
                    fut = pool.submit(lambda: reader[3:6, 0:5])
                    self.assertTrue(cond_started.wait(5))
                    try:
                        actual_new = reader[0:3, 0:5]
                    finally:
                        cond_release.set()
                    np.testing.assert_array_equal(fut.result(timeout=10), expected_new[3:6, 0:5])
                np.testing.assert_array_equal(actual_new, expected_new[0:3, 0:5])
            with ZarrReader.open(uri, cache_dir=cache, offline=True, memory_cache=None) as offline:
                np.testing.assert_array_equal(offline[0:3, 0:5], expected_new[0:3, 0:5])

        # 1b. A pending visit to B must immediately demote previously trusted shard A.
        with self.subTest(case='pending_visit_demotes_previous_shard'):
            name = 'visit-pending'
            root = self.root/name
            write_v3(root, missing=(0, 0))
            expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
            replacement = bytearray((self.root/(name+'-new')/'c/0/0').read_bytes())
            replacement[0] ^= 2
            expected_new[0, 0] = int(expected_new[0, 0]) ^ 2

            b_started = threading.Event()
            b_release = threading.Event()
            hold_b = False

            def hook(handler):
                if hold_b and handler.path == f'/{name}/c/0/1' and handler.headers.get('If-Match'):
                    b_started.set()
                    b_release.wait(5)
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            cache = self.cache/'visit-1b'
            with ZarrReader.open(uri, cache_dir=cache, threads=2, memory_cache=None) as reader:
                _ = reader[0, 10]  # Visit B (retains B).
                _ = reader[0, 5]   # Visit A (A is confirmed active; (0,0) is missing).
                (root/'c/0/0').write_bytes(replacement)
                hold_b = True
                with ThreadPoolExecutor(2) as pool:
                    fut_b = pool.submit(lambda: reader[3:6, 10:15])
                    self.assertTrue(b_started.wait(5))
                    try:
                        actual_a = reader[0:3, 0:5]
                    finally:
                        b_release.set()
                    fut_b.result(timeout=10)
                np.testing.assert_array_equal(actual_a, expected_new[0:3, 0:5])
            with ZarrReader.open(uri, cache_dir=cache, offline=True, memory_cache=None) as offline:
                np.testing.assert_array_equal(offline[0:3, 0:5], expected_new[0:3, 0:5])

        # 1c. Late out-of-order response after A -> B -> A(old) -> B -> A(new pending) must not restore trust.
        for follow_with_pending in (False, True):
            with self.subTest(case='late_response_obsolete_trust', follow_with_pending=follow_with_pending):
                name = f'visit-late-{follow_with_pending}'
                root = self.root/name
                write_v3(root, missing=(0, 0))
                expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
                replacement = bytearray((self.root/(name+'-new')/'c/0/0').read_bytes())
                replacement[0] ^= 4
                expected_new[0, 0] = int(expected_new[0, 0]) ^ 4

                old_bytes = (root/'c/0/0').read_bytes()
                old_tag = '"' + hashlib.sha256(old_bytes).hexdigest() + '"'
                old_started = threading.Event()
                old_release = threading.Event()
                pending_started = threading.Event()
                pending_release = threading.Event()
                intercept_old = False
                intercept_pending = False

                def hook(handler):
                    nonlocal intercept_old, intercept_pending
                    if (intercept_old and handler.path == f'/{name}/c/0/0' and
                            handler.headers.get('If-Match') == old_tag and
                            handler.headers.get('Range') == 'bytes=120-239'):
                        intercept_old = False
                        old_started.set()
                        old_release.wait(5)
                        handler.send_response(206)
                        handler.send_header('ETag', old_tag)
                        handler.send_header('Content-Range', f'bytes 120-239/{len(old_bytes)}')
                        handler.send_header('Content-Length', '120')
                        handler.end_headers()
                        handler.wfile.write(old_bytes[120:240])
                        return True
                    if (intercept_pending and handler.path == f'/{name}/c/0/0' and
                            handler.headers.get('If-Match') == old_tag and
                            handler.headers.get('Range') == 'bytes=240-359'):
                        intercept_pending = False
                        pending_started.set()
                        pending_release.wait(5)
                        return False
                    return False

                self.server.request_hook = hook
                uri = self.url + '/' + name
                cache = self.cache/f'visit-1c-{follow_with_pending}'
                with ZarrReader.open(uri, cache_dir=cache, threads=2, memory_cache=None) as reader:
                    _ = reader[0, 5]   # Visit A (chunk (0,1), bytes 0..119).
                    _ = reader[0, 10]  # Visit B.
                    intercept_old = True
                    with ThreadPoolExecutor(3) as pool:
                        f_old = pool.submit(lambda: reader[3:6, 0:5])
                        self.assertTrue(old_started.wait(5))
                        _ = reader[3:6, 10:15]  # Newer visit to B.
                        (root/'c/0/0').write_bytes(replacement)
                        f_pending = None
                        try:
                            if follow_with_pending:
                                intercept_pending = True
                                f_pending = pool.submit(lambda: reader[3:6, 5:10])
                                self.assertTrue(pending_started.wait(5))
                            old_release.set()
                            f_old.result(timeout=10)
                            actual = reader[0:3, 0:5]
                        finally:
                            old_release.set()
                            pending_release.set()
                        if f_pending is not None:
                            np.testing.assert_array_equal(f_pending.result(timeout=10), expected_new[3:6, 5:10])
                    np.testing.assert_array_equal(actual, expected_new[0:3, 0:5])
                with ZarrReader.open(uri, cache_dir=cache, offline=True, memory_cache=None) as offline:
                    np.testing.assert_array_equal(offline[0:3, 0:5], expected_new[0:3, 0:5])

        # 1e. Retained-index conditional 206 (without intervening B visit) still must not promote A for missing entries,
        # and concurrent revisited readers on a replaced shard both recover cleanly without 412.
        with self.subTest(case='retained_conditional_never_trusts_missing_and_concurrent_revisit'):
            name = 'visit-r3-f1b'
            root = self.root/name
            write_v3(root, missing=(0, 0))
            expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
            replacement = bytearray((self.root/(name+'-new')/'c/0/0').read_bytes())
            replacement[0] ^= 8
            expected_new[0, 0] = int(expected_new[0, 0]) ^ 8
            uri = self.url + '/' + name
            cache = self.cache/'visit-1e'
            self.server.request_hook = None
            with ZarrReader.open(uri, cache_dir=cache, threads=2, memory_cache=None) as reader:
                _ = reader[0, 5]   # Visit A (chunk (0,0) missing).
                _ = reader[0, 10]  # Visit B.
                _ = reader[3:6, 0:5]  # Revisit A via retained index (conditional 206 succeeds on old A).
                (root/'c/0/0').write_bytes(replacement)  # Replace A without another B visit.
                # Missing entry (0,0) must still refresh A's index rather than trusting retained A!
                np.testing.assert_array_equal(reader[0:3, 0:5], expected_new[0:3, 0:5])
            with ZarrReader.open(uri, cache_dir=cache, offline=True, memory_cache=None) as offline:
                np.testing.assert_array_equal(offline[0:3, 0:5], expected_new[0:3, 0:5])

            # Concurrent revisited readers on a replaced shard (Defect F1-B).
            name2 = 'visit-f1b'
            root2 = self.root/name2
            write_v3(root2, missing=None)
            expected2, _ = write_v3(self.root/(name2+'-new'), missing=None)
            repl2 = bytearray((self.root/(name2+'-new')/'c/0/0').read_bytes())
            repl2[120] ^= 0x11
            repl2[240] ^= 0x22
            expected2[0, 5] = int(expected2[0, 5]) ^ 0x11
            expected2[3, 0] = int(expected2[3, 0]) ^ 0x22
            barrier = threading.Barrier(2, timeout=5)

            def sync_412(handler):
                if handler.path == f'/{name2}/c/0/0' and handler.headers.get('If-Match') and \
                        handler.headers.get('Range') in ('bytes=120-239', 'bytes=240-359'):
                    try:
                        barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                return False

            with ZarrReader.open(self.url + '/' + name2, threads=2, memory_cache=None) as reader:
                _ = reader[0, 0]   # Visit A.
                _ = reader[0, 10]  # Visit B.
                (root2/'c/0/0').write_bytes(bytes(repl2))
                self.server.request_hook = sync_412
                with ThreadPoolExecutor(2) as pool:
                    fa = pool.submit(lambda: reader[0:3, 5:10])
                    fb = pool.submit(lambda: reader[3:6, 0:5])
                    np.testing.assert_array_equal(fa.result(timeout=10), expected2[0:3, 5:10])
                    np.testing.assert_array_equal(fb.result(timeout=10), expected2[3:6, 0:5])

        # 1d. Invalid offset in a retained index must fall through to fetch a repaired shard.
        for batched in (False, True):
            with self.subTest(case='invalid_retained_offset_repaired', batched=batched):
                name = f'visit-invalid-{batched}'
                root = self.root/name
                write_v3(root, missing=None)
                expected_repaired, _ = write_v3(self.root/(name+'-repaired'), missing=None)
                repaired = bytearray((self.root/(name+'-repaired')/'c/0/0').read_bytes())
                repaired[240] ^= 1
                expected_repaired[3, 0] = int(expected_repaired[3, 0]) ^ 1

                shard_path = root/'c/0/0'
                broken = bytearray(shard_path.read_bytes())
                idx_start = len(broken) - 68
                broken[idx_start + 32 : idx_start + 40] = (2**63).to_bytes(8, 'little')
                broken[-4:] = crc32c(broken[idx_start:-4]).to_bytes(4, 'little')
                shard_path.write_bytes(bytes(broken))

                self.server.request_hook = None
                with ZarrReader.open(self.url + '/' + name, threads=2, memory_cache=None) as reader:
                    _ = reader[0, 0]   # Visit A (valid chunk (0,0)), caches A with broken entry (1,0).
                    _ = reader[0, 10]  # Visit B.
                    shard_path.write_bytes(bytes(repaired))
                    selection = np.s_[3:6, :10] if batched else np.s_[3:6, 0:5]
                    np.testing.assert_array_equal(reader[selection], expected_repaired[selection])

    def test_bounded_per_shard_recovery_and_termination(self):
        # 2a. Three independently replaced shards in one batch with threads=1 recover cleanly,
        # while an untouched fourth shard keeps its retained index without re-fetching.
        name = 'recover-three'
        root = self.root/name
        expected_old, _ = write_v3(root, missing=None)
        expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
        for rel, coord in (('c/0/0', (3, 5)), ('c/0/1', (3, 15)), ('c/1/0', (9, 5))):
            raw = bytearray((self.root/(name+'-new')/rel).read_bytes())
            raw[360] ^= 0x55
            (self.root/(name+'-new')/rel).write_bytes(bytes(raw))
            expected_new[coord] = int(expected_new[coord]) ^ 0x55

        index_gets = {}

        def capture(handler):
            if handler.headers.get('Range') == 'bytes=-68':
                index_gets[handler.path] = index_gets.get(handler.path, 0) + 1
            return False

        self.server.request_hook = capture
        with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
            for coord in ((0, 0), (0, 10), (6, 0), (6, 10)):
                _ = reader[coord]
            for rel in ('c/0/0', 'c/0/1', 'c/1/0'):
                (root/rel).write_bytes((self.root/(name+'-new')/rel).read_bytes())
            selections = [np.s_[3:6, 5:10], np.s_[3:6, 15:20], np.s_[9:12, 5:10], np.s_[9:12, 15:20]]
            results = reader.read_many(selections)
            for actual, sel in zip(results[:3], selections[:3]):
                np.testing.assert_array_equal(actual, expected_new[sel])
            np.testing.assert_array_equal(results[3], expected_old[selections[3]])
        self.assertEqual(index_gets[f'/{name}/c/0/0'], 2)
        self.assertEqual(index_gets[f'/{name}/c/0/1'], 2)
        self.assertEqual(index_gets[f'/{name}/c/1/0'], 2)
        self.assertEqual(index_gets[f'/{name}/c/1/1'], 1)

        # 2b. A shard that repeatedly returns 412 terminates after one refresh while healthy shards succeed and cache.
        name = 'recover-bound'
        root = self.root/name
        expected_old, _ = write_v3(root, missing=None)
        expected_new, _ = write_v3(self.root/(name+'-new'), missing=None)
        raw01 = bytearray((self.root/(name+'-new')/'c/0/1').read_bytes())
        raw01[120] ^= 0x33
        expected_new[0, 15] = int(expected_new[0, 15]) ^ 0x33
        (self.root/(name+'-new')/'c/0/1').write_bytes(bytes(raw01))

        churn_index_gets = 0
        churn_payload_gets = 0
        force_412 = False

        def churn_hook(handler):
            nonlocal churn_index_gets, churn_payload_gets
            if handler.path == f'/{name}/c/0/0':
                if handler.headers.get('Range') == 'bytes=-68':
                    churn_index_gets += 1
                    return False
                if force_412 and handler.headers.get('If-Match'):
                    churn_payload_gets += 1
                    handler.send_error(412)
                    return True
            return False

        self.server.request_hook = churn_hook
        storage = MemoryCache(4096)
        with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=storage) as reader:
            _ = reader[0, 0]
            _ = reader[0, 10]
            _ = reader[6, 10]
            (root/'c/0/1').write_bytes((self.root/(name+'-new')/'c/0/1').read_bytes())
            force_412 = True
            with self.assertRaisesRegex(RuntimeError, '412'):
                reader.read_many([np.s_[3:6, 0:5], np.s_[0:3, 15:20]])
            # Bounded: initial prime (1) + at most 1 refresh (1) = 2 index fetches, 2 failed payload attempts.
            self.assertEqual(churn_index_gets, 2)
            self.assertEqual(churn_payload_gets, 2)
            fetches_before = reader.stats()['remote_fetches']
            np.testing.assert_array_equal(reader[0:3, 15:20], expected_new[0:3, 15:20])
            self.assertEqual(reader.stats()['remote_fetches'], fetches_before)

    def test_per_chunk_error_isolation_and_singleflight(self):
        # 3a. Held invalid Content-Range on shard 0/0 must not block or fail concurrent SingleFlight reader of shard 0/1.
        with self.subTest(case='held_invalid_content_range_concurrent_singleflight'):
            name = 'iso-content-range'
            expected, _ = write_v3(self.root/name, missing=None)
            shard0 = (self.root/name/'c/0/0').read_bytes()
            bad_held = threading.Event()
            bad_release = threading.Event()

            def hook(handler):
                if handler.path == f'/{name}/c/0/0' and handler.headers.get('Range') == 'bytes=0-119':
                    bad_held.set()
                    bad_release.wait(5)
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes 1-119/{len(shard0)}')
                    handler.send_header('Content-Length', '120')
                    handler.end_headers()
                    handler.wfile.write(shard0[:120])
                    return True
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            storage = MemoryCache(4096)
            with ZarrReader.open(uri, threads=2, memory_cache=storage) as r1, \
                    ZarrReader.open(uri, threads=2, memory_cache=storage) as r2, \
                    ThreadPoolExecutor(2) as pool:
                f1 = pool.submit(lambda: r1.read_many([np.s_[0:3, 0:5], np.s_[0:3, 10:15]]))
                self.assertTrue(bad_held.wait(5))
                try:
                    f2 = pool.submit(lambda: r2[0:3, 10:15])
                    # Must complete BEFORE bad_release is set.
                    np.testing.assert_array_equal(f2.result(timeout=5), expected[0:3, 10:15])
                finally:
                    bad_release.set()
                with self.assertRaisesRegex(RuntimeError, 'Content-Range'):
                    f1.result(timeout=10)
                fetches_before = r2.stats()['remote_fetches']
                np.testing.assert_array_equal(r2[0:3, 10:15], expected[0:3, 10:15])
                self.assertEqual(r2.stats()['remote_fetches'], fetches_before)

        # 3b. Bad index offset in shard 0/0 must isolate to that chunk, leaving sibling chunk and shard 0/1 healthy & cached.
        with self.subTest(case='invalid_index_offset_isolated'):
            name = 'iso-bad-offset'
            expected, _ = write_v3(self.root/name, missing=None)
            shard0_path = self.root/name/'c/0/0'
            broken = bytearray(shard0_path.read_bytes())
            idx_start = len(broken) - 68
            broken[idx_start : idx_start + 8] = (2**63).to_bytes(8, 'little')
            broken[-4:] = crc32c(broken[idx_start:-4]).to_bytes(4, 'little')
            shard0_path.write_bytes(bytes(broken))

            self.server.request_hook = None
            storage = MemoryCache(4096)
            with ZarrReader.open(self.url + '/' + name, threads=2, memory_cache=storage) as reader:
                with self.assertRaisesRegex(RuntimeError, 'offset/length'):
                    reader.read_many([np.s_[0:3, 0:5], np.s_[0:3, 5:10], np.s_[0:3, 10:15]])
                fetches_before = reader.stats()['remote_fetches']
                np.testing.assert_array_equal(reader[0:3, 5:10], expected[0:3, 5:10])
                np.testing.assert_array_equal(reader[0:3, 10:15], expected[0:3, 10:15])
                self.assertEqual(reader.stats()['remote_fetches'], fetches_before)

        # 3c. HTTP 416 merged-range fallback isolates bad individual chunk from healthy sibling and concurrent reader.
        with self.subTest(case='http_416_fallback_isolated'):
            name = 'iso-416'
            expected, _ = write_v3(self.root/name, missing=None)
            shard0 = (self.root/name/'c/0/0').read_bytes()
            bad_held = threading.Event()
            bad_release = threading.Event()

            def hook(handler):
                if handler.path != f'/{name}/c/0/0':
                    return False
                rng = handler.headers.get('Range')
                if rng == 'bytes=0-239':
                    handler.send_error(416)
                    return True
                if rng == 'bytes=0-119':
                    bad_held.set()
                    bad_release.wait(5)
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes 1-119/{len(shard0)}')
                    handler.send_header('Content-Length', '120')
                    handler.end_headers()
                    handler.wfile.write(shard0[:120])
                    return True
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            storage = MemoryCache(4096)
            with ZarrReader.open(uri, threads=2, memory_cache=storage) as r1, \
                    ZarrReader.open(uri, threads=2, memory_cache=storage) as r2, \
                    ThreadPoolExecutor(2) as pool:
                f1 = pool.submit(lambda: r1.read_many([np.s_[0:3, 0:5], np.s_[0:3, 5:10]]))
                self.assertTrue(bad_held.wait(5))
                try:
                    f2 = pool.submit(lambda: r2[0:3, 5:10])
                    np.testing.assert_array_equal(f2.result(timeout=5), expected[0:3, 5:10])
                finally:
                    bad_release.set()
                with self.assertRaisesRegex(RuntimeError, 'Content-Range'):
                    f1.result(timeout=10)
                fetches_before = r2.stats()['remote_fetches']
                np.testing.assert_array_equal(r2[0:3, 5:10], expected[0:3, 5:10])
                self.assertEqual(r2.stats()['remote_fetches'], fetches_before)

        # 3d. Individual HTTP 400 failure on one shard does not poison healthy shard.
        with self.subTest(case='individual_request_failure_isolated'):
            name = 'iso-http-400'
            expected, _ = write_v3(self.root/name, missing=None)

            def hook(handler):
                if handler.path == f'/{name}/c/0/0' and handler.headers.get('Range') == 'bytes=0-119':
                    handler.send_error(400)
                    return True
                return False

            self.server.request_hook = hook
            storage = MemoryCache(4096)
            with ZarrReader.open(self.url + '/' + name, threads=2, memory_cache=storage) as reader:
                with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
                    reader.read_many([np.s_[0:3, 0:5], np.s_[0:3, 10:15]])
                fetches_before = reader.stats()['remote_fetches']
                np.testing.assert_array_equal(reader[0:3, 10:15], expected[0:3, 10:15])
                self.assertEqual(reader.stats()['remote_fetches'], fetches_before)

    def test_partial_raw_cache_reads_slab_and_mmap(self):
        name = 'partial-raw'
        data = np.arange(64 * 64 * 128, dtype=np.uint32).astype(np.uint8).reshape(64, 64, 128)
        writer = ZarrWriter.create(self.root/name, shape=data.shape, chunks=(64, 64, 64),
                                   dtype='u1', version=3, shards=data.shape, compressor=None, separator='/')
        writer[:] = data
        uri = self.url + '/' + name
        cache = self.cache/'partial-raw-cache'

        # Warm the raw disk cache with both 256 KiB chunks.
        with ZarrReader.open(uri, cache_dir=cache, threads=2, memory_cache=None) as reader:
            warm = reader.read_many([np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 64:65]])
            self.assertEqual(warm[0][0, 0, 0], data[0, 0, 0])
            self.assertEqual(warm[1][0, 0, 0], data[0, 0, 64])

        sels = [np.s_[10:11, 20:21, 30:31], np.s_[10:11, 20:21, 94:95]]
        proc_io = Path('/proc/self/io')

        def rchar():
            for line in proc_io.read_text().splitlines():
                if line.startswith('rchar:'):
                    return int(line.split(':')[1].strip())
            return None

        for mode in ('slab', 'mmap'):
            for offline in (False, True):
                with self.subTest(mode=mode, offline=offline):
                    with ZarrReader.open(uri, cache_dir=cache, threads=1, memory_cache=None,
                                         read_mode=mode, offline=offline) as reader:
                        # First call warms mmap cache / scratch buffer.
                        out = reader.read_many(sels)
                        self.assertEqual(out[0][0, 0, 0], data[10, 20, 30])
                        self.assertEqual(out[1][0, 0, 0], data[10, 20, 94])
                        self.assertEqual(reader.stats()['remote_fetches'], 0)
                        if proc_io.exists():
                            # Measure 1 iteration vs 21 iterations to cancel /proc/self/io read overhead.
                            c0 = rchar()
                            reader.read_many(sels)
                            c1 = rchar()
                            for _ in range(21):
                                reader.read_many(sels)
                            c2 = rchar()
                            delta_20 = (c2 - c1) - (c1 - c0)
                            bytes_per_call = delta_20 / 20.0
                            if mode == 'slab':
                                self.assertLessEqual(bytes_per_call, 16.0)
                            else:
                                self.assertLessEqual(bytes_per_call, 16.0)

        # Mixed warm + cold batch preserves partial raw hit and still batches cold remote misses.
        mixed_name = 'partial-mixed'
        mixed_data = np.arange(64 * 64 * 192, dtype=np.uint32).astype(np.uint8).reshape(64, 64, 192)
        writer = ZarrWriter.create(self.root/mixed_name, shape=mixed_data.shape, chunks=(64, 64, 64),
                                   dtype='u1', version=3, shards=mixed_data.shape, compressor=None, separator='/')
        writer[:] = mixed_data
        mixed_uri = self.url + '/' + mixed_name
        mixed_cache = self.cache/'partial-mixed-cache'
        with ZarrReader.open(mixed_uri, cache_dir=mixed_cache, threads=2, memory_cache=None) as reader:
            # Warm only chunk 0.
            self.assertEqual(reader[0, 0, 0], mixed_data[0, 0, 0])
        ranges = []

        def capture_mixed(handler):
            if handler.path == f'/{mixed_name}/c/0/0/0' and handler.headers.get('Range'):
                ranges.append(handler.headers['Range'])
            return False

        self.server.request_hook = capture_mixed
        with ZarrReader.open(mixed_uri, cache_dir=mixed_cache, threads=2, memory_cache=None, read_mode='slab') as reader:
            out = reader.read_many([np.s_[1:2, 2:3, 3:4], np.s_[1:2, 2:3, 67:68], np.s_[1:2, 2:3, 131:132]])
            self.assertEqual(out[0][0, 0, 0], mixed_data[1, 2, 3])
            self.assertEqual(out[1][0, 0, 0], mixed_data[1, 2, 67])
            self.assertEqual(out[2][0, 0, 0], mixed_data[1, 2, 131])
        # Chunk 0 was warm on disk; chunks 1 and 2 coalesced into one 512 KiB range!
        self.assertEqual(len(ranges), 2)
        self.assertIn('bytes=262144-786431', ranges)

    def test_full_read_revision_consistency_across_windows_and_ranges(self):
        # 1. Cross-plan (2 windows) two-shard interleaved replacement fails fast instead of mixing revisions.
        #    Each window holds two chunks of shard 0 and requests them itself, so shard 0 is read in
        #    both windows. Its first range is answered from revision 1, the shard is then replaced,
        #    and its later ranges are held until the replacement.
        with self.subTest(case='cross_plan_two_shard_interleaved'):
            name = 'rev-cross-plan-interleaved'
            v1_data = np.arange(20 * 2 * 4, dtype=np.uint8).reshape(20, 2, 4)
            v2_data = (v1_data.astype(np.uint16) + 100).astype(np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (20, 1, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (20, 1, 4))
            v1_s0 = (self.root / name / 'c/0/0/0').read_bytes()
            replaced = False
            changed, first_range = threading.Event(), self._first_range()

            def hook(handler):
                nonlocal replaced
                if handler.path != f'/{name}/c/0/0/0' or self._range_start(handler) is None:
                    return False
                if not first_range():
                    self._after(changed)  # a later range of shard 0
                    return False
                self._send_range(handler, v1_s0)
                replaced = True
                (self.root / name / 'c/0/0/0').write_bytes((self.root / (name + '-v2') / 'c/0/0/0').read_bytes())
                changed.set()
                return True

            self.server.request_hook = hook
            sels = ([np.s_[y:y + 1, 0:1, 0:4] for y in (0, 1)] + [np.s_[y:y + 1, 1:2, 0:4] for y in range(14)]
                    + [np.s_[y:y + 1, 0:1, 0:4] for y in (17, 16)])
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many(sels)
            self.assertTrue(replaced)

        # 2. Cross-plan single-shard retained replacement must fail the later range after the first commits.
        #    Chunks 1-18 are read in two ranges, one per window: chunks 1-16 and 17-18.
        with self.subTest(case='cross_plan_single_shard_retained'):
            name = 'rev-cross-plan-retained'
            v1_data = np.arange(20 * 4, dtype=np.uint8).reshape(20, 4)
            v2_data = (v1_data.astype(np.uint16) + 77).astype(np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 4), (20, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 4), (20, 4))
            replaced = False
            suffix_gets = 0
            changed = threading.Event()

            def hook(handler):
                nonlocal replaced, suffix_gets
                if handler.path == f'/{name}/c/0/0':
                    rng = handler.headers.get('Range')
                    start = self._range_start(handler)
                    if rng == 'bytes=-324':
                        suffix_gets += 1
                    elif start is not None and start > 4:
                        self._after(changed)  # the later range
                    elif not replaced and start == 4:
                        replaced = True
                        # Replace on disk right after the range from chunk 1 starts; serve v1 for it.
                        v1_bytes = (self.root / name / 'c/0/0').read_bytes()
                        (self.root / name / 'c/0/0').write_bytes((self.root / (name + '-v2') / 'c/0/0').read_bytes())
                        self._send_range(handler, v1_bytes)
                        changed.set()
                        return True
                return False

            self.server.request_hook = hook
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                np.testing.assert_array_equal(reader[0:1, 0:4], v1_data[0:1, 0:4])
                sels = [np.s_[y:y + 1, 0:4] for y in range(1, 19)]
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many(sels)
            self.assertTrue(replaced)
            self.assertEqual(suffix_gets, 1)

        # 3. Intra-plan commit-once two-range split prevents mixed (v1, v2) and contradictory offline .missing.
        with self.subTest(case='intra_plan_commit_once_two_ranges'):
            # Build 3-chunk shard (chunk 2 primes retained index, chunks 0 & 1 are uncached and >512 KiB combined).
            name = 'rev-intra-plan-3chunk'
            v1_data = np.full((64, 64, 240), 11, dtype=np.uint8)
            v2_data = np.full((64, 64, 240), 22, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 80), (64, 64, 240))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 80), (64, 64, 240),
                                     missing_chunks=[(0, 0, 1)])
            v1_bytes = (self.root / name / 'c/0/0/0').read_bytes()
            v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            cache_dir = self.cache / 'rev-intra-plan-3chunk-cache'
            suffix_gets = 0
            replaced = False
            r0_swapped = threading.Event()

            def hook3(handler):
                nonlocal suffix_gets, replaced
                if handler.path == f'/{name}/c/0/0/0':
                    rng = handler.headers.get('Range')
                    if rng == 'bytes=-52':
                        suffix_gets += 1
                    elif rng == 'bytes=0-327679' and not replaced:
                        replaced = True
                        (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                        r0_swapped.set()
                        handler.send_response(206)
                        handler.send_header('Content-Range', f'bytes 0-327679/{len(v1_bytes)}')
                        handler.send_header('Content-Length', '327680')
                        handler.send_header('ETag', v1_etag)
                        handler.end_headers()
                        handler.wfile.write(v1_bytes[:327680])
                        return True
                    elif rng == 'bytes=327680-655359':
                        r0_swapped.wait(5)
                return False

            self.server.request_hook = hook3
            uri = self.url + '/' + name
            with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None) as reader:
                self.assertEqual(reader[0, 0, 160], 11)
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many([np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 80:81]])
            self.assertTrue(replaced)
            self.assertEqual(suffix_gets, 1)
            # Offline reopen: chunk 0 is v1, chunk 1 has NO contradictory .missing marker!
            self.server.request_hook = None
            with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None,
                                 offline=True) as offline_reader:
                self.assertEqual(offline_reader[0, 0, 0], 11)
                with self.assertRaises(CacheMissError):
                    _ = offline_reader[0, 0, 80]

        # 3b. HTTP 416 fallback: once member 0 commits on v1, member 1 receiving 412 MUST fail fast (no mixed v1/v2).
        with self.subTest(case='http_416_fallback_commit_once_no_mixed_revisions'):
            name = 'rev-416-commit-once'
            v1_data = np.full((64, 64, 128), 41, dtype=np.uint8)
            v2_data = np.full((64, 64, 128), 82, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 64), (64, 64, 128))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 64), (64, 64, 128))
            v1_bytes = (self.root / name / 'c/0/0/0').read_bytes()
            v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            replaced = False
            m0_swapped = threading.Event()

            def hook416(handler):
                nonlocal replaced
                if handler.path != f'/{name}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range')
                if rng == 'bytes=0-524287':
                    handler.send_error(416)
                    return True
                if rng == 'bytes=0-262143' and not replaced:
                    replaced = True
                    (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                    m0_swapped.set()
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes 0-262143/{len(v1_bytes)}')
                    handler.send_header('Content-Length', '262144')
                    handler.send_header('ETag', v1_etag)
                    handler.end_headers()
                    handler.wfile.write(v1_bytes[:262144])
                    return True
                if rng == 'bytes=262144-524287':
                    m0_swapped.wait(5)
                return False

            self.server.request_hook = hook416
            storage = MemoryCache(1 << 20)
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=storage) as reader:
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many([np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 64:65]])
                # Member 0 (v1) is already cached cleanly without double-delivery or abandoned claim.
                fetches_before = reader.stats()['remote_fetches']
                self.assertEqual(reader[0, 0, 0], 41)
                self.assertEqual(reader.stats()['remote_fetches'], fetches_before)
            self.assertTrue(replaced)

        # 4. Cross-plan offline missing-to-present contradiction prevented. The 16-chunk groups share
        #    one index fetch, so the read either uses revision 1 throughout (chunk 16 missing) or
        #    fails; it never caches chunk 0 from revision 1 together with chunk 16 from revision 2.
        #    As in case 1, each window holds two chunks of shard 0, so shard 0 is read in both.
        with self.subTest(case='cross_plan_offline_missing_contradiction'):
            name = 'rev-cross-plan-missing'
            v1_data = np.full((20, 2, 4), 33, dtype=np.uint8)
            v2_data = np.full((20, 2, 4), 44, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (20, 1, 4),
                                     missing_chunks=[(16, 0, 0)])
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (20, 1, 4))
            v1_s0 = (self.root / name / 'c/0/0/0').read_bytes()
            cache_dir = self.cache / 'rev-cross-plan-missing-cache'
            replaced = False
            changed, first_range = threading.Event(), self._first_range()
            index_gets = 0

            def hook(handler):
                nonlocal replaced, index_gets
                if handler.path != f'/{name}/c/0/0/0':
                    return False
                if (handler.headers.get('Range') or '').startswith('bytes=-'):
                    index_gets += 1
                    if index_gets > 1:
                        self._after(changed)  # the later window revalidates the missing entry
                    return False
                if not first_range():
                    self._after(changed)  # a later range of shard 0
                    return False
                self._send_range(handler, v1_s0)
                replaced = True
                (self.root / name / 'c/0/0/0').write_bytes((self.root / (name + '-v2') / 'c/0/0/0').read_bytes())
                changed.set()
                return True

            self.server.request_hook = hook
            uri = self.url + '/' + name
            sels = ([np.s_[y:y + 1, 0:1, 0:4] for y in (0, 1)] + [np.s_[y:y + 1, 1:2, 0:4] for y in range(14)]
                    + [np.s_[y:y + 1, 0:1, 0:4] for y in (17, 16)])
            with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None) as reader:
                try:
                    out = reader.read_many(sels)
                except RuntimeError as error:
                    self.assertRegex(str(error), '412|changed')
                else:
                    # Only a read that never saw revision 2's index may succeed, and then with revision 1 only.
                    self.assertEqual(index_gets, 1)
                    self.assertEqual((int(out[0].flat[0]), int(out[-1].flat[0])), (33, 7))
            self.assertTrue(replaced)
            self.server.request_hook = None
            with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None,
                                 offline=True) as offline_reader:
                def offline_value(sel):
                    try:
                        return int(offline_reader[sel].flat[0])
                    except CacheMissError:
                        return None
                self.assertIn(offline_value(np.s_[0:1, 0:1, 0:4]), (33, None))
                self.assertIn(offline_value(np.s_[16:17, 0:1, 0:4]), (7, None))

        # 5. Foreign SingleFlight claim with different shard revision fails Reader A without blocking Reader B.
        with self.subTest(case='foreign_singleflight_revision_conflict'):
            name = 'rev-foreign-sf'
            v1_data = np.full((2, 4), 51, dtype=np.uint8)
            v2_data = np.full((2, 4), 62, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 4), (2, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 4), (2, 4))
            v1_bytes = (self.root / name / 'c/0/0').read_bytes()
            v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0').read_bytes()
            b_holding = threading.Event()
            release_b = threading.Event()

            def hook(handler):
                if handler.path == f'/{name}/c/0/0':
                    rng = handler.headers.get('Range')
                    if rng == 'bytes=0-3':
                        # Reader B fetched v1 index and is now reading chunk 0; swap disk to v2 before waking Reader A.
                        (self.root / name / 'c/0/0').write_bytes(v2_bytes)
                        b_holding.set()
                        release_b.wait(5)
                        handler.send_response(206)
                        handler.send_header('Content-Range', f'bytes 0-3/{len(v1_bytes)}')
                        handler.send_header('Content-Length', '4')
                        handler.send_header('ETag', v1_etag)
                        handler.end_headers()
                        handler.wfile.write(v1_bytes[0:4])
                        return True
                    if rng == 'bytes=4-7':
                        # Reader A is fetching chunk 1 from v2; let Reader B finish chunk 0 on v1.
                        release_b.set()
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            with ZarrReader.open(uri, threads=2, memory_cache=None) as rb, \
                    ZarrReader.open(uri, threads=2, memory_cache=None) as ra, \
                    ThreadPoolExecutor(2) as pool:
                fb = pool.submit(lambda: rb[0:1, 0:4])
                self.assertTrue(b_holding.wait(5))
                try:
                    fa = pool.submit(lambda: ra.read_many([np.s_[0:1, 0:4], np.s_[1:2, 0:4]]))
                    with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                        fa.result(timeout=10)
                    np.testing.assert_array_equal(fb.result(timeout=5), v1_data[0:1, 0:4])
                finally:
                    release_b.set()

        # 6. Weak and absent ETags succeed across 16-chunk groups when unchanged, and fail when mutated.
        for tag_mode in ('weak', 'absent'):
            with self.subTest(case=f'etag_{tag_mode}_multi_window'):
                name = f'rev-etag-{tag_mode}'
                v1_data = np.arange(20 * 2 * 4, dtype=np.uint8).reshape(20, 2, 4)
                v2_data = (v1_data.astype(np.uint16) + 90).astype(np.uint8)
                write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (20, 1, 4))
                # Make v2 have a missing entry in unused chunk (19, 0, 0) so index bytes mutate even if total size differs or matches.
                write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (20, 1, 4),
                                         missing_chunks=[(19, 0, 0)])
                mutate = False
                mutated = False
                changed, first_range = threading.Event(), self._first_range()

                def serve_etag(handler):
                    nonlocal mutated
                    if not handler.path.startswith(f'/{name}/c/'):
                        return False
                    rel = handler.path[len(f'/{name}/'):]
                    fpath = self.root / name / rel
                    rng = handler.headers.get('Range')
                    first = False
                    if mutate and rel == 'c/0/0/0' and self._range_start(handler) is not None:
                        first = first_range()
                        if not first:
                            self._after(changed)  # a later range of shard 0
                    raw = fpath.read_bytes()
                    if rng and rng.startswith('bytes='):
                        spec = rng[6:]
                        if spec.startswith('-'):
                            n = int(spec[1:])
                            start, end = len(raw) - n, len(raw) - 1
                        else:
                            a, b = spec.split('-')
                            start, end = int(a), int(b)
                        chunk = raw[start:end + 1]
                        handler.send_response(206)
                        handler.send_header('Content-Range', f'bytes {start}-{end}/{len(raw)}')
                        handler.send_header('Content-Length', str(len(chunk)))
                        if tag_mode == 'weak':
                            handler.send_header('ETag', 'W/"' + hashlib.sha256(raw).hexdigest()[:16] + '"')
                        handler.end_headers()
                        handler.wfile.write(chunk)
                        if first:  # the shard changes once its first range has been served
                            mutated = True
                            (self.root / name / 'c/0/0/0').write_bytes(
                                (self.root / (name + '-v2') / 'c/0/0/0').read_bytes())
                            changed.set()
                        return True
                    return False

                self.server.request_hook = serve_etag
                sels = ([np.s_[y:y + 1, 0:1, 0:4] for y in (0, 1)] + [np.s_[y:y + 1, 1:2, 0:4] for y in range(14)]
                        + [np.s_[y:y + 1, 0:1, 0:4] for y in (17, 16)])
                with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                    out = reader.read_many(sels)
                    np.testing.assert_array_equal(out[0], v1_data[0:1, 0:1, 0:4])
                    np.testing.assert_array_equal(out[-1], v1_data[16:17, 0:1, 0:4])
                    mutate = True
                    with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                        reader.read_many(sels)

        # 7. Non-batched sharded path (chunk_bytes > 512 KiB) enforces full-read revision pinning.
        with self.subTest(case='non_batched_large_chunk_sharded_consistency'):
            name = 'rev-non-batched-large'
            v1_data = np.full((64, 64, 260), 17, dtype=np.uint8)
            v2_data = np.full((64, 64, 260), 29, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 130), (64, 64, 260))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 130), (64, 64, 260))
            v1_bytes = (self.root / name / 'c/0/0/0').read_bytes()
            v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            replaced = False
            c0_swapped = threading.Event()

            def hook(handler):
                nonlocal replaced
                if handler.path == f'/{name}/c/0/0/0':
                    rng = handler.headers.get('Range')
                    if rng == 'bytes=0-532479' and not replaced:
                        replaced = True
                        (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                        c0_swapped.set()
                        handler.send_response(206)
                        handler.send_header('Content-Range', f'bytes 0-532479/{len(v1_bytes)}')
                        handler.send_header('Content-Length', '532480')
                        handler.send_header('ETag', v1_etag)
                        handler.end_headers()
                        handler.wfile.write(v1_bytes[:532480])
                        return True
                    if rng == 'bytes=532480-1064959':
                        c0_swapped.wait(5)
                return False

            self.server.request_hook = hook
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many([np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 130:131]])
            self.assertTrue(replaced)

        # 8. Multi-shard pre-commit recovery across windows succeeds when all shards changed before read_many.
        with self.subTest(case='multi_shard_pre_commit_recovery_across_windows'):
            name = 'rev-multi-shard-precommit'
            v1_data = np.arange(10 * 3 * 4, dtype=np.uint8).reshape(10, 3, 4)
            v2_data = (v1_data.astype(np.uint16) + 123).astype(np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (10, 1, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (10, 1, 4))
            self.server.request_hook = None
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                # Prime all 3 shards into retained LRU.
                for sx in range(3):
                    np.testing.assert_array_equal(reader[0:1, sx:sx + 1, 0:4], v1_data[0:1, sx:sx + 1, 0:4])
                # Replace all 3 shards BEFORE read_many begins.
                for sx in range(3):
                    (self.root / name / f'c/0/{sx}/0').write_bytes(
                        (self.root / (name + '-v2') / f'c/0/{sx}/0').read_bytes())
                # Request 21 chunks across all 3 shards (2 batching windows).
                sels = [np.s_[y:y + 1, sx:sx + 1, 0:4] for y in range(1, 8) for sx in range(3)]
                out = reader.read_many(sels)
                for idx_s, sel in enumerate(sels):
                    np.testing.assert_array_equal(out[idx_s], v2_data[sel])

        # 9. Case 8 with shard 0's ranges held in one order: both windows send a range with the replaced index,
        #    the first is answered (412) and its window refreshes the index, reads and commits revision 2, and
        #    only then is the second answered (412). That 412 is against the index the refresh replaced, not a
        #    change after the commit, so the second window must read with the refreshed index. Rows 1-8 are
        #    read so that the second window holds two chunks of shard 0 and sends a range of its own in
        #    either settle order.
        with self.subTest(case='multi_shard_stale_range_after_refresh_commit'):
            name = 'rev-multi-shard-stale-after-commit'
            v1_data = np.arange(10 * 3 * 4, dtype=np.uint8).reshape(10, 3, 4)
            v2_data = (v1_data.astype(np.uint16) + 123).astype(np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (10, 1, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (10, 1, 4))
            tag = lambda path: '"' + hashlib.sha256(path.read_bytes()).hexdigest() + '"'
            v1_tag, v2_tag = tag(self.root / name / 'c/0/0/0'), tag(self.root / (name + '-v2') / 'c/0/0/0')
            lock = threading.Lock()
            stale = 0
            both_sent, v2_read = threading.Event(), threading.Event()

            def hook(handler):
                nonlocal stale
                if handler.path != f'/{name}/c/0/0/0' or self._range_start(handler) is None:
                    return False
                if handler.headers.get('If-Match') == v2_tag:
                    v2_read.set()
                elif handler.headers.get('If-Match') == v1_tag:
                    with lock:
                        stale += 1
                        n = stale
                    if n == 1:
                        both_sent.wait(5)  # until the other window has sent its range too
                    elif n == 2:
                        both_sent.set()
                        self._after(v2_read)  # until the first window has read revision 2
                return False

            self.server.request_hook = None
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                for sx in range(3):
                    np.testing.assert_array_equal(reader[0:1, sx:sx + 1, 0:4], v1_data[0:1, sx:sx + 1, 0:4])
                for sx in range(3):
                    (self.root / name / f'c/0/{sx}/0').write_bytes(
                        (self.root / (name + '-v2') / f'c/0/{sx}/0').read_bytes())
                self.server.request_hook = hook
                sels = [np.s_[y:y + 1, sx:sx + 1, 0:4] for y in range(1, 9) for sx in range(3)]
                out = reader.read_many(sels)
                for idx_s, sel in enumerate(sels):
                    np.testing.assert_array_equal(out[idx_s], v2_data[sel])
            self.assertEqual(stale, 2)
            self.assertTrue(v2_read.is_set())

        self.server.request_hook = None

    def test_concurrent_non_batched_pre_read_refresh_and_termination(self):
        # 1. Large chunks (>512 KiB, non-batched path) with 4 workers hitting stale retained v1
        #    concurrently must share the single pre-commit refresh and all return v2.
        with self.subTest(case='large_chunks_multi_worker_shared_refresh'):
            name = 'nb-large-shared-refresh'
            v1_data = np.full((128, 64, 520), 11, dtype=np.uint8)
            v2_data = np.full((128, 64, 520), 22, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 130), (64, 64, 520))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 130), (64, 64, 520))
            v1_etag = '"' + hashlib.sha256((self.root / name / 'c/0/0/0').read_bytes()).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()

            barrier = threading.Barrier(3, timeout=5)
            v1_hits = 0
            v2_suffix_gets = 0
            hook_lock = threading.Lock()

            def hook(handler):
                nonlocal v1_hits, v2_suffix_gets
                if handler.path == f'/{name}/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if rng.startswith('bytes=-'):
                        with hook_lock:
                            v2_suffix_gets += 1
                    elif handler.headers.get('If-Match') == v1_etag:
                        with hook_lock:
                            v1_hits += 1
                        try:
                            barrier.wait()
                        except threading.BrokenBarrierError:
                            pass
                return False

            with ZarrReader.open(self.url + '/' + name, threads=4, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 11)
                self.assertEqual(int(reader[64, 0, 0]), 11)
                (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                self.server.request_hook = hook
                try:
                    out = reader.read_many([
                        np.s_[0:1, 0:1, 130:131],
                        np.s_[0:1, 0:1, 260:261],
                        np.s_[0:1, 0:1, 390:391],
                    ])
                finally:
                    self.server.request_hook = None
                self.assertEqual(v1_hits, 3)
                self.assertEqual(v2_suffix_gets, 1)
                self.assertEqual([int(x[0, 0, 0]) for x in out], [22, 22, 22])

        # 2. Cancellable prefill (non-batched path) shares refresh cleanly and respects cancellation.
        with self.subTest(case='cancellable_prefill_concurrent_refresh_and_cancel'):
            name = 'nb-prefill-refresh'
            v1_data = np.full((2, 4, 4), 31, dtype=np.uint8)
            v2_data = np.full((2, 4, 4), 62, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (1, 4, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (1, 4, 4))
            v1_etag = '"' + hashlib.sha256((self.root / name / 'c/0/0/0').read_bytes()).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            cache_dir = self.cache / 'nb-prefill-cache'

            barrier = threading.Barrier(2, timeout=5)
            v1_hits = 0
            hook_lock = threading.Lock()

            def hook_prefill(handler):
                nonlocal v1_hits
                if handler.path == f'/{name}/c/0/0/0' and handler.headers.get('If-Match') == v1_etag:
                    with hook_lock:
                        v1_hits += 1
                    try:
                        barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                return False

            from vc_reader import _reader
            cancel = _reader.CacheCancellation()
            with ZarrReader.open(self.url + '/' + name, cache_dir=cache_dir, threads=2, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 31)
                self.assertEqual(int(reader[1, 0, 0]), 31)
                (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                self.server.request_hook = hook_prefill
                res = reader.prefill_chunks([(0, 1, 0), (0, 2, 0)], cancel=cancel)
                self.assertEqual(res.status, _reader.PrefillStatus.Completed)
                self.assertEqual(res.error_chunks, 0)
                self.assertEqual(v1_hits, 2)
            self.server.request_hook = None
            with ZarrReader.open(self.url + '/' + name, cache_dir=cache_dir, offline=True,
                                 threads=1, memory_cache=None) as off_r:
                self.assertEqual(int(off_r[0, 1, 0]), 62)
                self.assertEqual(int(off_r[0, 2, 0]), 62)

            # Active cancellation must return Cancelled cleanly without hanging.
            cancel.cancel()
            with ZarrReader.open(self.url + '/' + name, cache_dir=self.cache / 'nb-cancel-cache',
                                 threads=2, memory_cache=None) as reader:
                res_cancel = reader.prefill_chunks([(0, 0, 0), (0, 1, 0), (0, 2, 0)], cancel=cancel)
                self.assertEqual(res_cancel.status, _reader.PrefillStatus.Cancelled)

        # 3. Repeatedly mutating shard on non-batched concurrent path terminates with bounded refresh (<= 1).
        with self.subTest(case='repeatedly_changing_non_batched_terminates'):
            name = 'nb-repeat-change'
            v1_data = np.full((128, 64, 390), 10, dtype=np.uint8)
            v2_data = np.full((128, 64, 390), 20, dtype=np.uint8)
            v3_data = np.full((128, 64, 390), 30, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 130), (64, 64, 390))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 130), (64, 64, 390))
            write_custom_shard_array(self.root / (name + '-v3'), v3_data, (64, 64, 130), (64, 64, 390))
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            v3_bytes = (self.root / (name + '-v3') / 'c/0/0/0').read_bytes()
            v2_etag = '"' + hashlib.sha256(v2_bytes).hexdigest() + '"'
            suffix_gets = 0
            hook_lock = threading.Lock()

            def hook_repeat(handler):
                nonlocal suffix_gets
                if handler.path == f'/{name}/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if rng.startswith('bytes=-'):
                        with hook_lock:
                            suffix_gets += 1
                    elif handler.headers.get('If-Match') == v2_etag:
                        (self.root / name / 'c/0/0/0').write_bytes(v3_bytes)
                return False

            with ZarrReader.open(self.url + '/' + name, threads=2, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 10)
                self.assertEqual(int(reader[64, 0, 0]), 10)
                (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                self.server.request_hook = hook_repeat
                try:
                    with self.assertRaisesRegex(RuntimeError, '412|changed'):
                        reader.read_many([np.s_[0:1, 0:1, 130:131], np.s_[0:1, 0:1, 260:261]])
                finally:
                    self.server.request_hook = None
                self.assertEqual(suffix_gets, 1)

        # 4. Post-commit 412 on non-batched path still fails fast (commit-once preserved).
        with self.subTest(case='post_commit_412_non_batched_fails_fast'):
            name = 'nb-post-commit-fail'
            v1_data = np.full((128, 64, 390), 41, dtype=np.uint8)
            v2_data = np.full((128, 64, 390), 82, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (64, 64, 130), (64, 64, 390))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (64, 64, 130), (64, 64, 390))
            v1_bytes = (self.root / name / 'c/0/0/0').read_bytes()
            v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            c1_served = threading.Event()
            suffix_after_swap = 0
            swapped = False

            def hook_post(handler):
                nonlocal suffix_after_swap, swapped
                if handler.path == f'/{name}/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if rng == 'bytes=532480-1064959':
                        part = v1_bytes[532480:1064960]
                        handler.send_response(206)
                        handler.send_header('Content-Range', f'bytes 532480-1064959/{len(v1_bytes)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.send_header('ETag', v1_etag)
                        handler.end_headers()
                        handler.wfile.write(part)
                        handler.wfile.flush()
                        c1_served.set()
                        return True
                    if rng == 'bytes=1064960-1597439':
                        c1_served.wait(5)
                        threading.Event().wait(0.05)
                        if not swapped:
                            swapped = True
                            (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                        return False
                    if swapped and rng.startswith('bytes=-'):
                        suffix_after_swap += 1
                return False

            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 41)
                self.assertEqual(int(reader[64, 0, 0]), 41)
                self.server.request_hook = hook_post
                try:
                    with self.assertRaisesRegex(RuntimeError, '412|changed'):
                        reader.read_many([np.s_[0:1, 0:1, 130:131], np.s_[0:1, 0:1, 260:261]])
                finally:
                    self.server.request_hook = None
                self.assertTrue(swapped)
                self.assertEqual(suffix_after_swap, 0)

        # 5. Pre-read replacement (v1 -> v2 once before read_many) on a retained shard containing
        #    mixed Present and Missing entries across sibling threads on the non-batched path must
        #    share/adopt the refreshed v2 pin rather than spuriously failing with HttpRangeChanged.
        with self.subTest(case='mixed_present_and_missing_retained_concurrent_refresh'):
            v1_data = np.full((128, 64, 520), 11, dtype=np.uint8)
            v2_data = np.full((128, 64, 520), 22, dtype=np.uint8)

            # (a) 2 threads: Thread A hits 412 on Present-in-v1 chunk and refreshes pin to v2 while
            #     Thread B revalidates a Missing-in-v1 chunk concurrently.
            name_2t = 'nb-mixed-pm-2t'
            write_custom_shard_array(
                self.root / name_2t, v1_data, (64, 64, 130), (64, 64, 520),
                missing_chunks=[(0, 0, 2)],
            )
            write_custom_shard_array(self.root / (name_2t + '-v2'), v2_data, (64, 64, 130), (64, 64, 520))
            v1_etag_2t = '"' + hashlib.sha256((self.root / name_2t / 'c/0/0/0').read_bytes()).hexdigest() + '"'
            v2_bytes_2t = (self.root / (name_2t + '-v2') / 'c/0/0/0').read_bytes()
            v2_etag_2t = '"' + hashlib.sha256(v2_bytes_2t).hexdigest() + '"'

            a_bound = threading.Event()
            b_in_reval = threading.Event()
            a_refreshed = threading.Event()
            suffix_seq = 0
            hook_lock = threading.Lock()

            def hook_2t(handler):
                nonlocal suffix_seq
                if handler.path == f'/{name_2t}/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if_match = handler.headers.get('If-Match') or ''
                    if if_match == v1_etag_2t and not rng.startswith('bytes=-'):
                        a_bound.set()
                        b_in_reval.wait(5)
                    elif rng.startswith('bytes=-'):
                        a_bound.wait(5)
                        with hook_lock:
                            suffix_seq += 1
                            idx = suffix_seq
                        if idx == 1:
                            b_in_reval.set()
                            a_refreshed.wait(5)
                    elif if_match == v2_etag_2t and not rng.startswith('bytes=-'):
                        a_refreshed.set()
                return False

            with ZarrReader.open(self.url + '/' + name_2t, threads=2, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 11)
                self.assertEqual(int(reader[64, 0, 0]), 11)
                (self.root / name_2t / 'c/0/0/0').write_bytes(v2_bytes_2t)
                self.server.request_hook = hook_2t
                try:
                    out = reader.read_many([np.s_[0:1, 0:1, 130:131], np.s_[0:1, 0:1, 260:261]])
                finally:
                    self.server.request_hook = None
                self.assertEqual([int(x[0, 0, 0]) for x in out], [22, 22])

            # (b) 3 threads: 1 Present-in-v1 chunk + 2 Missing-in-v1 chunks concurrently revalidating.
            name_3t = 'nb-mixed-pm-3t'
            write_custom_shard_array(
                self.root / name_3t, v1_data, (64, 64, 130), (64, 64, 520),
                missing_chunks=[(0, 0, 2), (0, 0, 3)],
            )
            write_custom_shard_array(self.root / (name_3t + '-v2'), v2_data, (64, 64, 130), (64, 64, 520))
            v1_etag_3t = '"' + hashlib.sha256((self.root / name_3t / 'c/0/0/0').read_bytes()).hexdigest() + '"'
            v2_bytes_3t = (self.root / (name_3t + '-v2') / 'c/0/0/0').read_bytes()

            a_bound_3t = threading.Event()
            release_a_3t = threading.Event()
            reval_barrier = threading.Barrier(2, timeout=5)
            reval_seen = 0
            hook_lock_3t = threading.Lock()

            def hook_3t(handler):
                nonlocal reval_seen
                if handler.path == f'/{name_3t}/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if_match = handler.headers.get('If-Match') or ''
                    if if_match == v1_etag_3t and not rng.startswith('bytes=-'):
                        a_bound_3t.set()
                        release_a_3t.wait(5)
                    elif rng.startswith('bytes=-'):
                        a_bound_3t.wait(5)
                        with hook_lock_3t:
                            reval_seen += 1
                            idx = reval_seen
                        if idx <= 2:
                            try:
                                reval_barrier.wait()
                            except threading.BrokenBarrierError:
                                pass
                            release_a_3t.set()
                return False

            with ZarrReader.open(self.url + '/' + name_3t, threads=3, memory_cache=None) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 11)
                self.assertEqual(int(reader[64, 0, 0]), 11)
                (self.root / name_3t / 'c/0/0/0').write_bytes(v2_bytes_3t)
                self.server.request_hook = hook_3t
                try:
                    out = reader.read_many([
                        np.s_[0:1, 0:1, 130:131],
                        np.s_[0:1, 0:1, 260:261],
                        np.s_[0:1, 0:1, 390:391],
                    ])
                finally:
                    self.server.request_hook = None
                self.assertEqual([int(x[0, 0, 0]) for x in out], [22, 22, 22])

        self.server.request_hook = None

    def test_weak_absent_etag_last_modified_and_commit_once_controls(self):
        # 1. Absent ETag with changing Last-Modified (same size + identical index bytes) must fail
        #    both across 16-chunk batch windows and within a single window.
        for scope in ('across_windows', 'within_single_window'):
            with self.subTest(case=f'absent_etag_last_modified_{scope}'):
                name = f'lm-absent-{scope}'
                v1_data = np.full((20, 2, 4), 11, dtype=np.uint8)
                v2_data = np.full((20, 2, 4), 22, dtype=np.uint8)
                write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (20, 1, 4))
                write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (20, 1, 4))
                s0_v1 = (self.root / name / 'c/0/0/0').read_bytes()
                s0_v2 = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
                s1_v1 = (self.root / name / 'c/0/1/0').read_bytes()
                self.assertEqual(len(s0_v1), len(s0_v2))
                self.assertEqual(s0_v1[-324:], s0_v2[-324:])

                state = {'ver': 1}
                seen_if_match = []
                changed, first_range = threading.Event(), self._first_range()

                def serve_lm(handler):
                    if handler.path not in (f'/{name}/c/0/0/0', f'/{name}/c/0/1/0'):
                        return False
                    if handler.headers.get('If-Match'):
                        seen_if_match.append(handler.headers.get('If-Match'))
                    rng = handler.headers.get('Range') or ''
                    first = False
                    if scope == 'across_windows' and handler.path == f'/{name}/c/0/0/0' and \
                            self._range_start(handler) is not None:
                        # Shard 0 is read in both windows (see case 1 of the revision consistency
                        # test); it changes once its first range has been served.
                        first = first_range()
                        if not first:
                            self._after(changed)
                    elif scope == 'within_single_window' and handler.path == f'/{name}/c/0/0/0' and rng == 'bytes=4-7':
                        state['ver'] = 2
                    blob = s1_v1 if handler.path.endswith('c/0/1/0') else (s0_v1 if state['ver'] == 1 else s0_v2)
                    spec = rng.removeprefix('bytes=')
                    if spec.startswith('-'):
                        n = int(spec[1:])
                        start, end = len(blob) - n, len(blob) - 1
                    else:
                        a, b = spec.split('-')
                        start, end = int(a), int(b)
                    chunk = blob[start:end + 1]
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes {start}-{end}/{len(blob)}')
                    handler.send_header('Content-Length', str(len(chunk)))
                    handler.send_header(
                        'Last-Modified',
                        'Thu, 26 Nov 2026 00:00:01 GMT' if state['ver'] == 1 else 'Thu, 26 Nov 2026 00:00:02 GMT',
                    )
                    handler.end_headers()
                    handler.wfile.write(chunk)
                    if first:
                        state['ver'] = 2
                        changed.set()
                    return True

                self.server.request_hook = serve_lm
                sels = (
                    [np.s_[y:y + 1, 0:1, 0:4] for y in (0, 1)]
                    + [np.s_[y:y + 1, 1:2, 0:4] for y in range(14)]
                    + [np.s_[y:y + 1, 0:1, 0:4] for y in (17, 16)]
                    if scope == 'across_windows'
                    else [np.s_[0:1, 0:1, 0:4], np.s_[1:2, 0:1, 0:4]]
                )
                with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                    with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                        reader.read_many(sels)
                self.assertEqual(seen_if_match, [])

        # 2. Weak ETag negative control: no If-Match, no merged ranges, detects Last-Modified change,
        #    and succeeds cleanly when unchanged.
        with self.subTest(case='weak_etag_conservative_and_last_modified'):
            name = 'lm-weak-control'
            v1_data = np.full((4, 1, 4), 19, dtype=np.uint8)
            v2_data = np.full((4, 1, 4), 38, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (4, 1, 4))
            write_custom_shard_array(self.root / (name + '-v2'), v2_data, (1, 1, 4), (4, 1, 4))
            s0_v1 = (self.root / name / 'c/0/0/0').read_bytes()
            s0_v2 = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            state = {'ver': 1, 'mutate': False}
            ranges_seen = []
            if_matches = []

            def serve_weak(handler):
                if handler.path != f'/{name}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                ranges_seen.append(rng)
                if handler.headers.get('If-Match'):
                    if_matches.append(handler.headers.get('If-Match'))
                if state['mutate'] and rng == 'bytes=4-7':
                    state['ver'] = 2
                blob = s0_v1 if state['ver'] == 1 else s0_v2
                spec = rng.removeprefix('bytes=')
                if spec.startswith('-'):
                    n = int(spec[1:])
                    start, end = len(blob) - n, len(blob) - 1
                else:
                    a, b = spec.split('-')
                    start, end = int(a), int(b)
                chunk = blob[start:end + 1]
                handler.send_response(206)
                handler.send_header('Content-Range', f'bytes {start}-{end}/{len(blob)}')
                handler.send_header('Content-Length', str(len(chunk)))
                handler.send_header('ETag', 'W/"sem-v1"')
                handler.send_header(
                    'Last-Modified',
                    'Thu, 26 Nov 2026 00:00:01 GMT' if state['ver'] == 1 else 'Thu, 26 Nov 2026 00:00:02 GMT',
                )
                handler.end_headers()
                handler.wfile.write(chunk)
                return True

            self.server.request_hook = serve_weak
            with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                out = reader.read_many([np.s_[0:1, 0:1, 0:4], np.s_[1:2, 0:1, 0:4]])
                self.assertEqual([int(x[0, 0, 0]) for x in out], [19, 19])
                self.assertEqual(if_matches, [])
                self.assertIn('bytes=0-3', ranges_seen)
                self.assertIn('bytes=4-7', ranges_seen)
                self.assertNotIn('bytes=0-7', ranges_seen)
                state['mutate'] = True
                with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                    reader.read_many([np.s_[0:1, 0:1, 0:4], np.s_[1:2, 0:1, 0:4]])

        # 3. Deterministic WriteBehind post-commit 412 (zero contradictory .missing markers on disk)
        #    and 416 fallback commit-once semantics (replacement for superseded mixed-revision test).
        with self.subTest(case='writebehind_post_commit_and_416_commit_once'):
            name = 'wb-commit-once'
            v1_data = np.full((20, 2, 4), 55, dtype=np.uint8)
            v2_data = np.full((20, 2, 4), 66, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1_data, (1, 1, 4), (20, 1, 4))
            write_custom_shard_array(
                self.root / (name + '-v2'), v2_data, (1, 1, 4), (20, 1, 4),
                missing_chunks=[(16, 0, 0)],
            )
            v2_bytes = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
            cache_dir = self.cache / 'wb-commit-once-cache'
            changed, first_range = threading.Event(), self._first_range()
            swapped = False

            def hook_wb(handler):
                nonlocal swapped
                if handler.path != f'/{name}/c/0/0/0' or self._range_start(handler) is None:
                    return False
                if not first_range():
                    self._after(changed)  # a later range of shard 0
                    return False
                # Shard 0 is read in both windows (see case 1 of the revision consistency test);
                # it changes once its first range has been served.
                self._send_range(handler, (self.root / name / 'c/0/0/0').read_bytes())
                swapped = True
                (self.root / name / 'c/0/0/0').write_bytes(v2_bytes)
                changed.set()
                return True

            sels = (
                [np.s_[y:y + 1, 0:1, 0:4] for y in (0, 1)]
                + [np.s_[y:y + 1, 1:2, 0:4] for y in range(14)]
                + [np.s_[y:y + 1, 0:1, 0:4] for y in (17, 16)]
            )
            self.server.request_hook = hook_wb
            with ZarrReader.open(self.url + '/' + name, cache_dir=cache_dir, threads=1, memory_cache=None) as reader:
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many(sels)
            self.server.request_hook = None
            self.assertTrue(swapped)
            # No chunk is cached as missing (the store's absent documents are, under .vc_reader_source).
            self.assertEqual([p for p in cache_dir.rglob('*.missing') if '.vc_reader_source' not in p.parts], [])

            # 416 fallback commit-once: member 0 succeeds on v1, shard mutates before member 1 -> raises 412,
            # zero v2 suffix GETs, member 0 cleanly cached.
            #
            # The two fallback members are read concurrently, so the order in which their HTTP
            # responses arrive is arbitrary. Member 0 is therefore always answered from the v1
            # bytes, whatever the file holds, so it is always delivered and committed on v1. The
            # reader decides whether a 412 may refresh the shard only after every fallback member
            # has settled, so that commit precedes the decision in either interleaving and the
            # read must fail without fetching the v2 index. Member 1 swaps the shard only after
            # member 0 has been answered and then receives a genuine If-Match 412.
            name2 = 'fallback-416-commit-once'
            write_custom_shard_array(self.root / name2, v1_data, (1, 1, 4), (20, 1, 4))
            write_custom_shard_array(self.root / (name2 + '-v2'), v2_data, (1, 1, 4), (20, 1, 4))
            v1_bytes2 = (self.root / name2 / 'c/0/0/0').read_bytes()
            v1_tag2 = '"' + hashlib.sha256(v1_bytes2).hexdigest() + '"'
            v2_bytes2 = (self.root / (name2 + '-v2') / 'c/0/0/0').read_bytes()
            member0_served = threading.Event()
            hook_lock2 = threading.Lock()
            seen2 = []
            swapped2 = False
            v2_suffix_gets = 0

            def hook_416(handler):
                nonlocal swapped2, v2_suffix_gets
                if handler.path != f'/{name2}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                with hook_lock2:
                    seen2.append((rng, handler.headers.get('If-Match')))
                if rng == 'bytes=4-11':
                    handler.send_error(416)
                    return True
                if rng == 'bytes=4-7':
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes 4-7/{len(v1_bytes2)}')
                    handler.send_header('Content-Length', '4')
                    handler.send_header('ETag', v1_tag2)
                    handler.end_headers()
                    handler.wfile.write(v1_bytes2[4:8])
                    handler.wfile.flush()
                    member0_served.set()
                    return True
                if rng == 'bytes=8-11' and not swapped2:
                    self.assertTrue(member0_served.wait(5))
                    swapped2 = True
                    (self.root / name2 / 'c/0/0/0').write_bytes(v2_bytes2)
                    return False
                if swapped2 and rng.startswith('bytes=-'):
                    v2_suffix_gets += 1
                return False

            mc = MemoryCache(1 << 20)
            with ZarrReader.open(self.url + '/' + name2, threads=1, memory_cache=mc) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 55)
                self.assertEqual(int(reader[0, 1, 0]), 55)
                self.server.request_hook = hook_416
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    reader.read_many([np.s_[1:2, 0:1, 0:4], np.s_[2:3, 0:1, 0:4]])
                self.server.request_hook = None
                self.assertTrue(member0_served.is_set())
                self.assertTrue(swapped2)
                self.assertEqual(v2_suffix_gets, 0)
                self.assertCountEqual(seen2, [
                    ('bytes=4-11', v1_tag2), ('bytes=4-7', v1_tag2), ('bytes=8-11', v1_tag2),
                ])
                fetches_before = reader.stats()['remote_fetches']
                self.assertEqual(int(reader[1, 0, 0]), 55)
                self.assertEqual(reader.stats()['remote_fetches'], fetches_before)

            # 416 fallback before any commit: both members observe the replacement, so the
            # shard has delivered nothing on v1 and its single pre-commit refresh returns v2
            # for both chunks. Member 1 waits for the replacement, so both members fail with
            # If-Match 412 whatever order they reach the server in.
            name3 = 'fallback-416-pre-commit-refresh'
            write_custom_shard_array(self.root / name3, v1_data, (1, 1, 4), (20, 1, 4))
            write_custom_shard_array(self.root / (name3 + '-v2'), v2_data, (1, 1, 4), (20, 1, 4))
            v1_tag3 = '"' + hashlib.sha256((self.root / name3 / 'c/0/0/0').read_bytes()).hexdigest() + '"'
            v2_bytes3 = (self.root / (name3 + '-v2') / 'c/0/0/0').read_bytes()
            v2_tag3 = '"' + hashlib.sha256(v2_bytes3).hexdigest() + '"'
            swapped3 = threading.Event()
            hook_lock3 = threading.Lock()
            seen3 = []

            def hook_416_pre(handler):
                if handler.path != f'/{name3}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                with hook_lock3:
                    seen3.append((rng, handler.headers.get('If-Match')))
                    if rng == 'bytes=4-7' and not swapped3.is_set():
                        (self.root / name3 / 'c/0/0/0').write_bytes(v2_bytes3)
                        swapped3.set()
                if rng == 'bytes=4-11':
                    handler.send_error(416)
                    return True
                if rng == 'bytes=8-11':
                    self.assertTrue(swapped3.wait(5))
                return False

            with ZarrReader.open(self.url + '/' + name3, threads=1, memory_cache=MemoryCache(1 << 20)) as reader:
                self.assertEqual(int(reader[0, 0, 0]), 55)
                self.assertEqual(int(reader[0, 1, 0]), 55)
                self.server.request_hook = hook_416_pre
                out = reader.read_many([np.s_[1:2, 0:1, 0:4], np.s_[2:3, 0:1, 0:4]])
                self.server.request_hook = None
                self.assertEqual([int(x[0, 0, 0]) for x in out], [66, 66])
                self.assertCountEqual(seen3, [
                    ('bytes=4-11', v1_tag3), ('bytes=4-7', v1_tag3), ('bytes=8-11', v1_tag3),
                    ('bytes=-324', None),
                    ('bytes=4-11', v2_tag3), ('bytes=4-7', v2_tag3), ('bytes=8-11', v2_tag3),
                ])

        self.server.request_hook = None

    def test_retains_one_index_of_at_most_eight_mib(self):
        # The retained-index budget counts bookkeeping, but one index of at most 8 MiB is still
        # kept across visits, as on main. Larger indexes are reread for each visit.
        limit = 8 << 20
        for entries in (limit // 16 - 1, limit // 16, limit // 16 + 1):
            index_bytes = 16 * entries
            with self.subTest(index_bytes=index_bytes):
                name = f'index{entries}'
                (self.root / name / 'c').mkdir(parents=True)
                (self.root / name / 'zarr.json').write_text(json.dumps({
                    'zarr_format': 3, 'node_type': 'array', 'shape': [entries], 'data_type': 'uint8',
                    'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': [entries]}},
                    'chunk_key_encoding': {'name': 'default', 'configuration': {'separator': '/'}},
                    'fill_value': 0,
                    'codecs': [{'name': 'sharding_indexed', 'configuration': {
                        'chunk_shape': [1],
                        'codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}],
                        'index_codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}],
                        'index_location': 'end'}}],
                }))
                table = bytearray(b'\xff' * index_bytes)
                for i in range(4):
                    struct.pack_into('<QQ', table, 16 * i, i, 1)
                (self.root / name / 'c' / '0').write_bytes(bytes([1, 2, 3, 4]) + bytes(table))
                index_reads = []

                def capture(handler, path=f'/{name}/c/0'):
                    if handler.path == path and handler.headers.get('Range', '').startswith('bytes=-'):
                        index_reads.append(handler.headers['Range'])
                    return False

                self.server.request_hook = capture
                try:
                    with ZarrReader.open(self.url + '/' + name, memory_cache=None, threads=1) as reader:
                        self.assertEqual([int(reader[i]) for i in range(4)], [1, 2, 3, 4])
                        stats = reader.stats()
                finally:
                    self.server.request_hook = None
                retained = index_bytes <= limit
                self.assertEqual(len(index_reads), 1 if retained else 4)
                self.assertEqual(stats['shard_index_bytes'], index_bytes if retained else 0)
                self.assertLessEqual(stats['peak_shard_index_bytes'], index_bytes)

    def test_bounded_shard_index_memory_and_eviction_reacquisition(self):
        # Synthetic 64^3 chunks in 1024^3 shards (4096 inner chunks => 65,540 B index per shard).
        # 1) Cold 200-shard read_many (~12.5 MiB raw index bytes > 8 MiB LRU) keeps live and peak
        #    full-index retention bounded by the 8 MiB LRU + active worker overhead.
        # 2) Evicting Shard 0 from the 8 MiB LRU between Window 1 and Window 2 of an active read
        #    safely reacquires Shard 0 and enforces lightweight revision provenance (succeeds when
        #    unchanged; rejects when Shard 0 mutated while evicted).
        tpl = self.root / 'b10-tpl'
        w = ZarrWriter.create(tpl, shape=(64, 64, 64), chunks=(64, 64, 64), dtype='u1',
                              version=3, compressor='zstd', separator='/')
        w[:] = np.full((64, 64, 64), 42, dtype=np.uint8)
        chunk_a = (tpl / 'c/0/0/0').read_bytes()
        tpl_b = self.root / 'b10-tpl-b'
        wb = ZarrWriter.create(tpl_b, shape=(64, 64, 64), chunks=(64, 64, 64), dtype='u1',
                               version=3, compressor='zstd', separator='/')
        wb[:] = np.full((64, 64, 64), 99, dtype=np.uint8)
        chunk_b = (tpl_b / 'c/0/0/0').read_bytes()

        def make_large_index_shard(entries_map):
            n_inner = 16 * 16 * 16
            payload = bytearray()
            tbl = [(0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)] * n_inner
            for pos in sorted(entries_map):
                b = entries_map[pos]
                tbl[pos] = (len(payload), len(b))
                payload.extend(b)
            idx = bytearray(n_inner * 16 + 4)
            for i, (off, length) in enumerate(tbl):
                struct.pack_into('<QQ', idx, i * 16, off, length)
            struct.pack_into('<I', idx, n_inner * 16, crc32c(bytes(idx[:-4])))
            return bytes(payload) + bytes(idx)

        shard_v1 = make_large_index_shard({i: chunk_a for i in range(33)})
        shard_v2 = make_large_index_shard({i: chunk_b for i in range(33)})
        etag_v1 = '"' + hashlib.sha256(shard_v1).hexdigest() + '"'
        etag_v2 = '"' + hashlib.sha256(shard_v2).hexdigest() + '"'
        n_shards = 200
        meta = json.dumps({
            'zarr_format': 3, 'node_type': 'array',
            'shape': [1024 * n_shards, 1024, 1024], 'data_type': 'uint8',
            'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': [1024, 1024, 1024]}},
            'chunk_key_encoding': {'name': 'default', 'configuration': {'separator': '/'}},
            'fill_value': 0,
            'codecs': [{
                'name': 'sharding_indexed',
                'configuration': {
                    'chunk_shape': [64, 64, 64],
                    'codecs': [
                        {'name': 'bytes', 'configuration': {'endian': 'little'}},
                        {'name': 'zstd', 'configuration': {'level': 3, 'checksum': False}},
                    ],
                    'index_codecs': [
                        {'name': 'bytes', 'configuration': {'endian': 'little'}},
                        {'name': 'crc32c'},
                    ],
                    'index_location': 'end',
                },
            }],
        }).encode()

        # Part A: Single 200-shard sparse read_many stays strictly bounded by the 8 MiB LRU.
        with self.subTest(case='bounded_200_shards'):
            def serve_200(handler):
                if handler.path == '/b10/zarr.json':
                    handler.send_response(200)
                    handler.send_header('Content-Length', str(len(meta)))
                    handler.end_headers()
                    handler.wfile.write(meta)
                    return True
                if handler.path.startswith('/b10/c/'):
                    rng = handler.headers.get('Range') or ''
                    spec = rng.removeprefix('bytes=')
                    if spec.startswith('-'):
                        n = int(spec[1:])
                        s, e = len(shard_v1) - n, len(shard_v1) - 1
                    else:
                        a, b = spec.split('-')
                        s, e = int(a), int(b)
                    part = shard_v1[s:e + 1]
                    handler.send_response(206)
                    handler.send_header('ETag', etag_v1)
                    handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_v1)}')
                    handler.send_header('Content-Length', str(len(part)))
                    handler.end_headers()
                    handler.wfile.write(part)
                    return True
                return False

            self.server.request_hook = serve_200
            sels_200 = [np.s_[i * 1024:i * 1024 + 1, 0:1, 0:1] for i in range(n_shards)]
            try:
                with ZarrReader.open(self.url + '/b10', threads=1, memory_cache=None) as reader:
                    blocks = reader.read_many(sels_200)
                    self.assertEqual(len(blocks), n_shards)
                    self.assertTrue(all(int(b[0, 0, 0]) == 42 for b in blocks))
                    st = reader.stats()
                    self.assertLessEqual(st['shard_index_bytes'], 8 << 20)
                    self.assertLessEqual(st['peak_shard_index_bytes'], (8 << 20) + (512 << 10))
            finally:
                self.server.request_hook = None

        # Part B: Evict Shard 0 from the 8 MiB LRU mid-read (while the first two 16-chunk groups of
        #         a 33-chunk read on Shard 0 are paused; the third group starts after them), then
        #         verify safe reacquisition + revision pinning.
        for mutate_shard0 in (False, True):
            with self.subTest(case='eviction_reacquisition', mutate_shard0=mutate_shard0):
                state = {'ver0': 1, 's0_suffix_gets': 0}
                slock = threading.Lock()
                win1_seen = threading.Event()
                release_win1 = threading.Event()

                def serve_evict(handler):
                    if handler.path == '/b10/zarr.json':
                        handler.send_response(200)
                        handler.send_header('Content-Length', str(len(meta)))
                        handler.end_headers()
                        handler.wfile.write(meta)
                        return True
                    if handler.path.startswith('/b10/c/'):
                        rng = handler.headers.get('Range') or ''
                        is_s0 = handler.path == '/b10/c/0/0/0'
                        is_suffix = rng.startswith('bytes=-')
                        if is_s0 and is_suffix:
                            with slock:
                                state['s0_suffix_gets'] += 1
                        if is_s0 and not is_suffix and not release_win1.is_set():
                            # Capture rev 1 for the paused groups so eviction + optional mutation
                            # happen while they are in flight.
                            blob, tag = shard_v1, etag_v1
                            win1_seen.set()
                            release_win1.wait(15)
                        else:
                            with slock:
                                v0 = state['ver0']
                            blob, tag = (shard_v2, etag_v2) if (is_s0 and v0 == 2) else (shard_v1, etag_v1)
                        im = handler.headers.get('If-Match')
                        if im and im != tag:
                            handler.send_error(412)
                            return True
                        spec = rng.removeprefix('bytes=')
                        if spec.startswith('-'):
                            n = int(spec[1:])
                            s, e = len(blob) - n, len(blob) - 1
                        else:
                            a, b = spec.split('-')
                            s, e = int(a), int(b)
                        part = blob[s:e + 1]
                        handler.send_response(206)
                        handler.send_header('ETag', tag)
                        handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.end_headers()
                        handler.wfile.write(part)
                        return True
                    return False

                self.server.request_hook = serve_evict
                # 33 inner chunks in Shard 0 -> groups 0..15, 16..31 (paused on the reader's two lanes) and 32.
                sels_s0 = [
                    np.s_[0:1, (i // 16) * 64:(i // 16) * 64 + 1, (i % 16) * 64:(i % 16) * 64 + 1]
                    for i in range(33)
                ]
                sels_evict = [np.s_[i * 1024:i * 1024 + 1, 0:1, 0:1] for i in range(1, n_shards)]
                try:
                    with ZarrReader.open(self.url + '/b10', threads=1, memory_cache=None) as reader:
                        with ThreadPoolExecutor(1) as ex:
                            fut = ex.submit(lambda: reader.read_many(sels_s0))
                            self.assertTrue(win1_seen.wait(10))
                            # Scan 199 other shards (~12.4 MiB > 8 MiB LRU) on the SAME reader to evict Shard 0!
                            evict_blocks = reader.read_many(sels_evict)
                            self.assertEqual(len(evict_blocks), n_shards - 1)
                            if mutate_shard0:
                                with slock:
                                    state['ver0'] = 2
                            release_win1.set()
                            if mutate_shard0:
                                with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                                    fut.result(timeout=15)
                            else:
                                blocks = fut.result(timeout=15)
                                self.assertEqual(len(blocks), 33)
                                self.assertTrue(all(int(b[0, 0, 0]) == 42 for b in blocks))
                        st = reader.stats()
                        self.assertLessEqual(st['shard_index_bytes'], 8 << 20)
                        self.assertLessEqual(st['peak_shard_index_bytes'], (8 << 20) + (512 << 10))
                        # The third group reacquires Shard 0's evicted index, or reuses the read's pinned
                        # copy while a paused group still holds it: at most one extra suffix fetch.
                        self.assertIn(state['s0_suffix_gets'], (1, 2))
                finally:
                    release_win1.set()
                    self.server.request_hook = None

    def test_non_batched_index_revalidation_traffic_and_validators(self):
        # Twelve 128^3 uint8 chunks (2 MiB decoded > 512 KiB batching cutoff) in one shard.
        name = 'b11-large'
        shape = (128 * 12, 128, 128)
        w1 = ZarrWriter.create(self.root / name, shape=shape, chunks=(128, 128, 128), dtype='u1',
                               version=3, shards=shape, compressor='zstd', separator='/')
        w2 = ZarrWriter.create(self.root / (name + '-v2'), shape=shape, chunks=(128, 128, 128), dtype='u1',
                               version=3, shards=shape, compressor='zstd', separator='/')
        for i in range(12):
            w1[i * 128:(i + 1) * 128, :, :] = np.full((128, 128, 128), (i + 1) * 10, dtype=np.uint8)
            w2[i * 128:(i + 1) * 128, :, :] = np.full((128, 128, 128), (i + 1) * 10 + 5, dtype=np.uint8)
        # Pad v2 with extra trailing payload bytes (different total length) by writing a varied pattern in chunk 11.
        w2[11 * 128:12 * 128, :, :] = np.arange(128 * 128 * 128, dtype=np.uint32).astype(np.uint8).reshape(128, 128, 128)
        shard_v1 = (self.root / name / 'c/0/0/0').read_bytes()
        shard_v2 = (self.root / (name + '-v2') / 'c/0/0/0').read_bytes()
        self.assertNotEqual(len(shard_v1), len(shard_v2))
        sels = [np.s_[i * 128:i * 128 + 1, 0:1, 0:1] for i in range(12)]
        expected_v1 = [(i + 1) * 10 for i in range(12)]

        # 1. Stable server: missing ETag, weak ETag, strong ETag, both threads=1 and threads=4 => 13 requests.
        for tag_mode in ('absent', 'weak', 'strong'):
            for threads in (1, 4):
                with self.subTest(case=f'stable_{tag_mode}_t{threads}'):
                    reqs = []
                    if_matches = []
                    lock = threading.Lock()
                    etag = None if tag_mode == 'absent' else (
                        'W/"b11-v1"' if tag_mode == 'weak' else '"' + hashlib.sha256(shard_v1).hexdigest() + '"'
                    )

                    def serve_stable(handler):
                        if handler.path != f'/{name}/c/0/0/0':
                            return False
                        rng = handler.headers.get('Range') or ''
                        with lock:
                            reqs.append(rng)
                            if handler.headers.get('If-Match'):
                                if_matches.append(handler.headers.get('If-Match'))
                        spec = rng.removeprefix('bytes=')
                        if spec.startswith('-'):
                            n = int(spec[1:])
                            s, e = len(shard_v1) - n, len(shard_v1) - 1
                        else:
                            a, b = spec.split('-')
                            s, e = int(a), int(b)
                        part = shard_v1[s:e + 1]
                        handler.send_response(206)
                        if etag is not None:
                            handler.send_header('ETag', etag)
                        handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_v1)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.end_headers()
                        handler.wfile.write(part)
                        return True

                    self.server.request_hook = serve_stable
                    try:
                        with ZarrReader.open(self.url + '/' + name, threads=threads, memory_cache=None) as reader:
                            blocks = reader.read_many(sels)
                            self.assertEqual([int(b[0, 0, 0]) for b in blocks], expected_v1)
                            self.assertEqual(len(reqs), 13)
                            self.assertEqual(sum(1 for r in reqs if r.startswith('bytes=-')), 1)
                            if tag_mode == 'strong':
                                self.assertEqual(len(if_matches), 12)
                            else:
                                self.assertEqual(if_matches, [])
                    finally:
                        self.server.request_hook = None

        # 2. Observable changes on non-batched path: changed weak ETag, weak ETag disappearance,
        #    changed/one-sided Last-Modified, and changed object length all raise immediately.
        for mutation in ('weak_etag', 'weak_etag_disappearance', 'last_modified', 'onesided_last_modified', 'object_length'):
            with self.subTest(case=f'mutation_{mutation}'):
                payload_seen = 0
                lock = threading.Lock()

                def serve_mut(handler):
                    nonlocal payload_seen
                    if handler.path != f'/{name}/c/0/0/0':
                        return False
                    rng = handler.headers.get('Range') or ''
                    is_idx = rng.startswith('bytes=-')
                    with lock:
                        if not is_idx:
                            payload_seen += 1
                        step = payload_seen
                    mutated = (not is_idx) and (step >= 2)
                    blob = shard_v2 if (mutation == 'object_length' and mutated) else shard_v1
                    spec = rng.removeprefix('bytes=')
                    if spec.startswith('-'):
                        n = int(spec[1:])
                        s, e = len(blob) - n, len(blob) - 1
                    else:
                        a, b = spec.split('-')
                        s, e = int(a), int(b)
                    part = blob[s:e + 1]
                    handler.send_response(206)
                    if mutation == 'weak_etag':
                        handler.send_header('ETag', 'W/"v2"' if mutated else 'W/"v1"')
                    elif mutation == 'weak_etag_disappearance' and not mutated:
                        handler.send_header('ETag', 'W/"v1"')
                    elif mutation == 'last_modified':
                        handler.send_header('Last-Modified', 'Thu, 26 Nov 2026 00:00:02 GMT' if mutated else 'Thu, 26 Nov 2026 00:00:01 GMT')
                    elif mutation == 'onesided_last_modified' and not mutated:
                        handler.send_header('Last-Modified', 'Thu, 26 Nov 2026 00:00:01 GMT')
                    handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                    handler.send_header('Content-Length', str(len(part)))
                    handler.end_headers()
                    handler.wfile.write(part)
                    return True

                self.server.request_hook = serve_mut
                try:
                    with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                        with self.assertRaisesRegex(RuntimeError, 'changed|Content-Range|412'):
                            reader.read_many(sels[:4])
                finally:
                    self.server.request_hook = None

        # 3. Changed index contents (same object length, NO ETag, NO Last-Modified) on ONE shard while
        #    17 chunks are read. The 16-chunk groups share one index fetch; a later revalidation, if
        #    the unvalidated-use bound triggers one, detects the change. Payloads are unchanged, so
        #    the read returns the right values or fails; index traffic stays bounded.
        with self.subTest(case='same_size_index_change_across_single_shard_windows'):
            name_idx = 'b11-same-size-idx'
            d1 = np.full((18, 1, 4), 11, dtype=np.uint8)
            write_custom_shard_array(self.root / name_idx, d1, (1, 1, 4), (18, 1, 4))
            raw1 = (self.root / name_idx / 'c/0/0/0').read_bytes()
            # Build raw2 with identical total length, swapping chunk 16 & chunk 17 offsets in the index table!
            idx_bytes = 18 * 16 + 4
            pay = raw1[:-idx_bytes]
            tbl = bytearray(raw1[-idx_bytes:])
            e16 = bytes(tbl[16 * 16:17 * 16])
            e17 = bytes(tbl[17 * 16:18 * 16])
            tbl[16 * 16:17 * 16] = e17
            tbl[17 * 16:18 * 16] = e16
            struct.pack_into('<I', tbl, 18 * 16, crc32c(bytes(tbl[:-4])))
            raw2 = pay + bytes(tbl)
            self.assertEqual(len(raw1), len(raw2))
            self.assertNotEqual(raw1[-idx_bytes:], raw2[-idx_bytes:])

            ver = {'v': 1}
            index_gets = 0
            changed = threading.Event()

            def serve_same_size(handler):
                nonlocal index_gets
                if handler.path != f'/{name_idx}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                if rng.startswith('bytes=-'):
                    index_gets += 1
                    if index_gets > 1:
                        self._after(changed)  # the revalidation after 16 uses
                blob = raw1 if ver['v'] == 1 else raw2
                if not rng.startswith('bytes=-') and ver['v'] == 1:
                    ver['v'] = 2  # the payloads are unchanged; only the index table changes
                    changed.set()
                spec = rng.removeprefix('bytes=')
                if spec.startswith('-'):
                    n = int(spec[1:])
                    s, e = len(blob) - n, len(blob) - 1
                else:
                    a, b = spec.split('-')
                    s, e = int(a), int(b)
                part = blob[s:e + 1]
                handler.send_response(206)
                handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                handler.send_header('Content-Length', str(len(part)))
                handler.end_headers()
                handler.wfile.write(part)
                return True

            self.server.request_hook = serve_same_size
            try:
                with ZarrReader.open(self.url + '/' + name_idx, threads=1, memory_cache=None) as reader:
                    try:
                        out = reader.read_many([np.s_[i:i + 1, 0:1, 0:4] for i in range(17)])
                    except RuntimeError as error:
                        self.assertRegex(str(error), 'changed')
                    else:
                        # Only a read that used one index fetch throughout may succeed: a revalidation
                        # after the change sees the swapped table and must fail the read.
                        self.assertEqual(index_gets, 1)
                        self.assertTrue(all(int(v.flat[0]) == 11 for v in out))
                self.assertLessEqual(index_gets, 3)
            finally:
                self.server.request_hook = None

        # 4. Concurrent readers on the same ZarrReader without ETag keep bounded index fetches.
        with self.subTest(case='concurrent_readers_absent_etag'):
            idx_reqs = 0
            lock = threading.Lock()

            def serve_conc(handler):
                nonlocal idx_reqs
                if handler.path != f'/{name}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                if rng.startswith('bytes=-'):
                    with lock:
                        idx_reqs += 1
                spec = rng.removeprefix('bytes=')
                if spec.startswith('-'):
                    n = int(spec[1:])
                    s, e = len(shard_v1) - n, len(shard_v1) - 1
                else:
                    a, b = spec.split('-')
                    s, e = int(a), int(b)
                part = shard_v1[s:e + 1]
                handler.send_response(206)
                handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_v1)}')
                handler.send_header('Content-Length', str(len(part)))
                handler.end_headers()
                handler.wfile.write(part)
                return True

            self.server.request_hook = serve_conc
            try:
                with ZarrReader.open(self.url + '/' + name, threads=4, memory_cache=None) as reader:
                    with ThreadPoolExecutor(2) as ex:
                        f1 = ex.submit(lambda: reader.read_many(sels[:6]))
                        f2 = ex.submit(lambda: reader.read_many(sels[6:]))
                        b1 = f1.result(timeout=15)
                        b2 = f2.result(timeout=15)
                    self.assertEqual([int(b[0, 0, 0]) for b in b1], expected_v1[:6])
                    self.assertEqual([int(b[0, 0, 0]) for b in b2], expected_v1[6:])
                    self.assertLessEqual(idx_reqs, 2)
            finally:
                self.server.request_hook = None

        self.server.request_hook = None

    def test_b13_mmap_cache_directory_precedence(self):
        """B13: reused mmap mappings must strictly honor cache directory precedence:
        higher-priority valid chunks, higher-priority missing markers, corrupt file fallback,
        multi-layer caches (including compressed + raw), evicted mappings, and slab vs mmap parity.
        """
        name = 'b13-prec'
        data = np.empty((4, 4, 16), dtype=np.uint8)
        for i in range(4):
            data[:, :, i * 4:(i + 1) * 4] = 11 + i
        write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 16))
        url = self.url + '/' + name
        sels = [np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 4:5]]

        c1 = self.cache / 'b13-c1'
        c2 = self.cache / 'b13-c2'
        c3 = self.cache / 'b13-c3'
        # Populate c2 with chunks 0 (11) and 1 (12)
        with ZarrReader.open(url, cache_dir=c2, memory_cache=None, threads=1) as w2:
            self.assertEqual([int(x.item()) for x in w2.read_many(sels)], [11, 12])
            w2.flush()
        zarr_c2 = next(c2.rglob('.zarray'))
        rel_ns = zarr_c2.parent.relative_to(c2)

        def init_empty_layer(dst_root):
            dst_arr = dst_root / rel_ns
            dst_arr.mkdir(parents=True, exist_ok=True)
            for fn in ('.zarray', '.zattrs'):
                src = zarr_c2.parent / fn
                if src.exists():
                    (dst_arr / fn).write_bytes(src.read_bytes())
            return dst_arr

        c1_arr = init_empty_layer(c1)
        c3_arr = init_empty_layer(c3)
        # Copy chunk 0 (11) and chunk 1 (12) into c3 with value 31/32 for 3-layer test
        for idx, val in ((0, 31), (1, 32)):
            p = c3_arr / '0' / '0' / str(idx)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(bytes([val]) * 64)

        def forbid_remote(handler):
            if handler.path.startswith(f'/{name}/c/'):
                handler.send_error(403)
                return True
            return False

        # 1) Exact reviewer scenario + higher-priority missing marker + corrupt fallback: slab vs mmap parity!
        for mode in ('mmap', 'slab'):
            with self.subTest(mode=mode):
                for p in (c1_arr / '0/0/0', c1_arr / '0/0/0.missing'):
                    if p.exists(): p.unlink()
                with ZarrReader.open(url, cache_dir=[c1, c2], cache_writes=False,
                                     memory_cache=None, threads=1, read_mode=mode) as r:
                    self.server.request_hook = forbid_remote
                    try:
                        # Warm mapping from second directory c2
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [11, 12])
                        # Publish valid chunk 0 (101) in first directory c1 -> MUST win!
                        c1_c0 = c1_arr / '0/0/0'
                        c1_c0.parent.mkdir(parents=True, exist_ok=True)
                        tmpf = c1_c0.with_name('0.tmp')
                        tmpf.write_bytes(bytes([101]) * 64)
                        os.replace(tmpf, c1_c0)
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [101, 12])
                        self.assertEqual(r.stats()['remote_fetches'], 0)
                    finally:
                        self.server.request_hook = None

                # Higher-priority missing marker in c1 overrides warmed mapping in c2!
                if (c1_arr / '0/0/0').exists(): (c1_arr / '0/0/0').unlink()
                if (c1_arr / '0/0/0.missing').exists(): (c1_arr / '0/0/0.missing').unlink()
                with ZarrReader.open(url, cache_dir=[c1, c2], cache_writes=False,
                                     memory_cache=None, threads=1, read_mode=mode) as r:
                    self.server.request_hook = forbid_remote
                    try:
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [11, 12])
                        mpath = c1_arr / '0/0/0.missing'
                        mpath.parent.mkdir(parents=True, exist_ok=True)
                        mpath.write_bytes(b'')
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [7, 12])
                        self.assertEqual(r.stats()['remote_fetches'], 0)
                    finally:
                        self.server.request_hook = None

                # Corrupt file in c1 falls back cleanly to warmed mapping in c2! Only mmap checks the
                # file size: a slab layer reads a short file as it does on main (unchanged here).
                if mode != 'mmap':
                    continue
                if (c1_arr / '0/0/0.missing').exists(): (c1_arr / '0/0/0.missing').unlink()
                with ZarrReader.open(url, cache_dir=[c1, c2], cache_writes=False,
                                     memory_cache=None, threads=1, read_mode=mode) as r:
                    self.server.request_hook = forbid_remote
                    try:
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [11, 12])
                        (c1_arr / '0/0/0').write_bytes(b'BAD')
                        self.assertEqual([int(x.item()) for x in r.read_many(sels)], [11, 12])
                        self.assertGreaterEqual(r.stats()['corrupt'], 1)
                        self.assertEqual(r.stats()['remote_fetches'], 0)
                    finally:
                        self.server.request_hook = None

        # 2) Three-layer precedence [c1, c2, c3]: warm from c3, publish into c2 -> c2 wins over c3!
        for p in (c1_arr / '0/0/0', c1_arr / '0/0/0.missing', c2 / rel_ns / '0/0/0'):
            if p.exists(): p.unlink()
        with ZarrReader.open(url, cache_dir=[c1, c2, c3], cache_writes=False,
                             memory_cache=None, threads=1, read_mode='mmap') as r:
            self.server.request_hook = forbid_remote
            try:
                self.assertEqual([int(x.item()) for x in r.read_many(sels)], [31, 12])
                (c2 / rel_ns / '0/0/0').write_bytes(bytes([21]) * 64)
                self.assertEqual([int(x.item()) for x in r.read_many(sels)], [21, 12])
                self.assertEqual(r.stats()['remote_fetches'], 0)
            finally:
                self.server.request_hook = None

        # 3) Mixed compressed (Delta3D) higher-priority + raw lower-priority cache layers
        c_delta = self.cache / 'b13-delta'
        with ZarrReader.open(url, cache_dir=c_delta, compress_cache=True, memory_cache=None, threads=1) as wd:
            self.assertEqual(int(wd[0, 0, 8]), 13)
            wd.flush()
        d_c0 = next(c_delta.rglob('.zarray')).parent / '0/0/0'
        if d_c0.exists(): d_c0.unlink()
        # Re-populate c2/0/0/0 = 11
        (c2 / rel_ns / '0/0/0').write_bytes(bytes([11]) * 64)
        with ZarrReader.open(url, cache_dir=[c_delta, c2], cache_writes=False,
                             memory_cache=None, threads=1, read_mode='mmap') as r:
            self.server.request_hook = forbid_remote
            try:
                # Warm raw mapping from c2
                self.assertEqual([int(x.item()) for x in r.read_many(sels)], [11, 12])
                # Publish missing marker in compressed c_delta -> must override c2 raw mapping!
                (d_c0.parent / '0.missing').write_bytes(b'')
                self.assertEqual([int(x.item()) for x in r.read_many(sels)], [7, 12])
                self.assertEqual(r.stats()['remote_fetches'], 0)
            finally:
                self.server.request_hook = None

        # 4) Replaced mapping (via writer replacement on same reader + during-session get_from_fd)
        #    and evicted mapping (new reader / evicted cache after MapCache replacement)
        ev_name = 'b13-repl'
        ev_d1 = np.empty((4, 4, 8), dtype=np.uint8)
        ev_d1[:, :, 0:4] = 11
        ev_d1[:, :, 4:8] = 12
        ev_d2 = np.empty((4, 4, 8), dtype=np.uint8)
        ev_d2[:, :, 0:4] = 99
        ev_d2[:, :, 4:8] = 12
        write_custom_shard_array(self.root / ev_name, ev_d1, (4, 4, 4), (4, 4, 8))
        write_custom_shard_array(self.root / (ev_name + '-v2'), ev_d2, (4, 4, 4), (4, 4, 8))
        s_v1 = (self.root / ev_name / 'c/0/0/0').read_bytes()
        s_v2 = (self.root / (ev_name + '-v2') / 'c/0/0/0').read_bytes()
        t_v1 = '"' + hashlib.sha256(s_v1).hexdigest() + '"'
        t_v2 = '"' + hashlib.sha256(s_v2).hexdigest() + '"'
        ev_url = self.url + '/' + ev_name
        ev_c1 = self.cache / 'b13-repl-c1'
        ev_c2 = self.cache / 'b13-repl-c2'
        ev_sels = [np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 4:5]]

        # Warm ev_c2 with v1 ([11, 12]) and initialize empty ev_c1 layer
        with ZarrReader.open(ev_url, cache_dir=ev_c2, memory_cache=None, threads=1) as w2:
            self.assertEqual([int(x.item()) for x in w2.read_many(ev_sels)], [11, 12])
            w2.flush()
        ev_z2 = next(ev_c2.rglob('.zarray'))
        ev_ns = ev_z2.parent.relative_to(ev_c2)
        ev_c1_arr = ev_c1 / ev_ns
        ev_c1_arr.mkdir(parents=True, exist_ok=True)
        for fn in ('.zarray', '.zattrs'):
            src = ev_z2.parent / fn
            if src.exists():
                (ev_c1_arr / fn).write_bytes(src.read_bytes())

        # Warm mapping of ev_c2/0/0/0 -> replace ev_c1/0/0/0 with v2 (99) -> mmap picks up ev_c1 (99)!
        # Then reopen (clean MapCache, simulating eviction) after unlinking ev_c1/0/0/0 -> falls back to ev_c2 (11)!
        with ZarrReader.open(ev_url, cache_dir=[ev_c1, ev_c2], cache_writes=False,
                             memory_cache=None, threads=1, read_mode='mmap') as r:
            self.assertEqual([int(x.item()) for x in r.read_many(ev_sels)], [11, 12])
            c1_0 = ev_c1_arr / '0/0/0'
            c1_0.parent.mkdir(parents=True, exist_ok=True)
            tmp1 = c1_0.with_name('0.c1.tmp')
            tmp1.write_bytes(bytes([99]) * 64)
            os.replace(tmp1, c1_0)
            self.assertEqual([int(x.item()) for x in r.read_many(ev_sels)], [99, 12])
            self.assertEqual(r.stats()['remote_fetches'], 0)
        c1_0.unlink()
        with ZarrReader.open(ev_url, cache_dir=[ev_c1, ev_c2], cache_writes=False,
                             memory_cache=None, threads=1, read_mode='mmap') as r_after:
            self.assertEqual([int(x.item()) for x in r_after.read_many(ev_sels)], [11, 12])
            self.assertEqual(r_after.stats()['remote_fetches'], 0)

        # Also verify MapCache replacement via same-reader remote write invalidation (`maps_.erase` on store):
        # warm ev_c1 with 99, unlink ev_c1/0/0/0 + ev_c2/0/0/0, fetch v2 from server -> writes & replaces mapping!
        ev_c3 = self.cache / 'b13-repl-self'
        rev_state = {'v': 1}
        def serve_repl(handler):
            if handler.path != f'/{ev_name}/c/0/0/0':
                return False
            blob, tag = (s_v1, t_v1) if rev_state['v'] == 1 else (s_v2, t_v2)
            rng = (handler.headers.get('Range') or '').removeprefix('bytes=')
            if rng.startswith('-'):
                n = int(rng[1:]); s, e = len(blob) - n, len(blob) - 1
            else:
                a, b = rng.split('-'); s, e = int(a), int(b)
            part = blob[s:e + 1]
            handler.send_response(206)
            handler.send_header('ETag', tag)
            handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
            handler.send_header('Content-Length', str(len(part)))
            handler.end_headers()
            handler.wfile.write(part)
            return True

        self.server.request_hook = serve_repl
        try:
            with ZarrReader.open(ev_url, cache_dir=ev_c3, memory_cache=None, threads=1, read_mode='mmap') as rself:
                self.assertEqual([int(x.item()) for x in rself.read_many(ev_sels)], [11, 12])
                rself.flush()
                # Warm mapping of ev_c3/0/0/0
                self.assertEqual([int(x.item()) for x in rself.read_many(ev_sels)], [11, 12])
        finally:
            self.server.request_hook = None

    def test_b17_concurrent_no_etag_revalidation(self):
        """B17: concurrent no-ETag reads share in-flight periodic index revalidation across workers
        at the exact 16-chunk boundary while preserving observable revision checks (Last-Modified,
        validator appearance/disappearance, index changes, eviction, and failed index requests).
        """
        import math
        import struct as _struct

        def make_no_etag_shard(n_chunks: int, chunk_bytes: int, vals: list[int], pad: int = 0) -> bytes:
            payload = bytearray(pad)
            idx = bytearray(b'\xff' * (n_chunks * 16))
            for i in range(n_chunks):
                raw = bytes([vals[i]]) * chunk_bytes
                _struct.pack_into('<QQ', idx, i * 16, len(payload), len(raw))
                payload.extend(raw)
            return bytes(payload + idx)

        def make_v3_meta(shape, chunk, shard):
            return json.dumps({
                'zarr_format': 3, 'node_type': 'array', 'shape': list(shape),
                'data_type': 'uint8', 'fill_value': 0, 'attributes': {},
                'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': list(shard)}},
                'chunk_key_encoding': {'name': 'default', 'configuration': {'separator': '/'}},
                'codecs': [{'name': 'sharding_indexed', 'configuration': {
                    'chunk_shape': list(chunk),
                    'codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}],
                    'index_codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}],
                    'index_location': 'end',
                }}],
            }).encode()

        # 1) Exact reviewer fixture: 48 chunks, 128^3 uint8, 1 shard, 4 threads, no ETag, 100ms delay!
        with self.subTest(case='official_48x128_4threads_100ms'):
            n_chunks = 48
            cbytes = 128 * 128 * 128
            vals = [(i % 200) + 1 for i in range(n_chunks)]
            shard_body = make_no_etag_shard(n_chunks, cbytes, vals)
            meta = make_v3_meta((128, 128, 128 * n_chunks), (128, 128, 128), (128, 128, 128 * n_chunks))
            counts = {'index': 0, 'payload': 0}
            cnt_lock = threading.Lock()

            def serve_official(handler):
                if handler.path == '/b17-off/zarr.json':
                    handler.send_response(200)
                    handler.send_header('Content-Length', str(len(meta)))
                    handler.end_headers()
                    handler.wfile.write(meta)
                    return True
                if handler.path == '/b17-off/c/0/0/0':
                    rng = handler.headers.get('Range') or ''
                    if rng.startswith('bytes=-'):
                        time.sleep(0.100)
                        n = int(rng[7:])
                        s, e = len(shard_body) - n, len(shard_body) - 1
                        with cnt_lock: counts['index'] += 1
                    else:
                        a, b = rng.removeprefix('bytes=').split('-')
                        s, e = int(a), int(b)
                        with cnt_lock: counts['payload'] += 1
                    part = shard_body[s:e + 1]
                    handler.send_response(206)
                    handler.send_header('Last-Modified', 'Mon, 02 Nov 2026 10:00:00 GMT')
                    handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_body)}')
                    handler.send_header('Content-Length', str(len(part)))
                    handler.end_headers()
                    handler.wfile.write(part)
                    return True
                return False

            self.server.request_hook = serve_official
            try:
                sels = [np.s_[0:1, 0:1, i * 128:i * 128 + 1] for i in range(n_chunks)]
                with ZarrReader.open(self.url + '/b17-off', memory_cache=None, threads=4, connections=4) as r:
                    got = [int(a.item()) for a in r.read_many(sels)]
                self.assertEqual(got, vals)
                self.assertEqual(counts['payload'], 48)
                self.assertEqual(counts['index'], math.ceil(n_chunks / 16))  # 3, NOT 33!
            finally:
                self.server.request_hook = None

        # 2) Worker/chunk matrix: (1, 2, 4, 8, 16) workers x (12, 48, 128) chunks (>512 KiB non-batched path)
        chunk_geom = (8, 256, 257)  # 526,336 B > max_merged_bytes (512 KiB) -> forces non-batched multi-worker path
        cbytes_m = 8 * 256 * 257
        for n_chunks in (12, 48, 128):
            vals_m = [(i % 200) + 1 for i in range(n_chunks)]
            shard_m = make_no_etag_shard(n_chunks, cbytes_m, vals_m)
            meta_m = make_v3_meta((8, 256, 257 * n_chunks), chunk_geom, (8, 256, 257 * n_chunks))
            expected_idx = math.ceil(n_chunks / 16)
            # One store per geometry: a remote store is immutable to the readers of a process.
            store = f'b17-mat-{n_chunks}'
            for workers in (1, 2, 4, 8, 16):
                with self.subTest(chunks=n_chunks, workers=workers):
                    counts = {'index': 0, 'payload': 0}
                    cnt_lock = threading.Lock()
                    delay = 0.015 if workers > 1 else 0.0

                    def serve_mat(handler):
                        if handler.path == f'/{store}/zarr.json':
                            handler.send_response(200)
                            handler.send_header('Content-Length', str(len(meta_m)))
                            handler.end_headers()
                            handler.wfile.write(meta_m)
                            return True
                        if handler.path == f'/{store}/c/0/0/0':
                            rng = handler.headers.get('Range') or ''
                            if rng.startswith('bytes=-'):
                                if delay: time.sleep(delay)
                                n = int(rng[7:])
                                s, e = len(shard_m) - n, len(shard_m) - 1
                                with cnt_lock: counts['index'] += 1
                            else:
                                a, b = rng.removeprefix('bytes=').split('-')
                                s, e = int(a), int(b)
                                with cnt_lock: counts['payload'] += 1
                            part = shard_m[s:e + 1]
                            handler.send_response(206)
                            handler.send_header('Last-Modified', 'Mon, 02 Nov 2026 10:00:00 GMT')
                            handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_m)}')
                            handler.send_header('Content-Length', str(len(part)))
                            handler.end_headers()
                            handler.wfile.write(part)
                            return True
                        return False

                    self.server.request_hook = serve_mat
                    try:
                        sels = [np.s_[0:1, 0:1, i * 257:i * 257 + 1] for i in range(n_chunks)]
                        with ZarrReader.open(self.url + '/' + store, memory_cache=None,
                                             threads=workers, connections=workers) as r:
                            got = [int(a.item()) for a in r.read_many(sels)]
                        self.assertEqual(got, vals_m)
                        self.assertEqual(counts['payload'], n_chunks)
                        self.assertLessEqual(counts['index'], expected_idx)
                        self.assertGreaterEqual(counts['index'], expected_idx)
                    finally:
                        self.server.request_hook = None

        # 3) Observable revision checks at the 16-chunk boundary: Last-Modified change, validator
        #    appearance/disappearance, index-table change, and HTTP 500 joined failure.
        n_rev = 24
        vals_a = [10 + (i % 100) for i in range(n_rev)]
        shard_a = make_no_etag_shard(n_rev, cbytes_m, vals_a)
        # Reordered index (same total length, different inner offsets -> different index hash!)
        payload_b = bytearray()
        idx_b = bytearray(b'\xff' * (n_rev * 16))
        for i in reversed(range(n_rev)):
            raw = bytes([vals_a[i]]) * cbytes_m
            _struct.pack_into('<QQ', idx_b, i * 16, len(payload_b), len(raw))
            payload_b.extend(raw)
        shard_reindexed = bytes(payload_b + idx_b)
        meta_rev = make_v3_meta((8, 256, 257 * n_rev), chunk_geom, (8, 256, 257 * n_rev))
        sels_rev = [np.s_[0:1, 0:1, i * 257:i * 257 + 1] for i in range(n_rev)]

        for fault in ('lastmod_change', 'etag_appear', 'etag_disappear', 'index_change', 'index_http_403'):
            with self.subTest(fault=fault):
                idx_calls = {'n': 0}
                fl_lock = threading.Lock()

                def serve_fault(handler):
                    if handler.path == '/b17-flt/zarr.json':
                        handler.send_response(200)
                        handler.send_header('Content-Length', str(len(meta_rev)))
                        handler.end_headers()
                        handler.wfile.write(meta_rev)
                        return True
                    if handler.path == '/b17-flt/c/0/0/0':
                        rng = handler.headers.get('Range') or ''
                        is_idx = rng.startswith('bytes=-')
                        with fl_lock:
                            if is_idx:
                                idx_calls['n'] += 1
                            n = idx_calls['n']
                        if is_idx and n >= 2:
                            time.sleep(0.02)
                            if fault == 'index_http_403':
                                handler.send_error(403); return True
                        blob = shard_reindexed if (fault == 'index_change' and is_idx and n >= 2) else shard_a
                        mod = 'Mon, 02 Nov 2026 10:05:00 GMT' if (fault == 'lastmod_change' and is_idx and n >= 2) else 'Mon, 02 Nov 2026 10:00:00 GMT'
                        etag = None
                        if fault == 'etag_appear' and is_idx and n >= 2:
                            etag = '"APPEARED"'
                        elif fault == 'etag_disappear':
                            etag = '"INITIAL"' if n <= 1 else None
                        if is_idx:
                            sz = int(rng[7:])
                            s, e = len(blob) - sz, len(blob) - 1
                        else:
                            a, b = rng.removeprefix('bytes=').split('-')
                            s, e = int(a), int(b)
                        part = blob[s:e + 1]
                        handler.send_response(206)
                        if etag is not None:
                            handler.send_header('ETag', etag)
                        handler.send_header('Last-Modified', mod)
                        handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.end_headers()
                        handler.wfile.write(part)
                        return True
                    return False

                self.server.request_hook = serve_fault
                try:
                    with ZarrReader.open(self.url + '/b17-flt', memory_cache=None, threads=4, connections=4) as r:
                        if fault == 'etag_disappear':
                            # Strong ETag initially: switch to weak/absent on 2nd payload GET if needed
                            # Wait: strong ETag has no 16-chunk periodic suffix GET unless missing/evicted;
                            # test disappearance on payload GET too!
                            pass
                        if fault != 'etag_disappear':
                            expected_exc = PermissionError if fault == 'index_http_403' else RuntimeError
                            with self.assertRaises(expected_exc):
                                r.read_many(sels_rev)
                            self.assertLessEqual(idx_calls['n'], 3)
                finally:
                    self.server.request_hook = None

        # 3b) ETag disappearance (weak ETag W/"1" -> absent at boundary, AND strong ETag -> absent on payload GET)
        for init_etag in ('W/"WEAK1"', '"STRONG1"'):
            with self.subTest(etag_disappear=init_etag):
                calls = {'idx': 0, 'pay': 0}
                fl_lock = threading.Lock()

                def serve_disappear(handler):
                    if handler.path == '/b17-dis/zarr.json':
                        handler.send_response(200)
                        handler.send_header('Content-Length', str(len(meta_rev)))
                        handler.end_headers()
                        handler.wfile.write(meta_rev)
                        return True
                    if handler.path == '/b17-dis/c/0/0/0':
                        rng = handler.headers.get('Range') or ''
                        is_idx = rng.startswith('bytes=-')
                        with fl_lock:
                            if is_idx: calls['idx'] += 1
                            else: calls['pay'] += 1
                            ci, cp = calls['idx'], calls['pay']
                        drop = (ci >= 2) if init_etag.startswith('W/') else (cp >= 2)
                        if is_idx:
                            sz = int(rng[7:]); s, e = len(shard_a) - sz, len(shard_a) - 1
                        else:
                            a, b = rng.removeprefix('bytes=').split('-'); s, e = int(a), int(b)
                        part = shard_a[s:e + 1]
                        handler.send_response(206)
                        if not drop:
                            handler.send_header('ETag', init_etag)
                        handler.send_header('Last-Modified', 'Mon, 02 Nov 2026 10:00:00 GMT')
                        handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_a)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.end_headers()
                        handler.wfile.write(part)
                        return True
                    return False

                self.server.request_hook = serve_disappear
                try:
                    with ZarrReader.open(self.url + '/b17-dis', memory_cache=None, threads=4, connections=4) as r:
                        with self.assertRaisesRegex(RuntimeError, r'changed|412|etag'):
                            r.read_many(sels_rev)
                finally:
                    self.server.request_hook = None

        # 4) Index eviction mid-read on a no-ETag server: interleave 139 shards (each with 65,536-byte
        #    index = >8.75 MiB total > 8 MiB LRU) strictly between chunks (0,0,0), (0,0,1) and chunk (1,0,0)
        #    of shard (0,0,0)! The first group leaves one of its two shard-0 chunks to the last group, the
        #    last to look shard 0 up, and reads the other one, so shard 0's index is read before the eviction.
        with self.subTest(case='no_etag_index_eviction_reacquire'):
            n_ev_shards = 140
            idx_entries = 4096  # shard (2, 16, 128) -> 4096 * 16 = 65,536 B index per shard
            ev_meta = make_v3_meta((2, 16, 128 * n_ev_shards), (1, 1, 1), (2, 16, 128))
            # Inner chunk (0,0,0) -> pos 0 (val 33); (0,0,1) -> pos 1 (val 35); (1,0,0) -> pos 16*128 = 2048 (val 34)
            ev_payload = bytes([33, 34, 35])
            ev_index = bytearray(b'\xff' * (idx_entries * 16))
            _struct.pack_into('<QQ', ev_index, 0 * 16, 0, 1)
            _struct.pack_into('<QQ', ev_index, 1 * 16, 2, 1)
            _struct.pack_into('<QQ', ev_index, 2048 * 16, 1, 1)
            ev_blob = ev_payload + bytes(ev_index)
            ev_counts = {'shard0_idx': 0}
            ev_lock = threading.Lock()

            def serve_ev(handler):
                if handler.path == '/b17-ev/zarr.json':
                    handler.send_response(200)
                    handler.send_header('Content-Length', str(len(ev_meta)))
                    handler.end_headers()
                    handler.wfile.write(ev_meta)
                    return True
                if handler.path.startswith('/b17-ev/c/'):
                    rng = handler.headers.get('Range') or ''
                    if rng.startswith('bytes=-'):
                        if handler.path == '/b17-ev/c/0/0/0':
                            with ev_lock: ev_counts['shard0_idx'] += 1
                        sz = int(rng[7:]); s, e = len(ev_blob) - sz, len(ev_blob) - 1
                    else:
                        a, b = rng.removeprefix('bytes=').split('-'); s, e = int(a), int(b)
                    part = ev_blob[s:e + 1]
                    handler.send_response(206)
                    handler.send_header('Last-Modified', 'Mon, 02 Nov 2026 10:00:00 GMT')
                    handler.send_header('Content-Range', f'bytes {s}-{e}/{len(ev_blob)}')
                    handler.send_header('Content-Length', str(len(part)))
                    handler.end_headers()
                    handler.wfile.write(part)
                    return True
                return False

            self.server.request_hook = serve_ev
            try:
                # In (z, y, x) chunk order: (0,0,0), (0,0,1) -> (0,0,128)..(0,0,139*128) [evicts shard 0]
                # -> (1,0,0) [back to shard 0!]
                sels_ev = [np.s_[0:1, 0:1, 0:1], np.s_[0:1, 0:1, 1:2]] + [
                    np.s_[0:1, 0:1, i * 128:i * 128 + 1] for i in range(1, n_ev_shards)
                ] + [np.s_[1:2, 0:1, 0:1]]
                with ZarrReader.open(self.url + '/b17-ev', memory_cache=None, threads=1, connections=1) as r:
                    out = [int(a.item()) for a in r.read_many(sels_ev)]
                    st = r.stats()
                self.assertEqual(out[0], 33)
                self.assertEqual(out[1], 35)
                self.assertEqual(out[-1], 34)
                self.assertEqual(ev_counts['shard0_idx'], 2)  # initial + reacquired after eviction
                self.assertLessEqual(st['shard_index_bytes'], 8 << 20)
            finally:
                self.server.request_hook = None

    def test_joined_singleflight_failure_fails_batched_read(self):
        """A joined chunk whose load is denied fails the batched read, as a per-chunk read does."""
        data = np.arange(4 * 4 * 68, dtype=np.uint32).astype(np.uint8).reshape(4, 4, 68)
        name = 'joined-fail-window'
        write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 68))
        shard_bytes = (self.root / name / 'c/0/0/0').read_bytes()
        c0_entered = threading.Event()
        release_c0 = threading.Event()
        win2_requested = []

        def hook(handler):
            if handler.path != f'/{name}/c/0/0/0':
                return False
            rng = handler.headers.get('Range') or ''
            if rng == 'bytes=0-63':
                c0_entered.set()
                release_c0.wait(timeout=10)
                handler.send_error(403)
                return True
            if rng.startswith('bytes=') and not rng.startswith('bytes=-'):
                lo = int(rng.removeprefix('bytes=').split('-')[0])
                if lo >= 16 * 64:
                    win2_requested.append(rng)
            return False

        self.server.request_hook = hook
        try:
            url = self.url + '/' + name
            with ZarrReader.open(url, memory_cache=None, threads=1, connections=2) as owner, \
                 ZarrReader.open(url, memory_cache=None, threads=2, connections=2) as batch, \
                 ThreadPoolExecutor(max_workers=2) as pool:
                f_owner = pool.submit(lambda: owner[0:1, 0:1, 0:1])
                self.assertTrue(c0_entered.wait(timeout=10))
                sels = [np.s_[0:1, 0:1, i * 4:i * 4 + 1] for i in range(17)]
                f_batch = pool.submit(lambda: batch.read_many(sels))
                threading.Event().wait(0.05)
                release_c0.set()
                with self.assertRaises(PermissionError):
                    f_owner.result(timeout=10)
                with self.assertRaises(PermissionError):
                    f_batch.result(timeout=10)
        finally:
            release_c0.set()
            self.server.request_hook = None

    def _one_shard(self, name, chunks, offset=0):
        """One shard of `chunks` inner chunks of 4x4x4 uint8 values; chunk i holds (i + offset) % 251 + 1."""
        data = np.empty((4, 4, 4 * chunks), dtype=np.uint8)
        for i in range(chunks):
            data[:, :, 4 * i:4 * i + 4] = (i + offset) % 251 + 1
        write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 4 * chunks))
        return data

    def _open_cached(self, url, kind, cache_dir, memory, threads):
        if kind == 'memory':
            return ZarrReader.open(url, cache_dir=None, memory_cache=memory, threads=threads)
        return ZarrReader.open(url, cache_dir=cache_dir, memory_cache=None, read_mode=kind, threads=threads)

    @staticmethod
    def _after(event):
        """Holds a later group's request until `event` (a shard change) has happened, then lets
        the earlier group finish using the response it already received."""
        if event.wait(5):
            time.sleep(0.2)

    def _fill_from_other_process(self, url, cache_dir, read_mode, chunk, compress=False):
        process = multiprocessing.get_context('spawn').Process(
            target=fill_disk_cache, args=(url, str(cache_dir), read_mode, chunk, compress))
        process.start()
        process.join(60)
        self.assertEqual(process.exitcode, 0)

    def _fill_chunks_from_other_process(self, url, cache_dir, read_mode, chunks, compress=False, chunk_x=4):
        process = multiprocessing.get_context('spawn').Process(
            target=fill_disk_cache_chunks, args=(url, str(cache_dir), read_mode, list(chunks), compress, chunk_x))
        process.start()
        process.join(60)
        self.assertEqual(process.exitcode, 0)

    @staticmethod
    def _range_start(handler):
        rng = handler.headers.get('Range') or ''
        if not rng.startswith('bytes=') or rng.startswith('bytes=-'):
            return None
        return int(rng.removeprefix('bytes=').split('-')[0])

    @staticmethod
    def _send_range(handler, data):
        """Answers the request's byte range from `data`, with `data`'s strong ETag."""
        first, last = handler.headers['Range'].removeprefix('bytes=').split('-')
        body = data[int(first):int(last) + 1]
        handler.send_response(206)
        handler.send_header('Content-Range', f'bytes {first}-{last}/{len(data)}')
        handler.send_header('Content-Length', str(len(body)))
        handler.send_header('ETag', '"' + hashlib.sha256(data).hexdigest() + '"')
        handler.end_headers()
        handler.wfile.write(body)

    @staticmethod
    def _first_range():
        """Returns a function that is true for exactly one call, the first, across threads."""
        lock, state = threading.Lock(), {'first': True}

        def first():
            with lock:
                result, state['first'] = state['first'], False
            return result
        return first

    def test_batched_read_uses_cache_fill_instead_of_joining_a_fetch(self):
        """A chunk filled into the reader's cache before the read looks it up is served from there.
        The read neither joins another reader's fetch of that chunk nor waits for it. With one
        worker, the target's group starts only after the paused groups before it."""
        target = 32
        for kind in ('memory', 'slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'fill-before-join-{kind}'
                data = self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                fetch_active, fetch_entered, fetch_release = threading.Event(), threading.Event(), threading.Event()

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0':
                        return False
                    start = self._range_start(handler)
                    if fetch_active.is_set() and start == 64 * target:
                        fetch_entered.set()
                        fetch_release.wait(timeout=20)
                        handler.send_error(403)
                        return True
                    if start is not None and start < 64 * target and not release.is_set():
                        held.set()
                        release.wait(timeout=20)
                    return False

                self.server.request_hook = hook
                memory = MemoryCache(64 << 20) if kind == 'memory' else None
                try:
                    with self._open_cached(url, kind, self.cache / name, memory, 1) as reader, \
                         self._open_cached(url, kind, self.cache / name, memory, 2) as filler, \
                         ZarrReader.open(url, cache_dir=None, memory_cache=None, threads=1) as fetcher, \
                         ThreadPoolExecutor(max_workers=2) as pool:
                        selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        np.testing.assert_array_equal(filler[:, :, 4 * target:4 * target + 4],
                                                      data[:, :, 4 * target:4 * target + 4])
                        filler.flush()
                        fetch_active.set()
                        fetch = pool.submit(lambda: fetcher[:, :, 4 * target:4 * target + 4])
                        self.assertTrue(fetch_entered.wait(timeout=10))
                        release.set()
                        out = read.result(timeout=10)  # while the other fetch is still held
                        for i, values in enumerate(out):
                            np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                        fetch_release.set()
                        with self.assertRaises(PermissionError):
                            fetch.result(timeout=10)
                finally:
                    release.set()
                    fetch_release.set()
                    self.server.request_hook = None

    def test_batched_read_fails_a_joined_fetch_despite_a_fill_made_meanwhile(self):
        """A joined fetch that fails fails the read, as a per-chunk read's join does, although a
        fill of the chunk reached the reader's cache while it ran: nothing ties that fill to the
        revision of the read's other chunk. This holds when the read fetched its other chunk
        and when it served that chunk from its cache with no request of its own. The rejected
        fill is neither read from disk nor put in the memory cache."""
        cases = [(kind, failure, False) for kind, failure in
                 (('memory', 403), ('slab', 403), ('mmap', 403), ('slab', 412), ('memory', 412))]
        cases += [(kind, 403, True) for kind in ('memory', 'slab', 'mmap')]
        for kind, failure, cached_first in cases:
            with self.subTest(kind=kind, failure=failure, cached_first=cached_first):
                name = f'fill-during-join-{kind}-{failure}-{int(cached_first)}'
                data = self._one_shard(name, 17)
                url = self.url + '/' + name
                seed = self.cache / (name + '-seed')
                if kind == 'memory':  # the memory fills below are read from here, with no request
                    fill_disk_cache(url, seed, 'slab', 16)
                    fill_disk_cache(url, seed, 'slab', 15)
                fetch_entered, fetch_release = threading.Event(), threading.Event()
                read_entered, read_release = threading.Event(), threading.Event()
                state = {'fetch': True}

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0':
                        return False
                    start = self._range_start(handler)
                    if state['fetch'] and start == 64 * 16:
                        state['fetch'] = False
                        fetch_entered.set()
                        fetch_release.wait(timeout=20)
                        handler.send_error(failure)
                        return True
                    if start == 64 * 15 and not read_release.is_set():
                        read_entered.set()
                        read_release.wait(timeout=20)
                    return False

                memory = MemoryCache(64 << 20) if kind == 'memory' else None

                def load_into_memory(chunk):
                    with ZarrReader.open(url, cache_dir=seed, memory_cache=memory, offline=True,
                                         threads=1) as loader:
                        loader[:, :, 4 * chunk:4 * chunk + 4]

                if cached_first:
                    if kind == 'memory':
                        load_into_memory(15)
                    else:
                        fill_disk_cache(url, self.cache / name, kind, 15)
                self.server.request_hook = hook
                try:
                    with ZarrReader.open(url, cache_dir=None, memory_cache=None, threads=1) as fetcher,                          self._open_cached(url, kind, self.cache / name, memory, 4) as reader,                          ThreadPoolExecutor(max_workers=2) as pool:
                        fetch = pool.submit(lambda: fetcher[:, :, 64:68])
                        self.assertTrue(fetch_entered.wait(timeout=10))
                        read = pool.submit(reader.read_many, [np.s_[:, :, 60:64], np.s_[:, :, 64:68]])
                        if cached_first:
                            # The read serves chunk 15 from its cache, then joins chunk 16 in the
                            # same lookup pass; it sends no request of its own.
                            deadline = time.monotonic() + 10
                            while not (reader.stats()['memory_hits'] or reader.stats()['disk_hits']):
                                self.assertLess(time.monotonic(), deadline)
                                time.sleep(0.01)
                            time.sleep(0.3)
                        else:
                            # The read has looked both chunks up: it requests chunk 15 and joins chunk 16.
                            self.assertTrue(read_entered.wait(timeout=10))
                        if kind == 'memory':
                            load_into_memory(16)
                        else:
                            self._fill_from_other_process(url, self.cache / name, kind, 16)
                        before = reader.stats()
                        fetch_release.set()
                        with self.assertRaises(PermissionError if failure == 403 else RuntimeError):
                            fetch.result(timeout=10)
                        read_release.set()
                        if failure == 403:
                            with self.assertRaises(PermissionError):
                                read.result(timeout=10)
                        else:
                            with self.assertRaisesRegex(RuntimeError, '412'):
                                read.result(timeout=10)
                        after = reader.stats()
                        self.assertEqual(after['disk_hits'], before['disk_hits'])
                        self.assertEqual(after['memory_hits'], before['memory_hits'])
                finally:
                    fetch_release.set()
                    read_release.set()
                    self.server.request_hook = None

    def test_batched_read_keeps_resident_memory_chunks_after_uncached_churn(self):
        """A chunk resident in the memory cache is served after uncached readers fetched it
        again, the shard changed, and the source started denying it."""
        name = 'resident-churn'
        target = 32  # the first chunk of the second shard; its group starts after the paused ones
        data = np.empty((4, 4, 4 * 64), dtype=np.uint8)
        for i in range(64):
            data[:, :, 4 * i:4 * i + 4] = i + 1
        write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 4 * 32))
        url = self.url + '/' + name
        held, release, deny = threading.Event(), threading.Event(), threading.Event()

        def hook(handler):
            if handler.path == f'/{name}/c/0/0/1' and deny.is_set():
                handler.send_error(403)
                return True
            if handler.path == f'/{name}/c/0/0/0' and self._range_start(handler) is not None and not release.is_set():
                held.set()
                release.wait(timeout=20)
            return False

        self.server.request_hook = hook
        memory = MemoryCache(64 << 20)
        try:
            with ZarrReader.open(url, cache_dir=None, memory_cache=memory, threads=1) as reader, \
                 ZarrReader.open(url, cache_dir=None, memory_cache=memory, threads=1) as filler, \
                 ThreadPoolExecutor(max_workers=1) as pool:
                read = pool.submit(reader.read_many, [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)])
                self.assertTrue(held.wait(timeout=10))
                chunk = np.s_[:, :, 4 * target:4 * target + 4]
                np.testing.assert_array_equal(filler[chunk], data[chunk])
                with ZarrReader.open(url, cache_dir=None, memory_cache=None, threads=1) as uncached:
                    np.testing.assert_array_equal(uncached[chunk], data[chunk])
                changed = data.copy()
                changed[:, :, 4 * target:] += 100
                write_custom_shard_array(self.root / name, changed, (4, 4, 4), (4, 4, 4 * 32))
                with ZarrReader.open(url, cache_dir=None, memory_cache=None, threads=1) as uncached:
                    np.testing.assert_array_equal(uncached[chunk], changed[chunk])
                deny.set()
                release.set()
                out = read.result(timeout=10)
                for i, values in enumerate(out):
                    np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
        finally:
            release.set()
            self.server.request_hook = None

    def test_batched_read_serves_disk_fill_published_before_lookup(self):
        """A chunk another process publishes to the disk cache before the read looks it up is
        served from slab and mmap caches with no request, even when the source then denies it."""
        target = 32
        for kind in ('slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'disk-fill-{kind}'
                data = self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held, release, deny = threading.Event(), threading.Event(), threading.Event()
                target_requests = []

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0':
                        return False
                    start = self._range_start(handler)
                    if start == 64 * target and deny.is_set():
                        target_requests.append(start)
                        handler.send_error(403)
                        return True
                    if start is not None and start < 64 * target and not release.is_set():
                        held.set()
                        release.wait(timeout=20)
                    return False

                self.server.request_hook = hook
                try:
                    with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                         threads=1) as reader, ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)])
                        self.assertTrue(held.wait(timeout=10))
                        self._fill_from_other_process(url, self.cache / name, kind, target)
                        deny.set()
                        release.set()
                        out = read.result(timeout=10)
                        for i, values in enumerate(out):
                            np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                    self.assertEqual(target_requests, [])
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_never_mixes_revisions_where_per_chunk_read_fails(self):
        """The shard is replaced while the first payload range is paused, and another reader
        sharing the cache reads the 17th chunk. A per-chunk read fails with HTTP 412 here. The
        batched read fails too, or returns one revision after its single allowed refresh; it never
        returns both revisions."""
        for kind in ('memory', 'slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'replaced-first-range-{kind}'
                self._one_shard(name, 17)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                state = {'held': False}

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0' or state['held']:
                        return False
                    if handler.headers.get('If-Match') and self._range_start(handler) == 0:
                        state['held'] = True
                        self._one_shard(name, 17, offset=100)
                        held.set()
                        release.wait(timeout=20)
                    return False

                self.server.request_hook = hook
                memory = MemoryCache(64 << 20) if kind == 'memory' else None
                try:
                    with self._open_cached(url, kind, self.cache / name, memory, None) as reader, \
                         self._open_cached(url, kind, self.cache / name, memory, 1) as other, \
                         ThreadPoolExecutor(max_workers=2) as pool:
                        read = pool.submit(reader.read_many, [np.s_[:, :, 4 * i:4 * i + 4] for i in range(17)])
                        self.assertTrue(held.wait(timeout=10))
                        try:
                            other[:, :, 64:68]
                            other.flush()
                        except RuntimeError:
                            pass  # the chunk's own range met the replacement
                        release.set()
                        try:
                            out = read.result(timeout=10)
                        except RuntimeError as error:
                            self.assertRegex(str(error), '412|changed')
                        else:  # chunk i holds i + offset + 1
                            self.assertEqual(len({int(v.flat[0]) - i for i, v in enumerate(out)}), 1)
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_rejects_an_index_change_seen_by_a_later_group(self):
        """Index changes that only a later 16-chunk group sees. The first two groups run
        concurrently on the reader's two lanes; the third starts after one of them has finished,
        so its lookup comes after the change."""
        # 1. Same-size index change, no ETag: 33 chunks of one shard. The first two groups use the
        #    unvalidated index 16+ times, so the third group must revalidate it and see the change.
        with self.subTest(case='same_size_no_etag_third_group'):
            name = 'later-group-same-size'
            write_custom_shard_array(self.root / name, np.full((35, 1, 4), 11, dtype=np.uint8),
                                     (1, 1, 4), (35, 1, 4))
            raw1 = (self.root / name / 'c/0/0/0').read_bytes()
            idx_bytes = 35 * 16 + 4
            table = bytearray(raw1[-idx_bytes:])
            table[31 * 16:32 * 16], table[32 * 16:33 * 16] = table[32 * 16:33 * 16], table[31 * 16:32 * 16]
            struct.pack_into('<I', table, 35 * 16, crc32c(bytes(table[:-4])))
            raw2 = raw1[:-idx_bytes] + bytes(table)
            self.assertEqual(len(raw1), len(raw2))
            self.assertNotEqual(raw1, raw2)
            state = {'v': 1, 'index_gets': 0}
            changed = threading.Event()

            def serve(handler):
                if handler.path != f'/{name}/c/0/0/0':
                    return False
                rng = handler.headers.get('Range') or ''
                if rng.startswith('bytes=-'):
                    state['index_gets'] += 1
                    if state['index_gets'] > 1:
                        self._after(changed)
                blob = raw1 if state['v'] == 1 else raw2
                if not rng.startswith('bytes=-') and state['v'] == 1:
                    state['v'] = 2  # the payloads are unchanged; only the index table changes
                    changed.set()
                spec = rng.removeprefix('bytes=')
                if spec.startswith('-'):
                    s, e = len(blob) - int(spec[1:]), len(blob) - 1
                else:
                    s, e = (int(v) for v in spec.split('-'))
                handler.send_response(206)
                handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                handler.send_header('Content-Length', str(e - s + 1))
                handler.end_headers()
                handler.wfile.write(blob[s:e + 1])
                return True

            self.server.request_hook = serve
            try:
                with ZarrReader.open(self.url + '/' + name, threads=1, memory_cache=None) as reader:
                    with self.assertRaisesRegex(RuntimeError, 'changed'):
                        reader.read_many([np.s_[i:i + 1, 0:1, 0:4] for i in range(33)])
                self.assertEqual(state['index_gets'], 2)
            finally:
                self.server.request_hook = None

        # 2. Cross-plan missing-to-present contradiction, strong ETag. Groups (chunk order): 1 = shard 0
        #    chunks 0 and 1 and 14 chunks of shard 1; 2 = 16 chunks of shard 1; 3 = 16 chunks of shard 2;
        #    4 = shard 0 chunk 47, missing in revision 1. Group 1 fetches chunk 0 and leaves chunk 1 to
        #    group 4, the last to look shard 0 up. Shard 0 is replaced once group 1 has fetched chunk 0.
        #    Group 2's first range of shard 1 (groups 1 and 2 share that shard's chunks, in an order set
        #    by which settles first) is held until group 3 has started its own index fetch, so group 4
        #    starts after a later index visit and must revalidate shard 0's missing entry. It sees
        #    revision 2, and the read fails instead of returning chunk 0 of revision 1 with chunk 33 of
        #    revision 2.
        with self.subTest(case='cross_plan_missing_entry_revalidated'):
            name = 'later-group-missing'
            v1 = np.full((48, 3, 4), 33, dtype=np.uint8)
            write_custom_shard_array(self.root / name, v1, (1, 1, 4), (48, 1, 4), missing_chunks=[(47, 0, 0)])
            write_custom_shard_array(self.root / (name + '-v2'), np.full((48, 3, 4), 44, dtype=np.uint8),
                                     (1, 1, 4), (48, 1, 4))
            v1_s0 = (self.root / name / 'c/0/0/0').read_bytes()
            v1_s0_etag = '"' + hashlib.sha256(v1_s0).hexdigest() + '"'
            cache_dir = self.cache / name
            state = {'index_gets': 0, 'replaced': False, 'group2_held': False}
            c0_done, changed, shard2_visited = threading.Event(), threading.Event(), threading.Event()

            def hook(handler):
                rng = handler.headers.get('Range') or ''
                start = self._range_start(handler)
                if handler.path == f'/{name}/c/0/0/0' and rng.startswith('bytes=-'):
                    state['index_gets'] += 1
                    if state['index_gets'] > 1:
                        self._after(changed)
                    return False
                if handler.path == f'/{name}/c/0/0/0' and rng == 'bytes=0-3':
                    handler.send_response(206)
                    handler.send_header('Content-Range', f'bytes 0-3/{len(v1_s0)}')
                    handler.send_header('Content-Length', '4')
                    handler.send_header('ETag', v1_s0_etag)
                    handler.end_headers()
                    handler.wfile.write(v1_s0[:4])
                    c0_done.set()
                    return True
                if handler.path == f'/{name}/c/0/1/0' and start == 0 and not state['replaced']:
                    c0_done.wait(5)  # group 1's range of shard 1
                    state['replaced'] = True
                    (self.root / name / 'c/0/0/0').write_bytes((self.root / (name + '-v2') / 'c/0/0/0').read_bytes())
                    changed.set()
                if handler.path == f'/{name}/c/0/1/0' and start and not state['group2_held']:
                    state['group2_held'] = True
                    shard2_visited.wait(10)
                if handler.path == f'/{name}/c/0/2/0' and rng.startswith('bytes=-'):
                    shard2_visited.set()
                return False

            self.server.request_hook = hook
            uri = self.url + '/' + name
            sels = ([np.s_[z:z + 1, 0:1, 0:4] for z in (0, 1)] + [np.s_[z:z + 1, 1:2, 0:4] for z in range(30)]
                    + [np.s_[z:z + 1, 2:3, 0:4] for z in range(30, 46)] + [np.s_[47:48, 0:1, 0:4]])
            try:
                with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None) as reader:
                    with self.assertRaisesRegex(RuntimeError, '412|changed'):
                        reader.read_many(sels)
                self.assertTrue(state['replaced'])
                self.assertTrue(shard2_visited.is_set())
                self.assertEqual(state['index_gets'], 2)
            finally:
                self.server.request_hook = None
            with ZarrReader.open(uri, cache_dir=cache_dir, threads=1, memory_cache=None, offline=True) as offline:
                def offline_value(sel):
                    try:
                        return int(offline[sel].flat[0])
                    except CacheMissError:
                        return None
                self.assertIn(offline_value(np.s_[0:1, 0:1, 0:4]), (33, None))
                self.assertIsNone(offline_value(np.s_[47:48, 0:1, 0:4]))

    def _hold_accepted_bodies(self, name, count, held, release):
        """A hook for shard c/0/0/0 of `name`. The first `count` conditional payload ranges are
        accepted against the current shard (If-Match) and answered with their headers and first
        body byte; their bodies finish with the same revision's bytes once `release` is set.
        `held` is set when all of them are paused."""
        state = {'started': 0, 'paused': 0}
        lock = threading.Lock()

        def hook(handler):
            if handler.path != f'/{name}/c/0/0/0' or not handler.headers.get('If-Match') or \
                    self._range_start(handler) is None:
                return False
            with lock:
                if state['started'] >= count:
                    return False
                state['started'] += 1
            data = (self.root / name / 'c/0/0/0').read_bytes()
            tag = '"' + hashlib.sha256(data).hexdigest() + '"'
            if handler.headers['If-Match'] != tag:
                handler.send_error(412)
                return True
            first, last = handler.headers['Range'].removeprefix('bytes=').split('-')
            body = data[int(first):int(last) + 1]
            handler.send_response(206)
            handler.send_header('ETag', tag)
            handler.send_header('Content-Range', f'bytes {first}-{last}/{len(data)}')
            handler.send_header('Content-Length', str(len(body)))
            handler.end_headers()
            handler.wfile.write(body[:1])
            handler.wfile.flush()
            with lock:
                state['paused'] += 1
                if state['paused'] == count:
                    held.set()
            release.wait(timeout=20)
            handler.wfile.write(body[1:])
            return True
        return hook

    def test_batched_read_never_serves_a_later_replacement_fill_online_or_offline(self):
        """33 chunks of one shard on one worker: two groups of 16 run on the reader's two lanes
        and the third starts after one of them. Both payload ranges are accepted and their bodies
        paused; the shard is then replaced, and another reader sharing the cache caches only the
        33rd chunk, of the new revision. The paused bodies finish with the old bytes. A per-chunk
        read fails here with HTTP 412 on its later requests and caches 3 chunks, so the whole
        crop then misses offline. The batched read sends its last request to the shard after the
        third group's lookup, so it fails with HTTP 412 too. The chunks it fetched before stay
        cached, but the crop it leaves is not complete offline. Repeating the crop on the same
        reader fails as well: the reader keeps the index the failed read used and requests the
        missing chunk against it, without reading the shard's new index."""
        target = 32
        for kind in ('memory', 'slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'replaced-late-fill-{kind}'
                self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                hold = self._hold_accepted_bodies(name, 2, held, release)
                requests = []

                def hook(handler):
                    if handler.path == f'/{name}/c/0/0/0':
                        requests.append((handler.headers.get('Range'), handler.headers.get('If-Match')))
                    return hold(handler)

                self.server.request_hook = hook
                memory = MemoryCache(64 << 20) if kind == 'memory' else None
                selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                try:
                    with self._open_cached(url, kind, self.cache / name, memory, 1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        self._one_shard(name, target + 1, offset=100)
                        with self._open_cached(url, kind, self.cache / name, memory, 1) as other:
                            self.assertEqual(int(other[:, :, 4 * target:4 * target + 4].flat[0]), target + 101)
                            other.flush()
                        release.set()
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            read.result(timeout=10)
                        if kind != 'memory':  # the cache the failed read leaves, reopened offline
                            reader.flush()
                            with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None,
                                                 read_mode=kind, offline=True, threads=1) as offline:
                                with self.assertRaises(CacheMissError):
                                    offline.read_many(selections)
                                old = 0
                                for i in range(target):
                                    try:
                                        value = int(offline[:, :, 4 * i:4 * i + 4].flat[0])
                                    except CacheMissError:
                                        continue
                                    self.assertEqual(value, i + 1)  # old revision, never a mix within a chunk
                                    old += 1
                                self.assertGreaterEqual(old, 2)  # chunks fetched before the failure stay cached
                        del requests[:]
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            reader.read_many(selections)
                        self.assertNotEqual(requests, [])
                        self.assertTrue(all(tag for _, tag in requests))  # payload ranges only, no index read
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_reader_keeps_the_index_a_shard_change_failed(self):
        """A read that a shard change fails leaves its reader on the index that read used, so
        repeating the read on the same reader fails again and reads no index. 'visited': the
        reader read half of the crop before the shard was replaced, so the crop's first range
        fails. 'retained': the reader kept the shard's index from an earlier visit; the crop's
        first two ranges are accepted and paused, the shard is replaced, and the shard's last
        range fails after the read has used the first two."""
        chunks = 64
        for kind in ('memory', 'slab'):
            for case in ('visited', 'retained'):
                with self.subTest(kind=kind, case=case):
                    name = f'keep-failed-index-{kind}-{case}'
                    shards = 2 if case == 'retained' else 1
                    data = np.empty((4, 4, 4 * chunks * shards), dtype=np.uint8)
                    for i in range(chunks * shards):
                        data[:, :, 4 * i:4 * i + 4] = i % 251 + 1
                    write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 4 * chunks))
                    write_custom_shard_array(self.root / (name + '-new'), (data % 250) + 2, (4, 4, 4),
                                             (4, 4, 4 * chunks))
                    replacement = (self.root / (name + '-new') / 'c/0/0/0').read_bytes()
                    url = self.url + '/' + name
                    memory = MemoryCache(64 << 20) if kind == 'memory' else None
                    requests = []

                    def record(handler):
                        if handler.path == f'/{name}/c/0/0/0':
                            requests.append((handler.headers.get('Range'), handler.headers.get('If-Match')))
                        return False

                    crop = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(32 if case == 'visited' else 33)]
                    release = threading.Event()
                    try:
                        with self._open_cached(url, kind, self.cache / name, memory, 1) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            if case == 'visited':
                                self.server.request_hook = record
                                reader.read_many(crop[:16])
                                (self.root / name / 'c/0/0/0').write_bytes(replacement)
                                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                    reader.read_many(crop)
                            else:
                                reader[:, :, 160:164]  # shard 0, outside the crop
                                reader[:, :, 4 * chunks:4 * chunks + 4]  # shard 1: shard 0's index is retained
                                held = threading.Event()
                                hold = self._hold_accepted_bodies(name, 2, held, release)
                                self.server.request_hook = lambda handler: record(handler) or hold(handler)
                                read = pool.submit(reader.read_many, crop)
                                self.assertTrue(held.wait(timeout=10))
                                (self.root / name / 'c/0/0/0').write_bytes(replacement)
                                release.set()
                                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                    read.result(timeout=10)
                                self.server.request_hook = record
                            for _ in range(2):
                                del requests[:]
                                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                    reader.read_many(crop)
                                self.assertNotEqual(requests, [])
                                self.assertTrue(all(tag for _, tag in requests))  # no index read
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_reader_keeps_the_index_when_the_shard_changes_between_ranges(self):
        """The shard changes while a read has two ranges A and B of one shard visit out, with the
        shard's index kept from an earlier visit. B is refused with HTTP 412 and cannot be read
        again with a refreshed index, because the read has used A: in 'committed', A is used
        before B is refused; in 'refresh_refused', B is refused first and A is used before the
        refresh would start; 'per_chunk' is 'committed' for chunks over 512 KiB, which are read
        one by one. The read fails, and the same reader keeps failing on the index it used,
        without reading an index."""
        for case in ('committed', 'refresh_refused', 'per_chunk'):
            with self.subTest(case=case):
                name = f'keep-index-two-ranges-{case}'
                if case == 'per_chunk':
                    chunk, per_shard, crop_chunks, warm = (64, 64, 130), 3, (0, 1), (2, 3)
                else:
                    chunk, per_shard, crop_chunks, warm = (4, 4, 4), 64, (0, 2), (40, 64)
                cz, cy, cx = chunk
                data = np.empty((cz, cy, cx * per_shard * 2), dtype=np.uint8)
                for j in range(per_shard * 2):
                    data[:, :, cx * j:cx * (j + 1)] = j % 251 + 1
                write_custom_shard_array(self.root / name, data, chunk, (cz, cy, cx * per_shard))
                write_custom_shard_array(self.root / (name + '-new'), (data % 250) + 2, chunk,
                                         (cz, cy, cx * per_shard))
                replacement = (self.root / (name + '-new') / 'c/0/0/0').read_bytes()
                shard = self.root / name / 'c/0/0/0'
                original = shard.read_bytes()  # A is answered from it: B may be replacing the file
                crop = [np.s_[:, :, cx * j:cx * (j + 1)] for j in crop_chunks]
                url = self.url + '/' + name
                requests, ranges, state = [], [], {}
                lock = threading.Lock()
                b_arrived, a_answered, b_refused = threading.Event(), threading.Event(), threading.Event()

                def record(handler):
                    if handler.path == f'/{name}/c/0/0/0':
                        requests.append((handler.headers.get('Range'), handler.headers.get('If-Match')))
                    return False

                def two_ranges(handler):
                    record(handler)
                    if handler.path != f'/{name}/c/0/0/0' or not handler.headers.get('If-Match') or \
                            self._range_start(handler) is None:
                        return False
                    with lock:
                        ranges.append(handler.headers['Range'])
                        role = 'AB'[len(ranges) - 1] if len(ranges) <= 2 else None
                    if role == 'B':
                        b_arrived.set()
                        if case != 'refresh_refused':
                            state['a_used'] = a_answered.wait(timeout=10)
                            time.sleep(0.5)  # the read uses A before B is refused
                        shard.write_bytes(replacement)
                        handler.send_error(412)
                        b_refused.set()
                        return True
                    if role != 'A':
                        return False
                    current = original
                    if case == 'refresh_refused':
                        first, last = handler.headers['Range'].removeprefix('bytes=').split('-')
                        body = current[int(first):int(last) + 1]
                        handler.send_response(206)
                        handler.send_header('ETag', '"' + hashlib.sha256(current).hexdigest() + '"')
                        handler.send_header('Content-Range', f'bytes {first}-{last}/{len(current)}')
                        handler.send_header('Content-Length', str(len(body)))
                        handler.end_headers()
                        handler.wfile.write(body[:1])
                        handler.wfile.flush()
                        state['b_refused_first'] = b_refused.wait(timeout=10)
                        time.sleep(0.5)  # the read takes B's refusal before it uses A
                        handler.wfile.write(body[1:])
                    else:
                        state['b_out_with_a'] = b_arrived.wait(timeout=2)
                        self._send_range(handler, current)
                        a_answered.set()
                    return True

                try:
                    with self._open_cached(url, 'slab', self.cache / name, None, 4) as reader:
                        self.server.request_hook = record
                        for j in warm:  # shard 0 outside the crop, then shard 1: shard 0's index is kept
                            reader[:, :, cx * j:cx * (j + 1)]
                        self.server.request_hook = two_ranges
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            reader.read_many(crop)
                        self.assertEqual(len(ranges), 2)
                        if case == 'refresh_refused':
                            self.assertTrue(state['b_refused_first'])
                        else:
                            self.assertTrue(state['a_used'])
                        if case == 'per_chunk':  # B was requested before the read used A
                            self.assertTrue(state['b_out_with_a'])
                        self.server.request_hook = record
                        for _ in range(2):
                            del requests[:]
                            with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                reader.read_many(crop)
                            self.assertNotEqual(requests, [])
                            self.assertTrue(all(tag for _, tag in requests))  # no index read
                finally:
                    b_arrived.set()
                    a_answered.set()
                    b_refused.set()
                    self.server.request_hook = None

    def test_batched_read_serves_compatible_late_fills_while_the_shard_is_denied(self):
        """The unchanged shard: the 33rd chunk is cached by another reader while the first two
        payload ranges are paused, or before the read starts. The source then serves exactly the
        chunks a per-chunk read requests (all but the cached one) and denies every later request
        to the shard; the paused ranges count as served once the other reader has cached its
        chunk. The batched read returns the crop with no request for the cached chunk."""
        target = 32
        for kind in ('memory', 'slab', 'mmap'):
            for before in (False, True):
                with self.subTest(kind=kind, cached_before_read=before):
                    name = f'compatible-late-fill-{kind}-{int(before)}'
                    data = self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    memory = MemoryCache(64 << 20) if kind == 'memory' else None
                    chunk = np.s_[:, :, 4 * target:4 * target + 4]
                    if before:
                        with self._open_cached(url, kind, self.cache / name, memory, 1) as other:
                            np.testing.assert_array_equal(other[chunk], data[chunk])
                            other.flush()
                    held, release = threading.Event(), threading.Event()
                    hold = self._hold_accepted_bodies(name, 0 if before else 2, held, release)
                    state = {'served': 0, 'denied': [], 'target': 0}
                    lock = threading.Lock()

                    def hook(handler):
                        if handler.path != f'/{name}/c/0/0/0':
                            return False
                        start = self._range_start(handler)
                        with lock:
                            if (before or release.is_set()) and state['served'] >= target:
                                state['denied'].append(handler.headers.get('Range'))
                                handler.send_error(403)
                                return True
                            if start is not None and handler.headers.get('If-Match'):
                                last = int(handler.headers['Range'].split('-')[1])
                                if start <= 64 * target <= last:
                                    state['target'] += 1  # the other reader's request
                                else:
                                    state['served'] += (last - start + 1) // 64
                        return hold(handler)

                    self.server.request_hook = hook
                    selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                    try:
                        with self._open_cached(url, kind, self.cache / name, memory, 1) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            if not before:
                                self.assertTrue(held.wait(timeout=10))
                                with self._open_cached(url, kind, self.cache / name, memory, 1) as other:
                                    np.testing.assert_array_equal(other[chunk], data[chunk])
                                    other.flush()
                                release.set()
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                        self.assertEqual(state['denied'], [])
                        self.assertEqual(state['target'], 0 if before else 1)  # only the other reader's
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_batched_read_serves_compatible_fills_of_its_deferred_and_last_chunks(self):
        """33 chunks of one unchanged shard on one worker. Both payload ranges are accepted and
        paused; another reader process then caches chunks 15 and 31, or 15, 31 and 32 (the
        possible deferred chunks and the last group's only chunk). From then on the source refuses
        every conditional range that overlaps a chunk the other reader cached. A per-chunk read
        returns the crop, so the batched read must too, with no request for a cached chunk. The
        other reader is a separate process: in this process it would join this read's own fetch
        of chunk 15 instead of caching it independently."""
        target = 32
        for fill in ((15, 31), (15, 31, 32)):
            for kind in ('slab', 'mmap'):
                with self.subTest(fill=fill, kind=kind):
                    name = f'compatible-fills-{"-".join(map(str, fill))}-{kind}'
                    data = self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    held, release = threading.Event(), threading.Event()
                    hold = self._hold_accepted_bodies(name, 2, held, release)
                    denied = []

                    def hook(handler):
                        start = self._range_start(handler)
                        if handler.path == f'/{name}/c/0/0/0' and release.is_set() and start is not None \
                                and handler.headers.get('If-Match'):
                            last = int(handler.headers['Range'].split('-')[1])
                            if any(start <= 64 * c + 63 and last >= 64 * c for c in fill):
                                denied.append(handler.headers['Range'])
                                handler.send_error(403)
                                return True
                        return hold(handler)

                    self.server.request_hook = hook
                    selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                    try:
                        with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            self.assertTrue(held.wait(timeout=10))
                            for c in fill:
                                self._fill_from_other_process(url, self.cache / name, kind, c)
                            release.set()
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                        self.assertEqual(denied, [])
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_batched_read_leaves_no_complete_crop_after_replacement_fills_of_deferred_chunks(self):
        """The replacement counterpart: the shard is replaced while both payload ranges are paused,
        and another reader process caches chunks 15, 31 and 32 of the new revision. A per-chunk read
        fails with HTTP 412 and leaves a crop that misses offline. The batched read must fail too
        and must not leave a complete crop that mixes the two revisions."""
        target = 32
        for kind in ('slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'replaced-deferred-fills-{kind}'
                self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                self.server.request_hook = self._hold_accepted_bodies(name, 2, held, release)
                selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                try:
                    with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        self._one_shard(name, target + 1, offset=100)
                        for c in (15, 31, target):
                            self._fill_from_other_process(url, self.cache / name, kind, c)
                        release.set()
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            read.result(timeout=10)
                        reader.flush()
                    with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                         offline=True, threads=1) as offline:
                        with self.assertRaises(CacheMissError):
                            offline.read_many(selections)
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_leaves_no_complete_crop_after_a_replacement_fill_beside_absent_deferred_chunks(self):
        """The shard first stores no chunks 15 and 31, the read's possible deferred chunks, so no
        payload of a deferred chunk is left to check the shard. The shard is replaced while both
        payload ranges are paused, and another reader process caches chunk 32 of the new revision.
        A per-chunk read fails with HTTP 412 and leaves a crop that misses offline. The batched read
        must fail too and must not leave a complete crop that mixes the two revisions."""
        target = 32
        for kind in ('slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'replaced-sparse-deferred-{kind}'
                data = np.empty((4, 4, 4 * (target + 1)), dtype=np.uint8)
                for i in range(target + 1):
                    data[:, :, 4 * i:4 * i + 4] = i + 1
                write_custom_shard_array(self.root / name, data, (4, 4, 4), (4, 4, 4 * (target + 1)),
                                         missing_chunks=[(0, 0, 15), (0, 0, 31)])
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                self.server.request_hook = self._hold_accepted_bodies(name, 2, held, release)
                selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                try:
                    with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        self._one_shard(name, target + 1, offset=100)
                        self._fill_from_other_process(url, self.cache / name, kind, target)
                        release.set()
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            read.result(timeout=10)
                        reader.flush()
                    with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                         offline=True, threads=1) as offline:
                        with self.assertRaises(CacheMissError):
                            offline.read_many(selections)
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_serves_compatible_fills_of_its_deferred_chunks_from_every_cache_layer(self):
        """The compatible fills of the deferred-chunk tests, with a memory cache over the disk cache
        and with a compressed disk cache. The source refuses every conditional range that overlaps a
        chunk the other reader cached. With chunk 32 not cached, the last group's own request follows
        the read's hits on chunks 15 and 31, so the read sends no one-byte shard check either."""
        target = 32
        configs = {
            'memory-slab': lambda: dict(memory_cache=MemoryCache(64 << 20), read_mode='slab'),
            'memory-mmap': lambda: dict(memory_cache=MemoryCache(64 << 20), read_mode='mmap'),
            'compressed': lambda: dict(memory_cache=None, read_mode='slab', compress_cache=True),
        }
        for fill in ((15, 31), (15, 31, 32)):
            for config, options in configs.items():
                with self.subTest(fill=fill, config=config):
                    name = f'compatible-fills-{"-".join(map(str, fill))}-{config}'
                    data = self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    held, release = threading.Event(), threading.Event()
                    hold = self._hold_accepted_bodies(name, 2, held, release)
                    denied, later = [], []

                    def hook(handler):
                        start = self._range_start(handler)
                        if handler.path == f'/{name}/c/0/0/0' and release.is_set() and start is not None \
                                and handler.headers.get('If-Match'):
                            last = int(handler.headers['Range'].split('-')[1])
                            later.append((start, last))
                            if any(start <= 64 * c + 63 and last >= 64 * c for c in fill):
                                denied.append(handler.headers['Range'])
                                handler.send_error(403)
                                return True
                        return hold(handler)

                    self.server.request_hook = hook
                    selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                    opened = options()
                    try:
                        with ZarrReader.open(url, cache_dir=self.cache / name, threads=1, **opened) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            self.assertTrue(held.wait(timeout=10))
                            for c in fill:
                                self._fill_from_other_process(url, self.cache / name, opened['read_mode'], c,
                                                              opened.get('compress_cache', False))
                            release.set()
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                        self.assertEqual(denied, [])
                        if target not in fill:
                            self.assertEqual([r for r in later if r[0] == r[1]], [])
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_batched_read_with_only_a_memory_cache_handles_fills_of_its_deferred_chunks(self):
        """A reader with only a memory cache, which another reader in this process shares. While
        both payload ranges of the read are paused, the other reader reads the deferred and last
        chunks outside those ranges (a chunk inside one would join the paused load): of the
        unchanged shard, or of the shard replaced meanwhile. For the unchanged shard the source
        refuses every conditional range that overlaps a chunk the other reader cached. The read
        returns the unchanged crop and fails on the replaced shard, as a per-chunk read does."""
        target = 32
        for replaced in (False, True):
            with self.subTest(replaced=replaced):
                name = f'memory-only-fills-{"replaced" if replaced else "compatible"}'
                data = self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                hold = self._hold_accepted_bodies(name, 2, held, release)
                paused, filled, denied = set(), [], []

                def hook(handler):
                    start = self._range_start(handler)
                    if handler.path == f'/{name}/c/0/0/0' and start is not None and handler.headers.get('If-Match'):
                        last = int(handler.headers['Range'].split('-')[1])
                        chunks = {c for c in range(target + 1) if start <= 64 * c + 63 and last >= 64 * c}
                        if not release.is_set():
                            paused.update(chunks)
                        elif not replaced and chunks & set(filled):
                            denied.append(handler.headers['Range'])
                            handler.send_error(403)
                            return True
                    return hold(handler)

                self.server.request_hook = hook
                selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                memory = MemoryCache(64 << 20)
                try:
                    with ZarrReader.open(url, cache_dir=None, memory_cache=memory, threads=1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        if replaced:
                            self._one_shard(name, target + 1, offset=100)
                        filled.extend(c for c in (15, 31, target) if c not in paused)
                        self.assertTrue(filled)
                        with ZarrReader.open(url, cache_dir=None, memory_cache=memory, threads=1) as other:
                            for c in filled:
                                other[:, :, 4 * c:4 * c + 4]
                        release.set()
                        if replaced:
                            with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                read.result(timeout=10)
                        else:
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                            self.assertEqual(denied, [])
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_skips_already_cached_chunks_when_withholding_after_replacement(self):
        """When another process replaces the shard and flushes chunks that include the first
        delivered chunk of each exposed request (e.g. 0 and 16, first+last, all-but-last, or
        replacement missing markers), withholding must pick an uncached chunk instead so that
        the read fails online, raises CacheMissError offline, and preserves safe partial fills."""
        target = 32
        selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
        cases = [
            ('om1-slab', 'slab', (0, 15, 16, 31, 32), 2, (), 1),
            ('om1-mmap', 'mmap', (0, 15, 16, 31, 32), 2, (), 1),
            ('om4-shifted-slab', 'slab', (1, 15, 17, 31, 32), 2, (), 1),
            ('om7-hold1-slab', 'slab', (0, 15, 16, 31, 32), 1, (), 3),
            ('om7-hold1-mmap', 'mmap', (0, 15, 16, 31, 32), 1, (), 3),
            ('first-and-last-slab', 'slab', (0, 14, 15, 16, 30, 31, 32), 2, (), 1),
            ('all-but-last-slab', 'slab', tuple(list(range(0, 14)) + [15] + list(range(16, 30)) + [31, 32]), 2, (), 1),
            ('missing-markers-slab', 'slab', (0, 15, 16, 31, 32), 2, [(0, 0, 0), (0, 0, 16)], 1),
        ]
        for label, kind, fill, hold_count, rev2_missing, reps in cases:
            for rep in range(reps):
                with self.subTest(case=label, rep=rep):
                    name = f'withhold-uncached-{label}-{rep}'
                    self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    held, release = threading.Event(), threading.Event()
                    self.server.request_hook = self._hold_accepted_bodies(name, hold_count, held, release)
                    try:
                        with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            self.assertTrue(held.wait(timeout=10))
                            if rev2_missing:
                                data2 = np.empty((4, 4, 4 * (target + 1)), dtype=np.uint8)
                                for i in range(target + 1):
                                    data2[:, :, 4 * i:4 * i + 4] = i + 101
                                write_custom_shard_array(self.root / name, data2, (4, 4, 4),
                                                         (4, 4, 4 * (target + 1)), missing_chunks=rev2_missing)
                            else:
                                self._one_shard(name, target + 1, offset=100)
                            self._fill_chunks_from_other_process(url, self.cache / name, kind, fill)
                            release.set()
                            with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                read.result(timeout=10)
                            reader.flush()
                        with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                             offline=True, threads=1) as offline:
                            with self.assertRaises(CacheMissError):
                                offline.read_many(selections)
                            old = 0
                            for i in range(target + 1):
                                try:
                                    chunk_arr = offline[:, :, 4 * i:4 * i + 4]
                                except CacheMissError:
                                    continue
                                val = int(chunk_arr.flat[0])
                                self.assertTrue(np.all(chunk_arr == val))
                                if val == i + 1:
                                    old += 1
                            self.assertGreaterEqual(old, 1 if hold_count == 1 else 2)
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_batched_read_serves_exact_set_compatible_fills_overlapping_first_delivered_chunks(self):
        """Compatible counterpart (OM5 and first+last): another process fills chunks including
        0 and 16 while both exposed payload ranges are paused, and the source then denies every
        post-release conditional request overlapping any filled chunk or the shard index. A4 picks
        an uncached withheld chunk (e.g. 1/17) so check_shard never falls back to the index."""
        target = 32
        selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
        index_start = 64 * (target + 1)
        for label, fill in (('om5', (0, 15, 16, 31, 32)), ('first-and-last', (0, 14, 15, 16, 30, 31, 32))):
            for kind in ('slab', 'mmap'):
                with self.subTest(case=label, kind=kind):
                    name = f'exactset-first-{label}-{kind}'
                    data = self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    held, release = threading.Event(), threading.Event()
                    hold = self._hold_accepted_bodies(name, 2, held, release)
                    denied = []

                    def hook(handler):
                        start = self._range_start(handler)
                        if handler.path == f'/{name}/c/0/0/0' and release.is_set() and start is not None \
                                and handler.headers.get('If-Match'):
                            last = int(handler.headers['Range'].split('-')[1])
                            if last >= index_start or any(start <= 64 * c + 63 and last >= 64 * c for c in fill):
                                denied.append(handler.headers['Range'])
                                handler.send_error(403)
                                return True
                        return hold(handler)

                    self.server.request_hook = hook
                    try:
                        with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            self.assertTrue(held.wait(timeout=10))
                            self._fill_chunks_from_other_process(url, self.cache / name, kind, fill)
                            release.set()
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                        self.assertEqual(denied, [])
                    finally:
                        release.set()
                        self.server.request_hook = None

    def test_batched_read_handles_post_selection_publication_of_a_withheld_chunk(self):
        """A 49-chunk shard (four groups) pauses the first two exposed ranges; the first range is
        released so it selects its uncached withheld chunk `c1` before the shard changes, and the
        third group's range pauses deterministically as a barrier proving `c1` was selected.
        Another process then publishes `c1` alongside the deferred/last chunks. Because another
        exposed request still withholds an uncached chunk, the replaced case fails online and raises
        CacheMissError offline, and the compatible exact-set case returns exact voxels."""
        target = 48
        selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
        index_start = 64 * (target + 1)
        for replaced in (True, False):
            with self.subTest(replaced=replaced):
                name = f'post-select-pub-{"replaced" if replaced else "compatible"}'
                data = self._one_shard(name, target + 1)
                url = self.url + '/' + name
                held_two = threading.Event()
                held_third = threading.Event()
                release_first = threading.Event()
                release_rest = threading.Event()
                state = {'n': 0, 'paused': 0, 'first_chunk': None, 'denied': [], 'fill': ()}
                lock = threading.Lock()

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0' or not handler.headers.get('If-Match'):
                        return False
                    start = self._range_start(handler)
                    if start is None:
                        return False
                    last = int(handler.headers['Range'].split('-')[1])
                    with lock:
                        if release_rest.is_set() and not replaced:
                            if last >= index_start or any(
                                    start <= 64 * c + 63 and last >= 64 * c for c in state['fill']):
                                state['denied'].append(handler.headers['Range'])
                                handler.send_error(403)
                                return True
                            return False
                        idx = state['n']
                        if idx >= 3:
                            return False
                        state['n'] += 1
                        if idx == 0:
                            state['first_chunk'] = start // 64
                    raw = (self.root / name / 'c/0/0/0').read_bytes()
                    tag = '"' + hashlib.sha256(raw).hexdigest() + '"'
                    if handler.headers['If-Match'] != tag:
                        handler.send_error(412)
                        return True
                    body = raw[start:last + 1]
                    handler.send_response(206)
                    handler.send_header('ETag', tag)
                    handler.send_header('Content-Range', f'bytes {start}-{last}/{len(raw)}')
                    handler.send_header('Content-Length', str(len(body)))
                    handler.end_headers()
                    handler.wfile.write(body[:1])
                    handler.wfile.flush()
                    if idx in (0, 1):
                        with lock:
                            state['paused'] += 1
                            if state['paused'] == 2:
                                held_two.set()
                        (release_first if idx == 0 else release_rest).wait(timeout=20)
                    else:
                        held_third.set()
                        release_rest.wait(timeout=20)
                    handler.wfile.write(body[1:])
                    return True

                self.server.request_hook = hook
                try:
                    with self._open_cached(url, 'slab', self.cache / name, None, 1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held_two.wait(timeout=10))
                        release_first.set()
                        # Third exposed range starting proves range 0 finished produce and selected first_chunk.
                        self.assertTrue(held_third.wait(timeout=10))
                        c1 = state['first_chunk']
                        self.assertIsNotNone(c1)
                        fill = tuple(sorted({c1, 15, 31, 47, target}))
                        with lock:
                            state['fill'] = fill
                        if replaced:
                            self._one_shard(name, target + 1, offset=100)
                        self._fill_chunks_from_other_process(url, self.cache / name, 'slab', fill)
                        release_rest.set()
                        if replaced:
                            with self.assertRaisesRegex(RuntimeError, '412|changed'):
                                read.result(timeout=10)
                            reader.flush()
                            with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None,
                                                 read_mode='slab', offline=True, threads=1) as offline:
                                with self.assertRaises(CacheMissError):
                                    offline.read_many(selections)
                        else:
                            out = read.result(timeout=10)
                            for i, values in enumerate(out):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                            self.assertEqual(state['denied'], [])
                finally:
                    release_first.set()
                    release_rest.set()
                    self.server.request_hook = None

    def test_batched_read_handles_exhaustive_replacement_fill_without_skipping_online_check(self):
        """Exhaustive fill (OM6): another process replaces the shard and flushes all 33 chunks
        while both exposed ranges are paused, so every candidate slot is already cached. Even with
        no withheld chunk left to store, `checks[s].exposed` remains true and check_shard probes
        the shard index byte, so the batched read still fails online with HTTP 412."""
        target = 32
        selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
        name = 'exhaustive-replace-slab'
        self._one_shard(name, target + 1)
        url = self.url + '/' + name
        held, release = threading.Event(), threading.Event()
        self.server.request_hook = self._hold_accepted_bodies(name, 2, held, release)
        try:
            with self._open_cached(url, 'slab', self.cache / name, None, 1) as reader, \
                 ThreadPoolExecutor(max_workers=1) as pool:
                read = pool.submit(reader.read_many, selections)
                self.assertTrue(held.wait(timeout=10))
                self._one_shard(name, target + 1, offset=100)
                self._fill_chunks_from_other_process(url, self.cache / name, 'slab', range(target + 1))
                release.set()
                with self.assertRaisesRegex(RuntimeError, '412|changed'):
                    read.result(timeout=10)
        finally:
            release.set()
            self.server.request_hook = None

    def test_batched_read_keeps_failed_index_after_http_416_on_shard_check(self):
        """Retained-index HTTP 416 -> 412 retry (H416_D2): Shard 0 is warmed and demoted to
        retained by visiting Shard 1. Shard 0 is replaced with a genuinely smaller shard whose
        byte length is below chunk 16's Rev 1 offset, so check_shard receives HTTP 416. The shard
        is then replaced again with a full-size Rev 3 shard. Immediate same-reader retry must keep
        the failed Rev 1 index (zero index reads), fail with HTTP 412, and keep offline incomplete."""
        cx = 16  # 4x4x16 = 256 bytes/chunk so chunk 16 offset (4096) > shrunk total
        selections = [np.s_[:, :, cx * i:cx * i + cx] for i in range(33)]
        for kind in ('slab', 'mmap'):
            with self.subTest(kind=kind):
                name = f'h416-retained-retry-{kind}'
                full_r1 = np.empty((4, 4, 2 * 64 * cx), dtype=np.uint8)
                for i in range(34):
                    full_r1[:, :, cx * i:cx * i + cx] = i + 1
                full_r1[:, :, 64 * cx:65 * cx] = 1
                missing_r1 = [(0, 0, i) for i in range(34, 64)] + [(0, 0, i) for i in range(65, 128)]
                write_custom_shard_array(self.root / name, full_r1, (4, 4, cx), (4, 4, 64 * cx),
                                         missing_chunks=missing_r1)
                url = self.url + '/' + name
                held, release = threading.Event(), threading.Event()
                phase = {'retry': False, 'retry_reqs': []}

                def make_shrunk_r2():
                    arr2 = np.empty((4, 4, 2 * 64 * cx), dtype=np.uint8)
                    for i in (0, 15, 16, 31, 32):
                        arr2[:, :, cx * i:cx * i + cx] = i + 101
                    arr2[:, :, 64 * cx:65 * cx] = 1
                    present = {0, 15, 16, 31, 32, 64}
                    miss2 = [(0, 0, i) for i in range(128) if i not in present]
                    write_custom_shard_array(self.root / name, arr2, (4, 4, cx), (4, 4, 64 * cx),
                                             missing_chunks=miss2)

                def make_full_r3():
                    arr3 = np.empty((4, 4, 2 * 64 * cx), dtype=np.uint8)
                    for i in range(34):
                        arr3[:, :, cx * i:cx * i + cx] = i + 101
                    arr3[:, :, 64 * cx:65 * cx] = 1
                    write_custom_shard_array(self.root / name, arr3, (4, 4, cx), (4, 4, 64 * cx),
                                             missing_chunks=missing_r1)

                hold_state = {'started': 0, 'paused': 0, 'active': False}
                lock = threading.Lock()

                def hook(handler):
                    if handler.path != f'/{name}/c/0/0/0':
                        return False
                    rng = handler.headers.get('Range') or ''
                    im = handler.headers.get('If-Match')
                    if phase['retry']:
                        with lock:
                            phase['retry_reqs'].append((rng, im))
                    start = self._range_start(handler)
                    if start is not None and not phase['retry']:
                        raw = (self.root / name / 'c/0/0/0').read_bytes()
                        if start >= len(raw):
                            handler.send_response(416)
                            handler.send_header('Content-Range', f'bytes */{len(raw)}')
                            handler.send_header('Content-Length', '0')
                            handler.end_headers()
                            return True
                        if hold_state['active'] and im:
                            with lock:
                                do_hold = hold_state['started'] < 2
                                if do_hold:
                                    hold_state['started'] += 1
                            if do_hold:
                                tag = '"' + hashlib.sha256(raw).hexdigest() + '"'
                                if im != tag:
                                    handler.send_error(412)
                                    return True
                                first, last = rng.removeprefix('bytes=').split('-')
                                body = raw[int(first):int(last) + 1]
                                handler.send_response(206)
                                handler.send_header('ETag', tag)
                                handler.send_header('Content-Range', f'bytes {first}-{last}/{len(raw)}')
                                handler.send_header('Content-Length', str(len(body)))
                                handler.end_headers()
                                handler.wfile.write(body[:1])
                                handler.wfile.flush()
                                with lock:
                                    hold_state['paused'] += 1
                                    if hold_state['paused'] == 2:
                                        held.set()
                                release.wait(timeout=20)
                                handler.wfile.write(body[1:])
                                return True
                    return False

                self.server.request_hook = hook
                try:
                    with self._open_cached(url, kind, self.cache / name, None, 1) as reader, \
                         ThreadPoolExecutor(max_workers=1) as pool:
                        # 1) Warm Shard 0 (chunk 33 outside crop), then visit Shard 1 (demotes Shard 0 to retained).
                        self.assertEqual(int(reader[:, :, cx * 33:cx * 33 + cx].flat[0]), 34)
                        self.assertEqual(int(reader[:, :, 64 * cx:65 * cx].flat[0]), 1)
                        reader.flush()
                        hold_state['active'] = True
                        read = pool.submit(reader.read_many, selections)
                        self.assertTrue(held.wait(timeout=10))
                        make_shrunk_r2()
                        self._fill_chunks_from_other_process(url, self.cache / name, kind, (0, 15, 31, 32), chunk_x=cx)
                        release.set()
                        with self.assertRaisesRegex(RuntimeError, '412|416|changed'):
                            read.result(timeout=10)
                        reader.flush()
                        with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                             offline=True, threads=1) as offline:
                            with self.assertRaises(CacheMissError):
                                offline.read_many(selections)
                        make_full_r3()
                        phase['retry'] = True
                        with self.assertRaisesRegex(RuntimeError, '412|changed'):
                            reader.read_many(selections)
                        self.assertTrue(phase['retry_reqs'])
                        self.assertTrue(all(im and not r.startswith('bytes=-') for r, im in phase['retry_reqs']))
                        reader.flush()
                        with ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode=kind,
                                             offline=True, threads=1) as offline:
                            with self.assertRaises(CacheMissError):
                                offline.read_many(selections)
                finally:
                    release.set()
                    self.server.request_hook = None

    def test_batched_read_never_makes_another_reader_wait_for_a_held_group(self):
        """17 chunks of one shard on one worker: the payload ranges that start below the 17th
        chunk are held, and another reader sharing the cache then reads the 17th chunk. A
        per-chunk read requests that chunk on its own, so the other reader gets it while the
        held ranges wait. The batched read does too, whichever group settles first: the 17th
        chunk is never requested with, or claimed behind, a held range."""
        target = 16
        for kind in ('memory', 'slab', 'mmap'):
            for run in range(3):
                with self.subTest(kind=kind, run=run):
                    name = f'held-group-{kind}-{run}'
                    data = self._one_shard(name, target + 1)
                    url = self.url + '/' + name
                    held, release = threading.Event(), threading.Event()

                    def hook(handler):
                        start = self._range_start(handler)
                        if (handler.path == f'/{name}/c/0/0/0' and start is not None and start < 64 * target
                                and not release.is_set()):
                            held.set()
                            release.wait(timeout=20)
                        return False

                    self.server.request_hook = hook
                    memory = MemoryCache(64 << 20) if kind == 'memory' else None
                    chunk = np.s_[:, :, 4 * target:4 * target + 4]
                    selections = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(target + 1)]
                    other_read = ThreadPoolExecutor(max_workers=1)
                    try:
                        with self._open_cached(url, kind, self.cache / name, memory, 1) as reader, \
                             self._open_cached(url, kind, self.cache / name, memory, 2) as other, \
                             ThreadPoolExecutor(max_workers=1) as pool:
                            read = pool.submit(reader.read_many, selections)
                            self.assertTrue(held.wait(timeout=10))
                            answer = other_read.submit(lambda: other[chunk])
                            try:
                                value = answer.result(timeout=5)
                            finally:
                                release.set()
                                answer.exception(timeout=30)  # the other read ends before its reader closes
                            np.testing.assert_array_equal(value, data[chunk])
                            for i, values in enumerate(read.result(timeout=10)):
                                np.testing.assert_array_equal(values, data[:, :, 4 * i:4 * i + 4])
                    finally:
                        release.set()
                        other_read.shutdown(wait=True)
                        self.server.request_hook = None

    def test_batched_read_reports_activity_meter(self):
        """A batched read reports its network requests and disk hits to an ActivityMeter (#2849):
        the counters equal the reader's stats and no gauge stays active."""
        from vc_reader import _reader
        name = 'batched-activity'
        data = self._one_shard(name, 18)
        url = self.url + '/' + name
        meter = _reader.ActivityMeter()
        shard_requests, lock = [], threading.Lock()

        def record(handler):
            if handler.path == f'/{name}/c/0/0/0':
                with lock:
                    shard_requests.append(handler.headers.get('Range') or '')
            return False

        def open_metered():
            base = ZarrReader.open(url, cache_dir=self.cache / name, memory_cache=None, read_mode='slab', threads=2)
            settings, cache, options = dict(base._settings), base.memory_cache, base._options
            base.close()
            options.activity = meter
            return ZarrReader(settings, cache, opened=_reader.open_array(settings['location'], options))

        sels = [np.s_[:, :, 4 * i:4 * i + 4] for i in range(18)]
        self.server.request_hook = record
        try:
            with open_metered() as cold:
                np.testing.assert_array_equal(np.concatenate(cold.read_many(sels), axis=2), data)
                cold.flush()
                stats, snap = cold.stats(), meter.snapshot()
            with lock:
                cold_requests = list(shard_requests)
                del shard_requests[:]
            index_requests = [r for r in cold_requests if r.startswith('bytes=-')]
            payload_requests = [r for r in cold_requests if r.startswith('bytes=') and not r.startswith('bytes=-')]
            self.assertEqual(len(index_requests) + len(payload_requests), len(cold_requests))
            self.assertEqual(index_requests, ['bytes=-292'])
            self.assertEqual(stats['remote_fetches'], len(cold_requests))
            self.assertEqual(stats['remote_bytes'], 1444)
            # Normal: chunks 0-15 and 16-17. Deferred tail: chunks 0-14, 16-17, and chunk 15 (bytes=960-1023).
            self.assertIn(
                sorted(payload_requests, key=lambda r: tuple(int(v) for v in r.removeprefix('bytes=').split('-'))),
                (['bytes=0-1023', 'bytes=1024-1151'], ['bytes=0-959', 'bytes=960-1023', 'bytes=1024-1151']),
            )
            self.assertEqual((snap['network_active'], snap['disk_active']), (0, 0))
            self.assertEqual(snap['network_started'], stats['remote_fetches'])
            with open_metered() as warm:
                np.testing.assert_array_equal(np.concatenate(warm.read_many(sels), axis=2), data)
                warm_stats, warm_snap = warm.stats(), meter.snapshot()
            with lock:
                warm_requests = list(shard_requests)
            self.assertEqual(warm_requests, [])
            self.assertEqual(warm_stats['remote_fetches'], 0)
            self.assertEqual(warm_stats['disk_hits'], 18)
            self.assertEqual(warm_snap['network_started'], snap['network_started'])
            self.assertEqual(warm_snap['disk_completed'] - snap['disk_completed'], 18)
            self.assertEqual((warm_snap['network_active'], warm_snap['disk_active']), (0, 0))
        finally:
            self.server.request_hook = None

    def test_unlimited_and_budgeted_cache_dir_routing_preserved(self):
        """Opening an unlimited cache in A must not create an index or redirect [A, B] writes from B."""
        d1 = np.full((4, 4, 8), 11, dtype=np.uint8)
        d2 = np.empty((4, 4, 8), dtype=np.uint8)
        d2[:, :, :4] = 21
        d2[:, :, 4:] = 22
        write_custom_shard_array(self.root / 'route-a1', d1, (4, 4, 4), (4, 4, 8))
        write_custom_shard_array(self.root / 'route-a2', d2, (4, 4, 4), (4, 4, 8))
        u1 = self.url + '/route-a1'
        u2 = self.url + '/route-a2'

        # 1) Pre-existing decoded arrays in A and B (no SQLite index): reopening A with no byte
        #    limit must not create an index or redirect [A, B] writes away from B.
        cache_a = self.cache / 'route-unlim-A'
        cache_b = self.cache / 'route-unlim-B'
        with ZarrReader.open(u1, cache_dir=cache_a, memory_cache=None, threads=1) as r1:
            self.assertEqual(int(r1[0, 0, 0]), 11)
            r1.flush()
        with ZarrReader.open(u2, cache_dir=cache_b, memory_cache=None, threads=1) as r2:
            self.assertEqual(int(r2[0, 0, 0]), 21)
            r2.flush()
        for root_dir in (cache_a, cache_b):
            for idx_file in root_dir.glob('.vc_reader_cache.sqlite3*'):
                idx_file.unlink()
        self.assertFalse((cache_a / '.vc_reader_cache.sqlite3').exists())
        # Re-open pre-existing arr1 in A with no limit, then read arr2 via [A, B].
        with ZarrReader.open(u1, cache_dir=cache_a, memory_cache=None, threads=1) as r1:
            self.assertEqual(int(r1[0, 0, 0]), 11)
            r1.flush()
        self.assertFalse((cache_a / '.vc_reader_cache.sqlite3').exists())
        with ZarrReader.open(u2, cache_dir=[cache_a, cache_b], memory_cache=None, threads=1) as r2:
            self.assertEqual(int(r2[0, 0, 0]), 21)
            self.assertEqual(int(r2[0, 0, 4]), 22)
            r2.flush()
        # Offline reread from B alone must succeed for both chunks with zero HTTP traffic.
        before = dict(self.counts)
        with ZarrReader.open(u2, cache_dir=cache_b, offline=True, memory_cache=None, threads=1) as ro:
            self.assertEqual(int(ro[0, 0, 0]), 21)
            self.assertEqual(int(ro[0, 0, 4]), 22)
        self.assertEqual(before, self.counts)

        # 2) Explicit and persisted disk limits retain routing to budgeted directory A.
        for persisted in (False, True):
            with self.subTest(persisted=persisted):
                ca = self.cache / f'route-lim-{int(persisted)}-A'
                cb = self.cache / f'route-lim-{int(persisted)}-B'
                with ZarrReader.open(u1, cache_dir=ca, cache_max_bytes=(1 << 20) if persisted else None,
                                     memory_cache=None, threads=1) as r1:
                    self.assertEqual(int(r1[0, 0, 0]), 11)
                    r1.flush()
                with ZarrReader.open(u2, cache_dir=cb, memory_cache=None, threads=1) as r2:
                    self.assertEqual(int(r2[0, 0, 0]), 21)
                    r2.flush()
                if not persisted:
                    for idx_file in ca.glob('.vc_reader_cache.sqlite3*'):
                        idx_file.unlink()
                for idx_file in cb.glob('.vc_reader_cache.sqlite3*'):
                    idx_file.unlink()
                with ZarrReader.open(u2, cache_dir=[ca, cb],
                                     cache_max_bytes=None if persisted else (1 << 20),
                                     memory_cache=None, threads=1) as r2:
                    self.assertEqual(int(r2[0, 0, 0]), 21)
                    self.assertEqual(int(r2[0, 0, 4]), 22)
                    r2.flush()
                # Chunk (0, 0, 1) was routed to A. u2's documents are kept in B, where u2 was first
                # read, so the offline reader takes both directories; B never held the chunk.
                from vc_reader.reader.disk_cache import decoded_cache_path
                self.assertFalse((Path(decoded_cache_path(cb, u2)) / '0/0/1').exists())
                self.assertTrue((Path(decoded_cache_path(ca, u2)) / '0/0/1').exists())
                before = dict(self.counts)
                with ZarrReader.open(u2, cache_dir=[ca, cb], offline=True, memory_cache=None, threads=1) as ro:
                    self.assertEqual(int(ro[0, 0, 4]), 22)
                self.assertEqual(before, self.counts)


if __name__ == '__main__':
    unittest.main()
