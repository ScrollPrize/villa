"""Persistent detector range and strip reuse, including separate processes with no server."""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import vc_tomography as vt
from vc_tomography import bliss
from helpers import s3_server
from test_remote import _frames
from test_scan import _write_scan

h5py = pytest.importorskip("h5py")
DATASET = "/entry_0000/instrument/det3/data"


@pytest.fixture(autouse=True)
def restore_cache():
    previous = vt.projection_cache()
    vt.set_projection_cache(None)
    yield
    vt.set_projection_cache(previous)


def activate(root, **kwargs):
    cache = vt.ProjectionCache(str(root), min_free_bytes=0, **kwargs)
    vt.set_projection_cache(cache)
    assert vt.projection_cache() is cache
    return cache


def read(url, frames, starts, n):
    reader = vt.RawReader([str(url)], DATASET, 96, 128)
    reader.keep_whole([0])  # A plan should never create a second copy of cached HTTP files.
    return reader.read_rows(np.zeros(len(frames), np.int32), np.int32(frames), np.int32(starts), n, 2)


def test_only_missing_bytes_and_offline_replay(tmp_path):
    root = tmp_path / "shared"
    a = _frames(tmp_path / "bucket/scan/x.h5", 40, 132)
    server = s3_server(tmp_path / "bucket")
    with server as url:
        url += "/scan/x.h5"
        cache = activate(root)
        np.testing.assert_array_equal(read(url, [28, 28], [30, 40], 18), [a[28, 30:48], a[28, 40:58]])
        before = cache.stats()
        count = len(server.requests)
        # A wider window overlaps a saved run. Each end needs just five new rows.
        np.testing.assert_array_equal(read(url, [28], [25], 38), [a[28, 25:63]])
        sizes = [int(end) - int(start) + 1 for _, h in server.requests[count:]
                 for start, end in [h.removeprefix("bytes=").split("-")]]
        assert sizes == [5 * 128 * 2] * 2
        assert cache.stats()["stored_bytes"] - before["stored_bytes"] == 10 * 128 * 2
        count = len(server.requests)
        cache = activate(root)
        np.testing.assert_array_equal(read(url, [28], [25], 38), [a[28, 25:63]])
        assert len(server.requests) == count and not cache.stats()["written_bytes"]
    before = vt.remote_counts()
    cache = activate(root, offline=True)
    np.testing.assert_array_equal(read(url, [28], [25], 38), [a[28, 25:63]])
    with pytest.raises(RuntimeError, match="projection cache miss.*missing bytes"):
        read(url, [28], [24], 40)
    assert vt.remote_counts() == before and cache.stats()["hit_bytes"] >= 38 * 128 * 2


def test_replacement_does_not_mix_or_reuse_pixels(tmp_path):
    path = tmp_path / "bucket/scan/x.h5"
    a = _frames(path, 40, 3222)
    cache = activate(tmp_path / "cache")
    with s3_server(tmp_path / "bucket") as url:
        url += "/scan/x.h5"
        np.testing.assert_array_equal(read(url, [23], [4], 5), [a[23, 4:9]])
        previous = cache.stats()["stored_bytes"]
        original = path.stat()
        with h5py.File(path, "r+") as h:
            h[DATASET][23, :, :] = 123
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))
        with pytest.raises(RuntimeError, match="changed between range reads"):
            read(url, [23], [4], 15)
        assert cache.stats()["stored_bytes"] == previous
        activate(tmp_path / "cache")
        assert np.all(read(url, [23], [4], 15) == 123)
    activate(tmp_path / "cache", offline=True)
    assert np.all(read(url, [23], [4], 15) == 123)


def test_each_cache_gets_its_own_hdf5_metadata(tmp_path):
    a = _frames(tmp_path / "bucket/scan/det.h5", 40, 32)
    with s3_server(tmp_path / "bucket") as url:
        url += "/scan/det.h5"
        sizes = []
        for directory in ("first", "second"):
            cache = activate(tmp_path / directory)
            np.testing.assert_array_equal(read(url, [27], [8], 40), [a[27, 8:48]])
            sizes.append(cache.stats()["stored_bytes"])
        assert sizes[0] == sizes[1] > a[27, 8:48].nbytes


def test_simultaneous_readers_across_processes(tmp_path):
    a = _frames(tmp_path / "bucket/scan/x.h5", 40, 7741)
    server = s3_server(tmp_path / "bucket", delay=0.02)
    code = """
import sys, hashlib, numpy as np
import vc_tomography as v
r = v.RawReader([sys.argv[1]], sys.argv[2], 96, 128)
out = r.read_rows(np.int32([0]), np.int32([19]), np.int32([12]), 30, 1)
print(hashlib.sha256(out).hexdigest())
"""
    env = dict(os.environ, VC_TOMOGRAPHY_PROJECTION_CACHE=str(tmp_path / "shared"),
               VC_TOMOGRAPHY_CACHE_MIN_FREE_BYTES="0", VC_TOMOGRAPHY_CACHE_OFFLINE="0")
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    expected = hashlib.sha256(a[19, 12:42]).hexdigest()
    with server as url:
        cmd = [sys.executable, "-c", code, url + "/scan/x.h5", DATASET]
        readers = [subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) for _ in range(3)]
        for child in readers:
            result, _ = child.communicate(timeout=45)
            assert child.returncode == 0 and result.strip() == expected
        ranges = [h for _, h in server.requests]
        assert len(ranges) >= 2 and len(set(ranges)) == len(ranges)
    env["VC_TOMOGRAPHY_CACHE_OFFLINE"] = "1"
    assert subprocess.check_output(cmd, env=env, text=True, timeout=30).strip() == expected


def test_cached_scan_discovery_and_master_files(tmp_path):
    _write_scan(tmp_path / "bucket/acq", "sample_HA")
    activate(tmp_path / "shared")
    with s3_server(tmp_path / "bucket", page=1) as server:
        url = server + "/acq"
        original, = bliss.discover_scans(url)
        original.check_files()
    activate(tmp_path / "shared", offline=True)
    other, = bliss.discover_scans(url)
    other.check_files()
    assert original.master == other.master
    np.testing.assert_array_equal(other.angles_deg, original.angles_deg)
    np.testing.assert_array_equal(other.z_translation_m, original.z_translation_m)


@pytest.mark.skipif(not vt._core.htj2k_float_frames_supported(), reason="VC_TOMOGRAPHY_OPENJPH=OFF")
def test_cold_compressed_chunks_replay_at_another_resolution(tmp_path):
    from test_htj2k_reader import COLS, DATA, ROWS, _chunk, _write

    path = tmp_path / "bucket/scan/encoded.h5"
    path.parent.mkdir(parents=True)
    _write(path, _chunk((DATA / "signed32_53.j2k").read_bytes()), frames=3)
    fi, fr = np.int32([0, 0]), np.int32([2, 0])

    def frames(url, reduce):
        return vt.RawReader([str(url)], "data", ROWS, COLS, reduce=reduce, dtype="float32").read_frames(fi, fr, 2)

    activate(tmp_path / "cache")
    with s3_server(tmp_path / "bucket") as url:
        url += "/scan/encoded.h5"
        np.testing.assert_array_equal(frames(url, 0), frames(path, 0))
    cache = activate(tmp_path / "cache", offline=True)
    np.testing.assert_array_equal(frames(url, 2), frames(path, 2))
    assert cache.stats()["hit_bytes"] and not cache.stats()["fetched_bytes"]


def test_mounted_prefix_does_not_inherit_older_live_files(tmp_path):
    bucket = tmp_path / "bucket"
    _frames(bucket / "scan/other.h5", 30, 5)
    source = tmp_path / "mirror/det.h5"
    _frames(source, 40, 31)
    (source.parent / "_ranges.log").write_text(f"scan/det.h5\t0\t{source.stat().st_size}\n")
    root = tmp_path / "cache"
    cache = activate(root)
    with s3_server(bucket) as url:
        assert read(url + "/scan/other.h5", [21], [5], 4).any()
        cache.index_mirror(url + "/scan", str(source.parent))
        activate(root)
        with pytest.raises((ValueError, RuntimeError), match="no such remote file"):
            read(url + "/scan/other.h5", [21], [5], 4)
        assert read(url + "/scan/det.h5", [21], [5], 4).any()


@pytest.mark.parametrize("offline", [True, False])
def test_mount_legacy_mirror_and_reject_unlogged_bytes(tmp_path, offline):
    # The file actually contains the missing bytes. The range log alone authorizes a read.
    path = tmp_path / "mirror/chunks/x.h5"
    a = _frames(path, 40, 257)
    with h5py.File(path) as f:
        offset = f[DATASET].id.get_chunk_info_by_coord((21, 0, 0)).byte_offset
    log = tmp_path / "mirror/_ranges.log"
    key = "sample/chunks/x.h5"
    spans = [(offset + 2048, offset + 4096), (0, 65536), (offset, offset + 3000)]
    log.write_text("".join(f"{key}\t{lo}\t{hi}\n" for lo, hi in spans))
    cache = activate(tmp_path / "cache", offline=offline)
    before = path.stat()
    for prefix in ("s3://sample-bucket/sample/", "http://127.0.0.1:1/sample/"):
        assert cache.index_mirror(prefix, str(tmp_path / "mirror")) == 1
    assert cache.stats()["indexed_files"] == 1
    assert cache.stats()["indexed_bytes"] == 65536 + 4096
    for url in ("s3://sample-bucket/" + key, "http://127.0.0.1:1/" + key, path):
        np.testing.assert_array_equal(read(url, [21], [0], 16), [a[21, :16]])
        with pytest.raises(RuntimeError, match="missing bytes"):
            read(url, [21], [0], 17)
    assert not cache.stats()["stored_bytes"] and not cache.stats()["fetched_bytes"]
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    with pytest.raises(RuntimeError, match="backing file changed"):
        read(path, [21], [0], 16)


def test_refresh_extended_mirror_counts_only_current_ranges(tmp_path):
    directory = tmp_path / "mirror"
    directory.mkdir()
    file = directory / "detector"
    log = directory / "_ranges.log"
    cache = activate(tmp_path / "shared", offline=True)
    for size in (4, 8, 8):
        file.write_bytes(bytes(range(size)))
        log.write_text(f"scan/detector\t0\t{size}\n")
        for prefix in ("s3://bucket/scan", "https://other/scan"):
            cache.index_mirror(prefix, str(directory))
        stats = cache.stats()
        assert stats["indexed_files"] == 1 and stats["indexed_bytes"] == size
        assert stats["stored_bytes"] == 0


@pytest.mark.parametrize("record", ["z\t0\t30", "../z\t0\t2", "z\t-1\t1", "z\t2\t1", "z\t0\t1\textra"])
def test_invalid_mirror_is_atomic(tmp_path, record):
    cache = activate(tmp_path / "cache", offline=True)
    (tmp_path / "a").write_bytes(b"abc")
    (tmp_path / "z").write_bytes(b"abc")
    log = tmp_path / "_ranges.log"
    log.write_text("data/a\t0\t2\ndata/" + record + "\n")
    with pytest.raises(ValueError):
        cache.index_mirror("s3://bucket/data", str(tmp_path))
    assert not cache.stats()["indexed_files"]
    log.write_text("data/a\t0\t2")
    with pytest.raises(ValueError, match="incomplete"):
        cache.index_mirror("s3://bucket/data", str(tmp_path))


def test_processed_strips_overlap_and_conflicts(tmp_path):
    cache = activate(tmp_path / "cache")
    f, r = np.int64([264, 265, 31]), np.int32([4, 18, 4])
    key = "acquisition/tile2/stretch2/flat-v3"
    a = np.arange(3 * 14 * 11, dtype="f").reshape(3, 14, 11)
    # Non-canonical NaN payloads and signed zero survive bit-for-bit.
    a.view(np.uint32)[0, 6, :2] = [0x7fc01234, 0x80000000]
    file = tmp_path / "partial.npy"
    np.save(file, a[:, 3:10])
    cache.index_npy(key, f, r + 3, str(file))
    assert cache.row_keys() == [(key, 11)]
    assert cache.stats()["indexed_bytes"] == a.nbytes // 2
    assert not cache.contains_rows(key, f, r, 14, 11).any()
    assert not cache.contains_rows(key + "-2", f, r + 4, 1, 11).any()
    assert not cache.contains_rows(key, f, r + 4, 1, 12).any()
    bad = a.copy()
    bad[2, 3, 0] = -5
    with pytest.raises(ValueError, match="conflicting values"):
        cache.store_rows(key, f, r, bad)
    assert cache.stats()["stored_bytes"] == 0
    assert not cache.contains_rows(key, f, r, 1, 11).any()
    assert cache.store_rows(key, f, r, a)
    assert cache.store_rows(key, f, r, a)
    assert cache.stats()["stored_bytes"] == a.nbytes // 2
    assert cache.stats()["written_bytes"] == a.nbytes // 2
    cache = activate(tmp_path / "cache", offline=True)
    order = [1, 2, 0, 0]
    result = cache.read_rows(key, f[order], r[order] + 2, 10, 11)
    np.testing.assert_array_equal(result.view(np.uint32), a[order, 2:12].view(np.uint32))
    assert cache.contains_rows(key, f, np.int32([4, 17, 5]), 12, 11).tolist() == [True, False, True]
    with pytest.raises(RuntimeError, match="cache miss"):
        cache.read_rows(key, f, r, 15, 11)
    # An indexed array that was replaced is never trusted again.
    other = tmp_path / "other.npy"
    np.save(other, a[:, 3:10])
    other.replace(file)
    with pytest.raises(RuntimeError, match="backing file changed"):
        cache.read_rows(key, f, r, 14, 11)


def test_processed_rows_read_through(tmp_path):
    cache = activate(tmp_path / "shared", offline=True)
    f, r = np.int64([120, 320, 450]), np.int32([71, 10, 80])
    a = np.arange(60, dtype="f").reshape(3, 4, 5)
    key = "tile1:darks-v3:line-integrals"
    assert cache.store_rows(key, f[:1], r[:1], a[:1])
    assert cache.store_rows(key, f[1:2], r[1:2] + 1, a[1:2, 1:3].copy())
    calls = []

    def compute(frames, starts):
        assert cache.row_keys() == [(key, 5)]  # no database lock held during callbacks
        calls.append((frames.tolist(), starts.tolist()))
        return a[np.searchsorted(f, frames)]

    order = [2, 0, 1]
    args = key, f[order], r[order], 4, 5, compute
    for _ in range(2):
        np.testing.assert_array_equal(cache.get_or_compute_rows(*args), a[order])
    assert calls == [([450, 320], [80, 10])]
    assert cache.stats()["stored_bytes"] == a.nbytes
    with pytest.raises(ValueError, match="compute must return"):
        cache.get_or_compute_rows("bad", f, r, 4, 5, lambda *_: a.astype("d"))
    with pytest.raises(ZeroDivisionError):
        cache.get_or_compute_rows("bad", f, r, 4, 5, lambda *_: 1 / 0)
    assert cache.row_keys() == [(key, 5)]
    limited = activate(tmp_path / "limited", max_bytes=0)
    np.testing.assert_array_equal(limited.get_or_compute_rows(*args), a[order])
    assert limited.stats()["bypassed_bytes"] == a.nbytes and not limited.stats()["stored_bytes"]


def test_row_parameters_and_large_blob_split(tmp_path):
    cache = activate(tmp_path / "cache")
    frame, row = np.int64([1]), np.int32([100])
    x = np.arange(517 * 4097, dtype="f").reshape(1, 517, 4097)
    assert cache.store_rows("key", frame, row, x)
    np.testing.assert_array_equal(cache.read_rows("key", frame, row + 500, 17, 4097), x[:, 500:])
    with pytest.raises(TypeError):
        cache.store_rows("key", frame, row, x.astype("d"))
    with pytest.raises(ValueError):
        cache.read_rows("key", frame, row, -1, 2)
    with pytest.raises(ValueError):
        cache.read_rows("key", frame, row, 2**31 - 1, 2**31 - 1)
    with pytest.raises(ValueError):
        cache.store_rows("", frame, row, x)
    with pytest.raises(ValueError):
        cache.contains_rows("key", frame, -row, 1, 1)
    with pytest.raises(ValueError):
        cache.contains_rows("key", frame, row[:0], 1, 1)
    wrong_size = tmp_path / "short.bin"
    wrong_size.write_bytes(b"short")
    with pytest.raises(ValueError):
        cache.index_rows("key", frame, row, 1, 2, str(wrong_size))
    for dtype, order in (("d", "C"), ("f", "F")):
        filename = str(tmp_path / "other.npy")
        np.save(filename, np.zeros((1, 3, 2), dtype=dtype, order=order))
        with pytest.raises(ValueError):
            cache.index_npy("other", frame, row, filename)


def test_offline_read_only_directory(tmp_path):
    root = tmp_path / "cache"
    f, r = np.int64([3]), np.int32([40])
    values = np.arange(24, dtype="f").reshape(1, 6, 4)
    cache = activate(root)
    assert cache.store_rows("original", f, r, values)
    vt.set_projection_cache(None)
    del cache
    root.chmod(0o500)
    try:
        if os.access(root, os.W_OK):
            pytest.skip("test user can write to read-only directories")
        cache = activate(root, offline=True)
        assert cache.read_only
        np.testing.assert_array_equal(cache.read_rows("original", f, r, 6, 4), values)
        assert not cache.store_rows("more", f, r, values)
        assert cache.stats()["stored_bytes"] == values.nbytes
        with pytest.raises(RuntimeError, match="read-only"):
            cache.index_mirror("s3://bucket/data", str(root))
    finally:
        root.chmod(0o700)


@pytest.mark.parametrize("limit", ["space", "budget"])
def test_budget_bypasses_without_evicting(tmp_path, limit):
    root = tmp_path / "cache"
    f, r = np.int64([3]), np.int32([40])
    a = np.ones((1, 1, 4), "f")
    cache = activate(root, max_bytes=a.nbytes)
    assert cache.store_rows("keep", f, r, a)
    if limit == "space":
        cache = vt.ProjectionCache(str(root), min_free_bytes=2**63)
        vt.set_projection_cache(cache)
    assert not cache.store_rows("more", f, r, a)
    assert not cache.contains_rows("more", f, r, 1, 4).any()
    frames = _frames(tmp_path / "bucket/scan/x.h5", 32, 49)
    with s3_server(tmp_path / "bucket") as url:
        np.testing.assert_array_equal(read(url + "/scan/x.h5", [13], [7], 5), [frames[13, 7:12]])
    stats = cache.stats()
    assert stats["bypassed_bytes"] >= a.nbytes + 5 * 128 * 2
    assert stats["stored_bytes"] == a.nbytes
    np.testing.assert_array_equal(cache.read_rows("keep", f, r, 1, 4), a)
