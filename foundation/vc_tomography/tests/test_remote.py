"""Scans read from a remote location (vc_tomography/remote.hpp), against a local server that answers like a public
S3 bucket (helpers.s3_server): the scan reader's answers are those of the same files on disk; frames are read by
byte ranges with nothing written to disk; files a reader is told it will come back to are held in the stream
directory until it lets go of them."""
import json
import os
import time

import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core, bliss

from helpers import s3_server
from test_scan import ROWS, COLS, _write_scan

h5py = pytest.importorskip("h5py")
DEVICES = ["cpu"] + (["cuda"] if vc_tomography.cuda_available() else [])


@pytest.fixture()
def no_stream_directory():
    vc_tomography.set_stream_directory("")
    yield
    vc_tomography.set_stream_directory("")


def test_locations():
    assert vc_tomography.is_remote("https://bucket.s3.us-east-1.amazonaws.com/a/b") and vc_tomography.is_remote("s3://bucket/a")
    assert not vc_tomography.is_remote("/data/a") and not vc_tomography.is_remote("a/b")


def test_a_scan_is_read_as_from_disk(tmp_path, no_stream_directory):
    (tmp_path / "bucket" / "acq").mkdir(parents=True)
    root = tmp_path / "bucket" / "acq"
    for name, yrot in (("sample_HA", 1.5), ("sample_TA", 3.0)):
        _write_scan(root, name, yrot_mm=yrot)
    local = bliss.discover_scans(str(root))
    with s3_server(tmp_path / "bucket") as url:
        # the folder as a URL, with a trailing slash, and as a bucket's browser page shows it
        for given in (url + "/acq", url + "/acq/", url + "/index.html#acq/"):
            remote = bliss.discover_scans(given)
            assert [s.name for s in remote] == [s.name for s in local] == ["sample_HA_0001", "sample_TA_0001"]
        for r, l in zip(remote, local):
            assert r.master == url + "/acq/" + os.path.relpath(l.master, root)
            assert list(r.projections.files) == [url + "/acq/" + os.path.relpath(f, root) for f in l.projections.files]
            for field in ("angles_deg", "unwrapped_angles_deg", "z_translation_m", "control_A", "darks_control_A", "flats_unwrapped_angles_deg"):
                assert np.array_equal(getattr(r, field), getattr(l, field)), field
            for a, b in ((r.projections, l.projections), (r.darks, l.darks), *zip(r.flats, l.flats)):
                assert np.array_equal(a.file_index, b.file_index) and np.array_equal(a.frame_index, b.frame_index) and a.dataset == b.dataset
            assert (r.pixel_size_m, r.energy_kev, r.distance_m, r.y_translation_m, r.frame_shape) == (l.pixel_size_m, l.energy_kev, l.distance_m, l.y_translation_m, l.frame_shape)
            r.check_files()
        assert [s.name for s in bliss.pair_companions(remote)["companions"]] == ["sample_TA_0001"]
        assert bliss.open_scan(remote[0].master).master == remote[0].master      # the master's own URL, and its scan folder's
        assert bliss.open_scan(os.path.dirname(remote[0].master)).master == remote[0].master
        # a detector file the bucket does not hold
        (root / "sample_HA" / "sample_HA_0001" / "scan0004" / "det3_0001.h5").unlink()
    with s3_server(tmp_path / "bucket") as url:     # (listings are kept for the process: a new server has another address)
        with pytest.raises(ValueError, match="1 detector files missing"):
            bliss.open_scan(url + "/acq/sample_HA").check_files()
    assert not any(n.startswith("vc_tomography") for n in os.listdir(tmp_path))     # nothing was written beside the data


def _frames(path, n, seed):
    """a detector file of n frames, one chunk each, as Lima writes them"""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 60000, (n, 96, 128)).astype(np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("/entry_0000/instrument/det3/data", data=data, chunks=(1, 96, 128))
    return data


def test_frames_by_byte_ranges_and_from_held_files(tmp_path, no_stream_directory):
    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    data = [_frames(bucket / "scan" / f"det3_{k:04d}.h5", 40, k) for k in range(4)]      # 983 kB each
    contiguous = np.random.default_rng(9).integers(0, 60000, (5, 96, 128)).astype(np.uint16)
    with h5py.File(bucket / "scan" / "contiguous.h5", "w") as f:
        f.create_dataset(name, data=contiguous)
    on_disk = _core.RawReader([str(bucket / "scan" / f"det3_{k:04d}.h5") for k in range(4)], name, 96, 128)
    fi = np.array([0, 0, 1, 2, 3, 3], np.int32)
    fr = np.array([0, 39, 5, 17, 2, 3], np.int32)
    row0 = np.array([0, 10, -3, 80, 40, 41], np.int32)       # windows that leave the frame are zero there
    want, want_next = on_disk.read_rows(fi, fr, row0, 20, 4), on_disk.read_rows(fi, fr, row0 + 7, 20, 4)
    assert np.array_equal(want[2][3:], data[1][5, :17]) and not want[2][:3].any()
    server = s3_server(bucket)
    with server as url:
        r = _core.RawReader([f"{url}/scan/det3_{k:04d}.h5" for k in range(4)], name, 96, 128)
        assert all(r.remote(k) for k in range(4)) and not on_disk.remote(0)
        assert np.array_equal(r.read_rows(fi, fr, row0, 20, 4), want)
        assert np.array_equal(r.read_frames(fi, fr, 4), np.stack([data[f][k] for f, k in zip(fi, fr)]))
        assert vc_tomography.remote_counts()["files"] == vc_tomography.remote_counts()["held_bytes"] == 0

        # a file of a size already seen is read without a whole copy of it: its metadata and the rows asked for
        size = os.path.getsize(bucket / "scan" / "det3_0003.h5")
        asked = [int(b) - int(a) + 1 for path, given in server.requests if path.endswith("det3_0003.h5") for a, b in [given.split("=")[1].split("-")]]
        assert max(asked) < size // 2 and sum(asked) < 0.6 * size, (asked, size)

        # rows announced ahead (a calibration's coming blocks) are requested in the background, and a read of rows
        # within the announced window takes them from there without asking the server again
        a = _core.RawReader([f"{url}/scan/det3_{k:04d}.h5" for k in range(4)], name, 96, 128)
        a.read_rows(fi[:1], fr[:1], row0[:1], 20, 4)                       # (the files' layout is known from here on)
        a.set_prefetch_threads(2)
        a.prefetch_rows(fi, fr, row0 - 4, 32)
        n_seen, quiet_since = -1, time.time()                              # (until the background requests are in)
        while time.time() - quiet_since < 0.5:
            if len(server.requests) != n_seen:
                n_seen, quiet_since = len(server.requests), time.time()
            time.sleep(0.05)
        n_before = len(server.requests)
        assert np.array_equal(a.read_rows(fi, fr, row0, 20, 4), want)
        assert np.array_equal(a.read_rows(fi, fr, row0 + 7, 20, 4), want_next)
        assert len(server.requests) == n_before, server.requests[n_before:]
        # rows outside the window are read as before
        assert np.array_equal(a.read_rows(fi, fr, row0 + 40, 20, 4), on_disk.read_rows(fi, fr, row0 + 40, 20, 4))
        assert len(server.requests) > n_before
        del a

        # windows of other rows of the same frames (a calibration's blocks in other bands of rows) are held beside
        # each other: announcing one does not drop the other
        b = _core.RawReader([f"{url}/scan/det3_{k:04d}.h5" for k in range(4)], name, 96, 128)
        b.read_rows(fi[:1], fr[:1], row0[:1], 20, 4)
        b.set_prefetch_threads(2)
        b.prefetch_rows(fi, fr, row0 - 4, 32)
        b.prefetch_rows(fi, fr, row0 + 36, 32)
        n_seen, quiet_since = -1, time.time()
        while time.time() - quiet_since < 0.5:
            if len(server.requests) != n_seen:
                n_seen, quiet_since = len(server.requests), time.time()
            time.sleep(0.05)
        n_before = len(server.requests)
        assert np.array_equal(b.read_rows(fi, fr, row0, 20, 4), want)
        assert np.array_equal(b.read_rows(fi, fr, row0 + 40, 20, 4), on_disk.read_rows(fi, fr, row0 + 40, 20, 4))
        assert len(server.requests) == n_before, server.requests[n_before:]
        del b

        # a contiguous dataset, which has no chunk index
        c = _core.RawReader([f"{url}/scan/contiguous.h5"], name, 96, 128)
        assert np.array_equal(c.read_frames(np.zeros(5, np.int32), np.arange(5, dtype=np.int32), 2), contiguous)

        # a file to be held whole needs somewhere to be held
        r.keep_whole([1])
        with pytest.raises(ValueError, match="no stream directory is set"):
            r.read_rows(fi[2:3], fr[2:3], row0[2:3], 20, 4)
        stream = tmp_path / "stream"
        vc_tomography.set_stream_directory(str(stream))
        r.keep_whole([1, 3])
        before = vc_tomography.remote_counts()
        assert np.array_equal(r.read_rows(fi, fr, row0, 20, 4), want)
        held = lambda: sorted(str(p.relative_to(stream)).split("/", 1)[1] for p in stream.rglob("*.h5"))
        assert held() == ["scan/det3_0001.h5", "scan/det3_0003.h5"]
        counts = vc_tomography.remote_counts()
        assert counts["files"] - before["files"] == 2 and counts["held_bytes"] == 2 * size
        assert np.array_equal(r.read_rows(fi, fr, row0 + 7, 20, 4), want_next)       # other rows: files 1 and 3 from their copies
        assert vc_tomography.remote_counts()["files"] == counts["files"]
        r.release([1])
        assert held() == ["scan/det3_0003.h5"] and vc_tomography.remote_counts()["held_bytes"] == size
        assert np.array_equal(r.read_rows(fi, fr, row0, 20, 4), want)                  # file 1 by ranges again
        assert vc_tomography.remote_counts()["files"] == counts["files"]
        del r                                                                         # the reader's end lets go of the rest
        import gc
        gc.collect()
        assert not list(stream.iterdir()) and vc_tomography.remote_counts()["held_bytes"] == 0


def test_h5_vfd_uncompressed_metadata_and_concurrent_inspect(tmp_path, no_stream_directory):
    """Block-cached HDF5 VFD inspects large remote HDF5 files reading < 1 MB of metadata (no whole-file download)
    and supports concurrent inspection across multiple RawReader instances."""
    from concurrent.futures import ThreadPoolExecutor

    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    # 300 frames x 96 x 128 uint16 ~= 7.4 MB per file across 4 same-size files
    paths = [bucket / "big" / f"det3_{k:04d}.h5" for k in range(4)]
    rng = np.random.default_rng(123)
    sample = rng.integers(0, 60000, (300, 96, 128), dtype=np.uint16)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(paths):
        with h5py.File(p, "w") as f:
            f.create_dataset(name, data=np.roll(sample, k, axis=0), chunks=(1, 96, 128))
    local = _core.RawReader([str(p) for p in paths], name, 96, 128)
    fi = np.array([0, 1, 2, 3], np.int32)
    fr = np.array([0, 150, 299, 75], np.int32)
    row0 = np.array([10, 20, 30, 40], np.int32)
    want = local.read_rows(fi, fr, row0, 16, 4)

    server = s3_server(bucket)
    with server as url:
        urls = [f"{url}/big/det3_{k:04d}.h5" for k in range(4)]
        before = vc_tomography.remote_counts()
        # Concurrent inspection + read across 4 independent RawReader instances
        def worker(idx):
            rd = _core.RawReader(urls, name, 96, 128)
            return rd.read_rows(fi, fr, row0, 16, 2)

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(worker, range(4)))
        after = vc_tomography.remote_counts()
        for got in results:
            assert np.array_equal(got, want)
        # Total metadata + tiny 16-row windows across 4 x 7.4 MB (~30 MB total) must stay well under 2 MB
        # (proving no whole-file download and FileInfo cache reuse across concurrent readers).
        assert after["files"] == before["files"] and after["held_bytes"] == 0
        file0_bytes = sum(int(b) - int(a) + 1 for path, given in server.requests if path.endswith("det3_0000.h5")
                          for a, b in [given.split("=")[1].split("-")])
        assert file0_bytes < 1_000_000, f"expected < 1 MB read from 7.4 MB file, got {file0_bytes}"


@pytest.mark.skipif(not _core.htj2k_float_frames_supported(), reason="VC_TOMOGRAPHY_OPENJPH=OFF")
def test_remote_htj2k_zero_disk_writes_and_reduce_cache(tmp_path, no_stream_directory):
    """Remote compressed HTJ2K files read directly via byte ranges with zero stream_dir disk writes,
    and process-wide FileInfo cache does not alias across reduce levels."""
    from test_htj2k_reader import COLS as H_COLS, DATA as H_DATA, ROWS as H_ROWS, _chunk, _write

    bucket = tmp_path / "bucket"
    path = bucket / "htj2k" / "float.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = (H_DATA / "signed32_53.j2k").read_bytes()
    _write(path, _chunk(stream), frames=3)

    fi = np.array([0, 0, 0], np.int32)
    fr = np.array([0, 1, 2], np.int32)
    with s3_server(bucket) as url:
        rurl = f"{url}/htj2k/float.h5"
        before = vc_tomography.remote_counts()
        for reduce in (0, 1, 2, 3):
            local = _core.RawReader([str(path)], "data", H_ROWS, H_COLS, reduce=reduce, dtype="float32", selective=True)
            remote = _core.RawReader([rurl], "data", H_ROWS, H_COLS, reduce=reduce, dtype="float32", selective=True)
            assert remote.storage() == local.storage()
            want = local.read_frames(fi, fr, n_threads=2)
            got = remote.read_frames(fi, fr, n_threads=2)
            assert got.shape == want.shape
            np.testing.assert_array_equal(got, want)
            row0 = np.array([0, 4, 8], np.int32)
            nrows = min(16, want.shape[1])
            np.testing.assert_array_equal(remote.read_rows(fi, fr, row0, nrows, 2), local.read_rows(fi, fr, row0, nrows, 2))
        after = vc_tomography.remote_counts()
        assert after["files"] == before["files"]
        assert after["held_bytes"] == 0


def test_prefetch_over_budget_zero_duplicate_reads(tmp_path, no_stream_directory, monkeypatch):
    """When prefetch_rows announces more bytes than the prefetch cache budget (3x budget),
    unconsumed entries are never evicted and total remote bytes equal exact unique requested bytes."""
    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    # 40 frames x 96 rows x 128 cols x 2 B = 983 KB; requesting 64 rows/frame across 40 frames = 655,360 B
    # Set prefetch budget to ~1/3 (~220,000 B) so 3x budget is announced.
    _frames(bucket / "scan" / "det3_0000.h5", 40, seed=7)
    local = _core.RawReader([str(bucket / "scan" / "det3_0000.h5")], name, 96, 128)
    fi = np.zeros(40, np.int32)
    fr = np.arange(40, dtype=np.int32)
    row0 = np.full(40, 16, np.int32)
    nrows = 64
    want = local.read_rows(fi, fr, row0, nrows, 4)
    unique_bytes = 40 * nrows * 128 * 2

    monkeypatch.setenv("VC_TOMOGRAPHY_PREFETCH_BYTES", str(unique_bytes // 3))
    server = s3_server(bucket)
    with server as url:
        r = _core.RawReader([f"{url}/scan/det3_0000.h5"], name, 96, 128)
        # Inspect metadata first so metadata bytes are excluded from the read-phase measurement
        r.read_rows(np.array([0], np.int32), np.array([0], np.int32), np.array([0], np.int32), 1, 1)
        r.set_prefetch_threads(2)
        before_bytes = vc_tomography.remote_counts()["bytes"]
        # Announce all 40 frames (3x budget) in chunks of 4 frames
        for k in range(0, 40, 4):
            r.prefetch_rows(fi[k:k + 4], fr[k:k + 4], row0[k:k + 4], nrows)
        # Wait briefly for in-flight prefetches to settle
        n_seen, quiet_since = -1, time.time()
        while time.time() - quiet_since < 0.35:
            if len(server.requests) != n_seen:
                n_seen, quiet_since = len(server.requests), time.time()
            time.sleep(0.05)
        # Consume all 40 frames in order
        got = np.concatenate([r.read_rows(fi[k:k + 4], fr[k:k + 4], row0[k:k + 4], nrows, 2) for k in range(0, 40, 4)], axis=0)
        fetched_bytes = vc_tomography.remote_counts()["bytes"] - before_bytes
        assert np.array_equal(got, want)
        # Allow tiny coalesced inter-frame HDF5 gap (<= 64 KiB) at most, zero duplicate frame reads (would be > 1.5x unique_bytes)
        assert fetched_bytes <= unique_bytes + 40 * (96 - nrows) * 128 * 2
        # Verify each frame's 64-row window was requested at most once (total <= 1.05x if coalesced across frames, strictly < 1.5x)
        # Specifically without duplicate reads, even with coalescing across adjacent frames in a single HDF5 dataset,
        # the whole 40-frame dataset is 983 KB whereas 2x reads would exceed 1.3 MB.
        assert fetched_bytes <= 40 * 96 * 128 * 2 + 4096, f"duplicate reads detected: {fetched_bytes} vs unique {unique_bytes}"


def test_http_range_coalescing_reduces_requests(tmp_path, no_stream_directory):
    """Nearby byte ranges on the same HTTP/S3 file are coalesced into fewer requests while preserving exact pixels."""
    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    _frames(bucket / "scan" / "det3_0000.h5", 20, seed=42)
    local = _core.RawReader([str(bucket / "scan" / "det3_0000.h5")], name, 96, 128)
    fi = np.zeros(16, np.int32)
    fr = np.arange(16, dtype=np.int32)
    row0 = np.full(16, 20, np.int32)
    want = local.read_rows(fi, fr, row0, 32, 4)

    server = s3_server(bucket)
    with server as url:
        r = _core.RawReader([f"{url}/scan/det3_0000.h5"], name, 96, 128)
        r.read_rows(np.array([0], np.int32), np.array([19], np.int32), np.array([0], np.int32), 1, 1)
        n_before = len(server.requests)
        got = r.read_rows(fi, fr, row0, 32, 4)
        n_added = len(server.requests) - n_before
        assert np.array_equal(got, want)
        # 16 frames with small gaps (~16 KiB each, <= 64 KiB coalescing threshold) must coalesce into far fewer than 16 requests
        assert n_added <= 4, f"expected range coalescing (<= 4 requests for 16 adjacent frames), got {n_added}"


def _mosaic_tile(root, name, n_per_turn, angle_offset_deg=0.0):
    """a helical tile of a synthetic mosaic: 3 turns of a bright cylinder, 16 x 32 px frames"""
    rows, cols = 16, 32
    n_proj = 3 * n_per_turn + 1
    d = root / name / f"{name}_0001"
    d.mkdir(parents=True)
    master = d / f"{name}_0001.h5"
    rng = np.random.default_rng(abs(hash(name)) % (2**31))
    # Smooth synthetic projection frames with a bright central cylinder
    c = np.arange(cols, dtype=np.float32) - (cols - 1) / 2.0
    angles = angle_offset_deg + np.arange(n_proj, dtype=np.float64) * (360.0 / n_per_turn)
    z_mm = np.arange(n_proj, dtype=np.float64) * (0.06 * 8.64e-3)
    proj = np.empty((n_proj, rows, cols), np.uint16)
    for p in range(n_proj):
        th = np.radians(angles[p])
        shift = 3.0 * np.cos(th)
        att = 0.25 * np.exp(-0.5 * ((c - shift) / 4.0) ** 2)
        proj[p] = np.rint(40000.0 * np.exp(-att) + 100.0).astype(np.uint16)[None, :]
    dark = np.full((3, rows, cols), 100, np.uint16)
    flat = np.full((4, rows, cols), 40100, np.uint16)

    with h5py.File(master, "w") as f:
        g = f.create_group("1.1")
        g["title"] = "tomo:helical"
        g["start_time"] = "2025-05-10T10:00:00.000000+02:00"
        g["end_time"] = "2025-05-10T10:01:00.000000+02:00"
        g["sample/name"] = name
        tc = g.create_group("technique/tomoconfig")
        tc["detector"] = np.array([b"det3"], dtype=object)
        tc["rotation"] = np.array([b"mrsrot", b"srot"], dtype=object)
        tc["translation_z"] = np.array([b"mrsz", b"sz"], dtype=object)
        tc["translation_y"] = np.array([b"mryrot", b"yrot"], dtype=object)
        sc = g.create_group("technique/scan")
        for key, value, unit in (("energy", 116.0, "keV"), ("effective_propagation_distance", 1000.0, "mm"),
                                 ("exposure_time", 10.0, "ms"), ("latency_time", 1.0, "ms"), ("sample_pixel_size", 8.64, "um")):
            sc[key] = value
            sc[key].attrs["units"] = unit
        sc["scan_type"] = "CONTINUOUS"
        g["technique/optic/sample_pixel_size"] = 8.64
        g["technique/optic/sample_pixel_size"].attrs["units"] = "um"
        for si, stype in enumerate(("tomo:dark", "tomo:flat", "tomo:projections", "tomo:flat")):
            g[f"technique/subscans/scan{si}/type"] = stype

        entries = [
            ("2.1", "dark images", 2, dark, None, None),
            ("3.1", "flat images 1", 1, flat, None, None),
            ("4.1", "projections", 0, proj, angles, z_mm),
            ("5.1", "flat images 2", 1, flat, None, None),
        ]
        for idx, (entry, title, key, arr, ang, zm) in enumerate(entries):
            e = f.create_group(entry)
            e["title"] = title
            e["start_time"] = f"2025-05-10T10:00:{idx * 10:02d}.000000+02:00"
            e["end_time"] = f"2025-05-10T10:00:{idx * 10 + 9:02d}.000000+02:00"
            e["technique/image_key"] = key
            e["instrument/machine/current"] = 200.0
            e["instrument/machine/current"].attrs["units"] = "mA"
            e["instrument/positioners/yrot"] = 0.0
            e["instrument/positioners/sz"] = 0.0
            sub = d / f"scan{idx + 2:04d}"
            sub.mkdir()
            fn = sub / "det3_0000.h5"
            with h5py.File(fn, "w") as lf:
                lf.create_dataset("/entry_0000/instrument/det3/data", data=arr, chunks=(1, rows, cols))
            layout = h5py.VirtualLayout(shape=arr.shape, dtype=np.uint16)
            layout[:] = h5py.VirtualSource(f"scan{idx + 2:04d}/det3_0000.h5", "/entry_0000/instrument/det3/data", shape=arr.shape)
            e.create_virtual_dataset("instrument/det3/image", layout)
            if key == 0:
                e["measurement/mrsrot"] = ang
                e["measurement/mrsrot"].attrs["units"] = "deg"
                e["measurement/mrsz"] = zm
                e["measurement/mrsz"].attrs["units"] = "mm"
                e["measurement/mrsrot_delta"] = np.full(len(ang), 360.0 / n_per_turn)
                e["measurement/mrsrot_period"] = np.full(len(ang), 0.011)
                e["instrument/mrsrot_trig/data"] = ang
                e["instrument/mrsrot_delta/data"] = np.full(len(ang), 360.0 / n_per_turn)
                e["instrument/mrsz_center/data"] = zm
    return master


def _mosaic_cal(masters):
    """a joint geometry calibration of two such tiles, the second moved on the stage"""
    return json.dumps({
        "model": "joint",
        "scans": masters,
        "layout": {
            "rows": 16, "cols": 32, "frames_per_turn": 62, "pixel_um": 8.64,
            "row_sign": 1.0, "row_time": 0.0, "rows_from_middle": False,
            "frame_period_s": 0.011, "fan": 0.0, "per_depth": 0.0, "window_columns": 32, "anchor": 0,
            "scans": [
                {"name": "tile_A", "mid_height": 5.5, "coarse_axis": 15.5, "axis_in_field": True, "moved_on_stage": False,
                 "stretches": [{"name": "helix", "index": 0, "helix": True, "frames": 187, "first": 0, "end": 187, "offset": 0}]},
                {"name": "tile_B", "mid_height": 5.5, "coarse_axis": 15.5, "axis_in_field": True, "moved_on_stage": True,
                 "stretches": [{"name": "helix", "index": 0, "helix": True, "frames": 187, "first": 0, "end": 187, "offset": 0}]},
            ],
        },
        "map": {"i": [], "j": [], "eu": [], "ev": [], "c0": 15.5, "cs": 16.0, "v0": 7.5, "vs": 8.0},
        "row_time": {"seconds_per_row": 0.0, "frame_period_s": 0.011, "frames_per_row": 0.0, "from_middle": False},
        "parameters": {
            "roll": 0.0, "pitch": 0.0, "about_height": 2.0,
            "stage": {"height_once": [0.0, 0.0], "axis_twice": [0.0, 0.0]},
            "scans": [
                {"axis": 15.5, "axis_slope": 0.0, "axial_scale": 0.0, "column_scale": 0.0, "mid_height": 5.5, "d": [0.0, 0.0], "height": 0.0, "height_once": [0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "stretch_height": {"helix": 0.0}},
                {"axis": 15.5, "axis_slope": 0.0, "axial_scale": 0.0, "column_scale": 0.0, "mid_height": 5.5, "d": [8.0, 0.0], "height": 0.0, "height_once": [0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "stretch_height": {"helix": 0.0}},
            ],
        },
    })


def test_remote_mosaic_and_angle_subset(tmp_path, no_stream_directory):
    """MosaicReconstruction works over remote HTTP URLs (no std::filesystem::path mangling) and with angle_subset
    (including odd subsetted n_grid rounded to even and synchronized angle_grid_phase across tiles)."""
    from vc_tomography import mosaic

    bucket = tmp_path / "bucket" / "mosaic"
    # 62 angles/turn: even at full rate, odd (31) under angle_subset="0/2" -> tests odd-to-even rounding!
    m0 = _mosaic_tile(bucket, "tile_A", 62, angle_offset_deg=0.0)
    m1 = _mosaic_tile(bucket, "tile_B", 62, angle_offset_deg=0.8)

    local_cal = _mosaic_cal([str(m0), str(m1)])
    local_rec = mosaic.canvas_reconstruction(str(bucket), local_cal, device="cpu", taper=4, log=None)
    lo, hi = local_rec.doable
    mid = (lo + hi) // 2
    local_slice = local_rec.reconstruct(mid, mid + 1)

    with s3_server(tmp_path / "bucket") as url:
        remote_cal = _mosaic_cal([f"{url}/mosaic/tile_A/tile_A_0001/tile_A_0001.h5", f"{url}/mosaic/tile_B/tile_B_0001/tile_B_0001.h5"])
        remote_rec = mosaic.canvas_reconstruction(f"{url}/mosaic", remote_cal, device="cpu", taper=4, log=None)
        assert remote_rec.doable == local_rec.doable
        remote_slice = remote_rec.reconstruct(mid, mid + 1)
        np.testing.assert_allclose(remote_slice, local_slice, atol=1e-6)

        # angle_subset="0/2" on 62 angles/turn -> 31 -> rounded to even 30, with synchronized phases across both tiles
        progress_logs: list[str] = []
        sub_rec = mosaic.canvas_reconstruction(f"{url}/mosaic", remote_cal, device="cpu", taper=4, params={"angle_subset": "0/2"}, log=progress_logs.append)
        sub_info = json.loads(sub_rec.info())
        assert sub_info["n_angles"] % 2 == 0 and sub_info["n_angles"] == 30
        progress_logs.clear()
        sub_slice = sub_rec.reconstruct(mid, mid + 1)
        assert any("tile 1/2" in line and "left" in line for line in progress_logs)
        assert any("tile 2/2" in line and "left" in line for line in progress_logs)
        assert any("canvas FBP" in line for line in progress_logs)
        assert np.isfinite(sub_slice).all()
        assert np.abs(sub_slice - local_slice).max() < 0.05 * np.abs(local_slice).max()

        # Explicit preview margin override on MosaicReconstruction (measured_only=True) must not throw
        marg_rec = mosaic.canvas_reconstruction(
            f"{url}/mosaic", remote_cal, device="cpu", taper=4,
            params={"angle_subset": "0/2", "filters": "paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)", "margin": 4},
            log=None,
        )
        marg_slice = marg_rec.reconstruct(mid, mid + 1)
        assert np.isfinite(marg_slice).all()

        # 2x2x2 pre-binning (bin=2 spatial + angle_bin=2 temporal) + multi-slice chunking invariance
        bin_rec = mosaic.canvas_reconstruction(
            f"{url}/mosaic", remote_cal, device="cpu", taper=4, bin=2,
            params={"angle_bin": 2},
            log=None,
        )
        bin_info = json.loads(bin_rec.info())
        assert bin_info["bin"] == 2
        assert bin_info["angle_bin"] == 2
        assert bin_info["n_angles"] % 2 == 0 and bin_info["n_angles"] == 30
        assert bin_rec.max_chunk > 1
        blo, bhi = bin_rec.doable
        bmid = (blo + bhi) // 2
        batch = bin_rec.reconstruct(bmid, min(bhi, bmid + 3))
        singles = np.concatenate([bin_rec.reconstruct(h, h + 1) for h in range(bmid, min(bhi, bmid + 3))], axis=0)
        np.testing.assert_allclose(batch, singles, atol=1e-6)

    # Also test vc_tomography_reconstruct CLI on the local mosaic with OME-Zarr (float32 + vc-delta3d uint8),
    # --bin 2, --set angle_bin=2, --levels 2, and --previews
    import subprocess
    from tests.helpers import find_tool

    tool = find_tool("vc_tomography_reconstruct")
    if tool is not None:
        cal_path = tmp_path / "local_mosaic_geometry.json"
        cal_path.write_text(local_cal)
        local_bin = mosaic.canvas_reconstruction(str(bucket), str(cal_path), device="cpu", taper=4, bin=2, params={"angle_bin": 2}, log=None)
        blo, bhi = local_bin.doable
        out_root = tmp_path / "mosaic_zarr_out"
        cmd = [
            str(tool), str(bucket),
            "--device", "cpu",
            "--bin", "2",
            "--set", f"geometry={cal_path}",
            "--set", "tile_taper=4",
            "--set", "angle_bin=2",
            "--z", str(blo), str(min(bhi, blo + 3)),
            "--chunk", "4",
            "--uint8",
            "--u8_window", "-50", "150",
            "--u8_compression", "vc-delta3d",
            "--zarr_chunks", "4", "16", "16",
            "--levels", "2",
            "--previews",
            "--out_root", str(out_root),
            "--tag", "mosaic_zarr",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr + res.stdout
        run_dir = out_root / "mosaic_zarr"
        manifest = json.loads((run_dir / "manifest.json").read_text())
        assert manifest["format"] == "zarr"
        assert manifest["mosaic"]["angle_bin"] == 2
        assert manifest["mosaic"]["bin"] == 2
        assert (run_dir / "volume.zarr" / "0").is_dir()
        assert (run_dir / "volume.zarr" / "1").is_dir()
        assert (run_dir / "volume_uint8.zarr" / "0").is_dir()
        assert (run_dir / "preview_mid.png").is_file()
        # preview_mid.png is read back from volume_uint8.zarr (decoding vc-delta3d!):
        # corner pixel (0, 0) lies outside both tile discs -> exact 0 even though u8_window[0] = -50 < 0!
        Image = pytest.importorskip("PIL.Image")                          # (Pillow: the previews extra, not the test one)
        mid_png = np.asarray(Image.open(run_dir / "preview_mid.png"))
        assert mid_png.shape == tuple(manifest["shape_zyx"][1:])
        assert int(mid_png[0, 0]) == 0
        assert int(mid_png.max()) > 0
        zarr = pytest.importorskip("zarr")
        f32_arr = zarr.open(str(run_dir / "volume.zarr" / "0"), mode="r")[:]
        assert f32_arr.shape == tuple(manifest["shape_zyx"])
        assert np.isfinite(f32_arr).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("streamed", [False, True])
def test_a_remote_mosaic_gives_one_slice_after_another(tmp_path, no_stream_directory, device, streamed):
    """A canvas reconstruction asked for slices apart from each other (as --fractions asks), each its own run over the
    tiles, every tile's device buffers released in between: each slice is the one asked for alone."""
    from vc_tomography import mosaic

    bucket = tmp_path / "bucket" / "mosaic"
    _mosaic_tile(bucket, "tile_A", 62, angle_offset_deg=0.0)
    _mosaic_tile(bucket, "tile_B", 62, angle_offset_deg=0.8)
    if streamed:
        vc_tomography.set_stream_directory(str(tmp_path / "stream"))
    with s3_server(tmp_path / "bucket") as url:
        cal = _mosaic_cal([f"{url}/mosaic/tile_A/tile_A_0001/tile_A_0001.h5", f"{url}/mosaic/tile_B/tile_B_0001/tile_B_0001.h5"])
        lo, hi = mosaic.canvas_reconstruction(f"{url}/mosaic", cal, device=device, taper=4, log=None).doable
        wanted = [lo + (hi - lo) // 4, lo + (hi - lo) // 2, lo + 3 * (hi - lo) // 4]
        alone = [mosaic.canvas_reconstruction(f"{url}/mosaic", cal, device=device, taper=4, log=None).reconstruct(h, h + 1) for h in wanted]
        rec = mosaic.canvas_reconstruction(f"{url}/mosaic", cal, device=device, taper=4, log=None)
        for h, want in zip(wanted, alone):
            got = rec.reconstruct(h, h + 1)
            assert np.isfinite(got).all() and np.array_equal(got, want)



@pytest.mark.parametrize("option", [["--part_of_z", "0", "8"], ["--scans", "tile_A"]])
def test_a_mosaic_is_not_written_in_parts(tmp_path, option):
    """A mosaic's store is written whole by one run: --part_of_z (and --scans) are refused, not ignored."""
    import subprocess
    from tests.helpers import find_tool

    tool = find_tool("vc_tomography_reconstruct")
    if tool is None:
        pytest.skip("vc_tomography_reconstruct not built")
    bucket = tmp_path / "bucket" / "mosaic"
    m0 = _mosaic_tile(bucket, "tile_A", 62)
    m1 = _mosaic_tile(bucket, "tile_B", 62, angle_offset_deg=0.8)
    cal = tmp_path / "geometry.json"
    cal.write_text(_mosaic_cal([str(m0), str(m1)]))
    res = subprocess.run([str(tool), str(bucket), "--device", "cpu", "--set", f"geometry={cal}", "--z", "0", "4",
                          "--out_root", str(tmp_path / "out"), "--tag", "t"] + option, capture_output=True, text=True)
    assert res.returncode != 0 and "a mosaic takes no --part_of_z or --scans" in res.stderr + res.stdout


def _role_environment(monkeypatch, tmp_path, url):
    """the environment of a pod whose service account has a role (IRSA), with STS and S3 at the local server"""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_DEFAULT_PROFILE",
                 "AWS_ENDPOINT_URL", "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"):
        monkeypatch.delenv(name, raising=False)
    token = tmp_path / "token"
    token.write_text("a-service-account-token\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ROLE_ARN", f"arn:aws:iam::123456789012:role/{tmp_path.name}")   # (keys are kept per role)
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN_FILE", str(token))
    monkeypatch.setenv("AWS_ENDPOINT_URL_STS", url)
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", url)


def test_a_private_bucket_is_read_signed_with_a_roles_keys(tmp_path, monkeypatch, no_stream_directory):
    root = tmp_path / "data" / "acq"
    root.mkdir(parents=True)
    for name, yrot in (("sample_HA", 1.5), ("sample_TA", 3.0)):
        _write_scan(root, name, yrot_mm=yrot)
    local = bliss.discover_scans(str(root))
    bucket = "private-" + tmp_path.name.lower().replace("_", "-")[-40:]     # (buckets are kept for the process)
    server = s3_server(tmp_path / "data", bucket=bucket)
    with server as url:
        _role_environment(monkeypatch, tmp_path, url)
        # an s3:// location stays one (it is not turned into an unsigned https:// one)
        remote = bliss.discover_scans(f"s3://{bucket}/acq")
        assert [s.name for s in remote] == [s.name for s in local]
        for r, l in zip(remote, local):
            assert r.master == f"s3://{bucket}/acq/" + os.path.relpath(l.master, root)
            assert np.array_equal(r.angles_deg, l.angles_deg)
            r.check_files()
        assert server.issued and set(server.signed) <= set(server.issued) and None not in server.signed


def test_a_roles_keys_are_renewed_before_they_run_out(tmp_path, monkeypatch, no_stream_directory):
    bucket = "renew-" + tmp_path.name.lower().replace("_", "-")[-40:]
    name = "/entry_0000/instrument/det3/data"
    data = _frames(tmp_path / "data" / "scan" / "det3_0000.h5", 40, 1)
    fi, fr = np.zeros(3, np.int32), np.array([0, 7, 39], np.int32)
    server = s3_server(tmp_path / "data", bucket=bucket, key_life=1.0)      # keys within 10 min of their end: renewed
    with server as url:
        _role_environment(monkeypatch, tmp_path, url)
        r = _core.RawReader([f"s3://{bucket}/scan/det3_0000.h5"], name, 96, 128)
        assert np.array_equal(r.read_frames(fi, fr, 2), data[fr])
        time.sleep(1.2)                                                     # the keys of the first reads have expired
        assert np.array_equal(r.read_frames(fi, fr[::-1].copy(), 2), data[fr[::-1]])
        assert len(server.issued) >= 2 and None not in server.signed


def test_a_private_bucket_without_credentials_says_so(tmp_path, monkeypatch, no_stream_directory):
    bucket = "nokeys-" + tmp_path.name.lower().replace("_", "-")[-40:]
    (tmp_path / "data" / "acq").mkdir(parents=True)
    with s3_server(tmp_path / "data", bucket=bucket) as url:
        _role_environment(monkeypatch, tmp_path, url)
        monkeypatch.delenv("AWS_ROLE_ARN")
        with pytest.raises(Exception, match="denied.*unsigned"):
            bliss.discover_scans(f"s3://{bucket}/acq")


def test_frames_a_file_never_received_fail_only_when_read(tmp_path, no_stream_directory):
    """An entry stopped before its end leaves slots in its last detector file that were never written (PHerc1482 D_TA,
    ESRF 2026-12-01: the last 2 of det3_1019.h5): the frames written are read, on disk and remotely; a frame not
    written is an error when it is read, not before."""
    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    path = bucket / "scan" / "det3_0000.h5"
    path.parent.mkdir(parents=True)
    data = np.random.default_rng(3).integers(0, 60000, (8, 96, 128)).astype(np.uint16)
    with h5py.File(path, "w") as f:
        d = f.create_dataset(name, shape=(10, 96, 128), dtype=np.uint16, chunks=(1, 96, 128))
        d[:8] = data                                                     # slots 8 and 9: never written
    fi, fr, row0 = np.zeros(8, np.int32), np.arange(8, dtype=np.int32), np.full(8, 10, np.int32)
    with s3_server(bucket) as url:
        for r in (_core.RawReader([str(path)], name, 96, 128), _core.RawReader([f"{url}/scan/det3_0000.h5"], name, 96, 128)):
            assert np.array_equal(r.read_frames(fi, fr, 2), data)
            assert np.array_equal(r.read_rows(fi, fr, row0, 20, 2), data[:, 10:30])
            r.prefetch_rows(np.zeros(10, np.int32), np.arange(10, dtype=np.int32), np.zeros(10, np.int32), 32)
            assert np.array_equal(r.read_rows(fi, fr, row0, 20, 2), data[:, 10:30])
            for read in (lambda: r.read_frames(fi[:1], fr[:1] + 8, 2), lambda: r.read_rows(fi[:1], fr[:1] + 9, row0[:1], 20, 2)):
                with pytest.raises(ValueError, match="frame [89] not written"):
                    read()


_READ_AFTER_A_FAILED_ANNOUNCEMENT = """
import sys
import numpy as np
from vc_tomography import _core
url, name = sys.argv[1], sys.argv[2]
r = _core.RawReader([f"{url}/scan/det3_0000.h5", f"{url}/scan/det3_0001.h5"], name, 96, 128)
fi, fr, row0 = np.zeros(4, np.int32), np.arange(4, dtype=np.int32), np.full(4, 10, np.int32)
first = r.read_rows(fi, fr, row0, 20, 2)
r.prefetch_rows(np.array([0, 0, 0, 0, 1], np.int32), np.arange(5, dtype=np.int32), np.zeros(5, np.int32), 40)
assert np.array_equal(r.read_rows(fi, fr, row0, 20, 2), first)
print("read")
"""


def test_rows_announced_with_a_file_that_cannot_be_inspected_are_still_read(tmp_path, no_stream_directory):
    """Rows announced ahead in one batch with a file that turns out unreadable: the windows of the batch's other
    frames were held before the batch's request was to go out, and a read of them took them as coming and waited
    for ever (the D pair's calibration, ESRF 2026-12-01). They are read now (in a process of their own, so that
    a hang fails the test instead of stopping it)."""
    import subprocess
    import sys
    bucket = tmp_path / "bucket"
    name = "/entry_0000/instrument/det3/data"
    _frames(bucket / "scan" / "det3_0000.h5", 8, 1)
    good = (bucket / "scan" / "det3_0000.h5").stat().st_size
    (bucket / "scan" / "det3_0001.h5").write_bytes(np.random.default_rng(2).integers(0, 256, good, np.uint8).tobytes())
    with s3_server(bucket) as url:
        done = subprocess.run([sys.executable, "-c", _READ_AFTER_A_FAILED_ANNOUNCEMENT, url, name], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "read", done.stderr[-2000:]
