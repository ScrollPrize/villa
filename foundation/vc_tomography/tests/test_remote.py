"""Scans read from a remote location (vc_tomography/remote.hpp), against a local server that answers like a public
S3 bucket (helpers.s3_server): the scan reader's answers are those of the same files on disk; frames are read by
byte ranges with nothing written to disk; files a reader is told it will come back to are held in the stream
directory until it lets go of them."""
import os
import time

import numpy as np
import pytest

import vc_tomography
from vc_tomography import _core, bliss

from helpers import s3_server
from test_scan import ROWS, COLS, _write_scan

h5py = pytest.importorskip("h5py")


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
