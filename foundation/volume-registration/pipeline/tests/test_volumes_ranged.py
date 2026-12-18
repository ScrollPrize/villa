"""A box read by z-range is the box zarr reads, on a raw store with missing chunks."""

import numpy as np
import zarr

from volreg.cores import volumes


def raw_store(tmp_path, separator):
    store = zarr.storage.FSStore(f"file://{tmp_path}/v.zarr", key_separator=separator,
                                 dimension_separator=separator)
    array = zarr.create(shape=(70, 50, 45), chunks=(16, 16, 16), dtype="u1", compressor=None,
                        fill_value=7, store=store, write_empty_chunks=False)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, array.shape, dtype=np.uint8)
    data[16:32, 16:32, :] = 7                     # chunks equal to the fill value: not written
    array[:] = data
    return zarr.open(store, mode="r"), data


def test_a_box_by_z_range_is_the_box_zarr_reads(tmp_path):
    for separator in ("/", "."):
        array, data = raw_store(tmp_path / {"/": "slash", ".": "dot"}[separator], separator)
        assert volumes.by_z_range(array)
        rng = np.random.default_rng(1)
        for _ in range(40):
            lo = rng.integers(0, np.array(array.shape) - 1)
            hi = lo + rng.integers(1, np.array(array.shape) - lo + 1)
            assert np.array_equal(volumes.read_z_ranges(array, lo, hi), data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        whole = volumes.read_patch(array, (0, 0, 0), array.shape)
        assert np.array_equal(whole, data)
        # Past the edge: through zarr, which clips as numpy does.
        assert volumes.read_patch(array, (60, 40, 40), (80, 60, 60)).shape == (10, 10, 5)


def test_a_compressed_store_is_read_through_zarr(tmp_path):
    array = zarr.create(shape=(8, 8, 8), chunks=(4, 4, 4), dtype="u1",
                        store=zarr.storage.FSStore(f"file://{tmp_path}/c.zarr"))
    assert not volumes.by_z_range(array)


def _make_compressed_ome_zarr(root, fill_value=7, omit_chunk_001=False):
    zroot = zarr.open_group(str(root / "vol.zarr"), mode="w")
    zroot.attrs["multiscales"] = [
        {
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}],
                }
            ]
        }
    ]
    arr = zroot.create_dataset(
        "0",
        shape=(4, 16, 16),
        chunks=(4, 8, 8),
        dtype="u1",
        fill_value=fill_value,
        write_empty_chunks=False,
    )
    data = np.full((4, 16, 16), 42, dtype=np.uint8)
    if omit_chunk_001:
        data[:, 0:8, 8:16] = fill_value
    arr[:] = data
    return root / "vol.zarr"


def _serve_zarr(root, behavior):
    """Serve ``root`` over loopback HTTP; ``behavior(path, count)`` returns 'ok', 'stall', or an int status."""
    import http.server
    import socketserver
    import threading
    import time

    counts = {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def do_GET(self):
            counts[self.path] = counts.get(self.path, 0) + 1
            action = behavior(self.path, counts[self.path])
            if action == "stall":
                time.sleep(1.2)
            elif isinstance(action, int):
                self.send_response(action)
                self.end_headers()
                self.wfile.write(f"HTTP {action}".encode())
                return
            try:
                return super().do_GET()
            except (BrokenPipeError, ConnectionResetError):
                return None

        def log_message(self, *args):
            pass

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    httpd = Server(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{port}/vol.zarr", counts


def test_remote_compressed_zarr_transient_timeout_retries_and_recovers(tmp_path):
    _make_compressed_ome_zarr(tmp_path)
    httpd, url, counts = _serve_zarr(
        tmp_path,
        lambda path, n: "stall" if path.endswith("/0.0.1") and n == 1 else "ok",
    )
    try:
        lvl0 = volumes.open_volume_levels(url, storage_options={"timeout": 0.3})[0][0]
        assert not volumes.by_z_range(lvl0)
        patch = volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=3)
        assert counts["/vol.zarr/0/0.0.1"] == 2
        assert np.all(patch[:, 0:8, 0:8] == 42)
        assert np.all(patch[:, 0:8, 8:16] == 42)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_remote_compressed_zarr_persistent_timeout_raises(tmp_path):
    import pytest

    _make_compressed_ome_zarr(tmp_path)
    httpd, url, counts = _serve_zarr(
        tmp_path,
        lambda path, n: "stall" if path.endswith("/0.0.1") else "ok",
    )
    try:
        lvl0 = volumes.open_volume_levels(url, storage_options={"timeout": 0.3})[0][0]
        with pytest.raises(TimeoutError):
            volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=2)
        assert counts["/vol.zarr/0/0.0.1"] == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_remote_compressed_zarr_genuine_404_returns_fill_value(tmp_path):
    _make_compressed_ome_zarr(tmp_path, fill_value=7, omit_chunk_001=True)
    httpd, url, counts = _serve_zarr(tmp_path, lambda path, n: "ok")
    try:
        lvl0 = volumes.open_volume_levels(url, storage_options={"timeout": 1.0})[0][0]
        patch = volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=3)
        assert counts["/vol.zarr/0/0.0.1"] == 1
        assert np.all(patch[:, 0:8, 0:8] == 42)
        assert np.all(patch[:, 0:8, 8:16] == 7)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_remote_compressed_zarr_http_500_retries_and_fails_closed(tmp_path):
    import pytest
    from aiohttp.client_exceptions import ClientResponseError

    _make_compressed_ome_zarr(tmp_path)

    # Transient 500 on attempt 1 -> retries and recovers real voxels
    httpd, url, counts = _serve_zarr(
        tmp_path,
        lambda path, n: 500 if path.endswith("/0.0.1") and n == 1 else "ok",
    )
    try:
        lvl0 = volumes.open_volume_levels(url, storage_options={"timeout": 1.0})[0][0]
        patch = volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=3)
        assert counts["/vol.zarr/0/0.0.1"] == 2
        assert np.all(patch[:, 0:8, 8:16] == 42)
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Persistent 500 -> retries and raises ClientResponseError (never silently zeros).
    # Note: the legacy HTTP 500 -> status=404 remapping in volumes.py:28-54 is
    # intentionally left untouched by this timeout-focused patch.
    httpd2, url2, counts2 = _serve_zarr(
        tmp_path,
        lambda path, n: 500 if path.endswith("/0.0.1") else "ok",
    )
    try:
        lvl0_2 = volumes.open_volume_levels(url2, storage_options={"timeout": 1.0})[0][0]
        with pytest.raises(ClientResponseError) as exc_info:
            volumes.read_patch(lvl0_2, (0, 0, 0), (4, 16, 16), attempts=2)
        assert exc_info.value.status == 404
        assert counts2["/vol.zarr/0/0.0.1"] == 2
    finally:
        httpd2.shutdown()
        httpd2.server_close()


def test_open_volume_levels_local_path_non_regression(tmp_path):
    zarr_dir = _make_compressed_ome_zarr(tmp_path, fill_value=7, omit_chunk_001=True)
    lvl0 = volumes.open_volume_levels(str(zarr_dir))[0][0]
    patch = volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=2)
    assert np.all(patch[:, 0:8, 0:8] == 42)
    assert np.all(patch[:, 0:8, 8:16] == 7)


def test_remote_compressed_zarr_unreachable_server_raises_instead_of_zeros(tmp_path):
    # Uses only the existing open_volume_levels(url) signature, so it also runs on the
    # unpatched module: there the read returns an all-fill box without raising, because
    # aiohttp's ClientConnectorError is an OSError and FSStore drops it as a missing chunk.
    import pytest
    from aiohttp import ClientConnectorError

    _make_compressed_ome_zarr(tmp_path)
    httpd, url, _counts = _serve_zarr(tmp_path, lambda path, n: "ok")
    lvl0 = volumes.open_volume_levels(url)[0][0]
    httpd.shutdown()
    httpd.server_close()
    with pytest.raises(ClientConnectorError):
        volumes.read_patch(lvl0, (0, 0, 0), (4, 16, 16), attempts=2)
