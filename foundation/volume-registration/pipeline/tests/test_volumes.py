"""Volumes as the pipeline reads them: raw zarr v2 stores by z-range, and sharded vc-delta3d
v3 stores, the same voxels either way; and pyramid scales whatever unit they are given in."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import zarr
from zarr.storage import FsspecStore

from volreg.cores import volumes


def raw_store(path, separator):
    """A raw v2 array behind fsspec, as over http, with some chunks not stored."""
    array = zarr.create_array(str(path), shape=(70, 50, 45), chunks=(16, 16, 16), dtype="u1",
                              compressors=None, fill_value=7, zarr_format=2,
                              chunk_key_encoding={"name": "v2", "separator": separator},
                              config={"write_empty_chunks": False})
    data = np.random.default_rng(0).integers(0, 255, array.shape, dtype=np.uint8)
    data[16:32, 16:32, :] = 7                     # chunks equal to the fill value: not written
    array[:] = data
    return zarr.open_array(FsspecStore.from_url(f"file://{path}", read_only=True), mode="r"), data


def random_boxes(shape, count=40):
    rng = np.random.default_rng(1)
    for _ in range(count):
        lo = rng.integers(0, np.array(shape) - 1)
        yield lo, lo + rng.integers(1, np.array(shape) - lo + 1)


@pytest.mark.parametrize("separator", ["/", "."])
def test_a_box_by_z_range_is_the_box_zarr_reads(tmp_path, separator):
    array, data = raw_store(tmp_path / "v.zarr", separator)
    assert volumes.by_z_range(array)
    for lo, hi in random_boxes(array.shape):
        assert np.array_equal(volumes.read_z_ranges(array, lo, hi), data[tuple(map(slice, lo, hi))])
    assert np.array_equal(volumes.read_patch(array, (0, 0, 0), array.shape), data)
    # Past the edge: through zarr, which clips as numpy does.
    assert volumes.read_patch(array, (60, 40, 40), (80, 60, 60)).shape == (10, 10, 5)


def test_a_compressed_store_is_read_through_zarr(tmp_path):
    zarr.create_array(str(tmp_path / "c.zarr"), shape=(8, 8, 8), chunks=(4, 4, 4), dtype="u1", zarr_format=2)
    array = zarr.open_array(FsspecStore.from_url(f"file://{tmp_path}/c.zarr", read_only=True), mode="r")
    assert not volumes.by_z_range(array)


def sharded_pyramid(path, data, unit):
    """The atlas's compressed layout in small: v3, sharded vc-delta3d, NGFF 0.5, with level
    scales in multiples of `unit`."""
    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    datasets = []
    for level in range(3):
        array = group.create_array(str(level), shape=data.shape, dtype=data.dtype, fill_value=0,
                                   chunks=(16, 16, 16), shards=(32, 32, 32), compressors=[
                                       {"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 1}}])
        array[:] = data      # not `data=` above, with which zarr 3.1.1 writes corrupt shards
        datasets.append({"path": str(level), "coordinateTransformations": [
            {"type": "scale", "scale": [unit * 2 ** level] * 3}]})
        data = data[::2, ::2, ::2]
    group.attrs["ome"] = {"version": "0.5", "multiscales": [{"datasets": datasets}]}


@pytest.mark.parametrize("unit", [1.0, 8.64, 9.362])
def test_a_sharded_vc_delta3d_pyramid(tmp_path, unit):
    data = np.random.default_rng(0).integers(1, 255, (96, 64, 64), dtype=np.uint8)
    data[32:64, :32, :32] = 0                     # an empty shard: not stored
    sharded_pyramid(tmp_path / "s.zarr", data, unit)
    levels = volumes.open_volume_levels(str(tmp_path / "s.zarr"))
    # Level scales are level-0 voxels, though the store may give them in micrometres.
    assert [scale for _array, scale in levels] == [1.0, 2.0, 4.0]
    array = levels[0][0]
    assert not volumes.by_z_range(array)
    for lo, hi in random_boxes(array.shape):
        assert np.array_equal(volumes.read_patch(array, lo, hi), data[tuple(map(slice, lo, hi))])


def test_a_chunk_the_rewriter_answers_500_for_reads_as_empty(tmp_path):
    zarr.create_array(str(tmp_path / "v.zarr" / "0"), shape=(8, 8, 8), chunks=(4, 4, 4), dtype="u1",
                      compressors=None, zarr_format=2, fill_value=0)[:4] = 9

    class Rewriter(BaseHTTPRequestHandler):
        def do_GET(self):
            file = tmp_path / self.path.lstrip("/")
            chunk = file.name[0].isdigit()
            self.send_response(200 if file.is_file() else 500 if chunk else 404)
            body = file.read_bytes() if file.is_file() else b""
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Rewriter)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        array = zarr.open_array(f"http://127.0.0.1:{server.server_port}/v.zarr/0", mode="r", zarr_format=2)
        assert (array[:4] == 9).all() and (array[4:] == 0).all()
    finally:
        server.shutdown()
