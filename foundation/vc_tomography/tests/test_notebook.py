"""Notebook discovery, lossless publication, rendering and loopback server."""

import base64
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from threading import Thread
from urllib.parse import urlencode

import numpy as np
import pytest
import tifffile
from vc_reader import images

from vc_tomography import notebook


def book(path, *, metadata=None, cells=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(nbformat=4, nbformat_minor=5, metadata={"vc_tomography": metadata or {}}, cells=cells)
    path.write_text(json.dumps(obj), encoding="utf-8")


def markdown(source):
    return dict(id="heading", cell_type="markdown", metadata={}, source=source)


def gray(path):
    image = np.arange(32 * 64, dtype=np.uint8).reshape(32, 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook.save_image(path, image)
    return image


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "float32", "float64"])
@pytest.mark.parametrize("shape", [(3, 4), (533, 737)])
def test_lossless_slice(tmp_path, shape, dtype):
    data = np.random.default_rng(19).bytes(np.prod(shape) * np.dtype(dtype).itemsize)
    source = np.frombuffer(data, dtype=dtype).reshape(shape)
    path = tmp_path / "images" / "slice.tif"
    notebook.save_image(path, source, pixel_um=2.396)
    notebook.check_image(path)
    assert source.tobytes() == data
    decoded = images.read(path)
    assert decoded.dtype == source.dtype and decoded.shape == source.shape
    assert decoded.tobytes() == data
    with tifffile.TiffFile(path) as f:
        p = f.pages[0]
        assert int(p.compression) in (50000, 8)
        assert int(p.predictor) == (3 if dtype.startswith("float") else 2)
        assert p.is_tiled == (min(shape) >= 16)
        num, den = p.tags["XResolution"].value
        assert num / den == pytest.approx(10000 / 2.396, rel=1e-6)


def test_no_implicit_conversion_or_lossy_publish(tmp_path):
    original = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)[:, ::-1]
    png = tmp_path / "preview.png"
    notebook.save_image(png, original)
    np.testing.assert_array_equal(images.read(png), original)
    for file, data in [(png, original.astype("f4")), (tmp_path / "x.jpg", original),
                       (tmp_path / "x.tif", original), (tmp_path / "x.tif", original[:, :, 0].astype("f2"))]:
        with pytest.raises((ValueError, TypeError)):
            notebook.save_image(file, data)
    np.testing.assert_array_equal(images.read(png), original)
    with pytest.raises(ValueError):
        notebook.save_image(tmp_path / "bad.tiff", original[:, :, 0], pixel_um=0)
    assert not (tmp_path / "bad.tiff").exists()


def test_policy_checks_outputs_and_previews_but_leaves_inputs_alone(tmp_path):
    raw = tmp_path / "data" / "unchanged.tif"
    source = np.arange(81, dtype="f4").reshape(9, 9)
    images.write_tiff(raw, source)
    gray(tmp_path / "images" / "one.png")
    assert len(notebook.validate(tmp_path)["experiments"]) == 1
    uncompressed = tmp_path / "images" / "two.tif"
    images.write_tiff(uncompressed, source)
    with pytest.raises(ValueError, match="compression"):
        notebook.validate(tmp_path)
    notebook.save_image(uncompressed, source)
    notebook.validate(tmp_path)
    images.write_tiff(tmp_path / "previews" / "bad.tiff", source, compression="deflate")
    with pytest.raises(ValueError, match="predictor"):
        notebook.validate(tmp_path)
    np.testing.assert_array_equal(images.read(raw), source)


def test_discovery_and_manifest_order(tmp_path):
    root = tmp_path / "studies"
    newer, older = [root / "experiments" / key for key in ("z", "a")]
    book(root / "NOTEBOOK.ipynb", cells=[markdown("# Index")])
    (root / "HANDOFF.md").write_text("Instructions")
    book(older / "experiment.ipynb", metadata=dict(date="2026-01-03T12:00:00+06:00"))
    gray(older / "images" / "field" / "other.png")
    gray(older / "images" / "field" / "two.png")
    gray(older / "images" / "control.png")
    gray(older / "images" / ".ignore" / "not-listed.png")
    book(newer / "experiment.ipynb", metadata=dict(id="sweep", title="Step size", date="2026-01-03T10:30:00Z",
         comparisons=[dict(id="two", label="2 views", source="results/two.json")]))
    (newer / "README.md").write_text("Other notes")
    for name in ("a", "b", "extra"):
        gray(newer / "images" / (name + ".png"))
    (newer / "results").mkdir()
    (newer / "results/two.json").write_text(json.dumps(dict(images=["images/b.png", "images/a.png"])))
    (newer / "images" / "link.png").symlink_to(older / "images/control.png")
    (root / "experiments" / "link").symlink_to(older)
    native = notebook.discover(root)
    assert native.page == "NOTEBOOK.ipynb"
    assert native.notes == ["HANDOFF.md"]
    assert [e.directory for e in native.experiments] == ["experiments/a", "experiments/z"]
    assert all(len(e.images) == 3 for e in native.experiments)
    assert native.experiments[1].page.endswith("experiment.ipynb")
    entries = notebook.validate(root)["experiments"]
    assert [e["id"] for e in entries] == ["sweep", "a"]
    assert len(entries[1]["comparisons"]) == 2
    from vc_tomography.notebook.catalog import Library
    selected = Library(root).comparison("sweep", "two")["images"]
    assert [im["label"] for im in selected] == ["b", "a"]
    (newer / "results/two.json").write_text('{"images":["../a/images/control.png"]}')
    with pytest.raises(ValueError):
        notebook.validate(root)


@contextmanager
def running(root, **kwargs):
    pytest.importorskip("markdown_it")
    pytest.importorskip("pygments")
    with notebook.make_server(root, port=0, **kwargs) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()

        def get(path, status=200, *, headers=None, method="GET"):
            conn = HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request(method, path, headers=headers or {})
                response = conn.getresponse()
                data = response.read()
                assert response.status == status, (path, response.status, data[:256])
                return response.headers, data
            finally:
                conn.close()

        try:
            yield get
        finally:
            server.shutdown()
            thread.join()


def test_render_live_saved_outputs_and_safe_paths(tmp_path):
    page = tmp_path / "experiments" / "test" / "experiment.ipynb"
    book(tmp_path / "NOTEBOOK.ipynb", cells=[markdown("[Visit](experiments/test/experiment.ipynb)")])
    png = page.parent / "images" / "my plot.png"
    gray(png)
    image = base64.b64encode(png.read_bytes()).decode("ascii")
    marker = tmp_path / "executed"
    cell = dict(cell_type="code", source=[f"open({str(marker)!r}, 'w')\n"], execution_count=7, metadata={},
                outputs=[dict(output_type="stream", name="stdout", text=["<script>bad</script>"]),
                         dict(output_type="display_data", data={"image/png": image}),
                         dict(output_type="display_data", data={"text/html":
                              "<table><tr><td onclick='bad()'>Value</td></tr></table><script>bad()</script>"})])
    book(page, cells=[markdown(["# Reading\n", "## Saved\n", "![Plot](images/my%20plot.png)\n",
                                "[Home](../../NOTEBOOK.ipynb)\n", "<iframe></iframe>"]), cell])
    (tmp_path / ".secret.md").write_text("secret")
    (page.parent / "images" / "bad.png").symlink_to(png)
    extension = tmp_path / "plot.js"
    extension.write_text("export function mount() {}")
    with running(tmp_path, extensions={"example": extension}) as get:
        headers, _ = get("/notebook")
        assert "script-src 'self'" in headers["Content-Security-Policy"]
        assert get("/extensions/example")[1] == extension.read_bytes()
        get("/extensions/plot.js", 404)
        index = json.loads(get("/api/page?path=NOTEBOOK.ipynb")[1])
        assert 'href="/experiment/test"' in index["html"]
        url = urlencode(dict(path="experiments/test/experiment.ipynb"))
        result = json.loads(get("/api/page?" + url)[1])
        html = result["html"]
        assert "In [7]" in html and "data:image/png;base64," in html and "<td>Value</td>" in html
        assert "<script" not in html and "onclick=" not in html and "<iframe" not in html
        assert "/files/experiments/test/images/my%20plot.png" in html and 'href="/notebook"' in html
        assert not marker.exists()
        for path in ("/files/.secret.md", "/files/%2e%2e/hidden.png", "/files/experiments/test/images/bad.png",
                     "/files/plot.js", "/api/page?path=../NOTEBOOK.ipynb", "/web/%2E%2E/server.py"):
            get(path, 404)
        get("/notebook", 403, headers={"Host": "example.com"})
        get("/notebook", 501, method="POST")
        book(page, cells=[markdown("# Revised title")])
        assert json.loads(get("/api/revision?" + url)[1]) != result["version"]
        assert "Revised title" in json.loads(get("/api/page?" + url)[1])["html"]


def test_standalone_markdown_tiff_and_lazy_tiles(tmp_path):
    (tmp_path / "README.md").write_text("# CT test\n\n![Example](images/test.png)")
    gray(tmp_path / "images" / "test.png")
    path = tmp_path / "images" / "sample.tif"
    source = np.random.default_rng(7).standard_normal((1099, 2051), dtype=np.float32)
    notebook.save_image(path, source)
    with running(tmp_path) as get:
        data = json.loads(get("/api/catalog")[1])
        assert data["experiments"][0]["title"] == "CT test"
        url = "/files/images/sample.tif"
        headers, body = get(url, method="HEAD")
        assert int(headers["Content-Length"]) == path.stat().st_size and not body
        get(url, 304, headers={"If-None-Match": headers["ETag"]})
        for tail, expected in [("", source[::2, ::2]), ("&step=1&x=512&y=1024", source[1024:, 512:1024]),
                               ("&step=2&x=1024&y=0", source[:1024:2, 1024:2048:2])]:
            headers, body = get(url + "?raster=1" + tail)
            info = json.loads(headers["X-Raster"])
            assert (info["rows"], info["cols"]) == expected.shape
            assert info["dtype"] == "<f4"
            assert body == expected.tobytes()
        get(url + "?raster=1&step=0&x=0&y=0", 400)
        get(url + "?raster=1&step=1&x=-1&y=0", 400)
