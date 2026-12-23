"""Notebook discovery, lossless publication, rendering and loopback server."""

import base64
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from threading import Thread
from urllib.parse import urlencode

import numpy as np
import pytest
import tifffile
from vc_reader import images

import vc_notebook as notebook
import vc_notebook.catalog


@pytest.fixture(autouse=True)
def own_runners(monkeypatch):
    """Kernel runners of tests keep their sockets apart from the user's."""
    with tempfile.TemporaryDirectory(prefix="vcn-") as folder:
        monkeypatch.setenv("XDG_RUNTIME_DIR", folder)
        yield


def book(path, *, metadata=None, cells=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(nbformat=4, nbformat_minor=5, metadata={"vc_tomography": metadata or {}}, cells=cells)
    path.write_text(json.dumps(obj), encoding="utf-8")


def markdown(source):
    return dict(id="heading", cell_type="markdown", metadata={}, source=source)


def test_required_study_summaries(tmp_path):
    fields = ["Hypothesis", "Measurement", "Result", "Interpretation"]
    text = "# Study\n\n## Summary\n\n" + "\n\n".join(f"**{f}.** Some text." for f in fields)
    book(tmp_path / "NOTEBOOK.ipynb", metadata={"require_summary": True}, cells=[markdown(text)])
    page = tmp_path / "experiments" / "sample" / "experiment.ipynb"
    book(page, cells=[markdown(text.splitlines(True))])
    note = tmp_path / "notes" / "example.md"
    note.parent.mkdir()
    note.write_text(text)
    notebook.validate(tmp_path)
    for field in fields:
        empty = text.replace(f"**{field}.** Some text.", f"**{field}.** ")
        book(page, cells=[markdown(empty), markdown("## Details\n" + text)])
        with pytest.raises(ValueError, match="experiment.ipynb.*" + field):
            notebook.validate(tmp_path)
    book(page, cells=[markdown(text)])
    note.write_text("# No summary")
    with pytest.raises(ValueError, match="example.md.*Summary"):
        notebook.validate(tmp_path)


def test_experiment_tags(tmp_path):
    book(tmp_path / "NOTEBOOK.ipynb", cells=[markdown("# Study")])
    page = tmp_path / "experiments" / "sample" / "experiment.ipynb"
    note = "Half of the input is also in the reference."

    def tagged(**meta):
        book(page, metadata={"id": "sample", **meta}, cells=[markdown("# Sample")])

    tagged(tags=["baseline", {"label": "misleading", "color": "red", "note": note, "hide": True}])
    assert notebook.catalog.Library(tmp_path).entries["sample"]["tags"] == [
        {"label": "baseline", "color": "gray", "note": "", "hide": False},
        {"label": "misleading", "color": "red", "note": note, "hide": True}]
    tagged()
    assert notebook.catalog.Library(tmp_path).entries["sample"]["tags"] == []
    for bad, message in (("misleading", "must be a list"), ([""], "needs a label"), ([{"label": "a", "color": "pink"}], "unknown tag color"),
                         ([{"label": "a", "hide": "yes"}], "true or false"),
                         ([{"label": "a", "colour": "red"}], "label, color, note and hide"), ([3], "label, color, note and hide")):
        tagged(tags=bad)
        with pytest.raises(ValueError, match=message):
            notebook.validate(tmp_path)


def test_experiment_state_is_shown_checked_and_changed(tmp_path):
    book(tmp_path / "NOTEBOOK.ipynb", cells=[markdown("# Study")])
    page = tmp_path / "experiments" / "sample" / "experiment.ipynb"
    book(page, metadata={"id": "sample", "title": "Sample", "state": "active"}, cells=[markdown("# Sample")])
    (tmp_path / "experiments" / "plain").mkdir()
    (tmp_path / "experiments" / "plain" / "README.md").write_text("# Plain\n")
    state = lambda get: {e["id"]: e["state"] for e in json.loads(get("/api/catalog")[1])["experiments"]}
    send = lambda experiment, value: json.dumps({"experiment": experiment, "state": value}).encode()

    with running(tmp_path) as get:
        assert state(get) == {"sample": "active", "plain": ""}
        get("/api/state", 501, method="POST", body=send("sample", "paused"))

    with running(tmp_path, allow_exec=True) as get:
        token = re.search(r'vc-exec-token" content="([^"]+)"', get("/notebook")[1].decode())[1]
        headers = {"Content-Type": "application/json", "X-VC-Token": token}
        get("/api/state", 403, method="POST", body=send("sample", "paused"), headers={"Content-Type": "application/json"})
        written = page.stat().st_mtime_ns
        get("/api/state", 200, method="POST", body=send("sample", "paused"), headers=headers)
        assert state(get)["sample"] == "paused" and page.stat().st_mtime_ns == written
        saved = json.loads(page.read_text())
        assert saved["metadata"]["vc_tomography"] == {"id": "sample", "title": "Sample", "state": "paused"} and len(saved["cells"]) == 1
        for value in ("completed:positive", "completed:negative", "inconclusive"):
            get("/api/state", 200, method="POST", body=send("sample", value), headers=headers)
            assert state(get)["sample"] == value
        get("/api/state", 400, method="POST", body=send("sample", "completed:maybe"), headers=headers)
        get("/api/state", 400, method="POST", body=send("sample", "asleep"), headers=headers)
        get("/api/state", 400, method="POST", body=send("plain", "active"), headers=headers)
        get("/api/state", 404, method="POST", body=send("missing", "active"), headers=headers)
        get("/api/state", 200, method="POST", body=send("sample", ""), headers=headers)
        assert state(get)["sample"] == "" and "state" not in json.loads(page.read_text())["metadata"]["vc_tomography"]

    book(page, metadata={"id": "sample", "state": "asleep"}, cells=[markdown("# Sample")])
    with pytest.raises(ValueError, match="unknown state"):
        notebook.validate(tmp_path)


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
    from vc_notebook.catalog import Library
    selected = Library(root).comparison("sweep", "two")["images"]
    assert [im["label"] for im in selected] == ["b", "a"]
    (newer / "results/two.json").write_text('{"images":["../a/images/control.png"]}')
    with pytest.raises(ValueError):
        notebook.validate(root)


def test_families_coexist_with_flat_studies_and_stop_at_experiment_boundaries(tmp_path):
    archive = tmp_path / "experiments"
    flat = archive / "flat"
    family = archive / "voxel-reconstruction"
    nested = family / "test"
    book(flat / "experiment.ipynb")
    book(nested / "experiment.ipynb", metadata={"id": "tv"})
    gray(nested / "images" / "slice.png")
    gray(family / "images-only" / "images" / "slice.png")
    for parent in (flat, nested, archive / "empty"):
        for name in ("runs", "scripts", "data", ".private"):
            book(parent / name / "secret.ipynb")
    (family / "alias").symlink_to(flat)
    (archive / "hidden-alias").symlink_to(family)
    book(archive / ".hidden" / "x" / "experiment.ipynb")
    native = notebook.discover(tmp_path)
    assert [(e.family, e.directory) for e in native.experiments] == [
        ("", "experiments/flat"),
        ("voxel-reconstruction", "experiments/voxel-reconstruction/images-only"),
        ("voxel-reconstruction", "experiments/voxel-reconstruction/test"),
    ]
    index = notebook.validate(tmp_path)
    assert {f["id"]: (f["title"], f["count"]) for f in index["families"]} == {
        "": ("Other experiments", 1), "voxel-reconstruction": ("Voxel reconstruction", 2)}
    assert {e["id"]: e["family"] for e in index["experiments"]} == {
        "tv": "voxel-reconstruction", "images-only": "voxel-reconstruction", "flat": ""}
    assert notebook.validate(nested)["families"] == []


def test_family_names_disambiguate_default_ids_but_explicit_ids_must_be_unique(tmp_path):
    from vc_notebook.catalog import Library
    for family in ("a", "b"):
        page = tmp_path / "experiments" / family / "repeat" / "experiment.ipynb"
        book(page)
    library = Library(tmp_path)
    assert set(library.entries) == {"a/repeat", "b/repeat"}
    assert library.canonical("experiments/repeat/experiment.ipynb") not in library.pages
    for path in tmp_path.glob("experiments/*/*/experiment.ipynb"):
        book(path, metadata={"id": "repeat"})
    with pytest.raises(ValueError, match="duplicate experiment id"):
        notebook.validate(tmp_path)


@contextmanager
def running(root, *, keep=False, **kwargs):
    from vc_notebook.runner import stop_kernels
    pytest.importorskip("markdown_it")
    pytest.importorskip("pygments")
    with notebook.make_server(root, port=0, **kwargs) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()

        def get(path, status=200, *, headers=None, method="GET", body=None):
            conn = HTTPConnection(*server.server_address, timeout=30)
            try:
                conn.request(method, path, body=body, headers=headers or {})
                response = conn.getresponse()
                data = response.read()
                assert response.status == status, (path, response.status, data[:256])
                return response.headers, data
            finally:
                conn.close()

        get.port = server.server_port
        try:
            yield get
        finally:
            if not keep:
                stop_kernels(root)
            server.shutdown()
            thread.join()


def test_family_links_and_legacy_flat_bookmarks(tmp_path):
    name = "experiments/voxel-priors/study"
    folder = tmp_path / name
    book(tmp_path / "NOTEBOOK.ipynb", cells=[markdown(
        "[Current](experiments/voxel-priors/study/experiment.ipynb) "
        "[Original](experiments/study/experiment.ipynb#results)")])
    book(folder / "experiment.ipynb", metadata={"id": "tv"}, cells=[
        markdown("# Study\n[Return](../../../NOTEBOOK.ipynb)\n![Slice](images/slice.png)")])
    gray(folder / "images/slice.png")
    gray(folder / "data/slice.png")
    with running(tmp_path) as get:
        catalog = json.loads(get("/api/catalog")[1])
        assert catalog["experiments"][0]["family"] == "voxel-priors"
        html = json.loads(get("/api/page?path=NOTEBOOK.ipynb")[1])["html"]
        assert html.count('href="/experiment/tv') == 2 and "/experiment/tv#results" in html
        page = json.loads(get("/api/page?path=experiments/study/experiment.ipynb")[1])
        assert 'href="/notebook"' in page["html"]
        assert get("/files/experiments/study/images/slice.png")[1] == (folder / "images/slice.png").read_bytes()
        assert get(f"/files/{name}/images/slice.png")[1] == (folder / "images/slice.png").read_bytes()
        run = json.loads(get("/api/comparison?experiment=tv&run=images")[1])
        assert run["images"][0]["src"] == f"/files/{name}/images/slice.png"
        for path in ("data/slice.png", "images/%2e%2e/data/slice.png", "images/.private.png"):
            get("/files/experiments/study/" + path, 404)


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


def test_raster_cache_and_etag_invalidation(tmp_path, monkeypatch):
    path = tmp_path / "images" / "cached.tif"
    first = np.arange(520 * 520, dtype=np.float32).reshape(520, 520)
    notebook.save_image(path, first)
    opens = 0
    real_open = images.open

    def counting_open(p):
        nonlocal opens
        opens += 1
        return real_open(p)

    monkeypatch.setattr(images, "open", counting_open)
    with running(tmp_path) as get:
        url = "/files/images/cached.tif?raster=1&step=1&x=0&y=0"
        h1, b1 = get(url)
        assert opens == 1
        assert b1 == first[:512, :512].tobytes()
        # Second request hits server-side LRU cache without re-opening the TIFF.
        h2, b2 = get(url)
        assert opens == 1
        assert b2 == b1 and h2["ETag"] == h1["ETag"]
        # Conditional request returns 304 without decoding or resending pixels.
        get(url, 304, headers={"If-None-Match": h1["ETag"]})
        assert opens == 1
        # Updating the TIFF on disk invalidates the cache key and ETag.
        second = first + 1.0
        notebook.save_image(path, second)
        h3, b3 = get(url)
        assert opens == 2
        assert h3["ETag"] != h1["ETag"]
        assert b3 == second[:512, :512].tobytes()


def test_hardlink_cross_experiment_raster_cache_sharing(tmp_path, monkeypatch):
    import os

    exp_a = tmp_path / "experiments" / "a"
    exp_b = tmp_path / "experiments" / "b"
    book(exp_a / "experiment.ipynb", metadata={"id": "exp-a"})
    book(exp_b / "experiment.ipynb", metadata={"id": "exp-b"})
    src = exp_a / "images" / "dense.tif"
    dst = exp_b / "images" / "dense.tif"
    data = np.arange(520 * 520, dtype=np.float32).reshape(520, 520)
    notebook.save_image(src, data)
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)

    opens = 0
    real_open = images.open

    def counting_open(p):
        nonlocal opens
        opens += 1
        return real_open(p)

    monkeypatch.setattr(images, "open", counting_open)
    with running(tmp_path) as get:
        comp_a = json.loads(get("/api/comparison?experiment=exp-a&run=images")[1])
        comp_b = json.loads(get("/api/comparison?experiment=exp-b&run=images")[1])
        key_a = comp_a["images"][0]["cacheKey"]
        key_b = comp_b["images"][0]["cacheKey"]
        assert key_a and key_a == key_b

        h1, b1 = get("/files/experiments/a/images/dense.tif?raster=1")
        assert opens == 1
        h2, b2 = get("/files/experiments/b/images/dense.tif?raster=1")
        assert opens == 1
        assert b2 == b1 and h2["ETag"] == h1["ETag"]


def test_catalog_exposes_last_updated_timestamp(tmp_path):
    import os

    older = tmp_path / "experiments" / "fam" / "older"
    newer = tmp_path / "experiments" / "fam" / "newer"
    book(older / "experiment.ipynb", metadata={"id": "exp-older", "date": "2026-01-01T10:00:00Z"})
    book(newer / "experiment.ipynb", metadata={"id": "exp-newer", "date": "2026-01-05T10:00:00Z"})
    # Make older's results file have a newer mtime than newer's files
    (older / "results").mkdir()
    res = older / "results" / "metrics.csv"
    res.write_text("a,b\n1,2\n")
    os.utime(older / "experiment.ipynb", (1_700_000_000, 1_700_000_000))
    os.utime(newer / "experiment.ipynb", (1_700_000_100, 1_700_000_100))
    os.utime(res, (1_700_005_000, 1_700_005_000))

    with running(tmp_path) as get:
        cat = json.loads(get("/api/catalog")[1])
        by_id = {e["id"]: e for e in cat["experiments"]}
        assert by_id["exp-older"]["updated"] > by_id["exp-newer"]["updated"]
        assert by_id["exp-older"]["date"] < by_id["exp-newer"]["date"]


def test_uint16_pyramid_tiff_write_check_and_fast_serve(tmp_path):
    rng = np.random.default_rng(42)
    src = rng.uniform(-0.05, 0.9, size=(2560, 2560)).astype(np.float32)
    u16, scale, offset = notebook.to_uint16(src, -0.1, 1.5)
    path = tmp_path / "images" / "pyr_u16.tif"
    notebook.save_image(path, u16, pixel_um=2.396, pyramid=True, scale=scale, offset=offset)
    notebook.check_image(path)

    # Level 0 decoded via vc_reader matches bit-for-bit
    decoded = images.read(path)
    assert decoded.dtype == np.uint16 and decoded.shape == u16.shape
    np.testing.assert_array_equal(decoded, u16)
    reconstructed = decoded.astype(np.float64) * scale + offset
    assert float(np.max(np.abs(reconstructed - src))) < scale

    # Verify built-in reduced-resolution overview IFD exists
    with tifffile.TiffFile(path) as tf:
        assert len(tf.pages) == 2
        assert tf.pages[0].shape == (2560, 2560) and int(tf.pages[0].subfiletype) == 0
        assert tf.pages[1].shape == (1280, 1280) and int(tf.pages[1].subfiletype) == 1

    # Server uses pyramid IFD for overview and passes scale/offset in X-Raster
    with running(tmp_path) as get:
        h_ov, b_ov = get("/files/images/pyr_u16.tif?raster=1")
        info = json.loads(h_ov["X-Raster"])
        assert info["width"] == 2560 and info["height"] == 2560
        assert info["step"] == 2 and info["rows"] == 1280 and info["cols"] == 1280
        assert info["dtype"] == "<u2"
        assert info["scale"] == pytest.approx(scale, rel=1e-12)
        assert info["offset"] == pytest.approx(offset, rel=1e-12)
        ov_arr = np.frombuffer(b_ov, dtype=np.uint16).reshape(1280, 1280)
        # Box-averaged 2x overview matches uint16 half-away-from-zero mean of 2x2 blocks
        expected_ov = np.floor(u16.reshape(1280, 2, 1280, 2).mean(axis=(1, 3)) + 0.5).astype(np.uint16)
        np.testing.assert_array_equal(ov_arr, expected_ov)

        # Native step=1 tile matches exact level-0 pixels
        h_t1, b_t1 = get("/files/images/pyr_u16.tif?raster=1&step=1&x=512&y=1024")
        t1 = np.frombuffer(b_t1, dtype=np.uint16).reshape(512, 512)
        np.testing.assert_array_equal(t1, u16[1024:1536, 512:1024])

    # Unrelated multi-page stack (subfiletype=0 on page 1) is still rejected by check_image
    bad = tmp_path / "images" / "bad_stack.tif"
    with tifffile.TiffWriter(bad) as tw:
        tw.write(u16[:64, :64], compression="deflate", predictor=2, photometric="minisblack")
        tw.write(u16[:64, :64], compression="deflate", predictor=2, photometric="minisblack")
    with pytest.raises(ValueError, match="one grayscale slice"):
        notebook.check_image(bad)


def test_opt_in_cell_execution_security_and_jupyter_kernel(tmp_path):
    import re
    import sys

    page = tmp_path / "experiments" / "exec-demo" / "experiment.ipynb"
    book(
        page,
        metadata={"id": "exec-demo", "title": "Exec demo"},
        cells=[
            markdown("# Exec demo"),
            dict(id="c1", cell_type="code", metadata={}, execution_count=None, outputs=[],
                 source=["x = 6 * 7\n", "print('hello', x)\n"]),
            dict(id="c2", cell_type="code", metadata={}, execution_count=None, outputs=[],
                 source=["x + 1\n"]),
        ],
    )
    (tmp_path / "NOTE.md").write_text("# Plain markdown\n")

    # Default server has execution disabled
    with running(tmp_path) as get:
        cat = json.loads(get("/api/catalog")[1])
        assert cat["execEnabled"] is False
        assert json.loads(get("/api/envs")[1]) == {"enabled": False, "envs": []}
        get("/api/exec", 501, method="POST", body=b"{}")

    # With allow_exec=True, enforce CSRF token + Origin + Host and execute stateful cells
    with running(tmp_path, allow_exec=True, pythons=[f"testpy={sys.executable}"]) as get:
        cat = json.loads(get("/api/catalog")[1])
        assert cat["execEnabled"] is True
        _, html_bytes = get("/experiment/exec-demo")
        m = re.search(r'<meta name="vc-exec-token" content="([^"]+)">', html_bytes.decode("utf-8"))
        assert m, "Expected injected CSRF token meta tag"
        token = m.group(1)

        envs = json.loads(get("/api/envs")[1])
        assert envs["enabled"] is True and envs["envs"]
        env_id = envs["envs"][0]["id"]

        rel = "experiments/exec-demo/experiment.ipynb"
        payload = json.dumps({"path": rel, "cells": [1], "env": env_id, "wait": True}).encode("utf-8")

        # Missing/wrong token or foreign Origin rejected with 403
        get("/api/exec", 403, method="POST", body=payload, headers={"Content-Type": "application/json"})
        get("/api/exec", 403, method="POST", body=payload,
            headers={"Content-Type": "application/json", "X-VC-Token": "wrong"})
        get("/api/exec", 403, method="POST", body=payload,
            headers={"Content-Type": "application/json", "X-VC-Token": token, "Origin": "https://evil.example"})

        # Non-notebook file rejected
        bad_payload = json.dumps({"path": "NOTE.md", "cells": [0], "env": env_id, "wait": True}).encode("utf-8")
        get("/api/exec", 400, method="POST", body=bad_payload,
            headers={"Content-Type": "application/json", "X-VC-Token": token})

        # Execute cell 1 then cell 2: state persists across cells
        hdrs = {"Content-Type": "application/json", "X-VC-Token": token}
        st1 = json.loads(get("/api/exec", 200, method="POST", body=payload, headers=hdrs)[1])
        assert st1["running"] is False and st1["error"] is None

        payload2 = json.dumps({"path": rel, "cells": [2], "env": env_id, "wait": True}).encode("utf-8")
        st2 = json.loads(get("/api/exec", 200, method="POST", body=payload2, headers=hdrs)[1])
        assert st2["running"] is False and st2["error"] is None

        saved = json.loads(page.read_text(encoding="utf-8"))
        assert saved["cells"][1]["execution_count"] == 1
        assert "hello 42" in "".join(saved["cells"][1]["outputs"][0]["text"])
        assert saved["cells"][2]["execution_count"] == 2
        res_out = [o for o in saved["cells"][2]["outputs"] if o["output_type"] == "execute_result"]
        assert res_out and "43" in "".join(res_out[0]["data"]["text/plain"])

        rendered = json.loads(get("/api/page?" + urlencode({"path": rel}))[1])["html"]
        assert "hello 42" in rendered and "43" in rendered and 'data-cell-index="1"' in rendered

        # Restart kernel resets state so re-running cell 2 raises NameError
        restart_body = json.dumps({"path": rel}).encode("utf-8")
        get("/api/restart", 200, method="POST", body=restart_body, headers=hdrs)
        get("/api/exec", 200, method="POST", body=payload2, headers=hdrs)
        saved_after = json.loads(page.read_text(encoding="utf-8"))
        errs = [o for o in saved_after["cells"][2]["outputs"] if o["output_type"] == "error"]
        assert errs and errs[0]["ename"] == "NameError"


def test_worker_streams_interrupts_and_reports(tmp_path):
    import sys
    import time
    from threading import Timer
    from vc_notebook.kernel import _WorkerSession, _worker_command

    seen = []
    worker = _WorkerSession(sys.executable, tmp_path)
    try:
        count, out = worker.execute("import os, time\nprint('first', flush=True)\ntime.sleep(.3)\nprint('second')\n7 * 6",
                                    on_output=lambda _, o: seen.append((time.monotonic(), "".join(o[0]["text"]))))
        assert count == 1 and [o["output_type"] for o in out] == ["stream", "execute_result"]
        assert out[0]["text"] == ["first\n", "second\n"] and out[1]["data"]["text/plain"] == "42"
        assert seen[-1][0] - next(t for t, text in seen if text.startswith("first")) > .2      # shown before the cell ended
        _, out = worker.execute("os.write(1, b'from compiled code\\n'); x = 5; x;")      # past sys.stdout, and no value after ';'
        assert all(o["output_type"] == "stream" for o in out)
        Timer(.4, worker.interrupt).start()
        began = time.monotonic()
        _, out = worker.execute("time.sleep(20)")
        assert out[-1]["ename"] == "KeyboardInterrupt" and time.monotonic() - began < 5
        _, out = worker.execute("x")
        assert out[-1]["data"]["text/plain"] == "5"      # the variables outlive the interrupt
        _, out = worker.execute("def f():\n    return 1 / 0\nf()")
        trace = "\n".join(out[-1]["traceback"])
        assert out[-1]["ename"] == "ZeroDivisionError" and "return 1 / 0" in trace and "<string>" not in trace
        _, out = worker.execute("os._exit(3)")
        assert out[-1]["ename"] == "KernelDied"
        assert worker.execute("1")[1][-1]["ename"] == "KernelDied"
    finally:
        worker.shutdown()
    assert worker.proc.poll() is not None

    worker = _WorkerSession(sys.executable, tmp_path)
    Timer(.5, worker.shutdown).start()      # ends within a cell: a remote job must not go on alone
    assert worker.execute("import time; time.sleep(20)")[1][-1]["ename"] == "KernelDied"

    command = _worker_command("ssh://me@gpubox:2222/opt/my env/python")
    assert command[0] == "ssh" and command[-2] == "me@gpubox" and command[-1].startswith("'/opt/my env/python' -u -c ")
    assert command[command.index("-p") + 1] == "2222"
    for bad in ("ssh://gpubox", "ssh:///python", "ssh://-oProxyCommand=x/python"):
        with pytest.raises(ValueError):
            _worker_command(bad)


def test_run_a_notebook_records_where_cells_ran(tmp_path, monkeypatch):
    import sys
    from vc_notebook import kernel

    monkeypatch.setattr(kernel, "_has_ipykernel", lambda python: False)
    page = tmp_path / "experiments" / "a" / "experiment.ipynb"
    code = lambda i, source: dict(id=i, cell_type="code", metadata={}, execution_count=9, outputs=[dict(output_type="stream", name="stdout", text=["old\n"])], source=source)
    book(page, metadata={"id": "a", "title": "A"}, cells=[markdown("# A"), code("one", "x = 1; print('new')"), code("two", "raise ValueError(x)"), code("three", "x")])
    lines, name = [], "experiments/a/experiment.ipynb"
    assert kernel.run_notebook(tmp_path, name, "here", [f"Here={sys.executable}"], lines.append) is False
    one, two, three = json.loads(page.read_text())["cells"][1:]
    assert one["outputs"][0]["text"] == ["new\n"] and one["execution_count"] == 1
    assert one["metadata"]["vc_notebook"]["environment"] == "Here" and one["metadata"]["vc_notebook"]["seconds"] >= 0
    assert two["outputs"][0]["ename"] == "ValueError"
    assert three["outputs"][0]["text"] == ["old\n"] and "vc_notebook" not in three["metadata"]      # stopped at the failure
    assert any("ValueError: 1" in text for text in lines)
    with running(tmp_path) as get:
        html = json.loads(get("/api/page?" + urlencode({"path": name}))[1])["html"]
        assert "Here · " in html and "edited since" not in html
        saved = json.loads(page.read_text()); saved["cells"][1]["source"] = "x = 2"; page.write_text(json.dumps(saved))
        assert "edited since it ran" in json.loads(get("/api/page?" + urlencode({"path": name}))[1])["html"]
    with pytest.raises(ValueError, match="No environment"):
        kernel.run_notebook(tmp_path, name, "elsewhere", [])


def code(i, source):
    return dict(id=i, cell_type="code", metadata={}, execution_count=None, outputs=[], source=source)


@pytest.mark.parametrize("kind", ["python", "jupyter"])
def test_cells_show_check_and_publish(tmp_path, monkeypatch, kind):
    from vc_notebook import kernel
    from vc_notebook.catalog import Library

    if kind == "python":
        monkeypatch.setattr(kernel, "_has_ipykernel", lambda python: False)
    else:
        pytest.importorskip("jupyter_client")
        pytest.importorskip("ipykernel")
    page, name = tmp_path / "experiments" / "a" / "experiment.ipynb", "experiments/a/experiment.ipynb"
    book(tmp_path / "NOTEBOOK.ipynb", cells=[markdown("# Study")])
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    book(page, metadata={"id": "a", "title": "A"}, cells=[
        markdown("# A"),
        code("show", f"import base64\nclass Plot:\n    def _repr_png_(self): return base64.b64decode('{png}')\ndisplay(Plot())\nmarkdown('| a |\\n| - |\\n| **b** |')\nPlot()"),
        code("rows", "table([{'run': 'a_b|<i>', 'error': .5}], {'run': 'Run', 'error': 'Error'})"),
        code("publish", "import numpy as np\nimage = np.arange(12, dtype='f4').reshape(3, 4)\npublish_image('images/one.tif', image, pixel_um=2.4)\n"
                        "publish_image('images/two.tif', image + 1)\npublish_file('results/scores.json', {'x': [1, 2]})\n"
                        "publish_comparison('slices', 'Slices', ['images/one.tif', {'src': 'images/two.tif', 'label': 'Second'}], window={'level': 5, 'width': 10})"),
        code("refuse", "for path in ('../x.json', '/tmp/x.json', 'experiment.ipynb', 'results/x.py', 'results/../../x.json'):\n"
                       "    try: publish_file(path, 'x'); print('published', path)\n    except RuntimeError as e: print('refused')\n"
                       "try: publish_comparison('gone', 'Gone', ['images/none.tif'])\nexcept RuntimeError as e: print(e)"),
        code("pass", "check('near one', [0.99, 1.02], .9, 1.1); check('only noted', 3, high=2, stop=False)"),
        code("fail", "check('noise', 0.5, .9, 1.1)"),
        code("after", "print('must not run')")])
    assert kernel.run_notebook(tmp_path, name, "here", [f"Here={sys.executable}"], lambda text: None) is False
    saved = json.loads(page.read_text())
    out = {c.get("id"): c.get("outputs") for c in saved["cells"]}
    assert ["image/png" in o["data"] for o in out["show"]] == [True, False, True] and "text/markdown" in out["show"][1]["data"]
    assert all(o["output_type"] != "error" for o in out["publish"]), out["publish"]
    assert np.array_equal(images.read(page.parent / "images" / "two.tif"), np.arange(1, 13, dtype="f4").reshape(3, 4))
    assert json.loads((page.parent / "results" / "scores.json").read_text()) == {"x": [1, 2]}
    text = "".join("".join(o["text"]) for o in out["refuse"])
    assert text.count("refused") == 5 and "published" not in text.replace("is not published yet", "") and "none.tif is not published" in text
    assert out["fail"][-1]["ename"] == "CheckFailed" and out["after"] == []
    library = Library(tmp_path)
    assert [i["label"] for i in library.comparison("a", "slices")["images"]] == ["one", "Second"] and not library.errors
    assert not [p for p in page.parent.rglob("*") if p.name.endswith(".tmp")]
    with running(tmp_path) as get:
        html = json.loads(get("/api/page?" + urlencode({"path": name}))[1])["html"]
        assert html.count('class="check passed"') == 1 and html.count('class="check failed"') == 2 and html.count("check stopped") == 1
        assert "expected 0.9 to 1.1" in html and "<strong>b</strong>" in html
        assert "<td>a_b|&lt;i&gt;</td>" in html and '<td style="text-align:right">0.5000</td>' in html


def test_table_from_plain_data():
    from vc_notebook.cells import table_data

    lines = lambda *a, **k: table_data(*a, **k)["text/plain"].split("\n")
    marked = table_data([{"run": "a_b|*c*", "fit": .64, "n": 3}, {"run": "x", "fit": None, "late": True}])["text/markdown"].split("\n")
    assert marked == ["| run | fit | n | late |", "| --- | ---: | ---: | --- |", "| a\\_b\\|\\*c\\* | 0.6400 | 3 |  |", "| x |  |  | True |"]
    assert lines([[1, 2.5], [10, 123456.7]], ["n", "size"]) == [" n    size", " 1   2.500", "10  123457"]
    assert lines({"fit": {"a": 1, "b": 2}, "fbp": {"a": 3, "b": 4}}, {"b": "Best"}) == ["     Best", "fit     2", "fbp     4"]
    assert lines(np.array([[1., 2.]], "f4"), ["x", "y"], digits=2) == ["  x    y", "1.0  2.0"] and lines({"a": np.float32(.5)}, ["", "v"])[1] == "a  0.5000"
    for bad in (([{"a": 1}], ["b"]), ([[1, 2], [3]],), ([[1, 2]], ["one"]), ([],), ([{"a": 1}, [2]],)):
        with pytest.raises(ValueError, match="table"):
            table_data(*bad)
    pd = pytest.importorskip("pandas")
    assert lines(pd.DataFrame({"a": [1, 2]}, index=["x", "y"])) == ["   a", "x  1", "y  2"] and lines(pd.DataFrame({"a": [1]})) == ["a", "1"]


def test_rule_is_set_first_and_judges_published_results(tmp_path):
    from vc_notebook import kernel
    from vc_notebook.catalog import Library

    page, name = tmp_path / "experiments" / "a" / "experiment.ipynb", "experiments/a/experiment.ipynb"
    book(page, metadata={"id": "a", "title": "A"}, cells=[markdown("# A"), code("work", "publish_file('results/scores.json', {'fit': 3, 'fbp': 2})")])
    rule = lambda: Library(tmp_path).entries["a"]["rule"]
    cell = lambda: next(c for c in json.loads(page.read_text())["cells"] if c.get("id") == "rule")
    recheck = lambda: kernel.check_rule(tmp_path, name, lambda text: None)
    with running(tmp_path, allow_exec=True, pythons=[f"Here={sys.executable}"]) as get:
        token = re.search(r'vc-exec-token" content="([^"]+)"', get("/notebook")[1].decode())[1]
        post = lambda url, status, **body: get(url, status, method="POST", body=json.dumps(body).encode(), headers={"X-VC-Token": token})[1]
        send = lambda source, status=200: post("/api/rule", status, experiment="a", source=source)
        assert rule() is None
        assert b"Line 1" in send("1 +", 400)
        send("s = results['scores']\ns['fit'] > 1.2 * s['fbp']")
        assert [c.get("id") for c in json.loads(page.read_text())["cells"]] == ["heading", "rule", "work"]
        assert rule()["verdict"] == "unchecked" and rule()["defined"] and rule()["after_results"] is False
        env = json.loads(get("/api/envs")[1])["envs"][0]["id"]
        run = lambda *cells: json.loads(post("/api/exec", 200, path=name, cells=cells, env=env, wait=True))
        assert run(1)["error"] is None and rule()["verdict"] == "error" and "there are: none" in cell()["outputs"][-1]["evalue"]
        assert run(2)["error"] is None and rule()["verdict"] == "passed"      # checked by itself after the cells have run
        assert json.loads(get("/api/catalog")[1])["experiments"][0]["rule"]["verdict"] == "passed"
        html = json.loads(get("/api/page?" + urlencode({"path": name}))[1])["html"]
        assert "code rule" in html and "before there were results" in html and 'class="verdict passed"' in html
        (page.parent / "results" / "scores.json").write_text('{"fit": 1, "fbp": 2}')
        assert rule()["verdict"] == "changed"
        assert recheck() == "failed" and rule()["verdict"] == "failed"
        send("check('fit', results['scores']['fit'], high=1); check('fbp', results['scores']['fbp'], 2, 2); table(results['scores'])")
        assert rule()["verdict"] == "changed" and rule()["after_results"] is True
        assert recheck() == "passed" and len(cell()["outputs"]) == 3
        for source, said in (("results['scores']['fit']", "not true or false"), ("x = 1", "judged nothing"), ("results['none']", "there are: scores"), ("import os; os._exit(1)", "without a verdict")):
            send(source)
            assert recheck() == "error" and said in cell()["outputs"][-1]["evalue"]
        send("")
        assert rule() is None and len(json.loads(page.read_text())["cells"]) == 2
    saved = json.loads(page.read_text())
    saved["cells"] += [dict(code(i, "True"), metadata={"tags": ["rule"]}) for i in ("r1", "r2")]
    page.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="one rule"):
        notebook.validate(tmp_path)


def test_check_judges_values():
    from vc_notebook.cells import judge

    passed = lambda *a, **k: judge("x", *a, **k)["passed"]
    assert passed(1, 1, 1) and passed(np.array([[1., 2.], [3., 4.]]), 1, 4) and passed(True) and passed(5, low=2)
    assert not passed(np.array([1., np.nan]), 0, 2) and not passed(float("nan")) and not passed([]) and not passed([1, 0]) and not passed(3, high=2)
    assert judge("x", list(range(20)), 0)["value"].endswith("11, …]")


def test_kernels_outlive_the_viewer(tmp_path):
    from vc_notebook.runner import stop_kernels

    page, name = tmp_path / "experiments" / "a" / "experiment.ipynb", "experiments/a/experiment.ipynb"
    book(page, metadata={"id": "a", "title": "A"}, cells=[
        code("long", "import os, time\nfrom pathlib import Path\nx = 5\nprint('begun', flush=True)\nwhile not Path('go').exists(): time.sleep(.05)\nprint('done')"), code("later", "x")])

    def send(get, path, **body):
        token = re.search(r'vc-exec-token" content="([^"]+)"', get("/notebook")[1].decode())[1]
        return json.loads(get(path, 200, method="POST", body=json.dumps(dict(body, path=name)).encode(), headers={"X-VC-Token": token})[1])

    status = lambda get: json.loads(get("/api/exec/status?" + urlencode({"path": name}))[1])
    with running(tmp_path, keep=True, allow_exec=True, pythons=[f"First={sys.executable}"]) as get:
        env = json.loads(get("/api/envs")[1])["envs"][0]
        assert send(get, "/api/exec", cells=[0, 1], env=env["id"])["running"]
        until = time.monotonic() + 20
        while "begun" not in page.read_text().split('"source"')[0] and time.monotonic() < until:
            time.sleep(.05)
    try:
        with running(tmp_path, allow_exec=True) as get:      # another viewer, after the first one ended
            assert status(get)["running"] and status(get)["cell_index"] == 0
            assert env in json.loads(get("/api/envs")[1])["envs"]
            (page.parent / "go").touch()
            while status(get)["running"] and time.monotonic() < until:
                time.sleep(.05)
            first, second = json.loads(page.read_text())["cells"]
            assert "".join(first["outputs"][0]["text"]) == "begun\ndone\n" and "".join(second["outputs"][0]["data"]["text/plain"]) == "5"
            get("/api/exec/status?" + urlencode({"path": "experiments/none.ipynb"}), 404)
    finally:
        assert stop_kernels(tmp_path) == []      # ended with the second viewer's test


def test_gpu_queue_waits_for_the_turn_and_for_memory(tmp_path):
    from vc_notebook import cells

    index, lock = 97, Path("/tmp/vc_notebook-gpu97.lock")
    (tmp_path / "free").write_text("4096")
    tool = tmp_path / "nvidia-smi"
    tool.write_text(f"#!/bin/sh\ncase \"$*\" in *compute-apps*) echo '1, 20480, /opt/other/python';; *) cat {tmp_path}/free;; esac\n")
    tool.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:" + os.environ["PATH"])
    run = lambda *command: subprocess.Popen([sys.executable, cells.__file__, "--gpu", str(index), "--free", "8", *command], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        first = run("--", "sh", "-c", f"echo first >> {tmp_path}/order; sleep 1; echo end >> {tmp_path}/order")
        time.sleep(1)
        assert not (tmp_path / "order").exists()      # 4 GB are free
        (tmp_path / "free").write_text("10240")
        until = time.monotonic() + 15
        while not (tmp_path / "order").exists() and time.monotonic() < until:
            time.sleep(.05)
        second = run("--", "sh", "-c", f"echo second >> {tmp_path}/order")
        assert "needs 8 GB, used by 20.0 GB python (1)" in first.communicate(timeout=20)[1]
        assert "another cell or job has its turn" in second.communicate(timeout=20)[1]
        assert (tmp_path / "order").read_text().split() == ["first", "end", "second"]
        (tmp_path / "free").write_text("1024")
        assert run("--timeout", "1", "--", "true").wait(timeout=20) != 0
    finally:
        lock.unlink(missing_ok=True)


def test_image_id_enforcement_and_cross_comparison_consistency(tmp_path):
    import os

    exp_a = tmp_path / "experiments" / "a"
    exp_b = tmp_path / "experiments" / "b"
    img_a = exp_a / "images" / "slice_one.png"
    img_b = exp_b / "images" / "slice_one.png"
    gray(img_a)
    img_b.parent.mkdir(parents=True, exist_ok=True)
    os.link(img_a, img_b)
    gray(exp_a / "images" / "slice_two.png")

    # Consistent explicit IDs + matching labels across hardlinked comparisons pass validate()
    book(exp_a / "experiment.ipynb", metadata={
        "id": "exp-a",
        "comparisons": [{"id": "c1", "label": "A", "images": [
            {"id": "R01", "src": "images/slice_one.png", "label": "Sharp"},
            {"src": "images/slice_two.png", "label": "Default"},
        ]}],
    })
    book(exp_b / "experiment.ipynb", metadata={
        "id": "exp-b",
        "comparisons": [{"id": "c2", "label": "B", "images": [
            {"id": "R01", "src": "images/slice_one.png", "label": "Sharp"},
        ]}],
    })
    notebook.validate(tmp_path)
    from vc_notebook.catalog import Library
    comp = Library(tmp_path).comparison("exp-a", "c1")
    assert [im["id"] for im in comp["images"]] == ["R01", "slice_two"]

    # Conflicting label for the same explicit ID fails validate()
    book(exp_b / "experiment.ipynb", metadata={
        "id": "exp-b",
        "comparisons": [{"id": "c2", "label": "B", "images": [
            {"id": "R01", "src": "images/slice_one.png", "label": "Renamed"},
        ]}],
    })
    with pytest.raises(ValueError, match="conflicting labels"):
        notebook.validate(tmp_path)

    # Conflicting explicit ID for the same hardlinked file fails validate()
    book(exp_b / "experiment.ipynb", metadata={
        "id": "exp-b",
        "comparisons": [{"id": "c2", "label": "B", "images": [
            {"id": "R99", "src": "images/slice_one.png", "label": "Other"},
        ]}],
    })
    with pytest.raises(ValueError, match="conflicting image id/label"):
        notebook.validate(tmp_path)

    # Duplicate explicit ID within a single comparison fails validate()
    book(exp_b / "experiment.ipynb", metadata={"id": "exp-b"})
    book(exp_a / "experiment.ipynb", metadata={
        "id": "exp-a",
        "comparisons": [{"id": "c1", "label": "A", "images": [
            {"id": "R01", "src": "images/slice_one.png", "label": "One"},
            {"id": "R01", "src": "images/slice_two.png", "label": "Two"},
        ]}],
    })
    with pytest.raises(ValueError, match="duplicate image id"):
        notebook.validate(tmp_path)

    # Invalid whitespace ID fails validate()
    book(exp_a / "experiment.ipynb", metadata={
        "id": "exp-a",
        "comparisons": [{"id": "c1", "label": "A", "images": [
            {"id": "bad id", "src": "images/slice_one.png", "label": "One"},
        ]}],
    })
    with pytest.raises(ValueError, match="invalid image id"):
        notebook.validate(tmp_path)


def two_pages(root):
    """Page `a` publishes two slices; page `b` publishes one and borrows both of them."""
    for name in ("one", "two"):
        gray(root / "experiments/a/images" / f"{name}.png")
    gray(root / "experiments/b/images/one.png")
    book(root / "experiments/a/experiment.ipynb", metadata={"id": "a", "comparisons": [
        {"id": "main", "images": [{"src": "images/one.png", "label": "Secret one", "info": "FRC 0.9"},
                                  {"src": "images/two.png", "label": "Secret two", "ct": {"pitch": 2.4}}]}]})

    def ref(image):
        return {"ref": {"experiment": "a", "run": "main", "image": image}}

    comparison = {"id": "mix", "images": ["images/one.png", ref("one"), {**ref("two"), "label": "Renamed"}],
                  "regions": [{"id": "all", "box": [32, 16, 64, 32]}, {"id": "edge", "box": [8, 8, 8, 8]}],
                  "blind": {"question": "Which is sharper?", "regions": ["edge"]}}
    book(root / "experiments/b/experiment.ipynb", metadata={"id": "b", "comparisons": [comparison]},
         cells=[markdown("[Vote](/blind?experiment=b&run=mix)")])
    return comparison


def test_comparison_references_images_of_other_pages(tmp_path):
    from vc_notebook.catalog import Library
    comparison = two_pages(tmp_path)
    notebook.validate(tmp_path)
    shown = Library(tmp_path).comparison("b", "mix")["images"]
    assert [i["id"] for i in shown] == ["one", "one-2", "two"]
    assert [i["label"] for i in shown] == ["one", "Secret one", "Renamed"]
    assert [i["src"] for i in shown] == ["/files/experiments/" + p for p in (
        "b/images/one.png", "a/images/one.png", "a/images/two.png")]
    assert shown[2]["ct"] == {"pitch": 2.4}

    def broken(match, **change):
        book(tmp_path / "experiments/b/experiment.ipynb", metadata={"id": "b", "comparisons": [{**comparison, **change}]})
        with pytest.raises(ValueError, match=match):
            notebook.validate(tmp_path)

    broken("publishes no image", images=[{"ref": {"experiment": "a", "run": "main", "image": "none"}}])
    broken("unknown comparison", images=[{"ref": {"experiment": "c", "run": "main", "image": "one"}}])
    # A reference to a reference is refused, also when it is the comparison's own.
    broken("publishes no image", images=["images/one.png", {"ref": {"experiment": "b", "run": "mix", "image": "x"}, "id": "x"}])
    broken("either a ref", images=[{"src": "images/one.png", "ref": {"experiment": "a", "run": "main", "image": "one"}}])
    broken("unknown blind regions", blind={"regions": ["none"]})


def test_blind_votes_hide_identities_balance_pairs_and_persist(tmp_path):
    import csv
    import re

    root, votes = tmp_path / "study", tmp_path / "votes"
    two_pages(root)
    before = sorted(p for p in root.rglob("*"))
    query = "?experiment=b&run=mix"
    with running(root) as get:
        assert json.loads(get("/api/catalog")[1])["blindEnabled"] is False
        get("/blind" + query, 404)
        get("/api/blind" + query, 404)
        get("/api/blind/vote", 501, method="POST", body=b"{}")
    with running(root, votes=votes) as get:
        token = re.search(rb'vc-exec-token" content="([^"]+)"', get("/blind" + query)[1])[1].decode()
        page = json.loads(get("/api/page?path=experiments/b/experiment.ipynb")[1])
        assert 'href="/blind?experiment=b&amp;run=mix"' in page["html"]

        def cast(trial, choice, status=200, region="edge", headers={"X-VC-Token": token}):
            body = json.dumps(dict(trial=trial, choice=choice, region=region)).encode()
            return get("/api/blind/vote", status, method="POST", body=body, headers=headers)

        for n in range(6):
            _, body = get("/api/blind" + query)
            assert not re.search(rb'Secret|Renamed|images/|"one|"two|FRC', body)
            trial = json.loads(body)
            assert trial["question"] == "Which is sharper?" and trial["region"] == "edge"
            assert trial["progress"] == dict(votes=n, pairs=3, round=n // 3 + 1, done=n % 3, losing=0, cut=0)
            assert all(get(i["src"])[1].startswith(b"\x89PNG") for i in trial["images"])
            cast(trial["trial"], n % 3)
            cast(trial["trial"], 1, 404)  # one vote per trial
        trial = json.loads(get("/api/blind" + query + "&image=one&image=two&spot=all")[1])
        assert trial["progress"]["pairs"] == 1 and trial["region"] == "all"
        cast(trial["trial"], 1, 403, headers={})
        cast(trial["trial"], 3, 400)
        cast(trial["trial"], 1, 400, region="edge")
        cast(trial["trial"], 1, region=None)
        get("/api/blind" + query + "&image=one", 400)
        get("/api/blind" + query + "&image=one&image=none", 400)
        get("/blind/image/unknown.png", 404)
        # Votes alone do not enable execution.
        get("/api/exec", 404, method="POST", body=b'{"path":"experiments/b/experiment.ipynb","cells":[0]}',
            headers={"X-VC-Token": token})
        results = json.loads(get("/api/blind/results" + query)[1])
    rows = list(csv.DictReader((votes / "b--mix.csv").open(newline="")))
    assert len(rows) == 7 and [bool(r["winner"]) for r in rows] == [False, True, True] * 2 + [True]
    assert {r["region"] for r in rows[:6]} == {"edge"} and rows[6]["region"] == ""
    assert (results["votes"], results["decided"]) == (7, 5)
    assert results["first"] == sum(r["winner"] == r["image_1"] for r in rows)
    for image in results["images"]:
        mine = [r for r in rows if image["id"] in (r["image_1"], r["image_2"])]
        assert image["votes"] == len(mine) and image["wins"] == sum(r["winner"] == image["id"] for r in mine)
    assert {i["label"] for i in results["images"]} == {"one", "Secret one", "Renamed"}
    assert before == sorted(p for p in root.rglob("*"))
    # Votes outlive the server.
    with running(root, votes=votes) as get:
        assert json.loads(get("/api/blind" + query)[1])["progress"]["votes"] == 7


def test_blind_vote_cuts_consistent_losers_and_draws_ahead(tmp_path):
    from vc_notebook.blind import Ballots, losing
    from vc_notebook.catalog import Library

    assert [next(n for n in range(1, 40) if losing(k, n - k)) for k in range(3)] == [5, 8, 11]
    names = ["a", "b", "c", "bad"]
    for name in names:
        gray(tmp_path / "study/images" / f"{name}.png")
    library = Library(tmp_path / "study")
    vote = library.index["experiments"][0]["id"], "images"
    ballots = Ballots(tmp_path / "votes")

    def judge(trial):
        _, _, first, second, *_ = ballots.trials[trial["trial"]]
        choice = 0 if "bad" not in (first, second) else 1 if second == "bad" else 2
        return {first, second}, ballots.vote(trial["trial"], choice, None)

    # The pair drawn ahead is never the one on screen, and voting in between keeps rounds complete.
    trial, seen = ballots.trial(library, *vote), []
    for n in range(12):
        ahead = ballots.trial(library, *vote, after=trial["trial"])
        pair, progress = judge(trial)
        seen.append(frozenset(pair))
        assert progress["votes"] == n + 1
        trial = ahead
    assert len(set(seen[:6])) == len(set(seen[6:])) == 6
    assert progress["losing"] == 1 and progress["cut"] == 0
    progress = ballots.cut(trial["trial"])
    assert (progress["losing"], progress["cut"], progress["pairs"], progress["votes"]) == (0, 1, 3, 12)
    ballots = Ballots(tmp_path / "votes")  # a cut outlives the server
    for _ in range(6):
        trial = ballots.trial(library, *vote)
        assert "bad" not in judge(trial)[0]
    results = ballots.results(library, *vote)
    assert results["images"][-1]["id"] == "bad" and [i["cut"] for i in results["images"]] == [False] * 3 + [True]
    trial = ballots.trial(library, *vote, images=["a", "bad"])  # an explicit link to a cut image still works
    assert trial["progress"]["pairs"] == 1
    assert ballots.cut(ballots.trial(library, *vote)["trial"], restore=True)["pairs"] == 6


@pytest.mark.parametrize("dtype", ["uint16", "float32"])
def test_blind_rasters_without_a_pyramid_match_one(tmp_path, dtype):
    study = tmp_path / "study"
    data = np.random.default_rng(3).uniform(0, 60000, (3611, 3357)).astype(dtype)
    if dtype == "float32":
        data[100:103, 200:205] = np.nan
    notebook.save_image(study / "images/flat.tif", data)
    notebook.save_image(study / "images/pyramid.tif", data, pyramid=True)
    with running(study, votes=tmp_path / "votes") as get:
        name = json.loads(get("/api/catalog")[1])["experiments"][0]["id"]
        trial = json.loads(get("/api/blind?" + urlencode(dict(experiment=name, run="images")))[1])
        for tail in ("", "&step=1&x=512&y=512", "&step=2&x=3072&y=3072", "&step=2&x=0&y=0"):
            (h1, one), (h2, two) = [get(i["src"] + "?raster=1" + tail) for i in trial["images"]]
            a, b = [json.loads(h["X-Raster"]) for h in (h1, h2)]
            assert {k: a[k] for k in ("rows", "cols", "step", "dtype")} == {k: b[k] for k in ("rows", "cols", "step", "dtype")}
            one, two = [np.frombuffer(v, dtype=dtype).reshape(a["rows"], a["cols"]) for v in (one, two)]
            np.testing.assert_allclose(one, two, rtol=1e-6)


def test_large_tiffs_need_tiles_and_reduced_pages(tmp_path):
    data = np.zeros((40, 4097), dtype=np.uint16)
    good, flat, strips = [tmp_path / "images" / f"{n}.tif" for n in ("good", "flat", "strips")]
    notebook.save_image(good, data)
    with tifffile.TiffFile(good) as f:
        assert f.pages[0].is_tiled and len(f.pages) > 1
    notebook.save_image(tmp_path / "images/small.tif", data[:, :4096], pyramid=False)
    notebook.validate(tmp_path)
    with pytest.raises(ValueError, match="reduced-resolution"):
        notebook.save_image(flat, data, pyramid=False)
    images.write_tiff(flat, data, compression="deflate-predictor", tile=(256, 256))
    with pytest.raises(ValueError, match="needs reduced-resolution pages: images/flat.tif"):
        notebook.validate(tmp_path)
    with running(tmp_path) as get:  # still shown
        assert json.loads(get("/api/catalog")[1])["errors"] == []
        get("/files/images/flat.tif?raster=1")
    flat.unlink()
    images.write_tiff(strips, data, compression="deflate-predictor")
    with pytest.raises(ValueError, match="must be tiled"):
        notebook.validate(tmp_path)


def exported_script(path):
    """The arguments of a vcData call, read as a browser reads them."""
    text = path.read_bytes()
    assert text.startswith(b"vcData(") and text.endswith(b'");\n')
    head, data = text[7:-4].rsplit(b',"', 1) if path.parent.parent.name == "images" else (text[7:-6], b"")
    return json.loads(b"[" + head + b"]"), data


def shareable(root):
    rng = np.random.default_rng(4)
    ct = rng.normal(0.1, 0.02, (1100, 4200)).astype("f4")
    ct[5, 7], ct[600, 700], ct[0, 0] = np.nan, 900, -900
    raw = np.clip(ct, 0, 0.3)
    small = (ct[:300, :200] * 1e-8).astype("f4")
    labels = rng.integers(0, 2**16, (40, 30), dtype="u2")
    for family, name in (("one", "a"), ("two", "b")):
        folder = root / "experiments" / family / f"2026-12-21_1000_{name}"
        for image, values in dict(ct=ct, raw=raw, small=small, labels=labels).items():
            (folder / "images").mkdir(parents=True, exist_ok=True)
            notebook.save_image(folder / "images" / f"{image}.tif", values)
        window = dict(level=0.1, width=0.2, unit="cm⁻¹")
        runs = [dict(id=i, label=i, images=[dict(id=i, label=i, src=f"images/{i}.tif")], window=window | w)
                for i, w in dict(ct={}, small=dict(width=1e-9, level=0), labels=dict(width=9, level=5)).items()]
        book(folder / "notebook.ipynb", metadata=dict(id=name, title=name, comparisons=runs), cells=[
            markdown("[own](/view?experiment=a&run=ct) [other](/experiment/b) [tif](images/ct.tif) in /home/someone/x"),
            dict(id="c", cell_type="code", metadata={}, source="print('shown code')", outputs=[], execution_count=1)])
    return dict(ct=ct, small=small, labels=labels)


def test_pages_are_edited_in_place(tmp_path):
    page = tmp_path / "experiments/sample/experiment.ipynb"
    output = [{"output_type": "stream", "name": "stdout", "text": "2"}]
    code = dict(id="c", cell_type="code", metadata={}, source=["1 + 1"], outputs=output, execution_count=1)
    rule = dict(id="r", cell_type="code", metadata={"tags": ["rule"]}, source=["True"], outputs=[], execution_count=None)
    book(page, metadata={"id": "sample", "title": "Sample"}, cells=[markdown("# Sample\n\nOld."), code, rule])
    note = tmp_path / "conclusions/answer.md"
    note.parent.mkdir()
    note.write_text("# Answer\n\nNo.\n")
    rel = "experiments/sample/experiment.ipynb"

    with running(tmp_path) as get:                     # read-only by default
        get("/api/source?path=" + rel, 404)
        get("/api/edit", 501, method="POST", body=b"{}")

    with running(tmp_path, allow_exec=True) as get:
        token = re.search(r'vc-exec-token" content="([^"]+)"', get("/notebook")[1].decode())[1]
        headers = {"Content-Type": "application/json", "X-VC-Token": token}
        load = lambda path: json.loads(get("/api/source?path=" + path)[1])

        def save(path, cell, was, source, status=200, headers=headers):
            body = json.dumps(dict(path=path, cell=cell, was=was, source=source)).encode()
            return get("/api/edit", status, method="POST", body=body, headers=headers)[1]

        cells = load(rel)
        assert [(c["kind"], c["source"]) for c in cells] == [("markdown", "# Sample\n\nOld."), ("code", "1 + 1"), ("rule", "True")]
        save(rel, 0, cells[0]["digest"], "x", 403, {"Content-Type": "application/json"})
        digest = json.loads(save(rel, 0, cells[0]["digest"], "# Sample\n\nNew µ."))["digest"]
        assert digest == load(rel)[0]["digest"]
        save(rel, 0, cells[0]["digest"], "# Sample\n\nFrom an older copy.", 409)
        save(rel, 0, cells[0]["digest"], "# Sample\n\nNew µ.")          # the same text again is no conflict
        save(rel, 1, cells[1]["digest"], "1 + 2\n")
        save(rel, 2, cells[2]["digest"], "False", 400)
        save(rel, 9, cells[1]["digest"], "x", 409)
        saved = json.loads(page.read_text())["cells"]
        assert "".join(saved[0]["source"]) == "# Sample\n\nNew µ." and saved[1]["source"] == ["1 + 2\n"]
        assert saved[1]["outputs"] == output and saved[2]["source"] == ["True"]

        only, = load("conclusions/answer.md")
        save("conclusions/answer.md", 0, only["digest"], "# Answer\n\nYes.\n")
        assert note.read_text() == "# Answer\n\nYes.\n"
        assert json.loads(get("/api/catalog")[1])["conclusions"][0]["text"] == "Yes."
        note.write_text("# Answer\n\nMaybe.\n")
        save("conclusions/answer.md", 0, only["digest"], "# Answer\n\nNever.\n", 409)
        assert note.read_text() == "# Answer\n\nMaybe.\n"
        save("NOTHING.md", 0, only["digest"], "x", 404)
        assert not [p for p in tmp_path.rglob("*.tmp")]


def test_cells_are_moved_added_and_deleted(tmp_path):
    page = tmp_path / "experiments/sample/experiment.ipynb"
    output = [{"output_type": "stream", "name": "stdout", "text": "2"}]
    code = dict(id="c", cell_type="code", metadata={"k": 1}, source=["1 + 1"], outputs=output, execution_count=1)
    rule = dict(id="r", cell_type="code", metadata={"tags": ["rule"]}, source=["True"], outputs=[], execution_count=None)
    book(page, metadata={"id": "sample", "title": "Sample"}, cells=[markdown("# Sample"), code, rule])
    rel = "experiments/sample/experiment.ipynb"
    (tmp_path / "NOTE.md").write_text("# Note\n")
    cells = lambda: json.loads(page.read_text())["cells"]

    with running(tmp_path, allow_exec=True) as get:
        token = re.search(r'vc-exec-token" content="([^"]+)"', get("/notebook")[1].decode())[1]
        headers = {"Content-Type": "application/json", "X-VC-Token": token}

        # A page that was open while the viewer restarted: refused, then it reads the new token over the same connection.
        connection = HTTPConnection("127.0.0.1", get.port, timeout=30)
        connection.request("POST", "/api/cells", b'{"path": "x"}', {"X-VC-Token": "old"})
        reply = connection.getresponse()
        assert reply.status == 403 and reply.read()
        connection.request("GET", "/notebook")
        assert token in connection.getresponse().read().decode()
        connection.close()

        def arrange(was, order, status=200, path=rel):
            body = json.dumps(dict(path=path, was=[dict(id=c["id"], digest=c["digest"]) for c in was], cells=order)).encode()
            data = get("/api/cells", status, method="POST", body=body, headers=headers)[1]
            return json.loads(data) if status == 200 else data.decode()

        first = json.loads(get("/api/source?path=" + rel)[1])
        before = cells()
        for order in ([0, 0, 1, 2], [0, 1, 2, 3], [0, -1, 1, 2], [0, 1], [0, 1, 2, {"kind": "raw", "source": ""}]):      # [0, 1] drops the rule
            arrange(first, order, 400)
        arrange([dict(first[0], digest="other"), *first[1:]], [1, 0, 2], 409)
        arrange(first[:2], [1, 0], 409)
        arrange(first, [0, 1, 2, {"restore": "none"}], 409)
        arrange(first, [0], 400, "NOTE.md")
        assert cells() == before

        now = arrange(first, [2, 0, {"kind": "code", "source": "x = 1\ny = 2"}, 1])
        assert now["removed"] == {} and [c["id"] for c in now["cells"]] == [c.get("id") for c in cells()]
        assert [cells()[i] for i in (0, 1, 3)] == [before[2], before[0], before[1]]
        assert cells()[2]["source"] == ["x = 1\n", "y = 2"] and cells()[2]["outputs"] == []
        arrange(first, [0, 1, 2], 409)                     # from an older copy

        gone = arrange(now["cells"], [0, 1, 2])
        assert len(cells()) == 3
        back = arrange(gone["cells"], [0, {"restore": gone["removed"]["3"]}, 1, 2])
        assert cells()[1] == before[1] and len(back["cells"]) == 4      # with its output and metadata


def test_conclusions_are_listed_and_exported(tmp_path):
    from vc_notebook.catalog import Library
    from vc_notebook.export import export
    study = tmp_path / "study"
    shareable(study)
    book(study / "NOTEBOOK.ipynb", metadata=dict(title="Study", require_summary=True), cells=[markdown(
        "## Summary\n\n**Hypothesis.** a\n\n**Measurement.** b\n\n**Result.** c\n\n**Interpretation.** d")])
    (study / "conclusions").mkdir()
    (study / "conclusions/answer.md").write_text("# Is it better?\n\n**Yes.** See [the scan](../NOTEBOOK.ipynb),\nat every size.\n\n## Why\n\nMore.\n")
    library = Library(study)
    assert library.index["conclusions"] == [dict(page="conclusions/answer.md", title="Is it better?", text="Yes. See the scan, at every size.")]
    assert "conclusions/answer.md" in library.pages
    with pytest.raises(ValueError) as wrong:  # only the experiments lack the four-part summary
        library.validate()
    assert "experiments/" in str(wrong.value) and "conclusions" not in str(wrong.value)
    export(study, tmp_path / "all")
    (_, index), _ = exported_script(tmp_path / "all/content/data/catalog.js")
    assert index["catalog"]["conclusions"] == library.index["conclusions"]
    assert any("Is it better?" in p.read_text() for p in (tmp_path / "all/content/data").glob("page-*.js"))
    export(study, tmp_path / "one", families=["one"])
    (_, index), _ = exported_script(tmp_path / "one/content/data/catalog.js")
    assert index["catalog"]["conclusions"] == []

    # One page brings the experiments that it links to, and opens first.
    (study / "conclusions/other.md").write_text("# Other\n\n[a](../experiments/one/2026-12-21_1000_a/notebook.ipynb) [no](https://example.com/experiment/b)\n")
    r = export(study, tmp_path / "page", pages=["conclusions/other.md"])
    (_, index), _ = exported_script(tmp_path / "page/content/data/catalog.js")
    assert index["home"] == "/read/conclusions/other.md" and (r["pages"], r["comparisons"]) == (2, 3)
    assert [e["id"] for e in index["catalog"]["experiments"]] == ["a"] and [c["title"] for c in index["catalog"]["conclusions"]] == ["Other"]
    with pytest.raises(ValueError, match="no page"):
        export(study, tmp_path / "none", pages=["conclusions/missing.md"])

    # A whole study opens on the page that is asked for.
    export(study, tmp_path / "first", first="conclusions/other.md")
    (_, index), _ = exported_script(tmp_path / "first/content/data/catalog.js")
    assert index["home"] == "/read/conclusions/other.md" and len(index["catalog"]["experiments"]) == len(library.index["experiments"])
    with pytest.raises(ValueError, match="no page 'conclusions/missing.md' to open on"):
        export(study, tmp_path / "none", first="conclusions/missing.md")


def test_export_of_a_family_is_self_contained_and_bounded(tmp_path):
    from vc_notebook.export import export
    study, out = tmp_path / "study", tmp_path / "share"
    shareable(study)
    before = {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="no family 'three'; choose from one, two"):
        export(study, out, families=["three"])
    with pytest.raises(ValueError, match="outside the study"):
        export(study, study / "share")
    r = export(study, out, families=["one"], workers=2)
    assert before == {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="not empty"):
        export(study, out)
    assert (r["pages"], r["comparisons"], r["images"]) == (1, 3, 3)
    assert "/home/someone" in r["private"] and "/experiment/b" in r["dropped"]
    (_, index), _ = exported_script(out / "content/data/catalog.js")
    assert [e["id"] for e in index["catalog"]["experiments"]] == ["a"] and index["home"] == "/experiment/a"
    (_, page), _ = exported_script(out / "content/data/page-0.js")
    assert "shown code" in page["html"] and 'href="#/view?experiment=a&amp;run=ct"' in page["html"]
    assert "/experiment/b" not in page["html"] and ".tif&quot;" not in page["html"]
    steps = {p["names"][0].rsplit("/", 1)[1]: p["step"] for p in json.loads((out / "content/data/images.json").read_text())}
    assert steps == {"ct.tif": pytest.approx(0.2 / 500), "small.tif": pytest.approx(1e-9 / 500), "labels.tif": 1}
    html = (out / "index.html").read_text()
    assert 'type="module"' not in html and '"/' not in html
    assert 'href="#/notebook?section=conclusions">Conclusions</a>' in html
    assert 'href="#/notebook">Experiments</a>' in html
    assert not [p for p in out.rglob("*") if p.suffix in (".tif", ".npy")]


def test_images_are_closed_after_reading(tmp_path, monkeypatch):
    from vc_reader import images as reader_images
    from vc_notebook import export, images
    path, readers, plain = tmp_path / "a.tif", [], reader_images.open

    class Watched:
        def __init__(self, *args, **options):
            self.reader, self.closed = plain(*args, **options), False
            readers.append(self)

        def __enter__(self):
            return self.reader.__enter__()

        def __exit__(self, *error):
            self.closed = True
            return self.reader.__exit__(*error)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def __getitem__(self, window):
            return self.reader[window]

    notebook.save_image(path, np.random.default_rng(1).normal(0.1, 0.02, (1100, 1200)).astype("f4"), pyramid=True)
    monkeypatch.setattr(reader_images, "open", Watched)
    export._full_chunk(path, tmp_path / "out", (0, 0, 1100, 1200), {}, 0.0005, [1, 4])
    images.read_averaged_raster(path, 2)
    images.read_pyramid_raster(path, 0)
    images.read_pyramid_raster(path, 2)
    assert len(readers) >= 4 and all(r.closed for r in readers)


def test_small_export_keeps_the_picture(tmp_path):
    import cv2
    from vc_notebook.export import export
    source = shareable(tmp_path / "study")
    y, x = np.mgrid[:1100, :4200]
    source["ct"] = (0.1 + 0.05 * np.sin(x / 40) * np.cos(y / 30)).astype("f4")
    source["ct"][5, 7] = np.nan
    notebook.save_image(tmp_path / "study/experiments/one/2026-12-21_1000_a/images/ct.tif", source["ct"])
    full, small = (export(tmp_path / "study", tmp_path / n, experiments=["a"], small=n == "small", workers=2) for n in ("full", "small"))
    assert small["images"] == full["images"]
    (_, run), _ = exported_script(tmp_path / "small/content/data/run-0.js")
    assert "JPEG" in run["note"]
    info, = run["rasters"].values()
    zero, level = info["gray"]
    assert (zero * info["scale"], (zero + 255 * level) * info["scale"]) == pytest.approx((-0.05, 0.25))
    chunk = tmp_path / "small/content/images" / info["folder"] / "1-0-0.js"
    (_, tiles), data = exported_script(chunk)
    assert all(len(t) == 3 for t in tiles)                    # a missing pixel in this chunk: exact tiles
    (_, tiles), data = exported_script(chunk.with_name("1-0-1.js"))
    (at, size, missing, jpeg), = [t for t in tiles][:1]
    data = re.sub(rb"\\(.)", lambda m: {b"n": b"\n", b"r": b"\r"}.get(m[1], m[1]), data, flags=re.S)
    gray = cv2.imdecode(np.frombuffer(data[at:at + size], np.uint8), cv2.IMREAD_GRAYSCALE)
    want = source["ct"][:512, 4096:]
    assert jpeg == 1 and missing is None and gray.shape == want.shape
    np.testing.assert_allclose((zero + level * gray.astype("f8")) * info["scale"], want, atol=0.004)
    labels = next((tmp_path / "small/content/images").glob("labels-*/1-0-0.js"))
    assert labels.read_bytes() == (tmp_path / "full/content/images" / labels.parent.name / labels.name).read_bytes()


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_export_button_runs_the_exporter(tmp_path):
    study = tmp_path / "study"
    shareable(study)
    with running(study) as get:
        assert json.loads(get("/api/catalog")[1])["exportEnabled"] is False
        get("/api/export", 404)
        get("/api/export", 501, method="POST", body="{}")
    with running(study, allow_exec=True) as get:
        token = re.search(r'vc-exec-token" content="([^"]+)', get("/notebook")[1].decode())[1]

        def post(path, status=200, **payload):
            data = get(path, status, method="POST", body=json.dumps(payload), headers={"X-VC-Token": token})[1]
            return json.loads(data) if status == 200 else data.decode()

        def finished():
            end = time.monotonic() + 60
            while (state := json.loads(get("/api/export")[1]))["state"] == "running":
                assert time.monotonic() < end, state
                time.sleep(0.05)
            return state

        get("/api/export", 403, method="POST", body="{}")
        cores = os.cpu_count()
        assert json.loads(get("/api/export")[1]) == dict(state=None, folder=str(tmp_path / "study_exports"), lines=[],
                                                         cores=cores, threads=max(1, min(8, cores // 2)))
        for wrong in (0, cores + 1, "2", 1.5, True):
            assert "threads" in post("/api/export", 400, experiment="a", threads=wrong)
        assert "no experiment" in post("/api/export", 400, experiment="missing")
        assert "no family" in post("/api/export", 400, family="missing")
        assert "no page" in post("/api/export", 400, first="missing.md")
        assert not (tmp_path / "study_exports").exists()

        assert post("/api/export", experiment="a", threads=1)["state"] == "running"
        assert "Another export" in post("/api/export", 400)
        done = finished()
        out = Path(done["folder"])
        assert done["state"] == "done" and out.parent == tmp_path / "study_exports" and out.name.endswith("_a")
        assert any("1 pages, 3 comparisons" in line for line in done["lines"]) and any("/home/someone" in line for line in done["lines"])
        (_, index), _ = exported_script(out / "content/data/catalog.js")
        assert [e["id"] for e in index["catalog"]["experiments"]] == ["a"] and not index["catalog"].get("exportEnabled")

        partial = Path(post("/api/export")["folder"])
        assert post("/api/export/stop")["state"] == "stopped"
        end = time.monotonic() + 10
        while partial.exists() and time.monotonic() < end:
            time.sleep(0.05)
        assert not partial.exists() and out.exists()
    with pytest.raises(ValueError, match="outside the study"):
        notebook.make_server(study, port=0, allow_exec=True, exports=study / "share")


def test_exported_pixels_decode_in_the_page(tmp_path):
    from vc_notebook.export import export
    source = shareable(tmp_path / "study")
    out = tmp_path / "share"
    export(tmp_path / "study", out, experiments=["a"], workers=2)
    script = tmp_path / "read.cjs"
    script.write_text(r"""
const fs = require('fs'), path = require('path'), vm = require('vm'), [,, root, out] = process.argv;
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.location = {protocol:'file:'};
const run = file => vm.runInThisContext(new TextDecoder('windows-1252').decode(fs.readFileSync(path.join(root, file))));
globalThis.document = {addEventListener() {}, createElement:() => ({remove() {}}),
                       head:{append(s) {run(decodeURIComponent(s.src)); s.onload();}}};
run('content/app/static.js');
run('content/data/catalog.js');
new vm.Script(fs.readFileSync(path.join(root, 'content/app/app.js'), 'utf8'));
(async () => {
    for (const id of ['ct', 'small', 'labels']) {
        const data = await vcStatic.request('comparison', {experiment:'a', run:id}), src = data.images[0].src;
        const {width, height} = data.rasters[src];
        for (const step of [1, 2, 0]) for (let y = 0; y < (step ? height : 1); y += 512*(step || 1)) for (let x = 0; x < (step ? width : 1); x += 512*(step || 1)) {
            const p = await vcStatic.raster(src, step ? {step, x, y} : null);
            fs.appendFileSync(`${out}/index.jsonl`, JSON.stringify({id, step:p.meta.step, y, x, rows:p.height, cols:p.width, scale:p.meta.scale,
                values:Buffer.from(Float64Array.from(p.pixels, v => v*p.meta.scale).buffer).toString('base64')}) + '\n');
        }
    }
})();
""", encoding="utf-8")
    values = tmp_path / "values"
    values.mkdir()
    subprocess.run(["node", str(script), str(out), str(values)], check=True, timeout=20)
    reads = [json.loads(line) for line in (values / "index.jsonl").read_text().splitlines()]
    assert {(r["id"], r["step"]) for r in reads} >= {("ct", 1), ("ct", 2), ("ct", 4), ("small", 1), ("labels", 1)}
    for r in reads:
        s = r["step"]
        want = source[r["id"]][r["y"]:r["y"] + r["rows"] * s, r["x"]:r["x"] + r["cols"] * s].astype("f8")
        while s > 1:
            s //= 2
            want = np.pad(want, [(0, n % 2) for n in want.shape], mode="edge")
            want = np.nanmean([want[::2, ::2], want[1::2, ::2], want[::2, 1::2], want[1::2, 1::2]], axis=0)
        got = np.frombuffer(base64.b64decode(r["values"])).reshape(r["rows"], r["cols"])
        assert got.shape == want.shape
        limit = 0 if r["id"] == "labels" and r["step"] == 1 else r["scale"] * 0.501
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=limit, equal_nan=True)


def test_blind_undo_reopens_previous_pair(tmp_path):
    import re

    study, votes = tmp_path / "study", tmp_path / "votes"
    exp = study / "experiments" / "cmp"
    gray(exp / "images" / "a.png")
    gray(exp / "images" / "b.png")
    book(exp / "experiment.ipynb", metadata={
        "id": "cmp",
        "comparisons": [{
            "id": "pair",
            "label": "Pair",
            "regions": [{"id": "r1", "name": "R1", "box": [16, 16, 16, 16]}],
            "images": [
                {"id": "A", "src": "images/a.png", "label": "A"},
                {"id": "B", "src": "images/b.png", "label": "B"},
            ],
        }],
    })
    with running(study, votes=votes) as get:
        _, html = get("/blind?experiment=cmp&run=pair")
        token = re.search(r'<meta name="vc-exec-token" content="([^"]+)">', html.decode()).group(1)
        hdrs = {"Content-Type": "application/json", "X-VC-Token": token}

        # Undo with no votes fails cleanly with 400
        undo_body = json.dumps({"experiment": "cmp", "run": "pair"}).encode()
        get("/api/blind/undo", 400, method="POST", body=undo_body, headers=hdrs)

        # Draw trial, vote for 1, then undo and re-vote for 2
        t1 = json.loads(get("/api/blind?experiment=cmp&run=pair")[1])
        p1 = json.loads(get("/api/blind/vote", 200, method="POST",
                            body=json.dumps({"trial": t1["trial"], "choice": 1, "region": "r1"}).encode(), headers=hdrs)[1])
        assert p1["votes"] == 1

        prev = json.loads(get("/api/blind/undo", 200, method="POST", body=undo_body, headers=hdrs)[1])
        assert prev["progress"]["votes"] == 0
        assert prev["region"] == "r1"
        assert [im["src"] for im in prev["images"]] == [im["src"] for im in t1["images"]]

        p2 = json.loads(get("/api/blind/vote", 200, method="POST",
                            body=json.dumps({"trial": prev["trial"], "choice": 2, "region": "r1"}).encode(), headers=hdrs)[1])
        assert p2["votes"] == 1
        res = json.loads(get("/api/blind/results?experiment=cmp&run=pair")[1])
        assert res["votes"] == 1 and res["first"] == 0


def test_nested_subfamilies(tmp_path):
    study = tmp_path / "study"
    s1 = study / "experiments" / "sparse-2p4um" / "strided" / "exp-strided"
    s2 = study / "experiments" / "sparse-2p4um" / "pooled" / "exp-pooled"
    other = study / "experiments" / "calibration" / "exp-cal"
    for d, eid, title in [
        (s1, "exp-strided", "Strided Study"),
        (s2, "exp-pooled", "Pooled Study"),
        (other, "exp-cal", "Cal Study"),
    ]:
        gray(d / "images" / "a.png")
        book(d / "experiment.ipynb", metadata={"id": eid, "title": title, "date": "2026-12-22T12:00:00-06:00"})

    from vc_notebook.catalog import Library
    from vc_notebook.export import export as export_study

    lib = Library(study)
    assert not lib.errors
    by_id = {e["id"]: e for e in lib.index["experiments"]}
    assert by_id["exp-strided"]["family"] == "sparse-2p4um/strided"
    assert by_id["exp-pooled"]["family"] == "sparse-2p4um/pooled"
    assert by_id["exp-cal"]["family"] == "calibration"

    fams = {f["id"]: f for f in lib.index["families"]}
    assert fams["sparse-2p4um"]["count"] == 2
    assert fams["sparse-2p4um"]["depth"] == 0
    assert fams["sparse-2p4um/strided"]["parent"] == "sparse-2p4um"
    assert fams["sparse-2p4um/strided"]["depth"] == 1
    assert fams["sparse-2p4um/strided"]["count"] == 1
    assert fams["sparse-2p4um/pooled"]["parent"] == "sparse-2p4um"
    assert fams["sparse-2p4um/pooled"]["count"] == 1

    out = tmp_path / "export"
    export_study(study, out, families=["sparse-2p4um"])
    cat_js = (out / "content" / "data" / "catalog.js").read_text()
    assert "exp-strided" in cat_js and "exp-pooled" in cat_js and "exp-cal" not in cat_js
