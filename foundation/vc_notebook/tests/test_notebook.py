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

import vc_notebook as notebook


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
def running(root, **kwargs):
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

        try:
            yield get
        finally:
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
