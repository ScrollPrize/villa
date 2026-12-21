"""Loopback-only, read-only notebook and image service."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from .catalog import Library, asset, checked, revision
from .render import Document

WEB = Path(__file__).with_name("web")
TEXT = {".md", ".py", ".cpp", ".cu", ".h", ".hpp", ".txt", ".sh"}
DOWNLOAD = {".ipynb", ".csv", ".json"}
IMAGES = {".png", ".tif", ".tiff"}


def _raster_params(params):
    if "step" in params:
        step = int(params["step"])
        x, y = int(params["x"]), int(params["y"])
        if step not in (1, 2, 4, 8, 16) or x < 0 or y < 0:
            raise ValueError("invalid tile")
        return step, x, y
    return None, 0, 0


class _RasterCache:
    """Thread-safe byte-bounded LRU cache for decoded TIFF overviews and tiles."""

    def __init__(self, max_bytes=2048 << 20):
        self.max_bytes = max_bytes
        self._lock = Lock()
        self._items = OrderedDict()
        self._bytes = 0

    def get(self, key):
        with self._lock:
            entry = self._items.get(key)
            if entry is not None:
                self._items.move_to_end(key)
            return entry

    def put(self, key, value):
        size = len(value[0])
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= len(old[0])
            self._items[key] = value
            self._bytes += size
            while self._bytes > self.max_bytes and self._items:
                _, evicted = self._items.popitem(last=False)
                self._bytes -= len(evicted[0])


def _raster(path, params):
    """Return original sample types. Uses built-in pyramid IFDs when present; otherwise decimates in bounded strips."""
    from vc_reader import images
    from .. import _core

    step_param, x, y = _raster_params(params)
    raw, meta = _core.read_notebook_pyramid_raster(str(path), step_param or 0, x, y)
    if meta.get("used_pyramid"):
        info = {k: v for k, v in meta.items() if k != "used_pyramid"}
        return raw, {"X-Raster": json.dumps(info)}

    reader = images.open(path)
    try:
        h, w = reader.shape
        if step_param is not None:
            step = step_param
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("invalid tile")
            extent = (min(512 * step, h - y), min(512 * step, w - x))
        else:
            step, x, y = 1, 0, 0
            while max(w, h) > 2048 * step:
                step *= 2
            extent = (h, w)
        rows, cols = ((n + step - 1) // step for n in extent)
        out = np.empty((rows, cols), dtype=reader.dtype)
        # Bound the intermediate read while aligning decimated strips to 256-row
        # TIFF tile heights when feasible so compressed tiles are decoded once.
        row_bytes = extent[1] * step * out.itemsize
        target_bytes = min(32 << 20, max(8 << 20, extent[1] * min(256, extent[0]) * out.itemsize))
        block = max(1, target_bytes // max(1, row_bytes))
        if step > 1 and 256 % step == 0:
            tile_rows = 256 // step
            if block >= tile_rows:
                block = (block // tile_rows) * tile_rows
        for r in range(0, rows, block):
            n = min(block * step, extent[0] - r * step)
            out[r:r + block] = reader.read((y + r * step, x), (n, extent[1]))[::step, ::step]
        info = dict(width=w, height=h, rows=rows, cols=cols, step=step, dtype=out.dtype.str)
        if "scale" in meta:
            info["scale"] = meta["scale"]
        if "offset" in meta:
            info["offset"] = meta["offset"]
        return out.tobytes(), {"X-Raster": json.dumps(info)}
    finally:
        reader.close()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def snapshot(self, refresh=False):
        with self.lock:
            if refresh and monotonic() - self.updated > 0.5:
                self.library = Library(self.library.root)
                self.updated = monotonic()
            return self.library


class _Request(BaseHTTPRequestHandler):
    server_version = "vc_tomography"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def begin(self, status, mime, size, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; img-src 'self' data: blob:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def body(self, data, mime="text/plain; charset=utf-8", status=200, headers=None):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.begin(status, mime, len(data), headers)
        if self.command != "HEAD":
            self.wfile.write(data)

    def json(self, data):
        self.body(json.dumps(data, ensure_ascii=False, allow_nan=False), "application/json; charset=utf-8")

    def file(self, path, mime=None, *, download=False):
        tag = '"' + revision(path) + '"'
        headers = {"ETag": tag}
        if self.headers.get("If-None-Match") == tag:
            self.send_response(304)
            self.send_header("ETag", tag)
            self.end_headers()
            return
        if download:
            headers["Content-Disposition"] = "attachment"
        mime = mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as f:
            self.begin(200, mime, f.seek(0, 2), headers)
            if self.command != "HEAD":
                f.seek(0)
                shutil.copyfileobj(f, self.wfile, 256 * 1024)

    def handle_request(self):
        port = self.server.server_port
        if self.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.body("Loopback hosts only", status=403)
        url = urlsplit(self.path)
        path = unquote(url.path)
        params = {k: v[0] for k, v in parse_qs(url.query, max_num_fields=24).items()}
        if path in ("/", "/view", "/notebook") or path.startswith(("/experiment/", "/read/")):
            return self.file(WEB / "index.html")
        if path.startswith("/web/"):
            return self.file(asset(WEB, path[5:]))
        if path.startswith("/extensions/"):
            code = self.server.extensions[path[12:]]
            return self.file(code, "text/javascript")
        if path.startswith("/textures/") and self.server.textures:
            file = path[10:]
            if not re.fullmatch(r"[\w.-]+\.(?:bin|png)", file):
                raise FileNotFoundError
            return self.file(asset(self.server.textures, file))
        library = self.server.snapshot(refresh=path == "/api/catalog")
        if path == "/api/catalog":
            return self.json(dict(library.index, extensions=list(self.server.extensions)))
        if path == "/api/comparison":
            return self.json(library.comparison(params["experiment"], params["run"]))
        if path in ("/api/page", "/api/revision"):
            page = library.canonical(params["path"])
            if page not in library.pages:
                raise FileNotFoundError(page)
            if path == "/api/revision":
                return self.json(revision(asset(library.root, page)))
            return self.json(Document(library, page).render())
        if path.startswith("/files/"):
            name = library.canonical(path[7:])
            file = asset(library.root, name)
            ext = file.suffix.lower()
            if ext in IMAGES and name in library.files:
                checked(file)
                if ext in (".tif", ".tiff") and "raster" in params:
                    st = file.stat()
                    rev = f"{st.st_mtime_ns:x}-{st.st_size:x}-{st.st_ino:x}"
                    step_key, x_key, y_key = _raster_params(params)
                    key = (st.st_dev, rev, step_key, x_key, y_key)
                    tag = f'"{rev}-{step_key or 0}-{x_key}-{y_key}"'
                    if self.headers.get("If-None-Match") == tag:
                        self.send_response(304)
                        self.send_header("ETag", tag)
                        self.end_headers()
                        return
                    cached = self.server.raster_cache.get(key)
                    if cached is None:
                        body, headers = _raster(file, params)
                        headers = {**headers, "ETag": tag}
                        self.server.raster_cache.put(key, (body, headers))
                    else:
                        body, headers = cached
                    return self.body(body, "application/octet-stream", headers=headers)
                return self.file(file)
            if ext in DOWNLOAD and (name in library.pages or name in library.files):
                return self.file(file, download=True)
            if name in library.pages or (ext in TEXT and name.startswith("scripts/")):
                return self.file(file, "text/plain; charset=utf-8")
        raise FileNotFoundError

    def do_GET(self):
        try:
            self.handle_request()
        except (ConnectionResetError, BrokenPipeError):
            pass
        except (FileNotFoundError, NotADirectoryError, PermissionError, KeyError):
            self.body("Not found", status=404)
        except (TypeError, ValueError, RuntimeError, AttributeError, OSError) as exc:
            self.body(str(exc), status=400)

    do_HEAD = do_GET


def create_server(root, port, textures, extensions):
    try:
        import markdown_it  # noqa: F401
        import pygments  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("The viewer needs the vc_tomography[notebook] extra") from exc
    library = Library(root)
    textures = Path(textures).resolve(strict=True) if textures else None
    modules = {}
    for name, path in extensions.items():
        path = Path(path).resolve(strict=True)
        if not re.fullmatch(r"[a-zA-Z][\w-]*", name) or path.suffix != ".js" or not path.is_file():
            raise ValueError("use --extension NAME=/path/to/module.js")
        modules[name] = path
    server = _Server(("127.0.0.1", port), _Request)
    server.library = library
    server.textures = textures
    server.extensions = modules
    server.lock = Lock()
    server.raster_cache = _RasterCache()
    server.updated = monotonic()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="notebook directory")
    parser.add_argument("--port", type=int, default=8624)
    parser.add_argument("--check", action="store_true", help="validate published notebooks, images and comparisons, then exit")
    parser.add_argument("--textures", type=Path, help="dedicated directory of CT .bin tiles and PNG overlays")
    parser.add_argument("--extension", metavar="NAME=FILE", action="append", default=[],
                        help="explicitly trust a local JavaScript module for custom controls")
    args = parser.parse_args()
    try:
        if args.check:
            library = Library(args.root)
            library.validate(textures=args.textures)
            print(f"Validated {len(library.entries)} experiments and {len(library.runs)} comparisons.")
            return
        with create_server(args.root, args.port, args.textures, dict(x.split("=", 1) for x in args.extension)) as server:
            print(f"Notebook at http://127.0.0.1:{server.server_port}/notebook", flush=True)
            server.serve_forever()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass
