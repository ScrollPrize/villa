"""Loopback-only, read-only notebook and image service."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import secrets
import shutil
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from .blind import Ballots
from .catalog import Library, asset, checked, revision, set_state
from .edit import EditConflict, Removed, arrange_cells, page_sources, save_source
from .rule import write as write_rule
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


def _raster(path, params, averaged=False):
    """Return original sample types. Uses built-in pyramid IFDs when present; otherwise averages like
    them when asked, or decimates in bounded strips."""
    from vc_reader import images
    from .images import read_averaged_raster, read_pyramid_raster

    step_param, x, y = _raster_params(params)
    samples, meta = read_pyramid_raster(path, step_param or 0, x, y, version=revision(path))
    if samples is not None:
        return samples.tobytes(), {"X-Raster": json.dumps(meta)}

    if averaged:
        samples, info = read_averaged_raster(path, step_param or 0, x, y)
        return samples.tobytes(), {"X-Raster": json.dumps({**info, **meta})}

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

    def server_close(self):
        if getattr(self, "executor", None) is not None:
            self.executor.shutdown_all()
        if getattr(self, "exports", None) is not None:
            self.exports.stop()
        super().server_close()


class _Request(BaseHTTPRequestHandler):
    server_version = "vc_notebook"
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

    def image(self, file, params, averaged=False):
        """A published image: its file, or a bounded raster of a TIFF."""
        checked(file)
        if file.suffix.lower() in (".tif", ".tiff") and "raster" in params:
            st = file.stat()
            rev = f"{st.st_mtime_ns:x}-{st.st_size:x}-{st.st_ino:x}"
            step_key, x_key, y_key = _raster_params(params)
            key = (st.st_dev, rev, step_key, x_key, y_key, averaged)
            tag = f'"{rev}-{step_key or 0}-{x_key}-{y_key}{"-a" if averaged else ""}"'
            if self.headers.get("If-None-Match") == tag:
                self.send_response(304)
                self.send_header("ETag", tag)
                self.end_headers()
                return
            cached = self.server.raster_cache.get(key)
            if cached is None:
                body, headers = _raster(file, params, averaged)
                headers = {**headers, "ETag": tag}
                self.server.raster_cache.put(key, (body, headers))
            else:
                body, headers = cached
            return self.body(body, "application/octet-stream", headers=headers)
        return self.file(file)

    def handle_request(self):
        port = self.server.server_port
        if self.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.body("Loopback hosts only", status=403)
        url = urlsplit(self.path)
        path = unquote(url.path)
        query = parse_qs(url.query, max_num_fields=256)
        params = {k: v[0] for k, v in query.items()}
        ballots = self.server.ballots
        if path in ("/", "/view", "/notebook") or (path == "/blind" and ballots) or path.startswith(("/experiment/", "/read/")):
            if self.server.exec_token:
                html = (WEB / "index.html").read_text(encoding="utf-8").replace(
                    "</head>",
                    f'  <meta name="vc-exec-token" content="{self.server.exec_token}">\n</head>',
                    1,
                )
                return self.body(html, "text/html; charset=utf-8")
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
            return self.json(dict(library.index, extensions=list(self.server.extensions),
                                  execEnabled=self.server.executor is not None, blindEnabled=ballots is not None,
                                  exportEnabled=self.server.exports is not None))
        if path in ("/api/blind", "/api/blind/results") and ballots:
            run = params["experiment"], params["run"]
            if path == "/api/blind":
                return self.json(ballots.trial(library, *run, query.get("image", ()), query.get("spot", ()),
                                               after=params.get("after")))
            return self.json(ballots.results(library, *run, query.get("image", ())))
        if path.startswith("/blind/image/") and ballots:
            name = ballots.files[path[13:]]
            if name not in library.files:
                raise FileNotFoundError(name)
            return self.image(asset(library.root, name), params, averaged=True)
        if path == "/api/envs":
            if self.server.executor is None:
                return self.json({"enabled": False, "envs": []})
            return self.json({"enabled": True, "envs": self.server.executor.env_list(), "notice": self.server.executor.outdated()})
        if path == "/api/export" and self.server.exports:
            return self.json(self.server.exports.status())
        if path == "/api/exec/status":
            if self.server.executor is None:
                return self.json({"running": False})
            page = library.canonical(params["path"])
            if page not in library.pages:
                raise FileNotFoundError(page)
            return self.json(self.server.executor.status(page))
        if path == "/api/comparison":
            return self.json(library.comparison(params["experiment"], params["run"]))
        if path in ("/api/page", "/api/revision"):
            page = library.canonical(params["path"])
            if page not in library.pages:
                raise FileNotFoundError(page)
            if path == "/api/revision":
                return self.json(revision(asset(library.root, page)))
            return self.json(Document(library, page).render())
        if path == "/api/source" and self.server.executor is not None:
            page = library.canonical(params["path"])
            if page not in library.pages:
                raise FileNotFoundError(page)
            return self.json(page_sources(asset(library.root, page)))
        if path.startswith("/files/"):
            name = library.canonical(path[7:])
            file = asset(library.root, name)
            ext = file.suffix.lower()
            if ext in IMAGES and name in library.files:
                return self.image(file, params)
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

    def do_POST(self):
        if self.server.executor is None and self.server.ballots is None:
            return self.send_error(501, "Unsupported method ('POST')")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > (1 << 20):
                self.close_connection = True
                return self.body("Invalid request size", status=400)
            data = self.rfile.read(length)      # also of a refused request: what is left would be taken for the next one
            port = self.server.server_port
            allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            if self.headers.get("Host", "") not in allowed_hosts:
                return self.body("Loopback hosts only", status=403)
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                return self.body("Loopback origin only", status=403)
            token = self.headers.get("X-VC-Token", "")
            if not hmac.compare_digest(token, self.server.exec_token):
                return self.body("Invalid execution token", status=403)
            payload = json.loads(data.decode("utf-8")) if data else {}
            url = urlsplit(self.path)
            path = unquote(url.path)
            if path == "/api/blind/vote" and self.server.ballots:
                return self.json(self.server.ballots.vote(payload["trial"], payload["choice"], payload.get("region")))
            if path == "/api/blind/undo" and self.server.ballots:
                library = self.server.snapshot(refresh=False)
                return self.json(self.server.ballots.undo(
                    library, payload["experiment"], payload["run"],
                    payload.get("images", ()), payload.get("regions", ()),
                ))
            if path == "/api/blind/cut" and self.server.ballots:
                return self.json(self.server.ballots.cut(payload["trial"], restore=payload.get("restore", False)))
            if self.server.executor is None:
                raise FileNotFoundError
            library = self.server.snapshot(refresh=True)
            if path == "/api/export":
                return self.json(self.server.exports.start(library, experiment=payload.get("experiment"), family=payload.get("family"), page=payload.get("page"), small=payload.get("small") is True, first=payload.get("first"),
                                                           threads=payload.get("threads")))
            if path == "/api/export/stop":
                return self.json(self.server.exports.stop())
            if path == "/api/state":
                entry = library.entries[payload["experiment"]]
                if not entry["page"]:
                    raise ValueError("Only an experiment with a notebook can hold a state")
                set_state(asset(library.root, entry["page"]), str(payload["state"]))
                with self.server.lock:
                    self.server.updated = float("-inf")      # the next catalog must show it
                return self.json({"state": payload["state"]})
            if path == "/api/rule":
                entry = library.entries[payload["experiment"]]
                if not (entry["page"] or "").endswith(".ipynb"):
                    raise ValueError("Only an experiment with a notebook can hold a rule")
                if self.server.executor.status(entry["page"])["running"]:
                    raise ValueError("Wait until the cells have run, or stop them, before you change the rule")
                write_rule(asset(library.root, entry["page"]), str(payload["source"]))
                with self.server.lock:
                    self.server.updated = float("-inf")
                return self.json({})
            rel = library.canonical(str(payload.get("path", "")))
            if rel not in library.pages:
                raise FileNotFoundError(rel)
            if path == "/api/edit":
                digest = save_source(asset(library.root, rel), int(payload["cell"]), str(payload["was"]), str(payload["source"]))
                with self.server.lock:
                    self.server.updated = float("-inf")      # titles and summaries may have changed
                return self.json({"digest": digest})
            if path == "/api/cells":
                if self.server.executor.status(rel)["running"]:
                    raise ValueError("Cells can be moved, added and deleted once the running ones are done.")
                result = arrange_cells(asset(library.root, rel), payload["was"], payload["cells"], self.server.removed)
                with self.server.lock:
                    self.server.updated = float("-inf")
                return self.json(result)
            if path == "/api/exec":
                indices = payload.get("cells")
                if indices is None and "cell" in payload:
                    indices = [int(payload["cell"])]
                if not isinstance(indices, list):
                    raise ValueError("expected cell or cells list")
                env_id = str(payload.get("env", ""))
                wait = bool(payload.get("wait", False))
                return self.json(self.server.executor.run_cells(rel, [int(i) for i in indices], env_id, wait=wait))
            if path == "/api/interrupt":
                return self.json(self.server.executor.interrupt(rel))
            if path == "/api/restart":
                return self.json(self.server.executor.restart(rel))
            raise FileNotFoundError
        except (ConnectionResetError, BrokenPipeError):
            pass
        except (FileNotFoundError, NotADirectoryError, PermissionError, KeyError):
            self.body("Not found", status=404)
        except EditConflict as exc:
            self.body(str(exc), status=409)
        except (TypeError, ValueError, RuntimeError, AttributeError, OSError, json.JSONDecodeError) as exc:
            self.body(str(exc), status=400)


def create_server(root, port, textures, extensions, *, allow_exec=False, pythons=(), votes=None, exports=None):
    try:
        import markdown_it  # noqa: F401
        import pygments  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("The viewer needs markdown-it-py and pygments (dependencies of vc-notebook)") from exc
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
    server.ballots = Ballots(votes) if votes else None
    server.updated = monotonic()
    server.removed = Removed()
    if allow_exec:
        from .export import Exports
        from .runner import RunnerClient
        server.exports = Exports(library.root, exports)
        server.executor = RunnerClient(library.root, pythons)
    else:
        server.executor = server.exports = None
    server.exec_token = secrets.token_urlsafe(32) if allow_exec or votes else ""
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="notebook directory")
    parser.add_argument("--port", type=int, default=8624)
    parser.add_argument("--check", action="store_true", help="validate published notebooks, images and comparisons, then exit")
    parser.add_argument("--textures", type=Path, help="dedicated directory of CT .bin tiles and PNG overlays")
    parser.add_argument("--extension", metavar="NAME=FILE", action="append", default=[],
                        help="explicitly trust a local JavaScript module for custom controls")
    parser.add_argument("--allow-exec", action="store_true",
                        help="enable opt-in loopback cell execution via a selected Python/Jupyter environment")
    parser.add_argument("--python", metavar="[LABEL=]PATH", action="append", default=[],
                        help="register an extra Python in the execution environment selector: a path, or ssh://[user@]host/path on another machine")
    parser.add_argument("--run", metavar="EXPERIMENT", help="run every code cell of this experiment (its ID or notebook path) in a new kernel, save the outputs, then exit")
    parser.add_argument("--check-rule", metavar="EXPERIMENT", help="evaluate this experiment's pass/fail rule on its published results, save the verdict, then exit")
    parser.add_argument("--env", metavar="LABEL", default="", help="with --run: the environment whose label starts so (default: the first)")
    parser.add_argument("--stop-kernels", action="store_true",
                        help="first end the kernels that earlier viewers of this study left running")
    parser.add_argument("--votes", metavar="DIR", type=Path,
                        help="enable blind voting and append the votes to CSV files in this directory")
    parser.add_argument("--export", metavar="DIR", type=Path,
                        help="write the study to a new folder whose index.html opens in a browser without a server, then exit")
    parser.add_argument("--exports", metavar="DIR", type=Path,
                        help="with --allow-exec: where the viewer's Export button writes (default: STUDY_exports next to the study)")
    parser.add_argument("--family", action="append", default=[], help="with --export: only this family (repeatable)")
    parser.add_argument("--experiment", action="append", default=[], help="with --export: only this experiment ID (repeatable)")
    parser.add_argument("--page", action="append", default=[], help="with --export: only this page and the experiments it links to (repeatable)")
    parser.add_argument("--small", action="store_true", help="with --export: store the TIFFs as JPEG, several times smaller, to look at and not to measure")
    parser.add_argument("--first", metavar="PAGE", help="with --export: the page that the copy opens on")
    parser.add_argument("--threads", type=int, help="with --export: how many CPU cores to use (default: half of them, up to 8)")
    parser.add_argument("--step", type=float, default=0.0005, help="with --export: rounding of TIFF values (default 0.0005)")
    args = parser.parse_args()
    try:
        if args.export:
            from .export import export
            r = export(args.root, args.export, families=args.family, experiments=args.experiment, pages=args.page, step=args.step, small=args.small, first=args.first, workers=args.threads,
                       report=lambda text: print(text, flush=True))
            print(f"{args.export}/index.html: {r['pages']} pages, {r['comparisons']} comparisons, {r['images']} TIFFs, "
                  f"{r['files']} files, {r['bytes'] / 1e9:.2f} GB (the TIFFs were {r['original_bytes'] / 1e9:.2f} GB)")
            for error in r["errors"]:
                print("Left out:", error)
            if r["dropped"]:
                print(f"{len(r['dropped'])} links to files outside the export are now plain text.")
            if r["private"]:
                print("Check before sharing; the text names:")
                for text, where in r["private"].items():
                    print(f"  {text}  in {where[0]}" + (f" and {len(where) - 1} more" if len(where) > 1 else ""))
            return
        if args.check:
            library = Library(args.root)
            library.validate(textures=args.textures)
            print(f"Validated {len(library.entries)} experiments and {len(library.runs)} comparisons.")
            return
        if args.check_rule:
            from .kernel import check_rule
            library = Library(args.root)
            page = library.entries[args.check_rule]["page"] if args.check_rule in library.entries else args.check_rule
            verdict = check_rule(args.root, page)
            print("Rule:", verdict)
            if verdict != "passed":
                raise SystemExit(1)
            return
        if args.run:
            from .kernel import run_notebook
            library = Library(args.root)
            page = library.entries[args.run]["page"] if args.run in library.entries else args.run
            if not run_notebook(args.root, page, args.env, args.python, report=lambda text: print(text, flush=True)):
                raise SystemExit(1)
            return
        if args.stop_kernels:
            from .runner import stop_kernels
            for kernel in stop_kernels(args.root):
                print("Ended the kernel of", kernel["page"], "while a cell was running" if kernel["running"] else "")
        with create_server(args.root, args.port, args.textures, dict(x.split("=", 1) for x in args.extension),
                           allow_exec=args.allow_exec, pythons=args.python, votes=args.votes, exports=args.exports) as server:
            mode = " (execution enabled)" if args.allow_exec else ""
            print(f"Notebook at http://127.0.0.1:{server.server_port}/notebook{mode}", flush=True)
            server.serve_forever()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass
