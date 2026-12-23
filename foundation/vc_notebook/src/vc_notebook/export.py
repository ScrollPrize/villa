"""Export a study, or part of it, as a folder that opens in a browser from disk.

``index.html`` runs the notebook app on saved data. A page opened from disk may only load scripts,
styles and pictures, so documents and images are stored as scripts. TIFF values are rounded to a
fixed step and coded in 512 x 512 tiles that ``web/static.js`` decodes:

- a tile holds ``round(value / step)`` as integers, each predicted from its left, upper and upper-left
  neighbours (the median predictor of JPEG-LS); the residuals are zigzag bytes, 255 announcing a
  32-bit value after the bytes, compressed with zlib;
- a script holds the tiles of 4096 x 4096 pixels as one windows-1252 string, in which every byte is
  a character;
- in a small copy a tile is a grayscale JPEG instead, over 1.5 times the display window. Tiles with missing pixels, images
  shown without a window and exact integers keep the first form;
- averages are stored at 1/4, 1/8, ... down to the overview. The browser makes 1/2 from full resolution.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import html
import json
from multiprocessing import get_context
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
from threading import Lock, Thread
import time
from urllib.parse import parse_qs, quote, unquote, urlsplit
import zlib

import numpy as np

from .catalog import Library, asset
from .images import _halve, read_calibration
from .render import Document

WEB = Path(__file__).with_name("web")
TILE, CHUNK, OVERVIEW = 512, 4096, 2048
STEP = 0.0005
QUALITY, RANGE = 80, 1.5  # of a small copy: the JPEG quality, and the gray range in display windows
LEVELS = 500  # a display window narrower than this many steps gets a finer step
MODULES = ("site", "raster", "viewer", "app")  # in dependency order
_ESCAPES = [(b"\\", b"\\\\"), (b'"', b'\\"'), (b"\n", b"\\n"), (b"\r", b"\\r")]
_LOCAL = re.compile(r"https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?=/)")
_PRIVATE = re.compile(r"/home/[\w.-]+|/Users/[\w.-]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}\b")


def encode_tile(values):
    """A 2D integer tile, of values below 2**29, as compressed median-predictor residuals."""
    v = values.astype(np.int32)      # holds a + b - c and every residual
    r = v.copy()
    r[0, 1:] -= v[0, :-1]
    r[1:, 0] -= v[:-1, 0]
    a, b, c = v[1:, :-1], v[:-1, 1:], v[:-1, :-1]
    r[1:, 1:] -= np.clip(a + b - c, np.minimum(a, b), np.maximum(a, b))
    z = ((r << 1) ^ (r >> 31)).view(np.uint32).ravel()      # zigzag: 2 r, or -2 r - 1 below zero
    small = np.minimum(z, 255).astype(np.uint8)
    data = small.tobytes() + z[small == 255].astype("<u4").tobytes()
    # Noise has no repeats to look for: its Huffman code alone is as small, in half the time.
    noisy = np.count_nonzero(small) > 0.6 * small.size
    code = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS, 9, zlib.Z_HUFFMAN_ONLY if noisy else zlib.Z_DEFAULT_STRATEGY)
    return code.compress(data) + code.flush()


def _script(path, name, *values, text=b""):
    """A script that hands ``values`` and a byte string to the page."""
    for raw, escaped in _ESCAPES:
        text = text.replace(raw, escaped)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ",".join(json.dumps(v, allow_nan=False, separators=(",", ":")) for v in (name, *values))
    path.write_bytes(b"vcData(" + head.encode("ascii") + b',"' + text + b'");\n')


def _shades(values, step, gray, scale=1, offset=0):
    """Samples as 0 to 255 over ``gray``: the value of 0 and the step of one level, both in rounding steps. None if
    a pixel is missing."""
    import cv2
    if values.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        values = values.astype(np.float64)
    if values.dtype.kind == "f" and not np.isfinite(values).all():
        return None
    return cv2.addWeighted(values, scale / step / gray[1], values, 0, (offset / step - gray[0]) / gray[1], dtype=cv2.CV_8U)


def _jpeg(shades):
    import cv2
    return cv2.imencode(".jpg", shades, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()


def _write_chunk(folder, name, values, step, table=None, shades=None):
    """Round one chunk of physical values to ``step`` and store its tiles, row by row. With a ``table``, the
    values are samples that index it for their rounded value. With ``shades``, its tiles are stored as JPEGs instead."""
    index, parts, at = [], [], 0
    if table is None and shades is None:
        values = values / step
    whole = table is not None or shades is not None or np.isfinite(values).all()
    for y in range(0, values.shape[0], TILE):
        for x in range(0, values.shape[1], TILE):
            if shades is not None:
                data = _jpeg(shades[y:y + TILE, x:x + TILE])
                index.append([at, len(data), None, 1])
                parts.append(data)
                at += len(data)
                continue
            tile = values[y:y + TILE, x:x + TILE]
            if table is not None:
                tile = table[tile]
            finite = whole or np.isfinite(tile)
            seen = tile if whole else tile[finite]
            low, high = (seen.min(), seen.max()) if seen.size else (0, 0)
            if max(-low, high) >= 2**29:
                raise ValueError(f"{name}: values are too large for steps of {step:g}")
            missing = None
            if not np.all(finite):
                missing = int(np.floor(low)) - 1
                tile = np.where(finite, tile, missing)
            data = encode_tile(tile if table is not None else np.rint(tile))
            index.append([at, len(data), missing])
            parts.append(data)
            at += len(data)
    _script(folder / (name + ".js"), f"{folder.name}/{name}", index, text=b"".join(parts))


def stored_steps(width, height):
    """Full resolution, 1/4, 1/8, ... and the overview, which fits 2048 pixels."""
    overview = 1
    while max(width, height) > OVERVIEW * overview:
        overview *= 2
    return [1] + [s for s in (4 * 2**k for k in range(30)) if s < overview] + ([overview] if overview > 1 else [])


def _full_chunk(path, folder, box, calibration, step, steps, gray=None):
    from vc_reader import images
    y, x, h, w = box
    with images.open(path) as reader:       # an open reader keeps what it decoded
        values, table = reader[y:y + h, x:x + w], None
    scale, offset, at = calibration.get("scale", 1), calibration.get("offset", 0), 1
    shades = _shades(values, step, gray, scale, offset) if gray else None
    if shades is None and values.dtype in (np.uint8, np.uint16):      # few enough values to round each once
        table = np.rint((np.arange(np.iinfo(values.dtype).max + 1) * scale + offset) / step)
        table = table.astype(np.int32) if np.abs(table).max() < 2**29 else None
    if table is None and shades is None:
        values, scale, offset = values.astype(np.float64) * scale + offset, 1, 0
    _write_chunk(folder, f"1-{y // CHUNK}-{x // CHUNK}", values, step, table, shades)
    if table is not None or shades is not None:
        values = values.astype(np.float32)
    reduced = {}
    if shades is not None and steps[-1] >= 4 and h % 4 == w % 4 == 0:      # two halvings at once
        import cv2
        values, at = cv2.resize(values, (w // 4, h // 4), interpolation=cv2.INTER_AREA), 4
        if at in steps:
            reduced[at] = (values * scale + offset).astype(np.float32)
    while at < steps[-1]:
        values, at = _halve(values), at * 2
        if at in steps:
            reduced[at] = (values * scale + offset).astype(np.float32)
    return y, x, reduced


def _quiet():
    """An encoding process: one thread, behind the user's other work."""
    os.nice(10)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:         # only a small copy needs it
        pass


def default_threads():
    """Half of the CPU cores, up to 8: the computer stays usable."""
    return max(1, min(8, (os.cpu_count() or 1) // 2))


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _export_tiff(pool, path, folder, info, calibration):
    """Write one image's scripts, sharing ``pool`` with the other images. Returns the original's SHA-256."""
    w, h, step, steps = info["width"], info["height"], info["scale"], info["steps"]
    digest = pool.submit(_digest, path)
    boxes = [(y, x, min(CHUNK, h - y), min(CHUNK, w - x)) for y in range(0, h, CHUNK) for x in range(0, w, CHUNK)]
    jobs = [pool.submit(_full_chunk, path, folder, box, calibration, step, steps, info.get("gray")) for box in boxes]
    levels = {s: np.empty((-(-h // s), -(-w // s)), np.float32) for s in steps[1:]}
    for job in jobs:
        y, x, reduced = job.result()
        for s, part in reduced.items():
            levels[s][y // s:y // s + part.shape[0], x // s:x // s + part.shape[1]] = part
    jobs = []
    for s, level in levels.items():
        for y in range(0, level.shape[0], CHUNK):
            for x in range(0, level.shape[1], CHUNK):
                part = level[y:y + CHUNK, x:x + CHUNK]
                shades = _shades(part, step, info["gray"]) if info.get("gray") else None
                jobs.append(pool.submit(_write_chunk, folder, f"{s}-{y // CHUNK}-{x // CHUNK}", part.astype(np.float64), step, None, shades))
    for job in jobs:
        job.result()
    return digest.result()


def bundle_scripts():
    """The app's modules as one plain script: pages opened from disk cannot import modules."""
    out = ["'use strict';"]
    for name in MODULES:
        code = (WEB / f"{name}.js").read_text(encoding="utf-8")
        code = re.sub(r"^import (\{[^}]*\}) from '\./(\w+)\.js';", r"const \1 = \2_module;", code, flags=re.M)
        names = re.findall(r"^export (?:async )?(?:function|class|const) (\w+)", code, flags=re.M)
        code = re.sub(r"^export ", "", code, flags=re.M)
        if re.search(r"^(?:import|export)\b", code, flags=re.M):
            raise RuntimeError(f"cannot bundle {name}.js")
        out.append(f"const {name}_module = (() => {{\n{code}\nreturn {{{', '.join(names)}}};\n}})();")
    return "\n".join(out)


class _Export:
    def __init__(self, root, out, families, experiments, step, pages=(), small=False, first=None):
        self.library = library = Library(root)
        self.out, self.content, self.step, self.small = out, out / "content", step, small
        known = {f["id"] for f in library.index["families"]} | {e["family"] for e in library.entries.values()}
        for value, names, what in [(f, known, "family") for f in families] + [(e, library.entries, "experiment") for e in experiments]:
            if value not in names:
                raise ValueError(f"no {what} {value!r}; choose from {', '.join(sorted(filter(None, names)))}")
        pages = {library.canonical(p) for p in pages}
        for page in pages:
            if page not in library.pages:
                raise ValueError(f"no page {page!r}")
            experiments = experiments | self.linked(page)
        whole = not families and not experiments and not pages
        def _matches_family(ef):
            return any(ef == f or (f and ef.startswith(f + "/")) for f in families)
        self.entries = [e for e in library.index["experiments"] if whole or _matches_family(e["family"]) or e["id"] in experiments]
        self.ids = {e["id"] for e in self.entries}
        self.pages = {p for e in self.entries for p in [e["page"], *e["notes"]] if p} | pages
        self.first = min(pages) if len(pages) == 1 else None
        if whole:
            self.pages |= {p for p in [library.index["page"], *library.index["notes"], *(c["page"] for c in library.index["conclusions"])] if p}
        if first is not None:
            self.first = library.canonical(first)
            if self.first not in self.pages:
                raise ValueError(f"the export has no page {first!r} to open on")
        counts = defaultdict(int)
        direct_counts = defaultdict(int)
        for e in self.entries:
            ef = e["family"]
            direct_counts[ef] += 1
            if not ef:
                counts[""] += 1
            else:
                parts = ef.split("/")
                for i in range(1, len(parts) + 1):
                    counts["/".join(parts[:i])] += 1
        self.index = dict(library.index, experiments=self.entries, extensions=[], execEnabled=False, blindEnabled=False,
                          families=[dict(f, count=counts[f["id"]], directCount=direct_counts[f["id"]]) for f in library.index["families"] if counts[f["id"]]])
        if not whole:
            self.index.update(page="", notes=[], conclusions=[c for c in library.index["conclusions"] if c["page"] in pages], home=None, start=None)
        self.files, self.tiffs, self.dropped, self.private = {}, {}, set(), defaultdict(set)

    def linked(self, page):
        """The experiments that a page links to: their pages, their slices or a vote on them."""
        found, library = set(), self.library
        by_page = {e["page"]: e["id"] for e in library.entries.values() if e["page"]}
        for url in re.findall(r'<a\b[^<>]*?href="([^"]*)"', Document(library, page).render()["html"]):
            parts = urlsplit(_LOCAL.sub("", html.unescape(url), count=1))
            path = unquote(parts.path)
            if parts.netloc:
                continue      # another site
            if path.startswith("/experiment/"):
                found.add(path[12:])
            elif path in ("/view", "/blind"):
                found.update(parse_qs(parts.query).get("experiment", []))
            elif path.startswith(("/read/", "/files/")):
                found.add(by_page.get(library.canonical(path.split("/", 2)[2])))
        return found & set(library.entries)

    def copy(self, name):
        """Publish a study file unchanged and return its URL. Sources get .txt, so that a click shows them."""
        if name not in self.files:
            shown = name + ".txt" if PurePosixPath(name).suffix in (".py", ".cpp", ".cu", ".h", ".hpp", ".sh") else name
            target = self.content / "files" / shown
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset(self.library.root, name), target)
            if PurePosixPath(name).suffix.lower() not in (".png", ".jpg", ".jpeg"):
                # Attachments of a notebook are long runs of base64: skip them.
                self.look(name, re.sub(r"[A-Za-z0-9+/=]{200,}", "", target.read_text(encoding="utf-8", errors="replace")))
            self.files[name] = "content/files/" + quote(shown)
        return self.files[name]

    def url(self, url):
        """The place of a link in the export, or None when its target is left out."""
        url = _LOCAL.sub("", url, count=1)
        if url.startswith("#") or not url.startswith("/"):
            return url
        parts = urlsplit(url)
        path, library = unquote(parts.path), self.library
        if path == "/notebook":
            return "#" + url
        if path == "/view":
            q = {k: v[0] for k, v in parse_qs(parts.query).items()}
            run = q.get("run")
            here = q.get("experiment") in self.ids and (run is None or (q["experiment"], run) in library.runs)
            return "#" + url if here else None
        if path.startswith("/experiment/"):
            return "#" + url if path[12:] in self.ids else None
        if path.startswith("/read/"):
            return "#" + url if library.canonical(path[6:]) in self.pages else None
        if path.startswith("/files/"):
            name = library.canonical(path[7:])
            allowed = name in library.files or name in self.pages or name.startswith("scripts/")
            if allowed and PurePosixPath(name).suffix.lower() not in (".tif", ".tiff"):
                try:
                    return self.copy(name)
                except FileNotFoundError:
                    pass
        return None

    def document(self, name):
        page = Document(self.library, name).render()

        def swap(match):
            url = self.url(html.unescape(match[3]))
            if url is None:
                self.dropped.add(match[3])
                return match[1]
            return f'{match[1]}{match[2]}="{html.escape(url)}"'

        page["html"] = re.sub(r'(<(?:a|img)\b[^<>]*?)(href|src)="([^"]*)"', swap, page["html"])
        self.look(name, re.sub(r'"data:[^"]*"', "", page["html"]))
        self.copy(name)
        return page

    def look(self, where, text):
        for found in _PRIVATE.findall(text):
            self.private[found].add(where)

    def comparison(self, experiment, run):
        data = self.library.comparison(experiment, run)
        self.look(f"{experiment}/{run}", json.dumps(data, ensure_ascii=False))
        window = data.get("window", {})
        for image in data["images"]:
            name = unquote(image["src"].removeprefix("/files/"))
            image.pop("cacheKey", None)
            image.pop("preview", None)
            image.pop("original", None)
            # Prepared textures stay behind: the image itself is shown.
            image["ct"] = {k: v for k, v in image.get("ct", {}).items() if k in ("width", "height", "ratio", "origin", "pitch")}
            if name.lower().endswith((".tif", ".tiff")):
                st = asset(self.library.root, name).stat()
                known = self.tiffs.setdefault((st.st_dev, st.st_ino), dict(names=set(), windows=set(), widths=set(), units=set(), scaled=set()))
                known["names"].add(name)
                known["widths"].add(window.get("width"))
                known["windows"].add((window.get("level", 0), window["width"]) if window.get("width") else None)
                known["scaled"].add((window.get("scale"), window.get("offset")))
                image["src"] = (st.st_dev, st.st_ino)
            else:
                image["src"] = self.copy(name)
        data.pop("extensions", None)
        data.pop("blind", None)
        return data

    def prepare(self, known):
        """Choose an image's name, size and step from its header and the windows it is shown in."""
        from vc_reader import images
        name = min(known["names"])
        path = asset(self.library.root, name)
        with images.open(path) as reader:
            (h, w), dtype = reader.shape, np.dtype(reader.dtype)
        calibration = read_calibration(path)
        if not calibration and known["scaled"] != {(None, None)}:
            raise ValueError(f"{name}: calibrated by a comparison's window; save the scale in the TIFF")
        widths = [v for v in known["widths"] if v]
        if dtype.kind in "iu" and not calibration:
            step = 1.0  # labels and counts stay exact
        else:
            step = min([self.step, *(v / LEVELS for v in widths)])
        stem = re.sub(r"[^\w.-]+", "_", PurePosixPath(name).stem)[:60]
        key = f"{stem}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
        info = dict(width=w, height=h, scale=step, steps=stored_steps(w, h))
        windows = known["windows"]
        if self.small and step != 1 and None not in windows:
            low, high = min(a - b * RANGE / 2 for a, b in windows), max(a + b * RANGE / 2 for a, b in windows)
            if high - low <= 4 * min(widths):      # else 256 levels are too few for the narrowest window
                info["gray"] = [low / step, (high - low) / 255 / step]
        known.update(key=key, path=path, calibration=calibration, dtype=dtype.str,
                     info=info)

    def run(self, workers, report):
        self.content.mkdir(parents=True)
        documents, comparisons = {}, {}
        for i, name in enumerate(sorted(self.pages)):
            documents[name] = f"page-{i}"
            _script(self.content / "data" / f"page-{i}.js", f"page-{i}", self.document(name))
        report(f"{len(documents)} pages")
        runs = [(e["id"], r["id"], self.comparison(e["id"], r["id"])) for e in self.entries for r in e["comparisons"]]
        for known in self.tiffs.values():
            self.prepare(known)
        total, pixels = len(self.tiffs), sum(k["info"]["width"] * k["info"]["height"] for k in self.tiffs.values())
        report(f"{len(runs)} comparisons, {total} TIFFs to encode")
        manifest, done, told, began = [], 0, 0., time.monotonic()
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_quiet) as pool, ThreadPoolExecutor(max(2, workers // 2)) as threads:
            def encode(known):
                folder = self.content / "images" / known["key"]
                sha = _export_tiff(pool, known["path"], folder, known["info"], known["calibration"])
                size = sum(f.stat().st_size for f in folder.iterdir())
                return dict(names=sorted(known["names"]), folder=known["key"], step=known["info"]["scale"], dtype=known["dtype"],
                            width=known["info"]["width"], height=known["info"]["height"], bytes=size,
                            original_bytes=known["path"].stat().st_size, original_sha256=sha)
            for record in threads.map(encode, self.tiffs.values()):
                manifest.append(record)
                done += record["width"] * record["height"]
                if done >= told + 0.02 * pixels or len(manifest) == total:      # by pixels: some images are a thousand times others
                    told, left = done, (time.monotonic() - began) * (pixels / done - 1)
                    report(f"{100 * done // pixels}%: {len(manifest)} of {total} TIFFs, {sum(r['bytes'] for r in manifest) / 1e9:.1f} GB"
                           + (f", about {f'{left / 60:.0f} min' if left >= 90 else f'{left:.0f} s'} left" if done < pixels else ""))
        for i, (experiment, run, data) in enumerate(runs):
            steps, data["rasters"], packed = set(), {}, False
            for image in data["images"]:
                if isinstance(image["src"], tuple):
                    known = self.tiffs[image["src"]]
                    image["src"] = known["key"] + ".tif"
                    data["rasters"][image["src"]] = dict(known["info"], folder=known["key"])
                    if known["info"].get("gray"):
                        packed = True
                    elif known["info"]["scale"] != 1:
                        steps.add(known["info"]["scale"])
            if packed:
                data["note"] = "Small shared copy: the images are compressed as JPEG, which changes the finest grain. Measure on the originals."
            elif steps:
                data["note"] = f"Shared copy: pixel values are rounded to steps of {' or '.join(f'{s:.3g}' for s in sorted(steps))}."
            comparisons[f"{experiment}\n{run}"] = f"run-{i}"
            _script(self.content / "data" / f"run-{i}.js", f"run-{i}", data)
        (self.content / "data" / "images.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        home = "/read/" + quote(self.first) if self.first else "/notebook" if len(self.entries) != 1 or not self.entries[0]["page"] else "/experiment/" + quote(self.entries[0]["id"], safe="")
        _script(self.content / "data" / "catalog.js", "catalog",
                dict(catalog=self.index, pages=documents, comparisons=comparisons, home=home))
        app = self.content / "app"
        app.mkdir()
        for name in ("style.css", "mark.svg", "static.js"):
            shutil.copyfile(WEB / name, app / name)
        (app / "app.js").write_text(bundle_scripts(), encoding="utf-8")
        page = (WEB / "index.html").read_text(encoding="utf-8").replace('"/web/', '"content/app/').replace('href="/notebook', 'href="#/notebook')
        page, n = re.subn(r'<script type="module" src="[^"]*"></script>', '<script src="content/app/static.js"></script>\n'
                          '  <script src="content/data/catalog.js"></script>\n  <script src="content/app/app.js" defer></script>', page)
        if n != 1:
            raise RuntimeError("cannot place the exported scripts in index.html")
        (self.out / "index.html").write_text(page, encoding="utf-8")
        return dict(pages=len(documents), comparisons=len(runs), images=total, bytes=sum(f.stat().st_size for f in self.out.rglob("*") if f.is_file()),
                    files=sum(f.is_file() for f in self.out.rglob("*")), original_bytes=sum(r["original_bytes"] for r in manifest),
                    dropped=sorted(self.dropped), private={k: sorted(v) for k, v in sorted(self.private.items())},
                    errors=self.library.errors)


def export(root, out, *, families=(), experiments=(), pages=(), step=STEP, small=False, first=None, workers=None, report=lambda text: None):
    """Write the study at ``root``, or only the named families, experiments and pages, to the new folder ``out``.

    A page brings the experiments that it links to. The copy opens on the page ``first``. ``workers``: how many images' parts are encoded at once, by default
    half as many as there are CPU cores, up to 8.

    Values of TIFFs are rounded to ``step`` in their physical unit, or to 1/500 of the narrowest display
    window of an image where that is finer. ``small`` stores them as JPEG instead. The study is only read. Returns a summary.
    """
    if small:
        import cv2  # noqa: F401      before anything is written
    if workers is not None and workers < 1:
        raise ValueError("expected at least one thread")
    if not step > 0:
        raise ValueError("expected a positive step")
    out = Path(out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} exists and is not empty")
    if out.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("export to a folder outside the study")
    return _Export(root, out, set(families), set(experiments), step, pages, small, first).run(workers or default_threads(), report)


class Exports:
    """Exports started from the viewer, one at a time: each is ``python -m vc_notebook ROOT --export`` in its own process."""

    def __init__(self, root, folder=None):
        self.root = Path(root).resolve()
        self.folder = Path(folder).resolve() if folder else self.root.with_name(self.root.name + "_exports")
        if self.folder.is_relative_to(self.root):
            raise ValueError("export to a folder outside the study")
        self.lock, self.process, self.out, self.lines, self.stopped = Lock(), None, None, [], False

    def status(self):
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            state = "running" if running else None if self.process is None else "stopped" if self.stopped else "failed" if self.process.returncode else "done"
            return dict(state=state, folder=str(self.out or self.folder), lines=self.lines[-200:], cores=os.cpu_count() or 1, threads=default_threads())

    def start(self, library, *, experiment=None, family=None, page=None, small=False, first=None, threads=None):
        """Export one experiment, one family, one page with the experiments it links to or, with none, the whole study to a new folder."""
        if page is not None and page not in library.pages:
            raise ValueError(f"no page {page!r}")
        if first is not None and first not in library.pages:
            raise ValueError(f"no page {first!r}")
        if experiment is not None and experiment not in library.entries:
            raise ValueError(f"no experiment {experiment!r}")
        if family is not None and family not in {f["id"] for f in library.index["families"]}:
            raise ValueError(f"no family {family!r}")
        threads = default_threads() if threads is None else threads
        if type(threads) is not int or not 1 <= threads <= (os.cpu_count() or 1):
            raise ValueError(f"choose 1 to {os.cpu_count() or 1} threads")
        name = experiment if experiment is not None else family if family is not None else PurePosixPath(page).stem if page is not None else self.root.name
        only = [f"--page={page}"] if page is not None else [f"--experiment={experiment}"] if experiment is not None else [f"--family={family}"] if family is not None else []
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError("Another export is running")
            stem = time.strftime("%Y-%m-%d_%H%M%S_") + re.sub(r"[^\w-]+", "-", name).strip("-")[:80] + "_small" * small
            self.folder.mkdir(parents=True, exist_ok=True)
            out = self.folder / stem
            out.mkdir()      # fails if it exists: what is removed after a failure is then always this export's own
            self.out, self.lines, self.stopped = out, [], False
            self.process = subprocess.Popen([sys.executable, "-m", "vc_notebook", str(self.root), "--export", str(out), *only, *["--small"] * small, f"--threads={threads}", *[f"--first={first}"] * (first is not None)], text=True, encoding="utf-8",
                                            errors="replace", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            Thread(target=self._follow, args=(self.process, out, self.lines), daemon=True).start()
        return self.status()

    def _follow(self, process, out, lines):
        with process.stdout:
            for line in process.stdout:
                lines.append(line.rstrip())
        if process.wait():
            shutil.rmtree(out, ignore_errors=True)      # an incomplete copy

    def stop(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                self.stopped = True
                os.killpg(self.process.pid, signal.SIGTERM)      # with its encoders
                self.process.wait()
        return self.status()
