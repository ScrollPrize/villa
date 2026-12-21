"""Translate the native directory index and optional Jupyter metadata to viewer runs."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from . import check_image, discover


def asset(root: Path, relative: str) -> Path:
    """Use only visible regular files inside the chosen tree. No symlink traversal."""
    parts = PurePosixPath(relative).parts
    if not parts or parts[0] == "/" or "\\" in relative or "\0" in relative:
        raise FileNotFoundError(relative)
    path = root
    for part in parts:
        path /= part
        if part.startswith(".") or path.is_symlink():
            raise FileNotFoundError(relative)
    if not path.is_file():
        raise FileNotFoundError(relative)
    return path


def revision(path):
    st = path.stat()
    return f"{st.st_mtime_ns:x}-{st.st_size:x}-{st.st_ino:x}"


def read_notebook(path):
    book = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(book, dict) or book.get("nbformat") != 4 or not isinstance(book.get("cells"), list):
        raise ValueError(f"{path.name} must be a Jupyter v4 notebook")
    for cell in book["cells"]:
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("code", "markdown", "raw"):
            raise ValueError(f"Invalid notebook cell in {path.name}")
    return book


@lru_cache(maxsize=256)
def _metadata(path, version):
    if path.suffix.lower() == ".ipynb":
        book = read_notebook(path)
        meta = book.get("metadata", {}).get("vc_tomography", {})
        text = "\n".join("".join(c.get("source", "")) for c in book["cells"] if c["cell_type"] == "markdown")
    else:
        meta = {}
        text = path.read_text(encoding="utf-8")
    heading = re.search(r"^#\s+(.+)$", text, re.M)
    return {"title": heading[1].strip() if heading else "", **meta}


def metadata(path):
    return _metadata(path, revision(path)) if path else {}


@lru_cache(maxsize=8192)
def _check(path, version):
    check_image(path)


def checked(path):
    try:
        _check(path, revision(path))
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{path.name}: {error}") from error
    return path


def _date(iso, ns):
    if iso:
        stamp = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.astimezone()
    else:
        stamp = datetime.fromtimestamp(ns / 1e9, timezone.utc).astimezone()
    return stamp.isoformat(timespec="seconds")


def _name(path):
    return Path(path).stem.replace("_", " ").replace("-", " ")


def _number(v, *, positive=False):
    if type(v) not in (int, float) or not math.isfinite(v) or (positive and v <= 0):
        raise ValueError("Expected a finite" + (" positive" if positive else "") + " number")


def _check_grid(data):
    if "size" in data:
        w, h = data["size"]
        _number(w, positive=True)
        _number(h, positive=True)
    ids = set()
    for region in data.get("regions", []):
        key = region["id"]
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError(f"invalid or duplicate region id {key}")
        ids.add(key)
        x, y, w, h = region["box"]
        _number(x)
        _number(y)
        _number(w, positive=True)
        _number(h, positive=True)
    window = data.get("window", {})
    for key in ("level", "width", "scale", "offset"):
        if key in window:
            _number(window[key], positive=key in ("width", "scale"))
    for image in data["images"]:
        grid = image.get("ct")
        if grid:
            for key in ("width", "height", "ratio", "pitch"):
                if key in grid:
                    _number(grid[key], positive=True)
            x, y = grid.get("origin", (0, 0))
            _number(x)
            _number(y)
            if "tiles" in grid and (type(grid.get("width")) is not int or type(grid.get("height")) is not int):
                raise ValueError("a tiled CT grid needs integer width and height")


def _textures(grid):
    """Yield the overview, optional companion files, and every addressable CT tile."""
    def plane(file):
        yield file
        if grid.get("adjust") and not file.endswith("_raw.bin"):
            yield re.sub(r"^wl-", "wl-adjust-", file)

    if "file" in grid:
        yield from plane(grid["file"])
    for file in grid.get("variants", {}).values():
        yield from plane(file)
    yield from grid.get("outline", {}).values()
    if "tiles" not in grid:
        return
    for step in (1, 2):
        side = step * 512
        for y in range((grid["height"] + side - 1) // side):
            for x in range((grid["width"] + side - 1) // side):
                suffix = f"-{step}-{x}-{y}.bin"
                yield from plane("wl-tile-" + grid["tiles"] + suffix)
                if "deltaBase" in grid:
                    yield "wl-tile-" + grid["deltaBase"] + suffix


def _runs(entry, meta):
    if "comparisons" in meta:
        return meta["comparisons"]
    groups = defaultdict(list)
    for image in entry.images:
        name = PurePosixPath(image).relative_to(entry.directory)
        groups[str(name.parent)].append(name.as_posix())
    return [dict(id=key, label="Images" if key in (".", "images") else key.removeprefix("images/"),
                 images=images, window=meta.get("window", {})) for key, images in groups.items()]


class Library:
    """A snapshot. Large comparison data and pixel buffers are loaded on demand."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        native = discover(self.root)
        self.pages = set(native.notes)
        if native.page:
            self.pages.add(native.page)
        self.errors = []
        self.runs = {}
        self.files = set()
        top = metadata(self.root / native.page) if native.page else {}
        self.entries = {}
        self._moved = {}
        experiments = native.experiments
        names = Counter(PurePosixPath(e.directory).name for e in experiments)
        for entry in experiments:
            leaf = PurePosixPath(entry.directory).name
            default_id = leaf or "main"
            if entry.family:
                if names[leaf] == 1:
                    self._moved[leaf] = entry.directory
                else:
                    default_id = f"{entry.family}/{leaf}"
            self.pages.update(entry.notes)
            if entry.page:
                self.pages.add(entry.page)
            self.files.update(entry.images + entry.previews + entry.results)
            try:
                self._add(entry, default_id)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError) as error:
                self.errors.append(f"{entry.directory}: {error}")
        items = sorted(self.entries.values(), key=lambda e: datetime.fromisoformat(e["date"]), reverse=True)
        counts = Counter(e["family"] for e in items)
        families = []
        if any(counts):
            for key, count in counts.items():
                title = key.replace("-", " ").replace("_", " ") or "Other experiments"
                families.append(dict(id=key, title=title[0].upper() + title[1:], count=count))
        self.index = dict(title=top.get("title") or self.root.name, page=native.page, notes=native.notes,
                          home=top.get("home"), start=top.get("start"), families=families,
                          experiments=items, errors=self.errors)

    def canonical(self, name):
        """Keep old flat links to published files when the experiment name is unambiguous."""
        if self._moved and name.startswith("experiments/") and name not in self.pages and name not in self.files:
            leaf, _, tail = name[len("experiments/"):].partition("/")
            if leaf in self._moved:
                moved = self._moved[leaf] + "/" + tail
                if moved in self.pages or moved in self.files:
                    return moved
        return name

    def _add(self, entry, default_id):
        meta = metadata(self.root / entry.page) if entry.page else {}
        name = meta.get("id") or default_id
        if not isinstance(name, str) or name in self.entries:
            raise ValueError(f"invalid or duplicate experiment id {name}")
        date = _date(meta.get("date"), entry.modified_ns)
        updated_ns = entry.modified_ns
        for rel in (([entry.page] if entry.page else []) + list(entry.results) + list(entry.notes)):
            try:
                updated_ns = max(updated_ns, (self.root / rel).stat().st_mtime_ns)
            except OSError:
                pass
        updated = _date(None, updated_ns)
        runs, comparisons = {}, []
        for path in entry.images + entry.previews:
            checked(self.root / path)
        for path in entry.previews:
            if not path.lower().endswith(".png"):
                raise ValueError(f"use a uint8 PNG in previews/: {path}")
        for i, run in enumerate(_runs(entry, meta), 1):
            key = str(run.get("id", i))
            if not key or (name, key) in runs:
                raise ValueError(f"invalid or duplicate comparison id {key}")
            record = dict(id=key, label=str(run.get("label") or key), date=_date(run.get("date"), entry.modified_ns)
                          if run.get("date") else date)
            if "source" in run:
                rel = (PurePosixPath(entry.directory) / run["source"]).as_posix()
                if rel not in entry.results or not rel.lower().endswith(".json"):
                    raise ValueError(f"missing comparison under results/: {rel}")
                record["version"] = revision(self.root / rel)
            runs[name, key] = entry, run
            comparisons.append(record)
        self.entries[name] = dict(id=name, family=entry.family, directory=entry.directory, page=entry.page, notes=entry.notes,
                                  title=meta.get("title") or _name(name), date=date, updated=updated, comparisons=comparisons,
                                  question=meta.get("question", ""), summary=meta.get("summary", ""))
        self.runs.update(runs)

    def _comparison(self, name, key):
        entry, run = self.runs[name, key]
        directory = self.root / entry.directory
        if "source" in run:
            data = json.loads(asset(directory, run["source"]).read_text(encoding="utf-8"))
        else:
            data = dict(run)
        images, explicit_ids, seen_ids = [], set(), set()
        for value in data.get("images", []):
            img = {"src": value} if isinstance(value, str) else dict(value)
            raw_src = img["src"]
            img.setdefault("label", _name(raw_src))
            if "id" in img and img["id"] is not None:
                img_id = img["id"]
                if not isinstance(img_id, str) or not re.fullmatch(r"[\w./:-]+", img_id):
                    raise ValueError(f"invalid image id {img_id!r}")
                if img_id in seen_ids:
                    raise ValueError(f"duplicate image id {img_id}")
                explicit_ids.add(img_id)
            else:
                base_id = PurePosixPath(raw_src).stem or "image"
                img_id = base_id
                n = 2
                while img_id in seen_ids:
                    img_id = f"{base_id}-{n}"
                    n += 1
            seen_ids.add(img_id)
            img["id"] = img_id
            for field in ("src", "preview", "original"):
                if field in img:
                    resolved = checked(asset(directory, img[field]))
                    rel = resolved.relative_to(self.root).as_posix()
                    if rel not in (entry.previews + entry.images if field == "preview" else entry.images):
                        raise ValueError(f"unlisted {field} file {rel}")
                    img[field] = "/files/" + quote(rel)
                    if field == "src":
                        st = resolved.stat()
                        img["cacheKey"] = f"{st.st_dev:x}-{st.st_ino:x}-{st.st_mtime_ns:x}-{st.st_size:x}"
            images.append(img)
        data["images"] = images
        start = data.get("start", 1)
        if not images or type(start) is not int or not 1 <= start <= len(images):
            raise ValueError("expected a nonempty image list with a valid starting tab")
        _check_grid(data)
        return data, explicit_ids

    def comparison(self, name, key):
        return self._comparison(name, key)[0]

    def validate(self, *, textures=None):
        errors = self.errors.copy()
        if textures is not None:
            # Cached pyramids can contain hundreds of thousands of files.
            # Audit the names in one directory scan, never during page refresh.
            with os.scandir(textures) as entries:
                available = {f.name for f in entries if not f.name.startswith(".") and f.is_file(follow_symlinks=False)}
        for page in sorted(self.pages):
            if page.endswith(".ipynb"):
                metadata(asset(self.root, page))
        global_ids = {}
        global_files = {}
        for exp, key in self.runs:
            where = f"{exp}/{key}"
            try:
                data, explicit_ids = self._comparison(exp, key)
                for image in data["images"]:
                    if image["id"] in explicit_ids:
                        iid, lbl, ck = image["id"], image["label"], image.get("cacheKey")
                        if iid in global_ids:
                            prev_lbl, prev_where = global_ids[iid]
                            if prev_lbl != lbl:
                                raise ValueError(
                                    f"image id {iid} has conflicting labels: {prev_lbl!r} ({prev_where}) vs {lbl!r} ({where})"
                                )
                        else:
                            global_ids[iid] = (lbl, where)
                        if ck:
                            if ck in global_files:
                                prev_id, prev_lbl, prev_where = global_files[ck]
                                if prev_id != iid or prev_lbl != lbl:
                                    raise ValueError(
                                        f"same file has conflicting image id/label: {prev_id} {prev_lbl!r} ({prev_where}) vs {iid} {lbl!r} ({where})"
                                    )
                            else:
                                global_files[ck] = (iid, lbl, where)
                if textures is not None:
                    for image in data["images"]:
                        for name in _textures(image.get("ct") or {}):
                            if name not in available:
                                raise ValueError(f"missing texture {name}")
            except (ValueError, KeyError, TypeError, RuntimeError, OSError, AttributeError) as error:
                errors.append(f"{exp}/{key}: {error}")
        if errors:
            raise ValueError("\n".join(errors))
        return self.index
