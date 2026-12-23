"""Translate the native directory index and optional Jupyter metadata to viewer runs."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from . import check_image, discover
from .images import check_large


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


def source_of(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def source_digest(cell: dict) -> str:
    return _digest(source_of(cell))


@contextmanager
def _locked(path):
    """One edit at a time, also between the viewer and the kernels' process: each holds a lock on the page's folder."""
    import fcntl
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        yield
    finally:
        os.close(folder)


def _replace(path, text):
    tmp = path.with_suffix(path.suffix + ".edit.tmp")
    tmp.write_bytes(text.encode())
    os.replace(tmp, path)


def edit_notebook(path, change):
    """Read a notebook, let change(book) alter it, and replace the file at once."""
    with _locked(path):
        book = read_notebook(path)
        change(book)
        _replace(path, json.dumps(book, indent=1, ensure_ascii=False) + "\n")


class EditConflict(ValueError):
    """The text on disk is no longer the one that was edited."""


def _markdown_text(path):
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def page_sources(path):
    """The text of each cell of a page as written, with a digest that save_source checks. A Markdown file is one cell."""
    if path.suffix.lower() == ".ipynb":
        from .rule import is_rule
        cells = [dict(kind="rule" if is_rule(c) else c["cell_type"], source=source_of(c)) for c in read_notebook(path)["cells"]]
    else:
        cells = [dict(kind="markdown", source=_markdown_text(path))]
    return [dict(c, digest=_digest(c["source"])) for c in cells]


def save_source(path, index, was, source):
    """Replace the text of one cell, only if its current text still has the digest `was`. Outputs stay. Returns the new digest."""
    def check(old):
        if _digest(old) not in (was, _digest(source)):
            raise EditConflict("This text was changed somewhere else after you opened it for editing. "
                               "Copy your version, leave editing, and edit again.")

    if path.suffix.lower() == ".ipynb":
        from .rule import is_rule

        def change(book):
            if not 0 <= index < len(book["cells"]):
                raise EditConflict("This cell is no longer in the notebook.")
            cell = book["cells"][index]
            if is_rule(cell):
                raise ValueError("The pass/fail rule has its own editor")
            check(source_of(cell))
            cell["source"] = source.splitlines(keepends=True)
        edit_notebook(path, change)
    else:
        with _locked(path):
            check(_markdown_text(path))
            _replace(path, source)
    return _digest(source)


@lru_cache(maxsize=256)
def _metadata(path, version):
    from .rule import find
    if path.suffix.lower() == ".ipynb":
        book = read_notebook(path)
        meta = book.get("metadata", {}).get("vc_tomography", {})
        rule = find(book)
        text = "\n".join("".join(c.get("source", "")) for c in book["cells"] if c["cell_type"] == "markdown")
    else:
        meta, rule = {}, None
        text = path.read_text(encoding="utf-8")
    heading = re.search(r"^#\s+(.+)$", text, re.M)
    return {"title": heading[1].strip() if heading else "", **meta, "_rule": rule}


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


def _check_blind(data):
    settings = data.get("blind", {})
    if not isinstance(settings.get("question", ""), str):
        raise ValueError("a blind question must be text")
    for field in ("images", "regions"):
        unknown = set(settings.get(field, [])) - {x["id"] for x in data.get(field, [])}
        if unknown:
            raise ValueError(f"unknown blind {field}: {', '.join(sorted(unknown))}")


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


STATES = ("active", "paused", "completed", "completed:positive", "completed:negative", "inconclusive", "archived", "abandoned")


def _state(meta):
    state = meta.get("state", "")
    if state and state not in STATES:
        raise ValueError(f"unknown state {state!r}: use " + ", ".join(STATES))
    return state


def set_state(path, state):
    """Write an experiment's state to its notebook; an empty one removes it. The file keeps its date: the work has not changed."""
    _state({"state": state})
    if path.suffix.lower() != ".ipynb":
        raise ValueError("Only an experiment with a notebook can hold a state")

    def change(book):
        meta = book.setdefault("metadata", {}).setdefault("vc_tomography", {})
        meta.pop("state", None)
        if state:
            meta["state"] = state
    before = path.stat()
    edit_notebook(path, change)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


TAG_COLORS = ("gray", "red", "amber", "green", "blue")


def _tags(meta):
    """An experiment's tags: each a label, or a dict of label and optionally color, note and hide."""
    tags = meta.get("tags", [])
    if not isinstance(tags, list):
        raise ValueError("tags must be a list")
    result = []
    for tag in tags:
        tag = {"label": tag} if isinstance(tag, str) else tag
        if not isinstance(tag, dict) or set(tag) - {"label", "color", "note", "hide"}:
            raise ValueError("a tag is a label or an object with label, color, note and hide")
        label, color, note = tag.get("label"), tag.get("color", "gray"), tag.get("note", "")
        if not isinstance(label, str) or not label.strip() or not isinstance(note, str):
            raise ValueError("a tag needs a label, and its note must be text")
        if color not in TAG_COLORS:
            raise ValueError(f"unknown tag color {color!r}: use " + ", ".join(TAG_COLORS))
        if not isinstance(tag.get("hide", False), bool):
            raise ValueError("a tag's hide must be true or false")
        result.append(dict(label=label.strip(), color=color, note=note.strip(), hide=tag.get("hide", False)))
    return result


def _opening(path):
    """The title and first paragraph of a document, without Markdown emphasis or links."""
    if path.suffix.lower() == ".ipynb":
        text = "\n\n".join(source_of(c) for c in read_notebook(path)["cells"] if c.get("cell_type") == "markdown")
    else:
        text = path.read_text(encoding="utf-8")
    title, body = "", []
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.strip() and not line.startswith("#"):
            body.append(line.strip())
        elif body:
            break
    plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(body)).replace("**", "")
    return title, plain


def _summary_error(path):
    """Check the visible first Markdown cell, excluding later sections and code."""
    if path.suffix.lower() == ".ipynb":
        cells = read_notebook(path)["cells"]
        first = cells[0] if cells else {}
        text = "".join(first.get("source", "")) if first.get("cell_type") == "markdown" else ""
    else:
        text = path.read_text(encoding="utf-8")
    lines = iter(text.splitlines())
    heading = next((line for line in lines if line.strip() and not line.startswith("# ")), "")
    if heading.strip() != "## Summary":
        return "expected ## Summary after the optional title"
    fields = ("Hypothesis", "Measurement", "Result", "Interpretation")
    for field in fields:
        line = next((line for line in lines if line.strip()), "")
        label = f"**{field}.**"
        if not line.startswith(label) or not line[len(label):].strip():
            return f"expected a nonempty {field} paragraph in ## Summary"


class Library:
    """A snapshot. Large comparison data and pixel buffers are loaded on demand."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        native = discover(self.root)
        self.pages = set(native.notes + native.conclusions)
        if native.page:
            self.pages.add(native.page)
        self.conclusions = set(native.conclusions)
        self.errors = []
        self.runs = {}
        self.files = set()
        top = metadata(self.root / native.page) if native.page else {}
        self.require_summary = top.get("require_summary") is True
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
        direct_counts = Counter(e["family"] for e in items)
        families = []
        if any(direct_counts):
            total_counts = Counter()
            for key, count in direct_counts.items():
                if not key:
                    total_counts[""] += count
                    continue
                parts = key.split("/")
                for i in range(1, len(parts) + 1):
                    total_counts["/".join(parts[:i])] += count

            def _fmt_part(part: str) -> str:
                text = part.replace("-", " ").replace("_", " ").strip()
                return (text[0].upper() + text[1:]) if text else "Other experiments"

            # Order hierarchically: parents before children, preserving newest-first discovery order among siblings
            children_by_parent = defaultdict(list)
            for key in total_counts:
                if not key:
                    children_by_parent[None].append("")
                else:
                    parent = key.rsplit("/", 1)[0] if "/" in key else ""
                    if parent not in children_by_parent[None] and parent == "":
                        pass
                    children_by_parent[parent if parent else None].append(key)

            def _emit_family(parent_key, depth):
                for key in children_by_parent.get(parent_key, []):
                    if not key:
                        families.append(dict(id="", title="Other experiments", shortTitle="Other experiments",
                                             parent="", depth=0, count=total_counts[""], directCount=direct_counts[""]))
                        continue
                    parts = key.split("/")
                    short = _fmt_part(parts[-1])
                    title = " / ".join(_fmt_part(p) for p in parts)
                    parent = "/".join(parts[:-1])
                    families.append(dict(id=key, title=title, shortTitle=short, parent=parent,
                                         depth=depth, count=total_counts[key], directCount=direct_counts.get(key, 0)))
                    _emit_family(key, depth + 1)

            _emit_family(None, 0)
        conclusions = []
        for name in native.conclusions:
            try:
                title, text = _opening(asset(self.root, name))
                conclusions.append(dict(page=name, title=title or _name(name), text=text))
            except (ValueError, TypeError, KeyError, OSError, AttributeError) as error:
                self.errors.append(f"{name}: {error}")
        self.index = dict(title=top.get("title") or self.root.name, conclusions=conclusions, page=native.page, notes=native.notes,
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
        from .rule import state as rule_state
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
                                  question=meta.get("question", ""), summary=meta.get("summary", ""), tags=_tags(meta), state=_state(meta),
                                  rule=rule_state(meta["_rule"], self.root / entry.directory) if meta.get("_rule") else None)
        self.runs.update(runs)

    def _referenced(self, ref, loaded):
        """An image published by another comparison. References do not chain, so they cannot loop."""
        source = ref["experiment"], ref["run"]
        if source not in self.runs:
            raise ValueError(f"unknown comparison {source[0]}/{source[1]}")
        if source not in loaded:
            loaded[source] = {i["id"]: i for i in self._comparison(*source, references=False)[0]["images"]}
        if ref["image"] not in loaded[source]:
            raise ValueError(f"{source[0]}/{source[1]} publishes no image {ref['image']} of its own")
        return loaded[source][ref["image"]]

    def _comparison(self, name, key, *, references=True):
        entry, run = self.runs[name, key]
        directory = self.root / entry.directory
        if "source" in run:
            data = json.loads(asset(directory, run["source"]).read_text(encoding="utf-8"))
        else:
            data = dict(run)
        images, explicit_ids, seen_ids, loaded = [], set(), set(), {}
        for value in data.get("images", []):
            img = {"src": value} if isinstance(value, str) else dict(value)
            ref = img.pop("ref", None)
            if ref is not None and {"src", "preview", "original"} & img.keys():
                raise ValueError("an image has either a ref or files of its own")
            raw_src = img["src"] if ref is None else ref["image"]
            if ref is None:
                img.setdefault("label", _name(raw_src))
            if "id" in img and img["id"] is not None:
                img_id = img["id"]
                if not isinstance(img_id, str) or not re.fullmatch(r"[\w./:-]+", img_id):
                    raise ValueError(f"invalid image id {img_id!r}")
                if img_id in seen_ids:
                    raise ValueError(f"duplicate image id {img_id}")
                explicit_ids.add(img_id)
            else:
                base_id = (PurePosixPath(raw_src).stem or "image") if ref is None else raw_src
                img_id = base_id
                n = 2
                while img_id in seen_ids:
                    img_id = f"{base_id}-{n}"
                    n += 1
            seen_ids.add(img_id)
            img["id"] = img_id
            if ref is not None:
                if references:
                    images.append({**self._referenced(ref, loaded), **img})
                continue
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
        if not references:
            return data, explicit_ids
        start = data.get("start", 1)
        if not images or type(start) is not int or not 1 <= start <= len(images):
            raise ValueError("expected a nonempty image list with a valid starting tab")
        _check_grid(data)
        _check_blind(data)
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
            if self.require_summary and page not in self.conclusions:
                error = _summary_error(asset(self.root, page))
                if error:
                    errors.append(f"{page}: {error}")
            elif page.endswith(".ipynb"):
                metadata(asset(self.root, page))
        slow = defaultdict(list)
        for name in sorted(self.files):
            if name.lower().endswith((".tif", ".tiff")):
                try:
                    check_large(asset(self.root, name))
                except (ValueError, OSError) as error:
                    slow[name.rpartition("/images/")[0], str(error)].append(name)
        for (folder, error), names in slow.items():
            errors.append(f"{folder or self.root.name}: {error}: {names[0]}" +
                          (f" and {len(names) - 1} more" if len(names) > 1 else ""))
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
