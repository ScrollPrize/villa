"""Directory discovery of a notebook study. Reads directory entries and timestamps only.

It never decodes an image, opens a volume or runs code. Paths are relative to the root with '/'
separators, in lexical order. Hidden entries and symlinks are skipped. Layouts:
``experiments/<experiment>``, ``experiments/<family>/<experiment>`` or one experiment at the root.
Discovery stops at a published experiment and never descends into its private inputs.
"""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field

DOCUMENTS = frozenset({".md", ".ipynb"})
IMAGES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".heic", ".jxl", ".jp2", ".tif", ".tiff"})
TABLES = frozenset({".csv", ".json"})
# Folders of an unfinished flat experiment that are never studies in their own right.
_RESERVED = frozenset({"data", "runs", "scripts", "images", "previews", "results", "notes"})


@dataclass
class Experiment:
    directory: str
    page: str = ""  # .ipynb or .md; empty for an image-only experiment
    modified_ns: int = 0  # the page's timestamp, or the latest image's for an image-only entry
    images: list[str] = field(default_factory=list)
    previews: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)  # CSV/JSON tables under results/
    family: str = ""  # experiments/<family>/<experiment>; empty for a flat or standalone study


@dataclass
class Catalog:
    page: str = ""  # optional top-level notebook
    notes: list[str] = field(default_factory=list)
    conclusions: list[str] = field(default_factory=list)  # documents under conclusions/
    experiments: list[Experiment] = field(default_factory=list)


def _suffix(name):
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


def _in_progress(name):
    """An atomic write of vc_reader in progress: ``<name>.tmp.<digits and dots>``."""
    pos = name.rfind(".tmp.")
    return pos >= 0 and all(c in "0123456789." for c in name[pos + 5:])


def _priority(path):
    file = path.rsplit("/", 1)[-1].lower()
    if file == "notebook.ipynb":
        return 0
    if file == "experiment.ipynb":
        return 1
    if file.endswith(".ipynb"):
        return 2
    return 3 if file == "readme.md" else 4


def _folder(path):
    """A directory itself, not a link to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


class _Scan:
    def __init__(self, root):
        self.root = root
        self.prefix = len(root) if root.endswith(os.sep) else len(root) + 1

    def name(self, path):
        return path[self.prefix:].replace(os.sep, "/") if path != self.root else "."

    def collect(self, directory, kinds, paths):
        """Visible regular files below `directory` whose suffix is in `kinds` (None: every image)."""
        if not _folder(directory):
            return
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    self.collect(entry.path, kinds, paths)
                elif entry.is_file(follow_symlinks=False):
                    if kinds is None:
                        # Everything under images/ or previews/ must pass the image check.
                        if not _in_progress(entry.name):
                            paths.append(self.name(entry.path))
                    elif _suffix(entry.name) in kinds:
                        paths.append(self.name(entry.path))

    def read(self, directory, index_only=False):
        e = Experiment(self.name(directory))
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
                suffix = _suffix(entry.name)
                if suffix in DOCUMENTS:
                    e.notes.append(self.name(entry.path))
                elif not index_only and suffix in IMAGES:
                    e.images.append(self.name(entry.path))
        e.notes.sort()
        if e.notes:
            e.page = min(e.notes, key=_priority)
            e.notes.remove(e.page)
            e.modified_ns = os.stat(os.path.join(self.root, e.page)).st_mtime_ns
        self.collect(os.path.join(directory, "notes"), DOCUMENTS, e.notes)
        if not index_only:
            self.collect(os.path.join(directory, "images"), None, e.images)
            self.collect(os.path.join(directory, "previews"), None, e.previews)
            self.collect(os.path.join(directory, "results"), TABLES, e.results)
        if not e.page:
            for path in e.images:
                e.modified_ns = max(e.modified_ns, os.stat(os.path.join(self.root, path)).st_mtime_ns)
        for items in (e.images, e.previews, e.notes, e.results):
            items.sort()
        return e

    def studies(self, directory, out, family=""):
        with os.scandir(directory) as entries:
            children = [entry for entry in entries
                        if not entry.name.startswith(".") and not entry.is_symlink() and entry.is_dir(follow_symlinks=False)]
        for child in children:
            if family and child.name in _RESERVED:
                continue
            e = self.read(child.path)
            if e.page or e.images or e.previews or e.notes:
                e.family = family
                out.append(e)
            else:
                sub = f"{family}/{child.name}" if family else child.name
                self.studies(child.path, out, sub)


def discover(root) -> Catalog:
    """List the documents and assets under a notebook root without decoding images."""
    given = os.fspath(root)
    root = os.path.normpath(os.path.abspath(given))
    if not _folder(root):
        raise ValueError(f"notebook: expected a directory: {given}")
    scan = _Scan(root)
    out = Catalog()
    experiments = os.path.join(root, "experiments")
    if _folder(experiments):
        scan.studies(experiments, out.experiments)
        out.experiments.sort(key=lambda e: e.directory)
    top = scan.read(root, index_only=bool(out.experiments))
    if not out.experiments:
        if top.page or top.notes or top.images or top.previews:
            out.experiments.append(top)
    else:
        out.page = top.page
        out.notes = top.notes
        scan.collect(os.path.join(root, "conclusions"), DOCUMENTS, out.conclusions)
        out.conclusions.sort()
    return out
