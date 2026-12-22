"""What a kernel publishes, saved in its experiment's folder: the notebook's end of cells.py."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

import numpy as np

from .catalog import edit_notebook
from .images import save_image

FOLDERS = {"image": ("images", "previews"), "file": ("results",)}
SUFFIXES = {"image": (".tif", ".tiff", ".png"), "file": (".json", ".csv", ".txt")}


def _target(notebook: Path, name: str, op: str) -> Path:
    """The file a cell names: within its experiment's folder, and never code or a notebook."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or any(p.startswith(".") for p in path.parts) or not path.name:
        raise ValueError(f"{name}: name a path below the experiment's folder")
    if len(path.parts) < 2 or path.parts[0] not in FOLDERS[op]:
        raise ValueError(f"{name}: expected a file in " + " or ".join(f + "/" for f in FOLDERS[op]))
    if path.suffix.lower() not in SUFFIXES[op]:
        raise ValueError(f"{name}: expected " + ", ".join(SUFFIXES[op]))
    folder = notebook.parent.resolve()
    target = folder / path
    if not target.parent.resolve().is_relative_to(folder) or target.is_symlink():
        raise ValueError(f"{name} leaves the experiment's folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _write(path: Path, text: str) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def publish(request: dict, notebook: Path, fetch) -> str:
    """Carry out a request of cells.py for the experiment of this notebook. fetch(source, target) copies a file from the kernel's machine."""
    op = request.get("op")
    if op in ("file", "image"):
        target = _target(notebook, request["to"], op)
        fd, tmp = tempfile.mkstemp(prefix="." + target.name + ".", suffix=".tmp", dir=target.parent)
        os.close(fd)
        try:
            fetch(request["source"], tmp)
            if op == "file":
                os.chmod(tmp, 0o644)
                os.replace(tmp, target)
            else:
                save_image(target, np.load(tmp, mmap_mode="r", allow_pickle=False), **request.get("options", {}))
        finally:
            Path(tmp).unlink(missing_ok=True)
        return request["to"]
    if op == "comparison":
        name, body = request["id"], request["body"]
        if not re.fullmatch(r"\w[\w.-]*", name):
            raise ValueError(f"{name}: a comparison's ID has letters, digits, points, dashes and underscores")
        for image in body["images"]:
            if "ref" not in image and not (notebook.parent / image["src"]).is_file():
                raise ValueError(f"{image['src']} is not published yet")
        source = f"results/{name}.json"
        (notebook.parent / "results").mkdir(exist_ok=True)
        _write(notebook.parent / source, json.dumps(body, indent=1, ensure_ascii=False) + "\n")

        def change(book):
            meta = book.setdefault("metadata", {}).setdefault("vc_tomography", {})
            runs = meta.setdefault("comparisons", [])
            old = next((r for r in runs if r.get("id") == name), None)
            if old is None:
                runs.append(old := {"id": name})
            old.update(label=request["label"], source=source, date=datetime.now().astimezone().isoformat(timespec="seconds"))
            for key in ("images", "window", "regions"):
                old.pop(key, None)      # they are in the source now
        edit_notebook(notebook, change)
        return name
    raise ValueError(f"unknown request {op!r}")
