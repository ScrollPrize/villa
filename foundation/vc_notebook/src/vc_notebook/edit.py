"""Editing pages in the browser: the text of a cell, and which cells a notebook has. Kept apart from the kernels' code, so that
a change here leaves running kernels current."""

from __future__ import annotations

from collections import OrderedDict
import copy
import secrets

from .catalog import edit_notebook, locked, read_notebook, replace_text, source_of, text_digest
from .rule import is_rule

CHANGED = "This page was changed somewhere else after you opened it for editing. Copy your version, leave editing, and edit again."


class EditConflict(ValueError):
    """The page on disk is no longer the one that was edited."""


def _markdown_text(path):
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _names(cells):
    return [dict(id=c.get("id"), digest=text_digest(source_of(c))) for c in cells]


def page_sources(path):
    """The text of each cell of a page as written, with a digest that saving checks. A Markdown file is one cell."""
    if path.suffix.lower() == ".ipynb":
        cells = read_notebook(path)["cells"]
        return [dict(n, kind="rule" if is_rule(c) else c["cell_type"], source=source_of(c)) for n, c in zip(_names(cells), cells)]
    text = _markdown_text(path)
    return [dict(id=None, kind="markdown", source=text, digest=text_digest(text))]


def save_source(path, index, was, source):
    """Replace the text of one cell, only if its current text still has the digest `was`. Outputs stay. Returns the new digest."""
    def check(old):
        if text_digest(old) not in (was, text_digest(source)):
            raise EditConflict(CHANGED)

    if path.suffix.lower() == ".ipynb":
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
        with locked(path):
            check(_markdown_text(path))
            replace_text(path, source)
    return text_digest(source)


class Removed:
    """Deleted cells with their outputs, so that a deletion can be undone while the viewer runs."""

    def __init__(self, keep=200):
        self.cells, self.keep = OrderedDict(), keep

    def add(self, path, cell):
        token = secrets.token_hex(8)
        self.cells[token] = (path, cell)
        while len(self.cells) > self.keep:
            self.cells.popitem(last=False)
        return token

    def get(self, path, token):
        where, cell = self.cells.get(token, (None, None))
        if where != path:
            raise EditConflict("The deleted cell is no longer kept, so it cannot be brought back.")
        return copy.deepcopy(cell)


def arrange_cells(path, was, cells, removed):
    """Move, delete and add cells of a notebook at once. was: the id and digest of each cell as the browser knows them. cells: the new
    order, each an index into was, {"kind", "source"} for a new cell, or {"restore": token} for a deleted one.
    Returns the id and digest of each cell now, and a token for each deleted one by its old index."""
    if path.suffix.lower() != ".ipynb":
        raise ValueError("Only a notebook has cells")
    kept = [c for c in cells if isinstance(c, int)]
    if len(set(kept)) != len(kept) or not all(0 <= i < len(was) for i in kept):
        raise ValueError("a cell can be used only once")
    result = {}

    def change(book):
        old = book["cells"]
        if _names(old) != [dict(id=w.get("id"), digest=w["digest"]) for w in was]:
            raise EditConflict(CHANGED)
        gone = [i for i in range(len(old)) if i not in set(kept)]
        if any(is_rule(old[i]) for i in gone):
            raise ValueError("The pass/fail rule is removed with its own Edit button")
        ids = {c.get("id") for c in old}
        with_ids = (book["nbformat"], book.get("nbformat_minor", 0)) >= (4, 5)

        def new_id():
            while (name := secrets.token_hex(4)) in ids:
                pass
            ids.add(name)
            return name

        def cell_for(item):
            if isinstance(item, int):
                return old[item]
            if "restore" in item:
                cell = removed.get(str(path), item["restore"])
                if cell.get("id") in ids and "id" in cell:
                    cell["id"] = new_id()
                return cell
            if item["kind"] not in ("markdown", "code"):
                raise ValueError("a new cell is markdown or code")
            cell = dict(cell_type=item["kind"], metadata={}, source=str(item["source"]).splitlines(keepends=True))
            if with_ids:
                cell["id"] = new_id()
            if item["kind"] == "code":
                cell.update(execution_count=None, outputs=[])
            return cell

        book["cells"] = [cell_for(c) for c in cells]
        result.update(cells=_names(book["cells"]), gone={i: old[i] for i in gone})

    edit_notebook(path, change)
    return dict(cells=result["cells"], removed={i: removed.add(str(path), c) for i, c in result["gone"].items()})
