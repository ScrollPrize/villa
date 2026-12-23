"""An experiment's pass/fail rule: a code cell tagged "rule" that judges the published results.

The rule is a formula, or Python that calls check(). It sees the files of the experiment's folder and nothing of the kernel, so it
can be written before there are results and checked again at any time. python -m vc_notebook.rule FOLDER reads one from stdin."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from . import cells
from .catalog import edit_notebook, read_notebook, revision, source_digest, source_of

TAG = "rule"
SECONDS = 600


def is_rule(cell: dict) -> bool:
    return cell.get("cell_type") == "code" and TAG in cell.get("metadata", {}).get("tags", [])


def find(book: dict) -> dict | None:
    rules = [c for c in book["cells"] if is_rule(c)]
    if len(rules) > 1:
        raise ValueError("an experiment has one rule: put several conditions in one cell")
    return rules[0] if rules else None


@lru_cache(maxsize=1024)
def _digest(path: Path, version: str) -> str:
    # The bytes of a slice take seconds to read: its size and date stand for them.
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.stat().st_size < 1 << 24 else version


def _fingerprint(folder: Path, name: str) -> str:
    try:
        return _digest(folder / name, revision(folder / name))
    except OSError:
        return ""


def _has_results(book: dict, folder: Path) -> bool:
    return any(c.get("outputs") for c in book["cells"] if c.get("cell_type") == "code" and not is_rule(c)) or \
        any(not p.name.startswith(".") for name in ("results", "images") for p in (folder / name).glob("*"))


def note_definition(book: dict, folder: Path) -> None:
    """Record when the rule got its present text, and whether there were results by then."""
    cell = find(book)
    if cell is not None and source_of(cell).strip():
        meta = cell.setdefault("metadata", {})
        if meta.get("vc_rule", {}).get("source") != source_digest(cell):
            meta["vc_rule"] = {"defined": datetime.now().astimezone().isoformat(timespec="seconds"), "source": source_digest(cell),
                               "after_results": _has_results(book, folder)}


def write(notebook: Path, source: str) -> None:
    """Put this rule in a notebook, after its first Markdown cell. An empty one removes it."""
    source = source.strip()
    if source:
        try:
            compile(source, "<rule>", "exec")
        except SyntaxError as exc:
            raise ValueError(f"Line {exc.lineno}: {exc.msg}") from exc

    def change(book):
        cell = find(book)
        if not source:
            if cell is not None:
                book["cells"].remove(cell)
            return
        if cell is None:
            cell = {"cell_type": "code", "execution_count": None, "id": "rule", "metadata": {"tags": [TAG]}, "outputs": []}
            first = next((i for i, c in enumerate(book["cells"]) if c["cell_type"] == "markdown"), -1)
            book["cells"].insert(first + 1, cell)
        if source_of(cell) != source:
            cell["source"] = source.splitlines(keepends=True)
            note_definition(book, notebook.parent)
    edit_notebook(notebook, change)


def state(cell: dict, folder: Path) -> dict:
    """verdict: passed, failed, error (it could not be evaluated), changed (the rule or what it read changed since) or unchecked."""
    ran, defined = cell.get("metadata", {}).get("vc_notebook") or {}, cell.get("metadata", {}).get("vc_rule") or {}
    known = defined.get("source") == source_digest(cell)
    verdict = ran.get("verdict", "unchecked")
    if "verdict" in ran and (ran.get("source") != source_digest(cell) or any(_fingerprint(folder, n) != v for n, v in ran.get("read", {}).items())):
        verdict = "changed"
    return {"verdict": verdict, "checked": ran.get("started", ""), "defined": defined.get("defined", "") if known else "",
            "after_results": bool(defined.get("after_results")) if known else None}


class _Results(Mapping):
    """The JSON and CSV files of results/ by name without suffix, read when they are asked for."""

    def __init__(self, folder: Path, read: dict):
        self._folder, self._read, self._values = folder, read, {}
        self._files = {p.stem: p for p in sorted((folder / "results").glob("*")) if p.suffix.lower() in (".json", ".csv") and not p.name.startswith(".")}

    def __getitem__(self, name):
        if name not in self._files:
            raise KeyError(f"no results/{name}.json or .csv; there are: " + (", ".join(self._files) or "none"))
        if name not in self._values:
            path = self._files[name]
            self._read["results/" + path.name] = _fingerprint(self._folder, "results/" + path.name)
            with open(path, encoding="utf-8", newline="") as f:
                self._values[name] = json.load(f) if path.suffix.lower() == ".json" else [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]
        return self._values[name]

    def __iter__(self):
        return iter(self._files)

    def __len__(self):
        return len(self._files)


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def judge(source: str, folder: Path, emit) -> dict:
    """Evaluate a rule in this process. Returns its verdict and the fingerprints of the files it read. emit takes notebook outputs."""
    import math
    import numpy as np

    folder, read, judged = folder.resolve(), {}, []

    def image(name):
        """A published slice, as an array."""
        from vc_reader import images
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"{name} is not in the experiment's folder")
        read[name] = _fingerprint(folder, name)
        return images.read(path)

    def check(label, value, low=None, high=None, **_):
        """Judge a value by its limits, or by itself without them. The rule passes if every check does."""
        judged.append(cells.judge(label, value, low, high))
        emit({"output_type": "display_data", "data": {cells.CHECK_MIME: judged[-1], "text/plain": cells.check_text(judged[-1])}, "metadata": {}})
        return judged[-1]["passed"]

    show = lambda data: emit({"output_type": "display_data", "data": data, "metadata": {}})
    ns = {"__name__": "__main__", "results": _Results(folder, read), "image": image, "check": check, "np": np, "math": math,
          "display": lambda *values: [show(cells.bundle(v)) for v in values] and None,
          "markdown": lambda text: show({"text/markdown": str(text), "text/plain": str(text)}),
          "table": lambda rows, columns=None, digits=4: show(cells.table_data(rows, columns, digits))}
    try:
        value = cells.run_cell(source, "<rule>", ns)
        if value is not None and not (judged and value is judged[-1]["passed"]):
            if np.asarray(value).dtype != bool:
                raise ValueError(f"The formula gives {value!r}, not true or false: compare it with something")
            check("The rule", value)
        if not judged:
            raise ValueError("The rule judged nothing: end it with a formula, or call check(label, value, low, high)")
        verdict = "passed" if all(j["passed"] for j in judged) else "failed"
    except Exception as exc:
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != "<rule>":
            tb = tb.tb_next
        emit({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc),
              "traceback": "".join(traceback.format_exception(type(exc), exc, tb)).splitlines()})
        verdict = "error"
    return {"verdict": verdict, "read": read}


class RuleRun:
    """One evaluation of a rule, in a Python of its own."""

    def __init__(self, source: str, folder: Path):
        self.source = source
        self.proc = subprocess.Popen([sys.executable, "-m", "vc_notebook.rule", str(folder.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", start_new_session=True)

    def result(self) -> tuple[dict, list[dict]]:
        try:
            said, _ = self.proc.communicate(self.source, timeout=SECONDS)
            text = "The check ended without a verdict"
        except subprocess.TimeoutExpired:
            text = f"The check did not end within {SECONDS} s"
            self.proc.kill()
            said, _ = self.proc.communicate()
        head, _, last = said.rstrip("\n").rpartition("\n")
        try:
            reply = json.loads(last)
            return reply["result"], reply["outputs"]
        except (ValueError, KeyError, TypeError):
            return {"verdict": "error", "read": {}}, [{"output_type": "error", "ename": "RuleStopped", "evalue": text, "traceback": [*said.splitlines()[-20:], text]}]

    def interrupt(self) -> None:
        self.proc.kill()


def main() -> None:
    import contextlib
    import io

    outputs, wire = [], os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)      # what compiled code prints is not the reply

    class Stream(io.TextIOBase):
        def write(self, text):
            if outputs and outputs[-1]["output_type"] == "stream":
                outputs[-1]["text"] += text
            elif text:
                outputs.append({"output_type": "stream", "name": "stdout", "text": text})
            return len(text)

    os.chdir(sys.argv[1])      # only now: this package may have been found through a relative path
    source = sys.stdin.read()
    with contextlib.redirect_stdout(Stream()):
        result = judge(source, Path(sys.argv[1]), outputs.append)
    wire.write("\n" + json.dumps({"result": result, "outputs": outputs}) + "\n")
    wire.close()


if __name__ == "__main__":
    main()
