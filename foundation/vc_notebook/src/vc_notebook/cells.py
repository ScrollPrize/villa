"""What code cells can call besides Python itself: display, markdown, table, check, publish_image, publish_file, publish_comparison and gpu.

Every kernel runs the text of this file, also on another machine: it needs only the standard library (publish_image also
NumPy). As a script it runs a command when the GPU is free, in one queue with the cells:
python cells.py --free 24 -- COMMAND
"""

import ast
import base64
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

CHECK_MIME = "application/x-vc-check+json"


class CheckFailed(AssertionError):
    pass


def bundle(value):
    """A value as a notebook shows it: its MIME types and their data."""
    data = {}
    if hasattr(value, "savefig"):      # a matplotlib figure
        import io
        file = io.BytesIO()
        value.savefig(file, format="png", bbox_inches="tight")
        data["image/png"] = base64.b64encode(file.getvalue()).decode()
    for name, mime in (("_repr_png_", "image/png"), ("_repr_markdown_", "text/markdown"), ("_repr_html_", "text/html")):
        if mime not in data and not isinstance(value, type) and hasattr(value, name):
            shown = getattr(value, name)()
            if shown is not None:
                data[mime] = base64.b64encode(shown).decode() if isinstance(shown, bytes) else shown
    return {**data, "text/plain": repr(value)}


def run_cell(code, name, ns):
    """Run code. The value of a last expression that does not end in a semicolon is returned."""
    tree = ast.parse(code, name, "exec")
    last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) and not code.rstrip().endswith(";") else None
    exec(compile(tree, name, "exec"), ns)
    return None if last is None else eval(compile(last, name, "eval"), ns)


def pyplot_figures():
    """The figures a cell left open in pyplot, closed."""
    plt = sys.modules.get("matplotlib.pyplot")
    figures = [plt.figure(n) for n in plt.get_fignums()] if plt else []
    shown = [bundle(f) for f in figures]
    if figures:
        plt.close("all")
    return shown


def judge(label, value, low=None, high=None):
    """What check() reports. A list or array passes if every value does; without limits the value itself must be true."""
    values = value.tolist() if hasattr(value, "tolist") else value
    flatten = lambda v: [x for part in v for x in flatten(part)] if isinstance(v, (list, tuple)) else [v]
    flat = flatten(values)
    if low is None and high is None:
        passed = bool(flat) and all(v == v and bool(v) for v in flat)
    else:
        passed = bool(flat) and all((low is None or v >= low) and (high is None or v <= high) for v in flat)
    number = lambda v: f"{v:.4g}" if isinstance(v, float) and math.isfinite(v) else str(v)
    text = number(flat[0]) if len(flat) == 1 else "[" + ", ".join(number(v) for v in flat[:12]) + (", …]" if len(flat) > 12 else "]")
    limits = f"{number(low)} to {number(high)}" if None not in (low, high) else f"at least {number(low)}" if low is not None else f"at most {number(high)}" if high is not None else ""
    return dict(label=str(label), passed=passed, value=text, limits=limits)


def check_text(result):
    return f"{'PASS' if result['passed'] else 'FAIL'} {result['label']}: {result['value']}" + (f" (expected {result['limits']})" if result["limits"] else "")


def table_data(rows, columns=None, digits=4):
    """What table() shows, as MIME types: a Markdown table and the same in plain text."""
    plain = lambda v: v.item() if hasattr(v, "item") and getattr(v, "ndim", 0) == 0 else v.tolist() if hasattr(v, "tolist") else v
    labels = dict(columns) if isinstance(columns, dict) else {}
    names = list(columns) if columns is not None else None
    if hasattr(rows, "itertuples") and hasattr(rows, "columns"):      # a pandas table, with its row labels unless they only count
        keys = list(rows.columns)
        data = [dict(zip(keys, r)) for r in rows.itertuples(index=False, name=None)]
        if list(rows.index) != list(range(len(data))):
            data = [{rows.index.name or "": i, **r} for i, r in zip(rows.index, data)]
        rows = data
    elif isinstance(rows, dict):                                       # one row for each key
        values = [(k, plain(v)) for k, v in rows.items()]
        rows = [{"": k, **v} if isinstance(v, dict) else [k, *(v if isinstance(v, (list, tuple)) else [v])] for k, v in values]
        if names is not None and rows and all(isinstance(r, dict) for r in rows) and "" not in names:
            names = ["", *names]
    rows = [r if isinstance(r, dict) else plain(r) for r in plain(rows)]
    if rows and all(isinstance(r, dict) for r in rows):
        names = names if names is not None else list(dict.fromkeys(k for r in rows for k in r))
        unknown = [n for n in names if not any(n in r for r in rows)]
        if unknown:
            raise ValueError(f"table: no row has {', '.join(map(repr, unknown))}")
        rows = [[r.get(n) for n in names] for r in rows]
    elif any(isinstance(r, dict) for r in rows):
        raise ValueError("table: give every row as a dict, or none")
    else:
        rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in rows]
        width = max(map(len, rows), default=len(names or ()))
        names = names if names is not None else [""] * width
        if len(names) != width or any(len(r) != width for r in rows):
            raise ValueError(f"table: {len(names)} columns, but rows of {sorted({len(r) for r in rows})} values")
    if not names:
        raise ValueError("table: nothing to show")

    def text(v):
        v = plain(v)
        if v is None:
            return ""
        if isinstance(v, (list, tuple)):
            return ", ".join(map(text, v))
        if isinstance(v, float) and math.isfinite(v):
            return f"{v:.0f}" if 10 ** digits <= abs(v) < 1e15 else f"{v:#.{digits}g}".rstrip(".")
        return " ".join(str(v).split())

    number = lambda v: isinstance(plain(v), (int, float)) and not isinstance(plain(v), bool)
    right = [any(number(r[i]) for r in rows) and all(r[i] is None or number(r[i]) for r in rows) for i in range(len(names))]
    lines = [[text(labels.get(n, n)) for n in names]] + [[text(v) for v in r] for r in rows]
    literal = lambda t: re.sub(r"([\\`*_~\[\]<>|&!])", r"\\\1", t)
    marked = ["| " + " | ".join(map(literal, line)) + " |" for line in lines]
    marked.insert(1, "| " + " | ".join("---:" if r else "---" for r in right) + " |")
    widths = [max(len(line[i]) for line in lines) for i in range(len(names))]
    padded = ["  ".join(t.rjust(w) if r else t.ljust(w) for t, w, r in zip(line, widths, right)).rstrip() for line in lines]
    return {"text/markdown": "\n".join(marked), "text/plain": "\n".join(padded)}


# The GPU queue. Whoever holds the lock file has the turn; it is released when its process ends.
def lock_path(index):
    return os.path.join("/tmp", f"vc_notebook-gpu{index}.lock")


def gpu_memory(index=0):
    """(free GB, what this process already holds of it counted as free; "GB program (pid)" of the others)"""
    def ask(query):
        r = subprocess.run(["nvidia-smi", "-i", str(index), "--format=csv,noheader,nounits", query], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("nvidia-smi: " + (r.stderr or r.stdout).strip())
        return [[v.strip() for v in line.split(",")] for line in r.stdout.splitlines() if line.strip()]

    apps = ask("--query-compute-apps=pid,used_memory,name")
    number = lambda v: float(v) / 1024 if v.replace(".", "").isdigit() else 0.0
    own = sum(number(a[1]) for a in apps if a[0] == str(os.getpid()))
    others = [f"{number(a[1]):.1f} GB {os.path.basename(a[2])} ({a[0]})" for a in apps if a[0] != str(os.getpid()) and number(a[1]) >= .5]
    free = ask("--query-gpu=memory.free")[0][0]
    if not free.replace(".", "").isdigit():      # one memory for CPU and GPU: nvidia-smi does not report it
        with open("/proc/meminfo") as f:
            free = str(next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1024)
        own = 0.0
    return float(free) / 1024 + own, others


class Turn:
    """This process's place in the queue of one machine's GPUs."""

    def __init__(self):
        self.files = {}

    def wait(self, free_gb, index=0, timeout=None, say=print, every=2.0):
        began, told = time.monotonic(), None

        def pause(reason):
            nonlocal told
            if timeout is not None and time.monotonic() - began > timeout:
                self.release()
                raise TimeoutError(f"GPU {index}: {reason} after {timeout:g} s")
            if re.sub(r"[\d.]+", "", reason) != told:      # not again when only an amount changed
                say(f"Waiting for GPU {index}: {reason}")
                told = re.sub(r"[\d.]+", "", reason)
            time.sleep(every)

        if index not in self.files:
            try:
                fd = os.open(lock_path(index), os.O_RDWR)
            except FileNotFoundError:
                fd = os.open(lock_path(index), os.O_RDWR | os.O_CREAT, 0o666)
                os.fchmod(fd, 0o666)      # for every user of this machine
            try:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        holder = os.pread(fd, 200, 0).decode(errors="replace").strip()
                        pause("another cell or job has its turn" + (f" ({holder})" if holder else ""))
            except BaseException:
                os.close(fd)
                raise
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"process {os.getpid()} in {os.getcwd()}\n".encode(), 0)
            self.files[index] = fd
        try:
            while True:
                free, others = gpu_memory(index)
                if free >= free_gb:
                    break
                pause(f"needs {free_gb:g} GB" + (", used by " + ", ".join(others) if others else f", {free:.1f} GB free"))
        except BaseException:
            self.release()
            raise
        if told:
            say(f"GPU {index} is free after {time.monotonic() - began:.0f} s")

    def release(self):
        for fd in self.files.values():
            os.ftruncate(fd, 0)
            os.close(fd)
        self.files = {}


def install(ns, call, emit):
    """Give a kernel's variables these functions. call(request) asks the notebook's machine and returns its reply;
    emit(data) shows output. Returns what to run after each cell."""
    turn = Turn()

    def ask(**request):
        reply = call(request)
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply.get("result")

    def send(to, write, **request):
        folder = tempfile.mkdtemp(prefix="vc_notebook-")
        try:
            path = os.path.join(folder, "data")
            write(path)
            return ask(to=str(to), source=path, **request)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def display(*values):
        """Show values: figures, images, tables or anything else."""
        for value in values:
            emit(bundle(value))

    def markdown(text):
        """Show Markdown text."""
        emit({"text/markdown": str(text), "text/plain": str(text)})

    def table(rows, columns=None, digits=4):
        """Show rows as a table: a list of dicts or of lists, a dict with one row per key, a 2-D array or a pandas table.
        columns: which to show, or the headings of rows without names; a dict also renames them. digits: significant digits."""
        emit(table_data(rows, columns, digits))

    def check(label, value, low=None, high=None, *, stop=True):
        """Show whether a value lies within its limits (or is true). A failure stops the cells that follow, unless stop=False."""
        result = judge(label, value, low, high)
        text = check_text(result)
        emit({CHECK_MIME: result, "text/plain": text})
        if stop and not result["passed"]:
            raise CheckFailed(text)
        return result["passed"]

    def publish_file(path, content):
        """Save text, bytes, a list or dict (as JSON), or a file named by a pathlib.Path as results/NAME in the experiment's folder."""
        def write(to):
            if hasattr(content, "read_bytes"):
                return shutil.copyfile(content, to)
            data = content if isinstance(content, (bytes, str)) else json.dumps(content, indent=1) + "\n"
            with open(to, "wb") as f:
                f.write(data if isinstance(data, bytes) else data.encode())
        return send(path, write, op="file")

    def publish_image(path, image, **options):
        """Save an array as images/NAME.tif or a uint8 one as images/NAME.png or previews/NAME.png in the experiment's folder.
        options: pixel_um, pyramid, scale and offset of vc_notebook.save_image."""
        import numpy as np

        def write(to):
            with open(to, "wb") as f:
                np.save(f, np.ascontiguousarray(image), allow_pickle=False)
        return send(path, write, op="image", options=options)

    def publish_comparison(id, label, images, **body):
        """Show published images side by side in the viewer. images: paths, or dicts with src, label and further fields.
        body: window, size, regions, table, note, start."""
        images = [{"src": i} if isinstance(i, str) else dict(i) for i in images]
        return ask(op="comparison", id=str(id), label=str(label), body=dict(body, images=images))

    def gpu(free_gb, index=0, timeout=None):
        """Wait for this machine's GPU: for the turn, which the cell keeps until it ends, and for free_gb of free memory."""
        turn.wait(free_gb, index, timeout, say=lambda text: print(text, flush=True))

    for f in (markdown, table, check, publish_file, publish_image, publish_comparison, gpu):
        ns[f.__name__] = f
    ns.setdefault("display", display)
    ns["CheckFailed"] = CheckFailed
    return turn.release


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run a command when the GPU is free, in one queue with notebook cells that call gpu().")
    parser.add_argument("--free", type=float, required=True, metavar="GB", help="free GPU memory to wait for")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=float, metavar="SECONDS")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("name a command after --")
    turn = Turn()
    turn.wait(args.free, args.gpu, args.timeout, say=lambda text: print(text, file=sys.stderr, flush=True))
    for fd in turn.files.values():
        os.set_inheritable(fd, True)      # the command takes this process's place, and with it the turn
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
