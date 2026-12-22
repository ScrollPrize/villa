"""Opt-in notebook cell execution, via Jupyter kernels or a plain Python worker, here or on another machine over ssh."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import shutil
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic
from urllib.parse import urlsplit

from . import rule as rules
from .catalog import asset, edit_notebook, read_notebook, source_digest, source_of
from .publish import publish

_CELLS = Path(__file__).with_name("cells.py").read_text(encoding="utf-8")      # the functions every kernel gives its cells


def _has_ipykernel(python_exe: str) -> bool:
    try:
        res = subprocess.run(
            [python_exe, "-c", "import ipykernel"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _python_version(python_exe: str) -> str:
    try:
        res = subprocess.run(
            [python_exe, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _label_for_python(exe: Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    parts = exe.parts
    ver = _python_version(str(exe))
    ver_s = f" (Python {ver})" if ver else ""
    for i, part in enumerate(parts):
        if part in (".venv", "venv", "envs") and i > 0:
            parent = parts[i - 1]
            return f"{parent}/{part}{ver_s}"
    return f"{exe.parent.parent.name}/{exe.name}{ver_s}"


def discover_envs(root: Path, extra_pythons: list[str] | tuple[str, ...] = ()) -> list[dict]:
    """Discover selectable local Python environments for opt-in notebook execution."""
    root = Path(root).resolve()
    candidates: list[tuple[str | None, Path | str]] = []
    seen: set[Path | str] = set()

    def add(path_like: str | Path, label: str | None = None) -> None:
        p = Path(path_like)
        if not p.is_file() or not os.access(p, os.X_OK):
            return
        # Keep venv symlink path (don't resolve past .venv/bin/python -> system python!)
        key = Path(os.path.abspath(str(p)))
        if key in seen:
            return
        seen.add(key)
        candidates.append((label, key))

    for spec in extra_pythons:
        if "=" in spec:
            lbl, path_s = spec.split("=", 1)
        else:
            lbl, path_s = None, spec
        if path_s.startswith("ssh://"):
            if path_s in seen:
                continue
            seen.add(path_s)
            candidates.append((lbl and lbl.strip() or urlsplit(path_s).hostname, path_s))
            _worker_command(path_s)      # refuses a malformed address now, not at the first cell
        else:
            add(path_s, lbl and lbl.strip())

    # Current interpreter first
    add(sys.executable)

    # Walk up from root looking for .venv/bin/python and sibling .venv/bin/python
    cur = root
    for _ in range(5):
        add(cur / ".venv/bin/python")
        add(cur / "venv/bin/python")
        if cur.parent == cur:
            break
        cur = cur.parent

    # Registered Jupyter kernelspecs (if jupyter_client is installed)
    try:
        from jupyter_client.kernelspec import KernelSpecManager

        ksm = KernelSpecManager()
        for kname, kdir in ksm.find_kernel_specs().items():
            try:
                spec = ksm.get_kernel_spec(kname)
                if spec.argv and Path(spec.argv[0]).name.startswith("python"):
                    add(spec.argv[0], f"Jupyter: {spec.display_name}")
            except Exception:
                pass
    except ImportError:
        pass

    has_jc = False
    try:
        import jupyter_client  # noqa: F401
        has_jc = True
    except ImportError:
        pass

    envs = []
    for lbl, exe in candidates:
        remote = isinstance(exe, str)
        use_jupyter = not remote and has_jc and _has_ipykernel(str(exe))
        envs.append({
            "id": "env-" + hashlib.sha256(str(exe).encode()).hexdigest()[:12],      # the same in every viewer
            "label": (lbl if remote else _label_for_python(exe, lbl)) + (" · Jupyter" if use_jupyter else " · Python"),
            "python": str(exe),
            "kind": "jupyter" if use_jupyter else "python",
        })
    return envs


# The worker of environments without ipykernel and of other machines: needs only Python's standard library.
# One JSON object a line. In: {"code"}, {"interrupt"} or {"reply", "id"}; the end of the input ends the worker, even within a cell.
# Out: {"stream", "text"} as it is printed, {"display"} and {"request", "id"} from cells.py, then {"done", "outputs"}.
_WORKER = r"""
import io, json, linecache, os, queue, signal, sys, threading, traceback, types

os.environ.setdefault("MPLBACKEND", "Agg")

wire = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)      # what compiled code prints must not end up between the messages
lock = threading.Lock()

def send(**message):
    with lock:
        wire.write(json.dumps(message) + "\n")
        wire.flush()

class Stream(io.TextIOBase):
    encoding = "utf-8"
    def __init__(self, name):
        self.stream = name
    def writable(self):
        return True
    def write(self, text):
        if text:
            send(stream=self.stream, text=text)
        return len(text)

cells, replies = queue.Queue(), queue.Queue()
busy = threading.Event()

def listen(source):
    for raw in source:
        message = json.loads(raw)
        if "code" in message:
            cells.put(message["code"])
        elif "reply" in message:
            replies.put(message)
        elif busy.is_set():
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    os._exit(0)

threading.Thread(target=listen, args=(sys.stdin,), daemon=True).start()
sys.stdin = open(os.devnull)
sys.stdout, sys.stderr = Stream("stdout"), Stream("stderr")
ns = {"__name__": "__main__"}
count = asked = 0

def call(request):
    global asked
    asked += 1
    send(request=request, id=asked)
    while True:
        message = replies.get()
        if message["id"] == asked:      # not one that an interrupted cell no longer waited for
            return message["reply"]

helpers = types.ModuleType("vc_notebook_cells")
exec(compile(CELLS, "<vc_notebook cells>", "exec"), helpers.__dict__)
after = helpers.install(ns, call, lambda data: send(display=data))

while True:
    try:
        code = cells.get()
    except KeyboardInterrupt:
        continue
    count += 1
    outputs = []
    name = f"<cell {count}>"
    linecache.cache[name] = (len(code), None, code.splitlines(keepends=True), name)
    try:
        busy.set()
        value = helpers.run_cell(code, name, ns)
        if value is not None:
            outputs.append({"output_type": "execute_result", "execution_count": count, "data": helpers.bundle(value), "metadata": {}})
        for data in helpers.pyplot_figures():
            send(display=data)
    except SystemExit as exc:
        outputs.append({"output_type": "stream", "name": "stderr", "text": [f"SystemExit: {exc}\n"]})
    except BaseException as exc:
        tb = exc.__traceback__
        while tb is not None and not tb.tb_frame.f_code.co_filename.startswith("<cell"):
            tb = tb.tb_next      # leave out the worker's own frames
        outputs.append({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc),
                        "traceback": [str(exc)] if isinstance(exc, helpers.CheckFailed) else "".join(traceback.format_exception(type(exc), exc, tb)).splitlines()})
    finally:
        busy.clear()
        after()
    send(done=count, outputs=outputs)
""".replace("CELLS", repr(_CELLS), 1)

# The same functions in a Jupyter kernel. It asks through input(), which the notebook's process answers.
_ASK = "vc_notebook:"
_JUPYTER = """
def _vc_notebook():
    import json, types
    from IPython import get_ipython
    from IPython.display import display
    shell = get_ipython()
    helpers = types.ModuleType("vc_notebook_cells")
    exec(compile(CELLS, "<vc_notebook cells>", "exec"), helpers.__dict__)
    after = helpers.install(shell.user_ns, lambda request: json.loads(shell.kernel.raw_input(ASK + json.dumps(request))),
                            lambda data: display(data, raw=True))
    shell.events.register("post_run_cell", lambda *_: after())
_vc_notebook()
del _vc_notebook
""".replace("CELLS", repr(_CELLS), 1).replace("ASK", repr(_ASK), 1)


def _fetch(python: str, source: str, target: str) -> None:
    """Copy a file that a kernel wrote, from its machine."""
    if not python.startswith("ssh://"):
        shutil.copyfile(source, target)
        return
    with open(target, "wb") as f:
        done = subprocess.run([*_ssh(python), shlex.join(["cat", "--", source])], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.PIPE)
    if done.returncode:
        raise OSError("Could not copy the file: " + done.stderr.decode(errors="replace").strip())


def _answer(request: dict, python: str, notebook: Path | None) -> dict:
    """The reply to a cell that asks for something on this machine."""
    if notebook is None:
        return {"error": "There is no notebook to publish to"}
    try:
        return {"result": publish(request, notebook, lambda source, target: _fetch(python, source, target))}
    except Exception as exc:      # the cell's to handle: the kernel goes on
        return {"error": f"{type(exc).__name__}: {exc}"}


def _worker_command(python: str) -> list[str]:
    """The worker's command line. python: a local path, or ssh://[user@]host[:port]/path of a Python on another machine."""
    if not python.startswith("ssh://"):
        return [python, "-u", "-c", _WORKER]
    return [*_ssh(python), shlex.join([urlsplit(python).path, "-u", "-c", _WORKER])]


def _ssh(python: str) -> list[str]:
    url = urlsplit(python)
    if not url.hostname or url.hostname.startswith("-") or len(url.path) < 2:
        raise ValueError(f"Expected ssh://[user@]host[:port]/path/to/python, not {python}")
    host = f"{url.username}@{url.hostname}" if url.username else url.hostname
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", *(["-p", str(url.port)] if url.port else []), "--", host]


def _split_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True) if text else []


def _merge_stream(outputs: list[dict], name: str, text: str) -> None:
    if not text:
        return
    if outputs and outputs[-1].get("output_type") == "stream" and outputs[-1].get("name") == name:
        outputs[-1]["text"] = _split_lines("".join(outputs[-1]["text"]) + text)
    else:
        outputs.append({"output_type": "stream", "name": name, "text": _split_lines(text)})


class _JupyterSession:
    """Full Jupyter protocol kernel session via jupyter_client."""

    def __init__(self, python_exe: str, cwd: Path):
        from jupyter_client import KernelManager

        self.python_exe = python_exe
        self.cwd = cwd
        self.km = KernelManager()
        self.km.kernel_cmd = [python_exe, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        self.km.start_kernel(cwd=str(cwd), env=env)
        self.kc = self.km.client()
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=30)
        _, outputs = self.execute(_JUPYTER, silent=True)
        if any(o["output_type"] == "error" for o in outputs):
            raise RuntimeError("The kernel did not start: " + "\n".join(outputs[-1]["traceback"]))

    def execute(self, code: str, on_output=None, notebook: Path | None = None, silent: bool = False) -> tuple[int | None, list[dict]]:
        msg_id = self.kc.execute(code, store_history=not silent, allow_stdin=True)
        outputs: list[dict] = []
        exec_count: int | None = None
        idle = False
        reply_done = False

        while not (idle and reply_done):
            # Drain iopub messages
            while True:
                try:
                    msg = self.kc.get_iopub_msg(timeout=0.05)
                except queue.Empty:
                    break
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                mtype = msg.get("msg_type")
                content = msg.get("content", {})
                if mtype == "status" and content.get("execution_state") == "idle":
                    idle = True
                elif mtype == "stream":
                    _merge_stream(outputs, content.get("name", "stdout"), content.get("text", ""))
                    if on_output:
                        on_output(exec_count, outputs)
                elif mtype == "display_data":
                    outputs.append({
                        "output_type": "display_data",
                        "data": content.get("data", {}),
                        "metadata": content.get("metadata", {}),
                    })
                    if on_output:
                        on_output(exec_count, outputs)
                elif mtype == "execute_result":
                    exec_count = content.get("execution_count", exec_count)
                    outputs.append({
                        "output_type": "execute_result",
                        "execution_count": exec_count,
                        "data": content.get("data", {}),
                        "metadata": content.get("metadata", {}),
                    })
                    if on_output:
                        on_output(exec_count, outputs)
                elif mtype == "error":
                    outputs.append({
                        "output_type": "error",
                        "ename": content.get("ename", "Error"),
                        "evalue": content.get("evalue", ""),
                        "traceback": content.get("traceback", []),
                    })
                    if on_output:
                        on_output(exec_count, outputs)

            try:
                asked = self.kc.get_stdin_msg(timeout=0)
                prompt = asked["content"].get("prompt", "")
                if asked.get("parent_header", {}).get("msg_id") == msg_id:      # \x04 ends any other input() with EOFError
                    self.kc.input(json.dumps(_answer(json.loads(prompt[len(_ASK):]), self.python_exe, notebook)) if prompt.startswith(_ASK) else "\x04")
            except queue.Empty:
                pass

            if not reply_done:
                try:
                    reply = self.kc.get_shell_msg(timeout=0.05)
                    if reply.get("parent_header", {}).get("msg_id") == msg_id:
                        ec = reply.get("content", {}).get("execution_count")
                        if isinstance(ec, int):
                            exec_count = ec
                        reply_done = True
                except queue.Empty:
                    pass
        return exec_count, outputs

    def interrupt(self) -> None:
        self.km.interrupt_kernel()

    def shutdown(self) -> None:
        try:
            self.kc.stop_channels()
        except Exception:
            pass
        try:
            self.km.shutdown_kernel(now=True)
        except Exception:
            pass


class _WorkerSession:
    """A stateful plain Python worker, here or on another machine."""

    def __init__(self, python: str, cwd: Path):
        self.python = python
        self.proc = subprocess.Popen(
            _worker_command(python), cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED="1"),
            start_new_session=True,
        )
        self._events: queue.Queue = queue.Queue()
        self._send_lock = Lock()
        for name in ("stdout", "stderr"):
            Thread(target=self._read, args=(name,), daemon=True).start()

    def _read(self, name: str) -> None:
        for line in getattr(self.proc, name):
            self._events.put((name, line))
        self._events.put((name, None))

    def _send(self, **message) -> None:
        with self._send_lock:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()

    def execute(self, code: str, on_output=None, notebook: Path | None = None) -> tuple[int | None, list[dict]]:
        outputs: list[dict] = []
        try:
            self._send(code=code)
        except OSError:
            pass      # the worker is gone: its last words and the end of its output follow
        while True:
            source, line = self._events.get()
            if source == "stderr":      # what compiled code and ssh print
                if line is not None:
                    _merge_stream(outputs, "stderr", line)
            elif line is None:
                self._events.put((source, None))      # later cells end here as well
                outputs.append({"output_type": "error", "ename": "KernelDied", "evalue": "The Python worker ended. Restart the kernel.",
                                "traceback": ["The Python worker ended. Restart the kernel."]})
                return None, outputs
            else:
                message = json.loads(line)
                if "done" in message:
                    return message["done"], outputs + message["outputs"]
                if "request" in message:
                    try:
                        self._send(reply=_answer(message["request"], self.python, notebook), id=message["id"])
                    except OSError:
                        pass
                    continue
                if "display" in message:
                    outputs.append({"output_type": "display_data", "data": message["display"], "metadata": {}})
                else:
                    _merge_stream(outputs, message["stream"], message["text"])
            if on_output:
                on_output(None, outputs)

    def interrupt(self) -> None:
        try:
            self._send(interrupt=True)
        except OSError:
            pass

    def shutdown(self) -> None:
        try:
            self.proc.stdin.close()      # ends the worker, also on another machine
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _find(book: dict, key) -> dict | None:
    """The code cell with this ID (or, without one, at this index): cells may move while others run."""
    cells = book["cells"]
    cell = cells[key] if isinstance(key, int) and key < len(cells) else next((c for c in cells if c.get("id") == key), None)
    return cell if cell and cell.get("cell_type") == "code" else None


class ExecutionManager:
    """Manages opt-in notebook execution sessions and atomic .ipynb persistence."""

    def __init__(self, root: Path, extra_pythons: list[str] | tuple[str, ...] = ()):
        self.root = Path(root).resolve()
        self.pythons: list[str] = []
        self.envs: list[dict] = []
        self._discover = Lock()
        self.env_list(extra_pythons)
        self._lock = Lock()
        self._sessions: dict[str, tuple[str, _JupyterSession | _WorkerSession]] = {}
        self._rules: dict[str, rules.RuleRun] = {}
        self._state: dict[str, dict] = {}

    def env_list(self, pythons: list[str] | tuple[str, ...] = ()) -> list[dict]:
        """The environments, with those of these pythons added."""
        with self._discover:
            new = [p for p in pythons if p not in self.pythons]
            if new or not self.envs:
                found = discover_envs(self.root, [*new, *self.pythons])
                self.pythons = [*new, *self.pythons]
                self.envs, self._env_by_id = found, {e["id"]: e for e in found}
            return list(self.envs)

    def kernels(self) -> list[dict]:
        """The notebooks that have a kernel or are starting one, and whether a cell is running."""
        with self._lock:
            running = {page for page, st in self._state.items() if st.get("running")}
            return [{"page": page, "running": page in running} for page in sorted(running | self._sessions.keys())]

    def status(self, rel_path: str) -> dict:
        with self._lock:
            st = dict(self._state.get(rel_path, {"running": False, "cell_index": None, "env_id": None, "error": None}))
            sess = self._sessions.get(rel_path)
            st["active_env"] = sess[0] if sess else None
            if st["running"] and st.get("cell_started"):
                st["elapsed"] = round(monotonic() - st["cell_started"], 1)
            return st

    def _get_or_start(self, rel_path: str, env_id: str, cwd: Path):
        env = self._env_by_id.get(env_id) or (self.envs[0] if self.envs else None)
        if not env:
            raise RuntimeError("No usable Python environment found")
        with self._lock:
            existing = self._sessions.get(rel_path)
            if existing is not None:
                if existing[0] == env["id"]:
                    return env, existing[1]
                # Switching env: cleanly shut down old kernel first
                old_sess = existing[1]
                del self._sessions[rel_path]
            else:
                old_sess = None
        if old_sess is not None:
            old_sess.shutdown()
        sess = _JupyterSession(env["python"], cwd) if env["kind"] == "jupyter" else _WorkerSession(env["python"], cwd)
        with self._lock:
            self._sessions[rel_path] = (env["id"], sess)
        return env, sess

    def _write_cell_result(self, nb_path: Path, key, exec_count: int | None, outputs: list[dict], ran: dict | None = None) -> None:
        def change(book):
            cell = _find(book, key)
            if cell is None:
                return
            cell["execution_count"] = exec_count
            cell["outputs"] = outputs
            if ran:
                cell.setdefault("metadata", {})["vc_notebook"] = ran
            else:
                cell.get("metadata", {}).pop("vc_notebook", None)
        edit_notebook(nb_path, change)

    def run_cells(self, rel_path: str, cell_indices: list[int], env_id: str, wait: bool = False, on_cell=None) -> dict:
        nb_path = asset(self.root, rel_path)
        if nb_path.suffix.lower() != ".ipynb":
            raise ValueError("Only .ipynb notebooks can be executed")
        book = read_notebook(nb_path)
        valid_indices = [
            i for i in cell_indices
            if isinstance(i, int) and 0 <= i < len(book["cells"]) and book["cells"][i].get("cell_type") == "code"
        ]
        if not valid_indices:
            raise ValueError("No valid code cells selected")
        # The rule judges what the other cells publish, so it comes last wherever it stands.
        valid_indices.sort(key=lambda i: rules.is_rule(book["cells"][i]))
        keys = {i: book["cells"][i].get("id") or i for i in valid_indices}
        with self._lock:
            cur = self._state.get(rel_path)
            if cur and cur.get("running"):
                raise RuntimeError("This notebook already has a cell running")
            self._state[rel_path] = {
                "running": True,
                "interrupted": False,
                "cell_index": valid_indices[0],
                "queue": list(valid_indices),
                "env_id": env_id,
                "error": None,
                "started": monotonic(),
            }

        def worker():
            try:
                if any(rules.is_rule(c) for c in book["cells"]):
                    edit_notebook(nb_path, lambda book: rules.note_definition(book, nb_path.parent))      # before these cells give results
                failed = False
                for ci in valid_indices:
                    if rules.is_rule(book["cells"][ci]):
                        break
                    env, sess = self._get_or_start(rel_path, env_id, nb_path.parent)
                    with self._lock:
                        st = self._state.get(rel_path, {})
                        if not st.get("running") or st.get("interrupted"):
                            break
                        st["cell_index"] = ci
                        st["env_id"] = env["id"]
                        st["cell_started"] = monotonic()
                    cell = _find(read_notebook(nb_path), keys[ci])
                    if cell is None:
                        raise RuntimeError(f"Cell {keys[ci]} is no longer in the notebook")
                    ran = {"environment": env["label"].rsplit(" · ", 1)[0], "started": datetime.now().astimezone().isoformat(timespec="seconds"),
                           "source": source_digest(cell)}
                    self._write_cell_result(nb_path, keys[ci], None, [])      # the old output is not this run's
                    began = monotonic()
                    last_flush = [0.0]

                    def on_partial(ec, outs):
                        now = monotonic()
                        if now - last_flush[0] >= 0.4:
                            last_flush[0] = now
                            try:
                                self._write_cell_result(nb_path, keys[ci], ec, outs)
                            except OSError:
                                pass

                    ec, outs = sess.execute(source_of(cell), on_output=on_partial, notebook=nb_path)
                    ran["seconds"] = round(monotonic() - began, 1)
                    self._write_cell_result(nb_path, keys[ci], ec, outs, ran)
                    if on_cell:
                        on_cell(keys[ci], ec, outs, ran)
                    # Stop Run-All if a cell raised an error
                    if any(o.get("output_type") == "error" for o in outs):
                        failed = True
                        break
                if not failed:
                    self._check_rule(rel_path, nb_path, asked=any(rules.is_rule(book["cells"][i]) for i in valid_indices), on_cell=on_cell)
            except Exception as exc:
                with self._lock:
                    self._state[rel_path]["error"] = str(exc)
            finally:
                with self._lock:
                    if rel_path in self._state:
                        self._state[rel_path]["running"] = False
                        self._state[rel_path]["cell_index"] = None

        thread = Thread(target=worker, daemon=True)
        thread.start()
        if wait:
            thread.join()
        return self.status(rel_path)

    def _check_rule(self, rel_path: str, nb_path: Path, asked: bool, on_cell=None) -> None:
        """Evaluate the notebook's rule if it was asked for, or if it or what it read has changed since its last verdict."""
        book = read_notebook(nb_path)
        cell = rules.find(book)
        if cell is None or not source_of(cell).strip() or (not asked and rules.state(cell, nb_path.parent)["verdict"] in ("passed", "failed")):
            return
        index = next(i for i, c in enumerate(book["cells"]) if c is cell)
        key = cell.get("id") or index
        with self._lock:
            st = self._state[rel_path]
            if st.get("interrupted") or not st.get("running"):
                return
            run = self._rules[rel_path] = rules.RuleRun(source_of(cell), nb_path.parent)
            st.update(cell_index=index, cell_started=monotonic())
        ran = {"environment": "Rule", "started": datetime.now().astimezone().isoformat(timespec="seconds"), "source": source_digest(cell)}
        try:
            self._write_cell_result(nb_path, key, None, [])
            result, outputs = run.result()
        finally:
            run.interrupt()
            with self._lock:
                self._rules.pop(rel_path, None)
        ran.update(result, seconds=round(monotonic() - self._state[rel_path]["cell_started"], 1))
        self._write_cell_result(nb_path, key, None, outputs, ran)
        if on_cell:
            on_cell(key, None, outputs, ran)

    def interrupt(self, rel_path: str) -> dict:
        with self._lock:
            sess = self._rules.get(rel_path) and ("", self._rules[rel_path]) or self._sessions.get(rel_path)
            if rel_path in self._state:
                self._state[rel_path]["interrupted"] = True
                self._state[rel_path]["queue"] = []
        if sess is not None:
            sess[1].interrupt()
        return self.status(rel_path)

    def restart(self, rel_path: str) -> dict:
        with self._lock:
            sess = self._sessions.pop(rel_path, None)
            if rel_path in self._rules:
                self._rules[rel_path].interrupt()
            if rel_path in self._state:
                self._state[rel_path]["running"] = False
                self._state[rel_path]["cell_index"] = None
                self._state[rel_path]["error"] = None
        if sess is not None:
            sess[1].shutdown()
        return self.status(rel_path)

    def shutdown_all(self) -> None:
        with self._lock:
            items = list(self._sessions.values())
            self._sessions.clear()
        for _, sess in items:
            sess.shutdown()


def check_rule(root: Path, page: str, report=print) -> str:
    """Evaluate an experiment's rule on its published results and save the verdict: passed, failed or error."""
    manager, said = ExecutionManager(root), []
    index = next((i for i, c in enumerate(read_notebook(asset(manager.root, page))["cells"]) if rules.is_rule(c)), None)
    if index is None:
        raise ValueError(f"{page} has no rule")

    def on_cell(key, count, outputs, ran):
        said.append(ran["verdict"])
        for o in outputs:
            report("".join(o.get("text") or o.get("data", {}).get("text/plain") or "\n".join(o.get("traceback", []))).rstrip("\n"))
    state = manager.run_cells(page, [index], "", wait=True, on_cell=on_cell)
    if state["error"] or not said:
        raise RuntimeError(state["error"] or "The rule is empty")
    return said[0]


def run_notebook(root: Path, page: str, env: str = "", pythons: list[str] | tuple[str, ...] = (), report=print) -> bool:
    """Run every code cell of a page in a new kernel and save the outputs. env: the start of an environment's label."""
    manager = ExecutionManager(root, pythons)
    chosen = next((e for e in manager.envs if e["label"].lower().startswith(env.lower())), None)
    if chosen is None:
        raise ValueError(f"No environment starts with {env!r}; there are: " + ", ".join(e["label"] for e in manager.envs))
    failed = []

    def on_cell(key, count, outputs, ran):
        report(f"[{count}] {key} ({ran['seconds']:.1f} s)")
        for o in outputs:
            failed.extend([key] if o["output_type"] == "error" else [])
            text = o.get("text") or o.get("data", {}).get("text/plain") or [line + "\n" for line in o.get("traceback", [])]
            report("".join(text).rstrip("\n"))

    try:
        cells = read_notebook(asset(manager.root, page))["cells"]
        state = manager.run_cells(page, list(range(len(cells))), chosen["id"], wait=True, on_cell=on_cell)
    finally:
        manager.shutdown_all()
    if state["error"]:
        raise RuntimeError(state["error"])
    return not failed
