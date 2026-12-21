"""Opt-in local notebook cell execution via Jupyter kernels (with pure-Python fallback)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic

from .catalog import asset, read_notebook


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
    candidates: list[tuple[str | None, Path]] = []
    seen: set[Path] = set()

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
            add(path_s, lbl.strip())
        else:
            add(spec)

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
    for idx, (lbl, exe) in enumerate(candidates):
        use_jupyter = has_jc and _has_ipykernel(str(exe))
        envs.append({
            "id": f"env-{idx}",
            "label": _label_for_python(exe, lbl) + (" · Jupyter" if use_jupyter else " · Python"),
            "python": str(exe),
            "kind": "jupyter" if use_jupyter else "python",
        })
    return envs


# Zero-dependency fallback stateful worker script (used when chosen env lacks ipykernel)
_FALLBACK_WORKER = r"""
import io, json, sys, traceback, ast, contextlib

ns = {"__name__": "__main__"}
count = 0

for raw in sys.stdin:
    req = json.loads(raw)
    code = req["code"]
    count += 1
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    outputs = []
    try:
        tree = ast.parse(code, "<cell>", "exec")
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = ast.Expression(tree.body.pop().value)
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            if tree.body:
                exec(compile(tree, "<cell>", "exec"), ns)
            if last_expr is not None:
                val = eval(compile(last_expr, "<cell>", "eval"), ns)
                if val is not None:
                    outputs.append({
                        "output_type": "execute_result",
                        "execution_count": count,
                        "data": {"text/plain": [repr(val)]},
                        "metadata": {},
                    })
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            outputs.append({"output_type": "stream", "name": "stderr", "text": [f"SystemExit: {exc}\n"]})
        else:
            tb = traceback.format_exc().splitlines()
            outputs.append({
                "output_type": "error",
                "ename": type(exc).__name__,
                "evalue": str(exc),
                "traceback": tb,
            })
    s_out = out_buf.getvalue()
    s_err = err_buf.getvalue()
    if s_out:
        outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": s_out.splitlines(keepends=True)})
    if s_err:
        outputs.append({"output_type": "stream", "name": "stderr", "text": s_err.splitlines(keepends=True)})
    sys.stdout.write(json.dumps({"execution_count": count, "outputs": outputs}) + "\n")
    sys.stdout.flush()
"""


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

    def execute(self, code: str, on_output=None) -> tuple[int | None, list[dict]]:
        msg_id = self.kc.execute(code, store_history=True, allow_stdin=False)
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


class _FallbackSession:
    """Zero-dependency stateful Python worker when chosen env lacks ipykernel."""

    def __init__(self, python_exe: str, cwd: Path):
        self.python_exe = python_exe
        self.cwd = cwd
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            [python_exe, "-u", "-c", _FALLBACK_WORKER],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def execute(self, code: str, on_output=None) -> tuple[int | None, list[dict]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"code": code}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else "Worker exited unexpectedly"
            return None, [{"output_type": "error", "ename": "RuntimeError", "evalue": err.strip(), "traceback": err.splitlines()}]
        res = json.loads(line)
        outputs = res.get("outputs", [])
        ec = res.get("execution_count")
        if on_output:
            on_output(ec, outputs)
        return ec, outputs

    def interrupt(self) -> None:
        try:
            self.proc.send_signal(signal.SIGINT)
        except OSError:
            pass

    def shutdown(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except OSError:
                pass


class ExecutionManager:
    """Manages opt-in notebook execution sessions and atomic .ipynb persistence."""

    def __init__(self, root: Path, extra_pythons: list[str] | tuple[str, ...] = ()):
        self.root = Path(root).resolve()
        self.envs = discover_envs(self.root, extra_pythons)
        self._env_by_id = {e["id"]: e for e in self.envs}
        self._lock = Lock()
        self._sessions: dict[str, tuple[str, _JupyterSession | _FallbackSession]] = {}
        self._state: dict[str, dict] = {}

    def env_list(self) -> list[dict]:
        return list(self.envs)

    def status(self, rel_path: str) -> dict:
        with self._lock:
            st = dict(self._state.get(rel_path, {"running": False, "cell_index": None, "env_id": None, "error": None}))
            sess = self._sessions.get(rel_path)
            st["active_env"] = sess[0] if sess else None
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
        sess = _JupyterSession(env["python"], cwd) if env["kind"] == "jupyter" else _FallbackSession(env["python"], cwd)
        with self._lock:
            self._sessions[rel_path] = (env["id"], sess)
        return env, sess

    def _write_cell_result(self, nb_path: Path, cell_index: int, exec_count: int | None, outputs: list[dict]) -> None:
        book = read_notebook(nb_path)
        cells = book["cells"]
        if not (0 <= cell_index < len(cells)) or cells[cell_index].get("cell_type") != "code":
            return
        cells[cell_index]["execution_count"] = exec_count
        cells[cell_index]["outputs"] = outputs
        tmp = nb_path.with_suffix(nb_path.suffix + ".exec.tmp")
        tmp.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, nb_path)

    def run_cells(self, rel_path: str, cell_indices: list[int], env_id: str, wait: bool = False) -> dict:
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
                env, sess = self._get_or_start(rel_path, env_id, nb_path.parent)
                for ci in valid_indices:
                    with self._lock:
                        st = self._state.get(rel_path, {})
                        if not st.get("running") or st.get("interrupted"):
                            break
                        st["cell_index"] = ci
                        st["env_id"] = env["id"]
                    cur_book = read_notebook(nb_path)
                    src = cur_book["cells"][ci].get("source", "")
                    if isinstance(src, list):
                        src = "".join(src)
                    last_flush = [0.0]

                    def on_partial(ec, outs):
                        now = monotonic()
                        if now - last_flush[0] >= 0.4:
                            last_flush[0] = now
                            try:
                                self._write_cell_result(nb_path, ci, ec, outs)
                            except OSError:
                                pass

                    ec, outs = sess.execute(src, on_output=on_partial)
                    self._write_cell_result(nb_path, ci, ec, outs)
                    # Stop Run-All if a cell raised an error
                    if any(o.get("output_type") == "error" for o in outs):
                        break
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

    def interrupt(self, rel_path: str) -> dict:
        with self._lock:
            sess = self._sessions.get(rel_path)
            if rel_path in self._state:
                self._state[rel_path]["interrupted"] = True
                self._state[rel_path]["queue"] = []
        if sess is not None:
            sess[1].interrupt()
        return self.status(rel_path)

    def restart(self, rel_path: str) -> dict:
        with self._lock:
            sess = self._sessions.pop(rel_path, None)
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
