"""The process that owns a study's kernels, so that they outlive the viewer: python -m vc_notebook.runner ROOT

A viewer starts it when it is needed and talks to it over a Unix socket that only this user can open, one JSON line each way.
It ends by itself once it has had no kernel and no request for ten minutes."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, sleep

IDLE_SECONDS = 600
OPS = ("env_list", "status", "run_cells", "interrupt", "restart")


def _folder() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or os.path.join(os.path.expanduser("~"), ".cache")
    folder = Path(base) / "vc_notebook"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_uid != os.getuid():
        raise RuntimeError(f"{folder} belongs to another user")
    folder.chmod(0o700)
    return folder


def _place(root: Path, suffix: str) -> Path:
    return _folder() / (hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16] + suffix)


def _version() -> str:
    """Of the code a runner was started with."""
    here = Path(__file__).parent
    return hashlib.sha256(b"".join((here / n).read_bytes() for n in ("runner.py", "kernel.py", "rule.py", "cells.py", "publish.py", "catalog.py", "images.py"))).hexdigest()[:16]


def serve(root: Path) -> None:
    from .kernel import ExecutionManager

    lock = open(_place(root, ".lock"), "w")
    for _ in range(100):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:      # the one before is ending
            sleep(.1)
    else:
        return      # another viewer has just started one
    manager, version, place = ExecutionManager(root), _version(), _place(root, ".sock")
    stop, used = Event(), [monotonic()]

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            used[0] = monotonic()
            try:
                request = json.loads(self.rfile.readline())
                op, args = request["op"], request.get("args", {})
                if op == "hello":
                    result = {"version": version, "pid": os.getpid(), "kernels": manager.kernels()}
                elif op == "stop":
                    stop.set()
                    result = None
                elif op in OPS:
                    result = getattr(manager, op)(**args)
                else:
                    raise ValueError(f"unknown request {op}")
                reply = {"result": result}
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                reply = {"error": str(exc), "kind": type(exc).__name__}
            try:
                self.wfile.write(json.dumps(reply).encode() + b"\n")
            except OSError:
                pass

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    place.unlink(missing_ok=True)      # of a runner that was killed: this one holds the lock
    with Server(str(place), Handler) as server:
        place.chmod(0o600)
        Thread(target=server.serve_forever, daemon=True).start()
        while not stop.wait(1):
            if manager.kernels():
                used[0] = monotonic()
            if monotonic() - used[0] > IDLE_SECONDS or not manager.root.is_dir():
                break
        server.shutdown()
        manager.shutdown_all()
        place.unlink(missing_ok=True)


class _NoRunner(Exception):
    pass


class RunnerClient:
    """An ExecutionManager in the study's runner. Closing the viewer leaves the runner and its kernels alone."""

    def __init__(self, root: Path, extra_pythons: list[str] | tuple[str, ...] = ()):
        self.root = Path(root).resolve()
        self.pythons = list(extra_pythons)
        hello = self._ask("hello")
        if hello["version"] != _version() and not hello["kernels"]:
            self.stop()      # the next request starts one with the present code
        self.env_list()

    def _send(self, op: str, **args):
        with socket.socket(socket.AF_UNIX) as s:
            try:
                s.connect(str(_place(self.root, ".sock")))
            except (FileNotFoundError, ConnectionRefusedError) as exc:
                raise _NoRunner from exc
            s.sendall(json.dumps({"op": op, "args": args}).encode() + b"\n")
            with s.makefile("rb") as f:
                line = f.readline()
        if not line:
            raise ConnectionResetError("The runner ended during the request")
        reply = json.loads(line)
        if "error" in reply:
            raise {"ValueError": ValueError, "KeyError": KeyError, "FileNotFoundError": FileNotFoundError}.get(reply["kind"], RuntimeError)(reply["error"])
        return reply["result"]

    def _ask(self, op: str, **args):
        try:
            return self._send(op, **args)
        except _NoRunner:
            pass
        log = _place(self.root, ".log")
        with open(log, "ab") as f:
            subprocess.Popen([sys.executable, "-m", "vc_notebook.runner", str(self.root)], stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        for _ in range(150):
            sleep(.1)
            try:
                return self._send(op, **args)
            except _NoRunner:
                pass
        raise RuntimeError(f"The kernel runner did not start; see {log}")

    def env_list(self) -> list[dict]:
        return self._ask("env_list", pythons=self.pythons)

    def status(self, rel_path: str) -> dict:
        return self._ask("status", rel_path=rel_path)

    def run_cells(self, rel_path: str, cell_indices: list[int], env_id: str, wait: bool = False) -> dict:
        self.env_list()      # a runner started since knows none of this viewer's environments
        state = self._ask("run_cells", rel_path=rel_path, cell_indices=cell_indices, env_id=env_id)
        while wait and state["running"]:
            sleep(.1)
            state = self.status(rel_path)
        return state

    def interrupt(self, rel_path: str) -> dict:
        return self._ask("interrupt", rel_path=rel_path)

    def restart(self, rel_path: str) -> dict:
        return self._ask("restart", rel_path=rel_path)

    def outdated(self) -> str:
        """What to tell the user if the kernels run on code from before an update of vc_notebook."""
        hello = self._ask("hello")
        if hello["version"] == _version() or not hello["kernels"]:
            return ""
        n = len(hello["kernels"])
        return (f"{n} open kernel{'s' * (n > 1)} still use{'s' * (n == 1)} the vc_notebook code from before its last update. Everything keeps working. "
                "To update, start the viewer with --stop-kernels: cell outputs are kept, variables are not.")

    def shutdown_all(self) -> None:
        """Nothing: the kernels outlive this client."""

    def stop(self) -> list[dict]:
        """End every kernel and the runner. Returns the kernels there were."""
        try:
            kernels = self._send("hello")["kernels"]
            self._send("stop")
        except _NoRunner:
            return []
        for _ in range(200):
            if not _place(self.root, ".sock").exists():
                return kernels
            sleep(.1)
        raise RuntimeError("The kernel runner did not end")


def stop_kernels(root: Path) -> list[dict]:
    client = RunnerClient.__new__(RunnerClient)      # without starting a runner
    client.root = Path(root).resolve()
    return client.stop()


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
