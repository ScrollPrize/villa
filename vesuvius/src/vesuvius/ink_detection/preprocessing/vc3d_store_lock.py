"""The lock VC3D holds on an ink label store, taken from Python.

VC3D opens a store's labels under ``<prefix>_inklabels.lock`` in the store's
folder, a Qt ``QLockFile``: a file created exclusively that holds the owner's
pid, application name and host name, one per line, and that the owner keeps
a native lock (flock) on. While VC3D holds it, nothing else may replace the
store's files. ``vc3d_store_lock`` takes the same lock in the same format, so
VC3D refuses to open the labels for editing while a Python tool rewrites
them, and the tool refuses to start while VC3D has them open.

A lock is stale, and is replaced, only as Qt decides: it was written on this
host, its process no longer runs, and no one holds its native lock.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import socket
import sys
from typing import Iterator

try:
    import fcntl
except ImportError:  # Windows: no native lock; the exclusive file still locks.
    fcntl = None


class Vc3dStoreLocked(RuntimeError):
    """Another VC3D or tool holds the store's lock."""


def store_lock_path(directory: Path, prefix: str) -> Path:
    return Path(directory) / f"{prefix}_inklabels.lock"


def _application_name() -> str:
    # Qt compares the name with the file name of the owner's executable when
    # it checks whether a lock's process still runs.
    if sys.platform.startswith("linux"):
        try:
            return os.path.basename(os.readlink("/proc/self/exe"))
        except OSError:
            pass
    return os.path.basename(os.path.realpath(sys.executable))


def _native_lock(fd: int) -> bool:
    if fcntl is None:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _read_holder(path: Path) -> tuple[int | None, str, str]:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None, "", ""
    pid = int(lines[0]) if lines and lines[0].strip().isdigit() else None
    app = lines[1] if len(lines) > 1 else ""
    host = lines[2] if len(lines) > 2 else ""
    return pid, app, host


def _process_runs(pid: int) -> bool:
    if os.name == "nt":
        return True  # Cannot tell safely; treat the lock as held.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_if_stale(path: Path) -> bool:
    pid, _, host = _read_holder(path)
    if pid is None or (host and host != socket.gethostname()) or _process_runs(pid):
        return False
    try:
        fd = os.open(path, os.O_WRONLY)
    except OSError:
        return False
    try:
        if not _native_lock(fd):
            return False
        path.unlink()
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _describe_holder(path: Path) -> str:
    pid, app, host = _read_holder(path)
    if pid is None:
        return "an unknown process"
    return f"{app or 'a process'} (pid {pid} on {host or 'an unknown host'})"


@contextmanager
def vc3d_store_lock(directory: Path, prefix: str) -> Iterator[Path]:
    """Hold VC3D's lock on a label store, or raise Vc3dStoreLocked."""
    path = store_lock_path(directory, prefix)
    fd = -1
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            if attempt == 0 and _remove_if_stale(path):
                continue
            raise Vc3dStoreLocked(
                f"{directory}: the {prefix} labels are open in {_describe_holder(path)}; "
                f"close them there and run again"
            ) from None
    try:
        _native_lock(fd)
        os.write(
            fd,
            f"{os.getpid()}\n{_application_name()}\n{socket.gethostname()}\n".encode(),
        )
        yield path
    finally:
        try:
            path.unlink()
        except OSError:
            pass
        os.close(fd)
