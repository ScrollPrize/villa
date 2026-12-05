"""The lock VC3D holds on an ink label store, taken from Python.

VC3D opens a store's labels under ``<prefix>_inklabels.lock`` in the store's
folder, a Qt ``QLockFile``: a file created exclusively that holds the owner's
pid, application name and host name, one per line, and that the owner keeps
a native lock (flock) on. While VC3D holds it, nothing else may replace the
store's files. ``vc3d_store_lock`` takes the same lock in the same format, so
VC3D refuses to open the labels for editing while a Python tool rewrites
them, and the tool refuses to start while VC3D has them open.

VC3D keeps a segment's labels in a folder named after the segment and names
the lock after that same name (StorePaths::lock in InkLabelStore.cpp), so
the lock is taken under the folder's spelling of the segment, whatever the
spelling of the images. A lock in any other spelling of the name, which a
case-sensitive file system keeps apart, is VC3D's or another tool's all the
same: it is refused when found, before the lock is taken and before each
file is replaced.

A lock file that is already there is never removed, even one whose process
has gone: VC3D may be replacing a stale lock at that moment, and removing the
file then could remove the lock VC3D has just taken. VC3D removes a stale
lock when it next opens the labels; the error names the file and its holder.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import socket
import sys
from typing import Iterator

try:
    import fcntl
except ImportError:  # Windows: no native lock; the exclusive file still locks.
    fcntl = None


class Vc3dStoreLocked(RuntimeError):
    """Another VC3D or tool holds the store's lock."""


def _lock_name(prefix: str) -> str:
    return f"{prefix}_inklabels.lock"


def store_lock_path(directory: Path, prefix: str) -> Path:
    """The lock VC3D takes for these labels: named by the store folder's
    spelling of the segment, else a sidecar's, else prefix as given."""
    directory = Path(directory)
    if directory.name.lower() == prefix.lower():
        return directory / _lock_name(directory.name)
    marker = re.compile(
        re.escape(prefix) + r"_inklabels(?:_v\d+)?\.json(?:\.saving)?$", re.IGNORECASE
    )
    try:
        names = sorted(path.name for path in directory.iterdir())
    except OSError:
        names = []
    for name in names:
        if marker.match(name):
            return directory / _lock_name(name[: len(prefix)])
    return directory / _lock_name(prefix)


def _locks_in_any_spelling(directory: Path, prefix: str) -> list[Path]:
    wanted = _lock_name(prefix).lower()
    try:
        return sorted(path for path in Path(directory).iterdir() if path.name.lower() == wanted)
    except OSError:
        return []


def _locked_error(directory: Path, prefix: str, path: Path) -> Vc3dStoreLocked:
    return Vc3dStoreLocked(
        f"{directory}: the {prefix} labels are open in {_describe_holder(path)} "
        f"({path.name}); close them there and run again. If nothing has them "
        f"open, opening them in VC3D removes the stale lock, or delete {path}"
    )


def confirm_sole_lock(directory: Path, prefix: str) -> None:
    """Raise Vc3dStoreLocked if a lock other than the one held exists now."""
    held = store_lock_path(directory, prefix)
    for path in _locks_in_any_spelling(directory, prefix):
        if path.name != held.name:
            raise _locked_error(directory, prefix, path)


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


def _describe_holder(path: Path) -> str:
    pid, app, host = _read_holder(path)
    if pid is None:
        return "an unknown process"
    return f"{app or 'a process'} (pid {pid} on {host or 'an unknown host'})"


def _release(path: Path, fd: int) -> None:
    # As Qt's QLockFile::unlock: close, then remove. Windows cannot remove a
    # file that is open.
    os.close(fd)
    try:
        path.unlink()
    except FileNotFoundError:
        pass


@contextmanager
def vc3d_store_lock(directory: Path, prefix: str) -> Iterator[Path]:
    """Hold VC3D's lock on a label store, or raise Vc3dStoreLocked.

    Raises OSError when the lock file cannot be removed afterwards, since
    VC3D then cannot open the labels for editing until it is removed.
    """
    path = store_lock_path(directory, prefix)
    for existing in _locks_in_any_spelling(directory, prefix):
        raise _locked_error(directory, prefix, existing)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise _locked_error(directory, prefix, path) from None
    try:
        _native_lock(fd)
        os.write(
            fd,
            f"{os.getpid()}\n{_application_name()}\n{socket.gethostname()}\n".encode(),
        )
        # A lock in another spelling taken meanwhile.
        confirm_sole_lock(directory, prefix)
    except BaseException:
        _release(path, fd)
        raise
    try:
        yield path
    except BaseException as exc:
        try:
            _release(path, fd)
        except OSError as release_error:
            if hasattr(exc, "add_note"):
                exc.add_note(f"the lock {path} could not be removed: {release_error}")
        raise
    _release(path, fd)
