"""Append-only journal that lets native full-3D inference resume after an interruption.

The journal lives inside the output Zarr as ``.resume_journal.jsonl``. Its first line is a
header holding the run fingerprint; every later line records one level-0 chunk *after* that
chunk has been written. A chunk is only trusted on resume when its journal line exists and
the stored data still hashes to the recorded value, so a crash between a chunk write and its
journal line, a torn last line, or a damaged chunk file all lead to that chunk being
recomputed rather than to silently missing or duplicated predictions.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

JOURNAL_NAME = ".resume_journal.jsonl"
JOURNAL_FORMAT = "villa-ink3d-resume/1"


class ResumeRefused(RuntimeError):
    """The existing output cannot be resumed with the requested inputs and settings."""


def sha256_bytes(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, block: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            data = handle.read(block)
            if not data:
                return digest.hexdigest()
            digest.update(data)


def sha256_tree(root: Path, *, exclude: Path | None = None) -> dict[str, str]:
    """SHA-256 of every regular file under ``root``, keyed by POSIX relative path.

    Files under ``exclude`` (the run's own output, when it sits inside ``root``) are skipped.
    """

    root = Path(root)
    if root.is_file():
        return {root.name: sha256_file(root)}
    skip = Path(exclude).resolve() if exclude is not None else None
    digests = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if skip is not None and (path.resolve() == skip or skip in path.resolve().parents):
            continue
        digests[path.relative_to(root).as_posix()] = sha256_file(path)
    return digests


def canonical_digest(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def describe_differences(
    recorded: Mapping[str, Any], requested: Mapping[str, Any]
) -> list[str]:
    """Readable ``key: recorded -> requested`` lines for every differing key."""

    lines = []
    for key in sorted(set(recorded) | set(requested)):
        old = recorded.get(key, "<absent>")
        new = requested.get(key, "<absent>")
        if old != new:
            lines.append(f"{key}: {_short(old)} -> {_short(new)}")
    return lines


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, sort_keys=True) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class JournalState:
    """What a journal on disk says, after tolerating a torn tail."""

    header: dict[str, Any] | None
    chunks: dict[tuple[int, int, int], str] = field(default_factory=dict)
    levels_done: bool = False
    torn_lines: int = 0


def read_journal(path: Path) -> JournalState:
    """Parse a journal; unparsable or incomplete lines are counted and ignored."""

    path = Path(path)
    if not path.exists():
        return JournalState(header=None)
    state = JournalState(header=None)
    with open(path, "rb") as handle:
        for raw in handle:
            try:
                record = json.loads(raw.decode("utf-8"))
                kind = record["t"]
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                state.torn_lines += 1
                continue
            if kind == "header" and state.header is None:
                state.header = record
            elif kind == "chunk" and state.header is not None:
                try:
                    chunk = tuple(int(value) for value in record["c"])
                    digest = str(record["sha256"])
                except (KeyError, TypeError, ValueError):
                    state.torn_lines += 1
                    continue
                if len(chunk) != 3:
                    state.torn_lines += 1
                    continue
                state.chunks[chunk] = digest  # a later record for a rewritten chunk wins
                state.levels_done = False
            elif kind == "levels_done" and state.header is not None:
                state.levels_done = True
            else:
                state.torn_lines += 1
    return state


class JournalWriter:
    """Append records durably: each line is flushed and fsync'd before returning."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        ends_cleanly = True
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as handle:
                handle.seek(-1, os.SEEK_END)
                ends_cleanly = handle.read(1) == b"\n"
        self._handle = open(self.path, "ab")
        if not ends_cleanly:  # keep a torn last line from swallowing the next record
            self._handle.write(b"\n")

    @classmethod
    def create(cls, path: Path, header: Mapping[str, Any]) -> "JournalWriter":
        path = Path(path)
        with open(path, "wb") as handle:
            handle.write(_line({"t": "header", **header}))
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(path.parent)
        return cls(path)

    def _append(self, record: Mapping[str, Any]) -> None:
        self._handle.write(_line(record))
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def chunk(self, chunk: Iterable[int], digest: str) -> None:
        self._append({"t": "chunk", "c": [int(value) for value in chunk], "sha256": digest})

    def levels_done(self) -> None:
        self._append({"t": "levels_done"})

    def close(self) -> None:
        self._handle.close()


@contextlib.contextmanager
def exclusive_lock(path: Path):
    """Hold an OS lock on ``path`` for one process at a time; refuse if another holds it.

    The operating system drops the lock when its holder exits, even when it is killed, so a
    crash never leaves a stale lock. The small lock file itself is left in place. On network
    file systems, OS locks are only as reliable as the file system's own locking.
    """

    path = Path(path)
    handle = open(path, "a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ResumeRefused(
                f"{path} is locked: another process is already running this output. "
                "Nothing was changed."
            ) from exc
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _line(record: Mapping[str, Any]) -> bytes:
    return (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _fsync_directory(path: Path) -> None:
    """Make a new file's directory entry durable where the platform allows it."""

    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
