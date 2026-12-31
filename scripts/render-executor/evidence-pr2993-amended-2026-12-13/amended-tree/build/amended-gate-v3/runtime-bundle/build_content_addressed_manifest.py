#!/usr/bin/env python3
"""F-03 (Phase A): content-addressed manifest for the amended gate tree.

Dual-published beside the host-bound RUNTIME_DEPENDENCY_MANIFEST_V3.json.
The host-bound manifest identifies the runtime by absolute path, device and
inode — exact on the executing host, unpassable anywhere else. This manifest
identifies the same tree by CONTENT only: relative path, size and sha256 for
every file (symlink targets for symlinks). It verifies identically at any
absolute path, and any single-byte change to any covered file is detected.

PARTIAL BY DESIGN — read this before citing it: this is content identity,
NOT hermetic closure. It does not capture device/inode identity, ownership,
or the host path chain, and it makes NO fresh-checkout claim: the AppDir
payload itself is not in this tree, and the host-bound manifest remains the
authoritative runtime gate on the executing host. This manifest exists so
the pair's code and bindings can be content-verified off the authoring
host — nothing more is claimed.

Usage:
  build_content_addressed_manifest.py build   [--root DIR] [--manifest FILE]
  build_content_addressed_manifest.py verify  [--root DIR] [--manifest FILE]
Defaults: root = the amended-gate-v3 directory (this file's parent's parent);
manifest = CONTENT_ADDRESSED_MANIFEST_V1.json beside this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
DEFAULT_ROOT = BUNDLE.parent
DEFAULT_MANIFEST = BUNDLE / "CONTENT_ADDRESSED_MANIFEST_V1.json"
SCHEMA = "savage-pherc1203-content-addressed-manifest/v1"
SCOPE_NOTE = ("PARTIAL: content identity only (relative path + size + sha256). "
              "NOT hermetic closure; no fresh-checkout claim; the host-bound "
              "RUNTIME_DEPENDENCY_MANIFEST_V3.json remains authoritative for "
              "path/device/inode identity on the executing host.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_entries(root: Path, manifest_path: Path) -> list[dict]:
    entries: list[dict] = []
    for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
        dirs.sort(); files.sort()
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        base = Path(current)
        for name in dirs + files:
            path = base / name
            if path.resolve() == manifest_path.resolve():
                continue  # the manifest does not list itself
            info = path.lstat()
            relative = path.relative_to(root).as_posix()
            if stat.S_ISLNK(info.st_mode):
                entries.append({"path": relative, "type": "symlink", "target": os.readlink(path)})
            elif stat.S_ISDIR(info.st_mode):
                entries.append({"path": relative, "type": "directory"})
            elif stat.S_ISREG(info.st_mode):
                if path.suffix == ".pyc":
                    continue
                entries.append({"path": relative, "type": "file",
                                "size": info.st_size, "sha256": sha256_file(path)})
            else:
                entries.append({"path": relative, "type": "special"})
    return sorted(entries, key=lambda row: row["path"])


def content_root_sha256(entries: list[dict]) -> str:
    data = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def build_manifest(root: Path, manifest_path: Path) -> dict:
    entries = build_entries(root, manifest_path)
    return {"schema": SCHEMA, "scope": SCOPE_NOTE,
            "root_name": root.name, "entry_count": len(entries),
            "content_root_sha256": content_root_sha256(entries),
            "entries": entries}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "verify"])
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest_path = Path(args.manifest).resolve()
    current = build_manifest(root, manifest_path)
    if args.mode == "build":
        manifest_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"written": str(manifest_path), "entry_count": current["entry_count"],
                          "content_root_sha256": current["content_root_sha256"]}, indent=2))
        return 0
    if not manifest_path.exists():
        print(f"FAIL_LOUD code=CONTENT_MANIFEST_ABSENT detail={manifest_path}", file=sys.stderr)
        return 2
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stored.get("entries") == current["entries"] and stored.get("content_root_sha256") == current["content_root_sha256"]:
        print(json.dumps({"verified": True, "entry_count": current["entry_count"],
                          "content_root_sha256": current["content_root_sha256"]}, indent=2))
        return 0
    stored_by_path = {row["path"]: row for row in stored.get("entries", [])}
    current_by_path = {row["path"]: row for row in current["entries"]}
    drift = sorted(p for p in set(stored_by_path) | set(current_by_path)
                   if stored_by_path.get(p) != current_by_path.get(p))
    print(f"FAIL_LOUD code=CONTENT_MANIFEST_DRIFT detail={drift[:10]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
