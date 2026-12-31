#!/usr/bin/env python3
"""Opaque file-identity gate for the frozen PHerc1203 renderer runtime.

This code hashes files and inspects filesystem metadata only.  It never opens
CT chunks, renders a surface, imports image/array libraries, or runs a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any


SCHEMA = "savage-pherc1203-renderer-runtime-dependency-manifest/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def snapshot_tree(root: Path) -> list[dict[str, Any]]:
    """Return an exact, sorted, non-following roster of every tree entry."""
    rows: list[dict[str, Any]] = []
    for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
        base = Path(current)
        dirs.sort(); files.sort()
        for name in dirs + files:
            path = base / name
            relative = path.relative_to(root).as_posix()
            info = path.lstat()
            mode = f"{stat.S_IMODE(info.st_mode):04o}"
            if stat.S_ISLNK(info.st_mode):
                rows.append({"path": relative, "type": "symlink", "mode": mode, "target": os.readlink(path)})
                if name in dirs:
                    dirs.remove(name)
            elif stat.S_ISDIR(info.st_mode):
                rows.append({"path": relative, "type": "directory", "mode": mode})
            elif stat.S_ISREG(info.st_mode):
                rows.append({
                    "path": relative,
                    "type": "file",
                    "mode": mode,
                    "nlink": info.st_nlink,
                    "size": info.st_size,
                    "sha256": sha256_file(path),
                })
            else:
                rows.append({"path": relative, "type": "special", "mode": mode})
    return sorted(rows, key=lambda row: row["path"])


def component_symlinks(path: Path) -> list[dict[str, str]]:
    """Record symlink components without following the final path implicitly."""
    result: list[dict[str, str]] = []
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            if current.is_symlink():
                result.append({"path": str(current), "target": os.readlink(current)})
        except OSError:
            break
    return result


def directory_identity(path: Path) -> dict[str, Any]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise ValueError(f"path-chain member is not a real directory: {path}")
    return {
        "path": str(path),
        "realpath": str(path.resolve(strict=True)),
        "device": info.st_dev,
        "inode": info.st_ino,
        "mode": f"{stat.S_IMODE(info.st_mode):04o}",
    }


def runtime_path_chain(workspace_root: Path) -> list[dict[str, Any]]:
    # AMENDMENT V3 (2026-12-13): chain re-bound to the actual run layout
    # (workspace -> build -> build/assets -> build/assets/vc3d-appdir).
    # The submitted chain named the dead legacy recovery_run/ layout.
    return [
        directory_identity(workspace_root),
        directory_identity(workspace_root / "build"),
        directory_identity(workspace_root / "build/assets"),
        directory_identity(workspace_root / "build/assets/vc3d-appdir"),
    ]


def external_identity(logical: Path) -> dict[str, Any]:
    resolved = logical.resolve(strict=True)
    info = resolved.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"external runtime leaf is not regular: {logical} -> {resolved}")
    return {
        "logical_path": str(logical),
        "realpath": str(resolved),
        "component_symlinks": component_symlinks(logical),
        "mode": f"{stat.S_IMODE(info.st_mode):04o}",
        "nlink": info.st_nlink,
        "size": info.st_size,
        "sha256": sha256_file(resolved),
    }


def verify_external(row: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    logical = Path(row.get("logical_path", "__missing__"))
    try:
        actual = external_identity(logical)
    except Exception as error:
        return [f"EXTERNAL_MISSING_OR_UNSAFE:{logical}:{type(error).__name__}"]
    if actual != row:
        failures.append(f"EXTERNAL_IDENTITY_DRIFT:{logical}")
    return failures


def verify_manifest(manifest_path: Path, trusted_sha256: str, workspace_root: Path) -> dict[str, Any]:
    failures: list[str] = []
    info = manifest_path.lstat() if manifest_path.exists() or manifest_path.is_symlink() else None
    if info is None or not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_nlink != 1:
        failures.append("MANIFEST_NOT_REGULAR_SINGLE_LINK")
    actual_manifest_sha = sha256_file(manifest_path) if info is not None and stat.S_ISREG(info.st_mode) else None
    if actual_manifest_sha != trusted_sha256:
        failures.append("MANIFEST_TRUST_ANCHOR_MISMATCH")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as error:
        manifest = {}
        failures.append(f"MANIFEST_JSON_INVALID:{type(error).__name__}")
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "FROZEN_TARGET_BLIND_RUNTIME_CLOSURE":
        failures.append("MANIFEST_SCHEMA_OR_STATUS")
    appdir_rel = manifest.get("appdir_root")
    appdir = workspace_root / appdir_rel if isinstance(appdir_rel, str) else workspace_root / "__missing__"
    if not appdir.is_dir() or appdir.is_symlink():
        failures.append("APPDIR_MISSING_OR_LINKED")
        actual_rows: list[dict[str, Any]] = []
    else:
        actual_rows = snapshot_tree(appdir)
    expected_rows = manifest.get("appdir_entries")
    if actual_rows != expected_rows:
        failures.append("APPDIR_EXACT_ROSTER_OR_HASH_DRIFT")
    tree = manifest.get("appdir_tree", {})
    actual_root_mode = f"{stat.S_IMODE(appdir.stat().st_mode):04o}" if appdir.is_dir() else None
    if tree.get("root_mode") != actual_root_mode:
        failures.append("APPDIR_ROOT_MODE_DRIFT")
    if tree.get("entry_count") != len(actual_rows) or tree.get("canonical_rows_sha256") != canonical_sha(actual_rows):
        failures.append("APPDIR_TREE_SUMMARY_DRIFT")
    content_rows = [{key: row[key] for key in ("path", "type", "size", "sha256", "target") if key in row} for row in actual_rows]
    if tree.get("content_identity_sha256") != canonical_sha(content_rows):
        failures.append("APPDIR_CONTENT_IDENTITY_DRIFT")
    summaries = {
        "file_count": sum(row.get("type") == "file" for row in actual_rows),
        "directory_count": sum(row.get("type") == "directory" for row in actual_rows),
        "symlink_count": sum(row.get("type") == "symlink" for row in actual_rows),
        "special_count": sum(row.get("type") == "special" for row in actual_rows),
        "regular_file_bytes": sum(row.get("size", 0) for row in actual_rows if row.get("type") == "file"),
    }
    if any(tree.get(key) != value for key, value in summaries.items()):
        failures.append("APPDIR_TREE_COUNTS_OR_BYTES_DRIFT")
    if any(row.get("type") == "special" for row in actual_rows):
        failures.append("APPDIR_SPECIAL_FILE")
    if any(row.get("type") == "file" and row.get("nlink") != 1 for row in actual_rows):
        failures.append("APPDIR_HARDLINK")
    if any(row.get("type") == "directory" and row.get("mode") != "0555" for row in actual_rows):
        failures.append("APPDIR_WRITABLE_OR_WRONG_MODE_DIRECTORY")
    if any(row.get("type") == "file" and row.get("mode") not in {"0444", "0555"} for row in actual_rows):
        failures.append("APPDIR_WRITABLE_OR_WRONG_MODE_FILE")
    if actual_root_mode != "0555":
        failures.append("APPDIR_ROOT_NOT_FROZEN")
    try:
        actual_chain = runtime_path_chain(workspace_root)
    except Exception as error:
        actual_chain = []
        failures.append(f"RUNTIME_PATH_CHAIN_UNSAFE:{type(error).__name__}")
    if actual_chain != manifest.get("runtime_path_chain"):
        failures.append("RUNTIME_PARENT_OR_PATH_SUBSTITUTION")
    chain_by_path = {row.get("path"): row for row in actual_chain}
    target_parent = chain_by_path.get(str(workspace_root / "build/assets"), {})
    if target_parent.get("mode") != "0555":
        failures.append("RUNTIME_IMMEDIATE_PARENT_NOT_FROZEN")
    external = manifest.get("external_runtime_entries")
    if not isinstance(external, list) or not external:
        failures.append("EXTERNAL_RUNTIME_ROSTER_MISSING")
    else:
        logicals = [row.get("logical_path") for row in external if isinstance(row, dict)]
        if logicals != sorted(logicals) or len(logicals) != len(set(logicals)):
            failures.append("EXTERNAL_RUNTIME_ROSTER_ORDER_OR_DUPLICATE")
        for row in external:
            if isinstance(row, dict):
                failures.extend(verify_external(row))
            else:
                failures.append("EXTERNAL_RUNTIME_ROW_INVALID")
        if "/usr/bin/bwrap" not in logicals:
            failures.append("BWRAP_IDENTITY_NOT_BOUND")
    dependency = manifest.get("dependency_closure", {})
    loaded = dependency.get("renderer_loader_list")
    if not isinstance(loaded, list) or not loaded:
        failures.append("LOADER_CLOSURE_MISSING")
    else:
        bundled_paths = {row["path"] for row in actual_rows if row.get("type") == "file"}
        external_paths = {row.get("logical_path") for row in external if isinstance(row, dict)} if isinstance(external, list) else set()
        for row in loaded:
            if row.get("origin") == "bundled" and row.get("appdir_relative_path") not in bundled_paths:
                failures.append("LOADER_BUNDLED_MEMBER_NOT_IN_TREE")
            if row.get("origin") == "host" and row.get("logical_path") not in external_paths:
                failures.append("LOADER_HOST_MEMBER_NOT_BOUND")
    host_tools = dependency.get("host_apprun_tool_loader_lists", [])
    if {row.get("logical_path") for row in host_tools if isinstance(row, dict)} != {"/bin/bash", "/usr/bin/dirname", "/usr/bin/readlink", "/usr/bin/basename", "/usr/bin/bwrap"}:
        failures.append("HOST_TOOL_OR_BWRAP_CLOSURE_INCOMPLETE")
    boundary = manifest.get("target_data_boundary", {})
    if boundary != {
        "target_chunk_bodies_read": 0,
        "target_pixels_decoded": 0,
        "target_pixels_viewed": 0,
        "renderer_runs": 0,
        "model_forward_passes": 0,
    }:
        failures.append("TARGET_DATA_BOUNDARY")
    return {
        "schema": "savage-pherc1203-renderer-runtime-dependency-validation/v1",
        "passed": not failures,
        "decision": "PASS_RUNTIME_IDENTITY_ONLY" if not failures else "BLOCKED",
        "manifest_sha256": actual_manifest_sha,
        "fatal_codes": failures,
        "fatal_count": len(failures),
        "appdir_entry_count": len(actual_rows),
        "appdir_tree_sha256": canonical_sha(actual_rows),
        "external_runtime_count": len(external) if isinstance(external, list) else 0,
        "target_data_boundary": {
            "target_chunk_bodies_read": 0,
            "target_pixels_decoded": 0,
            "target_pixels_viewed": 0,
            "renderer_runs": 0,
            "model_forward_passes": 0,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--trusted-manifest-sha256", required=True)
    parser.add_argument("--workspace-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--report")
    args = parser.parse_args()
    report = verify_manifest(Path(args.manifest), args.trusted_manifest_sha256, Path(args.workspace_root).resolve())
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        Path(args.report).write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
