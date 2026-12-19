#!/usr/bin/env python3
"""Restore the staged AppDir's modes from the frozen runtime manifest and
verify the tree snapshot equals the manifest's 922 entries exactly.

Run on the executing host AFTER the AppDir is synced and BEFORE
finalize_bindings.py. Fails loud on any content drift (mode restoration
only ever touches modes, never bytes).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # build/amended-gate-v3/runtime-bundle -> project root
ORIG_MANIFEST = ROOT / "assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/RUNTIME_DEPENDENCY_MANIFEST.json"
APPDIR = ROOT / "build/assets/vc3d-appdir"


def main() -> int:
    spec = importlib.util.spec_from_file_location("rtv_v3", Path(__file__).with_name("validate_runtime_dependencies.py"))
    rtv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rtv)
    manifest = json.loads(ORIG_MANIFEST.read_text())
    entries = manifest["appdir_entries"]
    by_path = {e["path"]: e for e in entries}
    if len(entries) != 922:
        print(f"FAIL_LOUD: manifest entry count {len(entries)}", file=sys.stderr)
        return 2
    # restore modes from the manifest (dirs 0555, files per entry;
    # symlinks are skipped: their lstat mode is invariably 0777 on Linux)
    for e in entries:
        if e["type"] == "symlink":
            continue
        target = APPDIR / e["path"]
        if target.exists():
            os.chmod(target, int(e["mode"], 8))
    os.chmod(APPDIR, 0o555)
    rows = rtv.snapshot_tree(APPDIR)
    ok = rows == entries
    print(json.dumps({"appdir": str(APPDIR), "snapshot_rows": len(rows),
                      "manifest_entries": len(entries), "equal": ok,
                      "canonical_rows_sha256": rtv.canonical_sha(rows)}, indent=2))
    if not ok:
        es = {r["path"]: r for r in entries}
        as_ = {r["path"]: r for r in rows}
        diff = [p for p in sorted(set(es) | set(as_)) if es.get(p) != as_.get(p)]
        print(f"FAIL_LOUD: {len(diff)} differing rows; first 10:", file=sys.stderr)
        for p in diff[:10]:
            print(f"  {p}\n    manifest: {es.get(p)}\n    actual:   {as_.get(p)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
