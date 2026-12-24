#!/usr/bin/env python3
"""Hostile metadata/file-identity tests for the renderer runtime gate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable


BUNDLE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
MANIFEST = BUNDLE / "RUNTIME_DEPENDENCY_MANIFEST_V3.json"  # Phase A: was the pre-V3 name; the suite died with FileNotFoundError before running a case
OUT = BUNDLE / "HOSTILE_TEST_RECEIPT.json"

spec = importlib.util.spec_from_file_location("runtime_gate", BUNDLE / "validate_runtime_dependencies.py")
assert spec and spec.loader
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(path: Path) -> None:
    (path / "usr/lib").mkdir(parents=True)
    (path / "usr/bin").mkdir(parents=True)
    (path / "AppRun").write_text("#!/bin/bash\nexec loader binary\n", encoding="utf-8")
    (path / "usr/lib/ld-linux-x86-64.so.2").write_bytes(b"loader-v1")
    (path / "usr/lib/libcore.so").write_bytes(b"library-v1")
    (path / "usr/bin/vc_render_tifxyz").write_bytes(b"renderer-v1")
    for item in (path / "AppRun", path / "usr/lib/ld-linux-x86-64.so.2", path / "usr/bin/vc_render_tifxyz"):
        item.chmod(0o755)


def main() -> None:
    trusted = sha(MANIFEST)
    real = gate.verify_manifest(MANIFEST, trusted, ROOT)
    if not real["passed"]:
        raise AssertionError(real)
    cases: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="runtime_hostile_", dir=BUNDLE) as temp_name:
        temp = Path(temp_name)
        base = temp / "base"
        fixture(base)
        expected = gate.snapshot_tree(base)

        mutations: list[tuple[str, Callable[[Path], None]]] = [
            ("mutated_library", lambda root: (root / "usr/lib/libcore.so").write_bytes(b"library-mutated")),
            ("mutated_loader", lambda root: (root / "usr/lib/ld-linux-x86-64.so.2").write_bytes(b"loader-mutated")),
            ("extra_file", lambda root: (root / "usr/lib/unlisted.so").write_bytes(b"extra")),
            ("missing_file", lambda root: (root / "usr/lib/libcore.so").unlink()),
            ("mode_drift", lambda root: (root / "usr/lib/libcore.so").chmod(0o777)),
            ("writable_directory", lambda root: (root / "usr/lib").chmod(0o777)),
        ]
        for name, mutate in mutations:
            case = temp / name
            shutil.copytree(base, case, symlinks=True)
            mutate(case)
            actual = gate.snapshot_tree(case)
            blocked = actual != expected
            if not blocked:
                raise AssertionError(f"hostile case passed: {name}")
            cases.append({"case": name, "blocked": blocked, "actual_tree_sha256": gate.canonical_sha(actual)})

        symlink_case = temp / "symlink_substitution"
        shutil.copytree(base, symlink_case, symlinks=True)
        victim = symlink_case / "usr/lib/libcore.so"
        victim.unlink()
        victim.symlink_to("ld-linux-x86-64.so.2")
        actual = gate.snapshot_tree(symlink_case)
        if actual == expected:
            raise AssertionError("hostile symlink substitution passed")
        cases.append({"case": "symlink_substitution", "blocked": True, "actual_tree_sha256": gate.canonical_sha(actual)})

        hardlink_case = temp / "hardlink_substitution"
        shutil.copytree(base, hardlink_case, symlinks=True)
        victim = hardlink_case / "usr/lib/libcore.so"
        victim.unlink()
        os.link(hardlink_case / "usr/lib/ld-linux-x86-64.so.2", victim)
        actual = gate.snapshot_tree(hardlink_case)
        if actual == expected:
            raise AssertionError("hostile hardlink substitution passed")
        cases.append({"case": "hardlink_substitution", "blocked": True, "actual_tree_sha256": gate.canonical_sha(actual)})

        fake_workspace = temp / "path_chain_workspace"
        # AMENDMENT V3: fixture re-based to the amended layout (build/assets/vc3d-appdir),
        # mirroring the validator copy's re-bound runtime_path_chain. No other change.
        (fake_workspace / "build/assets/vc3d-appdir").mkdir(parents=True)
        original_chain = gate.runtime_path_chain(fake_workspace)
        (fake_workspace / "build/assets").rename(fake_workspace / "build/assets_old")
        (fake_workspace / "build/assets/vc3d-appdir").mkdir(parents=True)
        replaced_chain = gate.runtime_path_chain(fake_workspace)
        if replaced_chain == original_chain:
            raise AssertionError("parent/path substitution was not detected")
        cases.append({"case": "parent_path_substitution", "blocked": True})

        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        external = {row["logical_path"]: row for row in manifest["external_runtime_entries"]}
        bwrap_row = dict(external["/usr/bin/bwrap"])
        bwrap_row["sha256"] = "0" * 64
        if not gate.verify_external(bwrap_row):
            raise AssertionError("bwrap substitution was not detected")
        cases.append({"case": "bwrap_binary_substitution", "blocked": True})

        host_dependency_path = next(path for path in sorted(external) if "libselinux" in path or "libcap.so" in path)
        host_row = dict(external[host_dependency_path])
        host_row["sha256"] = "f" * 64
        if not gate.verify_external(host_row):
            raise AssertionError("bwrap host dependency substitution was not detected")
        cases.append({"case": "bwrap_dependency_substitution", "blocked": True, "logical_path": host_dependency_path})

    receipt = {
        "schema": "savage-pherc1203-renderer-runtime-hostile-tests/v1",
        "baseline_real_runtime_passed": True,
        "manifest_sha256": trusted,
        "hostile_case_count": len(cases),
        "all_hostile_cases_blocked": all(row["blocked"] for row in cases),
        "cases": cases,
        "target_chunk_bodies_read": 0,
        "target_pixels_decoded": 0,
        "target_pixels_viewed": 0,
        "renderer_runs": 0,
        "model_forward_passes": 0,
    }
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
