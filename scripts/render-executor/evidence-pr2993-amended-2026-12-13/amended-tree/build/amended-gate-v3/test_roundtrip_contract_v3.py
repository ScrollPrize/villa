#!/usr/bin/env python3
"""Phase A F-01 round-trip contract test (runtime-validator leg).

The shipped executor/validator pair drifted: the executor's receipts and the
validator's expectations were never a matched pair (AMENDMENT.md catalogues
ten divergences). This test is the contract that catches that class of drift
on the runtime leg: it builds a complete synthetic runtime fixture, issues a
manifest for it with the validator's own snapshot functions, then has the
EXECUTOR run its own validator as a consumer (executor.run_runtime_validator)
and require a clean PASS report that equals the executor's expected report.

Scope, stated plainly: this covers the runtime-validator leg on a local
fixture. It does NOT re-validate the shipped run1/run2 postrender receipts
off the authoring host — that remains blocked by custody (the AppDir, source
store and output store ship nowhere; re-running the runtime validator
against the shipped V3 manifest on this machine returns BLOCKED with 74
fatal codes — see PHASE-AB-REPORT.md). The postrender leg's consumer
evidence is the hostile suite baseline (70/70 blocked, PASS baseline) run
as an unprivileged user.
"""
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "runtime-bundle"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

gate = _load("runtime_gate_v3", BUNDLE / "validate_runtime_dependencies.py")
ex = _load("executor_v2_amended_rt", HERE / "executor_v2_amended.py")

HOST_TOOLS = ["/bin/bash", "/usr/bin/basename", "/usr/bin/bwrap",
              "/usr/bin/dirname", "/usr/bin/readlink"]
BOUNDARY = {"target_chunk_bodies_read": 0, "target_pixels_decoded": 0,
            "target_pixels_viewed": 0, "renderer_runs": 0, "model_forward_passes": 0}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_fixture_workspace(ws: Path) -> tuple[dict, str, str]:
    appdir = ws / "build" / "assets" / "vc3d-appdir"
    (appdir / "usr" / "lib").mkdir(parents=True)
    (appdir / "usr" / "bin").mkdir(parents=True)
    (appdir / "AppRun").write_text("#!/bin/bash\nexec loader binary\n")
    (appdir / "usr" / "lib" / "ld-linux-x86-64.so.2").write_bytes(b"loader-v1")
    (appdir / "usr" / "lib" / "libcore.so").write_bytes(b"library-v1")
    (appdir / "usr" / "bin" / "vc_render_tifxyz").write_bytes(b"renderer-v1")
    for f in (appdir / "AppRun", appdir / "usr" / "lib" / "ld-linux-x86-64.so.2",
              appdir / "usr" / "bin" / "vc_render_tifxyz"):
        f.chmod(0o555)
    (appdir / "usr" / "lib" / "libcore.so").chmod(0o444)
    for d in (appdir, appdir / "usr", appdir / "usr" / "lib", appdir / "usr" / "bin",
              ws / "build" / "assets"):
        d.chmod(0o555)
    snapshot = gate.snapshot_tree(appdir)
    chain = gate.runtime_path_chain(ws)
    external = sorted((gate.external_identity(Path(p)) for p in HOST_TOOLS),
                      key=lambda row: row["logical_path"])
    content_rows = [{k: row[k] for k in ("path", "type", "size", "sha256", "target") if k in row}
                    for row in snapshot]
    tree = {"root_mode": "0555", "entry_count": len(snapshot),
            "canonical_rows_sha256": gate.canonical_sha(snapshot),
            "content_identity_sha256": gate.canonical_sha(content_rows),
            "file_count": sum(r["type"] == "file" for r in snapshot),
            "directory_count": sum(r["type"] == "directory" for r in snapshot),
            "symlink_count": sum(r["type"] == "symlink" for r in snapshot),
            "special_count": sum(r["type"] == "special" for r in snapshot),
            "regular_file_bytes": sum(r.get("size", 0) for r in snapshot if r["type"] == "file")}
    loader_list = ([{"origin": "bundled", "appdir_relative_path": r["path"]}
                    for r in snapshot if r["type"] == "file"] +
                   [{"origin": "host", "logical_path": p} for p in HOST_TOOLS])
    manifest = {"schema": gate.SCHEMA, "status": "FROZEN_TARGET_BLIND_RUNTIME_CLOSURE",
                "appdir_root": "build/assets/vc3d-appdir", "appdir_entries": snapshot,
                "appdir_tree": tree, "runtime_path_chain": chain,
                "external_runtime_entries": external,
                "dependency_closure": {"renderer_loader_list": loader_list,
                                       "host_apprun_tool_loader_lists": [{"logical_path": p} for p in HOST_TOOLS],
                                       "renderer_dynamic_tags": [], "resolution_method": "phase-a-fixture"},
                "entrypoint": {}, "target_data_boundary": BOUNDARY}
    bundle = ws / "build" / "amended-gate-v3" / "runtime-bundle"
    bundle.mkdir(parents=True)
    shutil.copy(BUNDLE / "validate_runtime_dependencies.py", bundle / "validate_runtime_dependencies.py")
    manifest_path = bundle / "RUNTIME_DEPENDENCY_MANIFEST_V3.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest, sha256_file(manifest_path), gate.canonical_sha(snapshot)


class RoundTripRuntimeLeg(unittest.TestCase):
    def test_executor_validator_roundtrip_passes_on_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ws.mkdir()
            _manifest, trusted_sha, tree_sha = build_fixture_workspace(ws)
            (ws / "runs").mkdir()
            ex.ROOT = ws
            ex.STATE_ROOT = ws / "state"
            contract = {"run_tag": "roundtrip",
                        "bindings": {"runtime_dependency_manifest_sha256": trusted_sha,
                                     "runtime_appdir_tree_sha256": tree_sha},
                        "paths": {"runtime_validator": "build/amended-gate-v3/runtime-bundle/validate_runtime_dependencies.py",
                                  "runtime_dependency_manifest": "build/amended-gate-v3/runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json"}}
            dest = ws / "runs" / "runtime_preflight.json"
            report = ex.run_runtime_validator(contract, dest, "preflight")
            self.assertTrue(report["passed"])
            self.assertEqual(report["decision"], "PASS_RUNTIME_IDENTITY_ONLY")
            self.assertEqual(report["fatal_count"], 0)
            self.assertEqual(json.loads(dest.read_text()), ex.expected_runtime_report(contract))

    def test_validator_catches_reintroduced_drift(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ws.mkdir()
            _manifest, trusted_sha, _tree = build_fixture_workspace(ws)
            bundle = ws / "build" / "amended-gate-v3" / "runtime-bundle"
            manifest_path = bundle / "RUNTIME_DEPENDENCY_MANIFEST_V3.json"
            victim = ws / "build" / "assets" / "vc3d-appdir" / "usr" / "lib" / "libcore.so"
            victim.chmod(0o644)
            victim.write_bytes(b"library-DRIFTED")
            report = gate.verify_manifest(manifest_path, trusted_sha, ws)
            self.assertFalse(report["passed"])
            self.assertIn("APPDIR_EXACT_ROSTER_OR_HASH_DRIFT", report["fatal_codes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
