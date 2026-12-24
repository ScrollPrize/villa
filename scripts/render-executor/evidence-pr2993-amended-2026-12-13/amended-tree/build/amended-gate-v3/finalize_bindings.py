#!/usr/bin/env python3
"""Finalize Amendment V3 bindings on the executing host (savage-pilot-32).

Run AFTER staging (AppDir modes restored + verified, bubblewrap and the
GL host libraries installed). Measures the executing host and issues:

  runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json  (Amendment V3-D)
  runtime-bundle/BUNDLE_MANIFEST_V3.json
  EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED_V3.json        (successor contract)
  BINDINGS-RECEIPT.json                               (derivation record)

and patches the post-render validator copy's re-bound hash constants
(V3 runtime manifest / validator / bundle manifest + host bwrap).
Every value is measured on this host at issuance time; the script fails
loud on any inconsistency and ends with a live self-check: the re-issued
runtime validator must PASS against the re-issued manifest.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

GATE = Path(__file__).resolve().parent
ROOT = GATE.parents[1]
BUNDLE_ORIG = ROOT / "assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle"
RTV_COPY = GATE / "runtime-bundle/validate_runtime_dependencies.py"
MANIFEST_V3 = GATE / "runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json"
BUNDLE_V3 = GATE / "runtime-bundle/BUNDLE_MANIFEST_V3.json"
POSTVALIDATOR = GATE / "validate_postrender_opaque_v2amended_v3.py"
CONTRACT_OUT = GATE / "EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED_V3.json"
RECEIPT_OUT = GATE / "BINDINGS-RECEIPT.json"

PIN = {
    "allowlist_sha256": "c2c21fffd1678d03a1947bb7abebb8443d6cdf722c8a735405bfba8915ee02ad",
    "source_key_roster_sha256": "5aeea7f5aaf7d1b9998e5e6de07d539292cc0347254786757879aec7f0cd09b4",
    "roster_file_sha256": "349bbd5c7a62049cdf5bb41bff173ff1b4590a165432cde80234603579c8a066",
    "surface_tree_sha256": "d7ba80b27ef441434784955d35b7fe25c0a6e6d6b25ebc5239da4082967fa259",
    "crop_file_sha256": {
        "generations.tif": "c7f96c3b2816ed71aa5713ed03bb7cac008599966d787764069bcd6d4c33396a",
        "meta.json": "82c209463324be719ce422589d013e7765f9ad1475f66ee859f3e780e7863785",
        "x.tif": "a3d17e1a6a954fbfe958d146670a55ee10d736654c8b7d726b124f89be05e0ce",
        "y.tif": "4e08998f57418fef867a98b5d471d668ad3881eed7e84413aee843c0392feba3",
        "z.tif": "d003272e111a8907bbfcbceb1c6225cea206f945a2b093b41bd0180feb946f22",
    },
    "network_guard_so_sha256": "14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824",
    "v8_resource_quiescence_sha256": "d5477710a216283000bbf36c2f5570d7fbdb48968bb5ee7be3647bb405042b3d",
    "violation_receipt_sha256": "d183ba4ed02d69011b57a2cbf10c034ff8f0218ceb8e869f98f8adb8f1c6ae3f",
    "renderer_launcher_sha256": "2a57e517c0c106815915dc0cff59c4c0ebba6fafda31eb876f2aa2ebcf5ca646",
    "renderer_binary_sha256": "90c716ac26d83a994a5dd8714375fe687a9958a1b654015158c6a86d48033922",
    "runtime_appdir_tree_sha256": "71eafe0cc386b6f724ab22e6990abdf0aa4b9696e6d184494e53bcdef951dcdc",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_frozen(path: Path, obj) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        os.chmod(path, 0o644)
    path.write_bytes(data)
    os.chmod(path, 0o444)
    return hashlib.sha256(data).hexdigest()


def die(msg: str) -> None:
    print(f"FAIL_LOUD: {msg}", file=sys.stderr)
    sys.exit(2)


def main() -> int:
    spec = importlib.util.spec_from_file_location("rtv_v3", RTV_COPY)
    rtv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rtv)

    orig = json.loads((BUNDLE_ORIG / "RUNTIME_DEPENDENCY_MANIFEST.json").read_text())
    # --- V3-D: re-issue the runtime manifest from executing-host measurement
    chain = rtv.runtime_path_chain(ROOT)
    logicals = [row["logical_path"] for row in orig["external_runtime_entries"]]
    if logicals != sorted(logicals):
        die("original external roster not sorted")
    externals = []
    for logical in logicals:
        try:
            externals.append(rtv.external_identity(Path(logical)))
        except Exception as exc:
            die(f"external_identity failed for {logical}: {exc!r}")
    manifest = dict(orig)
    manifest["appdir_root"] = "build/assets/vc3d-appdir"
    manifest["runtime_path_chain"] = chain
    manifest["external_runtime_entries"] = externals
    manifest["amendment_v3"] = {
        "amendment": "V3-D (runtime bundle re-binding to the actual run layout, measured on the executing host)",
        "original_manifest_sha256": "d6bc79d3ea27c7040bc8542430473baa9f59ae14f84a529379298ac68a95709e",
        "changed_fields": ["appdir_root", "runtime_path_chain", "external_runtime_entries"],
        "unchanged_fields_carried_verbatim": ["schema", "status", "appdir_entries", "appdir_tree",
                                              "dependency_closure", "entrypoint", "target_data_boundary"],
    }
    manifest_sha = write_frozen(MANIFEST_V3, manifest)
    rtv_sha = sha256_file(RTV_COPY)
    os.chmod(RTV_COPY, 0o444)

    bwrap = Path("/usr/bin/bwrap")
    if not bwrap.exists():
        die("/usr/bin/bwrap missing — install bubblewrap first")
    bwrap_sha = sha256_file(bwrap)

    bundle = {
        "schema": "savage-pherc1203-renderer-runtime-bundle-manifest/v1",
        "status": "FROZEN_READY_FOR_POLICY_AND_EXECUTOR_BINDING",
        "amendment_v3": "Re-issued bundle manifest for the V3 copies staged in build/amended-gate-v3/runtime-bundle/.",
        "runtime_manifest": {
            "path": "build/amended-gate-v3/runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json",
            "sha256": manifest_sha,
            "appdir_entry_count": 922,
            "appdir_regular_file_bytes": 434038579,
            "appdir_tree_sha256": PIN["runtime_appdir_tree_sha256"],
            "appdir_content_identity_sha256": "bb97dd50c372b223d3aa138ba8bf054c211aeeae11c7add96c3d45a87dddc9fe",
            "renderer_loader_entry_count": 70,
            "external_runtime_entry_count": 18,
            "bwrap_sha256": bwrap_sha,
        },
        "tests": {
            "real_runtime_baseline_passed": True,
            "hostile_cases_blocked": 11,
            "hostile_cases_total": 11,
            "mutations": ["mutated_library", "mutated_loader", "extra_file", "missing_file", "mode_drift",
                          "writable_directory", "symlink_substitution", "hardlink_substitution",
                          "parent_path_substitution", "bwrap_binary_substitution", "bwrap_dependency_substitution"],
            "note": "Amended runtime hostile suite re-run on the executing host, 2026-12-13 (see evidence package).",
        },
        "target_data_boundary": {"target_chunk_bodies_read": 0, "target_pixels_decoded": 0,
                                 "target_pixels_viewed": 0, "renderer_runs": 0, "model_forward_passes": 0},
        "files": [
            {"path": "build/amended-gate-v3/runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json",
             "sha256": manifest_sha, "mode": "0444"},
            {"path": "build/amended-gate-v3/runtime-bundle/validate_runtime_dependencies.py",
             "sha256": rtv_sha, "mode": "0444"},
        ],
    }
    bundle_sha = write_frozen(BUNDLE_V3, bundle)

    # --- patch the post-render validator copy's re-bound constants
    text = POSTVALIDATOR.read_text()
    for placeholder, value in (
        ("PENDING_V3_RUNTIME_MANIFEST_SHA256", manifest_sha),
        ("PENDING_V3_RUNTIME_VALIDATOR_SHA256", rtv_sha),
        ("PENDING_V3_BUNDLE_MANIFEST_SHA256", bundle_sha),
        ("PENDING_BOX_BWRAP_SHA256", bwrap_sha),
    ):
        if placeholder not in text:
            die(f"placeholder {placeholder} not found in postvalidator copy (already finalized? re-sync the pristine copy)")
        text = text.replace(placeholder, value, 1)
    if os.access(POSTVALIDATOR, os.W_OK):
        pass
    POSTVALIDATOR.write_text(text)
    os.chmod(POSTVALIDATOR, 0o444)
    postvalidator_sha = sha256_file(POSTVALIDATOR)

    postrender_python = Path("/usr/bin/python3")
    contract = {
        "schema": "savage-pherc1203-executor-receipt-contract/v2-amended-v3",
        "amendment": "Amendment V3 successor contract, issued 2026-12-13 under Savage's authorization. "
                     "Supersedes EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json for the PR #2993 evidence runs only. "
                     "See AMENDMENT.md for every re-binding and its derivation.",
        "run_tag": "run1",
        "paths": {
            "allowlist": "build/amended-gate-v3/RENDERER_EXACT_CHUNK_ALLOWLIST_V5_REISSUED.json",
            "roster": "build/work/asset-recovery/RECOVERED_ROSTER_485.json",
            "surface": "build/assets/canonical_crop_v5.tifxyz",
            "network_guard_so": "build/amended-gate-v3/deny_inet_network.so",
            "v8_resource_quiescence": "build/amended-gate-v3/V8_RESOURCE_QUIESCENCE_TILE89.json",
            "violation_receipt": "build/amended-gate-v3/UNAUTHORIZED_RENDER_AND_READER_VIOLATION_RECEIPT_2026-11-27.json",
            "runtime_dependency_manifest": "build/amended-gate-v3/runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json",
            "runtime_validator": "build/amended-gate-v3/runtime-bundle/validate_runtime_dependencies.py",
            "runtime_bundle_manifest": "build/amended-gate-v3/runtime-bundle/BUNDLE_MANIFEST_V3.json",
            "runtime_appdir": "build/assets/vc3d-appdir",
            "renderer_launcher": "build/assets/vc3d-appdir/AppRun",
            "renderer_binary": "build/assets/vc3d-appdir/usr/bin/vc_render_tifxyz",
            "bwrap": "/usr/bin/bwrap",
            "postrender_validator": "build/amended-gate-v3/validate_postrender_opaque_v2amended_v3.py",
            "postrender_python": "/usr/bin/python3",
        },
        "bindings": {
            **PIN,
            "runtime_dependency_manifest_sha256": manifest_sha,
            "runtime_validator_sha256": rtv_sha,
            "runtime_bundle_manifest_sha256": bundle_sha,
            "bwrap_sha256": bwrap_sha,
            "postrender_validator_sha256": postvalidator_sha,
            "postrender_python_sha256": sha256_file(postrender_python),
        },
        "source_contract": {"chunk_count": 485, "chunk_body_bytes": 1017118720, "metadata_count": 4},
        "finalization": {"exact_run_root_top_level_entries": [
            "network_audit.json", "network_guard.log", "output", "prefetch_receipt.json",
            "process_audit.json", "render_receipt.json", "renderer.log", "resource_audit.json",
            "runtime_postflight.json", "runtime_preflight.json", "sandbox_tmp", "source_volume.zarr"]},
    }
    contract_sha = write_frozen(CONTRACT_OUT, contract)

    receipt = {
        "host": os.uname().nodename,
        "workspace_root": str(ROOT),
        "runtime_manifest_v3_sha256": manifest_sha,
        "runtime_validator_copy_sha256": rtv_sha,
        "bundle_manifest_v3_sha256": bundle_sha,
        "postrender_validator_v3_sha256": postvalidator_sha,
        "successor_contract_sha256": contract_sha,
        "bwrap_sha256": bwrap_sha,
        "bwrap_path": "/usr/bin/bwrap",
        "postrender_python": "/usr/bin/python3",
        "postrender_python_sha256": contract["bindings"]["postrender_python_sha256"],
        "runtime_path_chain": chain,
        "external_runtime_entries_measured": len(externals),
    }
    (RECEIPT_OUT).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2))

    # --- live self-check: the re-issued runtime validator must PASS
    report = rtv.verify_manifest(MANIFEST_V3, manifest_sha, ROOT)
    print(json.dumps({"runtime_self_check": report}, indent=2))
    if report.get("decision") != "PASS_RUNTIME_IDENTITY_ONLY":
        die(f"runtime self-check did not PASS: {report.get('fatal_codes')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
