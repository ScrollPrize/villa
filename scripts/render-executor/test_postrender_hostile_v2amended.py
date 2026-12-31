#!/usr/bin/env python3
"""Synthetic-only hostile suite for validate_postrender_opaque_v2amended.py.

No PHerc1203 source or output body is opened.  Every fixture is a few bytes and
lives under a fresh temporary directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_postrender_opaque_v2amended as v  # noqa: E402


PREFIX = "TEST/volumes/fake.zarr/"


def write_bytes(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)


def write_json(path: Path, value: Any, mode: int = 0o644) -> None:
    write_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"), mode)


def freeze_tree(root: Path) -> None:
    for current, dirs, files in os.walk(root, topdown=False, followlinks=False):
        base = Path(current)
        for name in files:
            path = base / name
            if not path.is_symlink():
                path.chmod(0o444)
        for name in dirs:
            path = base / name
            if not path.is_symlink():
                path.chmod(0o555)
    root.chmod(0o555)


def thaw_parent(path: Path) -> None:
    path.parent.chmod(0o755)


def rewrite_json(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    path.chmod(0o644)
    value = json.loads(path.read_text(encoding="utf-8"))
    mutate(value)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(0o444)


def legacy_tree(root: Path) -> str:
    files, bad = v.walk_tree(root, require_readonly=False)
    assert not bad
    return v.legacy_content_tree_hash(root, files, {})


def opaque_tree(root: Path) -> str:
    files, bad = v.walk_tree(root)
    assert not bad
    return v.opaque_tree_hash(root, files, {})


def build_fixture(base: Path) -> tuple[v.Contract, dict[str, Path]]:
    workspace = base / "workspace"
    run = workspace / v.PRODUCTION_RUN_REL
    source = run / "source_volume.zarr"
    output = run / "output" / "surface_31_v5.zarr"
    allowlist_path = workspace / "evidence" / "allowlist.json"
    violation_path = workspace / "evidence" / "violation.json"
    launcher = workspace / "bin" / "AppRun"
    binary = workspace / "bin" / "vc_render_tifxyz"
    guard = workspace / "bin" / "deny_inet_network.so"
    bwrap = workspace / "bin" / "bwrap"
    runtime_manifest = workspace / "evidence" / "runtime_manifest.json"
    runtime_validator = workspace / "evidence" / "runtime_validator.py"
    runtime_bundle = workspace / "evidence" / "runtime_bundle.json"
    v8_receipt = workspace / "evidence" / "v8_quiescence.json"
    surface = workspace / "surface" / "crop.tifxyz"

    write_bytes(launcher, b"fake-launcher\n", 0o555)
    write_bytes(binary, b"fake-renderer\n", 0o555)
    write_bytes(guard, b"fake-guard\n", 0o555)
    write_bytes(bwrap, b"fake-bwrap\n", 0o555)
    runtime_tree_sha = "7" * 64
    write_json(runtime_manifest, {
        "schema": "savage-pherc1203-renderer-runtime-dependency-manifest/v1",
        "status": "FROZEN_TARGET_BLIND_RUNTIME_CLOSURE",
        "synthetic": True,
    }, 0o444)
    write_bytes(runtime_validator, b"#!/usr/bin/env python3\n# synthetic; never executed\n", 0o444)
    write_json(v8_receipt, {
        "schema": "savage-v8in-pherc0841-resource-quiescence/1",
        "status": "PAUSED_DURABLE_CHECKPOINT_NO_ACTIVE_WORKER",
        "controller_session": {
            "controller_active": False,
            "worker_subprocess_active": False,
            "model_process_active": False,
        },
        "checkpoint": {
            "completed_validated_pairs": 89,
            "orphan_pairs": 0,
            "temporary_or_preview_files": 0,
            "unexpected_files": 0,
        },
        "resume_policy": {"resume_authorized_now": False},
        "target_access": {"attempted": False, "bytes_read": 0, "rendered": False, "inference_run": False},
    }, 0o444)
    write_json(runtime_bundle, {
        "schema": "savage-pherc1203-renderer-runtime-bundle-manifest/v1",
        "status": "FROZEN_READY_FOR_POLICY_AND_EXECUTOR_BINDING",
        "runtime_manifest": {
            "path": runtime_manifest.relative_to(workspace).as_posix(),
            "sha256": v.sha256_file(runtime_manifest),
            "appdir_entry_count": 2,
            "appdir_tree_sha256": runtime_tree_sha,
            "external_runtime_entry_count": 1,
            "bwrap_sha256": v.sha256_file(bwrap),
        },
    }, 0o444)
    write_bytes(surface / "pointset.vcps", b"fake-pointset\n", 0o444)
    write_bytes(surface / "meta.json", b'{"fake":true}\n', 0o444)
    surface.chmod(0o555)
    surface.parent.chmod(0o555)
    surface_hash = legacy_tree(surface)

    metadata_payloads = {
        ".zattrs": b'{"source":"fake"}\n',
        "metadata.json": b'{"metadata":"fake"}\n',
        "0/.zarray": b'{"shape":[1,1,1]}\n',
        ".zgroup": b'{"zarr_format":2}\n',
    }
    chunk_payloads = {
        "0/0/0/0": b"aaaa",
        "0/0/0/1": b"bbbb",
        "0/0/1/0": b"cccc",
    }
    for name, data in metadata_payloads.items():
        write_bytes(source / name, data)
    for name, data in chunk_payloads.items():
        write_bytes(source / name, data)

    objects: list[dict[str, Any]] = []
    for name, data in sorted(chunk_payloads.items()):
        md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
        objects.append({
            "etag": md5,
            "etag_is_singlepart_md5": True,
            "key": PREFIX + name,
            "last_modified": "synthetic",
            "size": len(data),
            "url": "https://invalid.example/" + name,
        })
    key_hash = hashlib.sha256("".join(f"{row['key']}\n" for row in objects).encode()).hexdigest()
    official_meta: list[dict[str, Any]] = []
    for name, data in metadata_payloads.items():
        sha = hashlib.sha256(data).hexdigest()
        md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
        official_meta.append({
            "binding_equal": True,
            "binding_mode": "byte_exact",
            "local": {"path": name, "sha256": sha, "size": len(data)},
            "object": name,
            "official": {"etag": md5, "last_modified": "synthetic", "sha256": sha, "size": len(data), "url": "https://invalid.example/" + name},
            "semantic_json": None,
        })
    allowlist = {
        "schema": "savage-pherc1203-renderer-exact-chunk-allowlist/v2",
        "status": "ADMISSIBLE_TARGET_BLIND_PREFETCH_ROSTER",
        "official_chunk_allowlist": {
            "count": len(objects),
            "keys_sha256_lf_terminated": key_hash,
            "objects": objects,
        },
        "official_volume_metadata": official_meta,
    }
    write_json(allowlist_path, allowlist, 0o444)
    write_json(violation_path, {"schema": "synthetic-violation/v1", "status": "REJECTED"}, 0o444)

    shape = (2, 3, 5)
    chunks = (2, 2, 2)
    write_json(output / "0/.zarray", {
        "chunks": list(chunks), "compressor": None, "dimension_separator": "/",
        "dtype": "|u1", "fill_value": 0, "filters": None, "order": "C",
        "shape": list(shape), "zarr_format": 2,
    })
    write_json(output / ".zgroup", {"zarr_format": 2})
    write_json(output / ".zattrs", {
        "canvas_size": [shape[2], shape[1]], "chunk_size": list(chunks),
        "num_slices": shape[0], "slice_step": 1.0, "source_group": 0,
        "source_zarr": source.relative_to(workspace).as_posix(),
    })
    output_paths = {
        f"0/{z}/{y}/{x}"
        for z in range(1)
        for y in range(2)
        for x in range(3)
    }
    for index, name in enumerate(sorted(output_paths)):
        write_bytes(output / name, bytes([65 + index]) * 8)

    contract = v.Contract(
        workspace=workspace,
        run_root=run,
        allowlist=allowlist_path,
        allowlist_sha256=v.sha256_file(allowlist_path),
        source_key_roster_sha256=key_hash,
        violation_receipt=violation_path,
        violation_sha256=v.sha256_file(violation_path),
        launcher=launcher,
        launcher_sha256=v.sha256_file(launcher),
        renderer_binary=binary,
        renderer_binary_sha256=v.sha256_file(binary),
        surface=surface,
        surface_tree_sha256=surface_hash,
        guard_so=guard,
        guard_sha256=v.sha256_file(guard),
        runtime_manifest=runtime_manifest,
        runtime_manifest_sha256=v.sha256_file(runtime_manifest),
        runtime_validator=runtime_validator,
        runtime_validator_sha256=v.sha256_file(runtime_validator),
        runtime_bundle_manifest=runtime_bundle,
        runtime_bundle_manifest_sha256=v.sha256_file(runtime_bundle),
        runtime_appdir_tree_sha256=runtime_tree_sha,
        runtime_appdir_entry_count=2,
        runtime_external_entry_count=1,
        v8_quiescence_receipt=v8_receipt,
        v8_quiescence_sha256=v.sha256_file(v8_receipt),
        bwrap=bwrap,
        bwrap_sha256=v.sha256_file(bwrap),
        source_prefix=PREFIX,
        source_chunk_count=3,
        source_chunk_bytes=12,
        shape_zyx=shape,
        chunks_zyx=chunks,
        output_chunk_count=6,
        output_chunk_bytes_each=8,
        output_chunk_bytes_total=48,
        logical_voxels=30,
        exact_production_path=True,
        live_runtime_recheck=False,
    )

    freeze_tree(source)
    freeze_tree(output)
    source_hash = opaque_tree(source)
    output_hash = opaque_tree(output)

    prefetch_objects = []
    for row in objects:
        name = row["key"][len(PREFIX):]
        path = source / name
        sha, md5 = v.file_hashes(path)
        prefetch_objects.append({
            "key": row["key"], "relative_path": name, "bytes": path.stat().st_size,
            "etag": row["etag"], "md5": md5, "sha256": sha,
        })
    prefetch_meta = []
    by_meta = {row["object"]: row["official"] for row in official_meta}
    for name in sorted(by_meta):
        path = source / name
        sha, md5 = v.file_hashes(path)
        prefetch_meta.append({
            "relative_path": name, "bytes": path.stat().st_size,
            "etag": by_meta[name]["etag"], "md5": md5, "sha256": sha,
        })
    prefetch = {
        "schema": "savage-pherc1203-prefetch-receipt/v1",
        "completed": True, "fresh": True, "resume": False,
        "visual_inspection": False, "ink_inference": False,
        "target_bodies_decoded": False, "target_pixels_viewed": False,
        "allowlist_sha256": contract.allowlist_sha256,
        "source_key_roster_sha256": key_hash,
        "source_store_path": source.relative_to(workspace).as_posix(),
        "source_chunk_count": 3, "source_chunk_bytes": 12,
        "source_metadata_count": 4, "objects": prefetch_objects,
        "metadata": prefetch_meta, "source_tree_sha256": source_hash,
        "started_utc": "synthetic-start", "completed_utc": "synthetic-end",
    }
    write_json(run / "prefetch_receipt.json", prefetch)

    write_bytes(run / "renderer.log", b"rendering 5x3 at scale 1\nFlip normals: off\n")
    write_bytes(run / "network_guard.log", b"NET_GUARD_LOADED pid=4242 family=0\n")
    (run / "renderer.log").chmod(0o444)
    (run / "network_guard.log").chmod(0o444)
    network = {
        "schema": "savage-render-network-audit/v1", "guard_enforced": True,
        "guard_so_path": guard.relative_to(workspace).as_posix(),
        "guard_so_sha256": contract.guard_sha256,
        "guard_log_path": (run / "network_guard.log").relative_to(workspace).as_posix(),
        "guard_log_sha256": v.sha256_file(run / "network_guard.log"),
        "renderer_pid": 4242, "loaded_pids": [4242],
        "denied_inet_attempts": 0, "successful_inet_connections": 0,
        "network_namespace": False, "environment_ld_preload": str(guard),
        "started_utc": "synthetic-start", "completed_utc": "synthetic-end",
    }
    write_json(run / "network_audit.json", network)
    (run / "network_audit.json").chmod(0o444)

    runtime_report = v.expected_runtime_report(contract)
    write_json(run / "runtime_preflight.json", runtime_report, 0o444)
    write_json(run / "runtime_postflight.json", runtime_report, 0o444)
    v8_stat = v8_receipt.lstat()
    resource = {
        "schema": "savage-pherc1203-render-resource-audit/v1",
        "passed": True,
        "v8_receipt_path": v8_receipt.relative_to(workspace).as_posix(),
        "v8_receipt_sha256": contract.v8_quiescence_sha256,
        "v8_receipt_dev": v8_stat.st_dev,
        "v8_receipt_ino": v8_stat.st_ino,
        "v8_receipt_size": v8_stat.st_size,
        "v8_receipt_mode": f"{stat.S_IMODE(v8_stat.st_mode):04o}",
        "v8_receipt_fd_held_through_prelaunch": True,
        "v8_resume_authorized": False,
        "samples": [
            {
                "phase": phase,
                "timestamp_utc": f"synthetic-{phase}",
                "mem_available_bytes": 5_000_000_000,
                "minimum_mem_available_bytes": 4_294_967_296,
                "load_1m": 1.0,
                "maximum_load_1m": 9.0,
                "online_cpus": 9,
                "v8_matching_processes": [],
                "v8_open_handles": [],
                "disk_free_bytes": 5_000_000_000,
                "minimum_disk_free_bytes": {
                    "precreate": 3_758_096_384,
                    "pre_renderer": 1_755_365_376,
                    "post_renderer": 1_610_612_736,
                }[phase],
                "passed": True,
            }
            for phase in ("precreate", "pre_renderer", "post_renderer")
        ],
    }
    write_json(run / "resource_audit.json", resource, 0o444)
    process = {
        "schema": "savage-pherc1203-render-process-audit/v1",
        "passed": True,
        "bwrap_pid": 4000,
        "bwrap_pgid": 4000,
        "renderer_pids": [4242],
        "observed_renderer_host_pids": [5242],
        "start_new_session": True,
        "timeout_seconds": 7200,
        "timeout_occurred": False,
        "exit_code": 0,
        "kill_signal_on_failure": "SIGKILL",
        "kill_attempted": False,
        "group_members_after_wait": [],
        "descendant_pids_after_wait": [],
        "output_open_handles_after_wait": [],
        "completed_utc": "synthetic-end",
    }
    write_json(run / "process_audit.json", process, 0o444)
    (run / "sandbox_tmp").mkdir()
    (run / "sandbox_tmp").chmod(0o555)

    render = {
        "schema": "savage-pherc1203-render-receipt/v2", "completed": True,
        "exit_code": 0, "fresh_output": True, "resume": False,
        "visual_inspection": False, "ink_inference": False, "target_pixels_viewed": False,
        "run_root": run.relative_to(workspace).as_posix(),
        "source_store_path": source.relative_to(workspace).as_posix(),
        "output_zarr_path": output.relative_to(workspace).as_posix(),
        "allowlist_sha256": contract.allowlist_sha256,
        "source_key_roster_sha256": key_hash,
        "violation_receipt_sha256": contract.violation_sha256,
        "source_tree_sha256": source_hash, "output_tree_sha256": output_hash,
        "renderer_launcher_path": launcher.relative_to(workspace).as_posix(),
        "renderer_launcher_sha256": contract.launcher_sha256,
        "renderer_binary_path": binary.relative_to(workspace).as_posix(),
        "renderer_binary_sha256": contract.renderer_binary_sha256,
        "surface_path": surface.relative_to(workspace).as_posix(),
        "surface_tree_sha256": surface_hash,
        "network_guard_so_path": guard.relative_to(workspace).as_posix(),
        "network_guard_so_sha256": contract.guard_sha256,
        "renderer_command": v.expected_renderer_command(contract),
        "bwrap_path": str(contract.bwrap),
        "bwrap_sha256": contract.bwrap_sha256,
        "sandbox_command": v.expected_sandbox_command(contract),
        "sandbox_tmp_path": (run / "sandbox_tmp").relative_to(workspace).as_posix(),
        "sandbox_tmp_empty": True,
        "runtime_dependency_manifest_path": runtime_manifest.relative_to(workspace).as_posix(),
        "runtime_dependency_manifest_sha256": contract.runtime_manifest_sha256,
        "runtime_validator_path": runtime_validator.relative_to(workspace).as_posix(),
        "runtime_validator_sha256": contract.runtime_validator_sha256,
        "runtime_bundle_manifest_path": runtime_bundle.relative_to(workspace).as_posix(),
        "runtime_bundle_manifest_sha256": contract.runtime_bundle_manifest_sha256,
        "runtime_appdir_tree_sha256": contract.runtime_appdir_tree_sha256,
        "runtime_preflight_path": (run / "runtime_preflight.json").relative_to(workspace).as_posix(),
        "runtime_preflight_sha256": v.sha256_file(run / "runtime_preflight.json"),
        "runtime_postflight_path": (run / "runtime_postflight.json").relative_to(workspace).as_posix(),
        "runtime_postflight_sha256": v.sha256_file(run / "runtime_postflight.json"),
        "resource_audit_path": (run / "resource_audit.json").relative_to(workspace).as_posix(),
        "resource_audit_sha256": v.sha256_file(run / "resource_audit.json"),
        "process_audit_path": (run / "process_audit.json").relative_to(workspace).as_posix(),
        "process_audit_sha256": v.sha256_file(run / "process_audit.json"),
        "renderer_log_path": (run / "renderer.log").relative_to(workspace).as_posix(),
        "renderer_log_sha256": v.sha256_file(run / "renderer.log"),
        "renderer_log_identity": v.final_file_identity(run / "renderer.log", workspace),
        "network_guard_log_identity": v.final_file_identity(run / "network_guard.log", workspace),
        "network_audit_path": (run / "network_audit.json").relative_to(workspace).as_posix(),
        "network_audit_sha256": v.sha256_file(run / "network_audit.json"),
        "render_contract": v.render_contract_dict(contract),
        "started_utc": "synthetic-start", "completed_utc": "synthetic-end",
    }
    write_json(run / "render_receipt.json", render)
    freeze_tree(run)

    paths = {
        "run": run, "source": source, "output": output,
        "prefetch": run / "prefetch_receipt.json", "render": run / "render_receipt.json",
        "log": run / "renderer.log", "guard_log": run / "network_guard.log",
        "network": run / "network_audit.json", "allowlist": allowlist_path,
        "runtime_pre": run / "runtime_preflight.json",
        "runtime_post": run / "runtime_postflight.json",
        "resource": run / "resource_audit.json",
        "process": run / "process_audit.json",
        "sandbox_tmp": run / "sandbox_tmp",
        "runtime_manifest": runtime_manifest,
        "runtime_validator": runtime_validator,
        "runtime_bundle": runtime_bundle,
        "v8_receipt": v8_receipt,
        "bwrap": bwrap,
    }
    return contract, paths


def remove_file(path: Path) -> None:
    thaw_parent(path)
    path.unlink()
    path.parent.chmod(0o555)


def add_file(path: Path, data: bytes = b"extra") -> None:
    thaw_parent(path)
    write_bytes(path, data, 0o444)
    path.parent.chmod(0o555)


def truncate(path: Path) -> None:
    path.chmod(0o644)
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    path.chmod(0o444)


def substitute_same_size(path: Path) -> None:
    path.chmod(0o644)
    data = path.read_bytes()
    path.write_bytes(bytes((byte ^ 0xFF) for byte in data))
    path.chmod(0o444)


def replace_with_symlink(path: Path, target: Path) -> None:
    thaw_parent(path)
    path.unlink()
    path.symlink_to(target)
    path.parent.chmod(0o555)


def coherent_network_log_tamper(paths: dict[str, Path]) -> None:
    paths["guard_log"].chmod(0o644)
    paths["guard_log"].write_text(
        "NET_GUARD_LOADED pid=4242 family=0\nDENY_CONNECT pid=4242 family=2\n",
        encoding="utf-8",
    )
    paths["guard_log"].chmod(0o444)
    rewrite_json(paths["network"], lambda data: data.__setitem__("guard_log_sha256", v.sha256_file(paths["guard_log"])))
    rewrite_json(paths["render"], lambda data: data.__setitem__("network_audit_sha256", v.sha256_file(paths["network"])))


def coherent_bound_json_tamper(paths: dict[str, Path], name: str, receipt_hash_field: str, mutate: Callable[[dict[str, Any]], None]) -> None:
    rewrite_json(paths[name], mutate)
    rewrite_json(paths["render"], lambda data: data.__setitem__(receipt_hash_field, v.sha256_file(paths[name])))


def require_exclusive_writer_blocked(name: str, action: Callable[[], None], results: list[dict[str, Any]]) -> None:
    try:
        action()
    except (FileExistsError, ValueError, RuntimeError, OSError) as error:
        results.append({"case": name, "blocked": True, "fatal_codes": [type(error).__name__]})
    else:
        raise AssertionError(f"hostile report-writer case passed unexpectedly: {name}")


def main() -> int:
    source_text = (HERE / "validate_postrender_opaque_v2amended.py").read_text(encoding="utf-8")
    forbidden_imports = ["numpy", "torch", "zarr", "PIL", "cv2", "tifffile", "imageio"]
    assert not any(f"import {name}" in source_text or f"from {name}" in source_text for name in forbidden_imports)

    cases: list[tuple[str, Callable[[v.Contract, dict[str, Path]], None]]] = [
        ("missing_output_chunk", lambda c, p: remove_file(p["output"] / "0/0/0/0")),
        ("extra_output_file", lambda c, p: add_file(p["output"] / "unexpected.bin")),
        ("truncated_output_chunk", lambda c, p: truncate(p["output"] / "0/0/0/1")),
        ("symlink_output_chunk", lambda c, p: replace_with_symlink(p["output"] / "0/0/0/2", p["output"] / "0/0/1/0")),
        ("substituted_output_chunk", lambda c, p: substitute_same_size(p["output"] / "0/0/1/1")),
        ("missing_source_chunk", lambda c, p: remove_file(p["source"] / "0/0/0/0")),
        ("extra_source_file", lambda c, p: add_file(p["source"] / "extra.bin")),
        ("truncated_source_chunk", lambda c, p: truncate(p["source"] / "0/0/0/1")),
        ("substituted_source_chunk", lambda c, p: substitute_same_size(p["source"] / "0/0/1/0")),
        ("symlink_source_chunk", lambda c, p: replace_with_symlink(p["source"] / "0/0/0/0", p["source"] / "0/0/0/1")),
        ("hardlink_source_chunk", lambda c, p: (thaw_parent(p["source"] / "0/0/0/0"), (p["source"] / "0/0/0/0").unlink(), os.link(p["source"] / "0/0/0/1", p["source"] / "0/0/0/0"), (p["source"] / "0/0/0").chmod(0o555))),
        ("zarray_shape_substitution", lambda c, p: rewrite_json(p["output"] / "0/.zarray", lambda d: d.__setitem__("shape", [2, 3, 6]))),
        ("zarray_compressor_substitution", lambda c, p: rewrite_json(p["output"] / "0/.zarray", lambda d: d.__setitem__("compressor", {"id": "blosc"}))),
        ("zattrs_canvas_substitution", lambda c, p: rewrite_json(p["output"] / ".zattrs", lambda d: d.__setitem__("canvas_size", [6, 3]))),
        ("render_nonzero_exit", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("exit_code", 1))),
        ("render_resume", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("resume", True))),
        ("render_not_fresh", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("fresh_output", False))),
        ("render_visual_inspection", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("visual_inspection", True))),
        ("render_inference", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("ink_inference", True))),
        ("renderer_log_substitution", lambda c, p: substitute_same_size(p["log"])),
        ("network_success", lambda c, p: rewrite_json(p["network"], lambda d: d.__setitem__("successful_inet_connections", 1))),
        ("network_guard_not_enforced", lambda c, p: rewrite_json(p["network"], lambda d: d.__setitem__("guard_enforced", False))),
        ("network_namespace_true", lambda c, p: rewrite_json(p["network"], lambda d: d.__setitem__("network_namespace", True))),
        ("coherent_network_log_denial", lambda c, p: coherent_network_log_tamper(p)),
        ("wrong_allowlist_binding", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("allowlist_sha256", "0" * 64))),
        ("wrong_roster_binding", lambda c, p: rewrite_json(p["prefetch"], lambda d: d.__setitem__("source_key_roster_sha256", "1" * 64))),
        ("wrong_violation_binding", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("violation_receipt_sha256", "2" * 64))),
        ("wrong_source_path", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("source_store_path", "old/source.zarr"))),
        ("wrong_output_path", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("output_zarr_path", "old/output.zarr"))),
        ("wrong_renderer_binary_hash", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("renderer_binary_sha256", "3" * 64))),
        ("wrong_renderer_command", lambda c, p: rewrite_json(p["render"], lambda d: d["renderer_command"].append("--flip-normals"))),
        ("wrong_bwrap_hash", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("bwrap_sha256", "4" * 64))),
        ("sandbox_command_reordered", lambda c, p: rewrite_json(p["render"], lambda d: d["sandbox_command"].__setitem__(1, "--clearenv"))),
        ("sandbox_command_extra_writable_bind", lambda c, p: rewrite_json(p["render"], lambda d: d["sandbox_command"].extend(["--bind", "/tmp", "/host-tmp"]))),
        ("runtime_manifest_wrong_binding", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("runtime_dependency_manifest_sha256", "5" * 64))),
        ("runtime_preflight_coherent_nonpass", lambda c, p: coherent_bound_json_tamper(p, "runtime_pre", "runtime_preflight_sha256", lambda d: d.__setitem__("passed", False))),
        ("runtime_postflight_coherent_tree_drift", lambda c, p: coherent_bound_json_tamper(p, "runtime_post", "runtime_postflight_sha256", lambda d: d.__setitem__("appdir_tree_sha256", "6" * 64))),
        ("runtime_validator_substitution", lambda c, p: substitute_same_size(p["runtime_validator"])),
        ("runtime_bundle_substitution", lambda c, p: substitute_same_size(p["runtime_bundle"])),
        ("v8_receipt_substitution", lambda c, p: substitute_same_size(p["v8_receipt"])),
        ("resource_low_memory_coherent", lambda c, p: coherent_bound_json_tamper(p, "resource", "resource_audit_sha256", lambda d: d["samples"][1].__setitem__("mem_available_bytes", 4_000_000_000))),
        ("resource_high_load_coherent", lambda c, p: coherent_bound_json_tamper(p, "resource", "resource_audit_sha256", lambda d: d["samples"][1].__setitem__("load_1m", 10.0))),
        ("resource_low_disk_coherent", lambda c, p: coherent_bound_json_tamper(p, "resource", "resource_audit_sha256", lambda d: d["samples"][1].__setitem__("disk_free_bytes", 1_000_000_000))),
        ("resource_v8_process_coherent", lambda c, p: coherent_bound_json_tamper(p, "resource", "resource_audit_sha256", lambda d: d["samples"][1].__setitem__("v8_matching_processes", [123]))),
        ("resource_resume_authorized_coherent", lambda c, p: coherent_bound_json_tamper(p, "resource", "resource_audit_sha256", lambda d: d.__setitem__("v8_resume_authorized", True))),
        ("process_timeout_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("timeout_occurred", True))),
        ("process_survivor_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("group_members_after_wait", [4242]))),
        ("process_escaped_descendant_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("descendant_pids_after_wait", [5242]))),
        ("process_open_handle_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("output_open_handles_after_wait", ["pid:4242"]))),
        ("process_pgid_mismatch_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("bwrap_pgid", 4001))),
        ("process_renderer_pid_mismatch_coherent", lambda c, p: coherent_bound_json_tamper(p, "process", "process_audit_sha256", lambda d: d.__setitem__("renderer_pids", [4343]))),
        ("sandbox_tmp_extra_file", lambda c, p: add_file(p["sandbox_tmp"] / "spill.bin")),
        ("sandbox_tmp_writable", lambda c, p: p["sandbox_tmp"].chmod(0o755)),
        ("renderer_log_identity_drift", lambda c, p: rewrite_json(p["render"], lambda d: d["renderer_log_identity"].__setitem__("ino", d["renderer_log_identity"]["ino"] + 1))),
        ("guard_log_identity_drift", lambda c, p: rewrite_json(p["render"], lambda d: d["network_guard_log_identity"].__setitem__("identity_unchanged", False))),
        ("writable_output_chunk", lambda c, p: (p["output"] / "0/0/0/0").chmod(0o644)),
        ("extra_top_level_file", lambda c, p: add_file(p["run"] / "unexpected.txt")),
        ("render_receipt_extra_key", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("target_letters", "fake"))),
        ("render_receipt_symlink", lambda c, p: (write_bytes(c.workspace / "outside-render.json", p["render"].read_bytes(), 0o444), replace_with_symlink(p["render"], c.workspace / "outside-render.json"))),
        ("allowlist_file_substitution", lambda c, p: substitute_same_size(p["allowlist"])),
        ("writable_surface_file", lambda c, p: next(c.surface.iterdir()).chmod(0o644)),
        ("writable_surface_directory", lambda c, p: c.surface.chmod(0o755)),
        ("forbidden_old_path_reference", lambda c, p: rewrite_json(p["render"], lambda d: d.__setitem__("renderer_log_path", "recovery_run/pherc1203_render/remote_cache/log"))),
    ]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="pherc1203-postrender-hostile-") as tmp:
        root = Path(tmp)
        good_contract, _ = build_fixture(root / "baseline")
        good = v.validate_run(good_contract)
        if not good["passed"]:
            print(json.dumps(good, indent=2, sort_keys=True))
            raise AssertionError(f"baseline did not pass: {good['fatal_codes']}")
        for index, (name, mutate) in enumerate(cases):
            contract, paths = build_fixture(root / f"case-{index:02d}")
            mutate(contract, paths)
            report = v.validate_run(contract)
            blocked = not report["passed"]
            results.append({"case": name, "blocked": blocked, "fatal_codes": report["fatal_codes"]})
            if not blocked:
                raise AssertionError(f"hostile case passed unexpectedly: {name}")

        writer_workspace = root / "writer-workspace"
        writer_workspace.mkdir()
        normal = writer_workspace / "normal.json"
        normal_payload = b'{"normal":true}\n'
        written_sha = v.exclusive_write_report(normal, normal_payload, writer_workspace)
        assert written_sha == hashlib.sha256(normal_payload).hexdigest()
        assert normal.read_bytes() == normal_payload
        assert stat.S_IMODE(normal.stat().st_mode) == 0o444 and normal.stat().st_nlink == 1

        existing = writer_workspace / "existing.json"
        existing.write_bytes(b"preserve-me")
        require_exclusive_writer_blocked(
            "report_preexisting_regular",
            lambda: v.exclusive_write_report(existing, b"replacement", writer_workspace),
            results,
        )
        assert existing.read_bytes() == b"preserve-me"

        target = writer_workspace / "symlink-target.json"
        target.write_bytes(b"target-preserved")
        symlink = writer_workspace / "symlink-report.json"
        symlink.symlink_to(target)
        require_exclusive_writer_blocked(
            "report_preexisting_symlink",
            lambda: v.exclusive_write_report(symlink, b"replacement", writer_workspace),
            results,
        )
        assert target.read_bytes() == b"target-preserved"

        hardlink_source = writer_workspace / "hardlink-source.json"
        hardlink_source.write_bytes(b"hardlink-preserved")
        hardlink = writer_workspace / "hardlink-report.json"
        os.link(hardlink_source, hardlink)
        require_exclusive_writer_blocked(
            "report_preexisting_hardlink",
            lambda: v.exclusive_write_report(hardlink, b"replacement", writer_workspace),
            results,
        )
        assert hardlink_source.read_bytes() == b"hardlink-preserved" and hardlink_source.stat().st_nlink == 2

        real_parent = writer_workspace / "real-parent"
        real_parent.mkdir()
        linked_parent = writer_workspace / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)
        require_exclusive_writer_blocked(
            "report_symlink_parent",
            lambda: v.exclusive_write_report(linked_parent / "report.json", b"replacement", writer_workspace),
            results,
        )

        race_parent = writer_workspace / "race-parent"
        race_parent.mkdir()
        race_old = writer_workspace / "race-parent-original"
        race_redirect = writer_workspace / "race-parent-redirect"
        race_redirect.mkdir()

        def swap_parent_after_open() -> None:
            race_parent.rename(race_old)
            race_parent.symlink_to(race_redirect, target_is_directory=True)

        require_exclusive_writer_blocked(
            "report_parent_swap_after_dirfd_open",
            lambda: v.exclusive_write_report(
                race_parent / "report.json",
                b"parent-race\n",
                writer_workspace,
                _test_after_parent_open=swap_parent_after_open,
            ),
            results,
        )
        assert not (race_redirect / "report.json").exists()
        assert (race_old / "report.json").read_bytes() == b"parent-race\n"

        require_exclusive_writer_blocked(
            "report_outside_workspace",
            lambda: v.exclusive_write_report(root / "outside.json", b"replacement", writer_workspace),
            results,
        )

        raced = writer_workspace / "raced.json"
        barrier = threading.Barrier(2)
        race_outcomes: list[tuple[str, str]] = []
        race_lock = threading.Lock()

        def contender(label: str, payload: bytes) -> None:
            barrier.wait()
            try:
                v.exclusive_write_report(raced, payload, writer_workspace)
                outcome = (label, "created")
            except FileExistsError:
                outcome = (label, "blocked")
            with race_lock:
                race_outcomes.append(outcome)

        left = threading.Thread(target=contender, args=("left", b"left\n"))
        right = threading.Thread(target=contender, args=("right", b"right\n"))
        left.start(); right.start(); left.join(); right.join()
        assert sorted(outcome for _, outcome in race_outcomes) == ["blocked", "created"]
        assert raced.read_bytes() in {b"left\n", b"right\n"}
        assert raced.stat().st_nlink == 1 and stat.S_IMODE(raced.stat().st_mode) == 0o444
        results.append({"case": "report_concurrent_race_exactly_one_creator", "blocked": True, "fatal_codes": ["O_EXCL"]})

    receipt = {
        "schema": "savage-pherc1203-postrender-hostile-tests/v2",
        "validator_sha256": v.sha256_file(HERE / "validate_postrender_opaque_v2amended.py"),
        "test_sha256": v.sha256_file(Path(__file__).resolve()),
        "executor_contract_sha256": v.sha256_file(HERE / "EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json"),
        "network_guard_source_sha256": v.sha256_file(HERE / "deny_inet_network.c"),
        "network_guard_binary_sha256": v.sha256_file(HERE / "deny_inet_network.so"),
        "baseline_passed": True,
        "hostile_cases": len(results),
        "hostile_blocked": sum(1 for row in results if row["blocked"]),
        "all_hostile_blocked": all(row["blocked"] for row in results),
        "pixel_or_array_libraries_imported": False,
        "real_target_files_opened": 0,
        "results": results,
    }
    out = HERE / "HOSTILE_TEST_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline": "PASS",
        "hostile": f"{receipt['hostile_blocked']}/{receipt['hostile_cases']} BLOCKED",
        "receipt": str(out),
        "receipt_sha256": v.sha256_file(out),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
