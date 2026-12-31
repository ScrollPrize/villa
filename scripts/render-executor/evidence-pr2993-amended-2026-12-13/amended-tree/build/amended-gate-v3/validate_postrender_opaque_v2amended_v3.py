#!/usr/bin/env python3
"""Fail-closed, pixel-opaque validator for the PHerc1203 v5 clean render.

This program never imports an image/array library and never interprets chunk
payloads.  It reads only JSON/text control metadata and hashes source/output
chunk bodies as opaque bytes.  PASS means only that the fetch and render match
the frozen byte/roster/command contract.  It does not authorize inference,
visual inspection, a letter claim, publication, submission, or a prize claim.
"""

from __future__ import annotations

# AMENDED COPY (Amendment V3, 2026-12-13, authorized by Savage) of
# validate_postrender_opaque_v2amended.py. Only module constants were
# re-bound (asset locations, the re-issued allowlist hash, the regenerated
# crop tree pin, the re-issued runtime trio hashes, the executing host's
# bwrap hash). No check logic was changed. See AMENDMENT.md.

import argparse
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


WORKSPACE = Path(__file__).resolve().parents[2]  # amended-gate: parents[2] == ~/workspace/pherc1203-render-2026-12-09 (fresh-layout root)
PRODUCTION_RUN_REL = "runs/pherc1203_v5_authorized_run"
ALLOWLIST_REL = "build/amended-gate-v3/RENDERER_EXACT_CHUNK_ALLOWLIST_V5_REISSUED.json"
VIOLATION_REL = "build/amended-gate-v3/UNAUTHORIZED_RENDER_AND_READER_VIOLATION_RECEIPT_2026-11-27.json"
LAUNCHER_REL = "build/assets/vc3d-appdir/AppRun"
RENDERER_BINARY_REL = "build/assets/vc3d-appdir/usr/bin/vc_render_tifxyz"
SURFACE_REL = "build/assets/canonical_crop_v5.tifxyz"
GUARD_REL = "build/amended-gate-v3/deny_inet_network.so"
RUNTIME_MANIFEST_REL = "build/amended-gate-v3/runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json"
RUNTIME_VALIDATOR_REL = "build/amended-gate-v3/runtime-bundle/validate_runtime_dependencies.py"
RUNTIME_BUNDLE_MANIFEST_REL = "build/amended-gate-v3/runtime-bundle/BUNDLE_MANIFEST_V3.json"
V8_QUIESCENCE_REL = "build/amended-gate-v3/V8_RESOURCE_QUIESCENCE_TILE89.json"
BWRAP_PATH = "/usr/bin/bwrap"
PRODUCTION_REPORT_REL = "runs/pherc1203_postrender_report_v2/PHERC1203_V5_POSTRENDER_REPORT.json"

ALLOWLIST_SHA256 = "c2c21fffd1678d03a1947bb7abebb8443d6cdf722c8a735405bfba8915ee02ad"
SOURCE_KEY_ROSTER_SHA256 = "5aeea7f5aaf7d1b9998e5e6de07d539292cc0347254786757879aec7f0cd09b4"
VIOLATION_SHA256 = "d183ba4ed02d69011b57a2cbf10c034ff8f0218ceb8e869f98f8adb8f1c6ae3f"
LAUNCHER_SHA256 = "2a57e517c0c106815915dc0cff59c4c0ebba6fafda31eb876f2aa2ebcf5ca646"
RENDERER_BINARY_SHA256 = "90c716ac26d83a994a5dd8714375fe687a9958a1b654015158c6a86d48033922"
SURFACE_TREE_SHA256 = "d7ba80b27ef441434784955d35b7fe25c0a6e6d6b25ebc5239da4082967fa259"
GUARD_SHA256 = "14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824"
RUNTIME_MANIFEST_SHA256 = "426f43de1a58154c2c426d3a1a1fb7aa7eb6c1d8e88eee06640a5aad4f42cf66"
RUNTIME_VALIDATOR_SHA256 = "6f88673105040e39c91b0daeae1fa37b4161d84cb6db4473bc14c0d135b7db30"
RUNTIME_BUNDLE_MANIFEST_SHA256 = "2c0bba6a351e5fea774e0e8f0030a389541f4b90b51f754861bb163bb0f681f6"
RUNTIME_APPDIR_TREE_SHA256 = "71eafe0cc386b6f724ab22e6990abdf0aa4b9696e6d184494e53bcdef951dcdc"
RUNTIME_APPDIR_ENTRY_COUNT = 922
RUNTIME_EXTERNAL_ENTRY_COUNT = 18
V8_QUIESCENCE_SHA256 = "d5477710a216283000bbf36c2f5570d7fbdb48968bb5ee7be3647bb405042b3d"
BWRAP_SHA256 = "e318903862396f96de3df57264e0158682b952fd3fb53ac23d876413e7b30f71"

SOURCE_PREFIX = "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/"

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")
GUARD_LINE = re.compile(r"^NET_GUARD_LOADED pid=([1-9][0-9]*) family=0$")


@dataclass(frozen=True)
class Contract:
    workspace: Path
    run_root: Path
    allowlist: Path
    allowlist_sha256: str
    source_key_roster_sha256: str
    violation_receipt: Path
    violation_sha256: str
    launcher: Path
    launcher_sha256: str
    renderer_binary: Path
    renderer_binary_sha256: str
    surface: Path
    surface_tree_sha256: str
    guard_so: Path
    guard_sha256: str
    runtime_manifest: Path
    runtime_manifest_sha256: str
    runtime_validator: Path
    runtime_validator_sha256: str
    runtime_bundle_manifest: Path
    runtime_bundle_manifest_sha256: str
    runtime_appdir_tree_sha256: str
    runtime_appdir_entry_count: int
    runtime_external_entry_count: int
    v8_quiescence_receipt: Path
    v8_quiescence_sha256: str
    bwrap: Path
    bwrap_sha256: str
    source_prefix: str
    source_chunk_count: int
    source_chunk_bytes: int
    shape_zyx: tuple[int, int, int]
    chunks_zyx: tuple[int, int, int]
    output_chunk_count: int
    output_chunk_bytes_each: int
    output_chunk_bytes_total: int
    logical_voxels: int
    exact_production_path: bool = True
    live_runtime_recheck: bool = True

    @property
    def source_store(self) -> Path:
        return self.run_root / "source_volume.zarr"

    @property
    def output_store(self) -> Path:
        return self.run_root / "output" / "surface_31_v5.zarr"

    @property
    def prefetch_receipt(self) -> Path:
        return self.run_root / "prefetch_receipt.json"

    @property
    def render_receipt(self) -> Path:
        return self.run_root / "render_receipt.json"

    @property
    def renderer_log(self) -> Path:
        return self.run_root / "renderer.log"

    @property
    def network_guard_log(self) -> Path:
        return self.run_root / "network_guard.log"

    @property
    def network_audit(self) -> Path:
        return self.run_root / "network_audit.json"

    @property
    def runtime_preflight(self) -> Path:
        return self.run_root / "runtime_preflight.json"

    @property
    def runtime_postflight(self) -> Path:
        return self.run_root / "runtime_postflight.json"

    @property
    def resource_audit(self) -> Path:
        return self.run_root / "resource_audit.json"

    @property
    def process_audit(self) -> Path:
        return self.run_root / "process_audit.json"

    @property
    def sandbox_tmp(self) -> Path:
        return self.run_root / "sandbox_tmp"


def production_contract() -> Contract:
    return Contract(
        workspace=WORKSPACE,
        run_root=WORKSPACE / PRODUCTION_RUN_REL,
        allowlist=WORKSPACE / ALLOWLIST_REL,
        allowlist_sha256=ALLOWLIST_SHA256,
        source_key_roster_sha256=SOURCE_KEY_ROSTER_SHA256,
        violation_receipt=WORKSPACE / VIOLATION_REL,
        violation_sha256=VIOLATION_SHA256,
        launcher=WORKSPACE / LAUNCHER_REL,
        launcher_sha256=LAUNCHER_SHA256,
        renderer_binary=WORKSPACE / RENDERER_BINARY_REL,
        renderer_binary_sha256=RENDERER_BINARY_SHA256,
        surface=WORKSPACE / SURFACE_REL,
        surface_tree_sha256=SURFACE_TREE_SHA256,
        guard_so=WORKSPACE / GUARD_REL,
        guard_sha256=GUARD_SHA256,
        runtime_manifest=WORKSPACE / RUNTIME_MANIFEST_REL,
        runtime_manifest_sha256=RUNTIME_MANIFEST_SHA256,
        runtime_validator=WORKSPACE / RUNTIME_VALIDATOR_REL,
        runtime_validator_sha256=RUNTIME_VALIDATOR_SHA256,
        runtime_bundle_manifest=WORKSPACE / RUNTIME_BUNDLE_MANIFEST_REL,
        runtime_bundle_manifest_sha256=RUNTIME_BUNDLE_MANIFEST_SHA256,
        runtime_appdir_tree_sha256=RUNTIME_APPDIR_TREE_SHA256,
        runtime_appdir_entry_count=RUNTIME_APPDIR_ENTRY_COUNT,
        runtime_external_entry_count=RUNTIME_EXTERNAL_ENTRY_COUNT,
        v8_quiescence_receipt=WORKSPACE / V8_QUIESCENCE_REL,
        v8_quiescence_sha256=V8_QUIESCENCE_SHA256,
        bwrap=Path(BWRAP_PATH),
        bwrap_sha256=BWRAP_SHA256,
        source_prefix=SOURCE_PREFIX,
        source_chunk_count=485,
        source_chunk_bytes=1_017_118_720,
        shape_zyx=(31, 1880, 2380),
        chunks_zyx=(31, 128, 128),
        output_chunk_count=285,
        output_chunk_bytes_each=507_904,
        output_chunk_bytes_total=144_752_640,
        logical_voxels=138_706_400,
    )


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, ok: bool, code: str, detail: Any) -> bool:
        self.rows.append({"code": code, "pass": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def fatal(self) -> list[str]:
        return [row["code"] for row in self.rows if not row["pass"]]


def canonical_json_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        stat.S_IMODE(value.st_mode),
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def file_hashes(path: Path) -> tuple[str, str]:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"not a regular file: {path}")
        while True:
            block = os.read(fd, 1024 * 1024)
            if not block:
                break
            sha.update(block)
            md5.update(block)
        after = os.fstat(fd)
        if stable_stat_identity(before) != stable_stat_identity(after):
            raise RuntimeError(f"file identity changed while hashing: {path}")
    finally:
        os.close(fd)
    return sha.hexdigest(), md5.hexdigest()


def sha256_file(path: Path) -> str:
    return file_hashes(path)[0]


def fsync_directory(path: Path) -> None:
    """Durably seal a directory entry without following a symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exclusive_write_report(
    path: Path,
    payload: bytes,
    workspace: Path = WORKSPACE,
    *,
    _test_after_parent_open: Callable[[], None] | None = None,
) -> str:
    """Create once via a bound parent FD; fail closed on swaps or aliases."""
    parent = path.parent
    if not within(parent, workspace):
        raise ValueError("report parent must be inside the workspace")
    if has_symlink_component(parent, workspace):
        raise ValueError("report parent contains a symlink component")
    if path.name in {"", ".", ".."} or "/" in path.name:
        raise ValueError("report leaf name is invalid")
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        parent_stat = os.fstat(parent_fd)
        path_stat = parent.lstat()
        if not stat.S_ISDIR(parent_stat.st_mode) or stat.S_ISLNK(path_stat.st_mode):
            raise ValueError("report parent is not a plain directory")
        if (parent_stat.st_dev, parent_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
            raise ValueError("report parent identity changed before creation")
        if _test_after_parent_open is not None:
            _test_after_parent_open()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
        fd = os.open(path.name, flags, 0o444, dir_fd=parent_fd)
        try:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short report write")
                view = view[written:]
            os.fchmod(fd, 0o444)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(parent_fd)
        result = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISREG(result.st_mode):
            raise RuntimeError("report final entry is not a regular file")
        if result.st_nlink != 1 or stat.S_IMODE(result.st_mode) != 0o444:
            raise RuntimeError("report link count or mode mismatch")
        if result.st_size != len(payload):
            raise RuntimeError("report byte count mismatch")
        verify_fd = os.open(path.name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            digest = hashlib.sha256()
            while True:
                block = os.read(verify_fd, 1024 * 1024)
                if not block:
                    break
                digest.update(block)
            verify_stat = os.fstat(verify_fd)
        finally:
            os.close(verify_fd)
        expected = hashlib.sha256(payload).hexdigest()
        if digest.hexdigest() != expected or (verify_stat.st_dev, verify_stat.st_ino) != (result.st_dev, result.st_ino):
            raise RuntimeError("report post-write identity or SHA-256 mismatch")
        try:
            final_parent = parent.lstat()
        except FileNotFoundError as error:
            raise RuntimeError("report parent path disappeared") from error
        if stat.S_ISLNK(final_parent.st_mode) or (final_parent.st_dev, final_parent.st_ino) != (parent_stat.st_dev, parent_stat.st_ino):
            raise RuntimeError("report parent path identity changed during creation")
        return expected
    finally:
        os.close(parent_fd)


def read_bound_bytes(path: Path, max_bytes: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"not a regular file: {path}")
        if before.st_size > max_bytes:
            raise ValueError(f"file too large: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(fd, min(1024 * 1024, max_bytes + 1 - total))
            if not block:
                break
            chunks.append(block)
            total += len(block)
            if total > max_bytes:
                raise ValueError(f"file too large: {path}")
        after = os.fstat(fd)
        if stable_stat_identity(before) != stable_stat_identity(after) or total != before.st_size:
            raise RuntimeError(f"file identity changed while reading: {path}")
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_json(path: Path, max_bytes: int = 64 * 1024 * 1024) -> dict[str, Any]:
    value = json.loads(read_bound_bytes(path, max_bytes).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return value


def read_text_bound(path: Path, max_bytes: int = 64 * 1024 * 1024, *, errors: str = "strict") -> str:
    return read_bound_bytes(path, max_bytes).decode("utf-8", errors=errors)


def rel(path: Path, workspace: Path) -> str:
    return path.relative_to(workspace).as_posix()


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
        return True
    except (FileNotFoundError, RuntimeError, ValueError):
        return False


def has_symlink_component(path: Path, stop: Path) -> bool:
    try:
        path.relative_to(stop)
    except ValueError:
        return True
    current = path
    while True:
        try:
            if stat.S_ISLNK(current.lstat().st_mode):
                return True
        except FileNotFoundError:
            pass
        if current == stop:
            return False
        if current == current.parent:
            return True
        current = current.parent


def regular_frozen(path: Path, checks: Checks, code: str) -> bool:
    try:
        st = path.lstat()
    except FileNotFoundError:
        checks.add(False, f"{code}_EXISTS", str(path))
        return False
    ok = True
    ok &= checks.add(stat.S_ISREG(st.st_mode), f"{code}_REGULAR", stat.filemode(st.st_mode))
    ok &= checks.add(not stat.S_ISLNK(st.st_mode), f"{code}_NO_SYMLINK", str(path))
    ok &= checks.add(st.st_nlink == 1, f"{code}_LINK_COUNT_ONE", st.st_nlink)
    ok &= checks.add((st.st_mode & 0o222) == 0, f"{code}_READ_ONLY", oct(st.st_mode & 0o777))
    return bool(ok)


def regular_trusted(path: Path, checks: Checks, code: str) -> bool:
    """Validate an externally pinned executable/input at the instant of use.

    V2 normally uses regular_frozen(). This helper remains only for synthetic
    compatibility and must not be used for the production renderer closure.
    """
    try:
        st = path.lstat()
    except FileNotFoundError:
        checks.add(False, f"{code}_EXISTS", str(path))
        return False
    ok = True
    ok &= checks.add(stat.S_ISREG(st.st_mode), f"{code}_REGULAR", stat.filemode(st.st_mode))
    ok &= checks.add(not stat.S_ISLNK(st.st_mode), f"{code}_NO_SYMLINK", str(path))
    ok &= checks.add(st.st_nlink == 1, f"{code}_LINK_COUNT_ONE", st.st_nlink)
    ok &= checks.add((st.st_mode & 0o022) == 0, f"{code}_NO_GROUP_WORLD_WRITE", oct(st.st_mode & 0o777))
    ok &= checks.add(not os.access(path, os.W_OK), f"{code}_CURRENT_USER_CANNOT_WRITE", str(path))
    return bool(ok)


def directory_frozen(path: Path, checks: Checks, code: str) -> bool:
    try:
        st = path.lstat()
    except FileNotFoundError:
        checks.add(False, f"{code}_EXISTS", str(path))
        return False
    ok = True
    ok &= checks.add(stat.S_ISDIR(st.st_mode), f"{code}_DIRECTORY", stat.filemode(st.st_mode))
    ok &= checks.add(not stat.S_ISLNK(st.st_mode), f"{code}_NO_SYMLINK", str(path))
    ok &= checks.add((st.st_mode & 0o222) == 0, f"{code}_READ_ONLY", oct(st.st_mode & 0o777))
    return bool(ok)


def walk_tree(root: Path, *, require_readonly: bool = True) -> tuple[dict[str, os.stat_result], list[str]]:
    files: dict[str, os.stat_result] = {}
    bad_nodes: list[str] = []
    if not root.is_dir() or root.is_symlink():
        return files, ["<root-not-real-directory>"]
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        base = Path(current)
        kept: list[str] = []
        for name in dirs:
            path = base / name
            st = path.lstat()
            item = path.relative_to(root).as_posix()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                bad_nodes.append(item)
            else:
                forbidden_write = 0o222 if require_readonly else 0o022
                if st.st_mode & forbidden_write:
                    bad_nodes.append(f"{item}:writable-directory")
                kept.append(name)
        dirs[:] = kept
        for name in names:
            path = base / name
            st = path.lstat()
            item = path.relative_to(root).as_posix()
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                bad_nodes.append(item)
                continue
            if st.st_nlink != 1:
                bad_nodes.append(f"{item}:nlink={st.st_nlink}")
            forbidden_write = 0o222 if require_readonly else 0o022
            if st.st_mode & forbidden_write:
                bad_nodes.append(f"{item}:writable")
            files[item] = st
    return files, sorted(bad_nodes)


def opaque_tree_hash(root: Path, files: dict[str, os.stat_result], cache: dict[Path, tuple[str, str]]) -> str:
    rows: list[dict[str, Any]] = []
    for name in sorted(files):
        path = root / name
        hashes = cache.setdefault(path, file_hashes(path))
        st = files[name]
        rows.append({
            "path": name,
            "bytes": st.st_size,
            "sha256": hashes[0],
            "mode": stat.S_IMODE(st.st_mode),
            "nlink": st.st_nlink,
        })
    return canonical_json_sha(rows)


def legacy_content_tree_hash(root: Path, files: dict[str, os.stat_result], cache: dict[Path, tuple[str, str]]) -> str:
    """Reproduce the previously sealed crop-tree hash algorithm exactly."""
    digest = hashlib.sha256()
    for name in sorted(files):
        path = root / name
        sha = cache.setdefault(path, file_hashes(path))[0]
        digest.update(f"{sha}  {name}\n".encode("utf-8"))
    return digest.hexdigest()


def exact_keys(value: dict[str, Any], expected: set[str], checks: Checks, code: str) -> None:
    actual = set(value)
    checks.add(actual == expected, code, {"missing": sorted(expected - actual), "extra": sorted(actual - expected)})


def expected_output_paths(contract: Contract) -> set[str]:
    shape = contract.shape_zyx
    chunks = contract.chunks_zyx
    return {
        f"0/{z}/{y}/{x}"
        for z in range(math.ceil(shape[0] / chunks[0]))
        for y in range(math.ceil(shape[1] / chunks[1]))
        for x in range(math.ceil(shape[2] / chunks[2]))
    }


def render_contract_dict(contract: Contract) -> dict[str, Any]:
    return {
        "group_idx": 0,
        "scale": 1,
        "num_slices": contract.shape_zyx[0],
        "slice_step": 1.0,
        "normal_direction": "native (no --flip-normals)",
        "surface_interpolation": "bicubic",
        "volume_interpolation": "trilinear (renderer order=1 ordinary slice path)",
        "voxel_size": 9.362,
        "voxel_unit": "micrometer",
        "zarr_compressor": "none",
        "pyramid": 0,
        "shape_zyx": list(contract.shape_zyx),
        "chunks_zyx": list(contract.chunks_zyx),
        "dtype": "|u1",
        "compressor": None,
        "logical_voxels": contract.logical_voxels,
        "chunk_count": contract.output_chunk_count,
        "chunk_bytes_each": contract.output_chunk_bytes_each,
        "chunk_bytes_total": contract.output_chunk_bytes_total,
    }


def expected_renderer_command(contract: Contract) -> list[str]:
    return [
        str(contract.launcher),
        "vc_render_tifxyz",
        "--volume", rel(contract.source_store, contract.workspace),
        "--segmentation", rel(contract.surface, contract.workspace),
        "--scale", "1",
        "--group-idx", "0",
        "--num-slices", str(contract.shape_zyx[0]),
        "--slice-step", "1",
        "--surface-interpolation", "bicubic",
        "--voxel-size", "9.362",
        "--voxel-unit", "micrometer",
        "--zarr-output", rel(contract.output_store, contract.workspace),
        "--zarr-compressor", "none",
        "--pyramid", "0",
    ]


def expected_sandbox_command(contract: Contract) -> list[str]:
    """Exact mount-minimized bwrap command; network denial remains layered."""
    return [
        str(contract.bwrap),
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--clearenv",
        "--ro-bind", "/", "/",
        "--bind", str(contract.run_root / "output"), str(contract.run_root / "output"),
        "--bind", str(contract.network_guard_log), str(contract.network_guard_log),
        "--bind", str(contract.sandbox_tmp), "/tmp",
        "--proc", "/proc",
        "--dev", "/dev",
        "--chdir", str(contract.workspace),
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "XDG_CACHE_HOME", "/tmp/xdg",
        "--setenv", "LD_PRELOAD", str(contract.guard_so),
        "--setenv", "SAVAGE_NET_GUARD_LOG", str(contract.network_guard_log),
        "--",
        *expected_renderer_command(contract),
    ]


def final_file_identity(path: Path, workspace: Path) -> dict[str, Any]:
    st = path.lstat()
    return {
        "path": rel(path, workspace),
        "dev": st.st_dev,
        "ino": st.st_ino,
        "nlink": st.st_nlink,
        "mode": f"{stat.S_IMODE(st.st_mode):04o}",
        "size": st.st_size,
        "sha256": sha256_file(path),
        "exclusive_create": True,
        "identity_unchanged": True,
    }


PREFETCH_KEYS = {
    "schema", "completed", "fresh", "resume", "visual_inspection", "ink_inference",
    "target_bodies_decoded", "target_pixels_viewed", "allowlist_sha256",
    "source_key_roster_sha256", "source_store_path", "source_chunk_count",
    "source_chunk_bytes", "source_metadata_count", "objects", "metadata",
    "source_tree_sha256", "started_utc", "completed_utc",
}

NETWORK_KEYS = {
    "schema", "guard_enforced", "guard_so_path", "guard_so_sha256",
    "guard_log_path", "guard_log_sha256", "renderer_pid", "loaded_pids",
    "denied_inet_attempts", "successful_inet_connections", "network_namespace",
    "environment_ld_preload", "started_utc", "completed_utc",
}

RENDER_KEYS = {
    "schema", "completed", "exit_code", "fresh_output", "resume",
    "visual_inspection", "ink_inference", "target_pixels_viewed", "run_root",
    "source_store_path", "output_zarr_path", "allowlist_sha256",
    "source_key_roster_sha256", "violation_receipt_sha256", "source_tree_sha256",
    "output_tree_sha256", "renderer_launcher_path", "renderer_launcher_sha256",
    "renderer_binary_path", "renderer_binary_sha256", "surface_path",
    "surface_tree_sha256", "network_guard_so_path", "network_guard_so_sha256",
    "renderer_command", "renderer_log_path", "renderer_log_sha256",
    "network_audit_path", "network_audit_sha256", "render_contract",
    "bwrap_path", "bwrap_sha256", "sandbox_command",
    "sandbox_tmp_path", "sandbox_tmp_empty",
    "runtime_dependency_manifest_path", "runtime_dependency_manifest_sha256",
    "runtime_validator_path", "runtime_validator_sha256",
    "runtime_bundle_manifest_path", "runtime_bundle_manifest_sha256",
    "runtime_appdir_tree_sha256", "runtime_preflight_path", "runtime_preflight_sha256",
    "runtime_postflight_path", "runtime_postflight_sha256",
    "resource_audit_path", "resource_audit_sha256",
    "process_audit_path", "process_audit_sha256",
    "renderer_log_identity", "network_guard_log_identity",
    "started_utc", "completed_utc",
}

RUNTIME_REPORT_KEYS = {
    "schema", "passed", "decision", "manifest_sha256", "fatal_codes",
    "fatal_count", "appdir_entry_count", "appdir_tree_sha256",
    "external_runtime_count", "target_data_boundary",
}

RESOURCE_KEYS = {
    "schema", "passed", "v8_receipt_path", "v8_receipt_sha256",
    "v8_receipt_dev", "v8_receipt_ino", "v8_receipt_size", "v8_receipt_mode",
    "v8_receipt_fd_held_through_prelaunch", "v8_resume_authorized", "samples",
}

RESOURCE_SAMPLE_KEYS = {
    "phase", "timestamp_utc", "mem_available_bytes", "minimum_mem_available_bytes",
    "load_1m", "maximum_load_1m", "online_cpus", "v8_matching_processes",
    "v8_open_handles", "disk_free_bytes", "minimum_disk_free_bytes", "passed",
}

PROCESS_KEYS = {
    "schema", "passed", "bwrap_pid", "bwrap_pgid", "renderer_pids",
    "observed_renderer_host_pids", "descendant_pids_after_wait",
    "start_new_session", "timeout_seconds", "timeout_occurred", "exit_code",
    "kill_signal_on_failure", "kill_attempted", "group_members_after_wait",
    "output_open_handles_after_wait", "completed_utc",
}

LOG_IDENTITY_KEYS = {
    "path", "dev", "ino", "nlink", "mode", "size", "sha256",
    "exclusive_create", "identity_unchanged",
}


def expected_runtime_report(contract: Contract) -> dict[str, Any]:
    return {
        "schema": "savage-pherc1203-renderer-runtime-dependency-validation/v1",
        "passed": True,
        "decision": "PASS_RUNTIME_IDENTITY_ONLY",
        "manifest_sha256": contract.runtime_manifest_sha256,
        "fatal_codes": [],
        "fatal_count": 0,
        "appdir_entry_count": contract.runtime_appdir_entry_count,
        "appdir_tree_sha256": contract.runtime_appdir_tree_sha256,
        "external_runtime_count": contract.runtime_external_entry_count,
        "target_data_boundary": {
            "target_chunk_bodies_read": 0,
            "target_pixels_decoded": 0,
            "target_pixels_viewed": 0,
            "renderer_runs": 0,
            "model_forward_passes": 0,
        },
    }

SOURCE_ROW_KEYS = {"key", "relative_path", "bytes", "etag", "md5", "sha256"}
METADATA_ROW_KEYS = {"relative_path", "bytes", "etag", "md5", "sha256"}


def validate_run(contract: Contract) -> dict[str, Any]:
    checks = Checks()
    cache: dict[Path, tuple[str, str]] = {}

    checks.add(within(contract.run_root, contract.workspace), "RUN_ROOT_WITHIN_WORKSPACE", str(contract.run_root))
    checks.add(not has_symlink_component(contract.run_root, contract.workspace), "RUN_ROOT_NO_SYMLINK_COMPONENT", str(contract.run_root))
    if contract.exact_production_path:
        checks.add(contract.run_root == contract.workspace / PRODUCTION_RUN_REL, "RUN_ROOT_EXACT_PRODUCTION_PATH", str(contract.run_root))

    trusted_ok: dict[str, bool] = {}
    for code, path, digest in (
        ("ALLOWLIST", contract.allowlist, contract.allowlist_sha256),
        ("VIOLATION_RECEIPT", contract.violation_receipt, contract.violation_sha256),
        ("RENDERER_LAUNCHER", contract.launcher, contract.launcher_sha256),
        ("RENDERER_BINARY", contract.renderer_binary, contract.renderer_binary_sha256),
        ("NETWORK_GUARD", contract.guard_so, contract.guard_sha256),
        ("RUNTIME_MANIFEST", contract.runtime_manifest, contract.runtime_manifest_sha256),
        ("RUNTIME_VALIDATOR", contract.runtime_validator, contract.runtime_validator_sha256),
        ("RUNTIME_BUNDLE_MANIFEST", contract.runtime_bundle_manifest, contract.runtime_bundle_manifest_sha256),
        ("V8_QUIESCENCE_RECEIPT", contract.v8_quiescence_receipt, contract.v8_quiescence_sha256),
    ):
        trusted_ok[code] = regular_frozen(path, checks, code)
        if trusted_ok[code]:
            actual_digest = sha256_file(path)
            checks.add(actual_digest == digest, f"{code}_HASH", actual_digest)

    trusted_ok["BWRAP"] = regular_trusted(contract.bwrap, checks, "BWRAP")
    if trusted_ok["BWRAP"]:
        actual_digest = sha256_file(contract.bwrap)
        checks.add(actual_digest == contract.bwrap_sha256, "BWRAP_HASH", actual_digest)

    # The surface is a directory tree, not a scalar image.  It is hashed only as
    # opaque coordinate files; no coordinate or CT values are parsed here.
    try:
        surface_st = contract.surface.lstat()
        checks.add(stat.S_ISDIR(surface_st.st_mode) and not stat.S_ISLNK(surface_st.st_mode), "SURFACE_TREE_DIRECTORY", stat.filemode(surface_st.st_mode))
        checks.add((surface_st.st_mode & 0o222) == 0, "SURFACE_TREE_READ_ONLY", oct(surface_st.st_mode & 0o777))
    except FileNotFoundError:
        checks.add(False, "SURFACE_TREE_EXISTS", str(contract.surface))
    if contract.surface.is_dir() and not contract.surface.is_symlink():
        surface_files, surface_bad = walk_tree(contract.surface, require_readonly=True)
        checks.add(not surface_bad, "SURFACE_TREE_SAFE_NODES", surface_bad[:20])
        if not surface_bad:
            surface_hash = legacy_content_tree_hash(contract.surface, surface_files, cache)
            checks.add(surface_hash == contract.surface_tree_sha256, "SURFACE_TREE_HASH", surface_hash)

    if not contract.run_root.is_dir():
        checks.add(False, "RUN_ROOT_EXISTS", str(contract.run_root))
        return build_report(contract, checks, None, None)

    directory_frozen(contract.run_root, checks, "RUN_ROOT")
    expected_top = {
        "source_volume.zarr", "output", "prefetch_receipt.json", "render_receipt.json",
        "renderer.log", "network_guard.log", "network_audit.json",
        "runtime_preflight.json", "runtime_postflight.json", "resource_audit.json",
        "process_audit.json", "sandbox_tmp",
    }
    actual_top = {p.name for p in contract.run_root.iterdir()}
    checks.add(actual_top == expected_top, "RUN_ROOT_EXACT_ROSTER", {"missing": sorted(expected_top - actual_top), "extra": sorted(actual_top - expected_top)})

    run_file_ok: dict[str, bool] = {}
    for code, path in (
        ("PREFETCH_RECEIPT", contract.prefetch_receipt),
        ("RENDER_RECEIPT", contract.render_receipt),
        ("RENDERER_LOG", contract.renderer_log),
        ("NETWORK_GUARD_LOG", contract.network_guard_log),
        ("NETWORK_AUDIT", contract.network_audit),
        ("RUNTIME_PREFLIGHT", contract.runtime_preflight),
        ("RUNTIME_POSTFLIGHT", contract.runtime_postflight),
        ("RESOURCE_AUDIT", contract.resource_audit),
        ("PROCESS_AUDIT", contract.process_audit),
    ):
        run_file_ok[code] = regular_frozen(path, checks, code)
    initial_run_hashes = {
        code: sha256_file(path)
        for code, path in (
            ("PREFETCH_RECEIPT", contract.prefetch_receipt),
            ("RENDER_RECEIPT", contract.render_receipt),
            ("RENDERER_LOG", contract.renderer_log),
            ("NETWORK_GUARD_LOG", contract.network_guard_log),
            ("NETWORK_AUDIT", contract.network_audit),
            ("RUNTIME_PREFLIGHT", contract.runtime_preflight),
            ("RUNTIME_POSTFLIGHT", contract.runtime_postflight),
            ("RESOURCE_AUDIT", contract.resource_audit),
            ("PROCESS_AUDIT", contract.process_audit),
        )
        if run_file_ok.get(code)
    }

    directory_frozen(contract.source_store, checks, "SOURCE_STORE")
    directory_frozen(contract.run_root / "output", checks, "OUTPUT_PARENT")
    directory_frozen(contract.output_store, checks, "OUTPUT_STORE")
    directory_frozen(contract.sandbox_tmp, checks, "SANDBOX_TMP")
    if contract.sandbox_tmp.is_dir() and not contract.sandbox_tmp.is_symlink():
        entries = sorted(p.name for p in contract.sandbox_tmp.iterdir())
        checks.add(not entries, "SANDBOX_TMP_EMPTY", entries[:20])

    allowlist: dict[str, Any] = {}
    prefetch: dict[str, Any] = {}
    render: dict[str, Any] = {}
    network: dict[str, Any] = {}
    runtime_preflight: dict[str, Any] = {}
    runtime_postflight: dict[str, Any] = {}
    resource: dict[str, Any] = {}
    process: dict[str, Any] = {}
    try:
        if not trusted_ok.get("ALLOWLIST"):
            raise ValueError("allowlist failed regular trusted-file checks")
        allowlist = load_json(contract.allowlist)
    except Exception as exc:  # fail closed and preserve a machine-readable report
        checks.add(False, "ALLOWLIST_JSON", repr(exc))
    try:
        if not run_file_ok.get("PREFETCH_RECEIPT"):
            raise ValueError("prefetch receipt failed frozen regular-file checks")
        prefetch = load_json(contract.prefetch_receipt)
    except Exception as exc:
        checks.add(False, "PREFETCH_RECEIPT_JSON", repr(exc))
    try:
        if not run_file_ok.get("RENDER_RECEIPT"):
            raise ValueError("render receipt failed frozen regular-file checks")
        render = load_json(contract.render_receipt)
    except Exception as exc:
        checks.add(False, "RENDER_RECEIPT_JSON", repr(exc))
    try:
        if not run_file_ok.get("NETWORK_AUDIT"):
            raise ValueError("network audit failed frozen regular-file checks")
        network = load_json(contract.network_audit)
    except Exception as exc:
        checks.add(False, "NETWORK_AUDIT_JSON", repr(exc))
    for code, key, path in (
        ("RUNTIME_PREFLIGHT_JSON", "RUNTIME_PREFLIGHT", contract.runtime_preflight),
        ("RUNTIME_POSTFLIGHT_JSON", "RUNTIME_POSTFLIGHT", contract.runtime_postflight),
        ("RESOURCE_AUDIT_JSON", "RESOURCE_AUDIT", contract.resource_audit),
        ("PROCESS_AUDIT_JSON", "PROCESS_AUDIT", contract.process_audit),
    ):
        try:
            if not run_file_ok.get(key):
                raise ValueError(f"{key.lower()} failed frozen regular-file checks")
            loaded = load_json(path)
            if key == "RUNTIME_PREFLIGHT":
                runtime_preflight = loaded
            elif key == "RUNTIME_POSTFLIGHT":
                runtime_postflight = loaded
            elif key == "RESOURCE_AUDIT":
                resource = loaded
            else:
                process = loaded
        except Exception as exc:
            checks.add(False, code, repr(exc))

    exact_keys(prefetch, PREFETCH_KEYS, checks, "PREFETCH_RECEIPT_EXACT_KEYS")
    exact_keys(render, RENDER_KEYS, checks, "RENDER_RECEIPT_EXACT_KEYS")
    exact_keys(network, NETWORK_KEYS, checks, "NETWORK_AUDIT_EXACT_KEYS")
    exact_keys(runtime_preflight, RUNTIME_REPORT_KEYS, checks, "RUNTIME_PREFLIGHT_EXACT_KEYS")
    exact_keys(runtime_postflight, RUNTIME_REPORT_KEYS, checks, "RUNTIME_POSTFLIGHT_EXACT_KEYS")
    exact_keys(resource, RESOURCE_KEYS, checks, "RESOURCE_AUDIT_EXACT_KEYS")
    exact_keys(process, PROCESS_KEYS, checks, "PROCESS_AUDIT_EXACT_KEYS")

    expected_runtime = expected_runtime_report(contract)
    checks.add(runtime_preflight == expected_runtime, "RUNTIME_PREFLIGHT_EXACT_PASS_REPORT", runtime_preflight)
    checks.add(runtime_postflight == expected_runtime, "RUNTIME_POSTFLIGHT_EXACT_PASS_REPORT", runtime_postflight)
    checks.add(runtime_preflight == runtime_postflight, "RUNTIME_PRE_POST_BYTE_SEMANTICS_IDENTICAL", runtime_preflight == runtime_postflight)

    runtime_bundle: dict[str, Any] = {}
    try:
        if not trusted_ok.get("RUNTIME_BUNDLE_MANIFEST"):
            raise ValueError("runtime bundle manifest failed trusted-file checks")
        runtime_bundle = load_json(contract.runtime_bundle_manifest)
    except Exception as exc:
        checks.add(False, "RUNTIME_BUNDLE_MANIFEST_JSON", repr(exc))
    bundle_runtime = runtime_bundle.get("runtime_manifest", {}) if isinstance(runtime_bundle, dict) else {}
    checks.add(runtime_bundle.get("schema") == "savage-pherc1203-renderer-runtime-bundle-manifest/v1", "RUNTIME_BUNDLE_SCHEMA", runtime_bundle.get("schema"))
    checks.add(runtime_bundle.get("status") == "FROZEN_READY_FOR_POLICY_AND_EXECUTOR_BINDING", "RUNTIME_BUNDLE_STATUS", runtime_bundle.get("status"))
    checks.add(bundle_runtime.get("path") == rel(contract.runtime_manifest, contract.workspace), "RUNTIME_BUNDLE_MANIFEST_PATH", bundle_runtime.get("path"))
    checks.add(bundle_runtime.get("sha256") == contract.runtime_manifest_sha256, "RUNTIME_BUNDLE_MANIFEST_HASH", bundle_runtime.get("sha256"))
    checks.add(bundle_runtime.get("appdir_entry_count") == contract.runtime_appdir_entry_count, "RUNTIME_BUNDLE_APPDIR_COUNT", bundle_runtime.get("appdir_entry_count"))
    checks.add(bundle_runtime.get("appdir_tree_sha256") == contract.runtime_appdir_tree_sha256, "RUNTIME_BUNDLE_TREE_HASH", bundle_runtime.get("appdir_tree_sha256"))
    checks.add(bundle_runtime.get("external_runtime_entry_count") == contract.runtime_external_entry_count, "RUNTIME_BUNDLE_EXTERNAL_COUNT", bundle_runtime.get("external_runtime_entry_count"))
    checks.add(bundle_runtime.get("bwrap_sha256") == contract.bwrap_sha256, "RUNTIME_BUNDLE_BWRAP_HASH", bundle_runtime.get("bwrap_sha256"))

    v8_receipt: dict[str, Any] = {}
    try:
        if not trusted_ok.get("V8_QUIESCENCE_RECEIPT"):
            raise ValueError("v8 quiescence receipt failed trusted-file checks")
        v8_receipt = load_json(contract.v8_quiescence_receipt)
    except Exception as exc:
        checks.add(False, "V8_QUIESCENCE_RECEIPT_JSON", repr(exc))
    checks.add(v8_receipt.get("schema") == "savage-v8in-pherc0841-resource-quiescence/1", "V8_QUIESCENCE_SCHEMA", v8_receipt.get("schema"))
    checks.add(v8_receipt.get("status") == "PAUSED_DURABLE_CHECKPOINT_NO_ACTIVE_WORKER", "V8_QUIESCENCE_STATUS", v8_receipt.get("status"))
    controller = v8_receipt.get("controller_session", {}) if isinstance(v8_receipt, dict) else {}
    checks.add(controller.get("controller_active") is False and controller.get("worker_subprocess_active") is False and controller.get("model_process_active") is False, "V8_QUIESCENCE_NO_ACTIVE_WORKER", controller)
    checkpoint = v8_receipt.get("checkpoint", {}) if isinstance(v8_receipt, dict) else {}
    checks.add(checkpoint.get("completed_validated_pairs") == 89 and checkpoint.get("orphan_pairs") == 0 and checkpoint.get("temporary_or_preview_files") == 0 and checkpoint.get("unexpected_files") == 0, "V8_QUIESCENCE_CHECKPOINT_89_CLEAN", checkpoint)
    resume_policy = v8_receipt.get("resume_policy", {}) if isinstance(v8_receipt, dict) else {}
    checks.add(resume_policy.get("resume_authorized_now") is False, "V8_QUIESCENCE_RESUME_FORBIDDEN", resume_policy)
    target_access = v8_receipt.get("target_access", {}) if isinstance(v8_receipt, dict) else {}
    checks.add(target_access == {"attempted": False, "bytes_read": 0, "rendered": False, "inference_run": False}, "V8_QUIESCENCE_TARGET_NEUTRAL", target_access)

    if contract.live_runtime_recheck:
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(contract.runtime_validator),
                    "--manifest", str(contract.runtime_manifest),
                    "--trusted-manifest-sha256", contract.runtime_manifest_sha256,
                    "--workspace-root", str(contract.workspace),
                ],
                cwd=contract.workspace,
                env={
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C.UTF-8",
                    "LC_ALL": "C.UTF-8",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=180,
                check=False,
            )
            checks.add(completed.returncode == 0, "LIVE_RUNTIME_RECHECK_EXIT_ZERO", completed.returncode)
            checks.add(completed.stderr == b"", "LIVE_RUNTIME_RECHECK_STDERR_EMPTY", completed.stderr.decode("utf-8", errors="replace")[:1000])
            live_runtime = json.loads(completed.stdout.decode("utf-8"))
            checks.add(live_runtime == expected_runtime, "LIVE_RUNTIME_RECHECK_EXACT_PASS", live_runtime)
        except Exception as exc:
            checks.add(False, "LIVE_RUNTIME_RECHECK_EXECUTION", repr(exc))

    checks.add(resource.get("schema") == "savage-pherc1203-render-resource-audit/v1", "RESOURCE_AUDIT_SCHEMA", resource.get("schema"))
    checks.add(resource.get("passed") is True, "RESOURCE_AUDIT_PASSED", resource.get("passed"))
    checks.add(resource.get("v8_receipt_path") == rel(contract.v8_quiescence_receipt, contract.workspace), "RESOURCE_V8_PATH", resource.get("v8_receipt_path"))
    checks.add(resource.get("v8_receipt_sha256") == contract.v8_quiescence_sha256, "RESOURCE_V8_HASH", resource.get("v8_receipt_sha256"))
    try:
        v8_stat = contract.v8_quiescence_receipt.lstat()
        checks.add(resource.get("v8_receipt_dev") == v8_stat.st_dev, "RESOURCE_V8_DEV", resource.get("v8_receipt_dev"))
        checks.add(resource.get("v8_receipt_ino") == v8_stat.st_ino, "RESOURCE_V8_INO", resource.get("v8_receipt_ino"))
        checks.add(resource.get("v8_receipt_size") == v8_stat.st_size, "RESOURCE_V8_SIZE", resource.get("v8_receipt_size"))
        checks.add(resource.get("v8_receipt_mode") == f"{stat.S_IMODE(v8_stat.st_mode):04o}", "RESOURCE_V8_MODE", resource.get("v8_receipt_mode"))
    except FileNotFoundError as exc:
        checks.add(False, "RESOURCE_V8_STAT", repr(exc))
    checks.add(resource.get("v8_receipt_fd_held_through_prelaunch") is True, "RESOURCE_V8_FD_HELD", resource.get("v8_receipt_fd_held_through_prelaunch"))
    checks.add(resource.get("v8_resume_authorized") is False, "RESOURCE_V8_RESUME_FALSE", resource.get("v8_resume_authorized"))
    samples = resource.get("samples")
    checks.add(isinstance(samples, list) and len(samples) == 3, "RESOURCE_EXACT_THREE_SAMPLES", samples)
    if isinstance(samples, list):
        expected_phases = ["precreate", "pre_renderer", "post_renderer"]
        disk_thresholds = {
            "precreate": 3_758_096_384,
            "pre_renderer": 1_755_365_376,
            "post_renderer": 1_610_612_736,
        }
        checks.add([row.get("phase") for row in samples if isinstance(row, dict)] == expected_phases, "RESOURCE_SAMPLE_PHASE_ORDER", samples)
        for index, row in enumerate(samples):
            if not isinstance(row, dict):
                checks.add(False, f"RESOURCE_SAMPLE_{index}_OBJECT", row)
                continue
            exact_keys(row, RESOURCE_SAMPLE_KEYS, checks, f"RESOURCE_SAMPLE_{index}_EXACT_KEYS")
            checks.add(isinstance(row.get("timestamp_utc"), str) and bool(row.get("timestamp_utc")), f"RESOURCE_SAMPLE_{index}_TIMESTAMP", row.get("timestamp_utc"))
            checks.add(row.get("minimum_mem_available_bytes") == 4_294_967_296, f"RESOURCE_SAMPLE_{index}_MEM_THRESHOLD", row.get("minimum_mem_available_bytes"))
            checks.add(isinstance(row.get("mem_available_bytes"), int) and row.get("mem_available_bytes", 0) >= 4_294_967_296, f"RESOURCE_SAMPLE_{index}_MEM_PASS", row.get("mem_available_bytes"))
            checks.add(row.get("maximum_load_1m") == 9.0, f"RESOURCE_SAMPLE_{index}_LOAD_THRESHOLD", row.get("maximum_load_1m"))
            checks.add(isinstance(row.get("load_1m"), (int, float)) and row.get("load_1m", 10.0) <= 9.0, f"RESOURCE_SAMPLE_{index}_LOAD_PASS", row.get("load_1m"))
            checks.add(isinstance(row.get("online_cpus"), int) and row.get("online_cpus", 0) > 0, f"RESOURCE_SAMPLE_{index}_CPU_COUNT", row.get("online_cpus"))
            checks.add(row.get("v8_matching_processes") == [], f"RESOURCE_SAMPLE_{index}_NO_V8_PROCESS", row.get("v8_matching_processes"))
            checks.add(row.get("v8_open_handles") == [], f"RESOURCE_SAMPLE_{index}_NO_V8_HANDLES", row.get("v8_open_handles"))
            expected_disk = disk_thresholds.get(row.get("phase"))
            checks.add(row.get("minimum_disk_free_bytes") == expected_disk, f"RESOURCE_SAMPLE_{index}_DISK_THRESHOLD", row.get("minimum_disk_free_bytes"))
            checks.add(isinstance(row.get("disk_free_bytes"), int) and isinstance(expected_disk, int) and row.get("disk_free_bytes", 0) >= expected_disk, f"RESOURCE_SAMPLE_{index}_DISK_PASS", row.get("disk_free_bytes"))
            checks.add(row.get("passed") is True, f"RESOURCE_SAMPLE_{index}_PASSED", row.get("passed"))

    checks.add(process.get("schema") == "savage-pherc1203-render-process-audit/v1", "PROCESS_AUDIT_SCHEMA", process.get("schema"))
    checks.add(process.get("passed") is True, "PROCESS_AUDIT_PASSED", process.get("passed"))
    bwrap_pid = process.get("bwrap_pid")
    renderer_pids = process.get("renderer_pids")
    checks.add(isinstance(bwrap_pid, int) and bwrap_pid > 0 and process.get("bwrap_pgid") == bwrap_pid, "PROCESS_BWRAP_OWN_GROUP", {"pid": bwrap_pid, "pgid": process.get("bwrap_pgid")})
    checks.add(isinstance(renderer_pids, list) and renderer_pids and len(renderer_pids) == len(set(renderer_pids)) and all(isinstance(pid, int) and pid > 0 for pid in renderer_pids), "PROCESS_RENDERER_PID_SET", renderer_pids)
    host_renderer_pids = process.get("observed_renderer_host_pids")
    checks.add(isinstance(host_renderer_pids, list) and host_renderer_pids and len(host_renderer_pids) == len(set(host_renderer_pids)) and all(isinstance(pid, int) and pid > 0 for pid in host_renderer_pids), "PROCESS_RENDERER_HOST_PID_SET", host_renderer_pids)
    checks.add(process.get("start_new_session") is True, "PROCESS_NEW_SESSION", process.get("start_new_session"))
    checks.add(process.get("timeout_seconds") == 7200 and process.get("timeout_occurred") is False, "PROCESS_TIMEOUT_CONTRACT", {"seconds": process.get("timeout_seconds"), "occurred": process.get("timeout_occurred")})
    checks.add(process.get("exit_code") == 0, "PROCESS_EXIT_ZERO", process.get("exit_code"))
    checks.add(process.get("kill_signal_on_failure") == "SIGKILL" and process.get("kill_attempted") is False, "PROCESS_KILL_POLICY_UNUSED_ON_SUCCESS", {"signal": process.get("kill_signal_on_failure"), "attempted": process.get("kill_attempted")})
    checks.add(process.get("group_members_after_wait") == [], "PROCESS_GROUP_QUIESCENT", process.get("group_members_after_wait"))
    checks.add(process.get("descendant_pids_after_wait") == [], "PROCESS_DESCENDANTS_QUIESCENT", process.get("descendant_pids_after_wait"))
    checks.add(process.get("output_open_handles_after_wait") == [], "PROCESS_NO_OUTPUT_HANDLES", process.get("output_open_handles_after_wait"))

    checks.add(prefetch.get("schema") == "savage-pherc1203-prefetch-receipt/v1", "PREFETCH_SCHEMA", prefetch.get("schema"))
    for name in ("completed", "fresh"):
        checks.add(prefetch.get(name) is True, f"PREFETCH_{name.upper()}_TRUE", prefetch.get(name))
    for name in ("resume", "visual_inspection", "ink_inference", "target_bodies_decoded", "target_pixels_viewed"):
        checks.add(prefetch.get(name) is False, f"PREFETCH_{name.upper()}_FALSE", prefetch.get(name))
    checks.add(prefetch.get("allowlist_sha256") == contract.allowlist_sha256, "PREFETCH_BINDS_ALLOWLIST", prefetch.get("allowlist_sha256"))
    checks.add(prefetch.get("source_key_roster_sha256") == contract.source_key_roster_sha256, "PREFETCH_BINDS_SOURCE_ROSTER", prefetch.get("source_key_roster_sha256"))
    checks.add(prefetch.get("source_store_path") == rel(contract.source_store, contract.workspace), "PREFETCH_EXACT_SOURCE_PATH", prefetch.get("source_store_path"))
    checks.add(prefetch.get("source_chunk_count") == contract.source_chunk_count, "PREFETCH_SOURCE_COUNT", prefetch.get("source_chunk_count"))
    checks.add(prefetch.get("source_chunk_bytes") == contract.source_chunk_bytes, "PREFETCH_SOURCE_BYTES", prefetch.get("source_chunk_bytes"))
    checks.add(prefetch.get("source_metadata_count") == 4, "PREFETCH_METADATA_COUNT", prefetch.get("source_metadata_count"))

    official = allowlist.get("official_chunk_allowlist", {}) if isinstance(allowlist, dict) else {}
    objects = official.get("objects", []) if isinstance(official, dict) else []
    checks.add(allowlist.get("schema") == "savage-pherc1203-renderer-exact-chunk-allowlist/v2", "ALLOWLIST_SCHEMA", allowlist.get("schema"))
    checks.add(allowlist.get("status") == "ADMISSIBLE_TARGET_BLIND_PREFETCH_ROSTER", "ALLOWLIST_STATUS", allowlist.get("status"))
    checks.add(official.get("count") == contract.source_chunk_count, "ALLOWLIST_SOURCE_COUNT", official.get("count"))
    checks.add(official.get("keys_sha256_lf_terminated") == contract.source_key_roster_sha256, "ALLOWLIST_ROSTER_HASH", official.get("keys_sha256_lf_terminated"))
    checks.add(isinstance(objects, list) and len(objects) == contract.source_chunk_count, "ALLOWLIST_OBJECT_COUNT", len(objects) if isinstance(objects, list) else None)
    allow_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(objects, list):
        for row in objects:
            if isinstance(row, dict) and isinstance(row.get("key"), str):
                allow_by_key[row["key"]] = row
    keys = sorted(allow_by_key)
    roster_hash = hashlib.sha256("".join(f"{key}\n" for key in keys).encode("utf-8")).hexdigest()
    checks.add(len(allow_by_key) == contract.source_chunk_count, "ALLOWLIST_UNIQUE_KEYS", len(allow_by_key))
    checks.add(roster_hash == contract.source_key_roster_sha256, "ALLOWLIST_RECOMPUTED_ROSTER_HASH", roster_hash)
    checks.add(all(key.startswith(contract.source_prefix) for key in keys), "ALLOWLIST_EXACT_SOURCE_PREFIX", keys[:3])

    official_meta = allowlist.get("official_volume_metadata", []) if isinstance(allowlist, dict) else []
    meta_by_rel: dict[str, dict[str, Any]] = {}
    if isinstance(official_meta, list):
        for row in official_meta:
            if isinstance(row, dict) and isinstance(row.get("object"), str) and isinstance(row.get("official"), dict):
                meta_by_rel[row["object"]] = row["official"]
    checks.add(set(meta_by_rel) == {".zattrs", "metadata.json", "0/.zarray", ".zgroup"}, "ALLOWLIST_METADATA_ROSTER", sorted(meta_by_rel))

    source_files, source_bad = walk_tree(contract.source_store)
    checks.add(not source_bad, "SOURCE_TREE_SAFE_NODES", source_bad[:20])
    expected_source_chunks = {key[len(contract.source_prefix):] for key in keys if key.startswith(contract.source_prefix)}
    expected_source_files = expected_source_chunks | set(meta_by_rel)
    checks.add(set(source_files) == expected_source_files, "SOURCE_EXACT_FILE_ROSTER", {"missing": sorted(expected_source_files - set(source_files))[:20], "extra": sorted(set(source_files) - expected_source_files)[:20]})

    receipt_objects = prefetch.get("objects", [])
    receipt_by_key: dict[str, dict[str, Any]] = {}
    if isinstance(receipt_objects, list):
        for row in receipt_objects:
            if isinstance(row, dict):
                exact_keys(row, SOURCE_ROW_KEYS, checks, "PREFETCH_OBJECT_ROW_EXACT_KEYS")
                if isinstance(row.get("key"), str):
                    receipt_by_key[row["key"]] = row
    checks.add(len(receipt_by_key) == contract.source_chunk_count, "PREFETCH_OBJECT_UNIQUE_COUNT", len(receipt_by_key))
    checks.add(set(receipt_by_key) == set(allow_by_key), "PREFETCH_OBJECT_EXACT_KEYSET", {"missing": len(set(allow_by_key) - set(receipt_by_key)), "extra": len(set(receipt_by_key) - set(allow_by_key))})

    source_total = 0
    for key in sorted(set(allow_by_key) & set(receipt_by_key)):
        allow = allow_by_key[key]
        row = receipt_by_key[key]
        local_rel = key[len(contract.source_prefix):]
        path = contract.source_store / local_rel
        expected_etag = str(allow.get("etag", "")).strip('"').lower()
        checks.add(row.get("relative_path") == local_rel, "PREFETCH_OBJECT_RELATIVE_PATH", {"key": key, "path": row.get("relative_path")})
        checks.add(row.get("bytes") == allow.get("size") and isinstance(row.get("bytes"), int) and row.get("bytes", 0) > 0, "PREFETCH_OBJECT_SIZE_DECLARATION", {"key": key, "receipt": row.get("bytes"), "allow": allow.get("size")})
        checks.add(str(row.get("etag", "")).strip('"').lower() == expected_etag and bool(HEX32.fullmatch(expected_etag)), "PREFETCH_OBJECT_ETAG", {"key": key, "etag": row.get("etag")})
        if path.is_file() and local_rel in source_files:
            sha, md5 = cache.setdefault(path, file_hashes(path))
            source_total += path.stat().st_size
            checks.add(path.stat().st_size == row.get("bytes"), "SOURCE_OBJECT_LOCAL_SIZE", {"key": key, "bytes": path.stat().st_size})
            checks.add(sha == row.get("sha256") and bool(HEX64.fullmatch(str(row.get("sha256", "")))), "SOURCE_OBJECT_SHA256", {"key": key, "sha256": sha})
            checks.add(md5 == row.get("md5") == expected_etag, "SOURCE_OBJECT_MD5_ETAG", {"key": key, "md5": md5})
    checks.add(source_total == contract.source_chunk_bytes, "SOURCE_LOCAL_CHUNK_BYTES_TOTAL", source_total)

    receipt_meta = prefetch.get("metadata", [])
    receipt_meta_by_rel: dict[str, dict[str, Any]] = {}
    if isinstance(receipt_meta, list):
        for row in receipt_meta:
            if isinstance(row, dict):
                exact_keys(row, METADATA_ROW_KEYS, checks, "PREFETCH_METADATA_ROW_EXACT_KEYS")
                if isinstance(row.get("relative_path"), str):
                    receipt_meta_by_rel[row["relative_path"]] = row
    checks.add(set(receipt_meta_by_rel) == set(meta_by_rel), "PREFETCH_METADATA_EXACT_ROSTER", sorted(receipt_meta_by_rel))
    for local_rel in sorted(set(meta_by_rel) & set(receipt_meta_by_rel)):
        official_row = meta_by_rel[local_rel]
        row = receipt_meta_by_rel[local_rel]
        path = contract.source_store / local_rel
        expected_etag = str(official_row.get("etag", "")).strip('"').lower()
        checks.add(row.get("bytes") == official_row.get("size"), "SOURCE_METADATA_DECLARED_SIZE", {"path": local_rel, "bytes": row.get("bytes")})
        checks.add(str(row.get("etag", "")).strip('"').lower() == expected_etag and bool(HEX32.fullmatch(expected_etag)), "SOURCE_METADATA_ETAG", {"path": local_rel, "etag": row.get("etag")})
        if path.is_file() and local_rel in source_files:
            sha, md5 = cache.setdefault(path, file_hashes(path))
            checks.add(path.stat().st_size == row.get("bytes"), "SOURCE_METADATA_LOCAL_SIZE", {"path": local_rel, "bytes": path.stat().st_size})
            checks.add(sha == row.get("sha256") == official_row.get("sha256"), "SOURCE_METADATA_SHA256", {"path": local_rel, "sha256": sha})
            checks.add(md5 == row.get("md5") == expected_etag, "SOURCE_METADATA_MD5_ETAG", {"path": local_rel, "md5": md5})

    source_tree_hash = None
    if not source_bad and set(source_files) == expected_source_files:
        source_tree_hash = opaque_tree_hash(contract.source_store, source_files, cache)
        checks.add(prefetch.get("source_tree_sha256") == source_tree_hash, "PREFETCH_SOURCE_TREE_HASH", source_tree_hash)

    output_files, output_bad = walk_tree(contract.output_store)
    checks.add(not output_bad, "OUTPUT_TREE_SAFE_NODES", output_bad[:20])
    metadata_paths = {".zattrs", ".zgroup", "0/.zarray"}
    output_chunks = expected_output_paths(contract)
    checks.add(len(output_chunks) == contract.output_chunk_count, "CONTRACT_OUTPUT_CHUNK_COUNT", len(output_chunks))
    checks.add(set(output_files) == metadata_paths | output_chunks, "OUTPUT_EXACT_FILE_ROSTER", {"missing": sorted((metadata_paths | output_chunks) - set(output_files))[:20], "extra": sorted(set(output_files) - (metadata_paths | output_chunks))[:20]})
    chunk_total = 0
    bad_chunk_sizes: list[str] = []
    for name in sorted(output_chunks & set(output_files)):
        size = output_files[name].st_size
        chunk_total += size
        if size != contract.output_chunk_bytes_each:
            bad_chunk_sizes.append(f"{name}:{size}")
    checks.add(not bad_chunk_sizes, "OUTPUT_EXACT_PADDED_CHUNK_SIZES", bad_chunk_sizes[:20])
    checks.add(chunk_total == contract.output_chunk_bytes_total, "OUTPUT_PADDED_CHUNK_BYTES_TOTAL", chunk_total)
    checks.add(math.prod(contract.shape_zyx) == contract.logical_voxels, "OUTPUT_LOGICAL_VOXELS", math.prod(contract.shape_zyx))

    zarray: dict[str, Any] = {}
    zattrs: dict[str, Any] = {}
    zgroup: dict[str, Any] = {}
    try:
        zarray = load_json(contract.output_store / "0/.zarray")
        zattrs = load_json(contract.output_store / ".zattrs")
        zgroup = load_json(contract.output_store / ".zgroup")
    except Exception as exc:
        checks.add(False, "OUTPUT_METADATA_JSON", repr(exc))
    checks.add(zarray == {
        "chunks": list(contract.chunks_zyx), "compressor": None, "dimension_separator": "/",
        "dtype": "|u1", "fill_value": 0, "filters": None, "order": "C",
        "shape": list(contract.shape_zyx), "zarr_format": 2,
    }, "OUTPUT_ZARRAY_EXACT", zarray)
    checks.add(zgroup == {"zarr_format": 2}, "OUTPUT_ZGROUP_EXACT", zgroup)
    checks.add(zattrs.get("canvas_size") == [contract.shape_zyx[2], contract.shape_zyx[1]], "OUTPUT_ZATTRS_CANVAS", zattrs.get("canvas_size"))
    checks.add(zattrs.get("chunk_size") == list(contract.chunks_zyx), "OUTPUT_ZATTRS_CHUNKS", zattrs.get("chunk_size"))
    checks.add(zattrs.get("num_slices") == contract.shape_zyx[0], "OUTPUT_ZATTRS_NUM_SLICES", zattrs.get("num_slices"))
    checks.add(zattrs.get("slice_step") == 1.0, "OUTPUT_ZATTRS_SLICE_STEP", zattrs.get("slice_step"))
    checks.add(zattrs.get("source_group") == 0, "OUTPUT_ZATTRS_SOURCE_GROUP", zattrs.get("source_group"))
    checks.add(zattrs.get("source_zarr") == rel(contract.source_store, contract.workspace), "OUTPUT_ZATTRS_SOURCE_PATH", zattrs.get("source_zarr"))

    output_tree_hash = None
    if not output_bad and set(output_files) == metadata_paths | output_chunks:
        output_tree_hash = opaque_tree_hash(contract.output_store, output_files, cache)

    checks.add(network.get("schema") == "savage-render-network-audit/v1", "NETWORK_AUDIT_SCHEMA", network.get("schema"))
    checks.add(network.get("guard_enforced") is True, "NETWORK_GUARD_ENFORCED", network.get("guard_enforced"))
    checks.add(network.get("guard_so_path") == rel(contract.guard_so, contract.workspace), "NETWORK_GUARD_EXACT_PATH", network.get("guard_so_path"))
    checks.add(network.get("guard_so_sha256") == contract.guard_sha256, "NETWORK_GUARD_BOUND_HASH", network.get("guard_so_sha256"))
    checks.add(network.get("guard_log_path") == rel(contract.network_guard_log, contract.workspace), "NETWORK_LOG_EXACT_PATH", network.get("guard_log_path"))
    checks.add(network.get("environment_ld_preload") == str(contract.guard_so), "NETWORK_LD_PRELOAD_EXACT", network.get("environment_ld_preload"))
    checks.add(network.get("denied_inet_attempts") == 0, "NETWORK_ZERO_DENIED_ATTEMPTS", network.get("denied_inet_attempts"))
    checks.add(network.get("successful_inet_connections") == 0, "NETWORK_ZERO_SUCCESSFUL_CONNECTIONS", network.get("successful_inet_connections"))
    checks.add(network.get("network_namespace") is False, "NETWORK_NAMESPACE_EXACT_FALSE", network.get("network_namespace"))
    renderer_pid = network.get("renderer_pid")
    loaded_pids = network.get("loaded_pids")
    checks.add(isinstance(renderer_pid, int) and renderer_pid > 0, "NETWORK_RENDERER_PID", renderer_pid)
    checks.add(isinstance(loaded_pids, list) and loaded_pids and len(loaded_pids) == len(set(loaded_pids)) and all(isinstance(v, int) and v > 0 for v in loaded_pids), "NETWORK_LOADED_PIDS", loaded_pids)
    checks.add(isinstance(loaded_pids, list) and renderer_pid in loaded_pids, "NETWORK_RENDERER_GUARD_LOADED", {"renderer_pid": renderer_pid, "loaded_pids": loaded_pids})
    checks.add(isinstance(renderer_pids, list) and renderer_pid in renderer_pids, "NETWORK_RENDERER_PID_IS_AUDITED_RENDERER_CHILD", {"renderer_pid": renderer_pid, "renderer_pids": renderer_pids})
    if run_file_ok.get("NETWORK_GUARD_LOG"):
        guard_hash = sha256_file(contract.network_guard_log)
        checks.add(network.get("guard_log_sha256") == guard_hash, "NETWORK_GUARD_LOG_HASH", guard_hash)
        lines = [line for line in read_text_bound(contract.network_guard_log).splitlines() if line]
        matched = [GUARD_LINE.fullmatch(line) for line in lines]
        checks.add(bool(lines) and all(matched), "NETWORK_GUARD_LOG_ONLY_LOAD_MARKERS", lines[:20])
        logged_pids = sorted({int(match.group(1)) for match in matched if match is not None})
        checks.add(isinstance(loaded_pids, list) and sorted(loaded_pids) == logged_pids, "NETWORK_GUARD_LOG_PID_SET", logged_pids)

    checks.add(render.get("schema") == "savage-pherc1203-render-receipt/v2", "RENDER_SCHEMA", render.get("schema"))
    checks.add(render.get("completed") is True, "RENDER_COMPLETED", render.get("completed"))
    checks.add(render.get("exit_code") == 0, "RENDER_EXIT_ZERO", render.get("exit_code"))
    checks.add(render.get("fresh_output") is True, "RENDER_FRESH_OUTPUT", render.get("fresh_output"))
    for name in ("resume", "visual_inspection", "ink_inference", "target_pixels_viewed"):
        checks.add(render.get(name) is False, f"RENDER_{name.upper()}_FALSE", render.get(name))
    checks.add(render.get("run_root") == rel(contract.run_root, contract.workspace), "RENDER_EXACT_RUN_ROOT", render.get("run_root"))
    checks.add(render.get("source_store_path") == rel(contract.source_store, contract.workspace), "RENDER_EXACT_SOURCE_PATH", render.get("source_store_path"))
    checks.add(render.get("output_zarr_path") == rel(contract.output_store, contract.workspace), "RENDER_EXACT_OUTPUT_PATH", render.get("output_zarr_path"))
    checks.add(render.get("allowlist_sha256") == contract.allowlist_sha256, "RENDER_BINDS_ALLOWLIST", render.get("allowlist_sha256"))
    checks.add(render.get("source_key_roster_sha256") == contract.source_key_roster_sha256, "RENDER_BINDS_SOURCE_ROSTER", render.get("source_key_roster_sha256"))
    checks.add(render.get("violation_receipt_sha256") == contract.violation_sha256, "RENDER_BINDS_VIOLATION", render.get("violation_receipt_sha256"))
    checks.add(render.get("source_tree_sha256") == source_tree_hash == prefetch.get("source_tree_sha256"), "RENDER_BINDS_SOURCE_TREE", render.get("source_tree_sha256"))
    checks.add(render.get("output_tree_sha256") == output_tree_hash, "RENDER_BINDS_OUTPUT_TREE", output_tree_hash)
    checks.add(render.get("renderer_launcher_path") == rel(contract.launcher, contract.workspace), "RENDER_LAUNCHER_PATH", render.get("renderer_launcher_path"))
    checks.add(render.get("renderer_launcher_sha256") == contract.launcher_sha256, "RENDER_LAUNCHER_HASH", render.get("renderer_launcher_sha256"))
    checks.add(render.get("renderer_binary_path") == rel(contract.renderer_binary, contract.workspace), "RENDER_BINARY_PATH", render.get("renderer_binary_path"))
    checks.add(render.get("renderer_binary_sha256") == contract.renderer_binary_sha256, "RENDER_BINARY_HASH", render.get("renderer_binary_sha256"))
    checks.add(render.get("surface_path") == rel(contract.surface, contract.workspace), "RENDER_SURFACE_PATH", render.get("surface_path"))
    checks.add(render.get("surface_tree_sha256") == contract.surface_tree_sha256, "RENDER_SURFACE_HASH", render.get("surface_tree_sha256"))
    checks.add(render.get("network_guard_so_path") == rel(contract.guard_so, contract.workspace), "RENDER_NETWORK_GUARD_PATH", render.get("network_guard_so_path"))
    checks.add(render.get("network_guard_so_sha256") == contract.guard_sha256, "RENDER_NETWORK_GUARD_HASH", render.get("network_guard_so_sha256"))
    checks.add(render.get("renderer_command") == expected_renderer_command(contract), "RENDER_EXACT_COMMAND", render.get("renderer_command"))
    checks.add(render.get("bwrap_path") == str(contract.bwrap), "RENDER_BWRAP_PATH", render.get("bwrap_path"))
    checks.add(render.get("bwrap_sha256") == contract.bwrap_sha256, "RENDER_BWRAP_HASH", render.get("bwrap_sha256"))
    checks.add(render.get("sandbox_command") == expected_sandbox_command(contract), "RENDER_EXACT_SANDBOX_COMMAND", render.get("sandbox_command"))
    checks.add(render.get("sandbox_tmp_path") == rel(contract.sandbox_tmp, contract.workspace), "RENDER_SANDBOX_TMP_PATH", render.get("sandbox_tmp_path"))
    checks.add(render.get("sandbox_tmp_empty") is True, "RENDER_SANDBOX_TMP_EMPTY", render.get("sandbox_tmp_empty"))
    checks.add(render.get("runtime_dependency_manifest_path") == rel(contract.runtime_manifest, contract.workspace), "RENDER_RUNTIME_MANIFEST_PATH", render.get("runtime_dependency_manifest_path"))
    checks.add(render.get("runtime_dependency_manifest_sha256") == contract.runtime_manifest_sha256, "RENDER_RUNTIME_MANIFEST_HASH", render.get("runtime_dependency_manifest_sha256"))
    checks.add(render.get("runtime_validator_path") == rel(contract.runtime_validator, contract.workspace), "RENDER_RUNTIME_VALIDATOR_PATH", render.get("runtime_validator_path"))
    checks.add(render.get("runtime_validator_sha256") == contract.runtime_validator_sha256, "RENDER_RUNTIME_VALIDATOR_HASH", render.get("runtime_validator_sha256"))
    checks.add(render.get("runtime_bundle_manifest_path") == rel(contract.runtime_bundle_manifest, contract.workspace), "RENDER_RUNTIME_BUNDLE_PATH", render.get("runtime_bundle_manifest_path"))
    checks.add(render.get("runtime_bundle_manifest_sha256") == contract.runtime_bundle_manifest_sha256, "RENDER_RUNTIME_BUNDLE_HASH", render.get("runtime_bundle_manifest_sha256"))
    checks.add(render.get("runtime_appdir_tree_sha256") == contract.runtime_appdir_tree_sha256, "RENDER_RUNTIME_TREE_HASH", render.get("runtime_appdir_tree_sha256"))
    checks.add(render.get("runtime_preflight_path") == rel(contract.runtime_preflight, contract.workspace), "RENDER_RUNTIME_PREFLIGHT_PATH", render.get("runtime_preflight_path"))
    checks.add(render.get("runtime_postflight_path") == rel(contract.runtime_postflight, contract.workspace), "RENDER_RUNTIME_POSTFLIGHT_PATH", render.get("runtime_postflight_path"))
    checks.add(render.get("resource_audit_path") == rel(contract.resource_audit, contract.workspace), "RENDER_RESOURCE_AUDIT_PATH", render.get("resource_audit_path"))
    checks.add(render.get("process_audit_path") == rel(contract.process_audit, contract.workspace), "RENDER_PROCESS_AUDIT_PATH", render.get("process_audit_path"))
    for field, path, code in (
        ("runtime_preflight_sha256", contract.runtime_preflight, "RENDER_RUNTIME_PREFLIGHT_HASH"),
        ("runtime_postflight_sha256", contract.runtime_postflight, "RENDER_RUNTIME_POSTFLIGHT_HASH"),
        ("resource_audit_sha256", contract.resource_audit, "RENDER_RESOURCE_AUDIT_HASH"),
        ("process_audit_sha256", contract.process_audit, "RENDER_PROCESS_AUDIT_HASH"),
    ):
        if path.is_file() and not path.is_symlink():
            checks.add(render.get(field) == sha256_file(path), code, render.get(field))
        else:
            checks.add(False, code, str(path))
    checks.add(render.get("renderer_log_path") == rel(contract.renderer_log, contract.workspace), "RENDER_LOG_EXACT_PATH", render.get("renderer_log_path"))
    checks.add(render.get("network_audit_path") == rel(contract.network_audit, contract.workspace), "RENDER_NETWORK_AUDIT_PATH", render.get("network_audit_path"))
    checks.add(render.get("render_contract") == render_contract_dict(contract), "RENDER_CONTRACT_EXACT", render.get("render_contract"))
    if run_file_ok.get("RENDERER_LOG"):
        log_hash = sha256_file(contract.renderer_log)
        checks.add(render.get("renderer_log_sha256") == log_hash, "RENDER_LOG_HASH", log_hash)
        renderer_identity = render.get("renderer_log_identity")
        checks.add(isinstance(renderer_identity, dict), "RENDER_LOG_IDENTITY_OBJECT", renderer_identity)
        if isinstance(renderer_identity, dict):
            exact_keys(renderer_identity, LOG_IDENTITY_KEYS, checks, "RENDER_LOG_IDENTITY_EXACT_KEYS")
            checks.add(renderer_identity == final_file_identity(contract.renderer_log, contract.workspace), "RENDER_LOG_IDENTITY_FINAL", renderer_identity)
        log_text = read_text_bound(contract.renderer_log, errors="replace")
        canvas = f"rendering {contract.shape_zyx[2]}x{contract.shape_zyx[1]} at scale 1"
        checks.add(canvas in log_text, "RENDER_LOG_CANVAS", canvas)
        checks.add("Flip normals: on" not in log_text, "RENDER_LOG_NATIVE_NORMALS", "Flip normals: on absent")
        checks.add("[resume]" not in log_text.lower(), "RENDER_LOG_NO_RESUME", "[resume] absent")
    if run_file_ok.get("NETWORK_GUARD_LOG"):
        guard_identity = render.get("network_guard_log_identity")
        checks.add(isinstance(guard_identity, dict), "NETWORK_GUARD_LOG_IDENTITY_OBJECT", guard_identity)
        if isinstance(guard_identity, dict):
            exact_keys(guard_identity, LOG_IDENTITY_KEYS, checks, "NETWORK_GUARD_LOG_IDENTITY_EXACT_KEYS")
            checks.add(guard_identity == final_file_identity(contract.network_guard_log, contract.workspace), "NETWORK_GUARD_LOG_IDENTITY_FINAL", guard_identity)
    if run_file_ok.get("NETWORK_AUDIT"):
        network_hash = sha256_file(contract.network_audit)
        checks.add(render.get("network_audit_sha256") == network_hash, "RENDER_NETWORK_AUDIT_HASH", network_hash)

    # Receipt text must not smuggle an old cache/output path into the clean run.
    forbidden_fragments = (
        "pherc1203_render/remote_cache", "renderer_v5_real_volume", "renderer_v5_remote_output",
        "first_letters_panel/reader_probe", "first_letters_panel/models", "first_letters_panel/villa",
    )
    receipt_blob = json.dumps({
        "prefetch": prefetch,
        "render": render,
        "network": network,
        "runtime_preflight": runtime_preflight,
        "runtime_postflight": runtime_postflight,
        "resource": resource,
        "process": process,
    }, sort_keys=True)
    checks.add(not any(value in receipt_blob for value in forbidden_fragments), "NO_FORBIDDEN_OLD_PATH_REFERENCE", [value for value in forbidden_fragments if value in receipt_blob])

    # A second, fresh identity pass catches stale or accidental writers that
    # race the first pass. A malicious same-UID actor that can perfectly
    # mutate-and-restore between checks is explicitly outside the threat model.
    final_top = {p.name for p in contract.run_root.iterdir()}
    checks.add(final_top == expected_top, "FINAL_RUN_ROOT_EXACT_ROSTER", {"missing": sorted(expected_top - final_top), "extra": sorted(final_top - expected_top)})
    for code, path in (
        ("PREFETCH_RECEIPT", contract.prefetch_receipt),
        ("RENDER_RECEIPT", contract.render_receipt),
        ("RENDERER_LOG", contract.renderer_log),
        ("NETWORK_GUARD_LOG", contract.network_guard_log),
        ("NETWORK_AUDIT", contract.network_audit),
        ("RUNTIME_PREFLIGHT", contract.runtime_preflight),
        ("RUNTIME_POSTFLIGHT", contract.runtime_postflight),
        ("RESOURCE_AUDIT", contract.resource_audit),
        ("PROCESS_AUDIT", contract.process_audit),
    ):
        final_ok = regular_frozen(path, checks, f"FINAL_{code}")
        if final_ok and code in initial_run_hashes:
            checks.add(sha256_file(path) == initial_run_hashes[code], f"FINAL_{code}_UNCHANGED", initial_run_hashes[code])
    for code, path, digest in (
        ("ALLOWLIST", contract.allowlist, contract.allowlist_sha256),
        ("VIOLATION_RECEIPT", contract.violation_receipt, contract.violation_sha256),
        ("RENDERER_LAUNCHER", contract.launcher, contract.launcher_sha256),
        ("RENDERER_BINARY", contract.renderer_binary, contract.renderer_binary_sha256),
        ("NETWORK_GUARD", contract.guard_so, contract.guard_sha256),
        ("RUNTIME_MANIFEST", contract.runtime_manifest, contract.runtime_manifest_sha256),
        ("RUNTIME_VALIDATOR", contract.runtime_validator, contract.runtime_validator_sha256),
        ("RUNTIME_BUNDLE_MANIFEST", contract.runtime_bundle_manifest, contract.runtime_bundle_manifest_sha256),
        ("V8_QUIESCENCE_RECEIPT", contract.v8_quiescence_receipt, contract.v8_quiescence_sha256),
    ):
        final_ok = regular_frozen(path, checks, f"FINAL_{code}")
        if final_ok:
            checks.add(sha256_file(path) == digest, f"FINAL_{code}_HASH", digest)
    final_bwrap_ok = regular_trusted(contract.bwrap, checks, "FINAL_BWRAP")
    if final_bwrap_ok:
        checks.add(sha256_file(contract.bwrap) == contract.bwrap_sha256, "FINAL_BWRAP_HASH", contract.bwrap_sha256)

    final_surface_files, final_surface_bad = walk_tree(contract.surface, require_readonly=True)
    checks.add(not final_surface_bad, "FINAL_SURFACE_TREE_SAFE_NODES", final_surface_bad[:20])
    if not final_surface_bad:
        final_surface_hash = legacy_content_tree_hash(contract.surface, final_surface_files, {})
        checks.add(final_surface_hash == contract.surface_tree_sha256, "FINAL_SURFACE_TREE_HASH", final_surface_hash)

    final_source_files, final_source_bad = walk_tree(contract.source_store)
    checks.add(not final_source_bad, "FINAL_SOURCE_TREE_SAFE_NODES", final_source_bad[:20])
    checks.add(set(final_source_files) == expected_source_files, "FINAL_SOURCE_EXACT_FILE_ROSTER", {"missing": sorted(expected_source_files - set(final_source_files))[:20], "extra": sorted(set(final_source_files) - expected_source_files)[:20]})
    if not final_source_bad and set(final_source_files) == expected_source_files:
        final_source_hash = opaque_tree_hash(contract.source_store, final_source_files, {})
        checks.add(final_source_hash == source_tree_hash, "FINAL_SOURCE_TREE_HASH_UNCHANGED", final_source_hash)

    final_output_files, final_output_bad = walk_tree(contract.output_store)
    checks.add(not final_output_bad, "FINAL_OUTPUT_TREE_SAFE_NODES", final_output_bad[:20])
    checks.add(set(final_output_files) == metadata_paths | output_chunks, "FINAL_OUTPUT_EXACT_FILE_ROSTER", {"missing": sorted((metadata_paths | output_chunks) - set(final_output_files))[:20], "extra": sorted(set(final_output_files) - (metadata_paths | output_chunks))[:20]})
    if not final_output_bad and set(final_output_files) == metadata_paths | output_chunks:
        final_output_hash = opaque_tree_hash(contract.output_store, final_output_files, {})
        checks.add(final_output_hash == output_tree_hash, "FINAL_OUTPUT_TREE_HASH_UNCHANGED", final_output_hash)
    directory_frozen(contract.sandbox_tmp, checks, "FINAL_SANDBOX_TMP")
    if contract.sandbox_tmp.is_dir() and not contract.sandbox_tmp.is_symlink():
        final_tmp_entries = sorted(p.name for p in contract.sandbox_tmp.iterdir())
        checks.add(not final_tmp_entries, "FINAL_SANDBOX_TMP_EMPTY", final_tmp_entries[:20])

    return build_report(contract, checks, source_tree_hash, output_tree_hash)


def build_report(contract: Contract, checks: Checks, source_tree_hash: str | None, output_tree_hash: str | None) -> dict[str, Any]:
    fatal = checks.fatal
    report = {
        "schema": "savage-pherc1203-postrender-opaque-report/v2",
        "passed": not fatal,
        "decision": "PASS_OPAQUE_POSTRENDER_ONLY" if not fatal else "BLOCKED",
        "validator_sha256": sha256_file(Path(__file__).resolve()),
        "fatal_count": len(fatal),
        "fatal_codes": fatal,
        "source_tree_sha256": source_tree_hash,
        "output_tree_sha256": output_tree_hash,
        "checks": checks.rows,
        "opaque_boundary": {
            "chunk_payloads_decoded": 0,
            "target_pixels_viewed": 0,
            "target_inference_run": False,
        },
        "claim_boundaries": {
            "inference_authorized": False,
            "visual_inspection_authorized": False,
            "letter_claim_authorized": False,
            "publication_authorized": False,
            "submission_authorized": False,
            "prize_claim_authorized": False,
        },
        "threat_model": {
            "in_scope": "accidental or stale same-UID writers, detached renderer descendants, path substitution, symlink/hardlink aliases, and mutation that persists across pre/post identity checks",
            "controls": "read-only bwrap root, minimal writable mounts, process/open-handle quiescence, FD-bound scalar reads, openat report creation, and fresh pre/post tree hashing",
            "excluded": "a deliberately malicious same-UID actor that can chmod, mutate, and perfectly restore bytes and metadata between checks; kernel or host-runtime compromise",
        },
        "run_root": rel(contract.run_root, contract.workspace) if within(contract.run_root, contract.workspace) else str(contract.run_root),
    }
    report["report_content_sha256"] = canonical_json_sha(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default=str(WORKSPACE / PRODUCTION_RUN_REL))
    parser.add_argument("--report", default="-")
    args = parser.parse_args()

    contract = production_contract()
    requested = Path(args.run_root)
    if not requested.is_absolute():
        requested = WORKSPACE / requested
    # There is no CLI test mode and no CLI contract override.  A different path
    # is represented in the report but can never pass the exact production gate.
    if requested != contract.run_root:
        contract = Contract(**{**contract.__dict__, "run_root": requested})
    report = validate_run(contract)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report == "-":
        sys.stdout.write(payload)
    else:
        report_path = Path(args.report)
        if not report_path.is_absolute():
            report_path = WORKSPACE / report_path
        if requested == production_contract().run_root and report_path != WORKSPACE / PRODUCTION_REPORT_REL:
            raise SystemExit("production report path must equal the frozen dedicated report path")
        if within(report_path, contract.run_root):
            raise SystemExit("report must be outside the immutable run root")
        exclusive_write_report(report_path, payload.encode("utf-8"), WORKSPACE)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
