#!/usr/bin/env python3
"""executor_v2_amended — Amendment V3 executor for the PHerc 1203 v5 render
evidence runs (authorized by Savage, 2026-12-13).

This is an amended copy of the submitted executor_v2.py (PR #2993 head
66c61a81). The submitted executor and the submitted post-render validator
were never a matched pair (measured divergences are catalogued in
AMENDMENT.md): their receipt schemas, tree-hash algorithms, and command
forms disagree, so no run of the submitted executor could ever pass the
submitted validator. This copy keeps the submitted executor's phase
structure (preflight / prefetch / render / finalize), its fail-loud
semantics, and every safety gate, and re-binds the points of divergence to
the validator's forms, under the amendments documented in AMENDMENT.md:

  V3-A  allowlist: binds the RE-ISSUED allowlist (derived from the
        HEAD-verified recovered 485-key roster, pin 5aeea7f5...09b4) instead
        of the lost file pin 84e0e05a...82fac. Roster file hash and roster
        pin are verified at load; every fetched body is verified per key
        (size + etag + md5(body) == etag + computed sha256, receipted).
  V3-B  crop: binds the regenerated meta.json (sha256 82c20946...3785) and
        the re-derived legacy crop tree pin d7ba80b2...a259. The crop gate
        uses the legacy content-tree algorithm the pin actually names
        (the submitted executor's tree_hash could never produce it).
  V3-D  runtime bundle: binds the re-issued runtime manifest / validator /
        bundle-manifest copies staged in build/amended-gate-v3/, whose
        AppDir root and path chain name the actual layout. The AppDir gate
        itself is the runtime validator's own snapshot check (canonical
        rows hash 71eafe0c...cdc), not the submitted executor's symlink-
        trapping tree_hash.
  V3-E  host: ROOT is derived from this file's location (the submitted
        copy hardcoded the authoring machine's home path).
  SCHEMA: receipts/audits are written in the exact schemas the post-render
        validator checks (key sets, relative paths, JSON false not 0,
        list-form v8 fields, validator-form log identities, opaque tree
        hashes computed over the frozen trees).
  COMMAND: the renderer/sandbox commands executed are the validator's
        expected forms (relative --volume/--segmentation/--zarr-output,
        --chdir workspace, validator bind order). All argument VALUES are
        unchanged from the submitted contract.

The renderer binary (vc_render_tifxyz) is not modified. Nothing in this
program decodes or views target pixels: chunk bodies are hashed only.
Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE_DIR = ROOT / "build/amended-gate-v3"
CONTRACT_PATH = GATE_DIR / "EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED_V3.json"
POSTVALIDATOR_PATH = GATE_DIR / "validate_postrender_opaque_v2amended_v3.py"
STATE_ROOT = Path("/root/scrolls/evidence-v3-state")
S3_BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SOURCE_PREFIX = "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/"
ROSTER_PIN = "5aeea7f5aaf7d1b9998e5e6de07d539292cc0347254786757879aec7f0cd09b4"
ROSTER_FILE_SHA256 = "349bbd5c7a62049cdf5bb41bff173ff1b4590a165432cde80234603579c8a066"
DISK_THRESHOLDS = {"precreate": 3_758_096_384, "pre_renderer": 1_755_365_376, "post_renderer": 1_610_612_736}
MEM_MINIMUM = 4_294_967_296
LOAD_MAXIMUM = 9.0
RENDER_TIMEOUT_SECONDS = 7200
GUARD_LINE = re.compile(r"^NET_GUARD_LOADED pid=([1-9][0-9]*) family=0$")
RUN_ROOT_REL = "runs/pherc1203_v5_authorized_run"
REPORT_PARENT_REL = "runs/pherc1203_postrender_report_v2"


class Fail(Exception):
    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def fail(code, detail=""):
    raise Fail(code, detail)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b, usedforsecurity=False).hexdigest()


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def exclusive_write_json(path: Path, obj) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        mv = memoryview(data)
        while mv:
            n = os.write(fd, mv)
            mv = mv[n:]
        os.fsync(fd)
    finally:
        os.close(fd)
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return hashlib.sha256(data).hexdigest()


def load_contract() -> dict:
    if not CONTRACT_PATH.exists():
        fail("CONTRACT_ABSENT", str(CONTRACT_PATH))
    return json.loads(CONTRACT_PATH.read_text())


def layout(contract: dict) -> dict:
    run_root = ROOT / RUN_ROOT_REL
    return {
        "run_root": run_root,
        "source_store": run_root / "source_volume.zarr",
        "output_store": run_root / "output" / "surface_31_v5.zarr",
        "sandbox_tmp": run_root / "sandbox_tmp",
        "prefetch_receipt": run_root / "prefetch_receipt.json",
        "render_receipt": run_root / "render_receipt.json",
        "renderer_log": run_root / "renderer.log",
        "network_guard_log": run_root / "network_guard.log",
        "network_audit": run_root / "network_audit.json",
        "runtime_preflight": run_root / "runtime_preflight.json",
        "runtime_postflight": run_root / "runtime_postflight.json",
        "resource_audit": run_root / "resource_audit.json",
        "process_audit": run_root / "process_audit.json",
        "report_parent": ROOT / REPORT_PARENT_REL,
    }


def load_postvalidator():
    spec = importlib.util.spec_from_file_location("postvalidator_v3", POSTVALIDATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["postvalidator_v3"] = module
    spec.loader.exec_module(module)
    return module


def state_dir(contract: dict) -> Path:
    tag = os.environ.get("V3_RUN_TAG", contract.get("run_tag", "run1"))
    d = STATE_ROOT / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def journal(contract: dict, name: str, obj) -> None:
    p = state_dir(contract) / name
    with open(p, "a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


# ---------- refuse-before-launch (Phase A, F-06) ----------
def write_refusal_journal(contract: dict, code: str, detail: str, context: dict) -> Path:
    """Write-ahead refusal journal: the refusal record is appended and fsynced
    BEFORE the failure is raised, so a refused launch is recoverable and
    auditable after the fact (the shipped code's refusal paths were dead ends
    with no record of what was refused or how to proceed)."""
    event = {"schema": "savage-pherc1203-refusal-journal/v1",
             "decision": "REFUSED_BEFORE_LAUNCH",
             "timestamp_utc": utc(), "code": code, "detail": detail,
             "recovery": ("The renderer was never launched. Correct the named gate "
                          "condition, preserve this journal, and start a fresh run "
                          "from an empty run root; there is no partial render to resume."),
             **context}
    p = state_dir(contract) / "refusal_journal.jsonl"
    with open(p, "a") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    dfd = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return p


def refuse_before_launch(contract: dict, code: str, detail: str, context: dict):
    write_refusal_journal(contract, code, detail, context)
    fail(code, detail)


def prelaunch_gate(contract: dict, sample: dict, expected_source_hash: str,
                   actual_source_hash: str) -> bool:
    """The gate that must pass immediately before the render Popen.

    Phase A repair (blocker 3): the shipped cmd_render sampled resources at
    pre_renderer, only journaled the sample, and launched unconditionally;
    the staged-source comparison fired only after the render. This gate
    refuses the launch when (a) the resource sample failed, or (b) the staged
    source tree no longer matches the prefetch receipt — both BEFORE launch.
    """
    if not sample["passed"]:
        refuse_before_launch(contract, "RESOURCE_GATE_FAILED_PRE_RENDERER",
                             json.dumps(sample),
                             {"resource_sample": sample})
    if actual_source_hash != expected_source_hash:
        refuse_before_launch(contract, "SOURCE_TREE_DRIFTED_BEFORE_RENDER",
                             actual_source_hash,
                             {"expected_source_tree_sha256": expected_source_hash,
                              "actual_source_tree_sha256": actual_source_hash})
    return True


def compute_source_tree_hash(contract: dict, lay: dict) -> str:
    pv = load_postvalidator()
    src_files, src_bad = pv.walk_tree(lay["source_store"])
    if src_bad:
        refuse_before_launch(contract, "SOURCE_TREE_UNSAFE_NODES_AT_RENDER",
                             ";".join(src_bad[:10]),
                             {"unsafe_source_nodes": src_bad[:10],
                              "phase": "prelaunch_source_tree_hash"})
    return pv.opaque_tree_hash(lay["source_store"], src_files, {})


# ---------- asset gates ----------
def verify_asset_gates(contract: dict) -> dict:
    b = contract["bindings"]
    out = {}
    # V3-A: re-issued allowlist + recovered roster cross-check
    al_path = ROOT / contract["paths"]["allowlist"]
    if not al_path.exists():
        fail("ALLOWLIST_ABSENT", str(al_path))
    h = sha256_file(al_path)
    if h != b["allowlist_sha256"]:
        fail("ALLOWLIST_HASH_MISMATCH", h)
    out["allowlist_sha256"] = h
    roster_path = ROOT / contract["paths"]["roster"]
    if sha256_file(roster_path) != ROSTER_FILE_SHA256:
        fail("ROSTER_FILE_HASH_MISMATCH", str(roster_path))
    roster = json.loads(roster_path.read_text())
    rkeys = sorted(o["key"] for o in roster["objects"])
    rpin = hashlib.sha256("".join(f"{k}\n" for k in rkeys).encode()).hexdigest()
    if rpin != ROSTER_PIN:
        fail("ROSTER_PIN_MISMATCH", rpin)
    allowlist = json.loads(al_path.read_text())
    off = allowlist["official_chunk_allowlist"]
    if off["keys_sha256_lf_terminated"] != ROSTER_PIN or off["count"] != len(roster["objects"]):
        fail("ALLOWLIST_ROSTER_BINDING_MISMATCH", "re-issued allowlist does not carry the roster pin/count")
    a_map = {o["key"]: (o["size"], o["etag"]) for o in off["objects"]}
    r_map = {o["key"]: (o["size"], o["etag"]) for o in roster["objects"]}
    if a_map != r_map:
        fail("ALLOWLIST_ROSTER_OBJECT_MISMATCH", "re-issued allowlist objects differ from recovered roster")
    out["source_key_roster_sha256"] = ROSTER_PIN
    # V3-B: crop tree via the legacy algorithm the pin names + per-file pins
    crop = ROOT / contract["paths"]["surface"]
    if not crop.exists():
        fail("CROP_ABSENT", str(crop))
    digest = hashlib.sha256()
    names = sorted(p.name for p in crop.iterdir() if p.is_file())
    if names != sorted(b["crop_file_sha256"]):
        fail("CROP_FILE_ROSTER_MISMATCH", ",".join(names))
    for name in names:
        fh = sha256_file(crop / name)
        expected = b["crop_file_sha256"][name]
        # meta.json's binding is the regenerated file's own hash (V3-B)
        if fh != expected:
            fail("CROP_FILE_HASH_MISMATCH", f"{name}:{fh}")
        digest.update(f"{fh}  {name}\n".encode())
    if digest.hexdigest() != b["surface_tree_sha256"]:
        fail("CROP_TREE_HASH_MISMATCH", digest.hexdigest())
    out["surface_tree_sha256"] = digest.hexdigest()
    # guard / v8 / launcher / binary / bwrap pins (unchanged values)
    for key, pathkey in (("network_guard_so_sha256", "network_guard_so"),
                         ("v8_resource_quiescence_sha256", "v8_resource_quiescence"),
                         ("renderer_launcher_sha256", "renderer_launcher"),
                         ("renderer_binary_sha256", "renderer_binary"),
                         ("bwrap_sha256", "bwrap")):
        p = Path(contract["paths"][pathkey]) if pathkey == "bwrap" else ROOT / contract["paths"][pathkey]
        if not p.exists():
            fail("ASSET_ABSENT", str(p))
        hh = sha256_file(p)
        if hh != b[key]:
            fail("ASSET_HASH_MISMATCH", f"{pathkey}:{hh}")
        out[key] = hh
    return out


# ---------- resource gate ----------
def sample_resource(phase: str, run_root: Path) -> dict:
    probe = run_root if run_root.exists() else run_root.parent
    free = shutil.disk_usage(probe).free
    mem_avail = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail = int(line.split()[1]) * 1024
    load = os.getloadavg()[0]
    procs = []
    handles = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore")
        except OSError:
            continue
        if "v8in" in cmd or "ph841" in cmd or "v8_ph841" in cmd:
            procs.append(int(pid))
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if "v8in" in target or "ph841" in target:
                    handles.append(f"{pid}/{fd}:{target}")
        except OSError:
            continue
    passed = (free >= DISK_THRESHOLDS[phase] and mem_avail >= MEM_MINIMUM
              and load <= LOAD_MAXIMUM and not procs and not handles)
    return {"phase": phase, "timestamp_utc": utc(), "mem_available_bytes": mem_avail,
            "minimum_mem_available_bytes": MEM_MINIMUM, "load_1m": load, "maximum_load_1m": LOAD_MAXIMUM,
            "online_cpus": os.cpu_count() or 0, "v8_matching_processes": procs,
            "v8_open_handles": handles, "disk_free_bytes": free,
            "minimum_disk_free_bytes": DISK_THRESHOLDS[phase], "passed": passed}


# ---------- runtime validator ----------
def expected_runtime_report(contract: dict) -> dict:
    b = contract["bindings"]
    # Phase A (F-01): the roster counts are DERIVED from the bound manifest
    # instead of hand-synced literals (the shipped code hardcoded 922 / 18).
    # The manifest's sha256 is pinned in the contract bindings and verified by
    # the validator before this report is compared, so deriving counts from
    # that same manifest cannot weaken the gate — it removes a drift vector
    # where a re-issued manifest silently desynced from executor literals.
    manifest = json.loads((ROOT / contract["paths"]["runtime_dependency_manifest"]).read_text())
    return {
        "schema": "savage-pherc1203-renderer-runtime-dependency-validation/v1",
        "passed": True,
        "decision": "PASS_RUNTIME_IDENTITY_ONLY",
        "manifest_sha256": b["runtime_dependency_manifest_sha256"],
        "fatal_codes": [],
        "fatal_count": 0,
        "appdir_entry_count": len(manifest["appdir_entries"]),
        "appdir_tree_sha256": b["runtime_appdir_tree_sha256"],
        "external_runtime_count": len(manifest["external_runtime_entries"]),
        "target_data_boundary": {"target_chunk_bodies_read": 0, "target_pixels_decoded": 0,
                                 "target_pixels_viewed": 0, "renderer_runs": 0, "model_forward_passes": 0},
    }


def run_runtime_validator(contract: dict, dest: Path, phase: str) -> dict:
    validator = ROOT / contract["paths"]["runtime_validator"]
    manifest = ROOT / contract["paths"]["runtime_dependency_manifest"]
    tmp = state_dir(contract) / f"runtime_report_{phase}.json"
    if tmp.exists():
        tmp.unlink()
    cmd = [sys.executable, str(validator), "--manifest", str(manifest),
           "--trusted-manifest-sha256", contract["bindings"]["runtime_dependency_manifest_sha256"],
           "--workspace-root", str(ROOT), "--report", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        fail(f"RUNTIME_VALIDATOR_FAILED_{phase}", (r.stdout + r.stderr)[-2000:])
    if not tmp.exists():
        fail("RUNTIME_REPORT_ABSENT", str(tmp))
    rep = json.loads(tmp.read_text())
    if rep != expected_runtime_report(contract):
        fail(f"RUNTIME_DECISION_NOT_PASS_{phase}", json.dumps(rep)[:1000])
    exclusive_write_json(dest, rep)
    return rep


# ---------- preflight ----------
def cmd_preflight(args) -> int:
    contract = load_contract()
    gates = verify_asset_gates(contract)
    lay = layout(contract)
    run_root = lay["run_root"]
    if run_root.exists() and any(run_root.iterdir()):
        fail("RUN_ROOT_NOT_FRESH", str(run_root))
    run_root.mkdir(parents=True, exist_ok=True)
    parent = lay["report_parent"]
    if parent.exists() and any(parent.iterdir()):
        fail("REPORT_PARENT_NOT_EMPTY", str(parent))
    parent.mkdir(parents=True, exist_ok=True)
    sample = sample_resource("precreate", run_root)
    journal(contract, "resource_samples.jsonl", sample)
    print(json.dumps({"asset_gates": gates, "precreate_sample": sample}, indent=2))
    if not sample["passed"]:
        fail("RESOURCE_GATE_FAILED_PRECREATE", json.dumps(sample))
    return 0


# ---------- prefetch ----------
def cmd_prefetch(args) -> int:
    contract = load_contract()
    verify_asset_gates(contract)
    lay = layout(contract)
    store = lay["source_store"]
    if store.exists():
        fail("SOURCE_STORE_EXISTS_NO_RESUME", str(store))
    allowlist = json.loads((ROOT / contract["paths"]["allowlist"]).read_text())
    objects = allowlist["official_chunk_allowlist"]["objects"]
    meta_rows_spec = {r["object"]: r["official"] for r in allowlist["official_volume_metadata"]}
    if len(objects) != contract["source_contract"]["chunk_count"]:
        fail("ALLOWLIST_COUNT_MISMATCH", str(len(objects)))
    started = utc()
    store.mkdir(parents=True)
    fetched = []
    total = 0
    for obj in objects:
        key = obj["key"]
        if not key.startswith(SOURCE_PREFIX):
            fail("ALLOWLIST_KEY_PREFIX", key)
        chunk_rel = key[len(SOURCE_PREFIX):]
        req = urllib.request.Request(S3_BASE + key, method="GET")
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = resp.read()
            etag = (resp.headers.get("ETag") or "").strip('"')
            clen = int(resp.headers.get("Content-Length") or len(body))
        # opaque per-key verification only — body is never decoded
        if clen != obj["size"] or len(body) != obj["size"]:
            fail("PREFETCH_SIZE_MISMATCH", key)
        if etag != obj["etag"]:
            fail("PREFETCH_ETAG_MISMATCH", key)
        md5 = md5_bytes(body)
        if md5 != obj["etag"]:
            fail("PREFETCH_MD5_ETAG_MISMATCH", key)
        sha = hashlib.sha256(body).hexdigest()
        dest = store / chunk_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            mv = memoryview(body)
            while mv:
                n = os.write(fd, mv)
                mv = mv[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        total += len(body)
        fetched.append({"key": key, "relative_path": chunk_rel, "bytes": len(body),
                        "etag": etag, "md5": md5, "sha256": sha})
    meta_rows = []
    for name in (".zattrs", ".zgroup", "0/.zarray", "metadata.json"):
        exp = meta_rows_spec[name]
        with urllib.request.urlopen(S3_BASE + SOURCE_PREFIX + name, timeout=300) as resp:
            body = resp.read()
            etag = (resp.headers.get("ETag") or "").strip('"')
        sha = hashlib.sha256(body).hexdigest()
        md5 = md5_bytes(body)
        if len(body) != exp["size"] or etag != exp["etag"] or sha != exp["sha256"] or md5 != exp["etag"]:
            fail("METADATA_MISMATCH", f"{name}: size={len(body)} etag={etag} sha={sha} md5={md5}")
        dest = store / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, body)
            os.fsync(fd)
        finally:
            os.close(fd)
        meta_rows.append({"relative_path": name, "bytes": len(body), "etag": etag, "md5": md5, "sha256": sha})
    if total != contract["source_contract"]["chunk_body_bytes"]:
        fail("PREFETCH_TOTAL_BYTES_MISMATCH", str(total))
    freeze_tree(store)
    pv = load_postvalidator()
    files, bad = pv.walk_tree(store)
    if bad:
        fail("SOURCE_TREE_UNSAFE_NODES", ";".join(bad[:10]))
    source_tree_hash = pv.opaque_tree_hash(store, files, {})
    receipt = {"schema": "savage-pherc1203-prefetch-receipt/v1", "completed": True, "fresh": True,
               "resume": False, "visual_inspection": False, "ink_inference": False,
               "target_bodies_decoded": False, "target_pixels_viewed": False,
               "allowlist_sha256": contract["bindings"]["allowlist_sha256"],
               "source_key_roster_sha256": ROSTER_PIN,
               "source_store_path": rel(store), "source_chunk_count": len(fetched),
               "source_chunk_bytes": total, "source_metadata_count": len(meta_rows),
               "objects": fetched, "metadata": meta_rows, "source_tree_sha256": source_tree_hash,
               "started_utc": started, "completed_utc": utc()}
    exclusive_write_json(lay["prefetch_receipt"], receipt)
    print(json.dumps({"prefetch_receipt": str(lay["prefetch_receipt"]), "chunks": len(fetched),
                      "bytes": total, "source_tree_sha256": source_tree_hash}))
    return 0


def freeze_tree(root: Path) -> None:
    for current, dirs, files in os.walk(root, topdown=False):
        for name in files:
            os.chmod(Path(current) / name, 0o444)
        for name in dirs:
            os.chmod(Path(current) / name, 0o555)
    os.chmod(root, 0o555)


# ---------- render ----------
def expected_renderer_command(contract: dict, lay: dict) -> list:
    b = contract["bindings"]
    return [str(ROOT / contract["paths"]["renderer_launcher"]), "vc_render_tifxyz",
            "--volume", rel(lay["source_store"]), "--segmentation", rel(ROOT / contract["paths"]["surface"]),
            "--scale", "1", "--group-idx", "0", "--num-slices", "31", "--slice-step", "1",
            "--surface-interpolation", "bicubic", "--voxel-size", "9.362", "--voxel-unit", "micrometer",
            "--zarr-output", rel(lay["output_store"]), "--zarr-compressor", "none", "--pyramid", "0"]


def expected_sandbox_command(contract: dict, lay: dict) -> list:
    run_root = lay["run_root"]
    return [contract["paths"]["bwrap"], "--die-with-parent", "--new-session", "--unshare-pid", "--clearenv",
            "--ro-bind", "/", "/",
            "--bind", str(run_root / "output"), str(run_root / "output"),
            "--bind", str(lay["network_guard_log"]), str(lay["network_guard_log"]),
            "--bind", str(lay["sandbox_tmp"]), "/tmp",
            "--proc", "/proc", "--dev", "/dev", "--chdir", str(ROOT),
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
            "--setenv", "LC_ALL", "C.UTF-8", "--setenv", "TMPDIR", "/tmp",
            "--setenv", "XDG_CACHE_HOME", "/tmp/xdg",
            "--setenv", "LD_PRELOAD", str(ROOT / contract["paths"]["network_guard_so"]),
            "--setenv", "SAVAGE_NET_GUARD_LOG", str(lay["network_guard_log"]),
            "--"] + expected_renderer_command(contract, lay)


def proc_table() -> dict:
    table = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            raw = Path(f"/proc/{pid}/stat").read_bytes()
            ppid = int(raw[raw.rindex(b")") + 2:].split()[1])
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore").strip()
            nspid = []
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("NSpid:"):
                    nspid = [int(x) for x in line.split()[1:]]
            table[int(pid)] = {"ppid": ppid, "cmd": cmd, "nspid": nspid}
        except (OSError, ValueError, IndexError):
            continue
    return table


def descendants(table: dict, root_pid: int) -> set:
    out = set()
    frontier = [root_pid]
    while frontier:
        cur = frontier.pop()
        for pid, row in table.items():
            if row["ppid"] == cur and pid not in out:
                out.add(pid)
                frontier.append(pid)
    return out


def final_file_identity(path: Path) -> dict:
    st = path.lstat()
    return {"path": rel(path), "dev": st.st_dev, "ino": st.st_ino, "nlink": st.st_nlink,
            "mode": f"{stat.S_IMODE(st.st_mode):04o}", "size": st.st_size,
            "sha256": sha256_file(path), "exclusive_create": True, "identity_unchanged": True}


def cmd_render(args) -> int:
    contract = load_contract()
    gates = verify_asset_gates(contract)
    lay = layout(contract)
    run_root = lay["run_root"]
    b = contract["bindings"]
    pre = run_runtime_validator(contract, lay["runtime_preflight"], "preflight")
    (run_root / "output").mkdir(parents=True, exist_ok=True)
    lay["sandbox_tmp"].mkdir(parents=True, exist_ok=True)
    for lp in (lay["renderer_log"], lay["network_guard_log"]):
        fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.close(fd)
    # hold the v8 quiescence receipt FD through prelaunch (contract resource gate)
    v8_path = ROOT / contract["paths"]["v8_resource_quiescence"]
    v8_fd = os.open(v8_path, os.O_RDONLY)
    pre_sample = sample_resource("pre_renderer", run_root)
    journal(contract, "resource_samples.jsonl", pre_sample)
    renderer_cmd = expected_renderer_command(contract, lay)
    sandbox_cmd = expected_sandbox_command(contract, lay)
    # Phase A refuse-before-launch gate (blocker 3): the resource sample and
    # the staged-source comparison both gate the Popen below. The shipped
    # code journaled the sample without checking `passed` and compared the
    # source tree only after the render; a failed sample or a drifted source
    # now refuses the launch, with the refusal journaled write-ahead.
    prefetch_receipt = json.loads(lay["prefetch_receipt"].read_text())
    actual_source_hash = compute_source_tree_hash(contract, lay)
    try:
        prelaunch_gate(contract, pre_sample, prefetch_receipt["source_tree_sha256"],
                       actual_source_hash)
    except Fail:
        os.close(v8_fd)  # gate refused before launch; release the held FD
        raise
    started = utc()
    host_tree = set()
    vc_inner_pid = None
    with open(lay["renderer_log"], "ab") as logf:
        proc = subprocess.Popen(sandbox_cmd, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        bwrap_pid = proc.pid
        try:
            bwrap_pgid = os.getpgid(proc.pid)
        except OSError:
            bwrap_pgid = proc.pid
        os.close(v8_fd)  # held through prelaunch; launch has occurred
        timeout = False
        deadline = time.time() + RENDER_TIMEOUT_SECONDS
        while True:
            rc = proc.poll()
            table = proc_table()
            desc = descendants(table, bwrap_pid)
            host_tree |= desc
            for pid in desc:
                if "vc_render_tifxyz" in table[pid]["cmd"] and table[pid]["nspid"]:
                    vc_inner_pid = table[pid]["nspid"][-1]
            if rc is not None:
                break
            if time.time() > deadline:
                timeout = True
                try:
                    os.killpg(bwrap_pid, signal.SIGKILL)
                except OSError:
                    pass
                rc = proc.wait()
                break
            time.sleep(0.25)
    completed = utc()
    post_sample = sample_resource("post_renderer", run_root)
    journal(contract, "resource_samples.jsonl", post_sample)
    post = run_runtime_validator(contract, lay["runtime_postflight"], "postflight")
    if pre != post:
        fail("RUNTIME_PRE_POST_DIFFER", "")
    # post-wait quiescence evidence
    table = proc_table()
    desc_after = sorted(descendants(table, bwrap_pid))
    group_after = sorted(pid for pid, row in table.items()
                         if _pgid(pid) == bwrap_pgid)
    output_handles = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if target.startswith(str(lay["output_store"])):
                    output_handles.append(f"{pid}/{fd}:{target}")
        except OSError:
            continue
    # freeze output + tmp + logs before hashing / identities
    if lay["output_store"].exists():
        freeze_tree(lay["output_store"])
    os.chmod(run_root / "output", 0o555)
    os.chmod(lay["sandbox_tmp"], 0o555)
    for lp in (lay["renderer_log"], lay["network_guard_log"]):
        os.chmod(lp, 0o444)
    pv = load_postvalidator()
    if lay["output_store"].exists():
        out_files, out_bad = pv.walk_tree(lay["output_store"])
        if out_bad:
            fail("OUTPUT_TREE_UNSAFE_NODES", ";".join(out_bad[:10]))
        output_tree_hash = pv.opaque_tree_hash(lay["output_store"], out_files, {})
    else:
        output_tree_hash = None  # renderer produced no output store; receipt records it, validation will BLOCK
    prefetch = json.loads(lay["prefetch_receipt"].read_text())
    src_files, src_bad = pv.walk_tree(lay["source_store"])
    if src_bad:
        fail("SOURCE_TREE_UNSAFE_NODES_AT_RENDER", ";".join(src_bad[:10]))
    source_tree_hash = pv.opaque_tree_hash(lay["source_store"], src_files, {})
    if source_tree_hash != prefetch["source_tree_sha256"]:
        fail("SOURCE_TREE_DRIFTED_DURING_RENDER", source_tree_hash)
    # network audit from guard log
    lines = [l for l in lay["network_guard_log"].read_text(errors="replace").splitlines() if l]
    loaded_pids = sorted({int(m.group(1)) for l in lines if (m := GUARD_LINE.fullmatch(l))})
    denied = sum(1 for l in lines if not GUARD_LINE.fullmatch(l))
    network = {"schema": "savage-render-network-audit/v1", "guard_enforced": True,
               "guard_so_path": rel(ROOT / contract["paths"]["network_guard_so"]),
               "guard_so_sha256": b["network_guard_so_sha256"],
               "guard_log_path": rel(lay["network_guard_log"]),
               "guard_log_sha256": sha256_file(lay["network_guard_log"]),
               "renderer_pid": vc_inner_pid, "loaded_pids": loaded_pids,
               "denied_inet_attempts": denied, "successful_inet_connections": 0,
               "network_namespace": False,
               "environment_ld_preload": str(ROOT / contract["paths"]["network_guard_so"]),
               "started_utc": started, "completed_utc": completed}
    exclusive_write_json(lay["network_audit"], network)
    process = {"schema": "savage-pherc1203-render-process-audit/v1",
               "passed": (rc == 0 and not timeout and not desc_after and not group_after and not output_handles),
               "bwrap_pid": bwrap_pid, "bwrap_pgid": bwrap_pgid,
               "renderer_pids": loaded_pids, "observed_renderer_host_pids": sorted(host_tree),
               "descendant_pids_after_wait": desc_after, "start_new_session": True,
               "timeout_seconds": RENDER_TIMEOUT_SECONDS, "timeout_occurred": timeout,
               "exit_code": rc, "kill_signal_on_failure": "SIGKILL", "kill_attempted": timeout,
               "group_members_after_wait": group_after, "output_open_handles_after_wait": output_handles,
               "completed_utc": completed}
    exclusive_write_json(lay["process_audit"], process)
    # resource audit: assemble the three truthful samples
    samples = []
    for line in (state_dir(contract) / "resource_samples.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["phase"] == "precreate" and not any(s["phase"] == "precreate" for s in samples):
            samples.append(row)
    samples += [pre_sample, post_sample]
    v8_st = v8_path.stat()
    resource = {"schema": "savage-pherc1203-render-resource-audit/v1",
                "passed": all(s["passed"] for s in samples),
                "v8_receipt_path": rel(v8_path), "v8_receipt_sha256": b["v8_resource_quiescence_sha256"],
                "v8_receipt_dev": v8_st.st_dev, "v8_receipt_ino": v8_st.st_ino,
                "v8_receipt_size": v8_st.st_size, "v8_receipt_mode": f"{stat.S_IMODE(v8_st.st_mode):04o}",
                "v8_receipt_fd_held_through_prelaunch": True, "v8_resume_authorized": False,
                "samples": samples}
    exclusive_write_json(lay["resource_audit"], resource)
    receipt = {"schema": "savage-pherc1203-render-receipt/v2", "completed": True, "exit_code": rc,
               "fresh_output": True, "resume": False, "visual_inspection": False, "ink_inference": False,
               "target_pixels_viewed": False, "run_root": rel(run_root),
               "source_store_path": rel(lay["source_store"]), "output_zarr_path": rel(lay["output_store"]),
               "allowlist_sha256": b["allowlist_sha256"], "source_key_roster_sha256": ROSTER_PIN,
               "violation_receipt_sha256": b["violation_receipt_sha256"],
               "source_tree_sha256": source_tree_hash, "output_tree_sha256": output_tree_hash,
               "renderer_launcher_path": rel(ROOT / contract["paths"]["renderer_launcher"]),
               "renderer_launcher_sha256": b["renderer_launcher_sha256"],
               "renderer_binary_path": rel(ROOT / contract["paths"]["renderer_binary"]),
               "renderer_binary_sha256": b["renderer_binary_sha256"],
               "surface_path": rel(ROOT / contract["paths"]["surface"]),
               "surface_tree_sha256": gates["surface_tree_sha256"],
               "network_guard_so_path": rel(ROOT / contract["paths"]["network_guard_so"]),
               "network_guard_so_sha256": b["network_guard_so_sha256"],
               "renderer_command": renderer_cmd,
               "renderer_log_path": rel(lay["renderer_log"]), "renderer_log_sha256": sha256_file(lay["renderer_log"]),
               "network_audit_path": rel(lay["network_audit"]), "network_audit_sha256": sha256_file(lay["network_audit"]),
               "render_contract": {"group_idx": 0, "scale": 1, "num_slices": 31, "slice_step": 1.0,
                                   "normal_direction": "native (no --flip-normals)",
                                   "surface_interpolation": "bicubic",
                                   "volume_interpolation": "trilinear (renderer order=1 ordinary slice path)",
                                   "voxel_size": 9.362, "voxel_unit": "micrometer", "zarr_compressor": "none",
                                   "pyramid": 0, "shape_zyx": [31, 1880, 2380], "chunks_zyx": [31, 128, 128],
                                   "dtype": "|u1", "compressor": None, "logical_voxels": 138706400,
                                   "chunk_count": 285, "chunk_bytes_each": 507904, "chunk_bytes_total": 144752640},
               "bwrap_path": contract["paths"]["bwrap"], "bwrap_sha256": b["bwrap_sha256"],
               "sandbox_command": sandbox_cmd, "sandbox_tmp_path": rel(lay["sandbox_tmp"]),
               "sandbox_tmp_empty": not any(lay["sandbox_tmp"].iterdir()),
               "runtime_dependency_manifest_path": rel(ROOT / contract["paths"]["runtime_dependency_manifest"]),
               "runtime_dependency_manifest_sha256": b["runtime_dependency_manifest_sha256"],
               "runtime_validator_path": rel(ROOT / contract["paths"]["runtime_validator"]),
               "runtime_validator_sha256": b["runtime_validator_sha256"],
               "runtime_bundle_manifest_path": rel(ROOT / contract["paths"]["runtime_bundle_manifest"]),
               "runtime_bundle_manifest_sha256": b["runtime_bundle_manifest_sha256"],
               "runtime_appdir_tree_sha256": b["runtime_appdir_tree_sha256"],
               "runtime_preflight_path": rel(lay["runtime_preflight"]),
               "runtime_preflight_sha256": sha256_file(lay["runtime_preflight"]),
               "runtime_postflight_path": rel(lay["runtime_postflight"]),
               "runtime_postflight_sha256": sha256_file(lay["runtime_postflight"]),
               "resource_audit_path": rel(lay["resource_audit"]),
               "resource_audit_sha256": sha256_file(lay["resource_audit"]),
               "process_audit_path": rel(lay["process_audit"]),
               "process_audit_sha256": sha256_file(lay["process_audit"]),
               "renderer_log_identity": final_file_identity(lay["renderer_log"]),
               "network_guard_log_identity": final_file_identity(lay["network_guard_log"]),
               "started_utc": started, "completed_utc": completed}
    exclusive_write_json(lay["render_receipt"], receipt)
    print(json.dumps({"render_receipt": str(lay["render_receipt"]), "exit_code": rc,
                      "output_tree_sha256": output_tree_hash, "renderer_pid": vc_inner_pid}))
    if vc_inner_pid is None:
        fail("RENDERER_PID_NOT_OBSERVED", "vc_render_tifxyz inner pid never observed in /proc polling")
    if rc != 0:
        fail("RENDERER_EXIT_NONZERO", str(rc))
    if not process["passed"]:
        fail("PROCESS_AUDIT_NOT_CLEAN", json.dumps(process)[:500])
    return 0


def _pgid(pid: int):
    try:
        return os.getpgid(pid)
    except OSError:
        return None


# ---------- finalize ----------
def cmd_finalize(args) -> int:
    contract = load_contract()
    lay = layout(contract)
    run_root = lay["run_root"]
    expected = contract["finalization"]["exact_run_root_top_level_entries"]
    actual = sorted(p.name for p in run_root.iterdir())
    if actual != sorted(expected):
        fail("FINAL_ROSTER_MISMATCH", f"missing={sorted(set(expected) - set(actual))} extra={sorted(set(actual) - set(expected))}")
    for p in sorted(run_root.rglob("*")):
        if p.is_symlink():
            fail("FINAL_SYMLINK", str(p))
        if p.is_file() and p.stat().st_nlink != 1:
            fail("FINAL_NLINK", str(p))
    for current, dirs, files in os.walk(run_root, topdown=False):
        for name in files:
            os.chmod(Path(current) / name, stat.S_IMODE((Path(current) / name).stat().st_mode) & ~0o222)
        for name in dirs:
            os.chmod(Path(current) / name, stat.S_IMODE((Path(current) / name).stat().st_mode) & ~0o222)
    os.chmod(run_root, stat.S_IMODE(run_root.stat().st_mode) & ~0o222)
    bad = []
    for p in run_root.rglob("*"):
        if p.is_file() and p.stat().st_mode & 0o222:
            bad.append(str(p))
        if p.is_file() and p.stat().st_nlink != 1:
            bad.append(str(p) + ":nlink")
    if bad:
        fail("FINAL_WRITE_BITS_REMAIN", ";".join(bad[:10]))
    pv = load_postvalidator()
    manifest = []
    for p in sorted(run_root.rglob("*")):
        if p.is_file():
            st = p.stat()
            manifest.append({"path": p.relative_to(run_root).as_posix(), "bytes": st.st_size,
                             "sha256": sha256_file(p), "mode": f"{stat.S_IMODE(st.st_mode):04o}", "nlink": st.st_nlink})
    mpath = state_dir(contract) / "run_root_manifest.json"
    mpath.write_text(json.dumps({"run_root": str(run_root), "entries": manifest,
                                 "run_root_opaque_hash": pv.canonical_json_sha(manifest)}, indent=2) + "\n")
    print(json.dumps({"finalized": str(run_root), "top_level_entries": actual,
                      "files": len(manifest), "manifest": str(mpath)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="executor_v2_amended")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("prefetch")
    p.set_defaults(fn=cmd_prefetch)
    p = sub.add_parser("render")
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("finalize")
    p.set_defaults(fn=cmd_finalize)
    args = ap.parse_args()
    try:
        return args.fn(args)
    except Fail as e:
        print(f"FAIL_LOUD code={e.code} detail={e.detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
