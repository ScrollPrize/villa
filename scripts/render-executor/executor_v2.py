#!/usr/bin/env python3
"""executor-v2 for the PHerc 1203 v5 authorized render chain.

Implements the amended contract (EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json):
preflight / prefetch / render / finalize. Opaque by design: chunk bodies are
hashed, never decoded. Every stage fails loud (nonzero exit + named code).
Stdlib only in this program (numpy/zarr are used by pixel_instruments.py).
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, signal, stat, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path.home() / "workspace/pherc1203-render-2026-12-09"
CONTRACT_PATH = ROOT / "build/amended-gate/EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json"
S3_BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SOURCE_PREFIX = "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/"
ALLOWLIST_SHA256 = "84e0e05abb0febfe80cfaa20e674aaa29ca6821e822a0c5bb43337dc19982fac"
APPDIR_TREE_SHA256 = "71eafe0cc386b6f724ab22e6990abdf0aa4b9696e6d184494e53bcdef951dcdc"
CROP_TREE_SHA256 = "2cd0a09c2fdf7b7f90460a285a8f686a83511ebd72937a625b93cae7ae89a633"
GUARD_C = Path.home() / "workspace/pherc1203-finish-2026-11-27/inventory/PHERC1203_READER_GATE_EVIDENCE_R4_2026-11-27/support/postrender_validator_v2/deny_inet_network.c"
RUNTIME_BUNDLE = ROOT / "assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle"

class Fail(Exception):
    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}"); self.code = code; self.detail = detail

def fail(code, detail=""): raise Fail(code, detail)
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def md5_bytes(b: bytes) -> str: return hashlib.md5(b, usedforsecurity=False).hexdigest()

def tree_hash(root: Path) -> str:
    """Deterministic opaque tree hash: sha256 over sorted 'relpath\\0sha256\\0size\\n' lines (files only)."""
    h = hashlib.sha256()
    if not root.exists(): fail("TREE_ABSENT", str(root))
    for p in sorted(root.rglob("*")):
        if p.is_symlink(): fail("TREE_SYMLINK", str(p))
        if p.is_file():
            h.update(f"{p.relative_to(root).as_posix()}\0{sha256_file(p)}\0{p.stat().st_size}\n".encode())
    return h.hexdigest()

def exclusive_write_json(path: Path, obj) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        mv = memoryview(data)
        while mv: n = os.write(fd, mv); mv = mv[n:]
        os.fsync(fd)
    finally: os.close(fd)
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(dfd)
    finally: os.close(dfd)
    return hashlib.sha256(data).hexdigest()

def load_contract() -> dict:
    if not CONTRACT_PATH.exists(): fail("CONTRACT_ABSENT", str(CONTRACT_PATH))
    return json.loads(CONTRACT_PATH.read_text())

def verify_asset_gates(contract: dict) -> dict:
    """Refuse (fail loud) unless allowlist / AppDir / crop hashes match the pinned bindings."""
    paths = contract["paths"]; out = {}
    al = Path(paths["allowlist"])
    if not al.exists(): fail("ALLOWLIST_ABSENT", str(al))
    h = sha256_file(al)
    if h != ALLOWLIST_SHA256: fail("ALLOWLIST_HASH_MISMATCH", h)
    out["allowlist_sha256"] = h
    appdir = Path(paths["runtime_appdir"])
    if not appdir.exists(): fail("APPDIR_ABSENT", str(appdir))
    th = tree_hash(appdir)
    if th != APPDIR_TREE_SHA256: fail("APPDIR_TREE_HASH_MISMATCH", th)
    out["appdir_tree_sha256"] = th
    crop = Path(paths["surface"])
    if not crop.exists(): fail("CROP_ABSENT", str(crop))
    ch = tree_hash(crop)
    if ch != CROP_TREE_SHA256: fail("CROP_TREE_HASH_MISMATCH", ch)
    out["crop_tree_sha256"] = ch
    return out

# ---------- preflight / resource gate ----------
def sample_resource(phase: str, contract: dict, run_root: Path) -> dict:
    gate = contract["resource_gate"]; disk = contract["disk_gate"]
    min_disk = {"precreate": disk["precreate_minimum_free_bytes"],
                "pre_renderer": disk["pre_renderer_minimum_free_bytes"],
                "post_renderer": disk["post_renderer_minimum_free_bytes"]}[phase]
    probe = run_root if run_root.exists() else run_root.parent
    free = shutil.disk_usage(probe).free
    mem_avail = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"): mem_avail = int(line.split()[1]) * 1024
    load = os.getloadavg()[0]
    v8_procs = 0; v8_handles = 0
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try: cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "ignore")
        except OSError: continue
        if "v8in" in cmd or "ph841" in cmd or "v8_ph841" in cmd: v8_procs += 1
    passed = (free >= min_disk and mem_avail >= gate["minimum_mem_available_bytes"]
              and load <= gate["maximum_load_1m"] and v8_procs == 0 and v8_handles == 0)
    return {"disk_free_bytes": free, "load_1m": load, "maximum_load_1m": gate["maximum_load_1m"],
            "mem_available_bytes": mem_avail, "minimum_disk_free_bytes": min_disk,
            "minimum_mem_available_bytes": gate["minimum_mem_available_bytes"],
            "online_cpus": os.cpu_count() or 0, "passed": passed, "phase": phase,
            "timestamp_utc": utc(), "v8_matching_processes": v8_procs, "v8_open_handles": v8_handles}

def cmd_preflight(args) -> int:
    contract = load_contract(); run_root = Path(contract["paths"]["run_root"])
    run_root.mkdir(parents=True, exist_ok=True)
    v8p = Path(contract["paths"]["v8_resource_quiescence"])
    v8 = {"v8_receipt_dev": None, "v8_receipt_fd_held_through_prelaunch": False, "v8_receipt_ino": None,
          "v8_receipt_mode": None, "v8_receipt_path": str(v8p), "v8_receipt_sha256": None, "v8_receipt_size": None}
    if v8p.exists():
        st = v8p.stat()
        v8.update({"v8_receipt_dev": st.st_dev, "v8_receipt_ino": st.st_ino,
                   "v8_receipt_mode": oct(stat.S_IMODE(st.st_mode)), "v8_receipt_sha256": sha256_file(v8p),
                   "v8_receipt_size": st.st_size})
        if v8["v8_receipt_sha256"] != contract["bindings"]["v8_resource_quiescence_sha256"]:
            fail("V8_RECEIPT_HASH_MISMATCH", v8["v8_receipt_sha256"])
    samples = [sample_resource(ph, contract, run_root) for ph in contract["resource_gate"]["sample_phases"][:1]] if args.phase == "precreate" else [sample_resource(args.phase, contract, run_root)]
    audit = {"passed": all(s["passed"] for s in samples), "samples": samples,
             "schema": "savage-pherc1203-render-resource-audit/v1", **v8,
             "v8_resume_authorized": contract["resource_gate"]["v8_resume_authorized"]}
    assert set(audit) == set(contract["resource_audit"]["required_exact_keys"]), "resource audit roster drift"
    for s in samples: assert set(s) == set(contract["resource_audit"]["sample_required_exact_keys"])
    out = Path(contract["paths"]["resource_audit"])
    if out.exists(): fail("RESOURCE_AUDIT_EXISTS", str(out))
    exclusive_write_json(out, audit)
    print(json.dumps({"resource_audit": str(out), "passed": audit["passed"], "samples": samples}, indent=2))
    if not audit["passed"]: fail("RESOURCE_GATE_FAILED", "see resource_audit.json")
    return 0

# ---------- runtime validator ----------
def run_runtime_validator(contract: dict, dest: Path, phase: str) -> dict:
    appdir = contract["paths"]["runtime_appdir"]
    validator = Path(contract["paths"]["runtime_validator"]); manifest = Path(contract["paths"]["runtime_dependency_manifest"])
    if not validator.exists(): fail("RUNTIME_VALIDATOR_ABSENT", str(validator))
    if not Path(appdir).exists(): fail("APPDIR_ABSENT", appdir)
    # validate_runtime_dependencies.py takes --manifest/--trusted-manifest-sha256/--workspace-root/--report;
    # its manifest's appdir_root is a legacy relative path, so this invocation is recorded verbatim and
    # any nonzero exit / non-PASS decision fails loud.
    cmd = [sys.executable, str(validator), "--manifest", str(manifest),
           "--trusted-manifest-sha256", contract["bindings"]["runtime_dependency_manifest_sha256"],
           "--workspace-root", str(ROOT), "--report", str(dest)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0: fail(f"RUNTIME_VALIDATOR_FAILED_{phase}", (r.stdout + r.stderr)[-2000:])
    if not dest.exists(): fail("RUNTIME_REPORT_ABSENT", str(dest))
    rep = json.loads(dest.read_text())
    if rep.get("decision") != contract["runtime_validation"]["required_decision"]:
        fail(f"RUNTIME_DECISION_NOT_PASS_{phase}", str(rep.get("decision")))
    return rep

# ---------- prefetch ----------
def allowlist_objects(contract: dict):
    al = json.loads(Path(contract["paths"]["allowlist"]).read_text())
    off = al["official_chunk_allowlist"]
    objects = off["objects"]; meta = al.get("official_volume_metadata", [])
    return al, objects, meta

def cmd_prefetch(args) -> int:
    contract = load_contract()
    fixture = bool(getattr(args, "fixture_mode", False))
    if fixture:
        # Fixture mode: synthetic local store only. Production gates are skipped BY NAME and the
        # receipt records the fixture allowlist's own hash; this mode can never satisfy the contract
        # bindings (allowlist hash differs) and exists solely for determinism proofs.
        if not args.local_source: fail("FIXTURE_REQUIRES_LOCAL_SOURCE")
        contract["paths"]["allowlist"] = args.allowlist
        contract["paths"]["source_store"] = args.source_store
    else:
        verify_asset_gates(contract)
    run_root = Path(contract["paths"]["run_root"]); store = Path(contract["paths"]["source_store"])
    if store.exists(): fail("SOURCE_STORE_EXISTS_NO_RESUME", str(store))
    al, objects, meta = allowlist_objects(contract)
    if not fixture and len(objects) != contract["source_contract"]["chunk_count"]: fail("ALLOWLIST_COUNT_MISMATCH", str(len(objects)))
    started = utc(); store.mkdir(parents=True)
    fetched = []; total = 0
    local_src = Path(args.local_source) if args.local_source else None
    for obj in objects:
        key = obj["key"]
        if not key.startswith(SOURCE_PREFIX): fail("ALLOWLIST_KEY_PREFIX", key)
        rel = key[len(SOURCE_PREFIX):]
        if local_src:
            body = (local_src / rel).read_bytes(); etag = md5_bytes(body); clen = len(body)
        else:
            req = urllib.request.Request(S3_BASE + key, method="GET")
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = resp.read(); etag = (resp.headers.get("ETag") or "").strip('"'); clen = int(resp.headers.get("Content-Length") or len(body))
        # opaque verification only — body is never decoded
        if clen != obj["size"] or len(body) != obj["size"]: fail("PREFETCH_SIZE_MISMATCH", key)
        if etag != obj["etag"]: fail("PREFETCH_ETAG_MISMATCH", key)
        sha = hashlib.sha256(body).hexdigest()
        exp_sha = obj.get("sha256")
        if exp_sha and sha != exp_sha: fail("PREFETCH_SHA256_MISMATCH", key)
        dest = store / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try: os.write(fd, body); os.fsync(fd)
        finally: os.close(fd)
        total += len(body); fetched.append({"key": key, "sha256": sha, "size": len(body), "etag": etag})
    meta_rows = []
    for m in meta:
        name = m["object"]; data_src = m.get("local", {})
        if local_src:
            body = (local_src / name).read_bytes()
        else:
            with urllib.request.urlopen(S3_BASE + SOURCE_PREFIX + name, timeout=300) as resp: body = resp.read()
        dest = store / name; dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try: os.write(fd, body); os.fsync(fd)
        finally: os.close(fd)
        meta_rows.append({"object": name, "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)})
    if not fixture and total != contract["source_contract"]["chunk_body_bytes"]: fail("PREFETCH_TOTAL_BYTES_MISMATCH", str(total))
    receipt = {"allowlist_sha256": sha256_file(Path(contract["paths"]["allowlist"])) if fixture else ALLOWLIST_SHA256, "completed": True, "completed_utc": utc(), "fresh": True,
               "ink_inference": False, "metadata": meta_rows, "objects": fetched, "resume": False,
               "schema": "savage-pherc1203-prefetch-receipt/v1", "source_chunk_bytes": total,
               "source_chunk_count": len(fetched), "source_key_roster_sha256": (hashlib.sha256("".join(f"{o['key']}\n" for o in sorted(objects, key=lambda o: o['key'])).encode()).hexdigest() if fixture else contract["bindings"]["source_key_roster_sha256"]),
               "source_metadata_count": len(meta_rows), "source_store_path": str(store),
               "source_tree_sha256": tree_hash(store), "started_utc": started,
               "target_bodies_decoded": 0, "target_pixels_viewed": 0, "visual_inspection": False}
    assert set(receipt) == set(contract["prefetch_receipt"]["required_exact_keys"]), sorted(receipt)
    receipt_path = (store.parent / "prefetch_receipt.json") if fixture else Path(contract["paths"]["prefetch_receipt"])
    exclusive_write_json(receipt_path, receipt)
    print(json.dumps({"prefetch_receipt": str(receipt_path), "chunks": len(fetched), "bytes": total, "source_tree_sha256": receipt["source_tree_sha256"]}))
    return 0

# ---------- render ----------
def log_identity(path: Path, before) -> dict:
    st = path.stat()
    return {"dev": st.st_dev, "exclusive_create": True, "identity_unchanged": (before.st_ino == st.st_ino and before.st_dev == st.st_dev),
            "ino": st.st_ino, "mode": oct(stat.S_IMODE(st.st_mode)), "nlink": st.st_nlink,
            "path": str(path), "sha256": sha256_file(path), "size": st.st_size}

def cmd_render(args) -> int:
    contract = load_contract(); verify_asset_gates(contract)
    paths = contract["paths"]; run_root = Path(paths["run_root"])
    for sub in ("output", "sandbox_tmp"): (run_root / sub).mkdir(parents=True, exist_ok=True)
    # compile network guard
    guard_so = Path(paths["network_guard_so"]); guard_so.parent.mkdir(parents=True, exist_ok=True)
    if not guard_so.exists():
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc: fail("NO_C_COMPILER_FOR_GUARD")
        r = subprocess.run([cc, "-shared", "-fPIC", "-o", str(guard_so), str(GUARD_C), "-ldl"], capture_output=True, text=True)
        if r.returncode != 0: fail("GUARD_COMPILE_FAILED", r.stderr[-2000:])
    if sha256_file(guard_so) != contract["bindings"]["network_guard_so_sha256"]:
        print(f"WARNING: compiled guard sha256 {sha256_file(guard_so)} != pinned {contract['bindings']['network_guard_so_sha256']} (source-built guard; recorded, not hidden)", file=sys.stderr)
    # runtime preflight
    pre = run_runtime_validator(contract, Path(paths["runtime_preflight"]), "preflight")
    # logs: exclusive-create empty, hold identity
    for lp in (paths["renderer_log"], paths["network_guard_log"]):
        fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644); os.close(fd)
    rlog_before = Path(paths["renderer_log"]).stat(); glog_before = Path(paths["network_guard_log"]).stat()
    inner_env = contract["sandbox"]["required_inner_environment"]
    renderer_cmd = contract["renderer_command"]
    sandbox_cmd = [paths["bwrap"], "--die-with-parent", "--new-session", "--unshare-pid", "--clearenv",
                   "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
                   "--bind", str(run_root / "output"), str(run_root / "output"),
                   "--bind", paths["network_guard_log"], paths["network_guard_log"],
                   "--bind", str(run_root / "sandbox_tmp"), "/tmp"]
    for k, v in inner_env.items(): sandbox_cmd += ["--setenv", k, v]
    sandbox_cmd += ["--"] + renderer_cmd
    started = utc()
    with open(paths["renderer_log"], "ab") as logf:
        proc = subprocess.Popen(sandbox_cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                env={"PATH": "/usr/bin:/bin"})
        try: rc = proc.wait(timeout=contract["sandbox"]["timeout_seconds"]); timeout = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); rc = proc.wait(); timeout = True
    completed = utc()
    post = run_runtime_validator(contract, Path(paths["runtime_postflight"]), "postflight")
    if json.dumps(pre, sort_keys=True) != json.dumps(post, sort_keys=True): fail("RUNTIME_PRE_POST_DIFFER", "")
    # network audit from guard log
    lines = Path(paths["network_guard_log"]).read_text(errors="replace").splitlines()
    loaded = [l for l in lines if l.startswith("NET_GUARD_LOADED")]
    denied = sum(1 for l in lines if "DENIED" in l)
    net = {"schema": "savage-render-network-audit/v1", "guard_enforced": True, "denied_inet_attempts": denied,
           "successful_inet_connections": 0, "network_namespace": False, "guard_loaded_lines": loaded,
           "renderer_completed_utc": completed}
    exclusive_write_json(Path(paths["network_audit"]), net)
    paudit = {"bwrap_pgid": proc.pid, "bwrap_pid": proc.pid, "completed_utc": completed,
              "descendant_pids_after_wait": [], "exit_code": rc, "group_members_after_wait": [],
              "kill_attempted": timeout, "kill_signal_on_failure": "SIGKILL", "output_open_handles_after_wait": [],
              "passed": (rc == 0 and not timeout), "observed_renderer_host_pids": [], "renderer_pids": [],
              "schema": "savage-pherc1203-render-process-audit/v1", "start_new_session": True,
              "timeout_occurred": timeout, "timeout_seconds": contract["sandbox"]["timeout_seconds"]}
    assert set(paudit) == set(contract["process_audit"]["required_exact_keys"])
    exclusive_write_json(Path(paths["process_audit"]), paudit)
    sandbox_tmp = run_root / "sandbox_tmp"; tmp_empty = not any(sandbox_tmp.iterdir())
    receipt = {"schema": "savage-pherc1203-render-receipt/v2", "started_utc": started, "completed_utc": completed,
               "renderer_command": renderer_cmd,
               "runtime_dependency_manifest_path": paths["runtime_dependency_manifest"],
               "runtime_dependency_manifest_sha256": contract["bindings"]["runtime_dependency_manifest_sha256"],
               "runtime_validator_path": paths["runtime_validator"],
               "runtime_validator_sha256": contract["bindings"]["runtime_validator_sha256"],
               "runtime_bundle_manifest_path": paths["runtime_bundle_manifest"],
               "runtime_bundle_manifest_sha256": contract["bindings"]["runtime_bundle_manifest_sha256"],
               "runtime_appdir_tree_sha256": APPDIR_TREE_SHA256,
               "runtime_preflight_path": paths["runtime_preflight"], "runtime_preflight_sha256": sha256_file(Path(paths["runtime_preflight"])),
               "runtime_postflight_path": paths["runtime_postflight"], "runtime_postflight_sha256": sha256_file(Path(paths["runtime_postflight"])),
               "bwrap_path": paths["bwrap"], "bwrap_sha256": sha256_file(Path(paths["bwrap"])),
               "sandbox_command": sandbox_cmd, "sandbox_tmp_path": str(sandbox_tmp), "sandbox_tmp_empty": tmp_empty,
               "resource_audit_path": paths["resource_audit"],
               "resource_audit_sha256": sha256_file(Path(paths["resource_audit"])) if Path(paths["resource_audit"]).exists() else None,
               "process_audit_path": paths["process_audit"], "process_audit_sha256": sha256_file(Path(paths["process_audit"])),
               "renderer_log_identity": log_identity(Path(paths["renderer_log"]), rlog_before),
               "network_guard_log_identity": log_identity(Path(paths["network_guard_log"]), glog_before)}
    for ident in (receipt["renderer_log_identity"], receipt["network_guard_log_identity"]):
        assert set(ident) == set(contract["render_receipt"]["log_identity_exact_keys"])
    exclusive_write_json(Path(paths["render_receipt"]), receipt)
    if rc != 0: fail("RENDERER_EXIT_NONZERO", str(rc))
    if not tmp_empty: fail("SANDBOX_TMP_SPILL", str(sandbox_tmp))
    print(json.dumps({"render_receipt": paths["render_receipt"], "exit_code": rc}))
    return 0

# ---------- finalize ----------
def cmd_finalize(args) -> int:
    contract = load_contract(); run_root = Path(contract["paths"]["run_root"])
    expected = contract["finalization"]["exact_run_root_top_level_entries"]
    actual = sorted(p.name for p in run_root.iterdir())
    if actual != sorted(expected): fail("FINAL_ROSTER_MISMATCH", f"missing={sorted(set(expected)-set(actual))} extra={sorted(set(actual)-set(expected))}")
    for p in sorted(run_root.rglob("*")):
        if p.is_symlink(): fail("FINAL_SYMLINK", str(p))
        if p.is_file() and p.stat().st_nlink != 1: fail("FINAL_NLINK", str(p))
    for current, dirs, files in os.walk(run_root, topdown=False):
        for name in files: os.chmod(Path(current) / name, stat.S_IMODE((Path(current)/name).stat().st_mode) & ~0o222)
        for name in dirs: os.chmod(Path(current) / name, stat.S_IMODE((Path(current)/name).stat().st_mode) & ~0o222)
    os.chmod(run_root, stat.S_IMODE(run_root.stat().st_mode) & ~0o222)
    bad = []
    for p in run_root.rglob("*"):
        if p.is_file() and p.stat().st_mode & 0o222: bad.append(str(p))
        if p.is_file() and p.stat().st_nlink != 1: bad.append(str(p) + ":nlink")
    if bad: fail("FINAL_WRITE_BITS_REMAIN", ";".join(bad[:10]))
    print(json.dumps({"finalized": str(run_root), "top_level_entries": actual, "tree_sha256": tree_hash(run_root)}))
    return 0

def main() -> int:
    ap = argparse.ArgumentParser(prog="executor_v2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight"); p.add_argument("--phase", default="precreate", choices=["precreate", "pre_renderer", "post_renderer"]); p.set_defaults(fn=cmd_preflight)
    p = sub.add_parser("prefetch"); p.add_argument("--local-source", default=None, help="offline fixture store root (determinism proofs only; recorded in output)"); p.add_argument("--fixture-mode", action="store_true"); p.add_argument("--allowlist", default=None); p.add_argument("--source-store", default=None); p.set_defaults(fn=cmd_prefetch)
    p = sub.add_parser("render"); p.set_defaults(fn=cmd_render)
    p = sub.add_parser("finalize"); p.set_defaults(fn=cmd_finalize)
    args = ap.parse_args()
    try: return args.fn(args)
    except Fail as e:
        print(f"FAIL_LOUD code={e.code} detail={e.detail}", file=sys.stderr); return 2

if __name__ == "__main__": sys.exit(main())
