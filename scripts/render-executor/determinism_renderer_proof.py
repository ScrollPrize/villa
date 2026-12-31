#!/usr/bin/env python3
"""Renderer-determinism proof for the PHerc 1203 scrolls lane.

SYNTHETIC fixture data only ($0, CPU-local). Builds a tiny seeded OME-Zarr
volume + a tiny synthetic tifxyz mesh, runs the staged VC3D AppDir's
vc_render_tifxyz TWICE through the same bwrap sandbox construction the
executor (executor_v2.py cmd_render) uses, and compares the two output
stores byte-for-byte (executor tree_hash algorithm: sha256 over sorted
'relpath\\0sha256\\0size\\n' lines).

Renderer invocation mirrors contract renderer_command argument values
(data-independent ones verbatim): AppRun vc_render_tifxyz --scale 1
--group-idx 0 --num-slices 31 --slice-step 1 --surface-interpolation bicubic
--voxel-size 9.362 --voxel-unit micrometer --zarr-compressor none --pyramid 0.
Only --volume / --segmentation / --zarr-output point at the synthetic fixture
and the per-run fresh output dirs.

Also attempts the runtime-dependency validator exactly as executor_v2.py
run_runtime_validator invokes it, and records the outcome verbatim.

Run with the lane venv python (has zarr/numpy/tifffile):
  ~/workspace/pherc1203-render-2026-12-09/build/work/lane-venv/bin/python determinism_renderer_proof.py
Outputs: DETERMINISM-RENDERER-PROOF.json + DETERMINISM-RENDERER-REPORT.md
next to this script, scratch under ./determinism_fixture/.
"""
from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "workspace/pherc1203-render-2026-12-09"
APPDIR = ROOT / "build/assets/vc3d-appdir"
GUARD_SO = ROOT / "build/amended-gate/deny_inet_network.so"
GUARD_C = Path.home() / "workspace/pherc1203-finish-2026-11-27/inventory/PHERC1203_READER_GATE_EVIDENCE_R4_2026-11-27/support/postrender_validator_v2/deny_inet_network.c"
BWRAP = "/usr/bin/bwrap"
WORK = HERE / "determinism_fixture"
VOL_SHAPE = (48, 80, 112)      # z, y, x
VOL_CHUNKS = (16, 32, 32)
MESH_ROWS, MESH_COLS = 20, 28
SEED = 1203
TIMEOUT = 900

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            h.update(f"{p.relative_to(root).as_posix()}\0{sha256_file(p)}\0{p.stat().st_size}\n".encode())
    return h.hexdigest()

def roster(root: Path) -> list[dict]:
    return [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "size": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file()]

def build_fixture() -> dict:
    import numpy as np, tifffile, zarr
    if WORK.exists(): shutil.rmtree(WORK)
    vol_dir = WORK / "fixture_volume.zarr"; mesh_dir = WORK / "fixture_mesh.tifxyz"
    rng = np.random.default_rng(SEED)
    data = rng.integers(0, 256, size=VOL_SHAPE, dtype=np.uint8)
    store = zarr.DirectoryStore(str(vol_dir))
    grp = zarr.group(store=store, overwrite=True)
    arr = grp.create_dataset("0", data=data, chunks=VOL_CHUNKS, dtype="|u1",
                             compressor=None, fill_value=0, overwrite=True)
    # OME-NGFF 0.4 multiscales metadata shape (mirrors production volume's
    # metadata roster: .zattrs, .zgroup, 0/.zarray, metadata.json)
    grp.attrs["multiscales"] = [{
        "version": "0.4", "name": "synthetic-fixture",
        "axes": [{"name": "z", "type": "space", "unit": "micrometer"},
                 {"name": "y", "type": "space", "unit": "micrometer"},
                 {"name": "x", "type": "space", "unit": "micrometer"}],
        "datasets": [{"path": "0", "coordinateTransformations":
                      [{"type": "scale", "scale": [9.362, 9.362, 9.362]}]}],
        "coordinateTransformations": [{"type": "scale", "scale": [9.362, 9.362, 9.362]}],
        "type": "gaussian", "metadata": {"method": "synthetic-seeded-rng", "version": "0"}}]
    (vol_dir / "metadata.json").write_text(json.dumps(
        {"synthetic": True, "seed": SEED, "shape_zyx": list(VOL_SHAPE),
         "note": "determinism fixture only; not target data"}, indent=2) + "\n")
    # Synthetic tifxyz mesh: gently wavy sheet fully inside the volume.
    rr, cc = np.mgrid[0:MESH_ROWS, 0:MESH_COLS].astype(np.float32)
    x = 12.0 + cc * 3.2 + 1.5 * np.sin(rr / 3.0)
    y = 10.0 + rr * 3.0 + 1.5 * np.cos(cc / 4.0)
    z = 24.0 + 3.0 * np.sin(cc / 5.0) + 2.0 * np.cos(rr / 4.0)
    mesh_dir.mkdir(parents=True)
    # metadata=None: match the canonical crop's bare TIFF tag set (VC-written
    # files carry no ImageDescription/resolution/software tags; the loader
    # rejected the tifffile-default tag set with 'Error loading').
    tifffile.imwrite(mesh_dir / "x.tif", x.astype(np.float32), metadata=None)
    tifffile.imwrite(mesh_dir / "y.tif", y.astype(np.float32), metadata=None)
    tifffile.imwrite(mesh_dir / "z.tif", z.astype(np.float32), metadata=None)
    tifffile.imwrite(mesh_dir / "generations.tif", np.ones((MESH_ROWS, MESH_COLS), dtype=np.uint16), metadata=None)
    # meta.json is REQUIRED by the VC tifxyz loader (diagnosed 2026-12-12:
    # without it the renderer exits 1 with 'Error loading: <seg dir>' — the
    # staged canonical_crop_v5.tifxyz, which has no meta.json, is rejected
    # identically against this fixture volume; with meta.json modeled on the
    # evidence mesh's meta.json the same mesh renders, rc=0).
    meta = {"format": "tifxyz", "type": "seg", "uuid": "synthetic-fixture",
            "scale": [0.05, 0.05], "seed": [0.0, 0.0, 0.0], "max_gen": 1,
            "area_cm2": 0.0, "area_vx2": 0.0,
            "bbox": [[float(x.min()), float(y.min()), float(z.min())],
                     [float(x.max()), float(y.max()), float(z.max())]],
            "date_last_modified": "20261212000000000", "elapsed_time_s": 0.0}
    (mesh_dir / "meta.json").write_text(json.dumps(meta, indent=4) + "\n")
    return {"volume_path": str(vol_dir), "volume_tree_sha256": tree_hash(vol_dir),
            "volume_shape_zyx": list(VOL_SHAPE), "volume_chunks_zyx": list(VOL_CHUNKS),
            "mesh_path": str(mesh_dir), "mesh_tree_sha256": tree_hash(mesh_dir),
            "mesh_nodes": [MESH_ROWS, MESH_COLS],
            "mesh_coord_ranges": {"x": [float(x.min()), float(x.max())],
                                  "y": [float(y.min()), float(y.max())],
                                  "z": [float(z.min()), float(z.max())]},
            "seed": SEED}

def ensure_guard() -> dict:
    if not GUARD_SO.exists():
        cc = shutil.which("cc") or shutil.which("gcc")
        r = subprocess.run([cc, "-shared", "-fPIC", "-o", str(GUARD_SO), str(GUARD_C), "-ldl"],
                           capture_output=True, text=True)
        if r.returncode != 0: raise SystemExit(f"GUARD_COMPILE_FAILED: {r.stderr[-1000:]}")
    return {"guard_so": str(GUARD_SO), "guard_so_sha256": sha256_file(GUARD_SO),
            "contract_pinned_guard_sha256": "14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824",
            "matches_pinned": sha256_file(GUARD_SO) == "14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824"}

def run_once(fixture: dict, guard: dict, label: str) -> dict:
    run_root = WORK / label
    out_dir = run_root / "output"; tmp_dir = run_root / "sandbox_tmp"
    out_dir.mkdir(parents=True); tmp_dir.mkdir(parents=True)
    rlog = run_root / "renderer.log"; glog = run_root / "network_guard.log"
    for lp in (rlog, glog):
        fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644); os.close(fd)
    out_store = out_dir / "surface.zarr"
    renderer_cmd = [str(APPDIR / "AppRun"), "vc_render_tifxyz",
                    "--volume", fixture["volume_path"],
                    "--segmentation", fixture["mesh_path"],
                    "--scale", "1", "--group-idx", "0", "--num-slices", "31",
                    "--slice-step", "1", "--surface-interpolation", "bicubic",
                    "--voxel-size", "9.362", "--voxel-unit", "micrometer",
                    "--zarr-output", str(out_store),
                    "--zarr-compressor", "none", "--pyramid", "0"]
    inner_env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                 "TMPDIR": "/tmp", "XDG_CACHE_HOME": "/tmp/xdg",
                 "LD_PRELOAD": str(GUARD_SO), "SAVAGE_NET_GUARD_LOG": str(glog)}
    sandbox_cmd = [BWRAP, "--die-with-parent", "--new-session", "--unshare-pid", "--clearenv",
                   "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
                   "--bind", str(out_dir), str(out_dir),
                   "--bind", str(glog), str(glog),
                   "--bind", str(tmp_dir), "/tmp"]
    for k, v in inner_env.items(): sandbox_cmd += ["--setenv", k, v]
    sandbox_cmd += ["--"] + renderer_cmd
    t0 = time.time()
    with open(rlog, "ab") as logf:
        proc = subprocess.Popen(sandbox_cmd, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        try: rc = proc.wait(timeout=TIMEOUT); timed_out = False
        except subprocess.TimeoutExpired:
            import signal; os.killpg(proc.pid, signal.SIGKILL); rc = proc.wait(); timed_out = True
    elapsed = time.time() - t0
    log_text = rlog.read_text(errors="replace")
    guard_text = glog.read_text(errors="replace")
    result = {"label": label, "exit_code": rc, "timed_out": timed_out,
              "elapsed_s": round(elapsed, 2), "sandbox_command": sandbox_cmd,
              "renderer_command": renderer_cmd,
              "renderer_log_tail": log_text.splitlines()[-25:],
              "renderer_log_sha256": sha256_file(rlog),
              "network_guard_log_lines": guard_text.splitlines(),
              "sandbox_tmp_empty_after": not any(tmp_dir.iterdir()),
              "output_store": str(out_store), "output_exists": out_store.exists()}
    if out_store.exists():
        result["output_tree_sha256"] = tree_hash(out_store)
        result["output_roster"] = roster(out_store)
    return result

def compare(r1: dict, r2: dict) -> dict:
    import numpy as np, zarr
    out = {"byte_identical": False}
    if not (r1.get("output_exists") and r2.get("output_exists")):
        out["reason"] = "output store missing in at least one run"; return out
    ros1 = {e["path"]: e for e in r1["output_roster"]}; ros2 = {e["path"]: e for e in r2["output_roster"]}
    diffs = []
    for p in sorted(set(ros1) | set(ros2)):
        if p not in ros1 or p not in ros2 or ros1[p]["sha256"] != ros2[p]["sha256"] or ros1[p]["size"] != ros2[p]["size"]:
            diffs.append(p)
    out["tree_hash_run1"] = r1["output_tree_sha256"]; out["tree_hash_run2"] = r2["output_tree_sha256"]
    out["differing_files"] = diffs
    out["byte_identical"] = (not diffs and r1["output_tree_sha256"] == r2["output_tree_sha256"])
    # pixel-level check on the data array
    try:
        a1 = zarr.open_array(r1["output_store"] + "/0", mode="r")[:]
        a2 = zarr.open_array(r2["output_store"] + "/0", mode="r")[:]
        out["output_array_shape"] = list(a1.shape); out["output_dtype"] = str(a1.dtype)
        out["nonzero_voxels_run1"] = int((a1 != 0).sum()); out["nonzero_voxels_run2"] = int((a2 != 0).sum())
        out["max_abs_pixel_diff"] = int(np.abs(a1.astype(int) - a2.astype(int)).max()) if a1.shape == a2.shape else None
    except Exception as e:
        out["array_check_error"] = f"{type(e).__name__}: {e}"
    return out

def runtime_validator_attempt() -> dict:
    bundle = ROOT / "assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle"
    validator = bundle / "validate_runtime_dependencies.py"; manifest = bundle / "RUNTIME_DEPENDENCY_MANIFEST.json"
    report = WORK / "runtime_validator_report.json"
    cmd = [sys.executable, str(validator), "--manifest", str(manifest),
           "--trusted-manifest-sha256", "d6bc79d3ea27c7040bc8542430473baa9f59ae14f84a529379298ac68a95709e",
           "--workspace-root", str(ROOT), "--report", str(report)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res = {"command": cmd, "exit_code": r.returncode,
           "stdout_tail": r.stdout.splitlines()[-15:], "stderr_tail": r.stderr.splitlines()[-15:],
           "report_exists": report.exists(), "decision": None,
           "required_decision": "PASS_RUNTIME_IDENTITY_ONLY", "passed": False}
    if report.exists():
        try:
            rep = json.loads(report.read_text()); res["decision"] = rep.get("decision")
            res["report_keys"] = sorted(rep.keys())
            from collections import Counter
            res["appdir_entry_count"] = rep.get("appdir_entry_count")
            res["fatal_count"] = rep.get("fatal_count")
            res["fatal_code_counts"] = dict(Counter(rep.get("fatal_codes", [])))
            res["resolved_appdir_expected_by_validator"] = str(ROOT / "recovery_run/target_rebuild/squashfs-root")
            res["legacy_path_mismatch"] = (
                "Validator resolves the AppDir as <workspace-root>/recovery_run/target_rebuild/squashfs-root "
                "from the manifest's appdir_root='recovery_run/target_rebuild/squashfs-root' and hard-codes the "
                "runtime_path_chain workspace_root/recovery_run/target_rebuild/squashfs-root (frozen /workspace/scratch/66c951800dcb layout). "
                "The staged AppDir lives at build/assets/vc3d-appdir, so the validator sees an absent AppDir "
                "(appdir_entry_count=0, APPDIR_MISSING_OR_LINKED) plus host external-identity drift vs the frozen "
                "machine's paths. It cannot produce PASS_RUNTIME_IDENTITY_ONLY against the fresh layout without "
                "editing the bundle/validator (not done, per task).")
            for k in ("failures", "errors", "appdir_path", "appdir_root"):
                if k in rep: res[k] = rep[k]
            res["passed"] = rep.get("decision") == "PASS_RUNTIME_IDENTITY_ONLY"
        except Exception as e: res["report_parse_error"] = str(e)
    return res

def main() -> int:
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fixture = build_fixture()
    guard = ensure_guard()
    runs = [run_once(fixture, guard, "run1"), run_once(fixture, guard, "run2")]
    cmp = compare(runs[0], runs[1])
    validator = runtime_validator_attempt()
    proof = {"schema": "savage-pherc1203-renderer-determinism-proof/v1",
             "started_utc": started,
             "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "synthetic_fixture_only": True, "target_data_touched": False,
             "renderer_binary": str(APPDIR / "usr/bin/vc_render_tifxyz"),
             "renderer_binary_sha256": sha256_file(APPDIR / "usr/bin/vc_render_tifxyz"),
             "bwrap_sha256": sha256_file(Path(BWRAP)),
             "fixture": fixture, "network_guard": guard,
             "evidence_mesh_used": False,
             "evidence_mesh_note": ("Evidence mesh (PHERC1203_EXACT_MESH_AND_RENDER zip) spans the full "
                                    "production volume: 210x174 nodes, x to 5351.2, y to 3482.7, z to 8270.0 "
                                    "voxels. A synthetic volume around it cannot be tiny, so a synthetic "
                                    "mesh was generated instead (see fixture.mesh_coord_ranges)."),
             "runs": runs, "comparison": cmp, "runtime_validator": validator,
             "verdict_byte_identical": cmp.get("byte_identical", False)}
    (HERE / "DETERMINISM-RENDERER-PROOF.json").write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n")
    lines = ["# Renderer Determinism Proof — PHerc 1203 (synthetic fixture)", "",
             f"- Started (UTC): {started}",
             f"- Renderer: `{proof['renderer_binary']}` sha256 `{proof['renderer_binary_sha256']}`",
             f"- Fixture volume: shape {fixture['volume_shape_zyx']} chunks {fixture['volume_chunks_zyx']} seed {SEED}, tree `{fixture['volume_tree_sha256']}`",
             f"- Fixture mesh: {MESH_ROWS}x{MESH_COLS} synthetic wavy sheet (evidence mesh NOT used: it spans the full production volume — x≤5351.2, y≤3482.7, z≤8270.0 — incompatible with a tiny synthetic volume)",
             f"- Network guard: `{guard['guard_so']}` sha256 `{guard['guard_so_sha256']}` (contract-pinned {guard['contract_pinned_guard_sha256']}, match={guard['matches_pinned']}; executor only warns on this mismatch)",
             ""]
    for r in runs:
        lines += [f"## {r['label']}", f"- exit_code: {r['exit_code']}  timed_out: {r['timed_out']}  elapsed_s: {r['elapsed_s']}",
                  f"- output tree sha256: {r.get('output_tree_sha256')}", f"- sandbox_tmp empty after: {r['sandbox_tmp_empty_after']}",
                  f"- guard log lines: {r['network_guard_log_lines']}",
                  "- renderer log tail:", "```"] + r["renderer_log_tail"] + ["```", ""]
    lines += ["## Comparison",
              f"- byte_identical: **{cmp.get('byte_identical')}**",
              f"- tree hashes: run1 `{cmp.get('tree_hash_run1')}` / run2 `{cmp.get('tree_hash_run2')}`",
              f"- output array: shape {cmp.get('output_array_shape')} dtype {cmp.get('output_dtype')}, nonzero run1={cmp.get('nonzero_voxels_run1')} run2={cmp.get('nonzero_voxels_run2')}, max_abs_pixel_diff={cmp.get('max_abs_pixel_diff')}",
              f"- differing files: {cmp.get('differing_files')}", "",
              "## Runtime validator",
              f"- exit_code: {validator['exit_code']}  decision: {validator['decision']}  required: PASS_RUNTIME_IDENTITY_ONLY  passed: {validator['passed']}",
              f"- stderr tail: {validator['stderr_tail']}",
              f"- appdir_entry_count seen by validator: {validator.get('appdir_entry_count')}  fatal_count: {validator.get('fatal_count')}",
              f"- fatal code counts: {validator.get('fatal_code_counts')}",
              f"- exact mismatch: {validator.get('legacy_path_mismatch')}",
              "- NOTE (diagnosed during fixture build): the staged canonical_crop_v5.tifxyz has NO meta.json and the renderer rejects it with 'Error loading' against the fixture volume; the tifxyz loader requires meta.json in the segmentation directory.", "",
              "## Verdict",
              ("MEASURED byte-identical across two fresh sandboxed runs." if cmp.get("byte_identical")
               else "NOT byte-identical or a run failed — see comparison/runs above for the exact difference.")]
    (HERE / "DETERMINISM-RENDERER-REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"byte_identical": cmp.get("byte_identical"),
                      "exit_codes": [r["exit_code"] for r in runs],
                      "tree1": cmp.get("tree_hash_run1"), "tree2": cmp.get("tree_hash_run2"),
                      "validator_decision": validator["decision"], "validator_rc": validator["exit_code"]}, indent=2))
    return 0 if (cmp.get("byte_identical") and all(r["exit_code"] == 0 for r in runs)) else 1

if __name__ == "__main__":
    sys.exit(main())
