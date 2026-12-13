#!/usr/bin/env python3
"""Determinism proof (SPEC C13 / Box 5 closing measurement), fixture form.

AppDir is ABSENT from build/assets/ at build time, so the renderer-in-the-loop
proof is PENDING the AppDir. What runs here: the executor's prefetch+receipt
pipeline twice against a local fixture store (synthetic zarr volume with the
contract's chunking style, random bytes — never target data), plus extraction
of the evidence mesh (ph1203/mesh/) whose hashes are recorded.
"""
import hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import zarr

HERE = Path(__file__).parent
PY = Path.home() / "workspace/pherc1203-render-2026-12-09/build/work/lane-venv/bin/python"
WORK = HERE / "determinism_fixture"
ZIP = Path.home() / "workspace/night-deposit-2026-11-27/k-archive/extracted/content/library/PHERC1203_EXACT_MESH_AND_RENDER_2026-11-27.zip"
PREFIX = "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file(): h.update(f"{p.relative_to(root).as_posix()}\0{sha(p)}\0{p.stat().st_size}\n".encode())
    return h.hexdigest()

if WORK.exists(): shutil.rmtree(WORK)
WORK.mkdir(parents=True)
rng = np.random.default_rng(20261209)
# synthetic fixture volume: contract chunking style, small spatial extent
arr = rng.integers(0, 256, size=(4, 256, 256), dtype=np.uint8)
vol = WORK / "fixture_volume.zarr"
z = zarr.open(str(vol), mode="w", shape=arr.shape, chunks=(4, 128, 128), dtype="|u1", compressor=None, dimension_separator="/")
z[:] = arr
# local 'remote' store mirroring S3 layout
remote = WORK / "remote"
objects = []
for p in sorted(vol.rglob("*")):
    if p.is_file():
        rel = p.relative_to(vol).as_posix()
        dest = remote / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        body = p.read_bytes()
        if "/" in rel and not rel.startswith("."):  # chunk bodies only (zarr v2 array chunks: "0/0/0" style)
            objects.append({"key": PREFIX + rel, "etag": hashlib.md5(body, usedforsecurity=False).hexdigest(),
                            "etag_is_singlepart_md5": True, "size": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                            "last_modified": "synthetic", "url": "fixture://" + rel})
for synth_name, synth_body in [(".zattrs", b"{}\n"), (".zgroup", b'{"zarr_format":2}\n')]:
    (remote / synth_name).write_bytes(synth_body)
meta = []
for name in [".zattrs", ".zgroup", ".zarray"]:
    body = (remote / name).read_bytes()
    meta.append({"object": name, "binding_equal": True, "binding_mode": "byte_exact",
                 "local": {"path": name, "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)},
                 "official": {"etag": hashlib.md5(body, usedforsecurity=False).hexdigest(), "last_modified": "synthetic",
                              "sha256": hashlib.sha256(body).hexdigest(), "size": len(body), "url": "fixture://" + name},
                 "semantic_json": None})
# metadata.json is part of the production roster; the fixture volume has none — synthesize one remote-side
(remote / "metadata.json").write_bytes(b'{"fixture":true}\n')
mb = (remote / "metadata.json").read_bytes()
meta.append({"object": "metadata.json", "binding_equal": True, "binding_mode": "byte_exact",
             "local": {"path": "metadata.json", "sha256": hashlib.sha256(mb).hexdigest(), "size": len(mb)},
             "official": {"etag": hashlib.md5(mb, usedforsecurity=False).hexdigest(), "last_modified": "synthetic",
                          "sha256": hashlib.sha256(mb).hexdigest(), "size": len(mb), "url": "fixture://metadata.json"},
             "semantic_json": None})
keys_hash = hashlib.sha256("".join(f"{o['key']}\n" for o in sorted(objects, key=lambda o: o['key'])).encode()).hexdigest()
allowlist = {"schema": "savage-pherc1203-renderer-exact-chunk-allowlist/v2", "status": "FIXTURE_ONLY_NOT_PRODUCTION",
             "official_chunk_allowlist": {"count": len(objects), "keys_sha256_lf_terminated": keys_hash, "objects": objects},
             "official_volume_metadata": meta}
al_path = WORK / "fixture_allowlist.json"; al_path.write_text(json.dumps(allowlist, indent=2) + "\n")

# evidence mesh extraction (record only)
mesh_dir = WORK / "mesh"
with zipfile.ZipFile(ZIP) as zf: zf.extractall(WORK / "mesh_zip")
mesh_files = {p.relative_to(WORK / "mesh_zip").as_posix(): sha(p) for p in sorted((WORK / "mesh_zip/ph1203/mesh").rglob("*")) if p.is_file()}

runs = []
for i in (1, 2):
    store = WORK / f"run{i}" / "source_volume.zarr"
    cmd = [str(PY), str(HERE / "executor_v2.py"), "prefetch", "--fixture-mode", "--local-source", str(remote),
           "--allowlist", str(al_path), "--source-store", str(store)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: print(r.stdout, r.stderr); sys.exit(f"prefetch run{i} failed rc={r.returncode}")
    receipt = json.loads((WORK / f"run{i}" / "prefetch_receipt.json").read_text())
    runs.append({"run": i, "store_tree_sha256": tree_hash(store), "receipt_source_tree_sha256": receipt["source_tree_sha256"],
                 "objects_roster_sha256": hashlib.sha256(json.dumps(receipt["objects"], sort_keys=True).encode()).hexdigest(),
                 "chunk_count": receipt["source_chunk_count"], "chunk_bytes": receipt["source_chunk_bytes"]})
proof = {"schema": "pherc1203-determinism-proof/v1", "mode": "prefetch_pipeline_fixture",
         "renderer_in_loop": False,
         "renderer_in_loop_status": "PENDING_APPDIR — build/assets/vc3d-appdir/ absent at build time; renderer-in-the-loop two-run proof not run",
         "fixture_volume": {"shape": list(arr.shape), "chunks": [4, 128, 128], "dtype": "|u1", "compressor": None,
                            "chunk_objects": len(objects)},
         "evidence_mesh_zip": str(ZIP), "evidence_mesh_files_sha256": mesh_files,
         "runs": runs,
         "byte_identical": runs[0]["store_tree_sha256"] == runs[1]["store_tree_sha256"] and runs[0]["objects_roster_sha256"] == runs[1]["objects_roster_sha256"],
         "target_data_used": False}
out = HERE / "DETERMINISM-PROOF.json"; out.write_text(json.dumps(proof, indent=2) + "\n")
print(json.dumps(proof, indent=2))
