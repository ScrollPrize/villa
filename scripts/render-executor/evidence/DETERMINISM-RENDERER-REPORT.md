# Renderer Determinism Proof — PHerc 1203 (synthetic fixture)

- Started (UTC): 2026-12-13T05:46:56Z
- Renderer: `/home/hatch/workspace/pherc1203-render-2026-12-09/build/assets/vc3d-appdir/usr/bin/vc_render_tifxyz` sha256 `90c716ac26d83a994a5dd8714375fe687a9958a1b654015158c6a86d48033922`
- Fixture volume: shape [48, 80, 112] chunks [16, 32, 32] seed 1203, tree `3b824124ea3c676edddcdbb82369df1480db4376dd591b18da58b6020846638b`
- Fixture mesh: 20x28 synthetic wavy sheet (evidence mesh NOT used: it spans the full production volume — x≤5351.2, y≤3482.7, z≤8270.0 — incompatible with a tiny synthetic volume)
- Network guard: `/home/hatch/workspace/pherc1203-render-2026-12-09/build/amended-gate/deny_inet_network.so` sha256 `510d57d8d3a227a3418a716afc3a3b030c2a44afc0a040dc3ac9ef4f37d657de` (contract-pinned 14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824, match=False; executor only warns on this mismatch)

## run1
- exit_code: 0  timed_out: False  elapsed_s: 0.39
- output tree sha256: 35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13
- sandbox_tmp empty after: True
- guard log lines: ['NET_GUARD_LOADED pid=2 family=0', 'NET_GUARD_LOADED pid=4 family=0', 'NET_GUARD_LOADED pid=3 family=0', 'NET_GUARD_LOADED pid=5 family=0', 'NET_GUARD_LOADED pid=2 family=0']
- renderer log tail:
```

  tile 20/20 (100%)  68.6 tiles/s  0m00s  eta 0m00s
Chunk cache: 3.9 GB, half the memory available to this process (7.8 GB). Pass --cache-gb to change it.
zarr dataset size for group 0 [48 80 112 ]
Source dtype: uint8
chunk shape [16 32 32 ]
Voxel size (command line): 9.362 micrometer
Surface interpolation: bicubic
Rendering: /home/hatch/workspace/pherc1203-render-2026-12-09/build/executor-v2/determinism_fixture/fixture_mesh.tifxyz -> /home/hatch/workspace/pherc1203-render-2026-12-09/build/executor-v2/determinism_fixture/run1/output/surface.zarr (zarr)
ds_level=0 ds_scale=1 sA=1 Pg=1 render_scale=1
rendering 560x400 at scale 1 crop [560×400 from (0,0)]
```

## run2
- exit_code: 0  timed_out: False  elapsed_s: 0.38
- output tree sha256: 35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13
- sandbox_tmp empty after: True
- guard log lines: ['NET_GUARD_LOADED pid=2 family=0', 'NET_GUARD_LOADED pid=4 family=0', 'NET_GUARD_LOADED pid=3 family=0', 'NET_GUARD_LOADED pid=5 family=0', 'NET_GUARD_LOADED pid=2 family=0']
- renderer log tail:
```

  tile 20/20 (100%)  68.2 tiles/s  0m00s  eta 0m00s
Chunk cache: 3.9 GB, half the memory available to this process (7.8 GB). Pass --cache-gb to change it.
zarr dataset size for group 0 [48 80 112 ]
Source dtype: uint8
chunk shape [16 32 32 ]
Voxel size (command line): 9.362 micrometer
Surface interpolation: bicubic
Rendering: /home/hatch/workspace/pherc1203-render-2026-12-09/build/executor-v2/determinism_fixture/fixture_mesh.tifxyz -> /home/hatch/workspace/pherc1203-render-2026-12-09/build/executor-v2/determinism_fixture/run2/output/surface.zarr (zarr)
ds_level=0 ds_scale=1 sA=1 Pg=1 render_scale=1
rendering 560x400 at scale 1 crop [560×400 from (0,0)]
```

## Comparison
- byte_identical: **True**
- tree hashes: run1 `35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13` / run2 `35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13`
- output array: shape [31, 400, 560] dtype uint8, nonzero run1=6361200 run2=6361200, max_abs_pixel_diff=0
- differing files: []

## Runtime validator
- exit_code: 1  decision: BLOCKED  required: PASS_RUNTIME_IDENTITY_ONLY  passed: False
- stderr tail: []
- appdir_entry_count seen by validator: 0  fatal_count: 90
- fatal code counts: {'APPDIR_MISSING_OR_LINKED': 1, 'APPDIR_EXACT_ROSTER_OR_HASH_DRIFT': 1, 'APPDIR_ROOT_MODE_DRIFT': 1, 'APPDIR_TREE_SUMMARY_DRIFT': 1, 'APPDIR_CONTENT_IDENTITY_DRIFT': 1, 'APPDIR_TREE_COUNTS_OR_BYTES_DRIFT': 1, 'APPDIR_ROOT_NOT_FROZEN': 1, 'RUNTIME_PATH_CHAIN_UNSAFE:FileNotFoundError': 1, 'RUNTIME_PARENT_OR_PATH_SUBSTITUTION': 1, 'RUNTIME_IMMEDIATE_PARENT_NOT_FROZEN': 1, 'EXTERNAL_IDENTITY_DRIFT:/bin/bash': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libGLX.so.0': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libGLdispatch.so.0': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libX11.so.6': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libc.so.6': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libcap.so.2': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libcom_err.so.2': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libgmp.so.10': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libpcre2-8.so.0': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libselinux.so.1': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libtinfo.so.6': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libxcb.so.1': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib/x86_64-linux-gnu/libz.so.1': 1, 'EXTERNAL_IDENTITY_DRIFT:/lib64/ld-linux-x86-64.so.2': 1, 'EXTERNAL_IDENTITY_DRIFT:/usr/bin/basename': 1, 'EXTERNAL_IDENTITY_DRIFT:/usr/bin/bwrap': 1, 'EXTERNAL_IDENTITY_DRIFT:/usr/bin/dirname': 1, 'EXTERNAL_IDENTITY_DRIFT:/usr/bin/readlink': 1, 'LOADER_BUNDLED_MEMBER_NOT_IN_TREE': 62}
- exact mismatch: Validator resolves the AppDir as <workspace-root>/recovery_run/target_rebuild/squashfs-root from the manifest's appdir_root='recovery_run/target_rebuild/squashfs-root' and hard-codes the runtime_path_chain workspace_root/recovery_run/target_rebuild/squashfs-root (frozen /workspace/scratch/66c951800dcb layout). The staged AppDir lives at build/assets/vc3d-appdir, so the validator sees an absent AppDir (appdir_entry_count=0, APPDIR_MISSING_OR_LINKED) plus host external-identity drift vs the frozen machine's paths. It cannot produce PASS_RUNTIME_IDENTITY_ONLY against the fresh layout without editing the bundle/validator (not done, per task).
- NOTE (diagnosed during fixture build): the staged canonical_crop_v5.tifxyz has NO meta.json and the renderer rejects it with 'Error loading' against the fixture volume; the tifxyz loader requires meta.json in the segmentation directory.

## Verdict
MEASURED byte-identical across two fresh sandboxed runs.
