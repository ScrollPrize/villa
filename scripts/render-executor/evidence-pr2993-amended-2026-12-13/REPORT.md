# REPORT — PR #2993 amended evidence runs (Amendment V3)

Executed 2026-12-13/14 under the amendment path authorized by Savage on 2026-12-13 (~17:53 PT).
Every amendment and re-bind applied to make these runs possible is documented in
[AMENDMENT.md](AMENDMENT.md). Nothing in this report presents a regenerated artifact as a lost
original. No GitHub writes of any kind were made.

## Where and how

- **Host:** savage-pilot-32 (Linode 113118781, 173.230.150.9), g6-standard-8 — 8 vCPU,
  32,768 MB RAM, 640 GB disk, Ubuntu 24.04.5, kernel 6.8.0-149. Project root on the host:
  `/root/scrolls/pherc1203-render-2026-12-09/`. (The originating VM fails the contract's 4 GB
  resource gate; see AMENDMENT.md V3-E.)
- **Executor:** amended executor `executor_v2_amended.py`, sha256
  `e8fe55216007d9c68aba1e565640238f2f9b04fb4f2f0b9c2666ee6e5d7f0763`, phases
  preflight → prefetch → render → finalize, run twice end-to-end (run 1, run 2) against the
  same canonical run root, each run moved aside before the next began.
- **Renderer (unmodified):** `vc_render_tifxyz`, sha256
  `90c716ac26d83a994a5dd8714375fe687a9958a1b654015158c6a86d48033922`, via AppRun sha256
  `2a57e517c0c106815915dc0cff59c4c0ebba6fafda31eb876f2aa2ebcf5ca646`, inside the contract's
  bwrap sandbox with the `deny_inet_network.so` guard (sha256
  `14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824`) preloaded.
- **Exact renderer command** (identical in both runs, recorded in each render receipt):
  `AppRun vc_render_tifxyz --volume runs/pherc1203_v5_authorized_run/source_volume.zarr
  --segmentation build/assets/canonical_crop_v5.tifxyz --scale 1 --group-idx 0
  --num-slices 31 --slice-step 1 --surface-interpolation bicubic --voxel-size 9.362
  --voxel-unit micrometer --zarr-output runs/pherc1203_v5_authorized_run/output/surface_31_v5.zarr
  --zarr-compressor none --pyramid 0`
- **Inputs:** the real PHerc1203 crop (4 tif files, each matching its submitted pin; meta.json
  regenerated under V3-B, sha256 `82c209463324be719ce422589d013e7765f9ad1475f66ee859f3e780e7863785`)
  and the official volume chunks fetched per-key from S3 under the re-issued allowlist (V3-A):
  485 chunks + 4 metadata objects, 1,017,118,720 bytes, every object verified against the
  allowlist's size/etag/sha256 at fetch time.

## Results — both runs completed

| Measure | Run 1 | Run 2 |
|---|---|---|
| Prefetch | 485 chunks, 1,017,118,720 B | 485 chunks, 1,017,118,720 B |
| Source store opaque tree sha256 | `67c65683559220ce1177caab2e30c5993da94f5f7e4bf6568cd1adca12ea46d7` | `67c65683559220ce1177caab2e30c5993da94f5f7e4bf6568cd1adca12ea46d7` |
| Renderer exit code | 0 | 0 |
| Output tree sha256 (opaque, 288 entries) | `a3eca81ac378aa75474da7203e5ae080929d59f39402f27477c25c93b6a1cc1c` | `a3eca81ac378aa75474da7203e5ae080929d59f39402f27477c25c93b6a1cc1c` |
| Output contract | shape [31, 1880, 2380], chunks [31, 128, 128], 285 chunks, 144,752,640 padded bytes | same |
| Network guard | loaded pids [2, 3, 4, 5], denied attempts 0 | loaded pids [2, 3, 4, 5], denied attempts 0 |
| Process audit | passed (renderer pids [2, 3, 4, 5]) | passed (renderer pids [2, 3, 4, 5]) |
| Resource audit | passed (1-min load 3.48 / 3.98 / 3.98 across the 3 samples; gate is 9.0) | passed (3.94 / 3.72 / 4.54) |
| Runtime validator (pre + post render) | `PASS_RUNTIME_IDENTITY_ONLY`, manifest sha256 `426f43de1a58154c2c426d3a1a1fb7aa7eb6c1d8e88eee06640a5aad4f42cf66` | same |
| **Post-render validation** | **`PASS_OPAQUE_POSTRENDER_ONLY` — 3,846 checks, 0 fatal** | **`PASS_OPAQUE_POSTRENDER_ONLY` — 3,846 checks, 0 fatal** |
| Sandbox tmp empty after render | true | true |

## Comparisons — as measured

- **Run 1 vs run 2 (determinism): BYTE-IDENTICAL.** Both output trees hash to
  `a3eca81ac378aa75474da7203e5ae080929d59f39402f27477c25c93b6a1cc1c` under the validator's own
  opaque tree hash (per-file path/bytes/sha256/mode/nlink rows). Both source stores also hash
  identically (`67c65683…`), across three independent fetches in total. (The full run-root
  manifests — 786 entries each — do differ between runs, as they must: the receipts embed
  timestamps and host process ids. Determinism is claimed, and measured, at the source-store
  and output-store level.)
- **Executor vs direct: BYTE-IDENTICAL.** `vc_render_tifxyz` was also run directly (same AppRun,
  same argument values, no sandbox/guard/executor) against run 1's fetched store, writing
  `runs/direct_run_1/output/surface_31_v5.zarr`. Frozen to the same modes and hashed with the
  validator module's own `walk_tree`/`opaque_tree_hash`: 288 entries,
  `a3eca81ac378aa75474da7203e5ae080929d59f39402f27477c25c93b6a1cc1c` — the same hash. The
  sandboxed, guarded executor path does not alter the renderer's output.
- **Hostile suites (amended copies, on the executing host):** runtime validator suite —
  real-runtime baseline PASS, 11/11 mutations blocked. Post-render validator suite —
  baseline PASS, 70/70 mutations blocked (receipt sha256
  `decef0d994b081771f1e67a44d49034ea4300e65fc804f04aa410ff0e4ecf636`). Receipts in `hostile/`.

## Failures encountered — reported, not worked around

1. **Run 1, attempt 1 — executor bug in prefetch receipt writing.** The fetch itself completed
   and verified all 489 objects, then crashed on `TypeError: 'str' object is not callable`
   (a local variable shadowed the `rel()` helper). Fixed by renaming the local; the attempt's
   logs are preserved in `failed-attempts/run1-attempt1-prefetch-bug/` and the run was redone
   from an empty run root.
2. **Run 1, attempt 2 — post-render validation BLOCKED, 1 fatal of 3,846 checks:**
   `RUNTIME_BUNDLE_BWRAP_HASH`. Cause: the first V3 bundle-manifest issuance placed
   `bwrap_sha256` at the top level; the validator reads it nested under `runtime_manifest`
   (as in the original bundle manifest). The render itself had succeeded. The bundle manifest
   was re-issued with the field nested, bindings re-finalized, and run 1 redone in full under
   the final bindings — the passing run 1 above. The blocked report and receipts are preserved
   in `failed-attempts/run1-attempt2-bundle-bwrap/`. (That attempt's output tree also hashed to
   `a3eca81a…`, a third byte-identical render.)
3. **Direct run, first attempt — wrong arguments (operator error, mine).** The direct
   invocation was first launched with an abbreviated argument set (`--level 0`, which this
   renderer build does not accept) and exited 1 before rendering. Relaunched with the exact
   command recorded in the render receipt; exit 0. The failed attempt's log is in
   `run1/state/direct_run.log` history and noted here for the record.

## Deviations and limits — stated plainly

- The post-render validator was invoked directly as user `nobody`, not inside its own bwrap
  sandbox: Ubuntu 24.04's AppArmor policy denies unprivileged user-namespace setup to bwrap on
  this host (measured), and running it as root trips the validator's own documented root
  artifact. Every check is identical; only the invocation wrapper differs. Full reasoning in
  AMENDMENT.md, "Validation invocation".
- Validation is **opaque only**, as the validator's own decision string states
  (`PASS_OPAQUE_POSTRENDER_ONLY`): no target pixels were decoded or viewed, no ink inference
  was performed, in any phase, in either run.
- The box was shared during the runs: another authorized user's unrelated compute job was
  active (visible in the resource samples' load figures, which stayed well under the 9.0
  gate). No files or processes of that job were touched.
- The output and source stores themselves (1.1 GB per run) remain on the executing host at
  `runs/evidence_run_1/`, `runs/evidence_run_2/`, `runs/direct_run_1/`; this package carries
  their complete hash manifests (executor run-root manifests: 786 files per run) and every
  receipt, log, audit, and report.

## Package contents

- `AMENDMENT.md` — every amendment/re-bind with before/after hashes and derivations.
- `amended-tree/` + `amended-tree-manifest.json` — the full amended code/asset tree (22 files)
  with per-file sha256.
- `run1/`, `run2/` — per run: phase logs and state journal (`state/`), all run-root receipts,
  audits and logs (`run-root/`), the post-render validation report (`postrender-report/`).
- `direct_run_1/` — direct-run log and output hash record.
- `hostile/` — hostile-suite receipts for both amended validators.
- `failed-attempts/` — the two failed run-1 attempts, preserved as they happened.
- `DRAFT-PR-COMMENT-V2.md` — the exact PR comment disclosing the amendment (not posted).
