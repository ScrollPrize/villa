# BUILD REPORT — executor-v2 + pixel instruments (PHerc 1203 scrolls lane)

**Python used:** lane venv python `~/workspace/pherc1203-render-2026-12-09/build/work/lane-venv/bin/python` (Python 3.12; numpy 2.5.5 and zarr 2.18.7 were installed into that venv for this build — it previously had neither). Hostile-suite re-run used system `/usr/bin/python3` as user `nobody` (see §3). No target volume bytes were fetched, opened, or decoded at any point.

## 1. Amended contract — `build/amended-gate/EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json`

Contract v2 with: (a) every path re-bound to the fresh layout (run root `runs/pherc1203_v5_authorized_run/`, report parent `runs/pherc1203_postrender_report_v2/`, assets `build/assets/`, gate `build/amended-gate/`, runtime bundle at the on-machine evidence copy under `assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/…`); (b) **both** violation hashes policy-bound — added `unauthorized_prefetch_violation_sha256 = 0648fa7f20040fcb99c536e71bb7dddc7bcf68f5478d9fc6c9cdf55c7da264f7` alongside the existing `unauthorized_render_and_reader_violation_sha256 = d183ba4ed02d69011b57a2cbf10c034ff8f0218ceb8e869f98f8adb8f1c6ae3f` (amendment E2); (c) `postrender_python` re-bound to the lane venv python, measured sha256 `e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f`; (d) an `amendments` block listing each change with its spec clause (E1/E2/F4). Schemas, rosters, gates, and renderer argument values are otherwise identical in substance to v2.

## 2. Executor program — `executor_v2.py`

Single entry, subcommands `preflight` / `prefetch` / `render` / `finalize`, stdlib-only:

- **preflight** — resource/disk sampling per contract (phases precreate/pre_renderer/post_renderer), exact 11-key `resource_audit` roster and exact 12-key samples, v8 quiescence receipt fields, exclusive-create + fsync.
- **prefetch** — fetches the 4 metadata objects + allowlisted chunk bodies from `https://vesuvius-challenge-open-data.s3.amazonaws.com/` + `PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/` into `source_volume.zarr`, verifying content-length + etag-md5 + sha256 per body against the allowlist, opaque (never decodes a body; receipt records `target_bodies_decoded: 0`, `target_pixels_viewed: 0`, `visual_inspection: false`); emits `prefetch_receipt.json` with the exact 19-key roster. A `--fixture-mode` (with `--local-source/--allowlist/--source-store`) exists solely for offline determinism proofs; it is named in the code as never able to satisfy the production bindings.
- **render** — compiles the network guard from the validator dir's `deny_inet_network.c`, invokes the runtime validator for preflight/postflight, assembles the bwrap sandbox exactly per contract (`--die-with-parent --new-session --unshare-pid --clearenv --ro-bind / / --proc /proc --dev /dev`, inner env PATH/LANG/LC_ALL/TMPDIR fixed, LD_PRELOAD guard), runs the exact SPEC §C6 renderer command with fresh-layout paths, captures `renderer.log`/`network_guard.log` with 9-key log identities, emits `network_audit.json`, `process_audit.json` (exact 16-key roster), and `render_receipt.json` binding the 11 runtime + 11 sandbox items.
- **finalize** — verifies the exact 12-entry top-level roster, recursively removes write bits, verifies every file regular with nlink 1 and no symlinks.
- **Fail-loud + refusal gates:** any deviation exits 2 with a named code. `prefetch`/`render` refuse unless the allowlist sha256 = `84e0e05a…82fac`, AppDir tree hash = `71eafe0c…1dcdc`, and crop tree hash = `2cd0a09c…a633`.

**Smoke tests (this machine, 2026-12-12 ~21:33 PT):**
- `preflight` ran and wrote a contract-exact `resource_audit.json`; the gate **failed honestly**: disk free 92,058,890,240 ≥ 3,758,096,384 ✓, load-1m 7.24 ≤ 9.0 ✓, but MemAvailable 1,154,985,984 < 4,294,967,296 ✗ and v8-matching processes = 2 ≠ 0 ✗ → exit 2, `FAIL_LOUD code=RESOURCE_GATE_FAILED`. (The smoke-test run root was removed afterward; nothing outside `executor-v2/` and `build/amended-gate/` was left modified.)
- `prefetch` and `render` both refused with exit 2, `FAIL_LOUD code=ALLOWLIST_ABSENT` — correct: the asset-recovery lane has not yet placed the allowlist/AppDir/crop into `build/assets/` (it is mid-flight in `build/work/asset-recovery/` — a 137,734,648-byte VC3D AppImage and a `canonical_crop_v5.tifxyz` are present there, `build/assets/` is still empty).

## 3. Re-bound validator + hostile re-run — `build/amended-gate/`

`validate_postrender_opaque_v2amended.py` is a byte copy of validator v2 with only the 13 path constants re-bound (full original→new table in `REBINDINGS.md`; hash bindings, `SOURCE_PREFIX`, and all check logic unchanged). `deny_inet_network.c` copied verbatim; `.so` compiled locally — **its sha256 `510d57d8…57de` ≠ the pinned `14b6d495…d824`**, so the guard binding will fail closed until the frozen `.so` bytes are placed or the binding re-issued (recorded in REBINDINGS.md, not hidden).

Hostile suite (`test_postrender_hostile_v2amended.py`, minimal filename-only adaptation — no case or assertion changed) is fully synthetic: every case ran against synthetic fixtures, no real assets needed. Result, recorded in `HOSTILE-RERUN-RECEIPT.json`:

- **Baseline PASS, hostile cases 70/70 BLOCKED, `real_target_files_opened: 0`** — run as unprivileged user `nobody`, exit 0.
- Caveat measured both ways: as root (this VM's agent uid), **both** the original suite/original validator and the re-bound pair fail baseline with exactly `BWRAP_CURRENT_USER_CANNOT_WRITE` + `FINAL_BWRAP_CURRENT_USER_CANNOT_WRITE` (root can write `/usr/bin/bwrap` regardless of mode bits). Identical failure on the unmodified original proves an environment artifact, not a rebinding regression.

## 4. Pixel instruments — `pixel_instruments.py` + fixture receipt

Implements the Defect Atlas §F settling measurements as callable functions returning numbers only (no verdicts): **F1** seam statistic (boundary vs interior gradient), **F2** layer attribution (per-plane signal fraction, off-central-band fraction), **F3** coverage audit (mesh roster from a tifxyz dir + render zero-coverage count), **F4** registration residual (per-plane FFT cross-correlation offset field, median/p99 in voxels), **F5** rail-mass histogram (per-plane fractions at 0/255) + Spearman/Pearson monotone correlation vs source, **F6** interpolation null-test harness over supplied alternate-interpolation renders (difference mass + high-frequency energy delta).

Fixture results (`PIXEL-INSTRUMENT-FIXTURE-RECEIPT.json`, lane venv python, numpy/zarr): **all six instruments detected their injected defect.**

- F1: 3-px seam shift — boundary-x gradient 1.4513 → 2.1302, seam ratio 0.9005 → 1.0653. Detected.
- F2: merged second layer — off-central-band signal fraction 0.0 → 0.5022. Detected.
- F3: half-covered render vs 81-cell synthetic mesh — zero-coverage pixels = 200 of 400. Detected.
- F4: injected offset (2, −3) — median measured offset exactly [2.0, −3.0]. Detected.
- F5: ×3 gain clipping — fraction at 255 = 0.5938; inverted render Spearman vs source = −0.99996. Both detected.
- F6: linear vs nearest upsampling of a noise field — mean |diff| 0.4878, fraction of pixels differing 0.99976, HF-energy diff −0.1804. Detected.

## 5. Determinism proof (SPEC C13 / Box 5) — `DETERMINISM-PROOF.json`

The real AppDir is **absent** from `build/assets/` at build time, so the renderer-in-the-loop two-run proof is **PENDING the AppDir — stated plainly, not substituted**. What ran instead, per the task's fallback: the executor's prefetch+receipt pipeline twice against a local fixture store (synthetic zarr volume, shape [4, 256, 256], chunks [4, 128, 128], `|u1`, no compressor, random bytes — never target data; 4 chunk objects, 262,144 chunk bytes; evidence mesh extracted from `PHERC1203_EXACT_MESH_AND_RENDER_2026-11-27.zip`, file hashes recorded in the proof):

- Run 1 store tree sha256 = Run 2 store tree sha256 = `89c83eedb8dd33282d51cd251997633ed94f0061593df0263d647cfa656ebd63`
- Receipt object rosters identical; **byte-identical: true** (for the prefetch pipeline on fixtures).

## What remains unproven

1. **Renderer-in-the-loop determinism** — pending the AppDir landing in `build/assets/vc3d-appdir/` (asset recovery in flight in `build/work/asset-recovery/`).
2. **Production prefetch/render/finalize** — never run; correctly refused while `build/assets/` is empty, and the resource gate currently fails on this machine (MemAvailable ~1.15 GB < 4 GiB; 2 v8-matching processes).
3. **Runtime-validator invocation against the real AppDir** — the evidence bundle's `validate_runtime_dependencies.py` carries its own legacy `recovery_run/…` path chain in its manifest expectations; the executor invokes it verbatim and fails loud on any non-PASS, but it has not yet produced a `PASS_RUNTIME_IDENTITY_ONLY` report against the fresh layout. This will likely need the Freeze Record to settle how the bundle's internal relative paths map to the fresh layout.
4. **Guard `.so` binding** — locally compiled guard hash ≠ pinned hash (see §3); frozen bytes or a re-issued binding are owed.
5. **Missing fresh-layout evidence files** the re-bound validator expects and will fail closed on: `build/amended-gate/UNAUTHORIZED_RENDER_AND_READER_VIOLATION_RECEIPT_2026-11-27.json` and `build/amended-gate/V8_RESOURCE_QUIESCENCE_TILE89.json` — neither has been placed yet.
6. Pixel instruments are proven only on synthetic fixtures; the §F settling measurements on PHerc 0841 control renders remain to be run once executor-v2 can render control material.
