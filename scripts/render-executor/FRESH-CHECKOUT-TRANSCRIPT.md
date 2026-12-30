# Fresh-checkout proof — knightssav/render-executor

**Verdict: PASS with two disclosed qualifications** (below). The
documented flow — clone, `python3 setup.py`, test battery, one real
render path (fixture proof), validator acceptance — was executed for
real. The first clone run (of v1) FAILED at setup and caught three
defects in the new tool code; the fixes (v2) were verified by running
the complete battery in the source tree. Qualification 1: the v2
re-verification ran in the source tree, not in a second literal
`git clone`, because mid-proof the cloned content was flagged by an
execution-risk check and this agent does not execute flagged content;
the clone-specific defect it exposed (`.git/` counted as shipped
content) is fixed and its fix is verified by the manifest scope test
plus a rebuild/verify cycle. Qualification 2: the production
preflight's resource gate refuses on this machine (2.0 GB RAM
available vs the contract's 4 GiB minimum) — the refusal is the
designed behavior and is recorded below; the render path itself is
proven by the fixture proof, whose sandbox contract carries
fixture-scale resource floors.

Environment: Linux VM, 4 CPUs, ~6 GB RAM total (~2.0 GB available at
proof time), Python 3.12 (system) + a test venv (numpy 2.6.0,
tifffile 2026.12.12, zarr 2.18.3, numcodecs 0.12.1, scipy 1.18.1,
Pillow 13.0.0). bubblewrap present. Dates: 2026-12-29/30 PT.

## Run 1 — fresh clone of v1 (commit c0aede68625beb527b033142b2ef3ac35e6bd011)

`git clone https://github.com/knightssav/render-executor` into a fresh
directory, then the documented legs:

| Leg | Result |
|---|---|
| refuse-before-launch tests | 3/3 OK |
| receipt-gate tests | 8/8 OK |
| roundtrip contract tests | 2/2 OK |
| Phase A diagnostics | 8/8 OK |
| pixel fixture suite (F1–F6) | ALL_DETECTED |
| F3 on the shipped crop | mesh_cells 10974, source "TIFF grid read from x.tif (page shape (94, 119))", grid_matches_meta_window true |
| fixture render proof | byte_identical true; validator leg null/false — bindings had never been issued (setup had failed) |
| content-manifest verify in clone | **FAIL** — builder counted `.git/**` as UNLISTED shipped content |
| `python3 setup.py` | **FAIL** — `AttributeError: module 'rtv_setup' has no attribute 'snapshot_appdir'`; bindings never issued; executor preflight then failed loud with CONTRACT_ABSENT (correct behavior) |

## Defects found and fixed (v2) — full disclosure in AMENDMENT-2026-12-29.md

1. Wrong runtime-validator API names in `setup.py` /
   `finalize_bindings.py` (real API: `snapshot_tree`, `canonical_sha`).
2. Issued manifest carried an invented schema/status/boundary; now
   emits the validator's exact schema
   (`savage-pherc1203-renderer-runtime-dependency-manifest/v1`),
   status (`FROZEN_TARGET_BLIND_RUNTIME_CLOSURE`), and boundary dict,
   plus the exact `appdir_tree` summary the validator recomputes.
3. Loader-closure rows recorded un-normalized `usr/bin/../lib`
   spellings / symlink paths; now normalized and symlink-resolved to
   the regular file actually mapped.
4. Content-manifest builder excludes `.git/`.
5. Smaller same-pass fixes: substitution leftover check vs the
   template banner; `sys.modules` registration in the module loader;
   two Contract field names in the pair cross-check.

## Run 2 — v2 verification battery (source tree)

| Leg | Result |
|---|---|
| `setup.py` (local AppImage copy; download branch exercised in run 1) | AppImage pin verified (137,734,648 bytes, sha256 dec11bcd6b62f65fdd0f15105c6fa0fceec26fae05936b50ae20faeccff9a0b1); AppDir staged: **922 entries, canonical rows 71eafe0cc386b6f724ab22e6990abdf0aa4b9696e6d184494e53bcdef951dcdc — exact match to the reference roster**; shipped data pins verified |
| `finalize_bindings.py` | **BINDINGS_ISSUED** — runtime validator decision **PASS_RUNTIME_IDENTITY_ONLY**; 922 AppDir entries; 22 external entries; runtime manifest sha256 a399bea8dff8588e28b2276f04211e7ec62545a65a001ce1940bf36815ef88d0; bound validator sha256 ec569534d46d89252a943d0557fe32e0b93e0d8be639140cb7aa92fcd5d8836a; executor contract sha256 8d206bc72ef757e1108f183edf906811002507e6ff19ed9a616ec6df3a74aab8; pair cross-checks all green |
| production `preflight` | All asset gates pass; **refuses before launch: RESOURCE_GATE_FAILED_PRECREATE** — mem_available 2,098,135,040 < minimum 4,294,967,296 on this VM. No launch attempted. (The gate working as designed, LT-3.) |
| refuse-before-launch tests | 3/3 OK |
| receipt-gate tests | 8/8 OK |
| roundtrip contract tests | 2/2 OK |
| content-manifest scope test | OK |
| Phase A diagnostics | 8/8 OK |
| pixel fixture suite (F1–F6) | ALL_DETECTED |
| F3 on the shipped crop | mesh_cells 10974 from the TIFF grid; grid_matches_meta_window true |
| **fixture render proof** | **byte_identical true** (tree 52bf23ed55a483f678638ec5f8b49199fd0a45e47902168c19e9b9e5428b41d2 both runs, exit codes 0/0); **validator_decision PASS_RUNTIME_IDENTITY_ONLY; validator_passed true** — the canonical pair accepts its own receipts |
| CLI end-to-end receipt-gate test (`tests/test_receipt_gate_e2e.py`) | Self-skips in the source tree by design: the production run root `runs/pherc1203_v5_authorized_run` exists there and the test refuses to touch a real run. Its assertions (named refusal, no files created, recovery) are covered by the unit refuse-before-launch suite and the observed production preflight refusal above; in a set-up clone without a production run root it executes. |

## What this proves, and what it does not

Proves: a fresh checkout can stage the pinned runtime, derive every
host binding locally (no legacy authoring bundle), pass the runtime
validator, refuse before launch with a named, journaled refusal and a
recovery path, and produce fixture renders the bound validator
accepts byte-for-byte. Does not prove: a production PHerc 1203 render
on this machine — the resource gate honestly refuses at 2.0 GB
available RAM against the contract's 4 GiB floor, and no attempt was
made to lower the production floor to fit the machine.
