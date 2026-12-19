# Deterministic, fail-loud execution layer for VC3D tifxyz renders

A small execution layer that runs `vc_render_tifxyz` (from the official VC3D
AppImage) inside a `bubblewrap` sandbox with no network access, verifies every
input byte against a hash-pinned contract before anything is decoded, refuses
loudly (exit 2, named code) when any binding does not match, and produces a
hash-chained receipt for everything it did. It was built and used by the
Savage AI Studios team while preparing a PHerc 1203 render under a frozen
evaluation protocol, where a render that cannot be proven to be *the* render —
same inputs, same code, same outputs — is worthless.

## What is here

| File | What it is |
|---|---|
| `executor_v2.py` | The executor. Subcommands `preflight` / `prefetch` / `render` / `finalize`. Stdlib-only. Prefetch verifies content-length + etag-md5 + sha256 of every volume chunk body against an allowlist **before any decode** (receipt records `target_bodies_decoded: 0`). Render assembles the sandbox exactly as the contract specifies and binds 11 runtime + 11 sandbox identities into `render_receipt.json`. |
| `validate_postrender_opaque_v2amended.py` | Post-render validator: checks a finished render tree against the contract (rosters, hashes, modes, quiescence, network-guard identity) without opening target pixels. |
| `test_postrender_hostile_v2amended.py` | Hostile test suite for the validator: 70 adversarial cases (path substitution, hash drift, symlink tricks, roster edits, …) that must all be BLOCKED, plus a baseline that must PASS. |
| `deny_inet_network.c` | LD_PRELOAD guard that denies network address families inside the render sandbox. Compiled by the executor at render time. |
| `pixel_instruments.py` | Six numeric render-quality instruments (seam statistic, layer attribution, coverage audit, registration residual, rail-mass histogram, interpolation null-test). They return numbers only — no verdicts. |
| `test_pixel_instruments_fixtures.py` | Fixture tests: each instrument must detect its injected defect. |
| `determinism_proof.py` | Two-run byte-identity proof for the prefetch/receipt pipeline. |
| `determinism_renderer_proof.py` | Two-run byte-identity proof for the real renderer in the executor's sandbox. |
| `EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json` | The contract our run used (paths/hashes are specific to our frozen PHerc 1203 layout; the schema and gate structure are the reusable part). |
| `REBINDINGS.md` | Exactly which path constants were re-bound to move the validator from a dead scratch layout to a fresh one — nothing else changed. |
| `evidence/` | The measured receipts and reports quoted below. |

## Measured results (all receipts in `evidence/`)

- **Renderer determinism.** Two fresh sandboxed runs of the staged,
  hash-pinned VC3D renderer (`vc_render_tifxyz`, sha256 `90c716ac…` from the
  official AppImage) under the executor's exact sandbox shape produced
  **byte-identical output**: tree sha256 `35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13`
  for both runs, decoded output [31, 400, 560] uint8, 6,361,200 nonzero voxels
  in both, max-abs pixel difference **0**. (`DETERMINISM-RENDERER-PROOF.json`)
- **Prefetch determinism.** The prefetch+receipt pipeline run twice against a
  fixture store produced identical store tree hashes and identical receipt
  rosters. (`DETERMINISM-PROOF.json`)
- **Validator hostile suite.** Baseline PASS, **70/70 hostile cases BLOCKED**,
  `real_target_files_opened: 0`, run as an unprivileged user.
  (`HOSTILE-RERUN-RECEIPT.json`)
- **Control-metric reproduction on real data.** The frozen Dec 5 ink-gate
  evaluation for PHerc 1203 was recomputed from its pinned, hash-verified
  control inputs (real scroll data) by two independent scoring paths: AP lift
  6.787521528575122, AUROC 0.9428646829847596, Brier skill 0.17624856606921913,
  log-loss skill 0.41642476198684863 — **bit-exact** in both paths; partition
  counts exact; Platt parameters within 1e-9. (`CONTROL-PROOF.md` §1)
- **Pixel instruments.** F1–F6 each detected their injected fixture defect
  (e.g. F4 recovered an injected (2, −3) registration offset exactly).
  (`PIXEL-INSTRUMENT-FIXTURE-RECEIPT.json`)

## Limitations — stated plainly

- The determinism and instrument proofs use **synthetic fixture volumes/meshes**
  with the real renderer binary; a production target render under this
  executor has not yet been run (our run is stopped on lost pinned artifacts
  from an earlier record — see `CONTROL-PROOF.md` §6 and the lane's validation
  report). The control-metric reproduction above *is* on real PHerc 1203 data.
- **Forward bit-reproduction of the Dec 5 reader maps was NOT achieved.**
  At batch 1 the four pre-registered patches agree with the Dec 5 maps only at
  the float32 noise floor (max-abs diff ≤ 8.05e-07, ~86–89% of pixels differing
  in the last ulp — the signature of batch-size/accumulation-order change);
  batch 16 (the Dec 5 setting) OOM-killed repeatedly on our machine and is
  unmeasurable there. The apparatus itself is deterministic (all in-run
  replays bit-equal) and inputs/weights are hash-verified. Full numbers:
  `CONTROL-PROOF.md` §2.
- The bundled runtime-dependency validator still resolves a legacy
  `recovery_run/…` path chain and therefore BLOCKS against a fresh layout
  (90 fatal codes, itemized in `DETERMINISM-RENDERER-REPORT.md`); we did not
  edit it. The executor fails loud on any non-PASS.
- Our locally compiled `deny_inet_network.so` hashes differently from the
  frozen contract pin, so the guard binding fails closed until the frozen
  bytes are placed or the binding is re-issued (recorded in `REBINDINGS.md`).
- The contract JSON pins our layout and our scroll. Adopting this elsewhere
  means issuing your own contract — the executor refuses, by design, to run
  against anything else.

## Why this is useful

Anyone running long VC3D renders for prize evaluation currently has no way to
prove afterward that a render came from the claimed inputs and code, or that
two runs of the same job agree. This layer makes a render *checkable*:
byte-verified inputs, a sandboxed network-free execution, a deterministic
output, and a validator that treats a tampered or drifted render tree as a
hard failure. The pixel instruments give numeric (not eyeball) signals for
the render defects that silently ruin ink detection downstream — seams,
sheet-merges, coverage holes, misregistration, clipping.

## License

Contributed under the MIT License, consistent with the villa repository
license.
