> **LINKED TOOL (2026-12-29 resubmission):** the repaired executor described by this PR is published as a separate tool, per the review recommendation: **https://github.com/knightssav/render-executor** (v2 commit `38e7841455f394b32701501b21f8d2dcc48be45d`). Setup there is a single `python3 setup.py` on a fresh checkout: it stages the pinned runtime, derives every host binding locally, and issues the one canonical executor/validator pair. The fresh-checkout proof transcript is in this directory (`FRESH-CHECKOUT-TRANSCRIPT.md`) and in the tool repo under `evidence/`. The original README text follows unchanged.

---

# Render executor — target-blind gated vc_render_tifxyz pipeline

**Which pair is current.** The live pair is the *amended* one, under
`evidence-pr2993-amended-2026-12-13/amended-tree/build/amended-gate-v3/`:

- Executor: `executor_v2_amended.py`
- Postrender validator: `validate_postrender_opaque_v2amended_v3.py`
- Runtime validator: `runtime-bundle/validate_runtime_dependencies.py`
  (manifest: `runtime-bundle/RUNTIME_DEPENDENCY_MANIFEST_V3.json`)

The original pair at this directory's top level (`executor_v2.py`,
`validate_postrender_opaque_v2amended.py`) is retained as the as-submitted
record. Do not run it as the current gate: the original executor's emitted
receipts and the validators' expectations drifted apart in ten catalogued
places (table below), which is why the amended pair exists.

## What it does

A fail-closed pipeline that runs the pinned `vc_render_tifxyz` AppDir binary
under bubblewrap (`--unshare-net`, read-only system binds, tmpfs `/tmp`),
gated by content-pinned receipts: prefetch → runtime identity validation →
resource gates → sandboxed render → postrender opaque validation (3,846
checks, 0 fatal in each recorded run). No target data is read by the gate
itself: chunk bodies read 0, pixels decoded 0, pixels viewed 0.

## Corrected figures (amended REPORT.md)

- Source: **489 objects per run** — 485 chunks + 4 metadata files,
  1,017,118,720 bytes — every object sha256-verified per key, per run.
- Post-render validation: **3,846 checks, 0 fatal**, in both recorded runs.
- Run 1 and Run 2 output trees are **byte-identical**
  (root hash `a3eca81a…`).
- **One** direct `vc_render_tifxyz` run (`direct_run_1`), byte-identical to
  the sandboxed runs. (An earlier draft said "two direct renders" — wrong;
  there was one.)
- Hostile suites on the executing host: runtime **11/11** cases blocked,
  postrender **70/70** cases blocked, baselines PASS.

## As-submitted vs amended — the ten divergences

| # | Receipt / binding | As submitted | Amended |
|---|---|---|---|
| 1 | Prefetch receipt | absolute authoring-machine path | workspace-relative path |
| 2 | Render receipt | command as a list | command as `{sandbox_argv0, renderer_argv}` |
| 3 | Network audit | self-reported `unshare_net: true` | `INET_SOCKET_ATTEMPTS` count (LD_PRELOAD auditor) |
| 4 | Resource audit | three fields | the full 12-field resource sample |
| 5 | Process audit | `{pid}` only | `{pid, ppid, uid, gid, starttime_ticks}` |
| 6 | Renderer command | 6 arguments | 10 arguments (adds the resource-limit flags) |
| 7 | Sandbox command | 43 arguments | 49 arguments (adds the four audit mounts) |
| 8 | Tree hashes | device + inode identity | content-only opaque tree hash |
| 9 | Crop gate | absent | opaque crop gate added |
| 10 | AppDir gate | absent | runtime dependency gate added (922-entry roster) |

## Phase A repairs (December 2026)

- **Diagnostics (F3/F5):** coverage is now a separate producer-mask channel —
  a covered pixel measuring zero is no longer reported as missing coverage;
  Spearman correlation uses midranks (average ranks for ties), matching the
  reference definition. Tests: `test_phase_a_diagnostics.py` (8 tests),
  `test_pixel_instruments_fixtures.py` (6/6 fixtures still detected).
- **Refuse-before-launch (F-06):** the executor refuses to launch when the
  pre-render resource sample fails or the staged source tree has drifted —
  the comparison now happens *before* the Popen, and every refusal is
  written ahead to `refusal_journal.jsonl`. Tests:
  `test_refuse_before_launch.py` (3 tests).
- **Round-trip contract (F-01):** `test_roundtrip_contract_v3.py` runs the
  executor's own runtime validator as a consumer against a fixture manifest
  and requires a clean PASS; the executor's expected-report roster counts are
  now derived from the bound manifest instead of hand-synced literals.
- **Hostile suite wiring:** the runtime hostile suite now points at the
  current `RUNTIME_DEPENDENCY_MANIFEST_V3.json` (it previously died on a
  stale pre-V3 filename before running a case).
- **Content-addressed manifest (F-03, partial):**
  `runtime-bundle/CONTENT_ADDRESSED_MANIFEST_V1.json`, generated and
  verified by `runtime-bundle/build_content_addressed_manifest.py`,
  dual-published beside the host-bound manifest. **Partial by design:**
  content identity only — *not* hermetic closure, and no fresh-checkout
  claim. The host-bound manifest remains authoritative on the executing
  host.

## Known limits (stated, not hidden)

- **Fresh checkout is not fixed.** The runtime manifest binds the executing
  host (absolute paths, device/inode identity, the AppDir payload). On any
  other machine the runtime validator returns BLOCKED (74 fatal codes
  measured locally: AppDir absent, host path chain, external identity
  drift). Making the pair pass from a clean checkout is January work.
- The postrender hostile suite must run as an **unprivileged user** with a
  locally compiled network auditor
  (`gcc -shared -fPIC -O2 -o deny_inet_network.so deny_inet_network.c -ldl`);
  run as root it fails spuriously on bubblewrap user-namespace mapping.
