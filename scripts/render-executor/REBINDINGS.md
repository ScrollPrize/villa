# REBINDINGS — validate_postrender_opaque_v2amended.py

Copy of `validate_postrender_opaque.py` (validator v2, from
`pherc1203-finish-2026-11-27/inventory/PHERC1203_READER_GATE_EVIDENCE_R4_2026-11-27/support/postrender_validator_v2/`)
with **only** its compiled-in path constants re-bound to the fresh layout
(SPEC-SHEET §E1). No check logic, hash binding, roster, or schema was changed.
Every changed constant, original → new:

| Constant | Original (v2) | Amended |
|---|---|---|
| `WORKSPACE` | `Path(__file__).resolve().parents[2]` | unchanged expression; at the new location `parents[2]` resolves to `~/workspace/pherc1203-render-2026-12-09` (the fresh-layout root) instead of the evidence tree root. A comment records this. |
| `PRODUCTION_RUN_REL` | `recovery_run/eligible_scroll_portfolio/pherc1203_v5_authorized_run` | `runs/pherc1203_v5_authorized_run` |
| `ALLOWLIST_REL` | `recovery_run/pherc1203_independent/RENDERER_EXACT_CHUNK_ALLOWLIST_V5.json` | `build/assets/RENDERER_EXACT_CHUNK_ALLOWLIST_V5.json` |
| `VIOLATION_REL` | `recovery_run/pherc1203_pipeline_gate/UNAUTHORIZED_RENDER_AND_READER_VIOLATION_RECEIPT_2026-11-27.json` | `build/amended-gate/UNAUTHORIZED_RENDER_AND_READER_VIOLATION_RECEIPT_2026-11-27.json` (file not yet present in the fresh layout — validator fails closed on it until the evidence copy is placed there) |
| `LAUNCHER_REL` | `recovery_run/target_rebuild/squashfs-root/AppRun` | `build/assets/vc3d-appdir/AppRun` |
| `RENDERER_BINARY_REL` | `recovery_run/target_rebuild/squashfs-root/usr/bin/vc_render_tifxyz` | `build/assets/vc3d-appdir/usr/bin/vc_render_tifxyz` |
| `SURFACE_REL` | `recovery_run/pherc1203_independent/canonical_crop_v5.tifxyz` | `build/assets/canonical_crop_v5.tifxyz` |
| `GUARD_REL` | `recovery_run/pherc1203_postrender_opaque_validator_v2/deny_inet_network.so` | `build/amended-gate/deny_inet_network.so` |
| `RUNTIME_MANIFEST_REL` | `recovery_run/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/RUNTIME_DEPENDENCY_MANIFEST.json` | `assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/RUNTIME_DEPENDENCY_MANIFEST.json` |
| `RUNTIME_VALIDATOR_REL` | `recovery_run/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/validate_runtime_dependencies.py` | `assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/validate_runtime_dependencies.py` |
| `RUNTIME_BUNDLE_MANIFEST_REL` | `recovery_run/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/BUNDLE_MANIFEST.json` | `assets/PHERC1203_RUNTIME_DEPENDENCY_BUNDLE_2026-11-27/pherc1203_pipeline_gate_v2/runtime_dependency_bundle/BUNDLE_MANIFEST.json` |
| `V8_QUIESCENCE_REL` | `recovery_run/independent_confirmation/v8_ph841_holdout/V8_RESOURCE_QUIESCENCE_TILE89.json` | `build/amended-gate/V8_RESOURCE_QUIESCENCE_TILE89.json` (file not yet present in the fresh layout — fails closed until placed) |
| `PRODUCTION_REPORT_REL` | `recovery_run/pherc1203_postrender_report_v2/PHERC1203_V5_POSTRENDER_REPORT.json` | `runs/pherc1203_postrender_report_v2/PHERC1203_V5_POSTRENDER_REPORT.json` |

Unchanged: `BWRAP_PATH` (`/usr/bin/bwrap`), all `*_SHA256` hash bindings, `SOURCE_PREFIX`, all check logic.

## Hostile suite adaptation (`test_postrender_hostile_v2amended.py`)

Minimal changes only, all filename references: (1) `import validate_postrender_opaque as v` → `import validate_postrender_opaque_v2amended as v`; (2) the two `HERE / "validate_postrender_opaque.py"` references → the amended filename; (3) `HERE / "EXECUTOR_RECEIPT_CONTRACT.json"` → `HERE / "EXECUTOR_RECEIPT_CONTRACT_V2_AMENDED.json"`. No case, fixture, or assertion was changed. The one remaining `recovery_run/...` string in the test is the `forbidden_old_path_reference` hostile case itself — an intentionally forbidden old path that must be blocked; it is data, not a binding.

## Guard source/binary in this directory

`deny_inet_network.c` was copied verbatim from the validator v2 evidence dir and `deny_inet_network.so` compiled from it here with `cc -shared -fPIC -ldl`. The locally compiled `.so` sha256 is `510d57d8d3a227a3418a716afc3a3b030c2a44afc0a040dc3ac9ef4f37d657de`, which does **not** equal the contract-pinned `14b6d4950aa3b477c76f5d84be5d3b50c6b8f1516d207d829896008f47c6d824` (different toolchain/build than the frozen Nov 27 binary). The validator and executor will therefore fail closed on the guard binding until either the frozen `.so` bytes are placed here or the binding is re-issued — recorded, not hidden.
