# Perfection-pass fixes — SheetKeeper v0.1

Applied by Tights on Dec 29, 2026, before publication, under the rule that
text and outputs must claim only what the code does. The code's behaviour was
not inflated anywhere; every fix below either corrects text to match the
code or adds an honest field the outputs were missing.

## Claims-audit findings

1. **README step 3 claimed the decision loop applies a bias.** The code
   never loads the decisions file and applies no bias anywhere;
   `record_decision` only appended a record. This was the one place the
   package claimed unimplemented behaviour.
2. **No `bias_applied` marker existed** in the decision log, the proposal,
   or the audit, so a reader of the outputs alone could not see that the
   bias is not applied in v0.1.
3. **The README did not disclose the stub scope in one place.** The
   topology prior, the uncertainty partition, and the three wrappers are
   deterministic placeholder stubs (their own docstrings say so), returning
   fixed fixture values. The README presented the pipeline steps as working
   behaviour, with only a "v0.1 skeleton" status line.
4. **`SheetIndex.score`'s docstring described scoring the code does not
   do** (fractional / 0.0 returns) while the body returns 1.0
   unconditionally.
5. **`docs/MEASUREMENT.md` checked clean**: interventions per cm² headline,
   Baseline A (manual workflow / tools independently) and Baseline B (tools
   run sequentially with human inspection of every join), 58 Paris 4 cubes,
   public data only. No change.
6. **`wrappers/` had no `__init__.py`.** Imports resolved via namespace
   packages, but the published package should not depend on that.

## Fixes made

- `README.md` — step 3 rewritten: the loop is **logging only in v0.1**;
  records carry `bias_applied: false` / `bias_version: null`; applying a
  bias is stated as v0.2 work.
- `README.md` — Status section gained an explicit v0.1 scope paragraph:
  stub components, fixture values in a demo run (4.2 cm², 2 sites) are not
  measurements, and the Paris 4 measurement has not been run yet.
- `README.md` — Reproduce section now states the layout the command needs
  (folder named `sheetkeeper`, parent on `PYTHONPATH`) and that in v0.1
  the volume path is accepted but not read by the stub components.
- `core/orchestrator.py` — `record_decision` records now carry
  `"bias_applied": false` and `"bias_version": null`, with a docstring
  stating v0.1 logs only.
- `core/orchestrator.py` — `proposal.json` now carries `bias_applied` and
  `bias_version`, and `audit.txt` prints the line
  "Bias applied: false (v0.1 logs operator decisions only; bias is v0.2)".
- `core/topology.py` — `score` docstring corrected to state the v0.1 stub
  returns 1.0 unconditionally.
- `wrappers/__init__.py` — added.

## Verification after fixes

- Test suite: `tests/test_smoke.py` — 1 test, passes (same as before fixes).
- CLI end-to-end: `python -m sheetkeeper.cli --seed 4201 3186 4602 --volume
  <synthetic dummy volume> --out <dir>` exits 0 and writes `proposal.json`
  and `audit.txt`; the audit numbers match the proposal exactly
  (4.20 cm² pre-accepted, 2 interventions, ranked 0.35 / 0.18 cm²), and
  both outputs carry the bias-not-applied scoping.
- Decision log: a `record_decision` call writes one JSONL record carrying
  `bias_applied: false` and `bias_version: null` (verified by read-back).
