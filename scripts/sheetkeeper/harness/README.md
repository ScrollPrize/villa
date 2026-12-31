# SheetKeeper measurement / audit harness (v0.1)

Local harness for SheetKeeper Orchestrator v0.1 (public repo
`sa6ag9/sheetkeeper`, built by Savage). This folder is **not** pushed to
that repo; it is the measurement/audit piece Knights offered, ready to drop
in or adapt.

**Scope, stated plainly: v0.1 logs decision examples only. Bias
application is v0.2.** Nothing here applies a learned bias, and the schema
rejects any v0.1 decision-log entry claiming `bias_applied: true`.

Measured quantity: **human interventions per cm² of verified-correct
surface** on the 58 Paris 4 cubes, three arms — Baseline A
(manual / tools-independent), Baseline B (tools sequential, inspect-all),
SheetKeeper — under one mechanical counting protocol.

## Contents

| File | What it is |
|---|---|
| `PROTOCOL.md` | Mechanical intervention protocol: exact definition of one intervention, agreement threshold τ, disagreement-region definition, verified-correct area from held-out labels, per-cube + aggregate reporting, three-arm comparison, anti-gaming rules |
| `TOPOLOGY_FIXTURES.md` | Topology-prior falsification fixture spec (synthetic): planted winding jump rejected, legitimate sharp turn accepted, boundary `\|Δw\| = 1` behaviour |
| `sheetkeeper_harness/harness.py` | Pure-Python (stdlib-only) measurement module + CLI: per-cube records → rates, area-weighted + mean aggregates, reductions vs baselines, audit JSON/text |
| `sheetkeeper_harness/topology.py` | Winding-path checker + synthetic fixtures + fixture evaluation |
| `sheetkeeper_harness/audit_schema.py` | Proposal / audit / decision-log field contracts + validators |
| `examples/synthetic_records.json` | **Synthetic** hand-computable example (2 invented cubes × 3 arms). Not Paris 4 data |
| `tests/` | `unittest` suite (stdlib only, no pytest needed) |
| `REPORT.md` | What was built, exact test results, open decisions |

## Quick start

From this folder:

```bash
python3 -m unittest discover -s tests -v
python3 -m sheetkeeper_harness examples/synthetic_records.json \
    --json-out /tmp/audit.json --text-out /tmp/audit.txt
```

The example is synthetic; its audit says so in `data_provenance`. Real runs
must set `data_provenance` to the actual label source / run provenance —
the harness never invents provenance, and defaults to `"unspecified"`
rather than guessing.

## Harness input

Per-cube, per-arm records (JSON list, or object with `records` plus
`run_id` / `data_provenance` / `agreement_threshold`):

```json
{"cube_id": "paris4-cube-00", "arm": "sheetkeeper",
 "interventions": 2, "verified_correct_area_cm2": 4.0,
 "frozen_count": 6, "reconnected_count": 2, "still_human_count": 1,
 "total_regions": 9, "partition_declared": true}
```

Arm ids are exact strings: `baseline_a_manual`,
`baseline_b_tools_sequential`, `sheetkeeper`. Unknown record fields are
rejected loudly (a typo must not silently become a default). Duplicate
`(arm, cube_id)` records are rejected. Zero verified area yields an
**undefined** rate (`null`), never 0 or infinity; zero interventions on
positive verified area is a genuine `0.0`. Headline aggregate is
area-weighted; mean/median per-cube rates are secondary. Percent reduction
against a zero or undefined baseline rate is undefined, with the absolute
difference still reported where defined. See `PROTOCOL.md` §6.

## Integration contract for `orchestrator.py`

The orchestrator emits three kinds of objects; validators in
`audit_schema.py` enforce them (`validate_proposal`,
`validate_audit_record`, `validate_decision_log_entry` — each returns a list
of error strings, empty = valid).

### 1. Proposal — one per region

Required fields: `cube_id`, `arm`, `region_id` (stable in-run, hash of
element ids recommended), `element_count` (≥1), `element_ids_hash`,
`area_cm2`, `agreement_score_min`, `agreement_score_mean` (both in [0,1]),
`agreement_threshold` (the pre-committed τ), `ensemble_votes`
(member_id → label, non-empty), `winding_min`, `winding_max`,
`topology_verdict` (`accepted` | `rejected_winding_violation` |
`not_checked`), `decision` (`auto_accept` | `present_to_human` |
`still_human`), `rank_score_area_unlocked_cm2`, `protocol_version`,
`config_hash`.

Cross-field rule: a topology-rejected region may not be `auto_accept`.

### 2. Audit record — one per cube per arm

Required fields: `cube_id`, `arm`, `interventions`,
`intervention_region_ids` (one id per intervention in presentation order,
re-presentations repeat the id; length must equal `interventions`),
`verified_correct_area_cm2`, `label_source`, `area_scale_source`,
`n_elements_verified_correct`, `n_elements_incorrect`,
`n_elements_unverified`, `frozen_count`, `reconnected_count`,
`still_human_count`, `total_regions` (terminal counts must sum to it under
the proposed partition semantics — Savage to confirm, see PROTOCOL.md §6),
`agreement_threshold`, `protocol_version`, `config_hash`, `run_id`,
`code_version`, `input_hashes`.

The subset `cube_id / arm / interventions / verified_correct_area_cm2 /
frozen_count / reconnected_count / still_human_count / total_regions` feeds
`CubeRecord` / the CLI directly; the rest is provenance the headline number
must trace to.

### 3. Decision-log entry — one per presented region (v0.1 logging only)

Required fields: `cube_id`, `region_id`, `presented_rank` (≥1),
`agreement_score_min`, `area_cm2`, `human_decision`
(`accept` | `reject` | `edit` | `defer`), **`bias_applied: false`**,
**`bias_version: null`**, `protocol_version`, `config_hash`.

These logged examples are the training material for a future v0.2 bias.
In v0.1 they change nothing about ranking or acceptance, and the README /
entry text must say exactly that.

## Current skeleton bugs to fix in `sa6ag9/sheetkeeper`

As seeded (README, `docs/MEASUREMENT.md`, `sheetkeeper/orchestrator.py`;
per task brief — not re-verified against the live repo in this local build):

1. **Missing modules**: `topology` / `uncertainty` / `wrappers` modules do
   not exist yet, so `orchestrator.py` imports fail. The package cannot be
   imported, let alone run, until they land or the imports are made lazy /
   stubbed honestly.
2. **Relative imports `..wrappers`**: a `..` relative import from inside
   the `sheetkeeper` package escapes the top-level package and will fail
   (`attempted relative import beyond top-level package`) under normal
   package execution. It should be `.wrappers` (same package) or an
   absolute import, matching wherever the wrappers module actually lands.
3. **`cli` module absent**: any README/entry-point reference to a CLI
   module that does not exist is a broken promise; either land `cli.py` or
   remove the reference until it exists.
4. **README reproduce command vs repo layout**: the reproduce command must
   match the actual layout (package name, module path, working directory)
   and be run cold from a fresh clone before it is claimed. A command that
   only works in the author's tree is not a reproduction path.
5. **Bias claim must be scoped to v0.2**: decision logging is present in
   the skeleton, but any README wording implying the logged decisions
   already bias ranking/acceptance (a closed loop) overclaims v0.1. Scope
   it in the README itself: *"v0.1 logs decision examples only; bias
   application lands in v0.2."*

Suggested fix order: (2) import path + (1) minimal real modules or honest
stubs → (3)/(4) CLI + cold-tested reproduce command → (5) README scope
sentence → wire proposal/audit emission to the contract above → run the
58-cube three-arm measurement under `PROTOCOL.md` with τ frozen first.

## Decisions still Savage's

- Freeze τ (proposed 0.90) and confirm element type / connectivity.
- Confirm `frozen / reconnected / still_human` partition semantics.
- Confirm Baseline A construction (real manual run vs labelled manual-proxy)
  and the demo/headline cube set.
- Confirm winding sampling spacing makes `|Δw| > 1` a true violation on
  real paths (TOPOLOGY_FIXTURES.md, "What this does not prove").
