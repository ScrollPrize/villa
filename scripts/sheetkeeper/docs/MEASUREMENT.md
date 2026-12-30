# Measurement protocol

## Goal

Quantify human interventions per cm² of verified-correct surface on the same public Paris 4 cubes used in PRs #3135, #3136, and #3137.

## Protocol

1. Select the identical 58 historical Paris 4 cubes (or the subset with known ground-truth sheet labels).
2. For each cube:
   - Baseline A: current manual workflow (or the three tools run independently with no orchestration).
   - Baseline B: the three tools run sequentially by a human who still inspects every proposed join and repair.
   - SheetKeeper: single pass that pre-accepts agreement regions and only surfaces the ranked disagreement map.
3. An operator (or a recorded proxy using the existing verified labels) resolves only the disagreement sites.
4. Count:
   - Number of sites the operator must look at.
   - Final verified-correct connected area (cm²) after those interventions.
5. Report mean and per-cube:
   - interventions / cm²
   - reduction relative to Baseline A and Baseline B.

## Acceptance criterion for the progress prize write-up

A clear, reproducible reduction in interventions per cm² on the public cubes, with the full audit logs and the exact commands used.

All numbers must be generated from the public data; no private scroll required for the first measurement.
