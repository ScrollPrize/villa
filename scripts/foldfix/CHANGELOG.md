# Changelog

## 2026-12-29 — package integrity fix (post-submission)

Prompted by the Future-Back audit of the published package
(2026-12-29, finding FF-b): FoldFix shipped no manifest and no verify
script, and no shipped code read `evidence/*.json` as input — a silent
edit to a published evidence number (the audit planted det_min
33.366 → 58.366 in `evidence/gt_final.json`) was invisible to everything
in the package. The numbers themselves were regenerated from custody
data by the audit and matched exactly; the gap was the package's
self-verification surface. This change closes it, following the pattern
the sibling packages (AskInk, Scrollphase Pinpoint) already ship:

- **Added `SHA256SUMS`** — sha256 of every file in the shipped tree
  (the manifest does not list itself).
- **Added `verify.py`** — stdlib-only; checks every manifest entry
  (present + hash-exact), explicitly requires the `evidence/*.json`
  set to be manifest-covered, fails loud naming the offending file,
  and exits nonzero on any mismatch.
- **`src/witness.py`** — default pairing aligned with the published
  stage-3 final report: `mask_final.npz` + `out_plateA_d1` (previously
  `mask.npz` + `june_fixed`, the stage-2 pairing, documented only in
  RESULTS3 prose). Verified: a default run now reproduces
  `evidence/witness_report.json` exactly (mask 112 knots, 0 changed
  outside the mask).

No evidence file, number, or result text was changed.
