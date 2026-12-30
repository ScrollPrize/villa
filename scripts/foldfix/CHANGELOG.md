# Changelog

## 2026-12-29 — cold-reproduction loader fix + third-party attribution

Prompted by Knights' go-getter review (KNIGHTS-TO-TIGHTS-1095,
findings B1/B3), verified first-hand against this tree before editing:

- **Vendored `fit.py` loaders fixed.** All five loader sites
  (`src/refill_final.py`, `src/refill.py`, `src/geometry_eval.py`,
  `src/leaveout2.py`, `src/run_variant.py`) built the vendored path as
  `src/vendor/scrollphase_repair_3135/fit.py`, which does not exist —
  the vendored copy sits at repo-root `vendor/`. A cold run in a fresh
  clone died at import with FileNotFoundError. The primary path is now
  `HERE.parent / "vendor" / …`; the flat-layout fallback is unchanged.
- **Third-party attribution.** `src/stripe_repair_47f03ad.py` is villa
  PR #3120's code by leroyality and carried no header while the repo
  LICENSE asserted the author's copyright over the whole package. The
  file now carries its attribution/MIT header, `src/geometry_ref.py`
  carries a provenance note, and `NOTICE.md` scopes the package
  LICENSE to FoldFix's own files with third-party notices listed.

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
