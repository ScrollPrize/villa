# Changelog

## 2026-12-30 — honesty pass: cluster count + cold-reproduction language

Prompted by Knights' go-getter review (KNIGHTS-TO-TIGHTS-1095,
findings M1/M2) and the ruling to fix every breakable sentence
before judging. Every number below was recomputed first-hand from
the custody flag sets and meshes before any text changed:

- **Candidate cluster is 25 quads, not 27.** Recount of the 38
  repair-introduced flags (Hermite-output flags touching a
  repair-filled vertex; that set is identical to the Hermite-only
  flag set): 2 GT-span + 25 cluster (rows 1613–1616: 5 + 6 + 7 + 7)
  + 2 at (1604, 8066–8067) + 9 degenerate = 38. `RESULTS.md`,
  `RESULTS3.md`, `README.md`, and the villa PR body said 27 in four
  places; all corrected. The cluster's signal extremes
  (det −117.62, adj 140.77°) were and are correct.
- **Removal accounting corrected** (`RESULTS3.md` §5): the shipped
  refill removes 20 of the 38 (2 GT-span + both 933 seeds + 16 of
  the cluster's 25), not "12 of the cluster's 27". The end-to-end
  38 → 18 arc and the dilation step 33 → 18 are now stated
  distinctly wherever either appears. In this pass the stage-2
  rescan was re-derived from the custody meshes (536 total /
  33 repair-touching = 21 cluster + 3 at the 933 site + 9 degenerate
  + 0 GT) and the final 521-flag set verified as a strict subset of
  the stage-2 set (15 removed, 0 added).
- **Cold-reproduction language rewritten to the exact truth**
  (README "Reproduce", the villa PR body, a correction note in
  `RESULTS3.md`, and custody notes in the RESULTS files' "Files"
  sections). From the shipped tree alone, only `verify.py` and the
  synthetic `src/controls.py` run — the latter was re-run cold in
  this pass and reproduces the §2 control numbers exactly. The June
  sequence does not run from the package alone: no mesh arrays or
  regenerated intermediates are shipped, 11 `src/` scripts read the
  June mesh from a hardcoded build-directory path, and
  `orientation_probe.py` needs the unshipped `mask_explore.json`.
  The earlier "reproduced cold from this package" phrasing and the
  stage-3 addendum's cold-test claim (a build-directory run) are
  corrected accordingly.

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
