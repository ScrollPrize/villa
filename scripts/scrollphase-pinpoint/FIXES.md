# Independent treatment — fixes and audit record

Scrollphase Pinpoint 0.1.0 was independently verified on 2026-12-30 (CPU,
CPython 3.12 venv, dependencies pinned by `requirements-tested.txt`)
before publication to this repository.

**Text fixes required: none.** No document in the package overclaims
against its own included evidence, so no Entrant or Release text was
changed and `SHA256SUMS` stands as delivered. Every quantitative claim
in README.md, RESULTS.md, METHOD.md, QA.md, SUBMISSION.md and
SOURCES.md that can be recomputed from the included evidence was
recomputed independently and matched digit-for-digit, including:

- Primary cohort (127 regions, 520,192 positions): Repair 445,859
  within-3 (85.7105%), 9,438 beyond-10; automatic 452,224 (86.9341%),
  8,571 — a gain of exactly 6,365 positions and 867 fewer severe
  deviations. Simulated pin: 462,435 (88.8970%), 5,857 severe.
- Automatic is worse on w058 (133,691 vs 133,843 within-3; severe
  2,185 → 2,393), as RESULTS.md states.
- Supplementary 54-region cohort: automatic severe count rose
  2,080 → 2,454, as README.md and RESULTS.md state.
- Known-ink check: automatic 455,180 vs Repair 443,313 labeled pixels
  (+11,867 = 30,215 gained − 18,348 lost) at identical 69,518 false
  calls; per-winding gains in five of six windings (only PHerc. 841
  T036 lost, −1,260); leave-one-winding-out range +4,226 to +13,127
  matches the endpoints implied by the per-winding table.
- Simulated-operator nature is stated wherever the assisted numbers
  appear (README, RESULTS "No real operator was timed or evaluated",
  SUBMISSION "A human operator study remains open").

Verification performed: `sha256sum -c` (123/123 OK); `verify.py`
stdlib-only PASS; `verify.py --full` PASS; `verify.py --full
--installed` PASS; `verification/replay.py` PASS (15 exact rows
including output hashes); `verification/counts.py` PASS (3,615 rows
recounted); `verification/reading.py` PASS (216 region rows, 36
winding rows, 108 controls); unit tests 22/22 pass; reading tests
7/7 pass. The synthetic demo was run end to end (demo → scan →
verify → apply with the −3 voxel choice): 480 selected knots changed,
660 exterior knots bit-identical, 0 left open, matching the recorded
outcome. Reading-replay steps 2–3 require downloading the original
annotations, CT blocks and an external model checkpoint and were not
run; the offline step-1 audit passed.

One wording observation, recorded without edit: SUBMISSION.md's
Failures bullet "lost three-voxel coverage in 22 of the 127 simulated
cases" refers to the simulated-pin trial (86 improved / 19 tied / 22
lost, as RESULTS.md states precisely). The automatic method's own
per-region record (74 improved / 15 tied / 38 lost) is fully derivable
from the included `evidence/summary/regions.csv`. The number as
stated is accurate for the pin trial, so the text stands.

## Addendum — 2026-12-29, Knights go-getter framing fixes (1095)

The audit above verified every recomputable number digit-for-digit and
required no text fixes on that standard. Knights' hostile framing pass
(KNIGHTS-TO-TIGHTS-1095) then found emphasis and scope problems the
digit audit did not cover. Each was re-verified first-hand against the
shipped tables before editing (per-region records recounted from
`regions.csv`: automatic 74/15/38, pin 86/19/22; winding shares
recomputed from `evidence/reading/winding.csv`). Applied:

- SUBMISSION.md Failures bullet now states the automatic method's own
  losses first (38 of 127 regions; w058 −152 within-3 / +208 severe;
  extension −1,238 / +374) before the simulated pin's 22.
- Selection framing: "127 of 736 eligible boxes with complete cached
  M7 support (569 excluded for missing cached blocks, 40 for benchmark
  overlap)" in README.md and SUBMISSION.md.
- Ink headline carries its construction: retrospective per-winding
  oracle thresholds, no deployable cutoff measured; T041 share 64.4%
  and PHerc. 1447 share +466 (3.9%) stated next to +11,867; pooled AP
  0.7782 vs 0.7706 with the 3-of-6 winding split stated.
- w062 concentration (+4,718 of +6,365) and the w058 automatic
  regression stated in README.md; Euclidean +3,530 beside the normal
  +6,365.
- Simulated-pin bullet carries the sign-accuracy bar (>87.5%) and the
  center comparator's better RMS/worst case.
- Freeze wording downgraded to "author-attested, not independently
  timestamped" in README.md, RESULTS.md and verification/PROTOCOL.md;
  the dangling `verification/transfer/transfer.py` pointer removed
  from PROTOCOL.md (the file is not in the package).
- `verify.py` scope stated precisely in README.md (one-case replay +
  recount + offline audits; the 3,615-row replay is a separate
  cached-input command), and `hashes()` now fails on unlisted files
  (allowlist: SHA256SUMS itself and this file).
- SUBMISSION.md no longer calls itself a draft; README.md links villa
  PR #3228; `NOTICE` added scoping the MIT license to code only
  (derived data keep their source terms, see SOURCES.md).
- SHA256SUMS regenerated for the changed files (NOTICE now listed);
  `verify.py` passes.

Not applied: the included-vs-excluded covariate table (a data
addition, not a framing fix) and the orientation-reversal tests/UI
anchoring (code work) — recorded here as open items from the same
review.

