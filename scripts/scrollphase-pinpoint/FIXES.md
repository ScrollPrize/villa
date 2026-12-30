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
