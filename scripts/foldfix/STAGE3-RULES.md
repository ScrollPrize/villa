# FoldFix Stage 3 — Pre-committed improvement rules

**Committed:** 2026-12-30T03:49Z
**Status at commit time:** Stages 1–2 are complete and reported
(`RESULTS.md`, `RESULTS2.md`). The stage-1 threshold
(`THRESHOLD.md`, det ≤ 0 OR intra > 120° OR adj > 120°) is **not**
changed by anything in this stage. No stage-3 June variant has been
run at commit time. The only new measurements that exist are Knights'
synthetic refill results (PR #171, labelled synthetic in his filing).

## What is being tested

1. **Harmonic refill** (Knights' contract, PR #171): discrete Laplace
   solve over the unknown set, Dirichlet anchors, no overshoot.
   Head-to-head against the shipped plate (`fit.geometry`, #3135's
   geometry stage) on (a) the stage-2 leave-out harness, unchanged
   (same window, same hole, same metrics; plate benchmark 0.310 vx
   mean 3D error), and (b) the full June chain on the stage-2 mask
   (refill → witness → rescan at the committed threshold).
2. **Anchor rule B** (traced-only anchors): repair-filled knots inside
   a refill window are solved as auxiliary unknowns and never written;
   anchors are input-valid (traced) knots only. Stage 2 used rule A
   (anchors = all non-hole Hermite values, including repair fill).
3. **Dilation d=1** (Knights): mask_d1 = dilate(mask, 1) ∩ filled.
4. **Cluster escalation** for component 902 (see R3).

## Decision rules (fixed before any run)

- **R1 (method).** The shipped refill method is decided by the
  leave-out mean 3D error. If harmonic and plate are within 5% of
  each other there, the GT-span rescan on June decides; if still
  tied, the plate ships (incumbent).
- **R2 (anchors).** Rule B is adopted per region if (i) it runs under
  the shipped method's own constraints, (ii) its rescan shows no new
  repair-touching flags at that region versus rule A, and (iii) it
  strictly reduces repair-touching flags at that region or removes a
  stage-2 edge effect there. Otherwise rule A stands for that region.
  (Under the plate, rule B is expressible only where `fit.geometry`'s
  window rule — dims in [9, 72], hole inside the 4-knot inset —
  admits the rule-B hole; where it does not, that infeasibility is
  recorded, not worked around.)
- **R3 (cluster escalation, one shot).** If, after the shipped
  refill, component 902 still has repair-touching flags, escalate
  once: mask := all filled knots of component 902 (the full filled
  component), refill := harmonic bridge anchored only on traced
  knots (bbox + 2 collar). The plate cannot express this mask: the
  component's filled stripe is 152 rows long, beyond the plate's
  72-row window rule. Adopt the escalation output for component 902
  only if its repair-touching flags reach 0, no repair-touching
  flags appear anywhere else versus the pre-escalation rescan, and
  the witness stays exact. The cluster's label does not change: it
  remains our finding, not reviewer-verified, cleared or not.
- **R4 (dilation).** mask_d1 is adopted only if, under the shipped
  method + anchor rules, total repair-touching flags strictly
  decrease versus the undilated shipped configuration, the GT span
  stays clean, no new flags appear anywhere in the full flag set,
  and the witness stays exact. The price (extra vertices rewritten
  versus the stage-2 mask's 72) is reported either way.
- **R5 (site 933).** No separate fix is attempted. Its outcome rides
  on R2/R4; whatever remains is disclosed.
- **R6 (witness is hard).** Any configuration that moves an
  input-valid vertex, changes a vertex outside its mask, or changes
  the filled-vertex count is rejected outright, whatever its rescan
  says.

## What would change this file

Nothing retroactively. Outcomes are reported against these rules in
`RESULTS3.md`, including the ones that fail.
