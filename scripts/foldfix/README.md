# FoldFix

**Catch the folded repair the incumbent checks accepted — remove it, refill the span, and prove no valid vertex moved.**

FoldFix is a CPU pipeline for tifxyz quad meshes (Vesuvius Challenge surface format):

1. **Localize** — a full-mesh scanner computes, for every quad, a projected-Jacobian determinant (the fold criterion from the GrowPatch Retrace geometry code) and intra-quad / adjacent-quad face-normal angles, and returns the coordinates of folded quads.
2. **Mask** — flagged quads that touch repair-filled vertices seed a mask, grown across the orientation-reversed band of each filled component, then dilated by one knot and intersected with the repair-filled set (112 knots on the June case; dilation can never touch a traced vertex). Degenerate zero-area quads are a separate, disclosed class.
3. **Refill** — the masked span is refilled with Scrollphase Repair's geometry stage (clamped plate + curvature extension, villa PR #3135). A harmonic refill was measured head-to-head and rejected on evidence (`RESULTS3.md`).
4. **Prove** — a Witness pass compares input and output vertex by vertex: every input-valid vertex outside the mask must be bit-identical.

## The case it was built on

The June PHercParis4 mesh (`20260623143441-w038-045`, 2.4 µm, 2376 × 9268) and the original cubic-Hermite stripe repair of villa PR #3120 (commit `47f03ad`). The villa reviewer found that the repair's own row checks **accepted a locally folded repair** on this mesh and measured it by hand:

- Folded quad (1610, 6987): face normals **176.17°** apart. Linear interpolation at the same quad: **45.28°**.

## Measured results

The measured record of the June runs is in `evidence/`. What
reproduces from this package alone — and what does not — is stated
exactly under "Reproduce" below.

Threshold **pre-committed from synthetic controls before any June scan** (`THRESHOLD.md`, timestamped): flag if det_min ≤ 0, or intra-quad angle > 120°, or adjacent angle > 120°.

| Check | Result |
|---|---|
| Clean controls (1,086,602 quads: wavy sheet + tight-winding spiral) | **0 false positives** |
| Planted folds (10, two mechanisms) | **10 / 10 detected** |
| Regenerated #3120 output — valid vertices | 19,554,616, matching the reviewer's count, bit-identical |
| GT quad (1610, 6987), Hermite output | det **−16.08**, angle **176.17°** — digit-identical to the reviewer's published values |
| Linear control at the same quad | **45.28°** — digit-identical, correctly not flagged |
| After FoldFix — GT quad | det **+33.37**, angle **54.07°**, rescan **0 flags** in the span |
| Repair-introduced flags | **38 → 18** end to end (stage-2 refill 38 → 33, dilation 33 → 18; total flags on the output 541 → 521; the final flag set is a strict subset of the stage-2 set — no new flags anywhere) |
| Witness proof | **19,554,616 / 19,554,616 input-valid vertices bit-identical — 0 moved**; 0 changes outside the 112-vertex mask |
| Refill accuracy, leave-out test (16 held-out knots) | plate **0.31 vx** mean 3D error vs harmonic **1.31 vx** vs linear bridge **4.37 vx** — plate 14× better than linear |

Full records: `RESULTS.md` (stage 1: localizer, controls, scan), `RESULTS2.md` (stage 2: mask, refill, witness, rescan), and `RESULTS3.md` (stage 3: the improvement pass — harmonic head-to-head, anchor-rule and escalation attempts, dilation adoption, final re-verification).

## Honest scope

- The reviewer established **a mesh defect in a repair output** — not a physical fold in the papyrus. FoldFix claims the former, never the latter.
- Of 541 flags on the Hermite output, 503 pre-exist in the raw traced input. FoldFix's claims scope to the **38 repair-introduced flags**.
- A 25-quad candidate cluster near the verified site (rows 1613–1616 × cols 5909–5915) is **not cleared**: 9 of its quads still flag after the shipped refill, and a full-component traced-anchor re-bridge (measured in `RESULTS3.md`) cleared its interior but not its left seam, so it was not adopted. The cluster is **not promoted**: it stays a labelled candidate, our finding only.
- 9 degenerate last-row quads (det exactly 0, undefined normals) are excluded from the mask with reasons stated in `RESULTS2.md`; they still flag, as disclosed.
- The refill uses Scrollphase Repair's geometry stage verbatim. Its profile stage needs an M7 volume for PHerc. 1447, which does not exist for Paris 4; a mesh-profile substitute was measured in the leave-out test (1.62 vx) and **rejected on evidence** in favour of the plate alone (0.31 vx).

## Reproduce

**What runs from this package alone, with no data fetched:**

- `verify.py` — checks every shipped file against `SHA256SUMS`.
- `src/controls.py` — the synthetic planted controls (self-generated
  data; no June data involved). It reproduces the control numbers in
  `RESULTS.md` §2 exactly, and with them the basis of the
  pre-committed threshold.

**What does not run from this package alone: the June sequence.**
The package ships no mesh arrays and none of the regenerated
intermediates (`june_repaired_47f03ad/`, `mask*.npz`,
`june_flags_*.npz`, `june_fixed/`, `out_plateA_d1/` are
build-directory artifacts), and 11 of the `src/` scripts read the
June mesh from a hardcoded path in the author's build directory
(`~/workspace/vesuvius-builds/foldfix-gate/june-mesh/…`).
`orientation_probe.py` additionally consumes `mask_explore.json`, a
build-directory diagnostic that is not shipped. The June numbers in
`RESULTS*.md` and `evidence/` are the measured record of the runs as
executed in that build directory. Reproducing them means fetching
the mesh below, placing it at — or pointing the scripts to — that
path, and running the sequence so the intermediates regenerate in
dependency order:

1. Fetch the June mesh (public open data, SHA-256 pinned):
   `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260623143441-w038-045/mesh/20260623143441-on-20260411134726-2.4um.tifxyz/`
   - meta.json `b5364f7190c8229288319c541dc1f54c2c0a7fb928a7d8b70c1f213c6e762780`
   - x.tif `0bbfe97a6da394c64b9fe6d51192fe73429d41d72c334901335409ca7d7b9025`
   - y.tif `f125923a504ba14bfcd6296a57bfaf421dfec0b9cfd2d01921fc3221c8a45009`
   - z.tif `200d2a8f9f3d6287a27ad4418b9ba7f4a9094d9d058ca5d1c8e437d55076b118`
2. `regen_3120.py` — regenerate the #3120 original output (`stripe_repair_47f03ad.py` is PR #3120's code at that commit, included for reproduction); `scan_june.py` — scan at the committed threshold; `build_mask.py`, `finalize_mask.py`, `refill_final.py`, `witness.py`, `rescan.py`, `geometry_eval.py` — the fix and its proofs. Stage-3 experiments: `harmonic.py`, `leaveout2.py`, `run_variant.py`, `escalate.py`, `evaluate.py`.
3. The refill loads Scrollphase Repair's geometry stage from the **vendored copy included in this package** at `vendor/scrollphase_repair_3135/fit.py` (byte-identical to `sa6ag9/villa` branch `scrollphase-repair-1.0.0`, `scripts/scrollphase-repair/fit.py`; SHA-256 and attribution in `vendor/VENDOR.md`). No second checkout is needed; the scripts fall back to a sibling `scrollphase_repair_3135/` checkout if the vendored copy is absent.

Dependencies: Python 3, NumPy, SciPy, Pillow. CPU only.

## Why this exists

A repair tool shipped, its own safety checks passed its output, and the fold was caught by a reviewer's hand measurement. Surface tools that fill holes need an independent check on the geometry they create between rows — and a fix that provably touches nothing else. That is the gap FoldFix closes.

MIT licensed. Built by Nick Savage / Savage AI Studios with Tights and Knights.
