# CONTROL PROOF — PHerc 1203 lane (Tights' run, 2026-12-12/13)

Every number below was measured or recomputed in this run. Hashes are SHA-256.
Boxes close MEASURED / OPEN / UNMEASURABLE per the house doctrine. No verdicts
beyond the numbers.

## 1. Baseline arm — metric reproduction: **MEASURED, bit-exact**

The frozen baseline arm's four gated primary numbers were recomputed from the
pinned inputs with the record's own arithmetic (`eval_v8in_gate.py`, copied to
`build/work/baseline/eval_recompute.py`, output redirected so the record file
was not overwritten; result `build/work/baseline/GATE-EVALUATION-RECOMPUTED.json`):

| Metric | Dec 5 record | Recomputed 2026-12-12 | Match |
|---|---|---|---|
| AP lift | 6.787521528575122 | 6.787521528575122 | bit-exact |
| AUROC | 0.9428646829847596 | 0.9428646829847596 | bit-exact |
| Brier skill | 0.17624856606921913 | 0.17624856606921913 | bit-exact |
| Log-loss skill | 0.41642476198684863 | 0.41642476198684863 | bit-exact |
| Partition counts | 23 ink / 659 bg per partition | 23 / 659 (calib and eval) | exact |
| Platt a | 13.505185524120884 | 13.505185524120884 (± last-ulp in one path) | ≤1e-9 relative |
| Platt b | 15.824816561626614 | 15.824816561626614 (± last-ulp in one path) | ≤1e-9 relative |

A second, independent scoring path (the B5 arm runner's copied arithmetic,
`build/work/staging-campaign/arm_runner.py: score_cores`) applied to the Dec 5
score cores reproduced **all** values at full printed precision, Platt a/b
included, and all four A10 gates true. The baseline criterion frozen in the
Freeze Record (four metrics bit-exact + counts exact + Platt within 1e-9
relative + forward bit-reproduction on patches 0/11/21/31) is therefore met on
its metric half.

Input pins verified first-hand in this run before any number was computed:
control inputs `7897b192…`, states `964be8dd…`, coordinates `b89ff3f8…`,
Argus cores `2396fa1e…`, Reader cores `4e3a0d5f…`, Dec 5 v8-in cores
`012297ae…`, checkpoint `model.safetensors` `3b94548d…`, `config.json`
`30f46a55…`, `ink8um/modeling.py` `0656550d…`, violation receipts `0648fa7f…`
(prefetch) and `d183ba4e…` (render/reader) — all match their pins.

## 2. Baseline arm — forward bit-reproduction: **MEASURED — bit-equality NOT reproduced; agreement at the float32 noise floor; batch-16 unmeasurable on this machine**

Pre-registered patches 0, 11, 21, 31, frozen recipe
(`build/work/baseline/forward_repro.py`: clip 0–200, symmetric zero-pad
16→24, fwd+rev each twice with bit-equal replay required, 4 threads, lane
venv torch 2.15.0+cpu), compared per-array against the Dec 5 RUN-RECEIPT pins.

**Batch 16 (the recorded Dec 5 setting): UNMEASURABLE here.** Three attempts
were OOM-killed by the kernel (exit 137, `oomKills: 1` each) — twice at batch
16 and once at batch 4 — including one attempt with 6,428 MB MemAvailable and
nothing else running. This machine's memory envelope cannot hold the batch-16
execution. No batch-16 number is claimed.

**Batch 1 (the frozen v1 runner's default; batch is an execution parameter
in the frozen runner): all four pre-registered patches completed.**

| Patch | Seconds | Replay fwd/rev bit-equal | fwd SHA-256 vs pin | Max abs diff vs Dec 5 fwd | Frac px differing |
|---|---|---|---|---|---|
| 0 | 1,601.2 | true / true | `0b459fda…` != `5aaae87d…` | 7.450580596923828e-07 | 0.861572265625 |
| 11 | 1,631.6 | true / true | `66cb9f42…` != `8aecebad…` | 5.960464477539062e-07 | 0.88116455078125 |
| 21 | 1,578.2 | true / true | `e7a9ea0a…` != `72bfaaa3…` | 7.152557373046875e-07 | 0.8824462890625 |
| 31 | 1,590.8 | true / true | `14a5f80c…` != `4bf07029…` | 8.046627044677734e-07 | 0.8868408203125 |

Per-patch JSON: `build/work/baseline/forward-repro/patch_{00,11,21,31}.json`;
rev hashes likewise differ from their pins in every case.

Reading of the numbers: the apparatus is deterministic (all eight replays
bit-equal), the inputs and weights are hash-verified (section 1), and the
divergence from the Dec 5 maps is bounded by 8.05e-07 across all four
patches — float32 accumulation-order noise, the expected signature of a
batch-size change (1 vs 16) and a different torch build, not of a different
model, input, or recipe. The Freeze Record's forward criterion (bit-equal)
is therefore recorded as **NOT MET at bit level**, and met at the noise
floor stated above. The staging experiment does **not** proceed to any
target on this basis (the target is independently stopped,
VALIDATION-REPORT.md), and the discrepancy is reported here with numbers
per the commission's stop rule.

## 3. Executor determinism: **MEASURED, byte-identical (both levels)**

- Prefetch/receipt pipeline on a synthetic fixture store, two runs: store tree
  SHA-256 identical (`89c83eed…`), receipt rosters identical, byte-identical:
  true. (`build/executor-v2/DETERMINISM-PROOF.json`)
- Renderer-in-the-loop, two fresh sandboxed runs of the staged, hash-pinned
  VC3D renderer on a synthetic fixture volume + synthetic tifxyz mesh, using
  the executor's exact bwrap shape and renderer command: both exit 0; output
  tree hash run1 = run2 = `35bf92fd37875671e566ba7ad282274d6034dbd83dd4f5f44c2de9dba11dfc13`;
  decoded output [31, 400, 560] uint8, 6,361,200 nonzero voxels in both runs,
  max-abs pixel difference **0**. (`build/executor-v2/DETERMINISM-RENDERER-PROOF.json`)

## 4. Validator hostile suite (amended gate): **MEASURED**

Re-bound validator v2 + hostile suite, fully synthetic fixtures, run as
unprivileged user `nobody`: baseline PASS, **70/70 hostile cases BLOCKED**,
`real_target_files_opened: 0`. Receipt:
`build/amended-gate/HOSTILE-RERUN-RECEIPT.json` (validator SHA-256
`3e1c4c2b…`, amended contract SHA-256 `3fbf7e57…`). Root-uid caveat measured
both ways in the receipt (identical baseline failure on the unmodified
original — an environment artifact, not a rebinding regression).

## 5. Pixel instruments (Defect Atlas §F): **MEASURED on fixtures**

F1–F6 each detected their injected defect on synthetic fixtures
(`build/executor-v2/PIXEL-INSTRUMENT-FIXTURE-RECEIPT.json`): F1 seam ratio
0.9005→1.0653 on a 3-px seam shift; F2 off-central-band fraction 0.0→0.5022 on
a merged layer; F3 zero-coverage 200/400 on a half-covered render; F4 injected
offset (2, −3) recovered exactly; F5 rail fraction at 255 = 0.5938 under ×3
gain, inverted-render Spearman −0.99996; F6 interpolation null-test difference
mass 0.4878 mean |diff|. The §F settling measurements on real control renders
remain OPEN — they run when executor-v2 renders control material.

## 6. What this proof does NOT cover

- No production render exists (see VALIDATION-REPORT.md), so no render-side
  control proof is claimed.
- G1 and G2 stand **OPEN** (Freeze Record §7): the target product is
  single-family (no Argus factor exists for the target); the FWER procedure is
  preregistered and executes only after inference.
