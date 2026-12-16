# Reconstruction check: which volume for my ink model, and is my split held out?

Two questions come up whenever a scroll gets a new reconstruction (for example the `vctomo` volumes, which
3D ink prize submissions may use instead of the old ones):

1. **Which reconstruction should my ink model run on, and do I need to retrain?** → `compare`
2. **Is my train/test split by segment really held out, or do train and test cover the same papyrus in 3D?** → `leakage`

For sharpness and noise of the reconstructions themselves, use the Fourier shell correlation tool from
`foundation/vc_tomography/evaluation/shell_correlation.py` (#2881); this package does not repeat it.

## Install

CPU only, no model extras needed. Python ≥ 3.14 (as for the rest of `vesuvius`). From `villa/vesuvius`:

```bash
uv venv .venv-check                       # or: python -m venv .venv-check (needs ensurepip)
uv pip install --python .venv-check/bin/python -e . scipy tifffile imagecodecs pytest
.venv-check/bin/python -m pytest tests/ink_detection/test_reconstruction_check.py
```
`imagecodecs` is needed to read the LZW-compressed mesh TIFFs from the open-data bucket.
Running your ink model on the surface volumes (step 2 below) uses the normal villa ink inference and its own environment.

## 1. `compare`: same model, two reconstructions, paired per segment

1. Pick segments that exist on both reconstructions (same UV surface, rendered from each volume).
2. Run your model with the normal villa ink inference on both surface volumes of each segment.
3. Write `pairs.csv` (paths relative to the CSV; `../other_dir/...` and absolute paths work; maps as 2D TIFF or `.npy`, uint8 0–255 or float 0–1):

   ```csv
   segment,a,b,labels,valid
   w052,old/w052.tif,vctomo/w052.tif,labels/w052.tif,
   ```
   `a` = reference reconstruction, `b` = candidate. `valid` is optional (pixels > 0 are used).
   `labels` is optional: ink = value ≥ 0.5, background = value ≤ 0.3 (0–255 maps are scaled), and **0 means "ignore"** –
   so encode e.g. 255 = ink, 1 = background, 0 = unlabeled. Plain binary labels (0 = background, 1/255 = ink) need
   `--zero-is-background`; without it the tool warns that the AUC is undefined.
   **Use at least 8 segments:** with p < 0.01 a verdict needs ≥ 8 segments that all agree; with fewer the result is always
   "no clear difference" (the tool warns).
4. Run
   ```bash
   python -m vesuvius.ink_detection.reconstruction_check.compare --pairs pairs.csv --out report/
   ```
   `report/segments.csv` has one row per segment (sep_a/b, auc_a/b, delta_sep, delta_auc, block and label pixel counts);
   `report/summary.json` has the paired verdicts. Memory: ~20 bytes per pixel of the largest segment; our 11 PHerc0172
   segments (up to 200 Mpx each) needed 3.7 GB RAM and ~75 s.

What it measures:
- **Separation** (no labels needed): 4×4-pixel block means; blocks in the top 5 % of *both* maps count as ink, blocks in the bottom 50 % of *both* maps as background; separation = (ink mean − background mean) / pooled SD, per map.
  It is sensitive to how *uniform* the strongest ink is, not only to how far ink is from background, so read it together with the AUC.
- **AUC** against your labels, per map (only with labels). Labels made on one reconstruction favour that reconstruction.
- **Verdict** per measure: Δ = (b − a)/a per segment; "b better"/"a better" only if a two-sided sign test gives p < 0.01 **and** |median Δ| ≥ 5 %; otherwise "no clear difference". Change `--p` / `--min-change` only before looking at results.

### Decision table

Run `compare` twice: (i) your current model on old vs new, (ii) if you retrained, the retrained model on new vs the old model on old.

| (i) current model, old → new | (ii) retrained on new vs current on old | What to do |
|---|---|---|
| no clear difference | – | Use either volume; no retraining needed. |
| new better | – | Run on the new volume. |
| old better, AUC also drops | new ≥ old (no clear difference or better) | Retrain on the new volume, or stay on old. |
| old better, AUC also drops | old still better | Stay on the old volume; the new one loses signal for this model. |
| old better on separation, AUC unchanged | – | Mostly a uniformity effect; check images before deciding. |

Before trusting any of this, check that your test segments are held out (section 2).

### Tested on PHerc0172 (old `20241024131838` vs vctomo `20261206143101`)
11 held-out segments in full, ink_9um fine-tuned once on old and once on vctomo inputs (same labels), seed 42;
labels = team predictions on old (ink ≥ 0.5, background ≤ 0.3, eroded), valid = all team maps > 0.

| Comparison | Separation | AUC (both maps > 0) |
|---|---|---|
| old-trained model: old (a) vs vctomo (b) | 7 better / 4 worse, +1.1 %, no clear difference | 0/11 better, p 0.001, but only −0.4 % (< 5 %) → no clear difference (mean 0.920 → 0.916) |
| old-trained on old (a) vs vctomo-trained on vctomo (b) | 2/9, −3.1 %, p 0.065, no clear difference | 2/9, −0.2 %, no clear difference (0.920 → 0.918) |

Read with the table above: the old-trained model works on vctomo about as well as on old, and retraining on vctomo
does not beat it, so for this scroll and model there is no reason to switch or retrain. (The two team models, by
contrast, lose ~35 % separation on vctomo without retraining.) These numbers reproduce our earlier per-segment
analysis exactly (separation and AUC per segment).

**Only tested on PHerc0172.** Public vctomo reconstructions currently exist for PHerc0125, PHerc0172 and PHerc0306B;
PHerc0125 has no public segments yet, so the ink part could not be tested on a second scroll.

## 2. `leakage`: 3D overlap between train and test segments

```bash
python -m vesuvius.ink_detection.reconstruction_check.leakage \
    --scroll PHerc0172 --volume 20241024131838 --train @train.txt --test @test.txt --out leak/
```
- `train.txt` / `test.txt`: one segment name per line. Meshes come from the open-data bucket (or `--local-meshes DIR`).
  If a segment has several meshes on the volume (e.g. a `-t2` variant), choose one with `--mesh-tag 9.362um.tifxyz`.
- Needs internet access unless `--local-meshes` is used; meshes are cached in `--cache` (default `./mesh_cache`,
  ~1–10 MB per segment).
- `--patch` = your training patch size (default 128). Only specific training tiles / evaluation areas:
  `--train-tiles` / `--test-regions` (JSON list of `{"seg", "y0", "x0", "size"}` in surface-volume pixels).
- `--step-train` / `--step-test` (default 5 / 10 px): mesh sampling; distances are accurate to ~0.7 × step, larger
  steps are faster (use `--step-train 10` for whole segments).
- Outputs: `test_per_segment.csv` (per test segment: `share_S1`, `share_S2` = share of its surface within S1 = patch size /
  S2 = 20 voxels of a training patch, `min_dist`); `train_per_segment.csv` (per training segment: patches, `below_S1`,
  `below_S2`, shares, `min_dist` – which segments cause the overlap); `train_patches.csv` (every patch, its distance and
  nearest test segment); `summary.json` (totals and `max_test_share_S2`).

Rule of thumb (ours, not a standard): a test share within 20 voxels above ~1 %, or a closest distance below ~1 voxel,
means train and test contain the same papyrus. Remove the causing training segments (usually the direct neighbour
windings and auto-grown segments that cross windings), check again, and report affected test segments separately.
The check measures mesh distance, not "same ink": 1–20 voxels can also be the neighbouring sheet.

### Tested on
- **PHerc0172** (old meshes, 19 training segments, our training tiles and evaluation areas): reproduces our
  earlier check exactly: 4 864 training patches, 25 % within 20 voxels of a test surface, but only 0–1.4 % of each
  evaluation area (closest 10.9 voxels). A naive split (test = 11 windings ≡ 0 mod 4, train = all other 42 segments)
  gives 65–92 % of every test segment within 20 voxels, closest 0.02–0.15 voxels. **The tool found a leak in our own split
  that we had missed:** our 76 training tiles against the **whole** test segments (not only the evaluation crops) give
  0.1–2.3 % per segment, 5 of 11 above 1 %, closest 0.04 voxels. Re-evaluating the full-segment comparison without those spots changed no verdict (all medians within 0.5 points).
- **PHerc0139** (meshes on `20250728140407`, `--mesh-tag 9.362um.tifxyz`; 37 segments with a winding number,
  one listed segment without mesh files left out): test = 9 windings ≡ 0 mod 4.
  - naive split (train = the other 28): 69–96 % of each test surface within 20 voxels, closest 0.03–0.17 voxels;
  - leaving out direct neighbours (train = 9 windings ≡ 2 mod 4): still 9–55 %, closest 0.1–1.3 voxels – the surfaces
    touch. The split that was clean on PHerc0172 is **not** clean on PHerc0139, so check every scroll.

Tests: `pytest tests/ink_detection/test_reconstruction_check.py` (synthetic maps and sheets, CPU only).
