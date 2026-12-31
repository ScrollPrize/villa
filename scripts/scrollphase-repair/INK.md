# Does a better surface recover more annotated ink?

[Recount the predictions](#study-records) · [Rebuild from CT](#detector-replay-with-the-original-records) · [Independent verification](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification)

**The mesh improved substantially. The ink result depended on the comparator.** At the same false-positive budget, Scrollphase Repair recovered 44,434 more annotated ink pixels than VC3D inpaint and 2,286 fewer than the published M7 repair. The two M7-based fits have access to surface predictions that the inpaint baseline lacks. The primary test covered 24 artificial omissions on two windings of one scroll, PHerc. 1447.

| Surface | Within 3 normal voxels | w058 recall | w060 recall | Pooled ink hits | Pooled recall |
|---|---:|---:|---:|---:|---:|
| VC3D inpaint | 47.71% | 42.63% | 2.89% | 89,933 | 23.98% |
| Published M7 repair | 69.39% | 44.70% | 27.10% | 136,653 | 36.44% |
| **Scrollphase Repair** | **89.27%** | 45.59% | 24.79% | 134,367 | 35.83% |
| Experimental ridge fit | 80.22% | 48.11% | 26.53% | 142,440 | 37.98% |
| Intact reference | 100.00% | 49.48% | 28.29% | 148,270 | 39.54% |

All five rows used 53,818 false positives across 1,076,383 annotated background pixels. There were 375,004 annotated ink pixels. A hit is a pixel in the public ink mask. Pixels in the same stroke share information. Counts describe correlated pixels, with no claim of deciphered letters.

The alternate ridge fit beat the published M7 repair by 5,787 hits overall. In w058 gap 9 alone its gain was 16,066. Leaving that gap out with thresholds fixed reverses the difference. The released algorithm remains the preselected transport fit. Its geometry result stays positive when any one gap is removed, as detailed in [the geometry study](METHOD.md).

## Results by gap

On w058 gap 8 the fit recovers 4,046 of 4,096 hidden coordinates within tolerance, compared with 1,197 for the M7 baseline. This is blank papyrus according to the labels. Gaps 9 and 12 have the largest gain and loss in ink hits versus M7. On w060 gap 1, 303 displacements exceed ten normal voxels, 77% of the released fit's large errors. Gap 9 on w060 has no valid labels and contributes only to geometry.

### Which pixels changed?

Using the two public certainty masks, we compared the exact locations of positives in the [frozen binary calls](results/ink/calls.npz). For the M7 comparison the fitter gains 1,781 hits on w058 and loses 4,067 on w060. The [paired pixel counts](https://github.com/sa6ag9/villa/blob/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification/paired.csv) show each gap and all four agreement cells for both labeled classes.

| Against | Ink detected only by Repair | Ink detected only by control | Net hits | Background calls changed in each direction |
| --- | ---: | ---: | ---: | ---: |
| VC3D inpaint | 65,579 | 21,145 | +44,434 | 33,728 |
| Published M7 | 21,139 | 23,425 | −2,286 | 22,836 |

False-call totals are matched per winding. Individual gaps have different totals, and the same number of false calls can occur in different places. Comparing geometry and hits requires both measurements.

## Study design and outcomes

We selected the transport fit before retrieving the intact coordinates for this comparison. We knew aggregate public results and had used this scroll before. We first ran 46 overlapping development omissions on strips of surviving surface. We fixed the arrays for the nine inferences and the reader settings, then completed and checked the detector outputs before obtaining the two label files for scoring. The study records contain hashes of the geometry, CT inputs and predictions.

- The matching scan is PHerc. 1447, volume 20250521151220 at 8.64 µm. We used 627 distinct level-zero CT blocks for detector input. Two further blocks served only the section images.
- Each mesh has 288 × 384 knots. Each of its twelve omissions has 64 × 64 knots. We interpolated positions and unit normals at the centers of 384 × 384 render pixels per tile. The 17 native CT planes run from +8.5 to −7.5 voxels. Unsupported points are zero outside the scored center. Any missing ray inside a repaired square aborts the trial.
- Each surface uses the same 24 non-overlapping Reader V3 tiles in CPU float32. The 1st and 99th percentiles clip each tile. We subtract its median and divide by 1.4826 times median absolute deviation, using standard deviation or 1 if needed. We smooth the full logit map with a Gaussian of σ 4 pixels and score the certain pixels of the central 256 × 256 squares. The released contours and control meshes are the original authors' inputs. We ran the matched renders and reader here.
- For each method and winding, rank the scores from high to low. Take the last complete tie group that keeps false positives at or below 5% of labeled background. Hits and false positives pool by summation across windings. Average precision uses full tied groups and is reported separately by winding. This evaluates ranking at matched budgets. It does not supply a production threshold on unlabeled data.
- The released fit's average precision is 0.7068 and 0.5255 on w058 and w060. The published M7 repair gives 0.7055 and 0.5387. All nine fits and all 216 per-gap results include the negative comparisons. Each gap's hits use the winding cutoff. Its AP uses rankings within the gap. AP is empty if either class is absent.
- The graph-based ridge alternative measures M7 along the initial normals at offsets ±44. It optimizes integer displacements in ±24, attracted to supported depth peaks, with a neighbor penalty and a fixed outer ring. A separate continuous relaxation follows. Only the discrete step has a graph-cut guarantee. The motion alternative also matches local profiles across edges. These are research comparators. Their parameters are in [alternatives.py](examples/alternatives.py).

A subsequent border-normalization experiment used the surviving outer strip to estimate the tile's median and lower spread. Recall on the released fit rose from 24.79% to 30.65% on w060 and fell from 45.59% to 10.28% on w058. The rank variant also lost on w058. We rejected both changes. The code is [rim.py](examples/rim.py). The original results above remain unchanged.

## Offline tests

From this directory, run the sampling and scoring tests without downloading any data. The included [measurement register](results/ink/measured.json) enables the manifest test. Expect 15 tests and no skips.

```sh
python -m pip install .
python examples/test_ink.py -v
```

## Study records

From `scripts/scrollphase-repair`, the first check needs only the included [predicted calls](results/ink/calls.npz), [receipt](results/ink/ink-receipt.json), [winding and pooled scores](results/ink/ink-summary.csv), [per-gap scores](results/ink/ink-by-gap.csv) and two public label files. The compressed predictions occupy 54,168 bytes. Their SHA-256 is `8d5efb54a0e4b541e2a38ca9b7057c0e3d59012206e590281066fb81cd6a7b1e`.

The [standalone verifier](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification) checks these calls using a second implementation. The [tile register](results/ink/tile-locks.json), [geometry inputs](results/ink/geometry-lock.json), [measured block hashes](results/ink/measured.json) and [section locations](results/ink/sections.json) support the full CT replay. Compare geometry with the [per-region](results/ink/geometry-per-region.csv) and [pooled](results/ink/geometry-summary.csv) records. Public source data, masks, model weights and reader code stay with their providers.

### Recount with the original records

Use Python 3.12 for the optional replication. This command downloads only the two public label files. Omit `--fetch` if they are already cached.

```sh
python examples/ink_verify.py pinned-data --fetch
```

A successful run verifies 216 gap rows and 27 sets of summary counts. This check cannot establish the threshold itself, the source of a mask or its average precision. Use the continuous replay for those questions.

### Detector replay with the original records

The commands below use relative paths. Keep generated artifacts out of version control. Use a local environment with a 64-bit CPU and at least 8 GB RAM. Tested with CPython 3.12, NumPy 2.5.5, SciPy 1.17.0, CPU PyTorch 2.8.0, tifffile 2026.12.12 and Pillow 13.0.0. For plots install DejaVu Sans. The optional solver for the five extra alternatives needs Scrollphase 0.5.0, Python development headers and a C++17 compiler. You can omit that module for the four primary surfaces.

Run the recount above to populate the label files and the [geometry test](METHOD.md#repeat-the-geometry-test) to generate the fits. Then prepare the reader from the public upstream sources. The preparation command pulls eleven Git blobs from ScrollPrize/villa and the Reader V3 checkpoint. It removes imports for the unused Primus and DINOv2 networks from the network builder and verifies the resulting files by SHA-256. Inspect the files in the dedicated vendor directory before inference. The reader loads weights only and checks the entire state dictionary. Use a disposable working copy or separate data paths for the replay.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python examples/prepare_reader.py ../reader-inputs --fetch
python examples/ink_replay.py pinned-data fits ../reader-output \
  --vendor ../reader-inputs/vendor --weights ../reader-inputs/v3.pth \
  --ct-cache ../ct-cache --sections --fetch
python examples/ink_score.py ../reader-output pinned-data ../scores
python examples/ink_plates.py pinned-data fits ../reader-output ../reader-output/plates pinned-data ../plates
```

Budget about 2 GB combined cache and output space. Each CT object is 2 MiB. Omitting `--ct-cache` avoids the disk copy and may repeat downloads. The code resumes completed tiles. Use a new directory if the set of methods or section option changes. The four-model replay verifies the calibrated fit against its original XYZ hash and verifies every CT stack against the registered measurements. Floating-point scores may differ by CPU or library versions. The replay prints an exact or different verdict for each logit array. Use the independent verifier to make a mismatch fail the check. Output receipts can differ from the historical record because they include the replay code's own hash.

For all nine surfaces, install the [pinned Scrollphase solver](https://github.com/sa6ag9/villa/tree/8ca9ea6e443fbc4c7889ef172d7d0153ab5173ab/scripts/scrollphase). The following uses a sparse checkout to avoid checking out other tools. Use a fresh directory. The four primary surfaces above work without this step.

```sh
solver=$(mktemp -d)
git clone --filter=blob:none --sparse --single-branch --branch scrollphase-0.5.0 https://github.com/sa6ag9/villa.git "$solver"
git -C "$solver" sparse-checkout set scripts/scrollphase
git -C "$solver" checkout --detach 8ca9ea6e443fbc4c7889ef172d7d0153ab5173ab
python -m pip install "$solver/scripts/scrollphase"
python examples/alternatives.py pinned-data cache/m7 fits
python examples/ink_replay.py pinned-data fits ../full-output --full --geometry-only --fetch
python examples/ink_replay.py pinned-data fits ../full-output --full \
  --vendor ../reader-inputs/vendor --weights ../reader-inputs/v3.pth \
  --ct-cache ../ct-cache --sections --fetch
python examples/ink_score.py ../full-output pinned-data ../full-scores --full
python examples/rim.py ../full-output pinned-data ../follow-up
```

Use the [standalone verifier](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification) with `--layers ../full-output` to test the continuous predictions against the pinned calls independently. For the four-surface run use `--layers ../reader-output --primary`.

All roles and credit for the original data and control fits are listed in [METHOD.md](METHOD.md#sources-and-terms). Additional credit goes to Domenico Russo for [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and to the [Vesuvius Challenge team](https://github.com/ScrollPrize/villa) for the model architecture. The software license does not replace the licenses for source data, rendered CT, labels or third-party software. Use the figures and derived data for research under the source terms, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
