# Does a better surface recover more annotated ink?

**The mesh improved substantially. The ink result depended on the comparator.** At the same false-positive budget, Scrollphase Repair recovered 44,434 more annotated ink pixels than VC3D inpaint and 2,286 fewer than the published M7 repair. The two M7-based fits have access to surface predictions that the inpaint baseline lacks. The primary test covered 24 artificial omissions on two windings of one scroll, PHerc. 1447.

| Surface | Within 3 normal voxels | w058 recall | w060 recall | Pooled ink hits | Pooled recall |
|---|---:|---:|---:|---:|---:|
| VC3D inpaint | 47.71% | 42.63% | 2.89% | 89,933 | 23.98% |
| Published M7 repair | 69.39% | 44.70% | 27.10% | 136,653 | 36.44% |
| **Scrollphase Repair** | **89.27%** | 45.59% | 24.79% | 134,367 | 35.83% |
| Experimental ridge fit | 80.22% | 48.11% | 26.53% | 142,440 | 37.98% |
| Intact reference | 100.00% | 49.48% | 28.29% | 148,270 | 39.54% |

All five rows used 53,818 false positives across 1,076,383 annotated background pixels. There were 375,004 annotated ink pixels. A hit is a pixel in the public ink mask. Pixels in the same stroke share information. These are neither independent trials nor letter counts.

The alternate ridge fit beat the published M7 repair by 5,787 hits overall. In [w058 gap 9](results/ink/plates/w058-09.png) alone its gain was 16,066. Leaving that gap out with thresholds fixed reverses the difference. The released algorithm remains the preselected transport fit. Its geometry result stays positive when any one gap is removed, as detailed in [the geometry study](METHOD.md).

## Inspect the evidence

Start at [w058 gap 8](results/ink/plates/w058-08.png). The fit recovers 4,046 of 4,096 hidden coordinates within tolerance, compared with 1,197 for the M7 baseline. This is blank papyrus according to the labels. [Gap 9](results/ink/plates/w058-09.png) has the largest positive change in ink hits versus M7. [Gap 12](results/ink/plates/w058-12.png) has the largest negative change. In [w060 gap 1](results/ink/plates/w060-01.png), 303 displacements exceed ten normal voxels, 77% of the released fit's large errors. Inspect [w058 gap 1](results/ink/plates/w058-01.png), [w058 gap 3](results/ink/plates/w058-03.png) and [w060 gap 11](results/ink/plates/w060-11.png) for geometry regressions.

![Four surfaces in the same CT and section, winding 58 gap 9](results/ink/plates/w058-09.png)

The [complete contact sheets](results/ink/GALLERY.md) show **all 24 gaps**. Each uses one fixed display range per row. Surface renders use the mesh at a half-voxel offset. The prediction row maps smoothed logits through the sigmoid function. The axial section sits at the rounded median Z of the hidden area on the intact mesh. The cyan and gold curves are intersections of triangulated meshes with that same plane. Both heights and coordinate axes refer to the original level-zero scan. Blue-gray areas indicate missing CT support or unknown labels. The label of w060 gap 9 has no valid pixels. That gap still contributes to geometry.

## Study design and outcomes

We selected the transport fit before retrieving the intact coordinates for this comparison. We knew aggregate public results and had used this scroll before. We first ran 46 overlapping development omissions on strips of surviving surface. We fixed the arrays for the nine inferences and the reader settings, then completed and checked the detector outputs before obtaining the two label files for scoring. The [geometry record](results/ink/geometry-lock.json), [CT and measurement record](results/ink/measured.json) and [individual prediction records](results/ink/tile-locks.json) provide integrity checks. Their hashes identify content. They are local records rather than independent timestamp certificates.

- The matching scan is PHerc. 1447, volume 20250521151220 at 8.64 µm. We used 627 distinct level-zero CT blocks for detector input. [Two further blocks](results/ink/sections.json) served only the section images.
- Each mesh has 288 × 384 knots. Each of its twelve omissions has 64 × 64 knots. We interpolated positions and unit normals at the centers of 384 × 384 render pixels per tile. The 17 native CT planes run from +8.5 to −7.5 voxels. Unsupported points are zero outside the scored center. Any missing ray inside a repaired square aborts the trial.
- Each surface uses the same 24 non-overlapping Reader V3 tiles in CPU float32. The 1st and 99th percentiles clip each tile. We subtract its median and divide by 1.4826 times median absolute deviation, using standard deviation or 1 if needed. We smooth the full logit map with a Gaussian of σ 4 pixels and score the certain pixels of the central 256 × 256 squares. The released contours and control meshes are the original authors' inputs. We ran the matched renders and reader here.
- For each method and winding, rank the scores from high to low. Take the last complete tie group that keeps false positives at or below 5% of labeled background. Hits and false positives pool by summation across windings. Average precision uses full tied groups and is reported separately by winding. This evaluates ranking at matched budgets. It does not supply a production threshold on unlabeled data.
- The released fit's average precision is 0.7068 and 0.5255 on w058 and w060. The published M7 repair gives 0.7055 and 0.5387. [All nine fits](results/ink/ink-summary.csv) and [all 216 per-gap results](results/ink/ink-by-gap.csv) include the negative comparisons. Each gap's hits use the winding cutoff. Its AP uses rankings within the gap. AP is empty if either class is absent.
- The graph-based ridge alternative measures M7 along the initial normals at offsets ±44. It optimizes integer displacements in ±24, attracted to supported depth peaks, with a neighbor penalty and a fixed outer ring. A separate continuous relaxation follows. Only the discrete step has a graph-cut guarantee. The motion alternative also matches local profiles across edges. These are research comparators. Their parameters are in [alternatives.py](examples/alternatives.py).

A subsequent [border-normalization experiment](results/ink/rim.csv) used the surviving outer strip to estimate the tile's median and lower spread. Recall on the released fit rose from 24.79% to 30.65% on w060 and fell from 45.59% to 10.28% on w058. The rank variant also lost on w058. We rejected both changes. The code is [rim.py](examples/rim.py). The original results above remain unchanged.

## Quick independent recount

From this module's directory, install the package. Use Python 3.12 for the optional replication. The short path uses the [54,168-byte binary maps](results/ink/calls.npz) and downloads just the two original label files, 44,849 bytes together. These packed maps contain all positive and negative calls within the 24 squares for each of the nine surfaces. The bit order is most significant bit first along the horizontal axis. No labels are embedded in them.

```sh
python -m pip install .
python examples/test_ink.py -v
python examples/ink_verify.py pinned-data --fetch
```

Omit `--fetch` for a local copy. A successful run verifies 216 gap rows and 27 sets of summary counts. This check cannot establish the threshold itself, the source of a mask or its average precision. Use the continuous replay for those questions.

## Full replay

Use a local environment with a 64-bit CPU and at least 8 GB RAM. Tested with CPython 3.12, NumPy 2.5.5, SciPy 1.17.0, CPU PyTorch 2.8.0, tifffile 2026.12.12 and Pillow 13.0.0. For plots install DejaVu Sans. The optional solver for the extra alternatives needs the adjacent ordered-surfaces module, Python development headers and a C++17 compiler. You can omit that module for the four primary surfaces.

Run the [geometry test](METHOD.md#repeat-the-geometry-test) first. Then prepare the reader from the public upstream sources. The preparation command pulls eleven Git blobs from ScrollPrize/villa and the Reader V3 checkpoint. It removes imports for the unused Primus and DINOv2 networks from the network builder and verifies the resulting files by SHA-256. Inspect the files in the dedicated vendor directory before inference. The reader loads weights only and checks the entire state dictionary. Keep downloaded code and data outside the checkout.

```sh
python -m pip install torch==2.8.0
python examples/prepare_reader.py ../reader-inputs --fetch
python examples/ink_replay.py pinned-data fits ../reader-output \
  --vendor ../reader-inputs/vendor --weights ../reader-inputs/v3.pth \
  --ct-cache ../ct-cache --sections --fetch
python examples/ink_score.py ../reader-output pinned-data ../scores
python examples/ink_plates.py pinned-data fits ../reader-output ../reader-output/plates pinned-data ../plates
```

Run the quick recount first to populate the label files. Budget about 2 GB combined cache and output space. Each CT object is 2 MiB. Omitting `--ct-cache` avoids the disk copy and may repeat downloads. The code resumes completed tiles. Use a new directory if the set of methods or section option changes. The four-model replay verifies the calibrated fit against its original XYZ hash and verifies every CT stack against the registered measurements. Floating-point scores may differ by CPU or library versions. Exact logit hashes are printed for comparison. Output receipts can differ from the historical record because they include the replay code's own hash.

For all nine surfaces, run these commands from the same directory. They exercise the two modules together without changing the installed Repair command.

```sh
python -m pip install ../ordered-surfaces
python examples/alternatives.py pinned-data cache/m7 fits
python examples/ink_replay.py pinned-data fits ../full-output --full --geometry-only --fetch
python examples/ink_replay.py pinned-data fits ../full-output --full \
  --vendor ../reader-inputs/vendor --weights ../reader-inputs/v3.pth \
  --ct-cache ../ct-cache --sections --fetch
python examples/ink_score.py ../full-output pinned-data ../full-scores --full
python examples/rim.py ../full-output pinned-data ../follow-up
```

All roles and credit for the original data and control fits are listed in [METHOD.md](METHOD.md#sources-and-terms). Additional credit goes to Domenico Russo for [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and to the [Vesuvius Challenge team](https://github.com/ScrollPrize/villa) for the model architecture. The software license does not replace the licenses for source data, rendered CT, labels or third-party software. Use the figures and derived data for research under the source terms, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
