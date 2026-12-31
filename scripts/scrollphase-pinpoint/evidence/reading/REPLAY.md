# Verify the downstream reading experiment

Run these commands from the unpacked project root. For the offline check, Python and NumPy are sufficient. Other checks use the installed Pinpoint package. Keep raw data, downloaded code and temporary outputs outside the source tree. The [study plan](../../verification/READING-PLAN.md) records the selected roles, cohorts and operating point.

## 1. Verify the published numbers offline

~~~sh
python verification/reading.py
python verification/reading_tests.py -v
~~~

The first command checks the [file hashes](manifest.json), 216 region results, 36 winding results, 108 historic controls, 15 pairwise comparisons at each scale and all 630 individual differences. It links the guided, Repair and automatic surface hashes to the geometry locks and the intact surface to the source catalog. It verifies the operating rank of each cutoff and recomputes average precision to absolute tolerance 10⁻¹². The second runs synthetic tests, including a tied score that would give a spurious extra hit if split. Verification raises an error on disagreement.

The rank records retain event order and whole score ties. They omit the numerical scores and spatial correspondence. The decision maps retain spatial correspondence. The joint counts link their totals to the two kinds of annotation and the excluded pixels. These records allow internal accounting. Checking the annotation at a particular coordinate requires step 2. Deriving scores from CT requires step 3. SHA-256 is a content check. No independent timestamp is implied.

## 2. Recount calls against the original annotations

Read the [source terms](README.md#sources-and-terms) and install the package as described at project root. For the original labels only, run the following command. The expected inputs are two small NPZ files and six ranges of the two strip archives. The command needs HTTPS and HTTP range support for a fresh cache. Remove the fetch flag to stay offline.

~~~sh
python verification/reading_inputs.py --cache ../pinpoint-inputs --fetch
~~~

The [source catalog](sources.json) lists each URL, SHA-256, archive member and byte range. For PHerc. 1447 it checks the two public label archives, then uses the central 256 × 256 squares with the certainty mask. For PHerc. 814 and 841 it cross-checks the 12 strip boxes and windings against the public register, extracts the ink and supervision TIFF patches, intersects supervision with the box, assigns any overlap to the lower ID and verifies each resulting label and support digest. Each call map is then scored at the original operating point. The checker also reconstructs every joint decision count.

**Availability.** During packaging we retrieved both PHerc. 1447 archives and the six original strip members. Reconstructed strip annotations matched the preserved label and support digests for all 12 regions. Some fresh requests returned HTTP 503 before retries succeeded. If an upstream service is unavailable, keep the cache and retry. The source check fails on missing data.

A reviewer with local data can set up an offline cache. Within the cache put PHerc. 1447 label files at `annotations/w058.npz` and `annotations/w060.npz`. Put the decompressed strip archive members at `annotations/PHerc0814/{ink,valid,boxes}` and `annotations/PHerc0841/{ink,valid,boxes}`, with literal filenames `ink`, `valid` and `boxes`. Instead of a complete strip member set, previously extracted per-region crops may be placed at `annotations/<case>-truth.npz`, with 256 × 256 Boolean arrays `ink` and `valid`. The case record contains the only accepted hashes for those arrays. A saved crop skips the public box reconstruction.

## 3. Regenerate CT inputs and continuous predictions

The tested setup uses 64-bit CPython 3.12, NumPy 2.5.5, SciPy 1.17.0, tifffile 2026.12.12, numcodecs 0.17.1 and PyTorch 2.8.0+cpu, with single-threaded CPU inference. Reserve several GB of temporary disk and about 8 GB RAM. The source manifest contains 627, 86 and 205 potential 2 MiB CT blocks for PHerc. 1447, 814 and 841 respectively. Additional inputs include the charts, M7 chunks, a 138,379,659-byte checkpoint and eleven code files. A full run stores about 122 MiB of float32 outputs across 36 NPZ files.

First read [geometry replay](../../verification/REPLAY.md). The upstream flag permits the pinned guided comparator from salasana7. The 24 PHerc. 1447 examples use the **published guided XYZ** with its original float32 rounding. The 12 strip examples use the pinned comparator on the masked crop. Check the first complete set of six stacks with no PyTorch dependency.

~~~sh
python verification/reading_ct.py --cache ../pinpoint-inputs --fetch --upstream \
    --case dev-w058-01 --stacks-only
~~~

To take all calculations through model inference, install the matching CPU build of PyTorch and prepare the external model in an empty directory. Inspect the downloaded architecture before using it. The preparation script downloads the pinned Villa Git blobs, removes two unused imports for Primus and DINOv2, checks all adapted files against [the roster](roster.json) and verifies the checkpoint. Model loading uses weights-only mode and a strict state dictionary.

~~~sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python verification/reading_model.py ../pinpoint-reader --fetch
~~~

After inspection, regenerate the first tile. Then resume for all 36. Use a new output directory or the resume flag, which verifies each existing case's six logit arrays. To rerun the measurement from scratch, use an empty output directory and omit resume.

~~~sh
python verification/reading_ct.py --cache ../pinpoint-inputs --fetch --upstream \
    --model ../pinpoint-reader --out ../pinpoint-logits --case dev-w058-01
python verification/reading_ct.py --cache ../pinpoint-inputs --fetch --upstream \
    --model ../pinpoint-reader --out ../pinpoint-logits --all --resume
python verification/reading_inputs.py --cache ../pinpoint-inputs --logits ../pinpoint-logits
~~~

The last command can also be run independently on preserved logits. It checks the SHA-256 of all 216 model outputs, reconstructs the six winding-specific smoothing paths, verifies the numerical cutoff, all 216 full decision maps and the 252 rank streams. Floating-point changes across CPUs or libraries may cause exact comparisons to fail. A hash failure reports a mismatch and does not authorize substitution of a new result.

For a local-only source run, omit the fetch flag. The optional `--local-guided` switch replaces `--upstream` when the original guided grids are already available as described in the geometry instructions. All CT cache paths are `ct/<scroll>/<block-key>` using the exact keys in `sources.json`. The strip replay also accepts a digest-checked `surround/<case>.f32` of shape 100 × 100 × 3, little-endian float32, plus the 72 × 72 source crop described in the geometry instructions. The reader loader always requires the checkpoint and external architecture. This distribution contains derived summaries and checks, with the original CT, model files and annotations retained at their respective sources.

## Data layout

| File | Contents |
| --- | --- |
| [regions.csv](regions.csv) | Each site and method, including three sites with only background and one with no certain labels |
| [windings.svg](windings.svg) | Chart regenerated exactly by the offline check. To save another copy, run `python verification/reading_plot.py ../windings.svg` |
| [winding.csv](winding.csv) | Pooled counts and exact numeric threshold per method and winding |
| [pooled.csv](pooled.csv) | Totals per scroll, both strip cohorts and all three scrolls. AP is the unweighted mean among eligible regions |
| [pairs.csv](pairs.csv) | Each unordered method pair once, measured as method minus baseline, hit wins, ties, losses, largest absolute change and leave-one-out ranges |
| [differences.csv](differences.csv) | Paired hit, false-call and AP changes for every winding and region. Gained and lost hits compare the same positions in both masks |
| [readers.json](readers.json) | Full 72 × 72 × 3 XYZ hashes, raw CT stack hashes, raw float32 logit hashes, clipping quantiles, median and normalization divisor |
| [controls.json](controls.json) | Input and output hashes, class counts, calls and AP drawn from the earlier three comparator records |
| [sources.json](sources.json) | Data and annotation coordinates, digests of historical records and all 19 excluded strip IDs |
| [calls.npz](calls.npz) | Per-region arrays of shape 256 × 32 with eight binary calls per byte, most significant bit first along the horizontal axis |
| [joint.npz](joint.npz) | Per-region 3 × 64 joint decision counts. Rows are labelled positives, labelled negatives and excluded positions. Columns encode each six-way decision pattern |
| [ranks.npz](ranks.npz) | Per-region and per-winding streams of two packed bit rows. Row 0 marks positives, row 1 the end of a tied score group. Most significant bit first, zero padding |
| [roster.json](roster.json) | External architecture paths, Git blob IDs and adapted source hashes |
| [manifest.json](manifest.json) | SHA-256 of each evidence file needed by the offline recount |

Keys are formed as `<case>__<method>` or `<winding>__<method>`. Joint decision bits from least significant through most significant represent `guided`, `repair`, `auto`, `bit`, `pin`, `reference`. Every full candidate pixel contributes to exactly one of 64 patterns. Regional hits are taken at the winding cutoff. AP ranks each region locally. Each omission is a subtraction at the original cutoffs, with no refitting on the remaining regions.
