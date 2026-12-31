# Scrollphase Pinpoint 0.1.0

**Give a surface tracer one place to check. Show where even a perfect adjustment would still leave a problem.**

Pinpoint is a local review and export tool for Herculaneum surface meshes. It extends Scrollphase Repair 1.0.0 and uses existing M7 predictions. A tracer can inspect a fully populated but suspicious stretch of surface, try one depth correction against the scan and leave unsupported positions open in a *new* tifxyz segment.

Start with [START-HERE.html](START-HERE.html) in an extracted copy of the release. The [interactive PHerc. 1447 example](examples/Explore-w058.html) includes all 97 positions, two orthogonal profiles, three CT sections and the map of incompatible directions. It works offline in a modern browser. The published trace is visible for comparison. Use the synthetic example for saving a decision. A raw HTML template inside the Python package needs the review generator.

## The result worth checking first

On 127 newly masked 64 × 64 regions of PHerc. 1447 — 127 of 736 eligible boxes with complete cached M7 support (569 excluded for missing cached blocks, 40 for benchmark overlap) — **automatic Pinpoint put 6,365 more mesh positions within three voxels of the reference** than Repair (within three voxels in 3D: +3,530). It reduced deviations greater than ten voxels by **867**. The gain is concentrated in winding w062 (+4,718 of the +6,365); on w058 the automatic method regressed (−152 within three voxels, severe deviations +208). On a separate known-ink check it recovered **11,867 additional labeled pixels at the same 69,518 false calls**, with gains in five of six windings. That ink comparison is retrospective: its thresholds are fitted per winding and per method on the labeled pixels (oracle thresholds; no deployable cutoff was measured). 64.4% of the ink gain is one winding (PHerc. 814 T041, +7,641); the gain on PHerc. 1447 itself is +466 (3.9%). Threshold-free AP is 0.7782 for automatic Pinpoint vs 0.7706 for Repair pooled, and automatic AP loses on three of the six windings. These counts are reproducible from the included tables and anonymized decision records.

One *simulated* depth observation per region reduced deviations above ten voxels from **9,438 to 5,857** against Repair. A person must still find the right layer in CT. On the supplementary group of 54 regions the automatic method alone increased the severe count, from 2,080 to 2,454. This is a tool for reviewed edits. Keep the original and compare alternatives.

| Primary result · 520,192 positions | Within 3 along normal | Percent | Beyond 10 | Within 3 in 3D |
| --- | ---: | ---: | ---: | ---: |
| Upstream guided M7 fill | 322,237 | 61.95% | 42,919 | 269,762 |
| Scrollphase Repair 1.0.0 | 445,859 | 85.71% | 9,438 | 398,599 |
| Pinpoint automatic | 452,224 | 86.93% | 8,571 | 402,129 |
| Automatic plus simulated center measurement | 459,345 | 88.30% | 5,944 | 407,984 |
| Automatic plus simulated selected measurement | 462,435 | 88.90% | 5,857 | 410,272 |
| Same correction rounded to the UI's half voxel | 462,411 | 88.89% | 5,850 | 410,165 |

See [results and limitations](RESULTS.md), [technical method](METHOD.md), [the known-ink check](evidence/reading/README.md) and the [submission](SUBMISSION.md). Pinpoint 0.1.0 is filed as [ScrollPrize/villa PR #3228](https://github.com/ScrollPrize/villa/pull/3228). The endpoints measure agreement with a published surface or labels. We make no claim of finding new text.

## Try it

To reproduce the recorded numbers, use 64-bit CPython 3.12 and [the tested versions](requirements-tested.txt). Python 3.10+ is supported by the source with compatible dependencies. No GPU, GitHub key, API account, web server or remote service is required for everyday use.

~~~sh
python -m venv .venv
# Activate with "source .venv/bin/activate" on macOS or Linux.
# In Windows PowerShell use .venv\Scripts\Activate.ps1
python -m pip install dist/scrollphase_pinpoint-0.1.0-py3-none-any.whl
python verify.py --full
~~~

The wheel is built from this source. Installing dependencies may need an internet connection. To match the measured environment on Python 3.12, add `-c requirements-tested.txt` to the wheel install. To build from source use `python -m pip install .`. If dependencies are already installed, `python verify.py --full` runs from the included source with no network access. The shorter `python verify.py` needs only Python's standard library. On Windows, `py` may stand in for `python`. All commands below assume the project root.

### The first edit

Generate a new local example or inspect the prebuilt [synthetic session](examples/Synthetic-bridge/session/review.html). For export, regenerate the session using the same computer and libraries that will apply the decision. A replay rejects changed numerical inputs or a different PNG encoding.

~~~sh
python -m scrollphase_pinpoint demo work
python -m scrollphase_pinpoint scan work/synthetic-bridge.tifxyz work/ct.npy flags.json --box 7 5 24 20
python -m scrollphase_pinpoint verify work/synthetic-bridge.tifxyz work/m7.npy work/ct.npy work/session
~~~

1. Open `work/session/review.html`. The orange line is a false bridge inserted into a simulated sheet. Purple shows the baseline repair and turquoise shows the proposal. Switch Z slices or hide the traces to inspect the scan.
2. Click **−3 vx**, check the row and column profiles, then choose **Use the preview** and **Save decision JSON**. In this simulation −3 is a good example. On real scans choose the value from the evidence. Save the downloaded JSON as `choice.json` in the project root. Changing depth clears your selection.
3. Export a fresh segment. Commands reject existing destinations.

~~~sh
python -m scrollphase_pinpoint apply work/synthetic-bridge.tifxyz work/m7.npy work/ct.npy work/session choice.json fixed.tifxyz
~~~

Open the result as a separate segment in your viewer. The export contains x.tif, y.tif, z.tif, meta.json and pinpoint.json. It reopens the TIFFs and checks every output coordinate and the original input. The synthetic run with −3 changed all 480 selected knots and left all 660 exterior knots bit-identical. A test checks the result against `work/target.tifxyz`. There is no automatic overwrite or upload.

### On a scroll

Supply local, matched level-zero CT and M7 arrays in Z,Y,X order. Use raw uint8 NumPy .npy or a Zarr v2 array folder **containing .zarray**. Supported Zarr inputs are C-order uint8, no filters, slash or dot separators, uncompressed or Blosc, Zstd, zlib, gzip or LZ4. Match the exact scan, voxel pitch, coordinate origin and level yourself. Equal shapes alone cannot detect a misregistration.

Use integer, zero-based row, column, height and width in mesh knots. The XYZ arguments to scan use native voxels. Each mesh needs a meta.json and one float32 TIFF plane per axis. Encode holes as exactly (−1,−1,−1). Convert separate mask files before running this tool. The scanner accepts scale [0.05, 0.05] or [0.25, 0.25]. Repair edits currently require [0.25, 0.25] and 16–64 knots on each side with four intact surrounding rings. The synthetic sample uses a small box. The measured study only evaluated 64 × 64 boxes.

~~~sh
python -m scrollphase_pinpoint scan chart.tifxyz ct/0 flags-1.json --xyz 4656 3713 13626 --width 21 --threshold 70
python -m scrollphase_pinpoint review chart.tifxyz m7/0 ct/0 review-1 --box 164 644 64 64
python -m scrollphase_pinpoint verify chart.tifxyz m7/0 ct/0 review-1
python -m scrollphase_pinpoint apply chart.tifxyz m7/0 ct/0 review-1 decision-1.json result-1.tifxyz
~~~

The scan command illustrates [Villa issue #3076](evidence/issue3076/README.md). The review command illustrates a **different** w058 location from the 4-voxel chart. Substitute your own paths and coordinates. The 72 × 72 crop starts at (160, 640), so the hidden rectangle begins at (164, 644). The selected point is (209, 676). Use `--pin ROW COL` to override the proposed knot, in full chart coordinates. Provide `--threshold` to fix a review cutoff. The scan rule and review rule are distinct and documented in [METHOD.md](METHOD.md).

To build this exact real example in a new folder with the original CT and predictions, opt in to source retrieval. Its cache needs two headers, 34 CT blocks and 12 M7 blocks. This command can also reproduce a deliberate test export where 13 low-support coordinates are reopened and 5,171 untouched. It only writes example copies.

~~~sh
python verification/w058.py w058-work --cache pinpoint-inputs --fetch --test-export
~~~

## Evidence and verification

- [Geometry](verification/REPLAY.md) includes acquisition instructions, exclusions, the saved full-precision M7 profiles for one real gap, and an optional full upstream comparison. The default `python verification/replay.py` checks all 15 methods on that gap.
- [Summary tables](evidence/summary/) cover 241 regions across four cohorts. `python verification/counts.py` recounts all 3,615 rows and the CT bounds using the standard library. `python verify.py --full` runs the one-case geometry replay, the table recount and the offline audits; the full 3,615-row replay is a separate cached-input command (see [REPLAY.md](verification/REPLAY.md)). The pre-score plan is in [PROTOCOL.md](verification/PROTOCOL.md); the plan is recorded with the release and the freeze is author-attested, not independently timestamped. Use cohort **and** case as the key.
- [Reading](evidence/reading/REPLAY.md) separates an offline audit of labeled calls from the optional, computationally expensive V3 prediction replay. The latter needs external model and scan files. [READING-PLAN.md](verification/READING-PLAN.md) specifies the downstream check.
- [CT support](evidence/support/README.md) describes 65 review windows, the verified export, the proof and the interactive view. [Three visual comparisons](evidence/plates/README.md) include a failure case.
- [Provenance](SOURCES.md) identifies software, data and their separate licenses. This package contains derived examples, results, a complete synthetic test and instructions for retrieving original inputs. The full scans, external checkpoints and external comparator source stay with their publishers.

All locations and measurements in the package can be checked without changing any public repository. A new fit, a new scanner and the single-action proof run locally in the same tool.
