# Release checks · 0.1.0

This release targets a local CPU workflow. The measured environment used 64-bit Linux, CPython 3.12.14, NumPy 2.5.5, SciPy 1.17.0, Pillow 13.0.0, tifffile 2026.12.12 and numcodecs 0.17.1. Numerical checks used single-threaded BLAS. The optional reader used PyTorch 2.8.0+cpu. Other operating systems and hardware may produce small numerical or PNG encoding differences. Use the exact environment if a hash differs.

## Offline checks

Run `python verify.py` to check all listed SHA-256 digests, compare the wheel to the source files, reconstruct the five geometry summary tables from per-case counts and verify the CT bound arithmetic. The manifest excludes only itself; `verify.py` additionally tolerates FIXES.md (the audit record) and fails on any other unlisted file. The ZIP digest is supplied separately with the download.

Run `python verify.py --full` after installing the project dependencies. To test the wheel specifically use `python verify.py --full --installed` in the environment with the wheel installed. This also performs the following checks.

| Check | Expected result |
| --- | --- |
| CLI and numerical tests | 22 passing tests, including hidden-interior invariance, all 97 offsets, deliberately missing data, incompatible ray signs, changed input and output refusal |
| Reading verification tests | 7 passing tests on ranks, ties, omissions and pairings |
| Real example | 15 rows for w058-160-640, including mesh hashes |
| Selective export | 13 exact edits to a separate example crop and 5,171 untouched positions |
| Known ink | 216 region results, 36 winding results, 108 earlier controls, tied-rank and per-method call checks |

## Additional checks during packaging

- The installed CLI generated a synthetic review, scanned for a false bridge, repeated the review, verified the input hashes and applied the JSON saved from the browser. The two generated pages matched byte for byte. The explicit −3 voxel synthetic edit changed 480 interior points with no unresolved positions. All 660 exterior points remained fixed. The synthetic example in this archive includes the inputs, generated session, actual browser decision, independent test export, source target and scanner report.
- Automated Chromium checks rendered the local HTML content at widths of 1,430, 390 and 320 pixels for both the synthetic and measured reviews. They exercised pointer and keyboard input, section selection, row and column switches, trace and warning controls, stale-choice clearing, download and read-only enforcement. Neither view made a remote page request. A managed browser blocked direct file URLs in the test environment. The checks used the exact HTML contents in the browser. Local file handling and saving on individual devices may vary.
- [Full geometry replay](verification/REPLAY.md) matched all 3,615 recorded results, including every geometry hash, using preserved guided proposals and checked source inputs. The upstream comparator was not freshly executed on every site in this audit. Acquiring external data is opt-in. The sealed inventory lists 77 omitted additional cases where the source data were insufficient.
- [CT replay](evidence/support/README.md) matched 65 support records and 25,825,280 values against their directional ceilings. The regenerated recorded w058 viewer matched byte for byte in the measured environment. The real example was also exercised through the actual review, verification and new-segment export functions.
- [Reading audit](evidence/reading/README.md) checked 216 prediction records, 252 rank streams, 36 numeric thresholds, the annotations and the original control hashes. A full inference replay requires the original data and external model. These tests do not estimate human editing skill.
- [Issue #3076](evidence/issue3076/README.md) was checked on two meshes against the same CT using 13 hashed source objects. The two repeated numeric outputs and figures matched in the tested environment. An altered cached object was rejected.

These are software and retrospective measurement checks. The published surfaces can contain errors. Confirm volume registration and inspect adjacent layers before accepting any exported chart.
