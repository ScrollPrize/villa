# Scrollphase Pinpoint · Review one point before trusting a repaired sheet

**December Progress Prize contribution**  
Nick Savage · version 0.1.0 · MIT software · source data retain their original terms  
Filed as ScrollPrize/villa PR #3228.

A surface can be fully populated and still cross a gap between sheets. Pinpoint brings that failure into a tracer's review. It uses the existing M7 volume and Scrollphase Repair, selects the point most sensitive to disagreement between boundary fits, and shows what one normal adjustment would change in both the flattened texture and the original scan. The tracer can keep the input, accept a correction or explicitly reopen a small set of unsupported positions in a separate segment.

The unexpected part is the ability to **prove when one adjustment cannot be enough for the chosen CT cutoff**. One pin moves every affected point in a common signed direction. If some positions can only reach the cutoff by moving inward and others only by moving outward, any one adjustment leaves a quantifiable conflict. In the included w058 example, at least 262 positions must stay below the cutoff. Of those, 13 stay below for every pin and either sign. The demonstration export reopens those 13 alone and preserves the other 5,171 positions byte for byte. Darkness is a prompt for review. Physical sheet identity remains open.

## Evidence

- **Automatic repair.** On 127 artificial omissions on PHerc. 1447 (127 of 736 eligible boxes with complete cached M7 support; 569 excluded for missing cached blocks, 40 for benchmark overlap), accuracy within three reference-normal voxels rose from 85.71% for Repair to 86.93%. Severe deviations above ten voxels fell from 9,438 to 8,571.
- **One simulated measurement.** The same trial reached 88.90% and 5,857 severe deviations, 37.94% fewer than Repair. The reference supplied a single signed depth. A human operator study remains open. The depth was reference-supplied: the sign must be right more than 87.5% of the time to beat the automatic result on coverage, and a center measurement was a strong comparator at 88.30% with 5,944 severe deviations, better RMS (2.618 vs 2.700) and a better worst case.
- **Known ink.** On 36 previously annotated regions across three scrolls, automatic Pinpoint recovered 455,180 labeled ink pixels compared with 443,313 for Repair at exactly 69,518 false calls each. The gain remained positive after separately omitting each winding. Thresholds were selected retrospectively — fitted per winding and per method on the labeled pixels (oracle thresholds; no deployable cutoff was measured). 64.4% of the gain is one winding (PHerc. 814 T041, +7,641); on PHerc. 1447 the gain is +466 (3.9%). Threshold-free AP is 0.7782 vs 0.7706 for Repair pooled, and automatic AP loses on three of six windings. This measures recovery of known labels.
- **Failures.** The automatic method lost three-voxel coverage in 38 of the 127 primary regions and regressed on winding w058 (−152 within three voxels; severe deviations rose by 208, from 2,185 to 2,393). On the 54-case supplemental group the automatic method lost 1,238 within-three positions and increased severe deviations by 374 (2,080 → 2,454). With one simulated measurement, Pinpoint lost three-voxel coverage in 22 of the 127 cases. Review and fallback remain important.

## Try it in five minutes

Open [the interactive w058 view](examples/Explore-w058.html), compare [the reported complete-mesh problem](evidence/issue3076/README.md) and inspect both [a gain and a loss](evidence/plates/README.md). Run `python verify.py` for a checksum and count audit. With dependencies installed, run `python verify.py --full` to reconstruct one real omission, audit the known-ink evidence and test export. The [source replay](verification/REPLAY.md) identifies the original inputs, missing-data exclusions, every case and the guided comparator. The [results](RESULTS.md) include limitations and all negative comparisons.

The software runs offline on CPU with local inputs. It writes a new tifxyz, reopens the output, checks unchanged positions and records the decision. No replacement for M7 or new letter identification is claimed.
