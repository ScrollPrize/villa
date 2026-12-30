# Scrollphase Pinpoint · Review one point before trusting a repaired sheet

**December Progress Prize contribution draft**  
Nick Savage · version 0.1.0 · MIT software · source data retain their original terms

A surface can be fully populated and still cross a gap between sheets. Pinpoint brings that failure into a tracer's review. It uses the existing M7 volume and Scrollphase Repair, selects the point most sensitive to disagreement between boundary fits, and shows what one normal adjustment would change in both the flattened texture and the original scan. The tracer can keep the input, accept a correction or explicitly reopen a small set of unsupported positions in a separate segment.

The unexpected part is the ability to **prove when one adjustment cannot be enough for the chosen CT cutoff**. One pin moves every affected point in a common signed direction. If some positions can only reach the cutoff by moving inward and others only by moving outward, any one adjustment leaves a quantifiable conflict. In the included w058 example, at least 262 positions must stay below the cutoff. Of those, 13 stay below for every pin and either sign. The demonstration export reopens those 13 alone and preserves the other 5,171 positions byte for byte. Darkness is a prompt for review. Physical sheet identity remains open.

## Evidence

- **Automatic repair.** On 127 new artificial omissions on PHerc. 1447, accuracy within three reference-normal voxels rose from 85.71% for Repair to 86.93%. Severe deviations above ten voxels fell from 9,438 to 8,571.
- **One simulated measurement.** The same trial reached 88.90% and 5,857 severe deviations, 37.94% fewer than Repair. The reference supplied a single signed depth. A human operator study remains open. A center measurement was a strong comparator at 88.30% with 5,944 severe deviations and lower RMS.
- **Known ink.** On 36 previously annotated regions across three scrolls, automatic Pinpoint recovered 455,180 labeled ink pixels compared with 443,313 for Repair at exactly 69,518 false calls each. The gain remained positive after separately omitting each winding. Thresholds were selected retrospectively. This measures recovery of known labels.
- **Failures.** Pinpoint lost three-voxel coverage in 22 of the 127 simulated cases. The automatic method increased severe deviations on the 54-case supplemental group. Review and fallback remain important.

## Try it in five minutes

Open [the interactive w058 view](examples/Explore-w058.html), compare [the reported complete-mesh problem](evidence/issue3076/README.md) and inspect both [a gain and a loss](evidence/plates/README.md). Run `python verify.py` for a checksum and count audit. With dependencies installed, run `python verify.py --full` to reconstruct one real omission, audit the known-ink evidence and test export. The [source replay](verification/REPLAY.md) identifies the original inputs, missing-data exclusions, every case and the guided comparator. The [results](RESULTS.md) include limitations and all negative comparisons.

The software runs offline on CPU with local inputs. It writes a new tifxyz, reopens the output, checks unchanged positions and records the decision. No replacement for M7 or new letter identification is claimed.
