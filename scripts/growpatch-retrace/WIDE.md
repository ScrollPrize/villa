# Recovering a continuous surface from a sparse survey

A viewer has the right sheet at widely spaced points. What happens between them? A bright CT peak can sit on the wrong side of a wall, and a smooth interpolant can miss a real fold. **Span 0.2.0** measures displacement between neighboring depth profiles and estimates how much movement the supplied survey supports. Request `--method balance` explicitly. [Usage](span/USAGE.md) · [Build and replay](REPRODUCE.md) · [Study plan](span/TRANSFER.md)

## Nine fresh windows on two more scrolls

The nine archives supplied 1,683 survey coordinates, one every 64 chart units. The released tool produced **1,474,560 complete faces** across nine separate charts. Each output is a 513 × 321 grid, with all 187 original points unchanged. The combined archived reference area was 365.46 mm². This is a sum of separate windows with known topology. No new region or physical surface area is claimed.

Each method received only the sparse XYZ grid, the subdivision factor and CT. It could not inspect the omitted surface, ink, words or labels. We measured displacement along the **same** spline normal for all methods. Sites within 12 chart units of any input point were excluded. All nine reference rectangles were complete and the remaining 1,316,286 positions were measured. The independent units for comparison are windows, clustered on just two historical rolls.

| Method | P.Herc. Paris 3, mean voxels ↓ | P.Herc. 332, mean voxels ↓ | Under 2 voxels | Over 5 voxels | Windows won by calibration |
|---|---:|---:|---:|---:|---:|
| Bicubic interpolation | 1.9159 | 2.0873 | 827,643 | 89,385 | 9 / 9 |
| Local intensity peak | 2.0741 | 2.4384 | 764,597 | 117,365 | 9 / 9 |
| Full CT motion | 1.8553 | 1.7460 | 873,102 | 67,917 | 8 / 9 |
| Fixed half movement | 1.6326 | 1.5339 | 945,867 | 47,043 | 7 / 9 |
| **Calibrated movement** | **1.5651** | **1.4468** | **973,878** | **42,058** | — |

Mean absolute normal displacement fell **18.31% and 30.68%** relative to interpolation. The stricter comparison holds smoothing, taper and limits fixed and uses one half of the inferred shift. Calibrating the multiplier reduced error **4.13% and 5.68%** beyond that simpler alternative. All four comparisons met the frozen rule of lower mean error on each scroll and more wins than losses overall. The independent reference here is an earlier estimate of the surface. Smaller error against it cannot confirm ink, prove sheet identity or establish how much time a reviewer will save.

![Scroll 2, first registered chart. Each method uses the same XY cross-section, CT display limits and masked error grid.](figures/transfer-20230422213203.jpg)

## Every chart, including the losses

The table gives mean absolute normal displacement in 7.91 µm voxels. Open a date to see the section, texture and spatial errors. The five columns run in the same order in every image. The first image happens to favor full motion over calibration. The fixed half correction wins two comparisons.

| Roll and chart | Spline | Peak | Full | Half | Calibrated | Multiplier |
|---|---:|---:|---:|---:|---:|---:|
| 2 · [20230422213203](figures/transfer-20230422213203.jpg) | 2.5044 | 1.6220 | 1.3362 | 1.7929 | 1.3921 | 0.875 |
| 2 · [20230515151114](figures/transfer-20230515151114.jpg) | 1.7913 | 1.9786 | 1.7025 | 1.5635 | 1.6090 | 0.350 |
| 2 · [20230518210035](figures/transfer-20230518210035.jpg) | 1.7364 | 2.2921 | 1.6867 | 1.4169 | 1.4005 | 0.589 |
| 2 · [20230522182853](figures/transfer-20230522182853.jpg) | 1.8369 | 2.1487 | 1.9137 | 1.5696 | 1.5644 | 0.533 |
| 2 · [20230709155141](figures/transfer-20230709155141.jpg) | 1.6753 | 1.9778 | 2.0444 | 1.6252 | 1.6126 | 0.397 |
| 2 · [20240516205750](figures/transfer-20240516205750.jpg) | 1.9509 | 2.4256 | 2.4483 | 1.8274 | 1.8119 | 0.400 |
| 3 · [20240618142020](figures/transfer-20240618142020.jpg) | 2.0036 | 2.5900 | 2.1333 | 1.6236 | 1.6835 | 0.763 |
| 3 · [20240712064330](figures/transfer-20240712064330.jpg) | 1.9208 | 1.8976 | 1.4808 | 1.3551 | 1.2389 | 0.841 |
| 3 · [20240715203740](figures/transfer-20240715203740.jpg) | 2.3374 | 2.8277 | 1.6238 | 1.6232 | 1.4180 | 0.792 |

[All cell errors and distributions](evidence/transfer/measurements) · [Computed decision record](evidence/transfer/comparison.json) · [Frozen survey, chunk and mesh digests](evidence/transfer/forecasts) · [Installed output records](evidence/transfer/installed)

The images have a common section and contrast mapping for each comparison. For XY, the display subtracts a local CT mean and superimposes the mesh intersections. The white line shows the corresponding sampled archive. A dark navy corner marks a portion outside the available CT chunk set. The sampled surfaces have full support. Textures average at offsets −1, 0 and +1 of each proposal in the original normal stack, remove a local mean and share one clipping scale. Bottom maps bin absolute normal error. Gray marks the excluded neighborhood around each anchor. The images are reduced for viewing. Use the CSV measurements for counts.

### Smallest gain against interpolation

![Least improved chart, Scroll 2](figures/transfer-20230709155141.jpg)

Mean error improves from 1.6753 to 1.6126 voxels. The fraction beyond five actually rises from 3.03% to 3.16%. The method can still create a large local error.

### First Scroll 3 chart

![First registered chart on P.Herc. 332](figures/transfer-20240618142020.jpg)

The fixed half-step has lower mean error than calibration on this chart. Both improve on interpolation. Temporal IDs refer to public segment names, not acquisition dates.

## Method and implementation check

1. Interpolate the sparse Cartesian XYZ locations with a bicubic spline. Compute local unit normals and sample 49 levels of the original CT from −24 through +24 voxels. The 32 subdivisions give nominal pitch two. The input positions are restored exactly.
2. Estimate relative normal shifts at adjacent sites by linearizing the change in their depth profiles. Give less weight to links with weak gradient or high unexplained residual. Integrate the shifts under a quadratic bending cost using a cosine-preconditioned conjugate gradient solve. Use six passes, narrowing the window. Pin the survey positions.
3. Repeat once with all but one point free to move. Compare mean square movement at the trusted interior points with movement in the interior as a whole. If the CT would also move known points, reduce the correction between them. The [mapping](span/balance.py) is an empirical design choice. The released point experiment shares the sparse frame and is not a holdout accuracy test.
4. Smooth displacement, taper it to zero near anchors, limit neighboring depth differences and check every corner of every proposed quad for consistent projected orientation. Reject unsafe geometry. A local orientation check cannot detect every global self-intersection.
5. Write a new tifxyz proposal. Read every channel back and verify every protected coordinate. The [installed check](span/installed_transfer.py) exactly matched all 45 forecast geometry records and CT ray digests. Median CPU for the calibrated solve from a loaded volume was 4.91 seconds per chart, 5.09 including output and checks. This excludes loading public sources, survey preparation and human review.

The standalone command also processed a public 36-anchor subset of 20230422213203 using local Zarr v2. Fill, verify and fresh replay agreed on 25,600 complete faces. [CLI evidence](evidence/transfer/installed/cli.json). A flat survey fixture exposed sub-voxel rounding just below a local tile origin. The released sampler clips only excursions within 10⁻⁹ voxel, rejects larger excursions and matches the original sampled rays on all 45 transfer proposals. The experimental code remains frozen.

## What happened on the original P.Herc. Paris 4 windows

The first version used full transport. Its [plan](span/PLAN.md) required lower mean error than the spline on **both** comparison passages. It failed that test. Its separate ID comparison required more same-ID positions without more wrong names. That passed against interpolation, but the simpler peak search matched more IDs. The two chart passages cross the same labeled volume on different turns, IDs 105 and 104. Counts of cells won by full transport against interpolation were 87/176 and 163/440. One vertex cannot certify a path through an entire winding.

| Original method or subsequent recheck | First error | Second error | First named match / 9,099 | Second named match / 18,122 |
|---|---:|---:|---:|---:|
| Spline | 1.5854 | 1.4181 | 7,059 | 13,221 |
| Peak | 1.8632 | 2.0565 | 8,308 | 15,846 |
| Full transport | 1.5455 | 1.6477 | 7,307 | 14,758 |
| Half, retrospective | 1.3024 | 1.2291 | 7,556 | 14,550 |
| Calibrated, retrospective | 1.2880 | 1.2285 | 7,680 | 14,390 |

All five returned zero other named IDs among those targets. Unassigned and outside answers are included in the denominators. A systematic issue remains. Aligning to high intensity can be more likely to land inside a labeled band while disagreeing with the mesh. The calibrated version improves the archive error in these two examples and recovers 1,790 more labeled positions than the spline, but still trails local peak by 2,084. This remains a **retrospective** comparison. The earlier outcomes informed calibration. Do not count these as two more fresh wins.

[Initial development](figures/span-development.jpg) · [First passage](figures/span-first.jpg) · [Second passage](figures/span-second.jpg) · [Initial identity counts](evidence/span/identity.csv) · [Change in motion](evidence/span/movement.csv) · [Recheck of all five methods](evidence/transfer/retrospective/identity.csv)

The six [simulated controls](evidence/transfer/simulation.jsonl) use known bending, contacts, occlusion and contrast changes. Calibrating a noisy CT displacement can lose real fine structure when the true surface is crisp. Simulations check behavior and are excluded from the historical comparisons.

Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. See [data terms and citation](study/PROVENANCE.md), [exact chart scales and bounds](span/transfer.json) and [selection rules](span/TRANSFER.md). The retained products are code, measurements, input fingerprints and derived figures.
