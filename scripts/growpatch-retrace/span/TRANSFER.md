# Estimating the motion to keep

The two original comparison passages on Paris 4 are now development examples. Neither is a fresh test of this extension. The previous verdict is preserved. On the longer passage the CT movement had a useful component toward the archive yet increased mean square error by 1.323074 voxels². The best constant multipliers in hindsight for squared displacement on the three original charts were 0.846, 0.531 and 0.380. A fresh test requires other surfaces and other scans.

## Algorithm frozen before the new CT test

Run the original transport algorithm with every anchor fixed. Independently repeat the CT movement calculation with all interior anchors free, retaining just the upper left corner. Only the profile stack from the **same** sparse interpolant is used. The released pass still has information about all original points from the frame in which sampling is done. This is a residual estimate, not holdout validation.

Smooth the released shift with a Gaussian of sigma four output steps. Compute its mean squared motion A on interior survey points, and B everywhere at least half a survey interval from the boundary. A larger A relative to B suggests that the CT flow would disturb known points as much as unknown points. Set the estimated signal fraction to (B − A) / max(B, 10⁻⁸). Map the fraction r to a multiplier

    g = 0.125 + 0.75 sqrt(clip(2r, 0, 1)).

This is an empirical choice, including a quarter of the weight at a neutral multiplier of one half. The ratio can be negative. It is not a posterior probability or a guaranteed error bound. A single scalar applies to each window. On the development charts, an exploratory sweep used Gaussian widths 0, 1.5, 3, 5 and 8, three estimates of signal fraction and shrinkage controls. The new work uses width four, one eighth of a survey interval. For comparison, retain an identical smoothed proposal at fixed g = 0.5.

Apply the smoothing to the pinned displacement, taper it to zero near each anchor using 1 − exp(−d² / 18) for output-grid distance d, apply g, then run the same slope envelope, exact coordinate check, signed corner checks and edge bounds as before. All methods accept exactly the same supplied points, depth profiles and frame. The two alternatives share a common pinned fit. Report the extra compute for each separately. Keep every trial and any exceptions.

## Fresh test population

The roster in transfer.json was fixed using archive metadata, approximate mesh sizes, chart support and the sparse footprint alone. Scan **no** new CT or dense reference measurements for these scores until the roster and code are fixed. Six P.Herc. Paris 3 (Scroll 2, 54 keV) and three P.Herc. 332 (Scroll 3, 53 keV) historical surfaces have matching native 7.91 µm volume IDs and nonoverlapping axis-aligned sparse point bounds within each scan. Consecutive parts of one scroll remain correlated. This is a convenience sample and tests one reconstruction problem, not scroll-wide recovery.

The initial catalog considered the following paths. Exclude 20230801194757 on Scroll 2 because its volume is 88 keV, and 20231031231220 and 20231030220150 on Scroll 3 because they use 3.24 µm coordinates. The central chart of 20240712064330 overlaps 20240712071520, 20240712074250 and 20240716140050 in the sparse XYZ bounds. Retain the first of these only.

Use public OBJ coordinates with the normalized UVs multiplied by the rounded median world-space lengths of the two UV Jacobian columns over nondegenerate triangles. Survey on the 64-unit lattice. Use the first centrally placed rectangle with complete anchors and valid spline geometry in each chart, ordered by distance of its origin to the center of the feasible origin lattice, ties row-major. Each chart uses a 1,024 by 640 rectangle and 17 × 11 points. Exact origins are pinned. Check CT array shape against the source volume metadata, keep all chunk digests, and save geometry digests before reading the full pitch-two reference for scores. The dense mesh is public and used to derive points. This tests reconstruction from known topology. Label availability plays no role.

## Outcomes

Primary comparison uses the same mean absolute normal error metric as the original study at sites more than six output steps from anchors. Count a directional benefit over interpolation only if mean window error is lower on **both** scrolls and the method wins on a majority of all nine charts. Require the same two conditions separately for a benefit over full transport or fixed half motion. Report all comparisons and every window even if these tests fail. No confidence bounds based on individual pixels or cells. Also give Euclidean error, bias, area, fraction within two and beyond five voxels, exclusions, retained points, geometry checks and runtime. Use all six synthetic scenes as controls. These two scans have no hand-ID score in this experiment. Do not infer additional correct sheet identities, ink or a readable passage from archive geometry.

Render the first chart in chronological ID order for each scroll, and the largest loss or smallest gain relative to the spline across all nine. Use the same XY slice and same display settings for all methods within a window. Provide explicit retrieval commands for the other views. Do not distribute raw scans, reference meshes, or readings.
