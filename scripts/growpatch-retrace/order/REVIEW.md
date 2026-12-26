# Review a contact in one offline window

Start with the failure on `blind_01`, corner 6. The ordinary surface had no wrong-sheet hits in the scoring disk. The bounded alternative introduced 568. A reviewer should be able to see either proposal, return to the underlying intensity and leave the original surface alone.

[Operator commands](README.md) · [What the flags caught](RESULTS.md) · [Rebuild the study](REPLAY.md)

![Simulation of two layers and a cut. The cyan ordinary trace crosses onto a lower layer. The gold dashed alternative stops. The left map shows moved and dropped sites.](evidence/simulation.jpg)

This is a **simulation** with a known cut. The two curves are actual outputs of the operators on the synthetic volume. No ancient image, inscription or annotated answer is embedded in the example above.

## Try the synthetic example

Run from the `retrace` directory with the [two packages installed](README.md). Use a new output directory outside the repository. The Python review scripts live in this checkout. No web service is needed.

```sh
RUN=$(mktemp -d)
python -m order.viewer "$RUN/simulation.html" --demo
printf '%s\n' "$RUN/simulation.html"
```

Open the file in a local browser with JavaScript enabled. Select a point on the map or a column on the section. The arrow keys step through the same coordinates. **Next difference** follows marked positions in row-major order and wraps around. **Seed** returns to the middle of the survey. **Hide traces** removes the two curves and section cursor while preserving scale. **Save PNG** creates a labeled snapshot of both panels. The software never chooses, writes or merges a replacement mesh.

## Four real checks in the private archive

With permission to use the [original EduceLab-Scrolls data](../study/PROVENANCE.md), build any of the following views. The first command retrieves one 14,480,210-byte CT source and verifies its digest. The programs verify both XYZ arrays and the flag map against [forecasts recorded before grading](evidence/forecasts.csv.gz), then replay the comparison before writing the HTML. No label file is requested. Omit `--download` with the same populated cache for a completely offline run.

```sh
python -m order.example "$RUN/loss.html" --case blind_01 --corner 6 --cache "$RUN/cache" --download
python -m order.example "$RUN/recovery.html" --case blind_08 --corner 3 --cache "$RUN/cache" --download
python -m order.example "$RUN/absence.html" --case blind_06 --corner 3 --cache "$RUN/cache" --download
python -m order.example "$RUN/no-flags.html" --case blind_01 --corner 1 --cache "$RUN/cache"
```

For a direct comparison against hand labels use [the grade replay](REPLAY.md). These illustrations were selected **after** scoring. The viewer counts all ordinary vertices on a 129 × 129 chart. The two middle columns below count a separate 3,096-site scoring region on the same chart. Smoothed or projected pixels in a browser do not enter the tests.

| Cube and corner | Other named hits, ordinary → bounded | Connected correct, ordinary → bounded | Full-chart flags |
|---|---:|---:|---:|
| blind_01 · 6 | 0 → 568 | 2,412 → 1,998 | 2,282 |
| blind_08 · 3 | 759 → 29 | 1,839 → 2,670 | 4,337 |
| blind_06 · 3 | 1,141 → 3 | 1,678 → 1,695 | 3,307 |
| blind_01 · 1 | 0 → 0 | 3,002 → 3,002 | 0 |

[Output sizes and SHA-256 receipts](evidence/examples.jsonl) refer to the local source replay. The first row of the table is the largest increase in other named hits on any single start. The third row is the largest decrease. The second row shows why counting retained, connected sites separately matters. The last demonstrates that a comparison can have no differences meeting the review criterion.

**Keep new files private.** The HTML and the optional PNG contain resampled image values or world coordinates. Never upload the HTML, local scans, hand labels or extracted charts with a software release.

## Inspect a local scan

Use the [comparison command](README.md) to obtain `OUT` and the independently recorded `DIGEST`. Supply exactly the same array, origin and any crop or NRRD axis convention as before. This example uses the sample world origin in that document. Use your actual coordinates.

```sh
python -m order.viewer "$RUN/local.html" --result "$OUT" --expected "$DIGEST" \
  --volume "$SCAN" --origin 4560 2408 0
```

The replay checks exact input values, comparison record, coordinates, profile summaries, flags and diagnostic channels. The browser receives a local display copy of the geometry and intensity sections. A checksum of the exported HTML is printed separately. Keep the original scan and comparison for quantitative work.

## Reading the display

* Each row and column step spans two voxels. The section samples the volume from −128 to +128 voxels along the seed normal at unit spacing using trilinear interpolation. Its depth increases downward. The frame uses world X, Y and Z. The input array uses Z, Y and X. Survey positions are never rounded to array indices for rendering.
* Image contrast comes from the 1st and 99.5th percentiles of every third scan sample along all three axes. The section maps that range to 255 grayscale levels and reserves a separate color for points outside the scan. The display adjusts vertical limits to include both traces on the current row, keeping the same scale on both axes. It draws no line through a missing sample. Read numerical positions from the table. The map's darker empty cells lack an ordinary point.
* A marked point moved by at least four voxels in signed-depth magnitude or disappeared. The mask uses original exported coordinates before formatting decimal values. An ordered-only position is never a flagged ordinary point. If bounded growth fails, the entire ordinary proposal is marked. A blank or matching map provides no guarantee that the starting sheet is correct.

## Display tests and implementation

The synthetic document was tested at 320, 390, 800 and 1,400 CSS pixels with device pixel ratios 2, 3, 1.5 and 1. The same tests passed on the local failure example, including switching overlays, local PNG export, keyboard and touch navigation, resize and checking for page errors or network requests. With Python Playwright and a local Chromium installation, run `python -m order.check_ui --output "$RUN/ui"` to regenerate the simulated screenshot in a new directory. A local browser policy can restrict opening files. The test harness supplies the generated document in memory to an isolated, offline browser.

The page renders one comparison at a time. Canvas 2D draws a dense CT raster and a 16,641-site map without a separate DOM object per cell. A precomputed map and one cached section row limit recomputation. The full intensity buffer uses at most 4,276,737 bytes before encoding. Two visible canvases with a combined 500,000 CSS pixels cost about 8 MB of RGBA backing memory at the capped device pixel ratio of 2. An export adds about 4.4 MB temporarily. These figures exclude browser storage, coordinates, JSON parsing and compositor overhead.

Text, controls, the focus order, numeric alternatives and live selection description are HTML. The two plots accept clicks, taps or keyboard steps. A tap maps its CSS position inside the element to row and column by division and floor. The section subtracts its current left margin before taking the column. Margins do nothing. No drag or pointer capture is needed. Native controls have 44-pixel interaction rows and provide a precise alternative to small cells. The browser retains scrolling and pinch zoom. The layout stacks on narrow screens. A resize observer, window resize handler and animation-frame scheduling recalculate the backing sizes and plot geometry. The cost of canvas is maintaining hit tests, accessible equivalents and export labels explicitly. No remote fonts, map services or live data are used.
