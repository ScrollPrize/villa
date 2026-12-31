# Reproduce three contacts on real papyrus

The review decision is different in each pair. The same frozen method runs on every cube. The three examples were chosen after scoring to show three distinct outcomes. [All 58 cubes](RESULTS.md) · [Recreate each local view](REVIEW.md) · [Regeneration code](sections.py)

## 1. The trace recovers material

On `blind_08` corner 3, 675 of 759 ordinary wrong-sheet sites became connected hits on the starting sheet. The bounded result has 831 more connected sites overall. Follow the changed route in the bottom part of the local XY section.

Local output after regeneration · `$RUN/contacts/blind_08-3.jpg`

## 2. An apparent win comes from leaving a gap

On `blind_06` corner 3, 1,131 wrong hits disappeared and just two became connected correct. Overall, the bounded proposal returned 1,104 fewer sites. The gray area in the hand-ID map has no proposed point. The shorter lower trace in the XY view indicates a loss of coverage.

Local output after regeneration · `$RUN/contacts/blind_06-3.jpg`

## 3. A prior good result can be damaged

On `blind_01` corner 6, the bounded result introduced 568 wrong-sheet hits, including 197 previously connected hits. The remaining 371 came from 257 missing, 92 unknown and 22 detached positions. A change to an existing point can be caught by comparing the two surfaces. Entirely new territory requires its own check.

Local output after regeneration · `$RUN/contacts/blind_01-6.jpg`

## How to read and regenerate the panels

* **Left** shows surface texture on the same two-voxel chart grid in a radius 64 disk. We interpolate supported heights, average CT intensity at −1, 0 and +1 voxel along the common survey normal and subtract a Gaussian low-pass with σ 2.4 voxels. We set symmetric contrast from the pooled 98.5th percentile of absolute detail within the pair. The dark background has no supported sample.
* **Middle** shows categories derived by sampling the manual ID volume at each returned vertex. It uses the same field and the stricter native-grid connectivity rule, with the central radius 12 excluded after tracing paths. The white center is outside the score. Red means a nonzero sheet ID different from the seed. Unknown means no assigned ID at the returned location. A same-ID point without the required connected path counts as detached. The categories do not enter the solver.
* **Right** shows both meshes against exactly the same world XY plane. In each pair, use the median Z of flagged ordinary vertices inside the scoring annulus, rounded down then increased by 0.5. This locates the section using the disagreement alone. Average the adjacent native sections, take Gaussian gradient magnitude with σ 1.05 voxels and cap at the 99.5th percentile, quantized for display. Overlay the segments from intersecting the half-open Z plane with complete chart quads split into triangles. This view uses the full cube and full exported chart. The scale bar spans 0.25 mm. An oblique cut can miss the specific contact. Inspect additional positions in the [local viewer](REVIEW.md).

The source is the 7.91 µm P.Herc. Paris 4 CT. Each forecast, review map and all original grade fields are checked before rendering. The comparison uses the [established rendering functions](../study/plates.py). Regeneration requires the private study package and evidence. For a fresh run, follow [the software setup](REPLAY.md) then use a new external output directory. The three source cubes are the same ones used in the interactive examples. Regeneration also fetches their ID arrays.

```sh
python -m order.sections "$RUN/contacts" --cache "$CACHE" --download
cat "$RUN/contacts/sections.csv"
```

The generator writes three local images, parameters and checksums. Keep this directory private and outside the software checkout. The [paired class counts](evidence/transitions.csv.gz) can be checked without the images. Image digests can depend on fonts and codecs. The count comparisons are separate. Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. [Attribution and usage terms](../study/PROVENANCE.md). These private derived displays need clearance before release.
