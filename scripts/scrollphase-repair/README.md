# Scrollphase Repair

**Fill a local gap in a papyrus surface, inspect the fit against the scan, and accept individual repairs into a new tifxyz.** Existing coordinates outside the accepted regions stay byte-identical as float32. The source segment stays untouched.

The fitter measures how neighboring profiles in the public M7 surface volume shift relative to one another. It uses those shifts to continue a particular sheet across a hole. It can follow a weak or split peak even when the strongest return belongs to the next winding. Check the result in the original CT. Nearly parallel sheets can still look alike.

See the [Progress Prize write-up](PROGRESS.md) and [ink study report](INK.md). Geometry improved on this benchmark. Ink recall went up against inpaint and down slightly against the published M7 repair.

## Check the evidence

- [Geometry](METHOD.md#repeat-the-geometry-test) · On 24 artificial gaps in PHerc. 1447, 87,757 of 98,304 hidden positions fell within three reference-normal voxels. The published M7 repair recovered 68,214 and VC3D inpaint recovered 46,900.
- [Ink recount](INK.md#study-records) · Verify 216 gap rows using the included [binary predictions](results/ink/calls.npz) and two public label files. The released fit gained 44,434 annotated hits over inpaint and lost 2,286 against M7 at equal false calls.
- Open the [standalone verifier](https://github.com/sa6ag9/villa/tree/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification) to audit those predictions with standard Python, check the thresholds from continuous outputs or run the [separate two-scroll geometry check](https://github.com/sa6ag9/villa/blob/c22ee50e18f19332f93a529b36ad3e5343fd3669/scripts/scrollphase-repair/verification/transfer/README.md).

## Try a two-gap example

Use Python 3.10 or newer. A CPU is sufficient. No network access, model weights or GPU are needed to run the installed commands. The example creates a curved target and a brighter second sheet. Run these commands from this directory in a fresh virtual environment.

```sh
python -m pip install .
python examples/curved.py demo
scrollphase-repair propose demo/input.tifxyz demo/surface.npy trial
scrollphase-repair check demo/input.tifxyz trial --m7 demo/surface.npy
scrollphase-repair review demo/input.tifxyz trial review.html --ct demo/ct.npy
scrollphase-repair apply demo/input.tifxyz trial accepted.tifxyz --ids 2
python -m unittest discover -s tests -v
```

The two proposals cover 408 and 441 vertices, respectively. Open `review.html` directly. Choose **Region 2**, compare both surface intersections with the raw CT, and select **Accept repair**. You can toggle a decision to clear it. **Save decisions** downloads a JSON file. Move that file here as `choices.json` and run the following to reproduce the last export under a new name.

```sh
scrollphase-repair apply demo/input.tifxyz trial reviewed.tifxyz --review choices.json
```

The two exported XYZ arrays should agree. Their segment names and UUIDs differ. The first hole remains open. Reopening the web page resets decisions. Only the accepted list is saved. Decisions from another proposal are refused. `python -m scrollphase_repair` also works in place of `scrollphase-repair`.

## Use with VC3D

1. Export a flattened `tifxyz` segment with all invalid vertices stored as `(-1, -1, -1)`. Repair rejects segments containing `mask.tif`. Deleting the mask can expose excluded coordinates. Work with the original level-zero scan coordinates. Confirm the segment, M7 and CT refer to the **same volume and resolution**. A shifted or differently oriented volume can look plausible. Metadata alone cannot catch a registration mistake.
2. Supply the matching level-zero array directory, for example `surface-m7.zarr/0`. The directory must contain `.zarray`. A local subset of chunks is enough if every interpolation sample is present. The tool makes no remote requests.
3. Run the following commands with your paths. Each destination must be new. The fit needs M7. The review also accepts the corresponding raw CT. You can omit `--ct` to make a geometry-only view.

```sh
scrollphase-repair propose segment.tifxyz surface-m7.zarr/0 trial-01
scrollphase-repair check segment.tifxyz trial-01 --m7 surface-m7.zarr/0
scrollphase-repair review segment.tifxyz trial-01 inspect.html --ct scan.zarr/0
scrollphase-repair apply segment.tifxyz trial-01 chosen.tifxyz --ids 1 3
```

4. Inspect `trial-01/report.json`. IDs start at one in raster scan order, including skipped components. Review IDs rather than assuming every hole can be filled. Use `--ids 1 3` on the review command for a subset. Up to 80 proposals fit on one page. When reviewing several pages, pass the combined list of accepted IDs explicitly to `apply`.
5. Load the exported `chosen.tifxyz` as a new segment in the same VC3D volume. Inspect XY slices through the whole gap. Check fibers on the surface, continuity on both sides and near the rim, the neighboring winding, and orientation. Re-render layers and downstream products from the new segment. The tool does not launch or alter VC3D. The public VC3D comparison uses its published outputs. Interactive import into every VC3D version has not been tested.

### Suspect coordinates that are still marked valid

Select a rectangle in **mesh vertices** with `--replace ROW COLUMN HEIGHT WIDTH`. Row and column start at zero. This disables automatic detection and may intentionally replace existing measurements in the rectangle. The original input is still required to apply the result.

```sh
scrollphase-repair propose demo/truth.tifxyz demo/surface.npy box-trial --replace 8 36 24 17
```

You may repeat the option with disjoint rectangles. Touching rectangles form a single connected region. If a rectangle covers only part of a hole, the missing collar prevents that proposal. Do not enlarge the selected area to cover an unconfirmed change.

## Input contract

* A directory with `meta.json` containing `"scale": [0.25, 0.25]`, and 2D, single-page `x.tif`, `y.tif` and `z.tif` arrays of identical shape. Coordinates are XYZ float32, one knot per four voxels. The missing sentinel is `(-1, -1, -1)`. Only absent vertices or the explicit boxes are candidates. Input TIFF limit is 25 million samples per plane. For compressed TIFFs that need a codec, install `imagecodecs` or export uncompressed planes.
* M7 and optional CT are 3D ZYX uint8, in level-zero voxel coordinates with no crop origin adjustment. Supported inputs are C-order Zarr v2, with slash or dot keys and no filters, or a local `.npy`. Zarr supports uncompressed, Blosc, zlib, gzip, LZ4 and Zstandard chunks, up to 256³ values each. The CT and M7 block sizes may differ. Do not use a low-resolution pyramid array.
* Holes use eight-connected components. Each bounding box must fit within 64 × 64 knots. An additional four intact knots are required on every side of the box. Other missing points in the expanded box, truncated margins and oversize regions get a skip reason. If a selected volume sample is missing, the geometry breaks down or a ray goes out of range, the command may fail the entire proposal set. No samples are inferred from Zarr fill values.
* A 64 × 64 gap can require M7 up to 68 voxels on either side of the starting surface. The reader checks the interpolation support. It limits local reads to 512³ voxels and 8,192 chunks. Use several smaller jobs on large charts. A review with CT also reads small, rectangular axial windows, which can require additional neighboring CT blocks. Input data should be trusted local arrays.

## Outputs and verification

| Artifact | Purpose |
| --- | --- |
| `proposal.tifxyz` | Every proposed change in a separate segment for inspection |
| `report.json` | Source and proposal hashes, region IDs, bounds, changes, skipped areas, M7 block hashes, method version |
| Review HTML | Self-contained, offline slice controls, displacement map and local surface views |
| Saved decision JSON | Proposal digest and the specific IDs to accept |
| Applied segment | Original XYZ with only the approved changes and an added `repair.json` receipt |

`check` confirms input and output identity, region membership and edit scope. With `--m7` it also reads the source volume, recomputes every fit and compares the arrays and report. A strict replay can differ across numerical libraries or architectures. Use the same versions and machine when verifying exact identity. Digests detect changes and do not authenticate an untrusted source.

The page includes local CT data if you supply them. Treat it under the terms of that scan. The report contains no absolute file paths. Output metadata keeps scale and recognized volume identifiers. It regenerates segment identity and bounding box and omits stale normals, texture, area and unrecognized extra metadata. Preserve the original.

## Interpreting the review

The heat map is the signed component of displacement from a clamped plate along its normal. The summary gives full Euclidean movement. The limits vary by region. Orange and green mean opposite directions, neither color indicates accuracy. The profile uses one-based rows and columns within the displayed crop. The header gives the start of the proposed box in zero-based source coordinates.

An axial section shows both fitted surfaces intersected with the **same** horizontal scan plane. Hide both curves to inspect the untouched grayscale. Sections use distinct rounded 22nd, 50th and 78th percentiles of fitted Z. At a locally horizontal face a section can contain an ambiguous or absent intersection. The two surface images average the intensity sampled a half voxel either side of each surface.

Large changes, sharp bends, local area changes and solutions near the search limit are marked for extra inspection. These are review priorities. There is no guarantee of sheet identity or legibility. Decline any proposal that moves onto a different ply, runs through a void or cuts an unsupported corner.

## Evidence and availability

See [method and benchmark](METHOD.md) for the exact comparison, negative cases, constraints and references. See [the synthetic generator](examples/curved.py) for an example with known geometry. The installed tool needs no scan downloads or pretrained weights. The [ink study](INK.md) includes a separate CT replay for generating the registered figures locally.

This directory's original code, example and documentation are under the MIT license in [LICENSE](LICENSE). External scans, models and benchmark materials retain their own terms. The tool uses a precomputed surface volume. No model is trained during repair.
