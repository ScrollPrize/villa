# Densifying a reviewed survey with GrowPatch Retrace

Use this optional extension when the winding order and approximate sheet are already known. It follows small shifts in the three-dimensional CT profiles between anchors. Every supplied point is retained exactly. A bad anchor will survive too. Keep the original chart for comparison and review the new one in XY before accepting any changes. Crossings, tears and double layers can lead the method astray. This operation does not identify ink.

## Install and run

Run from `scripts/growpatch-retrace` in an isolated Python environment. Supply a sparse survey directory named survey and a volume level named scan.zarr/0. Use the matching volume ID and voxel size.

```sh
python -m pip install '.[zarr]'
python -m span fill proposed survey scan.zarr/0 --volume-id Scroll1A --voxel-um 7.91 --method balance
python -m span verify proposed
python -m span replay proposed survey scan.zarr/0 --volume-id Scroll1A --voxel-um 7.91 --method balance
```

Use a rectangular grid of float32 X, Y and Z, occupying x.tif, y.tif and z.tif, no holes or sentinel values. The [TIFF and mask requirements](../README.md#use-an-existing-growpatch-cell) apply to every anchor. A single excluded point disqualifies the survey. Use at least four rows and four columns. The input meta.json must contain format set to tifxyz, target_volume matching the command and scale containing the two positive chart samples per voxel. For example, a survey with nominal pitch 64 uses [0.015625, 0.015625]. The default 32 subdivisions insert 31 intermediate points per edge and scale changes to [0.5, 0.5]. The result must have plausible spacing. For --method balance and --method half, provide at least six rows and six columns at this exact nominal pitch, with 32 subdivisions. Other modes accept smaller grids. Use --step K with an integer 2 through 96 for a different pitch, aiming near two voxels per output step. Only the pitch 64 study with 32 subdivisions was evaluated on the original historical windows. Use at most one million output quads. Anchor geometry, local orientation and edge checks can reject a chart.

Use 8-bit unsigned ZYX NPY arrays or local C-order Zarr v2 levels, including an individual level from a compatible OME-Zarr store. For a cropped volume use --origin X Y Z in full scan coordinates. Every position requires support for 24 voxels on each side in the local normal direction plus a trilinear interpolation halo. The reader does not infer axis order, units or origin. The solver uses the intensity range directly. It does not apply a metadata transform.

## Read the output

The output directory must be new and separate from both inputs. Open proposed/surface as a tifxyz mesh. Inspect the corresponding CT section in several slices through each area of interest. Inspect both unknown and low-contrast regions. Reject the proposal if its winding changes. The local checks cover directed cell area and adjacent edge lengths. They cannot rule out global self-intersection or a smooth switch to another sheet.

The span.json receipt records the input anchor, metadata, sampled rays and surface digests. The verify command reads the outputs, remeasures geometry and checks anchors. It cannot authenticate a maliciously rewritten receipt. The replay command resamples the original CT and reruns the solver. The same digest can correspond to several filenames. The receipt concerns the sampled rays only. Keep software versions, hardware and thread settings fixed for exact floating-point replay. Archive an external digest of the receipt when independent custody matters.

Repeat fill with a different destination and --method spline for interpolation or --method peak for local intensity alignment. The earlier default --method transport uses regularized relative depth shifts. Its comparison with historic surfaces was mixed and the peak method aligned more named labels on both earlier comparison passages.

## Calibrated movement in 0.2.0

Use --method balance for the measured reconstruction on Scrolls 2 and 3. The first solve fixes the survey points while measuring CT displacement. A second solve releases the interior points. If the flow would also move the trusted coordinates, the operator reduces the strength of the correction between the points. It filters fine-scale changes, tapers back to each anchor and checks the output geometry. Look up geometry.gain in span.json. A larger value means more movement. It does not indicate the probability of following the right sheet. The --method half alternative applies exactly the same filter and taper with a fixed multiplier of 0.5.

Among nine 7.91 µm historical regions, mean absolute normal error against the source mesh was lower with balance than with spline in all nine, lower than with transport in eight and lower than with half in seven. Those meshes also supplied the sparse anchors. No claim of sheet identity follows from a geometric match. This is a research option for review. Each alternative preserves the anchors and reads the same depth stack.

To add the standalone `growpatch-span` command after installing the core above, use Python 3.12 or later and run the following in the same environment.

```sh
RUN=$(mktemp -d)
python -m pip install 'setuptools>=69' wheel
python -m pip wheel --no-deps . -w "$RUN/core"
python tools/build_span.py "$RUN/span" --core "$RUN/core/"*.whl
python -m pip install "$RUN/span/"*.whl
```
