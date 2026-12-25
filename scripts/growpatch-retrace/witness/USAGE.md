# Inspect a GrowPatch Retrace pair

Start with a **paired comparison at extent 128**, its saved comparison SHA-256 and the original local CT crop. The command asks where a trace might have crossed to a neighboring layer. It leaves both original proposals intact. Use a trusted seed. The tool does not identify ink or read text.

## Run locally

Use 64-bit Python and the numerical dependencies in the parent study's requirements-replay.txt. The tested environment used CPython 3.12 on Linux. From the retrace directory of the private repository, install the three wheels together with the dependencies already installed.

```sh
python -m pip install --no-deps --no-index \
  dist/growpatch_retrace-0.1.0-py3-none-any.whl \
  order/dist/growpatch_retrace_order-0.1.0-py3-none-any.whl \
  witness/dist/growpatch_retrace_witness-0.1.0-py3-none-any.whl
python -m growpatch_witness --version
RUN=$(mktemp -d)
python -B -m witness.demo "$RUN/simulation"
```

Open the local file `$RUN/simulation/inspection/review.html`. The simulation uses only two artificial sheets. If the browser blocks local HTML, use a permitted local document viewer or inspect the numeric report and TIFF planes. Do not upload private pages to a hosting service.

For a real study, first produce the pair with `growpatch-retrace-order grow` using an accepted survey quad or a source seed and directions. Keep its printed `comparison_sha256` separately. Then give the review command the same scan, the paired folder, a fresh external output path and the saved digest. Here the source is an attached NRRD with array order ZYX. Use the correct origin for the actual crop.

```sh
growpatch-retrace-witness "$SCAN" "$PAIR" "$RUN/inspection" \
  --expected "$DIGEST" --nrrd-axes zyx --origin 4560 2256 1744
```

For an uncompressed NumPy source omit the NRRD option. For a local Zarr v2 array level, use the original half-open `--box Z0 Y0 X0 Z1 Y1 X1` and pre-crop XYZ origin. Use the core package's Zarr dependencies for compressed inputs. An identical axis error can survive replay. Check the registration separately. The study used isotropic 7.91 µm CT. Changing the displayed pitch does not retune the wall models. The survey is replayed from its saved point and directions. The source seed is not independently reselected.

## Use the result

* **review.html** embeds a local CT crop and both overlays. Start at the square and compare the solid ordinary and dashed bounded traces. Change the window rule, tap elsewhere or use the arrow keys. The two sections follow the crosshair. A gap in a trace means the proposal returned no surface there. Toggle either layer to inspect the underlying density. The Home key on a plot or the Center button returns to the chosen window.
* **review.json** records zero-based positions on the original 129 × 129 chart, eligible counts, flagged counts, score summaries and three file hashes. The command prints the report's SHA-256. Keep it independently if needed. A valid hash shows consistency with the recorded bytes. It cannot establish sheet identity.
* **return.tif** and **matched.tif** contain signed 32-bit priorities in millionths on the same chart as the tifxyz output. Minus one means out of scope. Higher scores prompt earlier review. The colors in the page use relative priority ranks, so a high rank can occur even when no sheet change exists.

One window covers nine chart cells in each direction. Its first-to-last center distance along a tangent axis is 16 voxels. Only accepted ordinary vertices at projected radius over 12 and at most 64 voxels are evaluated. A window may include missing positions. The software measures which errors are in view. No reader timed this action.

Treat the whole-chart comparison as an experiment only. The score treats each accepted position as one unit of coverage, then deducts twice its predicted wrong-ID score. Zero-ID or detached sites can still earn credit under this proxy. On the 48 artificial examples the selection retained 3,947 wrong returns. The fixed bounded surface removed those but left 3,404 more holes. Do not automatically substitute either surface.

The output contains private CT pixels even though the source code and artificial simulation do not. Keep the page, its exports, real comparisons and the source volumes local. Data used in the preparation of this work were obtained from the EduceLab-Scrolls dataset. Source data remain subject to their original terms.
