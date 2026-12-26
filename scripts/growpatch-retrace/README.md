# GrowPatch Retrace

Grow a local papyrus surface from measured CT and a single start. Open the new `surface/` directory as a **tifxyz** proposal in a compatible viewer. Keep the original patch. You can review the result in stages and require a larger proposal to preserve every position in the smaller one. The solver runs on a CPU with no training, model download or network access.

On 16 previously studied P.Herc. Paris 4 cubes, Retrace recovered **22.120 mm² of seed-connected correct area** against **19.641 mm²** for saved stock GrowPatch threshold 1, with more area on 13 of 16. A comparison using identical foreground input recovered **22.539 mm²**. A separate direct-CT method, Scrollphase, covered more than Retrace (22.763 mm²), with more wrong named area. One difficult site dominates the reduction in wrong-sheet area versus stock. The two-view experimental crossing method failed its comparison. No ink inference is made.

[Study and limitations](RESULTS.md) · [Local checks and research replay](REPRODUCE.md) · [Span](span/USAGE.md) · [Paired comparison](order/README.md) · [Witness](witness/USAGE.md)

## First run

Use Python 3.10 or later in an isolated environment. The measured build used Python 3.12 on Linux x86-64. The source install below includes imagecodecs for LZW TIFFs and numcodecs for compressed Zarr. Budget 2 GB of free RAM per individual tracing process and more for the historical benchmarks. Use an isotropic index grid. The fixed CT thickness settings were studied at **7.91 µm**. The metadata pitch does not rescale the algorithm.

Run from `scripts/growpatch-retrace`. This exercise uses two simulated touching sheets.

```sh
python -m pip install '.[zarr]'
python -m examples.contact --demo demo
python -m growpatch_retrace grow demo/contact.npy small \
  --origin 100 200 300 --seed 156 256 356 --normal 0 1 0 \
  --tangent 1 0 0 --guide 0 0 1 --extent 20 \
  --volume-id demo --voxel-um 7.91
python -m growpatch_retrace verify small
```

Keep the printed `trace_sha256` separately. A check without it tests internal consistency. With `--expected DIGEST`, verification also checks the result against your original record. Output folders must be new. The demo writes a small local CT array, an example and the small proposal. Regenerating a proposal never edits the source.

### Preserve a reviewed center

Check the small result in cross-section first. Expansion requires the original proposal. Verification rejects extra files in `surface/`, including a later `mask.tif`. Keep edits in a separate copy. Set `PARENT` to the original proposal’s recorded digest. For the demonstration only, you can read that digest locally with the command below. For a custody check use a trusted external record.

```sh
PARENT=$(python -c 'import hashlib; print(hashlib.sha256(open("small/trace.json","rb").read()).hexdigest())')
python -m growpatch_retrace.expand grow small larger \
  --parent-sha "$PARENT" --volume demo/contact.npy \
  --origin 100 200 300 --extent 48
CHILD=$(python -c 'import hashlib; print(hashlib.sha256(open("larger/trace.json","rb").read()).hexdigest())')
python -m growpatch_retrace.expand verify small larger \
  --parent-sha "$PARENT" --expected "$CHILD"
```

The marked region includes every earlier blank, every accepted coordinate and all five diagnostic maps. A direct larger rerun may change the smaller chart. The expansion command restores the complete central rectangle, removes incompatible **new** edges and trims unconnected faces. It refuses an extension with no additional complete faces. A prior wrong choice remains fixed, so review the original before continuing. Supply exactly the same volume crop and origin.

### Use an existing GrowPatch cell

Choose one complete, trusted quad. The corner is zero-based row, column. The following shows syntax with sample local names. Replace all selections and use the volume identifier matching the mesh and viewer. See [the local example](REPRODUCE.md) for a Paris 4 cube.

Supply single-page 2D TIFFs of at most 32 million pixels each. Use matching float32 or float64 XYZ grids with finite, nonnegative coordinates at all four corners. Set `format` to `tifxyz` in `meta.json` and match any nonempty `target_volume` to `--volume-id`. An optional `mask.tif` can have an integer number of pixels per vertex along each axis. Every pixel covering the four corners must be positive. Without a mask, a nonzero entry in a grid-sized uint8 `growth_exclusions.tif` excludes that vertex. An optional `generations.tif` must match the XYZ grid. Generation zero is allowed.

```sh
python -m growpatch_retrace grow scan.zarr/0 proposal \
  --box 1744 2768 4048 2000 3024 4304 \
  --mesh accepted.tifxyz --quad 19 18 \
  --volume-id PHercParis4-7.91um --voxel-um 7.91 --extent 128
```

* Arrays are ZYX. The crop uses inclusive start and exclusive stop in ZYX. World coordinates, origin and axes are XYZ. Supply the array origin **before** cropping. Raw inputs can be a local unsigned 8-bit or 16-bit NumPy file, an attached raw or gzip NRRD with declared fastest-to-slowest order, or one C-order Zarr v2 array level without filters. All requested chunks must be present.
* A crop must contain at most 320³ samples, with 32 to 512 per axis. The usual case is 256³. The start needs at least four voxels of context. Even extents of 16 to 128 voxels give a square of extent + 1 vertices per side, at two-voxel tangent pitch.
* Use exactly one of `--mesh` with `--quad`, `--seed` with `--normal`, or `--auto`. The cell constructor uses exactly four original vertices. An optional tangent and row guide disambiguate a survey. Automatic mode picks a clear central ridge from a crop at least 98 voxels across. It cannot tell which winding you intended. Confirm it before use.
* `--kind midpoints` expects an already registered uint8 scalar midpoint signal. Use the default CT mode for intensities. Neither mode identifies recto or guarantees the intended sheet.

### Historical NRRD axes

A cube may have the expected origin and still be transposed. If you have the matching zero-origin reference volume, check the measured positions. Use the local level-zero Zarr array or full .npy CT. No identity labels are used. The registered growth command performs the check again. No corrected scan is written.

```sh
python -m growpatch_retrace.register check 00768_02152_03536_volume.nrrd \
  --reference 54keV_7.91um_Scroll1A.zarr/0 --origin 3536 2152 768
python -m growpatch_retrace.register grow 00768_02152_03536_volume.nrrd aligned \
  --reference 54keV_7.91um_Scroll1A.zarr/0 --origin 3536 2152 768 \
  --auto --extent 128 --volume-id 20230205180739 --voxel-um 7.91
```

Both separate 32³ checks must agree on the same unique signed permutation, with correlation ≥0.70 and at least 0.20 ahead of the runner-up. If a local patch is repetitive, `--wide` tests two larger samples inside the center chunk. Keep both reports. If they disagree, inspect alignment manually. The tool assumes the same voxel scale and a known integer translation. It does not estimate general deformations. For a registered result use the same oriented array in Python for subsequent expansion.

## Review the output

1. Load the source volume and `OUTPUT/surface/` together. Check the anchor in XY, XZ and YZ. Inspect every contact, hole and new edge at voxel resolution before accepting any geometry.
2. Look at `diagnostics/`. The TIFFs give available profiles, votes within 2.5 voxels, depth range, smoothed support and normal height. Mask by valid XYZ. Low agreement deserves attention. Even strong agreement can follow the wrong sheet.
3. Read `trace.json` for the seed, frame, crop and channel fingerprints. The mesh uses float32 XYZ, all −1 for invalid positions, scale [0.5, 0.5] and complete quads. Verification checks the seed, bounds, positive projected corner determinants, tangent drift <0.02 voxel, normal steps ≤3.94 voxels and an edge-connected component. These tests concern geometry. The hand-ID benchmark measures a separate physical question.

The other module, `python -m growpatch_retrace.carry`, is an **experimental negative control** for crossing tile boundaries. Use the local command above for the measured result. See [the comparison](RESULTS.md) before considering it.

This checkout contains no source scans, identity volumes or candidate readings. Observe the [Challenge data agreement](https://dl.ash2txt.org/LICENSE.txt). Data used in this work were obtained from EduceLab-Scrolls. The historical comparison used Udeme Ekanem’s published GrowPatch controls.
