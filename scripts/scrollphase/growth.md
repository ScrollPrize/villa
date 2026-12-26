# Grow a local surface from one surveyed point

Scrollphase 0.4.0 follows a sheet through a small region of an isotropic scan. Supply an approximate surface normal and one verified point on the intended sheet. The initial point fixes the phase of the tracing problem. An exact point on a wrong winding will preserve the wrong winding.

| Command | Required input | Output interpretation |
|---|---|---|
| `scrollphase-grow --kind recto` | Registered uint8 recto likelihood | A location in the phase of the supplied scores |
| `scrollphase-grow --kind medial` | Registered uint8 sheet midpoint likelihood | The candidate middle surface |
| `scrollphase-grow --kind medial --medial-ct ...` | Midpoint likelihood and the same crop of CT | The middle surface refined using both material walls |
| `scrollphase-ct` | Local uint8 or uint16 CT | A middle surface derived directly from intensity and gradients |

These methods require no model weights. The local fits use continuous regularization, peak associations and support heuristics. The separate [ordered optimizer](phase.md) has an exact discrete certificate under its assumptions. That certificate does not apply to these local fits. None of the commands detects ink. Inspect the recto and verso separately when preparing an ink reader.

## Ten-minute installation exercise

From the directory containing `pyproject.toml`, install as in the [README](README.md). Use empty destinations. The artificial volume contains two curved bands that approach and touch. This is an installation test with known geometry.

```sh
python examples/touching.py make example
scrollphase-ct example/ct.npy example/direct \
  --box 0 0 0 128 128 128 --seed 64 64 64 --normal -.19 1 -.08 \
  --extent 48 --volume-id synthetic --voxel-um 7.91
scrollphase-grow example/scores.npy example/semantic --kind medial \
  --box 0 0 0 128 128 128 --seed 64 64 64 --normal -.19 1 -.08 \
  --extent 48 --volume-id synthetic --voxel-um 7.91
scrollphase-grow example/scores.npy example/assisted --kind medial \
  --medial-ct example/ct.npy \
  --box 0 0 0 128 128 128 --seed 64 64 64 --normal -.19 1 -.08 \
  --extent 48 --volume-id synthetic --voxel-um 7.91
python examples/touching.py check example/direct
python examples/touching.py check example/semantic
python examples/touching.py check example/assisted
```

Each check opens the written XYZ TIFFs, requires the seed to stay exactly at the center, and tests the known height and support. The example has a 49 × 49 mesh at pitch 2. At 7.91 µm the distance between adjacent samples in the tangent plane is 15.82 µm. The two bands are intentionally favorable relative to a real folded or broken scroll.

## Coordinate conventions

1. Choose the level of the scan, such as the `0` directory of an OME-Zarr store. Both commands also accept three-dimensional NumPy `.npy` arrays. Use trusted local files. All arrays are stored in Z, Y, X order. Integer voxel indices refer to voxel centers. `--box` takes half-open Z0 Y0 X0 Z1 Y1 X1 bounds within the file.
2. Use `--origin Z Y X` for the world offset of the entire input array. The loader adds the lower box bound once. For an array that is already a local crop, supply the crop's world origin and use lower bounds of zero.
3. Specify `--seed X Y Z` in world voxels at that level. Specify `--normal NX NY NZ` in XYZ, with either sign. Fit a normal from at least three noncollinear points on the same sheet, near the seed. If supplying `--tangent` and `--guide`, use the desired increasing column direction and increasing row direction respectively. The first is projected into the tangent plane. The guide chooses one of two row directions. They should form near-orthogonal axes with the normal.
4. Use an even `--extent` from 16 to 128, in voxels. This sets half the side length in voxels. At 96 the mesh has 97 rows and columns. The ray search samples from −126 to +126 voxels. A 256³ crop near the point is a useful initial setting. Very oblique patches may need more lateral margin. Input limits are checked before tracing. For direct CT the longest dimension is 320 and total size is at most 288³. For the score path every dimension must be 32 to 512. Local orientation and finite support matter more than nominal size.
5. `--volume-id` is the intended volume identifier and `--voxel-um` is the physical pitch at this level. They populate export metadata. The pitch does not rescale the algorithm. The two CT modes were designed on historical 7.91 µm data. Before applying them to other resolutions check material thickness and CT contrast on a small known region. For anisotropic data, first resample and record the coordinate transform.
6. Raw Zarr v2 inputs must be C order without filters. The loader also supports ordinary Blosc, Zstd, gzip, zlib and LZ4 chunks. All chunks required by the requested box must exist. Explicitly resolve any intentionally missing chunks in a sparse store before use.

A compact example from Python follows.

```python
import numpy as np
from scrollphase.raw import grow

a = np.load("example/ct.npy", allow_pickle=False)
mesh = grow(a, seed=[64, 64, 64], normal=[-.19, 1, -.08], extent=48)
point = mesh["xyz"][mesh["valid"]]
print(point.shape, mesh["span"][mesh["valid"]].max())
```

## Inspect and export

The destination directory must be new. A successful run writes `surface/x.tif`, `y.tif`, `z.tif` and `surface/meta.json`. The first three files store world coordinates as float32, and invalid vertices have −1 in all three files. Only quads with four valid vertices count toward the recorded mesh area. Load the surface directory as a tifxyz segment against the matching volume. Keep the accompanying trace files for review. The output tangent grid may need further isometric flattening for reading.

The sibling `trace.json` records the crop, frame, source digest, voxel pitch and export properties. The sibling `trace.npz` contains the full arrays. Mask them with `valid` before measurement. The dense `xyz` field includes estimates in gaps that are excluded from export.

- `depth` is the selected signed displacement in voxels from the seed plane along its normal. Each sample is fixed in the tangent plane. `frame` has rows U, V and N.
- For `scrollphase-grow`, `linked` is the selected peak strength on a ray, `initial` is the continuous result before wall correction, and `observed` samples the original evidence at that initial result.
- For `scrollphase-ct`, `depths` and `supports` preserve the three candidate surfaces, `span` measures their maximum separation and `winner` is the index of the modal proposal. `column_xyz` gives the selected axis as 0, 1 or 2. At least two proposals must have valid support. Positions with a span above six voxels require particular attention. A wide span is a warning. Agreement alone does not imply a correct sheet.

Inspect the seed section first. On several nearby XY planes, follow both walls and the neighboring layers through contact. Inspect the surface-sampled CT for fiber discontinuities. Recheck the crop edge and any region with a sharp normal turn or weak support. Short gaps can be bridged. Grow multiple smaller patches when a sheet folds back on itself or a single ray must hit it twice.

## Method

1. Reslice the evidence at two-voxel lateral spacing in an orthonormal seed frame. Find local maxima along the normal, refine depths parabolically and estimate the local slope from depth and tangent derivatives.
2. Rank nearby peak links by motion, slope prediction, slope compatibility and strength. Build components in order of link cost. A union is rejected if any screen ray would own two peaks in the same component. The native routine checks depth ordering, array bounds and finite inputs.
3. Vote for a component using seed proximity and support. Integrate its estimated gradients on the grid with a weighted Laplacian, a curvature penalty, a soft local peak constraint and a central anchor. Work from broad to narrow normal bandwidth. Restrict support by local slope and observed strength and keep the seed-connected output after clipping. Preserve the input point at float32 precision.
4. When registered medial CT is available, probe local surface normals. A narrow band proposes a midpoint. A merged band proposes two inward offsets from its walls. For displacement choices `aᵢ` and `aᵢ + bᵢ` with nonnegative `bᵢ`, a pairwise squared difference produces the binary disagreement weight `wᵢⱼ bᵢ bⱼ`. With the remaining terms in the unaries, an integer minimum cut chooses between the two hypotheses. Capacities round at 10⁷. The displacement is attenuated near the seed and uncertain walls and locally smoothed.
5. In direct CT mode, choose the dominant normal axis unless overridden by `--axis`. Estimate the intensity scale by local percentiles and build three ridge volumes from smoothed threshold crossings. Adjust inward wall distances for tilt. Trace and refine all three. Vote in depth space so distant alternatives have little weight, then blend local supporters. Even an unsupported branch has a small influence in this soft vote. Clip again and restrict the export to the central valid component.

The implementation contains no training stage, character labels, known letter coordinates or atlas. The semantic input map, if supplied, can itself be derived from labels or a separate model. State its provenance and compare like inputs when reporting a benchmark.

## Limits and attribution

The goal is to recover the sheet represented by the supplied start. A tangent chart cannot represent every fold. Sparse foreground data, bands thicker or thinner than expected, a bad local normal and small disconnected components can lead to a wrong winding. Geometric smoothness, low disagreement and an exact seed do not rule this out. Nothing is written on an unsupported start or a failed solve.

The public evaluation design, semantic midpoint transformation and fixed baselines come from [Udeme Ekanem's surface-patch benchmark](https://github.com/udemex10/vesuvius-surface-patches). [Vesuvius Challenge data](https://scrollprize.org/data) and derived assets retain their source terms. The examples in this directory generate synthetic arrays locally. No scanned volumes, candidate readings or user edits are included.


