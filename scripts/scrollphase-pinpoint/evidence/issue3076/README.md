# A surface can be complete and still need review

[Villa issue #3076](https://github.com/ScrollPrize/villa/issues/3076) reports a problem on PHerc. 1447, winding 058. **Both published traces pass within one voxel of the reported point on the same CT slice.** Pinpoint flags the nearest 3D vertex of each mesh, even though neither grid has a missing vertex in the inspected area. A tracer should inspect this location before trusting a render.

![The same axial CT section appears three times. At the white circle, both the gold catalogue trace and the turquoise refined trace cross the dark band between brighter structures. Profiles below show the distance to brighter material in each direction.](comparison.png)

This is a known, selected case, separate from the masked repair scores. The two charts use the same scan. They supply no independent ground truth about which sheet to follow. We made no edits and inferred no ink, physical gap width or correction accuracy.

## Reproduce the warning

From the package root, use a fresh environment with Python 3.10 or later. The first run downloads **13 public objects, 37,195,386 bytes**. Supply a fresh output directory each time. The second run is offline.

```sh
python -m pip install .
python verification/issue3076.py issue-cache issue-output --fetch --check evidence/issue3076/measurements.json
python verification/issue3076.py issue-cache issue-repeat --check evidence/issue3076/measurements.json
```

[The script](../../verification/issue3076.py) checks SHA-256 for every input on both runs. It rebuilds the figure and compares the full numeric record to [measurements.json](measurements.json). Fonts can change PNG bytes. For the two underlying scanner calls, use the same cache.

```sh
python -m scrollphase_pinpoint scan issue-cache/coarse issue-cache/ct catalogue.json --xyz 4656 3713 13626 --width 5 --threshold 70
python -m scrollphase_pinpoint scan issue-cache/refined issue-cache/ct refined.json --xyz 4656 3713 13626 --width 21 --threshold 70
```

## What the measurements mean

The reported XYZ is **(4656, 3713, 13626)** in level-zero voxels of 8.64 µm. CT intensity there is **48** on the native 0–255 scale. The 144 × 144 axial crop includes x = 4584…4727 and y = 3641…3784. All 20,736 pixels come from available CT blocks. To display the section we clip `(CT − 36) × 1.7` to 0–255 and enlarge 3× by nearest neighbor. Each overlay intersects the slice with local mesh triangles split along the upper-left to lower-right grid diagonal.

| Measurement | Catalogue | Refined |
|---|---:|---:|
| Minimum XY distance from point to section trace, voxels | 0.650 | 0.543 |
| Nearest 3D knot, zero-based row and column | 164, 275 | 798, 1397 |
| Distance to that knot, voxels | 6.664 | 1.280 |
| Sample window and nominal spacing | 5 × 5 at 20 voxels | 21 × 21 at 4 voxels |
| Knots flagged at intensity 70 | 18/25 | 356/441 |
| Closest bright sample at center knot, voxels | 14 | 21 |
| Figure profile crossings at 70, signed voxels | −83.25 and +13.75 | −62.75 and +20.75 |

Both windows span a nominal 80 voxels between outer knots. Local distortion and different origins prevent a one-to-one comparison. Each set of warnings forms one eight-connected group. The counts describe neighboring vertices in one example.

**Scanner.** Smooth XYZ with a Gaussian of σ = 0.7 knots. Sample the CT by trilinear interpolation along each local normal at integer offsets −24…+24 and smooth that profile with σ = 0.9 voxels. Flag a vertex if every sample from −4 to +4 is below the cutoff. A clearance code of 25 means no crossing within the search window.

**Sensitivity.** At cutoffs 65, 70, 75, 80 and 90, counts are 18, 18, 19, 19, 19 on the catalogue mesh and 348, 356, 360, 364, 373 on the refined mesh. The adaptive rule `P10 + 0.27 × (P90 − P10)` gives 18 and 351 at these window sizes. Shrinking the refined window to 5 × 5 spans only 16 voxels. Its adaptive cutoff falls to 52.738, flagging just 2/25 and missing the center. Include nearby bright material when estimating a local threshold.

**Profiles.** The lower plots use longer probes through each mesh’s own nearest knot. Estimate each direction on a 7 × 7 neighborhood. Sample every 0.25 voxel, smooth with σ = 1 voxel and retain −94…+66 after trimming four voxels of context at each end. The dots mark the first samples reaching 70 on either side. At the exact issue point, projecting the directions into the axial plane instead gives −79.50 and +20.75, then −78.75 and +20.75. These offsets depend on origin, direction and cutoff. Quarter-voxel sampling does not improve the resolution of the source scan.

## Provenance and reuse

- Vesuvius Challenge / EduceLab [open data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), volume `20250521151220-8.640um-1.2m-116keV-masked.zarr`, level 0. Four 128³ chunks in ZYX order cover z chunk 106, y chunks 28–29 and x chunks 35–36. [Catalogue mesh metadata](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/meta.json).
- Youssef Nader and collaborators, [refined w058 geometry](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317/w058/tifxyz). Each mesh uses its original XYZ TIFFs and metadata.
- The figure and derived data retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [MIT software license](../../LICENSE) covers the replay code. Original scan blocks and mesh files stay in the local cache.
