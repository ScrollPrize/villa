# Coarse OBJ export: preserve disconnected surface pieces

`vc_tifxyz2obj --keep=1.5` samples the source TIFXYZ grid before meshing it. Four surviving corners can form a coarse quad even when its corners belong to separate pieces of the full-resolution mesh. The exporter then writes faces across the gap. This change keeps a coarse triangle only if its three vertices touch the same connected piece of complete source quads. It retains the order of supported faces and removes unused vertices.

![The same PHerc0814 scan region rendered from stock and component-safe OBJs, with removed display pixels marked in red](images/component-safe-obj-current-base.png)

The image uses PHerc0814 segment `20250929040153-auto_grown_20250929040153260`, a 101 × 101 UV crop at row 561, column 1699. Both OBJs were exported at `--keep=1.5`, reimported with `--uv-metric --uv-downsample=4`, and rendered through the native renderer against the [public 9.362 µm CT](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr). The crop was selected from imported geometry before inspecting CT intensities. Stock has 9,999 nonzero displayed pixels; the corrected export has 5,999. Of the 4,000 stock-only nonzero pixels, 3,900 have removed geometry at the pixel center and 100 are at the interpolation boundary with a shared geometry sample at the center. One shared pixel changes intensity. No candidate-only pixels appeared. These counts show a visible effect in this selected crop, not its prevalence or an improvement in readability.

## Real-data check

The original comparison uses Villa main `ad0f8646d3069beb2fa2a7705568b5c3986996d1` as stock. For each segment, download its `mesh/intermediate/tifxyz_original/{x,y,z}.tif` and `meta.json` from the public segment URL, then run both builds with the same command:

```sh
vc_tifxyz2obj /path/to/tifxyz_original /path/to/segment.obj --keep=1.5
vc_obj2tifxyz /path/to/segment.obj /path/to/reimport --uv-metric --uv-downsample=4
```

To verify the face claim independently, export the same source with untouched main and this branch, then run [`component_safe_obj_oracle.py`](component_safe_obj_oracle.py) on the raw TIFXYZ directory and both OBJs. The script needs Python with NumPy, Pillow, and SciPy:

```sh
python component_safe_obj_oracle.py /path/to/tifxyz_original /path/to/stock.obj /path/to/corrected.obj
```

| Public segment input | Stock → corrected faces | Unsupported faces removed | Stock-only reimport samples |
| --- | ---: | ---: | ---: |
| [PHerc0814 Sep 29](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/segments/20250929040153-auto_grown_20250929040153260/mesh/intermediate/tifxyz_original/meta.json) | 934 → 924 | 10 | 8,000 |
| [PHerc0814 Sep 25](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/segments/20250925204843-auto_grown_20250925204843950/mesh/intermediate/tifxyz_original/meta.json) | 2,964 → 2,945 | 19 | 15,220 |
| [PHerc0009B control](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0009B/segments/20250919130642-auto_grown_20250919060642061/mesh/intermediate/tifxyz_original/meta.json) | 1,534 → 1,534 | 0 | 0 |

An independent check labeled complete source quads with eight-neighbor connectivity, mapped each stock OBJ vertex to its source cell using the stride-scaled UV, and checked that every retained candidate face was supported. The candidate's vertex positions and UVs are exactly the ordered stock subsequence used by retained faces; all retained face indices were remapped consistently and no unused vertex remained. The PHerc0009B control OBJ was byte identical. On the Sep 29 segment, the default full-resolution export was also byte identical at 78,624 faces. The unchanged `batch_tifxyz2obj.sh` passed `--keep=1.5` through to the executable and produced the same OBJs as direct CLI use.

The candidate app source and regression tests were compiled on Windows against the [official VC3D ad0f864 Windows release](https://github.com/ScrollPrize/villa/releases/download/vc3d-archive-latest-461518074/VC3D-ad0f864-2026-11-28-win64.zip) (asset ID `804364826`, ZIP SHA-256 `0259ccb59ec0e2667c77699e4bdb9ca2f88e52b6fa45043473c302f9307eff1c`). The release record says it was packaged from the exact baseline commit above. Its stock CLI, importer, and renderer were used for the comparison. The two new focused tests passed. With a Windows shell shim, the broader test binary had the same eight existing check failures on untouched main and this branch, in exact-output and importer-statistic checks. The relevant app and test sources were compiled; this was not a complete project build. The merged [UV scale change #2516](https://github.com/ScrollPrize/villa/pull/2516) is included in both exporter builds.

After the [buffered OBJ writer](https://github.com/ScrollPrize/villa/pull/2625) landed, we repeated the comparison against upstream `cc0c5302` with the integrated patch at `0002bb4a`. The stock exporter, importer and renderer came from the [official c1a4e2c Windows release](https://api.github.com/repos/ScrollPrize/villa/releases/assets/805812852) (ZIP SHA-256 `79002a7342ddea6a4a4109cd740a8db8afe1373eaed2cae121e0a8f862c67943`). Their source files match the upstream baseline. All six coarse OBJs and both rendered TIFFs for the pictured crop matched the original comparison byte for byte. The two topology tests and the upstream multi-megabyte writer regression passed. The broader Windows mesh-tool test binary reported the same eight failed checks on stock and candidate.

For the CT image, crop both reimported TIFXYZ grids to rows `[561:662]` and columns `[1699:1800]`, preserving their scale metadata and updating the bounding box. With the public Zarr scan available locally, the native command for each crop is:

```sh
vc_render_tifxyz --volume /path/to/PHerc0814.zarr -g 0 --scale 1 \
  -s /path/to/cropped-reimport -n 1 --tif-output /path/to/rendered \
  --cache-gb 1 --timeout 2 --voxel-size 9.362 --voxel-unit micrometer
```

The displayed count uses nonzero pixels in the two rendered TIFFs. The figure and command identify the crop and renderer settings; this repository does not redistribute CT chunks or a complete Zarr bundle.

This filter applies to coarse command-line and batch OBJ exports without explicit `--inpaint`. It does not identify physical papyrus sheets or prevent a coarse triangle from spanning a hole within one connected source piece. It does not change the default full-resolution GUI OBJ export. The underlying component-count observation on the first segment was previously reported in [issue #2500](https://github.com/ScrollPrize/villa/issues/2500); this change addresses the OBJ face topology and demonstrates its effect after reimport and CT rendering.
