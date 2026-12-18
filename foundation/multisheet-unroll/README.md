# Multi-sheet CT unrolling

Given a bounded CT crop, this command finds neighboring papyrus layers and exports a flattened coordinate map for each selected surface. Open an export in VC3D to inspect the two estimated faces against the scan. The solver combines local air/papyrus detection (CleanScan), numbering across overlapping tiles and as-rigid-as-possible (ARAP) flattening. It uses villa's shared volume reader, sampler and surface writer.

## Run on a public scan

From the repository root, use a Python 3.10+ environment, a C++17 compiler and the [native prerequisites for vc_reader](../../vc_reader/README.md#native-catalog). The package builds its four solver libraries at installation.

```sh
python -m pip install ./vc_reader ./foundation/multisheet-unroll
unroll-zarr-to-tifxyz --scroll PHerc0139 --box 6000,6896,3200,4352,3200,4352 --backend cpp_cpu --threads 8 --top-k 3 --out-dir ./pherc0139-example
```

This example reads level 0 of the public, masked, 113 keV scan of PHerc0139, acquisition `20250728140407` (9.362 µm per voxel). The six box coordinates are in native **Z, Y, X** order with exclusive upper bounds. The output coordinate TIFFs store **X, Y, Z** in the frame of the original volume. Choose a new output directory for each run. A local mirror can be supplied with `--zarr-url`. For a cropped NPZ, use `--vol-npz` with a uint8 array `V[Z,Y,X]`, its native `origine_xyz`, and the isotropic spacing in µm (`voxel_um` in the archive or `--voxel-um`). [Acquisition and data credits](https://scrollprize.org/data_browser/PHerc0139)

## Inspect the surfaces

Open a `*.tifxyz` directory in VC3D. A pixel of the coordinate map identifies a 3D point in the original CT. The export includes a coordinate mask, intensity renders of the two faces, and a cross-section for checking the fit. Black pixels on a face render can be missing samples. The accompanying validity mask distinguishes these from measured dark intensities. The filenames `surface_recto.tif` and `surface_verso.tif` refer to the lower and upper estimated faces in the local frame. Determining the writing side requires independent evidence.

![First PHerc0139 export, with flattened CT on both estimated faces and their positions on an oblique CT section](pherc0139-quickstart.png)

The green and blue curves in the lower-left panel mark the two fitted boundaries. The white cross is a sample at native XYZ (3792.2, 3786.9, 6443.4). On this crop the solver stitched 19 local surfaces and exported three (0.912, 0.872 and 0.751 mm²). Reopening the three coordinate maps yields 28,891 valid vertices in total.

The run summary and surface metadata record the generator version (`0.2.0+villa.1` for this integration). The summary reports the area summed over stitched surfaces and the areas of the exported meshes individually. Each mesh also records the 95th-percentile length distortion, the number of flipped triangles and the number of overlapping raster pixels. A crop can include a contact where two windings are indistinguishable. Inspect the native CT on both sides of the contact to decide whether the same physical sheet continues. The numbers assigned by the stitcher are local to the run.

## Tests and provenance

```sh
python -m unittest discover -s foundation/multisheet-unroll/tests -v
```

To check a completed example against its reference masks and native landmarks, run from the same directory:

```sh
PHERC0139_QUICKSTART_OUTPUT=./pherc0139-example python -m unittest discover -s foundation/multisheet-unroll/tests -p test_public_quickstart.py -v
```

The implementation originates in the MIT-licensed [standalone release](https://github.com/nathanvendrell-cpu/vesuvius-lasagna-unroll/tree/54627f4d9a5222dc45b033117fff6fea6376cf7f). The [public worked example](https://github.com/ScrollPrize/villa/discussions/2897) shows how the unrolled views relate to native CT. Original software © 2026 Nathan Vendrell. [MIT license](LICENSE)

The scan is credited to G. Angelotti, S. Parsons, S. Johnson and colleagues, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, with tomography at ESRF Grenoble. CT imagery derived from it is subject to the source data's [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). [Full data credit](https://scrollprize.org/data#how-to-cite)
