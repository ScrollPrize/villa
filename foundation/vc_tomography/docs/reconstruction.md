# Reconstructing a scan

A reconstruction needs three things:

1. the scans' raw frames and acquisition records;
2. a geometry calibration (`geometry.json`): where every frame of every scan sees the sample;
3. an intensity calibration: darks, flats and weight maps.

`vc_tomography_reconstruct` makes both calibrations on first use and keeps them in its cache directory, so for a
standard acquisition one command is enough. [Calibration and alignment](calibration.md) describes how to make and
check them yourself.

## Input layout

`vc_tomography_reconstruct` takes one folder, `PROJ`, that holds all scans of one acquisition.

**ESRF BM18 (BLISS).** `PROJ` holds one folder per scan. Each scan folder holds the dataset folder
`<name>_0001/` with the master file `<name>_0001.h5` and its frame files. The scans of one acquisition are found
by name: `<base>_HA`, `<base>_TA`, `<base>_TA2`, and so on. The `HA` scan, which has the rotation axis inside its
field of view, comes first. A column recorded under another sample name (for example `..._C_TA3` beside
`..._B_HA`, `..._B_TA`, `..._B_TA2`) joins the family it fits. A folder that holds one scan alone (a single helix, or one
tile of a mosaic) is reconstructed as a family of one. A fresh single-helix calibration uses the
[observable detector map](calibration.md#observable-detector-map) by default.

**Diamond I12 (NeXus NXtomo).** `PROJ` holds the `<n>.nxs` masters and their frame files, plus a file
`vc_tomography_acquisition.json` that supplies what the masters do not record:

```json
{"pixel_size_um": 7.91, "energy_kev": 53, "propagation_distance_m": null,
 "source_sample_distance_m": null, "fan_sense": -1, "height_stage": "ss1_y1"}
```

Only `pixel_size_um` is required. `source_sample_distance_m` lets the calibration measure the beam's divergence.
`height_stage` names the motor that sets the sample's height (default `<stage>_y1`), or a list of stacked motors
whose positions add up to it (`["ss1_y1", "ss1_y3"]` for PHerc0051.04.08, where each moved between two of the scans).
`propagation_distance_m` is needed for Paganin and the other phase filters.
`fan_sense` is the sign of the divergence relative to the recorded angle (`-1` at I12, `1` at BM18; default `1`).

### Reading the scans from a public S3 bucket

For repeated experiments, set `VC_TOMOGRAPHY_PROJECTION_CACHE` to a directory on local disk.
The [shared projection cache](projection_cache.md) saves versioned byte ranges across runs, including
compressed chunks. It replaces whole-file staging for HTTP/S3. The manifest records its activity under
`projection_cache`. The temporary storage rules below describe the default with this option unset.

`PROJ` may be a remote location instead of a folder: `s3://bucket/prefix`, the bucket's https address
(`https://bucket.s3.region.amazonaws.com/prefix`), or the address the bucket's browser page shows
(`https://bucket.s3.region.amazonaws.com/index.html#prefix/`). The layout below it is the one above. Nothing is
downloaded beforehand and nothing has to be mounted:

```bash
vc_tomography_reconstruct "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html#PHerc0306B/projections/20250510062844/" \
    --z 8000 8128 --uint8 --tag block
```

- The location must answer S3 listings (ListObjectsV2), and requests are anonymous: a public bucket. A plain web
  server is not enough. The Diamond I12 (NeXus) layout is read from disk only.
- Master files are read into memory. Frames are requested by byte ranges, only the rows that are needed; the
  calibrations and single slices (`--fractions`, `-n`) read this way and write no frame to disk.
- A range of slices (`--z`, `--heights`) comes back to the other rows of the same frames chunk after chunk. The
  tool plans the run first: a frame file whose rows the run reads again and again is fetched whole into the stream
  directory when it is first needed, and deleted when the last chunk that reads it is done. A file is on disk only
  while later chunks of the same run still read it, and the stream directory is empty when the run ends (also
  when it fails). The log says how many files will be held and how much disk they take at most; the run stops at
  the start if the disk has less.
- `--stream_dir DIR` sets the stream directory (default `OUT_ROOT/TAG/stream`). A run through a helix holds a few
  hundred GB at once (the files of every frame that sees the current chunk), so put it on a disk with room.
- Short ranges are read by byte ranges alone: a file is held only when reading it by ranges would cost more than
  fetching it, counting each request as a mebibyte of transfer.
- Compressed frames can also be read by byte range at the granularity of the stored compressed chunks.
- While a chunk waits for its frames the progress bar stands still (the first chunk of a run through a helix
  fetches the files of every frame that sees it: 14 minutes for PHerc0306B). A line every `--fetch_report SECONDS`
  (default 30; 0: none) then says what has arrived: `fetching: 152 of 4160 frame files whole, 86.3 GiB received,
  210 MB/s, 85.9 GiB held`. No such line is written while slices are being finished.
- The manifest's `remote` entry records the requests made, the bytes received and the most held at once.

### Reading the scans over SFTP

A location may also be `sftp://user@host/absolute/path` (the ESRF transfer host: `sftp://USER@dt.esrf.fr/data/visitor/...`).
It is read like a bucket: masters into memory, frames by byte ranges, nothing written but what a run through a helix
holds. The client is vc_reader's (the system's `ssh` program, one process per connection, up to 48); the host must
be among `~/.ssh/known_hosts`. A password is taken from the environment variable `VC_TOMOGRAPHY_SFTP_PASSWORD`
(else asked on the terminal); keys and the agent work as with `ssh`.

A request costs a round trip to the host whatever its size (120 ms to ESRF), so the readers ask for what they
will need together and ahead: the row windows of a file go down one connection at once, the connections are opened
in the background from the first request (six logins at a time), and the calibration and the slice pipeline announce
their coming reads (`RawReader::prefetch_rows`). The same announcing serves S3 and HTTP locations.

### A quick look at one scan

```bash
python -m vc_tomography.quick_slice MASTER --out DIR [--slice 0.5 ...] [--turns 2.5] [--filters TEXT]
```

calibrates one scan alone (a helical scan, or one tile of a mosaic) and writes full-resolution slices of it as TIFF
and PNG; `MASTER` is on disk or remote. It is a quick look with defaults of its own (below); for a finished
reconstruction of one scan, give its folder to `vc_tomography_reconstruct`, which treats it as it treats a pair. The scan may still be being recorded
([Calibration](calibration.md)). Of a remote scan only `--turns` turns of the helix around the first slice are read.
Quick slice caches geometry in `DIR/geometry.json` (or `DIR/quick_geometry.json` if the former is external)
and reduced darks and flats in `DIR/cal`. It checks the master, frame count, remote interval and calibration
options before reuse. `--share-detector-with MASTER` enables a shared cubic map for independent helices.
Sharpness weighting is `auto` as for a pair: the blur field is measured from the scan's raw flats at full
resolution, and a weak fit leaves weighting off. With a projection store's flats or reduced or binned frames it is
off (asked for explicitly there, it is refused). Rotational exposure correction defaults to `auto` in corrected
mode. It uses the recorded exposure fraction when available and leaves scans without it unchanged.
Measured views use a symmetric inverse box filter with second differences adjusted for each slice's
unwrapped angular spacings. The filter leaves a ray unchanged near either endpoint, across missing
measurements, when a tap has zero support, or when a step differs from nominal by 50% or more.
This is a local approximation for nearly uniform motion. It can amplify noise. Use `--set exposure_arc=0`
to disable it, for example when a downstream model already integrates over the exposure.
Quick slice uses the observable detector map for a single helix.
Use `--map-order 0` to disable the map or `--map-order 3` for a cubic fit. Quick slice measures row timing
automatically. Use `--row-time-us` to override it or `--row-time-us 0` to disable correction.
Measured on a tile of BM18's 1.7 um mosaic (81 400 frames of 1480 x 2528) from
ESRF: the first slice of a scan 5 min 22 s (calibration 240 s for 20 GB, darks and flats 61 s for 9 GB), every
further slice 7 to 9 s (0.85 GB); from a local copy the same calibration and slice take 9 s.

## Quick start

```bash
# five single slices spread over the scan's height
vc_tomography_reconstruct PROJ --tag first_look

# slices 900 to 1700 as an OME-Zarr volume, with an 8-bit copy and a 4-level pyramid
vc_tomography_reconstruct PROJ --z 900 1700 --uint8 --levels 4 --tag block

# the same with Paganin phase retrieval and an unsharp mask
vc_tomography_reconstruct PROJ --z 900 1700 --uint8 --levels 4 --tag block_paganin \
    --set "filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)"
```

The first run on an acquisition also runs both calibrations. On PHerc0343P (two scans of 48 000 frames each,
RTX 5090) the geometry calibration takes about 2 minutes 20 seconds with the frames in the page cache and 5 minutes
without.

## Outputs

Every run writes into `OUT_ROOT/TAG/`. `--out_root` defaults to `./vc_tomography_slices`, `--tag` to the current
time. An existing folder is an error unless `--overwrite` is given.

- `manifest.json`: every resolved parameter, the calibration files used, and per-slice timing.
- `config.json`: the run's options. `vc_tomography_reconstruct --config config.json` repeats the run; options on
  the command line override the file.

The calibration cache defaults to `OUT_ROOT/_calibration`. Pass the same `--cache_dir` to every run on one
acquisition so the calibrations are made once. A geometry calibration the cache holds is reused only for the same
scans read the same way (`--reduce`, `--bin`) with a matching row time when explicitly requested. Removing a manual
row time causes calibration to measure it again. An explicit `--set geometry=FILE` always takes precedence. A matching cache from
an earlier version is still reused. Use a fresh `--cache_dir` to recalibrate with the current defaults.
Runs at several resolutions should each have their own cache, or share a `--set geometry=FILE`. The scans' reduced darks and flats
are kept there too and shared by every step given the folder (see
[Reduced darks and flats](calibration.md#reduced-darks-and-flats)).

Values are linear attenuation in cm⁻¹.

## Choosing slices

There are two modes.

**Single slices** (written as TIFF files, one per slice). Positions are fractions of the reconstructable height,
from 0 (top) to 1 (bottom).

| Option | Meaning |
|---|---|
| `--fractions F ...` | the slices at these fractions |
| `-n N` | `N` slices evenly spaced over `--range` (default 5) |
| `--range R0 R1` | the part of the height `-n` covers (default `1/6 5/6`) |
| `--previews` | also write PNG previews and a contact sheet |

**A range of slices** (written in chunks; OME-Zarr by default).

| Option | Meaning |
|---|---|
| `--z Z0 Z1` | slices `Z0` to `Z1 − 1`, numbered from 0 at the top of the reconstructable height |
| `--heights H0 H1` | the same range given as detector view heights |
| `--chunk N` | slices reconstructed at once (default 32). A larger chunk is faster per slice, because every chunk also grids the context rows its filters need above and below it (43 each with Paganin, unsharp and two scans), and takes more GPU memory; lower it if GPU memory runs out. |
| `--format zarr\|tiff` | OME-Zarr (default) or one TIFF stack per output |
| `--levels N` | pyramid levels in the OME-Zarr (default 1) |
| `--zarr_chunks CZ CY CX` | OME-Zarr chunk shape (default 128³) |

Both modes take:

| Option | Meaning |
|---|---|
| `--roi X0 X1 Y0 Y1` | crop each slice. Pixels are identical to the same pixels of an uncropped run. |
| `--bbox X0 X1 Y0 Y1` | compute only this box; the rest of the slice is written as 0 at full size |
| `--uint8` | also write an 8-bit copy, mapped from the window `--u8_window LO HI` (default `-0.06 0.29` cm⁻¹) |
| `--uint8_only` | write only the 8-bit copy |
| `--device cuda\|cpu` | the compute device (default `cuda`) |

8-bit volumes are compressed losslessly with the vc-delta3d codec (`--u8_compression`, `--u8_delta3d_preset`).
Chunks that hold only fill values are not written.

### Masking with an existing volume

`--reference_volume ZARR` takes the mask of an existing masked uint8 volume of the same scan (a local path,
`http(s)://` or a public `s3://` location). The uint8 output is 0 wherever the reference is 0, and only the
pixels the mask keeps are computed, which makes a masked run much faster. `--reference_scale L` reads the mask
from pyramid level `L` instead of level 0 (an 8× level is 1/512 of the data). `--reference_cache DIR` keeps the
chunks read from a remote volume. The reference may have up to 2 % more or fewer slices than the
reconstruction (as when it was made with the recorded rather than the measured helical pitch); its slices are
then spread evenly over the reconstruction's.

## Reconstruction parameters

Parameters are set with `--set KEY=VALUE` (repeatable) on the command line, `params={...}` in Python, or the
`set` list of a config file. The defaults are the recommended settings; most runs change only `filters`.

### Method

`--set backprojector=SPEC`:

| Spec | Method |
|---|---|
| `fbp(interp=bspline3, oversample=2)` | filtered backprojection with an exact, pixel-driven backprojector (default). `interp`: `linear`, `cubic`, `lanczos3`, `bspline3`, `bspline5`. `oversample`: 1 to 8. |
| `sirt(num_iter=…, init=fbp\|gridrec\|constant, …)` | SIRT |
| `mlem(num_iter=…, init=…, …)` | MLEM |
| `gridrec(filter_name=…, filter_par=a:b)` | gridrec (Fourier gridding) |
| `ghbp` | the hierarchical backprojector of the ESRF reference workflow |

`fbp` and `ghbp` take a ramp window as `filter_name` (`ramlak` by default, `hann`, `hamming`, `parzen`,
`butterworth`, ...) with `filter_par=cutoff:order`. SIRT and MLEM work on a rebinned 2D model of each slice;
gridrec is scaled to match FBP. The CUDA gridrec is not bit-reproducible between runs; the CPU gridrec is.

### Projection filters

`--set filters=CHAIN` sets the filters applied to each projection before reconstruction, joined with `+`. The
default is no filter.

| Filter | Purpose |
|---|---|
| `paganin(delta_beta=…)` | Paganin phase retrieval |
| `unsharp(sigma=…, coeff=…)` | unsharp mask |
| `mtf_paganin(delta_beta=…, sigma=…)` | phase retrieval and detector deblurring in one filter (in place of `paganin + unsharp`); `target` and `gain`, or `nsr`, set the trade between sharpness and noise |
| `wiener(table=FILE)` | Wiener filter from a measured transfer and signal-to-noise table (`evaluation/wiener_table.py` makes the table) |
| `epr(delta_beta=…)` | eikonal phase retrieval: Paganin plus second-order terms, for strong phase effects |
| `butterworth(cutoff=…, order=…)` | low-pass in both detector directions |
| `gaussian`, `median` | smoothing, median filter |

Each filter runs before the logarithm (`stage=intensity`, default) or after it (`stage=log`). The reference
workflow's chain is `paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)`. A single filter parameter can be
changed with `--set paganin.delta_beta=500`.

### Other parameters

| Key | Default | Meaning |
|---|---|---|
| `geometry` | `geometry.json` in the cache | the geometry calibration file to use |
| `block_angles` | `500` | maximum angles gridded at once. Lower this to reduce temporary memory without dropping views. The reconstructor also limits the count by the number of detector rows and caps it at 128 during 3D motion calibration. |
| `row_time_us` | measured | the camera's signed row time. Changing it regenerates cached geometry. An explicit geometry file takes precedence |
| `sld` | none | correction for the scintillator's long-range glare, e.g. `fraction=0.43,length=170,outside=lit`, or `json=FILE` for a BM18 calibration file. The values must be measured for the detector (`evaluation/calibrate_sld.py`). |
| `beam_divergence` | `true` | FBP follows the beam's divergence within the slice, when the calibration knows the source distance |
| `sharpness_weighting` | `auto` | weight the recordings of a ray by the detector's local sharpness at high frequencies. Uses about 5.6 GB more GPU memory per 32-slice chunk; `off` disables it. The default of every scan type, one scan included. It is part of the filtered backprojection's balance, so `sirt`, `mlem` and the mosaic canvas, which take the rows as measured, do not apply it (the run says so). |
| `angle_interp` | `views` | `views`: every projection backprojected at its own measured angle. `nearest`: projections binned to one turn. |
| `z_interp` | `lanczos8` | interpolation between detector rows (`lanczos8`, `lanczos3`, `cubic`, `linear`) |
| `x_interp` | `sinc` | resampling of a scan at a fractional column offset (`sinc` is exact) |
| `exposure_arc` | `auto` | Deconvolve the recorded fraction of a rotation step per exposure, if known. Set a fraction explicitly or use `0` to disable. With `angle_subset=I/N` it can be up to `N` recorded steps, for the longer views of a [simulated faster scan](#simulating-a-faster-scan). Uses measured spacings in `views` mode and periodic filtering on a one-turn grid. Legacy reference mode keeps this off. |
| `luminosity_repartition` | `100` | match the brightness of neighbouring scans at their seam. Set to `0` to disable brightness matching |
| `quadratic_overlap` | `true` | correct column-dependent transmission differences in helical HA/TA and exposure-weighted mosaic overlaps |
| `motion_3d` | `true` | estimate residual geometry from the current HA/TA acquisition for measured-view FBP |
| `only_scan` | all scans | reconstruct one scan alone (`main`, `companion`, `companion2`, or `HA`, `TA`, `TA2`, ...) |
| `angle_subset` | all | `I/N`: the `I`-th of `N` interleaved subsets of the angles. `0/2` and `1/2` give two reconstructions with independent noise, for resolution measurements. |
| `noise_split` | none | add noise to the raw frames to make denoiser training pairs (below) |
| `mode` | `corrected` | `legacy_reference` reproduces the ESRF Night Rail / nabuxx workflow exactly, with all parameters fixed and values in its units (half of cm⁻¹) |

### Noise splitting

`noise_split=scale=S,seed=N,gain=G,floor=F` adds `S` times each raw sample's own noise to it. The noise's
standard deviation is `sqrt(G × (counts above the dark) + F)`, and the random numbers are fixed by the seed, the
file, the projection and the pixel, so they are the same in every run, chunk and device. Two runs with the same
seed and the scales `a` and `-1/a` have uncorrelated noise, and together use every projection (Pang et al. 2021).
The pairs train the denoiser in `networks/denoising/`.

- `G` and `F` belong to the detector and must be measured from a flat's variance against its level. Wrong
  values leave the two runs' noise partly correlated.
- `smooth=SHARE:SPACING[+SHARE:SPACING]` adds noise correlated over `SPACING` pixels, for a detector whose noise is
  not white. The total variance stays the one `G` and `F` give.
- `flats=N` also adds independent noise to each flat, which is the mean of `N` frames. Without it the two runs
  share the flats' noise, which shows as rings.

Not available for reduced or binned frames or in `legacy_reference` mode.

### Simulating a faster scan

`_core.simulate_fast_scan` (`vc_tomography/fast_scan.hpp`) makes the frames a faster scan would have recorded from
those of a slower one, to judge a scan plan or a reconstruction method. It writes raw detector counts below a new
folder with the source's layout, so the scan is reconstructed as a recording is, with `angle_subset=0/SPEED`.

```python
from vc_tomography import _core
scan = _core.open_scan(MASTER)
views = _core.fast_scan_views(scan, first, count, speed=4)          # the views angle_subset=0/4 reads
# the other scans of a mosaic: phase=_core.fast_scan_phase(anchor, anchor_first, anchor_count)
_core.simulate_fast_scan(scan, SCANS, OUT, dark, views, speed=4, exposure=0.25, duty=0.889,
                         gain=[4.6], floor=34, smooth=[(0.105, 2.43)], seed=1)
```

- `exposure` is the new exposure time over the recorded one, `duty` the recorded exposure time over the frame
  period. The frame rate stays the same.
- `speed * exposure` is the arc of a view in recorded exposures and must be a whole number. Above 1 the neighbouring
  frames are summed. Pass `exposure_arc = speed * exposure * duty` to the reconstruction. Fine detail far from the
  axis turns too far between two frames for a sum of them to blur it as a long exposure does (up to 0.3 cycles a frame the sum's response is
  within 0.02 of the long exposure's, above that within 0.08).
  `correction` takes the attenuation that a projector finds missing.
- `gain`, `floor` and `smooth` are the detector's noise, as in [noise splitting](#noise-splitting). Measure them on
  single raw flats. A wrong gain makes the scan too good or too bad.
- With `band=True`, `SCANS` is a folder that `fetch_band` wrote and only its rows are used.
- The flats are the source's: the noise that shorter flats would have is not added.

A reference made from the source's other frames shares noise with a scan whose views are sums of frames.
`_core.add_frame_noise` writes the reference's frames with the numbers that the simulation shares (same `seed`).
Subtract the covariance with what they add to the reference, over the returned `shared`, from any score.

## Notes by scan type

**BM18 single helix, helical pair or multi-column scan.** Calibration measures the camera's
[row time](calibration.md#row-time) from a storage-ring refill or from matching views a full turn
or half a turn apart within a helix. With multiple scans, the brightness of each scan after the
first is matched to its neighbour at the seam.

For a helical HA/TA pair, the reconstructor also fits a quadratic to the difference in
transmission across the overlap for each view and row. It excludes 10 columns at each end
from the fit and smooths the coefficients over the same 25 rows as the seam offset.
Both sharpness bands use the same fit. View weights and detector taper stay unchanged.
Overlaps narrower than 45 columns and rows with gaps in the fit keep the constant offset.
Use `--set quadratic_overlap=false` for constant matching alone. Setting
`--set luminosity_repartition=0` disables both steps for the pair. Single scans, grids,
families with more than two scans and legacy reference mode skip the quadratic fit.

**HA/TA motion calibration.** With measured-view FBP, the reconstructor checks each
slice for residual motion. It uses the unmerged HA and TA projections, the beam fan
and the existing calibration. No shared detector map or reference volume is required.
An initial fit uses the average asymmetry of small, dark features in bright material.
This assumes the features as a group have no preferred one-sided halo. Two crossings
of the overlap then constrain the local horizontal and vertical displacement of TA
relative to HA. The correction changes where FBP samples the data. The selected
filters and view weights stay the same. Each slice gets its own fit during
reconstruction, so an existing `geometry.json` can be reused without modification.

The fit supports equal-size detectors with TA on the left of HA in the merged
projection. It needs a continuous turn of overlapping angular windows, each with
128 views, 128 common columns and 32 detector rows of context on each side. Once the
crossings are measured, the reconstructor releases the overlap strips and applies
the ramp filter in place. Vertical interpolation uses three neighbouring filtered
rows on each side and reuses the weight buffers for temporary storage. The extra
rows still cost memory and reconstruction time, including for a cropped output.
The fit is skipped if you specify a shorter margin or the beam geometry is missing.
It is also disabled for split or binned angles, noise splits, band sampling and
other backprojectors. Single helices and mosaics keep their own geometry.
The high-level `Reconstruction` API identifies the pair from the acquisition.
Callers constructing `ReconConfig` directly must set `motion_3d` for an HA/TA pair.

For a single chunk, measured views stream through memory in angular blocks.
For a range of chunks, CUDA keeps raw detector rows that the next chunk can reuse.
On the motion path it advances that window in place when the next chunk fits.
For a few consecutive slices, fitting them in one chunk can therefore use less
host memory than processing them one at a time.

Use `--set motion_3d=false` to reproduce the previous HA/TA geometry. In Python use
`params={"motion_3d": False}`. The reconstructor's `info["motion_3d"]` reports eligibility.
For eligible runs the manifest records `motion_3d` in slice order for a range, or on each
entry for fraction outputs. `3d` includes the local displacement and `global` uses only
the fitted detector and view corrections. Other values describe why the original
geometry was retained. Both fits are checked on patches excluded from the fit.
The same statuses are available in `ChunkDebug::motion_3d` and in Python's
`SliceReconstructor.reconstruct(..., timing=True)` result.

**Diamond I12 grid of circular scans.** Make the geometry calibration first with the options in
[Calibration and alignment](calibration.md#diamond-i12-grid-of-circular-scans) and pass it with `--set geometry=FILE`. Use
`--set luminosity_repartition=0` when dense material (such as a case's base plate) crosses the seams. Where two
rows of scans cover a height, both contribute by their weights.

```bash
vc_tomography_reconstruct PROJ --heights 1200 1210 --format tiff --set geometry=geometry.json \
    --set luminosity_repartition=0 --set "filters=paganin(delta_beta=175)+unsharp(sigma=1.2,coeff=4)"
```

**BM18 mosaic.** A mosaic is reconstructed in one of two ways.

*Each tile alone.* `vc_tomography.mosaic.tile_reconstructor(master, cal, name)` reconstructs one tile from Python,
using a geometry calibration made for the tiles (see [Calibration and alignment](calibration.md#bm18-mosaic-tiles)).
A tile gives a disc around its own rotation axis. Its rows end inside the sample, so its slice carries a slow
shading, and neighbouring tiles differ in level where they overlap.

*All tiles as one slice (whole-canvas FBP).* Use `--mosaic NAME` to select the `NAME_T<ring>-<position>`
folders directly under the acquisition directory. The tool orders them by name, calibrates them jointly
and saves `geometry.json` in `--cache_dir`. Subsequent runs check the scans, frame sampling and row timing
before reusing the file. To supply an existing joint calibration, replace `--mosaic NAME` with
`--set geometry=FILE`. Both paths use each tile's calibrated position and height relative to the anchor.

```bash
vc_tomography_reconstruct RAW_DATA --mosaic mosaic_2.396um_PHerc_0608 --cache_dir CACHE/PHerc0608_mosaic --fractions 0.5 --tag canvas
vc_tomography_reconstruct RAW_DATA --set geometry=geometry.json --z 400 432 --chunk 4 --roi 3000 5000 3000 5000 \
    --projection_store projections.zarr --reduce 2 --keep_tiles --tag canvas_block
```

Every tile contributes to full-width projections in the same calibrated coordinates. By default, the canvas
uses ordinary projection weights for coarse structure and gives more weight to views with shorter exposure
travel for fine detail. The blend happens in the ramp-filtered detector rows before backprojection.

- Slices are numbered from 0 (`--fractions`, `-n`, `--z` and `--heights` all take these numbers) and are written
  as TIFF, `slice_<number>.tiff`, with `manifest.json`. `--roi` crops; `--uint8` adds an 8-bit copy.
- The canvas is the slice of the whole mosaic, with the first tile's rotation axis at its middle pixel. Pixels
  outside every tile's disc are 0.
- `--keep_tiles` keeps every tile's reconstructor between chunks. It avoids setting each tile up again and needs
  device memory for all of them at once: use it for reduced frames.
- Slices are reconstructed in batches of at most `max_chunk` (the tool: at most `--chunk`). The batch is sized to a
  host budget of min(16 GiB, MemAvailable / 3) (`VC_TOMOGRAPHY_MOSAIC_BATCH_BYTES` sets it in bytes) and, on a
  discrete GPU, half its free memory. A GPU that allocates from system RAM (integrated, e.g. GB10) takes its
  working set from the host budget.
- `--set tile_taper=N` sets the stored columns at either end of a tile's rows over which its weight falls to
  nothing. The default is 0 (off). Use `--set tile_taper=200` for a 200-column taper. This setting leaves the
  regional crossfade and reference taper unchanged. `--set tile_levels=false` disables the per-tile, per-slice level
  adjustment computed from rays that two tiles share and the overlap fit.
- For exposure-weighted mosaics without a reference, the canvas fits the remaining difference
  between aligned line integrals across each pair of tiles at each view. It applies the quadratic
  correction to both the ordinary and regional reconstructions. Where three or more tiles share
  a ray, each tile receives the mean correction from its supported pairs. The fit uses the
  same 10-column exclusion and 45-column minimum as HA/TA. Set `--set quadratic_overlap=false`
  to keep just the per-tile levels. Other mosaic modes use the per-tile levels alone.
  The manifest records the resolved `quadratic_overlap` setting.
- `filters`, `z_interp`, `x_interp` and `backprojector=fbp(...)` are taken as for any scan. The filters act on
  each tile's frames, before the rows are joined. Only `fbp` is available.
- Whole-canvas FBP sets each tile's `angle_interp` to `nearest`, including when the input requests `views`.
  Repeated turns contribute to one row per angular bin. The `tile_rebin` setting controls how the canvas
  combines those rows across tiles. Measured-angle and exposure-weighted mosaics retain odd view counts
  after angular subsetting or binning. Standalone FBP with `angle_interp=views` keeps the turns separate.
- The default is `--set tile_rebin=exposure` (Python `rebin_angles="exposure"`). Each region is centred
  on a tile axis and uses projections from all tiles on the measured-angle grid. For a feature at the
  centre of that region, let `L` be the predicted detector travel in pixels during one recorded exposure.
  Multiply each view's support by `0.01 + 0.99 / (1 + (L / 2)^4)` for the fine band. The transition from
  ordinary to travel-weighted projections runs from 0.04 to 0.10 cycles per reconstruction pixel.
  Regions crossfade over the inner 600 stored pixels at the edge of each coverage disc, capped at its radius.
  The ordinary FBP supplies the balance wherever the tapers sum to less than one.
- Exposure weighting requires a continuous-rotation gate for every tile and at least two tiles. Otherwise
  the default uses ordinary measured-angle FBP. The manifest records the resolved `exposure_weighted` flag
  and each tile's `exposure_gate_rad`. Sinogram debug arrays describe the ordinary full-field pass.
  The exposure mode caches aligned tile rows for reuse and limits the number of heights processed together
  on large canvases. A cropped reconstruction evaluates only the regions intersecting the crop.
- `--set tile_rebin=false` blends the tiles directly, using the weighted mean angle of each folded bin. Use `--set tile_rebin=true` to
  interpolate onto a common parallel-ray angle grid. The first tile sets the grid phase for each slice.
  With `beam_divergence` enabled and a calibrated fan, the canvas first interpolates each detector
  column to its parallel-ray direction using the single-tile FBP's small-fan model. It then places each measured row at its own angle and interpolates
  the weighted line integrals and weights at **fixed canvas column** before folding. Linear angular
  interpolation can attenuate fine detail when adjacent views are far apart. In Python pass
  `rebin_angles=True` to `mosaic.canvas_reconstruction`.
- Use `--set tile_rebin=lanczos3` for a single six-tap angular interpolation, or
  `--set tile_rebin=linear` for a single linear interpolation. Both keep the native Fourier
  detector shift. At a fixed canvas column they account for the fan-dependent detector offset
  and interpolate between the physical directions of the bracketing views. Lanczos weights
  use this fractional view index and fall back to linear at gaps or weak coverage.
  The Python values are `rebin_angles="lanczos3"` and `rebin_angles="linear"`.
- `--set tile_rebin=measured` (Python `rebin_angles="measured"`) keeps both halves of the
  turn through FBP. A geometry pass computes the mean measured direction of each view across
  tiles at the slice height. Same-side tiles align there. At each detector position the stronger side keeps
  its measurement. The weaker or missing side borrows from the mirrored detector position
  interpolated at the physical opposite direction. Each completed
  projection is filtered once and backprojected with its angular quadrature weight.
  Debug output includes all view angles, one filtered row per angle, and the fraction of
  supported rays requiring opposite-side coverage (`opposite_only_fraction`).
- `manifest.json` records the mode and the largest input row-centre angle offset from its output bin
  (`angle_spread_bins`). All modes reconstruct horizontal slices. The calibrated rotation-axis pitch
  shifts each tile's detector rows to the common sample origin at each view. The variation in ray
  height with depth within the sample and the relative tile rotations remain outside this model.
- [Joint calibration](calibration.md#bm18-mosaic-tiles) measures the tile positions. The canvas rejects a
  multi-tile calibration in which all displacements are zero.

In Python, call `vc_tomography.mosaic.canvas_reconstruction(projections, tile_family=name, cache_dir=cache)`
for automatic calibration or pass an existing calibration as the second positional argument. Both return an
object with `doable`, `size` and `reconstruct(h_lo, h_hi, roi=None)`. In C++, set `MosaicOptions::tile_family`
and `cache_dir` and pass empty geometry text to `vc_tomography::MosaicReconstruction`
(`include/vc_tomography/mosaic.hpp`). On the 19 tiles of PHercParis4 at a quarter (RTX 5090) the setup takes 18
seconds and a slice of 9005 × 9005 pixels 7 seconds.

*A reference for the rays no tile recorded.* A mosaic's tiles leave rays unrecorded wherever the sample is wider
than they reach; the canvas takes the nearest recorded value of the row for them, which shades the slice slowly
(most at the rim of a tile that borders unrecorded sample). When a scan of the whole sample on another detector
at a coarser pixel was recorded in the same session, it can stand in for those rays. Where it stands against the
mosaic is measured first, once per pair of scans (see
[Calibration and alignment](calibration.md#a-reference-scan-against-a-mosaic)):

```
vc_tomography_calibration reference mosaic.json reference.json --projections PROJ --z 3110 6220 9330 \
    --set "filters=paganin(delta_beta=1000)" --out mosaic_with_reference.json
vc_tomography_reconstruct PROJ --set geometry=mosaic_with_reference.json --set reference=reference.json \
    --set "filters=paganin(delta_beta=1000)" --z 6220 6221 --format tiff --tag with_reference
```

```python
from vc_tomography import mosaic
reference = dict(cal="reference.json")
mosaic.measure_reference(PROJ, "mosaic.json", reference, slices=[3110, 6220, 9330], out="mosaic_with_reference.json",
                         params={"filters": "paganin(delta_beta=1000)"})
rec = mosaic.canvas_reconstruction(PROJ, "mosaic_with_reference.json", params={"filters": "paganin(delta_beta=1000)"},
                                   reference=reference)
img = rec.reconstruct(6220, 6221)[0]
rec.relations      # per slice: air, gain, curve, residual, rays
rec.levels         # per slice: every tile's level, absolute
```

- The reference is read through its own geometry calibration (`vc_tomography_calibration geometry` on that scan
  alone) and its own pipeline, under the mosaic's parameters. Its rows are gathered on the canvas' rays and enter
  the canvas' weighted mean at a small share of a tile's weight (`share`, default 0.01): a tile's rays stay the
  tile's, and a ray no tile recorded is the reference's. The sinogram is as wide as the reference's field; the
  canvas and the slices' pixels are unchanged.
- What relates the two scans' values is solved per slice with the tiles' levels, over the rays a tile and the
  reference both recorded: tile + level = gain (h - air) + curve (h - air)², one gain and one curve for the pair,
  one level per tile; `air` is what the reference reads at the outer end of its rows, which must miss the sample.
  The levels are then absolute (air reads 0), not relative to the anchor. `curve=False` leaves a gain alone.
- This relation is one for all rays. Two materials whose attenuation changes differently between the two beams
  (measured on PHerc. 0608 between 76 and 99 keV: papyrus 1.17 to 1.20, its case 1.04 to 1.07) are not told
  apart by it; `relations[i]["residual"]` is what it leaves.
- Where it stands: `ax`, `ay` (where its rotation axis passes through the canvas, in the mosaic's pixels),
  `pixel_ratio` (its pixel over the mosaic's) and `height_um` (its heights against the mosaic's, in the stage's
  travel). They are taken from the `reference` entry of the mosaic's calibration, which
  `vc_tomography_calibration reference` writes; a value given in the `reference` dict takes its place. Without
  either they come from the records (the motors, the nominal pixel sizes, the two detectors' middle rows at one
  height), which do not measure them: `info()["reference"]["from"]` says which was used.
- A slice between two of the reference's heights takes both, each by its part. The slices that can be made are
  those of which the reference holds both heights (`doable`).
- Tool settings: `--set reference=FILE` (its geometry calibration), `reference_projections=DIR` (default: the
  mosaic's folder), `reference_scan=NAME`, `reference_taper=N` (columns at either end of its rows over which its
  weight falls to nothing, default 64).
- The reference's own fan is taken from its calibration, as a tile's is: the ray one of its columns records is
  read at that column's parallel-ray direction (`info()["reference"]["fan_per_column"]`).
- Frames at full resolution only (`reduce=0`, `bin=1`), kernels `measured` and `exposure`.

From C++: `MosaicOptions::reference` (`MosaicReference`), and for rows already in memory `CanvasConfig::reference`
with `MosaicCanvas::add_reference` (`include/vc_tomography/mosaic.hpp`). On PHerc. 0608 (four tiles at 2.396 µm,
a helix at 8.139 µm; GB10) a slice of 22 207 × 22 207 pixels takes 170 to 185 s, 9 s of them the reference's two
slices, and 47 GB.

## Reconstructing at reduced resolution

Frames stored as JPEG 2000 can be read at 1/2, 1/4 or 1/8 of the detector's resolution. Reduced reconstructions
read their frames from a projection store: a Zarr v3 copy of the frames, darks and flats at several resolutions.

**1. Download the frames into a store.** The downloader fetches the frames that a slab of the scan needs, plus
1.5 turns of context on either side (`--context-turns`).

```bash
vc_tomography_download_projections \
    --scans 2.4um_PHerc-Paris4_B_HA 2.4um_PHerc-Paris4_B_TA 2.4um_PHerc-Paris4_B_TA2 2.4um_PHerc-Paris4_C_TA3 \
    --slices 128 --center-mm -256.0385 --reduce 1 2 \
    --source-root RAW_DATA --output download --zarr projections.zarr
```

- `--scans` names scan folders under `--source-root`; `--tiles` with `--tile-folder` names mosaic tiles.
- `--slices` and `--center-mm` choose the slab, in full-resolution slices and recorded motor height.
- `--reduce` lists the levels to store: 1, 2 or 3 for a half, a quarter or an eighth. More than one level
  requires `--zarr`.
- `--remote NAME:PATH` reads files that are not local over SFTP from an rclone remote, fetching only the bytes the
  reduced decode needs. Needs paramiko (the `remote` extra: `uv sync --extra remote`).
- `--plan-only` prints the selection and its size without downloading. Running the same command again resumes.

`vc_tomography_projections_zarr STORE.zarr DIR [DIR ...]` builds a store from earlier downloads made without
`--zarr`.

**2. Calibrate and reconstruct from the store.** `PROJ` then needs only the masters (the downloader copies them
into `download/metadata/`).

```bash
vc_tomography_calibration geometry META/*/*_0001.h5 --out geometry.json \
    --reduce 2 --projections projections.zarr --row-time-us -6.46
vc_tomography_reconstruct META --projection_store projections.zarr --reduce 2 \
    --set geometry=geometry.json --z 500 532 --chunk 4 --uint8 --tag quarter
```

The slices have pixels 2^R times the stored size. Only heights covered by the stored frames can be
reconstructed. `mode=legacy_reference` and `sharpness_weighting=auto` are not available from a store.

## Reconstructing binned frames

`--bin B` reads every frame in bins of B × B stored pixels and uses each bin's mean, as a detector's mean binning
would, but at reconstruction time. It works on any stored frames: plain or JPEG 2000, local or remote, a single
scan or a mosaic (`vc_tomography_reconstruct --mosaic ... --bin B`).

```bash
vc_tomography_reconstruct PROJ --bin 2 --set geometry=geometry.json --z 1000 1032 --uint8 --tag bin2
```

- Any whole B works. Rows and columns beyond the last whole bin are left out (a 2368 × 4416 frame at B = 3
  reads as 789 × 1472).
- uint16 frames give the bin's mean rounded to the nearest count (halves up), as a detector does. Float frames
  are not rounded. Darks and flats are reduced at full resolution first, then binned the same way (unrounded).
- Binned pixel q sits at stored position B q + (B − 1) / 2. A geometry calibration in stored pixels is used as it
  is: positions take this offset, lengths are divided by B. The slices have pixels B times the stored size, and
  binned slice k covers the stored slices B k to B k + B − 1.
- The weight map and the apodisation are built on the binned grid, with their widths divided by B.
- `sharpness_weighting=auto` resolves to off, because the detector's blur field is measured in stored pixels. An
  explicit field is applied as given, in binned pixels.
- Not combined with `--reduce`, `noise_split` or `mode=legacy_reference`.
- The binning is done on the host as the frames are read, so every stored byte is still read and decoded. For
  JPEG 2000 frames, `--reduce` reads less.

The output's manifest records the bin under `provenance.frames.bin`. From Python: `HelicalRecon(..., bin=B)`; from C++:
`Reconstruction::Options::bin`, `TileOptions::bin` and `MosaicOptions::bin`; the reader alone:
`vc_tomography._core.RawReader(..., bin=B)`.

## Surface composites

`vc_tomography_composite` renders max and mean composites of layers along a tifxyz surface.

```bash
# from a reconstructed volume
vc_tomography_composite VOLUME.zarr SURFACE.tifxyz --layers 15 --start -4 --direction auto --xy_slices 8 --tag s

# straight from the projections, computing only the voxels the layers need
vc_tomography_composite --projections PROJ --cache_dir CAL SURFACE.tifxyz --z Z0 Z1 --layers 15 --start -4 \
    --set "filters=paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)" --tag s
```

Layer `k` lies at `direction × (start + k × step)` voxels along the surface normal; `--direction auto` steps
toward the denser side. Outputs: `max.tif` and `mean.tif` (float32) with 8-bit copies, `mask.png`,
`composite.json`, the individual layers, and `--xy_slices N` slices over the surface's z range. From the
projections, `--sweep paganin.delta_beta=250,500,1000` renders several filter settings in one pass (CUDA only).

## Python

```python
from vc_tomography.recon import HelicalRecon

r = HelicalRecon("PROJ", cache_dir="cache", device="cuda")
img = r.reconstruct_fractions([0.5])[0]                       # one slice, float32
r.set_params(filters="paganin(delta_beta=500)+unsharp(sigma=1.2,coeff=4)")   # keeps the calibration
vol = r.reconstruct_heights(h, h + 32)                        # 32 slices from view height h
```

`HelicalRecon` takes the same parameters as `--set` (`params={...}`) and the same `projection_store`, `reduce` and
`bin` options. `vc_tomography.band.BandComposite` computes surface composites from the projections.

`"PROJ"` may be a remote location (see [Reading the scans from a public S3 bucket](#reading-the-scans-from-a-public-s3-bucket)).
From Python every remote read is by byte ranges unless the reconstructor is told what will be asked of it:
`vc_tomography.set_stream_directory(DIR)`, then `SliceReconstructor.plan([(h_lo, h_hi), ...])` with the chunks in
the order they will be reconstructed. `vc_tomography.remote_counts()` reports the requests made and what is held.

## Limitations

- Slices are reconstructed one at a time in a parallel-beam model. Effects that move a ray out of its slice (beam
  divergence along the axis, tilt of the rotation axis toward the beam) are measured by the geometry calibration
  but not applied, except the mosaic canvas's shift of each view's rows by the pitch (see above). `manifest.json`
  lists them under `provenance.geometry.measured_not_applied`.
- A mosaic is reconstructed as one slice only by FBP, and written only as TIFF.
- Parameter sweeps run only on CUDA.
- Only xy slices are produced.
