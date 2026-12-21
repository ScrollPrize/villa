# Calibration and alignment

Before a reconstruction can assign a raw pixel value to the line through the sample it measured, two things must
be known:

- **Geometry**: for every frame of every scan, where the detector pixels look into the sample. This includes the
  detector's distortion, each scan's rotation axis, height and position, and the time at which each detector row
  was exposed.
- **Intensity**: the dark and flat images that convert raw counts to transmission, and the weights that blend
  overlapping scans.

Both are measured from the scans' own frames. A helix can supply the camera's [row time](#row-time)
from overlapping views even when the scan contains no ring refill.

`vc_tomography_reconstruct` runs both steps on first use and caches the results. Run them yourself with
`vc_tomography_calibration` to inspect the results, to reuse one geometry for several reconstructions, or when the
acquisition needs options that the automatic run does not set.

The order is fixed: geometry first, then intensity, because the intensity step lays out the merged frame from the
geometry.

```bash
vc_tomography_calibration geometry  HA.h5 TA.h5 --out CAL/geometry.json
vc_tomography_calibration intensity HA.h5 TA.h5 --geometry CAL/geometry.json --out CAL
vc_tomography_reconstruct PROJ --cache_dir CAL --z 0 64 --tag test
```

Scans are given as master files (or scan directories, for `intensity`). The scan with the rotation axis inside
its field of view comes first; the other scans follow in the order they lie across the beam.

## Geometry calibration

`vc_tomography_calibration geometry` writes one JSON file, `geometry.json`.

### What it measures

All parameters are solved together in one least-squares problem (Ceres, with a robust Huber loss):

- **Detector map**: a polynomial displacement of detector pixels. A single helix defaults to the
  [observable detector map](#observable-detector-map). Helical pairs and mosaics default to a cubic map.
  `--order 0` disables distortion correction.
- **Per scan**: the rotation axis column, its slope along the vertical travel, the axial scale (the actual helical
  pitch relative to the recorded one), and the scan's position and height relative to the first scan (the anchor).
- **Per scan, after the main solve**: the small tilt of the sample between scans (tens to hundreds of
  microradians). The reconstruction applies the part of it about the beam direction.
- **Detector roll**: the rotation of the detector about the beam.
- **Rotation stage wobble**: the sample's height once per turn and the axis column twice per turn, shared by all
  scans on the stage.
- **Row time**: the time between the exposure of consecutive detector rows (rolling shutter).
- **Beam divergence**: the angle between rays at neighbouring columns, when the record gives the source distance.

### How it measures

1. **Layout.** From the acquisition record and a few frames: frames per turn, which stretches of frames are on
   disk, the direction of the rows relative to the vertical stage, a coarse axis column per scan, and the rows
   that hold the sample mount (which are excluded).
2. **Row time.** Fit the intensity dips of a storage-ring refill when available. Otherwise measure
   timing from the comparisons in the next step before solving the geometry.
3. **Comparisons.** Blocks of frames that record the same lines through the sample on different parts of the
   detector are registered against each other to a fraction of a pixel. These are: opposite views (half a turn
   apart) within the rest turns and the helix, the helix against itself one turn later, rest turns against the
   helix, and one scan against its neighbour at the same angle where their columns overlap. Blocks are at most
   512 columns wide and are cut into patches of 128 × 128 pixels (`--patch`).
4. **Solve.** Every patch match gives two rays that should coincide. The solver finds the parameters that bring
   them together. What the model cannot explain stays in the residuals.
5. **Report.** Residuals per scan and per kind of comparison, and diagnostics (below).

Registration runs on CUDA when a GPU is present (`--device cpu|cuda|auto`).

### What it needs from the acquisition

- At least one scan with the rotation axis inside its field of view.
- Either a helix whose travel per turn is less than the detector height, or circular scans at several heights
  (a grid). Rest turns before and after the helix are used if they are on disk but are not required.
- For the row time: a usable ring refill, overlapping views within a helix, a grid read from the middle row outward
  (`--rows-from-middle`), or the value given with `--row-time-us`.

A BLISS record can end one exposure short of its frames: every frame has its trigger, and the angle and height
latched during the exposure are one value fewer (seen in PHerc0306B's `HA` helix, 181 999 values for 182 000
frames). The last frame of that stretch then has no recorded angle or height and is left out, by the scan reader
and the calibration alike; the scans of the acquisition may so differ by one projection. Any other difference
between the number of recorded values and the number of frames is an error.

A scan that is still being recorded can be read. Until an entry of a BLISS master ends, the master holds the
entry's latched values so far (angles, heights, times: lists that grow) and no frame dataset. What is read:

- every entry that has ended, as usual (a scan whose last flats are not there yet has one flat series);
- of projections being recorded, the frames of the detector's whole files that the record already describes: the
  files `scanNNNN/<prefix>XXXX.h5` of the entry's number, counted from 0 without a gap and without the last one
  (it may be the one being written), a fixed number of frames in each as the finished entries show, and no more
  frames than the shortest of the entry's lists;
- darks and flats being recorded are left out until their entry ends.

`Scan::being_recorded` (Python `being_recorded`) says so, and the reconstruction's log names such a scan. Each
opening reads what is there then. A geometry calibration made on a scan in progress places the frames it saw, and
a reconstruction uses the frames the calibration placed: after the scan has grown, give another `--cache_dir` (or
remove its `geometry.json`) to use the new frames.

The scans may be given as remote locations (a public S3 bucket; see
[Reconstructing a scan](reconstruction.md#reading-the-scans-from-a-public-s3-bucket)). Calibrations then
request the rows they compare by byte ranges. Enable the [shared projection cache](projection_cache.md)
to reuse those bytes in subsequent calibrations and reconstructions. Reduced darks and flats remain in
the calibration directory selected by `--cache_dir`.

### Commands by scan type

#### Single helix

```bash
vc_tomography_calibration geometry HA.h5 --out geometry.json
```

The [row time](#row-time) is measured automatically. The default fit uses the helix and any stationary
end turns recorded in the same scan. It needs no other master. The log and `solution.map_rank` give
the number of distortion modes fitted.
An explicit `--order 3` selects the previous cubic fit. `--radial-map` and `--share-detector-with`
keep their usual meanings.

For calibration confined to one acquisition, supply only its master and leave detector
sharing and external reference registration disabled. An opposing view in a helix samples
a different detector row at the same object height. Use both measured poses and row times
when matching these views. Retain the reported rank and uncertainty diagnostics.

The command above does not reserve test exposures. For an independent prediction check,
make the split before fitting, including any frames used for initialization or interpolation.
See [predicting unseen exposures](projector.md#reconstruct-refine-and-predict-unseen-exposures)
and [column-dependent phase](projector.md#varying-the-phase-across-one-detector).
Evaluate independently acquired surface models only after freezing the scan-derived geometry.

#### BM18 helical pair

```bash
vc_tomography_calibration geometry HA.h5 TA.h5 --out geometry.json
```

On PHerc0343P (two scans of 48 000 frames, RTX 5090) this takes 2 minutes 20 seconds with the frames in the page
cache and 5 minutes without, and solves 33 unknowns from 9858 patches.

#### BM18 multi-column scan

```bash
vc_tomography_calibration geometry HA.h5 TA.h5 TA2.h5 TA3.h5 --out geometry.json --row-time-us -6.46
```

Each scan is compared with its neighbours across the columns they share. A scan whose rotation axis lies outside
its field is first placed coarsely against its neighbour. When the overlaps are narrow, some terms of the
detector map cannot be told apart from the scans' axis columns and heights. Such terms (correlation above 0.95
with another unknown) are held at zero and listed in `solution.undetermined`.

#### Diamond I12 grid of circular scans

```bash
vc_tomography_calibration geometry r1c1.nxs r1c2.nxs r1c3.nxs r2c1.nxs r2c2.nxs r2c3.nxs \
    --out geometry.json --rows-from-middle --radial-map
```

- `--rows-from-middle`: the PCO.edge camera reads its two halves at once, from the middle row outward. With this
  option the row time is measured from the overlaps between scans at different heights.
- `--radial-map`: the scans overlap only along the frame edges, which cannot separate every polynomial term of
  the detector map. This option fits the map as a single radial lens distortion instead (one unknown).
- A circular scan does not travel along the axis, so its axial scale and axis slope are held fixed.
- Only the rows lit by the beam (above 0.12 of the brightest row's mean flat) are used.
- Scans above each other that share too few lit rows for blocks of 256 rows (PHerc0051.04.08: 262 rows, 11 mm
  apart) are compared in blocks of 128 rows, one at each end of the shared rows.
- A single column of scans (all at one place across the beam): the axis is near one edge, so opposite views cover
  only the columns near it, and comparisons between heights use the same columns in both scans. Nothing then
  measures how the rows bend across the rest of the detector, and a map fitted with `--radial-map` or `--order N`
  extrapolates those terms (on PHerc0051.04.08 to 18 px, which the reconstruction refuses). Use `--order 0` there.

#### BM18 mosaic tiles

```bash
vc_tomography_calibration geometry T0-01.h5 T1-01.h5 T1-02.h5 --out geometry.json
```

The first file is the reference tile: its rotation axis is the origin of the tiles' places. For a mosaic the step
has two parts.

1. **Each tile from its own views.** Opposite views about the tile's own rotation axis give its axis column, axis
   slope, axial scale and wobble, as for a scan alone.
2. **The tiles against each other.**
   - *Starting places.* The record's motors (`sample_u`, `sample_v`) give each tile's place to a few tens of
     pixels. How the motors' plane lies in the model's is not in the record, so a few blocks between the reference
     tile and its neighbours are measured under each of the eight orientations, and the one whose blocks register
     is taken. It is an error if none stands out.
   - *Comparisons.* Every pair of neighbouring tiles (tiles whose reconstructed discs overlap) is compared in
     projections: at equal angle, where both detectors record the same rays, and half a turn apart, mirrored.
   - *Three solves.* (1) All unknowns from all comparisons. (2) Each tile's own parameters again from its own
     views only, with the places, roll and map of (1) held: in (1) the comparisons between tiles outnumber a
     tile's own views and pull its axis column. (3) The places, heights, roll and map again from all comparisons,
     with the tiles' own parameters held and one more unknown per tile: the scale of its image across the beam
     against the reference tile (`column_scale`).

The file then holds every tile's place (`parameters.scans[k].d`), height and `column_scale` against the reference
tile, and a `tiles` entry with the number of neighbouring pairs, the orientation taken and its scores. Both ways of
reconstructing a mosaic read this file (see [Reconstructing a scan](reconstruction.md#notes-by-scan-type)).

- **Detector map.** Both joint solves fit one full cubic detector map across the tiles by default.
  As with HA/TA pairs, the solver holds poorly constrained terms at their starting values when their
  absolute correlation with another unknown exceeds 0.95. The middle solve holds the entire map fixed.
  Use `--radial-map` to fit only the four independent radial terms or `--order 0` to disable the map.
  Reconstruction uses the map in the supplied geometry file. Recalibrate to change an existing map.
- **Row time.** No refill is needed if the value is given. −3.5 µs per stored row is the value measured for the
  PHercParis4 mosaic's camera configuration.
- **Pitch.** The tilt of the rotation axis towards the beam is measured from the tiles at equal angle and stored in
  `parameters.pitch` (radians). Reconstruction shifts each view's detector row to the depth of the common
  sample origin. Rays still have a depth-dependent height within the specimen.
- **Not solved.** The tiles' rotations against each other, and the beam's divergence.

With `--radial-map` on the 19 tiles of PHercParis4 at a quarter from a projection store (`--reduce 2 --projections projections.zarr`,
RTX 5090) the step takes 4 minutes 42 seconds: 19 098 patches of the tiles' own views, 96 437 patches between 42
pairs of neighbours, 82 unknowns. The tiles lie up to 42 stored pixels from the motors' places.

From Python the parts are `geometry.places_from_motors`, `geometry.neighbours`, `geometry.plan_tiles`,
`geometry.measure_tiles` and `geometry.solve_tiles`. Call `geometry.solve_tiles` without a map argument for
the cubic fit. Passing `radial_map=True` fits the four radial terms. Passing `radial_map=False` to this
low-level function keeps the supplied map fixed.

#### A reference scan against a mosaic

A scan of the whole sample on another detector at a coarser pixel can complete a mosaic's unrecorded rays (see
[Reconstructing a scan](reconstruction.md#notes-by-scan-type)). Its own geometry calibration is made from it alone
(`vc_tomography_calibration geometry <reference.h5> --out reference.json`). Where it stands against the mosaic is
not in either file, and the records do not hold it: the motors give its place to tens of the mosaic's pixels, the
pixel sizes are nominal, and nothing says which height one detector's rows see against the other's. It is
measured:

```
vc_tomography_calibration reference mosaic.json reference.json --projections DIR --z 3110 6220 9330 \
    --set "filters=paganin(delta_beta=1000)" --out mosaic_with_reference.json
```

- **What is measured.** The reference's place on the mosaic's canvas (`ax`, `ay`: where its rotation axis passes,
  in the mosaic's pixels), its pixel over the mosaic's (`pixel_ratio`) and its heights against the mosaic's
  (`height_um`), at each of the mosaic's slices given with `--z`.
- **Heights.** A scan's slices count the rows its sample travels, and its calibration's `axial_scale` says how
  many of those a row of the record is. A slice is therefore pixel / (1 + `axial_scale`) of the stage's travel, and
  z = (slice + row origin) × that is a height of the stage the two scans share up to where their detectors stand:
  z of the reference = z of the mosaic + `height_um`. The mosaic's `axial_scale` is its anchor's.
- **How.** The tiles' rows of the slice and the reference's rows are brought onto the canvas' rays as the
  reconstruction does. Over the rays a tile and the reference both recorded, the reconstruction relates the two
  scans' values by a gain and a curve for the pair and a level per tile; what that leaves (the relation's
  residual) is least where the reference stands right.
  - *Height.* The reference's whole slices either side of where the records put it (`--rows`, default 24 of its
    rows) are compared one by one, and the height is the minimum of a parabola through the squared residual at the
    lowest and its two neighbours. The search moves on if the lowest is at an end.
  - *Place and pixel ratio.* Gauss-Newton steps at that height: a ray's residual changes with the place by the
    slope of the reference's rows along the columns. A step is kept when the residual falls and halved when not,
    until it moves less than 0.01 px. `--no-ratio` leaves the pixel ratio as the records have it.
  - The two are repeated until the height stays within 0.05 of the reference's rows.
- **Where it starts.** From `--place AX AY` and `--height UM` if given, else from a `reference` entry the mosaic's
  file already has, else from the records. The place may move `--slack` pixels (default 200) from there.
- **The output file.** The mosaic's calibration, unchanged, with a `reference` entry: the scan it is of, the mean
  over the slices of `ax`, `ay`, `pixel_ratio` and `height_um`, and under `slices` each slice's values, residual
  before and after, relation and whether it settled. Nothing is written if a slice did not settle. A mosaic
  opened on this file with that reference takes it from where it was measured.
- **Settings.** `--set` takes the mosaic's settings and the reconstruction's parameters as `vc_tomography_reconstruct`
  does. Measure with the projection filters the slices will be made with: the rows compared are the filtered ones.
- **Checking it.** The slices should agree. On PHerc. 0608 three slices 7.5 mm apart, each started from the
  records, give the place within 1.0 px, the pixel ratio within 0.00011 (3.39673, the records' 3.39691) and the
  height within 0.45 µm (2300.05 µm); the records' place is 21 px and their height 7.8 µm (one row of the
  reference) from that, and the residual falls from 0.0078–0.0088 at the records' place to 0.0056–0.0061. A
  residual that falls little from the starting place, or slices that disagree by more than a row of the
  reference, mean the sample gives the two scans too little in common at that height.

On PHerc. 0608 (four tiles at 2.396 µm, a helix at 8.139 µm, GB10) a slice whose frames are local takes 3.5
minutes, 1.5 of them reading the tiles' frames, and up to 68 GB. From Python:
`vc_tomography.mosaic.measure_reference`; from C++: `MosaicReconstruction::measure_reference` and
`calibration_with_reference` (`include/vc_tomography/mosaic.hpp`).

### Sharing a detector map between independent helices

For two full-resolution BLISS helices acquired with the same camera, optics, ROI, readout and timing,
choose scans with the rotation axis at different detector columns. Each needs opposite views.
Timing is measured from the primary scan before fitting the shared map.

```bash
vc_tomography_calibration geometry primary.h5 --share-detector-with other.h5 --out geometry.json
```

The two scans may have different views per turn. Each contributes only internal patch comparisons.
The initial fit shares the map, roll and stage harmonics. The final fit keeps the map fixed and estimates
the primary's motion and roll from its own views. Only the primary enters the reconstruction. Repeat
with the masters exchanged for the other scan. Inspect `shared_detector.undetermined`, the opposite
and full-turn residuals, and the image-derived row time before transferring the calibration.
The per-scan `full_turn` report estimates the signed row time from the median angular residual
in frames divided by each patch's signed timing separation in rows, subtracted from the model time.
It needs at least eight same-scan turn matches spanning at least 16 timing rows each on the calibration
grid. For split readout the separation uses distances from the middle. A discrepancy of 0.1 frame or
more at the median absolute separation logs a warning. When the same patches supplied the timing,
this report checks consistency only. The opposite views provide a separate check.

The Python equivalent is `geometry.calibrate_geometry([primary], share_detector_with=other)`.

On partial mirrors, expose only detector files with verified complete byte coverage. A sparse placeholder
can exist at the expected size and return zeros. Use a range-aware source or a separate directory with
the master and links to complete files in the original relative layout.

### Options

| Option | Meaning |
|---|---|
| `--out FILE` | output file (required) |
| `--row-time-us US` | override automatic timing with signed microseconds per stored row. `0` disables the rolling shutter correction. |
| `--rows-from-middle` | the camera reads both halves at once from the middle row |
| `--order N` | explicit polynomial order (0 disables the map, 3 selects the cubic fit) |
| `--radial-map` | fit four independent radial terms for mosaics or one radial coefficient for other acquisitions |
| `--share-detector-with MASTER` | estimate a polynomial map of order ≥ 2 with an independent full-resolution scan |
| `--patch N` | patch size in stored pixels (default 128) |
| `--reduce 1\|2` | measure on frames at 1/2 or 1/4 resolution |
| `--bin B` | measure on frames read in bins of B × B stored pixels (their mean); not with `--reduce` |
| `--projections STORE.zarr` | read the frames, darks and flats from a projection store |
| `--cache_dir DIR` | read each scan's darks and flats through the cache of reduced darks and flats in `DIR` (see [Reduced darks and flats](#reduced-darks-and-flats)) |
| `--threads N`, `--device cpu\|cuda\|auto` | compute resources |

### Row time

The detectors used read their rows one after another, so each row of a frame is exposed at a slightly different
rotation angle. Ignored, this rotates each frame slightly from its first row to its last: on the Paris4 mosaic,
by 0.9 to 1.6 px at the edge of a tile's field.

Calibration uses a ring refill when its intensity dips identify the delay. Otherwise, for a helical scan,
the same ray appears at different rows one turn apart. The recorded angle difference, corrected for the
beam fan, tells how far the two exposures fall from a full turn. Calibration converts that difference to
frames and divides by the signed row separation. It uses the median correction across patches. When a
full turn leaves too little overlap or the estimate fails the checks below, the same calculation uses
mirrored views half a turn apart. Only matches within the same moving stretch contribute.

Each estimate needs at least eight matches separated by at least 16 rows on the calibration grid.
Both the absolute delay and the robust patch spread (1.4826 times the median absolute deviation) must
fit within one frame period across the detector. Calibration stops if neither set gives a usable value.
Trajectory and registration errors can bias the estimate. The spread describes variation among
matches that can share frames. The uncertainty of the median may differ.
See `row_time.measured` for the source, patch count, spread and delay.

For a separate check that uses only periodic beam fluctuations, supply log levels
in unobstructed bands of **one scan** to `calibration::fit_beam_phase` in
`vc_tomography/calibration/refill.hpp` or its Python binding. Take consecutive
frames, keep all bands at the same columns, and use the pulse interval from
this recording. The centres are zero-based indices on the original stored
detector. For split readout, keep each band within one half.

```python
from vc_tomography.geometry import fit_beam_phase

clock = fit_beam_phase(log_levels, band_centres, n_rows, period_s, raster_s,
                       rows_from_middle=False)
if clock["usable"]:
    fixed_row_time = clock["delay_s"] / period_s  # frames per row for the projector
```

The fit removes a linear trend by centring first differences and measures
phase at up to 64 harmonics strictly below Nyquist. Each harmonic has its
own unknown complex amplitude. The common time slope maximizes coherent
power within one frame of readout. The full series and both halves must all
peak inside that interval, explain at least half the spectral power across
bands, and have mean harmonic power at least three times the white noise
level estimated from total variation energy. Band centres must span at least
half the readout and the two delays must agree to 0.05 frame across it.
These are screening heuristics. Check sensitivity to the pulse interval,
partial illumination and aliasing. Agreement across halves cannot exclude
common bias. This opt-in estimator leaves the default calibration unchanged.

The sign gives the reading direction. Values are per stored row even with `--reduce` or `--bin`.
To override the measurement, use `--row-time-us US` or `--set row_time_us=US` on the reconstruction command.
Joint calibration compares stretches acquired in the same rotation direction with a common frame period.
Their median periods must agree within 0.1%. Split readout (`--rows-from-middle`) uses a refill or
comparisons between scans at different heights.

### Reduced resolution

With `--reduce 1` or `--reduce 2` the step reads frames at a half or a quarter of the detector's resolution: from
the JPEG 2000 files' own lower resolutions or from a projection store. The result is still written in stored
(full-resolution) pixels. With JPEG 2000, the dark and flat use the projection codestream's wavelet,
reversible 5/3 or irreversible 9/7. Each detector dimension rounds up at the reduced resolution.
The patches cover the same area of the detector, so they contain fewer pixels.

With `--bin B` the step reads any stored frames in bins of B × B pixels, each the bin's mean, with the darks and
flats binned the same way. Binned pixel q sits at stored position B q + (B − 1) / 2. The result is written in stored
pixels, taking that offset into account.

A reduced calibration is consistent between scans but carries a small common offset. On seven Paris4 tiles,
compared with a full-resolution calibration:

| | Axis column | Axial scale | Run time |
|---|---|---|---|
| 1/2 | 0.07 to 0.09 px lower | 2 to 18 ppm lower | 2 min 24 s (full resolution: 4 min 18 s) |
| 1/4 | 0.21 to 0.24 px lower | 190 to 230 ppm lower | 59 s for all 19 tiles from a store |

The tiles relative to each other agree with the full-resolution result to 0.006 px (1/2) and 0.012 px (1/4).
The step does not run at 1/8: the overlap strips become too narrow.

### The output file

`geometry.json` contains:

| Key | Content |
|---|---|
| `scans` | the master files the calibration was made from. The reconstruction refuses a calibration of other scans. |
| `scan_identities` | sample name and acquisition start time for verifying a relocated master with the same filename. Older files use the original master to verify a move. |
| `layout` | detector size, frames per turn, pixel size, fan, lit rows, and per scan its stretches, coarse axis and place |
| `row_time` | seconds per row and how it was found |
| `map` | the detector map's polynomial coefficients |
| `parameters` | every solved parameter, by name |
| `solution` | how the solve ended, residuals per kind of comparison, held (`undetermined`) and strongly correlated unknowns |
| `report` | per scan: what is left of its opposite views (mean, once and twice per turn) and the row time those views imply; spread of axis, slope and axial scale over the scans; per pair of scans: residuals in frames, rows and columns |
| `comparisons` | number of blocks, patch size, accepted patches per kind |
| `reference` | only after `vc_tomography_calibration reference`: where a scan of the whole sample at a coarser pixel stands against this mosaic |

### Checking a calibration

- Residuals in `solution` and `report` should be a small fraction of a pixel. On PHerc0343P the rows between the
  two scans are left at 0.088 px rms.
- Reconstruct each scan alone (`--set only_scan=HA`, `--set only_scan=TA`, ...) and register the volumes against
  each other. On PHerc0343P the second scan lies 0.08 to 0.10 px (median) from the first.
- Compare the seams of a merged volume.

### Python

```python
from vc_tomography import geometry
cal = geometry.calibrate_geometry([ha_h5, ta_h5])
geometry.save(cal, "geometry.json")
```

The stages are also available one by one (`_core.CalibrationSession`, `_core.geometry_read_acquisition`,
`geometry.measure_comparisons`, `geometry.solve_geometry`, `geometry.report`), and `solve_geometry` can hold or
free unknowns by name (`held=`, `freed=`).

### Observable detector map

With one helical scan, `geometry.calibrate_geometry([master])` and new automatic reconstruction
calibrations select this model by default. Pass `order=3` for the previous cubic fit or `order=0`
to disable the map. Other acquisition types and shared-detector fits retain their defaults.

For the low-level joint solve, pass `observable_map=True` with nominal axis columns in the
acquisition. Supply the estimated row timing in the acquisition or the starting geometry, and
leave the starting map empty. This option constructs and frees the detector map itself.

```python
solution = geometry.solve_geometry(acquisition, comparisons, start=start,
                                   observable_map=True, tilts_after=True)
print(solution["map_rank"], solution["map_spectrum"], solution["map_perturbation"])
```

The low-level C++ equivalent is `GeometryOptions::observable_map`, off by default. This mode excludes
lens patches, moved-stage mosaics, other map constraints and individually held or freed map
terms. The ordinary detector polynomial in the result can be used for reconstruction.

The model ties the three coefficients of horizontal decentering and permits the vertical scale
to vary cubically across the detector. At the initial geometry the solver removes the free motion
columns from the map Jacobian by orthogonal projection. It compares two designs, one using the
nominal second column of each match from symmetry or the scan displacement, the other using
the measured column. Singular values of the nominal design above the spectral norm of the
difference and the numerical rank tolerance give the retained dimension. The same subspace
is used during the optional tilt solve. Among maps with identical retained coordinates, the
solver chooses the one with minimum integrated squared second derivatives across the detector.

The perturbation measures sensitivity to column registration and the nominal axes. It is not
a statistical error bar. Limited overlap can allow different maps to predict the observed
rays equally well. Even an invertible map can be inaccurate outside that overlap. Check held-out
positions, especially the outermost mirrored columns and any independently measured seam.

## Intensity calibration

```bash
vc_tomography_calibration intensity HA TA [TA2 ...] --geometry geometry.json --out CAL
```

BLISS scans use synchronous current samples for stationary frames and interpolate the N.2 monitor at
N.1 trigger epochs for fly scans. Frames without usable timestamps fall back to the reference conversion's
wall-clock estimate. `bliss.open_scan(path, monitor_epochs=False)` and `mode=legacy_reference` select that
estimate for every frame. For a late-flat comparison, pass the result of
`calibration.reduce_darks_flats(scan, last_flats=100)` as `reduced` to `mosaic.tile_reconstructor`.
This uses the last 100 frames of each series and leaves the standard all-frame cache intact.

For a monitor with a measured reporting delay, use `calibration.align_monitor_current` on the
complete, uniformly sampled current trace for **one continuous fly scan** before selecting sparse
views. The C++ function of the same name is in `vc_tomography/calibration/intensity.hpp`.
Choose the delay and averaging radius on separate calibration data or training exposures.
A positive delay uses later readings to estimate the current at the exposure. The function
averages over `2 * radius + 1` frames, then shifts the result, extending endpoints at each step.
It leaves the scan record and default calibration unchanged.

```python
aligned = calibration.align_monitor_current(current_A, delay_frames, radius)
transmission *= (current_A / aligned)[selected, None, None]
```

This example assumes transmission already scaled inversely with the recorded current and
`selected` indexes frames in that stretch. For negative log transmission, add
`log(aligned / current_A)` instead. Apply the correction once. Avoid averaging across
acquisition gaps, flats or a change of frame period.

The scans are master files or scan directories, in the order of the geometry calibration. The step computes:

- the darks and flats of every scan, each flat scaled to the nominal ring current of 0.2 A, reduced as
  the ESRF reference (nx2etf) reduces them;
- the weight map of each scan, with a taper at every edge that overlaps another scan, and cropped to the lit rows;
- the detector's blur field, measured from the noise in the main scan's flats (used by
  `sharpness_weighting=auto`);
- the placement of every scan in the merged frame, from the geometry.

For `sharpness_weighting=auto`, check `details.detector_blur` in `calibration.json`. The fitted
coefficients are stored in `measured`. The accepted `field` stays empty unless the fit reduces the
noise spectrum RMS by more than 3% (`rms_fit < 0.97 * rms_none`) and predicts at least 0.5 pixel
of horizontal blur at a detector corner. An empty field disables the weighting. Standard FBP uses
an accepted field to favor sharper measurements of the same ray at high frequencies. The mosaic
canvas performs its own overlap weighting and skips this step.

Intensity calibration writes `calibration_arrays.bin` and `calibration.json` to `CAL`. Use `CAL` as the reconstruction's
`--cache_dir`, and put `geometry.json` in the same folder (or pass `--set geometry=FILE`). The cache is keyed
by a fingerprint of the acquisition; an existing cache of the same acquisition is reused, and only the parts that
changed are recomputed.

`calibration_arrays.bin` is a single line of JSON naming each array, its shape and byte offset, followed by the
float32 little-endian values.

### Reduced darks and flats

Every step that needs a scan's darks and flats (the geometry calibration given `--cache_dir`, the intensity
calibration, the reconstruction and the mosaic reconstruction) reads them through one cache file,
`darks_flats_<scan>.bin` in the cache folder: the mean dark and each flat series' mean at 0.2 A. It is made from the
dark and flat frames the first time and read from then on, so steps given the same folder read the frames once. The
file is valid for the dark and flat files it was made from (path, size, time of change), the frames taken from them
and the flats' ring currents; when they change it is made again. The geometry calibration's dark and gain are then
this dark and the mean of the flat series that are not occluded, less the dark.

Darks and flats reduced elsewhere in the same way (ESRF's online pipeline writes them as `dark.h5` and `flats.h5`
of its ETF folder) can be kept in the cache instead, so that the scan's dark and flat frames are never read:

```python
from vc_tomography import bliss, calibration
scan = bliss.open_scan(master)            # the same location the runs will read (local path or sftp://, s3)
calibration.keep_darks_flats(scan, "CAL", dark, flats)   # (rows, cols) and (series, rows, cols) float32
```

The arrays must have the scan's frame shape and one flat per flat series of the scan. The file records the scan's
dark and flat files as they are when it is kept, so open the scan at the location the runs will read.
For local detector-band mirrors without the raw dark or flat files, keep the supplied arrays against the
mirror's master. The cache key includes the state of that master and the missing file paths. Changing the
master or restoring a missing file invalidates the entry. A reduction cached before removing the raw files
cannot be reused after their removal.

## Checking the acquisition record

`vc_tomography_calibration check-record` checks what a scan's BLISS master states, against itself and against the
raw frames. It changes nothing.

```bash
vc_tomography_calibration check-record HA.h5 TA.h5 --no-frames        # the record alone; reads no frames
vc_tomography_calibration check-record HA.h5 TA.h5 --out DIR          # all checks
```

| Check | What it does |
|---|---|
| `record` | frame counts, the map from frames to files, trigger timer, clocks, angles and heights against the raw encoder counts, commanded against recorded travel, the scans against each other |
| `inventory` | reads every frame and compares its sum, minimum and maximum with the statistics the detector software recorded |
| `series` | the dark and flat frames |
| `beam` | the brightness of the air beside the sample against the ring current |
| `views` | registers blocks that recorded the same lines (opposite views, rest turns against the helix, one scan against the other) |

`--checks LIST` selects a comma-separated subset. Each finding is `verified`, `fails`, `unverified` or `note`. The
position target is 0.01 px (`--position-target`); any accepted block beyond it fails the check. Results go to
`DIR/report.txt`, `report.json` and `views.tsv`. The exit status is 0 when the report was written, whatever its
findings. NXtomo records (Diamond I12) are not checked.
