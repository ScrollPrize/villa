# Calibration and alignment

Before a reconstruction can assign a raw pixel value to the line through the sample it measured, two things must
be known:

- **Geometry**: for every frame of every scan, where the detector pixels look into the sample. This includes the
  detector's distortion, each scan's rotation axis, height and position, and the time at which each detector row
  was exposed.
- **Intensity**: the dark and flat images that convert raw counts to transmission, and the weights that blend
  overlapping scans.

Both are measured from the scans' own frames. Nothing has to be entered by hand, except the camera's row time
when the data do not contain it (see [Row time](#row-time)).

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

- **Detector map**: a third-order polynomial displacement of every pixel (lens distortion). `--order 0` disables it.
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
2. **Row time.** Fitted to the intensity dips of a storage-ring refill, if one happened during a stretch on disk.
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
- For the row time: a ring refill during a stretch on disk, a grid read from the middle row outward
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
[Reconstructing a scan](reconstruction.md#reading-the-scans-from-a-public-s3-bucket)): the calibrations then
request the rows they compare by byte ranges and write no frame to disk.

### Commands by scan type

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
vc_tomography_calibration geometry T0-01.h5 T1-01.h5 T1-02.h5 ... --out geometry.json --row-time-us -3.5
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

- **Detector map.** Only its four terms of a radial displacement are solved: a mosaic's comparisons do not tell a
  general map from the roll. `--order 0` leaves the map out. `--radial-map` has no effect on a mosaic.
- **Row time.** No refill is needed if the value is given. −3.5 µs per stored row is the value measured for the
  PHercParis4 mosaic's camera configuration.
- **Pitch.** The tilt of the rotation axis towards the beam is measured from the tiles at equal angle and stored in
  `parameters.pitch` (radians). Reconstruction shifts each view's detector row to the depth of the common
  sample origin. Rays still have a depth-dependent height within the specimen.
- **Not solved.** The tiles' rotations against each other, and the beam's divergence.

On the 19 tiles of PHercParis4 at a quarter from a projection store (`--reduce 2 --projections projections.zarr`,
RTX 5090) the step takes 4 minutes 42 seconds: 19 098 patches of the tiles' own views, 96 437 patches between 42
pairs of neighbours, 82 unknowns. The tiles lie up to 42 stored pixels from the motors' places.

From Python the parts are `geometry.places_from_motors`, `geometry.neighbours`, `geometry.plan_tiles`,
`geometry.measure_tiles` and `geometry.solve_tiles`.

### Options

| Option | Meaning |
|---|---|
| `--out FILE` | output file (required) |
| `--row-time-us US` | row time in microseconds per stored row, signed. `0` means unknown: solve without it. If omitted, it is measured from a ring refill. |
| `--rows-from-middle` | the camera reads both halves at once from the middle row |
| `--order N` | polynomial order of the detector map (default 3; 0 for none) |
| `--radial-map` | fit the map as one radial distortion |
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

The row time is measured from a ring refill when one falls in the data. Otherwise give it with `--row-time-us`
(or `--set row_time_us=` on `vc_tomography_reconstruct`). It is a property of the camera's configuration, not of
the scan, so a value measured on one scan holds for other scans recorded with the same settings. The sign gives
the reading direction. The value is per stored row, whatever `--reduce` is. Joint calibration compares stretches acquired in the same
rotation direction with a common frame period. Their median periods must agree within 0.1%.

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

## Intensity calibration

```bash
vc_tomography_calibration intensity HA TA [TA2 ...] --geometry geometry.json --out CAL
```

The scans are master files or scan directories, in the order of the geometry calibration. The step computes:

- the darks and flats of every scan, each flat scaled to the nominal ring current of 0.2 A, reduced as
  the ESRF reference (nx2etf) reduces them;
- the weight map of each scan, with a taper at every edge that overlaps another scan, and cropped to the lit rows;
- the detector's blur field, measured from the noise in the main scan's flats (used by
  `sharpness_weighting=auto`);
- the placement of every scan in the merged frame, from the geometry.

It writes `calibration_arrays.bin` and `calibration.json` to `CAL`. Use `CAL` as the reconstruction's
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
