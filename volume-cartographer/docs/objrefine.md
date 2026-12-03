# `vc_objrefine` (alpha-comp refine)

`vc_objrefine` moves each vertex of a surface along its normal onto the
papyrus it finds in the CT. For every vertex it composites the volume front
to back along the normal and moves the vertex to the opacity-weighted offset
of the material it meets, plus `border_off`. VC3D's Alpha-comp refine dialog
runs this tool.

It can also keep those per-vertex offsets as a report instead of discarding
them (see [Offset report](#offset-report)).

## Usage

```sh
vc_objrefine <zarr-volume> <src-surface> <out-surface> params.json
vc_objrefine --store <store> --surface <uuid> [--name <new surface>] [--volume-uuid <id>] [--tag <tag>] <zarr-volume> params.json
```

The source is either an `.obj` with one `vn` line per `v` line, or a tifxyz
directory; the output has the same type. In store mode the stored surface is
refined in place, or into a new surface named `--name`; VC3D's dialog uses
this mode.

| Key | Default | Meaning |
| --- | --- | --- |
| `refine` | `true` | Move the vertices. With `false` the surface is written unchanged |
| `start`, `stop`, `step` | `-2`, `30`, `2` | Scan range and sample spacing along the normal, in voxels |
| `low`, `high` | `118/255`, `165/255` | Opacity ramp: intensities below `low` are transparent, above `high` opaque. Values above 1 are read as 0 to 255 |
| `r` | `3` | Probe radius: a `(2r+1)`-square patch, Gaussian-blurred, read at its center pixel |
| `reader_scale` | `0.5` | The probe patch's pixel spacing is `1/reader_scale` voxels |
| `border_off` | `1` | Added to the offset when moving a vertex |
| `scale_group` (or `scale_level`) | `1` | Zarr level to read |
| `cache_bytes`, `cache_mb` or `cache_gb` | 10 GB | Decoded chunk cache size |
| `overwrite` | `true` | tifxyz output: replace an existing output directory (or an earlier report) |
| `gen_vertexcolor` | `false` | `.obj` output: write the sampled intensity as vertex colors |
| `offset_report` | `false` | tifxyz only: also save the offset report below |
| `offset_threshold` | `5.0` | Report summary: count vertices whose offset magnitude is above this, in voxels. Must be 0 or more |
| `offset_min_opacity` | `0.5` | Report summary: below this accumulated opacity a vertex counts as "no sheet found". Must be in [0, 1] |

Offsets and voxel distances are in the surface's own coordinates (full
resolution voxels) at every `scale_group`.

## Offset report

`"offset_report": true` keeps the offset `vc_objrefine` computes for each
vertex instead of discarding it. It is opt-in, needs tifxyz input (the maps
live on the segment grid; for `.obj` input the flag is ignored with a
warning) and never changes the surface written. A stored surface (`--store`)
has no folder to hold it: there a report-only run is refused, and with
`refine` the flag is ignored with a warning. It is set in the params JSON
on the command line; VC3D's dialog does not set it.

With `"refine": false` the run only measures, and the output path is a
report folder, not a surface: it gets the three files below and nothing
else.

```json
{"refine": false, "offset_report": true}
```

```sh
vc_objrefine volume.zarr paths/my_segment reports/my_segment params.json
```

The report folder must be new, empty, or an earlier `vc_objrefine` report
(replaced when `overwrite` is true). Missing parent folders, such as
`reports/` above, are created before the scan. An earlier report is one
whose `report.json` says `"tool": "vc_objrefine"`; files that only share the
report's names, such as a hand-written `report.json`, are never replaced,
with or without `overwrite`. The tool refuses the source segment, a folder
inside it (however either path is spelled: a bare name, `./`, `..`, a
trailing slash or a link all resolve first), and any folder that holds anything but the three report files as
regular files, such as another segment. It checks this when the run starts
and again when it writes the report, so a file added during the run is kept
and the report refused.

With `"refine": true` the refined surface is written as usual and the report
goes into its `alphacomp_offset/` subfolder. That folder may then hold only
an earlier `vc_objrefine` report: if it holds other files, the run is refused
before the scan, and again just before the surface is saved. When the save
replaces an existing surface (refining in place, or into an existing output
with `overwrite`), the new report is put in place before the surface, so a
file that arrives in the folder during the run stops the run with the
original surface unchanged; if the save then fails, the new report is taken
back and the earlier one restored. A refine into a new folder writes the
report after the surface.

A refine, with or without the report, retires an earlier `vc_objrefine`
report in `alphacomp_offset/`, since it describes the old geometry. Only the
three report files move, so other files in that folder, including one added
while the report is moved, are kept. If that `report.json` cannot be read,
the run stops before the surface is saved rather than leave a report that
may no longer match it. Putting a report back never replaces a file: if a
file such as a hand-written `report.json` has taken one of its names, the
earlier report stays together in its hidden folder beside
`alphacomp_offset/`, and the tool names that folder. A replacement directory
link and the report it points to stay in place. When recovery cannot restore
the earlier report, it keeps the journal. Move the occupying entry aside and
rerun the command to finish restoring the report.

A refine holds the hidden `.<name>.vc_objrefine.lock` beside its segment
through recovery and saving. A report-only run writing a segment's
`alphacomp_offset/` uses the same lock. Before starting recovery, a segment
writer checks for a standalone report writer and releases its temporary
report lock. This lets tifxyz recovery restore files inside the segment.
A standalone report locks beside the report directory and needs write access
to its workspace. This also applies inside a Zarr volume with its own
`meta.json`. A second writer receives a busy error and can retry once the
first exits. When the output's parent folder does not exist yet, the run makes
it first, so a new output is locked from the start too. An existing output
folder with no surface in it (no `x.tif`, `y.tif`, `z.tif` or `meta.json`)
is written like a new one when `overwrite` is true (with `overwrite` false
any existing output is refused, as before). A refine that replaces an
existing surface and writes a report, or retires an earlier one, also keeps
a journal, `.<name>.vc_objrefine-journal.json` beside the segment,
until it ends. The new surface's `meta.json` records the save ID under
`vc_objrefine_save`. A journaled report records the same ID in
`report.json`. The surface writer publishes its metadata last, so the ID
identifies a committed save even when the coordinates are identical to the
previous output.

The next run checks that the journal belongs to this segment. For a
committed save, recovery verifies the requested report and its files before
discarding the backup. For an interrupted save, it removes the matching
report and restores the earlier one. A replacement report with a different
or missing ID, including a report written by an older version, stays in
place with the journal. Move the occupying report aside before retrying an
interrupted save. If the new surface has already committed, restore its
matching report or inspect the preserved files before clearing the journal.

### Outputs

- `offset.tif`: float32 on the segment grid, the offset of each vertex along
  its normal in full-resolution voxels. NaN where no ray was cast, which are
  the vertices refine leaves in place: invalid points, the last row and
  column, vertices next to an invalid point, and vertices with no valid
  normal.
- `opacity.tif`: float32 on the same grid, the scan's accumulated opacity
  from 0 to 1. Near 0 means no papyrus was found between `start` and `stop`.
- `report.json`: the inputs (absolute volume and source paths, source UUID),
  the scan parameters, and a summary: counts of valid, measured, "no sheet"
  and summarized vertices; signed offset mean and 5th, 50th and 95th
  percentiles; offset magnitude 50th, 90th, 95th and 99th percentiles and
  maximum; the count and share of summarized vertices beyond
  `offset_threshold`. "No sheet" vertices (opacity below
  `offset_min_opacity`) are left out of the statistics, so
  `beyond_threshold_fraction` is a share of the vertices where papyrus was
  found and `no_sheet_fraction` a share of the measured ones.

The three files are written to a new hidden folder beside the report folder
and moved into place together; nothing else beside it is touched. An
earlier report is moved aside whole first and deleted only once the new one
is in place, so a failed replacement leaves the earlier report, never a mix
of the two. If its old copy cannot be deleted, the tool warns and names the
hidden folder that holds it. If writing the report fails after a refine run
has saved the surface, the tool exits with 1, says the surface was saved
without its report, and names the hidden folder beside `alphacomp_offset/`
that keeps the new report.

### Reading the map

- The offset is the opacity-weighted mean of the sample positions from
  `start` to `stop`, so it lies in that range and is resolved to about
  `step`.
- The scan range is signed and measured from the vertex along the normal:
  with the defaults it runs from -2 voxels (just behind the vertex) to 30
  ahead. Negative offsets therefore occur, but never below `start`.
- It is one-sided: it finds the first papyrus from `start` onward. A vertex
  inside papyrus reads about `start` (-2 by default); a trace past its sheet
  reads the next papyrus ahead, or "no sheet", never the sheet behind it. It
  is an offset readout, not a sheet-switch detector.
- Where nothing was found the offset reads 0, the same as a vertex on a
  papyrus face. Read it only where `opacity.tif` is at least
  `offset_min_opacity`, as the summary does.
- The maps describe the source vertex positions and use refine's own probe,
  whose patch starts at the vertex rather than centering on it (about 8.5
  voxels off with the defaults). With `"refine": true` each vertex moved by
  exactly `offset + border_off`.
- The offset is where the probe's weighted response lies, not which sheet
  it came from. An off-center probe can respond strongly to a neighbouring
  sheet across a gap, so a large offset may point at the next wrap. Before
  acting on one, check the surrounding geometry in VC3D (the CT slice
  around the vertex and its neighbours) to see which sheet the vertex
  should follow.

A later `vc_objrefine` run into the same output moves an old report in
`alphacomp_offset/` aside before saving and deletes it once the new surface
is saved, so a report never outlives the geometry it measured. Only the three
files of a `vc_objrefine` report move: other files in `alphacomp_offset/`,
such as notes, stay where they are, and a folder without such a report is not
touched. If the save fails, the old surface and its report are both kept. If
the old report cannot be moved aside, nothing is saved.
