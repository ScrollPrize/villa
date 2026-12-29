# Multispectral (IR) images on photogrammetry meshes

Registers a fragment's multispectral capture (MegaVision E7, one frame per LED band) to its textured
photogrammetry mesh, puts the 1050 nm frame on the mesh, and renders the fragment posed in its
[scrollcase](../../scrollcase/) with that texture.

| Script | Does | Writes (under `--out`, default `MSI/registration`) |
|---|---|---|
| `register_ir.py ID... --msi MSI --work WORK` | camera pose of the multispectral frame in the mesh frame; IR projected onto the mesh | `poses/<id>_pose.json`, `mesh_views_ir/`, `face_ir/`, `qa/<id>_overlay.jpg`, `logs/` |
| `stack_views.py OUT` | one sheet of every fragment's textured `mesh_views_ir` row | `mesh_views_ir/stacked_mesh_views.{png,jpg}` |
| `render_case_ir.py ID... --msi MSI --work WORK --cases CASES [--roi ROIS.json] [--mosaic]` | mesh to case transform; views of the fragment in the case with the arrow and origin | `case_poses/<id>_case_pose.json`, `case_views_ir/`, `case_face_ir/`, `logs/` |
| `optimise_mosaic.py ID... --out OUT` | where to put the case on the CT mosaic so the fewest tiles cover the fragment | `mosaic_plan/<id>_mosaic_plan.json` |
| `fine_mosaic_roi.py ID... --msi MSI --cases CASES --roi ROIS.json` | which columns of a fine mosaic cover the regions of interest, with the case left where the plan above puts it | `fine_mosaic_roi/<id>_fine_mosaic_roi95.{json,png,log}`, `case_views_ir/stacked_fine_mosaic_views_roi95.jpg` |
| `mosaic_face.py ID... --msi MSI [--coarse]` | which part of the IR face each column of that fine mosaic, or each tile of the coarse plan, captures | `fine_mosaic_roi/<id>_fine_mosaic_roi95_face.{png,txt}`, `case_views_ir/<id>_coarse_mosaic_face.{png,txt}` |
| `mosaic_sections.py ID... --cases CASES --out OUT [--fine NAME]` | xy cross-sections of case and fragment at heights up the sample, with the coarse plan's tiles and optionally the fine columns | `case_views_ir/<id>_mosaic_sections.png`, `case_views_ir/<id>_mosaic_sections_fine_<NAME>.png` |
| `ct/run_fragment.sh ID MSI [OUT]` | carries the multispectral frames into the fragment's CT volume: for each multispectral pixel, the voxel it shows ([below](#alignment-to-the-ct-volume-ct)) | `ct/aligned/<id>/`, and `ct/hull/`, `ct/render/`, `ct/ct_poses/`, `ct/qa/`, `ct/logs/` |

`MSI` holds one capture folder per fragment (`Raw/*.dng`, `Processed/*.jpg`, named
`<folder>+<band code>_<sequence no.>`); `WORK` is the photogrammetry work folder; `CASES` holds the
scrollcase kits (`<id>/<id>_scroll.stl`, `_left.stl`, `_right.stl`). The `FRAGMENTS` table at the top of
`register_ir.py` maps each id to its capture folder and mesh, and lists the 2026-12 session's seven
fragments: edit it for another session.

## Environment

```bash
uv venv .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python register_ir.py all --msi MSI --work WORK
.venv/bin/python stack_views.py MSI/registration
.venv/bin/python render_case_ir.py all --msi MSI --work WORK --cases CASES
# optional, for a CT mosaic: mark the important surface (see below), place the mosaic, draw it
.venv/bin/python optimise_mosaic.py all --out MSI/registration
.venv/bin/python render_case_ir.py all --msi MSI --work WORK --cases CASES --mosaic
# optional, after that: the columns of a fine mosaic over the regions of interest
.venv/bin/python fine_mosaic_roi.py all --msi MSI --cases CASES --roi ROIS.json
# optional views of the two mosaics, per fragment
.venv/bin/python mosaic_face.py 1482 --msi MSI             # fine columns; --coarse for the coarse tiles
.venv/bin/python mosaic_sections.py 1482 --cases CASES --out MSI/registration --fine roi95
```

`embreex` supplies the ray caster trimesh needs here; `rawpy` reads the DNGs. `register_ir.py` imports
`mesh_qa.py` from the parent folder.

## Registration (`register_ir.py`)

- **Camera model:** pinhole, `x_cam = R X_mesh + t`, +z forward, x right, y down, no distortion.
  Intrinsics are fixed, not fitted: 8176 x 6132 px, principal point at the centre, focal length
  21,690 px. That comes from the 6.0 um pixel pitch and the 120 mm lens focused at the 0.084x
  magnification measured from the in-frame chart's mm ruler (14.06 px/mm at the chart plane). One
  view of a nearly flat fragment cannot separate focal length from distance, so this is not checked
  independently.
- **Segmentation:** the fragment is the largest dark region enclosed by the white foam block, in the
  mean of three visible frames (530, 590, 627 nm).
- **Initial pose:** the fragment lies flat, so the camera looks along the mesh's thinnest principal
  axis; both faces and every 2 degrees in plane are scored by silhouette overlap.
- **Refinement:** the textured mesh is rendered at the current pose on the multispectral pixel grid,
  patches are matched to the visible frame by normalised cross-correlation, and the pose is solved by
  PnP with RANSAC; repeated with a shrinking search radius. Both faces are tried and the one with
  more consistent inliers is kept.
- **IR:** frame #17 (1050 nm, long exposure) from the linear raw DNG, used on the visible frames' pose
  (an ECC check of IR against visible is logged), percentile-stretched per fragment with gamma 1.6,
  so grey levels are not comparable between fragments. A surface point carries IR if it faces the
  camera, is not occluded (ray cast) and projects inside the fragment mask.
- **Quality figures** in each pose file: patch matches and inliers, reprojection rms, residual shift
  after the last iteration, silhouette overlap, and the band check.

## Case renders (`render_case_ir.py`)

- **Mesh to case transform:** a similarity fitted by trimmed ICP from the textured mesh to
  `<id>_scroll.stl`, the generator's smoothed copy of the fragment in the case frame. The case axis
  file (`WORK/<id>/scrollcase-input/<id>/<id>-axis.txt`) fixes z up to sign; both signs and every
  10 degrees about it are tried, and the log gives the best fit against the next distinct one. Scale
  is left free at the end, which absorbs any rescale applied to the case input.
- **Case frame:** z along the case axis, z = 0 at the fragment's lowest point, the axis at x = y = 0.
  The base's top face is at z = -7 mm; the alignment arrow is a 10 mm recess in it at the +y edge, its
  tip pointing outwards (+y). The arrow outline in the script was read off the generated STLs.
- **Checks logged and saved:** fit residuals in both directions; fragment surface samples inside case
  material (crossing parity, majority of five rays); distance from the fragment to the case surface.
- **Views** (`case_views_ir/<id>_case_views.png`, 12 px/mm) are fixed in the case frame, so the arrow
  sits the same way for every fragment: oblique from +y (arrow towards the viewer), the same turned
  180 degrees, from -y, from +y, edge-on from +x, and top. Titles say which views show the IR face.
  `all` also writes `stacked_case_views.jpg`.
- **Drawing:** the case (both halves) is a translucent ghost with a black silhouette; blue is the
  silhouette of the cavity (case triangles within 2.7 mm of `<id>_scroll.stl`); orange is the arrow at
  true size; the ringed dot with 15 mm x/y/z axes is the origin. The fragment is drawn over the case,
  not hidden by it.
- **Regions of interest:** `--roi FILE` draws dashed magenta boxes on the fragments named in a JSON
  file, each box given in the case frame in mm:

  ```json
  {"0525": [{"x": [-10, 20], "z": [19.5, 39.5]}],
   "1482": [{"x": [-22, 8], "y": [-1.6, 12.3], "z": [20, 40]}]}
  ```

  An axis left out takes the fragment's extent along it; an id may have several boxes. The log gives
  each box's corners and the share of the fragment's vertices inside it, and the corners are saved as
  `roi_boxes` in the case pose file. In the two oblique views the parts of a box behind the fragment's
  near surface are drawn faint, so it shows where the box enters the fragment; the other views draw
  every edge at full strength. To place a box, the log also gives the fragment's extent in the case
  frame and its span in z on the plane x = 0 (above the origin).
- **Mosaic tiles:** `--mosaic` adds a seventh view, the top view again with the CT mosaic centred on the
  case axis, its tiles drawn as blue circles (each is a column along z), without the region boxes. Only
  tiles with at least 25% of their disc over the fragment's projection along z are drawn; the log and
  `mosaic_tiles` in the case pose file list every overlapping tile's centre and that share. The geometry
  is fixed in the script (`MOSAIC_*`) and is that of the 2.4 um mosaic protocol used in the 2026-12
  session: rings 19.0 mm inside and 19.6 mm outside, 16.7 mm apart along a row, rows 11.8 mm apart with
  alternate rows shifted half a pitch, in rows of 4 to 9 to 4 tiles (69). The pattern's rows run along
  x; change the constants for another protocol.
- **Placed mosaic:** where `mosaic_plan/<id>_mosaic_plan.json` exists (next section), `--mosaic` adds
  three more views: the top view with the plan's tiles and a cross at the mosaic's centre tile, then
  the two oblique views with the columns drawn from the fragment's base to its top and the important
  surface tinted green (at least 1.5 mm inside the union of the columns), amber (inside, nearer its
  edge) or red (outside). The log and `important_surface_in_mosaic_columns` in the case pose file give
  those shares over every marked pixel, and the least margin. `all` also writes
  `stacked_mosaic_views.jpg`: those three columns for every fragment with a plan, each row named.
- `case_face_ir/<id>_case_face_ir.png` is the IR face alone, looking along its own normal flattened to
  horizontal, at 20 px/mm.

## Mosaic placement (`optimise_mosaic.py`)

Finds the translation of the case in the xy plane, relative to the mosaic, at which the fewest tiles
meet two requirements. Only the translation is searched: the pattern and its orientation are those of
`render_case_ir.py`.

- **Volume:** the chosen tiles, taken as full-height columns, hold at least `--target` (default 95%) of
  the fragment's volume. Volume comes from a thickness map: the length of material along z over each
  0.25 mm cell, from vertical rays through the mesh in the case frame.
- **Important surface:** every marked point is at least `--mask-margin` (default 1.5 mm) inside the
  union of the chosen tiles' full-diameter discs, measured to the union's boundary, so a point near
  the wall of one column but well inside its neighbour is fine. No other surface is constrained.
- **Marking the surface:** copy `face_ir/<id>_face_ir.png` to `face_ir_masked/<id>_face_ir.png` (same
  size) and paint the surface that must be scanned in solid pink, about RGB (200, 24, 120). Each pink
  pixel is taken back to the mesh point it shows, then to the case frame. Marking the whole face is
  the way to require all of it.
- **Search:** every offset in one lattice cell (16.7 x 11.8 mm, 0.25 mm steps; all others repeat it).
  At each, tiles that are the only holder of some marked point are forced and the rest are chosen
  exhaustively. The plan is the smallest number of tiles that works anywhere; among those placements,
  the one that tolerates the largest position error, so the reported margin is usually above the
  requirement. If the lattice cannot hold the marked surface at the requested margin anywhere, the log
  says so and the plan is made for the largest margin that is possible.
- **Plan file:** `tiles`, `coverage` (volume), `mask_min_margin_mm`, `tolerance_mm` (how far off the
  case can be, in any direction, with the same tiles still meeting both), `move_case_from_centred_mm`,
  `mosaic_centre_in_case_frame_mm`, the tiles' centres in the case frame and in the pattern
  (`tiles_in_pattern_mm`, relative to the centre tile), `by_tile_count`, and `one_more_tile`: the same
  for one tile more, which buys tolerance.
- Fragments are independent, so they can be run side by side, e.g.
  `printf '%s\n' 0525 0608 | xargs -P 2 -I{} .venv/bin/python optimise_mosaic.py {} --out OUT`.

## Fine mosaic over regions of interest (`fine_mosaic_roi.py`)

Chooses which columns of a finer mosaic to scan so that they cover each region of interest, without
moving the case: it stays where the coarse plan of `optimise_mosaic.py` puts it. Nothing about the
placement is searched; the only choice is which columns to enable.

- **Regions:** the cuboids of the `--roi` file, in the format `render_case_ir.py` draws (case frame, mm;
  an axis left out takes the fragment's extent). `all` is every id in that file.
- **Lattice:** a regular hex grid of circular fields of view, `--diameter` (default 8 mm) across with
  centres `--pitch-ratio` (default 0.85) of that apart, so 6.8 mm; rows along x and pitch x sqrt(3)/2
  apart in y, odd rows shifted half a pitch towards +x. One column is centred on the mosaic origin,
  which is the coarse plan's `mosaic_centre_in_case_frame_mm`. The case translation from the mosaic
  origin is therefore the plan's `move_case_from_centred_mm`, unchanged.
- **Coarse plan:** read from `OUT/mosaic_plan`, or from `--plans DIR` for a plan kept elsewhere (e.g.
  one made with `optimise_mosaic.py --target 0.99`); `--tag` then names the outputs after it
  (`<id>_fine_mosaic_<tag>_roi95`).
- **Requirements,** both in the xy plane, on the union of the enabled columns' discs:
  - **Sample in the cuboid:** at least `--target` (default 95%) of the volume of fragment material
    inside the cuboid, from vertical rays on a 0.05 mm grid over the cuboid's rectangle, each cell
    weighted by its length of material within the cuboid's z range. Cells of the rectangle with no
    material there need no column. `--target 1` requires every such cell.
  - **Important surface in the cuboid:** every point of the pink marking (previous section) that lies
    inside the cuboid is at least `--margin` (default 1.5 mm) inside the union. The marking outside
    the cuboid is not constrained.
- **Choice:** the fewest columns meeting both, by exact set cover (integer program). Ties go to the set
  holding the most volume; at `--target 1`, to the columns nearest the cuboid's centre.
- **Numbering:** 0 is the column at the mosaic origin, 1 its neighbour towards +x, then anticlockwise
  (seen from +z) round the first ring to 6; 7 is the next column towards +x beyond 1, and so on, each
  ring starting on the +x axis.
- **Height:** the columns span the cuboid's z range, also given above the base's top face and above
  the case's underside.
- **Outputs:** the JSON lists each column's number and centre from the mosaic origin and in the case
  frame, with the volume share achieved and the important surface's least margin; the log repeats
  both checks, recomputed from the chosen columns. The sheet has the top view with the columns in
  pink, a close-up with them numbered over the rest of the lattice in grey (purple outline: sample in
  the cuboid; green outline: important surface grown by the margin; red fill: sample in the cuboid
  left outside), the column table, and the two oblique views with the columns drawn over the cuboid's
  height and the important surface in the cuboid tinted as in the placed-mosaic views. `all` stacks
  the sheets, each row named.
- If an id has several cuboids, each is solved separately and its files carry `_box<n>` after the id.

## Views of the mosaics (`mosaic_face.py`, `mosaic_sections.py`)

Two sheets for checking a plan by eye; neither changes it. Each works for the fine mosaic and for the
coarse one.

`mosaic_face.py` shows which part of the IR-imaged face each column captures:

- **Which mosaic:** by default the columns of a `fine_mosaic_roi.py` result, named by `--fine` (default
  `roi95`; `99pct_roi95` for one made with `--tag 99pct`), one sheet per cuboid. With `--coarse`, the
  tiles of the coarse plan instead (`OUT/mosaic_plan`, or `--plans DIR` and `--tag`), at the plan's
  `tile_diameter_mm` and numbered in the plan's order.
- **Face:** the IR face square-on along the case's y axis (x across, z up), each pixel tinted by the
  column holding it. Where columns overlap, the pixel goes to the column it is deepest inside. Face in
  no column is hatched red; the pink line outlines the important surface.
- **Extent:** a fine mosaic's sheet covers its cuboid's z range, and only face inside the cuboid counts
  as missed (face beyond it in no column is washed out). The coarse sheet covers the whole fragment.
- **Plan:** directly beneath, at the same scale with x aligned: the columns from above in the same
  colours, the sample's cross-section in that z range, the face as coloured dots and the mosaic origin.
- **Strips:** one per column, with everything of the face inside it (shared parts included) and its
  area. A column with no IR face is there for the volume behind the face or for the margin.
- **Areas** are face-on (projected along y), in mm2, and repeated per column in the `.txt`.

`mosaic_sections.py` draws xy cross-sections of the case and the fragment, seen from +z, with the tiles
of the coarse plan (`OUT/mosaic_plan`, or `--plans DIR` and `--tag`), the lattice's other tiles, the
important surface at that height, the mosaic origin and the case axis:

- **Heights:** `--fractions` (default 0.25 0.5 0.75) of the sample's height as recorded by
  photogrammetry (`Height (mm)` in `CASES/<id>/scroll_summary.csv`), measured up from z = 0 of the case
  frame, which is the fragment's lowest point.
- **`--from-base`** measures them from the inner face of the lower square end plate instead (z = -7 mm);
  **`--between-plates`** takes fractions of the span between the two plates' inner faces.
- **`--fine NAME`** adds the numbered columns and the cuboid of that fine mosaic result, and takes the
  heights as fractions of the columns' z range instead. The result must have been made with the same
  coarse plan, which the script checks by the mosaic origin.
- **`--roi`** draws each cuboid's rectangle, dashed, on the panels whose height is within its z range.

## Alignment to the CT volume (`ct/`)

Finds the multispectral camera in the frame of the fragment's CT volume, so every multispectral pixel
gets the voxel of the papyrus surface it shows. It starts from the two results above: the camera in
the mesh frame (`poses/`) and the mesh in the case frame (`case_poses/`).

```bash
# PY_CT: a Python with vc_reader, scipy, scikit-image, trimesh and opencv; PY_IR: the .venv above
PY_CT=/path/to/python ct/run_fragment.sh 1592 MSI            # everything, into MSI/registration/ct
PY_CT=/path/to/python ct/run_fragment.sh 1592 MSI OUT from-r1   # keep the hull fit and the outline pose
.venv/bin/python ct/check_mesh_relief.py 1592 --tag r2 --msi MSI
```

`VOLUMES` at the top of `ct/dump_ct_level.py` maps each id to its volume (the 2026-12 session's seven,
8.139 um, in the Open Data bucket): edit it for others. The steps `run_fragment.sh` runs:

| Step | Script | Does |
|---|---|---|
| 1 | `dump_ct_level.py`, `hull_register.py` | fits the mesh rigidly to the outer CT surface at pyramid level 3 (trimmed ICP started from the case pose; scale kept at 1; both handednesses tried, a mirrored volume is refused later) |
| 2 | `render_ct_view.py` | marches each multispectral pixel's ray through the CT at level 1 to the first papyrus surface; saves its depth and the CT values in 17 steps of 0.03 mm beneath |
| 3 | `match_ct_ir.py --method outline` | moves the CT outline onto the multispectral outline in the image plane; coarse, to within a few pixels |
| 4 | `match_ct_ir.py --method patches` | the fine fit, below; steps 2 and 4 repeat (up to four times) until a fit moves the image by under half a pixel |
| 5 | `render_ct_view.py --ss 1`, `export_alignment.py`, `write_tifxyz.py` | casts one ray per pixel centre at the final pose and exports its first papyrus hit |

- **Products** (`ct/aligned/<id>/`):
  - `<id>_xyz_voxels.npy`: float32 (H, W, 3), the level-0 voxel (x, y, z) of the surface each
    multispectral pixel of a box round the fragment shows; NaN off the fragment;
  - `<id>_ir_face.tifxyz/`: the same surface as a tifxyz in the volume, one vertex per multispectral
    pixel, so `<id>_ir1050.tif` (linear raw counts), `<id>_ir940.png` and `<id>_vis.png` are its
    textures pixel for pixel; `<id>_mask.png` marks the valid pixels;
  - `<id>_alignment.json`: the box, the camera in the CT frame (`x_cam = R X_ct_mm + t`, `X_ct_mm` =
    level-0 voxel (x, y, z) times the voxel size), and the figures of every fit;
  - `<id>_overlay.jpg`: IR, CT relief and a blend.
- **Patch fit:** 192 px patches of the render, every 32 px, are compared with the 1050, 730, 530 and
  365 nm frames at every shift within 10 px. Five score maps per patch are scaled and added:
  - mutual information (joint histogram) of render channels with the frame, and the share of the
    frame's local contrast that a free linear mix of render channels explains, each for two sets of
    channels: the surface's shape (relief, crack depth, slope, CT value at the first surface) and the
    CT value in six layers 0 to 0.24 mm under a smoothed surface (the fibre weave, which is all a flat
    face has);
  - the correlation, with its sign, of the frame with the surface shaded as the frames are lit.

  The camera is then moved in the image plane, about its axis and along it (four numbers) to the pose
  at which the patches' maps, each read at the shift that pose gives it, add up highest.
- **Why not plain correlation, or one best shift per patch:** correlation of relief with the frames
  locks one fibre period (6 to 8 px) off on flat faces. A patch on a flat written face fixes its
  position across the fibre lines only, so its single best shift is arbitrary along them; summing
  whole maps uses what each patch does know.
- **Lighting:** `LIGHT_ELEVATION_DEG` in `ct_channels.py` and the two shaded channels (lit from +x and
  from -x in the image) describe the 2026-12 session's lights, found by shading the CT from a grid of
  directions: the 365 nm frame is lit from +x only, the visible and infrared frames from both sides,
  35 to 50 degrees above the image plane. Find them again for another set-up.
- **Plastic film:** the fragments were scanned wrapped in a film about 0.08 mm thick. The hull fit
  drops structures thinner than about 0.2 mm, and the ray march passes over runs thinner than 0.2 mm
  of even value. Film that touches the papyrus, or is seen edge-on at the rim, is not removed.
- **Scale:** the hull fit keeps the mesh's scale. The camera sees angles only, so a CT that is s
  times the size of the mesh shows as a camera s times as far away; that ratio is
  `ct_over_photogrammetry_scale_from_images` in the alignment file. Tilt is the hull fit's and is not
  fitted to the images.
- **Figures to read** (`quality` in each `ct_poses/<id>_ct_pose_rN.json`, repeated in the alignment
  file): how many patches have a clear peak and how many of those sit on it, the rms offset to the
  patches' own peaks, the median offset per quarter of the fragment (what a non-rigid correction would
  remove), and how far the fit moved the image.
- **`check_mesh_relief.py`** is a check that uses no image: relief of the mesh from the multispectral
  camera against relief of the CT render, by signed correlation of depth. Lighting cannot bias it;
  single patches scatter 3 to 5 px, so read the medians.
- **Labels drawn on a frame** (`register_labels.py ID... --labels LABELS --out OUT`): a label file is a
  crop of a frame at the frame's scale, sometimes turned 180 degrees, with the letters painted white or
  on a second TIFF page. It is matched to the 1050 nm frame by features and written on the grid of
  `ct/aligned/<id>/` as `ct/labels/<id>_label_box.png`, where `<id>_xyz_voxels.npy` gives each labelled
  pixel's voxel. To go the other way, project a voxel with the camera of `<id>_alignment.json`
  (`pixel = K (R X_ct_mm + t) / z`, minus the box corner); it is the labelled surface only if it agrees
  with `<id>_xyz_voxels.npy` at that pixel.
- **Accuracy** on the 2026-12 session (one multispectral pixel is 0.070 mm): about 1 px where the face
  has relief or the fit has many clear patches (four fragments), 1 to 1.5 px with quarters that
  disagree (two), and about 3 px across the fibre lines on one flat written face with few clear
  patches. No lens distortion and no local (non-rigid) correction are modelled.
- **Intermediate files** (`ct/volumes`: the dumped levels and a chunk cache, several GB per fragment;
  `ct/render`; `ct/hull`) can be deleted and are rebuilt.
