# Multispectral (IR) images on photogrammetry meshes

Registers a fragment's multispectral capture (MegaVision E7, one frame per LED band) to its textured
photogrammetry mesh, puts the 1050 nm frame on the mesh, and renders the fragment posed in its
[scrollcase](../../scrollcase/) with that texture.

| Script | Does | Writes (under `--out`, default `MSI/registration`) |
|---|---|---|
| `register_ir.py ID... --msi MSI --work WORK` | camera pose of the multispectral frame in the mesh frame; IR projected onto the mesh | `poses/<id>_pose.json`, `mesh_views_ir/`, `face_ir/`, `qa/<id>_overlay.jpg`, `logs/` |
| `stack_views.py OUT` | one sheet of every fragment's textured `mesh_views_ir` row | `mesh_views_ir/stacked_mesh_views.{png,jpg}` |
| `render_case_ir.py ID... --msi MSI --work WORK --cases CASES [--roi ROIS.json]` | mesh to case transform; views of the fragment in the case with the arrow and origin | `case_poses/<id>_case_pose.json`, `case_views_ir/`, `case_face_ir/`, `logs/` |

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
- **Mosaic tiles:** `--mosaic` adds a seventh view, the top view again with the CT mosaic tiles drawn as
  blue circles (each is a column along z), without the region boxes. Only tiles whose disc lies partly
  over the fragment's projection along z are drawn, pale where under 25% of the disc is over it; the log
  and `mosaic_tiles` in the case pose file list each tile's centre and that share. The geometry is
  fixed in the script (`MOSAIC_*`) and is that of the 2.4 um mosaic protocol used in the 2026-12
  session: rings 19.0 mm inside and 19.6 mm outside, 16.7 mm apart along a row, rows 11.8 mm apart with
  alternate rows shifted half a pitch, in rows of 4 to 9 to 4 tiles (69). The pattern is placed with its
  centre on the case axis and its rows along x; change the constants for another protocol.
- `case_face_ir/<id>_case_face_ir.png` is the IR face alone, looking along its own normal flattened to
  horizontal, at 20 px/mm.
