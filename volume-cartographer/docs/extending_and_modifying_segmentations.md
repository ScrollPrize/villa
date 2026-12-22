Segmentation growth and editing is now supported within the segmentation widget. Starting from a seed patch (or any surface in the attached object store), you can grow them using the tracing method used during regular patch growth, and influence the direction it grows or modify its underlying geoemetry right in vc3d.

This is relatively untested, but (should) work. It's possible to easily create relatively large segmentations rather quickly -- i created this nearly 22cm segmentation in less than 5 minutes. ![grow_example.png](grow_example.png)

**rotate and flip a surface**

Select a segmentation, then open `Actions > Transforms > Rotate`. Rotating an Open Data catalog surface rotates it in place; the surface panel's context menu (`Reset to Open Data Version`) returns it to its catalog version. Adjust the angle and, if needed, enable `Flip horizontally`; the segmentation view previews rotation followed by the horizontal flip. Select `Apply` to commit the transformed surface to the store as a new geometry revision. Rotation and flip preview remain available for surfaces with disconnected component ranges, but `Apply` is disabled because those cannot yet be transformed safely.

The captures below were made with an earlier build using sample `PHerc0800`, segment `20251028220955`, from the Vesuvius Challenge Open Data catalog. They demonstrate the transform output.

| Original | Preview: 37° + horizontal flip | Transformed result after Apply (earlier build) |
| --- | --- | --- |
| ![Original real-scroll surface](imgs/surface-transform-real-scroll-before.png) | ![Real-scroll transform preview](imgs/surface-transform-real-scroll-preview.png) | ![Persisted real-scroll transform](imgs/surface-transform-real-scroll-after.png) |

**prerequisites** 
- you must have normal grids for the volume attached to the project (`File > Attach Normal Grid...`, a `normal_grids` root with `xy/`, `xz/` and `yz/` subdirectories)
  - to compute these, run `/path/to/build/bin/vc_gen_normalgrids -i /path/to/volume.zarr -o /path/to/normal_grids`; run it without arguments (or with `--help`) to see the options
  - a store published under a URL can be streamed instead of copied: create the local directory you pass as the grid path and write `normal-grids-remote.json` into it, containing `{"url": "https://.../....normal-grids"}`; the loader then fetches each slice it needs on demand and caches it there. VC3D writes that file when you pick a remote store in its Open Data dialog; on the command line there is no flag for it, so write it by hand.
  - while tracing, the slices that were opened stay in a cache bounded by `VC_GRID_CACHE_BYTES` (default 2 GiB, and never fewer than the 512 slices kept before). The default holds a patch of about 1 cm² on PHerc1447's 8.64 µm store; larger patches and runs on many threads gain from a larger budget (at eight threads a 200-generation patch there stops gaining at about 8 GiB, `VC_GRID_CACHE_BYTES=8589934592`). The count is of each slice's whole mapped file plus what it has decoded from it (paths and bucket indices). On the stores measured the file is nearly all of it and is more than what is resident: about twice on PHerc1447, about nine times on PHercParis4's 2.4 µm store, whose slices run to about 5 MiB each and are read a small window at a time; a store like that wants more still, for example `VC_GRID_CACHE_BYTES=17179869184`. `VC_GRID_CACHE_BYTES=0` restores the older limit of 512 slices.
  - `VC_NORMAL_GRID_RANGE_READS=1` (streamed stores, off by default) reads each slice a part at a time instead of downloading it whole: a trace fetches only the regions it reaches (in the patches measured, a fifth to a half of the bytes whole files take on PHerc1447, and about 3% on PHercParis4). What was fetched is kept beside where the whole file would go, as one `<slice>.grid.ranges` file holding just those bytes, and a later run reads it back instead of fetching again. A store that does not answer range requests, or gives no ETag that names exact bytes (a weak `W/` ETag, or an `sftp://` store, whose files are known only by size and modification time), is downloaded whole, as without the option. A trace reads each slice at one version: the first time it reads a slice it notes its ETag (or, read whole, its content), and every later read of that slice, by any of its readers and after it was evicted from memory, is of that version. When that cannot be done (a region fails to arrive after a retry, the slice changed on the server, or a slice read whole fails to download), the failure is reported and nothing derived from it is published: GrowPatch (growing, or `--inpaint` solving a hole) does not save the patch, since its normals would be missing or of two versions (a read that fails only while `--inpaint` scores a finished fill's support keeps the fill, its support flags withheld as `not_scored`), and `vc_gen_umbilicus` and `vc_ngrids --fit-normals` exit with an error without writing their output (`vc_ngrids --vis-ply`, which reads every path in its crop, reads slices whole, as without the option); a slice is never read whole in its place partway through. A slice that is not on the server is an empty region, as without the option. A new trace reads the slice as it is then. What range-read slices hold in memory is kept under `VC_NORMAL_GRID_RANGE_MEMORY_BYTES` (default 1 GiB, for all of them in the process) by dropping the oldest ones nothing is using (a dropped slice is read back from its `.ranges` file); below that, results are the same as reading slices whole. One reader at a time, in any process, owns a `.ranges` file (a lock on one byte of the directory's `.owners.lock`) and is the only one to read or write it; another reader of that slice keeps what it fetches in memory. The files count against the remote cache's disk budget and free-space floor: a new or rewritten one is reserved before it is written, as downloads are, an append's growth is reserved until it is written and charged (and counted once when another process rebuilds the cache's index meanwhile), one left half-written by an interrupted run is removed or charged as left at the next start, and the cache does not evict a file while it is owned. `VC_NORMAL_GRID_RANGE_STATS=1` prints what was fetched when the run ends. Not available on Windows, where slices are always read whole.
- you must have an existing surface in the open project, or create one using the seeding widget

**Filling small holes on the command line**

When an Inpaint result drifts away from the traced edges of a hole, try a second
run with `"inpaint_rim_consensus": true` in the parameters file. Save it separately
and compare both surfaces against the scan. Use the native grid (`growth_scale`
zero) and set `normal_grid_path` to a streamed store or a local store with
`xy`, `xz` and `yz` directories. Slice spacing must be positive and at most
two volume voxels to resolve the one-voxel support threshold.

```sh
vc_grow_seg_from_seed -v prediction.zarr -p params.json \
    --resume input.tifxyz --resume-opt skip --inpaint \
    -t refined.tifxyz --segment-name refined
```

This experimental pass is off by default. It checks each newly filled vertex
against cubic curves fitted to the traced edges along the row, column and both
diagonals. Each span must cross at most 16 filled cells and have two traced
vertices at each end. All four estimates must agree on which way to move along
the local normal. The move is half the smallest suggested distance, capped at
four voxels and scaled by the fraction of the 5 × 5 neighborhood occupied by
weak or unsupported fills. The tracer then scores support on the resulting
geometry. Original vertices stay fixed. A proposed move that would make a
valid tifxyz vertex unreadable on reload is skipped.

The edges can give a misleading estimate near a fold. A correction can increase
the error, and agreement alone cannot establish that the fill stayed on the
same sheet.

**Using a second trace over a hole**

If another trace covers the missing area, run the command above with
`"inpaint_reference_path": "/path/to/other.tifxyz"` in the parameters file.
Leave `inpaint_rim_consensus` off. Both surfaces must use the same scan,
origin, axis order and voxel resolution. Grid rows and columns need not match.
There is no automatic registration or check of sheet identity. Use a single
surface per input and inspect the overlap on the scan first. The same native
grid and normal grid requirements apply to both options. A requested grid
level must exist.

For each newly filled four-connected hole the tracer looks for a closed
eight-neighbour rim. At least 80% of that rim must meet the other trace
within four voxels along the local normal. The tracer searches 16 voxels
in both directions at every filled vertex. There must be a single
intersection and its distance must be at most eight voxels. Both
ways of triangulating the reference must give depths within two voxels of
each other and normals aligned within 30 degrees, allowing either winding.
The rim matches and the interior must lie on the same connected set of
reference quads. Quads with an edge longer than 40 voxels are ignored.

The tracer moves only the filled vertices, by 75% of the mean depth along
the normal, at most six voxels. If a check fails or a move risks turning
over an adjacent triangle, the entire hole keeps the standard fill. Check
`inpaint_reference` in the output `meta.json` for accepted and skipped holes
and the number of vertices moved. The `large_disagreements` count identifies
holes skipped at the eight-voxel check. For every skipped hole, `review`
gives its zero-based top-left `row` and `column`, bounding box dimensions
in grid cells, filled cell count and reason. Use these coordinates to
inspect a `large_disagreement` or an otherwise `unverified` match.
Support is scored on the final geometry.
Keep the standard result for comparison. Nearby layers can pass these
geometric checks, so verify the result against the CT slices and fibres.

**methods**

there are two main ways to influence growth of a segmentation:
- mesh deformation (done by simply clicking near the segmentation to pull its vertices)
- correction points

these can be used together, or independently -- the mesh deformation at times creates some undesirable geometry, so it's recommended for now to stick mostly with correction points, but this is something we're continuing to work on. 

**useage**

1. open a project and attach its object store
2. click on the surface you want to edit in the surface panel
3. ensure `enable editing` is checked
4. ensure the mode is set to `corrections`
5. inspect the patch and see if there are any areas that have strayed from the correct path and require corrections
   6. if you find one , press `T` to begin a new point collection. each point collection is itself a single "correction". The first point you place is "special" and should be placed on the spot where the patch strayed off course, and the remaining should be placed on the path that the patch should have followed. ![correction_points.png](correction_points.png)
   7. find any other areas to correct (if they exist) and press `T` again to create a new collection
   8. if you desire , you can deform the mesh by clicking near the segmentation line , the mesh should "pull" towards the clicked location
9. once you've completed all your corrections, set the number of `steps` (aka generations) you would like to grow, the directions you'd like to grow in , and any z limits you may want to apply. 
10. click the `grow` button , and the patch will grow for that number of generations. i'd stick with a small number of steps for now, likely somewhere between 5-20, as its easier to correct a small error than one that has gone on for some time
11. repeat steps 9-10 until you feel like stopping. Edits, corrections and growth are committed to the surface in the store as you go; its revision history replaces backups.

**manual fill and grow**

The surface growth method dropdown has two manual methods:

- **Manual Fill**: press Shift+E to start, then use the crosshair to select a fill. The panel includes the yellow-line modes (including Cross-fill) and Thin-plate spline / Tracer inside fill.
- **Manual Grow**: use the edge-extension buttons, or press Shift+E and use keys 1–4 or Shift+drag along an edge. The panel includes normal projection and streamline integration options. Moving over the surface does not show a fill crosshair.

For Manual Grow, the **Volume** selector under Surface Growth lists the package volumes and selects the CT source for both projection and streamline integration. It shares the source selection with Tracer without changing the displayed volume. Selection is locked while an extension is computing; changing it afterward affects the next extension. With sheet following disabled, straight extensions do not read volume data.

**Workers** in the Manual Grow panel sets the maximum number of parallel growth lines (1–256, default 8). The setting is saved and applies to the next extension; actual concurrency is limited by available hardware threads and the number of lines. It is locked while growth is computing.

Manual Grow caches up to 512 MiB of filtered structure-tensor patches for substep and streamline queries (previously about 27 MiB). Container overhead and in-flight worker data are additional.

Both methods share preview correction, Apply & Exit, and Cancel. Existing saved Manual Add selections open as Manual Fill.

The UI regression test checks method selection, control visibility, extension-button dispatch, and saved settings. From `volume-cartographer`, with an existing test-enabled build:

```sh
ninja -C build VC3D test_manual_growth_panel test_manual_add_extend
ctest --test-dir build -R '^(manual_growth_panel|manual_add_extend)$' --output-on-failure
```
