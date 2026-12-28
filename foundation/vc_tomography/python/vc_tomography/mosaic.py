"""A mosaic: one tile reconstructed alone, or all tiles as one slice.

A mosaic is scans of one sample at several places on the rotation stage (tiles), each a helix with the rotation
axis inside the detector. `tile_reconstructor` makes a vc_tomography reconstructor of one tile;
`canvas_reconstruction` reconstructs the whole mosaic as one slice by full-width filtered backprojection, from a geometry
calibration that holds the tiles' places.

`cal` is a geometry calibration of the tiles (`geometry.calibrate_geometry`, `vc_tomography_calibration geometry`:
"model": "joint") and `label` the tile as that calibration's layout names it: the tile is reconstructed under its
own parameters (axis column and its slope, axial scale, the roll, the rotation stage's motion within a turn, the
map, the rows' timing), its place, height and rotation against the anchor left out, and the slice h holds the
model's height z = h + row_origin of the sample as the tile holds it. The pixel at (x, y) from the slice's centre
is the model's (x, -y) from the tile's rotation axis.

The frames may be a partial copy (only the frames named are read) and stored as JPEG 2000; they can be read at a
half, a quarter or an eighth (`reduce`), or in bins of b x b stored pixels, each the bin's mean (`bin`).
"""
from __future__ import annotations


def tile_reconstructor(master, cal, label, device="cuda", params=None, row_origin=None, weight=None, cache_gb=0.0, reduced=None, log=print, cache_dir=None, reduce=0, projections=None, bin=1):
    """A reconstructor (vc_tomography SliceReconstructor) of one tile alone, on a geometry calibration `cal` of the tiles
    ("model": "joint"; label: the tile's name in its layout): the detector map, the pose and the angle of every frame,
    the rows' timing. The tile's own frame: the slice's centre is the tile's rotation axis; only the helix frames on
    disk are used. The first step towards reconstructing a mosaic; the intensity side is the pair pipeline's (the scan's own
    darks and flats by the ring current, a weight map from the flats with a taper at the detector's far edge and
    across the axis), and nothing knows yet that every ray passes through sample the tile does not see.

    params: reconstruction parameters over the defaults here (fbp, the ramp filter alone, sharpness weighting auto:
    measured from the raw flats, off with a store's flats or reduced or binned frames).
    row_origin: moves the slices' numbering (rows); None numbers the slices from the record's height of this tile's middle
    frame on disk (the slice (rows - 1) / 2 is then about what the middle row saw there). Tiles that are to be
    compared slice by slice must be given one value (the result's "row_origin" of the first).
    weight: a function (weight map (rows, cols)) -> weight map, to reconstruct from part of the detector.
    reduced: the "reduced" of an earlier call for this tile (its darks and flats as reduced then).
    cache_dir: the reduced darks and flats are kept there (calibration.reduced_darks_flats): reducing them is
    46 s of a tile's start, reading them back 0.3 s.
    reduce: 1, 2 or 3 reconstructs at a half, a quarter, an eighth: the frames are read at the codestream's own
    lower resolution (RawReader(reduce=): decoding 3.4, 12 and 44 times faster), the darks and flats taken
    through the same low-pass (calibration.at_resolution), and the whole geometry divided by 2^reduce, nothing
    added: slice h of a reduced reconstruction is slice h 2^reduce of the full one, and its pixel at (x, y) from
    the axis is the full one's at (x, y) 2^reduce from the axis. The result's rot_center is the detector column
    of the axis in reduced pixels. The default slice extends to the farther detector edge. row_origin stays in stored rows.
    projections: the tile's group of a projection store (STORE.zarr/<tile>, made by vc_tomography_projections_zarr): the
    helix frames are read from its level `reduce` instead of the detector's files (values within one count of those). Darks
    and flats are read from the detector's files where those are on disk, and otherwise from the store's level.
    bin: b > 1 (reduce 0) reads the frames in bins of b x b stored pixels, each the bin's mean (RawReader(bin=)), the
    darks and flats binned the same way (calibration.binned_images) and the weight map formed on the binned grid
    (no `weight` function then). A binned pixel sits at the middle of its bin: the geometry's position p is the
    binned (p - (b - 1) / 2) / b, so slice h of a binned reconstruction is the full one's slice h b + (b - 1) / 2.
    Returns (reconstructor, dict(rot_center, frames, scan, terms, row_origin, reduced, reduce, bin, params)).
    (vc_tomography::tile_reconstructor, vc_tomography/reconstruction.hpp)"""
    import json

    from . import _core
    return _core.tile_reconstructor(str(master), cal if isinstance(cal, str) else json.dumps(cal, default=float), str(label), device,
                                    json.dumps(params or {}, default=float), row_origin, weight, float(cache_gb), reduced, str(cache_dir or ""),
                                    int(reduce), log, str(projections or ""), int(bin))     # vc_tomography::tile_reconstructor


def measure_reference(projections, cal, reference, slices, out=None, slack=200, rows=24, ratio=True, iterations=30, **kw):
    """Where a reference stands against a mosaic (canvas_reconstruction's `reference`), measured at the mosaic's
    `slices` from the tiles' rows and its own: its place, its pixel ratio and its height are those at which the
    relation between its values and the tiles' leaves the least residual (MosaicReconstruction::measure_reference in
    vc_tomography/mosaic.hpp). It starts from what `reference` gives, else `cal` holds, else the records say; slack:
    how far its place may move from there [px of the mosaic's frames]; rows: heights of the reference tried either
    side of where it starts. kw: as canvas_reconstruction takes (params: the projection filters the slices will be
    reconstructed with).

    Returns {"slices": one measurement per slice, "calibration": the mosaic's calibration text with the mean written
    into it as "reference"}; with `out` that text is written there, and canvas_reconstruction(projections, out,
    reference=dict(cal=...)) then takes the reference from where it was measured."""
    from . import _core
    rec = canvas_reconstruction(projections, cal, reference=dict(reference, slack=slack), **kw)
    found = rec.measure_reference([int(h) for h in slices], int(rows), bool(ratio), int(iterations))
    if out is not None:
        _core.geometry_calibration_save(found["calibration"], str(out))
    return found


def canvas_reconstruction(projections, cal=None, device="cuda", params=None, reduce=0, projection_store=None, cache_dir=None, taper=0, levels=True, keep_tiles=False, log=print, rebin_angles="exposure", bin=1,
                          reference=None, tile_family=None):
    """Reconstruct the whole mosaic with full-width filtered backprojection.
    Each tile's pipeline supplies measured rows in calibrated coordinates. The default uses all tiles
    for coarse structure and weights their fine detail by the exposure travel at each region's centre.

    cal: the joint geometry calibration of the mosaic's tiles (vc_tomography_calibration geometry on all of them:
    every scan's d and height against the anchor; a file with every place at nothing is refused), as text, a dict
    or a path. Omit cal and give tile_family and cache_dir to calibrate all <tile_family>_T<ring>-<position>
    folders together and reuse their geometry.json on subsequent runs.
    projections: the folder of the tiles' scan folders (a master is taken from there when the calibration names it
    elsewhere). params: reconstruction parameters (filters, backprojector="fbp(...)", z_interp, ...). reduce,
    projection_store: frames at a half, a quarter or an eighth, from a projection store. bin: b > 1 reads every tile's
    frames in bins of b x b stored pixels, their mean (tile_reconstructor's bin). taper: stored columns at either
    end of a tile's rows over which its weight falls to nothing (default 0, off). levels: one additive level per tile and slice from the
    rays two tiles share. keep_tiles: every tile's reconstructor kept between chunks (faster; each holds device memory).

    Each tile uses angle_interp="nearest" even if params specifies "views". Repeated turns contribute to
    one row per angular bin before the canvas receives them. Standalone FBP can keep the turns separate.
    rebin_angles: interpolate measured rows and weights at fixed canvas column onto a common angular grid
    before backprojection. False selects the direct folded blend. True uses two linear passes. "linear" or "lanczos3" use one angular interpolation
    with the calibrated in-plane fan when beam_divergence is enabled. "measured" aligns tiles
    to the measured mean angle of each view and backprojects both halves of the turn. The default
    "exposure" uses this grid and preferentially weights views with short exposure travel for
    fine detail in each tile disc. It uses ordinary measured-angle FBP when gates are unavailable.

    reference: a scan of the whole sample on another detector at a coarser pixel, recorded in the same session, whose
    rays complete the tiles' (vc_tomography/mosaic.hpp, "a reference"): a dict with `cal` (its own joint geometry
    calibration: text, a dict or a path) and optionally `projections` (the folder of its scan folder), `scan` (its
    name in that calibration; default its anchor), and where it stands: `ax`, `ay` (where its rotation axis passes
    through the canvas [px of the mosaic's frames]), `pixel_ratio` (its pixel over the mosaic's), `height_um` (its
    heights against the mosaic's). What is not given of these is taken from `cal` where measure_reference wrote it
    ("reference"), else from the records, which do not measure it (the motors, the pixel sizes, the two detectors'
    middle rows at one height). Further `slack` (how far measure_reference may move its place [px]), `taper` (columns
    at either end of its rows), `share` (its weight, of a tile's), `curve` (False: a gain alone relates it to the
    tiles), `air`. Frames at full resolution, rebin_angles "measured" or "exposure". Where it stands and what relates
    its values to the tiles' are in .info() and .relations (per slice of the last chunk).

    Returns the reconstruction: .doable (slices [lo, hi)), .size (canvas pixels a side), .pixel_size_m, .info() (JSON
    text: the tiles' places on the canvas among it), .reconstruct(h_lo, h_hi, roi=None, debug=False) -> (n, ny, nx)
    float32 in 1 / cm with pixel (row, col) = (half + Y, half + X), and of the last chunk .levels and .angle_spread."""
    import json
    import os

    from . import _core
    if cal is None:
        text = ""
    elif isinstance(cal, dict):
        text = json.dumps(cal, default=float)
    elif isinstance(cal, (str, os.PathLike)) and os.path.exists(cal):
        with open(cal) as f:
            text = f.read()
    else:
        text = str(cal)
    if reference is not None:
        reference = dict(reference)
        rcal = reference.pop("cal")
        if isinstance(rcal, dict):
            reference["geometry"] = json.dumps(rcal, default=float)
        elif isinstance(rcal, (str, os.PathLike)) and os.path.exists(rcal):
            with open(rcal) as f:
                reference["geometry"] = f.read()
        else:
            reference["geometry"] = str(rcal)
        if "projections" in reference:
            reference["projections"] = str(reference["projections"])
    return _core.MosaicReconstruction(str(projections), text, device, json.dumps(params or {}, default=float), int(reduce), str(projection_store or ""), str(cache_dir or ""),
                                      int(taper), bool(levels), bool(keep_tiles), log, bool(rebin_angles),
                                      rebin_angles if isinstance(rebin_angles, str) else "two_pass", int(bin), reference, str(tile_family or ""))
