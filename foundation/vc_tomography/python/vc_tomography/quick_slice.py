"""A quick look at one scan: a few slices of a helical scan (or of one tile of a mosaic) alone, at full resolution.

    python -m vc_tomography.quick_slice MASTER --out DIR [--slice 0.5 ...] [--row-time-us US | --measure-row-time]
                                        [--filters TEXT] [--set KEY=VALUE ...] [--device cuda|cpu] [--stream_dir DIR]

MASTER is the scan's master file, on disk or remote (vc_tomography/remote.hpp: an S3 address, or
sftp://user@host/path with the password in VC_TOMOGRAPHY_SFTP_PASSWORD). A remote scan is read by byte ranges:
of each frame only the rows a slice needs, nothing written to disk. The scan may still be being recorded
(docs/calibration.md): the slices are then of the frames recorded so far.

Steps, each with its time:
  1. the geometry calibration of the scan alone (`vc_tomography_calibration geometry MASTER`), kept as
     DIR/geometry.json and reused for the same completed scan and calibration settings.
     --share-detector-with MASTER fits a common map with a second independent helix. The rows' timing (the camera's rolling shutter) is taken as none
     unless --row-time-us gives it or --measure-row-time asks for it to be measured, which needs a ring refill
     among the frames and fails without one; without it the outer part of a slice is smeared by up to about the
     angle of one frame. No detector map is solved (--map-order 0): the views of one scan alone do not determine
     one (on a tile of BM18's 1.7 um mosaic of 2026-12-01 a third-order map moved the axis by 350 columns).
  2. the scan's darks and flats, reduced once (DIR/cal).
  3. each slice: DIR/slice_<number>.tiff (float32, 1 / cm) and a .png beside it (0.5 to 99.5 percentile).

A remote scan is not read whole: the calibration and the slices use --turns turns of the helix (default 2.5)
around the first --slice, taken as a fraction of the helix, and the further slices lie within those turns.

--slice: where in the range of slices that can be made, 0 (first) to 1 (last); default 0.5. The disc is centred
on the scan's rotation axis. For a mosaic's tile the rows end inside the sample, so the slice carries a slow
shading; neighbouring tiles are not used (see docs/reconstruction.md, "BM18 mosaic").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _say(text):
    print(text, flush=True)


def _fetched(before):
    """what was requested from a remote location since `before` (remote_counts), as text for a step's line"""
    import vc_tomography
    after = vc_tomography.remote_counts()
    if after["requests"] == before["requests"]:
        return ""
    return f", {(after['bytes'] - before['bytes']) / 1e9:.2f} GB fetched in {after['requests'] - before['requests']} requests"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("master")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice", type=float, nargs="+", default=[0.5], dest="slices")
    ap.add_argument("--row-time-us", type=float, default=0.0, help="microseconds per stored row (signed); default 0: none")
    ap.add_argument("--map-order", type=int, help="order of the detector map (default 3 with a shared detector, 0 otherwise)")
    ap.add_argument("--share-detector-with", help="independent helix master with the same detector setup at another axis offset")
    ap.add_argument("--measure-row-time", action="store_true", help="measure the rows' timing from a ring refill among the frames")
    ap.add_argument("--filters", default=None, help='a filter chain, e.g. "paganin(delta_beta=200)"; default: the ramp filter alone')
    ap.add_argument("--angle-subset", default=None, help='interleaved projection subset, e.g. "0/4" for 4x faster preview')
    ap.add_argument("--angle-bin", type=int, default=1, help="average groups of B temporally adjacent projections into one angular bin (default 1)")
    ap.add_argument("--margin", type=int, default=None, help="explicit filter margin override in rows (e.g. 16 for fast Paganin preview)")
    ap.add_argument("--preset", choices=("default", "fast"), default="default", help='calibration preset ("fast" uses sparse preview plan)')
    ap.add_argument("--no-check-blocked", action="store_true", help="skip scanning frames for rows blocked across the whole width")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a reconstruction parameter (may be repeated)")
    ap.add_argument("--turns", type=float, default=2.5, help="of a remote scan, the turns of the helix around the first slice that are read at all (0: every turn)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream_dir", default=None)
    a = ap.parse_args(argv)
    if a.map_order is None:
        a.map_order = 3 if a.share_detector_with else 0

    import numpy as np
    import tifffile
    from vc_reader import write_image

    import vc_tomography
    from . import _core, bliss, geometry, mosaic

    os.makedirs(a.out, exist_ok=True)
    cal_dir = os.path.join(a.out, "cal")
    if vc_tomography.is_remote(a.master):
        vc_tomography.set_stream_directory(a.stream_dir or os.path.join(a.out, "stream"))
    t_all = time.time()
    t = time.time()
    scan = bliss.open_scan(a.master)
    _say(f"scan {scan.name}: {scan.n_proj} projections of {scan.frame_shape[0]} x {scan.frame_shape[1]}, pixel {scan.pixel_size_m * 1e6:.4f} um"
         + (", STILL BEING RECORDED (these are its frames so far)" if scan.being_recorded else "") + f"  [{time.time() - t:.1f} s]")

    # A remote scan: only the turns of the helix around the slice are read (and waited for). The other projection
    # files are left out, as a partial copy on disk would lack them; the slices that can be made are those turns'.
    if vc_tomography.is_remote(a.master):
        hidden = []
        if a.turns > 0:
            files = list(scan.projections.files)
            fi = np.asarray(scan.projections.file_index)
            z = np.asarray(scan.z_translation_m)
            ang = np.asarray(scan.unwrapped_angles_deg)
            moving = np.nonzero(np.abs(np.gradient(z)) > 1e-9)[0]                 # the helix (the rest turns stand still)
            if moving.size:
                per_turn = 360.0 / max(abs(float(np.median(np.diff(ang[moving])))), 1e-9)
                centre = moving[0] + min(max(a.slices[0], 0.0), 1.0) * (moving[-1] - moving[0])
                half = 0.5 * a.turns * per_turn
                lo, hi = max(moving[0], centre - half), min(moving[-1], centre + half)
                lo, hi = (max(moving[0], hi - 2 * half), hi) if hi == moving[-1] else (lo, min(moving[-1], lo + 2 * half))
                keep = set(fi[int(lo):int(hi) + 1].tolist())
                hidden.extend(files[k] for k in range(len(files)) if k not in keep)
                _say(f"remote scan: frames {int(lo)} .. {int(hi)} of the projections ({a.turns:g} turns of the helix around the slice, {len(keep)} files) are read; {len(hidden)} files are left out (--turns)")
        if os.path.exists(os.path.join(cal_dir, f"darks_flats_{scan.name}.bin")):
            hidden.extend(list(scan.darks.files) + [f for fl in scan.flats for f in fl.files])
        if hidden:
            vc_tomography.hide_remote_files(hidden)

    donor = bliss.open_scan(a.share_detector_with) if a.share_detector_with else None
    limited = vc_tomography.is_remote(a.master) and a.turns > 0
    request = dict(master=scan.master, frames=scan.n_proj, row_time_us=None if a.measure_row_time else a.row_time_us,
                   donor=donor.master if donor else None, donor_frames=donor.n_proj if donor else None,
                   order=a.map_order, preset=a.preset, check_blocked=not a.no_check_blocked,
                   turns=a.turns if limited else None, centre=a.slices[0] if limited else None)
    cal = None
    for name in ("geometry.json", "quick_geometry.json"):
        cal_path = os.path.join(a.out, name)
        if not os.path.exists(cal_path):
            break
        with open(cal_path) as source:
            saved = json.load(source)
        if "quick_slice_request" not in saved:
            continue  # preserve manually supplied and older geometry files
        if saved["quick_slice_request"] == request and not scan.being_recorded and not (donor and donor.being_recorded):
            cal = saved
        break
    else:
        raise FileExistsError("Both geometry files contain external calibrations. Choose another --out directory.")
    if cal is None:
        t = time.time()
        before = vc_tomography.remote_counts()
        _say("1. geometry calibration (layout, rows' timing, comparisons, solve) ...")
        cal = geometry.calibrate_geometry([scan.master], row_time=None if a.measure_row_time else a.row_time_us * 1e-6, device="auto" if a.device == "cuda" else a.device,
                                          log=_say, order=a.map_order, cache_dir=cal_dir, preset=a.preset, check_blocked=not a.no_check_blocked,
                                          share_detector_with=donor.master if donor else None)
        cal["quick_slice_request"] = request
        geometry.save(cal, cal_path)
        _say(f"1. geometry calibration done in {time.time() - t:.0f} s{_fetched(before)} -> {cal_path}")
    else:
        _say(f"1. geometry calibration read from {cal_path}")
    label = cal["layout"]["scans"][0]["name"]

    params = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        params[k] = _core.parse_value(v) if hasattr(_core, "parse_value") else v
    if a.filters:
        params["filters"] = a.filters
    if a.angle_subset:
        params["angle_subset"] = a.angle_subset
    if a.angle_bin > 1:
        params["angle_bin"] = a.angle_bin
    if a.margin is not None:
        params["margin"] = a.margin
    t = time.time()
    before = vc_tomography.remote_counts()
    _say("2. darks, flats and the tile's terms ...")
    rec, d = mosaic.tile_reconstructor(scan.master, cal, label, device=a.device, params=params or None, cache_dir=cal_dir, log=_say)
    lo, hi = rec.info["doable"]
    _say(f"2. done in {time.time() - t:.0f} s{_fetched(before)}: slices {lo} .. {hi - 1} can be made, rotation axis at {d['rot_center']:.2f}")

    for k, f in enumerate(a.slices):
        h = int(round(lo + min(max(f, 0.0), 1.0) * (hi - 1 - lo)))
        t = time.time()
        before = vc_tomography.remote_counts()
        sl = np.asarray(rec.reconstruct(h, h + 1)[0], np.float32)
        after = vc_tomography.remote_counts()
        name = os.path.join(a.out, f"slice_{h:06d}")
        tifffile.imwrite(name + ".tiff", sl)
        v0, v1 = np.percentile(sl[::4, ::4], [0.5, 99.5])
        write_image(name + ".png", np.clip((sl - v0) / max(v1 - v0, 1e-12) * 255.0, 0, 255).astype(np.uint8))
        fetched = f", {(after['bytes'] - before['bytes']) / 1e9:.2f} GB in {after['requests'] - before['requests']} requests" if after["requests"] > before["requests"] else ""
        _say(f"3. slice {k + 1} of {len(a.slices)}: number {h} ({sl.shape[0]} x {sl.shape[1]}) in {time.time() - t:.0f} s{fetched} -> {name}.tiff")
    _say(f"done in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
