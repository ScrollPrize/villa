"""A quick look at one scan: a few slices of a helical scan (or of one tile of a mosaic) alone, at full resolution.

    python -m vc_tomography.quick_slice MASTER --out DIR [--slice 0.5 ...] [--row-time-us US | --measure-row-time]
                                        [--filters TEXT] [--set KEY=VALUE ...] [--device cuda|cpu] [--stream_dir DIR]

MASTER is the scan's master file, on disk or remote (vc_tomography/remote.hpp: an S3 address, or
sftp://user@host/path with the password in VC_TOMOGRAPHY_SFTP_PASSWORD). A remote scan is read by byte ranges:
of each frame only the rows a slice needs, nothing written to disk. The scan may still be being recorded
(docs/calibration.md): the slices are then of the frames recorded so far.

Steps, each with its time:
  1. the geometry calibration of the scan alone (`vc_tomography_calibration geometry MASTER`), kept as
     DIR/geometry.json and used again by a later call. Remove the file after a scan in progress has grown: a
     calibration places the frames it saw. The rows' timing (the camera's rolling shutter) is taken as none
     unless --row-time-us gives it or --measure-row-time asks for it to be measured, which needs a ring refill
     among the frames and fails without one; without it the outer part of a slice is smeared by up to about the
     angle of one frame. No detector map is solved (--map-order 0): the views of one scan alone do not determine
     one (on a tile of BM18's 1.7 um mosaic of 2026-12-01 a third-order map moved the axis by 350 columns).
  2. the scan's darks and flats, reduced once (DIR/cal).
  3. each slice: DIR/slice_<number>.tiff (float32, 1 / cm) and a .png beside it (0.5 to 99.5 percentile).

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("master")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice", type=float, nargs="+", default=[0.5], dest="slices")
    ap.add_argument("--row-time-us", type=float, default=0.0, help="microseconds per stored row (signed); default 0: none")
    ap.add_argument("--map-order", type=int, default=0, help="order of the detector map's polynomial; default 0: no map (one scan's own views do not determine one)")
    ap.add_argument("--measure-row-time", action="store_true", help="measure the rows' timing from a ring refill among the frames")
    ap.add_argument("--filters", default=None, help='a filter chain, e.g. "paganin(delta_beta=200)"; default: the ramp filter alone')
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a reconstruction parameter (may be repeated)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream_dir", default=None)
    a = ap.parse_args(argv)

    import numpy as np
    import tifffile
    from PIL import Image

    import vc_tomography
    from . import _core, bliss, geometry, mosaic

    os.makedirs(a.out, exist_ok=True)
    if vc_tomography.is_remote(a.master):
        vc_tomography.set_stream_directory(a.stream_dir or os.path.join(a.out, "stream"))
    t_all = time.time()
    t = time.time()
    scan = bliss.open_scan(a.master)
    _say(f"scan {scan.name}: {scan.n_proj} projections of {scan.frame_shape[0]} x {scan.frame_shape[1]}, pixel {scan.pixel_size_m * 1e6:.4f} um"
         + (", STILL BEING RECORDED (these are its frames so far)" if scan.being_recorded else "") + f"  [{time.time() - t:.1f} s]")

    cal_path = os.path.join(a.out, "geometry.json")
    if not os.path.exists(cal_path):
        t = time.time()
        _say("1. geometry calibration (layout, rows' timing, comparisons, solve) ...")
        cal = geometry.calibrate_geometry([scan.master], row_time=None if a.measure_row_time else a.row_time_us * 1e-6, device="auto" if a.device == "cuda" else a.device,
                                          log=_say, order=a.map_order)
        geometry.save(cal, cal_path)
        _say(f"1. geometry calibration done in {time.time() - t:.0f} s -> {cal_path}")
    else:
        _say(f"1. geometry calibration read from {cal_path}")
    cal = json.load(open(cal_path))
    label = cal["layout"]["scans"][0]["name"]

    params = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        params[k] = _core.parse_value(v) if hasattr(_core, "parse_value") else v
    if a.filters:
        params["filters"] = a.filters
    t = time.time()
    _say("2. darks, flats and the tile's terms ...")
    rec, d = mosaic.tile_reconstructor(scan.master, cal, label, device=a.device, params=params or None, cache_dir=os.path.join(a.out, "cal"), log=_say)
    lo, hi = rec.info["doable"]
    _say(f"2. done in {time.time() - t:.0f} s: slices {lo} .. {hi - 1} can be made, rotation axis at {d['rot_center']:.2f}")

    for k, f in enumerate(a.slices):
        h = int(round(lo + min(max(f, 0.0), 1.0) * (hi - 1 - lo)))
        t = time.time()
        before = vc_tomography.remote_counts()
        sl = np.asarray(rec.reconstruct(h, h + 1)[0], np.float32)
        after = vc_tomography.remote_counts()
        name = os.path.join(a.out, f"slice_{h:06d}")
        tifffile.imwrite(name + ".tiff", sl)
        v0, v1 = np.percentile(sl[::4, ::4], [0.5, 99.5])
        Image.fromarray(np.clip((sl - v0) / max(v1 - v0, 1e-12) * 255.0, 0, 255).astype(np.uint8)).save(name + ".png")
        fetched = f", {(after['bytes'] - before['bytes']) / 1e9:.2f} GB in {after['requests'] - before['requests']} requests" if after["requests"] > before["requests"] else ""
        _say(f"3. slice {k + 1} of {len(a.slices)}: number {h} ({sl.shape[0]} x {sl.shape[1]}) in {time.time() - t:.0f} s{fetched} -> {name}.tiff")
    _say(f"done in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
