"""Inspect and provisionally snap an existing Offset fit onto bright CT ridges.

lasagna-offset-ct-snap --start START.tifxyz --fit FIT.tifxyz --offset 1 --ct VOLUME.zarr/0 --roi X0 Y0 Z0 X1 Y1 Z1 --out OUT.tifxyz

The start/fit grids must be dense and registered to the CT at the correct scale.
An explicit tifxyz mask is honored: a hole in either input rejects the dense input.
ROI bounds are exact, half-open XYZ eligibility bounds. Block-aligned CT I/O and
trilinear interpolation can use a halo; it never expands the delivery domain.
The raw CT allocation limit is 512 MiB by default, not a peak-memory guarantee.

Exit 0: provisional local gap-vote and final-mesh checks passed, winding unverified.
Exit 4: an experimental fallback delivered a provisional placement; inspect it.
Exit 2: refused, with a complete empty tifxyz and a report explaining the refusal.
Exit 3: bad input, inaccessible CT, or publication error; inspect the named
output before retrying after an I/O error. A complete pre-existing output is never
replaced. TIFFs and report are staged, metadata is last, and an atomic no-replace
rename publishes the whole directory. SIGTERM/SIGKILL before the rename leave no
readable final output; a hidden staging directory can remain after SIGKILL.

Remote CT locators are redacted, including their path/query/userinfo/fragment;
reader error bodies are withheld. Report fields include the crop array hash,
local vote counts, final coverage and edge lengths; winding_verified and
registration_verified are always False. Dimensions alone do not prove registration.

--fallback-march, --repair-start-pockets, --smooth-within-paper and --auto-orient
are experimental. The default 4-voxel smoothing clamp bounds actual displacement
from the unsmoothed input and preserves its tangential component; the complete
movement segment must stay in the interpolated bright core. New or worsened
long edges roll the smoothing iteration/pocket transaction back. These are local
geometry guards, not proof of physical paper identity. See docs/offset_ct_snap.md.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

def _engine():
	# Surface I/O and CLI help work without loading the numerical kernels.
	global ocs
	if "ocs" not in globals():
		from importlib import import_module
		ocs = import_module(".offset_ct_snap", __package__) if __package__ else import_module("offset_ct_snap")
	return ocs


def __getattr__(name):
	if name == "ocs":  # Historical access to the underlying engine module.
		return _engine()
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

BLOCK = 128


class InputError(Exception):
	"""Bad input, failed local checks, or an output I/O failure (see diagnostics)."""


def read_surface(path) -> tuple[np.ndarray, dict]:
	from vc_reader import tifxyz
	p = Path(path)
	if not p.is_dir():
		raise InputError(f"{p} is not a tifxyz folder")
	try:
		surf = tifxyz.read(p, mask=True)
	except Exception as err:
		raise InputError(f"{p}: cannot be read as tifxyz ({err})") from err
	if not np.asarray(surf.valid, dtype=bool).all() or not np.isfinite(np.asarray(surf.xyz)).all():
		raise InputError(f"{p}: the grid has absent vertices; pass a window where every vertex is present")
	meta_file = p / "meta.json"
	meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
	return np.asarray(surf.xyz, dtype=np.float64), meta


def safe_ct_location(location: str) -> str:
	"""Remote locators are private: even a path can carry credentials."""
	try:
		u = urlsplit(str(location))
		if u.scheme.lower() in ("http", "https", "s3") or "://" in str(location):
			host = u.hostname or "remote"
			return f"{u.scheme.lower()}://{host}/[private-locator]"
	except ValueError:
		return "remote CT [private-locator]"
	return str(location)


def ct_crop(location: str, lo, hi, expect_shapes=(), max_bytes=512 * 1024**2) -> tuple[np.ndarray, np.ndarray, dict]:
	"""CT block covering [lo, hi] (xyz), extended to 128-voxel boundaries: (array indexed z, y, x; xyz origin; identity).

	expect_shapes: (name, base_shape_zyx) pairs taken from the surfaces; the array must have each of these shapes."""
	from vc_reader.reader import open_zarr
	label = safe_ct_location(location)
	try:
		src = open_zarr(location)
	except Exception as err:
		raise InputError(f"cannot open CT array {label} ({type(err).__name__}; remote diagnostics withheld)") from None
	try:
		shape = np.array([int(v) for v in src.shape])
		if len(shape) != 3 or (shape <= 0).any():
			raise InputError("the CT array must have three positive dimensions (z, y, x)")
		for name, want in expect_shapes:
			if [int(v) for v in want] != [int(v) for v in shape]:
				raise InputError(f"{name} base_shape_zyx differs from the CT: not the same volume")
		if np.dtype(src.dtype) != np.uint8:
			raise InputError("the CT thresholds require uint8 grey levels")
		lo = np.maximum(np.floor(np.asarray(lo) / BLOCK).astype(int) * BLOCK, 0)
		hi = np.minimum((np.floor(np.asarray(hi) / BLOCK).astype(int) + 1) * BLOCK, shape[::-1])
		if (hi <= lo).any():
			raise InputError("the requested CT crop is empty or outside the array")
		size = int(np.prod(hi - lo, dtype=object))
		if size > max_bytes:
			raise InputError(f"CT crop needs {size} raw bytes, exceeding the {max_bytes} byte limit; set --roi or explicitly increase --max-ct-mib")
		vol = np.ascontiguousarray(src[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])
		if vol.dtype != np.uint8 or tuple(vol.shape) != tuple((hi - lo)[::-1]):
			raise InputError("CT reader returned an unexpected dtype or crop shape")
		identity = {
			"location": label, "shape_zyx": [int(v) for v in shape], "chunks_zyx": [int(v) for v in src.chunks], "dtype": "uint8",
			"crop_sha256": hashlib.sha256(vol.tobytes()).hexdigest(), "raw_crop_bytes": size,
			"checked_against": [name for name, _ in expect_shapes] or "no surface states base_shape_zyx: shape not checked",
		}
	except InputError:
		raise
	except Exception as err:
		raise InputError(f"cannot read CT array {label} ({type(err).__name__}; remote diagnostics withheld)") from None
	finally:
		try:
			close = getattr(src, "close", None)
			if callable(close):
				close()
		except Exception:
			pass  # never echo a reader error body, including from close()
	return vol, lo.astype(float), identity


def _fsync_directory(path):
	fd = os.open(path, os.O_RDONLY)
	try:
		os.fsync(fd)
	finally:
		os.close(fd)


def _rename_noreplace(source, destination):
	"""Atomic directory publication that never replaces even an empty target."""
	libc = ctypes.CDLL(None, use_errno=True)
	if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
		fn = libc.renamex_np
		fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
		status = fn(os.fsencode(source), os.fsencode(destination), 0x00000004)  # RENAME_EXCL
	elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
		fn = libc.renameat2
		fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
		status = fn(-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # AT_FDCWD, RENAME_NOREPLACE
	else:
		raise InputError("atomic no-replace publication requires Linux renameat2 or macOS renamex_np")
	if status:
		err = ctypes.get_errno()
		if err in (errno.EEXIST, errno.ENOTEMPTY):
			raise InputError("the output destination already exists; it was preserved")
		raise InputError(f"atomic output publication failed (errno {err})")


@contextmanager
def _publication_lock(parent, name):
	import fcntl
	lock_path = parent / ("." + name + ".offset-ct-snap.lock")
	fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
	previous = {}
	def interrupted(signum, frame):
		raise SystemExit(128 + signum)
	try:
		try:
			fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
		except BlockingIOError:
			raise InputError("another writer is publishing this destination") from None
		if threading.current_thread() is threading.main_thread():
			for sig in (signal.SIGTERM, signal.SIGHUP):
				previous[sig] = signal.signal(sig, interrupted)
		yield
	finally:
		for sig, handler in previous.items():
			signal.signal(sig, handler)
		os.close(fd)
	# Keep the empty lock inode: unlinking it would allow split-lock races.


def _write_json(path, value):
	with path.open("x", encoding="utf-8") as f:
		json.dump(value, f, indent=2, allow_nan=False)
		f.write("\n"); f.flush(); os.fsync(f.fileno())


def write_surface(out_dir: Path, xyz: np.ndarray, state: np.ndarray, meta: dict, report: dict) -> None:
	"""Stage TIFFs, report and metadata; verify readback; publish atomically."""
	from vc_reader import images, tifxyz
	meta = dict(meta)
	valid = state > 0
	out = np.where(valid[..., None], xyz, -1.0).astype(np.float32)
	if out.shape != state.shape + (3,) or not np.isfinite(out).all():
		raise InputError("output coordinates must be finite and match the state grid")
	if valid.any():
		pts = out[valid]
		meta["bbox"] = [[float(v) for v in pts.min(0)], [float(v) for v in pts.max(0)]]
	else:
		meta["bbox"] = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]          # nothing delivered: the empty box of fit2tifxyz
	max_state = int(max(3, state.max())) if state.size else 3
	meta["extra_channels"] = [{"name": "snap_state", "file": "snap_state.tif", "dtype": "uint8", "range": [0, max_state]}]
	out_dir.parent.mkdir(parents=True, exist_ok=True)
	parent = out_dir.parent.resolve()
	destination = parent / out_dir.name
	try:
		with _publication_lock(parent, out_dir.name):
			if os.path.lexists(destination):
				raise InputError("the output destination already exists; it was preserved")
			with tempfile.TemporaryDirectory(prefix="." + out_dir.name + ".staging-", dir=parent) as tmp:
				stage = Path(tmp)
				arrays = {name: np.ascontiguousarray(out[..., k]) for k, name in enumerate(("x.tif", "y.tif", "z.tif"))}
				arrays["snap_state.tif"] = np.ascontiguousarray(state.astype(np.uint8))
				for name, array in arrays.items():
					images.write_tiff(str(stage / name), array, compression=None)
					with (stage / name).open("rb") as f:
						os.fsync(f.fileno())
				report["artifact_array_sha256"] = {name: hashlib.sha256(array.tobytes()).hexdigest() for name, array in arrays.items()}
				meta["offset_ct_snap"] = {k: v for k, v in report.items() if k != "params"}
				_write_json(stage / "snap_report.json", report)
				_write_json(stage / "meta.json", meta)  # reader entry point, always last
				readback = tifxyz.read(stage, mask=True)
				if not np.array_equal(np.asarray(readback.valid), valid) or not np.array_equal(np.asarray(readback.xyz)[valid], out[valid]):
					raise InputError("staged tifxyz readback differs from the delivered coordinates")
				for name, expected in arrays.items():
					actual = np.ascontiguousarray(np.asarray(images.read(str(stage / name))))
					if not np.array_equal(actual, expected):
						raise InputError("staged TIFF readback differs from the delivery")
				_fsync_directory(stage)
				_rename_noreplace(stage, destination)
				_fsync_directory(parent)
	except (OSError, ValueError) as err:
		raise InputError(f"output publication failed ({type(err).__name__}); inspect the destination before retrying") from None


def output_scale(fit_meta: dict, subdivision: int, grid_step_out: float) -> list[float]:
	"""Nominal scale of the refined grid: the fit's declared scale times the subdivision of each fit interval.

	The fit exporter records the grid's nominal spacing; the mean 3D edge length of the start mesh can differ
	from it, so it is used only when the fit declares no scale."""
	if "scale" not in fit_meta:
		return [1.0 / grid_step_out, 1.0 / grid_step_out]
	scale = fit_meta["scale"]
	if (not isinstance(scale, (list, tuple)) or len(scale) != 2
			or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v > 0 for v in scale)):
		raise InputError("--fit meta.json scale must be two finite positive numbers")
	return [float(v) * int(subdivision) for v in scale]


def mesh_metrics(xyz, valid, threshold=8.0):
	"""4-connected edge lengths on the serialized grid, never across holes."""
	lengths = []
	for axis in (0, 1):
		a, b = [slice(None)] * 2, [slice(None)] * 2
		a[axis], b[axis] = slice(0, -1), slice(1, None)
		a, b = tuple(a), tuple(b)
		lengths.append(np.linalg.norm(xyz[b] - xyz[a], axis=-1)[valid[a] & valid[b]])
	edges = np.concatenate(lengths)
	return {"valid_neighbor_pairs": int(len(edges)), "neighbor_pairs_gt_8_vox": int((edges > threshold).sum()),
		"long_edge_threshold_vox": float(threshold), "max_neighbor_distance_vox": float(edges.max()) if len(edges) else None}


def run(args) -> int:
	out_dir = Path(args.out)
	if out_dir.exists():
		raise InputError(f"{out_dir} already exists; an existing surface is never overwritten")
	if args.offset not in (1.0, -1.0):
		raise InputError("--offset must be +1 or -1")
	if getattr(args, "winding_field", None) is not None:
		_engine().oriented_winding_flow.require_normal_sampler()
	start, start_meta = read_surface(args.start)
	fit, meta = read_surface(args.fit)
	output_scale(meta, 1, 1.0)  # refuse a malformed fit scale before reading the CT
	if getattr(args, "winding_field", None) and any(float(m.get("export_coordinate_scale", 1.0)) != 1.0 for m in (start_meta, meta)):
		raise InputError("--winding-field is sampled in Lasagna base voxels: export --start and --fit with export_coordinate_scale 1")
	pts = np.concatenate([start.reshape(-1, 3), fit.reshape(-1, 3)])
	if args.roi:
		lo, hi = np.array(args.roi[:3]), np.array(args.roi[3:])
		if not np.isfinite(np.r_[lo, hi]).all() or (hi <= lo).any():
			raise InputError("--roi must be X0 Y0 Z0 X1 Y1 Z1 with X1 > X0, Y1 > Y0 and Z1 > Z0")
		if (pts.max(0) < lo).any() or (pts.min(0) > hi).any():
			raise InputError("--roi does not touch the surfaces: nothing could be snapped")
	else:
		params = _engine().PARAMS
		margin = params["march_max_vox"] + params["reach_vox"]
		lo, hi = pts.min(0) - margin, pts.max(0) + margin
	t0 = time.time()
	max_mib = float(getattr(args, "max_ct_mib", 512))
	if not np.isfinite(max_mib) or max_mib <= 0:
		raise InputError("--max-ct-mib must be finite and positive")
	expect = [(name, m["base_shape_zyx"]) for name, m in (("--start", start_meta), ("--fit", meta)) if m.get("base_shape_zyx")]     # fit2tifxyz: shape of the volume the written coordinates are in, at any export scale
	vol, org, identity = ct_crop(args.ct, lo, hi, expect, max_bytes=int(max_mib * 1024**2))
	ocs = _engine()
	res = ocs.snap_offset_surface(
		start,
		fit,
		vol,
		org,
		args.offset,
		smooth_within_paper=bool(getattr(args, "smooth_within_paper", False)),
		allow_march_fallback=bool(getattr(args, "fallback_march", False)),
		auto_orient=bool(getattr(args, "auto_orient", False)),
		repair_start_pockets=bool(getattr(args, "repair_start_pockets", False)),
		winding_field=getattr(args, "winding_field", None),
		roi_bounds_xyz=(lo, hi) if args.roi else None,
	)
	dom = res["domain"]
	if not dom.any():
		raise InputError("no vertex has its whole profile inside the CT that was loaded: enlarge --roi, or check that the surfaces are in the voxel frame of --ct")
	state = np.where(dom, res["state"], 0)
	report = {
		"tool": "offset_ct_snap", "version": ocs.__version__, "report_schema": 2,
		"verdict": res["verdict"], "accepted": res["accepted"],
		"vertices_in_domain": int(dom.sum()), "delivered": int((state > 0).sum()),
		"anchored": int((state == 1).sum()), "lifted": int((state == 2).sum()), "recovered": int((state == 3).sum()),
		"not_delivered": int((dom & (state == 0)).sum()),
		"grid_step_in": res["grid_step"], "grid_subdivision": res["grid_subdivision"], "grid_step_out": res["grid_step"] / res["grid_subdivision"],
		"ct": safe_ct_location(args.ct), "ct_identity": identity, "ct_crop_origin_xyz": [int(v) for v in org], "ct_crop_shape_zyx": list(vol.shape),
		"requested_roi_xyz": [lo.tolist(), hi.tolist()] if args.roi else None,
		"winding_verified": False, "registration_verified": False, "paper_threshold": res.get("paper_threshold"),
		"geometry": mesh_metrics(res["xyz"], state > 0),
		"interpretation": "provisional CT ridge placement; gap counts do not identify a winding",
		"start": str(args.start), "fit": str(args.fit), "offset": args.offset,
		"sources": {"start_uuid": start_meta.get("uuid"), "fit_uuid": meta.get("uuid")},
		"seconds": round(time.time() - t0, 1), "params": ocs.PARAMS,
	}
	report["marched"] = int((state == 4).sum())
	report["fallback_marched"] = bool(res.get("fallback_marched"))
	if res.get("fallback_marched") and res.get("fallback_height_from"):
		report["fallback_height_from"] = res["fallback_height_from"]
	if res.get("fallback_refused"):
		report["fallback_refused"] = res["fallback_refused"]
	report["median_fit_normal_move_vox"] = res.get("median_fit_normal_move_vox")
	report["valid_rays"] = res.get("valid_rays"); report["start_vertices_on_paper"] = res.get("start_vertices_on_paper")
	if res.get("fallback_target_height_vox") is not None:
		report["fallback_target_height_vox"] = res["fallback_target_height_vox"]
	report["delivery_basis"] = res.get("delivery_basis")
	report["refusal_reason"] = res.get("refusal_reason")
	report["evidence"] = res.get("evidence")
	if bool(getattr(args, "repair_start_pockets", False)):
		report["start_pockets_repaired"] = int(res.get("start_pockets_repaired", 0))
		report["start_pockets_rolled_back"] = int(res.get("start_pockets_rolled_back", 0))
	if res.get("auto_oriented"):
		report["auto_oriented"] = True
	if bool(getattr(args, "smooth_within_paper", False)):
		report["smoothed_within_paper"] = True
	keep = {k: v for k, v in meta.items() if k in ("type", "format", "base_shape_zyx", "lasagna_base_shape_zyx", "export_coordinate_scale")}
	new_meta = {
		"uuid": str(uuid.uuid4()), "name": out_dir.name, "type": "seg", "format": "tifxyz", **keep,
		"scale": output_scale(meta, report["grid_subdivision"], report["grid_step_out"]),
		"offset_ct_snap": {k: v for k, v in report.items() if k != "params"},
	}
	write_surface(out_dir, res["xyz"], state, new_meta, report)
	print(json.dumps({k: v for k, v in report.items() if k != "params"}))
	ev = res.get("evidence") or {}
	refusal = res.get("refusal_reason") or ""
	before_field = ev.get("pre_field_refusal_reason")
	for key in ("gap_vote_reason", "initial_coverage_reason", "fit_sheet_refusal_reason"):
		detail = ev.get(key)
		if detail and detail not in refusal and detail != before_field:
			print(f"offset_ct_snap: {detail}", file=sys.stderr)
	if before_field and before_field != refusal:
		print(f"offset_ct_snap: before winding-field recovery: {before_field}", file=sys.stderr)
	if res["accepted"]:
		if res.get("start_pockets_repaired") or res.get("start_pockets_rolled_back"):
			print(f"offset_ct_snap: accepted; --repair-start-pockets kept {res.get('start_pockets_repaired', 0)} repaired vertices "
			      f"(snap_state 3 or 4) and rolled back {res.get('start_pockets_rolled_back', 0)} that did not bring a depression back to "
			      "the level of the accepted surface. Without the option the surface is delivered as the check accepted it.", file=sys.stderr)
		print("offset_ct_snap: local CT checks passed; winding identity remains unverified", file=sys.stderr)
		return 0
	if res.get("fallback_marched"):
		if res.get("delivery_basis") == "ct_field_roundtrip":
			how = (f"{report['delivered']} provisional vertices (delivery_basis ct_field_roundtrip) supported by the native scan, "
				"one separated CT band and forward/reverse transport of the start")
		elif res.get("delivery_basis") == "fit_sheet":
			how = (f"{report['delivered']} provisional vertices on fitted CT ridges (delivery_basis fit_sheet); "
			       f"median projected step height {ev['step_height_vox']} voxels")
		else:
			src = {"fit": "heights projected from the fit", "ct_consensus": "heights from the CT dark-gap consensus"}.get(res.get("fallback_height_from"), "height source unavailable")
			how = (f"{report['marched']} vertices delivered by a march along the start normal (delivery_basis ct_march, snap_state 4), {src}; "
			       f"{res['valid_rays']} valid projected rays from {res['start_vertices_on_paper']} start vertices with a local ridge")
		print(f"offset_ct_snap: NOT accepted (verdict {res['verdict']}); --fallback-march: {how}; winding identity remains unverified"
			f"{'; --offset was flipped by --auto-orient' if res.get('auto_oriented') else ''}. Check the surface before using it.", file=sys.stderr)
		return 4
	why = refusal or "insufficient CT evidence for a provisional placement"
	if res.get("fallback_refused"):
		why = f"--fallback-march delivered nothing: {why}"
	print(f"offset_ct_snap: refused, verdict {res['verdict']}: {why}", file=sys.stderr)
	return 2


def main(argv=None) -> int:
	ap = argparse.ArgumentParser(description="Propose and check a CT-ridge placement for a Lasagna Offset fit. Winding identity remains unverified.")
	ap.add_argument("--start", required=True, help="tifxyz of the start surface")
	ap.add_argument("--fit", required=True, help="tifxyz produced by the Offset fit (same grid as --start)")
	ap.add_argument("--offset", required=True, type=float, help="offset passed to the fit: +1 or -1")
	ap.add_argument("--ct", required=True, help="CT Zarr array (local path or URL), uint8")
	ap.add_argument("--out", required=True, help="output tifxyz folder (must not exist)")
	ap.add_argument("--roi", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
		help="exact half-open XYZ eligibility box; CT I/O may load a halo, but profiles and delivered vertices stay inside the box")
	ap.add_argument("--max-ct-mib", type=float, default=512,
		help="maximum raw uint8 CT crop size in MiB before allocation (default 512); excludes ray and hashing memory")
	ap.add_argument("--smooth-within-paper", action="store_true",
		help="smooth normal displacements within the CT papyrus layer (clamped to <=4 voxels and CT > paper threshold)")
	ap.add_argument("--fallback-march", action="store_true",
		help="after a rejected local check, try fitted CT ridges (fit_sheet) or march to candidate ridges (ct_march); "
			"with --winding-field, a forward/reverse placement can recover the window (ct_field_roundtrip); "
		"a provisional delivery exits 4 and records delivery_basis; winding identity remains unverified")
	ap.add_argument("--repair-start-pockets", action="store_true",
		help="on locally accepted surfaces, try to move depressed vertices towards the estimated local level "
		"(snap_state 3 or 4); apply only repairs passing the height and mesh continuity checks")
	ap.add_argument("--winding-field", metavar="VOLUME", help="Lasagna sidecar JSON or compact v3 root (local, HTTP(S), S3) used for this fit; requires vc.volume.NormalSampler to transport start anchors along the sheet normals")
	ap.add_argument("--auto-orient", action="store_true",
		help="flip --offset sign automatically if the fit moved strongly to the opposite side of the start grid")
	args = ap.parse_args(argv)
	try:
		return run(args)
	except (InputError, ValueError) as err:
		print(f"offset_ct_snap: {err}", file=sys.stderr)
		return 3


if __name__ == "__main__":
	raise SystemExit(main())
