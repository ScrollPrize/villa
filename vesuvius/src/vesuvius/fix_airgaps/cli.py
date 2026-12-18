"""CLI entrypoint `vesuvius.fix_airgaps` for PR #2686 scale checks and non-destructive --fix (MIT)."""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import sys
from pathlib import Path

from .scale_guard import StoredGridTooLargeError, check_pr2686_scale_guard


def _resolve_cli_device(requested: str | None) -> tuple[str | None, str]:
    """Return `(device, "")`, or `(None, reason)` when an explicitly requested device is unavailable or unknown.

    Only the default (`auto`) falls back to CPU; an explicit request never silently runs on another device.
    """
    import torch

    name = "auto" if requested is None else requested.strip().lower()
    if name in ("", "auto"):
        if torch.cuda.is_available():
            return "cuda", ""
        print("[fix_airgaps] CUDA not available; running on CPU (much slower).", file=sys.stderr, flush=True)
        return "cpu", ""
    if name == "cpu":
        return name, ""
    if name == "cuda" or (name.startswith("cuda:") and name[5:].isdigit()):
        if not torch.cuda.is_available():
            return None, f"--device {requested} was requested but CUDA is not available"
        n_visible = torch.cuda.device_count()
        if name != "cuda" and int(name[5:]) >= n_visible:
            return None, f"--device {requested} was requested but only {n_visible} CUDA device(s) are visible"
        return name, ""
    if name == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return name, ""
        return None, f"--device {requested} was requested but MPS is not available"
    return None, f"unknown --device {requested!r} (expected auto, cpu, cuda, cuda:N or mps)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vesuvius.fix_airgaps",
        description="Verify .tifxyz scale consistency (PR #2686 +-10%) and run non-destructive same-sheet air-gap detection and repair (--fix).",
    )
    ap.add_argument("tifxyz", type=Path, help="Input VC3D / HerculeX .tifxyz directory (read-only; never modified)")
    ap.add_argument("--zarr", type=str, default="", help="S3, HTTPS, or local Zarr volume path (omit for offline --check-only)")
    ap.add_argument("--zarr-level", type=str, default="0", help="Zarr pyramid level (non-negative int, default 0)")
    ap.add_argument("--ckpt", type=str, default="", help="Optional AtlasMiniH / AtlasMiniHPlus checkpoint (.safetensors or .pt)")
    ap.add_argument(
        "--atlas-dir",
        type=Path,
        default=Path(os.environ.get("ATLAS_MINI_H_DIR", "third_party/atlas-mini-h")),
        help="Path to Qualzz/atlas-mini-h GitHub checkout (or set ATLAS_MINI_H_DIR)",
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional local Zarr chunk cache directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for report, audit PNG, and --fix .tifxyz")
    ap.add_argument("--fix", action="store_true", help="Export a new non-destructive repaired .tifxyz inside --out-dir")
    ap.add_argument("--check-only", action="store_true", help="Run offline CPU PR #2686 scale guard only")
    ap.add_argument(
        "--uv-step",
        type=int,
        default=1,
        help="Coarsen native evaluation grid spacing by this factor (>=1; full surface extent is still audited)",
    )
    ap.add_argument("--max-native-side", type=int, default=4096, help="Max native image side in px (0 = no cap other than the 32766 px evaluation limit)")
    ap.add_argument(
        "--max-off",
        type=int,
        default=8,
        help="Max normal corridor half-width in voxels (>=1; use 4-5 in tightly packed cores, 8-12 in wide pockets)",
    )
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Level-0 isotropic CT voxel pitch in microns (>0)")
    ap.add_argument("--valley-thr", type=float, default=0.20, help="Sheet-band air-valley threshold in (0, 1)")
    ap.add_argument(
        "--max-slope",
        type=float,
        default=0.10,
        help="Soft multiscale excess-slope diffusion threshold dz/dx (default 0.10 reduces 3D ink-slab shear; 0 disables)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device: auto (default; cuda when available, else cpu), cpu, cuda, cuda:N or mps; "
        "an explicit device that is unavailable is an error",
    )
    args = ap.parse_args(argv)

    if not args.tifxyz.is_dir():
        ap.error(f"tifxyz directory not found: {args.tifxyz}")
    if args.check_only and (args.fix or args.zarr):
        ap.error("--check-only cannot be combined with --fix or --zarr.")
    if args.fix and not args.zarr:
        ap.error("--fix requires --zarr <path-or-url>.")
    if not (1 <= args.max_off <= 56):
        ap.error(f"--max-off must be in [1, 56], got {args.max_off}")
    if not (math.isfinite(args.voxel_um) and args.voxel_um > 0.0):
        ap.error(f"--voxel-um must be finite > 0, got {args.voxel_um}")
    if not (math.isfinite(args.valley_thr) and 0.0 < args.valley_thr < 1.0):
        ap.error(f"--valley-thr must be finite in (0, 1), got {args.valley_thr}")
    if not (math.isfinite(args.max_slope) and args.max_slope >= 0.0):
        ap.error(f"--max-slope must be finite >= 0, got {args.max_slope}")
    if args.uv_step < 1:
        ap.error(f"--uv-step must be >= 1, got {args.uv_step}")
    if args.max_native_side < 0:
        ap.error(f"--max-native-side must be >= 0, got {args.max_native_side}")
    try:
        lvl_int = int(args.zarr_level)
        if lvl_int < 0:
            raise ValueError
        args.zarr_level = str(lvl_int)
    except ValueError:
        ap.error(f"--zarr-level must be a non-negative integer, got {args.zarr_level!r}")

    if args.check_only or not args.zarr:
        rep = {"tifxyz": str(args.tifxyz), "scale_guard": check_pr2686_scale_guard(args.tifxyz)}
        print(json.dumps(rep, indent=2))
        return 0 if rep["scale_guard"]["pr2686_pass"] else 2

    if args.fix:
        scale_res = check_pr2686_scale_guard(args.tifxyz)
        if not scale_res["pr2686_pass"]:
            print(json.dumps({"tifxyz": str(args.tifxyz), "scale_guard": scale_res}, indent=2))
            print(
                "error: --fix cannot export because the meta.json scale guard failed (see scale_guard); "
                "fix or add meta.json, or rerun without --fix for a verification-only report.",
                file=sys.stderr,
            )
            return 2
    device, device_error = _resolve_cli_device(args.device)
    if device is None:
        print(f"error: {device_error}. Pass --device cpu (or omit --device) to run on CPU.", file=sys.stderr)
        return 2

    from .repair import verify_and_repair_tifxyz

    out_dir = args.out_dir or (args.tifxyz.parent / f"{args.tifxyz.name}_verified")
    try:
        rep = verify_and_repair_tifxyz(
            args.tifxyz,
            args.zarr,
            out_dir=out_dir,
            atlas_dir=args.atlas_dir,
            ckpt_path=args.ckpt,
            zarr_level=args.zarr_level,
            cache_dir=args.cache_dir,
            max_off=args.max_off,
            voxel_um=args.voxel_um,
            valley_thr=args.valley_thr,
            max_slope=args.max_slope,
            uv_step=args.uv_step,
            max_native_side=args.max_native_side,
            device=device,
            fix=args.fix,
        )
    except (FileExistsError, StoredGridTooLargeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    print(json.dumps(rep, indent=2))
    ok_exit = (
        bool(rep["scale_guard"]["pr2686_pass"])
        and rep.get("verdict") != "FAIL_NO_VOLUME_OVERLAP"
        and (not args.fix or bool(rep.get("damping", {}).get("within_checked_limits", True)))
    )
    return 0 if ok_exit else 2


if __name__ == "__main__":
    raise SystemExit(main())
