# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Unified Command-Line Entrypoint (`python -m holosnap` / `holosnap`) for MIT HoloSnap v2 (`HoloField`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from recto_field_snap.holofield.run_holofield_band import (
    HoloFieldBandConfig,
    make_holofield_v2_config,
    run_holofield_on_real_band,
)
from .real_scroll_adapter import (
    RealScrollSnapConfig,
    make_holosnap_v1_config,
    run_holosnap_on_real_band,
)


def build_config_for_preset(
    preset: str,
    *,
    z0: float,
    z1: float,
    umbilicus_scale: float = 1.0,
    d_min_vx: float | None = None,
    max_workers: int = 16,
) -> HoloFieldBandConfig | RealScrollSnapConfig:
    if preset == "v2-holofield":
        cfg = make_holofield_v2_config(
            z0=float(z0),
            z1=float(z1),
            umbilicus_scale=float(umbilicus_scale),
            max_workers=int(max_workers),
        )
        if d_min_vx is not None:
            return HoloFieldBandConfig(**{**asdict(cfg), "d_perp": float(d_min_vx), "d_clear": float(d_min_vx) + 0.10})
        return cfg
    if preset == "v1-512x8":
        return make_holosnap_v1_config(
            z0=int(round(z0)),
            z1=int(round(z1)),
            dz=8.0,
            n_theta=512,
            d_min_vx=4.12 if d_min_vx is None else float(d_min_vx),
            max_workers=int(max_workers),
        )
    if preset == "fast-384x10":
        return RealScrollSnapConfig(
            z0=int(round(z0)),
            z1=int(round(z1)),
            dz=10.0,
            n_theta=384,
            d_min_vx=3.90 if d_min_vx is None else float(d_min_vx),
            max_workers=int(max_workers),
        )
    raise ValueError(f"Unknown preset: {preset!r}")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(
        prog="holosnap",
        description=(
            "HoloSnap v2 / HoloField (MIT): 100% hole-free multi-modal Surf+CT elastic sheet transport "
            "& evidence-weighted exact 3D normal clearance for Herculaneum scroll .tifxyz meshes."
        ),
    )
    ap.add_argument(
        "--meshes",
        help="Input directory containing per-winding wNNN* .tifxyz folders (must share voxel frame with --surface-level)",
    )
    ap.add_argument(
        "--umbilicus",
        help="Path to umbilicus.json (scaled via --umbilicus-scale into the same voxel frame as --meshes and --surface-level)",
    )
    ap.add_argument(
        "--umbilicus-scale",
        type=float,
        default=1.0,
        help="Scale factor mapping umbilicus.json into the --meshes / --surface-level voxel frame (default: 1.0)",
    )
    ap.add_argument("--surface-zarr", help="S3 or HTTPS URI of OME-Zarr surface-recto volume")
    ap.add_argument("--ct-zarr", help="S3 or HTTPS URI of OME-Zarr micro-CT volume (required for v2-holofield)")
    ap.add_argument(
        "--surface-level",
        default="2",
        help="OME-Zarr pyramid level sharing the exact voxel frame of --meshes and scaled --umbilicus (default: 2)",
    )
    ap.add_argument(
        "--out",
        help="Destination directory for snapped native [0.05, 0.05] .tifxyz folders (must differ from --meshes)",
    )
    ap.add_argument("--z0", type=float, default=3200.0, help="Band start Z coordinate in fit frame")
    ap.add_argument("--z1", type=float, default=4200.0, help="Band end Z coordinate in fit frame")
    ap.add_argument(
        "--preset",
        choices=("v2-holofield", "v1-512x8", "fast-384x10"),
        default="v2-holofield",
        help="Solver preset: v2-holofield (default flagship multi-modal Surf+CT) or v1-512x8 / fast-384x10 (surface-only)",
    )
    ap.add_argument("--d-min", type=float, default=None, help="Optional perpendicular clearance override (vx)")
    ap.add_argument("--spliced", action="store_true", help="Select fit_spiral.py wNNN_spliced winding folders")
    ap.add_argument("--overwrite", action="store_true", help="Atomically replace an existing --out directory")
    ap.add_argument("--workers", type=int, default=16, help="Parallel C++20 Dinic worker threads")
    ap.add_argument("--dry-run-config", action="store_true", help="Print resolved solver config JSON and exit (0 I/O)")
    args = ap.parse_args(argv)

    cfg = build_config_for_preset(
        args.preset,
        z0=args.z0,
        z1=args.z1,
        umbilicus_scale=args.umbilicus_scale,
        d_min_vx=args.d_min,
        max_workers=args.workers,
    )
    if args.dry_run_config:
        cfg_dict = asdict(cfg)
        if "pre_smooth" in cfg_dict and isinstance(cfg_dict["pre_smooth"], tuple):
            cfg_dict["pre_smooth"] = list(cfg_dict["pre_smooth"])
        payload: dict[str, Any] = {
            "preset": args.preset,
            "version": "2.0.1",
            "license": "MIT",
            "config": cfg_dict,
        }
        if isinstance(cfg, HoloFieldBandConfig):
            s_dict = asdict(cfg.to_solver_config())
            s_dict["biharmonic_sigma"] = list(s_dict["biharmonic_sigma"])
            payload["solver_config"] = s_dict
        print(json.dumps(payload, indent=2))
        return payload

    if isinstance(cfg, HoloFieldBandConfig):
        missing = [k for k in ("meshes", "umbilicus", "surface_zarr", "ct_zarr", "out") if not getattr(args, k)]
        if missing:
            ap.error(f"Missing required arguments for v2-holofield: {', '.join('--' + m.replace('_', '-') for m in missing)}")
        rep = run_holofield_on_real_band(
            meshes_dir=Path(args.meshes),
            umbilicus_path=Path(args.umbilicus),
            surface_zarr_uri=str(args.surface_zarr),
            ct_zarr_uri=str(args.ct_zarr),
            out_dir=Path(args.out),
            zarr_level=str(args.surface_level),
            cfg=cfg,
            spliced=bool(args.spliced),
            overwrite=bool(args.overwrite),
            verbose=True,
        )
    else:
        missing = [k for k in ("meshes", "umbilicus", "surface_zarr", "out") if not getattr(args, k)]
        if missing:
            ap.error(f"Missing required arguments for {args.preset}: {', '.join('--' + m.replace('_', '-') for m in missing)}")
        rep = run_holosnap_on_real_band(
            meshes_dir=Path(args.meshes),
            umbilicus_path=Path(args.umbilicus),
            surface_zarr_uri=str(args.surface_zarr),
            surface_zarr_level=str(args.surface_level),
            out_dir=Path(args.out),
            umbilicus_scale=args.umbilicus_scale,
            cfg=cfg,
            spliced=bool(args.spliced),
            overwrite=bool(args.overwrite),
            verbose=True,
        )
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    main()
