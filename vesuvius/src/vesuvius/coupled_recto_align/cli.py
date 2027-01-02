"""Command-line entry point for vesuvius.coupled_recto_align. All inputs are read-only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .solver import align_slab
from .tifxyz_io import (
    open_volume,
    read_tifxyz,
    safe_location,
    sample_slab,
    surface_normals,
    verify_aligned_surface,
    write_tifxyz,
)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="vesuvius.coupled_recto_align",
        description=(
            "Align a tifxyz grid along oriented normals using coupled 3-sheet CT tracking, "
            "or verify signed displacements of an aligned tifxyz grid."
        ),
    )
    cli.add_argument("--verify-only", action="store_true", help="Verify an existing aligned tifxyz against --reference")
    cli.add_argument("--reference", type=Path, help="Reference tifxyz directory (for --verify-only)")
    cli.add_argument("--aligned", type=Path, help="Aligned tifxyz directory with diagnostics (for --verify-only)")

    cli.add_argument("--tifxyz", type=Path, help="Input tifxyz segment in the selected level's voxel coordinates")
    source = cli.add_mutually_exclusive_group(required=False)
    source.add_argument("--zarr", help="Local, s3://, or http(s):// OME-Zarr volume (ZYX)")
    source.add_argument("--cube-npy", type=Path, help="Local ZYX volume, or pre-oriented slab with --slab")
    cli.add_argument("--vc-reader", action="store_true", help="Use vc_reader for a numbered V2/V3 pyramid")
    cli.add_argument("--level", type=int, default=0, help="OME pyramid level (no automatic coordinate scaling)")
    cli.add_argument("--anonymous", action="store_true", help="Read public S3 without credentials")
    cli.add_argument("--window", nargs=2, type=float, metavar=("LOW", "HIGH"))
    cli.add_argument("--slab", action="store_true", help="Pre-oriented 49- or 71-plane half-voxel normal slab")
    cli.add_argument("--valid-npz", type=Path, help="For --slab only: NPZ containing valid_surface_full")
    cli.add_argument(
        "--flip-normals",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use or require the opposite recto normal orientation (use --no-flip-normals with --verify-only to enforce default orientation)",
    )
    cli.add_argument("--out", type=Path, help="New output directory, never overwritten")
    cli.add_argument("--vox-um", type=float, help="Isotropic CT pitch in micrometres")
    cli.add_argument("--down", type=int, default=4, help="Lateral downsampling factor (default: 4)")
    cli.add_argument(
        "--seed-vox",
        type=float,
        help="Patch-specific CT core offset (vox) to resolve competing peaks in this slab (not a scroll-wide constant)",
    )
    cli.add_argument("--historical", action="store_true", help="Replay the archived reduced-grid constraint")
    cli.add_argument("--save-diagnostics", action="store_true", help="Write alignment.npz and alignment.json")
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Verify signed XYZ displacements against independently oriented normals after writing (implies --save-diagnostics)",
    )
    return cli


def load_slab(path: Path, valid_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load an already-oriented normal slab. Native 71-plane center is plane 35."""
    cube = np.load(path, mmap_mode="r", allow_pickle=False)
    if cube.ndim != 3 or cube.shape[0] not in (49, 71) or cube.dtype != np.uint8:
        raise ValueError("Expected uint8 (49, H, W) or (71, H, W) slab")
    if len(cube) == 71:
        cube = cube[11:60]
    valid = cube[24] > 5
    if valid_path is not None:
        with np.load(valid_path, allow_pickle=False) as archive:
            mask = archive["valid_surface_full"] > 0
        if mask.shape != valid.shape:
            raise ValueError("Surface validity mask shape mismatch")
        valid &= mask
    return cube, valid


def run(args: argparse.Namespace) -> dict:
    if args.verify_only:
        if not args.reference or not args.aligned:
            raise ValueError("--verify-only requires both --reference and --aligned")
        return verify_aligned_surface(
            args.reference,
            args.aligned,
            flip_normals=args.flip_normals,
        )

    if not args.zarr and not args.cube_npy:
        raise ValueError("Provide either --zarr or --cube-npy (or use --verify-only)")
    if args.out is None:
        raise ValueError("--out is required")
    if args.vox_um is None:
        raise ValueError("--vox-um is required")

    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    if args.zarr and not args.zarr.startswith(("s3://", "http://", "https://")) and Path(args.zarr).resolve() in out.parents:
        raise ValueError("Output must be outside the input volume")
    if args.vc_reader and not args.zarr:
        raise ValueError("Use --vc-reader with --zarr")

    flip_normals = bool(args.flip_normals)
    save_diag = bool(args.save_diagnostics or args.verify)
    if args.slab:
        if not args.cube_npy or args.tifxyz or args.level or args.anonymous or args.window or flip_normals or args.verify:
            raise ValueError("Use --slab with --cube-npy alone; --verify applies to tifxyz outputs")
        cube, valid = load_slab(args.cube_npy, args.valid_npz)
        surface = None
        normals = None
    else:
        if not args.tifxyz or args.valid_npz:
            raise ValueError("Use --tifxyz with a volume, or --slab with a pre-extracted stack")
        surface = read_tifxyz(args.tifxyz)
        normals, supported = surface_normals(surface, flip=flip_normals)
        volume = open_volume(
            args.cube_npy or args.zarr,
            level=args.level,
            anonymous=args.anonymous,
            vc_reader=args.vc_reader,
        )
        try:
            cube, valid = sample_slab(volume, surface, normals, supported, window=args.window)
        finally:
            close = getattr(volume, "close", None)
            if close is not None:
                close()

    result = align_slab(
        cube,
        valid,
        vox_um=args.vox_um,
        down=args.down,
        historical=args.historical,
        seed_vox=args.seed_vox,
    )
    report = result.pop("meta")
    report.update(
        source=safe_location(args.cube_npy or args.zarr),
        vox_um=args.vox_um,
        down=args.down,
        aligned_vertices=int(valid.sum()),
        seed_vox=args.seed_vox,
        window=args.window,
        flip_normals=flip_normals,
    )

    if args.slab:
        out.mkdir(parents=True)
        np.save(out / "z_recto_v5.npy", result["z_recto_v5"], allow_pickle=False)
        if save_diag:
            np.savez_compressed(out / "alignment.npz", supported=valid, **result)
            (out / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        assert surface is not None and normals is not None
        report["frozen_valid_vertices"] = int((surface.valid & ~valid).sum())
        extra_files = (
            {"alignment.json": (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")}
            if save_diag
            else None
        )
        extra_npz = {"supported": valid, **result} if save_diag else None
        write_tifxyz(
            surface,
            out,
            normals,
            result["z_recto_v5"],
            valid,
            extra_files=extra_files,
            extra_npz=extra_npz,
        )
        if args.verify:
            report["verification"] = verify_aligned_surface(args.tifxyz, out, flip_normals=flip_normals)
            (out / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        report = run(args)
    except (ValueError, KeyError, OSError, ArithmeticError, RuntimeError) as error:
        cli.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
