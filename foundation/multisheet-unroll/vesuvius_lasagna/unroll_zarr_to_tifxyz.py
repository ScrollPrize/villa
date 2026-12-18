"""Reconstruct and flatten candidate sheet surfaces from a native uint8 CT crop.

Read an OME-Zarr group through vc_reader or a local NPZ. Estimate a tangent
frame, reconstruct and stitch sheets across tiles, then export flattened
surfaces, CT renders and per-sheet geometry checks to a new output directory.
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
from scipy import ndimage as ndi

from . import __version__
from . import curvature_tiling as CT
from .ome_zarr_http import PUBLIC_VOLUMES, read_native_crop
from . import tifxyz_export as TE
from . import volume_sampler as VS


DEFAULT_BOX = "6000,6896,3200,4352,3200,4352"


def _parse_box(spec: str) -> tuple[int, ...]:
    try:
        box = tuple(int(value) for value in spec.split(","))
    except ValueError:
        raise ValueError("--box expects six integers: z0,z1,y0,y1,x0,x1") from None
    if len(box) != 6 or any(a < 0 or a >= b for a, b in zip(box[::2], box[1::2])):
        raise ValueError("--box requires three nonempty, non-negative half-open ranges: z0,z1,y0,y1,x0,x1")
    return box


def _xyz(spec: str) -> np.ndarray:
    xyz = np.asarray([float(value) for value in spec.split(",")], dtype=np.float64)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError(f"Expected three finite XYZ components, got {spec!r}")
    return xyz


def _grid_triple(values: np.ndarray, field: str) -> tuple[int, int, int]:
    if (values.shape != (3,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
            or (values < 0).any() or (values != np.floor(values)).any()):
        raise ValueError(f"NPZ {field} must have three non-negative integer voxel indices or extents")
    return tuple(int(v) for v in values)


def _read_npz(
    path: str, voxel_um: float | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int] | None, float]:
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("--vol-npz requires an NPZ archive containing V and origine_xyz")
    with archive:
        if not {"V", "origine_xyz"}.issubset(archive.files):
            raise ValueError("NPZ must contain V (uint8 ZYX) and origine_xyz")
        vol = archive["V"]
        if vol.dtype != np.uint8 or vol.ndim != 3 or min(vol.shape) == 0:
            raise ValueError(f"NPZ V must be a non-empty 3D uint8 ZYX volume, got {vol.shape} {vol.dtype}")
        origin = _grid_triple(archive["origine_xyz"], "origine_xyz")
        base_shape = None
        if "base_shape_zyx" in archive:
            base_shape = _grid_triple(archive["base_shape_zyx"], "base_shape_zyx")
            if any(start + n > full for start, n, full in zip(origin[::-1], vol.shape, base_shape)):
                raise ValueError("NPZ crop origin and shape extend beyond base_shape_zyx")
        if voxel_um is None and "voxel_um" in archive:
            spacing = archive["voxel_um"]
            if spacing.size != 1 or spacing.dtype.kind not in "iuf":
                raise ValueError("NPZ voxel_um must specify a scalar isotropic spacing in micrometers")
            voxel_um = float(spacing.item())
        if voxel_um is None or not np.isfinite(voxel_um) or voxel_um <= 0:
            raise ValueError("NPZ requires a positive voxel_um in micrometers or the --voxel-um argument")
    return np.ascontiguousarray(vol), np.asarray(origin, dtype=np.float64), base_shape, voxel_um


def estimate_tangent_frame_from_vol(
    vol: np.ndarray,
    origine_xyz: np.ndarray,
    seed_xyz: np.ndarray | None = None,
    normal_xyz: np.ndarray | None = None,
    patch_r: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local orthonormal frame `(U, V, N)` (with `V` aligned to scroll Z) via 3D structure tensor."""
    nz, ny, nx = vol.shape
    if seed_xyz is None:
        cx, cy, cz = nx // 2, ny // 2, nz // 2
        seed_xyz = origine_xyz + np.array([cx, cy, cz], dtype=np.float64)
    else:
        local = np.asarray(seed_xyz, dtype=np.float64) - origine_xyz
        if (local.shape != (3,) or not np.isfinite(local).all() or (local < 0).any()
                or (local > np.asarray(vol.shape[::-1]) - 1).any()):
            raise ValueError("Seed must be an XYZ point inside the native CT crop")
        cx, cy, cz = np.rint(local).astype(np.intp)

    if normal_xyz is not None:
        normal_xyz = np.asarray(normal_xyz, dtype=np.float64)
        if normal_xyz.shape != (3,) or not np.isfinite(normal_xyz).all() or not normal_xyz.any():
            raise ValueError("Normal must be a finite nonzero XYZ vector")
        unit = normal_xyz / np.max(np.abs(normal_xyz))
        N = unit / np.linalg.norm(unit)
    else:
        sub = vol[
            max(0, cz - patch_r) : min(nz, cz + patch_r + 1),
            max(0, cy - patch_r) : min(ny, cy + patch_r + 1),
            max(0, cx - patch_r) : min(nx, cx + patch_r + 1),
        ].astype(np.float32)
        if min(sub.shape) < 2:
            raise ValueError("Estimating a normal requires at least two voxels along every axis")
        sm = ndi.gaussian_filter(sub, sigma=1.5)
        gz, gy, gx = np.gradient(sm)
        # Structure tensor in (x, y, z) coordinates; largest eigenvector points across papyrus layers (N)
        J = np.array([
            [float(np.mean(gx * gx)), float(np.mean(gx * gy)), float(np.mean(gx * gz))],
            [float(np.mean(gy * gx)), float(np.mean(gy * gy)), float(np.mean(gy * gz))],
            [float(np.mean(gz * gx)), float(np.mean(gz * gy)), float(np.mean(gz * gz))],
        ], dtype=np.float64)
        evals, evecs = np.linalg.eigh(J)
        N = evecs[:, int(np.argmax(evals))]
        N = N / max(float(np.linalg.norm(N)), 1e-12)

    # Align V with scroll axis Z = (0, 0, 1)
    Z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    V = Z_axis - np.dot(Z_axis, N) * N
    if np.linalg.norm(V) < 1e-6:
        Y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        V = Y_axis - np.dot(Y_axis, N) * N
    V = V / np.linalg.norm(V)
    U = np.cross(V, N)
    U = U / np.linalg.norm(U)
    return seed_xyz, np.array([U, V, N], dtype=np.float64)


def run_unroll(args: argparse.Namespace) -> dict:
    """Publish the complete run together, preserving any previous run on failure."""
    t0 = time.perf_counter()
    name = args.name
    if (not name or name in (".", "..") or Path(name).name != name or "\\" in name
            or any(ord(char) < 32 for char in name)):
        raise ValueError("--name must be a single filename component")
    if min(args.threads, args.http_workers, args.max_tiles, args.top_k) < 1 or args.min_pixels < 0:
        raise ValueError("Threads, workers, tiles and top-k must be positive; min-pixels must be non-negative")
    if args.voxel_um is not None and (not np.isfinite(args.voxel_um) or args.voxel_um <= 0):
        raise ValueError("--voxel-um must be a finite positive spacing in micrometers")
    out_dir = Path(args.out_dir).expanduser().absolute()
    if out_dir.is_symlink() or (out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise FileExistsError(f"Output must be a new or empty directory: {out_dir}")
    if out_dir.is_mount():
        raise ValueError("Choose a new or empty output subdirectory inside the mounted volume")
    seed = _xyz(args.seed) if args.seed is not None else None
    normal = _xyz(args.normal) if args.normal is not None else None
    if normal is not None and not normal.any():
        raise ValueError("--normal requires a nonzero XYZ vector")
    sampler = VS.VolumeSampler(backend=args.backend, nthreads=args.threads)
    if args.vol_npz is not None:
        if args.box is not None:
            raise ValueError("--box selects a Zarr crop; an NPZ is already cropped")
        vol, origine_xyz, base_shape_zyx, voxel_um = _read_npz(args.vol_npz, args.voxel_um)
        source_desc = str(args.vol_npz)
    else:
        location = args.zarr_url if args.zarr_url is not None else PUBLIC_VOLUMES[args.scroll]
        if not location.strip():
            raise ValueError("--zarr-url requires a Zarr group path or URL")
        box = _parse_box(args.box if args.box is not None else DEFAULT_BOX)
        if seed is not None and any(not start <= p <= stop - 1
                                    for p, start, stop in zip(seed[::-1], box[::2], box[1::2])):
            raise ValueError("Seed must be an XYZ point inside the native CT crop")
        cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
        if cache_dir is not None and cache_dir.is_relative_to(out_dir.resolve()):
            raise ValueError("The reusable Zarr cache must be outside the output directory")
        # Signed URLs and URL credentials must not end up in the shareable report.
        address = urlsplit(location)
        sensitive_url = address.scheme.lower() in {"http", "https", "s3"} and (
            address.username is not None or bool(address.query or address.fragment)
        )
        source = f"{address.scheme}://{address.netloc.rsplit('@', 1)[-1]}/[redacted]" if sensitive_url else location
        try:
            vol, origine_xyz, base_shape_zyx, voxel_um = read_native_crop(
                location, box, voxel_um=args.voxel_um, cache_dir=cache_dir,
                threads=args.threads, connections=args.http_workers,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            if sensitive_url:
                raise ValueError(f"Unable to read native CT crop from {source} ({type(error).__name__})") from None
            raise
        z0, z1, y0, y1, x0, x1 = box
        source_desc = f"{source} box=[{z0}:{z1},{y0}:{y1},{x0}:{x1}]"

    centre_xyz, base_uvn = estimate_tangent_frame_from_vol(vol, origine_xyz, seed, normal)
    cas = {
        "nom": args.name,
        "centre": centre_xyz,
        "base": base_uvn,
        "segment_porteur_n": [0.0, 0.0],
    }

    # 4. Adaptive-curvature multi-sheet tiling + global 3D stitching
    tiles, stitch_res, pav_meta = CT.adaptive_curvature_tiling(
        cas, vol, origine_xyz, sampler,
        max_courses=int(args.max_tiles),
        nthreads=int(args.threads),
        enable_curvature_tilt=not args.no_curvature_tilt,
        pas_mm=voxel_um * 1e-3,
    )

    # 5. Export top-K sheets to VC3D .tifxyz
    G_lo = stitch_res["G_lo"]
    G_hi = stitch_res["G_hi"]
    G_cls = stitch_res["G_cls"]
    G_marge = stitch_res["G_marge"]
    G_lisible = stitch_res["G_lisible"]
    gids = stitch_res["global_sheet_ids"]
    v_min, u_min = int(stitch_res["v_min"]), int(stitch_res["u_min"])

    order = sorted(
        range(len(gids)),
        key=lambda gk: int(G_lisible[gk].sum()),
        reverse=True,
    )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent, prefix=f"{out_dir.name}.partial-") as stage:
        staging = Path(stage)
        exported = []
        for rank, gk in enumerate(order[: int(args.top_k)]):
            nid = int(gids[gk])
            lis_full = G_lisible[gk]
            if int(lis_full.sum()) < int(args.min_pixels):
                continue
            valid_any = G_cls[gk] > 0
            vv, uu = np.nonzero(valid_any)
            if vv.size == 0:
                continue
            r0, r1 = int(vv.min()), int(vv.max()) + 1
            c0, c1 = int(uu.min()), int(uu.max()) + 1

            sheet_name = f"{args.name}_sheet_{rank:02d}_N{nid:+d}"
            res_exp = TE.export_sheet_to_vc3d_tifxyz(
                H_lo=G_lo[gk, r0:r1, c0:c1],
                H_hi=G_hi[gk, r0:r1, c0:c1],
                lisible=lis_full[r0:r1, c0:c1],
                phys_cls=G_cls[gk, r0:r1, c0:c1],
                marge_vox=G_marge[gk, r0:r1, c0:c1],
                centre_xyz=centre_xyz,
                base_UVN=base_uvn,
                origine_v_u=(v_min + r0, u_min + c0),
                vol_natif=vol,
                origine_vol_xyz=origine_xyz,
                base_shape_zyx=base_shape_zyx,
                voxel_um=voxel_um,
                out_dir=staging,
                sheet_name=sheet_name,
                sampler=sampler,
                nthreads=args.threads,
            )
            for key in ("tifxyz_dir", "board_png"):
                res_exp[key] = str(out_dir / Path(res_exp[key]).relative_to(staging))
            exported.append(res_exp)

        summary = {
            "name": args.name,
            "generator_version": __version__,
            "source": source_desc,
            "backend": sampler.backend,
            "voxel_um": voxel_um,
            "tiles_processed": len(tiles),
            "sheets_exported": len(exported),
            "total_time_s": round(time.perf_counter() - t0, 3),
            "paving_meta": pav_meta,
            "exports": exported,
        }
        (staging / f"{args.name}_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staging.rename(out_dir)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="unroll-zarr-to-tifxyz",
        description="Unroll a uint8 CT crop from a Zarr pyramid or NPZ into VC3D-compatible tifxyz surfaces.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--vol-npz", type=str, help="Local .npz subvolume containing V (uint8 ZYX) and origine_xyz.")
    src.add_argument("--zarr-url", type=str, help="OME-Zarr pyramid group root (local path, HTTP(S) or S3).")
    src.add_argument("--scroll", type=str, choices=sorted(PUBLIC_VOLUMES), help="Built-in public scroll shortcut.")

    p.add_argument("--box", type=str, help=f"Half-open native ZYX crop z0,z1,y0,y1,x0,x1 (default: {DEFAULT_BOX}).")
    p.add_argument("--seed", type=str, default=None, help="Optional 3D seed point x,y,z in native volume coordinates.")
    p.add_argument("--normal", type=str, default=None, help="Optional local normal vector nx,ny,nz.")
    p.add_argument("--voxel-um", type=float, help="Isotropic spacing in µm. Required if the Zarr or NPZ omits voxel size and the acquisition is unknown.")
    p.add_argument("--backend", type=str, default="auto", choices=["auto", "cpp_cpu", "cuda"], help="Native vc_reader trilinear backend.")
    p.add_argument("--threads", type=int, default=8, help="Zarr decoding and sheet reconstruction workers (default: 8).")
    p.add_argument("--max-tiles", type=int, default=40, help="Maximum adaptive tiles per band (default: 40).")
    p.add_argument("--top-k", type=int, default=3, help="Export the top-K largest sheets to .tifxyz (default: 3).")
    p.add_argument("--min-pixels", type=int, default=2000, help="Minimum readable pixels required to export a sheet.")
    p.add_argument("--no-curvature-tilt", action="store_true", help="Disable adaptive tangent-frame rotation.")
    p.add_argument("--cache-dir", type=str, default="./cache_zarr", help="Shared vc_reader disk cache for remote Zarr chunks.")
    p.add_argument("--http-workers", type=int, default=6, help="Parallel HTTP workers for OME-Zarr streaming.")
    p.add_argument("--out-dir", type=str, default="./out_tifxyz", help="New or empty destination directory for this complete run.")
    p.add_argument("--name", type=str, default="scroll_unroll", help="Run prefix for output files.")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_unroll(args)
    except (ValueError, KeyError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps({
        "name": summary["name"],
        "backend": summary["backend"],
        "tiles_processed": summary["tiles_processed"],
        "sheets_exported": summary["sheets_exported"],
        "total_time_s": summary["total_time_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
