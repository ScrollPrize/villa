"""Extend a 7-point sheet seed using Villa, CT-section normal refit, and learned local acceptance."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from vc_reader.reader import open_zarr

from vesuvius.neural_tracing.tracers.sheets.tracing import inference

from .pipeline import DEFAULT_WEIGHTS, CTAcceptPipeline


def _faces(keep: np.ndarray) -> int:
    return int((keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1] & keep[1:, 1:]).sum())


def _read_seed(args: argparse.Namespace, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    if args.seed_json:
        points, direction = inference.seed_from_json(args.seed_json)
    elif args.seed_patch and args.line and args.range:
        points, direction = inference.seed_from_patch(args.seed_patch, args.line, args.range, args.direction)
    else:
        raise ValueError("Specify --seed-json or --seed-patch with --line and --range")
    if len(points) != 7:
        seed = inference.resample(points, spacing)
        direction = np.stack(
            [np.interp(np.linspace(0, len(points) - 1, len(seed)), np.arange(len(points)), direction[:, i]) for i in range(3)],
            axis=1,
        )
        points = seed
    if len(points) != 7:
        raise ValueError(f"Expected a 7-point seed front (got {len(points)} points)")
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any((gaps < 35.0) | (gaps > 85.0)):
        raise ValueError("Adjacent seed points must be spaced ~60 voxels apart (35-85 voxels)")
    return points, direction


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=inference.DEFAULT_CHECKPOINT)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Local directory or HF repo for refit/trust safetensors")
    ap.add_argument("--volume", required=True, help="Level-0 uint8 OME-Zarr CT volume (folder or URL)")
    ap.add_argument("--seed-json", type=Path)
    ap.add_argument("--seed-patch", type=Path)
    ap.add_argument("--line", help="row:N or col:N of --seed-patch")
    ap.add_argument("--range", help="lo:hi along the seed line")
    ap.add_argument("--direction", choices=("+", "-"), default="+")
    ap.add_argument("--mode", choices=("accepted", "refit"), default="accepted")
    ap.add_argument("--threshold", type=float, default=0.92, help="Acceptance threshold for --mode accepted")
    ap.add_argument("--voxel-size", type=float, default=None, help="Native voxel size in um for meta.json area_cm2")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--compare", action="store_true", help="Also write the default Villa 0.50 surface")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must lie strictly in (0, 1)")
    out = args.out
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {out}")

    pipeline = CTAcceptPipeline(
        args.checkpoint,
        args.weights,
        device=args.device,
        load_trust=(args.mode == "accepted"),
        threshold=args.threshold,
    )
    points, direction = _read_seed(args, pipeline.cfg.data.point_spacing)
    volume = open_zarr(args.volume, level=pipeline.cfg.data.volume_level, memory_cache=1 << 30)

    voxel_size = args.voxel_size
    if voxel_size is None:
        meta = Path(args.volume) / "meta.json"
        if meta.is_file():
            voxel_size = json.loads(meta.read_text()).get("voxelsize")
    voxel_size = voxel_size or pipeline.cfg.data.voxel_size_um

    result = pipeline.extend(volume, points, direction, mode=args.mode)
    out.mkdir(parents=True, exist_ok=args.overwrite)
    surfaces = {args.mode: (result.xyz, result.keep)}
    if args.compare:
        rows, conf = pipeline.baseline(volume, points, direction, threshold=0.50, steps=12)
        surfaces["villa"] = (rows, inference.connected_keep(conf, 0.50))

    counts = {}
    for name, (xyz, keep) in surfaces.items():
        n = counts[name] = _faces(keep)
        target = out / name
        if n:
            inference.write_surface(
                target,
                xyz,
                keep,
                20.0,
                10.0,
                {"method": name, "mode": args.mode, "threshold": args.threshold, "volume": str(args.volume)},
                overwrite=args.overwrite,
                voxel_size_um=voxel_size,
                mmap_layout=True,
            )
        elif args.overwrite and target.exists():
            shutil.rmtree(target)
    (out / "run.json").write_text(
        json.dumps({"faces": counts, "mode": args.mode, "threshold": args.threshold, "voxel_size_um": voxel_size}, indent=2)
        + "\n"
    )
    print(f"Retained faces: {counts} -> {out}")


if __name__ == "__main__":
    main()
