"""Predict a stack of surface probabilities with a linear STOS model on a CUDA GPU."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np


def normals(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute column x row unit normals, using one-sided edges next to holes."""
    if min(valid.shape) < 2:
        return np.full_like(xyz, np.nan, dtype=float)
    a = np.where(valid[..., None], xyz, np.nan)

    def tangent(axis: int) -> np.ndarray:
        p = a.swapaxes(0, axis)
        edge = np.diff(p, axis=0)
        v = np.empty_like(p)
        v[0], v[-1] = edge[0], edge[-1]
        mid = (p[2:] - p[:-2]) * 0.5
        side = np.where(np.isfinite(edge[:-1]), edge[:-1], edge[1:])
        v[1:-1] = np.where(np.isfinite(mid), mid, side)
        return v.swapaxes(0, axis)

    n = np.cross(tangent(1), tangent(0))
    n[~valid] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def verify_checkpoint(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected_sha256.lower()}, got {actual}")


def predict(args: argparse.Namespace) -> np.ndarray:
    verify_checkpoint(args.checkpoint, args.checkpoint_sha256)
    import torch
    from vc_reader import tifxyz

    from vesuvius.ink_detection.stos.data import try_open_raw_zarr
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.volume_io import open_volume

    from .surface import Engine

    surface = tifxyz.read(args.tifxyz, mask=False)
    xyz = surface.xyz.astype(np.float64) * args.scale
    mask = surface.valid & np.isfinite(xyz).all(axis=-1)
    if not mask.any():
        raise ValueError("Empty TIFXYZ surface")
    normal = normals(xyz, mask) if any(args.surface_offsets) else None

    saved = (
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.benchmark,
    )
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
        model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=torch.device(args.device))
        engine = Engine(model.eval(), precision=args.precision)
        del model
        volume = try_open_raw_zarr(args.volume, args.resolution)
        if volume is None:
            volume = open_volume(args.volume, args.resolution)
        return engine.predict(
            volume,
            xyz,
            normal,
            mask,
            args.surface_offsets,
            batch_size=args.batch_size,
            cache_mib=args.cache_mib,
        )
    finally:
        (
            torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.benchmark,
        ) = saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "tifxyz", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--volume", required=True)
    p.add_argument("--resolution", type=int, default=0)
    p.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    p.add_argument(
        "--checkpoint-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest of --checkpoint.",
    )
    p.add_argument(
        "--surface-offsets",
        type=float,
        nargs="+",
        default=[0.0],
        metavar="D",
        help="Signed voxel distances on the column x row normal. Default 0.",
    )
    p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="bf16")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cache-mib", type=int, default=512)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    path = args.out
    if path.suffix != ".npz" or not path.parent.is_dir() or path.is_symlink() or path.is_dir():
        raise ValueError("Use a .npz file path in an existing folder")
    if path.exists() and not args.overwrite:
        raise ValueError("Output already exists; pass --overwrite to replace it")
    if not np.isfinite([args.scale, *args.surface_offsets]).all() or args.scale <= 0 or args.resolution < 0:
        raise ValueError("Use finite offsets, a positive scale and a nonnegative resolution")
    if not 1 <= args.batch_size <= 64 or args.cache_mib < 0:
        raise ValueError("Use a batch of 1 to 64 and a nonnegative cache budget")
    a = predict(args)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, prob_DHW=a, offsets=np.asarray(args.surface_offsets, np.float64))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if args.overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
            tmp.unlink()
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"{np.isfinite(a).sum():,} finite scores across {len(a)} planes in {path}")


if __name__ == "__main__":
    main()
