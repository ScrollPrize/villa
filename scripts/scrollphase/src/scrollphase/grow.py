"""Trace one papyrus sheet from a surveyed point and a local orientation.

This heuristic differs from the ordered solver. No optimality certificate is
claimed for the sequence of peak assignments and continuous surface estimates.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .io import digest, read_box, save_sheet
from .transport import basis, fence, group, raster, recover, split
from .walls import medial


def _box(evidence, seed, origin):
    if (
        evidence.dtype != np.uint8
        or evidence.ndim != 3
        or min(evidence.shape) < 32
        or max(evidence.shape) > 512
        or evidence.size > 512**3
    ):
        raise ValueError("expected 3D uint8 array, 32 to 512 samples per axis")
    point = np.asarray(seed, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if any(q.shape != (3,) or not np.isfinite(q).all() for q in (point, origin)):
        raise ValueError("finite world XYZ coordinates required")
    if (
        np.any(origin < 0)
        or np.any(origin != np.floor(origin))
        or np.any(origin + evidence.shape[::-1] > 2**24)
    ):
        raise ValueError("world voxel coordinates must fit float32 integer range")
    rel = point - origin
    if (rel < 2).any() or (rel > np.asarray(evidence.shape[::-1]) - 3).any():
        raise ValueError("seed outside usable crop")
    return point, origin, rel


def trace(
    evidence,
    seed,
    normal,
    *,
    tangent=None,
    guide=None,
    origin=(0, 0, 0),
    ct=None,
    extent=96,
):
    """Grow a two-voxel pitch patch. Inputs are registered ZYX arrays.

    All vector arguments are XYZ. Supply ct only for *medial* evidence. A
    normal points along increasing height. The seed is preserved in float32.
    """
    point, origin, p = _box(evidence, seed, origin)
    if type(extent) != int or not 16 <= extent <= 128 or extent % 2:
        raise ValueError("extent must be an even integer from 16 to 128")
    frame = basis(normal, tangent, guide)
    if ct is not None:
        if ct.shape != evidence.shape or ct.dtype.str not in ("|u1", "<u2", ">u2"):
            raise ValueError("registered uint8 or uint16 CT required")
        if int(ct.max()) == int(ct.min()):
            raise ValueError("constant CT")
    cue, base = raster(evidence, p, frame, span=extent)
    mid = extent // 2
    center = cue.shape[-1] // 2
    neighborhood = cue[mid - 2 : mid + 3, mid - 2 : mid + 3, center - 5 : center + 6]
    if np.max(neighborhood) < 0.18 or np.ptp(neighborhood) < 0.01:
        raise ValueError("no local evidence near the seed")
    atoms = split(cue)
    raw = group(atoms, cue.shape[:2])
    q, fit = recover(cue, raw)
    q = q.astype("f")
    observed = fit["observed"].astype("f")
    support = fence(q, observed)
    if ct is not None:
        updated, _change = medial(q, ct, p, frame)
    else:
        updated = q.copy()
    updated[mid, mid] = 0.0
    local = base + updated[..., None] * frame[2]
    xyz = (local + origin).astype("f")
    xyz[mid, mid] = point
    valid = support & (
        (local >= 0) & (local <= np.asarray(evidence.shape[::-1]) - 1)
    ).all(axis=2)
    # Never export a detached island after clipping to the input box.
    from scipy.ndimage import label

    labs, _ = label(valid)
    center = labs[mid, mid]
    if not center:
        raise ValueError("unavailable seed")
    valid &= labs == center
    if not ((raw[1] > 0) & valid).any() or valid.sum() < 25:
        raise ValueError("no supported patch at this seed")
    return {
        "xyz": xyz,
        "valid": valid,
        "depth": updated.astype("f"),
        "initial": q,
        "observed": observed,
        "linked": raw[1].copy(),
        "frame": frame,
    }


def write(out, result, *, report, volume_id, voxel_um):
    out = Path(out)
    if out.exists():
        raise FileExistsError("new output folder required")
    if not volume_id or not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("volume and pitch required")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "trace"
        stage.mkdir()
        rec = save_sheet(
            stage / "surface", result["xyz"], result["valid"], 2, voxel_um, volume_id
        )
        if not rec["quads"]:
            raise ValueError("empty surface")
        np.savez_compressed(stage / "trace.npz", **result)
        r = dict(report, sheet=rec, volume=volume_id, voxel_um=voxel_um)
        (stage / "trace.json").write_text(
            json.dumps(r, indent=2, allow_nan=False) + "\n"
        )
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return r


def run(args):
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    data = read_box(args.scores, args.box)
    origin = [a + b for a, b in zip(args.origin, args.box[:3])][::-1]
    if args.medial_ct and args.kind != "medial":
        raise ValueError("the CT refinement applies to a medial surface only")
    ct = read_box(args.medial_ct, args.box, allow_u16=True) if args.medial_ct else None
    result = trace(
        data,
        args.seed,
        args.normal,
        origin=origin,
        tangent=args.tangent,
        guide=args.guide,
        ct=ct,
        extent=args.extent,
    )
    report = {
        "kind": args.kind,
        "seed_xyz": args.seed,
        "frame_xyz": result["frame"].tolist(),
        "box_zyx": args.box,
        "origin_xyz": origin,
        "evidence_sha256": digest(data),
        "ct_sha256": digest(ct) if ct is not None else None,
        "extent": args.extent,
        "pitch": 2,
    }
    return write(
        args.output,
        result,
        report=report,
        volume_id=args.volume_id,
        voxel_um=args.voxel_um,
    )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "scores", help="uint8 higher-is-better score array (.npy or local Zarr v2)"
    )
    p.add_argument("output", help="fresh folder")
    p.add_argument(
        "--box",
        type=int,
        nargs=6,
        required=True,
        help="half-open local ZYX bounds, low then high",
    )
    p.add_argument(
        "--origin",
        type=int,
        nargs=3,
        default=[0, 0, 0],
        help="world ZYX origin of the input arrays",
    )
    p.add_argument(
        "--seed", type=float, nargs=3, required=True, help="surveyed world XYZ point"
    )
    p.add_argument(
        "--normal", type=float, nargs=3, required=True, help="local normal in XYZ"
    )
    p.add_argument(
        "--tangent", type=float, nargs=3, help="optional column direction in XYZ"
    )
    p.add_argument("--guide", type=float, nargs=3, help="optional row direction in XYZ")
    p.add_argument("--kind", choices=("recto", "medial"), required=True)
    p.add_argument(
        "--medial-ct",
        help="registered raw CT in the same box. Only for medial scores near 7.91 microns",
    )
    p.add_argument(
        "--extent", type=int, default=96, help="half width in voxels, even, 16 to 128"
    )
    p.add_argument("--volume-id", required=True)
    p.add_argument("--voxel-um", type=float, required=True)
    return p


def main():
    result = run(options().parse_args())
    print(
        "Retained",
        result["sheet"]["vertices"],
        "vertices and",
        result["sheet"]["quads"],
        "quads",
    )
