"""Input, output and local geometry checks for Vesuvius tifxyz meshes."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as nd

from .volume import digest, sha


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def write(path, b):
    with Path(path).open("xb") as f:
        f.write(b)


def inspect(q):
    if (
        q.ndim != 3
        or q.dtype != np.float32
        or q.shape[-1] != 3
        or min(q.shape[:2]) < 9
        or not np.isfinite(q).all()
    ):
        raise ValueError("expected finite float32 XYZ")
    invalid = (q == -1).all(2)
    if np.any((q < 0).any(2) & ~invalid) or invalid.all():
        raise ValueError("invalid coordinates must be (-1, -1, -1)")
    return invalid


def load(folder):
    folder = Path(folder)
    mask = folder / "mask.tif"
    if mask.exists() or mask.is_symlink():
        raise ValueError(f"Unsupported {mask}. Export invalid vertices as (-1, -1, -1)")
    m = folder / "meta.json"
    if not m.is_file() or m.stat().st_size > 8 * 2**20:
        raise ValueError("expected tifxyz meta.json")
    meta = json.loads(m.read_bytes())
    if (
        not isinstance(meta, dict)
        or meta.get("format", "tifxyz") != "tifxyz"
        or meta.get("scale") != [0.25, 0.25]
    ):
        raise ValueError(
            "expected a tifxyz with scale [0.25, 0.25] in level-0 voxel coordinates"
        )
    arrays = []
    for name in "xyz":
        with tifffile.TiffFile(folder / (name + ".tif")) as f:
            t = f.pages[0]
            if (
                len(f.pages) != 1
                or len(t.shape) != 2
                or t.dtype != np.float32
                or t.size > 25000000
            ):
                raise ValueError("expected a single float32 TIFF plane")
            arrays.append(t.asarray())
    result = np.stack(arrays, 2)
    inspect(result)
    return result, meta


def save(folder, q, meta):
    """Write a new segment and re-open it. Never copy stale normals or area metadata."""
    invalid = inspect(q)
    folder = Path(folder)
    folder.mkdir()
    for i, name in enumerate("xyz"):
        tifffile.imwrite(
            folder / (name + ".tif"),
            np.ascontiguousarray(q[..., i]),
            photometric="minisblack",
            metadata=None,
        )
    out = {
        k: v
        for k, v in meta.items()
        if k
        in (
            "scale",
            "voxel_size_um",
            "target_volume",
            "volume_id",
            "voxel_size",
            "voxel_unit",
        )
    }
    ok = q[~invalid]
    out.update(
        format="tifxyz",
        type="seg",
        uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, digest(q) + "-" + folder.name)),
        name=folder.name,
        bbox=[ok.min(0).tolist(), ok.max(0).tolist()],
        authoring_tool="scrollphase-repair",
    )
    write(folder / "meta.json", encode(out))
    copy, r = load(folder)
    if digest(copy) != digest(q) or r != out:
        raise OSError("output round trip failed")
    return receipt(copy, r)


def receipt(q, meta):
    return {
        "vertices": digest(q),
        "shape": list(q.shape[:2]),
        "meta": sha(encode(meta)),
    }


def jobs(q, boxes):
    """Find holes with four intact rings. Optional rectangles may also cover suspect valid vertices."""
    holes = inspect(q)
    if boxes:
        selected = np.zeros_like(holes)
        for rect in boxes:
            if len(rect) != 4 or not all(type(t) == int for t in rect):
                raise ValueError("box must be row col height width")
            r, c, h, w = rect
            if (
                min(h, w) <= 0
                or min(r, c) < 0
                or r + h > q.shape[0]
                or c + w > q.shape[1]
            ):
                raise ValueError("box outside chart")
            region = selected[r : r + h, c : c + w]
            if region.any():
                raise ValueError("overlapping replacement boxes")
            region[:] = True
    else:
        selected = holes
    ids, count = nd.label(selected, structure=np.ones((3, 3), bool))
    if count > 100000:
        raise ValueError("many separate holes, select a local replacement box")
    missing = holes | selected
    for label, (y, x) in enumerate(nd.find_objects(ids), 1):
        rect = [y.start, x.start, y.stop - y.start, x.stop - x.start]
        info = dict(
            id=label, box=rect, status="skipped", count=int((ids[y, x] == label).sum())
        )
        if max(rect[2:]) > 64:
            info["reason"] = "larger than 64 by 64"
        elif min(x.start, y.start, q.shape[0] - y.stop, q.shape[1] - x.stop) < 4:
            info["reason"] = "less than four knots from an edge"
        else:
            sl = np.s_[y.start - 4 : y.stop + 4, x.start - 4 : x.stop + 4]
            patch = ids[sl] == label
            if (missing[sl] & ~patch).any():
                info["reason"] = "another missing or selected point in the collar"
            else:
                info["status"] = "candidate"
                yield info, sl, patch
                continue
        yield info, None, None


def change(original, proposal, missing):
    """Compare two triangles per affected quad with the boundary-only interpolation."""

    def triangles(x):
        p = x.astype("d")
        a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
        return 0.5 * np.stack([np.cross(b - a, c - a), np.cross(c - a, d - a)], 2)

    zone = missing[:-1, :-1] | missing[:-1, 1:] | missing[1:, 1:] | missing[1:, :-1]
    u = triangles(original)[zone]
    v = triangles(proposal)[zone]
    a = np.linalg.norm(u, axis=2)
    b = np.linalg.norm(v, axis=2)
    if not np.isfinite(v).all() or min(a.min(), b.min()) < 1.0e-6:
        raise ValueError("degenerate triangle")
    r = b / a
    alignment = (u * v).sum(-1) / (a * b)
    if alignment.min() <= 0 or np.any((v[:, 0] * v[:, 1]).sum(-1) <= 0):
        raise ValueError("reversed local orientation")
    delta = np.linalg.norm(proposal[missing].astype("d") - original[missing], axis=1)
    return dict(
        triangles=int(r.size),
        minimum_alignment=float(alignment.min()),
        area_ratio=float(b.sum() / a.sum()),
        area_ratio_limits=[float(r.min()), float(r.max())],
        from_plate_max=float(delta.max()),
        from_plate_mean=float(delta.mean()),
    )
