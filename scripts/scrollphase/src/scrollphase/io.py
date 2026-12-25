"""Local, bounded reads of community formats and float32 tifxyz output."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import uuid
from pathlib import Path

import numpy as np
import tifffile


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def _triple(x):
    if (
        not isinstance(x, (list, tuple))
        or len(x) != 3
        or not all(type(i) == int and 0 < i < 2**31 for i in x)
    ):
        raise ValueError("expected three positive sizes in z,y,x order")
    return tuple(x)


def read_box(path, box, max_voxels=512**3, *, allow_u16=False):
    """Read a half-open local ZYX box without silently manufacturing empty chunks."""
    allowed = ("|u1", "<u2", ">u2") if allow_u16 else ("|u1",)
    path = Path(path)
    if len(box) != 6 or not all(type(t) == int for t in box):
        raise ValueError("expected 6 integer coordinates")
    lo, hi = box[:3], box[3:]
    if any(a < 0 or a >= b for a, b in zip(lo, hi)):
        raise ValueError("invalid region")
    extent = tuple(b - a for a, b in zip(lo, hi))
    if math.prod(extent) > max_voxels:
        raise ValueError("crop too large, split it into smaller regions")
    if path.suffix == ".npy" and path.is_file():
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            a.ndim != 3
            or a.dtype.str not in allowed
            or any(y > x for x, y in zip(a.shape, hi))
        ):
            raise ValueError("unsupported ZYX volume dtype, shape or bounds")
        return np.array(
            a[tuple(slice(i, j) for i, j in zip(lo, hi))], copy=True, order="C"
        )
    z = json.loads((path / ".zarray").read_text())
    shape = _triple(z["shape"])
    chunks = _triple(z["chunks"])
    if (
        z.get("zarr_format") != 2
        or z["order"] != "C"
        or z["dtype"] not in allowed
        or z["filters"]
        or math.prod(chunks) > 512**3
    ):
        raise ValueError(
            "expected Zarr v2, C order, supported unsigned ZYX type without filters"
        )
    sep = z.get("dimension_separator", ".")
    if sep not in {".", "/"} or any(y > x for x, y in zip(shape, hi)):
        raise ValueError("bad separator or out of bounds crop")
    conf = z["compressor"]
    if conf is not None:
        if conf.get("id") not in ("blosc", "zstd", "gzip", "zlib", "lz4"):
            raise ValueError("unsupported compressor")
        import numcodecs

        codec = numcodecs.get_codec(conf)
    dtype = np.dtype(z["dtype"])
    out = np.empty(extent, dtype)
    parts = [range(i // k, (j - 1) // k + 1) for i, j, k in zip(lo, hi, chunks)]
    for key in itertools.product(*parts):
        f = path / sep.join(map(str, key))
        if not f.is_file():
            raise FileNotFoundError("missing required chunk " + str(f))
        if f.stat().st_size > 2 * math.prod(chunks) * dtype.itemsize + 65536:
            raise ValueError("oversize chunk " + str(f))
        raw = f.read_bytes()
        if conf is None:
            sub = np.frombuffer(raw, dtype).reshape(chunks)
        else:
            # Inspect the decoded size too. A short decode must not leave a stale tail.
            decoded = codec.decode(raw)
            sub = np.frombuffer(decoded, dtype).reshape(chunks)
        p, q = [], []
        for k, a, b, c in zip(key, lo, hi, chunks):
            start, end = max(a, k * c), min(b, (k + 1) * c)
            p.append(slice(start - a, end - a))
            q.append(slice(start - k * c, end - k * c))
        out[tuple(p)] = sub[tuple(q)]
    return out


def area(q, mask):
    """Area of supported complete quads, split along their 00 to 11 diagonal."""
    good = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    a, b, c, d = (
        x[good].astype(np.float64)
        for x in (q[:-1, :-1], q[:-1, 1:], q[1:, :-1], q[1:, 1:])
    )
    v = np.linalg.norm(np.cross(b - a, d - a), axis=-1) + np.linalg.norm(
        np.cross(d - a, c - a), axis=-1
    )
    return float(0.5 * v.sum()), int(good.sum())


def save_sheet(folder, q, mask, pitch, voxel_um, volume_id):
    folder = Path(folder)
    if (
        q.shape != mask.shape + (3,)
        or mask.dtype != np.bool_
        or mask.ndim != 2
        or not mask.any()
    ):
        raise ValueError("shape or empty sheet")
    if not 0 < pitch or not 0 < voxel_um or not np.isfinite(voxel_um):
        raise ValueError("positive spacing required")
    q = np.asarray(q, dtype=np.float32)
    if not np.isfinite(q[mask]).all() or q[mask].min() < 0:
        raise ValueError("invalid sheet coordinates")
    data = np.where(mask[..., None], q, np.float32(-1))
    vx, quads = area(data, mask)
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "name": folder.name,
        "uuid": str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                str(volume_id) + "#" + folder.name + "#" + digest(data),
            )
        ),
        "scale": [1.0 / pitch] * 2,
        "voxel_size_um": voxel_um,
        "area_vx2": vx,
        "area_cm2": vx * (voxel_um / 10000) ** 2,
        "bbox": [q[mask].min(0).tolist(), q[mask].max(0).tolist()],
        "target_volume": volume_id,
        "authoring_tool": "scrollphase",
    }
    folder.mkdir()
    for i, k in enumerate("xyz"):
        f = folder / (k + ".tif")
        tifffile.imwrite(
            f,
            np.ascontiguousarray(data[..., i]),
            photometric="minisblack",
            metadata=None,
        )
        v = tifffile.imread(f)
        if v.dtype != np.float32 or not np.array_equal(v, data[..., i]):
            raise OSError("tifxyz round trip failed")
    (folder / "meta.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    return {
        "name": folder.name,
        "vertices": int(mask.sum()),
        "quads": quads,
        "area_cm2": meta["area_cm2"],
        "xyz_sha256": digest(data),
    }
