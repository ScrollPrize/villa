"""Tifxyz anchors and a verifiable, separately named GrowPatch proposal."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np
import tifffile
from .geometry import inspect, quad_frame
from . import __version__


def canonical(r):
    return (
        json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(a):
    return sha(np.ascontiguousarray(a).view("u1"))


def file_hash(p):
    f = hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            f.update(part)
    return f.hexdigest()


def safe(p):
    if not p.is_file() or p.is_symlink():
        raise ValueError("missing ordinary file " + p.name)
    return p


def channel(p):
    with tifffile.TiffFile(safe(p)) as z:
        if (
            len(z.pages) != 1
            or len(z.pages[0].shape) != 2
            or np.prod(z.pages[0].shape) > 32_000_000
        ):
            raise ValueError("expected a single 2D channel")
        return z.pages[0].asarray()


def read_xyz(p):
    a = np.stack([channel(p / (axis + ".tif")) for axis in "xyz"], -1)
    if a.dtype.kind != "f" or a.dtype.itemsize not in (4, 8):
        raise ValueError("float XYZ channels required")
    return a


def proposal_files(folder):
    expected = {"x.tif", "y.tif", "z.tif", "meta.json"}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != expected:
        raise ValueError("unexpected surface inventory")
    return expected


def check_mask(path, shape, vertices=...):
    p = path / "mask.tif"
    if p.exists() or p.is_symlink():
        mask = channel(p)
        rows, cols = shape
        height, width = mask.shape
        if min(rows, cols, height, width) < 1 or height % rows or width % cols:
            raise ValueError("mask shape does not match coordinate grid")
        blocks = mask.reshape(rows, height // rows, cols, width // cols)
        valid = (blocks > 0).all(axis=(1, 3))
    else:
        p = path / "growth_exclusions.tif"
        if not p.exists() and not p.is_symlink():
            return None
        exclusions = channel(p)
        if exclusions.shape != shape or exclusions.dtype != np.uint8:
            raise ValueError("expected uint8 growth exclusions on the coordinate grid")
        valid = exclusions == 0
    if not valid[vertices].all():
        raise ValueError("masked anchor")
    return p


def from_quad(path, row, col, volume_id):
    path = Path(path)
    meta = json.loads(safe(path / "meta.json").read_text())
    if meta.get("format") != "tifxyz" or meta.get("target_volume") not in (
        None,
        "",
        volume_id,
    ):
        raise ValueError("quad requires matching tifxyz and volume ID")
    a = read_xyz(path)
    center, axes = quad_frame(a, row, col)
    record = {
        "row": row,
        "column": col,
        "xyz_sha256": fingerprint(a),
        "metadata_sha256": file_hash(path / "meta.json"),
    }
    quad = np.s_[row : row + 2, col : col + 2]
    mask = check_mask(path, a.shape[:2], quad)
    if mask is not None:
        record[mask.stem + "_sha256"] = file_hash(mask)
    p = path / "generations.tif"
    if p.exists() or p.is_symlink():
        generations = channel(p)
        if generations.shape != a.shape[:2] or not (generations[quad] >= 0).all():
            raise ValueError("invalid anchor generations")
        record["generations_sha256"] = file_hash(p)
    return center, axes, record


def describe(xyz, geom, volume_id, um):
    if (
        not isinstance(volume_id, str)
        or not volume_id.strip()
        or not (np.isfinite(um) and um > 0.0)
    ):
        raise ValueError("volume ID and positive voxel size required")
    q = xyz[(xyz >= 0).all(-1)]
    uid = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            "growpatch-retrace/" + volume_id + "/" + fingerprint(xyz),
        )
    )
    return dict(
        format="tifxyz",
        name="surface",
        type="seg",
        scale=[0.5, 0.5],
        uuid=uid,
        target_volume=volume_id,
        voxel_size_um=float(um),
        area_vx2=geom["mesh_area_voxels2"],
        area_cm2=geom["mesh_area_voxels2"] * (um / 10000.0) ** 2,
        bbox=[q.min(0).tolist(), q.max(0).tolist()],
        authoring_tool="growpatch-retrace",
    )


def save_plane(p, a):
    tifffile.imwrite(
        p, np.ascontiguousarray(a), metadata=None, photometric="minisblack"
    )
    q = channel(p)
    if q.dtype != a.dtype or not np.array_equal(q, a):
        raise OSError("TIFF round trip")


def write(path, trace, data, point, origin, kind, volume_id, um, *, anchor=None):
    """Verify the entire proposal in a sibling staging folder, then publish it locally."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    geom = inspect(trace.xyz, point, trace.axes, data.shape, origin)
    meta = describe(trace.xyz, geom, volume_id, um)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".retrace-") as tmp:
        root = Path(tmp) / "candidate"
        (root / "surface").mkdir(parents=True)
        (root / "diagnostics").mkdir()
        for k, j in enumerate("xyz"):
            save_plane(root / "surface" / (j + ".tif"), trace.xyz[..., k])
        (root / "surface/meta.json").write_bytes(canonical(meta))
        for key in ("measured", "agreement", "spread", "support", "heights"):
            save_plane(root / "diagnostics" / (key + ".tif"), getattr(trace, key))
        rec = dict(
            version=__version__,
            kind=kind,
            seed=np.asarray(point, dtype=float).tolist(),
            origin=np.asarray(origin, dtype=int).tolist(),
            shape=list(data.shape),
            volume_id=volume_id,
            voxel_um=float(um),
            input_dtype=data.dtype.str,
            input_sha256=fingerprint(data),
            frame=trace.axes.tolist(),
            xyz_sha256=fingerprint(trace.xyz),
            profiles=trace.profiles,
            geometry=geom,
            anchor=anchor,
            files={
                str(f.relative_to(root).as_posix()): file_hash(f)
                for f in sorted(root.rglob("*"))
                if f.is_file()
            },
        )
        (root / "trace.json").write_bytes(canonical(rec))
        checksum = file_hash(root / "trace.json")
        verify(root, checksum)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        os.rename(root, path)
    return checksum


def verify(path, expected=None):
    """Check files, coordinates, topology, support maps and geometric bounds on saved bytes."""
    p = Path(path)
    raw = safe(p / "trace.json").read_bytes()
    if expected is not None and sha(raw) != expected:
        raise ValueError("trace digest differs")
    r = json.loads(raw)
    if r.get("version") != __version__ or canonical(r) != raw:
        raise ValueError("receipt format")
    required = {"surface/" + k for k in proposal_files(p / "surface")}
    keys = ["measured", "agreement", "spread", "support", "heights"]
    required.update("diagnostics/" + q + ".tif" for q in keys)
    if set(r["files"]) != required:
        raise ValueError("inventory")
    if (p / "diagnostics").is_symlink():
        raise ValueError("untrusted output directory")
    for name in sorted(required):
        if file_hash(safe(p / name)) != r["files"][name]:
            raise ValueError("modified " + name)
    a = read_xyz(p / "surface")
    if fingerprint(a) != r["xyz_sha256"]:
        raise ValueError("coordinate digest")
    axes = np.asarray(r["frame"], dtype=float)
    if not 1 <= r["profiles"] <= 3 or r["kind"] not in ("ct", "midpoints"):
        raise ValueError("profile count or kind")
    geom = inspect(a, r["seed"], axes, r["shape"], r["origin"])
    if geom.keys() != r["geometry"].keys() or any(
        not np.isclose(v, r["geometry"][k], rtol=1e-10, atol=1e-10)
        for k, v in geom.items()
    ):
        raise ValueError("reported geometry")
    if json.loads((p / "surface/meta.json").read_bytes()) != describe(
        a, r["geometry"], r["volume_id"], r["voxel_um"]
    ):
        raise ValueError("surface metadata")
    diag = {k: channel(p / "diagnostics" / (k + ".tif")) for k in keys}
    for k, d in diag.items():
        if (
            d.shape != a.shape[:2]
            or not np.isfinite(d).all()
            or d.dtype != np.dtype("u1" if k in keys[:2] else "f4")
        ):
            raise ValueError("diagnostic shape/type")
    if np.any(diag["agreement"] > diag["measured"]) or np.any(
        diag["measured"] > r["profiles"]
    ):
        raise ValueError("vote counts")
    if np.any(diag["spread"] < 0.0) or np.any(diag["support"] < 0.0):
        raise ValueError("diagnostic bounds")
    ok = (a >= 0.0).all(-1)
    height = (a[ok] - np.asarray(r["seed"])) @ axes[2]
    if np.any(np.abs(height - diag["heights"][ok]) > 0.02):
        raise ValueError("diagnostic heights")
    return r
