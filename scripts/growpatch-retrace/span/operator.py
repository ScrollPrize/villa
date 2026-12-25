"""Densify a trusted complete tifxyz survey without changing any of its XYZ values."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import os, tempfile, json
import numpy as np

from growpatch_retrace.mesh import (
    safe,
    proposal_files,
    check_mask,
    read_xyz,
    save_plane,
    canonical,
    describe,
    file_hash,
)
from growpatch_retrace.volume import zarr
from .base import digest
from .balance import balance, matched
from .proposal import METHODS as BASE_METHODS, propose, geom, safe as safe_geometry
from .surface import interpolate
from .readout import sample

VERSION = "0.2.0"
METHODS = (*BASE_METHODS, "half", "balance")


class Local:
    """Boxes in integer global ZYX coordinates, local NPY or Zarr v2 as source."""

    def __init__(self, path, origin):
        self.path = Path(path)
        if len(origin) != 3 or not all(
            type(i) is int and 0 <= i < 2**31 for i in origin
        ):
            raise ValueError("three nonnegative XYZ origin integers required")
        self.origin = np.array(origin[::-1], dtype=np.int64)
        if self.path.is_dir():
            spec = json.loads(safe(self.path / ".zarray").read_text())
            dims = spec["shape"]
            if spec["dtype"] != "|u1":
                raise ValueError("expected unsigned 8-bit Zarr")
            self.array = None
        else:
            if self.path.suffix != ".npy":
                raise ValueError("use a level directory or .npy array")
            a = np.load(safe(self.path), allow_pickle=False, mmap_mode="r")
            if a.ndim != 3 or a.dtype != np.uint8:
                raise ValueError("expected unsigned 8-bit ZYX array")
            self.array = a
            dims = a.shape
        if len(dims) != 3 or any(
            type(d) is not int or not 32 <= d < 2**31 for d in dims
        ):
            raise ValueError("expected a 3D CT of at least 32 samples per dimension")
        self.dims = np.array(dims)
        self.box = lru_cache(maxsize=40)(self._box)

    def _box(self, key):
        lo = 128 * np.array(key)
        hi = np.minimum(self.dims, lo + 128)
        lo = np.minimum(lo, hi - 32)
        a, at = zarr(self.path, list(map(int, (*lo, *hi))))
        return a, np.asarray(at)

    def __call__(self, lo, hi):
        from itertools import product

        a = np.asarray(lo) - self.origin
        b = np.asarray(hi) - self.origin
        if np.any(a < 0) or np.any(b > self.dims) or np.any(a >= b):
            raise ValueError("CT does not cover the chart and depth halo")
        if self.array is not None:
            return self.array[tuple(map(slice, a, b))]
        result = np.empty(b - a, np.uint8)
        for key in product(
            *(range(i // 128, (j - 1) // 128 + 1) for i, j in zip(a, b))
        ):
            part, orig = self.box(key)
            low = np.maximum(np.asarray(key) * 128, a)
            high = np.minimum(np.asarray(key) * 128 + 128, b)
            result[tuple(map(slice, low - a, high - a))] = part[
                tuple(map(slice, low - orig, high - orig))
            ]
        return result


def survey(path, volume_id, step):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("expected ordinary tifxyz directory")
    if type(step) is not int or not 2 <= step <= 96:
        raise ValueError("subdivisions outside 2..96")
    if not isinstance(volume_id, str) or not volume_id.strip():
        raise ValueError("supply the volume ID")
    attr = json.loads(safe(path / "meta.json").read_text())
    if attr.get("format") != "tifxyz" or attr.get("target_volume") != volume_id:
        raise ValueError("require a tifxyz survey tagged with this volume ID")
    scale = np.asarray(attr["scale"], float)
    if (
        scale.shape != (2,)
        or not np.all(np.isfinite(scale) & (scale > 0))
        or np.any(scale * step > 4)
    ):
        raise ValueError("invalid XYZ survey scale")
    points = read_xyz(path)
    check_mask(path, points.shape[:2])
    if points.dtype.kind != "f" or points.dtype.itemsize != 4:
        raise ValueError("please supply float32 anchors to preserve precision")
    return (
        points.astype("<f4", copy=False),
        (scale * step).tolist(),
        file_hash(path / "meta.json"),
    )


def reconstruct(path, source, volume_id, um, step=32, method="transport"):
    if method not in METHODS:
        raise ValueError("unknown method")
    if not (0 < um < 1e5):
        raise ValueError("voxel size")
    anchors, scale, input_meta = survey(path, volume_id, step)
    if (anchors.shape[0] - 1) * (anchors.shape[1] - 1) * step**2 > 1_000_000:
        raise ValueError("more than one million faces, select a smaller rectangle")
    if method in ("balance", "half") and (
        step != 32
        or min(anchors.shape[:2]) < 6
        or not np.allclose(scale, [0.5, 0.5], rtol=0, atol=1e-7)
    ):
        raise ValueError("use a 6x6 or larger pitch-64 chart and --step 32")
    q, n = interpolate(anchors, step)
    if not safe_geometry(geom(q.astype("<f4"), n)):
        raise ValueError("unsafe baseline")
    ct = sample(q, n, source)
    if method == "balance":
        surface = balance(q, n, ct, step, anchors)
    elif method == "half":
        source_fit = propose(q, n, ct, step, anchors, "transport")
        surface = matched(q, n, ct, step, anchors, source_fit)
    else:
        surface = propose(q, n, ct, step, anchors, method)
    xyz = surface.xyz
    geom_report = surface.report
    meta = describe(xyz, geom_report, volume_id, um)
    meta.update(scale=scale, authoring_tool="growpatch-retrace-span")
    receipt = dict(
        version=VERSION,
        volume_id=volume_id,
        voxel_um=float(um),
        step=step,
        method=method,
        anchors=int(anchors.size // 3),
        anchor_xyz_sha256=digest(anchors),
        input_meta_sha256=input_meta,
        rays_sha256=digest(ct),
        shape=list(xyz.shape[:2]),
        geometry=geom_report,
    )
    return xyz, meta, receipt


def verify(path):
    """An offline consistency check. A fresh reconstruction is required to test the CT."""
    root = Path(path)
    if root.is_symlink():
        raise ValueError("symlink in package")
    receipt = json.loads(safe(root / "span.json").read_text())
    expected = {f"surface/{p}" for p in proposal_files(root / "surface")}
    if (
        receipt["version"] not in ("0.1.0", VERSION)
        or set(receipt["files"]) != expected
        or receipt["method"]
        not in (BASE_METHODS if receipt["version"] == "0.1.0" else METHODS)
    ):
        raise ValueError("different version or file list")
    for k in expected:
        if file_hash(safe(root / k)) != receipt["files"][k]:
            raise ValueError("file digest mismatch " + k)
    xyz = read_xyz(root / "surface")
    meta = json.loads(safe(root / "surface/meta.json").read_text())
    g = receipt["geometry"]
    step = receipt["step"]
    if not (
        type(step) is int
        and 2 <= step <= 96
        and (xyz.shape[0] - 1) % step == 0
        and (xyz.shape[1] - 1) % step == 0
    ):
        raise ValueError("sampler geometry")
    anchors = xyz[::step, ::step]
    if (
        digest(xyz) != g["xyz_sha256"]
        or digest(anchors) != receipt["anchor_xyz_sha256"]
        or int(anchors.size // 3) != receipt["anchors"]
        or g["method"] != receipt["method"]
        or g["nominal_anchor_step"] != step
        or not np.isfinite(xyz).all()
        or list(xyz.shape[:2]) != receipt["shape"]
        or meta["target_volume"] != receipt["volume_id"]
        or meta["format"] != "tifxyz"
        or meta["voxel_size_um"] != receipt["voxel_um"]
    ):
        raise ValueError("receipt mismatch")
    _, n = interpolate(anchors, step)
    measured = geom(xyz, n)
    if not safe_geometry(measured) or any(
        not np.isclose(v, g[k], rtol=1e-10, atol=1e-10) for k, v in measured.items()
    ):
        raise ValueError("geometry mismatch")
    return receipt


def write(root, xyz, meta, receipt):
    root = Path(root)
    if root.is_symlink() or root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".span-") as tmp:
        stage = Path(tmp) / "proposal"
        folder = stage / "surface"
        folder.mkdir(parents=True)
        for j, k in enumerate("xyz"):
            save_plane(folder / (k + ".tif"), xyz[..., j])
        (folder / "meta.json").write_bytes(canonical(meta))
        files = {"surface/" + p.name: file_hash(p) for p in sorted(folder.iterdir())}
        (stage / "span.json").write_bytes(canonical(dict(receipt, files=files)))
        checked = verify(stage)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage, root)
    return checked
