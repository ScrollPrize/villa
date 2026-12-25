"""Strict attached 3D NRRD I/O. Array axes are ZYX. Mesh coordinates are XYZ."""

from __future__ import annotations

import gzip
import math
import re
from pathlib import Path

import numpy as np

from .io import read_box


def origin_xyz(q):
    if len(q) != 3 or not all(type(i) is int and 0 <= i < 2**23 for i in q):
        raise ValueError("expected three nonnegative scan indices XYZ")
    return tuple(q)


def _header(f):
    raw = f.readline(64)
    n = len(raw)
    if raw.strip() not in (b"NRRD0004", b"NRRD0005"):
        raise ValueError("expected NRRD0004 or NRRD0005")
    fields = {}
    while True:
        line = f.readline(65537)
        n += len(line)
        if not line or n > 65536:
            raise ValueError("incomplete or large NRRD header")
        if line in (b"\n", b"\r\n"):
            break
        if line.startswith(b"#"):
            continue
        k, sep, v = line.rstrip().decode("ascii").partition(":")
        k = k.strip().lower()
        if not k or not sep or k in fields:
            raise ValueError("invalid or repeated header field")
        fields[k] = v.strip()
    if set(fields) & {
        "data file",
        "datafile",
        "line skip",
        "lineskip",
        "byte skip",
        "byteskip",
        "block size",
        "blocksize",
    }:
        raise ValueError("only attached unpadded NRRDs")
    if fields.get("dimension") != "3":
        raise ValueError("expected a single 3D NRRD array")
    shape = tuple(int(x) for x in fields.get("sizes", "").split())[::-1]
    if len(shape) != 3 or min(shape) < 1 or math.prod(shape) > 512**3:
        raise ValueError("invalid NRRD dimensions or more than 512 cubed voxels")
    dt = fields.get("type", "").lower()
    if dt in ("uchar", "unsigned char", "uint8", "uint8_t"):
        dtype = np.dtype("u1")
    elif dt in ("ushort", "unsigned short", "unsigned short int", "uint16", "uint16_t"):
        byte = fields.get("endian")
        if byte not in ("big", "little"):
            raise ValueError("16-bit NRRD needs endian")
        dtype = np.dtype(">u2" if byte == "big" else "<u2")
    else:
        raise ValueError("unsigned 8-bit or 16-bit NRRD required")
    encoded = fields.get("encoding", "").lower()
    if encoded not in ("gzip", "gz", "raw"):
        raise ValueError("NRRD needs gzip or raw storage")
    if fields.get("kinds", "domain domain domain").split() != ["domain"] * 3:
        raise ValueError("expected scalar volume")
    if "spacings" in fields and [float(k) for k in fields["spacings"].split()] != [
        1.0,
        1.0,
        1.0,
    ]:
        raise ValueError("mesh coordinates require voxel units")
    if "space directions" in fields:
        vec = fields["space directions"]
        matches = re.findall(r"\(([^()]*)\)", vec)
        if len(matches) != 3 or re.sub(r"\([^()]*\)", "", vec).strip():
            raise ValueError("invalid space directions")
        if not np.array_equal(
            np.array([[float(v) for v in s.split(",")] for s in matches]), np.eye(3)
        ):
            raise ValueError("mesh export needs unit, axis-aligned XYZ voxel indices")
    origin = None
    if "space origin" in fields:
        s = fields["space origin"]
        if not re.fullmatch(r"\([^()]*\)", s):
            raise ValueError("NRRD origin")
        vals = [float(k) for k in s[1:-1].split(",")]
        if any(not x.is_integer() for x in vals):
            raise ValueError("non-integer voxel origin")
        origin = origin_xyz([int(v) for v in vals])
    return shape, dtype, encoded, origin


def _layout(a, origin, axes):
    if axes == "xyz":
        return a, origin
    if axes == "zyx":
        return np.ascontiguousarray(a.T), None if origin is None else origin[::-1]
    raise ValueError("NRRD axes must be xyz or zyx")


def from_nrrd(f, *, axes="xyz"):
    """Read one attached NRRD at a binary stream's current position."""
    shape, dtype, encoded, origin = _header(f)
    length = math.prod(shape) * dtype.itemsize
    if encoded == "raw":
        raw = f.read(length + 1)
    else:
        with gzip.GzipFile(fileobj=f, mode="rb") as g:
            raw = g.read(length + 1)
    if len(raw) != length:
        raise ValueError("NRRD payload length")
    a = np.frombuffer(raw, dtype=dtype).reshape(shape)
    return _layout(a.astype(dtype.newbyteorder("="), copy=False), origin, axes)


def read_nrrd(path, *, axes="xyz"):
    with Path(path).open("rb") as f:
        return from_nrrd(f, axes=axes)


def write_nrrd(path, labels, origin, *, axes="xyz"):
    if labels.ndim != 3 or labels.dtype not in (np.uint8, np.uint16) or not labels.size:
        raise ValueError("expected unsigned ZYX")
    source, original = labels, origin_xyz(origin)
    labels, origin = _layout(source, original, axes)
    h = [
        "NRRD0005",
        "type: uint" + str(8 * labels.itemsize),
        "dimension: 3",
        "space: left-posterior-superior",
        "sizes: " + " ".join(map(str, labels.shape[::-1])),
        "space directions: (1,0,0) (0,1,0) (0,0,1)",
        "kinds: domain domain domain",
        "encoding: gzip",
        "space origin: (" + ",".join(map(str, origin)) + ")",
    ]
    if labels.itemsize > 1:
        h.append("endian: little")
    path = Path(path)
    a = np.ascontiguousarray(labels, dtype=labels.dtype.newbyteorder("<"))
    with path.open("xb") as f:
        f.write(("\n".join(h) + "\n\n").encode("ascii"))
        with gzip.GzipFile(
            filename="", fileobj=f, mode="wb", compresslevel=2, mtime=0
        ) as g:
            g.write(memoryview(a).cast("B"))
    check, base = read_nrrd(path, axes=axes)
    if base != original or not np.array_equal(source, check):
        raise OSError("NRRD round trip")


def load_volume(path, box=None, origin=None, *, axes="xyz"):
    """Return CT, XYZ index of its first voxel and coordinate source."""
    path = Path(path)
    offset = None if origin is None else origin_xyz(origin)
    if path.suffix.lower() == ".nrrd":
        vol, base = read_nrrd(path, axes=axes)
        if base is not None and offset is not None and base != offset:
            raise ValueError("origin contradicts NRRD")
        source = (
            "nrrd"
            if base is not None
            else ("provided" if offset is not None else "local")
        )
        corner = base or offset or (0, 0, 0)
        if box is not None:
            if (
                len(box) != 6
                or not all(type(x) is int for x in box)
                or any(
                    not 0 <= i < j <= n for i, j, n in zip(box[:3], box[3:], vol.shape)
                )
            ):
                raise ValueError("invalid NRRD subvolume in local ZYX")
            vol = np.ascontiguousarray(
                vol[tuple(slice(i, j) for i, j in zip(box[:3], box[3:]))]
            )
    else:
        if axes != "xyz":
            raise ValueError("axes flag only applies to NRRD files")
        if box is None:
            if path.suffix != ".npy":
                raise ValueError("Zarr input needs --box")
            a = np.load(path, allow_pickle=False, mmap_mode="r")
            box = [0, 0, 0, *a.shape]
        vol = read_box(path, box, allow_u16=True)
        vol = vol.astype(vol.dtype.newbyteorder("="), copy=False)
        corner = offset or (0, 0, 0)
        source = "provided" if offset is not None else "array"
    if box is not None:
        corner = origin_xyz([i + j for i, j in zip(corner, box[:3][::-1])])
    return vol, corner, source
