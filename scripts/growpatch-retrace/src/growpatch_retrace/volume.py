"""Strict local reads. World points are XYZ. The array and crop box are always ZYX."""

from __future__ import annotations
import gzip, io, itertools, json, math, re
from pathlib import Path
import numpy as np


def region(dims, box=None):
    if len(dims) != 3 or not all(type(a) is int and 1 <= a < 2**32 for a in dims):
        raise ValueError("unsupported shape")
    bounds = (0, 0, 0, *dims) if box is None else tuple(box)
    if len(bounds) != 6 or not all(type(a) is int for a in bounds):
        raise ValueError("six integer crop coordinates required")
    lo, hi = bounds[:3], bounds[3:]
    if not all(0 <= a < b <= d for a, b, d in zip(lo, hi, dims)):
        raise ValueError("empty or out-of-bounds crop")
    axes = tuple(b - a for a, b in zip(lo, hi))
    if max(axes) > 512 or math.prod(axes) > 320**3 or min(axes) < 32:
        raise ValueError(
            "expected a local crop of 32 to 512 on each axis and at most 320³ samples"
        )
    return lo, hi, axes


def _kind(dt):
    if dt not in ("|u1", "<u2", ">u2"):
        raise ValueError("16-bit or 8-bit unsigned data required")
    return np.dtype(dt)


def nrrd(raw, order):
    """Read a small attached volume. Use order=zyx for the historical Paris 4 dumps."""
    if order not in ("xyz", "zyx"):
        raise ValueError("declare xyz or zyx NRRD axes")
    sep = b"\r\n\r\n" if b"\r\n\r\n" in raw[:16384] else b"\n\n"
    head, div, body = raw.partition(sep)
    if not div or len(head) > 16384:
        raise ValueError("missing attached header")
    lines = head.decode("ascii").splitlines()
    if not lines or not re.fullmatch(r"NRRD000[1-5]", lines[0]):
        raise ValueError("NRRD format")
    info = {}
    for line in lines[1:]:
        if line.startswith("#"):
            continue
        k, colon, val = line.partition(":")
        k = k.strip().lower()
        if (
            k in info
            or k
            in {
                "data file",
                "datafile",
                "line skip",
                "lineskip",
                "byte skip",
                "byteskip",
                "block size",
                "blocksize",
                "space dimension",
            }
            or not colon
        ):
            raise ValueError("unsupported NRRD header field or duplicate")
        info[k] = val.strip()
    if info.get("dimension") != "3":
        raise ValueError("NRRD rank")
    sizes = tuple(map(int, info.get("sizes", "").split()))
    region(sizes)
    options = {
        "uint8": "|u1",
        "uint8_t": "|u1",
        "unsigned char": "|u1",
        "uchar": "|u1",
        "uint16": "u2",
        "uint16_t": "u2",
        "unsigned short": "u2",
        "ushort": "u2",
    }
    typ = options.get(info.get("type"))
    if typ == "u2":
        e = info.get("endian")
        if e not in ("little", "big"):
            raise ValueError("declare endianness")
        typ = ("<" if e == "little" else ">") + typ
    dtype = _kind(typ)
    if "space directions" in info:
        val = info["space directions"]
        vectors = re.findall(r"\(([^()]+)\)", val)
        if (
            re.sub(r"\([^()]+\)", "", val).strip()
            or len(vectors) != 3
            or not np.array_equal(
                np.asarray([[float(v) for v in k.split(",")] for k in vectors]),
                np.eye(3),
            )
        ):
            raise ValueError("expected axis-aligned voxel-index coordinates")
    if "spacings" in info and not np.array_equal(
        np.asarray(info["spacings"].split(), float), np.ones(3)
    ):
        raise ValueError("nonunit spacings")
    expected = dtype.itemsize * math.prod(sizes)
    if info.get("encoding") in ("gzip", "gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
            body = stream.read(expected + 1)
    elif info.get("encoding") != "raw":
        raise ValueError("unsupported NRRD encoding")
    if len(body) != expected:
        raise ValueError("NRRD byte count")
    a = np.frombuffer(body, dtype).reshape(sizes, order="F")
    start = None
    if "space origin" in info:
        s = info["space origin"]
        if not re.fullmatch(r"\([^()]*\)", s):
            raise ValueError("invalid NRRD origin")
        coords = [float(k) for k in s[1:-1].split(",")]
        if len(coords) != 3 or not all(k.is_integer() for k in coords):
            raise ValueError("origin must contain integer indices")
        start = tuple(int(k) for k in coords)
    if order == "xyz":
        a = a.transpose(2, 1, 0)
    elif start is not None:
        start = start[::-1]
    return np.ascontiguousarray(a, dtype=dtype.newbyteorder("=")), start


def zarr(level, box):
    z = json.loads((level / ".zarray").read_text())
    sep = z.get("dimension_separator", ".")
    if (
        z.get("zarr_format") != 2
        or z.get("order") != "C"
        or z.get("filters") not in (None, [])
        or sep not in (".", "/")
    ):
        raise ValueError("expected C-order unfiltered Zarr v2")
    dt = _kind(z.get("dtype"))
    lo, hi, size = region(z["shape"], box)
    chunks = z["chunks"]
    if (
        len(chunks) != 3
        or not all(type(c) is int and 0 < c <= 1024 for c in chunks)
        or math.prod(chunks) > 384**3
    ):
        raise ValueError("unsupported chunks")
    decoder = None
    if z["compressor"] is not None:
        config = z["compressor"]
        if config.get("id") not in ("blosc", "zstd", "zlib", "gzip", "lz4"):
            raise ValueError("unsupported Zarr compressor")
        import numcodecs

        decoder = numcodecs.get_codec(config)
    values = np.empty(size, dtype=dt.newbyteorder("="))
    n = math.prod(chunks) * dt.itemsize
    for key in itertools.product(
        *(range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, chunks))
    ):
        path = level / sep.join(map(str, key))
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size > 2 * n + 65536:
            raise ValueError("chunk too large")
        data = path.read_bytes()
        if decoder:
            data = decoder.decode(data)
        if memoryview(data).nbytes != n:
            raise ValueError("decoded chunk size")
        piece = np.frombuffer(data, dtype=dt).reshape(chunks)
        src = []
        dst = []
        for i, c, a, b in zip(key, chunks, lo, hi):
            left = max(i * c, a)
            right = min((i + 1) * c, b)
            src.append(slice(left - i * c, right - i * c))
            dst.append(slice(left - a, right - a))
        values[tuple(dst)] = piece[tuple(src)]
    return values, lo


def volume(path, box=None, origin=None, *, nrrd_axes=None):
    """Return the local array and world XYZ location of its first voxel."""
    p = Path(path)
    if p.is_dir():
        if nrrd_axes is not None:
            raise ValueError("NRRD axes only apply to an NRRD")
        a, lo = zarr(p, box)
    else:
        if p.suffix.lower() == ".nrrd":
            if p.stat().st_size > 154 * 1024**2:
                raise ValueError("oversize NRRD")
            raw, start = nrrd(p.read_bytes(), nrrd_axes)
            if origin is not None and start is not None and tuple(origin) != start:
                raise ValueError("conflicting NRRD and caller origins")
            if start is not None:
                origin = start
        elif p.suffix.lower() == ".npy" and nrrd_axes is None:
            raw = np.load(p, allow_pickle=False, mmap_mode="r")
            _kind(raw.dtype.str)
        else:
            raise ValueError("expected local Zarr v2 level, .npy or .nrrd")
        lo, hi, _ = region(raw.shape, box)
        a = np.ascontiguousarray(
            raw[tuple(map(slice, lo, hi))], dtype=raw.dtype.newbyteorder("=")
        )
    if origin is None:
        origin = (0, 0, 0)
    if len(origin) != 3 or not all(
        isinstance(z, (int, np.integer)) and z >= 0 for z in origin
    ):
        raise ValueError("integer XYZ origin required")
    return a, tuple(int(v) + k for v, k in zip(origin, lo[::-1]))
