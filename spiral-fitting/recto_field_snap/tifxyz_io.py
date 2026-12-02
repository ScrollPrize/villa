"""MIT-Licensed Byte-Exact `.tifxyz` Surface Mesh Reader/Writer for Vesuvius Challenge.

Copyright (c) 2026 HoloSnap Contributors
SPDX-License-Identifier: MIT

Implements the exact on-disk `.tifxyz` QuadSurface contract shared across:
  - `Volume Cartographer 3D` (`VC3D` C++ `QuadSurface`, `vc_render_tifxyz`, `flatboi`)
  - `ScrollPrize/villa` (`spiral-fitting/tifxyz.py`, `surface_orientation.py`, `render_ink.py`)
  - `score_band.py` / `consistent-snap` geometry scorers

Key Contract Guarantees:
  1. `x.tif`, `y.tif`, `z.tif` are 2D `float32` IEEE-754 grids `(H, W)`.
  2. Invalid / hole vertices are canonically written as `(-1.0, -1.0, -1.0)` across ALL THREE
     channels (`x = y = z = -1.0`), matching `ScrollPrize/villa/spiral-fitting/tifxyz.py` L42
     (`np.isfinite(zyxs).all(axis=-1) & np.any(zyxs != -1.0, axis=-1)`). Valid `z == 0.0`
     first-slice vertices are preserved without truncation.
  3. `meta.json["scale"]` stores the **reciprocal** grid density `[1 / step_y, 1 / step_x]`
     (e.g., `[0.05, 0.05]` for native `20 vx` mesh spacing, never `[20.0, 20.0]`).
  4. `meta.json["bbox"]` stores `[[xmin, ymin, zmin], [xmax, ymax, zmax]]` in `[X, Y, Z]` order.
  5. Supports `grid_orientation` (`z_direction_is_top_to_bottom`) & `surface_orientation`
     metadata, preserves existing `meta.json` keys and derives/updates `area_cm2` & `area_vx2`
     even when `voxel_size_um` is omitted, plus optional `float32` sidecar channels.
  6. Zero-dependency Baseline TIFF (`magic=42`) & BigTIFF (`magic=43`) reader/writer. Writes
     standard uncompressed (`Compression=1`, `Predictor=1`) float32 TIFFs by default for universal
     compatibility with `PIL.Image`, `tifffile` without `imagecodecs`, and `VC3D`, while still
     decoding Deflate (`Compression=8`), LZW (`Compression=5`), and `Predictor=3` inputs cleanly
     in pure NumPy.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any, Iterator, Mapping
from uuid import uuid4
import zlib

import numpy as np

GRID_ORIENTATION_KEY = "grid_orientation"
SURFACE_ORIENTATION_KEY = "surface_orientation"
INVALID_SENTINEL = np.float32(-1.0)


def valid_vertex_mask_villa(zyxs: np.ndarray) -> np.ndarray:
    """Match `ScrollPrize/villa/spiral-fitting/tifxyz.py` L42 valid-vertex rule verbatim.

    A vertex is valid iff all three `(z, y, x)` coordinates are finite and not all equal to `-1.0`.
    Preserves valid `z == 0.0` first-slice vertices and any non-negative coordinates.
    """
    arr = np.asarray(zyxs)
    return np.isfinite(arr).all(axis=-1) & np.any(arr != INVALID_SENTINEL, axis=-1)


def refuse_inplace_band_dir(meshes_dir: str | os.PathLike[str], out_dir: str | os.PathLike[str]) -> None:
    """Refuse an `out_dir` that is or contains `meshes_dir`, since replacing it would remove the input."""
    src = Path(meshes_dir).resolve()
    dst = Path(out_dir).resolve()
    if src == dst or dst in src.parents:
        raise ValueError(
            f"Refusing unsafe overwrite: out_dir ({dst}) must not be or contain meshes_dir ({src})."
        )


@contextlib.contextmanager
def atomic_band_publish(
    out_dir: str | os.PathLike[str],
    *,
    meshes_dir: str | os.PathLike[str] | None = None,
    overwrite: bool = False,
) -> Iterator[Path]:
    """Stage all band outputs into a private sibling directory and commit atomically on success.

    - Refuses an `out_dir` that is or contains `meshes_dir` (`ValueError`).
    - Refuses overwriting an existing `out_dir` unless `overwrite=True` (`FileExistsError`).
    - If `overwrite=True`, moves existing `out_dir` to a sibling backup first, swaps staging into
      `out_dir`, restores backup if the final rename fails, and deletes backup only after commit.
    """
    if meshes_dir is not None:
        refuse_inplace_band_dir(meshes_dir, out_dir)
    dest = Path(out_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(
            f"Destination band directory {dest} already exists and overwrite=False "
            "(pass overwrite=True / --overwrite to replace atomically)."
        )
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{dest.name}.staging.{os.getpid()}.{uuid4().hex[:10]}"
    staging.mkdir(mode=0o700, parents=False, exist_ok=False)
    committed = False
    try:
        yield staging
        if not dest.exists():
            os.replace(staging, dest)
            committed = True
        else:
            if not overwrite:
                raise FileExistsError(f"Destination {dest} appeared during staging and overwrite=False.")
            backup = parent / f".{dest.name}.backup.{os.getpid()}.{uuid4().hex[:10]}"
            try:
                os.replace(dest, backup)
                os.replace(staging, dest)
                committed = True
            except BaseException:
                if backup.exists() and not dest.exists():
                    os.replace(backup, dest)
                raise
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if not committed and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


@dataclass(frozen=True)
class GridOrientation:
    """Grid axis orientation relative to canonical spiral order (`[z, theta]`)."""

    reverse_columns: bool = False
    reverse_rows: bool = False
    z_direction_is_top_to_bottom: bool | None = None

    @classmethod
    def export_layout(cls, z_direction_is_top_to_bottom: bool | None) -> GridOrientation:
        return cls(
            reverse_columns=True,
            reverse_rows=(z_direction_is_top_to_bottom is False),
            z_direction_is_top_to_bottom=z_direction_is_top_to_bottom,
        )

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> GridOrientation:
        block = meta.get(GRID_ORIENTATION_KEY)
        if isinstance(block, Mapping):
            z_top = block.get("z_direction_is_top_to_bottom")
            return cls.export_layout(z_top if isinstance(z_top, bool) or z_top is None else bool(z_top))
        return cls()

    def apply(self, grid: np.ndarray) -> np.ndarray:
        axes = tuple(ax for ax, rev in ((0, self.reverse_rows), (1, self.reverse_columns)) if rev)
        if not axes:
            return grid
        return np.ascontiguousarray(np.flip(grid, axis=axes))


@dataclass
class TifxyzSurface:
    """In-memory representation of a `.tifxyz` 2D parameterised 3D surface grid."""

    zyxs: np.ndarray  # shape (H, W, 3), float32, channel order [z, y, x]
    scale_yx: tuple[float, float] = (0.05, 0.05)  # reciprocal [1/step_y, 1/step_x]
    uuid: str = field(default_factory=lambda: str(uuid4()))
    source: str = "holosnap"
    voxel_size_um: float | None = None
    grid_orientation: dict[str, Any] | None = None
    surface_orientation: Any | None = None
    snap_conf: np.ndarray | None = None  # optional (H, W) float32 confidence in [0, 1] or -1 sentinel
    winding: np.ndarray | None = None  # optional (H, W) float32 winding map
    extra_channels: dict[str, np.ndarray] = field(default_factory=dict)
    extra_meta: dict[str, Any] = field(default_factory=dict)
    inferred_cm2_per_vx2: float | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.zyxs, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"zyxs must have shape (H, W, 3), got {arr.shape}")
        if arr.shape[0] < 2 or arr.shape[1] < 2:
            raise ValueError(f"zyxs grid must be at least 2x2 for quad topology, got {arr.shape[:2]}")
        sy, sx = float(self.scale_yx[0]), float(self.scale_yx[1])
        if not (math.isfinite(sy) and math.isfinite(sx) and sy > 0.0 and sx > 0.0):
            raise ValueError(f"scale_yx must be finite positive reciprocals, got {self.scale_yx!r}")
        self.zyxs = np.ascontiguousarray(arr, dtype=np.float32)
        self.scale_yx = (sy, sx)

        h, w = self.shape_hw
        if self.snap_conf is not None:
            sc = np.ascontiguousarray(self.snap_conf, dtype=np.float32)
            if sc.shape != (h, w):
                raise ValueError(f"snap_conf shape {sc.shape} != surface shape {(h, w)}")
            self.snap_conf = sc
        if self.winding is not None:
            wd = np.ascontiguousarray(self.winding, dtype=np.float32)
            if wd.shape != (h, w):
                raise ValueError(f"winding shape {wd.shape} != surface shape {(h, w)}")
            self.winding = wd
        for name, ch in list(self.extra_channels.items()):
            ch_arr = np.ascontiguousarray(ch, dtype=np.float32)
            if ch_arr.shape != (h, w):
                raise ValueError(f"extra channel {name!r} shape {ch_arr.shape} != {(h, w)}")
            self.extra_channels[name] = ch_arr

    @property
    def shape_hw(self) -> tuple[int, int]:
        return int(self.zyxs.shape[0]), int(self.zyxs.shape[1])

    @property
    def step_yx(self) -> tuple[float, float]:
        return (1.0 / self.scale_yx[0], 1.0 / self.scale_yx[1])

    @property
    def z(self) -> np.ndarray:
        return self.zyxs[..., 0]

    @property
    def y(self) -> np.ndarray:
        return self.zyxs[..., 1]

    @property
    def x(self) -> np.ndarray:
        return self.zyxs[..., 2]

    @property
    def xyz(self) -> np.ndarray:
        return self.zyxs[..., ::-1]

    @property
    def valid_vertex_mask(self) -> np.ndarray:
        """True iff `(z, y, x)` is finite and not all `-1.0` (`villa/spiral-fitting/tifxyz.py` L42)."""
        return valid_vertex_mask_villa(self.zyxs)

    @property
    def valid_quad_mask(self) -> np.ndarray:
        v = self.valid_vertex_mask
        return v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]

    @property
    def valid_fraction(self) -> float:
        return float(self.valid_vertex_mask.mean())

    @property
    def area_vx2(self) -> float:
        sy, sx = self.step_yx
        return float(int(self.valid_quad_mask.sum()) * sy * sx)

    def canonicalize_invalid_inplace(self, *, allow_nonpositive_z: bool = True) -> int:
        """Force every invalid/non-finite vertex to exact `(-1.0, -1.0, -1.0)` across X, Y, Z.

        By default (`allow_nonpositive_z=True`), matches `villa` L42 exactly and preserves valid
        `z == 0.0` first-slice vertices. Returns the number of invalid vertices normalized.
        """
        valid = valid_vertex_mask_villa(self.zyxs)
        if not allow_nonpositive_z:
            valid = valid & (self.zyxs[..., 0] > 0.0)
        invalid = ~valid
        n_invalid = int(invalid.sum())
        if n_invalid > 0:
            self.zyxs[invalid] = INVALID_SENTINEL
            if self.snap_conf is not None:
                self.snap_conf = self.snap_conf.copy()
                self.snap_conf[invalid] = INVALID_SENTINEL
        return n_invalid

    def bbox_xyz(self, *, allow_nonpositive_z: bool = True) -> list[list[float]]:
        valid = valid_vertex_mask_villa(self.zyxs)
        if not allow_nonpositive_z:
            valid = valid & (self.zyxs[..., 0] > 0.0)
        if not np.any(valid):
            return [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
        pts_zyx = self.zyxs[valid]
        mins_xyz = pts_zyx.min(axis=0)[::-1].astype(float).tolist()
        maxs_xyz = pts_zyx.max(axis=0)[::-1].astype(float).tolist()
        return [mins_xyz, maxs_xyz]


# ---------------------------------------------------------------------------
# Pure-Python + NumPy Baseline TIFF (42) & BigTIFF (43) Float32 Reader/Writer
# ---------------------------------------------------------------------------
_TIFF_TYPE_SIZES: dict[int, tuple[int, str]] = {
    1: (1, "B"),   # BYTE
    2: (1, "s"),   # ASCII
    3: (2, "H"),   # SHORT
    4: (4, "I"),   # LONG
    5: (8, "II"),  # RATIONAL
    16: (8, "Q"),  # LONG8 (BigTIFF)
}


def _lzw_decompress_tiff(data: bytes, expected_len: int) -> bytes:
    """Decode TIFF 6.0 MSB-first LZW stream in O(N) via a rolling integer bit-accumulator."""
    if not data or expected_len == 0:
        return b""

    n_bytes = len(data)
    byte_pos = 0
    bit_buf = 0
    bits_in_buf = 0

    code_size = 9
    clear_code = 256
    eoi_code = 257

    base_table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    table = base_table.copy()
    out = bytearray()
    old_entry = b""

    def _next_code() -> int:
        nonlocal byte_pos, bit_buf, bits_in_buf
        while bits_in_buf < code_size:
            if byte_pos >= n_bytes:
                return -1
            bit_buf = (bit_buf << 8) | data[byte_pos]
            byte_pos += 1
            bits_in_buf += 8
        bits_in_buf -= code_size
        code_val = (bit_buf >> bits_in_buf) & ((1 << code_size) - 1)
        bit_buf &= (1 << bits_in_buf) - 1
        return code_val

    while len(out) < expected_len:
        code = _next_code()
        if code < 0 or code == eoi_code:
            break
        if code == clear_code:
            table = base_table.copy()
            code_size = 9
            code = _next_code()
            if code < 0 or code == eoi_code:
                break
            old_entry = table[code]
            out.extend(old_entry)
            continue

        if code < len(table):
            entry = table[code]
            out.extend(entry)
            if old_entry:
                table.append(old_entry + entry[:1])
            old_entry = entry
        elif code == len(table) and old_entry:
            entry = old_entry + old_entry[:1]
            out.extend(entry)
            table.append(entry)
            old_entry = entry
        else:
            raise ValueError(f"Corrupt TIFF LZW code {code} (table size {len(table)})")

        tlen = len(table)
        if tlen == 511 and code_size == 9:
            code_size = 10
        elif tlen == 1023 and code_size == 10:
            code_size = 11
        elif tlen == 2047 and code_size == 11:
            code_size = 12

    return bytes(out[:expected_len])


def _undo_tiff_predictor(
    raw_chunk: bytes,
    rows: int,
    cols: int,
    predictor: int,
    endian: str,
) -> np.ndarray:
    """Undo TIFF Predictor=2 (int diff) or Predictor=3 (Technical Note 3 float32 byte-transpose + diff)."""
    if predictor == 1:
        arr = np.frombuffer(raw_chunk, dtype=f"{endian}f4", count=rows * cols)
        return np.ascontiguousarray(arr.reshape(rows, cols), dtype=np.float32)

    if predictor == 3:
        # TIFF TN3 FloatingPoint Predictor: per row of `cols` float32s (4*cols bytes):
        # 1) Cumulative horizontal byte sum mod 256 across all 4*cols bytes in each row
        # 2) Bytes are grouped MSB..LSB across the row: [byte0_all_cols, byte1_all_cols, byte2_all_cols, byte3_all_cols]
        b = np.frombuffer(raw_chunk, dtype=np.uint8, count=rows * cols * 4).reshape(rows, 4 * cols)
        undiff = np.cumsum(b, axis=1, dtype=np.uint16).astype(np.uint8)
        # Re-interleave the 4 byte-planes per row; TN3 stores MSB plane first regardless of endianness,
        # then converts to target machine byte order! Wait: in libtiff `fpAcc`, for little-endian files
        # (`II`), libtiff reverses bytes to MSB-first BEFORE differencing (`wc` plane 0 = byte 3 of LE float32)!
        planes = undiff.reshape(rows, 4, cols)
        if endian == "<":
            planes = planes[:, ::-1, :]
        interleaved = np.ascontiguousarray(planes.transpose(0, 2, 1))
        return interleaved.view("<f4" if endian == "<" else ">f4").reshape(rows, cols).astype(np.float32)

    if predictor == 2:
        b = np.frombuffer(raw_chunk, dtype=f"{endian}u4", count=rows * cols).reshape(rows, cols)
        undiff32 = np.cumsum(b, axis=1, dtype=np.uint64).astype(f"{endian}u4")
        return undiff32.view(f"{endian}f4").astype(np.float32)

    raise ValueError(f"Unsupported TIFF Predictor={predictor}")


def _apply_tiff_predictor3(arr_le_f4: np.ndarray) -> bytes:
    """Apply lossless TIFF Technical Note 3 float32 MSB byte-plane transpose + row horizontal diff."""
    rows, cols = arr_le_f4.shape
    planes = arr_le_f4.view(np.uint8).reshape(rows, cols, 4).transpose(0, 2, 1)[:, ::-1, :]
    flat = np.ascontiguousarray(planes).reshape(rows, 4 * cols)
    diff = np.empty_like(flat)
    diff[:, 0] = flat[:, 0]
    if flat.shape[1] > 1:
        diff[:, 1:] = ((flat[:, 1:].astype(np.int16) - flat[:, :-1].astype(np.int16)) & 0xFF).astype(np.uint8)
    return diff.tobytes()


def write_float32_tiff(
    path: str | os.PathLike[str],
    array: np.ndarray,
    *,
    compress: bool = False,
    predictor3: bool = False,
    bigtiff: bool = False,
) -> None:
    """Write a 2D `float32` array as a clean Baseline TIFF (`magic=42`) or BigTIFF (`magic=43`)."""
    arr = np.ascontiguousarray(array, dtype="<f4")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D float32 array, got shape {arr.shape}")
    height, width = int(arr.shape[0]), int(arr.shape[1])

    if compress:
        comp_code = 8  # Adobe Deflate (zlib)
        pred_code = 3 if predictor3 else 1
        src_bytes = _apply_tiff_predictor3(arr) if predictor3 else arr.tobytes()
        payload = zlib.compress(src_bytes, level=6)
    else:
        comp_code = 1  # Uncompressed (matches PIL Image.fromarray(float32).save() default)
        pred_code = 1
        payload = arr.tobytes()

    use_bigtiff = bigtiff or (len(payload) + 512 >= 0xFFFFFFFF)
    out_path = Path(path)

    if not use_bigtiff:
        # Classic TIFF 6.0 (little-endian `II`, magic=42)
        tags = [
            (256, 4, 1, width),        # ImageWidth (LONG)
            (257, 4, 1, height),       # ImageLength (LONG)
            (258, 3, 1, 32),           # BitsPerSample (SHORT=32)
            (259, 3, 1, comp_code),    # Compression (1=None, 8=Deflate)
            (262, 3, 1, 1),            # PhotometricInterpretation (1=BlackIsZero)
            (273, 4, 1, 0),            # StripOffsets placeholder
            (277, 3, 1, 1),            # SamplesPerPixel (SHORT=1)
            (278, 4, 1, height),       # RowsPerStrip (LONG=full image)
            (279, 4, 1, len(payload)), # StripByteCounts (LONG)
            (284, 3, 1, 1),            # PlanarConfiguration (1=Contig)
        ]
        if pred_code != 1:
            tags.append((317, 3, 1, pred_code))  # Predictor (3=FloatingPoint)
        tags.append((339, 3, 1, 3))              # SampleFormat (3=IEEE floating point)
        ntags = len(tags)
        ifd_offset = 8
        data_offset = ifd_offset + 2 + ntags * 12 + 4
        tags = [(t, ty, c, data_offset if t == 273 else v) for (t, ty, c, v) in tags]

        buf = bytearray()
        buf.extend(struct.pack("<2sHIH", b"II", 42, ifd_offset, ntags))
        for tag_id, ttype, count, val in tags:
            if ttype == 3 and count == 1:
                val_bytes = struct.pack("<HH", val, 0)
            else:
                val_bytes = struct.pack("<I", val)
            buf.extend(struct.pack("<HHI", tag_id, ttype, count) + val_bytes)
        buf.extend(struct.pack("<I", 0))  # next IFD = 0
        with open(out_path, "wb") as f:
            f.write(buf)
            f.write(payload)
    else:
        # BigTIFF (little-endian `II`, magic=43)
        tags_big = [
            (256, 16, 1, width),
            (257, 16, 1, height),
            (258, 3, 1, 32),
            (259, 3, 1, comp_code),
            (262, 3, 1, 1),
            (273, 16, 1, 0),
            (277, 3, 1, 1),
            (278, 16, 1, height),
            (279, 16, 1, len(payload)),
            (284, 3, 1, 1),
        ]
        if pred_code != 1:
            tags_big.append((317, 3, 1, pred_code))
        tags_big.append((339, 3, 1, 3))
        ntags = len(tags_big)
        ifd_offset = 16
        data_offset = ifd_offset + 8 + ntags * 20 + 8
        tags_big = [(t, ty, c, data_offset if t == 273 else v) for (t, ty, c, v) in tags_big]

        buf = bytearray()
        buf.extend(struct.pack("<2sHHHQ", b"II", 43, 8, 0, ifd_offset))
        buf.extend(struct.pack("<Q", ntags))
        for tag_id, ttype, count, val in tags_big:
            if ttype == 3 and count == 1:
                val_bytes = struct.pack("<H6x", val)
            else:
                val_bytes = struct.pack("<Q", val)
            buf.extend(struct.pack("<HHQ", tag_id, ttype, count) + val_bytes)
        buf.extend(struct.pack("<Q", 0))
        with open(out_path, "wb") as f:
            f.write(buf)
            f.write(payload)


def read_float32_tiff_bytes(data: bytes) -> np.ndarray:
    """Decode a 2D `float32` Classic TIFF (`42`) or BigTIFF (`43`) from in-memory bytes.

    Uses `tifffile` when available, falling back cleanly to the built-in pure-NumPy reader
    (including Deflate, LZW, and IEEE `Predictor=3`) whenever `tifffile` is absent or raises
    `ValueError` / `ImportError` (for example when `imagecodecs` is not installed).
    """
    try:
        import io
        import tifffile  # type: ignore[import-not-found]

        if not getattr(tifffile, "_is_tifxyz_io_shim", False):
            return np.ascontiguousarray(tifffile.imread(io.BytesIO(data)), dtype=np.float32)
    except (ImportError, ValueError, RuntimeError, OSError):
        pass

    if len(data) < 8:
        raise ValueError("Truncated TIFF header")
    endian = "<" if data[:2] == b"II" else (">" if data[:2] == b"MM" else "")
    if not endian:
        raise ValueError(f"Invalid TIFF byte-order mark {data[:2]!r}")

    (magic,) = struct.unpack_from(f"{endian}H", data, 2)
    tags: dict[int, list[int]] = {}

    if magic == 42:
        (ifd_off,) = struct.unpack_from(f"{endian}I", data, 4)
        (ntags,) = struct.unpack_from(f"{endian}H", data, ifd_off)
        pos = ifd_off + 2
        for _ in range(ntags):
            tag_id, ttype, count = struct.unpack_from(f"{endian}HHI", data, pos)
            raw_val = data[pos + 8 : pos + 12]
            pos += 12
            if ttype not in _TIFF_TYPE_SIZES:
                continue
            esz, fmt = _TIFF_TYPE_SIZES[ttype]
            total_sz = esz * count
            src = raw_val[:total_sz] if total_sz <= 4 else data[struct.unpack(f"{endian}I", raw_val)[0] : struct.unpack(f"{endian}I", raw_val)[0] + total_sz]
            if fmt != "s":
                tags[tag_id] = list(struct.unpack(f"{endian}{count}{fmt}", src))
    elif magic == 43:
        offsize, zero, ifd_off = struct.unpack_from(f"{endian}HHQ", data, 4)
        if offsize != 8 or zero != 0:
            raise ValueError("Invalid BigTIFF header")
        (ntags,) = struct.unpack_from(f"{endian}Q", data, ifd_off)
        pos = ifd_off + 8
        for _ in range(ntags):
            tag_id, ttype, count = struct.unpack_from(f"{endian}HHQ", data, pos)
            raw_val = data[pos + 12 : pos + 20]
            pos += 20
            if ttype not in _TIFF_TYPE_SIZES:
                continue
            esz, fmt = _TIFF_TYPE_SIZES[ttype]
            total_sz = esz * count
            if total_sz <= 8:
                src = raw_val[:total_sz]
            else:
                (ext_off,) = struct.unpack(f"{endian}Q", raw_val)
                src = data[ext_off : ext_off + total_sz]
            if fmt != "s":
                tags[tag_id] = list(struct.unpack(f"{endian}{count}{fmt}", src))
    else:
        raise ValueError(f"Unsupported TIFF magic={magic}")

    width = tags[256][0]
    height = tags[257][0]
    bps = tags.get(258, [32])[0]
    compression = tags.get(259, [1])[0]
    predictor = tags.get(317, [1])[0]
    sample_fmt = tags.get(339, [3 if bps == 32 else 1])[0]
    if (bps, sample_fmt) == (32, 3):
        elem_bytes = 4
        np_dtype = f"{endian}f4"
    elif bps == 8 and sample_fmt in (1, 2, 3):
        elem_bytes = 1
        np_dtype = "|u1" if sample_fmt != 2 else "|i1"
    elif bps == 16 and sample_fmt in (1, 2):
        elem_bytes = 2
        np_dtype = f"{endian}u2" if sample_fmt == 1 else f"{endian}i2"
    else:
        raise ValueError(f"Unsupported TIFF sample format (bps={bps}, fmt={sample_fmt})")

    def _decompress_segment(seg: bytes, exp_bytes: int) -> bytes:
        if compression == 1:
            return seg
        if compression in (8, 32946):
            return zlib.decompress(seg)
        if compression == 5:
            return _lzw_decompress_tiff(seg, exp_bytes)
        raise ValueError(f"Unsupported TIFF Compression={compression}")

    def _decode_rect(raw_seg: bytes, rows: int, cols: int) -> np.ndarray:
        if elem_bytes == 4:
            return _undo_tiff_predictor(raw_seg, rows, cols, predictor, endian)
        arr = np.frombuffer(raw_seg, dtype=np_dtype, count=rows * cols).reshape(rows, cols)
        if predictor == 2:
            arr = np.cumsum(arr, axis=1, dtype=np.int64).astype(np_dtype)
        return arr.astype(np.float32)

    out = np.empty((height, width), dtype=np.float32)

    if 324 in tags:
        # Tiled TIFF (`TileWidth=322`, `TileLength=323`, `TileOffsets=324`, `TileByteCounts=325`)
        tw = tags[322][0]
        th = tags[323][0]
        offsets = tags[324]
        counts = tags[325]
        tiles_across = (width + tw - 1) // tw
        for tidx, (off, cnt) in enumerate(zip(offsets, counts, strict=True)):
            ty = (tidx // tiles_across) * th
            tx = (tidx % tiles_across) * tw
            raw_tile = _decompress_segment(data[off : off + cnt], th * tw * elem_bytes)
            tile_arr = _decode_rect(raw_tile, th, tw)
            vh = min(th, height - ty)
            vw = min(tw, width - tx)
            out[ty : ty + vh, tx : tx + vw] = tile_arr[:vh, :vw]
    else:
        # Stripped TIFF (`StripOffsets=273`, `RowsPerStrip=278`, `StripByteCounts=279`)
        rps = tags.get(278, [height])[0]
        offsets = tags[273]
        counts = tags[279]
        for sidx, (off, cnt) in enumerate(zip(offsets, counts, strict=True)):
            y0 = sidx * rps
            sh = min(rps, height - y0)
            raw_strip = _decompress_segment(data[off : off + cnt], sh * width * elem_bytes)
            out[y0 : y0 + sh, :] = _decode_rect(raw_strip, sh, width)

    return out


def read_float32_tiff(path: str | os.PathLike[str]) -> np.ndarray:
    """Read a 2D `float32` TIFF (`42` or `43`) from disk."""
    return read_float32_tiff_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# Public `.tifxyz` Load / Save / Validate Entrypoints
# ---------------------------------------------------------------------------
def save_tifxyz(
    surface: TifxyzSurface,
    out_dir: str | os.PathLike[str],
    *,
    compress: bool = False,
    predictor3: bool = False,
    bigtiff: bool = False,
    allow_nonpositive_z: bool = True,
    overwrite: bool = True,
) -> Path:
    """Atomically write a `VC3D` / `render_ink.py` / `PIL`-compatible `.tifxyz` directory.

    Defaults to uncompressed Baseline float32 TIFF (`compress=False, predictor3=False`) so outputs
    open natively in `PIL.Image`, `tifffile` without `imagecodecs`, and `VC3D`. Enforces canonical
    `(-1.0, -1.0, -1.0)` invalid sentinels, preserves valid `z=0` vertices, preserves `extra_meta`,
    and computes updated `area_vx2`, `area_cm2` (whenever physical scale is known), and `bbox`.
    """
    dest = Path(out_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Destination {dest} already exists and overwrite=False")

    surface.canonicalize_invalid_inplace(allow_nonpositive_z=allow_nonpositive_z)
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp.", dir=str(parent)))
    committed = False
    try:
        write_float32_tiff(tmp_dir / "x.tif", surface.x, compress=compress, predictor3=predictor3, bigtiff=bigtiff)
        write_float32_tiff(tmp_dir / "y.tif", surface.y, compress=compress, predictor3=predictor3, bigtiff=bigtiff)
        write_float32_tiff(tmp_dir / "z.tif", surface.z, compress=compress, predictor3=predictor3, bigtiff=bigtiff)

        if surface.snap_conf is not None:
            write_float32_tiff(tmp_dir / "snap_conf.tif", surface.snap_conf, compress=compress, predictor3=predictor3, bigtiff=bigtiff)
        if surface.winding is not None:
            write_float32_tiff(tmp_dir / "winding.tif", surface.winding, compress=compress, predictor3=predictor3, bigtiff=bigtiff)
        for ch_name, ch_arr in surface.extra_channels.items():
            fname = ch_name if ch_name.endswith(".tif") else f"{ch_name}.tif"
            write_float32_tiff(tmp_dir / fname, ch_arr, compress=compress, predictor3=predictor3, bigtiff=bigtiff)

        meta: dict[str, Any] = dict(surface.extra_meta)
        area_vx2 = surface.area_vx2
        meta.update(
            {
                "uuid": surface.uuid,
                "type": "seg",
                "format": "tifxyz",
                "scale": [float(surface.scale_yx[0]), float(surface.scale_yx[1])],
                "bbox": surface.bbox_xyz(allow_nonpositive_z=allow_nonpositive_z),
                "area_vx2": area_vx2,
                "source": surface.source,
            }
        )
        if surface.voxel_size_um is not None and math.isfinite(surface.voxel_size_um) and surface.voxel_size_um > 0.0:
            meta["voxel_size_um"] = float(surface.voxel_size_um)
            meta["area_cm2"] = float(area_vx2 * (surface.voxel_size_um**2) / 1.0e8)
        elif (
            surface.inferred_cm2_per_vx2 is not None
            and math.isfinite(surface.inferred_cm2_per_vx2)
            and surface.inferred_cm2_per_vx2 > 0.0
        ):
            meta["area_cm2"] = float(area_vx2 * surface.inferred_cm2_per_vx2)
        elif "area_cm2" in surface.extra_meta and isinstance(surface.extra_meta["area_cm2"], (int, float)):
            meta["area_cm2"] = float(surface.extra_meta["area_cm2"])
        if surface.grid_orientation is not None:
            meta[GRID_ORIENTATION_KEY] = surface.grid_orientation
        if surface.surface_orientation is not None:
            meta[SURFACE_ORIENTATION_KEY] = surface.surface_orientation

        meta_path = tmp_dir / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if dest.exists():
            backup = parent / f".{dest.name}.bak.{os.getpid()}.{uuid4().hex[:8]}"
            try:
                os.replace(dest, backup)
                os.replace(tmp_dir, dest)
                committed = True
            except BaseException:
                if backup.exists() and not dest.exists():
                    os.replace(backup, dest)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(tmp_dir, dest)
            committed = True
        return dest
    finally:
        if not committed and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def read_raw_valid_mask(surface_dir: str | os.PathLike[str]) -> np.ndarray:
    """Read raw on-disk `x/y/z.tif` and return untouched `villa` valid-vertex mask before any mutation."""
    root = Path(surface_dir)
    x = read_float32_tiff(root / "x.tif")
    y = read_float32_tiff(root / "y.tif")
    z = read_float32_tiff(root / "z.tif")
    zyxs = np.stack([z, y, x], axis=-1).astype(np.float32, copy=False)
    return valid_vertex_mask_villa(zyxs)


def load_tifxyz(
    surface_dir: str | os.PathLike[str],
    *,
    canonicalize_invalid: bool = True,
    allow_nonpositive_z: bool = True,
) -> TifxyzSurface:
    """Load a `.tifxyz` surface mesh directory (`meta.json`, `x/y/z.tif`, optional sidecars).

    Preserves valid `z == 0.0` vertices (`allow_nonpositive_z=True` default) and derives physical
    `voxel_size_um` from `(area_cm2, area_vx2)` when `voxel_size_um` is omitted so `area_cm2`
    round-trips accurately for `render_ink.py`.
    """
    root = Path(surface_dir)
    if not (root / "x.tif").is_file():
        raise FileNotFoundError(f"Missing x.tif in {root}")
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if meta.get("format") not in (None, "tifxyz"):
        raise ValueError(f"Unexpected meta.json format={meta.get('format')!r}")

    x = read_float32_tiff(root / "x.tif")
    y = read_float32_tiff(root / "y.tif")
    z = read_float32_tiff(root / "z.tif")
    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError(f"Mismatched x/y/z TIFF shapes: {x.shape}, {y.shape}, {z.shape}")

    zyxs = np.stack([z, y, x], axis=-1).astype(np.float32, copy=False)

    raw_scale = meta.get("scale", [1.0, 1.0])
    scale_yx = (float(raw_scale[0]), float(raw_scale[1]))

    snap_conf = read_float32_tiff(root / "snap_conf.tif") if (root / "snap_conf.tif").is_file() else None
    winding = read_float32_tiff(root / "winding.tif") if (root / "winding.tif").is_file() else None

    reserved_tifs = {"x.tif", "y.tif", "z.tif", "snap_conf.tif", "winding.tif"}
    extra_channels: dict[str, np.ndarray] = {}
    for tif_file in sorted(root.glob("*.tif")):
        if tif_file.name not in reserved_tifs:
            arr = read_float32_tiff(tif_file)
            if arr.shape == x.shape:
                extra_channels[tif_file.stem] = arr

    reserved_meta = {
        "uuid",
        "type",
        "format",
        "scale",
        "bbox",
        "area_vx2",
        "area_cm2",
        "voxel_size_um",
        "source",
        GRID_ORIENTATION_KEY,
        SURFACE_ORIENTATION_KEY,
    }
    extra_meta = {k: v for k, v in meta.items() if k not in reserved_meta}

    voxel_size_um: float | None = None
    inferred_cm2_per_vx2: float | None = None
    raw_vs = meta.get("voxel_size_um")
    if raw_vs is not None and math.isfinite(float(raw_vs)) and float(raw_vs) > 0.0:
        voxel_size_um = float(raw_vs)
    else:
        raw_cm2 = meta.get("area_cm2")
        if raw_cm2 is not None and math.isfinite(float(raw_cm2)) and float(raw_cm2) > 0.0:
            extra_meta["area_cm2"] = float(raw_cm2)
            raw_vx2 = meta.get("area_vx2")
            ref_vx2: float | None = None
            if raw_vx2 is not None and math.isfinite(float(raw_vx2)) and float(raw_vx2) > 0.0:
                ref_vx2 = float(raw_vx2)
            else:
                v_tmp = valid_vertex_mask_villa(zyxs)
                q_tmp = v_tmp[:-1, :-1] & v_tmp[1:, :-1] & v_tmp[:-1, 1:] & v_tmp[1:, 1:]
                est_vx2 = float(int(q_tmp.sum()) / (scale_yx[0] * scale_yx[1]))
                if est_vx2 > 0.0:
                    ref_vx2 = est_vx2
            if ref_vx2 is not None and ref_vx2 > 0.0:
                inferred_cm2_per_vx2 = float(raw_cm2) / ref_vx2

    surf = TifxyzSurface(
        zyxs=zyxs,
        scale_yx=scale_yx,
        uuid=str(meta.get("uuid", root.name)),
        source=str(meta.get("source", "external")),
        voxel_size_um=voxel_size_um,
        grid_orientation=meta.get(GRID_ORIENTATION_KEY),
        surface_orientation=meta.get(SURFACE_ORIENTATION_KEY),
        snap_conf=snap_conf,
        winding=winding,
        extra_channels=extra_channels,
        extra_meta=extra_meta,
        inferred_cm2_per_vx2=inferred_cm2_per_vx2,
    )
    if canonicalize_invalid:
        surf.canonicalize_invalid_inplace(allow_nonpositive_z=allow_nonpositive_z)
    return surf
