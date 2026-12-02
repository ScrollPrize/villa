# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap Contributors
"""Zero-Disk OME-Zarr HTTP/S3/HF Streaming Loader for Vesuvius Challenge.

Streams 3D OME-Zarr v2/v3 subvolumes and winding metadata directly into bounded RAM
over anonymous HTTPS from:
  1. AWS Open Data S3 (`s3://vesuvius-challenge-open-data/...` -> us-east-1 HTTPS)
  2. HuggingFace Storage Buckets (`hf://buckets/scrollprize/datasets/...` -> resolve HTTPS)
  3. Community Mirror (`https://dl.ash2txt.org/...` -> anonymous HTTPS)

Hard Safety Guarantees:
  - ZERO disk writes for volume/chunk data (pure in-memory byte-budgeted LRU cache).
  - Hard `max_subvolume_bytes` guard prevents accidental multi-GB RAM allocation.
  - CPU-only safe (`CUDA_VISIBLE_DEVICES=""` respected; zero GPU imports).
  - Supports `compressor=null` (all 2025-2026 S3 volumes), `zlib`/`gzip`, `zstd`, and
    `blosc` (`zstd`/`zlib` with NoShuffle=0, ByteShuffle=1, BitShuffle=2) via `numcodecs`
    if present or a zero-install `ctypes` (`libzstd`) + NumPy fallback.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import math
import os
import struct
import threading
import time
from typing import Any
import zlib

from recto_field_snap import _http_compat as httpx
import numpy as np

S3_OPEN_DATA_BUCKET = "vesuvius-challenge-open-data"
S3_OPEN_DATA_HTTPS = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HF_DATASETS_BUCKET_HTTPS = "https://huggingface.co/buckets/scrollprize/datasets/resolve"
ASH2TXT_HTTPS = "https://dl.ash2txt.org"

# Public anonymous HTTP 200/206 OME-Zarr endpoints.
VESUVIUS_ENDPOINTS: dict[str, str] = {
    # Full Scroll OME-Zarr Volumes (AWS S3 Open Data)
    "phercparis4_scroll1_2.40um": (
        "s3://vesuvius-challenge-open-data/PHercParis4/volumes/"
        "20260411134726-2.400um-0.2m-78keV-masked.zarr"
    ),
    "phercparis4_scroll1_1.13um": (
        "s3://vesuvius-challenge-open-data/PHercParis4/volumes/"
        "20260608103018-1.129um-0.2m-78keV-masked.zarr"
    ),
    "phercparis4_scroll1_45.5um": (
        "s3://vesuvius-challenge-open-data/PHercParis4/volumes/"
        "20260310170716-45.532um-11.0m-74keV-masked.zarr"
    ),
    "phercparis3_scroll2_2.40um": (
        "s3://vesuvius-challenge-open-data/PHercParis3/volumes/"
        "20260427095331-2.400um-0.2m-78keV-masked.zarr"
    ),
    "pherc0332_scroll3_2.40um": (
        "s3://vesuvius-challenge-open-data/PHerc0332/volumes/"
        "20251211183505-2.399um-0.2m-78keV-masked.zarr"
    ),
    "pherc1667_scroll4_2.40um": (
        "s3://vesuvius-challenge-open-data/PHerc1667/volumes/"
        "20251217075048-2.399um-0.2m-78keV-masked.zarr"
    ),
    "pherc1667_scroll4_1.13um": (
        "s3://vesuvius-challenge-open-data/PHerc1667/volumes/"
        "20260323082859-1.129um-0.2m-59keV-masked.zarr"
    ),
    "pherc0172_scroll5_7.91um": (
        "s3://vesuvius-challenge-open-data/PHerc0172/volumes/"
        "20241024131838-7.910um-53keV-masked.zarr"
    ),
    # Key 2025-2026 ~9 um & multi-scale training scrolls
    "pherc0139_9.36um": (
        "s3://vesuvius-challenge-open-data/PHerc0139/volumes/"
        "20250728140407-9.362um-1.2m-113keV-masked.zarr"
    ),
    "pherc0139_2.40um": (
        "s3://vesuvius-challenge-open-data/PHerc0139/volumes/"
        "20260102150214-2.399um-0.2m-78keV-masked.zarr"
    ),
    "pherc0814_9.36um": (
        "s3://vesuvius-challenge-open-data/PHerc0814/volumes/"
        "20250804134230-9.362um-1.2m-113keV-masked.zarr"
    ),
    "pherc0841_9.37um": (
        "s3://vesuvius-challenge-open-data/PHerc0841/volumes/"
        "20250821151531-9.366um-1.2m-113keV-masked.zarr"
    ),
    "pherc0500p2_9.36um": (
        "s3://vesuvius-challenge-open-data/PHerc0500P2/volumes/"
        "20250820143440-9.362um-1.2m-113keV-masked.zarr"
    ),
    # Sample Surface Volume (used by ink_9um training/eval)
    "pherc0139_w029_surfvol_2.40um": (
        "s3://vesuvius-challenge-open-data/PHerc0139/segments/"
        "20250108000004-w029_2025010827/surface-volumes/"
        "2.399um-0.22m-78keV-volume-20260102150214.zarr"
    ),
    # HuggingFace Storage Bucket (`scrollprize/datasets`) Zarr Labels
    "hf_ink_9um_pherc0139_w016_labels": (
        "hf://buckets/scrollprize/datasets/ink_9um/labels/"
        "aligned-scrollprizeorg-21slices/pherc0139-w016/pherc0139-w016_inklabels.zarr"
    ),
    # dl.ash2txt.org Standardized Mirror
    "ash2txt_scroll5_7.91um": (
        "https://dl.ash2txt.org/full-scrolls/Scroll5/PHerc172.volpkg/"
        "volumes_zarr_standardized/53keV_7.91um_Scroll5.zarr"
    ),
}



class UnsupportedCodecError(RuntimeError):
    """Raised when a Zarr array uses a non-standard/proprietary codec (e.g., vc-delta3d)."""


@dataclass(frozen=True)
class ZarrLevelSpec:
    """Parsed array metadata for one OME-Zarr pyramid level."""

    level: str
    zarr_format: int
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype[Any]
    fill_value: int | float
    order: str
    dimension_separator: str
    compressor: dict[str, Any] | None
    voxel_scale_zyx: tuple[float, ...] | None = None
    voxel_translation_zyx: tuple[float, ...] | None = None

    @property
    def chunk_nbytes(self) -> int:
        return int(math.prod(self.chunks)) * int(self.dtype.itemsize)

    @property
    def total_nbytes(self) -> int:
        return int(math.prod(self.shape)) * int(self.dtype.itemsize)

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple((s + c - 1) // c for s, c in zip(self.shape, self.chunks, strict=True))


@dataclass(frozen=True)
class CoarseOccupancyMap:
    """Validated affine mapping from target-level voxel intervals to a coarser pyramid level."""

    coarse_level: str
    coarse_shape_zyx: tuple[int, int, int]
    target_scale_zyx: tuple[float, float, float]
    coarse_scale_zyx: tuple[float, float, float]
    target_translation_zyx: tuple[float, float, float]
    coarse_translation_zyx: tuple[float, float, float]

    def coarse_bounds_for_axis(self, axis: int, p0: int, p1: int) -> tuple[int, int] | None:
        """Map target half-open interval `[p0, p1)` to safe inclusive-margin coarse `[c0, c1)`.

        Returns `None` if the mapped interval lies outside `[0, coarse_shape)` so callers
        conservatively keep the chunk instead of dropping valid samples.
        """
        if p1 <= p0:
            return None
        st = self.target_scale_zyx[axis]
        sc = self.coarse_scale_zyx[axis]
        tt = self.target_translation_zyx[axis]
        tc = self.coarse_translation_zyx[axis]
        c_dim = self.coarse_shape_zyx[axis]
        # Map both endpoints in physical space with +-1 coarse-voxel safety margin
        c_lo_f = (float(p0) * st + tt - tc) / sc
        c_hi_f = (float(p1 - 1) * st + tt - tc) / sc
        c_min = min(c_lo_f, c_hi_f)
        c_max = max(c_lo_f, c_hi_f)
        # Distinguish center-aligned OME-NGFF pyramids (tc - tt == 0.5*(sc - st)) from corner-aligned.
        # If ANY part of [p0, p1) extends outside the coarse grid domain (e.g. floor-truncated odd-sized
        # pyramids or translated grids), return None so callers conservatively KEEP the chunk.
        is_center_aligned = abs((tc - tt) - 0.5 * (sc - st)) <= 1.0e-3 * sc
        lo_lim = -0.5 - 1.0e-6 if is_center_aligned else -1.0e-6
        hi_lim = (float(c_dim) - 0.5 - 1.0e-6) if is_center_aligned else (float(c_dim) - 1.0e-6)
        if c_min < lo_lim or c_max > hi_lim:
            return None
        raw_lo = int(math.floor(c_min)) - 1
        raw_hi = int(math.floor(c_max)) + 2
        c0 = max(0, raw_lo)
        c1 = min(c_dim, raw_hi)
        if c1 <= c0:
            return None
        return c0, c1

    def chunk_overlaps_occupied(
        self,
        occ_vol: np.ndarray,
        occ_gz_base: int,
        z0: int,
        z1: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
    ) -> bool:
        """Return True if the target voxel box `[z0,z1) x [y0,y1) x [x0,x1)` may contain nonzero matter.

        Conservatively returns True whenever mapped bounds fall outside `occ_vol` so valid data
        is never pruned away on padded or translated pyramids.
        """
        bz = self.coarse_bounds_for_axis(0, z0, z1)
        by = self.coarse_bounds_for_axis(1, y0, y1)
        bx = self.coarse_bounds_for_axis(2, x0, x1)
        if bz is None or by is None or bx is None:
            return True
        gz0 = bz[0] - occ_gz_base
        gz1 = bz[1] - occ_gz_base
        if gz0 < 0 or gz1 > occ_vol.shape[0] or gz1 <= gz0:
            return True
        return bool(np.any(occ_vol[gz0:gz1, by[0] : by[1], bx[0] : bx[1]] > 0))


def plan_coarse_occupancy_mapping(
    target_spec: ZarrLevelSpec,
    coarse_spec: ZarrLevelSpec,
    *,
    min_ratio: float = 2.0,
    max_ratio: float = 64.0,
) -> CoarseOccupancyMap | None:
    """Validate OME-Zarr scale & translation metadata and build a safe coarse occupancy map.

    Returns `None` (conservatively disabling coarse pruning) whenever scale metadata is absent,
    non-positive, non-coarsening, or geometrically inconsistent with `coarse_spec.shape`.
    """
    if len(target_spec.shape) < 3 or len(coarse_spec.shape) < 3:
        return None
    if target_spec.voxel_scale_zyx is None or coarse_spec.voxel_scale_zyx is None:
        return None
    if len(target_spec.voxel_scale_zyx) < 3 or len(coarse_spec.voxel_scale_zyx) < 3:
        return None

    t_shape = tuple(int(v) for v in target_spec.shape[-3:])
    c_shape = tuple(int(v) for v in coarse_spec.shape[-3:])
    st = tuple(float(v) for v in target_spec.voxel_scale_zyx[-3:])
    sc = tuple(float(v) for v in coarse_spec.voxel_scale_zyx[-3:])

    tt_raw = target_spec.voxel_translation_zyx
    tc_raw = coarse_spec.voxel_translation_zyx
    tt = tuple(float(v) for v in tt_raw[-3:]) if (tt_raw is not None and len(tt_raw) >= 3) else (0.0, 0.0, 0.0)
    tc = tuple(float(v) for v in tc_raw[-3:]) if (tc_raw is not None and len(tc_raw) >= 3) else (0.0, 0.0, 0.0)

    if any(not math.isfinite(x) or x <= 0.0 for x in (*st, *sc)):
        return None
    if any(not math.isfinite(x) for x in (*tt, *tc)):
        return None

    for ax in range(3):
        ratio = sc[ax] / st[ax]
        if ratio < min_ratio or ratio > max_ratio:
            return None
        # Check physical extent consistency (allows ceil-padded shapes like 65 L0 -> 3 L5 and translations!)
        c_start = (0.0 * st[ax] + tt[ax] - tc[ax]) / sc[ax]
        c_end = (float(max(t_shape[ax] - 1, 0)) * st[ax] + tt[ax] - tc[ax]) / sc[ax]
        # Coarse grid must overlap the mapped target extent; refuse wildly inconsistent metadata
        if max(c_start, c_end) < -2.0 or min(c_start, c_end) > float(c_shape[ax]) + 2.0:
            return None

    return CoarseOccupancyMap(
        coarse_level=coarse_spec.level,
        coarse_shape_zyx=(c_shape[0], c_shape[1], c_shape[2]),
        target_scale_zyx=(st[0], st[1], st[2]),
        coarse_scale_zyx=(sc[0], sc[1], sc[2]),
        target_translation_zyx=(tt[0], tt[1], tt[2]),
        coarse_translation_zyx=(tc[0], tc[1], tc[2]),
    )


def fetch_safe_coarse_occupancy(
    streamer: OMEZarrStreamer,
    target_spec: ZarrLevelSpec,
    z_min_target: int,
    z_max_target: int,
    *,
    preferred_ratio_range: tuple[float, float] = (4.0, 32.0),
    max_workers: int = 16,
) -> tuple[np.ndarray | None, int, CoarseOccupancyMap | None]:
    """Select and stream a metadata-validated coarse occupancy slab, or return `(None, 0, None)`.

    Inspects OME-Zarr `multiscales` dataset paths and `coordinateTransformations` (`scale` and
    `translation`). Never assumes hardcoded level indices or fixed `8:1`/`16:1` ratios; if
    metadata is absent or ambiguous, disables coarse pruning conservatively.
    """
    try:
        root_info = streamer.inspect_root()
    except Exception:
        return None, 0, None

    cand_paths: list[str] = []
    for ms in root_info.get("multiscales", []):
        for ds in ms.get("datasets", []):
            p = str(ds.get("path", ""))
            if p and p != target_spec.level and p not in cand_paths:
                cand_paths.append(p)

    best_map: CoarseOccupancyMap | None = None
    best_ratio = 0.0
    lo_r, hi_r = preferred_ratio_range

    for path in cand_paths:
        try:
            c_spec = streamer.get_level_spec(path)
        except Exception:
            continue
        occ_map = plan_coarse_occupancy_mapping(target_spec, c_spec, min_ratio=lo_r, max_ratio=hi_r)
        if occ_map is None:
            continue
        geom_ratio = (
            (occ_map.coarse_scale_zyx[0] / occ_map.target_scale_zyx[0])
            * (occ_map.coarse_scale_zyx[1] / occ_map.target_scale_zyx[1])
            * (occ_map.coarse_scale_zyx[2] / occ_map.target_scale_zyx[2])
        ) ** (1.0 / 3.0)
        if geom_ratio > best_ratio:
            best_ratio = geom_ratio
            best_map = occ_map

    if best_map is None:
        return None, 0, None

    bz = best_map.coarse_bounds_for_axis(0, int(z_min_target), int(z_max_target) + 1)
    if bz is None:
        return None, 0, None
    gz0 = max(0, bz[0] - 1)
    gz1 = min(best_map.coarse_shape_zyx[0], bz[1] + 1)
    if gz1 <= gz0:
        return None, 0, None

    try:
        occ_vol, _ = streamer.stream_subvolume(
            slice(gz0, gz1),
            slice(0, best_map.coarse_shape_zyx[1]),
            slice(0, best_map.coarse_shape_zyx[2]),
            level=best_map.coarse_level,
            max_workers=max_workers,
        )
        return occ_vol, gz0, best_map
    except Exception:
        return None, 0, None


@dataclass
class StreamMetrics:
    """Telemetry captured across a `stream_subvolume` or `fetch_chunk` call."""

    endpoint: str
    level: str
    requested_shape: tuple[int, ...]
    dtype: str
    compressor_desc: str
    http_requests: int = 0
    cache_hits: int = 0
    sparse_fill_chunks: int = 0
    network_bytes: int = 0
    voxel_bytes: int = 0
    ttfb_ms: float = 0.0
    elapsed_s: float = 0.0

    @property
    def network_mb_s(self) -> float:
        if self.elapsed_s <= 0:
            return 0.0
        return (self.network_bytes / (1024 * 1024)) / self.elapsed_s

    @property
    def voxel_mb_s(self) -> float:
        if self.elapsed_s <= 0:
            return 0.0
        return (self.voxel_bytes / (1024 * 1024)) / self.elapsed_s

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["network_mb_s"] = round(self.network_mb_s, 3)
        d["voxel_mb_s"] = round(self.voxel_mb_s, 3)
        d["ttfb_ms"] = round(self.ttfb_ms, 2)
        d["elapsed_s"] = round(self.elapsed_s, 4)
        return d


def normalize_zarr_url(uri_or_key: str) -> str:
    """Convert alias, `s3://`, or `hf://buckets/` URI into an anonymous HTTPS base URL."""
    target = VESUVIUS_ENDPOINTS.get(uri_or_key, uri_or_key)
    target = target.strip().rstrip("/")
    if target.startswith("s3://"):
        without_scheme = target[len("s3://") :]
        bucket, _, key = without_scheme.partition("/")
        if bucket == S3_OPEN_DATA_BUCKET:
            return f"{S3_OPEN_DATA_HTTPS}/{key}".rstrip("/")
        return f"https://{bucket}.s3.amazonaws.com/{key}".rstrip("/")
    if target.startswith("hf://buckets/"):
        without_scheme = target[len("hf://buckets/") :]
        parts = without_scheme.split("/", 2)
        if len(parts) < 3:
            raise ValueError(f"Invalid HuggingFace bucket URI: {target}")
        org, bucket, subpath = parts
        return f"https://huggingface.co/buckets/{org}/{bucket}/resolve/{subpath}".rstrip("/")
    if target.startswith(("https://", "http://")):
        return target
    raise ValueError(f"Unsupported Zarr URI or unknown alias: {uri_or_key!r}")


# ---------------------------------------------------------------------------
# Zero-Install Codec Support (Raw, Zlib/Gzip, Zstd, Blosc1 + Shuffle/BitShuffle)
# ---------------------------------------------------------------------------
_ZSTD_LIB: ctypes.CDLL | None = None
_ZSTD_LOAD_ATTEMPTED = False
_ZSTD_LOCK = threading.Lock()


def _load_native_libzstd() -> ctypes.CDLL | None:
    """Locate system `libzstd` (`libzstd.so*` / `libzstd.dll`) without pip installs."""
    global _ZSTD_LIB, _ZSTD_LOAD_ATTEMPTED
    with _ZSTD_LOCK:
        if _ZSTD_LOAD_ATTEMPTED:
            return _ZSTD_LIB
        _ZSTD_LOAD_ATTEMPTED = True
        candidates: list[str] = []
        found = ctypes.util.find_library("zstd")
        if found:
            candidates.append(found)
        candidates.extend(
            [
                "libzstd.so.1",
                "libzstd.so",
                "libzstd.dylib",
                r"C:\Program Files\Git\mingw64\bin\libzstd.dll",
                r"C:\Program Files\Git\usr\bin\libzstd.dll",
                r"C:\Windows\System32\libzstd.dll",
            ]
        )
        for path in candidates:
            try:
                if path.startswith("C:\\") and not os.path.exists(path):
                    continue
                lib = ctypes.CDLL(path)
                lib.ZSTD_decompress.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.ZSTD_decompress.restype = ctypes.c_size_t
                lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
                lib.ZSTD_isError.restype = ctypes.c_uint
                lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
                _ZSTD_LIB = lib
                return _ZSTD_LIB
            except OSError:
                continue
        return None


def _decompress_zstd(data: bytes, expected_size: int | None = None) -> bytes:
    """Decompress a Zstandard frame via stdlib/zstandard/numcodecs or ctypes libzstd."""
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]

        return std_zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        dctx = zstandard.ZstdDecompressor()
        return dctx.decompress(data, max_output_size=expected_size or 64 * 1024 * 1024)
    except ImportError:
        pass
    try:
        import numcodecs  # type: ignore[import-not-found]

        return bytes(numcodecs.Zstd().decode(data))
    except ImportError:
        pass

    lib = _load_native_libzstd()
    if lib is None:
        raise UnsupportedCodecError(
            "Zstd chunk encountered, but neither `zstandard`/`numcodecs` nor native `libzstd` was found."
        )
    dst_cap = expected_size
    if dst_cap is None:
        frame_size = int(lib.ZSTD_getFrameContentSize(data, len(data)))
        if frame_size in (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE):
            dst_cap = max(4 * 1024 * 1024, len(data) * 16)
        else:
            dst_cap = frame_size
    out = ctypes.create_string_buffer(dst_cap)
    written = int(lib.ZSTD_decompress(out, dst_cap, data, len(data)))
    if lib.ZSTD_isError(written):
        raise RuntimeError(f"Native ZSTD_decompress failed with code {written}")
    return out.raw[:written]


def _byte_unshuffle(block: bytes, typesize: int) -> bytes:
    """Reverse Blosc byte-shuffle (`BLOSC_DOSHUFFLE`, `shuffle=1`)."""
    if typesize <= 1:
        return block
    nelems = len(block) // typesize
    if nelems == 0:
        return block
    main_bytes = nelems * typesize
    arr = np.frombuffer(block, dtype=np.uint8, count=main_bytes).reshape(typesize, nelems)
    unshuffled = np.ascontiguousarray(arr.T).tobytes()
    if main_bytes < len(block):
        return unshuffled + block[main_bytes:]
    return unshuffled


def _bit_unshuffle(block: bytes, typesize: int) -> bytes:
    """Reverse c-blosc bit-shuffle (`BLOSC_DOBITSHUFFLE`, `shuffle=2`).

    Verified against live Vesuvius `ink_9um` Zarr chunks (`Z=10` binary `{0, 1}` ink oracle):
    `c-blosc` applies `bshuf_untrans_bit_elem` across the full Blosc block `(nelems // 8) * 8`
    with LSB-first bit planes (`rev_planes=False`) and `_mm_movemask_epi8` little-endian bit order.
    """
    bsize = len(block)
    nelems = bsize // typesize
    cur = (nelems // 8) * 8
    if cur == 0:
        return block
    nbits = typesize * 8
    raw = np.frombuffer(block, dtype=np.uint8, count=cur * typesize)
    planes = np.unpackbits(raw, bitorder="little").reshape(nbits, cur)
    elem_bits = planes.T.reshape(cur, typesize, 8)
    restored = np.packbits(elem_bits.reshape(-1), bitorder="little").tobytes()
    if cur * typesize < bsize:
        return restored + block[cur * typesize :]
    return restored


def _decompress_lz4_block(src: bytes | memoryview, expected_size: int) -> bytes:
    """Pure-stdlib fast LZ4 raw block decoder (`Blosc1 compformat=1`, with C-speed RLE repeat)."""
    try:
        import lz4.block  # type: ignore[import-not-found]

        return bytes(lz4.block.decompress(src, uncompressed_size=expected_size))
    except ImportError:
        pass

    mv = memoryview(src)
    n_src = len(mv)
    ip = 0
    out = bytearray()
    while ip < n_src:
        token = mv[ip]
        ip += 1
        lit_len = token >> 4
        if lit_len == 15:
            while True:
                b = mv[ip]
                ip += 1
                lit_len += b
                if b != 255:
                    break
        if lit_len:
            out.extend(mv[ip : ip + lit_len])
            ip += lit_len
        if ip >= n_src:
            break
        offset = mv[ip] | (mv[ip + 1] << 8)
        ip += 2
        if offset <= 0 or offset > len(out):
            raise ValueError(f"Invalid LZ4 match offset={offset} at out_len={len(out)}")
        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while True:
                b = mv[ip]
                ip += 1
                match_len += b
                if b != 255:
                    break
        start = len(out) - offset
        if offset >= match_len:
            out.extend(out[start : start + match_len])
        else:
            pat = bytes(out[start:])
            reps, rem = divmod(match_len, offset)
            if reps:
                out.extend(pat * reps)
            if rem:
                out.extend(pat[:rem])
    if len(out) != expected_size:
        raise ValueError(f"LZ4 block size mismatch: got {len(out)}, expected {expected_size}")
    return bytes(out)


def decode_blosc1(buf: bytes) -> bytes:
    """Decode a Blosc1 compressed frame (`lz4` / `zlib` / `zstd`, shuffle 0/1/2)."""
    try:
        import numcodecs  # type: ignore[import-not-found]

        return bytes(numcodecs.Blosc().decode(buf))
    except ImportError:
        pass

    if len(buf) < 16:
        raise ValueError(f"Truncated Blosc1 header ({len(buf)} < 16 bytes)")
    version, _versionlz, flags, typesize, nbytes, blocksize, ctbytes = struct.unpack("<BBBBiii", buf[:16])
    if version < 1 or nbytes < 0 or blocksize <= 0:
        raise ValueError(f"Invalid Blosc1 header: ver={version} nbytes={nbytes} blocksize={blocksize}")
    if ctbytes != len(buf):
        raise ValueError(f"Blosc1 size mismatch: header ctbytes={ctbytes} != actual {len(buf)}")
    if nbytes == 0:
        return b""

    do_shuffle = bool(flags & 0x01)
    memcpyed = bool(flags & 0x02)
    do_bitshuffle = bool(flags & 0x04)
    nosplit = bool(flags & 0x10)
    compformat = (flags & 0xE0) >> 5  # 0=blosclz, 1=lz4, 3=zlib, 4=zstd

    if memcpyed:
        return buf[16 : 16 + nbytes]

    nblocks = (nbytes + blocksize - 1) // blocksize
    bstarts = struct.unpack_from(f"<{nblocks}i", buf, 16)
    split_streams = (not nosplit) and (typesize > 1) and (not do_bitshuffle)

    def _decomp_block_stream(comp_slice: bytes, target_len: int) -> bytes:
        if compformat == 4:
            return _decompress_zstd(comp_slice, expected_size=target_len)
        if compformat == 3:
            return zlib.decompress(comp_slice)
        if compformat == 1:
            return _decompress_lz4_block(comp_slice, expected_size=target_len)
        raise UnsupportedCodecError(
            f"Blosc1 internal compressor format={compformat} requires `numcodecs` (only lz4=1, zlib=3, zstd=4 built-in)."
        )

    decoded_blocks: list[bytes] = []
    for j in range(nblocks):
        bsize = blocksize if j < nblocks - 1 else (nbytes - j * blocksize)
        pos = bstarts[j]
        if not split_streams:
            (csize,) = struct.unpack_from("<i", buf, pos)
            pos += 4
            if csize == bsize:
                raw_block = buf[pos : pos + bsize]
            elif csize == 0:
                raw_block = b"\x00" * bsize
            elif csize > 0:
                raw_block = _decomp_block_stream(buf[pos : pos + csize], bsize)
            else:
                raise ValueError(f"Negative Blosc1 block csize={csize}")
        else:
            nelems = bsize // typesize
            streams: list[bytes] = []
            for _s in range(typesize):
                (csize,) = struct.unpack_from("<i", buf, pos)
                pos += 4
                if csize == nelems:
                    streams.append(buf[pos : pos + nelems])
                elif csize == 0:
                    streams.append(b"\x00" * nelems)
                else:
                    streams.append(_decomp_block_stream(buf[pos : pos + csize], nelems))
                pos += max(0, csize)
            rem = bsize - nelems * typesize
            if rem > 0:
                (csize,) = struct.unpack_from("<i", buf, pos)
                pos += 4
                streams.append(
                    buf[pos : pos + rem] if csize == rem else _decomp_block_stream(buf[pos : pos + csize], rem)
                )
            raw_block = b"".join(streams)

        if do_shuffle:
            raw_block = _byte_unshuffle(raw_block, typesize)
        elif do_bitshuffle:
            raw_block = _bit_unshuffle(raw_block, typesize)
        decoded_blocks.append(raw_block)

    result = b"".join(decoded_blocks)
    if len(result) != nbytes:
        raise RuntimeError(f"Blosc1 decoded {len(result)} bytes, expected {nbytes}")
    return result


def decode_zarr_chunk(raw_bytes: bytes, spec: ZarrLevelSpec) -> np.ndarray:
    """Decode raw HTTP bytes of a single Zarr chunk into an `np.ndarray` matching `spec.chunks`."""
    comp = spec.compressor
    if comp is None:
        buf = raw_bytes
    else:
        cid = str(comp.get("id") or comp.get("name") or "").lower()
        if cid in ("", "none", "bytes"):
            buf = raw_bytes
        elif cid == "blosc":
            buf = decode_blosc1(raw_bytes)
        elif cid == "zstd":
            buf = _decompress_zstd(raw_bytes, expected_size=spec.chunk_nbytes)
        elif cid in ("zlib", "gzip"):
            wbits = 15 + 32 if cid == "gzip" else 15
            buf = zlib.decompress(raw_bytes, wbits)
        else:
            try:
                import numcodecs  # type: ignore[import-not-found]

                codec = numcodecs.get_codec(comp)
                buf = bytes(codec.decode(raw_bytes))
            except Exception as exc:  # pragma: no cover
                raise UnsupportedCodecError(f"Unsupported Zarr codec {comp!r}: {exc}") from exc

    if len(buf) != spec.chunk_nbytes:
        raise ValueError(f"Decoded chunk byte length {len(buf)} != expected {spec.chunk_nbytes}")
    arr = np.frombuffer(buf, dtype=spec.dtype)
    return arr.reshape(spec.chunks, order=spec.order)


# ---------------------------------------------------------------------------
# Bounded In-Memory Byte-Budgeted LRU Cache (Zero Disk!)
# ---------------------------------------------------------------------------
class ByteBudgetLRUCache:
    """Thread-safe in-memory LRU cache bounded strictly by total `nbytes`."""

    def __init__(self, max_bytes: int = 32 * 1024 * 1024) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self.max_bytes = max_bytes
        self._current_bytes = 0
        self._store: OrderedDict[tuple[str, tuple[int, ...]], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def get(self, key: tuple[str, tuple[int, ...]]) -> np.ndarray | None:
        with self._lock:
            arr = self._store.get(key)
            if arr is not None:
                self._store.move_to_end(key)
            return arr

    def put(self, key: tuple[str, tuple[int, ...]], arr: np.ndarray) -> None:
        item_bytes = int(arr.nbytes)
        if self.max_bytes == 0 or item_bytes > self.max_bytes:
            return
        with self._lock:
            if key in self._store:
                old = self._store.pop(key)
                self._current_bytes -= int(old.nbytes)
            while self._store and (self._current_bytes + item_bytes > self.max_bytes):
                _, evicted = self._store.popitem(last=False)
                self._current_bytes -= int(evicted.nbytes)
            self._store[key] = arr
            self._current_bytes += item_bytes

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._current_bytes = 0

    def __getstate__(self) -> dict[str, Any]:
        return {"max_bytes": self.max_bytes}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.max_bytes = int(state["max_bytes"])
        self._current_bytes = 0
        self._store = OrderedDict()
        self._lock = threading.Lock()


# ---------------------------------------------------------------------------
# Main Zero-Disk OME-Zarr HTTP/S3/HF Streamer
# ---------------------------------------------------------------------------
class OMEZarrStreamer:
    """Streams OME-Zarr v2 & standard v3 subvolumes over HTTP/HTTPS without disk writes."""

    def __init__(
        self,
        uri_or_key: str,
        *,
        max_cache_bytes: int = 32 * 1024 * 1024,
        max_subvolume_bytes: int = 64 * 1024 * 1024,
        timeout_s: float = 25.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.source_uri = uri_or_key
        self.base_url = normalize_zarr_url(uri_or_key)
        self.max_subvolume_bytes = max_subvolume_bytes
        self.max_retries = max_retries
        self._timeout_s = timeout_s
        self.cache = ByteBudgetLRUCache(max_bytes=max_cache_bytes)
        self._external_client = client
        self._owns_client = client is None
        self._client: httpx.Client | None = client
        self._client_pid: int | None = os.getpid() if client is not None else None
        self._zarr_format: int | None = None
        self._multiscales: list[dict[str, Any]] = []
        self._level_scales: dict[str, tuple[float, ...]] = {}
        self._level_translations: dict[str, tuple[float, ...]] = {}
        self._levels: dict[str, ZarrLevelSpec] = {}
        self._meta_lock = threading.Lock()
        self._client_lock = threading.Lock()

    def _get_client(self) -> httpx.Client:
        """Return a process-local `httpx.Client`, lazily re-initializing across `fork()`."""
        cur_pid = os.getpid()
        if self._client is not None and self._client_pid == cur_pid:
            return self._client
        with self._client_lock:
            cur_pid = os.getpid()
            if self._client is not None and self._client_pid == cur_pid:
                return self._client
            if self._client is not None and self._client_pid != cur_pid:
                # Post-fork() child: drop inherited parent client without closing parent socket FDs
                self._external_client = None
                self._owns_client = True
            if self._external_client is not None:
                self._client = self._external_client
                self._owns_client = False
            else:
                self._client = httpx.Client(
                    timeout=httpx.Timeout(self._timeout_s, connect=10.0),
                    follow_redirects=True,
                    limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
                    headers={"User-Agent": "vesuvius-zero-disk-streamer/1.0"},
                )
                self._owns_client = True
            self._client_pid = cur_pid
            return self._client

    def reset_for_worker(self, *, clear_cache: bool = False) -> None:
        """Explicitly reset TLS pool & locks inside a DataLoader worker process."""
        self._meta_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._external_client = None
        self._client = None
        self._client_pid = None
        self._owns_client = True
        if clear_cache:
            self.cache.clear()
        else:
            self.cache._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_client"] = None
        state["_external_client"] = None
        state["_client_pid"] = None
        state["_owns_client"] = True
        state["_meta_lock"] = None
        state["_client_lock"] = None
        state["cache"] = ByteBudgetLRUCache(max_bytes=self.cache.max_bytes)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._meta_lock = threading.Lock()
        self._client_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_client and self._client is not None and self._client_pid == os.getpid():
            self._client.close()
        self._client = None
        self._client_pid = None
        self.cache.clear()

    def __enter__(self) -> OMEZarrStreamer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _http_get_bytes(self, rel_path: str, *, allow_404: bool = False) -> tuple[bytes | None, float]:
        url = f"{self.base_url}/{rel_path.lstrip('/')}" if rel_path else self.base_url
        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = client.get(url)
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 404 and allow_404:
                    return None, ttfb_ms
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(0.25 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp.content, ttfb_ms
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.25 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"Failed GET {url}: {last_err}")

    def inspect_root(self) -> dict[str, Any]:
        """Fetch root OME-Zarr metadata (`.zgroup`/`.zattrs` for v2, or `zarr.json` for v3)."""
        with self._meta_lock:
            if self._zarr_format is not None:
                return {
                    "base_url": self.base_url,
                    "zarr_format": self._zarr_format,
                    "multiscales": self._multiscales,
                    "level_scales": dict(self._level_scales),
                    "level_translations": dict(self._level_translations),
                }

            zg_bytes, _ = self._http_get_bytes(".zgroup", allow_404=True)
            if zg_bytes is not None:
                zg = json.loads(zg_bytes.decode("utf-8"))
                self._zarr_format = int(zg.get("zarr_format", 2))
                za_bytes, _ = self._http_get_bytes(".zattrs", allow_404=True)
                if za_bytes is not None:
                    za = json.loads(za_bytes.decode("utf-8"))
                    self._multiscales = za.get("multiscales", [])
            else:
                z3_bytes, _ = self._http_get_bytes("zarr.json", allow_404=True)
                if z3_bytes is None:
                    # Single-array Zarr v2 root fallback (`.zarray` at root)
                    zarr_root, _ = self._http_get_bytes(".zarray", allow_404=True)
                    if zarr_root is None:
                        raise FileNotFoundError(f"No .zgroup, zarr.json, or .zarray found at {self.base_url}")
                    self._zarr_format = 2
                else:
                    z3 = json.loads(z3_bytes.decode("utf-8"))
                    self._zarr_format = int(z3.get("zarr_format", 3))
                    attrs = z3.get("attributes", {})
                    ome = attrs.get("ome", attrs)
                    self._multiscales = ome.get("multiscales", [])

            for ms in self._multiscales:
                top_scale: tuple[float, ...] | None = None
                top_trans: tuple[float, ...] | None = None
                for tr in ms.get("coordinateTransformations", []):
                    if tr.get("type") == "scale" and isinstance(tr.get("scale"), list):
                        top_scale = tuple(float(x) for x in tr["scale"])
                    elif tr.get("type") == "translation" and isinstance(tr.get("translation"), list):
                        top_trans = tuple(float(x) for x in tr["translation"])
                for ds in ms.get("datasets", []):
                    path = str(ds.get("path", ""))
                    ds_scale: tuple[float, ...] | None = None
                    ds_trans: tuple[float, ...] | None = None
                    for tr in ds.get("coordinateTransformations", []):
                        if tr.get("type") == "scale" and isinstance(tr.get("scale"), list):
                            ds_scale = tuple(float(x) for x in tr["scale"])
                        elif tr.get("type") == "translation" and isinstance(tr.get("translation"), list):
                            ds_trans = tuple(float(x) for x in tr["translation"])
                    if ds_scale is not None and top_scale is not None and len(ds_scale) == len(top_scale):
                        eff_scale = tuple(a * b for a, b in zip(ds_scale, top_scale))
                    else:
                        eff_scale = ds_scale if ds_scale is not None else top_scale
                    if eff_scale is not None:
                        self._level_scales[path] = eff_scale
                    if ds_trans is not None and top_trans is not None and len(ds_trans) == len(top_trans):
                        if top_scale is not None and len(top_scale) == len(ds_trans):
                            eff_trans = tuple(dt * ts + tt for dt, ts, tt in zip(ds_trans, top_scale, top_trans))
                        else:
                            eff_trans = tuple(dt + tt for dt, tt in zip(ds_trans, top_trans))
                    elif ds_trans is not None:
                        if top_scale is not None and len(top_scale) == len(ds_trans):
                            eff_trans = tuple(dt * ts for dt, ts in zip(ds_trans, top_scale))
                        else:
                            eff_trans = ds_trans
                    else:
                        eff_trans = top_trans
                    if eff_trans is not None:
                        self._level_translations[path] = eff_trans
            return {
                "base_url": self.base_url,
                "zarr_format": self._zarr_format,
                "multiscales": self._multiscales,
                "level_scales": self._level_scales,
                "level_translations": self._level_translations,
            }

    def get_level_spec(self, level: int | str = 0) -> ZarrLevelSpec:
        """Fetch and parse `<level>/.zarray` (Zarr v2) or `<level>/zarr.json` (Zarr v3)."""
        lvl = str(level)
        if lvl in self._levels:
            return self._levels[lvl]

        self.inspect_root()
        with self._meta_lock:
            if lvl in self._levels:
                return self._levels[lvl]

            if self._zarr_format == 2:
                rel = f"{lvl}/.zarray" if lvl != "" else ".zarray"
                raw, _ = self._http_get_bytes(rel, allow_404=True)
                if raw is None and lvl == "0":
                    raw, _ = self._http_get_bytes(".zarray", allow_404=True)
                    if raw is not None:
                        lvl = ""
                if raw is None:
                    raise FileNotFoundError(f"Zarr v2 level {level!r} not found at {self.base_url}")
                meta = json.loads(raw.decode("utf-8"))
                spec = ZarrLevelSpec(
                    level=lvl,
                    zarr_format=2,
                    shape=tuple(int(x) for x in meta["shape"]),
                    chunks=tuple(int(x) for x in meta["chunks"]),
                    dtype=np.dtype(meta["dtype"]),
                    fill_value=meta.get("fill_value", 0) or 0,
                    order=str(meta.get("order", "C")),
                    dimension_separator=str(meta.get("dimension_separator", ".")),
                    compressor=meta.get("compressor"),
                    voxel_scale_zyx=self._level_scales.get(lvl) or self._level_scales.get(str(level)),
                    voxel_translation_zyx=self._level_translations.get(lvl) or self._level_translations.get(str(level)),
                )
            else:
                rel = f"{lvl}/zarr.json" if lvl != "" else "zarr.json"
                raw, _ = self._http_get_bytes(rel)
                assert raw is not None
                meta = json.loads(raw.decode("utf-8"))
                codecs = meta.get("codecs", [])
                for c in codecs:
                    cname = str(c.get("name", ""))
                    if "vcd3d" in cname or cname == "sharding_indexed":
                        # Check inner codecs if sharded
                        inner = c.get("configuration", {}).get("codecs", [])
                        if any("vcd3d" in str(ic.get("name", "")) for ic in inner) or cname == "sharding_indexed":
                            raise UnsupportedCodecError(
                                f"{self.base_url} uses Zarr v3 sharded/vc-delta3d codec ({cname}); "
                                "stream the standard `.zarr` sibling URI instead of `.vcd3d.zarr`."
                            )
                comp: dict[str, Any] | None = None
                for c in codecs:
                    cname = str(c.get("name", "")).lower()
                    if cname not in ("bytes", "transpose"):
                        comp = {"id": cname, **c.get("configuration", {})}
                        break
                sep = (
                    meta.get("chunk_key_encoding", {})
                    .get("configuration", {})
                    .get("separator", "/")
                )
                spec = ZarrLevelSpec(
                    level=lvl,
                    zarr_format=3,
                    shape=tuple(int(x) for x in meta["shape"]),
                    chunks=tuple(int(x) for x in meta["chunk_grid"]["configuration"]["chunk_shape"]),
                    dtype=np.dtype(meta["data_type"]),
                    fill_value=meta.get("fill_value", 0) or 0,
                    order="C",
                    dimension_separator=str(sep),
                    compressor=comp,
                    voxel_scale_zyx=self._level_scales.get(lvl) or self._level_scales.get(str(level)),
                    voxel_translation_zyx=self._level_translations.get(lvl) or self._level_translations.get(str(level)),
                )

            self._levels[lvl] = spec
            self._levels[str(level)] = spec
            return spec

    def _chunk_rel_path(self, spec: ZarrLevelSpec, coords: tuple[int, ...]) -> str:
        joined = spec.dimension_separator.join(str(c) for c in coords)
        if spec.zarr_format == 3:
            prefix = f"{spec.level}/c" if spec.level != "" else "c"
            return f"{prefix}{spec.dimension_separator}{joined}"
        return f"{spec.level}/{joined}" if spec.level != "" else joined

    def fetch_chunk(
        self,
        coords: tuple[int, ...],
        *,
        level: int | str = 0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Fetch and decode one chunk at grid index `coords` (e.g. `(cz, cy, cx)`)."""
        spec = self.get_level_spec(level)
        if len(coords) != len(spec.shape):
            raise ValueError(f"Chunk coords {coords} rank != array ndim {len(spec.shape)}")
        for idx, lim in zip(coords, spec.grid_shape, strict=True):
            if idx < 0 or idx >= lim:
                raise IndexError(f"Chunk coord {coords} out of bounds for grid {spec.grid_shape}")

        cache_key = (spec.level, coords)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, {"cache_hit": True, "sparse": False, "network_bytes": 0, "ttfb_ms": 0.0}

        rel_path = self._chunk_rel_path(spec, coords)
        raw, ttfb_ms = self._http_get_bytes(rel_path, allow_404=True)
        if raw is None:
            arr = np.full(spec.chunks, spec.fill_value, dtype=spec.dtype)
            self.cache.put(cache_key, arr)
            return arr, {"cache_hit": False, "sparse": True, "network_bytes": 0, "ttfb_ms": ttfb_ms}

        arr = decode_zarr_chunk(raw, spec)
        self.cache.put(cache_key, arr)
        return arr, {"cache_hit": False, "sparse": False, "network_bytes": len(raw), "ttfb_ms": ttfb_ms}

    def stream_subvolume(
        self,
        z_slice: slice,
        y_slice: slice,
        x_slice: slice,
        *,
        level: int | str = 0,
        max_workers: int = 8,
    ) -> tuple[np.ndarray, StreamMetrics]:
        """Stream an arbitrary 3D `(z, y, x)` subvolume directly into memory."""
        spec = self.get_level_spec(level)
        if len(spec.shape) != 3:
            raise ValueError(f"stream_subvolume expects 3D Zarr array, got shape {spec.shape}")

        slices = (z_slice, y_slice, x_slice)
        bounds: list[tuple[int, int]] = []
        for sl, dim in zip(slices, spec.shape, strict=True):
            start = 0 if sl.start is None else int(sl.start)
            stop = dim if sl.stop is None else int(sl.stop)
            if sl.step not in (None, 1):
                raise ValueError("Only unit-step slices are supported")
            if start < 0 or stop > dim or start >= stop:
                raise ValueError(f"Invalid slice {sl} for dimension size {dim}")
            bounds.append((start, stop))

        out_shape = tuple(stop - start for start, stop in bounds)
        out_nbytes = int(math.prod(out_shape)) * int(spec.dtype.itemsize)
        if out_nbytes > self.max_subvolume_bytes:
            raise MemoryError(
                f"Requested subvolume {out_shape} ({out_nbytes / (1024**2):.2f} MiB) exceeds "
                f"max_subvolume_bytes ({self.max_subvolume_bytes / (1024**2):.2f} MiB)."
            )

        comp_desc = "raw (uncompressed)" if spec.compressor is None else json.dumps(spec.compressor, sort_keys=True)
        metrics = StreamMetrics(
            endpoint=self.base_url,
            level=spec.level,
            requested_shape=out_shape,
            dtype=str(spec.dtype),
            compressor_desc=comp_desc,
            voxel_bytes=out_nbytes,
        )

        chunk_ranges = [
            range(start // csize, (stop - 1) // csize + 1)
            for (start, stop), csize in zip(bounds, spec.chunks, strict=True)
        ]
        needed_coords = [
            (cz, cy, cx)
            for cz in chunk_ranges[0]
            for cy in chunk_ranges[1]
            for cx in chunk_ranges[2]
        ]

        out = np.empty(out_shape, dtype=spec.dtype)
        t_start = time.perf_counter()
        ttfbs: list[float] = []

        workers = max(1, min(max_workers, len(needed_coords)))
        if workers == 1:
            fetched_items = [(c, *self.fetch_chunk(c, level=level)) for c in needed_coords]
        else:
            fetched_items = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(self.fetch_chunk, c, level=level): c for c in needed_coords}
                for fut in as_completed(fut_map):
                    coord = fut_map[fut]
                    chunk_arr, info = fut.result()
                    fetched_items.append((coord, chunk_arr, info))

        for (cz, cy, cx), chunk_arr, info in fetched_items:
            if info["cache_hit"]:
                metrics.cache_hits += 1
            else:
                metrics.http_requests += 1
                metrics.network_bytes += int(info["network_bytes"])
                ttfbs.append(float(info["ttfb_ms"]))
                if info["sparse"]:
                    metrics.sparse_fill_chunks += 1

            c_starts = (cz * spec.chunks[0], cy * spec.chunks[1], cx * spec.chunks[2])
            g_starts = tuple(max(b[0], cs) for b, cs in zip(bounds, c_starts, strict=True))
            g_stops = tuple(
                min(b[1], cs + ck) for b, cs, ck in zip(bounds, c_starts, spec.chunks, strict=True)
            )
            dst_sl = tuple(
                slice(gs - b[0], ge - b[0]) for gs, ge, b in zip(g_starts, g_stops, bounds, strict=True)
            )
            src_sl = tuple(
                slice(gs - cs, ge - cs) for gs, ge, cs in zip(g_starts, g_stops, c_starts, strict=True)
            )
            out[dst_sl] = chunk_arr[src_sl]

        metrics.elapsed_s = time.perf_counter() - t_start
        metrics.ttfb_ms = float(np.mean(ttfbs)) if ttfbs else 0.0
        return out, metrics


def make_dataloader_worker_init_fn(
    *streamers: OMEZarrStreamer,
    clear_cache: bool = False,
) -> Any:
    """Return a PyTorch `DataLoader(..., worker_init_fn=...)` hook that resets `OMEZarrStreamer` pools.

    Also inspects `torch.utils.data.get_worker_info().dataset` (if torch is installed) and resets
    any `OMEZarrStreamer` attributes on the worker dataset copy so `fork()` never shares TLS sockets.
    """

    def _worker_init(worker_id: int) -> None:
        del worker_id
        seen_ids: set[int] = set()
        for st in streamers:
            if isinstance(st, OMEZarrStreamer) and id(st) not in seen_ids:
                st.reset_for_worker(clear_cache=clear_cache)
                seen_ids.add(id(st))
        try:
            import torch.utils.data  # type: ignore[import-not-found]

            info = torch.utils.data.get_worker_info()
            if info is not None and hasattr(info.dataset, "__dict__"):
                for val in info.dataset.__dict__.values():
                    if isinstance(val, OMEZarrStreamer) and id(val) not in seen_ids:
                        val.reset_for_worker(clear_cache=clear_cache)
                        seen_ids.add(id(val))
        except ImportError:
            pass

    return _worker_init


def fetch_winding_json(
    scroll: str = "PHercParis4",
    filename: str = "umbilicus.json",
    *,
    source: str = "ash2txt",
    max_bytes: int = 5 * 1024 * 1024,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Stream lightweight spiral/winding constraint JSON into memory (zero disk)."""
    if source == "ash2txt":
        url = f"{ASH2TXT_HTTPS}/datasets/spiral_datasets/{scroll}/{filename}"
    elif source == "hf":
        url = f"{HF_DATASETS_BUCKET_HTTPS}/spiral/{scroll}/{filename}"
    else:
        raise ValueError(f"Unknown winding source {source!r}")

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        head = client.head(url)
        head.raise_for_status()
        clen = int(head.headers.get("Content-Length", "0"))
        if clen > max_bytes:
            raise MemoryError(f"{url} is {clen} bytes > max_bytes={max_bytes}")
        resp = client.get(url)
        resp.raise_for_status()
        return json.loads(resp.text)


def plan_colab_streaming(
    *,
    gpu_tier: str = "A100-80GB / H100-80GB High-RAM",
    system_ram_gb: float = 83.5,
    ephemeral_disk_gb: float = 200.0,
    patch_shape_zyx: tuple[int, int, int] = (128, 128, 128),
    batch_size: int = 8,
    num_workers: int = 4,
    lru_cache_gb: float = 24.0,
    measured_cloud_mb_s: float = 350.0,
) -> dict[str, Any]:
    """Compute Colab Pro+ RAM, ephemeral SSD, and HTTP streaming throughput budget."""
    patch_bytes = int(math.prod(patch_shape_zyx))
    batch_mb = (patch_bytes * batch_size) / (1024**2)
    # Worst-case 2x2x2 = 8 Zarr 128^3 chunks overlapped by an unaligned 128^3 patch (1.0 chunk if chunk-aligned)
    aligned_chunks_per_batch = batch_size * 1
    unaligned_chunks_per_batch = batch_size * 8
    chunk_mb = (128**3) / (1024**2)  # 2.0 MiB

    os_and_cuda_overhead_gb = 10.0
    dataloader_prefetch_gb = (batch_mb * num_workers * 4) / 1024.0
    free_headroom_gb = system_ram_gb - (os_and_cuda_overhead_gb + lru_cache_gb + dataloader_prefetch_gb)

    return {
        "gpu_tier": gpu_tier,
        "system_ram_gb": system_ram_gb,
        "ram_allocation_gb": {
            "os_python_pytorch_cuda_context": round(os_and_cuda_overhead_gb, 2),
            "in_memory_zarr_chunk_lru_cache": round(lru_cache_gb, 2),
            "cached_128_cubed_chunks_capacity": int((lru_cache_gb * 1024) // chunk_mb),
            "dataloader_worker_prefetch_queues": round(dataloader_prefetch_gb, 3),
            "safe_unallocated_ram_headroom": round(free_headroom_gb, 2),
        },
        "ephemeral_disk_allocation_gb": {
            "total_colab_pro_plus_ssd_gb": ephemeral_disk_gb,
            "os_container_and_wheels_gb": 38.0,
            "raw_scroll_volumes_on_disk_gb": 0.0,
            "optional_ink_9um_labels_cache_gb": 1.2,
            "checkpoints_and_oof_logits_gb": 15.0,
            "free_ssd_margin_gb": round(ephemeral_disk_gb - 54.2, 1),
        },
        "throughput_model": {
            "chunk_size_mib": chunk_mb,
            "colab_us_east_s3_bandwidth_mb_s": measured_cloud_mb_s,
            "chunk_aligned_batches_per_sec": round(
                measured_cloud_mb_s / (aligned_chunks_per_batch * chunk_mb), 2
            ),
            "unaligned_cold_batches_per_sec": round(
                measured_cloud_mb_s / (unaligned_chunks_per_batch * chunk_mb), 2
            ),
            "recommendation": (
                "Sample chunk-aligned 128^3 super-tiles (or 256^3 super-blocks = 8 HTTP GETs -> 64 random "
                "crops in RAM) so 1 HTTP GET feeds 8-16 training patches at >150 steps/s with 0 GB disk usage."
            ),
        },
    }


def run_live_verification_suite() -> dict[str, Any]:
    """Execute live <5 MB zero-disk HTTP/S3/HF/ash2txt verification benchmark."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    report: dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "probes": []}

    with httpx.Client(
        timeout=httpx.Timeout(25.0, connect=10.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    ) as shared_client:
        # Probe 1: 2025/2026 Native 9.362 um Scroll (`PHerc0139`, uncompressed `128^3` = 2.00 MiB)
        with OMEZarrStreamer(
            "pherc0139_9.36um",
            max_cache_bytes=8 * 1024 * 1024,
            max_subvolume_bytes=4 * 1024 * 1024,
            client=shared_client,
        ) as s_139:
            spec_139 = s_139.get_level_spec(0)
            # 128^3 chunk-aligned interior papyrus subvolume: z=[10240:10368], y=[3200:3328], x=[3200:3328]
            sub_139, m_139 = s_139.stream_subvolume(
                slice(10240, 10368), slice(3200, 3328), slice(3200, 3328), level=0
            )
            # Also verify sparse masked exterior corner (0:64, 0:64, 0:64) -> HTTP 404 -> fill_value=0
            air_139, m_air = s_139.stream_subvolume(slice(0, 64), slice(0, 64), slice(0, 64), level=0)
            report["probes"].append(
                {
                    "name": "S3_PHerc0139_9.362um_L0_128cubed",
                    "full_volume_shape": spec_139.shape,
                    "chunks": spec_139.chunks,
                    "dtype": str(spec_139.dtype),
                    "dimension_separator": spec_139.dimension_separator,
                    "compressor": spec_139.compressor,
                    "voxel_stats": {
                        "min": int(sub_139.min()),
                        "max": int(sub_139.max()),
                        "mean": round(float(sub_139.mean()), 2),
                        "std": round(float(sub_139.std()), 2),
                    },
                    "sparse_air_corner_all_zero": bool(np.all(air_139 == 0) and m_air.sparse_fill_chunks == 1),
                    "metrics": m_139.to_dict(),
                }
            )

        # Probe 2: Scroll 5 (`PHerc0172` 7.910 um, Blosc1 + Zstd + ByteShuffle `128^3` = 1.49 MiB wire -> 2.00 MiB RAM)
        with OMEZarrStreamer(
            "pherc0172_scroll5_7.91um",
            max_cache_bytes=8 * 1024 * 1024,
            max_subvolume_bytes=4 * 1024 * 1024,
            client=shared_client,
        ) as s_172:
            spec_172 = s_172.get_level_spec(0)
            sub_172, m_172 = s_172.stream_subvolume(
                slice(10240, 10368), slice(3328, 3456), slice(4480, 4608), level=0
            )
            report["probes"].append(
                {
                    "name": "S3_PHerc0172_Scroll5_7.910um_L0_BloscZstd",
                    "full_volume_shape": spec_172.shape,
                    "chunks": spec_172.chunks,
                    "dtype": str(spec_172.dtype),
                    "dimension_separator": spec_172.dimension_separator,
                    "compressor": spec_172.compressor,
                    "voxel_stats": {
                        "min": int(sub_172.min()),
                        "max": int(sub_172.max()),
                        "mean": round(float(sub_172.mean()), 2),
                        "std": round(float(sub_172.std()), 2),
                    },
                    "metrics": m_172.to_dict(),
                }
            )

        # Probe 3: Scroll 1 (`PHercParis4` Level-2 = 9.600 um spiral-input frame, `64^3` crop from 1 chunk)
        with OMEZarrStreamer(
            "phercparis4_scroll1_2.40um",
            max_cache_bytes=8 * 1024 * 1024,
            max_subvolume_bytes=4 * 1024 * 1024,
            client=shared_client,
        ) as s_p4:
            spec_p4_l0 = s_p4.get_level_spec(0)
            spec_p4_l2 = s_p4.get_level_spec(2)
            sub_p4, m_p4 = s_p4.stream_subvolume(
                slice(9472, 9536), slice(4096, 4160), slice(4096, 4160), level=2
            )
            report["probes"].append(
                {
                    "name": "S3_PHercParis4_Scroll1_L2_9.6um",
                    "level0_shape": spec_p4_l0.shape,
                    "level2_shape": spec_p4_l2.shape,
                    "chunks": spec_p4_l2.chunks,
                    "dtype": str(spec_p4_l2.dtype),
                    "compressor": spec_p4_l2.compressor,
                    "voxel_stats": {
                        "min": int(sub_p4.min()),
                        "max": int(sub_p4.max()),
                        "mean": round(float(sub_p4.mean()), 2),
                        "std": round(float(sub_p4.std()), 2),
                    },
                    "metrics": m_p4.to_dict(),
                }
            )

        # Probe 4: HuggingFace Storage Bucket (`ink_9um` label Zarr, `dimension_separator='.'`, Blosc+Zstd+BitShuffle)
        with OMEZarrStreamer(
            "hf_ink_9um_pherc0139_w016_labels",
            max_cache_bytes=4 * 1024 * 1024,
            max_subvolume_bytes=4 * 1024 * 1024,
            client=shared_client,
        ) as s_hf:
            spec_hf = s_hf.get_level_spec(0)
            # Chunk (0, 39, 15) -> y=[4992:5120], x=[1920:2048] contains verified positive ink strokes at Z=10
            sub_hf, m_hf = s_hf.stream_subvolume(
                slice(0, 21), slice(4992, 5120), slice(1920, 2048), level=0
            )
            z10_ink_pixels = int((sub_hf[10] > 0).sum())
            off_plane_sum = int(sub_hf.sum()) - int(sub_hf[10].sum())
            report["probes"].append(
                {
                    "name": "HF_Bucket_ink_9um_Labels_BloscBitShuffle",
                    "full_volume_shape": spec_hf.shape,
                    "chunks": spec_hf.chunks,
                    "dtype": str(spec_hf.dtype),
                    "dimension_separator": spec_hf.dimension_separator,
                    "compressor": spec_hf.compressor,
                    "z10_positive_pixels": z10_ink_pixels,
                    "off_plane_nonzero_sum": off_plane_sum,
                    "unique_values": [int(v) for v in np.unique(sub_hf)[:8]],
                    "metrics": m_hf.to_dict(),
                }
            )

    # Probe 5: dl.ash2txt.org anonymous winding JSON (`umbilicus.json`, 12.4 KB)
    umb = fetch_winding_json("PHercParis4", "umbilicus.json", source="ash2txt")
    report["ash2txt_umbilicus_check"] = {
        "status": "200 OK (anonymous, zero auth)",
        "control_points_count": len(umb.get("control_points", [])),
        "first_point": umb.get("control_points", [None])[0],
    }
    report["colab_streaming_plan"] = plan_colab_streaming()
    return report


if __name__ == "__main__":
    live_report = run_live_verification_suite()
    print(json.dumps(live_report, indent=2))
