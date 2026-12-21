"""The published image policy, on vc_reader's TIFF and PNG codecs.

Quantitative slices are single-channel TIFFs at their original dtype, losslessly compressed (Zstd,
or Deflate where this libtiff lacks Zstd) with the predictor for their sample type, in 512 x 512
tiles. With ``pyramid=True`` reduced-resolution pages follow: 2 x 2 box means in 256 x 256 tiles,
down to the first whose longer side is at most 2048 pixels (at most 4, so steps up to 16).
Previews are explicit uint8 PNGs. A linear physical calibration is kept in the first page's
ImageDescription as ``{"vc_tomography": {"scale": s, "offset": o}}``; the key name is that of the
files already published and is kept for them.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache

import numpy as np
from vc_reader import images as vcr_images
from vc_reader import write_image as _write_png

TILE = (512, 512)
OVERVIEW_TILE = (256, 256)
OVERVIEW_SIDE = 2048
OVERVIEWS = 4  # steps 2, 4, 8, 16
_CALIBRATION = "vc_tomography"

# libtiff codes
_COMPRESSION_DEFLATE, _COMPRESSION_ADOBE_DEFLATE, _COMPRESSION_ZSTD = 32946, 8, 50000
_PREDICTOR_HORIZONTAL, _PREDICTOR_FLOATINGPOINT = 2, 3
_SAMPLE_UINT, _SAMPLE_INT, _SAMPLE_FLOAT = 1, 2, 3
_PHOTOMETRIC_MINISBLACK = 1
_OVERVIEW_DTYPES = frozenset({"|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<f4", "<f8"})
_DTYPES = {(_SAMPLE_UINT, 8): "|u1", (_SAMPLE_INT, 8): "|i1", (_SAMPLE_UINT, 16): "<u2", (_SAMPLE_INT, 16): "<i2",
           (_SAMPLE_UINT, 32): "<u4", (_SAMPLE_INT, 32): "<i4", (_SAMPLE_FLOAT, 32): "<f4", (_SAMPLE_FLOAT, 64): "<f8"}
_NUMBER = re.compile(r"[-+]?(?:inf(?:inity)?|nan|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", re.I)


def _suffix(path):
    return os.path.splitext(path)[1].lower()


def _compression():
    return "zstd-predictor" if vcr_images.tiff_can_write("zstd-predictor") else "deflate-predictor"


def _typestr(dtype):
    """NumPy's typestr with an explicit little-endian byte order where it has one."""
    text = np.dtype(dtype).str
    return "<" + text[1:] if text[0] == "=" else text


def save_image(path, image, *, pixel_um=None, pyramid=False, scale=None, offset=None):
    """Atomically save an original grayscale TIFF or an explicit uint8 PNG preview.

    Samples are never rescaled, clamped or cast. Input must be a CPU array.
    Set ``pyramid=True`` to append lossless tiled 2x box-averaged overview pages
    (FILETYPE_REDUCEDIMAGE) down to <= 2048 px for fast viewer loading.
    Optional ``scale`` and ``offset`` record linear physical calibration in
    TIFFTAG_IMAGEDESCRIPTION without modifying stored samples.
    """
    path = os.fspath(path)
    image = np.ascontiguousarray(image)
    if image.ndim not in (2, 3):
        raise ValueError("expected (height, width) or (height, width, channels)")
    channels = image.shape[2] if image.ndim == 3 else 1
    if not 1 <= channels <= 4:
        raise ValueError("expected 1 to 4 channels")
    rows, cols = image.shape[:2]
    if rows <= 0 or cols <= 0:
        raise ValueError("expected a nonempty image")
    ext = _suffix(path)
    if ext == ".png":
        if image.dtype != np.uint8 or pixel_um is not None or pyramid or scale is not None or offset is not None:
            raise ValueError("PNG previews require uint8 without pixel size or pyramid/quantization metadata. "
                             "Save quantitative data as TIFF.")
        _write_png(path, image)
        return
    if ext not in (".tif", ".tiff"):
        raise ValueError("use .tif for measurements or .png for previews")
    if channels != 1:
        raise ValueError("expected a single-channel TIFF slice")
    if pixel_um is not None and not (math.isfinite(pixel_um) and pixel_um > 0):
        raise ValueError("expected a positive pixel size")
    if scale is not None and not (math.isfinite(scale) and scale > 0):
        raise ValueError("expected a positive linear scale")
    if offset is not None and not math.isfinite(offset):
        raise ValueError("expected a finite linear offset")
    calibrated = scale is not None or offset is not None
    if (pyramid or calibrated) and _typestr(image.dtype) not in _OVERVIEW_DTYPES:
        raise ValueError(f"unsupported TIFF dtype: {image.dtype.str}")
    description = ""
    if calibrated:
        fields = {k: float(v) for k, v in (("scale", scale), ("offset", offset)) if v is not None}
        description = json.dumps({_CALIBRATION: fields}, separators=(",", ":"))
    overviews = OVERVIEWS if pyramid and max(rows, cols) >= 32 else 0
    vcr_images.write_tiff(path, image.reshape(rows, cols), compression=_compression(), tile=TILE,
                          pixel_um=None if pixel_um is None else float(pixel_um), description=description,
                          overviews=overviews, overview_side=OVERVIEW_SIDE, overview_tile=OVERVIEW_TILE)


def _missing(value):
    if value is None:
        raise ValueError("missing TIFF tag")
    return value


def _check_page(page):
    if page["samples"] != 1 or _missing(page["photometric"]) != _PHOTOMETRIC_MINISBLACK:
        raise ValueError("expected one grayscale slice per TIFF")
    if page["compression"] not in (_COMPRESSION_ZSTD, _COMPRESSION_ADOBE_DEFLATE, _COMPRESSION_DEFLATE):
        raise ValueError("TIFF requires Zstd or Deflate compression with a lossless predictor")
    if not page["codec_available"]:
        raise ValueError("unavailable TIFF codec")
    fmt, bits = page["sample_format"], page["bits"]
    floating = fmt == _SAMPLE_FLOAT
    integer = fmt in (_SAMPLE_UINT, _SAMPLE_INT)
    if not ((floating and bits in (32, 64)) or (integer and bits in (8, 16, 32, 64))):
        raise ValueError("expected integer or floating-point TIFF samples")
    if page["predictor"] != (_PREDICTOR_FLOATINGPOINT if floating else _PREDICTOR_HORIZONTAL):
        raise ValueError("TIFF requires the lossless predictor for its sample type")


def _halves(page, previous):
    w, h, pw, ph = page["width"], page["height"], previous["width"], previous["height"]
    return (w == (pw + 1) // 2 and h == (ph + 1) // 2) or (pw >= 2 and ph >= 2 and w == pw // 2 and h == ph // 2)


def _pages(path):
    try:
        return vcr_images.tiff_pages(path)
    except Exception as error:  # vc_reader's format error: not a TIFF we can read
        raise ValueError("cannot read TIFF header") from error


def check_image(path):
    """Raise ValueError if an output does not meet the notebook's lossless storage policy.

    Reads headers only. Source data are outside this policy.
    """
    path = os.fspath(path)
    ext = _suffix(path)
    if ext == ".png":
        if vcr_images.open(path).dtype != np.uint8:
            raise ValueError("PNG previews must be uint8")
        return
    if ext not in (".tif", ".tiff"):
        raise ValueError("expected a lossless TIFF slice or PNG preview")
    pages = _pages(path)
    first = pages[0]
    _check_page(first)
    if first["reduced"]:
        raise ValueError("TIFF level 0 must be full resolution")
    previous = first
    for page in pages[1:]:
        _check_page(page)
        if not page["reduced"]:
            raise ValueError("expected one grayscale slice per TIFF")
        if (page["sample_format"], page["bits"]) != (first["sample_format"], first["bits"]):
            raise ValueError("TIFF pyramid overview must match level-0 sample format")
        if not _halves(page, previous):
            raise ValueError("TIFF pyramid overview dimensions must halve the previous level")
        previous = page


def _calibration(description):
    """scale (positive) and offset recorded under the calibration key, each only when finite."""
    out = {}
    if _CALIBRATION not in description:
        return out
    for key in ("scale", "offset"):
        pos = description.find(f'"{key}"')
        if pos < 0:
            continue
        match = _NUMBER.match(description[pos + len(key) + 2:].lstrip(" \t:"))
        if match:
            value = float(match.group())
            if math.isfinite(value) and (key != "scale" or value > 0):
                out[key] = value
    return out


@lru_cache(maxsize=4096)
def _layout(path, version):
    """Level-0 size, dtype, calibration and the reduced levels a pyramid TIFF holds, from headers."""
    pages = _pages(path)
    first = pages[0]
    _check_page(first)
    key = (first["sample_format"], first["bits"])
    if key not in _DTYPES:
        raise ValueError("unsupported TIFF sample format/bits")
    levels = [(1, first["width"], first["height"])]
    for page in pages[1:]:
        if not page["reduced"] or not _halves(page, pages[len(levels) - 1]):
            break
        levels.append((levels[-1][0] * 2, page["width"], page["height"]))
    return dict(width=first["width"], height=first["height"], dtype=_DTYPES[key],
                calibration=_calibration(first["description"]), levels=tuple(levels))


def _level_reader(path, level):
    # One reader per request: a SourceReader is not shared between threads, and decodes
    # through one reader's cache would run one at a time.
    return vcr_images.open(path, level=level)


def read_pyramid_raster(path, step=0, x=0, y=0, *, version=""):
    """A TIFF overview (``step`` 0) or a 512 x 512 tile at ``step`` (1, 2, 4, 8 or 16) from full-resolution
    origin x, y, read from the file's reduced-resolution pages.

    Returns ``(samples, info)``. Without reduced pages ``samples`` is None and ``info`` holds only the
    calibration, for a caller to read the full-resolution page itself. ``version`` keys the cache of
    parsed headers (e.g. the file's revision).
    """
    path = os.fspath(path)
    layout = _layout(path, version)
    info = dict(layout["calibration"])
    levels = layout["levels"]
    if len(levels) == 1:
        return None, info
    w0, h0 = layout["width"], layout["height"]
    if step == 0:
        step, x, y = 1, 0, 0
        while max(w0, h0) > 2048 * step:
            step *= 2
        ext_h, ext_w = h0, w0
    else:
        if step not in (1, 2, 4, 8, 16):
            raise ValueError("invalid tile step")
        if not (0 <= x < w0 and 0 <= y < h0):
            raise ValueError("invalid tile")
        ext_h, ext_w = min(512 * step, h0 - y), min(512 * step, w0 - x)
    # The coarsest level no coarser than the step.
    level = max(k for k, (s, _, _) in enumerate(levels) if s <= step)
    chosen, lw, lh = levels[level]
    sub = step // chosen
    ly0, lx0 = y // chosen, x // chosen
    rows, cols = -(-ext_h // step), -(-ext_w // step)
    ly1 = min(lh, ly0 + (rows - 1) * sub + 1)
    lx1 = min(lw, lx0 + (cols - 1) * sub + 1)
    window = _level_reader(path, level)[ly0:ly1, lx0:lx1]
    if sub > 1:
        window = window[::sub, ::sub]
    if window.shape != (rows, cols):
        out = np.zeros((rows, cols), dtype=window.dtype)
        out[:window.shape[0], :window.shape[1]] = window
        window = out
    info.update(width=w0, height=h0, rows=rows, cols=cols, step=step, dtype=layout["dtype"])
    return np.ascontiguousarray(window), info
