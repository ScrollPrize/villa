"""Plain image files: TIFF and PNG/JPEG reading, TIFF writing (``vcr::sources``).

``read`` is a whole file. ``open`` is a :class:`~vc_reader.reader.SourceReader`: indexing reads a window,
decoding only the strips and tiles it touches. Both take the first series and full resolution (``open``
can take a reduced-resolution ``level`` of a TIFF), and name a
page stack's axes z, y, x. Bilevel files read by their TIFF photometric, so white is True on a
min-is-white file.
"""
import os

import numpy as np

from . import _reader
from ._reader import TiffWriter as _NativeWriter
from .reader.source_reader import SourceReader
from .reader.zarr_reader import _make_settings, _open_options

_NO_DECODE_LIMIT = 1 << 62


def _options_for(reader_options):
    def options_for(location):
        settings, _ = _make_settings(location, **reader_options)
        return _open_options(settings, None)
    return options_for


def read(location, *, page=None, **reader_options):
    """The whole file as an array, or one ``page`` of a page stack. Reader options as ``ZarrReader.open``."""
    return _reader._read_image(os.fspath(location), _options_for(reader_options), page)


def open(location, *, level=0, decoded_cache=None, decoded_cache_bytes=None, max_decode_bytes=None, **reader_options):  # noqa: A001
    """The file as a reader for windows, ``.shape``, ``.dtype``, ``.axes``. A window may be any size unless ``max_decode_bytes`` says otherwise.

    ``level`` k > 0 reads a TIFF's k-th reduced-resolution page (SubfileType 1) after the first page.
    """
    if decoded_cache is None and max_decode_bytes is None:
        max_decode_bytes = _NO_DECODE_LIMIT
    source = _reader._image_source(os.fspath(location), _options_for(reader_options))
    if level:
        source = source.with_selection(series=0, level=level)
    return SourceReader(source, decoded_cache=decoded_cache, decoded_cache_bytes=decoded_cache_bytes, max_decode_bytes=max_decode_bytes, **reader_options)


def memmap(path, shape=None, dtype=None, *, mode='r'):
    """A local uncompressed single-page TIFF as a ``numpy.memmap``. ``ValueError`` when its values cannot be mapped.

    With ``shape`` and ``dtype``, first creates the file, all zeros, and maps it for writing.
    """
    path = os.fspath(path)
    if shape is not None:
        with TiffWriter(path, shape, dtype) as writer:
            writer.write_blank_page()
        mode = 'r+'
    offset, stored, typestr = _reader._tiff_mapping(path)
    return np.memmap(path, dtype=np.dtype(typestr), mode=mode, offset=offset, shape=stored)


def write_tiff(path, image, *, compression='none', tile=None, pages=None, pixel_um=None, description='',
               overviews=0, overview_side=0, overview_tile=None):
    """Writes ``(rows, cols)`` or ``(rows, cols, channels)``, or with ``pages`` a leading page axis. Atomic.

    Unless ``pages`` says, a third axis of up to 4 is channels, of more is pages, and a fourth means both.

    ``compression``: none, lzw, deflate, packbits, zstd, deflate-predictor or zstd-predictor.
    The predictor is lossless horizontal differencing for integers and floating-point prediction for floats.
    ``tile``: rows and columns, rounded down to
    a multiple of 16 and capped to the image; without it, strips of about 256 KiB. 3 or 4 channels are RGB(A), else min-is-black.
    ``pixel_um`` is written as the resolution tags and ``description`` as the first page's ImageDescription.

    A single page can be followed by up to ``overviews`` reduced-resolution pages (SubfileType 1), each the
    2 x 2 box mean of the one before (sides rounded up; floats average their finite values, integers round
    half away from zero), stopping at the first whose longer side is at most ``overview_side``. They are
    tiled like the page or with ``overview_tile``. ``open`` reads them as levels of the image's series.
    """
    _reader._write_tiff(path, image, compression or 'none', tile, pages, pixel_um, description or '',
                        int(overviews), int(overview_side), overview_tile)


def tiff_can_write(compression):
    """Whether this libtiff can write ``compression`` (a ``write_tiff`` name)."""
    return _reader._tiff_can_write(compression)


def tiff_pages(path):
    """Each page (IFD) of a local TIFF in file order, as its header states it; nothing is decoded.

    Dicts of width, height, samples, bits, sample_format, compression, predictor and photometric (libtiff
    codes; photometric None when absent), tiled, reduced (SubfileType says reduced resolution),
    codec_available (this libtiff decodes it) and description.
    """
    return _reader._tiff_pages(os.fspath(path))


def TiffWriter(path, shape, dtype, *, compression='none', tile=None, pages=1, pixel_um=None):
    """A TIFF too large to hold, written by ``write_tiles(iterable)`` row by row, ``write_tile(row, col, tile)`` at ``writer.tile`` steps, or ``write_page``.

    ``shape`` is ``(rows, cols)`` or ``(rows, cols, channels)``. ``pixel_um`` is written as the resolution tags. Use as a context manager.
    """
    return _NativeWriter(path, np.dtype(dtype).str, *shape[:2], *(shape[2:] or (1,)), compression=compression or 'none', tile=tile, pages=pages, pixel_um=pixel_um)


__all__ = ['TiffWriter', 'memmap', 'open', 'read', 'tiff_can_write', 'tiff_pages', 'write_tiff']
