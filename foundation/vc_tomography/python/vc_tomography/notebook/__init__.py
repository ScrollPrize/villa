"""Read-only Jupyter experiment notebooks with a shared CT viewer."""
from os import fspath

import numpy as np

from .. import _core


def discover(root):
    """List the documents and assets under a notebook root without decoding images."""
    return _core.discover_notebook(fspath(root))


def to_uint16(image, lo, hi):
    """Explicitly quantize a finite float/numeric slice to uint16 on [lo, hi].

    Returns ``(u16, scale, offset)`` where ``physical ≈ u16 * scale + offset``.
    Pass ``scale`` and ``offset`` to ``save_image(..., pyramid=True, scale=scale, offset=offset)``
    so the notebook viewer displays physical units with live Window/Level.
    """
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError("expected finite quantization bounds with hi > lo")
    arr = np.asarray(image, dtype=np.float64)
    scale = (hi - lo) / 65535.0
    u16 = np.rint(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 65535.0).astype(np.uint16)
    return np.ascontiguousarray(u16), scale, lo


def save_image(path, image, *, pixel_um=None, pyramid=False, scale=None, offset=None):
    """Atomically save an original grayscale TIFF or an explicit uint8 PNG preview.

    Samples are never rescaled, clamped or cast. Input must be a CPU array.
    Set ``pyramid=True`` to append lossless tiled 2x box-averaged overview IFDs
    (FILETYPE_REDUCEDIMAGE) down to <= 2048 px for fast viewer loading.
    Optional ``scale`` and ``offset`` record linear physical calibration in
    TIFFTAG_IMAGEDESCRIPTION without modifying stored samples.
    """
    _core.write_notebook_image(fspath(path), np.ascontiguousarray(image), pixel_um, bool(pyramid), scale, offset)


def check_image(path):
    """Raise if an output does not meet the notebook's lossless storage policy."""
    _core.check_notebook_image(fspath(path))


def validate(root, *, textures=None):
    """Check an experiment tree and its declared comparisons, returning the catalog."""
    from .catalog import Library
    return Library(root).validate(textures=textures)


def make_server(root, *, port=8624, textures=None, extensions=None):
    """Return a loopback-only HTTP server. Call serve_forever() to start it."""
    from .server import create_server
    return create_server(root, port, textures, extensions or {})


def main():
    from .server import main as run
    return run()


__all__ = ["check_image", "discover", "make_server", "save_image", "to_uint16", "validate"]
