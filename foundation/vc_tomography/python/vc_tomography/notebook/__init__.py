"""Read-only Jupyter experiment notebooks with a shared CT viewer."""
from os import fspath

import numpy as np

from .. import _core


def discover(root):
    """List the documents and assets under a notebook root without decoding images."""
    return _core.discover_notebook(fspath(root))


def save_image(path, image, *, pixel_um=None):
    """Atomically save an original grayscale TIFF or an explicit uint8 PNG preview.

    Samples are never rescaled, clamped or cast. Input must be a CPU array.
    """
    _core.write_notebook_image(fspath(path), np.ascontiguousarray(image), pixel_um)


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


__all__ = ["check_image", "discover", "make_server", "save_image", "validate"]
