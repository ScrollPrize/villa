"""Read-only Jupyter experiment notebooks with a shared CT viewer."""
import numpy as np

from .discovery import Catalog, Experiment, discover
from .images import check_image, save_image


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


def validate(root, *, textures=None):
    """Check an experiment tree and its declared comparisons, returning the catalog."""
    from .catalog import Library
    return Library(root).validate(textures=textures)


def make_server(root, *, port=8624, textures=None, extensions=None, allow_exec=False, pythons=(), votes=None, exports=None):
    """Return a loopback-only HTTP server. Call serve_forever() to start it."""
    from .server import create_server
    return create_server(root, port, textures, extensions or {}, allow_exec=allow_exec, pythons=pythons,
                         votes=votes, exports=exports)


def main():
    from .server import main as run
    return run()


__all__ = ["Catalog", "Experiment", "check_image", "discover", "make_server", "save_image", "to_uint16", "validate"]
