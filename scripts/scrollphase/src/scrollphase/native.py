"""Load named C entry points from the extension built by setuptools."""

import ctypes as C
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


@lru_cache(maxsize=1)
def library():
    base = Path(__file__).resolve().parent
    for extension in EXTENSION_SUFFIXES:
        candidate = base / ("_discharge" + extension)
        if candidate.is_file():
            return C.CDLL(str(candidate))
    raise RuntimeError("Missing native kernels. Build this version with pip install .")
