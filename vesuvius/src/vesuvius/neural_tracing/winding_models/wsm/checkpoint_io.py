"""Safe, memory-mapped PyTorch checkpoint loading for WSM models."""
from __future__ import annotations

import argparse
import os
import pathlib
import pickle
from typing import Any

import numpy as np
import torch

_ALLOWED_NUMPY_KINDS = frozenset({"b", "i", "u", "f", "c"})
_NUMPY_MULTIARRAY = getattr(np, "_core", getattr(np, "core", None)).multiarray
_EXCLUDED_NUMPY_DTYPE_NAMES = frozenset(
    {"ObjectDType", "VoidDType", "StringDType", "BytesDType", "StrDType"}
)


def _safe_numpy_dtype(*args: Any, **kwargs: Any) -> np.dtype[Any]:
    try:
        dt = np.dtype(*args, **kwargs)
    except Exception as exc:
        raise pickle.UnpicklingError(f"Invalid numpy dtype in checkpoint: {exc}") from exc
    if not isinstance(dt, np.dtype) or dt.hasobject or dt.kind not in _ALLOWED_NUMPY_KINDS:
        raise pickle.UnpicklingError(
            f"Disallowed non-numeric numpy dtype in weights_only checkpoint: {dt!r}"
        )
    return dt


def _safe_numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray:
    if subtype is not np.ndarray:
        raise pickle.UnpicklingError(
            f"Disallowed numpy ndarray subtype in weights_only checkpoint: {subtype!r}"
        )
    _safe_numpy_dtype(dtype)
    return _NUMPY_MULTIARRAY._reconstruct(np.ndarray, shape, dtype)


def _safe_numpy_scalar(dtype: Any, raw_bytes: bytes) -> Any:
    validated_dtype = _safe_numpy_dtype(dtype)
    return _NUMPY_MULTIARRAY.scalar(validated_dtype, raw_bytes)


def _collect_numeric_numpy_dtypes() -> list[type[np.dtype[Any]]]:
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is None:
        return []
    allowed: list[type[np.dtype[Any]]] = []
    for name, cls in sorted(vars(dtypes_mod).items()):
        if name in _EXCLUDED_NUMPY_DTYPE_NAMES:
            continue
        if not (isinstance(cls, type) and issubclass(cls, np.dtype) and cls is not np.dtype):
            continue
        try:
            inst = cls()
        except TypeError:
            continue
        if isinstance(inst, np.dtype) and not inst.hasobject and inst.kind in _ALLOWED_NUMPY_KINDS:
            allowed.append(cls)
    return list(dict.fromkeys(allowed))


_NUMERIC_NUMPY_DTYPES = _collect_numeric_numpy_dtypes()

_SAFE_CONFIG_GLOBALS: list[Any] = [
    argparse.Namespace,
    pathlib.PosixPath,
    pathlib.WindowsPath,
    pathlib.PurePosixPath,
    pathlib.PureWindowsPath,
    np.ndarray,
    (_safe_numpy_dtype, "numpy.dtype"),
    (_safe_numpy_reconstruct, "numpy._core.multiarray._reconstruct"),
    (_safe_numpy_reconstruct, "numpy.core.multiarray._reconstruct"),
    (_safe_numpy_scalar, "numpy._core.multiarray.scalar"),
    (_safe_numpy_scalar, "numpy.core.multiarray.scalar"),
    *_NUMERIC_NUMPY_DTYPES,
]

_LEGACY_MMAP_ERROR = "mmap can only be used with files saved with"


def load_torch_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
    mmap: bool = True,
) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely (`weights_only=True`) with CPU `mmap` by default.

    Allows only passive config metadata globals (`argparse.Namespace`, `pathlib.*Path`)
    plus strictly numeric/boolean `numpy` arrays and scalars (needed for RNG states in
    pretrained DINOvol checkpoints), rejecting `dtype=object`, `ndarray` subclasses, and
    arbitrary pickle callables. Retries once with `mmap=False` (keeping `weights_only=True`)
    for legacy non-zip checkpoints and never falls back to `weights_only=False`.
    """
    is_path = isinstance(path, (str, os.PathLike))
    use_mmap = (
        bool(mmap)
        and is_path
        and isinstance(map_location, (str, torch.device))
        and torch.device(map_location).type == "cpu"
    )
    target = os.fspath(path) if is_path else path
    with torch.serialization.safe_globals(_SAFE_CONFIG_GLOBALS):
        try:
            return torch.load(
                target,
                map_location=map_location,
                weights_only=True,
                mmap=use_mmap,
            )
        except RuntimeError as exc:
            if not use_mmap or _LEGACY_MMAP_ERROR not in str(exc).replace("`", ""):
                raise
            return torch.load(
                target,
                map_location=map_location,
                weights_only=True,
                mmap=False,
            )
