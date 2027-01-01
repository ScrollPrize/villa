"""Safe, memory-mapped PyTorch checkpoint loading for optimized inference."""

from __future__ import annotations

import argparse
import collections
import contextlib
import inspect
import io
import logging
import os
import pathlib
import pickle
import pickletools
import threading
import zipfile
from typing import Any

import numpy as np
import torch
from torch.optim.adamw import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

logger = logging.getLogger(__name__)

_ALLOWED_NUMPY_KINDS = frozenset({"b", "i", "u", "f", "c"})
_NUMPY_SCALAR_TYPE_NAMES = (
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "longdouble",
    "complex64",
    "complex128",
    "clongdouble",
)
_ALLOWED_NUMPY_DTYPE_TYPES = frozenset(
    type(np.dtype(getattr(np, name)))
    for name in _NUMPY_SCALAR_TYPE_NAMES
    if hasattr(np, name)
)

_SAFE_GLOBALS_LOCK = threading.Lock()
_LOAD_SUPPORTS_MMAP = "mmap" in inspect.signature(torch.load).parameters
_LOAD_SUPPORTS_WEIGHTS_ONLY = "weights_only" in inspect.signature(torch.load).parameters

try:
    from numpy._core import multiarray as _np_multiarray
except ImportError:  # pragma: no cover - NumPy 1.x fallback
    from numpy.core import multiarray as _np_multiarray  # type: ignore[no-redef]

_NP_RECONSTRUCT = _np_multiarray._reconstruct
_NP_SCALAR = _np_multiarray.scalar


def _validate_numpy_dtype(dt: Any) -> np.dtype[Any]:
    if (
        not isinstance(dt, np.dtype)
        or type(dt) not in _ALLOWED_NUMPY_DTYPE_TYPES
        or dt.hasobject
        or dt.fields is not None
        or dt.subdtype is not None
        or dt.kind not in _ALLOWED_NUMPY_KINDS
    ):
        raise pickle.UnpicklingError(f"Disallowed numpy dtype in checkpoint: {dt!r}")
    return dt


def _safe_numpy_dtype(*args: Any, **kwargs: Any) -> np.dtype[Any]:
    if len(args) > 3 or set(kwargs) - {"align", "copy"}:
        raise pickle.UnpicklingError("Disallowed arguments to numpy.dtype")
    try:
        dt = np.dtype(*args, **kwargs)
    except Exception as exc:
        raise pickle.UnpicklingError(f"Invalid numpy dtype in checkpoint: {exc}") from exc
    return _validate_numpy_dtype(dt)


def _safe_numpy_scalar(dtype: Any, obj: Any = None) -> np.generic:
    dt = _validate_numpy_dtype(dtype)
    if obj is not None and not isinstance(obj, (bytes, bytearray)):
        raise pickle.UnpicklingError(
            f"Disallowed numpy scalar payload type: {type(obj).__name__}"
        )
    if obj is None:
        return _NP_SCALAR(dt)
    return _NP_SCALAR(dt, bytes(obj))


def _safe_numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray[Any, Any]:
    if subtype is not np.ndarray:
        raise pickle.UnpicklingError(
            f"Disallowed numpy ndarray subtype in checkpoint: {subtype!r}"
        )
    if not isinstance(shape, tuple) or not all(
        type(dim) is int and dim >= 0 for dim in shape
    ):
        raise pickle.UnpicklingError(
            f"Disallowed numpy array shape in checkpoint: {shape!r}"
        )
    if dtype not in (b"b", b"", "b", ""):
        raise pickle.UnpicklingError(
            f"Disallowed numpy reconstruct buffer in checkpoint: {dtype!r}"
        )
    return _NP_RECONSTRUCT(subtype, shape, dtype)


_ALLOWED_DEFAULTDICT_FACTORIES = (
    None,
    dict,
    list,
    tuple,
    set,
    int,
    float,
    str,
    collections.OrderedDict,
    collections.Counter,
)
_PASSIVE_OBJECT_TYPES = (argparse.Namespace, AdamW, CosineAnnealingLR)


def _safe_defaultdict(
    default_factory: Any = None, *args: Any, **kwargs: Any
) -> dict[Any, Any]:
    """Allowlist passive defaultdict factories and materialize as plain dict.

    Published Lightning 2.0 TimeSformer checkpoints (e.g. timesformer_scroll5_27112024)
    serialize ``GradualWarmupScheduler(after_scheduler=CosineAnnealingLR(AdamW))`` whose
    optimizer ``state`` is ``defaultdict(dict)``. PyTorch's ``_weights_only_unpickler``
    only permits ``SETITEMS`` on ``dict``/``OrderedDict``/``Counter``, so materializing
    validated ``defaultdict`` objects as plain ``dict`` keeps ``weights_only=True`` strict.
    """
    if not any(default_factory is allowed for allowed in _ALLOWED_DEFAULTDICT_FACTORIES):
        raise pickle.UnpicklingError(
            f"Disallowed defaultdict factory in checkpoint: {default_factory!r}"
        )
    if kwargs or len(args) > 1:
        raise pickle.UnpicklingError(
            "Disallowed arguments to collections.defaultdict in checkpoint"
        )
    return dict(*args)


def _build_safe_globals() -> list[Any]:
    safe: list[Any] = [
        argparse.Namespace,
        dict,
        (_safe_defaultdict, "collections.defaultdict"),
        AdamW,
        CosineAnnealingLR,
        pathlib.Path,
        pathlib.PurePath,
        pathlib.PosixPath,
        pathlib.PurePosixPath,
        pathlib.WindowsPath,
        pathlib.PureWindowsPath,
        (pathlib.Path, "pathlib._local.Path"),
        (pathlib.PurePath, "pathlib._local.PurePath"),
        (pathlib.PosixPath, "pathlib._local.PosixPath"),
        (pathlib.PurePosixPath, "pathlib._local.PurePosixPath"),
        (pathlib.WindowsPath, "pathlib._local.WindowsPath"),
        (pathlib.PureWindowsPath, "pathlib._local.PureWindowsPath"),
        (_safe_numpy_dtype, "numpy.dtype"),
        (_safe_numpy_scalar, "numpy._core.multiarray.scalar"),
        (_safe_numpy_scalar, "numpy.core.multiarray.scalar"),
        (_safe_numpy_reconstruct, "numpy._core.multiarray._reconstruct"),
        (_safe_numpy_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
    ]
    # NumPy 2.x emits BUILD on dtype instances, so exact numeric/bool dtype classes
    # must be allowlisted (never ObjectDType, VoidDType, StringDType, etc.).
    safe.extend(sorted(_ALLOWED_NUMPY_DTYPE_TYPES, key=lambda cls: cls.__qualname__))
    return safe


_SAFE_GLOBALS = _build_safe_globals()


@contextlib.contextmanager
def _safe_globals_context():
    if hasattr(torch.serialization, "safe_globals"):
        with _SAFE_GLOBALS_LOCK:
            with torch.serialization.safe_globals(_SAFE_GLOBALS):
                yield
    else:  # pragma: no cover - PyTorch < 2.4 compatibility
        yield


def _validate_loaded_object(obj: Any) -> None:
    """Reject disallowed NumPy dtypes or ndarray subclasses without faulting tensor storage."""
    seen: set[int] = set()
    stack: list[Any] = [obj]

    while stack:
        current = stack.pop()
        if isinstance(current, torch.Tensor):
            continue
        if isinstance(
            current,
            (
                str,
                bytes,
                bytearray,
                int,
                float,
                bool,
                complex,
                type(None),
                pathlib.PurePath,
                torch.device,
                torch.dtype,
                torch.Size,
            ),
        ):
            continue
        if isinstance(current, np.dtype):
            _validate_numpy_dtype(current)
            continue
        if isinstance(current, np.generic):
            _validate_numpy_dtype(current.dtype)
            continue
        if isinstance(current, np.ndarray):
            if type(current) is not np.ndarray:
                raise pickle.UnpicklingError(
                    f"Disallowed numpy ndarray subclass in checkpoint: {type(current)!r}"
                )
            _validate_numpy_dtype(current.dtype)
            continue

        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
            extra = getattr(current, "__dict__", None)
            if isinstance(extra, dict) and extra:
                stack.append(extra)
        elif isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)
        elif type(current) in _PASSIVE_OBJECT_TYPES:
            stack.append(vars(current))


_DIRECT_NDARRAY_ERROR = "Direct np.ndarray construction is disallowed in checkpoints"
_MAX_GLOBAL_NAME_LEN = 256
_MAX_LEGACY_PICKLE_STREAMS = 5
_NDARRAY_SENTINEL = object()
_STRING_OPCODES = frozenset(
    {
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
    }
)
_PUSH_NONE_OPCODES = frozenset(
    {
        "INT",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG",
        "LONG1",
        "LONG4",
        "BINBYTES",
        "SHORT_BINBYTES",
        "BINBYTES8",
        "BYTEARRAY8",
        "NEXT_BUFFER",
        "NONE",
        "NEWTRUE",
        "NEWFALSE",
        "FLOAT",
        "BINFLOAT",
        "EMPTY_LIST",
        "EMPTY_TUPLE",
        "EMPTY_DICT",
        "EMPTY_SET",
        "EXT1",
        "EXT2",
        "EXT4",
        "PERSID",
    }
)


def _is_ndarray_global(module: str, name: str) -> bool:
    return name == "ndarray" and (
        module == "numpy" or (module.startswith("numpy.") and "multiarray" in module)
    )


def _parse_global_arg(arg: Any) -> tuple[str, str] | None:
    if not isinstance(arg, str):
        return None
    parts = arg.split(" ", 1)
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _scan_pickle_stream_for_unsafe_ndarray(stream: Any) -> bool:
    stack: list[Any] = []
    metastack: list[list[Any]] = []
    memo: dict[int, Any] = {}
    saw_stop = False

    for opcode, arg, _pos in pickletools.genops(stream):
        name = opcode.name
        if name == "STOP":
            saw_stop = True
            break
        if name in ("PROTO", "FRAME", "READONLY_BUFFER"):
            continue
        if name in _STRING_OPCODES:
            stack.append(
                arg if isinstance(arg, str) and len(arg) <= _MAX_GLOBAL_NAME_LEN else None
            )
        elif name in _PUSH_NONE_OPCODES:
            stack.append(None)
        elif name == "MARK":
            metastack.append(stack)
            stack = []
        elif name == "POP":
            if stack:
                stack.pop()
            elif metastack:
                stack = metastack.pop()
        elif name == "POP_MARK":
            stack = metastack.pop() if metastack else []
        elif name == "DUP":
            if stack:
                stack.append(stack[-1])
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if stack and isinstance(arg, int):
                memo[arg] = stack[-1]
        elif name == "MEMOIZE":
            if stack:
                memo[len(memo)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(arg) if isinstance(arg, int) else None)
        elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
            stack = metastack.pop() if metastack else []
            stack.append(None)
        elif name == "TUPLE1":
            del stack[-1:]
            stack.append(None)
        elif name == "TUPLE2":
            del stack[-2:]
            stack.append(None)
        elif name == "TUPLE3":
            del stack[-3:]
            stack.append(None)
        elif name in ("APPEND", "BUILD"):
            if stack:
                stack.pop()
        elif name == "SETITEM":
            del stack[-2:]
        elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
            stack = metastack.pop() if metastack else []
        elif name == "BINPERSID":
            if stack:
                stack.pop()
            stack.append(None)
        elif name == "GLOBAL":
            parsed = _parse_global_arg(arg)
            if parsed is not None and _is_ndarray_global(*parsed):
                stack.append(_NDARRAY_SENTINEL)
            else:
                stack.append(None)
        elif name == "STACK_GLOBAL":
            attr_name = stack.pop() if stack else None
            module = stack.pop() if stack else None
            if (
                isinstance(module, str)
                and isinstance(attr_name, str)
                and _is_ndarray_global(module, attr_name)
            ):
                stack.append(_NDARRAY_SENTINEL)
            else:
                stack.append(None)
        elif name == "REDUCE":
            if stack:
                stack.pop()
            func = stack.pop() if stack else None
            if func is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError(_DIRECT_NDARRAY_ERROR)
            stack.append(None)
        elif name == "NEWOBJ":
            if stack:
                stack.pop()
            cls = stack.pop() if stack else None
            if cls is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError(_DIRECT_NDARRAY_ERROR)
            stack.append(None)
        elif name == "NEWOBJ_EX":
            if stack:
                stack.pop()
            if stack:
                stack.pop()
            cls = stack.pop() if stack else None
            if cls is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError(_DIRECT_NDARRAY_ERROR)
            stack.append(None)
        elif name == "OBJ":
            items = stack
            stack = metastack.pop() if metastack else []
            if items and items[0] is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError(_DIRECT_NDARRAY_ERROR)
            stack.append(None)
        elif name == "INST":
            stack = metastack.pop() if metastack else []
            parsed = _parse_global_arg(arg)
            if parsed is not None and _is_ndarray_global(*parsed):
                raise pickle.UnpicklingError(_DIRECT_NDARRAY_ERROR)
            stack.append(None)

    return saw_stop


def _reject_unsafe_ndarray_ops_in_file(path: str | os.PathLike[str]) -> None:
    """Reject direct ``np.ndarray`` constructor calls before invoking ``torch.load``."""
    if not os.path.isfile(path):
        return

    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for member in zf.namelist():
                    if member == "data.pkl" or member.endswith("/data.pkl"):
                        raw = zf.read(member)
                        # Protocol 0 UNICODE/STRING escapes can spell "ndarray" using backslashes.
                        if b"ndarray" not in raw and b"\\" not in raw:
                            continue
                        try:
                            _scan_pickle_stream_for_unsafe_ndarray(io.BytesIO(raw))
                        except (ValueError, EOFError):
                            continue
        except zipfile.BadZipFile:
            return
        return

    # Legacy non-zip PyTorch checkpoints store magic, protocol, sys_info, payload, and
    # storage_keys as consecutive pickle streams followed by raw tensor storage bytes.
    with open(path, "rb") as fh:
        for _ in range(_MAX_LEGACY_PICKLE_STREAMS):
            if not fh.peek(1):
                break
            try:
                saw_stop = _scan_pickle_stream_for_unsafe_ndarray(fh)
            except (ValueError, EOFError):
                break
            if not saw_stop:
                break


def _is_legacy_mmap_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "mmap" in message and (
        "zipfile" in message
        or "legacy" in message
        or "mmap=false" in message
        or "only be used with files saved with" in message
    )


def load_torch_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: Any = "cpu",
    mmap: bool = True,
) -> Any:
    """Load a PyTorch checkpoint strictly with ``weights_only=True`` and optional ``mmap``.

    Allows passive ``argparse.Namespace``, ``pathlib.*Path``, ``dict``, validated
    ``collections.defaultdict`` (materialized as ``dict``), ``AdamW`` /
    ``CosineAnnealingLR`` (serialized in Lightning 2.0 TimeSformer checkpoints), and
    strictly validated numeric/boolean NumPy scalars, dtypes, and exact ``np.ndarray``
    values (rejecting ``ObjectDType``, string/void/structured dtypes, ``np.ndarray``
    subclasses, and arbitrary callables). Retries once with ``mmap=False`` for legacy
    non-zip checkpoints while always keeping ``weights_only=True``.
    """
    if not _LOAD_SUPPORTS_WEIGHTS_ONLY:  # pragma: no cover - PyTorch < 1.13
        raise RuntimeError(
            "This PyTorch version does not support weights_only=True checkpoint loading"
        )

    if isinstance(path, (str, os.PathLike)) and os.path.exists(path):
        _reject_unsafe_ndarray_ops_in_file(path)

    use_mmap = bool(mmap and _LOAD_SUPPORTS_MMAP and isinstance(path, (str, os.PathLike)))
    load_kwargs: dict[str, Any] = {
        "map_location": map_location,
        "weights_only": True,
    }
    if use_mmap:
        load_kwargs["mmap"] = True
    elif _LOAD_SUPPORTS_MMAP:
        load_kwargs["mmap"] = False

    with _safe_globals_context():
        try:
            checkpoint = torch.load(path, **load_kwargs)
        except RuntimeError as exc:
            if use_mmap and _is_legacy_mmap_error(exc):
                logger.info(
                    "Checkpoint %s requires non-mmap legacy load; retrying with mmap=False (weights_only=True)",
                    path,
                )
                load_kwargs["mmap"] = False
                checkpoint = torch.load(path, **load_kwargs)
            else:
                raise

    _validate_loaded_object(checkpoint)
    return checkpoint
