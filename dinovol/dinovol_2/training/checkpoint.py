"""Versioned checkpoint readers shared by training and inference."""
from __future__ import annotations

import argparse
import os
import pathlib
import pickle
from struct import unpack
import sys
from typing import Any, BinaryIO, Mapping
import zipfile

import numpy as np
import torch

FORMAT_VERSION = 2

_ALLOWED_NUMPY_DTYPE_KINDS = frozenset({"b", "i", "u", "f", "c"})
_NUMERIC_NUMPY_DTYPE_NAMES = (
    "BoolDType",
    "ByteDType", "UByteDType",
    "ShortDType", "UShortDType",
    "IntDType", "UIntDType",
    "LongDType", "ULongDType",
    "LongLongDType", "ULongLongDType",
    "Int8DType", "Int16DType", "Int32DType", "Int64DType",
    "UInt8DType", "UInt16DType", "UInt32DType", "UInt64DType",
    "Float16DType", "Float32DType", "Float64DType", "LongDoubleDType",
    "Complex64DType", "Complex128DType", "CLongDoubleDType",
)
_NUMPY_MULTIARRAY = np._core.multiarray if hasattr(np, "_core") else np.core.multiarray
_NUMPY_RECONSTRUCT = _NUMPY_MULTIARRAY._reconstruct
_NUMPY_SCALAR = _NUMPY_MULTIARRAY.scalar
_NDARRAY_SENTINEL = object()

_PUSH_NONE_OPS = frozenset({
    pickle.NONE[0], pickle.NEWFALSE[0], pickle.NEWTRUE[0],
    pickle.EMPTY_TUPLE[0], pickle.EMPTY_LIST[0], pickle.EMPTY_DICT[0], pickle.EMPTY_SET[0],
})
_FIXED_SKIP_PUSH_NONE_OPS = {
    pickle.BININT[0]: 4,
    pickle.BININT1[0]: 1,
    pickle.BININT2[0]: 2,
    pickle.BINFLOAT[0]: 8,
}


def _is_allowed_numpy_dtype(dtype: Any) -> bool:
    return (
        isinstance(dtype, np.dtype)
        and dtype.kind in _ALLOWED_NUMPY_DTYPE_KINDS
        and not dtype.hasobject
        and dtype.names is None
        and dtype.subdtype is None
    )


def _safe_numpy_dtype(spec: Any, align: bool = False, copy: bool = False) -> np.dtype[Any]:
    if not isinstance(spec, (str, bytes)):
        raise pickle.UnpicklingError(f"Unsupported NumPy dtype specification type: {type(spec).__name__}")
    if not (type(align) is bool or (type(align) is int and align in (0, 1))):
        raise pickle.UnpicklingError(f"Unsupported NumPy dtype align flag: {align!r}")
    if not (type(copy) is bool or (type(copy) is int and copy in (0, 1))):
        raise pickle.UnpicklingError(f"Unsupported NumPy dtype copy flag: {copy!r}")
    dtype = np.dtype(spec, align=bool(align), copy=bool(copy))
    if not _is_allowed_numpy_dtype(dtype):
        raise pickle.UnpicklingError(f"Disallowed NumPy dtype in checkpoint: {dtype!r}")
    return dtype


def _safe_numpy_reconstruct(subtype: Any, shape: Any, dtype: Any) -> np.ndarray:
    if subtype is not np.ndarray:
        raise pickle.UnpicklingError(f"Disallowed NumPy ndarray subtype in checkpoint: {subtype!r}")
    if not (_is_allowed_numpy_dtype(dtype) or dtype in (b"b", b"B", "b", "B")):
        raise pickle.UnpicklingError(f"Disallowed NumPy array dtype in checkpoint: {dtype!r}")
    return _NUMPY_RECONSTRUCT(subtype, shape, dtype)


def _safe_numpy_scalar(dtype: Any, raw: Any) -> Any:
    if not _is_allowed_numpy_dtype(dtype):
        raise pickle.UnpicklingError(f"Disallowed NumPy scalar dtype in checkpoint: {dtype!r}")
    return _NUMPY_SCALAR(dtype, raw)


def _build_safe_checkpoint_globals() -> list[Any]:
    # Allowlist both NumPy 2.x (_core) and NumPy 1.x (core) pickle paths; omit
    # ObjectDType, VoidDType, string/bytes, and datetime dtypes.
    items: list[Any] = [
        (_safe_numpy_reconstruct, "numpy._core.multiarray._reconstruct"),
        (_safe_numpy_reconstruct, "numpy.core.multiarray._reconstruct"),
        (_safe_numpy_scalar, "numpy._core.multiarray.scalar"),
        (_safe_numpy_scalar, "numpy.core.multiarray.scalar"),
        (_safe_numpy_dtype, "numpy.dtype"),
        np.ndarray,
        pathlib.PosixPath,
        pathlib.PurePosixPath,
        pathlib.PureWindowsPath,
        argparse.Namespace,
    ]
    if hasattr(np, "dtypes"):
        seen: set[type[Any]] = set()
        for name in _NUMERIC_NUMPY_DTYPE_NAMES:
            dtype_cls = getattr(np.dtypes, name, None)
            if dtype_cls is not None and dtype_cls not in seen:
                seen.add(dtype_cls)
                items.append(dtype_cls)
    return items


_SAFE_CHECKPOINT_GLOBALS = _build_safe_checkpoint_globals()


def _read_exact(read: Any, count: int) -> bytes:
    data = read(count)
    if len(data) != count:
        raise EOFError
    return data


def _reject_unsafe_ndarray_ops(stream: BinaryIO) -> None:
    # Block direct NEWOBJ/REDUCE calls on numpy.ndarray, which PyTorch's
    # weights_only unpickler would otherwise allow once numpy.ndarray is in
    # safe_globals (e.g. np.ndarray((1,), 'O', b'...') can forge object arrays).
    read = stream.read
    readline = stream.readline
    metastack: list[list[Any]] = []
    stack: list[Any] = []
    memo: dict[int, Any] = {}

    def pop() -> Any:
        if not stack:
            raise pickle.UnpicklingError("Malformed pickle stack in checkpoint")
        return stack.pop()

    def pop_mark() -> list[Any]:
        nonlocal stack
        if not metastack:
            raise pickle.UnpicklingError("Malformed pickle mark in checkpoint")
        stack = metastack.pop()
        return stack

    while True:
        key = _read_exact(read, 1)
        op = key[0]
        if op == pickle.GLOBAL[0]:
            module = readline().rstrip(b"\r\n")
            name = readline().rstrip(b"\r\n")
            stack.append(_NDARRAY_SENTINEL if module == b"numpy" and name == b"ndarray" else None)
        elif op == pickle.NEWOBJ[0]:
            pop()
            cls = pop()
            if cls is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError("Direct np.ndarray construction is disallowed in checkpoints")
            stack.append(None)
        elif op == pickle.REDUCE[0]:
            pop()
            if not stack:
                raise pickle.UnpicklingError("Malformed pickle stack in checkpoint")
            if stack[-1] is _NDARRAY_SENTINEL:
                raise pickle.UnpicklingError("Direct np.ndarray construction is disallowed in checkpoints")
            stack[-1] = None
        elif op in (pickle.BUILD[0], pickle.APPEND[0]):
            pop()
        elif op in (pickle.APPENDS[0], pickle.SETITEMS[0]):
            pop_mark()
        elif op == pickle.SETITEM[0]:
            pop()
            pop()
        elif op == pickle.MARK[0]:
            metastack.append(stack)
            stack = []
        elif op == pickle.TUPLE[0]:
            pop_mark().append(None)
        elif op == pickle.TUPLE1[0]:
            pop()
            stack.append(None)
        elif op == pickle.TUPLE2[0]:
            pop()
            pop()
            stack.append(None)
        elif op == pickle.TUPLE3[0]:
            pop()
            pop()
            pop()
            stack.append(None)
        elif op in _PUSH_NONE_OPS:
            stack.append(None)
        elif op in _FIXED_SKIP_PUSH_NONE_OPS:
            _read_exact(read, _FIXED_SKIP_PUSH_NONE_OPS[op])
            stack.append(None)
        elif op == pickle.BINUNICODE[0]:
            strlen = unpack("<I", _read_exact(read, 4))[0]
            if strlen > sys.maxsize:
                raise pickle.UnpicklingError("String is too long")
            _read_exact(read, strlen)
            stack.append(None)
        elif op in (pickle.SHORT_BINSTRING[0], pickle.LONG1[0]):
            strlen = _read_exact(read, 1)[0]
            _read_exact(read, strlen)
            stack.append(None)
        elif op == pickle.BINPERSID[0]:
            pop()
            stack.append(None)
        elif op in (pickle.BINGET[0], pickle.LONG_BINGET[0]):
            idx = _read_exact(read, 1)[0] if op == pickle.BINGET[0] else unpack("<I", _read_exact(read, 4))[0]
            if idx not in memo:
                raise pickle.UnpicklingError(f"Missing pickle memo index {idx}")
            stack.append(memo[idx])
        elif op in (pickle.BINPUT[0], pickle.LONG_BINPUT[0]):
            idx = _read_exact(read, 1)[0] if op == pickle.BINPUT[0] else unpack("<I", _read_exact(read, 4))[0]
            if not stack:
                raise pickle.UnpicklingError("Malformed pickle stack in checkpoint")
            memo[idx] = stack[-1]
        elif op == pickle.PROTO[0]:
            _read_exact(read, 1)
        elif op == pickle.STOP[0]:
            return
        else:
            raise pickle.UnpicklingError(f"Unsupported operand {op}")


def _reject_unsafe_ndarray_ops_in_file(path: str | os.PathLike[str]) -> None:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as archive:
            for member in archive.namelist():
                if member == "data.pkl" or member.endswith("/data.pkl"):
                    with archive.open(member, "r") as stream:
                        _reject_unsafe_ndarray_ops(stream)
    else:
        # Legacy torch.save writes magic, protocol, sys_info, then the payload pickle.
        with open(path, "rb") as stream:
            for _ in range(4):
                _reject_unsafe_ndarray_ops(stream)


def load_torch_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: Any = "cpu",
    mmap: bool = True,
) -> Any:
    """Load a PyTorch checkpoint safely with weights_only=True and mmap when supported."""
    _reject_unsafe_ndarray_ops_in_file(path)
    with torch.serialization.safe_globals(_SAFE_CHECKPOINT_GLOBALS):
        try:
            return torch.load(path, map_location=map_location, weights_only=True, mmap=mmap)
        except RuntimeError as exc:
            if not mmap or "mmap can only be used" not in str(exc):
                raise
            return torch.load(path, map_location=map_location, weights_only=True, mmap=False)


def method_state(checkpoint: Mapping[str, Any], *, expected_method: str | None = None):
    version = checkpoint.get('format_version', 1)
    if version == FORMAT_VERSION:
        method = checkpoint['method']
        name, state = method['name'], method['state']
    elif version == 1:
        if 'student' not in checkpoint and 'teacher' not in checkpoint:
            raise ValueError('Legacy training checkpoint has no DINO model branches')
        name, state = 'dino', checkpoint
    else:
        raise ValueError(f'Unsupported checkpoint format version: {version}')
    if expected_method is not None and name != expected_method:
        raise ValueError(f'Checkpoint method {name!r} does not match requested method {expected_method!r}')
    return state


def backbone_state(checkpoint: Mapping[str, Any], *, preferred_branch='teacher'):
    """Return backbone-only weights and their source, including legacy DINO files."""
    state = method_state(checkpoint)
    order = list(dict.fromkeys((preferred_branch, 'teacher', 'student')))
    for branch_name in order:
        branch = state.get(branch_name)
        if isinstance(branch, Mapping):
            backbone = {key.removeprefix('backbone.'): value for key, value in branch.items()
                        if key.startswith('backbone.')}
            if backbone:
                return backbone, branch_name
    exported = checkpoint.get('evaluation_backbone')
    if exported is not None:
        return exported, 'evaluation_backbone'
    raise ValueError('Checkpoint has no exported evaluation backbone or DINO backbone weights')
