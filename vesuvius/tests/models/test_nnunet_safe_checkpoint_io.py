from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import os
import pickle
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

MODULE_PATH = Path(__file__).resolve().parents[2] / "src" / "vesuvius" / "utils" / "models" / "load_nnunet_model.py"


def _load_target_module():
    """Import ``load_nnunet_model`` directly, stubbing ``nnunetv2`` only when absent."""
    if importlib.util.find_spec("nnunetv2") is not None:
        try:
            from vesuvius.utils.models import load_nnunet_model

            return load_nnunet_model
        except ImportError:
            pass

    stubs: dict[str, types.ModuleType] = {}

    def _ensure_module(name: str, is_pkg: bool = False) -> types.ModuleType:
        mod = types.ModuleType(name)
        if is_pkg:
            mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    nnunet = _ensure_module("nnunetv2", is_pkg=True)
    nnunet.__path__ = []  # type: ignore[attr-defined]
    utils = _ensure_module("nnunetv2.utilities", is_pkg=True)
    label_pkg = _ensure_module("nnunetv2.utilities.label_handling", is_pkg=True)
    label_mod = _ensure_module("nnunetv2.utilities.label_handling.label_handling")
    label_mod.determine_num_input_channels = lambda *args, **kwargs: 1  # type: ignore[attr-defined]
    find_mod = _ensure_module("nnunetv2.utilities.find_class_by_name")
    find_mod.recursive_find_python_class = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    net_mod = _ensure_module("nnunetv2.utilities.get_network_from_plans")
    net_mod.get_network_from_plans = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    plans_pkg = _ensure_module("nnunetv2.utilities.plans_handling", is_pkg=True)
    plans_mod = _ensure_module("nnunetv2.utilities.plans_handling.plans_handler")
    plans_mod.PlansManager = object  # type: ignore[attr-defined]

    vesuvius_pkg = _ensure_module("vesuvius", is_pkg=True)
    models_pkg = _ensure_module("vesuvius.models", is_pkg=True)
    models_utils_pkg = _ensure_module("vesuvius.models.utilities", is_pkg=True)
    comp_mod = _ensure_module("vesuvius.models.utilities.compilation")
    comp_mod.has_triton = lambda: False  # type: ignore[attr-defined]

    nnunet.utilities = utils  # type: ignore[attr-defined]
    utils.label_handling = label_pkg  # type: ignore[attr-defined]
    utils.plans_handling = plans_pkg  # type: ignore[attr-defined]
    vesuvius_pkg.models = models_pkg  # type: ignore[attr-defined]
    models_pkg.utilities = models_utils_pkg  # type: ignore[attr-defined]

    saved = {name: sys.modules.get(name) for name in stubs}
    # Only inject stubs for packages that are genuinely missing in this env.
    injected = {}
    for name, mod in stubs.items():
        if name not in sys.modules:
            sys.modules[name] = mod
            injected[name] = mod

    module_name = "_load_nnunet_model_standalone_test"
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        for name in injected:
            prev = saved[name]
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


load_nnunet_model = _load_target_module()


class _SentinelRCE:
    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (os.system, (f"touch {self.marker_path}",))


class _EvalRCE:
    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (eval, (f"open({self.marker_path!r}, 'w').write('pwned')",))


def test_safe_load_matches_legacy_zero_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_path = tmp_path / "checkpoint_best.pth"
    state = {
        "layer.weight": torch.randn(4, 3, 2, dtype=torch.float32),
        "layer.bias": torch.randn(4, dtype=torch.float16),
        "step": torch.tensor(42, dtype=torch.int64),
    }
    payload = {
        "network_weights": state,
        "trainer_name": "nnUNetTrainer_4000epochs",
        "init_args": {"configuration": "3d_fullres", "fold": 0},
    }
    torch.save(payload, ckpt_path)

    legacy = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    calls: list[dict[str, Any]] = []
    real_load = torch.load

    def spy_load(path: Any, **kwargs: Any) -> Any:
        calls.append({"path": path, **kwargs})
        return real_load(path, **kwargs)

    monkeypatch.setattr(load_nnunet_model.torch, "load", spy_load)
    safe = load_nnunet_model._load_torch_checkpoint(ckpt_path)

    assert len(calls) == 1
    assert calls[0]["weights_only"] is True
    assert calls[0]["mmap"] is True
    assert calls[0]["map_location"] == torch.device("cpu")

    for key, ref_tensor in legacy["network_weights"].items():
        got_tensor = safe["network_weights"][key]
        assert got_tensor.device.type == "cpu"
        assert got_tensor.dtype == ref_tensor.dtype
        assert torch.equal(got_tensor, ref_tensor)
        assert (got_tensor.float() - ref_tensor.float()).abs().max().item() == 0.0
    assert safe["trainer_name"] == legacy["trainer_name"]
    assert safe["init_args"] == legacy["init_args"]


def test_safe_load_passive_nnunet_metadata_roundtrip(tmp_path: Path) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    ckpt_path = tmp_path / "metadata.pth"
    payload = {
        "network_weights": {"w": torch.linspace(-1.0, 1.0, 8)},
        "_best_ema": np.float32(0.78125),
        "scalars": {
            "bool": np.bool_(True),
            "i8": np.int8(-5),
            "i16": np.int16(-500),
            "i32": np.int32(-50000),
            "i64": np.int64(1234567890123),
            "u8": np.uint8(250),
            "u16": np.uint16(65000),
            "u32": np.uint32(4000000000),
            "u64": np.uint64(1234567890123456789),
            "f16": np.float16(1.5),
            "f32": np.float32(2.25),
            "f64": np.float64(3.125),
            "c64": np.complex64(1.0 + 2.0j),
            "c128": np.complex128(3.0 - 4.0j),
        },
        "dtypes": [np.dtype("float32"), np.dtype("int64"), np.dtype("bool")],
        "arrays": [
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([[1, 2], [3, 4]], dtype=np.int64),
        ],
        "path": Path("/tmp/nnunet/fold_0"),
        "args": argparse.Namespace(configuration="3d_fullres", fold=0),
        "logging": {"mean_fg_dice": [np.float32(0.1), np.float32(0.8)]},
    }
    torch.save(payload, ckpt_path)

    loaded = load_nnunet_model._load_torch_checkpoint(ckpt_path)

    assert torch.equal(loaded["network_weights"]["w"], payload["network_weights"]["w"])
    assert loaded["_best_ema"] == payload["_best_ema"]
    for key, expected in payload["scalars"].items():
        assert type(loaded["scalars"][key]) is type(expected)
        assert loaded["scalars"][key] == expected
    assert loaded["dtypes"] == payload["dtypes"]
    for got_arr, exp_arr in zip(loaded["arrays"], payload["arrays"], strict=True):
        assert got_arr.dtype == exp_arr.dtype
        assert np.array_equal(got_arr, exp_arr)
    assert loaded["path"] == payload["path"]
    assert loaded["args"] == payload["args"]
    assert loaded["logging"] == payload["logging"]
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_safe_load_numpy1x_multiarray_alias(tmp_path: Path) -> None:
    raw_buf = io.BytesIO()
    torch.save(
        {
            "network_weights": {"w": torch.tensor([1.0, 2.0])},
            "scalar": np.float32(0.5),
            "array": np.array([1, 2, 3], dtype=np.int64),
        },
        raw_buf,
    )
    raw_buf.seek(0)

    patched_path = tmp_path / "np1x_checkpoint.pth"
    with zipfile.ZipFile(raw_buf, "r") as zin, zipfile.ZipFile(patched_path, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
                assert b"numpy.core.multiarray" in data
            zout.writestr(info, data)

    loaded = load_nnunet_model._load_torch_checkpoint(patched_path)
    assert torch.equal(loaded["network_weights"]["w"], torch.tensor([1.0, 2.0]))
    assert loaded["scalar"] == np.float32(0.5)
    assert np.array_equal(loaded["array"], np.array([1, 2, 3], dtype=np.int64))


def test_safe_load_legacy_nonzip_falls_back_to_mmap_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    legacy_path = tmp_path / "legacy_pickle.pth"
    expected = torch.randn(3, 3)
    torch.save({"network_weights": {"w": expected}}, legacy_path, _use_new_zipfile_serialization=False)

    calls: list[dict[str, Any]] = []
    real_load = torch.load

    def spy_load(path: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return real_load(path, **kwargs)

    monkeypatch.setattr(load_nnunet_model.torch, "load", spy_load)
    loaded = load_nnunet_model._load_torch_checkpoint(legacy_path)

    assert len(calls) == 2
    assert calls[0]["weights_only"] is True and calls[0]["mmap"] is True
    assert calls[1]["weights_only"] is True and calls[1]["mmap"] is False
    assert (loaded["network_weights"]["w"] - expected).abs().max().item() == 0.0
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_safe_load_reraises_unrelated_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    calls: list[dict[str, Any]] = []

    def fail_load(path: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        raise RuntimeError("unexpected corrupt zip stream")

    monkeypatch.setattr(load_nnunet_model.torch, "load", fail_load)
    with pytest.raises(RuntimeError, match="unexpected corrupt zip stream"):
        load_nnunet_model._load_torch_checkpoint("unused.pth")

    assert len(calls) == 1
    assert set(torch.serialization.get_safe_globals()) == before_globals


@pytest.mark.parametrize(
    "bad_obj",
    [
        np.dtype("O"),
        np.dtype("object"),
        np.array([{"nested": 1}], dtype=object),
        np.array([(1, {"nested": 1})], dtype=[("a", "i4"), ("b", "O")]),
    ],
)
def test_safe_load_rejects_object_dtype(tmp_path: Path, bad_obj: Any) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    ckpt_path = tmp_path / "object_dtype.pth"
    torch.save({"bad": bad_obj}, ckpt_path)

    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)
    assert set(torch.serialization.get_safe_globals()) == before_globals


@pytest.mark.parametrize("payload_cls", [_SentinelRCE, _EvalRCE])
def test_safe_load_rejects_arbitrary_callable_rce(tmp_path: Path, payload_cls: type) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    marker = tmp_path / "rce_executed.txt"
    ckpt_path = tmp_path / "malicious.pth"
    torch.save({"evil": payload_cls(str(marker))}, ckpt_path)

    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)

    assert not marker.exists()
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_source_has_no_weights_only_false_and_loads_before_to_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant):
                    assert kw.value.value is not False, "load_nnunet_model.py must not pass weights_only=False"

    model_dir = tmp_path / "model"
    fold_dir = model_dir / "fold_0"
    fold_dir.mkdir(parents=True)
    (model_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (model_dir / "plans.json").write_text("{}", encoding="utf-8")
    ckpt_path = fold_dir / "checkpoint_final.pth"

    ref_linear = nn.Linear(2, 2)
    torch.save(
        {
            "trainer_name": "DummyTrainer",
            "init_args": {"configuration": "3d_fullres"},
            "network_weights": ref_linear.state_dict(),
            "inference_allowed_mirroring_axes": (0, 1, 2),
        },
        ckpt_path,
    )

    events: list[str] = []

    class _TrackingLinear(nn.Linear):
        def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False):
            events.append("load_state_dict")
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

        def to(self, *args: Any, **kwargs: Any):
            events.append("to")
            return super().to(*args, **kwargs)

    class _DummyTrainer:
        @staticmethod
        def build_network_architecture(
            plans_manager: Any,
            configuration_manager: Any,
            num_input_channels: int,
            num_output_channels: int,
            enable_deep_supervision: bool = False,
        ) -> nn.Module:
            return _TrackingLinear(2, 2)

    class _DummyConfig:
        patch_size = (8, 8, 8)

    class _DummyLabelMgr:
        num_segmentation_heads = 2

    class _DummyPlansMgr:
        def __init__(self, plans: dict[str, Any]) -> None:
            pass

        def get_configuration(self, name: str) -> _DummyConfig:
            return _DummyConfig()

        def get_label_manager(self, dataset_json: dict[str, Any]) -> _DummyLabelMgr:
            return _DummyLabelMgr()

    monkeypatch.setattr(load_nnunet_model, "PlansManager", _DummyPlansMgr)
    monkeypatch.setattr(load_nnunet_model, "determine_num_input_channels", lambda *args: 1)
    monkeypatch.setattr(load_nnunet_model, "resolve_python_class_exact", lambda *args, **kwargs: _DummyTrainer)
    monkeypatch.setattr(load_nnunet_model, "nnunetv2", types.SimpleNamespace(__path__=[str(tmp_path)]))

    safe_calls: list[Path] = []
    real_safe_loader = load_nnunet_model._load_torch_checkpoint

    def spy_safe_loader(path: Any, *, mmap: bool = True) -> Any:
        safe_calls.append(Path(path))
        return real_safe_loader(path, mmap=mmap)

    monkeypatch.setattr(load_nnunet_model, "_load_torch_checkpoint", spy_safe_loader)

    model_info = load_nnunet_model.load_model(str(model_dir), fold=0, device="cpu")
    assert safe_calls == [ckpt_path]
    assert events.index("load_state_dict") < events.index("to")
    for k, ref_tensor in ref_linear.state_dict().items():
        assert torch.equal(model_info["network"].state_dict()[k], ref_tensor)


def test_load_model_from_checkpoint_uses_safe_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_path = tmp_path / "Model_epoch1.pth"
    called_with: list[Path] = []

    class _StopAfterLoad(RuntimeError):
        pass

    def fake_safe_loader(path: Any, *, mmap: bool = True) -> Any:
        called_with.append(Path(path))
        raise _StopAfterLoad()

    monkeypatch.setattr(load_nnunet_model, "_load_torch_checkpoint", fake_safe_loader)

    with pytest.raises(_StopAfterLoad):
        load_nnunet_model.load_model_from_checkpoint(str(ckpt_path), device="cpu")

    assert called_with == [ckpt_path]


def _write_zip_checkpoint(path: Path, data_pkl: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", data_pkl)
        zf.writestr("archive/version", b"3\n")
    return path


def _write_legacy_checkpoint_with_stream3(path: Path, stream3: bytes) -> Path:
    magic_number = 0x1950A86A20F9469CFC6C
    protocol_version = 1001
    sys_info = {
        "protocol_version": protocol_version,
        "little_endian": True,
        "type_sizes": {"short": 2, "int": 4, "long": 8},
    }
    with open(path, "wb") as fh:
        fh.write(pickle.dumps(magic_number, protocol=2))
        fh.write(pickle.dumps(protocol_version, protocol=2))
        fh.write(pickle.dumps(sys_info, protocol=2))
        fh.write(stream3)
        fh.write(pickle.dumps([], protocol=2))
        fh.write(b"\x00\x01\x02\x03\x04\x05\x06\x07")
    return path


class _UnsafeArraySubclass(np.ndarray):
    pass


# Forged np.ndarray payloads (never executed; rejected before/during unpickling).
_PROTO2_NDARRAY_REDUCE_2ARG = b"\x80\x02cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00O\x86R."
_PROTO2_NDARRAY_REDUCE_3ARG = b"\x80\x02cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567\x87R."
_PROTO2_NDARRAY_NEWOBJ = b"\x80\x02cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567\x87\x81."
_PROTO2_NDARRAY_PUT_BINGET_REDUCE = (
    b"\x80\x02cnumpy\nndarray\nq\x000h\x00K\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567\x87R."
)
_PROTO2_NDARRAY_PUT_BINGET_NEWOBJ = (
    b"\x80\x02cnumpy\nndarray\nq\x000h\x00K\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567\x87\x81."
)
_PROTO2_NDARRAY_DUP_REDUCE = b"\x80\x02cnumpy\nndarray\n20K\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567\x87R."
_PROTO2_NDARRAY_OBJ = b"\x80\x02(cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567o."
_PROTO2_NDARRAY_INST = b"\x80\x02(K\x01\x85X\x01\x00\x00\x00OX\x08\x00\x00\x0001234567inumpy\nndarray\n."
_PROTO4_NDARRAY_STACK_GLOBAL_REDUCE = (
    b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87R."
)
_PROTO4_NDARRAY_STACK_GLOBAL_NEWOBJ = (
    b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87\x81."
)
_PROTO4_NDARRAY_STACK_GLOBAL_NEWOBJ_EX = (
    b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87}\x92."
)
_PROTO4_NDARRAY_MEMOIZE_BINGET_REDUCE = (
    b"\x80\x04\x8c\x05numpy\x94\x8c\x07ndarray\x94\x93\x940h\x02K\x01\x85\x8c\x01OC\x0801234567\x87R."
)
_PROTO4_NDARRAY_MEMOIZE_BINGET_NEWOBJ = (
    b"\x80\x04\x8c\x05numpy\x94\x8c\x07ndarray\x94\x93\x940h\x02K\x01\x85\x8c\x01OC\x0801234567\x87\x81."
)
_PROTO4_GLOBAL_MEMOIZE_BINGET_NEWOBJ = (
    b"\x80\x04cnumpy\nndarray\n\x940h\x00K\x01\x85\x8c\x01OC\x0801234567\x87\x81."
)

_FORGED_NDARRAY_PAYLOADS = [
    ("proto2_reduce_2arg", _PROTO2_NDARRAY_REDUCE_2ARG),
    ("proto2_reduce_3arg", _PROTO2_NDARRAY_REDUCE_3ARG),
    ("proto2_newobj", _PROTO2_NDARRAY_NEWOBJ),
    ("proto2_put_binget_reduce", _PROTO2_NDARRAY_PUT_BINGET_REDUCE),
    ("proto2_put_binget_newobj", _PROTO2_NDARRAY_PUT_BINGET_NEWOBJ),
    ("proto2_dup_reduce", _PROTO2_NDARRAY_DUP_REDUCE),
    ("proto2_obj", _PROTO2_NDARRAY_OBJ),
    ("proto2_inst", _PROTO2_NDARRAY_INST),
    ("proto4_stack_global_reduce", _PROTO4_NDARRAY_STACK_GLOBAL_REDUCE),
    ("proto4_stack_global_newobj", _PROTO4_NDARRAY_STACK_GLOBAL_NEWOBJ),
    ("proto4_stack_global_newobj_ex", _PROTO4_NDARRAY_STACK_GLOBAL_NEWOBJ_EX),
    ("proto4_memoize_binget_reduce", _PROTO4_NDARRAY_MEMOIZE_BINGET_REDUCE),
    ("proto4_memoize_binget_newobj", _PROTO4_NDARRAY_MEMOIZE_BINGET_NEWOBJ),
    ("proto4_global_memoize_binget_newobj", _PROTO4_GLOBAL_MEMOIZE_BINGET_NEWOBJ),
]


@pytest.mark.parametrize(("name", "payload"), _FORGED_NDARRAY_PAYLOADS, ids=[p[0] for p in _FORGED_NDARRAY_PAYLOADS])
@pytest.mark.parametrize("container", ["zip", "legacy"])
def test_safe_load_rejects_direct_ndarray_opcodes(
    tmp_path: Path, name: str, payload: bytes, container: str
) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    ckpt_path = tmp_path / f"{container}_{name}.pth"
    if container == "zip":
        _write_zip_checkpoint(ckpt_path, payload)
    else:
        _write_legacy_checkpoint_with_stream3(ckpt_path, payload)

    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_safe_load_rejects_legacy_appended_zip_polyglot(tmp_path: Path) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    ckpt_path = tmp_path / "polyglot.pth"
    _write_legacy_checkpoint_with_stream3(ckpt_path, _PROTO2_NDARRAY_REDUCE_2ARG)

    benign_zip = io.BytesIO()
    with zipfile.ZipFile(benign_zip, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"ok": 1}, protocol=2))
    with open(ckpt_path, "ab") as fh:
        fh.write(benign_zip.getvalue())

    assert zipfile.is_zipfile(ckpt_path)
    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)
    assert set(torch.serialization.get_safe_globals()) == before_globals


@pytest.mark.parametrize(
    "bad_obj",
    [
        np.dtype("U4"),
        np.dtype("S4"),
        np.dtype("V4"),
        np.dtype("M8[ns]"),
        np.dtype([("a", "i4"), ("b", "f4")]),
        np.array(["abcd"], dtype="U4"),
        np.array([b"abcd"], dtype="S4"),
        np.array([b"\x01\x02\x03\x04"], dtype="V4"),
        np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f4")]),
    ],
)
def test_safe_load_rejects_non_numeric_numpy_dtypes_and_arrays(tmp_path: Path, bad_obj: Any) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    ckpt_path = tmp_path / "non_numeric_dtype.pth"
    torch.save({"bad": bad_obj}, ckpt_path)

    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_safe_load_rejects_ndarray_subclass_payload(tmp_path: Path) -> None:
    before_globals = set(torch.serialization.get_safe_globals())
    sub = np.array([1.0, 2.0], dtype=np.float32).view(_UnsafeArraySubclass)
    ckpt_path = tmp_path / "subclass.pth"
    torch.save({"sub": sub}, ckpt_path)

    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(ckpt_path)
    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._safe_numpy_reconstruct(_UnsafeArraySubclass, (0,), b"b")
    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._validate_loaded_object({"sub": sub})
    assert set(torch.serialization.get_safe_globals()) == before_globals


def test_safe_load_legacy_nonzip_numpy_metadata_roundtrip(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "legacy_meta.pth"
    payload = {
        "network_weights": {"w": torch.randn(4, 4, dtype=torch.float32)},
        "scalar": np.float32(1.25),
        "dtype": np.dtype("float32"),
        "array": np.array([1.0, 2.0, 3.0], dtype=np.float32),
    }
    torch.save(payload, ckpt_path, _use_new_zipfile_serialization=False)

    loaded = load_nnunet_model._load_torch_checkpoint(ckpt_path)
    assert torch.equal(loaded["network_weights"]["w"], payload["network_weights"]["w"])
    assert loaded["scalar"] == payload["scalar"]
    assert loaded["dtype"] == payload["dtype"]
    assert np.array_equal(loaded["array"], payload["array"])


def test_numpy_wrappers_validate_arguments() -> None:
    assert load_nnunet_model._safe_numpy_dtype("f4", False, True) == np.dtype("float32")
    assert load_nnunet_model._safe_numpy_dtype(b">i8") == np.dtype(">i8")
    assert load_nnunet_model._safe_numpy_scalar(np.dtype("f4"), b"\x00\x00\x80?") == np.float32(1.0)
    assert load_nnunet_model._safe_numpy_scalar(np.dtype("f4"), bytearray(b"\x00\x00\x80?")) == np.float32(1.0)
    assert load_nnunet_model._safe_numpy_scalar(np.dtype("f4")) == np.float32(0.0)
    assert load_nnunet_model._safe_numpy_reconstruct(np.ndarray, (0,), b"b").dtype == np.dtype("int8")

    for bad_call in (
        lambda: load_nnunet_model._safe_numpy_dtype(),
        lambda: load_nnunet_model._safe_numpy_dtype("f4", False, True, "extra"),
        lambda: load_nnunet_model._safe_numpy_dtype("f4", metadata={"a": 1}),
        lambda: load_nnunet_model._safe_numpy_dtype([("a", "i4")]),
        lambda: load_nnunet_model._safe_numpy_dtype("(2,)f4"),
        lambda: load_nnunet_model._safe_numpy_dtype("O"),
        lambda: load_nnunet_model._safe_numpy_dtype("U4"),
        lambda: load_nnunet_model._safe_numpy_dtype("S4"),
        lambda: load_nnunet_model._safe_numpy_dtype("V4"),
        lambda: load_nnunet_model._safe_numpy_scalar(np.dtype("O"), b"01234567"),
        lambda: load_nnunet_model._safe_numpy_scalar(np.dtype("U4"), b"abcd"),
        lambda: load_nnunet_model._safe_numpy_scalar(np.dtype("f4"), "bad"),
        lambda: load_nnunet_model._safe_numpy_reconstruct(_UnsafeArraySubclass, (0,), b"b"),
        lambda: load_nnunet_model._safe_numpy_reconstruct(np.ndarray, (-1,), b"b"),
        lambda: load_nnunet_model._safe_numpy_reconstruct(np.ndarray, (True,), b"b"),
        lambda: load_nnunet_model._safe_numpy_reconstruct(np.ndarray, (0,), np.dtype("O")),
        lambda: load_nnunet_model._safe_numpy_reconstruct(np.ndarray, (0,), np.dtype("S4")),
    ):
        with pytest.raises(pickle.UnpicklingError):
            bad_call()


def test_safe_load_rejects_escaped_stack_global_and_duplicate_zip_member(tmp_path: Path) -> None:
    escaped = b"\x80\x04\x8c\x05numpyV\\u006edarray\n\x93K\x01\x85\x8c\x01OC\x0801234567\x87R."
    assert b"ndarray" not in escaped
    escaped_path = _write_zip_checkpoint(tmp_path / "escaped_stack_global.pth", escaped)
    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(escaped_path)

    dup_path = tmp_path / "duplicate_member.pth"
    with zipfile.ZipFile(dup_path, "w") as zf:
        zf.writestr("archive/data.pkl", _PROTO2_NDARRAY_REDUCE_2ARG)
        zf.writestr("archive/data.pkl", pickle.dumps({"ok": 1}, protocol=2))
        zf.writestr("archive/version", b"3\n")
    with pytest.raises(pickle.UnpicklingError):
        load_nnunet_model._load_torch_checkpoint(dup_path)
