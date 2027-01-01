"""Offline tests for safe, memory-mapped checkpoint loading in optimized_inference."""

from __future__ import annotations

import argparse
import ast
import collections
import importlib
import io
import os
import pathlib
import pickle
import pickletools
import sys
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import checkpoint_io  # noqa: E402
from checkpoint_io import load_torch_checkpoint  # noqa: E402


class _ArraySubclass(np.ndarray):
    pass


class _ExploitPayload:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


class _NonOsCallablePayload:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (Path.write_text, (self.marker, "pwned"))


def _write_torch_zip_with_raw_pickle(path: Path, payload: bytes) -> None:
    """Create a minimal PyTorch zip checkpoint whose data.pkl is raw pickle bytes."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", payload)
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/byteorder", b"little")


def _write_torch_legacy_with_raw_pickle(path: Path, payload: bytes) -> None:
    """Create a PyTorch legacy non-zip checkpoint with stream 3 replaced by raw pickle bytes."""
    torch.save({"placeholder": torch.tensor([1.0])}, path, _use_new_zipfile_serialization=False)
    data = path.read_bytes()
    offsets: list[int] = []
    pos = 0
    for _ in range(4):
        buf = io.BytesIO(data[pos:])
        ops = list(pickletools.genops(buf))
        assert ops[-1][0].name == "STOP"
        offsets.append(pos)
        pos += ops[-1][2] + 1
    path.write_bytes(data[: offsets[3]] + payload + data[pos:])


def _build_raw_ndarray_object_bypass_pickle() -> bytes:
    """Craft a pickle that calls numpy.ndarray((1,), 'O') directly, bypassing numpy.dtype."""
    # PROTO 2, GLOBAL 'numpy ndarray', ((1,), 'O'), REDUCE, STOP
    return (
        b"\x80\x02"
        b"cnumpy\nndarray\n"
        b"K\x01\x85"
        b"X\x01\x00\x00\x00O"
        b"\x86"
        b"R."
    )


def _rewrite_numpy_core_to_legacy(payload: bytes) -> bytes:
    return payload.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")


def test_zip_checkpoint_matches_raw_state_dict_bit_identically(tmp_path: Path):
    torch.manual_seed(0)
    raw_state_dict = {
        "backbone.conv1.weight": torch.randn(4, 1, 3, 3, 3),
        "decoder.logit.bias": torch.randn(1),
        "step_count": torch.tensor(123, dtype=torch.int64),
    }
    ckpt_path = tmp_path / "model.ckpt"
    torch.save({"state_dict": raw_state_dict}, ckpt_path)

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert set(loaded["state_dict"].keys()) == set(raw_state_dict.keys())
    for key, expected in raw_state_dict.items():
        actual = loaded["state_dict"][key]
        assert torch.equal(actual, expected)
        if expected.is_floating_point():
            assert float((actual - expected).abs().max().item()) == 0.0


def test_legacy_non_zip_checkpoint_falls_back_to_mmap_false_with_weights_only(tmp_path: Path, monkeypatch):
    raw_state_dict = {"layer.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
    ckpt_path = tmp_path / "legacy.pt"
    torch.save({"state_dict": raw_state_dict}, ckpt_path, _use_new_zipfile_serialization=False)
    assert not zipfile.is_zipfile(ckpt_path)

    calls = []
    real_torch_load = torch.load

    def spy_load(*args, **kwargs):
        calls.append(dict(kwargs))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(checkpoint_io.torch, "load", spy_load)
    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)

    assert len(calls) == 2
    assert calls[0]["weights_only"] is True
    assert calls[0]["mmap"] is True
    assert calls[1]["weights_only"] is True
    assert calls[1]["mmap"] is False
    assert torch.equal(loaded["state_dict"]["layer.weight"], raw_state_dict["layer.weight"])


def test_namespace_path_and_numeric_numpy_hyperparams_supported(tmp_path: Path):
    payload = {
        "state_dict": {"w": torch.ones(2, 2)},
        "hyper_parameters": argparse.Namespace(
            enc="resnet3d-50",
            lr=np.float32(1e-4),
            epoch=np.int64(7),
            with_norm=np.bool_(True),
            ckpt_dir=pathlib.PurePosixPath("/data/ckpts"),
            local_path=pathlib.PosixPath("/tmp/model"),
            win_path=pathlib.PureWindowsPath("C:/data/ckpts"),
            rng_state=np.array([10, 20, 30], dtype=np.uint32),
            complex_buf=np.array([1 + 2j], dtype=np.complex64),
        ),
    }
    ckpt_path = tmp_path / "hparams.ckpt"
    torch.save(payload, ckpt_path)

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    hp = loaded["hyper_parameters"]
    assert isinstance(hp, argparse.Namespace)
    assert hp.enc == "resnet3d-50"
    assert isinstance(hp.lr, np.float32)
    assert hp.lr == np.float32(1e-4)
    assert hp.epoch == np.int64(7)
    assert bool(hp.with_norm) is True
    assert hp.ckpt_dir == pathlib.PurePosixPath("/data/ckpts")
    assert hp.local_path == pathlib.PosixPath("/tmp/model")
    assert hp.win_path == pathlib.PureWindowsPath("C:/data/ckpts")
    assert np.array_equal(hp.rng_state, np.array([10, 20, 30], dtype=np.uint32))
    assert np.array_equal(hp.complex_buf, np.array([1 + 2j], dtype=np.complex64))


def test_legacy_numpy_core_module_path_supported(tmp_path: Path):
    arr = np.array([1, 2, 3], dtype=np.uint32)
    raw = _rewrite_numpy_core_to_legacy(pickle.dumps({"rng": arr}, protocol=2))
    ckpt_path = tmp_path / "legacy_np.ckpt"
    _write_torch_zip_with_raw_pickle(ckpt_path, raw)

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert np.array_equal(loaded["rng"], arr)


@pytest.mark.parametrize(
    "bad_obj",
    [
        {"arr": np.array([{"k": 1}], dtype=object)},
        {"dt": np.dtype("O")},
        {"dt": np.dtype([("x", "O")])},
        {"dt": np.dtype("S4")},
        {"dt": np.dtype("U4")},
        {"dt": np.dtype("V4")},
        {"sub": np.array([1.0, 2.0], dtype=np.float32).view(_ArraySubclass)},
    ],
)
def test_disallowed_numpy_dtypes_and_subclasses_rejected(tmp_path: Path, bad_obj):
    ckpt_path = tmp_path / "bad_numpy.ckpt"
    torch.save(bad_obj, ckpt_path)
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)


def test_raw_ndarray_object_dtype_reduce_bypass_rejected(tmp_path: Path):
    ckpt_path = tmp_path / "bypass_obj.ckpt"
    _write_torch_zip_with_raw_pickle(ckpt_path, _build_raw_ndarray_object_bypass_pickle())
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)


@pytest.mark.parametrize("use_zip", [True, False])
@pytest.mark.parametrize("payload_cls", [_ExploitPayload, _NonOsCallablePayload])
def test_malicious_pickle_rce_rejected(tmp_path: Path, use_zip: bool, payload_cls):
    marker = tmp_path / "rce_marker"
    ckpt_path = tmp_path / ("evil_zip.ckpt" if use_zip else "evil_legacy.pt")
    torch.save(
        payload_cls(marker),
        ckpt_path,
        _use_new_zipfile_serialization=use_zip,
    )

    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert not marker.exists()


def test_env_override_cannot_disable_weights_only(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    marker = tmp_path / "env_rce_marker"
    ckpt_path = tmp_path / "evil_env.ckpt"
    torch.save(_ExploitPayload(marker), ckpt_path)

    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert not marker.exists()


def test_model_loaders_never_use_weights_only_false_or_raw_torch_load():
    for filename in (
        "model_resnet3d.py",
        "model_resnet3d_3d_decoder.py",
        "model_timesformer.py",
    ):
        source = (ROOT / filename).read_text()
        assert "weights_only=False" not in source
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                    and node.func.attr == "load"
                ), f"Direct torch.load call remained in {filename}"


def _import_model_timesformer_with_stubs(monkeypatch, *, supports_weights_only: bool):
    calls = []

    class FakeLightningModule:
        def __init__(self):
            self.hparams = types.SimpleNamespace(with_norm=False)
            self.loaded_state = None
            self.device = None
            self.eval_called = False

        def save_hyperparameters(self):
            self.hparams = types.SimpleNamespace(with_norm=False)

        def load_state_dict(self, state_dict, strict=False):
            self.loaded_state = (state_dict, strict)

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.eval_called = True
            return self

    if supports_weights_only:
        @classmethod
        def load_from_checkpoint(cls, checkpoint_path, map_location=None, strict=True, weights_only=None, **kwargs):
            calls.append(
                {
                    "checkpoint_path": checkpoint_path,
                    "map_location": map_location,
                    "strict": strict,
                    "weights_only": weights_only,
                    "kwargs": kwargs,
                }
            )
            return cls(num_frames=kwargs.get("num_frames", 26))
    else:
        @classmethod
        def load_from_checkpoint(cls, checkpoint_path, map_location=None, strict=True, **kwargs):
            calls.append(
                {
                    "checkpoint_path": checkpoint_path,
                    "map_location": map_location,
                    "strict": strict,
                    "kwargs": kwargs,
                }
            )
            raise AssertionError("load_from_checkpoint must not be called without weights_only support")

    FakeLightningModule.load_from_checkpoint = load_from_checkpoint

    fake_pl = types.ModuleType("pytorch_lightning")
    fake_pl.LightningModule = FakeLightningModule

    fake_ts = types.ModuleType("timesformer_pytorch")
    fake_ts.TimeSformer = lambda **kwargs: torch.nn.Identity()

    monkeypatch.setitem(sys.modules, "pytorch_lightning", fake_pl)
    monkeypatch.setitem(sys.modules, "timesformer_pytorch", fake_ts)
    sys.modules.pop("model_timesformer", None)
    mod = importlib.import_module("model_timesformer")
    return mod, calls


def test_model_timesformer_passes_weights_only_true_when_supported(tmp_path: Path, monkeypatch):
    mod, calls = _import_model_timesformer_with_stubs(monkeypatch, supports_weights_only=True)
    ckpt_path = tmp_path / "ts.ckpt"
    torch.save({"state_dict": {"a": torch.ones(1)}}, ckpt_path)

    wrapper = mod.load_model(str(ckpt_path), torch.device("cpu"), num_frames=16)
    assert len(calls) == 1
    assert calls[0]["weights_only"] is True
    assert calls[0]["map_location"] == "cpu"
    assert calls[0]["strict"] is False
    assert wrapper.model.eval_called is True


def test_model_timesformer_skips_legacy_pl_and_uses_safe_manual_loader(tmp_path: Path, monkeypatch):
    mod, calls = _import_model_timesformer_with_stubs(monkeypatch, supports_weights_only=False)
    ckpt_path = tmp_path / "ts.ckpt"
    state = {"backbone.bias": torch.tensor([1.0, 2.0])}
    torch.save({"state_dict": state}, ckpt_path)

    with patch.object(mod, "load_torch_checkpoint", wraps=load_torch_checkpoint) as spy:
        wrapper = mod.load_model(str(ckpt_path), torch.device("cpu"), num_frames=16)

    assert calls == []
    spy.assert_called_once_with(str(ckpt_path), map_location="cpu", mmap=True)
    assert torch.equal(wrapper.model.loaded_state[0]["backbone.bias"], state["backbone.bias"])
    assert wrapper.model.eval_called is True


def test_lightning_adamw_cosine_scheduler_and_defaultdict_supported(tmp_path: Path):
    param = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.AdamW([param], lr=3e-5)
    opt.state[param]["step"] = torch.tensor(10.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-6)
    ckpt_path = tmp_path / "pl20_ts.ckpt"
    torch.save(
        {
            "state_dict": {"backbone.weight": torch.tensor([1.0, 2.0, 3.0])},
            "lr_schedulers": [{"after_scheduler": sched}],
        },
        ckpt_path,
    )

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert torch.equal(loaded["state_dict"]["backbone.weight"], torch.tensor([1.0, 2.0, 3.0]))
    after = loaded["lr_schedulers"][0]["after_scheduler"]
    assert isinstance(after, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert isinstance(after.optimizer, torch.optim.AdamW)
    assert type(after.optimizer.state) is dict


@pytest.mark.parametrize(
    "bad_factory",
    [os.system, np.dtype, np.ndarray],
)
def test_defaultdict_disallowed_factory_rejected(tmp_path: Path, bad_factory):
    ckpt_path = tmp_path / "bad_dd.ckpt"
    torch.save({"dd": collections.defaultdict(bad_factory)}, ckpt_path)
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)


def test_nested_object_array_inside_optimizer_state_rejected(tmp_path: Path):
    # Bypass numpy.dtype by calling numpy.ndarray((1,), 'O') directly inside AdamW.state.
    raw = (
        b"\x80\x02"
        b"ctorch.optim.adamw\nAdamW\n"
        b")\x81"
        b"}"
        b"X\x05\x00\x00\x00state"
        b"}"
        b"K\x00"
        + _build_raw_ndarray_object_bypass_pickle()[2:-1]
        + b"s"
        b"X\x0c\x00\x00\x00param_groups"
        b"]"
        b"X\x08\x00\x00\x00defaults"
        b"}"
        b"sb."
    )
    ckpt_path = tmp_path / "opt_obj_bypass.ckpt"
    _write_torch_zip_with_raw_pickle(ckpt_path, raw)
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)


_DIRECT_NDARRAY_PAYLOADS = [
    (
        "proto2_reduce",
        b"\x80\x02cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00O"
        b"c_codecs\nencode\nX\x08\x00\x00\x0001234567X\x06\x00\x00\x00latin1\x86R\x87R.",
    ),
    (
        "proto2_newobj",
        b"\x80\x02cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00O"
        b"c_codecs\nencode\nX\x08\x00\x00\x0001234567X\x06\x00\x00\x00latin1\x86R\x87\x81.",
    ),
    (
        "proto2_put_binget_reduce",
        b"\x80\x02cnumpy\nndarray\np0\n0h\x00K\x01\x85X\x01\x00\x00\x00O"
        b"c_codecs\nencode\nX\x08\x00\x00\x0001234567X\x06\x00\x00\x00latin1\x86R\x87R.",
    ),
    (
        "proto2_put_binget_newobj",
        b"\x80\x02cnumpy\nndarray\np0\n0h\x00K\x01\x85X\x01\x00\x00\x00O"
        b"c_codecs\nencode\nX\x08\x00\x00\x0001234567X\x06\x00\x00\x00latin1\x86R\x87\x81.",
    ),
    (
        "proto2_obj",
        b"\x80\x02(cnumpy\nndarray\nK\x01\x85X\x01\x00\x00\x00O"
        b"c_codecs\nencode\nX\x08\x00\x00\x0001234567X\x06\x00\x00\x00latin1\x86Ro.",
    ),
    (
        "proto0_inst",
        b"((I1\ntS'O'\nS'01234567'\ninumpy\nndarray\n.",
    ),
    (
        "proto4_stack_global_reduce",
        b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87R.",
    ),
    (
        "proto4_stack_global_newobj",
        b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87\x81.",
    ),
    (
        "proto4_stack_global_newobj_ex",
        b"\x80\x04\x8c\x05numpy\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87}\x92.",
    ),
    (
        "proto4_memoize_binget_reduce",
        b"\x80\x04\x8c\x05numpy\x94\x8c\x07ndarray\x9400h\x00h\x01\x93\x940h\x02"
        b"K\x01\x85\x8c\x01OC\x0801234567\x87R.",
    ),
    (
        "proto4_memoize_binget_newobj",
        b"\x80\x04\x8c\x05numpy\x94\x8c\x07ndarray\x9400h\x00h\x01\x93\x940h\x02"
        b"K\x01\x85\x8c\x01OC\x0801234567\x87\x81.",
    ),
    (
        "proto4_memoize_binget_newobj_ex",
        b"\x80\x04\x8c\x05numpy\x94\x8c\x07ndarray\x9400h\x00h\x01\x93\x940h\x02"
        b"K\x01\x85\x8c\x01OC\x0801234567\x87}\x92.",
    ),
    (
        "proto4_unicode_escape_stack_global",
        b"\x80\x04Vnumpy\nVnd\\u0061rray\n\x93K\x01\x85\x8c\x01OC\x0801234567\x87R.",
    ),
    (
        "proto4_multiarray_ndarray_stack_global",
        b"\x80\x04\x8c\x16numpy._core.multiarray\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87R.",
    ),
    (
        "proto4_legacy_multiarray_ndarray_stack_global",
        b"\x80\x04\x8c\x15numpy.core.multiarray\x8c\x07ndarray\x93K\x01\x85\x8c\x01OC\x0801234567\x87R.",
    ),
]


@pytest.mark.parametrize("use_zip", [True, False])
@pytest.mark.parametrize("_name,payload", _DIRECT_NDARRAY_PAYLOADS, ids=[n for n, _ in _DIRECT_NDARRAY_PAYLOADS])
def test_direct_ndarray_construction_rejected_before_torch_load(
    tmp_path: Path, monkeypatch, use_zip: bool, _name: str, payload: bytes
):
    ckpt_path = tmp_path / ("direct_ndarray.ckpt" if use_zip else "direct_ndarray_legacy.pt")
    if use_zip:
        _write_torch_zip_with_raw_pickle(ckpt_path, payload)
    else:
        _write_torch_legacy_with_raw_pickle(ckpt_path, payload)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("torch.load must not execute for disallowed ndarray ops")

    monkeypatch.setattr(checkpoint_io.torch, "load", fail_if_called)
    with pytest.raises(pickle.UnpicklingError, match="Direct np.ndarray construction"):
        load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)


@pytest.mark.parametrize("use_zip", [True, False])
def test_valid_uint32_numpy_array_loads_in_zip_and_legacy(tmp_path: Path, use_zip: bool):
    expected = np.array([1, 2, 3], dtype=np.uint32)
    ckpt_path = tmp_path / ("valid_u32.ckpt" if use_zip else "valid_u32_legacy.pt")
    torch.save(
        {"arr": expected, "w": torch.tensor([1.0, 2.0])},
        ckpt_path,
        _use_new_zipfile_serialization=use_zip,
    )

    loaded = load_torch_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    assert np.array_equal(loaded["arr"], expected)
    assert loaded["arr"].dtype == np.uint32
    assert torch.equal(loaded["w"], torch.tensor([1.0, 2.0]))


def test_dockerfile_gpu_stage_copies_checkpoint_io():
    dockerfile_lines = (ROOT / "Dockerfile").read_text().splitlines()
    gpu_start = next(i for i, line in enumerate(dockerfile_lines) if line.startswith("FROM ") and " AS gpu" in line)
    cpu_start = next(i for i, line in enumerate(dockerfile_lines) if line.startswith("FROM ") and " AS cpu" in line)
    gpu_lines = dockerfile_lines[gpu_start:cpu_start]
    assert "COPY checkpoint_io.py /app" in gpu_lines
    assert gpu_lines.index("COPY checkpoint_io.py /app") < gpu_lines.index("COPY model_timesformer.py /app")
