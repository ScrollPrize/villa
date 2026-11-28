"""Checkpoint, runtime, and root-I/O boundary tests."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch._dynamo.exc import BackendCompilerFailed
from vc_reader.reader import create_group

from vesuvius.ink_detection.models.checkpoint import (
    config_from_checkpoint,
    select_inference_weights,
)
from vesuvius.ink_detection.inference.inference_runtime import (
    checkpoint_amp_dtype,
    maybe_compile_model,
    parse_gpu_ids,
    prepare_model_for_inference,
)
from vesuvius.ink_detection.inference.infer import load_flat_inference_state
from vesuvius.ink_detection.volume_io import (
    open_volume,
    open_volume_root,
    select_volume_level,
)
from vesuvius.models.utilities.get_accelerator import get_accelerator

def test_inference_import_does_not_add_runtime_side_effects():
    source = """
import multiprocessing as mp
import os
import sys
import vesuvius
os.environ.pop('OPENCV_IO_MAX_IMAGE_PIXELS', None)
before = mp.get_start_method(allow_none=True)
import vesuvius.ink_detection.inference.infer
assert os.environ.get('OPENCV_IO_MAX_IMAGE_PIXELS') is None
assert mp.get_start_method(allow_none=True) == before
"""
    environment = os.environ.copy()
    source_root = Path(__file__).parents[2] / "src"
    environment["PYTHONPATH"] = str(source_root)
    subprocess.run(
        [sys.executable, "-c", source],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_state_alias_precedence_and_root_tensor_acceptance():
    states = {
        name: {"weight": torch.tensor([float(index)])}
        for index, name in enumerate(
            ("ema_model", "state_dict", "model_state_dict", "model"), start=1
        )
    }
    selected, state = select_inference_weights(states)
    assert selected == "ema_model"
    assert state is states["ema_model"]

    for expected in ("state_dict", "model_state_dict", "model"):
        payload = {
            key: value
            for key, value in states.items()
            if key in ("state_dict", "model_state_dict", "model")
            and tuple(("state_dict", "model_state_dict", "model")).index(key)
            >= tuple(("state_dict", "model_state_dict", "model")).index(expected)
        }
        assert select_inference_weights(payload)[0] == expected

    root = {"weight": torch.tensor([17.0]), "bias": torch.tensor([-3.0])}
    assert select_inference_weights(root) == ("<root>", root)
    with pytest.raises(KeyError, match="config"):
        config_from_checkpoint(root)
    with pytest.raises(ValueError, match="empty"):
        select_inference_weights({})
    with pytest.raises(ValueError, match="model state 'state_dict' is empty"):
        select_inference_weights({"state_dict": {}})
    with pytest.raises(ValueError, match="supported model state"):
        select_inference_weights({"step": 7})


def test_flat_inference_state_loading_is_nonstrict_and_ddp_compatible():
    model = nn.Linear(2, 1)
    partial = {"module.weight": torch.ones_like(model.weight)}

    incompatibility = load_flat_inference_state(model, partial)

    assert incompatibility.missing_keys == ["bias"]
    assert incompatibility.unexpected_keys == []
    torch.testing.assert_close(model.weight, torch.ones_like(model.weight))


def test_runtime_gpu_and_amp_boundaries():
    assert parse_gpu_ids(None) == ()
    assert parse_gpu_ids(" 2,0 ") == (2, 0)
    for malformed in ("0,", "-1", "a", "1,1"):
        with pytest.raises(ValueError):
            parse_gpu_ids(malformed)
    assert checkpoint_amp_dtype({"config": {"mixed_precision": "fp16"}}) is torch.float16
    assert checkpoint_amp_dtype({"config": {"mixed_precision": "bfloat16"}}) is torch.bfloat16
    assert checkpoint_amp_dtype({"config": {"mixed_precision": "no"}}) is None


def test_compile_fallback_returns_eager_model_when_compiler_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch, "compile", None)

    source = nn.Linear(1, 1)
    prepared, device = prepare_model_for_inference(
        source,
        gpu_ids=(),
        compile_model=True,
        compile_mode="default",
    )

    assert prepared is source
    # Without --gpus the device is get_accelerator()'s (cuda, else mps, else cpu), and the model is on it.
    assert device == get_accelerator()
    assert next(prepared.parameters()).device.type == device.type


class _BackendThatFailsWhenItRuns(nn.Module):
    """What torch.compile returns when the backend cannot build: it raises on call."""

    def __init__(self, message: str = "Cannot find a working triton installation") -> None:
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        raise BackendCompilerFailed(
            lambda graph, inputs: None,
            RuntimeError("Cannot find a working triton installation"),
            first_useful_frame=None,
        )


def test_device_cpu_is_honoured_even_when_an_accelerator_exists(monkeypatch):
    from vesuvius.ink_detection.inference import inference_runtime

    def accelerator_must_not_be_asked():
        raise AssertionError("--device cpu must not ask get_accelerator()")

    monkeypatch.setattr(inference_runtime, "get_accelerator", accelerator_must_not_be_asked)

    _, device = prepare_model_for_inference(
        nn.Linear(1, 1),
        gpu_ids=(),
        compile_model=False,
        compile_mode="default",
        device_type="cpu",
    )

    assert device == torch.device("cpu")


def test_device_rejects_unavailable_backends_and_conflicting_requests(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def prepare(**kwargs):
        return prepare_model_for_inference(
            nn.Linear(1, 1), compile_model=False, compile_mode="default", **kwargs
        )

    with pytest.raises(ValueError, match="MPS is unavailable"):
        prepare(gpu_ids=(), device_type="mps")
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        prepare(gpu_ids=(), device_type="cuda")
    with pytest.raises(ValueError, match="cannot be combined with --device cpu"):
        prepare(gpu_ids=(0,), device_type="cpu")
    with pytest.raises(ValueError, match="--device must be one of"):
        prepare(gpu_ids=(), device_type="tpu")


def test_compile_falls_back_when_the_backend_fails_on_the_first_forward(monkeypatch, caplog):
    """torch.compile returns lazily, so a broken backend raises at the first call."""

    eager = nn.Linear(3, 2).eval()
    broken = _BackendThatFailsWhenItRuns()
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: broken)

    compiled, enabled = maybe_compile_model(eager, enabled=True, mode="default")
    assert enabled is True
    assert compiled is not eager

    batch = torch.randn(4, 3)
    with caplog.at_level("WARNING"):
        first = compiled(batch)
    second = compiled(batch)

    expected = eager(batch)
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    assert broken.calls == 1, "the failed backend must not be retried on every forward"
    assert "continuing eagerly" in caplog.text


def test_compile_keeps_using_a_backend_that_works(monkeypatch, caplog):
    eager = nn.Linear(3, 2).eval()
    calls = []

    class _Working(nn.Module):
        def forward(self, *args, **kwargs):
            calls.append(1)
            return eager(*args, **kwargs)

    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: _Working())

    compiled, enabled = maybe_compile_model(eager, enabled=True, mode="default")
    batch = torch.randn(4, 3)
    with caplog.at_level("WARNING"):
        for _ in range(3):
            torch.testing.assert_close(compiled(batch), eager(batch))

    assert enabled is True
    assert len(calls) == 3, "every forward should go to the compiled module"
    assert caplog.text == ""


def test_compile_wrapper_keeps_module_behaviour(monkeypatch):
    """The eager module is the registered child, so .eval() and .to() still reach it."""

    eager = nn.Linear(3, 2)
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: _BackendThatFailsWhenItRuns())

    compiled, _ = maybe_compile_model(eager, enabled=True, mode="default")
    compiled.eval()

    assert eager.training is False
    assert compiled.model is eager
    assert list(compiled.parameters()) == list(eager.parameters())


def test_root_volume_view_and_level_selection_share_one_open(tmp_path):
    root_path = tmp_path / "pyramid.zarr"
    root = create_group(root_path)
    root.create_array("0", shape=(3, 4, 5), chunks=(3, 4, 5), dtype="u1")
    root.create_array("3", shape=(1, 1, 1), chunks=(1, 1, 1), dtype="u1")

    opened = open_volume_root(root_path)

    assert tuple(select_volume_level(opened, "0", source=str(root_path)).shape) == (3, 4, 5)
    assert tuple(select_volume_level(opened, "3", source=str(root_path)).shape) == (1, 1, 1)
    assert tuple(open_volume(root_path, 0).shape) == (3, 4, 5)


class _StaysOnHost(nn.Module):
    """One convolution in a module that ignores ``to()``, so every device branch runs on any CI host."""

    def __init__(self, conv: nn.Module) -> None:
        super().__init__()
        self.conv = conv

    def to(self, *args, **kwargs):
        return self

    def forward(self, x):
        return self.conv(x)


def _prepare_on(monkeypatch, conv, device_type, *, native_conv3d=None, compile_model=True):
    if native_conv3d is None:
        monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    else:
        monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", native_conv3d)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    compiled = []

    def record_compile(model, **kwargs):
        compiled.append(model)
        return model

    monkeypatch.setattr(torch, "compile", record_compile)
    model = _StaysOnHost(conv)
    prepared, device = prepare_model_for_inference(
        model,
        gpu_ids=(),
        compile_model=compile_model,
        compile_mode="default",
        device_type=device_type,
    )
    assert device.type == device_type
    return model, prepared, compiled


@pytest.mark.parametrize("compile_model", [True, False])
def test_mps_inference_runs_3d_convs_through_2d_kernels_uncompiled(monkeypatch, compile_model):
    from vesuvius.models.utilities.mps_conv3d import MPSConv3d

    model, prepared, compiled = _prepare_on(
        monkeypatch, nn.Conv3d(1, 2, 3, padding=1), "mps", compile_model=compile_model
    )

    assert type(model.conv) is MPSConv3d
    assert prepared is model
    assert compiled == []


@pytest.mark.parametrize(
    "device_type, conv_type, native_conv3d",
    [
        ("cpu", nn.Conv3d, None),
        ("cuda", nn.Conv3d, None),
        ("mps", nn.Conv3d, "1"),
        ("mps", nn.Conv2d, None),
    ],
    ids=["cpu", "cuda", "mps-native-conv3d", "mps-without-conv3d"],
)
def test_inference_keeps_native_convs_and_compile_otherwise(
    monkeypatch, device_type, conv_type, native_conv3d
):
    model, prepared, compiled = _prepare_on(
        monkeypatch, conv_type(1, 2, 3, padding=1), device_type, native_conv3d=native_conv3d
    )

    assert type(model.conv) is conv_type
    assert compiled == [model]
    assert prepared.model is model
