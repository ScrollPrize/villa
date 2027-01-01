"""--device directml: CLI contract, platform checks, and parity with the torch forward."""
import sys

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference import inference_runtime
from vesuvius.ink_detection.inference.infer import parse_args
from vesuvius.ink_detection.inference.inference_runtime import (
    DEVICE_CHOICES,
    DirectMLModel,
    prepare_model_for_inference,
)


def _prepare(model, gpu_ids=()):
    return prepare_model_for_inference(
        model,
        gpu_ids=gpu_ids,
        compile_model=True,
        compile_mode="default",
        device_type="directml",
    )


def test_directml_is_a_flat_inference_device_only():
    args = parse_args(["in.zarr", "model.pth", "out.tif", "--device", "directml"])
    assert args.device == "directml"
    assert "directml" not in DEVICE_CHOICES


def test_directml_is_refused_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ValueError, match="needs Windows"):
        _prepare(nn.Identity())


def test_directml_takes_one_adapter(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="one adapter"):
        _prepare(nn.Identity(), gpu_ids=(0, 1))


def test_directml_wraps_each_ensemble_member(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider"])

    class Ensemble(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList([nn.Identity(), nn.Identity()])

    single, device = _prepare(nn.Identity(), gpu_ids=(1,))
    assert isinstance(single, DirectMLModel) and device.type == "cpu"
    assert single.providers == [("DmlExecutionProvider", {"device_id": "1"})]
    ensemble, _ = _prepare(Ensemble())
    assert all(isinstance(member, DirectMLModel) for member in ensemble.members)


def test_onnx_runtime_forward_matches_torch():
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    eager = nn.Sequential(
        nn.Conv3d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv3d(4, 1, 3, padding=1)
    ).eval()
    # The CPU provider runs the same exported graph on any platform.
    model = DirectMLModel(eager, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        for batch_size in (2, 1, 3):
            batch = torch.randn(batch_size, 1, 5, 16, 16)
            torch.testing.assert_close(model(batch), eager(batch), rtol=1e-4, atol=1e-5)
        with pytest.raises(ValueError, match="one patch shape"):
            model(torch.randn(1, 1, 5, 8, 8))
