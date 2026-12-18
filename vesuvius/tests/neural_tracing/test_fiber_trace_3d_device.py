from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.zarr_utils import create_v2_array
from vc_reader.reader import open_zarr
from vesuvius.models.utilities.mps_conv3d import MPSConv3d
from vesuvius.neural_tracing.fiber_trace_3d import infer as fiber_infer_module
from vesuvius.neural_tracing.fiber_trace_3d.infer import (
    _resolve_auto_inference_devices,
    _resolve_inference_precision,
)
from vesuvius.neural_tracing.fiber_trace_3d.inference_adapter import FiberTrace3DPredictAdapter

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires Apple GPU (MPS)"
)

_SMALL_MODEL = {"unet_base_channels": 4, "unet_depth": 3, "output_stride": 1}


def _host(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1 if cuda else 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize("device", [None, "auto"])
@pytest.mark.parametrize("precision", ["auto", "fp32"])
def test_auto_device_picks_mps_without_cuda(
    monkeypatch: pytest.MonkeyPatch, device: str | None, precision: str,
) -> None:
    _host(monkeypatch, cuda=False, mps=True)
    assert _resolve_auto_inference_devices(
        device=device, devices=None, inference_precision=precision,
    ) == (torch.device("mps"),)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_explicit_low_precision_keeps_cpu_on_mps_host(
    monkeypatch: pytest.MonkeyPatch, precision: str,
) -> None:
    _host(monkeypatch, cuda=False, mps=True)
    assert _resolve_auto_inference_devices(
        device=None, devices=None, inference_precision=precision,
    ) == (torch.device("cpu"),)


def test_cuda_and_explicit_devices_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, cuda=True, mps=True)
    assert _resolve_auto_inference_devices(
        device=None, devices=None, inference_precision="auto",
    ) == (torch.device("cuda:0"),)
    _host(monkeypatch, cuda=False, mps=True)
    assert _resolve_auto_inference_devices(
        device="cpu", devices=None, inference_precision="auto",
    ) == (torch.device("cpu"),)
    _host(monkeypatch, cuda=False, mps=False)
    assert _resolve_auto_inference_devices(
        device=None, devices=None, inference_precision="auto",
    ) == (torch.device("cpu"),)


def test_bf16_checkpoint_policy_runs_fp32_on_mps(tmp_path: Path) -> None:
    checkpoint = tmp_path / "snapshot.pt"
    torch.save({"config": {"training": {"mixed_precision": "bf16"}}}, checkpoint)
    assert _resolve_inference_precision(
        "auto", checkpoint=checkpoint, devices=(torch.device("mps"),)
    ) == ("off", "checkpoint-unsupported")


def test_resolved_fp32_survives_bf16_checkpoint_on_mps(tmp_path: Path) -> None:
    checkpoint = tmp_path / "snapshot.pt"
    torch.save({"config": {"training": {"mixed_precision": "bf16"}}}, checkpoint)
    adapter = FiberTrace3DPredictAdapter(
        {"training": {"mixed_precision": "off"}}, checkpoint=checkpoint, product_prefix="fiber",
    )
    assert adapter.config["training"]["mixed_precision"] == "off"


def test_load_model_leaves_cpu_convs_native() -> None:
    adapter = FiberTrace3DPredictAdapter(
        {"patch_shape_zyx": [32, 32, 32], "model_3d": _SMALL_MODEL}, product_prefix="fiber",
    )
    model = adapter.load_model(device=torch.device("cpu"))
    assert not any(isinstance(m, MPSConv3d) for m in model.modules())


@requires_mps
def test_load_model_on_mps_swaps_convs_and_matches_cpu() -> None:
    config = {"patch_shape_zyx": [32, 32, 32], "model_3d": _SMALL_MODEL}
    torch.manual_seed(0)
    cpu = FiberTrace3DPredictAdapter(config, product_prefix="fiber").load_model(
        device=torch.device("cpu"))
    torch.manual_seed(0)
    mps = FiberTrace3DPredictAdapter(config, product_prefix="fiber").load_model(
        device=torch.device("mps"))
    assert any(isinstance(m, MPSConv3d) for m in mps.modules())
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        expected = cpu(x)
        actual = mps(x.to("mps")).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def _presence(output: Path) -> np.ndarray:
    group = next(g for g in json.loads((output / ".zattrs").read_text())["lasagna"]["groups"].values()
                 if "presence" in g["channels"])
    return np.asarray(open_zarr(output / group["zarr"])[:])[group["channels"].index("presence")]


@requires_mps
def test_cli_without_device_runs_on_mps_and_matches_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end on a 96^3 volume with a real (small, seeded) Fiber model and a bf16 checkpoint policy."""
    rng = np.random.default_rng(0)
    input_path = tmp_path / "input.zarr"
    create_v2_array(input_path, shape=(96, 96, 96), chunks=(32, 32, 32), dtype=np.uint8)[:] = (
        rng.integers(0, 255, size=(96, 96, 96), dtype=np.uint8))
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": {
        "patch_shape_zyx": [64, 64, 64],
        "image_normalization": "zscore",
        "model_3d": _SMALL_MODEL,
        "training": {"mixed_precision": "bf16"},
    }}, checkpoint)
    monkeypatch.setattr(
        "vesuvius.neural_tracing.fiber_trace_3d.train._load_snapshot",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    loaded_on: list[str] = []
    load_model = FiberTrace3DPredictAdapter.load_model

    def record(self, *, device):
        loaded_on.append(torch.device(device).type)
        return load_model(self, device=device)

    monkeypatch.setattr(FiberTrace3DPredictAdapter, "load_model", record)

    def run(output: Path, *extra: str) -> np.ndarray:
        torch.manual_seed(0)
        assert fiber_infer_module.main([
            "--input", str(input_path), "--output", str(output), "--output-format", "compact",
            "--checkpoint", str(checkpoint), "--base-ref", str(input_path), "--base-scale", "0",
            "--levels", "1", "--flush-workers", "0", "--accumulator-workers", "0",
            "--inference-precision", "fp32", *extra,
        ]) == 0
        return _presence(output)

    on_cpu = run(tmp_path / "cpu", "--device", "cpu")
    auto = run(tmp_path / "auto")
    assert loaded_on == ["cpu", "mps"]
    assert auto.shape == on_cpu.shape == (96, 96, 96)
    assert int(np.abs(auto.astype(np.int32) - on_cpu.astype(np.int32)).max()) <= 1
