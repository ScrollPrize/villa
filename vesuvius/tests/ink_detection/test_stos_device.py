from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.stos import infer as stos_infer
from vesuvius.ink_detection.stos.model import default_device, stos, stos_config
from vesuvius.models.utilities.mps_conv3d import MPSConv3d, speed_up_3d_convs_on_mps


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    ((True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")),
)
def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert default_device() == torch.device(expected)


def _write_raw_zarr(root: Path, data_DHW: np.ndarray) -> None:
    level = root / "0"
    level.mkdir(parents=True)
    meta = {
        "zarr_format": 2,
        "shape": list(data_DHW.shape),
        "chunks": list(data_DHW.shape),
        "dtype": data_DHW.dtype.str,
        "compressor": None,
        "filters": None,
        "order": "C",
        "fill_value": 0,
        "dimension_separator": "/",
    }
    (level / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    chunk = level / "0" / "0" / "0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(np.ascontiguousarray(data_DHW).tobytes())


def _write_checkpoint(path: Path) -> None:
    torch.manual_seed(5)
    config = stos_config(
        widths=(4, 4, 8, 8, 8, 8),
        blocks=(1, 1, 1, 1, 1, 1),
        field_width=8,
        ink_head="linear",
        view_side=64,
    )
    torch.save({"settings": asdict(config), "teacher": stos(config).state_dict()}, path)


def _run_infer(tmp_path: Path, monkeypatch, name: str, *device_args: str) -> tuple[np.ndarray, list]:
    swaps: list = []
    def recording_swap(model, device):
        count = speed_up_3d_convs_on_mps(model, device)
        swaps.append((torch.device(device).type, count, any(isinstance(m, MPSConv3d) for m in model.modules())))
        return count

    monkeypatch.setattr(stos_infer, "speed_up_3d_convs_on_mps", recording_swap)
    out = tmp_path / f"{name}.npz"
    stos_infer.main([
        "--checkpoint", str(tmp_path / "ckpt.pt"),
        "--volume", str(tmp_path / "vol.zarr"),
        "--out", str(out),
        "--bbox", "0", "0", "0", "64", "64", "64",
        "--batch-size", "2",
        "--step", "32",
        "--precision", "float32",
        *device_args,
    ])
    with np.load(out) as z:
        return z["prob_DHW"], swaps


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_infer_cli_defaults_to_mps_with_2d_convs_and_matches_cpu(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("VESUVIUS_MPS_NATIVE_CONV3D", raising=False)
    _write_checkpoint(tmp_path / "ckpt.pt")
    data = np.random.default_rng(3).integers(40, 220, size=(64, 64, 64), dtype=np.uint8)
    _write_raw_zarr(tmp_path / "vol.zarr", data)

    expected, cpu_swaps = _run_infer(tmp_path, monkeypatch, "cpu", "--device", "cpu")
    actual, mps_swaps = _run_infer(tmp_path, monkeypatch, "auto")

    assert cpu_swaps == [("cpu", 0, False)]
    assert len(mps_swaps) == 1
    device_type, count, has_mps_conv = mps_swaps[0]
    assert device_type == "mps" and count > 0 and has_mps_conv
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=5e-4, atol=5e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_infer_cli_keeps_native_convs_when_asked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VESUVIUS_MPS_NATIVE_CONV3D", "1")
    _write_checkpoint(tmp_path / "ckpt.pt")
    data = np.random.default_rng(4).integers(40, 220, size=(64, 64, 64), dtype=np.uint8)
    _write_raw_zarr(tmp_path / "vol.zarr", data)
    _, swaps = _run_infer(tmp_path, monkeypatch, "native", "--device", "mps")
    assert swaps == [("mps", 0, False)]
