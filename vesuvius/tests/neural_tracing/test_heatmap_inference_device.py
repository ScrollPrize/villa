"""The heatmap tracer (trace_service's Inference) on the accelerator accelerate picks: CUDA, an Apple GPU (MPS)
or the CPU. A tiny model stands in for the checkpoint and an in-memory array for the volume."""
import warnings

import numpy as np
import pytest
import torch

import vesuvius.neural_tracing.infer as infer
from accelerate.state import AcceleratorState

MPS = torch.backends.mps.is_available()


@pytest.fixture(autouse=True)
def _fresh_accelerator_state():
    # accelerate keeps one device and precision per process; each test picks its own.
    AcceleratorState._reset_state(reset_partial_state=True)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)


class _Volume(dict):
    voxel_size = 7.91


class _Net(torch.nn.Module):
    """Confident u and v blobs at fixed places in the crop."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(5, 2, 3, padding=1)

    def forward(self, x):
        logits = self.conv(x) * 0 - 8
        logits[:, 0, 14:19, 14:19, 14:19] = 8  # 125 voxels centred at (16, 16, 16)
        logits[:, 1, 3:6, 20:24, 9:12] = 8  # 36 voxels centred at (4, 21.5, 10)
        return {"uv_heatmaps": logits}


def _inference(monkeypatch, mixed_precision="no"):
    volume = np.random.default_rng(0).integers(0, 255, (96, 96, 96), dtype=np.uint8)
    monkeypatch.setattr(infer, "open_group", lambda path: _Volume({"0": volume}))
    config = dict(mixed_precision=mixed_precision, crop_size=32, step_count=1, use_crop_cache=False)
    return infer.Inference(_Net(), config, "volume.zarr", 0)


def _trace(inference):
    with torch.inference_mode():
        heatmaps, min_corners = inference.get_heatmaps_at(
            [torch.tensor([48.0, 48.0, 48.0])], [None], [torch.tensor([50.0, 47.0, 46.0])], [None])
        u = inference.get_blob_coordinates(heatmaps[0][0, 0], min_corners[0])
        v = inference.get_blob_coordinates(heatmaps[0][1, 0], min_corners[0])
    return heatmaps[0], u, v


def _assert_blobs(u, v):
    torch.testing.assert_close(u, torch.tensor([[48.0, 48.0, 48.0]]))
    torch.testing.assert_close(v, torch.tensor([[36.0, 53.5, 42.0]]))


@pytest.mark.parametrize("mixed_precision", ["no", "bf16", "fp16"])
def test_trace_on_default_accelerator(monkeypatch, mixed_precision):
    if mixed_precision != "no" and not (MPS or torch.cuda.is_available()):
        pytest.skip("accelerate mixed precision needs a GPU")
    inference = _inference(monkeypatch, mixed_precision)
    heatmaps, u, v = _trace(inference)
    assert heatmaps.device.type == inference.device.type
    assert heatmaps.shape == (2, 1, 32, 32, 32)
    _assert_blobs(u, v)


def test_trace_on_cpu(monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    inference = _inference(monkeypatch)
    assert inference.device.type == "cpu"
    heatmaps, u, v = _trace(inference)
    assert heatmaps.device.type == "cpu"
    _assert_blobs(u, v)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the non-CUDA path")
def test_no_cuda_autocast_warning_without_cuda(monkeypatch):
    inference = _inference(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _trace(inference)
    assert not [w for w in caught if "CUDA is not available" in str(w.message)]


@pytest.mark.skipif(not MPS, reason="needs an Apple GPU")
def test_blob_coordinates_of_mps_heatmap_match_cpu():
    heatmap = torch.zeros(8, 8, 8)
    heatmap[2:4, 3:5, 4:6] = 1  # one 8-voxel blob centred at (2.5, 3.5, 4.5)
    heatmap[6, 6, 6] = 1  # a 1-voxel blob, below min_size
    corner = torch.tensor([10, 20, 30])
    cpu = infer.Inference.get_blob_coordinates(None, heatmap, corner, min_size=8)
    mps = infer.Inference.get_blob_coordinates(None, heatmap.to("mps"), corner, min_size=8)
    torch.testing.assert_close(mps, cpu)
    torch.testing.assert_close(mps, torch.tensor([[12.5, 23.5, 34.5]]))
    empty = infer.Inference.get_blob_coordinates(None, torch.zeros(4, 4, 4, device="mps"), corner)
    assert empty.shape == (0, 3)
