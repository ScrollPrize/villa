"""atlas-mini-h predict(): float32 off CUDA without the autocast warning, MPS 2D-kernel convolutions."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest
import torch

pytest.importorskip("dinovol_2")

from vesuvius.models.utilities.mps_conv3d import MPSConv3d, MPSConvTranspose3d
from vesuvius.neural_tracing.winding_models.atlas_winding import atlas_mini_h as amh


@pytest.fixture
def small_model(monkeypatch):
    """Random-init atlas-mini-h with two backbone blocks (the decoder and the conv embedding are the real ones)."""
    monkeypatch.setattr(amh, "BACKBONE", dict(amh.BACKBONE, depth=2))
    torch.manual_seed(0)
    return amh.AtlasMiniH(load_base_backbone=False).eval()


def _ct(side: int = 24) -> np.ndarray:
    return (np.random.default_rng(0).random((side, side, side)) * 255).astype(np.uint8)


def _swapped(model) -> int:
    return sum(type(m) in (MPSConv3d, MPSConvTranspose3d) for m in model.modules())


def test_predict_off_cuda_runs_float32_without_autocast_warning(small_model):
    ct = _ct(20)  # not a multiple of 8: predict pads and crops back
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        band, normal = amh.predict(small_model, ct)
    assert not [w for w in caught if "autocast" in str(w.message).lower()]
    assert band.shape == ct.shape and normal.shape == (3, *ct.shape)
    assert band.dtype == np.float32 and normal.dtype == np.float32
    assert np.isfinite(band).all() and ((band >= 0) & (band <= 1)).all()
    np.testing.assert_allclose(np.linalg.norm(normal, axis=0), 1.0, atol=1e-4)
    assert _swapped(small_model) == 0  # CPU keeps PyTorch's modules


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_predict_on_mps_uses_2d_kernels_and_matches_cpu(small_model):
    ct = _ct(24)
    reference = copy.deepcopy(small_model)
    band_cpu, normal_cpu = amh.predict(reference, ct)
    model = small_model.to("mps")
    keys = list(model.state_dict())
    band, normal = amh.predict(model, ct)
    assert _swapped(model) > 0
    assert list(model.state_dict()) == keys
    np.testing.assert_allclose(band, band_cpu, atol=1e-4)
    # normals are unit vectors; compare up to sign where the surface is confidently present
    dot = np.abs((normal * normal_cpu).sum(0))
    assert float(np.median(dot)) > 0.9999
    band2, _ = amh.predict(model, ct)  # a second call keeps the swapped modules and the result
    np.testing.assert_array_equal(band2, band)
