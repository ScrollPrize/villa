"""Dispatch and numerical checks for the optional Atlas CUDA convolutions."""
import copy
import os
from pathlib import Path
import shutil

import pytest
import torch
from torch import nn

from vesuvius.neural_tracing.winding_models.kernels import winograd


def test_winograd_fallback_and_deepcopy(monkeypatch):
    monkeypatch.setattr(winograd, "_kernels", lambda: pytest.fail("unexpected CUDA build"))
    conv = nn.Conv3d(32, 32, 3, padding=1, bias=False)
    x = torch.randn(1, 32, 4, 4, 4)
    expected = conv(x)
    winograd.patch_winograd(conv)
    winograd.patch_winograd(conv)
    torch.testing.assert_close(conv(input=x), expected)
    clone = copy.deepcopy(conv)
    assert list(clone.state_dict()) == ["weight"]
    clone.weight.detach().zero_()
    torch.testing.assert_close(clone(x), torch.zeros_like(expected))
    torch.testing.assert_close(conv(x), expected)
    for layer in (nn.Conv3d(32, 32, 3, padding=1),
                  nn.Conv3d(32, 32, 3, padding=1, stride=2, bias=False),
                  nn.Conv3d(32, 32, 3, padding=1, groups=2, bias=False),
                  nn.Conv3d(32, 32, 3, padding=1, bias=False, padding_mode="reflect")):
        winograd.patch_winograd(layer)
        assert not hasattr(layer, "_winograd_fallback")


def test_winograd_build_failure(monkeypatch):
    def unavailable(*args):
        raise OSError("nvcc unavailable")

    monkeypatch.setattr(winograd, "compile_cuda", unavailable)
    winograd._kernels.cache_clear()
    try:
        with pytest.warns(UserWarning, match="nvcc unavailable"):
            assert not winograd._available()
        assert not winograd._available()
    finally:
        winograd._kernels.cache_clear()


@pytest.mark.skipif(not winograd._SUPPORTED_PLATFORM or not torch.cuda.is_available()
                    or torch.cuda.get_device_capability() != (12, 0),
                    reason="Winograd requires SM120")
def test_winograd_gradients(monkeypatch):
    home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    if not (shutil.which(str(home / "bin/nvcc")) or shutil.which("nvcc")):
        pytest.skip("nvcc unavailable")
    torch.manual_seed(45)
    conv = nn.Conv3d(128, 128, 3, padding=2, dilation=2, bias=False, device="cuda")
    x = torch.randn(1, 128, 48, 48, 48, device="cuda", dtype=torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last_3d).requires_grad_()
    # Exercise the layout conversion in backward.
    g = torch.randn(x.shape, device=x.device, dtype=x.dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = conv(x)
    expected = torch.autograd.grad(ref, (x, conv.weight), g)
    winograd.patch_winograd(conv)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = conv(x)
        assert type(out.grad_fn).__name__ == "_WinogradConvBackward"
        with torch.no_grad():
            torch.testing.assert_close(conv(x), ref)
        assert "Winograd" not in type(conv(x[:, :, :-1]).grad_fn).__name__
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
            torch.testing.assert_close(conv(x), ref)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
            torch.testing.assert_close(conv(x), ref)
    actual = torch.autograd.grad(out, (x, conv.weight), g)
    for result, target in zip((out, *actual), (ref, *expected)):
        error = (result.float() - target.float()).norm() / target.float().norm()
        assert error < 0.012, error.item()
