"""torch.compile must be skipped where probing CUDA would kill the process."""
import sys

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference import inference_runtime
from vesuvius.ink_detection.inference.inference_runtime import maybe_compile_model


def _never_compile(model, **kwargs):
    raise AssertionError("torch.compile must not be called")


@pytest.mark.parametrize(
    "platform, cuda_build, cuda_available, expect_skip",
    [
        ("win32", "13.0", False, True),   # CUDA wheel, no NVIDIA driver: the crash
        ("win32", None, False, False),    # CPU wheel
        ("win32", "13.0", True, False),   # working NVIDIA GPU, model kept on the CPU
        ("linux", "13.0", False, False),  # raises a RuntimeError there, which Inductor handles
    ],
)
def test_compile_skipped_only_for_cuda_build_without_driver_on_windows(
    monkeypatch, caplog, platform, cuda_build, cuda_available, expect_skip
):
    compiled = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "cuda", cuda_build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch, "compile", _never_compile if expect_skip else lambda model, **kw: compiled.append(1) or model
    )
    eager = nn.Linear(3, 2).eval()
    with caplog.at_level("INFO", logger=inference_runtime.__name__):
        model, enabled = maybe_compile_model(eager, enabled=True, mode="default")
    if expect_skip:
        assert model is eager and enabled is False
        assert "skipping torch.compile" in caplog.text
    else:
        assert compiled == [1] and enabled is True
