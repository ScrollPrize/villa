"""Copy's ``load_model`` must not hand the 2D-kernel MPS model to ``torch.compile``.

With torch 2.12.1, Inductor generated Metal for the instance norm after a swapped convolution that
does not compile, and Copy has no eager retry, so it exited before saving either mesh.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vesuvius.models.utilities.mps_conv3d import ENV_KEEP_NATIVE
from vesuvius.neural_tracing.inference import displacement_helpers


def _load(monkeypatch, device, compile_model=True):
    model = nn.Sequential(nn.Conv3d(8, 4, 3, padding=1), nn.InstanceNorm3d(4))
    monkeypatch.setattr(displacement_helpers, "load_checkpoint", lambda path: (model, {"in_channels": 8}))
    compiled = []

    def record_compile(m, **kwargs):
        compiled.append(m)
        return m

    monkeypatch.setattr(torch, "compile", record_compile)
    args = SimpleNamespace(checkpoint_path="ckpt.pt", device=device, compile_model=compile_model, compile_mode="default")
    state = displacement_helpers.load_model(args)
    return model, state, compiled


requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")


@requires_mps
def test_swapped_mps_model_is_not_compiled(monkeypatch):
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    with pytest.warns(UserWarning, match=ENV_KEEP_NATIVE):
        model, state, compiled = _load(monkeypatch, "mps")
    assert type(model[0]) is not nn.Conv3d  # swapped to the 2D-kernel subclass
    assert compiled == []
    assert state["compiled"] is False and state["compile_requested"] is True
    x = torch.rand(1, 8, 8, 16, 16, device="mps")
    with torch.no_grad():
        assert state["model"](x).shape == (1, 4, 8, 16, 16)


@requires_mps
def test_native_mps_model_keeps_compile(monkeypatch):
    monkeypatch.setenv(ENV_KEEP_NATIVE, "1")
    model, state, compiled = _load(monkeypatch, "mps")
    assert type(model[0]) is nn.Conv3d
    assert compiled == [model] and state["compiled"] is True


@requires_mps
def test_no_compile_on_mps_stays_quiet(monkeypatch, recwarn):
    monkeypatch.delenv(ENV_KEEP_NATIVE, raising=False)
    _, state, compiled = _load(monkeypatch, "mps", compile_model=False)
    assert compiled == [] and state["compiled"] is False
    assert not [w for w in recwarn if ENV_KEEP_NATIVE in str(w.message)]


def test_cpu_model_still_compiles(monkeypatch):
    model, state, compiled = _load(monkeypatch, "cpu")
    assert type(model[0]) is nn.Conv3d
    assert compiled == [model] and state["compiled"] is True
