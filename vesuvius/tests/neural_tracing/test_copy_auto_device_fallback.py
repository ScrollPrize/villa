"""An automatic MPS choice for Copy falls back to the CPU when one crop does not fit; explicit devices stay."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vesuvius.neural_tracing.inference import displacement_helpers
from vesuvius.neural_tracing.inference.displacement_helpers import fall_back_to_cpu_unless_one_crop_fits


class WideNet(nn.Module):
    """Widest map is the 6-channel concat, 6 elements per voxel."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(2, 3, 3, padding=1)
        self.head = nn.Conv3d(6, 3, 1)

    def forward(self, x):
        y = self.stem(x)
        return {"displacement": self.head(torch.cat([y, y.relu()], dim=1))}


class OutOfMemory(nn.Module):
    def forward(self, x):
        raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB, other allocations: 1.00 GiB)")


CROP = (4, 5, 6)


def _state(model, compiled=False):
    return {"model": model, "expected_in_channels": 2, "compiled": compiled, "model_config": {}}


@pytest.fixture
def reloads(monkeypatch):
    """Probe on the CPU in place of MPS and record reloads instead of reading a checkpoint."""
    calls = []
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **k: real_zeros(*a, **k))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)

    def fake_load_model(args):
        calls.append(args.device)
        return {"reloaded_on": args.device}

    monkeypatch.setattr(displacement_helpers, "load_model", fake_load_model)
    return calls


def test_automatic_mps_that_fits_keeps_mps_and_records_the_widest_map(reloads):
    args = SimpleNamespace(device="mps", device_auto=True)
    state = _state(WideNet().eval())
    out = fall_back_to_cpu_unless_one_crop_fits(args, state, CROP)
    assert out is state and args.device == "mps" and reloads == []
    assert state["mps_widest_map_per_sample"] == {(2, *CROP): 6 * 4 * 5 * 6}
    assert all(not m._forward_hooks for m in state["model"].modules())


def test_automatic_mps_out_of_memory_reloads_on_cpu_with_a_warning(reloads):
    args = SimpleNamespace(device="mps", device_auto=True)
    state = _state(OutOfMemory())
    with pytest.warns(UserWarning, match=r"does not fit in this GPU's memory; running Copy on the CPU"):
        out = fall_back_to_cpu_unless_one_crop_fits(args, state, CROP)
    assert args.device == "cpu" and reloads == ["cpu"] and out == {"reloaded_on": "cpu"}
    assert state == {}  # the MPS model is released before the reload


def test_automatic_mps_past_the_map_limit_reloads_on_cpu(reloads, monkeypatch):
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 6 * 4 * 5 * 6 - 1)
    args = SimpleNamespace(device="mps", device_auto=True)
    with pytest.warns(UserWarning, match=r"element feature map, past the"):
        fall_back_to_cpu_unless_one_crop_fits(args, _state(WideNet().eval()), CROP)
    assert args.device == "cpu" and reloads == ["cpu"]


def test_compiled_model_is_probed_without_hooks(reloads):
    args = SimpleNamespace(device="mps", device_auto=True)
    state = _state(WideNet().eval(), compiled=True)
    assert fall_back_to_cpu_unless_one_crop_fits(args, state, CROP) is state
    assert "mps_widest_map_per_sample" not in state and args.device == "mps"


@pytest.mark.parametrize(
    "device, auto",
    [("mps", False), ("cuda", True), ("cpu", True), ("cpu", False)],
)
def test_explicit_or_non_mps_devices_are_not_probed(reloads, device, auto):
    args = SimpleNamespace(device=device, device_auto=auto)
    state = _state(OutOfMemory())
    assert fall_back_to_cpu_unless_one_crop_fits(args, state, CROP) is state
    assert args.device == device and reloads == []


def test_args_without_the_flag_are_treated_as_explicit(reloads):
    args = SimpleNamespace(device="mps")
    state = _state(OutOfMemory())
    assert fall_back_to_cpu_unless_one_crop_fits(args, state, CROP) is state


def test_other_errors_pass_through(reloads):
    class Broken(nn.Module):
        def forward(self, x):
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="^shape mismatch$"):
        fall_back_to_cpu_unless_one_crop_fits(SimpleNamespace(device="mps", device_auto=True), _state(Broken()), CROP)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_real_mps_probe_keeps_a_small_crop_on_the_gpu(monkeypatch):
    monkeypatch.setattr(displacement_helpers, "load_model", lambda args: pytest.fail("no reload expected"))
    args = SimpleNamespace(device="mps", device_auto=True)
    state = _state(WideNet().to("mps").eval())
    assert fall_back_to_cpu_unless_one_crop_fits(args, state, CROP) is state
    assert state["mps_widest_map_per_sample"] == {(2, *CROP): 6 * 4 * 5 * 6}
