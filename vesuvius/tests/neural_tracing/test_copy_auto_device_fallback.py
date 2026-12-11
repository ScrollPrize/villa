"""An automatic MPS choice for Copy falls back to the CPU when the model, one crop or a batch does not fit there;
explicit devices stay."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vesuvius.neural_tracing.inference import displacement_helpers
from vesuvius.neural_tracing.inference.displacement_helpers import (
    fall_back_to_cpu_unless_one_crop_fits,
    load_model,
    predict_displacement,
)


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
    assert args.device == "cpu" and reloads == ["cpu"]
    # The MPS model is released and the CPU model loaded into the same dict, which the Copy runner keeps.
    assert out is state and state == {"reloaded_on": "cpu"}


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


class OutOfMemoryAbove(nn.Module):
    """Raises the MPS allocator error for a forward of more than ``fits`` samples (``fits=0``: every forward)."""

    def __init__(self, fits=0):
        super().__init__()
        self.fits = fits
        self.batches = []

    def forward(self, x):
        self.batches.append(int(x.shape[0]))
        if int(x.shape[0]) > self.fits:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB, other allocations: 1.00 GiB)")
        return {"displacement": x[:, :3] * 2.0}


def _run_state(model):
    return {"model": model, "amp_enabled": False, "amp_dtype": torch.float16, "compiled": False, "model_config": {}}


def _target_device(args, kwargs):
    device = kwargs.get("device", args[0] if args else None)
    return str(device) if isinstance(device, (str, torch.device)) else None


@pytest.fixture
def uploads(monkeypatch):
    """Uploads to MPS or CUDA keep the tensor on the CPU and are recorded; ``fail_on`` makes them raise MPS OOM."""
    real_to = torch.Tensor.to
    record = SimpleNamespace(devices=[], fail_on=())

    def to(self, *args, **kwargs):
        device = _target_device(args, kwargs)
        if device is None or not device.startswith(("mps", "cuda")):
            return real_to(self, *args, **kwargs)
        record.devices.append(device)
        if device.startswith(record.fail_on):
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB, other allocations: 1.00 GiB)")
        return self

    monkeypatch.setattr(torch.Tensor, "to", to)
    return record


@pytest.fixture
def cpu_reloads(monkeypatch, uploads):
    """Batches run on the CPU in place of MPS; a reload returns a working CPU model."""
    calls = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)

    def fake_load_model(args):
        calls.append(args.device)
        return _run_state(OutOfMemoryAbove(fits=10**9))

    monkeypatch.setattr(displacement_helpers, "load_model", fake_load_model)
    return calls


def _batch(b=4):
    torch.manual_seed(0)
    return torch.randn(b, 3, *CROP)


@pytest.mark.parametrize("tta", [False, True])
def test_automatic_mps_batch_out_of_memory_continues_on_cpu(cpu_reloads, tta):
    args = SimpleNamespace(device="mps", device_auto=True, tta=tta, tta_transform="mirror", tta_batch_size=2)
    state = _run_state(OutOfMemoryAbove(fits=0))
    x = _batch()
    with pytest.warns(UserWarning, match=r"out of GPU memory on a batch of 4 \[4, 5, 6\] crops; continuing on the CPU"):
        out = predict_displacement(args, state, x, use_tta=tta)
    assert args.device == "cpu" and cpu_reloads == ["cpu"]
    assert state["model"].batches and out.shape == (4, 3, *CROP)
    if not tta:
        torch.testing.assert_close(out, x[:, :3] * 2.0)
    # Later batches use the CPU model directly.
    predict_displacement(args, state, x, use_tta=tta)
    assert cpu_reloads == ["cpu"]


def test_wrapped_first_sample_error_also_continues_on_cpu(cpu_reloads, monkeypatch):
    def first_sample_does_not_fit(model_obj, inputs, model_state):
        try:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB)")
        except RuntimeError as exc:
            raise RuntimeError("One [4, 5, 6] crop does not fit in this GPU's memory; pass a smaller") from exc

    # Route the CPU test batch through the MPS part splitter, as an MPS tensor would be.
    real = displacement_helpers._predict_displacement_on

    def as_if_on_mps(args, model_state, model_inputs, use_tta=None, profiler=None):
        if args.device == "mps":
            return first_sample_does_not_fit(model_state["model"], model_inputs, model_state)
        return real(args, model_state, model_inputs, use_tta, profiler)

    monkeypatch.setattr(displacement_helpers, "_predict_displacement_on", as_if_on_mps)
    args = SimpleNamespace(device="mps", device_auto=True, tta=False)
    with pytest.warns(UserWarning, match="continuing on the CPU"):
        out = predict_displacement(args, _run_state(OutOfMemoryAbove(fits=0)), _batch(), use_tta=False)
    assert args.device == "cpu" and cpu_reloads == ["cpu"] and out.shape == (4, 3, *CROP)


@pytest.mark.parametrize("tta", [False, True])
def test_automatic_mps_upload_out_of_memory_continues_on_cpu(cpu_reloads, uploads, tta):
    """The runner hands predict_displacement its CPU batch; an MPS upload that does not fit continues on the CPU."""
    uploads.fail_on = ("mps",)
    args = SimpleNamespace(device="mps", device_auto=True, tta=tta, tta_transform="mirror", tta_batch_size=2)
    mps_model = OutOfMemoryAbove(fits=10**9)
    x = _batch()
    with pytest.warns(UserWarning, match=r"out of GPU memory on a batch of 4 \[4, 5, 6\] crops; continuing on the CPU"):
        out = predict_displacement(args, _run_state(mps_model), x, use_tta=tta)
    assert uploads.devices == ["mps"] and mps_model.batches == []
    assert args.device == "cpu" and cpu_reloads == ["cpu"] and out.shape == (4, 3, *CROP)
    if not tta:
        torch.testing.assert_close(out, x[:, :3] * 2.0)


def test_explicit_mps_upload_out_of_memory_passes_through(cpu_reloads, uploads):
    uploads.fail_on = ("mps",)
    args = SimpleNamespace(device="mps", device_auto=False, tta=False)
    with pytest.raises(RuntimeError, match="^MPS backend out of memory"):
        predict_displacement(args, _run_state(OutOfMemoryAbove(fits=10**9)), _batch(), use_tta=False)
    assert args.device == "mps" and cpu_reloads == []


def test_cuda_upload_keeps_non_blocking(monkeypatch):
    seen = []
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        if _target_device(args, kwargs) == "cuda":
            seen.append(kwargs.get("non_blocking"))
            return self
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    args = SimpleNamespace(device="cuda", device_auto=True, tta=False)
    predict_displacement(args, _run_state(OutOfMemoryAbove(fits=10**9)), _batch(), use_tta=False, non_blocking=True)
    assert seen == [True]


@pytest.mark.parametrize("device, auto", [("mps", False), ("cpu", True), ("cuda", True)])
def test_explicit_or_non_mps_batch_errors_pass_through(cpu_reloads, device, auto):
    args = SimpleNamespace(device=device, device_auto=auto, tta=False)
    with pytest.raises(RuntimeError, match="^MPS backend out of memory"):
        predict_displacement(args, _run_state(OutOfMemoryAbove(fits=0)), _batch(), use_tta=False)
    assert args.device == device and cpu_reloads == []


def test_other_batch_errors_pass_through(cpu_reloads):
    class Broken(nn.Module):
        def forward(self, x):
            raise RuntimeError("shape mismatch")

    args = SimpleNamespace(device="mps", device_auto=True, tta=False)
    with pytest.raises(RuntimeError, match="^shape mismatch$"):
        predict_displacement(args, _run_state(Broken()), _batch(), use_tta=False)
    assert args.device == "mps" and cpu_reloads == []


class RefusesMps(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(2, 3, 1)

    def to(self, *args, **kwargs):
        if args and str(args[0]).startswith("mps"):
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB)")
        return super().to(*args, **kwargs)


@pytest.mark.parametrize("auto", [True, False])
def test_model_that_does_not_fit_on_mps_loads_on_cpu_only_when_automatic(monkeypatch, auto):
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(displacement_helpers, "load_checkpoint", lambda path: (RefusesMps(), {}))
    args = SimpleNamespace(checkpoint_path="copy.pth", device="mps", device_auto=auto)
    if not auto:
        with pytest.raises(RuntimeError, match="^MPS backend out of memory"):
            load_model(args)
        return
    with pytest.warns(UserWarning, match="model does not fit in this GPU's memory; running Copy on the CPU"):
        state = load_model(args)
    assert args.device == "cpu" and next(state["model"].parameters()).device.type == "cpu"
