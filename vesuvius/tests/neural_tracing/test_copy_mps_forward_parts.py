"""Copy on MPS splits a forward so no feature map passes the element count MPS copies correctly."""
import pytest
import torch
from torch import nn

from vesuvius.neural_tracing.inference import displacement_helpers
from vesuvius.neural_tracing.inference.displacement_helpers import (
    _displacement_on_mps_in_parts,
    predict_displacement,
)


class WideNet(nn.Module):
    """Widest map is the 6-channel full-resolution concat (like Copy's decoder skip), 6 elements per voxel."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.stem = nn.Conv3d(2, 3, 3, padding=1)
        self.head = nn.Conv3d(6, 3, 1)
        self.batches = []

    def forward(self, x):
        self.batches.append(int(x.shape[0]))
        y = self.stem(x)
        return {"displacement": self.head(torch.cat([y, y.relu()], dim=1))}


def _inputs(b=7):
    torch.manual_seed(1)
    return torch.randn(b, 2, 4, 5, 6)


def test_parts_stay_under_limit_and_match_one_forward(monkeypatch):
    x = _inputs()
    model = WideNet().eval()
    with torch.inference_mode():
        ref = model(x)["displacement"]
    per_sample = 6 * 4 * 5 * 6
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 2 * per_sample + 1)
    model.batches.clear()
    state = {}
    with torch.inference_mode():
        out = _displacement_on_mps_in_parts(model, x, state)
        again = _displacement_on_mps_in_parts(model, x, state)
    assert state["mps_widest_map_per_sample"] == {tuple(x.shape[1:]): per_sample}
    # First call: one measuring sample, then parts of two; second call: parts of two from the start.
    assert model.batches == [1, 2, 2, 2, 2, 2, 2, 1]
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(again, ref, rtol=1e-6, atol=1e-6)


def test_batch_that_fits_runs_whole_after_measuring(monkeypatch):
    x = _inputs(8)
    model = WideNet().eval()
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 2**31 - 1)
    state = {}
    with torch.inference_mode():
        _displacement_on_mps_in_parts(model, x, state)
        _displacement_on_mps_in_parts(model, x, state)
    assert model.batches == [1, 7, 8]


def test_one_sample_past_limit_raises_before_any_output(monkeypatch):
    x = _inputs(2)
    model = WideNet().eval()
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 6 * 4 * 5 * 6 - 1)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="--crop-size"):
        _displacement_on_mps_in_parts(model, x, {})


def test_out_of_memory_on_the_first_sample_names_the_way_out():
    class OutOfMemory(nn.Module):
        def forward(self, x):
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB, ...)")

    with pytest.raises(RuntimeError, match=r"does not fit in this GPU's memory; pass a smaller --crop-size") as info:
        _displacement_on_mps_in_parts(OutOfMemory(), _inputs(4), {})
    assert "MPS backend out of memory" in str(info.value.__cause__)


def test_other_errors_on_the_first_sample_pass_through():
    class Broken(nn.Module):
        def forward(self, x):
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="^shape mismatch$"):
        _displacement_on_mps_in_parts(Broken(), _inputs(4), {})


def test_hooks_are_removed_after_measuring():
    model = WideNet().eval()
    with torch.inference_mode():
        _displacement_on_mps_in_parts(model, _inputs(2), {})
    assert all(not m._forward_hooks for m in model.modules())


class _Args:
    tta = False


def test_cpu_forward_is_unchanged():
    x = _inputs(5)
    model = WideNet().eval()
    state = {"model": model, "amp_enabled": False, "amp_dtype": torch.float16}
    predict_displacement(_Args(), state, x, use_tta=False)
    assert model.batches == [5]
    assert "mps_widest_map_per_sample" not in state


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("compiled", [False, True])
def test_mps_forward_goes_through_parts_unless_compiled(monkeypatch, compiled):
    x = _inputs().to("mps")
    model = WideNet().to("mps").eval()
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 3 * 6 * 4 * 5 * 6)
    state = {"model": model, "amp_enabled": False, "amp_dtype": torch.float16, "compiled": compiled}
    out = predict_displacement(_Args(), state, x, use_tta=False)
    with torch.inference_mode():
        ref = WideNet().to("mps").eval()(x)["displacement"]
    assert model.batches == ([7] if compiled else [1, 3, 3])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


class FitsSamples(WideNet):
    """Raises the MPS allocator error for any forward of more than ``fits`` samples."""

    def __init__(self, fits):
        super().__init__()
        self.fits = fits

    def forward(self, x):
        if int(x.shape[0]) > self.fits:
            self.batches.append(-int(x.shape[0]))
            raise RuntimeError("MPS backend out of memory (MPS allocated: 15.00 GiB, other allocations: 1.00 GiB)")
        return super().forward(x)


def test_part_out_of_memory_halves_the_part_and_keeps_that_size(monkeypatch):
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 2**31 - 1)
    x = _inputs(8)
    with torch.inference_mode():
        ref = WideNet().eval()(x)["displacement"]
    model = FitsSamples(fits=2).eval()
    state = {}
    with torch.inference_mode():
        out = _displacement_on_mps_in_parts(model, x, state)
        again = _displacement_on_mps_in_parts(model, x, state)
    # One measuring sample, then a part of 7 and its half (3) run out of memory; the rest go one at a time.
    assert model.batches[:4] == [1, -7, -3, 1]
    assert state["mps_samples_per_forward"] == {tuple(x.shape[1:]): 1}
    assert model.batches[4:] == [1] * 6 + [1] * 8
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(again, ref, rtol=1e-6, atol=1e-6)


def test_part_out_of_memory_keeps_the_largest_size_that_fits(monkeypatch):
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(displacement_helpers, "MPS_MAX_MAP_ELEMENTS", 2**31 - 1)
    x = _inputs(13)
    model = FitsSamples(fits=6).eval()
    state = {}
    with torch.inference_mode():
        _displacement_on_mps_in_parts(model, x, state)
        model.batches.clear()
        _displacement_on_mps_in_parts(model, x, state)
    assert state["mps_samples_per_forward"] == {tuple(x.shape[1:]): 6}
    assert model.batches == [6, 6, 1]


def test_out_of_memory_of_one_sample_after_measuring_passes_through(monkeypatch):
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    x = _inputs(3)
    state = {"mps_widest_map_per_sample": {tuple(x.shape[1:]): 6 * 4 * 5 * 6}}
    with torch.inference_mode(), pytest.raises(RuntimeError, match="^MPS backend out of memory"):
        _displacement_on_mps_in_parts(FitsSamples(fits=0).eval(), x, state)
