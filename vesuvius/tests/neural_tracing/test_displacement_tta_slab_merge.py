import pytest
import torch

from vesuvius.neural_tracing.inference import displacement_tta
from vesuvius.neural_tracing.inference.displacement_tta import (
    TTA_MERGE_METHODS,
    _tta_depth_slabs,
    run_model_tta,
)


class Model:
    """A deterministic stand-in whose six-channel output is not flip or rotation equivariant.

    With ``outlier_call`` set, that forward (one TTA variant with tta_batch_size=1) is pushed far off,
    so the outlier rejection drops it.
    """

    def __init__(self, outlier_call=None):
        self.calls = 0
        self.outlier_call = outlier_call
        self.seen_devices = []

    def __call__(self, x):
        self.seen_devices.append(x.device.type)
        disp = torch.tanh(torch.cat([x, x.roll(1, dims=-1) * 0.7], dim=1)) + 0.1 * x.roll(2, dims=-2).repeat(1, 2, 1, 1, 1)
        if self.calls == self.outlier_call:
            disp = disp + 5.0
        self.calls += 1
        return disp


def _forward(model, inputs, amp_enabled, amp_dtype):
    return model(inputs)


def _inputs(device="cpu"):
    torch.manual_seed(2718)
    # 2 crops, 3 input channels, depth 7 so slabs come out uneven.
    return torch.randn(2, 3, 7, 6, 5).to(device)


def _run(monkeypatch, limit, method, mode, outlier_call, device="cpu", thresh=1.25):
    monkeypatch.setattr(displacement_tta, "TTA_SLAB_MERGE_ELEMENTS", limit)
    model = Model(outlier_call)
    out = run_model_tta(
        model, _inputs(device), False, torch.float32, _forward,
        merge_method=method, transform_mode=mode, tta_batch_size=1,
        outlier_drop_thresh=thresh,
    )
    return out, model


STACKED = 2**62  # never slab


@pytest.mark.parametrize("method", TTA_MERGE_METHODS)
@pytest.mark.parametrize("mode", ["mirror", "rotate3"])
@pytest.mark.parametrize("outlier_call", [None, 2])
@pytest.mark.parametrize("planes", [1, 2, 7])
def test_slab_merge_matches_stacked_merge(monkeypatch, method, mode, outlier_call, planes):
    n_tta = 8 if mode == "mirror" else 3
    expected, _ = _run(monkeypatch, STACKED, method, mode, outlier_call)
    # Slabs of `planes` depth planes: the limit is the stacked size of that many planes.
    limit = n_tta * 2 * 6 * 6 * 5 * planes
    got, _ = _run(monkeypatch, limit, method, mode, outlier_call)
    assert got.shape == expected.shape and got.dtype == expected.dtype
    if method in ("median", "vector_medoid"):
        # Both pick existing predictions: identical bits.
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    elif method == "vector_geomedian":
        # fp32 reductions over a different shape round differently, and Weiszfeld's 1/distance weights magnify
        # that where a variant sits on the estimate; test_slab_geomedian_is_as_accurate bounds it against fp64.
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=2e-5)
    else:
        torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


def test_slab_geomedian_is_as_accurate_as_the_stacked_one(monkeypatch):
    captured = {}
    merge = displacement_tta._merge_tta_displacements

    def capture(stack, method):
        captured["stack"] = stack.clone()
        return merge(stack, method)

    monkeypatch.setattr(displacement_tta, "_merge_tta_displacements", capture)
    stacked, _ = _run(monkeypatch, STACKED, "vector_geomedian", "mirror", None, thresh=None)
    monkeypatch.setattr(displacement_tta, "_merge_tta_displacements", merge)
    slabbed, _ = _run(monkeypatch, 1, "vector_geomedian", "mirror", None, thresh=None)

    # The same 8 Weiszfeld iterations in float64 (neither fp32 run reaches the stopping tolerance here).
    vec, shape = displacement_tta._flatten_tta_disp_vectors(captured["stack"].double())
    x = torch.median(vec, dim=0).values
    for _ in range(8):
        x = displacement_tta._weiszfeld_step(vec, x, 1e-6)
    reference = displacement_tta._unflatten_tta_disp_vectors(x, shape, torch.float64)

    stacked_err = (stacked.double() - reference).abs()
    slabbed_err = (slabbed.double() - reference).abs()
    assert slabbed_err.max() <= stacked_err.max() * 1.01
    assert slabbed_err.mean() <= stacked_err.mean() * 1.1


def test_slab_merge_drops_the_same_outlier(monkeypatch):
    # With the outlier kept the median merge moves; dropping it must happen on both paths.
    kept, _ = _run(monkeypatch, STACKED, "mean", "mirror", 2, thresh=None)
    stacked, _ = _run(monkeypatch, STACKED, "mean", "mirror", 2)
    slabbed, _ = _run(monkeypatch, 8 * 2 * 6 * 6 * 5, "mean", "mirror", 2)
    assert not torch.allclose(kept, stacked)
    torch.testing.assert_close(slabbed, stacked, rtol=1e-6, atol=1e-6)


def test_depth_slabs_cover_depth_within_limit():
    shape = (4, 6, 128, 384, 384)  # Copy's default request
    slabs = _tta_depth_slabs(8, shape, displacement_tta.TTA_SLAB_MERGE_ELEMENTS)
    assert slabs[0][0] == 0 and slabs[-1][1] == 128
    assert all(a[1] == b[0] for a, b in zip(slabs, slabs[1:]))
    per_plane = 8 * 4 * 6 * 384 * 384
    assert max(z1 - z0 for z0, z1 in slabs) * per_plane <= max(per_plane, displacement_tta.TTA_SLAB_MERGE_ELEMENTS)
    # The largest MPS reduction (the vector norm over a slab) stays far below 2**31 threads.
    assert max(z1 - z0 for z0, z1 in slabs) * per_plane < 2**31
    # A plane larger than the limit still gets one-plane slabs.
    assert _tta_depth_slabs(8, shape, 1) == [(z, z + 1) for z in range(128)]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("method", ["vector_geomedian", "median"])
def test_mps_slab_merge_keeps_predictions_on_cpu(monkeypatch, method):
    expected, _ = _run(monkeypatch, STACKED, method, "mirror", 2)
    got, model = _run(monkeypatch, 8 * 2 * 6 * 6 * 5, method, "mirror", 2, device="mps")
    assert set(model.seen_devices) == {"mps"}
    assert got.device.type == "cpu"
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_small_requests_keep_the_stacked_merge(monkeypatch):
    calls = []
    original = displacement_tta._merge_tta_in_slabs

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(displacement_tta, "_merge_tta_in_slabs", spy)
    _run(monkeypatch, displacement_tta.TTA_SLAB_MERGE_ELEMENTS, "vector_geomedian", "mirror", None)
    assert calls == []
    _run(monkeypatch, 1, "vector_geomedian", "mirror", None)
    assert calls == [1]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("method", TTA_MERGE_METHODS)
@pytest.mark.parametrize("limit", [STACKED, 8 * 2 * 6 * 6 * 5])
def test_every_merge_runs_on_mps(monkeypatch, method, limit):
    # torch 2.12.1's MPS sort aborts the process on a 6-D tensor; the outlier center, median and trimmed mean
    # sort a 2-D view instead, on both the stacked and the slab path.
    expected, _ = _run(monkeypatch, STACKED, method, "mirror", 2)
    got, _ = _run(monkeypatch, limit, method, "mirror", 2, device="mps")
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=1e-5)
