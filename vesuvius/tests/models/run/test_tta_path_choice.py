"""Mirroring TTA path choice on CUDA (tta.py).

The batched pass (8 flips in one forward) needs ~8x the activation memory. Where the
driver spills to system memory instead of raising torch.cuda.OutOfMemoryError (CUDA's
system memory fallback on Windows and WSL2), the out-of-memory fallback never fires and
the batched pass runs many times slower than one flip at a time. The first calls now
time both paths once and drop batched if it is clearly slower. These tests fake a CUDA
input and the clock, so they run on CPU.
"""

from __future__ import annotations

import types

import pytest
import torch

from vesuvius.models.run import tta


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(tta, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    monkeypatch.setattr(tta, "_batched_tta_supported", lambda inputs: True)
    monkeypatch.setattr(tta, "_batched_tta_disabled", False)
    monkeypatch.setattr(tta, "_tta_path_probe",
                        {'calls': 0, 'sequential_s': None, 'batched_s': None, 'decided': False})
    return clock


def _timed_paths(monkeypatch, clock, batched_s, sequential_s, batched_error=None):
    calls = {"batched": 0, "sequential": 0}
    real_batched, real_sequential = tta.infer_with_tta_batched_3d, tta.infer_with_tta_sequential

    def batched(*args, **kwargs):
        calls["batched"] += 1
        if batched_error is not None:
            raise batched_error
        clock.now += batched_s
        return real_batched(*args, **kwargs)

    def sequential(*args, **kwargs):
        calls["sequential"] += 1
        clock.now += sequential_s
        return real_sequential(*args, **kwargs)

    monkeypatch.setattr(tta, "infer_with_tta_batched_3d", batched)
    monkeypatch.setattr(tta, "infer_with_tta_sequential", sequential)
    return calls, real_sequential


def _run(n, real_sequential):
    torch.manual_seed(0)
    model = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
    inputs = torch.randn(1, 1, 8, 8, 8)
    with torch.inference_mode():
        expected = real_sequential(model, inputs, "mirroring")
        for _ in range(n):
            torch.testing.assert_close(tta.infer_with_tta(model, inputs, "mirroring"), expected)


def test_batched_tta_is_dropped_when_it_is_much_slower(monkeypatch, clock):
    # a card that spills: batched 15 s per patch, one flip at a time 1 s
    calls, real_sequential = _timed_paths(monkeypatch, clock, batched_s=15.0, sequential_s=1.0)
    _run(6, real_sequential)
    assert tta._batched_tta_disabled
    assert calls == {"batched": 2, "sequential": 4}
    assert tta._tta_path_probe["batched_s"] == 15.0 and tta._tta_path_probe["sequential_s"] == 1.0


def test_batched_tta_is_kept_when_it_is_faster(monkeypatch, clock):
    # a card where the 8 flips fit: batched 0.6 s per patch, one flip at a time 1 s
    calls, real_sequential = _timed_paths(monkeypatch, clock, batched_s=0.6, sequential_s=1.0)
    _run(6, real_sequential)
    assert not tta._batched_tta_disabled
    assert calls == {"batched": 4, "sequential": 2}


def test_out_of_memory_still_falls_back_to_sequential(monkeypatch, clock):
    calls, real_sequential = _timed_paths(monkeypatch, clock, batched_s=0.6, sequential_s=1.0,
                                          batched_error=torch.cuda.OutOfMemoryError("fake"))
    _run(4, real_sequential)
    assert tta._batched_tta_disabled
    assert calls == {"batched": 1, "sequential": 4}
