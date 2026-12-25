"""Graph policy tests with two simulated devices and no CUDA dependency."""

from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference import inference_runtime as runtime


@pytest.fixture
def cuda(monkeypatch):
    state = Mock(active=torch.device("cuda:0"), enabled=True, dtype=torch.float16)
    state.trace = []

    @contextmanager
    def device(target):
        previous, state.active = state.active, target
        try:
            yield
        finally:
            state.active = previous

    def capture(graph, *, stream, **kwargs):
        assert stream is state.stream
        state.trace.append(("capture", state.active))
        return nullcontext()

    state.graph.replay.side_effect = lambda: state.trace.append(("replay", state.active))
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "current_stream", state.current_stream)
    monkeypatch.setattr(torch.cuda, "Stream", Mock(return_value=state.stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: state.graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: state.enabled)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: state.dtype)
    return state


def batch():
    return Mock(shape=(4, 1), dtype=torch.float32, device=torch.device("cuda:1"))


def test_prepare_record_and_replay_on_nondefault_device(cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    model = nn.Identity().eval()
    model.to = Mock(return_value=model)
    wrapped, device = runtime.prepare_model_for_inference(
        model, gpu_ids=[1], compile_model=False, compile_mode="default", use_cuda_graph=True,
    )
    model.to.assert_called_once_with(torch.device("cuda:1"))
    first, second = batch(), batch()
    wrapped(first)
    wrapped(second)
    torch.cuda.Stream.assert_called_once_with(device=device)
    cuda.current_stream.assert_called_once_with(device)
    assert cuda.trace == [("capture", device), ("replay", device), ("replay", device)]
    assert cuda.active == torch.device("cuda:0")
    first.clone.return_value.copy_.assert_called_with(second)
    wrapped.reset()
    assert wrapped._recorded is None


@pytest.mark.parametrize("field,value", [
    ("shape", (2, 1)), ("dtype", torch.bfloat16), ("device", torch.device("cuda:0")),
    ("enabled", False), ("amp", torch.bfloat16),
])
def test_mismatch_runs_eagerly(cuda, field, value):
    model = runtime.CudaGraphModel(nn.Identity().eval())
    model(batch())
    x = batch()
    if field in ("amp", "enabled"):
        setattr(cuda, "dtype" if field == "amp" else field, value)
    else:
        setattr(x, field, value)
    assert model(x) is x
    assert cuda.graph.replay.call_count == 1


@pytest.mark.parametrize("failure", ["replay", "clone"])
def test_oom_releases_graph_and_retries_eagerly(cuda, failure):
    model = runtime.CudaGraphModel(nn.Identity().eval())
    x = batch()
    model(x)
    operation = cuda.graph.replay if failure == "replay" else x.clone.return_value.clone
    operation.side_effect = torch.OutOfMemoryError()
    assert model(x) is x
    assert model._recorded is None
    assert model(x) is x
    assert torch.cuda.Stream.call_count == 1


@pytest.mark.parametrize("error", [RuntimeError, ValueError, KeyError])
@pytest.mark.parametrize("fail_at", [1, 4])
def test_model_errors_propagate_once(cuda, error, fail_at):
    model = nn.Identity().eval()
    model.forward = Mock(side_effect=[batch()] * (fail_at - 1) + [error("broken")])
    with pytest.raises(error, match="broken"):
        runtime.CudaGraphModel(model)(batch())
    assert model.forward.call_count == fail_at
