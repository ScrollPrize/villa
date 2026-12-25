"""Exercise the CUDA pipeline on CPU, including the final pending batch."""

from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import torch

from vesuvius.ink_detection.inference.infer import run_block_inference


def test_readback_uses_selected_device_and_waits_before_blending(monkeypatch):
    device = torch.device("cuda:1")
    stream = object()
    events = []
    order = []
    original_to = torch.Tensor.to

    def transfer(tensor, target, **kwargs):
        if target == device:
            assert kwargs["non_blocking"]
            order.append("upload")
            return tensor
        return original_to(tensor, target, **kwargs)

    def new_event(*, blocking):
        assert blocking
        event = Mock()
        event.synchronize.side_effect = lambda: order.append("wait")
        events.append(event)
        return event

    current = Mock(return_value=stream)
    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(torch.cuda, "Event", new_event)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    accumulator = Mock()
    accumulator.add_tile.side_effect = lambda **kw: order.append("blend")
    batch = torch.ones(1, 1, 1, 2, 2), torch.tensor([[0, 0, 2, 2, 1]])
    run_block_inference(
        loader=[batch, batch], model=lambda x: x.mean(2), accumulator=accumulator,
        weight_map=np.ones((2, 2), dtype=np.float32), mask=None, device=device,
        amp_dtype=None, tta_axes=(), tta_batch_size=None,
    )
    assert order == ["upload", "upload", "wait", "blend", "wait", "blend"]
    assert [call.args for call in current.call_args_list] == [(device,), (device,)]
    for event in events:
        event.record.assert_called_once_with(stream)
