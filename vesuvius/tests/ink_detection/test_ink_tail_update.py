"""Compare Accelerate with explicit equal-weight microstep means."""
import pytest
import torch

from vesuvius.ink_detection.training import train


@pytest.mark.parametrize("steps,length", [(1, 4), (5, 3), (10, 4), (4, 2), (3, 1)])
def test_terminal_update_count_and_weight(steps, length):
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin
    acc = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(
        num_steps=length, sync_with_dataloader=False))
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=1.)
    model, opt = acc.prepare(model, opt)
    expected = 0.
    for i in range(steps):
        with train._accumulate_iteration(acc, model, index=i, count=steps) as scale:
            acc.backward(model(torch.tensor([[float(i + 1)]], device=acc.device)).sum() * scale)
            opt.step()
            opt.zero_grad()
            if (i + 1) % length == 0 or i + 1 == steps:
                expected -= (i // length * length + 1 + i + 1) / 2
            assert model.weight.item() == pytest.approx(expected)
        assert acc.gradient_accumulation_steps == length
