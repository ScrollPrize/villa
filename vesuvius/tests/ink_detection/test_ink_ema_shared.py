"""Tied parameter and persistent-buffer registrations share one EMA update."""
from copy import deepcopy

import torch

from vesuvius.ink_detection.training import train


def test_one_update_for_shared_weights_and_buffers():
    live = torch.nn.Module()
    live.branch = torch.nn.BatchNorm1d(2)
    live.aliases = torch.nn.Sequential(live.branch, live.branch)
    live.independent = torch.nn.Linear(2, 1)
    live.register_buffer("transient", torch.tensor(5.), persistent=False)
    shadow = deepcopy(live).eval().requires_grad_(False)
    with torch.no_grad():
        live.branch.weight.fill_(9)
        live.branch.running_mean.fill_(8)
        live.branch.num_batches_tracked.fill_(8)
        live.independent.bias.fill_(8)
        live.transient.fill_(7)
        shadow.independent.bias.zero_()
    train._update_ema_once(shadow, live, .75)
    assert torch.all(shadow.branch.weight == 3)
    assert torch.all(shadow.aliases[1].running_mean == 2)
    assert shadow.branch.num_batches_tracked.item() == 8
    assert shadow.independent.bias.item() == 2
    assert shadow.transient.item() == 5
    assert torch.all(live.branch.weight == 9)
