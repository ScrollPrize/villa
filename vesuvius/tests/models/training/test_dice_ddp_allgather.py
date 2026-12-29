"""Compare batch Dice losses and model gradients against full-batch training."""

from __future__ import annotations

import faulthandler
import os
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from vesuvius.models.training.loss.nnunet_losses import (
    MemoryEfficientSoftDiceLoss,
    SoftDiceLoss,
)


requires_gloo = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="requires torch.distributed with the gloo backend",
)

WORLD = 2
# One passing test takes a few seconds. A worker waiting for its peer fails
# after PEER_TIMEOUT_S, a worker blocked anywhere else prints its stack and
# exits after WORKER_DUMP_S, and the parent stops waiting after JOIN_TIMEOUT_S.
PEER_TIMEOUT_S = 60
WORKER_DUMP_S = 60
JOIN_TIMEOUT_S = 120
LOSSES = {"soft": SoftDiceLoss, "memory_efficient": MemoryEfficientSoftDiceLoss}


def _batch():
    generator = torch.Generator().manual_seed(0)
    probabilities = torch.rand(4, 3, 8, 8, generator=generator)
    labels = torch.randint(0, 3, (4, 1, 8, 8), generator=generator)
    return probabilities, labels


def _loss(name, ddp):
    return LOSSES[name](apply_nonlin=None, batch_dice=True, do_bg=False, smooth=1.0, ddp=ddp)


def _rank_half(rank, tensor):
    half = tensor.shape[0] // WORLD
    return tensor[rank * half:(rank + 1) * half]


def _model():
    torch.manual_seed(42)
    return torch.nn.Conv2d(3, 3, kernel_size=1, bias=False)


def _worker(rank, name, init_file, out_prefix):
    faulthandler.dump_traceback_later(WORKER_DUMP_S, exit=True)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=PEER_TIMEOUT_S),
    )
    try:
        probabilities, labels = _batch()
        model = DistributedDataParallel(_model())
        local = model(_rank_half(rank, probabilities)).softmax(dim=1)
        loss = _loss(name, ddp=True)(local, _rank_half(rank, labels))
        loss.backward()
        torch.save({"loss": loss.detach(), "grad": model.module.weight.grad}, f"{out_prefix}.{rank}")
        # The model holds the process group. Drop it first, so the group is
        # torn down by destroy_process_group and not at interpreter shutdown.
        del loss, local, model
    finally:
        dist.destroy_process_group()
    # The result is on disk. Leave without interpreter shutdown, where the
    # remaining native threads can block the exit.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _run_workers(name, init_file, out_prefix):
    context = mp.spawn(_worker, args=(name, init_file, out_prefix), nprocs=WORLD, join=False)
    deadline = time.monotonic() + JOIN_TIMEOUT_S
    try:
        while not context.join(timeout=1.0):
            if time.monotonic() > deadline:
                alive = [rank for rank, process in enumerate(context.processes) if process.is_alive()]
                pytest.fail(f"workers of rank {alive} still running after {JOIN_TIMEOUT_S} s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()


@requires_gloo
@pytest.mark.parametrize("name", sorted(LOSSES))
def test_batch_dice_under_ddp_matches_one_process(tmp_path, name):
    probabilities, labels = _batch()
    model = _model()
    reference = _loss(name, ddp=False)(model(probabilities).softmax(dim=1), labels)
    reference.backward()

    out_prefix = str(tmp_path / "rank")
    _run_workers(name, str(tmp_path / "process_group"), out_prefix)

    for rank in range(WORLD):
        result = torch.load(f"{out_prefix}.{rank}")
        torch.testing.assert_close(result["loss"], reference.detach())
        torch.testing.assert_close(result["grad"], model.weight.grad)


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_batch_dice_without_process_group(name):
    probabilities, labels = _batch()
    probabilities.requires_grad_(True)
    reference = _loss(name, ddp=False)(probabilities, labels)
    actual = _loss(name, ddp=True)(probabilities, labels)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, probabilities), torch.autograd.grad(reference, probabilities)
    )
