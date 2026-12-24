"""OneCycle must honour the explicit backbone ratio in every phase."""
import pytest
import torch

from vesuvius.ink_detection.training.optimizers import create_training_optimizer
from vesuvius.ink_detection.training.train import create_training_scheduler
from .test_training_numerics import _EncoderDecoder, _training_mapping, _training_config


@pytest.mark.parametrize("ratio", [0.0, 0.25, 1.0, 1.5])
def test_onecycle_encoder_ratio_through_cycle(ratio):
    cfg = _training_mapping()
    cfg["model_config"]["pretrained_backbone"] = "/weights.pth"
    cfg.update(encoder_lr_mult=ratio, learning_rate=.01,
               scheduler=dict(name="one_cycle", max_lr=.03, total_steps=6))
    config = _training_config(cfg)
    model = _EncoderDecoder()
    opt = create_training_optimizer(model, config)
    sched = create_training_scheduler(opt, config)
    assert len(opt.param_groups) == (1 if ratio == 1 else 2)
    for _ in range(6):
        assert opt.param_groups[-1]["lr"] == pytest.approx(opt.param_groups[0]["lr"] * ratio)
        opt.step()
        sched.step()
