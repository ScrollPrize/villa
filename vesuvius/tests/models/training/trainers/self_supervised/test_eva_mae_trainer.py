from pathlib import Path

import pytest
import torch

import vesuvius
from vesuvius.models.configuration.config_manager import ConfigManager
from vesuvius.models.training.trainers.self_supervised.train_eva_mae import TrainEVAMAE

CONFIG_DIR = Path(vesuvius.__file__).parent / "models" / "configuration"


def _make_trainer(cfg_path):
    mgr = ConfigManager(verbose=False)
    mgr.load_config(str(cfg_path))
    return mgr, TrainEVAMAE(mgr=mgr, verbose=False)


def test_shipped_config_learning_rate_is_used():
    mgr, trainer = _make_trainer(CONFIG_DIR / "self_supervised" / "train_eva_mae.yaml")
    optimizer = trainer._get_optimizer(torch.nn.Linear(2, 2))
    scheduler, _ = trainer._get_scheduler(optimizer)
    # end of the linear warmup = peak learning rate
    scheduler.step(trainer.warmup_duration_whole_net - 1)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3e-5)


def test_configured_optimizer_and_model_settings_are_used(tmp_path):
    cfg = tmp_path / "eva_mae.yaml"
    cfg.write_text(
        "tr_config:\n"
        "  patch_size: [128, 128, 128]\n"
        "  initial_lr: 1e-4\n"
        "  weight_decay: 0.01\n"
        "model_config:\n"
        "  architecture_type: primus_m\n"
        "  patch_embed_size: [16, 16, 16]\n"
        "  patch_drop_rate: 0.6\n"
        "  drop_path_rate: 0.1\n"
    )
    mgr, trainer = _make_trainer(cfg)
    optimizer = trainer._get_optimizer(torch.nn.Linear(2, 2))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    # Primus only supports an 8-voxel patch embedding
    assert list(mgr.model_config["patch_embed_size"]) == [8, 8, 8]
    assert mgr.model_config["patch_drop_rate"] == pytest.approx(0.6)
    assert mgr.model_config["drop_path_rate"] == pytest.approx(0.1)


def test_mae_defaults_apply_when_config_is_silent(tmp_path):
    cfg = tmp_path / "eva_mae.yaml"
    cfg.write_text(
        "tr_config:\n"
        "  patch_size: [64, 64, 64]\n"
        "model_config:\n"
        "  architecture_type: primus_m\n"
    )
    mgr, trainer = _make_trainer(cfg)
    optimizer = trainer._get_optimizer(torch.nn.Linear(2, 2))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(5e-2)
    assert list(mgr.model_config["patch_embed_size"]) == [8, 8, 8]
    assert mgr.model_config["patch_drop_rate"] == pytest.approx(0.75)
    assert mgr.model_config["drop_path_rate"] == pytest.approx(0.2)
