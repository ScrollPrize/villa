from types import SimpleNamespace

import pytest
import torch

from vesuvius.models.training.train import BaseTrainer


class _StopAfterValidationStep(Exception):
    pass


class _Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class _Trainer(BaseTrainer):
    """Runs the real BaseTrainer.train() loop for one step and records the
    mode of the model handed to the first validation step."""

    def __init__(self, mae: bool, ckpt_dir):
        mgr = SimpleNamespace(
            gpu_ids=None,
            use_ddp=False,
            targets={"mae": {"out_channels": 1}},
            model_name="test",
            gradient_accumulation=1,
            early_stopping_patience=0,
            max_epoch=1,
            max_steps_per_epoch=1,
            max_val_steps_per_epoch=1,
            val_every_n=1,
            verbose=False,
            save_gifs=False,
            wandb_project=None,
        )
        super().__init__(mgr=mgr, verbose=False)
        if mae:
            self._is_mae_training = True
        self.ckpt_dir = str(ckpt_dir)
        self.val_model_training = None

    def _initialize_training(self):
        model = _Probe()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        batch = {"image": torch.zeros(1, 1, 4, 4, 4)}
        return {
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "is_per_iteration_scheduler": False,
            "loss_fns": {"mae": []},
            "scaler": self._get_scaler("cpu", use_amp=False),
            "train_dataset": [batch],
            "val_dataset": [batch],
            "train_dataloader": [batch],
            "val_dataloader": [batch],
            "train_indices": [0],
            "val_indices": [0],
            "use_amp": False,
            "start_epoch": 0,
            "ckpt_dir": self.ckpt_dir,
            "model_ckpt_dir": self.ckpt_dir,
        }

    def _initialize_wandb(self, *args, **kwargs):
        return None

    def _train_step(self, model, data_dict, *args, **kwargs):
        image = data_dict["image"]
        return model.weight.sum(), {"mae": 0.0}, image, {"mae": image}, {"mae": image}, True

    def _validation_step(self, model, data_dict, loss_fns, use_amp):
        self.val_model_training = model.training
        raise _StopAfterValidationStep()


@pytest.mark.parametrize("mae, expected_training", [(True, True), (False, False)])
def test_mae_trainers_validate_in_train_mode(tmp_path, mae, expected_training):
    # MAE trainers (primus_mae, unet_mae) set _is_mae_training so that validation
    # masks the input like training does; other trainers validate in eval mode.
    trainer = _Trainer(mae=mae, ckpt_dir=tmp_path)
    with pytest.raises(_StopAfterValidationStep):
        trainer.train()
    assert trainer.val_model_training is expected_training
