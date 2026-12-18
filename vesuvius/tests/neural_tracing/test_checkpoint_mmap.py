import torch

from vesuvius.neural_tracing.inference.displacement_helpers import load_checkpoint_config
from vesuvius.neural_tracing.nets.models import torch_load_mapped


def _checkpoint():
    return {"model": {"w": torch.arange(6.0)}, "optimizer": {"m": torch.ones(6)}, "config": {"in_channels": 8}}


def test_mapped_load_reads_zip_checkpoints(tmp_path):
    path = tmp_path / "ckpt.pth"
    torch.save(_checkpoint(), path)
    loaded = torch_load_mapped(path)
    assert torch.equal(loaded["model"]["w"], torch.arange(6.0))
    assert loaded["config"] == {"in_channels": 8}
    assert load_checkpoint_config(path)[0] == {"in_channels": 8}


def test_mapped_load_falls_back_for_legacy_checkpoints(tmp_path):
    path = tmp_path / "legacy.pth"
    torch.save(_checkpoint(), path, _use_new_zipfile_serialization=False)
    loaded = torch_load_mapped(path)
    assert torch.equal(loaded["optimizer"]["m"], torch.ones(6))
    assert load_checkpoint_config(path)[0] == {"in_channels": 8}
