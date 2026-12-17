"""The 3D decoder loader must refuse a checkpoint whose keys do not match the model,
unless ALLOW_PARTIAL_CHECKPOINT=1."""

import logging
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model_resnet3d_3d_decoder as decoder  # noqa: E402

CPU = torch.device("cpu")
NUM_FRAMES = 8


def _save(tmp_path, name, state_dict):
    path = tmp_path / name
    torch.save({"state_dict": state_dict}, path)
    return str(path)


@pytest.fixture(scope="module")
def state_dict():
    torch.manual_seed(0)
    model = decoder.RegressionModel(with_norm=False).eval()
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_matching_checkpoint_loads_without_warnings(state_dict, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    decoder.load_model(_save(tmp_path, "good.pth", state_dict), CPU, num_frames=NUM_FRAMES)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("label", ["all_keys_renamed", "other_family_linear"])
def test_mismatched_checkpoint_is_refused(state_dict, tmp_path, label):
    if label == "all_keys_renamed":
        bad = {"net." + k: v for k, v in state_dict.items()}
    else:
        bad = {"foo.weight": torch.zeros(3, 3)}
    with pytest.raises(RuntimeError, match="does not match the model"):
        decoder.load_model(_save(tmp_path, label + ".pth", bad), CPU, num_frames=NUM_FRAMES)


def test_allow_partial_checkpoint_restores_the_old_behaviour(state_dict, tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PARTIAL_CHECKPOINT", "1")
    bad = {"foo.weight": torch.zeros(3, 3)}
    decoder.load_model(_save(tmp_path, "partial.pth", bad), CPU, num_frames=NUM_FRAMES)
