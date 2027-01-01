import os
import pickle
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("timesformer_pytorch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_resnet3d  # noqa: E402
import model_resnet3d_3d_decoder  # noqa: E402
import model_timesformer  # noqa: E402


class _RunsOnLoad:
    def __reduce__(self):
        return (os.getcwd, ())


@pytest.mark.parametrize("module", [model_resnet3d, model_resnet3d_3d_decoder, model_timesformer])
def test_checkpoint_load_does_not_run_pickled_code(module, tmp_path):
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": {}, "extra": _RunsOnLoad()}, path)

    with pytest.raises(pickle.UnpicklingError):
        module.load_model(str(path), torch.device("cpu"))
