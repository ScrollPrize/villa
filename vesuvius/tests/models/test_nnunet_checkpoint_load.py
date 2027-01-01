import os
import pickle

import numpy as np
import pytest
import torch

from vesuvius.utils.models.load_nnunet_model import load_model_from_checkpoint


class _RunsOnLoad:
    def __reduce__(self):
        return (os.getcwd, ())


def test_nnunet_checkpoint_with_numpy_scalars_loads(tmp_path):
    from vesuvius.utils.models.load_nnunet_model import _load_checkpoint

    path = tmp_path / "checkpoint.pth"
    torch.save({"network_weights": {"w": torch.ones(2)}, "logging": [np.float32(0.5), np.float64(0.25)]}, path)

    checkpoint = _load_checkpoint(path)

    assert torch.equal(checkpoint["network_weights"]["w"], torch.ones(2))
    assert checkpoint["logging"] == [0.5, 0.25]


def test_checkpoint_load_does_not_run_pickled_code(tmp_path):
    path = tmp_path / "checkpoint.pth"
    torch.save({"extra": _RunsOnLoad()}, path)

    with pytest.raises(pickle.UnpicklingError):
        load_model_from_checkpoint(path, device="cpu")
