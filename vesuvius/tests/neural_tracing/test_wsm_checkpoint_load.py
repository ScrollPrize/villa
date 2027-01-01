import os
import pickle
import sys
from pathlib import Path

import pytest
import torch

# The wsm models need the dinovol_2 package from dinovol/ (see wsm/backbone.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "dinovol"))

from vesuvius.neural_tracing.winding_models.wsm.surface_decoder.grow import _load_coarse3_head  # noqa: E402


class _RunsOnLoad:
    def __reduce__(self):
        return (os.getcwd, ())


def test_surface_decoder_checkpoint_load_does_not_run_pickled_code(tmp_path):
    ckpt = tmp_path / "decoder.pt"
    torch.save({"cfg": {}, "model": {}, "extra": _RunsOnLoad()}, ckpt)

    with pytest.raises(pickle.UnpicklingError):
        _load_coarse3_head(ckpt, torch.device("cpu"))
