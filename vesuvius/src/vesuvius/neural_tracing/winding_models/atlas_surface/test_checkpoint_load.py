"""`load_atlas_checkpoint` maps checkpoint files, and reads files that can't be mapped."""
from __future__ import annotations

import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume import load_atlas_checkpoint
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model


@pytest.mark.parametrize("zip_format", [True, False])
def test_same_weights_from_both_file_formats(tmp_path, capsys, zip_format):
    torch.manual_seed(0)
    want = AtlasV9Model(init_backbone="none").state_dict()
    path = tmp_path / "model.pt"
    torch.save({"model": want, "cfg": {"ct_norm": "robust"}, "step": 7}, path, _use_new_zipfile_serialization=zip_format)
    model, meta = load_atlas_checkpoint(path, torch.device("cpu"))
    assert meta["step"] == 7 and meta["ct_norm"] == "robust"
    assert ("with mmap failed" in capsys.readouterr().out) == (not zip_format)
    got = model.state_dict()
    assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)
