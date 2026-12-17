"""Inference smoke tests for legacy scrollprize/winding_surface_model (atlas_joint_192_v4)."""
from __future__ import annotations

import torch

from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4 import (
    AtlasSurfaceModel,
    AtlasWindingModel,
    GrowConfig,
    load_surface_model,
)


def test_legacy_v4_model_constructs_and_runs_synthetic_inference():
    model = AtlasSurfaceModel(
        pretrained_atlas=False,
        embed_dim=16,
        coarse_grid=5,
        fine_grid=9,
        spacing=4.0,
        dim=128,
        heads=4,
        num_layers=1,
        refine_channels=32,
        refine_dilations=(1,),
        refine_radii=((-4.0, 0.0, 4.0),),
        refine_caps=(8.0,),
    ).eval()
    ct = torch.randint(1, 200, (1, 32, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        enc = model.encode_cube(ct)
    assert enc["band_p"].shape == (1, 1, 32, 32, 32)
    assert enc["phase"].shape == (1, 1, 32, 32, 32)
    assert enc["normal"].shape == (1, 3, 32, 32, 32)
    assert isinstance(GrowConfig(), GrowConfig)
    assert callable(load_surface_model)
