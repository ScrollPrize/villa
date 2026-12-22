"""Inference-only legacy support for https://huggingface.co/scrollprize/winding_surface_model."""
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.patch_grow import (
    GrowConfig,
    GrowResult,
    grow_surface_from_seed,
    load_surface_model,
)
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.surface_model import (
    AtlasSurfaceModel,
    compute_surface_valid_mask,
)
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.winding_model import (
    AtlasWindingModel,
)

__all__ = [
    "AtlasSurfaceModel",
    "AtlasWindingModel",
    "GrowConfig",
    "GrowResult",
    "compute_surface_valid_mask",
    "grow_surface_from_seed",
    "load_surface_model",
]
