# Legacy Winding Models (Inference Only)

This package preserves **inference-only** loaders and volume/patch runners for
published Hugging Face checkpoints so the active `atlas_surface` v14 codebase
stays clean and focused. Training code for these legacy architectures is not
maintained here.

## Supported Legacy Checkpoints

### 1. `scrollprize/winding_surface_model` (`atlas_joint_192_v4_step9000.pt`)
Module: `vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4`

```python
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4 import (
    GrowConfig,
    grow_surface_from_seed,
    load_surface_model,
)

model = load_surface_model("atlas_joint_192_v4_step9000.pt", device="cuda")
```

Or run multi-patch surface growing from the CLI:

```bash
python -m vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.patch_grow --help
```

### 2. `scrollprize/winding_model_9um` (`ckpt_final.pth`)
Module: `vesuvius.neural_tracing.winding_models.legacy.winding_model_9um`

```bash
python -m vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.infer_winding_volume --help
python -m vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.merge_winding_field --help
python -m vesuvius.neural_tracing.winding_models.legacy.winding_model_9um.winding_centerlines --help
```
