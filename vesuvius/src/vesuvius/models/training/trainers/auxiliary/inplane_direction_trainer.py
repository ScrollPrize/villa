"""Trainer for in-plane direction auxiliary targets."""

from __future__ import annotations

import numpy as np
import torch

from ...auxiliary_tasks.aux_inplane_direction import compute_inplane_direction
from .base_aux_trainer import BaseAuxTrainer


class InplaneDirectionTrainer(BaseAuxTrainer):
    """Trainer that derives in-plane direction fields from segmentation masks."""

    SUPPORTED_TASK_TYPE = "inplane_direction"

    def _compute_aux_tensor(self, aux_name, target_cfg, sample, *, is_training):
        source_tensor = self._get_source_tensor(sample, target_cfg)
        if source_tensor is None:
            return None

        source_np = source_tensor.detach().cpu().numpy()
        if source_np.ndim < 3:
            return None

        if aux_name in self._active_aux_targets:
            source_name = target_cfg["source_target"]
            ignores = [self._resolve_target_ignore_value(source_name)] + [
                (loss_cfg.get("kwargs") or {}).get("ignore_index", loss_cfg.get("ignore_index"))
                for loss_cfg in self.mgr.targets[source_name].get("losses") or []
            ]
            for ignore in ignores:
                if (ignore is not None and float(ignore) != 0
                        and self._make_ignore_mask(source_tensor[0], ignore).any()):
                    # Unknown geometry can also change the direction at neighboring voxels.
                    raise ValueError(
                        f"Cannot generate '{aux_name}' from '{source_name}': the source contains "
                        f"its ignore label {ignore}. In-plane directions require known geometry."
                    )

        binary_mask = (source_np[0] > 0).astype(np.uint8)
        is_2d = source_np.ndim == 3
        aux_np = compute_inplane_direction(
            binary_mask,
            is_2d,
            compute_from=str(target_cfg.get("compute_from", "sdt")).lower(),
            grad_sigma=float(target_cfg.get("grad_sigma", 1.0)),
            tensor_sigma=float(target_cfg.get("tensor_sigma", 1.5)),
            ignore_index=target_cfg.get("ignore_index", -100),
        )
        aux_np = np.ascontiguousarray(aux_np, dtype=np.float32)
        return torch.from_numpy(aux_np)
