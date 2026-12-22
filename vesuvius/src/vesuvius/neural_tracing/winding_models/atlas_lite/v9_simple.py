"""The regular model with the lite phase heads.

`AtlasV9SimplePhase` keeps an `AtlasV9Model`'s trunk, decoder, band head and orientation head, and replaces its phase
output stack (three phase heads at 1/8, 1/4 and 1/2 resolution, the circular alignment and the pooled phasor head) with
the two lite heads: a coarse ramp read from the decoder's 1/8-resolution features and a full-resolution detail limited
to +-`detail_max` wraps. Outputs have the same names as `AtlasLiteModel`'s, so the lite losses, distillation and
validation apply unchanged.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from vesuvius.neural_tracing.winding_models.atlas_lite.model import read_phase
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model

PHASE_STACK = ("phi_24", "delta_phi_48", "delta_phi_96", "phasor")
# Backbone weights that only the backbone's own pretraining used. They take no part in this forward pass, so they are
# frozen: multi-GPU training refuses weights that never receive a gradient.
UNUSED_BACKBONE = ("mask_token", "local_cls_norm.")
RAMP_INITS = ("pyramid", "fresh")


class AtlasV9SimplePhase(nn.Module):
    """`v9` with its phase stack removed and the lite ramp and detail heads added.

    ramp_init "pyramid" starts the ramp from the weights of the removed 1/8-resolution phase head, which reads the
    same features; "fresh" starts it untrained. The detail head starts at zero either way.
    """

    def __init__(self, v9: AtlasV9Model, *, detail_max: float = 0.5, ramp_init: str = "pyramid"):
        super().__init__()
        if v9.decoder_96_only:
            raise ValueError("AtlasV9SimplePhase needs the full-resolution decoder stage (decoder_96_only=False)")
        if ramp_init not in RAMP_INITS:
            raise ValueError(f"ramp_init must be one of {RAMP_INITS}, got {ramp_init!r}")
        coarse = v9.heads["phi_24"]
        self.ramp = nn.Conv3d(coarse.in_channels, 1, 1)
        nn.init.zeros_(self.ramp.bias)
        if ramp_init == "pyramid":
            with torch.no_grad():
                self.ramp.weight.copy_(coarse.weight)
        else:
            nn.init.normal_(self.ramp.weight, std=0.01)
        self.detail = nn.Conv3d(v9.heads["band"].in_channels, 1, 1)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.detail.bias)
        self.detail_max = float(detail_max)
        for name in PHASE_STACK:
            if name in v9.heads:
                del v9.heads[name]
        v9.pooled_phasor_grid = 0
        self._unused = [p for n, p in v9.backbone.named_parameters() if n.startswith(UNUSED_BACKBONE)]
        for p in self._unused:
            p.requires_grad_(False)
        self.v9 = v9

    def pretrained_parameters(self) -> list[nn.Parameter]:
        """The weights that came with `v9` and take part in the forward pass (everything but the two new heads)."""
        unused = {id(p) for p in self._unused}
        return [p for p in self.v9.parameters() if id(p) not in unused]

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        x, _, (y_24, _, _, feat) = self.v9.decode(ct)
        return {
            "band": self.v9.heads["band"](feat).float(),
            "Q": self.v9.heads["Q"](feat).float(),
            **read_phase(self.ramp, self.detail, self.detail_max, feat, y_24, tuple(x.shape[2:])),
        }


def build_v9_simple(ckpt: str | Path, detail_max: float = 0.5, ramp_init: str = "pyramid") -> AtlasV9SimplePhase:
    """`AtlasV9SimplePhase` on the EMA weights of the atlas_surface checkpoint `ckpt`."""
    from vesuvius.neural_tracing.winding_models.atlas_lite.distill import load_v9_checkpoint

    v9, _ = load_v9_checkpoint(ckpt)
    if torch.cuda.is_available():
        v9.enable_channels_last_3d()
    return AtlasV9SimplePhase(v9, detail_max=detail_max, ramp_init=ramp_init)
