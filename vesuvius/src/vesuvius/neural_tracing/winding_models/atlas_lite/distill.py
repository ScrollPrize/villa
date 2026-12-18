"""Distillation of an atlas_surface checkpoint (the teacher) into AtlasLiteModel.

The teacher labels every voxel of every training cube, so the student gets a dense target for all three outputs:

    d_band   band: KL divergence from the teacher's band probability (0 when the student matches it)
    d_q      orientation tensor: squared error
    d_phi    phase: Huber error after removing one whole number of wraps per cube, so the student's integer level sets
             land on the teacher's while the wrap numbering stays free
    d_grad   phase differences between neighbouring 4^3-voxel cells: a local target with no per-cube offset (optional)

`direction` sets which way the student's phase must increase in each cube:

    "teacher"  the way the teacher's does. The teacher reads this from the content of the cube (a mirrored cube gives
               the mirrored phase), and an untrained student does not find that cue quickly.
    "frame"    toward + on the axis the teacher's phase changes along most. The direction then follows from the sheet
               orientation in the cube's own frame and needs no cue. Ill-defined where sheets run diagonally to
               two axes or turn through a right angle inside the cube.
    "free"     either way, cube by cube, whichever is closer.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.train import build_v9_model

TEACHER_KEYS = ("band", "Q", "phi_192")


def load_v9_checkpoint(ckpt_path: str | Path) -> tuple[torch.nn.Module, int]:
    """AtlasV9Model on the CPU with the checkpoint's own architecture settings and its EMA weights; returns (model, step)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_v9_model(ck["cfg"], init_backbone="none", grad_checkpointing=False)
    weights = ck["ema_model"] if "ema_model" in ck else ck["model"]
    model.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in weights.items()})
    return model, int(ck["step"])


def load_teacher(ckpt_path: str | Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    """Frozen AtlasV9Model with the checkpoint's own architecture settings and its EMA weights; returns (model, step)."""
    model, step = load_v9_checkpoint(ckpt_path)
    model = model.to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        model.enable_channels_last_3d()
    return model, step


@torch.no_grad()
def teacher_outputs(teacher: torch.nn.Module, ct: torch.Tensor, *, chunk: int) -> dict[str, torch.Tensor]:
    """The teacher's band logits, Q and phi_192 for a batch, computed `chunk` cubes at a time, as fp32."""
    outs = [teacher(ct[i : i + chunk]) for i in range(0, ct.shape[0], chunk)]
    return {k: torch.cat([o[k].float() for o in outs]) for k in TEACHER_KEYS}


DIRECTIONS = ("teacher", "frame", "free")


def frame_direction_sign(phi: torch.Tensor) -> torch.Tensor:
    """Per cube, +1 if `phi` (B, 1, D, H, W) increases toward + on the axis it changes along most, else -1."""
    slopes = torch.stack([torch.diff(phi, dim=d).mean(dim=(1, 2, 3, 4)) for d in (2, 3, 4)], dim=1)
    main = slopes.abs().argmax(dim=1, keepdim=True)
    return torch.where(slopes.gather(1, main) < 0, -1.0, 1.0).reshape(-1, 1, 1, 1, 1)


def phase_difference_loss(phi_s: torch.Tensor, phi_t: torch.Tensor, *, cell: int = 4, beta: float = 0.05) -> torch.Tensor:
    """Huber error between the two phases' differences across neighbouring `cell`^3-voxel cells, summed over the axes."""
    a, b = F.avg_pool3d(phi_s, cell), F.avg_pool3d(phi_t, cell)
    return sum(F.smooth_l1_loss(torch.diff(a, dim=d), torch.diff(b, dim=d), beta=beta) for d in (2, 3, 4))


def distill_loss(
    out: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    *,
    direction: str = "teacher",
    grad_weight: float = 0.0,
    q_weight: float = 2.0,
    beta: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Total distillation loss and its parts (`d_band`, `d_q`, `d_phi`, `d_grad`) plus `d_phi_mae` (wraps),
    `d_band_iou` and `d_flip` (share of cubes scored against the teacher's phase with its direction reversed)."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    phi_s = out["phi_192"].float()
    phi_t = target["phi_192"]
    sign = frame_direction_sign(phi_t) if direction == "frame" else torch.ones_like(phi_t[:, :, :1, :1, :1])

    def phase_error(phi_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = phi_s - phi_t
        err = diff - diff.detach().mean(dim=(1, 2, 3, 4), keepdim=True).round()
        return F.smooth_l1_loss(err, torch.zeros_like(err), beta=beta, reduction="none").mean(dim=(1, 2, 3, 4)), err

    per_cube, err = phase_error(sign * phi_t)
    if direction == "free":
        per_cube_rev, err_rev = phase_error(-phi_t)
        closer_reversed = per_cube_rev.detach() < per_cube.detach()
        per_cube = torch.where(closer_reversed, per_cube_rev, per_cube)
        err = torch.where(closer_reversed.reshape(-1, 1, 1, 1, 1), err_rev, err)
        sign = torch.where(closer_reversed.reshape(-1, 1, 1, 1, 1), -1.0, 1.0)
    flipped = sign.reshape(-1) < 0
    d_phi = per_cube.mean()
    d_grad = phase_difference_loss(phi_s, sign * phi_t) if grad_weight > 0 else phi_s.new_zeros(())

    logits = out["band"].float()
    prob_t = target["band"].sigmoid()
    floor = F.binary_cross_entropy(prob_t, prob_t)           # the teacher's own entropy: the least any student can score
    d_band = F.binary_cross_entropy_with_logits(logits, prob_t) - floor
    on_s, on_t = logits > 0, prob_t > 0.5
    iou = (on_s & on_t).sum() / (on_s | on_t).sum().clamp_min(1)

    d_q = (out["Q"].float() - target["Q"]).square().sum(dim=1).mean()
    total = d_band + q_weight * d_q + d_phi + grad_weight * d_grad
    return total, {"d_band": d_band, "d_q": d_q, "d_phi": d_phi, "d_grad": d_grad, "d_phi_mae": err.detach().abs().mean(), "d_band_iou": iou,
                   "d_flip": flipped.float().mean()}
