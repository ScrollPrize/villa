"""Transport detached predictions between overlapping Atlas crops, in ZYX order."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def sheet_position(phi):
    """Full-resolution position independent of phase sign and whole-turn numbering."""
    return torch.cos(math.tau * phi.float())


def periodic_position(phi):
    # Pool AFTER taking the cosine. Averaging unwrapped phase near a slip
    # would place a fictitious sheet at the midpoint of two predictions.
    return F.avg_pool3d(sheet_position(phi), 2)


@torch.no_grad()
def prediction_features(out, ct):
    """B x 3 x half-size. Invariant to phi -> +/-phi + integer."""
    valid = F.avg_pool3d((ct != 0).float().reshape_as(out["band"]), 2) == 1
    band = F.avg_pool3d(out["band"].float().sigmoid(), 2)
    return torch.cat((periodic_position(out["phi_192"]), band, valid), dim=1) * valid


def overlap(side, shift):
    """Matched target and source slices. Shift is source origin minus target origin."""
    if len(shift) != 3 or any(abs(x) >= side for x in shift):
        raise ValueError(f"No overlap for side={side}, shift={shift}")
    def slices(offset):
        return tuple(slice(max(x, 0), side + min(x, 0)) for x in offset)
    return slices(shift), slices([-x for x in shift])


def add_neighbor(target, source, shift_zyx):
    """Accumulate a CZYX prediction. The displacement is in native voxels."""
    if any(x % 2 for x in shift_zyx):
        raise ValueError("Neighbor origins must share the same half-resolution grid")
    dst, src = overlap(target.shape[-1], [x // 2 for x in shift_zyx])
    target[(slice(None), *dst)] += source[(slice(None), *src)]


@torch.no_grad()
def training_condition(batch, ct, ema_model):
    """At most one teacher crop per minibatch. Run it before retaining student activations."""
    condition = torch.zeros((len(ct), 3, *(n // 2 for n in ct.shape[-3:])), device=ct.device)
    if not batch.get("mv_has_pair", False):
        return condition
    if ema_model is None or ema_model.training:
        raise ValueError("Neighbor training requires an eval-mode EMA")
    source = batch["mv_ct_pair"].to(ct.device, non_blocking=True)
    features = prediction_features(ema_model(source), source)
    add_neighbor(condition[int(batch["mv_cube_idx"])], features[0], batch["mv_shift_zyx"].tolist())
    return condition


def overlap_loss(phi, condition):
    """Small periodic disagreement penalty on the teacher's predicted bands.

    Normalize per cube, then average the entire batch including CT-only cubes.
    Each DDP rank therefore contributes the same weight per conditioned cube.
    """
    weights = condition[:, 1:2].square()
    error = (periodic_position(phi) - condition[:, :1]).abs()
    return ((error * weights).flatten(1).sum(1) / weights.flatten(1).sum(1).clamp_min(1)).mean()
