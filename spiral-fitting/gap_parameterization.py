"""Stable lower-bounded parameterisation for inter-winding gaps."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F


# d(log gap)/d(effective_latent) at zero latent: the gap's relative
# sensitivity to its latent where the gap equals the nominal spacing.
GAP_LOG_SLOPE_AT_IDENTITY = 200.0
DR_PARAMETER_SCALE = 12.0


def inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse of softplus for strictly positive values."""
    result = torch.empty_like(value)
    large = value > 20.0
    result[large] = value[large]
    result[~large] = torch.log(torch.expm1(value[~large]))
    return result


def calibrated_gap_softplus_scale(
    nominal_dr: float,
    min_gap: float,
    bias: float,
) -> float:
    """Softplus scale giving ``d(log gap)/d(effective_latent)`` of 200 at zero latent.

    The transform's effective latent value already includes
    ``model_gap_expander_lr_scale``; this scale fixes the gap's relative
    sensitivity to it at the identity, where the gap equals the nominal
    spacing, so the absolute slope there is GAP_LOG_SLOPE_AT_IDENTITY times
    ``nominal_dr``.
    """
    if not (0.0 < min_gap < nominal_dr):
        raise ValueError(
            "model_gap_expander_min_gap must be positive and smaller than "
            "model_initial_dr_per_winding")
    softplus_bias = math.log1p(math.exp(-abs(bias))) + max(bias, 0.0)
    sigmoid_bias = 1.0 / (1.0 + math.exp(-bias))
    return (
        GAP_LOG_SLOPE_AT_IDENTITY
        * nominal_dr / (nominal_dr - min_gap)
        * softplus_bias / sigmoid_bias
    )


@functools.lru_cache(maxsize=None)
def _bias_and_softplus(bias: float, device: torch.device, dtype: torch.dtype):
    # Built once per (bias, device, dtype): new_tensor(bias) on every call is
    # a blocking host-to-device copy on CUDA/HIP.  Built outside inference
    # mode so a first call from a metrics pass still serves training.
    with torch.inference_mode(False):
        bias_tensor = torch.tensor(bias, device=device, dtype=dtype)
        return bias_tensor, F.softplus(bias_tensor)


def lower_bounded_gap(
    effective_latent: torch.Tensor,
    dr_per_winding: torch.Tensor,
    min_gap: float,
    bias: float,
    softplus_scale: float,
) -> torch.Tensor:
    """Map an unconstrained latent value to ``[min_gap, +inf)``.

    A zero latent maps exactly to ``dr_per_winding``.  ``F.softplus`` is
    stable for large positive inputs, so the positive tail grows linearly
    instead of exponentially.
    """
    bias_tensor, denominator = _bias_and_softplus(
        bias, effective_latent.device, effective_latent.dtype)
    ratio = F.softplus(
        bias_tensor + softplus_scale * effective_latent) / denominator
    return min_gap + (dr_per_winding - min_gap) * ratio


def inverse_lower_bounded_gap(
    gap: torch.Tensor,
    dr_per_winding: torch.Tensor,
    min_gap: float,
    bias: float,
    softplus_scale: float,
) -> torch.Tensor:
    """The effective latent whose lower_bounded_gap is ``gap`` (> min_gap).

    Computed in ``gap``'s dtype; pass float64 for an accurate inverse.
    """
    dtype = gap.dtype
    ratio = (gap - min_gap) / (dr_per_winding.to(dtype) - min_gap)
    softplus_bias = F.softplus(torch.tensor(bias, dtype=dtype, device=gap.device))
    return (inverse_softplus(ratio * softplus_bias) - bias) / softplus_scale


GAP_SMOOTHNESS_NORMS = ("l2", "l1")
# Charbonnier width of the "l1" norm, in voxels of gap: differences well above
# it are penalised by their absolute value, smaller ones quadratically.
GAP_SMOOTHNESS_L1_EPSILON = 0.05


def gap_smoothness_penalty(
    effective_latents: torch.Tensor,
    dr_per_winding: torch.Tensor,
    min_gap: float,
    bias: float,
    softplus_scale: float,
    norm: str = "l2",
) -> torch.Tensor:
    """Mean penalty on the difference in gap between adjacent lattice nodes.

    ``effective_latents`` is the gap lattice ``[..., num_z, num_strip]`` as
    the transform samples it (pinned and scaled logits); its nodes' gaps, in
    voxels, are differenced along z and along the unrolled angle strip (which
    runs on from one winding into the next at the same angle).  ``"l2"`` is
    the mean squared difference; ``"l1"`` is a total variation, the mean of
    ``sqrt(d^2 + eps^2) - eps`` with ``eps = GAP_SMOOTHNESS_L1_EPSILON``.  The
    mean is over all edges of both directions, so the value does not depend
    on the lattice size.
    """
    check_gap_smoothness_norm(norm)
    gaps = lower_bounded_gap(
        effective_latents, dr_per_winding, min_gap, bias, softplus_scale)
    total = gaps.new_zeros([])
    count = 0
    for dim in (-2, -1):
        size = gaps.shape[dim]
        if size < 2:
            continue
        difference = gaps.narrow(dim, 1, size - 1) - gaps.narrow(dim, 0, size - 1)
        total = total + gap_smoothness_cost(difference, norm).sum()
        count += difference.numel()
    return total / max(count, 1)


def check_gap_smoothness_norm(norm: str) -> None:
    if norm not in GAP_SMOOTHNESS_NORMS:
        raise ValueError(
            f"gap smoothness norm must be one of {GAP_SMOOTHNESS_NORMS}, "
            f"got {norm!r}")


def gap_smoothness_cost(difference: torch.Tensor, norm: str) -> torch.Tensor:
    """Elementwise cost of a difference in voxels: ``d^2`` ("l2") or the
    smoothed absolute value ``sqrt(d^2 + eps^2) - eps`` ("l1", eps =
    GAP_SMOOTHNESS_L1_EPSILON)."""
    if norm == "l2":
        return difference.square()
    return (torch.sqrt(difference.square() + GAP_SMOOTHNESS_L1_EPSILON ** 2)
            - GAP_SMOOTHNESS_L1_EPSILON)


def gap_fine_residual_penalty(
    effective_latents: torch.Tensor,
    coarse_latents: torch.Tensor | None,
    dr_per_winding: torch.Tensor,
    min_gap: float,
    bias: float,
    softplus_scale: float,
    norm: str = "l2",
) -> torch.Tensor:
    """Mean cost (gap_smoothness_cost) over the lattice nodes of how far, in
    voxels of gap, the full lattice ``effective_latents`` moves each gap from
    the one its coarse level alone gives (``coarse_latents``, the same nodes
    pinned and scaled the same way; None: no coarse level, so the reference
    is the nominal spacing). Measured on gaps rather than on the fine logits
    so it is in the same units as the other gap penalties and charges a
    logit residual by what it does: near the minimum gap, where the
    lower-bounded map is flat, a large residual moves a gap little."""
    check_gap_smoothness_norm(norm)
    gaps = lower_bounded_gap(
        effective_latents, dr_per_winding, min_gap, bias, softplus_scale)
    if coarse_latents is None:
        reference = dr_per_winding
    else:
        reference = lower_bounded_gap(
            coarse_latents, dr_per_winding, min_gap, bias, softplus_scale)
    return gap_smoothness_cost(gaps - reference, norm).mean()


def lower_bounded_dr(raw_logit: torch.Tensor, min_gap: float) -> torch.Tensor:
    """Keep the global nominal winding spacing above the local gap floor."""
    return min_gap + F.softplus(raw_logit * DR_PARAMETER_SCALE)


def initial_dr_logit(initial_dr: float, min_gap: float) -> torch.Tensor:
    """Return a raw scalar whose lower-bounded spacing is ``initial_dr``."""
    residual = torch.tensor(initial_dr - min_gap, dtype=torch.float32)
    if float(residual) <= 0.0:
        raise ValueError(
            "model_initial_dr_per_winding must exceed "
            "model_gap_expander_min_gap")
    return inverse_softplus(residual) / DR_PARAMETER_SCALE
