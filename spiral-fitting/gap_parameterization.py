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
