import functools
import os

import numpy as np
import scipy.ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro.distributions
from einops import rearrange

import flow_grad_smoothing
import gap_triton
import sample_spiral
from flow_fields import (
    BSplineCylindricalFlowField,
    BSplineFlowField,
    CartesianFlowField,
    CylindricalFlowField,
    smooth_z_component_grad_,
)
from gap_parameterization import (
    calibrated_gap_softplus_scale,
    gap_fine_residual_penalty,
    gap_smoothness_penalty,
    initial_dr_logit,
    lower_bounded_dr,
    lower_bounded_gap,
)
from geom_utils import expm_2x2, grid_sample_border, interp1d
from sample_spiral import get_bounding_windings, get_theta_and_radii


@functools.lru_cache(maxsize=None)
def _acw_flip_scale(device):
    # Cached so the ACW flip does not do a blocking host-to-device copy per
    # call; built outside inference mode so it is also usable for training.
    with torch.inference_mode(False):
        return torch.tensor([1., 1., -1.], device=device)


class IntegratedFlowDiffeomorphism(pyro.distributions.transforms.Transform):
    """The diffeomorphism a piecewise-stationary flow field integrates to.

    Each slab of the flow field is a stationary velocity field integrated for
    unit time with ``num_steps`` RK4 steps; the slabs compose in order (spiral
    -> slice), and the inverse runs them backwards in reverse order. The flow
    and diffeomorphism represent shifts in normalised units [0, 1] over the
    flow region.
    """

    domain = pyro.distributions.constraints.real_vector
    codomain = domain

    def __init__(self, flow_field, flow_min_corner_zyx, flow_max_corner_zyx, num_steps, solver, truncate_at_step=None, event_dim=0, cache_size=0):
        super().__init__(cache_size=cache_size)
        assert solver == 'rk4', solver
        self.flow_field = flow_field
        self.flow_min_corner_zyx = flow_min_corner_zyx
        self.flow_max_corner_zyx = flow_max_corner_zyx
        self.num_steps = num_steps
        self.solver = solver
        self.truncate_at_step = truncate_at_step
        self._event_dim = event_dim
        self._flow_range_zyx = self.flow_max_corner_zyx - self.flow_min_corner_zyx
        # Cached integrator closure. Built once per diffeomorphism instance
        # (one per training iteration), shared across forward and inverse
        # calls so per-iteration setup (e.g. trilinear LR->HR upsampling) is
        # amortised. A closure built under no_grad cannot route gradients to
        # the field parameters, so it is upgraded (rebuilt) if a later call
        # arrives with grad enabled.
        self._cached_integrator = None
        self._cached_integrator_grad_mode = False

    def _call(self, input_zyx, inverse=False):
        y = (input_zyx - self.flow_min_corner_zyx) / self._flow_range_zyx
        # truncate_at_step integrates only the first steps of every slab (the
        # warm-up ramp); the step size is always that of the full schedule.
        n_steps = self.num_steps if self.truncate_at_step is None else self.truncate_at_step
        h = (-1.0 if inverse else 1.0) / self.num_steps
        if self._cached_integrator is None or (torch.is_grad_enabled() and not self._cached_integrator_grad_mode):
            self._cached_integrator = self.flow_field.get_integrator()
            self._cached_integrator_grad_mode = torch.is_grad_enabled()
        if n_steps > 0:
            # Every slab's RK4 walk runs as ONE autograd node on CUDA (see
            # flow_triton); the eager fallback composes one node per slab.
            orig_shape = y.shape
            y = self._cached_integrator(y.reshape(-1, 3), h, n_steps, reverse=inverse).view(orig_shape)
        return y * self._flow_range_zyx + self.flow_min_corner_zyx

    def _inverse(self, input_yx):
        return self._call(input_yx, inverse=True)


def coarse_node_count(num_fine, factor):
    """Nodes of a lattice with a node every ``factor`` nodes of a fine one of
    ``num_fine`` nodes, from the first fine node to at or past the last."""
    return -(-(int(num_fine) - 1) // int(factor)) + 1


def upsample_coarse_logits(coarse, factor, shape):
    """Linear interpolation of the coarse lattice ``coarse`` onto the fine
    nodes ``shape`` ([..., num_z, num_strip]), coarse node i sitting on fine
    node i * factor along both axes. Fine nodes nest in coarse cells, so the
    fine lattice's bilinear interpolation of the result is exactly the coarse
    lattice's own bilinear field inside the fine lattice's domain."""
    out = coarse
    for dim, size in ((-1, shape[-1]), (-2, shape[-2])):
        fine = torch.arange(size, device=coarse.device)
        low = torch.div(fine, factor, rounding_mode='floor')
        high = (low + 1).clamp(max=out.shape[dim] - 1)
        weight = (fine - low * factor).to(coarse.dtype) / factor
        weight = weight.view(-1, 1) if dim == -2 else weight
        a = out.index_select(dim, low)
        b = out.index_select(dim, high)
        out = a * (1 - weight) + b * weight
    return out


def gap_coarse_factor(resolution, coarse_resolution):
    """Fine nodes per coarse node of a multi-scale gap lattice (0: single
    scale); the coarse spacing must be an integer multiple (>= 2) of the
    fine one."""
    if not coarse_resolution:
        return 0
    factor = float(coarse_resolution) / float(resolution)
    if factor < 2 or factor != round(factor):
        raise ValueError(
            'model_gap_expander_coarse_logit_resolution must be 0 or an integer '
            'multiple (at least 2) of model_gap_expander_logit_resolution')
    return int(round(factor))


def _coarse_interpolation_matrix(num_fine, factor):
    """upsample_coarse_logits along one axis as a sparse [num_fine,
    num_coarse] matrix (float64)."""
    import scipy.sparse
    fine = np.arange(int(num_fine))
    low = fine // factor
    num_coarse = coarse_node_count(num_fine, factor)
    high = np.minimum(low + 1, num_coarse - 1)
    weight = (fine - low * factor) / factor
    return scipy.sparse.csr_matrix(
        (np.concatenate([1 - weight, weight]),
         (np.concatenate([fine, fine]), np.concatenate([low, high]))),
        shape=(int(num_fine), num_coarse))


def fit_coarse_logits(table, factor):
    """The coarse lattice (``factor`` fine nodes per coarse node) whose
    upsample_coarse_logits is the least-squares fit of the fine lattice
    ``table`` ([..., num_z, num_strip], one 2D table): the separable normal
    equations, solved in float64 on the CPU. Returns [1, 1, coarse z,
    coarse strip] float64."""
    import scipy.sparse.linalg
    num_z, num_strip = table.shape[-2:]
    values = table.detach().reshape(num_z, num_strip).to('cpu', torch.float64).numpy()
    along_strip = _coarse_interpolation_matrix(num_strip, factor)
    along_z = _coarse_interpolation_matrix(num_z, factor)
    # min || U_z C U_x^T - T ||: C = (U_z^T U_z)^-1 U_z^T T U_x (U_x^T U_x)^-1.
    rows = scipy.sparse.linalg.splu((along_strip.T @ along_strip).tocsc()).solve(
        np.ascontiguousarray((along_strip.T @ values.T)))
    coarse = scipy.sparse.linalg.splu((along_z.T @ along_z).tocsc()).solve(
        np.ascontiguousarray(along_z.T @ rows.T))
    return torch.from_numpy(coarse)[None, None]


class GapExpanderParams(nn.Module):
    """The gap expander's logit lattice on the unrolled (z, angle strip)
    plane: ``logits`` [1, 1, num_z, total strip nodes], sampled by
    grid_sample with align_corners=True, so fine node j along an axis of n
    nodes spans that axis' range in n - 1 equal steps.

    With ``coarse_factor`` >= 2 a second, coarse lattice ``coarse_logits``
    has a node every ``coarse_factor`` fine nodes along both axes (the last
    one at or past the fine lattice's end); its linear interpolation onto the
    fine nodes, times ``coarse_scale``, is added to ``logits`` in logit
    space (combined_logits), and the transform samples that sum exactly as it
    samples a single lattice. Both start at zero (the identity)."""

    def __init__(self, resolution, min_z, max_z, num_windings, dr_per_winding,
                 coarse_factor=0, coarse_scale=1.0):
        super().__init__()
        self.num_by_winding = (2 * torch.pi * (torch.arange(1, num_windings) + 0.5) * dr_per_winding / resolution + 0.5).to(torch.int64)
        self.num_z = int((max_z - min_z) / resolution)
        self.logits = nn.Parameter(torch.zeros([1, 1, self.num_z, sum(self.num_by_winding)]))
        self.register_buffer('winding_first_logit_idx', torch.cat([torch.zeros([1]), torch.cumsum(self.num_by_winding, dim=0)]))
        self.coarse_factor = int(coarse_factor or 0)
        self.coarse_scale = float(coarse_scale)
        if self.coarse_factor >= 2:
            self.coarse_logits = nn.Parameter(torch.zeros([
                1, 1, coarse_node_count(self.logits.shape[-2], self.coarse_factor),
                coarse_node_count(self.logits.shape[-1], self.coarse_factor)]))
        elif self.coarse_factor == 0:
            self.register_parameter('coarse_logits', None)
        else:
            raise ValueError('coarse_factor must be 0 (off) or at least 2')

    def coarse_part(self):
        """The coarse level on the fine nodes (scaled), or None."""
        if self.coarse_logits is None:
            return None
        coarse = self.coarse_logits
        if self.coarse_scale != 1.0:
            coarse = coarse * self.coarse_scale
        return upsample_coarse_logits(coarse, self.coarse_factor, self.logits.shape)

    def combined_logits(self):
        """The single fine lattice the transform samples: ``logits`` itself
        without a coarse level, else ``logits`` plus coarse_part()."""
        coarse = self.coarse_part()
        return self.logits if coarse is None else self.logits + coarse


def pinned_scaled_gap_logits(logits, lr_scale):
    """The lattice as the transform samples it: node 0 of every row (theta = 0
    on winding 1) pinned to zero, to avoid a jump from winding 0 to winding
    1, and the whole times model_gap_expander_lr_scale."""
    return torch.cat([torch.zeros_like(logits[..., :1]), logits[..., 1:]], dim=-1) * lr_scale


class GapExpandingTransform(pyro.distributions.transforms.Transform):

    domain = pyro.distributions.constraints.real_vector
    codomain = domain

    def __init__(self, params, dr_per_winding, min_z, max_z,
                 gap_expander_lr_scale, min_gap=1.0, softplus_bias=4.0,
                 softplus_scale=None, truncate_frac=None, event_dim=0,
                 cache_size=0):
        super().__init__(cache_size=cache_size)
        self.params = params
        self.dr_per_winding = dr_per_winding
        self.min_z = min_z
        self.max_z = max_z
        self.gap_expander_lr_scale = gap_expander_lr_scale
        self.min_gap = float(min_gap)
        self.softplus_bias = float(softplus_bias)
        self.softplus_scale = float(
            softplus_scale
            if softplus_scale is not None
            else calibrated_gap_softplus_scale(
                float(dr_per_winding.detach()), self.min_gap,
                self.softplus_bias))
        self.truncate_frac = truncate_frac
        # One transform instance exists per training iteration, and the logits
        # parameter does not change within an iteration. Build the pinned+scaled
        # logits once and share it across every _call/_inverse; each grid_sample
        # then saves a reference to this single tensor instead of a fresh
        # full-size cat+mul copy per transform invocation.
        self._pinned_scaled_logits = None

    def _get_pinned_scaled_logits(self):
        # Rebuild the cache if it was first created under no_grad but the
        # current call needs gradients: a detached cache would silently
        # disconnect the gap logits for every later use of this transform
        # instance (e.g. when a no_grad step-estimation pre-pass is the
        # instance's first call).
        needs_grad = self.params.logits.requires_grad and torch.is_grad_enabled()
        cached = self._pinned_scaled_logits
        if cached is None or (needs_grad and not cached.requires_grad):
            # SpiralAndTransform.get_shared_transform_tensors precomputes the
            # same tensor for injection as a detached leaf.
            self._pinned_scaled_logits = pinned_scaled_gap_logits(
                self.params.combined_logits(), self.gap_expander_lr_scale)
        return self._pinned_scaled_logits

    def _triton_consts(self):
        # Constants for the fused gap_triton kernels, cached on the (long
        # lived) params module so float() conversions of tensor scalars do not
        # sync the GPU once per training iteration.
        consts = getattr(self.params, '_triton_consts', None)
        if consts is None:
            idx = self.params.winding_first_logit_idx.to(torch.float32).contiguous()
            consts = {
                'idx': idx,
                'idx_total': float(idx[-1]),
                'min_z': float(self.min_z),
                'max_z': float(self.max_z),
                'min_gap': self.min_gap,
                'softplus_bias': self.softplus_bias,
                'softplus_denominator': float(F.softplus(
                    torch.tensor(self.softplus_bias))),
                'softplus_scale': self.softplus_scale,
            }
            self.params._triton_consts = consts
        return consts

    def _use_triton(self, input_zyx, dr):
        return isinstance(dr, torch.Tensor) and gap_triton.gap_triton_available(
            input_zyx, self.params.logits, dr)

    def get_transformed_winding_radii(self, theta, z):
        # This returns the sequence of winding radii (true, not shifted) for the radials given by theta and z
        theta_normalised = theta / (2 * torch.pi)
        logits_by_winding = self.get_logits_by_winding(theta, z)
        inter_winding_distances = lower_bounded_gap(
            logits_by_winding, self.dr_per_winding, self.min_gap,
            self.softplus_bias, self.softplus_scale)
        if self.truncate_frac is not None:
            inter_winding_distances = torch.lerp(
                self.dr_per_winding, inter_winding_distances,
                self.truncate_frac)
        winding_zero_radii = self.dr_per_winding * theta_normalised
        winding_radii = winding_zero_radii[..., None] + torch.cat([torch.zeros_like(inter_winding_distances[..., :1]), torch.cumsum(inter_winding_distances, dim=-1)[..., :-1]], dim=-1)
        return winding_radii

    def strip_coordinates(self, theta, winding=None):
        """Where on the unrolled logit strip (0 .. total logits) gap
        ``winding`` is read at angle ``theta``: every gap along a new last dim
        when ``winding`` is None, else the given gap per element."""
        first = self.params.winding_first_logit_idx
        theta_normalised = theta / (2 * torch.pi)
        if winding is None:
            return torch.lerp(first[:-1], first[1:], theta_normalised[..., None])
        winding = winding.long()
        return torch.lerp(first[winding], first[winding + 1], theta_normalised)

    def get_logits_by_winding(self, theta, z):
        """Pinned, interpolated native gap logits at ``(theta, z)``.

        The returned values include ``gap_expander_lr_scale`` but deliberately
        exclude the calibrated softplus scale. Keeping this interpolation in
        one method makes the minimum-gap barrier use exactly the same pinning,
        grid coordinates, and bilinear sampling as the forward transform.
        """
        num_windings = len(self.params.num_by_winding)
        winding_first_logit_idx = self.params.winding_first_logit_idx
        winding_coords = self.strip_coordinates(theta)
        winding_coords_normalised = (
            winding_coords / winding_first_logit_idx[-1] * 2 - 1)
        z_normalised = (z - self.min_z) / (self.max_z - self.min_z) * 2 - 1
        return grid_sample_border(
            self._get_pinned_scaled_logits(),
            torch.stack([winding_coords_normalised, z_normalised[..., None].expand(*theta.shape, num_windings)], dim=-1).view(1, -1, num_windings, 2),
        ).squeeze(1).squeeze(0).view(*theta.shape, num_windings)

    def get_native_log_gaps(self, winding_idx, theta, z):
        """Log native lower-bounded inter-winding distances.

        ``dr_per_winding`` contributes to the value but is detached so a
        minimum-gap violation can only update the sampled local gap logits.
        This method is intentionally defined only for the untruncated transform:
        warm-up truncation interpolates distances afterwards and has no
        equivalent native log gap.
        """
        if self.truncate_frac is not None:
            raise ValueError('native log gaps are defined only for the untruncated transform')
        logits_by_winding = self.get_logits_by_winding(theta, z)
        winding_idx = winding_idx.to(torch.long).clamp(
            min=0, max=logits_by_winding.shape[-1] - 1)
        sampled = torch.gather(
            logits_by_winding, -1, winding_idx[..., None]).squeeze(-1)
        gaps = lower_bounded_gap(
            sampled, self.dr_per_winding.detach(), self.min_gap,
            self.softplus_bias, self.softplus_scale)
        return torch.log(gaps)

    def _call(self, input_zyx):
        theta, original_radius, inner_winding, _ = get_bounding_windings(input_zyx[..., 1:], self.dr_per_winding)
        num_windings = len(self.params.num_by_winding)
        inner_winding_clipped = inner_winding.to(torch.int64).clip(min=0, max=num_windings - 2)
        if self._use_triton(input_zyx, self.dr_per_winding):
            consts = self._triton_consts()
            transformed_inner_radius, transformed_outer_radius = gap_triton.gap_bracketing_radii(
                theta, input_zyx[..., 0], self._get_pinned_scaled_logits(),
                consts['idx'], consts['idx_total'], self.dr_per_winding,
                inner_winding_clipped, self.truncate_frac,
                consts['min_z'], consts['max_z'], consts['min_gap'],
                consts['softplus_bias'], consts['softplus_denominator'],
                consts['softplus_scale'])
        else:
            transformed_winding_radii = self.get_transformed_winding_radii(theta, input_zyx[..., 0])
            transformed_inner_radius = torch.gather(transformed_winding_radii, dim=-1, index=inner_winding_clipped[..., None]).squeeze(-1)
            transformed_outer_radius = torch.gather(transformed_winding_radii, dim=-1, index=(inner_winding_clipped + 1)[..., None]).squeeze(-1)
        original_inner_radius = (inner_winding_clipped + theta / (2 * torch.pi)) * self.dr_per_winding
        original_outer_radius = original_inner_radius + self.dr_per_winding
        frac = (original_radius - original_inner_radius) / (original_outer_radius - original_inner_radius)
        transformed_radius = torch.lerp(transformed_inner_radius, transformed_outer_radius, frac)
        delta_radius = transformed_radius - original_radius
        outward_direction = torch.cat([torch.zeros_like(input_zyx[..., :1]), F.normalize(input_zyx[..., 1:], dim=-1)], dim=-1)
        transformed_zyx = input_zyx + outward_direction * delta_radius[..., None]
        return transformed_zyx

    def _inverse(self, input_zyx):
        theta, transformed_radius, _ = get_theta_and_radii(input_zyx[..., 1:], self.dr_per_winding)
        if self._use_triton(input_zyx, self.dr_per_winding):
            consts = self._triton_consts()
            transformed_inner_radius, transformed_outer_radius, inner_winding_clipped = gap_triton.gap_search_radii(
                theta, input_zyx[..., 0], self._get_pinned_scaled_logits(),
                consts['idx'], consts['idx_total'], self.dr_per_winding,
                transformed_radius, self.truncate_frac,
                consts['min_z'], consts['max_z'], consts['min_gap'],
                consts['softplus_bias'], consts['softplus_denominator'],
                consts['softplus_scale'])
        else:
            transformed_winding_radii = self.get_transformed_winding_radii(theta, input_zyx[..., 0])
            inner_winding_indices = torch.searchsorted(transformed_winding_radii, transformed_radius[..., None]).squeeze(-1) - 1
            # If shifted_radius is exactly zero, avoid this being -1.
            inner_winding_clipped = inner_winding_indices.clip(min=0, max=transformed_winding_radii.shape[-1] - 2)

            transformed_inner_radius = torch.gather(transformed_winding_radii, dim=-1, index=inner_winding_clipped[..., None]).squeeze(-1)
            transformed_outer_radius = torch.gather(transformed_winding_radii, dim=-1, index=(inner_winding_clipped + 1)[..., None]).squeeze(-1)
        original_inner_radius = (inner_winding_clipped + theta / (2 * torch.pi)) * self.dr_per_winding
        original_outer_radius = original_inner_radius + self.dr_per_winding
        frac = (transformed_radius - transformed_inner_radius) / (transformed_outer_radius - transformed_inner_radius)
        original_radius = torch.lerp(original_inner_radius, original_outer_radius, frac)
        delta_radius = original_radius - transformed_radius
        outward_direction = torch.cat([torch.zeros_like(input_zyx[..., :1]), F.normalize(input_zyx[..., 1:], dim=-1)], dim=-1)
        transformed_zyx = input_zyx + outward_direction * delta_radius[..., None]

        return transformed_zyx


class VaryingLinearTransform(pyro.distributions.transforms.Transform):

    # This applies a z-dependent 2x2 linear transform M(z) on yx, parametrised
    # as M(z) = expm(L(z)) where L(z) is an unconstrained 2x2 matrix.
    # det(M) = exp(tr(L)) > 0, so M is always invertible and orientation-preserving.

    domain = pyro.distributions.constraints.real_vector
    codomain = domain

    def __init__(self, logits, min_z, max_z, truncate_frac=None, event_dim=0, cache_size=0):
        super().__init__(cache_size=cache_size)
        self.min_z = min_z
        self.max_z = max_z
        self.logits = logits
        self.truncate_frac = truncate_frac

    def _call(self, input_zyx, inverse=False):
        zs = input_zyx[..., :1]
        if os.environ.get('FIT_SPIRAL_FAST_LINEAR', '1') != '0':
            # Explicit 1-D lerp over z + elementwise 2x2 apply. The
            # grid_sample this replaces is a pure z-interpolation on a
            # [Z, 2, 2] table (W=1, align_corners=True, border padding), but
            # its backward kernel serializes scattering millions of points
            # into the tiny table; batched [N,2,2]@[N,2,1] matmul likewise
            # dispatches to pathological tiny-gemm cublas launches. Same
            # arithmetic per point (fp-association tolerance class).
            Z = self.logits.shape[0]
            zn = (zs.view(-1) - self.min_z) / (self.max_z - self.min_z)
            coord = (zn * 2 - 1 + 1) / 2 * (Z - 1)
            coord = coord.clamp(min=0., max=float(Z - 1))
            lo = coord.detach().floor().clamp(max=float(Z - 2) if Z > 1 else 0.)
            frac = (coord - lo)[..., None]
            lo = lo.to(torch.int64)
            flat = self.logits.reshape(Z, 4)
            if Z > 1:
                logits = torch.lerp(
                    F.embedding(lo, flat), F.embedding(lo + 1, flat), frac)
            else:
                logits = F.embedding(lo, flat)
            logits = logits.view(*input_zyx.shape[:-1], 2, 2)
        else:
            normalised_zs = (zs.view(-1) - self.min_z) / (self.max_z - self.min_z) * 2 - 1
            # grid_sample_border is F.grid_sample everywhere but MPS, which
            # has no grid_sample backward.
            logits = grid_sample_border(
                rearrange(self.logits, 'z r c -> 1 (r c) z 1'),
                torch.stack([torch.zeros_like(normalised_zs), normalised_zs], dim=-1)[None, None],
            ).squeeze(2).squeeze(0).T.view(*input_zyx.shape[:-1], 2, 2)
        if inverse:
            logits = -logits
        if self.truncate_frac is not None:
            # In log-space, scaling by truncate_frac gives a geodesic interpolation
            # towards the identity at frac=0
            logits = logits * self.truncate_frac
        M = expm_2x2(logits)
        y, x = input_zyx[..., 1], input_zyx[..., 2]
        yx_out = torch.stack([
            M[..., 0, 0] * y + M[..., 0, 1] * x,
            M[..., 1, 0] * y + M[..., 1, 1] * x,
        ], dim=-1)
        return torch.cat([zs, yx_out], dim=-1)

    def _inverse(self, input_zyx):
        return self._call(input_zyx, inverse=True)


# The umbilicus shear's Gaussian smoothing of the umbilicus, in samples
# (fit z slices: the fit samples the umbilicus at every slice).
UMBILICUS_SMOOTHING_SIGMA = 75.


def smoothed_umbilicus_yx(umbilicus_zyx, sigma=UMBILICUS_SMOOTHING_SIGMA):
    """The umbilicus' yx (``umbilicus_zyx`` [N, 3], one row per z sample)
    Gaussian-smoothed along z by ``sigma`` samples (nearest-edge padding),
    as a float32 tensor on the umbilicus' device."""
    yx_filtered = scipy.ndimage.gaussian_filter1d(
        umbilicus_zyx[:, 1:].cpu().numpy(), sigma=float(sigma), axis=0, mode='nearest')
    return torch.from_numpy(yx_filtered).to(umbilicus_zyx.device).contiguous()


class UmbilicusTransform(pyro.distributions.transforms.Transform):

    # This translates in the yx plane by a z-dependent value (i.e. shears the volume) s.t. the origin is moved to the umbilicus

    domain = pyro.distributions.constraints.real_vector
    codomain = domain

    def __init__(self, umbilicus_zyx, event_dim=2, cache_size=0):
        super().__init__(cache_size=cache_size)
        self._event_dim = event_dim
        self._yx = smoothed_umbilicus_yx(umbilicus_zyx)
        self._z = umbilicus_zyx[:, :1].contiguous()

    def _call(self, input_zyx, inverse=False):
        centre_yx = interp1d(input_zyx[..., 0].contiguous(), self._z, self._yx)
        # Add the centre to the yx columns directly rather than materialising
        # a zero-padded [..., 3] offset; z passes through untouched (it only
        # gained an exact +0 before) and the yx additions are identical.
        yx = (input_zyx[..., 1:] - centre_yx if inverse
              else input_zyx[..., 1:] + centre_yx)
        return torch.cat([input_zyx[..., :1], yx], dim=-1)

    def _inverse(self, input_zyx):
        return self._call(input_zyx, inverse=True)


# The radial-fade umbilicus transform refuses an axis whose contraction bound
# |u - u_bar| * max|w'| exceeds this (it must stay below 1 for the transform
# to be invertible; the margin keeps the inverse's iteration fast and the
# Jacobian determinant >= 1 - this).
UMBILICUS_FADE_MAX_CONTRACTION = 0.8
# max over r of |w'(r)| * R for the fade profile below (at r = R / 2).
UMBILICUS_FADE_MAX_SLOPE = 1.5
# Iterations of the inverse solve: fixed-point steps (a contraction of factor
# at most UMBILICUS_FADE_MAX_CONTRACTION) then Newton steps.
UMBILICUS_FADE_FIXED_POINT_STEPS = 3
UMBILICUS_FADE_NEWTON_STEPS = 4


def umbilicus_fade_weight(p_yx, radius, with_gradient=False):
    """The fade profile w at canonical-frame yx offsets ``p_yx`` [..., 2]:
    w = 1 - 3 t^2 + 2 t^3 with t = min(|p| / radius, 1), so w(0) = 1,
    w(radius) = 0, w' = 0 at both ends, and max |w'| = 1.5 / radius. Built
    from s = |p|^2 / radius^2 (t^3 = s^1.5) so it is differentiable at
    p = 0. With ``with_gradient`` also returns grad_p w [..., 2]
    = -6 (1 - t) p / radius^2 (zero beyond the radius)."""
    s = ((p_yx * p_yx).sum(dim=-1) / (radius * radius)).clamp(max=1.)
    # s ** 1.5, not s * sqrt(s): its autograd derivative is finite (0) at 0.
    w = 1. - 3. * s + 2. * s.pow(1.5)
    if not with_gradient:
        return w
    grad = (-6. / (radius * radius)) * (1. - s.sqrt())[..., None] * p_yx
    return w, grad


class RadialFadeUmbilicusTransform(pyro.distributions.transforms.Transform):
    """The umbilicus placement as a radius-dependent per-slice translation:

        out_yx = p + u_bar(z) + w(|p|) (u(z) - u_bar(z)),   z unchanged,

    ``p`` the canonical-frame (pre-transform) yx, u the umbilicus smoothed as
    the shear smooths it (UmbilicusTransform), u_bar a heavily smoothed axis
    and w the fade profile of radius R (umbilicus_fade_weight): the core
    follows u, everything at or beyond R is translated by u_bar alone. With
    u = u_bar it is the shear.

    Along every ray the map is p -> p + w(|p|) d with d = u - u_bar, whose
    Jacobian I + d grad_w^T has determinant 1 + grad_w . d >= 1 - |d| max|w'|;
    it is a diffeomorphism of each slice when |d| max|w'| < 1 (the deviation
    from the identity is then a contraction), which the owner checks
    (check_umbilicus_fade_invertible). The inverse solves
    p + w(|p|) d = q - u_bar by fixed-point then Newton steps without
    gradients, then one Newton step with gradients from the (detached)
    solution, whose gradient is the implicit-function one,
    dp = J^-1 (dq - w dd - du_bar) (Sherman-Morrison for J^-1); the
    umbilicus itself carries no gradient (it is not learned).

    ``table`` is [N, 5]: z, u (yx), u_bar (yx), one row per z sample, read
    by linear interpolation as the shear reads its centre."""

    domain = pyro.distributions.constraints.real_vector
    codomain = domain

    def __init__(self, table, radius, event_dim=2, cache_size=0):
        super().__init__(cache_size=cache_size)
        self._event_dim = event_dim
        self._z = table[:, :1].contiguous()
        self._centres = table[:, 1:].contiguous()
        self.radius = float(radius)

    def _axes(self, z):
        centres = interp1d(z.contiguous(), self._z, self._centres)
        u_bar = centres[..., 2:]
        return u_bar, centres[..., :2] - u_bar

    def _call(self, input_zyx):
        u_bar, d = self._axes(input_zyx[..., 0])
        p = input_zyx[..., 1:]
        w = umbilicus_fade_weight(p, self.radius)
        return torch.cat([input_zyx[..., :1], p + u_bar + w[..., None] * d], dim=-1)

    def _newton_step(self, p, target, d):
        w, grad = umbilicus_fade_weight(p, self.radius, with_gradient=True)
        residual = p + w[..., None] * d - target
        # (I + d g^T)^-1 r = r - d (g . r) / (1 + g . d)
        correction = residual - d * ((grad * residual).sum(-1) / (1. + (grad * d).sum(-1)))[..., None]
        return p - correction

    def _inverse(self, input_zyx):
        u_bar, d = self._axes(input_zyx[..., 0])
        target = input_zyx[..., 1:] - u_bar
        with torch.no_grad():
            d0, target0 = d.detach(), target.detach()
            p = target0
            for _ in range(UMBILICUS_FADE_FIXED_POINT_STEPS):
                p = target0 - umbilicus_fade_weight(p, self.radius)[..., None] * d0
            for _ in range(UMBILICUS_FADE_NEWTON_STEPS):
                p = self._newton_step(p, target0, d0)
        # A last Newton step from the detached solution, with gradients when
        # they are enabled (always taken, so the value does not depend on
        # the grad mode).
        p = self._newton_step(p, target, d)
        return torch.cat([input_zyx[..., :1], p], dim=-1)


def check_umbilicus_fade_invertible(table, radius, z_lo=None, z_hi=None):
    """Refuse (ValueError) a radial-fade table ([N, 5], see
    RadialFadeUmbilicusTransform) whose contraction bound
    max |u - u_bar| * max|w'| exceeds UMBILICUS_FADE_MAX_CONTRACTION over its
    samples and, linearly extrapolated as the transform reads it, at ``z_lo``
    / ``z_hi`` (the flow domain's ends). Returns the bound."""
    zs = table[:, :1].contiguous()
    probe = [zs.reshape(-1)]
    extra = [float(z) for z in (z_lo, z_hi) if z is not None]
    if extra:
        probe.append(torch.tensor(extra, dtype=zs.dtype, device=zs.device))
    probe = torch.cat(probe)
    centres = interp1d(probe.contiguous(), zs, table[:, 1:].contiguous())
    deviation = (centres[:, :2] - centres[:, 2:]).norm(dim=-1)
    worst = int(deviation.argmax())
    bound = float(deviation[worst]) * UMBILICUS_FADE_MAX_SLOPE / float(radius)
    if not np.isfinite(bound) or bound > UMBILICUS_FADE_MAX_CONTRACTION:
        raise ValueError(
            f'radial-fade umbilicus transform would not be safely invertible: the umbilicus '
            f'departs {float(deviation[worst]):.1f} voxels from the smoothed axis at z = '
            f'{float(probe[worst]):.1f}, so |u - u_bar| * max|w\'| = {bound:.3f} with fade radius '
            f'{float(radius):.1f} (at most {UMBILICUS_FADE_MAX_CONTRACTION} allowed); raise '
            'model_umbilicus_fade_radius_fraction or lower model_umbilicus_fade_axis_sigma_fraction')
    return bound


def umbilicus_fade_table(umbilicus_zyx, axis_sigma, curve_zyx=None):
    """The radial-fade table [N, 5] (z, u, u_bar) on ``umbilicus_zyx``'s z
    samples: u smoothed as the shear smooths it, u_bar the Gaussian
    smoothing (sigma ``axis_sigma`` fit voxels) of ``curve_zyx`` (the
    umbilicus sampled at unit z spacing over a range at least as long as the
    window, typically the whole scroll, so the axis does not depend on the
    fit window; default ``umbilicus_zyx`` itself, nearest-edge padded),
    interpolated onto those samples."""
    zs = umbilicus_zyx[:, :1].contiguous()
    u = smoothed_umbilicus_yx(umbilicus_zyx)
    curve = umbilicus_zyx if curve_zyx is None else curve_zyx
    curve = torch.as_tensor(curve, dtype=torch.float32)
    spacing = np.diff(curve[:, 0].cpu().numpy())
    if len(spacing) and not np.allclose(spacing, spacing[0]):
        raise ValueError('the umbilicus curve for the radial-fade axis must be evenly sampled in z')
    step = float(spacing[0]) if len(spacing) else 1.
    axis = scipy.ndimage.gaussian_filter1d(
        curve[:, 1:].cpu().numpy().astype(np.float64), sigma=float(axis_sigma) / step,
        axis=0, mode='nearest')
    axis = torch.from_numpy(axis.astype(np.float32)).to(zs.device)
    u_bar = interp1d(zs.reshape(-1), curve[:, :1].to(zs.device).contiguous(), axis)
    return torch.cat([zs, u, u_bar], dim=-1).contiguous()


def _check_loaded_umbilicus_fade(module, incompatible_keys):
    module.check_umbilicus_fade_invertible()


class SpiralAndTransform(nn.Module):

    def __init__(self, flow_integration_steps, flow_integration_solver, flow_min_corner_zyx, flow_max_corner_zyx, umbilicus_zyx, config, spiral_outward_sense='CW', umbilicus_curve_zyx=None):

        super().__init__()

        self.cfg = config
        self.spiral_outward_sense = spiral_outward_sense
        self.flow_integration_steps = flow_integration_steps
        self.flow_integration_solver = flow_integration_solver
        self.flow_min_corner_zyx = flow_min_corner_zyx
        self.flow_max_corner_zyx = flow_max_corner_zyx
        self.spiral_intensity = 200 / 255
        self.dr_per_winding_scale = 12.  # larger value increases effective learning rate
        self.linear_logits_scale = 40.  # larger value increases effective learning rate

        self.shear_umbilicus_transform = UmbilicusTransform(umbilicus_zyx)
        # The umbilicus placement (see model_umbilicus_transform): the shear,
        # or the radial fade, whose table (z, u, u_bar) is a persistent
        # buffer so a checkpoint restores the exact axis it was trained with
        # whatever umbilicus curve the loader passes.
        self.umbilicus_fade_radius = None
        mode = config.get('model_umbilicus_transform', 'shear')
        if mode == 'radial_fade':
            radius = float(config['model_flow_bounds_radius'])
            self.umbilicus_fade_radius = radius * float(config['model_umbilicus_fade_radius_fraction'])
            self.register_buffer('umbilicus_fade_table', umbilicus_fade_table(
                umbilicus_zyx, radius * float(config['model_umbilicus_fade_axis_sigma_fraction']),
                umbilicus_curve_zyx))
            self.check_umbilicus_fade_invertible()
            self.register_load_state_dict_post_hook(_check_loaded_umbilicus_fade)
        elif mode != 'shear':
            raise ValueError(f'unknown model_umbilicus_transform {mode!r}')
        self.gap_min_gap = float(config.get(
            'model_gap_expander_min_gap', 1.0))
        self.gap_softplus_bias = float(
            config.get('model_gap_expander_softplus_bias', 4.0))
        self.gap_softplus_scale = calibrated_gap_softplus_scale(
            float(config['model_initial_dr_per_winding']), self.gap_min_gap,
            self.gap_softplus_bias)
        self.dr_per_winding_logit = nn.Parameter(initial_dr_logit(
            float(config['model_initial_dr_per_winding']), self.gap_min_gap))

        flow_resolution = (flow_max_corner_zyx - flow_min_corner_zyx) // config['model_flow_voxel_resolution']
        flow_field_cls = {
            'cartesian': CartesianFlowField,
            'cylindrical': CylindricalFlowField,
            'bspline': BSplineFlowField,
            'bspline_cylindrical': BSplineCylindricalFlowField,
        }[config['model_flow_field_type']]

        # num_flow_stages: number of stationary velocity fields whose integrated diffeomorphisms
        # are composed sequentially (phi = exp(v_N) o ... o exp(v_1) in the spiral->slice
        # direction; the inverse runs them backwards in reverse order). They are the slabs of
        # one flow field's lattices ([num_flow_stages, 3, ...]), integrated by one
        # IntegratedFlowDiffeomorphism, so num_flow_stages == 1 is exactly the original
        # single-field model with identical parameters and state_dict keys.
        self.num_flow_stages = int(config.get('model_num_flow_stages', 1) or 1)
        assert self.num_flow_stages >= 1
        self.flow_field = flow_field_cls(
            flow_resolution,
            num_stages=self.num_flow_stages,
            direct_lr=config.get('model_flow_field_direct_lr', False),
        )

        self.linear_logits = nn.Parameter(torch.zeros([int(flow_max_corner_zyx[0] - flow_min_corner_zyx[0]) // config['model_linear_z_resolution'], 2, 2], dtype=torch.float32))

        self.gap_expander_params = self.make_gap_expander_params(
            config['model_gap_expander_logit_resolution'],
            config.get('model_gap_expander_coarse_logit_resolution', 0),
            config.get('model_gap_expander_coarse_lr_scale', 1.0))

    @property
    def umbilicus_fade_enabled(self):
        return self.umbilicus_fade_radius is not None

    @property
    def umbilicus_transform(self):
        """The transform that places the canonical frame on the umbilicus
        (the outermost step of spiral -> slice)."""
        if self.umbilicus_fade_radius is None:
            return self.shear_umbilicus_transform
        return RadialFadeUmbilicusTransform(self.umbilicus_fade_table, self.umbilicus_fade_radius)

    def check_umbilicus_fade_invertible(self):
        """check_umbilicus_fade_invertible over the flow domain's z range;
        the contraction bound (None for the shear)."""
        if self.umbilicus_fade_radius is None:
            return None
        return check_umbilicus_fade_invertible(
            self.umbilicus_fade_table, self.umbilicus_fade_radius,
            float(self.flow_min_corner_zyx[0]), float(self.flow_max_corner_zyx[0]))

    def make_gap_expander_params(self, resolution, coarse_resolution=0, coarse_lr_scale=1.0):
        """Fresh (identity) gap-expander parameters for this model's flow z
        range and winding capacity at lattice ``resolution``, with a coarse
        level of spacing ``coarse_resolution`` (an integer multiple of
        ``resolution``; 0: none) whose logits are scaled by
        ``coarse_lr_scale``."""
        config = self.cfg
        return GapExpanderParams(
            resolution=resolution,
            min_z=self.flow_min_corner_zyx[0],
            max_z=self.flow_max_corner_zyx[0],
            num_windings=config.get(
                'model_gap_expander_capacity_windings',
                config['model_gap_expander_num_windings']),
            dr_per_winding=config['model_initial_dr_per_winding'],  # this is a nominal (fixed) winding spacing which we only use to calculate the number of logits
            coarse_factor=gap_coarse_factor(resolution, coarse_resolution),
            coarse_scale=coarse_lr_scale,
        )

    @property
    def device(self):
        return self.linear_logits.device

    def make_gap_expander(self, params, dr_per_winding=None, truncate_frac=None):
        """The gap-expanding transform of this model over the gap-expander
        parameters ``params`` (the model's own or another lattice; dr: the
        model's unless given)."""
        return GapExpandingTransform(
            params,
            dr_per_winding if dr_per_winding is not None else self.get_dr_per_winding(),
            self.flow_min_corner_zyx[0],
            self.flow_max_corner_zyx[0],
            self.cfg['model_gap_expander_lr_scale'],
            self.gap_min_gap,
            self.gap_softplus_bias,
            self.gap_softplus_scale,
            truncate_frac,
        )

    def _get_transform_parts(self, truncate_at_step=None, shared=None):
        truncate_frac = None if truncate_at_step is None else truncate_at_step / (self.flow_integration_steps - 1)
        diffeomorphism = IntegratedFlowDiffeomorphism(self.flow_field, self.flow_min_corner_zyx, self.flow_max_corner_zyx, num_steps=self.flow_integration_steps, solver=self.flow_integration_solver, truncate_at_step=truncate_at_step)
        gap_expander = self.make_gap_expander(
            self.gap_expander_params,
            shared[0] if shared is not None else None, truncate_frac)
        if shared is not None:
            gap_expander._pinned_scaled_logits = shared[2]
        if self.spiral_outward_sense == 'CW':
            maybe_flip = []
        else:
            assert self.spiral_outward_sense == 'ACW'
            # To make spiral go anticlockwise in slice space (going outwards from the centre), flip it horizontally
            maybe_flip = [pyro.distributions.transforms.AffineTransform(loc=0., scale=_acw_flip_scale(self.device))]
        return gap_expander, maybe_flip, diffeomorphism, truncate_frac

    def _get_gap_and_outer_transforms(self, truncate_at_step=None, shared=None, umbilicus_transform=None):
        """The gap expander and, in spiral -> slice order, the transforms
        applied after it (flip, flow, linear map, umbilicus; the model's own
        umbilicus transform unless ``umbilicus_transform`` is given)."""
        gap_expander, maybe_flip, diffeomorphism, truncate_frac = self._get_transform_parts(truncate_at_step, shared)
        scaled_linear_logits = (
            shared[1] if shared is not None
            else self.linear_logits * self.linear_logits_scale)
        return gap_expander, [
            *maybe_flip,
            diffeomorphism,
            VaryingLinearTransform(scaled_linear_logits, self.flow_min_corner_zyx[0], self.flow_max_corner_zyx[0], truncate_frac),
            self.umbilicus_transform if umbilicus_transform is None else umbilicus_transform,
        ]

    def get_slice_to_spiral_transform(self, truncate_at_step=None, shared=None, umbilicus_transform=None):
        # `shared` optionally supplies the (dr_per_winding, scaled_linear_logits,
        # pinned_scaled_gap_logits) triple from get_shared_transform_tensors(),
        # typically as detached leaves so many separate loss backwards can run
        # through one transform instance without retain_graph.
        gap_expander, outer = self._get_gap_and_outer_transforms(truncate_at_step, shared, umbilicus_transform)
        return pyro.distributions.transforms.ComposeTransform([gap_expander, *outer]).inv

    def get_slice_to_intermediate_transform(self):
        """``(gap_expander, slice_to_intermediate)``: the slice -> spiral map
        split before its innermost step, so ``gap_expander.inv`` of the
        second's output is the slice -> spiral transform. The intermediate
        (post-flow) space is where the gap expander moves points radially;
        theta and z are the same there as in spiral space."""
        gap_expander, outer = self._get_gap_and_outer_transforms()
        return gap_expander, pyro.distributions.transforms.ComposeTransform(outer).inv

    def get_dr_per_winding(self):
        return lower_bounded_dr(
            self.dr_per_winding_logit, self.gap_min_gap)

    def smooth_flow_grad_(self, sigma_voxels, across_sigma_voxels=0.0,
                          low_res_sigma_voxels=0.0):
        """Gaussian-smooth the flow lattices' gradients in place.

        ``sigma_voxels`` is the z/around-ring width for cylindrical lattices
        (isotropic for Cartesian), ``across_sigma_voxels`` the across-ring
        width (cylindrical only), and ``low_res_sigma_voxels`` a coarse-lattice
        override for the first width (0 = same as ``sigma_voxels``). Directions
        approximate along/across-sheet directions; see flow_grad_smoothing.
        All widths use scroll-voxel units of the flow frame, not distances
        measured on the deformed sheet. Convert using the nominal fine cell
        width model_flow_voxel_resolution; each field scales for its coarse
        lattice.
        Applies to every flow stage. Call after apply_accumulated_field_grad
        (and after any all-reduce) and before the optimizer step.
        """
        cell_voxels = float(self.cfg['model_flow_voxel_resolution'])
        self.flow_field.smooth_grad_(
            float(sigma_voxels) / cell_voxels,
            float(across_sigma_voxels) / cell_voxels,
            float(low_res_sigma_voxels or 0.0) / cell_voxels)

    def smooth_flow_z_channel_grad_(self, sigma_voxels):
        """Extra Gaussian smoothing of the flow lattices' z-component
        gradient only (flow_fields.smooth_z_component_grad_); width in
        scroll voxels of the flow frame."""
        cell_voxels = float(self.cfg['model_flow_voxel_resolution'])
        smooth_z_component_grad_(self.flow_field, float(sigma_voxels) / cell_voxels)

    def describe_flow_grad_smoothing(self, sigma_voxels, across_sigma_voxels=0.0,
                                     low_res_sigma_voxels=0.0):
        """The effective smoothing widths per lattice, for the startup log."""
        return flow_grad_smoothing.describe_widths(
            sigma_voxels, across_sigma_voxels,
            float(self.cfg['model_flow_voxel_resolution']),
            self.flow_field.spatial_scale_factor,
            self.cfg['model_flow_field_type'],
            low_res_along_voxels=low_res_sigma_voxels)

    def get_shared_transform_tensors(self):
        """The tiny graph paths every evaluation of one transform instance
        shares: the dr-per-winding softplus, the scaled linear logits, and the
        pinned+scaled gap logits (kept in sync with
        GapExpandingTransform._get_pinned_scaled_logits). The training loop
        passes detached leaf copies to get_slice_to_spiral_transform(shared=...)
        so each loss family's backward owns its whole graph and needs no
        retain_graph, then propagates the accumulated leaf gradients through
        these outputs once per step."""
        return (
            self.get_dr_per_winding(),
            self.linear_logits * self.linear_logits_scale,
            pinned_scaled_gap_logits(
                self.gap_expander_params.combined_logits(),
                self.cfg['model_gap_expander_lr_scale']),
        )

    def get_gap_smoothness_loss(self, norm, shared=None):
        """gap_smoothness_penalty of the gap lattice. ``shared`` is the
        get_shared_transform_tensors() triple (or detached leaves of it)."""
        if shared is None:
            shared = self.get_shared_transform_tensors()
        return gap_smoothness_penalty(
            shared[2], shared[0], self.gap_min_gap, self.gap_softplus_bias,
            self.gap_softplus_scale, norm)

    def get_gap_fine_residual_loss(self, norm):
        """gap_fine_residual_penalty of the gap lattice: how far the fine
        level moves each gap from the coarse level's (from the nominal
        spacing without a coarse level). Built from the parameters directly
        (a graph of its own), with dr detached so the penalty cannot shrink
        the spacing to shrink the residual."""
        params = self.gap_expander_params
        lr_scale = self.cfg['model_gap_expander_lr_scale']
        coarse = params.coarse_part()
        return gap_fine_residual_penalty(
            pinned_scaled_gap_logits(params.combined_logits(), lr_scale),
            None if coarse is None else pinned_scaled_gap_logits(coarse, lr_scale),
            self.get_dr_per_winding().detach(), self.gap_min_gap,
            self.gap_softplus_bias, self.gap_softplus_scale, norm)

    def get_gap_expander(self, shared=None):
        """The gap-expanding transform alone; ``shared`` as in
        get_slice_to_spiral_transform."""
        return self._get_transform_parts(shared=shared)[0]

    def get_native_log_gaps(self, winding_idx, theta, z):
        """Exact log gap for the native lower-bounded gap expander."""
        gap_expander, _, _, truncate_frac = self._get_transform_parts()
        assert truncate_frac is None
        return gap_expander.get_native_log_gaps(winding_idx, theta, z)

    def get_spiral_density(self, spiral_zyx, winding_range=None):
        if winding_range is None:
            winding_range = (self.cfg['output_first_winding'], float('inf'))
        return sample_spiral.get_spiral_density(
            spiral_zyx[..., 1:],
            dr_per_winding=self.get_dr_per_winding(),
            sigma=1.,
            winding_range=winding_range,
        ) * self.spiral_intensity
