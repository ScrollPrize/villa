"""Targeted (dead-zone) penalty on extreme local strain rate of the flow field.

The flow diffeomorphism integrates, per slab, a stationary velocity field for
unit time in box-normalised coordinates y = (x - min_corner) / extent (one
extent per axis, see transforms.IntegratedFlowDiffeomorphism). In flow-frame
voxels the velocity is u_i = extent_i * v_i, so the physical velocity gradient
is

    G_ij = d u_i / d x_j = (extent_i / extent_j) * d v_i / d y_j

(units: 1 / unit flow time). Along a trajectory the map's Jacobian obeys
dJ/dt = G(x(t)) J, so a slab stretches a material line by at most
exp(int lambda_max(sym G) dt) and compresses it by at least
exp(int lambda_min(sym G) dt): a strain-rate eigenvalue of +-4 held over a
slab is a ~55x local stretch / squeeze.

flow_strain_hinge_loss penalises, at random points of the flow cylinder, the
eigenvalues of the symmetric physical velocity gradient of every slab
(LR + HR lattices summed) beyond a threshold tau:

    mean over points and slabs of  sum_k relu(|lambda_k| - tau)^2

It is exactly zero for any deformation whose strain rate stays inside the dead
zone, needs no flow integration, and reads the lattice parameters directly
(not the per-iteration leaf-cut copies), so its backward writes straight into
the flow parameters' .grad.
"""

import torch


def direct_velocity_sampler(flow_field, stage):
    """Velocity sampler for slab ``stage`` built from the flow parameters
    themselves (axis ring pinned to zero as in training), so gradients flow
    to ``flow_field.flows`` directly. Normalised zyx [0, 1] -> normalised
    (z, y, x) velocity."""
    from flow_fields import CylindricalFlowField
    if not isinstance(flow_field, CylindricalFlowField):
        raise NotImplementedError(
            'flow strain hinge is implemented for cylindrical flow fields only')
    lr_field, hr_field = flow_field.flows[0], flow_field.flows[1]
    n0_lr = int(flow_field._lr_num_phi[0])
    n0_hr = int(flow_field._hr_num_phi[0])
    lr_field = torch.cat([torch.zeros_like(lr_field[..., :n0_lr]), lr_field[..., n0_lr:]], dim=-1)
    hr_field = torch.cat([torch.zeros_like(hr_field[..., :n0_hr]), hr_field[..., n0_hr:]], dim=-1)
    return flow_field._make_sampler(lr_field, hr_field, int(stage))


def sample_cylinder_points(num_points, flow_min_zyx, flow_max_zyx, z_lo, z_hi,
                           radius_frac=0.98, min_radius_frac=0.0, generator=None):
    """Flow-frame points (voxels) uniform by volume in the cylinder inscribed
    in the flow box (radius scaled by ``radius_frac``, the axis core inside
    ``min_radius_frac`` excluded), z uniform in [z_lo, z_hi)."""
    device = flow_min_zyx.device
    lo = flow_min_zyx.to(torch.float32)
    hi = flow_max_zyx.to(torch.float32)
    centre = (lo + hi) * 0.5
    radius = torch.minimum(hi[1] - lo[1], hi[2] - lo[2]) * 0.5
    u = torch.rand(num_points, 3, device=device, generator=generator)
    z = z_lo + (z_hi - z_lo) * u[:, 0]
    r2_lo = min_radius_frac ** 2
    r = radius * radius_frac * torch.sqrt(r2_lo + (1.0 - r2_lo) * u[:, 1])
    a = 2 * torch.pi * u[:, 2]
    return torch.stack([z, centre[1] + r * torch.sin(a), centre[2] + r * torch.cos(a)], dim=-1)


def physical_velocity_gradient(sampler, points_zyx, flow_min_zyx, flow_max_zyx, eps_voxels=1.0):
    """G [n, 3, 3], G[:, i, j] = d u_i / d x_j in flow-frame voxels per unit
    flow time, by central differences of step ``eps_voxels`` (the B-spline
    velocity is C2 on a lattice of model_flow_voxel_resolution, so a ~1 voxel
    step is a near-exact derivative)."""
    extent = (flow_max_zyx - flow_min_zyx).to(points_zyx.dtype)
    y = (points_zyx - flow_min_zyx) / extent
    n = y.shape[0]
    offsets = torch.diag(eps_voxels / extent)  # 3 (axis j), 3 (zyx)
    queries = torch.cat([y[None] + offsets[:, None], y[None] - offsets[:, None]], dim=0)  # 6, n, 3
    v = sampler(queries.reshape(-1, 3)).reshape(2, 3, n, 3)  # +-, j, n, i
    dv = (v[0] - v[1]) * (extent / (2.0 * eps_voxels))  # j, n, i : d u_i / d x_j
    return dv.permute(1, 2, 0)  # n, i, j


def strain_rate_eigenvalues(G):
    """Eigenvalues (descending) of the symmetric part of G, closed form
    (trigonometric 3x3 solution, float64 internally): batched cusolver
    refuses very large batches, and this keeps finite gradients at repeated
    eigenvalues (the tiny floor on p only matters for an isotropic S)."""
    S = (0.5 * (G + G.transpose(-1, -2))).double()
    q = (S[..., 0, 0] + S[..., 1, 1] + S[..., 2, 2]) / 3.0
    eye = torch.eye(3, dtype=S.dtype, device=S.device)
    D = S - q[..., None, None] * eye
    p = torch.sqrt((D * D).sum((-1, -2)) / 6.0 + 1e-24)
    B = D / p[..., None, None]
    r = (torch.linalg.det(B) * 0.5).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    phi = torch.acos(r) / 3.0
    e1 = q + 2 * p * torch.cos(phi)
    e3 = q + 2 * p * torch.cos(phi + 2 * torch.pi / 3)
    e2 = 3 * q - e1 - e3
    return torch.stack([e1, e2, e3], dim=-1).to(G.dtype)


def flow_strain_hinge_loss(flow_field, flow_min_zyx, flow_max_zyx, num_points,
                           z_lo, z_hi, threshold, eps_voxels=1.0, mode='eig',
                           generator=None, with_metrics=False):
    """mean(relu(|rate| - threshold)^2) over random cylinder points and every
    slab; ``rate`` is the symmetric strain-rate eigenvalues (``mode='eig'``)
    or d u_z / d z alone (``mode='zz'``). Returns (loss, metrics)."""
    points = sample_cylinder_points(num_points, flow_min_zyx, flow_max_zyx, z_lo, z_hi,
                                    generator=generator)
    total = points.new_zeros(())
    metrics = {}
    max_abs = points.new_zeros(())
    frac_over = points.new_zeros(())
    for stage in range(flow_field.num_stages):
        G = physical_velocity_gradient(
            direct_velocity_sampler(flow_field, stage), points,
            flow_min_zyx, flow_max_zyx, eps_voxels)
        rate = strain_rate_eigenvalues(G) if mode == 'eig' else G[:, 0, 0, None]
        excess = torch.relu(rate.abs() - threshold)
        total = total + (excess ** 2).sum(-1).mean()
        if with_metrics:
            with torch.no_grad():
                max_abs = torch.maximum(max_abs, rate.abs().max())
                frac_over = frac_over + (excess > 0).any(-1).float().mean()
    loss = total / flow_field.num_stages
    if with_metrics:
        metrics = {
            'flow_strain_max_abs_rate': max_abs.detach(),
            'flow_strain_frac_over': (frac_over / flow_field.num_stages).detach(),
        }
    return loss, metrics


def map_dzz_hinge_loss(slice_to_spiral, umbilicus_transform, flow_min_zyx, flow_max_zyx,
                       num_points, z_lo, z_hi, threshold, eps_voxels=0.5,
                       min_ratio=1e-3, generator=None, with_metrics=False):
    """Map-level fallback: mean(relu(|log(d sz / d z)| - threshold)^2) of the
    integrated slice -> spiral transform, by a central difference of step
    ``eps_voxels`` along physical z, at random points of the flow cylinder
    (shifted onto the umbilicus). ``d sz / d z`` is floored at ``min_ratio``
    so a fold costs a large finite penalty. Must be evaluated through the
    iteration's own transform instance (its cached integrator owns the fused
    gradient accumulators)."""
    points = sample_cylinder_points(num_points, flow_min_zyx, flow_max_zyx, z_lo, z_hi,
                                    generator=generator)
    with torch.no_grad():
        points = umbilicus_transform(points)
    dz = torch.zeros_like(points)
    dz[:, 0] = eps_voxels
    sz = slice_to_spiral(torch.cat([points + dz, points - dz]))[:, 0]
    ratio = (sz[:num_points] - sz[num_points:]) / (2.0 * eps_voxels)
    log_ratio = torch.log(ratio.clamp(min=min_ratio))
    excess = torch.relu(log_ratio.abs() - threshold)
    loss = (excess ** 2).mean()
    metrics = {}
    if with_metrics:
        metrics = {
            'flow_strain_max_abs_rate': log_ratio.detach().abs().max(),
            'flow_strain_frac_over': (excess.detach() > 0).float().mean(),
        }
    return loss, metrics


def _flow_diffeomorphism_of(slice_to_spiral):
    """The IntegratedFlowDiffeomorphism instance inside a slice -> spiral
    transform (ComposeTransform([gap, flip?, flow, linear, umbilicus]).inv)."""
    from transforms import IntegratedFlowDiffeomorphism
    for part in slice_to_spiral.inv.parts:
        if isinstance(part, IntegratedFlowDiffeomorphism):
            return part
    raise ValueError('no flow diffeomorphism in the slice -> spiral transform')


def flow_singular_values(diffeomorphism, points_zyx, eps_voxels=0.5):
    """Singular values (descending) of the Jacobian of the flow
    diffeomorphism's inverse (flow-frame voxels -> canonical Cartesian
    voxels, both Euclidean, so a rigid rotation has all sigma = 1), by
    central differences of step ``eps_voxels``; via the closed-form
    eigenvalues of J^T J (float64). Also returns det J (sign: folds)."""
    n = points_zyx.shape[0]
    offsets = torch.eye(3, dtype=points_zyx.dtype, device=points_zyx.device) * eps_voxels
    queries = torch.cat([points_zyx[None] + offsets[:, None], points_zyx[None] - offsets[:, None]])  # 6, n, 3
    out = diffeomorphism._inverse(queries.reshape(-1, 3)).reshape(2, 3, n, 3)
    J = ((out[0] - out[1]) / (2.0 * eps_voxels)).permute(1, 2, 0)  # n, i (output), j (input)
    JtJ = J.transpose(-1, -2) @ J
    sigma2 = strain_rate_eigenvalues(JtJ)
    return sigma2, torch.linalg.det(J.detach())


def sv_hinge_loss(slice_to_spiral, flow_min_zyx, flow_max_zyx, num_points, z_lo, z_hi,
                  threshold, eps_voxels=0.5, min_sigma=1e-3, generator=None,
                  with_metrics=False):
    """Rotation-invariant map-level hinge: mean over random flow-cylinder
    points of sum_i relu(|log sigma_i| - threshold)^2, sigma_i the singular
    values of the flow diffeomorphism's (inverse) Jacobian, floored at
    ``min_sigma``. Evaluated through the iteration's own transform instance
    (its cached integrator owns the fused gradient accumulators)."""
    points = sample_cylinder_points(num_points, flow_min_zyx, flow_max_zyx, z_lo, z_hi,
                                    generator=generator)
    sigma2, det = flow_singular_values(_flow_diffeomorphism_of(slice_to_spiral), points, eps_voxels)
    log_sigma = 0.5 * torch.log(sigma2.clamp(min=min_sigma ** 2))
    excess = torch.relu(log_sigma.abs() - threshold)
    loss = (excess ** 2).sum(-1).mean()
    metrics = {}
    if with_metrics:
        metrics = {
            'flow_strain_max_abs_rate': log_sigma.detach().abs().max(),
            'flow_strain_frac_over': (excess.detach() > 0).any(-1).float().mean(),
            'flow_strain_frac_folded': (det <= 0).float().mean(),
        }
    return loss, metrics
