"""One stationary velocity, integrated from CT coordinates into an ordered stack.

Coordinates for grid_sample are normalized XYZ. Feature channels and returned
mesh vertices use ZYX. No intermediate composition is rasterized.
"""
from itertools import permutations

import torch
from torch.nn import functional as F


_STEPS = 8
_MAX_STEP_LIP = .65


def _grid(side: int, like: torch.Tensor) -> torch.Tensor:
    t = torch.linspace(-1., 1., side, device=like.device, dtype=like.dtype)
    z, y, x = torch.meshgrid(t, t, t, indexing="ij")
    return torch.stack((x, y, z), -1)[None]


def step_bound(step: torch.Tensor) -> torch.Tensor:
    """Upper bound on the Lipschitz constant of the trilinear interpolant per cube.

    Each derivative column is a convex combination of four parallel edge
    differences divided by the knot spacing. Bound its norm by the largest
    such norm anywhere, then use the Frobenius bound on the spectral norm.
    """
    maxima = [step.diff(dim=d).square().sum(1).flatten(1).amax(1) for d in (2, 3, 4)]
    return torch.stack(maxima).sum(0).sqrt() * ((step.shape[-1] - 1) / 2)


def bounded_step(velocity: torch.Tensor, side: int) -> torch.Tensor:
    """ZYX knot velocities in voxels -> one contractive residual in normalized XYZ."""
    n = velocity.shape[-1]
    if velocity.shape[1:] != (3, n, n, n) or n < 3 or side < 2:
        raise ValueError("Expected three cubic velocity channels")
    # Each face can slide tangentially but cannot leave the cube. Smoothly
    # taper just the normal component over the outer four knot intervals.
    grid = _grid(n, velocity).movedim(-1, 1)
    t = ((1. - grid.abs()) * ((n - 1) / 8)).clamp(0., 1.)
    step = velocity.flip(1) * (t.square() * (3. - 2. * t)) * (2. / ((side - 1) * _STEPS))
    # A single scale per cube preserves vector directions. Detach the bound
    # so a limiting edge does not absorb the gradient of the whole volume.
    scale = _MAX_STEP_LIP / step_bound(step.detach()).clamp_min(_MAX_STEP_LIP)
    return step * scale[:, None, None, None, None]


def velocity_energy(step: torch.Tensor) -> torch.Tensor:
    """Mean squared spatial gradient of velocity, in voxels per voxel."""
    velocity = step * (_STEPS * (step.shape[-1] - 1) / 2)
    return sum(velocity.diff(dim=d).square().mean() for d in (2, 3, 4))


def _sample(field: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(field, xyz, mode="bilinear", padding_mode="border", align_corners=True)


def pull_normal(reference: torch.Tensor, normal: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    """Sample phi(x - d(x) n(x)). Positive d moves a level toward increasing phase."""
    side = reference.shape[-1]
    xyz = _grid(side, reference).expand(len(reference), -1, -1, -1, -1)
    offset = (normal * displacement).flip(1).movedim(1, -1) * (2. / (side - 1))
    # Cancel grid normalization roundoff at zero displacement without losing its derivative.
    return reference + (_sample(reference, xyz - offset) - _sample(reference, xyz))


def pull_phase(reference: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Evaluate phase by tracing each voxel through all steps, interpolating phase once."""
    xyz = _grid(reference.shape[-1], step).expand(len(step), -1, -1, -1, -1)
    for _ in range(_STEPS):
        xyz = xyz + _sample(step, xyz).movedim(1, -1)
    return _sample(reference, xyz)


def _check_lattice(zyx: torch.Tensor) -> None:
    """Certify the piecewise affine map used for mesh export, including its boundary.

    Mapping each face into itself gives boundary degree one by straight-line
    homotopy to identity. With all tetrahedra strictly positive, no two can
    overlap. Check the *same* six Kuhn simplices as the level extractor.
    """
    n = zyx.shape[0]
    for d in range(3):
        for end in (0, n - 1):
            if not (zyx[..., d].select(d, end) == end).all():
                raise ValueError("Flow moved a boundary face off the cube")
    # Chunk the volume to avoid six full-resolution determinant tensors.
    for chunk in range(0, n - 1, 8):
        block = zyx[chunk:chunk + 9]
        for order in permutations(range(3)):
            corner = [slice(None, -1)] * 3
            prev = block[tuple(corner)]
            edges = [None] * 3
            for d in order:
                corner[d] = slice(1, None)
                curr = block[tuple(corner)]
                edges[d] = curr - prev
                prev = curr
            det = (torch.linalg.cross(edges[0], edges[1]) * edges[2]).sum(-1)
            if not (det > 1.e-8).all():
                raise ValueError("Non-positive or degenerate flow tetrahedron, refusing mesh export")


@torch.no_grad()
def material_vertices(step: torch.Tensor, side: int) -> torch.Tensor:
    """Invert the actual Euler steps at reference knots and certify their PL extension."""
    step = step.double()
    if step.shape[0] != 1 or not (step_bound(step) < 1.).all():
        raise ValueError("Expected one strictly contractive flow step")
    target = _grid(side, step)
    # x + step(x) = target. A small residual at each fixed point is required,
    # and the final sampled map must independently pass the geometric check.
    for _ in range(_STEPS):
        x = target
        for _ in range(64):
            update = target - _sample(step, x).movedim(1, -1)
            if (update - x).abs().amax() < 1.e-10:
                break
            x = update
        else:
            raise ValueError("Inverse flow did not converge")
        target = update
    zyx = (target[0].flip(-1) + 1.) * ((side - 1) / 2)
    _check_lattice(zyx)
    return zyx
