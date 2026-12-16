"""Half thicknesses of exported winding surfaces (the ``half_in`` / ``half_out`` tifxyz channels).

A mesh vertex of winding ``w`` is ``slice_to_spiral_transform.inv`` of a spiral-space point (sz, y, x) whose
radius is ``dr * (w + theta / 2 pi)``. Its half-winding neighbours are the spiral points with the same sz and
theta at radius ``-dr / 2`` (inward, towards the umbilicus) and ``+dr / 2`` (outward): they lie on the fitted
mid-surfaces between this winding and windings ``w - 1`` and ``w + 1``. ``half_in`` / ``half_out`` are the
distances from the vertex to ``inv`` of those points measured along the winding surface's unit normal at the
vertex, ``|(inv(half point) - vertex) . n|``: how far a step along the normal (as a renderer samples a slab) goes
before it reaches the mid-surface, taking that surface as parallel to the sheet there. Where the transform
shears, the half-winding point lies off the normal, and its straight distance would overstate the reach. They are
exact where the spacing to the two neighbours differs, and a vertex spliced from patch geometry is measured from
its own position (with the normal of the fitted surface at its spiral point).

The normal is the cross product of the surface's scroll-space tangents along z and along the winding, central
differences of ``inv`` over ``TANGENT_STEP`` fit voxels. The winding tangent is the circle's at the vertex's
radius: the spiral's own pitch tilts it by ``dr / (2 pi r)`` radians, which is ignored (below 1/(2 pi w) at
winding ``w``).

Values are written in the voxels the xyz channels are written in (full-resolution scan voxels); a vertex that is
invalid (-1 in x/y/z) or whose distance is not finite gets ``INVALID``.
"""
import torch

CHANNELS = ('half_in', 'half_out')
INVALID = -1.0
TANGENT_STEP = 2.0


def half_winding_points(spiral_points, dr_per_winding):
    """``(N, 3)`` spiral (sz, y, x) points -> ``(2, N, 3)``: the same sz and theta at radius - / + ``dr / 2``
    (finite everywhere; the inward point is meaningless where the radius is below ``dr / 2``)."""
    yx = spiral_points[:, 1:]
    radius = torch.linalg.norm(yx, dim=-1, keepdim=True).clamp_min(1e-6)
    step = (0.5 * float(dr_per_winding)) / radius
    sz = spiral_points[:, :1]
    return torch.stack([torch.cat([sz, yx * (1 - step)], dim=-1),
                        torch.cat([sz, yx * (1 + step)], dim=-1)])


def surface_normals(slice_to_spiral_transform, spiral_points, step=TANGENT_STEP):
    """``(N, 3)`` unit scroll-space (zyx) normals of the winding surfaces through ``spiral_points`` (sign
    arbitrary): the cross product of ``inv``'s central differences along sz and along the circle through the
    point. Four inverse evaluations per point; NaN where the tangents are degenerate."""
    sz, yx = spiral_points[:, :1], spiral_points[:, 1:]
    radius = torch.linalg.norm(yx, dim=-1, keepdim=True).clamp_min(1e-6)
    angle = step / radius
    perp = torch.stack([-yx[:, 1], yx[:, 0]], dim=-1)    # yx turned a quarter: the circle's direction

    def turned(sign):
        return torch.cat([sz, yx * torch.cos(angle) + perp * (sign * torch.sin(angle))], dim=-1)

    dz = torch.zeros_like(spiral_points)
    dz[:, 0] = step
    inv = slice_to_spiral_transform.inv
    along_z = inv(spiral_points + dz) - inv(spiral_points - dz)
    along_winding = inv(turned(1.0)) - inv(turned(-1.0))
    normal = torch.linalg.cross(along_z, along_winding, dim=-1)
    length = torch.linalg.norm(normal, dim=-1, keepdim=True)
    return torch.where(length > 0, normal / length, torch.full_like(normal, float('nan')))


@torch.inference_mode()
def half_thicknesses(slice_to_spiral_transform, spiral_points, scroll_points, dr_per_winding):
    """``(N, 2)`` float32 (half_in, half_out) of the vertices ``scroll_points`` (``(N, 3)`` scroll zyx, -1
    sentinel rows invalid) placed at ``spiral_points``, in the transform's (fit) voxels: the reach along the
    surface normal to the half-winding points; ``INVALID`` where the vertex is invalid or a distance is not
    finite, and inward where the spiral radius is at most ``dr / 2`` (no winding inside). Six inverse evaluations
    per vertex."""
    scroll = scroll_points.to(spiral_points.device, spiral_points.dtype)
    normal = surface_normals(slice_to_spiral_transform, spiral_points)
    dist = torch.stack([
        ((slice_to_spiral_transform.inv(half) - scroll) * normal).sum(dim=-1).abs()
        for half in half_winding_points(spiral_points, dr_per_winding)], dim=-1).to(torch.float32)
    invalid = (scroll == -1.0).all(dim=-1)
    dist[invalid] = INVALID
    dist[torch.linalg.norm(spiral_points[:, 1:], dim=-1) <= 0.5 * float(dr_per_winding), 0] = INVALID
    dist[~torch.isfinite(dist)] = INVALID
    return dist.contiguous()


def written_channels(block, coordinate_scale, layout=None):
    """``{name: (rows, cols) float32 numpy}`` for ``save_tifxyz(channels=...)`` from a ``(rows, cols, 2)``
    half-thickness block in fit voxels: scaled like the xyz to the written voxels and put in ``layout``."""
    block = torch.as_tensor(block)
    scaled = torch.where(block == INVALID, block, block * float(coordinate_scale))
    out = {}
    for index, name in enumerate(CHANNELS):
        grid = scaled[..., index].cpu().numpy().astype('float32')
        out[name] = layout.apply(grid) if layout is not None else grid
    return out
