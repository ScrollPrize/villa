"""Half thicknesses of exported winding surfaces (the ``half_in`` / ``half_out`` tifxyz channels).

A mesh vertex of winding ``w`` is ``slice_to_spiral_transform.inv`` of a spiral-space point (sz, y, x) whose
radius is ``dr * (w + theta / 2 pi)``. Its half-winding neighbours are the spiral points with the same sz and
theta at radius ``-dr / 2`` (inward, towards the umbilicus) and ``+dr / 2`` (outward): they lie on the fitted
mid-surfaces between this winding and windings ``w - 1`` and ``w + 1``. ``half_in`` / ``half_out`` are the
scroll-space distances from the vertex to ``inv`` of those points, so they are exact where the spacing to the two
neighbours differs, and a vertex spliced from patch geometry is measured from its own position.

Values are written in the voxels the xyz channels are written in (full-resolution scan voxels); a vertex that is
invalid (-1 in x/y/z) or whose distance is not finite gets ``INVALID``.
"""
import torch

CHANNELS = ('half_in', 'half_out')
INVALID = -1.0


def half_winding_points(spiral_points, dr_per_winding):
    """``(N, 3)`` spiral (sz, y, x) points -> ``(2, N, 3)``: the same sz and theta at radius - / + ``dr / 2``
    (finite everywhere; the inward point is meaningless where the radius is below ``dr / 2``)."""
    yx = spiral_points[:, 1:]
    radius = torch.linalg.norm(yx, dim=-1, keepdim=True).clamp_min(1e-6)
    step = (0.5 * float(dr_per_winding)) / radius
    sz = spiral_points[:, :1]
    return torch.stack([torch.cat([sz, yx * (1 - step)], dim=-1),
                        torch.cat([sz, yx * (1 + step)], dim=-1)])


@torch.inference_mode()
def half_thicknesses(slice_to_spiral_transform, spiral_points, scroll_points, dr_per_winding):
    """``(N, 2)`` float32 (half_in, half_out) of the vertices ``scroll_points`` (``(N, 3)`` scroll zyx, -1
    sentinel rows invalid) placed at ``spiral_points``, in the transform's (fit) voxels; ``INVALID`` where the
    vertex is invalid or a distance is not finite, and inward where the spiral radius is at most ``dr / 2``
    (no winding inside). Two inverse evaluations per vertex."""
    scroll = scroll_points.to(spiral_points.device, spiral_points.dtype)
    dist = torch.stack([
        torch.linalg.norm(slice_to_spiral_transform.inv(half) - scroll, dim=-1)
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
