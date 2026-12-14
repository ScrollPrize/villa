"""Synthetic tests of v12 geometry, including the exported triangles."""
import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.flow import (
    _check_lattice, material_vertices, step_bound,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import (
    chart_metrics, flow_phase_warp,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import extract_ordered_windings


def _cube(n):
    return torch.meshgrid(*[torch.arange(n) - (n - 1) / 2] * 3, indexing="ij")


def _section(mesh, z):
    """Intersect triangles with a generic non-integer Z plane, yielding YX segments."""
    tri = mesh["verts_zyx"][mesh["faces"]]
    a, b = tri, np.roll(tri, -1, axis=1)
    mask = (a[..., 0] < z) != (b[..., 0] < z)
    a, b = a[mask], b[mask]
    t = (z - a[:, :1]) / (b[:, :1] - a[:, :1])
    return (a + t * (b - a))[:, 1:].reshape(-1, 2, 2)


def _assert_no_intersections(segments):
    # Each pair must be separated by at least one supporting line. Ignore
    # shared endpoints of consecutive triangles in the same sheet.
    a, b = segments.transpose(1, 0, 2)
    normal = (b - a)[:, ::-1] * np.array([1., -1.])
    d0 = ((a[None] - a[:, None]) * normal[:, None]).sum(-1)
    d1 = ((b[None] - a[:, None]) * normal[:, None]).sum(-1)
    crosses = (np.minimum(d0, d1) < -1.e-9) & (np.maximum(d0, d1) > 1.e-9)
    assert not (crosses & crosses.T).any()


@pytest.mark.parametrize("case", ["hairpin", "S", "combined"])
def test_folded_mesh(case):
    z, y, x = _cube(40)
    base = (x - .78 * y)[None, None] / 7
    velocity = torch.zeros(1, 3, *x.shape)
    if case == "hairpin":
        # Turn a flat stack back on itself by localized rotation.
        base = x[None, None] / 7
        omega = 3.8 * torch.exp(-(x.square() + y.square()) / 95.)
        velocity[0, 1], velocity[0, 2] = -omega * x, omega * y
    elif case == "S":
        velocity[0, 1] = 8 * torch.sin(.39 * x)
    else:
        velocity[0, 1] = 10 * torch.tanh(x / 3) + 4 * torch.sin(.47 * x)
        velocity[0, 2] = 1.6 * torch.cos(.65 * x)
        velocity[0, 0] = torch.sin(.2 * y)
    out = flow_phase_warp(base, velocity / 12, torch.ones_like(base))
    assert chart_metrics(out)["axis_reverse"] == 0
    result = extract_ordered_windings(dict(out, band=torch.ones_like(base)))
    assert not result["rejected_levels"]
    meshes = result["windings"]
    assert len(meshes) >= 5
    assert sum(m["k"] == 0 for m in meshes) == 1
    lines = [_section(m, 19.37) for m in meshes]
    center = lines[next(i for i, m in enumerate(meshes) if m["k"] == 0)]
    hits = (center[:, 0, 0] > 19.51) != (center[:, 1, 0] > 19.51)
    assert hits.sum() >= 3
    _assert_no_intersections(np.concatenate(lines))


def test_independent_neighbors_and_velocity_conditioning():
    z, y, x = _cube(40)
    base = x[None, None] / 8
    v = torch.zeros(1, 3, *x.shape)
    v[0, 2] = .25 * torch.sin(x * torch.pi / 16)
    out = flow_phase_warp(base, v, torch.ones_like(base))
    meshes = extract_ordered_windings(dict(out, band=torch.ones_like(base)))["windings"]
    positions = {m["k"]: m["verts_zyx"][:, 2].mean() for m in meshes}
    assert positions[-1] > 12.5 and positions[1] < 26.5
    assert positions[0] == pytest.approx(19.5, abs=1.e-5)
    # Alternating rows would produce sharp streaks without averaging.
    v[0, 2] = torch.arange(40).remainder(2) * 2. - 1.
    assert flow_phase_warp(base, v, torch.ones_like(base))["flow_step"][..., 2:-2].abs().amax() == 0


def test_extreme_velocity_and_invalid_exports():
    torch.manual_seed(12)
    base = _cube(24)[0][None, None] * -.13
    v = torch.randn(1, 3, 24, 24, 24) * 1.e4
    out = flow_phase_warp(base, v, torch.ones_like(base))
    step = out["flow_step"]
    assert 0 < step_bound(step) <= .65001
    assert chart_metrics(out)["warp_min_step"] >= .34999
    with pytest.raises(ValueError, match="contractive"):
        material_vertices(3 * step, 24)
    grid = torch.stack(_cube(8), -1) + 3.5
    grid[3, 3, 3, 1] += 2.
    with pytest.raises(ValueError, match="tetrahedron"):
        _check_lattice(grid)


@pytest.mark.parametrize("axis", [1, -2, 3])
def test_identity_mesh_axes(axis):
    base = _cube(16)[abs(axis) - 1][None, None] * np.sign(axis) / 5
    out = flow_phase_warp(base, torch.zeros(1, 3, 16, 16, 16), torch.ones_like(base))
    torch.testing.assert_close(out["phi_192"][:, :, 1:-1, 1:-1, 1:-1], base[:, :, 1:-1, 1:-1, 1:-1])
    meshes = extract_ordered_windings(dict(out, band=torch.ones_like(base)))["windings"]
    assert [m["k"] for m in meshes] == [-1, 0, 1]
    for m in meshes:
        expected = 7.5 + np.sign(axis) * m["k"] * 5.
        np.testing.assert_allclose(m["verts_zyx"][:, abs(axis) - 1], expected, atol=2.e-5)
