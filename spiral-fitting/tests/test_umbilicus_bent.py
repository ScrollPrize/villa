"""The bent-cylinder umbilicus transform (transforms.BentUmbilicusTransform):
the radial fade inside canonical slices tilted perpendicular to the smoothed
centreline; exactly the fade on a vertical centreline; guarded, invertible
with implicit gradients; the winding frame correction and the export rows."""
import numpy as np
import pytest
import torch

from transforms import (
    BentUmbilicusTransform, RadialFadeUmbilicusTransform, SpiralAndTransform,
    UMBILICUS_BENT_MAX_CURVATURE_RADIUS, UmbilicusFrameTransform,
    check_umbilicus_bent_invertible, umbilicus_bent_curvature, umbilicus_bent_fade_table,
    umbilicus_bent_spiral_z_range, umbilicus_bent_tables, umbilicus_fade_table,
    umbilicus_frame_offset)

RADIUS = 300.
FLOW_RADIUS = 400.
Z = 600
SIGMA = 300.
TILT = 0.35  # dy/dz of the leaning axis (about 19 degrees)


def leaning_umbilicus(jump=120., width=30., tilt=TILT, lo=-1500, hi=Z + 1500, dtype=torch.float32):
    """A leaning umbilicus (y drifts by ``tilt`` per slice, x a little) with
    a sideways kink of ``jump`` voxels in the middle of [0, Z), sampled at
    unit spacing over [lo, hi)."""
    z = torch.arange(lo, hi, dtype=torch.float64)
    y = 20. + tilt * z + jump * torch.sigmoid((z - Z / 2) / width)
    x = -10. + 0.1 * z + 0.3 * jump * torch.sigmoid((z - Z / 3) / width)
    return torch.stack([z, y, x], dim=-1).to(dtype)


def bent(umbilicus=None, sigma=SIGMA, radius=RADIUS, s_lo=-200., s_hi=Z + 200., dtype=torch.float32):
    umbilicus = leaning_umbilicus() if umbilicus is None else umbilicus
    fade_table, frame_table = umbilicus_bent_tables(umbilicus, sigma, s_lo, s_hi, FLOW_RADIUS)
    return BentUmbilicusTransform(fade_table.to(dtype), frame_table.to(dtype), radius)


def random_points(n, dtype=torch.float32, seed=0, radius=1.2 * FLOW_RADIUS):
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, 1, generator=g, dtype=torch.float64) * (Z + 80) - 40
    yx = (torch.rand(n, 2, generator=g, dtype=torch.float64) * 2 - 1) * radius
    return torch.cat([z, yx], dim=-1).to(dtype)


def test_frame_rotation_is_the_minimal_rotation_to_the_tangent():
    g = torch.Generator().manual_seed(1)
    slope = (torch.rand(50, 2, generator=g, dtype=torch.float64) * 2 - 1) * 0.8
    eye = torch.eye(3, dtype=torch.float64)
    columns = [umbilicus_frame_offset(slope, eye[k].expand(50, 3)) + eye[k] for k in range(3)]
    rotation = torch.stack(columns, dim=-1)
    tangent = torch.cat([torch.ones(50, 1, dtype=torch.float64), slope], -1)
    tangent = tangent / tangent.norm(dim=-1, keepdim=True)
    np.testing.assert_allclose(rotation[..., 0].numpy(), tangent.numpy(), atol=1e-12)
    np.testing.assert_allclose((rotation.transpose(1, 2) @ rotation).numpy(),
                               np.broadcast_to(np.eye(3), (50, 3, 3)), atol=1e-12)
    np.testing.assert_allclose(torch.linalg.det(rotation).numpy(), 1., atol=1e-12)
    # No twist about the vertical: the horizontal direction perpendicular to
    # the tilt is fixed.
    perpendicular = torch.stack([torch.zeros(50, dtype=torch.float64), -slope[:, 1], slope[:, 0]], -1)
    np.testing.assert_allclose(umbilicus_frame_offset(slope, perpendicular).numpy(), 0., atol=1e-12)
    # The transpose is the inverse rotation.
    v = torch.randn(50, 3, generator=g, dtype=torch.float64)
    forward = v + umbilicus_frame_offset(slope, v)
    np.testing.assert_allclose((forward + umbilicus_frame_offset(slope, forward, transpose=True)).numpy(),
                               v.numpy(), atol=1e-12)
    # A vertical tangent gives exactly no offset.
    assert torch.equal(umbilicus_frame_offset(torch.zeros(5, 2), torch.randn(5, 3, generator=g).float()),
                       torch.zeros(5, 3))


def test_round_trip_and_slices_are_perpendicular_planes():
    transform = bent()
    points = random_points(20000)
    forward = transform(points)
    np.testing.assert_allclose(transform.inv(forward).numpy(), points.numpy(), atol=3e-3)
    np.testing.assert_allclose(transform(transform.inv(points)).numpy(), points.numpy(), atol=3e-3)
    # Every canonical slice lands in the plane through C(s) perpendicular
    # to the centreline's tangent.
    u_bar, slope, _ = transform.frame._axis(points[:, 0])
    tangent = torch.cat([torch.ones_like(slope[:, :1]), slope], -1)
    tangent = tangent / tangent.norm(dim=-1, keepdim=True)
    centre = torch.cat([points[:, :1], u_bar], -1)
    assert float(((forward - centre) * tangent).sum(-1).abs().max()) < 2e-3
    # The slices do tilt: volume z varies across a slice.
    assert float((forward[:, 0] - points[:, 0]).abs().max()) > 100.


def test_round_trip_float64_is_exact():
    transform = bent(leaning_umbilicus(dtype=torch.float64), dtype=torch.float64)
    points = random_points(5000, dtype=torch.float64)
    np.testing.assert_allclose(transform.inv(transform(points)).numpy(), points.numpy(), atol=1e-8)


def test_core_follows_the_umbilicus_crossing():
    """Canonical p = 0 lands on the (shear-smoothed) umbilicus."""
    from transforms import smoothed_umbilicus_yx
    umbilicus = leaning_umbilicus(dtype=torch.float64)
    transform = bent(umbilicus, dtype=torch.float64)
    s = torch.arange(0., Z, 5., dtype=torch.float64)
    core = transform(torch.stack([s, torch.zeros_like(s), torch.zeros_like(s)], -1))
    u = smoothed_umbilicus_yx(umbilicus.float()).double()
    expected = np.stack([np.interp(core[:, 0].numpy(), umbilicus[:, 0].numpy(), u[:, k].numpy())
                         for k in (0, 1)], -1)
    np.testing.assert_allclose(core[:, 1:].numpy(), expected, atol=0.05)


def vertical_tables(umbilicus, axis_yx=(5., -7.)):
    """A straight vertical centreline at ``axis_yx`` (frame table with zero
    slope), the bent fade table on it, and the radial fade's own table
    (z, u, u_bar) for the same umbilicus."""
    s = umbilicus[:, :1]
    axis = torch.tensor(axis_yx).expand(len(s), 2)
    frame_table = torch.cat([s, axis, torch.zeros(len(s), 4)], -1)
    lo, hi = float(s[600, 0]), float(s[-600, 0])
    fade_table = umbilicus_bent_fade_table(umbilicus, frame_table, lo, hi)
    keep = (s[:, 0] >= lo) & (s[:, 0] <= hi)
    from transforms import smoothed_umbilicus_yx
    reference = torch.cat([s, smoothed_umbilicus_yx(umbilicus), axis], -1)[keep]
    return fade_table, frame_table, reference


def test_reduces_exactly_to_the_radial_fade_on_a_vertical_centreline():
    umbilicus = leaning_umbilicus(tilt=0.)
    fade_table, frame_table, reference = vertical_tables(umbilicus)
    # The bent fade table is the fade's (z, u, u_bar), bit for bit.
    assert torch.equal(fade_table, reference)
    transform = BentUmbilicusTransform(fade_table, frame_table, RADIUS)
    fade = RadialFadeUmbilicusTransform(reference, RADIUS)
    points = random_points(20000)
    assert torch.equal(transform(points), fade(points))
    assert torch.equal(transform.inv(points), fade.inv(points))
    # Gradients too.
    a = points[:64].clone().requires_grad_(True)
    b = points[:64].clone().requires_grad_(True)
    assert torch.autograd.grad(transform.inv(a).square().sum(), a)[0].equal(
        torch.autograd.grad(fade.inv(b).square().sum(), b)[0])


def test_invertibility_guard():
    umbilicus = leaning_umbilicus(jump=250.)
    fade_table, frame_table = umbilicus_bent_tables(umbilicus, 60., -200., Z + 200., FLOW_RADIUS)
    with pytest.raises(ValueError, match='not be safely invertible'):
        check_umbilicus_bent_invertible(fade_table, frame_table, RADIUS, FLOW_RADIUS, -32., Z + 32.)
    # Heavier smoothing admits the same umbilicus.
    fade_table, frame_table = umbilicus_bent_tables(umbilicus, 600., -200., Z + 200., FLOW_RADIUS)
    bound, _ = check_umbilicus_bent_invertible(fade_table, frame_table, RADIUS, FLOW_RADIUS,
                                               -32., Z + 32.)
    assert 0 < bound < UMBILICUS_BENT_MAX_CURVATURE_RADIUS
    inside = (frame_table[:, 0] >= -32.) & (frame_table[:, 0] <= Z + 32.)
    curvature = umbilicus_bent_curvature(frame_table)[inside]
    assert float(curvature.max()) * FLOW_RADIUS <= bound + 1e-6


def test_crossing_guard_refuses_an_umbilicus_that_folds_back():
    # The umbilicus runs back against the centreline's lean faster than the
    # planes advance: its crossings are not monotone.
    z = torch.arange(-1500., Z + 1500.)
    y = 0.4 * z - 600. * torch.sigmoid((z - Z / 2) / 3.)
    umbilicus = torch.stack([z, y, torch.zeros_like(z)], -1)
    s = umbilicus[:, :1]
    frame_table = torch.cat([s, 0.4 * s, torch.zeros_like(s), torch.full_like(s, 0.4),
                             torch.zeros(len(s), 3)], -1)
    with pytest.raises(ValueError, match='monotonically'):
        umbilicus_bent_fade_table(umbilicus, frame_table, 0., Z)


def test_jacobian_determinant_is_positive():
    transform = bent(leaning_umbilicus(dtype=torch.float64), dtype=torch.float64)
    points = random_points(4000, dtype=torch.float64, radius=FLOW_RADIUS / np.sqrt(2))
    eps = 1e-3
    columns = []
    for k in range(3):
        step = torch.zeros(3, dtype=torch.float64)
        step[k] = eps
        columns.append((transform(points + step) - transform(points - step)) / (2 * eps))
    det = torch.linalg.det(torch.stack(columns, dim=-1))
    assert float(det.min()) > 0.1


def test_gradients():
    transform = bent(leaning_umbilicus(dtype=torch.float64), dtype=torch.float64)
    points = random_points(64, dtype=torch.float64, seed=3).requires_grad_(True)
    assert torch.autograd.gradcheck(transform, (points,), atol=1e-6)
    assert torch.autograd.gradcheck(transform.inv, (points,), atol=1e-6)
    one = random_points(1, dtype=torch.float64, seed=4)
    forward = torch.autograd.functional.jacobian(transform, one).reshape(3, 3)
    inverse = torch.autograd.functional.jacobian(transform.inv, transform(one)).reshape(3, 3)
    np.testing.assert_allclose((inverse @ forward).numpy(), np.eye(3), atol=1e-8)


def test_spiral_z_range_covers_the_window():
    umbilicus = leaning_umbilicus()
    lo, hi = umbilicus_bent_spiral_z_range(umbilicus, SIGMA, 0., float(Z), FLOW_RADIUS)
    # About FLOW_RADIUS * tan(tilt) beyond the window at each end.
    assert lo < -0.25 * FLOW_RADIUS * TILT and hi > Z + 0.25 * FLOW_RADIUS * TILT
    assert lo > -1.2 * FLOW_RADIUS and hi < Z + 1.2 * FLOW_RADIUS


MODEL_CONFIG = {
    'model_initial_dr_per_winding': 16., 'model_flow_voxel_resolution': 32,
    'model_flow_field_type': 'cartesian', 'model_num_flow_stages': 1,
    'model_linear_z_resolution': 48, 'model_gap_expander_logit_resolution': 24,
    'model_gap_expander_num_windings': 6, 'model_gap_expander_capacity_windings': 6,
    'model_gap_expander_min_gap': 1.0, 'model_gap_expander_softplus_bias': 4.0,
    'model_gap_expander_lr_scale': 0.3, 'output_first_winding': 1,
    'model_flow_bounds_radius': FLOW_RADIUS, 'model_umbilicus_fade_radius_fraction': 0.75,
    'model_umbilicus_fade_axis_sigma_fraction': 0.75,
}
FLOW_Z = (-200, Z + 200)


def make_model(**overrides):
    umbilicus = leaning_umbilicus()
    window = umbilicus[(umbilicus[:, 0] >= 0) & (umbilicus[:, 0] < Z)]
    return SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([FLOW_Z[0], -400, -400]),
        flow_max_corner_zyx=torch.tensor([FLOW_Z[1], 400, 400]),
        umbilicus_zyx=window, umbilicus_curve_zyx=umbilicus,
        config={**MODEL_CONFIG, **overrides})


def test_model_bent_is_opt_in_and_checkpointed():
    shear = make_model()
    assert not shear.umbilicus_frame_differs_from_shear and not shear.umbilicus_bent
    model = make_model(model_umbilicus_transform='bent')
    assert isinstance(model.umbilicus_transform, BentUmbilicusTransform)
    assert model.umbilicus_bent and model.umbilicus_frame_differs_from_shear
    assert not model.umbilicus_fade_enabled
    state = model.state_dict()
    assert 'umbilicus_fade_table' in state and 'umbilicus_bent_frame_table' in state
    reloaded = SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([FLOW_Z[0], -400, -400]),
        flow_max_corner_zyx=torch.tensor([FLOW_Z[1], 400, 400]),
        umbilicus_zyx=leaning_umbilicus(jump=60.),
        config={**MODEL_CONFIG, 'model_umbilicus_transform': 'bent'})
    reloaded.load_state_dict(state)
    assert torch.equal(reloaded.umbilicus_bent_frame_table, model.umbilicus_bent_frame_table)
    points = random_points(2000)
    transform = model.get_slice_to_spiral_transform()
    with torch.no_grad():
        np.testing.assert_allclose(transform.inv(transform(points)).numpy(), points.numpy(),
                                   atol=5e-3)
    with pytest.raises(ValueError, match='not be safely invertible|monotonically'):
        make_model(model_umbilicus_transform='bent', model_umbilicus_fade_axis_sigma_fraction=0.05)


def test_spiral_z_for_volume_z_lands_at_the_sampled_height():
    model = make_model(model_umbilicus_transform='bent')
    g = torch.Generator().manual_seed(2)
    n = 3000
    angle = torch.rand(n, generator=g) * 2 * np.pi
    radius = torch.rand(n, generator=g) * 350
    z = torch.rand(n, generator=g) * Z
    spiral = torch.stack([z, radius * torch.sin(angle), radius * torch.cos(angle)], -1)
    remapped = model.spiral_z_for_volume_z(spiral)
    assert torch.equal(remapped[:, 1:], spiral[:, 1:])
    landed = model.umbilicus_transform(remapped)[:, 0]
    assert float((landed - z).abs().max()) < 1e-2
    assert float((remapped[:, 0] - z).abs().max()) > 50.
    # The shear and the fade sample their horizontal slices unchanged.
    assert make_model().spiral_z_for_volume_z(spiral) is spiral


def test_winding_frame_correction_keeps_the_seam_offset():
    """As for the fade: with the frame correction, c, its spread and the
    sheet labels relative to the bent model's angle are those under the
    shear (labels differ by a whole turn only where the two frames put a
    point on opposite sides of theta = 0)."""
    from types import SimpleNamespace
    from fiber_solve_inputs import (WindingSolve, undeformed_theta,
                                    umbilicus_frame_correction_turns)
    model = make_model(model_umbilicus_transform='bent')
    shear = model.shear_umbilicus_transform
    g = torch.Generator().manual_seed(5)
    n = 4000
    z = 40 + torch.rand(n, generator=g) * (Z - 80)
    angle = torch.rand(n, generator=g) * 2 * np.pi
    radius = 60 + torch.rand(n, generator=g) * 300
    umbilicus = leaning_umbilicus()
    centre = torch.from_numpy(np.stack([np.interp(z.numpy(), umbilicus[:, 0].numpy(),
                                                  umbilicus[:, k].numpy()) for k in (1, 2)], -1))
    zyx = torch.cat([z[:, None], centre + radius[:, None] * torch.stack(
        [torch.sin(angle), torch.cos(angle)], -1)], -1).numpy()
    w = np.floor(radius.numpy() / 16.) + angle.numpy() / (2 * np.pi) + 0.25

    def seam(model_theta, correction):
        solve = SimpleNamespace(w=w)
        line = WindingSolve.set_seam_offset(solve, model_theta, frame_correction_turns=correction)
        return solve, line

    theta_shear = undeformed_theta(model, zyx, umbilicus_transform=shear)
    theta_bent = undeformed_theta(model, zyx)
    reference, _ = seam(theta_shear, None)
    correction = umbilicus_frame_correction_turns(theta_bent, theta_shear)
    assert np.abs(correction).max() > 0.002
    corrected, line = seam(theta_bent, correction)
    assert 'umbilicus frame correction' in line
    assert corrected.c == pytest.approx(reference.c, abs=1e-6)
    assert corrected.c_spread_p99 == pytest.approx(reference.c_spread_p99, abs=1e-6)
    rho_reference = reference.w_s - theta_shear / (2 * np.pi) - reference.n0
    rho_corrected = corrected.w_s - theta_bent / (2 * np.pi) - corrected.n0
    np.testing.assert_allclose(rho_corrected, rho_reference, atol=1e-6)
    changed = corrected.n0 != reference.n0
    seam_crossed = np.abs(np.mod(theta_bent - theta_shear + np.pi, 2 * np.pi) - np.pi) \
        < np.abs(theta_bent - theta_shear) - 1e-9
    assert np.array_equal(changed, seam_crossed)


def test_export_rows_are_cross_sections():
    """build_mesh_grid's rows are canonical slices: under the bent model at
    step 0 each row's cells lie in one plane perpendicular to the
    centreline, the rows span the given range, and cells outside the
    volume window are -1."""
    from spiral_helpers import build_mesh_grid
    model = make_model(model_umbilicus_transform='bent')
    cfg = {**MODEL_CONFIG, 'output_step_size': 10, 'model_flow_bounds_z_margin': 32,
           'output_half_thickness': False, 'model_umbilicus_transform': 'bent'}
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding().detach()
    grid = build_mesh_grid(transform, dr, cfg, 0, Z, 5, row_z_range=FLOW_Z)
    assert float(grid.spiral_zs[0]) == FLOW_Z[0] and float(grid.spiral_zs[-1]) > FLOW_Z[1] - 11
    zyx = grid.scroll_zyxs
    valid = zyx[..., 0] != -1
    assert valid.any() and not valid.all()
    assert float(zyx[..., 0][valid].min()) >= 0 and float(zyx[..., 0][valid].max()) < Z
    frame = model.umbilicus_transform.frame
    worst = 0.
    for row in range(len(grid.spiral_zs)):
        if not valid[row].any():
            continue
        s = grid.spiral_zs[row:row + 1]
        u_bar, slope, _ = frame._axis(s)
        tangent = torch.cat([torch.ones(1, 1), slope], -1)
        tangent = tangent / tangent.norm()
        centre = torch.cat([s[:, None], u_bar], -1)
        worst = max(worst, float(((zyx[row][valid[row]] - centre) * tangent).sum(-1).abs().max()))
    assert worst < 0.05
    # Some rows are partly in the window: the tilted slices cross its ends.
    partial = valid.any(1) & ~valid.all(1)
    assert partial.any()
    # Without the bent transform the rows are the window's z levels as before.
    shear = make_model()
    grid = build_mesh_grid(shear.get_slice_to_spiral_transform(), dr, cfg, 0, Z, 5)
    assert float(grid.spiral_zs[0]) == -32
    row_z = grid.scroll_zyxs[..., 0]
    ok = row_z != -1
    np.testing.assert_allclose(row_z[ok].numpy(), grid.spiral_zs[:, None].expand_as(row_z)[ok].numpy(), atol=1e-3)
