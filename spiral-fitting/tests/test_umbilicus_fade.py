"""The radial-fade umbilicus transform (transforms.RadialFadeUmbilicusTransform):
an invertible, radius-dependent per-slice translation whose core follows the
umbilicus and whose walls follow a smoothed axis; the shear is unchanged by
default; the fiber winding coordinate is re-read in the fade's frame."""
import numpy as np
import pytest
import torch

from transforms import (
    RadialFadeUmbilicusTransform, SpiralAndTransform, UmbilicusTransform,
    UMBILICUS_FADE_MAX_SLOPE, check_umbilicus_fade_invertible, umbilicus_fade_table,
    umbilicus_fade_weight)

RADIUS = 300.
Z = 600


def kinked_umbilicus(jump=150., width=30., dtype=torch.float32):
    """An umbilicus with a sideways kink of ``jump`` voxels over ``width``
    slices in the middle of [0, Z), plus a gentle drift."""
    z = torch.arange(Z, dtype=torch.float64)
    y = 20. + jump * torch.sigmoid((z - Z / 2) / width) + 0.05 * z
    x = -10. + 0.3 * jump * torch.sigmoid((z - Z / 3) / width)
    return torch.stack([z, y, x], dim=-1).to(dtype)


def random_points(n, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, 1, generator=g, dtype=torch.float64) * (Z + 80) - 40
    yx = (torch.rand(n, 2, generator=g, dtype=torch.float64) * 2 - 1) * 1.6 * RADIUS
    return torch.cat([z, yx], dim=-1).to(dtype)


def fade(umbilicus, sigma=300., radius=RADIUS):
    return RadialFadeUmbilicusTransform(umbilicus_fade_table(umbilicus, sigma), radius)


def test_weight_profile_and_gradient():
    p = torch.tensor([[0., 0.], [RADIUS / 2, 0.], [0., RADIUS], [RADIUS * 2, 1.]],
                     dtype=torch.float64, requires_grad=True)
    w, grad = umbilicus_fade_weight(p, RADIUS, with_gradient=True)
    np.testing.assert_allclose(w.detach().numpy(), [1., 0.5, 0., 0.], atol=1e-12)
    autograd, = torch.autograd.grad(w.sum(), p)
    np.testing.assert_allclose(grad.detach().numpy(), autograd.numpy(), atol=1e-12)
    assert torch.isfinite(autograd).all()
    # The steepest slope, which the invertibility bound uses.
    assert float(grad[1].detach().norm()) * RADIUS == pytest.approx(UMBILICUS_FADE_MAX_SLOPE)


def test_round_trip():
    transform = fade(kinked_umbilicus())
    points = random_points(20000)
    bound = check_umbilicus_fade_invertible(
        umbilicus_fade_table(kinked_umbilicus(), 300.), RADIUS, -40., Z + 40.)
    assert 0.1 < bound < 0.8
    forward = transform(points)
    np.testing.assert_allclose(transform.inv(forward).numpy(), points.numpy(), atol=2e-3)
    np.testing.assert_allclose(transform(transform.inv(points)).numpy(), points.numpy(), atol=2e-3)
    # z is untouched; the far field moves by the smoothed axis alone.
    assert torch.equal(forward[:, 0], points[:, 0])


def test_round_trip_float64_is_exact():
    transform = fade(kinked_umbilicus(dtype=torch.float64))
    points = random_points(5000, dtype=torch.float64)
    np.testing.assert_allclose(transform.inv(transform(points)).numpy(), points.numpy(),
                               atol=1e-9)


def test_core_follows_umbilicus_walls_follow_axis():
    umbilicus = kinked_umbilicus()
    table = umbilicus_fade_table(umbilicus, 300.)
    transform = RadialFadeUmbilicusTransform(table, RADIUS)
    z = torch.arange(0., Z, 7.)
    origin = torch.stack([z, torch.zeros_like(z), torch.zeros_like(z)], dim=-1)
    np.testing.assert_allclose(transform(origin)[:, 1:].numpy(),
                               UmbilicusTransform(umbilicus)(origin)[:, 1:].numpy(), atol=1e-4)
    wall = origin + torch.tensor([0., 0., RADIUS * 1.2])
    centres = table[:, 1:]
    expected = np.stack([np.interp(z.numpy(), table[:, 0].numpy(), centres[:, k].numpy())
                         for k in (2, 3)], axis=-1)
    np.testing.assert_allclose((transform(wall)[:, 1:] - wall[:, 1:]).numpy(), expected,
                               atol=1e-3)


def test_identical_to_the_shear_when_the_axis_is_the_umbilicus():
    umbilicus = kinked_umbilicus()
    shear = UmbilicusTransform(umbilicus)
    table = torch.cat([umbilicus[:, :1], shear._yx, shear._yx], dim=-1)
    transform = RadialFadeUmbilicusTransform(table, RADIUS)
    points = random_points(5000)
    assert torch.equal(transform(points), shear(points))
    assert torch.equal(transform.inv(points), shear.inv(points))


def test_invertibility_guard():
    umbilicus = kinked_umbilicus(jump=400.)
    table = umbilicus_fade_table(umbilicus, 400.)
    with pytest.raises(ValueError, match='not be safely invertible'):
        check_umbilicus_fade_invertible(table, 150.)
    # A larger fade radius admits it.
    assert check_umbilicus_fade_invertible(table, 1200.) < 0.8


def test_jacobian_determinant_is_positive():
    transform = fade(kinked_umbilicus())
    points = random_points(4000, dtype=torch.float64)
    eps = 1e-3
    columns = []
    for k in (1, 2):
        step = torch.zeros(3, dtype=torch.float64)
        step[k] = eps
        columns.append((transform(points + step) - transform(points - step))[:, 1:] / (2 * eps))
    jacobian = torch.stack(columns, dim=-1)
    det = torch.linalg.det(jacobian)
    bound = check_umbilicus_fade_invertible(
        umbilicus_fade_table(kinked_umbilicus(), 300.), RADIUS, -40., Z + 40.)
    assert float(det.min()) >= 1 - bound - 1e-6


def test_gradients():
    umbilicus = kinked_umbilicus(dtype=torch.float64)
    transform = fade(umbilicus)
    points = random_points(64, dtype=torch.float64, seed=3).requires_grad_(True)
    assert torch.autograd.gradcheck(transform, (points,), atol=1e-6)
    assert torch.autograd.gradcheck(transform.inv, (points,), atol=1e-6)
    # The inverse's gradient is the inverse of the forward Jacobian.
    one = random_points(1, dtype=torch.float64, seed=4)
    forward = torch.autograd.functional.jacobian(transform, one).reshape(3, 3)
    inverse = torch.autograd.functional.jacobian(transform.inv, transform(one)).reshape(3, 3)
    np.testing.assert_allclose((inverse @ forward).numpy(), np.eye(3), atol=1e-8)


MODEL_CONFIG = {
    'model_initial_dr_per_winding': 16., 'model_flow_voxel_resolution': 32,
    'model_flow_field_type': 'cartesian', 'model_num_flow_stages': 1,
    'model_linear_z_resolution': 48, 'model_gap_expander_logit_resolution': 24,
    'model_gap_expander_num_windings': 6, 'model_gap_expander_capacity_windings': 6,
    'model_gap_expander_min_gap': 1.0, 'model_gap_expander_softplus_bias': 4.0,
    'model_gap_expander_lr_scale': 0.3, 'output_first_winding': 1,
    'model_flow_bounds_radius': 400,
}


def make_model(**overrides):
    return SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([-32, -400, -400]),
        flow_max_corner_zyx=torch.tensor([Z + 32, 400, 400]),
        umbilicus_zyx=kinked_umbilicus(), config={**MODEL_CONFIG, **overrides})


def test_model_default_is_the_shear_and_fade_is_opt_in():
    shear = make_model()
    assert isinstance(shear.umbilicus_transform, UmbilicusTransform)
    assert not shear.umbilicus_fade_enabled
    assert 'umbilicus_fade_table' not in shear.state_dict()
    faded = make_model(model_umbilicus_transform='radial_fade',
                       model_umbilicus_fade_radius_fraction=0.75,
                       model_umbilicus_fade_axis_sigma_fraction=0.75)
    assert isinstance(faded.umbilicus_transform, RadialFadeUmbilicusTransform)
    assert faded.umbilicus_fade_radius == pytest.approx(300.)
    state = faded.state_dict()
    assert 'umbilicus_fade_table' in state
    # The stored table wins over whatever umbilicus the loader passes.
    reloaded = SpiralAndTransform(
        flow_integration_steps=3, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([-32, -400, -400]),
        flow_max_corner_zyx=torch.tensor([Z + 32, 400, 400]),
        umbilicus_zyx=kinked_umbilicus(jump=100.),
        config={**MODEL_CONFIG, 'model_umbilicus_transform': 'radial_fade',
                'model_umbilicus_fade_radius_fraction': 0.75,
                'model_umbilicus_fade_axis_sigma_fraction': 0.75})
    reloaded.load_state_dict(state)
    assert torch.equal(reloaded.umbilicus_fade_table, faded.umbilicus_fade_table)
    # The whole slice <-> spiral transform round-trips through the fade.
    points = random_points(2000)
    transform = faded.get_slice_to_spiral_transform()
    with torch.no_grad():
        np.testing.assert_allclose(transform.inv(transform(points)).numpy(), points.numpy(),
                                   atol=5e-3)
    with pytest.raises(ValueError, match='not be safely invertible'):
        make_model(model_umbilicus_transform='radial_fade',
                   model_umbilicus_fade_radius_fraction=0.1,
                   model_umbilicus_fade_axis_sigma_fraction=0.5)


def test_config_keys_are_registered():
    from config import (CHECKPOINT_MODEL_SHAPE_KEYS, Config, MODEL_STAGE_KEYS,
                        unaudited_prefixed_keys)
    config = Config().as_dict()
    keys = ('model_umbilicus_transform', 'model_umbilicus_fade_radius_fraction',
            'model_umbilicus_fade_axis_sigma_fraction')
    assert config['model_umbilicus_transform'] == 'shear'
    for key in keys:
        assert key in CHECKPOINT_MODEL_SHAPE_KEYS and key in MODEL_STAGE_KEYS
    assert not set(keys) & set(unaudited_prefixed_keys(config))


def test_winding_frame_correction_keeps_the_seam_offset():
    """Sheet points of a kinked scroll, labelled by the solve's winding
    coordinate around the umbilicus line: under the fade, with the frame
    correction, c, its spread and the sheet labels relative to the model's
    angle are those under the shear (labels may differ by the seam's
    whole turn only where the two frames put a point on opposite sides of
    theta = 0)."""
    from types import SimpleNamespace
    from fiber_solve_inputs import (WindingSolve, undeformed_theta,
                                    umbilicus_frame_correction_turns)
    faded = make_model(model_umbilicus_transform='radial_fade',
                       model_umbilicus_fade_radius_fraction=0.75,
                       model_umbilicus_fade_axis_sigma_fraction=0.75)
    shear = faded.shear_umbilicus_transform
    # Points at radii 60..360 around the true umbilicus line; their solve
    # winding is an integer sheet index plus their angle around that line.
    g = torch.Generator().manual_seed(5)
    n = 4000
    z = torch.rand(n, generator=g) * Z
    angle = torch.rand(n, generator=g) * 2 * np.pi
    radius = 60 + torch.rand(n, generator=g) * 300
    centre = torch.from_numpy(np.stack([np.interp(z.numpy(), kinked_umbilicus()[:, 0].numpy(),
                                                  kinked_umbilicus()[:, k].numpy()) for k in (1, 2)], -1))
    zyx = torch.cat([z[:, None], centre + radius[:, None] * torch.stack(
        [torch.sin(angle), torch.cos(angle)], -1)], -1).numpy()
    w = np.floor(radius.numpy() / 16.) + angle.numpy() / (2 * np.pi) + 0.25

    def seam(model_theta, correction):
        solve = SimpleNamespace(w=w)
        line = WindingSolve.set_seam_offset(solve, model_theta, frame_correction_turns=correction)
        return solve, line

    theta_shear = undeformed_theta(faded, zyx, umbilicus_transform=shear)
    theta_fade = undeformed_theta(faded, zyx)
    reference, _ = seam(theta_shear, None)
    correction = umbilicus_frame_correction_turns(theta_fade, theta_shear)
    assert np.abs(correction).max() > 0.01
    corrected, line = seam(theta_fade, correction)
    assert 'umbilicus frame correction' in line
    assert corrected.c == pytest.approx(reference.c, abs=1e-6)
    assert corrected.c_spread_p99 == pytest.approx(reference.c_spread_p99, abs=1e-6)
    rho_reference = reference.w_s - theta_shear / (2 * np.pi) - reference.n0
    rho_corrected = corrected.w_s - theta_fade / (2 * np.pi) - corrected.n0
    np.testing.assert_allclose(rho_corrected, rho_reference, atol=1e-6)
    changed = corrected.n0 != reference.n0
    seam_crossed = np.abs(np.mod(theta_fade - theta_shear + np.pi, 2 * np.pi) - np.pi) \
        < np.abs(theta_fade - theta_shear) - 1e-9
    assert np.array_equal(changed, seam_crossed)
    # Without the correction the offset's spread grows (here past the
    # solve's refusal threshold).
    from fiber_solve_inputs import WindingSolveError
    try:
        uncorrected, _ = seam(theta_fade, None)
    except WindingSolveError:
        return
    assert uncorrected.c_spread_p99 > reference.c_spread_p99 + 0.005
