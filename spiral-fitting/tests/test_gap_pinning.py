import math

import pytest
import torch

import pin_gap_table as cli
from gap_pinning import (PinTableSettings, build_target, pin_gap_table, pin_radii, radii_grid,
                         StripGeometry)
from sample_spiral import get_theta_and_radii
from transforms import GapExpanderParams, GapExpandingTransform

DR = 20.0
MAX_Z = 240.0
NO_LOG = dict(log=lambda *_: None)


def _model(num_windings=12):
    params = GapExpanderParams(resolution=24, min_z=0.0, max_z=MAX_Z,
                               num_windings=num_windings, dr_per_winding=DR)
    with torch.no_grad():
        # A non-trivial starting table: smooth gap variation.
        z = torch.linspace(0, 1, params.logits.shape[-2])[:, None]
        x = torch.linspace(0, 1, params.logits.shape[-1])[None, :]
        params.logits.copy_((0.002 * torch.sin(6 * x) * (1 + z))[None, None])
    dr = torch.tensor(DR)

    def make():
        return GapExpandingTransform(params, dr, 0.0, MAX_Z, gap_expander_lr_scale=0.3,
                                     min_gap=1.0, softplus_bias=4.0)
    return params, make


def _cli_settings(params):
    """The command line's default knobs."""
    args = cli.build_parser().parse_args(
        ['--checkpoint', 'c', '--inputs', 'i', '--cache', 'x', '--out-dir', 'o'])
    return cli.settings_from_args(args, params.num_by_winding.max(), 16.0), args.iterations


def _settings(params, **kw):
    base = dict(theta_nodes=int(params.num_by_winding.max()), fill_theta_voxels=16.0,
                fill_z_voxels=48.0, fill_passes=2, pin_spacing_voxels=16.0,
                confidence_scale=4.0)
    base.update(kw)
    return PinTableSettings(**base)


def _perturbation(u, z, G):
    # Zero for u <= 1 (sheet 0 and the pinned u = 1), smooth, one function of u
    # so seam-continuous.
    return 2.0 * torch.sin(math.pi * (u - 1).clamp(min=0) / (G - 1)) * (
        1 + 0.5 * torch.cos(2 * math.pi * z / MAX_Z))


def _pins(make, sheets, count, z_range=(5.0, MAX_Z - 5.0), seed=0, extra=None,
          theta_range=(0.0, 2 * math.pi), noise=0.0):
    generator = torch.Generator().manual_seed(seed)
    G = len(make().params.num_by_winding)
    sheet = torch.tensor(sheets)[torch.randint(len(sheets), (count,), generator=generator)]
    theta = theta_range[0] + torch.rand(count, generator=generator) * (theta_range[1] - theta_range[0])
    z = z_range[0] + torch.rand(count, generator=generator) * (z_range[1] - z_range[0])
    u = sheet + theta / (2 * math.pi)
    base = pin_radii(make(), theta, z, sheet)
    r = base + (_perturbation(u, z, G) if extra is None else extra(sheet, theta, z))
    r = r + noise * torch.randn(count, generator=generator)
    return {'theta': theta, 'z': z, 'r': r, 'sheet': sheet}


def test_target_table_is_seam_continuous_and_anchored_at_sheet_zero():
    params, make = _model()
    settings, _ = _cli_settings(params)
    plan = build_target(make(), _pins(make, list(range(2, 9)), 30000), settings)
    T = plan.geom.T
    assert float(plan.delta.abs().max()) > 1.0
    # The change: sheet 0 and u = 1 untouched, sheet k at 2pi is sheet k+1 at 0.
    assert float(plan.delta[:, 0].abs().max()) == 0.0
    assert float(plan.delta[:, 1, 0].abs().max()) == 0.0
    torch.testing.assert_close(plan.delta[:, :-1, T], plan.delta[:, 1:, 0], rtol=0, atol=0)
    torch.testing.assert_close(plan.target[:, :-1, T], plan.target[:, 1:, 0], rtol=0, atol=1e-4)


def test_fill_crosses_the_seam_into_the_next_sheet():
    # Pins only on sheet 4 just below theta = 2pi: the unrolled fill must carry
    # their change into sheet 5 just above theta = 0 (a per-sheet fill would
    # leave sheet 5 at zero there and open a step at the seam).
    params, make = _model()
    settings = _settings(params)
    pins = _pins(make, [4], 4000, theta_range=(2 * math.pi - 0.25, 2 * math.pi - 1e-3),
                 extra=lambda sheet, theta, z: torch.full_like(z, 3.0))
    plan = build_target(make(), pins, settings)
    T = plan.geom.T
    middle = slice(2, plan.geom.Z - 2)
    just_past = plan.delta[middle, 5, 1:4]
    assert float(just_past.min()) > 0.5
    torch.testing.assert_close(plan.delta[:, 4, T], plan.delta[:, 5, 0], rtol=0, atol=0)


def test_smooth_perturbation_is_reproduced_at_the_cli_defaults():
    params, make = _model()
    settings, iterations = _cli_settings(params)
    assert settings.fill_passes == 2
    pins = _pins(make, list(range(2, 9)), 30000)
    initial = (pins['r'] - pin_radii(make(), pins['theta'], pins['z'], pins['sheet'])).abs().mean()
    summary = pin_gap_table(make, params.logits, pins, settings, iterations, **NO_LOG)
    assert summary['target']['half_width_z_rows'] >= 1
    after = summary['writes'][-1]['pin_residual']
    # The default fill smooths over +-2 lattice rows (twice), so part of this
    # perturbation's z variation is smoothed away.
    assert after['mean'] < 0.3 * float(initial)
    theta = torch.linspace(0, 2 * math.pi, 50)
    radii = make().get_transformed_winding_radii(theta, torch.full_like(theta, 100.0))
    torch.testing.assert_close(radii[:, 0], DR * theta / (2 * math.pi))
    torch.testing.assert_close(radii[0, 1], torch.tensor(DR))


def test_repeated_writes_shrink_the_error_between_pixels():
    params, make = _model()
    pins = _pins(make, list(range(2, 9)), 30000)
    settings = _settings(params)
    summary = pin_gap_table(make, params.logits, pins, settings, 3, **NO_LOG)
    nodes = [w['node_write_error_changed_nodes']['mean'] for w in summary['writes']]
    assert nodes[-1] <= nodes[0]
    assert nodes[-1] < 0.05
    # Explicitly at the midpoints between gap 5's pixels, R_6 against the target.
    plan_settings = settings
    params2, make2 = _model()
    plan = build_target(make2(), pins, plan_settings)
    pin_gap_table(make2, params2.logits, pins, plan_settings, 3, **NO_LOG)
    geom = plan.geom
    j_of, phi = geom.pixel_theta()
    phi5 = phi[j_of == 5]
    mid = ((phi5[1:] + phi5[:-1]) / 2).float()
    theta = (2 * math.pi * mid)[None, :].expand(geom.Z, -1)
    z = geom.z_rows.float()[:, None].expand(-1, mid.numel())
    achieved = make2().get_transformed_winding_radii(theta.flatten(), z.flatten())[..., 6]
    tc = mid.double() * geom.T
    t0 = tc.floor().long()
    w = tc - t0
    target = torch.lerp(plan.target[:, 6, t0], plan.target[:, 6, t0 + 1], w[None, :])
    error = (achieved.view(geom.Z, -1).double() - target).abs()
    assert float(error.mean()) < 0.05


def test_noisy_pins_generalise_to_held_out_truth_and_writes_do_not_overfit():
    params, make = _model()
    G = len(params.num_by_winding)
    pins = _pins(make, list(range(2, 9)), 30000, noise=2.5, seed=3)
    truth = _pins(make, list(range(2, 9)), 5000, seed=4)  # noise-free held-out points
    unpinned = (truth['r'] - pin_radii(make(), truth['theta'], truth['z'], truth['sheet'])).abs().mean()
    settings, iterations = _cli_settings(params)
    summary = pin_gap_table(make, params.logits, pins, settings, iterations, holdout=truth, **NO_LOG)
    held = [w['holdout_residual']['mean'] for w in summary['writes']]
    assert held[-1] < 0.5 * float(unpinned)
    # Writes only refine toward the fixed target: no refit to the noise.
    assert all(b <= a + 0.01 for a, b in zip(held, held[1:]))
    assert G == 11


def test_min_gap_clamp_overrides_crossing_pins():
    params, make = _model()

    def crossing(sheet, theta, z):
        return torch.where(sheet == 4, torch.full_like(z, 15.0), torch.full_like(z, -15.0))
    pins = _pins(make, [4, 5], 20000, extra=crossing)
    settings = _settings(params)
    plan = build_target(make(), pins, settings)
    # The pins ask sheet 5 below sheet 4; the target is ordered with min_gap.
    assert plan.report['clamp_confident_nodes'] > 0
    steps = plan.target[:, 1:] - plan.target[:, :-1]
    assert float(steps.min()) >= 1.0 + settings.min_gap_eps - 1e-9
    pin_gap_table(make, params.logits, pins, settings, 2, **NO_LOG)
    theta = torch.linspace(0, 2 * math.pi, 400)
    z = torch.linspace(0, MAX_Z, 400)
    tt, zz = torch.meshgrid(theta, z, indexing='ij')
    gaps = make().get_transformed_winding_radii(tt.flatten(), zz.flatten()).diff(dim=-1)
    assert float(gaps.min()) >= 1.0 - 1e-4


def test_regions_far_from_pins_are_unchanged():
    params, make = _model()
    theta = torch.linspace(0, 2 * math.pi, 64)
    far_z = torch.full_like(theta, MAX_Z)
    before = make().get_transformed_winding_radii(theta, far_z)
    near_before = make().get_transformed_winding_radii(theta, torch.full_like(theta, 30.0))
    pins = _pins(make, [3, 4, 5], 20000, z_range=(0.0, 40.0))
    settings = _settings(params, fill_z_voxels=24.0)
    pin_gap_table(make, params.logits, pins, settings, 2, **NO_LOG)
    after = make().get_transformed_winding_radii(theta, far_z)
    assert float((after - before).abs().max()) == 0.0
    near = make().get_transformed_winding_radii(theta, torch.full_like(theta, 30.0))
    assert float((near - near_before).abs().max()) > 0.5


def test_write_back_round_trips_through_the_transform():
    params, make = _model()
    pins = _pins(make, list(range(2, 9)), 30000, seed=1)
    pin_gap_table(make, params.logits, pins, _settings(params), 3, **NO_LOG)
    transform = make()
    sample = slice(0, 2000)
    theta, z, r, sheet = (pins[k][sample] for k in ('theta', 'z', 'r', 'sheet'))
    intermediate = torch.stack([z, torch.sin(theta) * r, torch.cos(theta) * r], dim=-1)
    canonical = transform.inv(intermediate)
    _, _, shifted = get_theta_and_radii(canonical[:, 1:], transform.dr_per_winding)
    assert float((shifted / DR - sheet).abs().median()) < 0.03
    torch.testing.assert_close(transform(canonical), intermediate, atol=1e-3, rtol=0)


def test_nonzero_widths_never_round_to_zero_cells():
    params, make = _model()
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    from gap_pinning import along_theta_half_width, z_half_width
    tiny = _settings(params, fill_theta_voxels=0.1, fill_z_voxels=0.1)
    assert z_half_width(geom, tiny) == 1
    half_u, _ = along_theta_half_width(geom, tiny, DR)
    assert int(half_u.min()) == 1


def test_cli_refuses_a_used_out_dir_and_an_unfinished_checkpoint(tmp_path):
    from config import Config
    config = Config().as_dict()
    config['optimizer_num_training_steps'] = 10
    checkpoint = tmp_path / 'ck.ckpt'
    torch.save({'cfg': dict(config), 'resolved_config': dict(config),
                'completed_iterations': 5}, checkpoint)
    common = ['--checkpoint', str(checkpoint), '--inputs', 'unused', '--cache', str(tmp_path)]
    with pytest.raises(SystemExit):
        cli.main(common + ['--out-dir', str(tmp_path / 'new')])
    used = tmp_path / 'used'
    used.mkdir()
    (used / 'x').write_text('')
    config['optimizer_num_training_steps'] = 5
    torch.save({'cfg': dict(config), 'resolved_config': dict(config),
                'completed_iterations': 5}, checkpoint)
    with pytest.raises(SystemExit):
        cli.main(common + ['--out-dir', str(used)])
    assert not (tmp_path / 'new').exists()


def test_radii_grid_matches_the_transform():
    params, make = _model()
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    grid = radii_grid(make(), geom)
    theta = torch.full((geom.Z,), 2 * math.pi * 7 / geom.T)
    direct = make().get_transformed_winding_radii(theta, geom.z_rows.float())
    torch.testing.assert_close(grid[:, :, 7].float(), direct)
