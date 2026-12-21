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


# --- V pins, suppression, finer lattice, metrics -----------------------------

def _fake_solve(zyx, w_s, family):
    """A one-component winding solve, one fiber per point, seam c = 0."""
    import types
    import numpy as np
    n = len(zyx)
    return types.SimpleNamespace(
        c=0.0, w_min=w_s.copy(), w_max=w_s.copy(), fiber_cc=np.zeros(n, np.int64), largest_cc=0,
        point_fiber=np.arange(n), fiber_uuid=np.zeros((n, 16), np.uint8),
        cc_component=np.zeros(1, np.int64), run_uuid='test', piece_offsets=np.arange(n + 1),
        zyx=zyx.astype(np.float32), w_s=w_s, family=np.full(n, family, np.int8),
        n0=np.floor(w_s).astype(np.int64))


def test_v_only_pins_bring_the_loss_s_to_c0():
    import pyro.distributions as dist
    from config import Config
    from fiber_cc_loss import FiberCCLoss
    from fiber_solve_inputs import FAMILY_V
    from gap_pinning import containing_winding, offset_pin_radius
    from sample_spiral import get_radial_normal_stretch

    params, make = _model()
    G = len(params.num_by_winding)
    with torch.no_grad():
        # Alternate the gap per winding (about +-20%) so R_k - R_{k-1} and
        # R_{k+1} - R_k differ clearly.
        first = params.winding_first_logit_idx.long()
        for j in range(G):
            params.logits[..., first[j]:first[j + 1]] += 0.001 * (-1) ** j
    scale = 0.8  # slice -> intermediate shrinks yx: stretch 0.8 before the gap expander
    to_intermediate = dist.transforms.AffineTransform(
        loc=torch.zeros(3), scale=torch.tensor([1.0, scale, scale]))
    offset = 3.5
    generator = torch.Generator().manual_seed(5)
    count = 4000
    sheet = torch.randint(3, 8, (count,), generator=generator)
    theta = 0.05 + torch.rand(count, generator=generator) * (2 * math.pi - 0.1)
    z = 10 + torch.rand(count, generator=generator) * (MAX_Z - 20)
    # Intermediate radius: the sheet, a smooth error, and the offset carried by the stretch.
    # (smooth in z: the default fill smooths over +-1 row twice here)
    error = 2.0 * torch.sin(theta + 0.3 * sheet) + 0.004 * (z - MAX_Z / 2)
    # On odd sheets the true surface lies 4 + offset voxels inward of the
    # fitted one, so those points sit inside winding k - 1.
    inward = sheet % 2 == 1
    error = torch.where(inward, -(offset * scale + 4.0) + 0.5 * error, error)
    r = pin_radii(make(), theta, z, sheet) + error + offset * scale
    inter = torch.stack([z, torch.sin(theta) * r, torch.cos(theta) * r], dim=-1)
    zyx = to_intermediate.inv(inter)
    c0 = 2
    w_s = (sheet - c0).double() + theta.double() / (2 * math.pi)
    config = Config().as_dict()
    config.update({'fiber_largest_cc_min_percentile': 0.0, 'fiber_outlier_margin_turns': 100.0,
                   'fiber_largest_cc_min_winding': c0 + 1,
                   'fiber_vertical_radial_offset_enabled': True,
                   'fiber_vertical_radial_offset_voxels': offset})
    loss = FiberCCLoss(_fake_solve(zyx.numpy(), w_s.numpy(), FAMILY_V), config, torch.device('cpu'),
                       log=lambda *_: None)
    assert loss.c0 == c0

    def s_of():
        full = dist.transforms.ComposeTransform([to_intermediate, make().inv])
        s, ok = loss.evaluate_points(full, torch.tensor(DR), torch.arange(count))
        assert bool(ok.all())
        return s

    before = (s_of() - c0).abs()
    assert float(before.mean()) > 0.03
    full = dist.transforms.ComposeTransform([to_intermediate, make().inv])
    stretch = get_radial_normal_stretch(full, zyx)
    winding = containing_winding(make(), inter)
    assert torch.equal(winding, torch.where(inward, sheet - 1, sheet))
    gap = pin_radii(make(), theta, z, winding + 1) - pin_radii(make(), theta, z, winding)
    # Untilted sheets: the full stretch is the outer map's times dr / gap.
    torch.testing.assert_close(stretch * gap / DR, torch.full_like(stretch, scale), rtol=0, atol=0.06)
    # Before pinning, the pin residual in spiral voxels is the loss's dr (s - c0)
    # with the containing winding's gap, and visibly not with R_{k+1} - R_k.
    s_before = s_of()
    base = pin_radii(make(), theta, z, sheet)
    residual = offset_pin_radius(r, offset, stretch, gap, DR) - base
    torch.testing.assert_close(residual * DR / gap, (s_before - c0) * DR, rtol=0, atol=0.05)
    gap_k = pin_radii(make(), theta, z, sheet + 1) - base
    wrong = offset_pin_radius(r, offset, stretch, gap_k, DR) - base
    assert float(((wrong * DR / gap - (s_before - c0) * DR)[inward]).abs().mean()) > 0.2
    pins = {'theta': theta, 'z': z, 'r': offset_pin_radius(r, offset, stretch, gap, DR),
            'sheet': sheet}
    pin_gap_table(make, params.logits, pins, _settings(params, fill_z_voxels=24.0), 3, **NO_LOG)
    after = (s_of() - c0).abs()
    assert float(after.median()) < 0.1 * float(before.median())
    assert float(after.mean()) < 0.01
    assert G == 11


def test_v_suppression_by_cells():
    from gap_pinning import near_cells
    params, make = _model()
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    T = geom.T
    u_h = torch.tensor([5.0 + 100 / T])
    z_h = geom.z_rows[4:5].float()
    u_v = torch.tensor([5.0 + 100 / T, 5.0 + 101 / T, 5.0 + 103 / T, 5.0 + 100 / T])
    z_v = torch.cat([geom.z_rows[4:5], geom.z_rows[4:5], geom.z_rows[4:5], geom.z_rows[6:7]]).float()
    assert near_cells(geom, u_h, z_h, u_v, z_v, 0).tolist() == [True, False, False, False]
    assert near_cells(geom, u_h, z_h, u_v, z_v, 2).tolist() == [True, True, False, True]
    from gap_pinning import cell_distance
    assert cell_distance(geom, u_h, z_h, u_v, z_v, 16).tolist() == [0, 1, 3, 2]
    assert cli.parse_suppression('off') is None and cli.parse_suppression('2') == 2


def test_resample_onto_a_finer_lattice_keeps_the_radius_field():
    from gap_pinning import resample_gap_table
    params, make = _model()
    with torch.no_grad():
        z = torch.linspace(0, 1, params.logits.shape[-2])[:, None]
        x = torch.linspace(0, 1, params.logits.shape[-1])[None, :]
        params.logits.add_((0.0005 * torch.cos(40 * x + 3 * z))[None, None])
    fine = GapExpanderParams(resolution=12, min_z=0.0, max_z=MAX_Z, num_windings=12,
                             dr_per_winding=DR)
    assert fine.logits.shape[-1] > params.logits.shape[-1]

    def make_fine():
        return GapExpandingTransform(
            fine, torch.tensor(DR), 0.0, MAX_Z, gap_expander_lr_scale=0.3, min_gap=1.0,
            softplus_bias=4.0, softplus_scale=make().softplus_scale)
    change = resample_gap_table(make(), make_fine(), fine.logits)
    assert float(change.abs().max()) < 0.15
    assert float(change.abs().mean()) < 0.01
    generator = torch.Generator().manual_seed(9)
    theta = torch.rand(5000, generator=generator) * 2 * math.pi
    z = torch.rand(5000, generator=generator) * MAX_Z
    old = make().get_transformed_winding_radii(theta, z)
    new = make_fine().get_transformed_winding_radii(theta, z)
    assert float((old - new).abs().max()) < 0.1
    assert float((old - new).abs().mean()) < 0.01


def test_fiber_metrics_core_rule_and_cli_defaults():
    # Fiber 0: both points within 0.1; fiber 1: one core point at 0.3 and one
    # out-of-core point at 0.9; fiber 2: only out of core.
    distance = torch.tensor([0.05, 0.08, 0.3, 0.9, 0.2])
    ok = torch.ones(5, dtype=torch.bool)
    fiber = torch.tensor([0, 0, 1, 1, 2])
    core = torch.tensor([True, True, True, False, False])
    all_sheets = cli.fiber_metrics(distance, ok, fiber, torch.ones(5, dtype=torch.bool))
    assert all_sheets['fibers'] == 3
    assert all_sheets['fibers_all_within_0.5'] == pytest.approx(2 / 3)
    assert all_sheets['point_weighted_all_within_0.5'] == pytest.approx(3 / 5)
    core_only = cli.fiber_metrics(distance, ok, fiber, core)
    assert core_only['fibers'] == 2  # fiber 2 has no core point
    assert core_only['fibers_all_within_0.5'] == 1.0  # fiber 1's out-of-core point is ignored
    assert core_only['fibers_all_within_0.1'] == 0.5
    assert core_only['points_within_0.25'] == pytest.approx(2 / 3)
    args = cli.build_parser().parse_args(
        ['--checkpoint', 'c', '--inputs', 'i', '--cache', 'x', '--out-dir', 'o'])
    assert (args.pin_families, args.suppress_v_near_h, tuple(args.core_sheets),
            args.gap_resolution) == ('H', '0', (6, 70), 0)


def test_resample_onto_the_same_lattice_is_exact_after_a_second_sweep():
    # One sweep leaves an error near theta = 2pi (gap j is read beside gap
    # j + 1's first pixel, written later); the further sweeps remove it.
    from gap_pinning import resample_gap_table
    params, make = _model()
    with torch.no_grad():
        z = torch.linspace(0, 1, params.logits.shape[-2])[:, None]
        x = torch.linspace(0, 1, params.logits.shape[-1])[None, :]
        params.logits.add_((0.002 * torch.cos(60 * x + 3 * z))[None, None])
    copy = GapExpanderParams(resolution=24, min_z=0.0, max_z=MAX_Z, num_windings=12,
                             dr_per_winding=DR)

    def make_copy():
        return GapExpandingTransform(copy, torch.tensor(DR), 0.0, MAX_Z, gap_expander_lr_scale=0.3,
                                     min_gap=1.0, softplus_bias=4.0)
    one = resample_gap_table(make(), make_copy(), copy.logits, iterations=1).abs().max()
    three = resample_gap_table(make(), make_copy(), copy.logits, iterations=3).abs().max()
    assert float(three) < 1e-3
    assert float(three) <= float(one)


def test_swap_gap_lattice_resamples_registers_and_round_trips(tmp_path):
    import types
    from checkpoint_migrations import expand_gap_checkpoint_capacity, tolerate_checkpoint_config
    from config import Config, FitConfig
    from transforms import SpiralAndTransform

    def build(config):
        z_span = 16 * 12
        zs = torch.arange(0, z_span + 1, dtype=torch.float32)
        return SpiralAndTransform(
            flow_integration_steps=3, flow_integration_solver='rk4',
            flow_min_corner_zyx=torch.tensor([0, -96, -96]),
            flow_max_corner_zyx=torch.tensor([z_span, 96, 96]),
            umbilicus_zyx=torch.stack([zs, torch.zeros_like(zs), torch.zeros_like(zs)], dim=-1),
            config=config)

    values = Config().as_dict()
    values.update({'model_gap_expander_num_windings': 10, 'model_gap_expander_capacity_windings': 10,
                   'model_gap_expander_logit_resolution': 24})
    config = FitConfig(values)
    model = build(config)
    with torch.no_grad():
        z = torch.linspace(0, 1, model.gap_expander_params.logits.shape[-2])[:, None]
        x = torch.linspace(0, 1, model.gap_expander_params.logits.shape[-1])[None, :]
        model.gap_expander_params.logits.copy_((0.0005 * torch.cos(20 * x + 3 * z))[None, None])
    old_logits = model.gap_expander_params.logits
    others = [p for p in model.parameters() if p is not old_logits]
    optimiser = torch.optim.AdamW([{'params': others}, {'params': [old_logits]}], lr=1e-6)
    sum(p.sum() for p in model.parameters()).backward()
    optimiser.step()
    reference, _ = model.get_slice_to_intermediate_transform()
    generator = torch.Generator().manual_seed(4)
    theta = torch.rand(4000, generator=generator) * 2 * math.pi
    zz = float(reference.min_z) + torch.rand(4000, generator=generator) * float(reference.max_z - reference.min_z)
    before = reference.get_transformed_winding_radii(theta, zz).detach()
    ctx = types.SimpleNamespace(spiral_and_transform=model, optimiser=optimiser, config=config,
                                device=torch.device('cpu'), gap_expander_params=[old_logits],
                                dist_grad_params=None, dist_grad_named=None,
                                slice_to_spiral_transform=None)

    report = cli.swap_gap_lattice(ctx, 12)

    new = model.gap_expander_params
    fresh = model.make_gap_expander_params(12)
    assert new.logits.shape == fresh.logits.shape and new.logits.shape[-1] > old_logits.shape[-1]
    assert torch.equal(new.winding_first_logit_idx, fresh.winding_first_logit_idx)
    assert config['model_gap_expander_logit_resolution'] == 12
    assert any(p is new.logits for p in optimiser.param_groups[1]['params'])
    assert not any(p is old_logits for group in optimiser.param_groups for p in group['params'])
    assert new.logits not in optimiser.state and old_logits not in optimiser.state
    assert ctx.gap_expander_params == [new.logits]
    assert report['radius_change_at_random_points']['mean'] < 0.02
    after = model.get_slice_to_intermediate_transform()[0].get_transformed_winding_radii(theta, zz)
    assert float((after - before).abs().max()) < 0.2

    # Save and load the way a checkpoint does: the stored config shapes the new model.
    path = tmp_path / 'ck.pt'
    torch.save({'cfg': dict(config), 'spiral_and_transform': model.state_dict(),
                'optimiser': optimiser.state_dict()}, path)
    loaded, _ = tolerate_checkpoint_config(torch.load(path, weights_only=False))
    loaded = expand_gap_checkpoint_capacity(loaded, loaded['cfg']['model_gap_expander_capacity_windings'])
    again = build(FitConfig(loaded['cfg']))
    again.load_state_dict(loaded['spiral_and_transform'])
    torch.testing.assert_close(again.gap_expander_params.logits, new.logits, rtol=0, atol=0)
    again_logits = again.gap_expander_params.logits
    reloaded = torch.optim.AdamW([{'params': [p for p in again.parameters() if p is not again_logits]},
                                  {'params': [again_logits]}], lr=1e-6)
    reloaded.load_state_dict(loaded['optimiser'])


def test_normal_distance_fit_voxels_on_a_known_stretch():
    import pyro.distributions as dist
    from config import Config
    from fiber_cc_loss import FiberCCLoss
    from fiber_solve_inputs import FAMILY_H
    from sample_spiral import get_radial_normal_stretch

    params, make = _model()
    with torch.no_grad():
        params.logits.zero_()  # identity gaps: the full stretch is the outer map's
    scale = 0.8
    to_intermediate = dist.transforms.AffineTransform(
        loc=torch.zeros(3), scale=torch.tensor([1.0, scale, scale]))
    generator = torch.Generator().manual_seed(8)
    count = 2000
    sheet = torch.randint(3, 8, (count,), generator=generator)
    theta = 0.05 + torch.rand(count, generator=generator) * (2 * math.pi - 0.1)
    z = 10 + torch.rand(count, generator=generator) * (MAX_Z - 20)
    off = (torch.rand(count, generator=generator) - 0.5) * 8.0  # intermediate voxels
    r = pin_radii(make(), theta, z, sheet) + off
    zyx = to_intermediate.inv(torch.stack([z, torch.sin(theta) * r, torch.cos(theta) * r], dim=-1))
    c0 = 2
    w_s = (sheet - c0).double() + theta.double() / (2 * math.pi)
    config = Config().as_dict()
    config.update({'fiber_largest_cc_min_percentile': 0.0, 'fiber_outlier_margin_turns': 100.0,
                   'fiber_largest_cc_min_winding': c0 + 1})
    loss = FiberCCLoss(_fake_solve(zyx.numpy(), w_s.numpy(), FAMILY_H), config,
                       torch.device('cpu'), log=lambda *_: None)
    full = dist.transforms.ComposeTransform([to_intermediate, make().inv])
    s, ok = loss.evaluate_points(full, torch.tensor(DR), torch.arange(count))
    stretch = get_radial_normal_stretch(full, zyx)
    torch.testing.assert_close(stretch, torch.full_like(stretch, scale), rtol=0, atol=1e-3)
    distance = cli.normal_distance_fit_voxels(s, c0, DR, stretch)
    torch.testing.assert_close(distance, off.abs() / scale, rtol=0, atol=1e-3)
    check = cli.check_voxel_conversion(loss, full, torch.tensor(DR), torch.arange(count),
                                       count=500)
    assert abs(check['2']['mean_abs_relative_error']) < 0.01
    assert abs(check['5']['mean_abs_relative_error']) < 0.01
    m = cli.voxel_metrics(distance, ok, torch.arange(count), torch.ones(count, dtype=torch.bool),
                          (2.0, 5.0))
    expected = float(((off.abs() / scale) <= 2.0).double().mean())
    assert abs(m['points_within_2vx'] - expected) < 1e-9
    assert m['fibers_all_within_2vx'] == pytest.approx(expected)
    assert m['median_voxels'] == pytest.approx(float((off.abs() / scale).median()), abs=0.01)


def test_holes_mode_pin_rounds_reduce_the_pin_residual():
    params, make = _model()
    noisy = _pins(make, list(range(2, 9)), 3000, noise=1.5, seed=5)
    settings = _settings(params, fill_mode='holes', refine_iterations=4)
    plain = pin_gap_table(make, params.logits, noisy, settings, 2, **NO_LOG)
    params2, make2 = _model()
    rounds = pin_gap_table(make2, params2.logits, noisy,
                           _settings(params2, fill_mode='holes', refine_iterations=4, pin_iterations=3),
                           2, **NO_LOG)
    assert len(rounds['pin_rounds']) == 4
    assert rounds['pin_rounds'][-1]['mean'] < plain['writes'][-1]['pin_residual']['mean']


def _rough_pins(make, count=100, seed=6, z_range=(5.0, MAX_Z - 5.0)):
    # Sparse pins (about one per bilinear cell) on a perturbation varying
    # within a few strip pixels in theta: the pixel write cannot follow it
    # between pixels, a fit through the transform can.
    return _pins(make, [3, 4, 5, 6], count, z_range=z_range, seed=seed,
                 extra=lambda sheet, theta, z: 2.0 * torch.sin(9 * theta + sheet) + 0.01 * z)


def test_direct_write_meets_pins_where_the_pixel_write_misses():
    params, make = _model()
    pins = _rough_pins(make)
    pixel = pin_gap_table(make, params.logits, pins,
                          _settings(params, fill_mode='holes', refine_iterations=6), 2, **NO_LOG)
    params2, make2 = _model()
    direct = pin_gap_table(make2, params2.logits, pins,
                           _settings(params2, fill_mode='holes', refine_iterations=6,
                                     write_mode='direct', direct_steps=200), 2, **NO_LOG)
    before = pixel['writes'][-1]['pin_residual']['mean']
    after = direct['direct_write']['history'][-1]['mean']
    assert direct['direct_write']['history'][0]['mean'] == pytest.approx(before, rel=1e-3)
    assert before > 0.1 and after < 0.05 * before
    # The stored logit-0 column is left as it was (the transform pins it).
    torch.testing.assert_close(params2.logits.detach()[..., 0], _model()[0].logits.detach()[..., 0],
                               rtol=0, atol=0)


def test_direct_write_anchor_restrains_unpinned_pixels_that_get_gradient():
    # Pins only on sheet 6: gaps 0..4 move R_6 too (they receive gradient) but
    # hold no pin footprint, so only the anchor keeps them at the start table.
    from gap_pinning import direct_write, pin_footprint, strip_gaps

    def run(anchor):
        params, make = _model()
        pins = _pins(make, [6], 150, seed=7,
                     extra=lambda sheet, theta, z: 3.0 * torch.sin(5 * theta))
        start = strip_gaps(make()).detach().clone()
        footprint = pin_footprint(make(), pins['theta'], pins['z'], pins['sheet'])
        direct_write(make, params.logits, pins,
                     _settings(params, write_mode='direct', direct_steps=150, direct_anchor=anchor),
                     log=lambda *_: None)
        first = params.winding_first_logit_idx.long()
        inner = torch.zeros_like(footprint)
        inner[:, 1:int(first[5])] = True
        change = (strip_gaps(make()).detach() - start).abs()[inner & ~footprint]
        return float(change.mean())

    free, anchored = run(0.0), run(10.0)
    assert free > 0.05
    assert anchored < 0.2 * free


def test_direct_write_smoothing_spreads_the_correction():
    # Pins on one sheet asking for a wobbling radius: without the membrane the
    # change of the gaps is rough between adjacent nodes; with it the change
    # is smoother (and the pins are met less exactly), and 0 is the default.
    from gap_pinning import direct_write, strip_gaps

    def run(**kwargs):
        params, make = _model()
        pins = _pins(make, [6], 150, seed=7,
                     extra=lambda sheet, theta, z: 3.0 * torch.sin(5 * theta))
        start = strip_gaps(make()).detach().clone()
        out = direct_write(make, params.logits, pins,
                           _settings(params, write_mode='direct', direct_steps=150, **kwargs),
                           log=lambda *_: None)
        change = strip_gaps(make()).detach() - start
        rough = float((change[1:] - change[:-1]).pow(2).sum() + (change[:, 1:] - change[:, :-1]).pow(2).sum())
        return rough, out['history'][-1]['mean'], params.logits.detach().clone()

    plain_rough, plain_misfit, plain_logits = run()
    _, _, zero_logits = run(direct_smoothing=0.0)
    assert torch.equal(plain_logits, zero_logits)
    smooth_rough, smooth_misfit, _ = run(direct_smoothing=1.0)
    assert smooth_rough < 0.5 * plain_rough
    assert smooth_misfit >= plain_misfit


def test_direct_write_barriers_are_one_sided():
    # Barrier points of sheet 6: those already between sheets 6 and 7 ask
    # nothing (the write is the one without barriers); those the sheet has
    # passed push it back inward of them.
    from gap_pinning import direct_write

    def run(extra):
        params, make = _model()
        pins = _pins(make, [4], 150, seed=7, extra=lambda sheet, theta, z: 0.3 * torch.sin(5 * theta))
        barriers = None
        if extra is not None:
            points = _pins(make, [6], 150, seed=8, extra=lambda sheet, theta, z: extra + 0 * theta)
            barriers = {'theta': points['theta'], 'z': points['z'], 'sheet': points['sheet'],
                        'r_low': points['r'] - 0.5, 'r_high': points['r'] + 0.5}
        out = direct_write(make, params.logits, pins,
                           _settings(params, write_mode='direct', direct_steps=150, direct_anchor=0.0),
                           log=lambda *_: None, barriers=barriers)
        return out['barriers'], params.logits.detach().clone()

    _, plain = run(None)
    inside, logits = run(3.0)
    assert inside[0]['violated'] == 0.0 and inside[-1]['violated'] == 0.0
    assert torch.equal(logits, plain)
    passed, logits = run(-2.0)
    assert passed[0]['sheet_past_point'] == 1.0
    assert passed[-1]['violated'] < 0.1 and not torch.equal(logits, plain)


def test_zero_write_passes_write_nothing():
    for mode in ('pixel', 'direct'):
        params, make = _model()
        before = params.logits.detach().clone()
        pins = _pins(make, [3, 4], 500)
        settings = _settings(params, fill_mode='holes', refine_iterations=2, pin_iterations=2,
                             write_mode=mode)
        summary = pin_gap_table(make, params.logits, pins, settings, 0, **NO_LOG)
        assert summary['writes'] == [] and summary['pin_rounds'] == []
        assert summary['direct_write'] is None
        assert torch.equal(params.logits.detach(), before)


def test_direct_write_moves_only_the_logits_and_reports_limits():
    from gap_pinning import direct_write
    params, make_plain = _model()
    dr = torch.tensor(DR, requires_grad=True)

    def make():
        return GapExpandingTransform(params, dr, 0.0, MAX_Z, gap_expander_lr_scale=0.3,
                                     min_gap=1.0, softplus_bias=4.0)
    pins = _pins(make_plain, [3, 4, 5], 120, seed=2)
    # Two pins in one bilinear cell asking for radii 6 voxels apart: a conflict.
    pins = {k: torch.cat([v, v[:1]]) for k, v in pins.items()}
    pins['r'][-1] = pins['r'][0] + 6.0
    out = direct_write(make, params.logits, pins,
                       _settings(params, write_mode='direct', direct_steps=80), log=lambda *_: None)
    assert dr.grad is None and params.logits.grad is None
    limits = out['limits']
    assert limits['in_conflicting_cell'] >= 2
    assert limits['pins_off_by_half_voxel'] >= limits['in_conflicting_cell']
    assert limits['at_min_gap'] == 0
    assert limits['non_conflicting_pins_misfit']['mean'] < 0.1


def _conflicting_pins(make, geom, case, sheet=5, node=20, row=4):
    # Pins on sheet 5 that disagree by 2 voxels within one bilinear cell: one
    # set exactly on node 20 / lattice row 4 asking 0, one 0.05 cells off it
    # asking +2, so the far corner(s) hold only 5% of the second set's weight
    # and the unregularised least squares fits it by moving them ~40 voxels.
    # 'u': one pin each, 0.05 cells along theta (node 21 weakly held);
    # 'z': the same 0.05 rows up (node 20 of row 5 weakly held);
    # 'ridge': two fibers of 200 pins along theta, one on row 4, one 0.05 rows
    # above it (all of row 5 under the fiber weakly held, moving together).
    # Returns the pins and the weak set's pins per node.
    if case == 'ridge':
        n, span = 200, 2.5
        theta = torch.linspace(0.5, 0.5 + span, n)
        theta = torch.cat([theta, theta + 0.003])
        rows = torch.cat([torch.full((n,), row + 1e-3), torch.full((n,), row + 0.05)])
        ask = torch.cat([torch.zeros(n), torch.full((n,), 2.0)])
        per_node = n / (span * geom.T / (2 * math.pi))
    else:
        nodes = torch.tensor([node + 1e-3, node + (0.05 if case == 'u' else 1e-3)])
        theta = nodes * 2 * math.pi / geom.T
        rows = torch.tensor([row + 1e-3, row + (0.05 if case == 'z' else 1e-3)])
        ask = torch.tensor([0.0, 2.0])
        per_node = 1.0
    z = rows * geom.row_spacing
    sheets = torch.full(theta.shape, sheet)
    r = pin_radii(make(), theta, z, sheets) + ask
    return {'theta': theta, 'z': z, 'r': r, 'sheet': sheets}, per_node


def _largest_change(params, make, pins, smoothing, iterations):
    plan = build_target(make(), pins, _settings(params, fill_mode='holes',
                                                refine_iterations=iterations,
                                                refine_smoothing=smoothing))
    return float(plan.delta.abs().max())


@pytest.mark.parametrize('case', ['u', 'z', 'ridge'])
def test_refinement_does_not_run_away_at_weakly_held_nodes(case):
    params, make = _model()
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    pins, per_node = _conflicting_pins(make, geom, case)
    # Unregularised: far beyond anything the pins ask (2 voxels), growing
    # with the iteration count toward ask / b = 40.
    old10, old30 = (_largest_change(params, make, pins, 0.0, it) for it in (10, 30))
    assert old10 > 8.0 and old30 > 1.8 * old10
    # The membrane (the default) bounds it, along the angle, along z and for
    # a whole row alike. The bound is the one-dimensional regularised least
    # squares of the weak node(s) against one edge to a neighbour held by the
    # competing pins: n pins per node at bilinear weight b asking a settle at
    # n b a / (n b^2 + lambda) (3.1 voxels for one pin; 16.4 for this ridge's
    # ~8.4 pins per node, where the anisotropic membrane of the lattice's
    # 0.42 aspect reached 18.8). Iterations converge (to within 1% between
    # 100 and 1000) instead of running away.
    lam = PinTableSettings(theta_nodes=1).refine_smoothing
    b, ask = 0.05, 2.0
    bound = per_node * b * ask / (per_node * b * b + lam)
    changes = [_largest_change(params, make, pins, lam, it) for it in (10, 30, 100, 1000)]
    assert max(changes) < bound
    assert abs(changes[3] - changes[2]) < 0.01 * changes[3]


def test_refinement_membrane_is_isotropic_in_lattice_units():
    # On this lattice (h_u / h_z = 0.42) a pin 0.05 cells off its node along
    # the angle and one 0.05 rows off along z move their weak node alike
    # (the spacing-weighted membrane moved them 1.6 resp. 3.1 voxels).
    params, make = _model()
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    along_u, along_z = (_largest_change(params, make, _conflicting_pins(make, geom, case)[0],
                                        PinTableSettings(theta_nodes=1).refine_smoothing, 100)
                         for case in ('u', 'z'))
    assert along_u == pytest.approx(along_z, abs=1e-3)


def test_refinement_smoothing_leaves_a_consistent_smooth_fit_alone():
    # Dense pins on one smooth perturbation (no conflicts): the membrane
    # changes the target by a small fraction of a voxel at most, and a
    # constant offset not at all (to the float32 rounding of the pin radii).
    params, make = _model()
    pins = _pins(make, list(range(2, 9)), 30000)

    def plan(smoothing, p=pins):
        return build_target(make(), p, _settings(params, fill_mode='holes', refine_iterations=10,
                                                 refine_smoothing=smoothing))

    plain, smoothed = plan(0.0), plan(0.03)
    change = (smoothed.target - plain.target).abs()
    assert float(change.max()) < 0.06 and float(change.mean()) < 0.003
    assert smoothed.report['table_vs_pins']['mean'] < 0.01
    offset = _pins(make, list(range(2, 9)), 30000, extra=lambda s, t, z: torch.full_like(z, 1.5))
    torch.testing.assert_close(plan(0.03, offset).target, plan(0.0, offset).target, rtol=0,
                               atol=1e-5)


def test_refinement_without_smoothing_is_the_previous_least_squares():
    # --refine-smoothing 0 reproduces the refinement as it was before the
    # membrane (values recorded from that implementation, 4293f98e7, on this
    # case).
    params, make = _model()
    pins = _pins(make, [3, 4, 5], 400, noise=1.5, seed=11)
    plan = build_target(make(), pins, _settings(params, fill_mode='holes', refine_iterations=6,
                                                refine_smoothing=0.0))
    delta = plan.delta.flatten()
    assert tuple(plan.delta.shape) == (10, 11, 61)
    assert float(delta.abs().sum()) == pytest.approx(9679.776135351582, rel=1e-12)
    assert float((delta * delta).sum()) == pytest.approx(24775.11267946181, rel=1e-12)
    expected = {3574: -14.008919267986492, 2903: -14.00890996070431, 3575: -14.00890957554635,
                2965: 11.39829445556487, 2900: 10.995145276848787, 3513: -9.339279511992551}
    for index, value in expected.items():
        assert float(delta[index]) == pytest.approx(value, rel=1e-12)
    misfit = [0.394950253881318, 0.26762045340890656, 0.20533078896469156, 0.16786387962961025,
              0.14261982465443976, 0.12483963448145258, 0.1117510846414761]
    assert [r['mean'] for r in plan.report['refinement_misfit_per_iteration']] == \
        pytest.approx(misfit, rel=1e-12)


def test_hole_membrane_ramps_across_a_coverage_hole_and_leaves_supported_nodes():
    # Sheet 5 has fibers at z < 40 asking +3 voxels and at z > 200 asking +9,
    # none between; sheets 4 and 6 have fibers everywhere asking +6. The
    # short fill reaches into the hole from each side and leaves a cliff
    # where the reaches meet (the coverage-hole spike); the membrane makes it
    # a monotone ramp from +3 to +9 with no overshoot, and changes no node
    # within reach of a sheet-5 pin, nor the fully pinned sheets.
    params, make = _model()

    def extra(sheet, theta, z):
        own = torch.where(z < 120, torch.full_like(z, 3.0), torch.full_like(z, 9.0))
        return torch.where(sheet == 5, own, torch.full_like(z, 6.0))

    near = _pins(make, [4, 6], 6000, seed=1, extra=extra)
    low = _pins(make, [5], 3000, z_range=(5.0, 40.0), seed=2, extra=extra)
    high = _pins(make, [5], 3000, z_range=(200.0, MAX_Z - 5.0), seed=3, extra=extra)
    pins = {k: torch.cat([near[k], low[k], high[k]]) for k in near}
    base = dict(fill_mode='holes', refine_iterations=5, fill_z_voxels=10.0, fill_theta_voxels=8.0)
    plain = build_target(make(), pins, _settings(params, **base))
    reach = 10.0
    membrane = build_target(make(), pins, _settings(params, **base,
                                                   hole_membrane_reach_voxels=reach))
    report = membrane.report['hole_membrane']
    assert report['free_nodes'] > 0 and report['cg_relative_residual'] < 1e-4
    rows = plain.geom.z_rows
    # Rows holding sheet-5 pins (bilinear splat) and the hole between them.
    supported = (rows <= 54) | (rows >= 186)
    hole = ~supported
    # Away from the seam (t = 0 / T are shared with sheets 4 and 6).
    sheet5 = membrane.delta[:, 5, 1:-1]
    torch.testing.assert_close(sheet5[supported], plain.delta[:, 5, 1:-1][supported])
    before = plain.delta[:, 5, 1:-1].mean(dim=1)
    after = sheet5.mean(dim=1)
    assert float(before.diff().abs().max()) > 4  # the cliff
    span = after[(rows >= 50) & (rows <= 190)]  # the hole and its supported ends
    assert bool((span.diff() > 0).all()) and float(span.diff().max()) < 1.5
    # No overshoot of the supported levels.
    assert float(sheet5[hole].min()) >= 3 - 1e-6 and float(sheet5[hole].max()) <= 9 + 1e-6
    torch.testing.assert_close(membrane.delta[:, 4], plain.delta[:, 4])
    torch.testing.assert_close(membrane.delta[:, 6], plain.delta[:, 6])
    # With a size limit only the nodes near the supported rows are re-solved
    # (near the seam the strip runs on into sheets 4 and 6, whose pins are
    # within the limit along it).
    limited = build_target(make(), pins, _settings(params, **base, hole_membrane_reach_voxels=reach,
                                                  hole_membrane_max_voxels=30.0))
    middle = (rows > 90) & (rows < 150)
    torch.testing.assert_close(limited.delta[:, 5, 4:-4][middle], plain.delta[:, 5, 4:-4][middle])
    assert not torch.equal(limited.delta[:, 5], plain.delta[:, 5])


def test_hole_membrane_gap_ratio_follows_the_neighbours_and_leaves_supported_nodes():
    # The same hole, filled by interpolating where sheet 5 sits between
    # sheets 4 and 6: monotone across the hole, strictly between the
    # neighbours, supported nodes unchanged.
    params, make = _model()

    def extra(sheet, theta, z):
        own = torch.where(z < 120, torch.full_like(z, 3.0), torch.full_like(z, 9.0))
        return torch.where(sheet == 5, own, torch.full_like(z, 6.0))

    near = _pins(make, [4, 6], 6000, seed=1, extra=extra)
    low = _pins(make, [5], 3000, z_range=(5.0, 40.0), seed=2, extra=extra)
    high = _pins(make, [5], 3000, z_range=(200.0, MAX_Z - 5.0), seed=3, extra=extra)
    pins = {k: torch.cat([near[k], low[k], high[k]]) for k in near}
    base = dict(fill_mode='holes', refine_iterations=5, fill_z_voxels=10.0, fill_theta_voxels=8.0)
    plain = build_target(make(), pins, _settings(params, **base))
    ratio = build_target(make(), pins, _settings(params, **base, hole_membrane_reach_voxels=10.0,
                                                hole_membrane_quantity='gap_ratio'))
    rows = plain.geom.z_rows
    supported = (rows <= 54) | (rows >= 186)
    torch.testing.assert_close(ratio.delta[:, 5, 1:-1][supported], plain.delta[:, 5, 1:-1][supported])
    span = ratio.delta[:, 5, 1:-1].mean(dim=1)[(rows >= 50) & (rows <= 190)]
    assert bool((span.diff() > 0).all()) and float(span.diff().max()) < 2.0
    target = ratio.target
    assert bool((target[:, 5] > target[:, 4]).all()) and bool((target[:, 5] < target[:, 6]).all())


def test_hole_membrane_is_off_by_default():
    params, _ = _model()
    assert _cli_settings(params)[0].hole_membrane_reach_voxels == 0.0


def _hole_fill_change(quantity, hole_sheets, pinch=None):
    # A table that needs no change (D = 0), every node of sheets 3..G-1
    # pinned except a z band on ``hole_sheets``: the fill should leave it be.
    from gap_pinning import membrane_hole_fill, radii_grid
    params, make = _model()
    settings = _settings(params, hole_membrane_reach_voxels=10.0, hole_membrane_quantity=quantity)
    geom = StripGeometry(make(), settings.theta_nodes)
    radii = radii_grid(make(), geom)
    if pinch is not None:
        # Sheets pinch[0] - 1 and pinch[0] + 1 at the minimum gap at one node.
        sheet, row, t = pinch
        radii[row, sheet + 1, t] = radii[row, sheet - 1, t] + 1.0
    D = torch.zeros(geom.Z, geom.num_u, dtype=torch.float64, device=geom.work)
    T, G = geom.T, geom.G
    pinned = torch.zeros(geom.Z, geom.num_u, dtype=torch.bool, device=geom.work)
    pinned[:, 3 * T:G * T] = True
    rows = slice(geom.Z // 3, 2 * geom.Z // 3)
    for sheet in hole_sheets:
        pinned[rows, sheet * T:(sheet + 1) * T] = False
    out, report = membrane_hole_fill(D, radii, pinned, geom, settings, DR,
                                     sheet_range=(3, G - 1), min_step=1.001)
    return float(out.abs().max()), report


def test_hole_membrane_gap_ratio_treats_nodes_without_a_ratio_as_absent():
    # A hole reaching the outermost pinned sheet (no ratio on the sheet past
    # it) and one next to a pinched node: neither drags the fill toward the
    # sheet below. The radius fill is the reference.
    G = len(_model()[0].num_by_winding)
    outer_radius, _ = _hole_fill_change('radius', [G - 2, G - 1])
    outer_ratio, report = _hole_fill_change('gap_ratio', [G - 2, G - 1])
    assert report['free_nodes'] > 0
    assert outer_radius < 0.5 and outer_ratio < 0.5
    Z = _model()[0].logits.shape[-2]
    pinched, _ = _hole_fill_change('gap_ratio', [6], pinch=(6, Z // 2, 5))
    assert pinched < 0.5


def test_hole_membrane_with_nothing_to_solve_returns_the_input():
    G = len(_model()[0].num_by_winding)
    # The only hole on the sheet past the pinned range's ratio support.
    change, report = _hole_fill_change('gap_ratio', [])
    assert change == 0.0 and report['free_nodes'] == 0


def _tall_model(rows=60, num_windings=8):
    """_model's table on a lattice of ``rows`` z rows (row blocks to split)."""
    max_z = 24.0 * rows
    params = GapExpanderParams(resolution=24, min_z=0.0, max_z=max_z,
                               num_windings=num_windings, dr_per_winding=DR)
    with torch.no_grad():
        z = torch.linspace(0, 1, params.logits.shape[-2])[:, None]
        x = torch.linspace(0, 1, params.logits.shape[-1])[None, :]
        params.logits.copy_((0.002 * torch.sin(6 * x) * (1 + z) + 0.001 * torch.cos(9 * z))[None, None])
    dr = torch.tensor(DR)

    def make():
        return GapExpandingTransform(params, dr, 0.0, max_z, gap_expander_lr_scale=0.3,
                                     min_gap=1.0, softplus_bias=4.0)
    return params, make, max_z


def _tall_pins(make, max_z, count=6000, seed=3):
    generator = torch.Generator().manual_seed(seed)
    sheet = torch.randint(1, 7, (count,), generator=generator)
    theta = torch.rand(count, generator=generator) * 2 * math.pi
    # Dense in some rows, absent in others (holes the fill must bridge).
    z = torch.rand(count, generator=generator) * max_z
    keep = torch.sin(z / 90.0) > -0.6
    sheet, theta, z = sheet[keep], theta[keep], z[keep]
    r = (pin_radii(make(), theta, z, sheet) + 1.5 * torch.sin(3 * theta + sheet) * torch.cos(z / 200)
         + 0.3 * torch.randn(sheet.numel(), generator=generator))
    return {'theta': theta, 'z': z, 'r': r, 'sheet': sheet}


@pytest.mark.parametrize('mode', ['holes', 'smooth'])
def test_build_target_in_row_blocks_equals_the_whole_grid(mode):
    # Row blocks with halos give the whole grid's target and per-pin values;
    # only the z blur's prefix sums start elsewhere (float64 rounding).
    params, make, max_z = _tall_model()
    pins = _tall_pins(make, max_z)
    settings = _settings(params, fill_mode=mode, refine_iterations=4, fill_z_voxels=48.0)
    whole = build_target(make(), pins, settings, block_nodes=10**12)
    geom = whole.geom
    assert whole.report['row_blocks'] == 1
    blocked = build_target(make(), pins, settings, block_nodes=36 * geom.num_u)
    assert blocked.report['row_blocks'] >= 3
    for name in ('radii', 'target', 'delta', 'pin_old', 'pin_intended', 'pin_splat', 'pin_fill',
                 'pin_solve', 'pin_clamped'):
        torch.testing.assert_close(getattr(blocked, name), getattr(whole, name), rtol=0,
                                   atol=1e-9, msg=name)
    assert torch.equal(blocked.fired, whole.fired)
    for key, value in whole.report.items():
        if key in ('row_blocks', 'hole_membrane'):
            continue
        if isinstance(value, dict) or (isinstance(value, list) and value
                                       and isinstance(value[0], dict)):
            rows = value if isinstance(value, list) else [value]
            other = blocked.report[key] if isinstance(value, list) else [blocked.report[key]]
            for a, b in zip(rows, other):
                assert a.keys() == b.keys(), key
                for k in a:
                    assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-9), (key, k)
        else:
            assert blocked.report[key] == pytest.approx(value, rel=1e-9, abs=1e-9), key
    # keep_grids=False: the same target, and the changed-node mask alone.
    lean = build_target(make(), pins, settings, block_nodes=36 * geom.num_u, keep_grids=False)
    assert lean.radii is None and lean.delta is None and lean.fired is None
    assert torch.equal(lean.target, blocked.target)
    assert torch.equal(lean.changed_nodes(), blocked.delta != 0)
    assert torch.equal(whole.changed_nodes(), whole.delta != 0)


def test_grid_radii_in_row_chunks_equal_one_evaluation(monkeypatch):
    import gap_pinning
    params, make, max_z = _tall_model(rows=30)
    geom = StripGeometry(make(), int(params.num_by_winding.max()))
    whole = radii_grid(make(), geom)
    theta = torch.linspace(0.1, 6.0, 40)[None, :].expand(geom.Z, -1)
    z = geom.z_rows.float()[:, None].expand(-1, 40)
    sheet_whole = gap_pinning._sheet_radii(make(), theta, z, 5, geom.work)
    monkeypatch.setattr(gap_pinning, 'GRID_RADII_CHUNK', 1)
    # Per point; on the CPU a vectorised kernel rounds a tensor's scalar tail
    # differently (here up to a float32 ulp), on CUDA every element alike.
    ulp = dict(rtol=3e-7, atol=0)
    torch.testing.assert_close(radii_grid(make(), geom), whole, **ulp)
    torch.testing.assert_close(radii_grid(make(), geom, (7, 19)), whole[7:19], **ulp)
    torch.testing.assert_close(gap_pinning._sheet_radii(make(), theta, z, 5, geom.work),
                               sheet_whole, **ulp)


def test_direct_write_regulariser_in_row_blocks_matches_one_block(monkeypatch):
    import gap_pinning
    from gap_pinning import direct_write

    def run(block):
        monkeypatch.setattr(gap_pinning, 'DIRECT_BLOCK_LOGITS', block)
        params, make, max_z = _tall_model(rows=24)
        pins = _tall_pins(make, max_z, count=3000)
        out = direct_write(make, params.logits, pins,
                           _settings(params, write_mode='direct', direct_steps=30,
                                     direct_smoothing=0.3), log=lambda *_: None)
        return params.logits.detach().clone(), out

    one, one_report = run(10**12)
    blocked, blocked_report = run(5 * one.shape[-1])
    # The same loss and gradient, accumulated per block (the rows where blocks
    # meet sum their terms in another order). Adam steps about lr for any
    # nonzero gradient, so where a gradient is near zero that rounding can
    # flip a step: logits agree to the learning rate (2e-4; on CUDA the pins'
    # term alone, grid_sample's atomic backward, already varies so from run
    # to run).
    torch.testing.assert_close(blocked, one, rtol=0, atol=2 * 2e-4)
    assert float((blocked - one).abs().mean()) < 1e-5
    assert float((one - _tall_model(rows=24)[0].logits.detach()).abs().max()) > 1e-3
    first, last = one_report['history'], blocked_report['history']
    # Step 0: the same pins; the change from the start is zero (up to a CPU
    # kernel's vector-tail rounding of a row block's gaps).
    assert last[0]['mean'] == first[0]['mean'] and first[0]['regulariser'] == 0.0
    assert last[0]['regulariser'] < 1e-12
    for a, b in zip(first, last):
        assert b['mean'] == pytest.approx(a['mean'], rel=2e-2)


def test_residual_stats_in_chunks_matches_the_whole(monkeypatch):
    import gap_pinning
    from gap_pinning import residual_stats
    generator = torch.Generator().manual_seed(5)
    for n in (1, 2, 7, 1000, 1001):
        x = torch.randn(n, generator=generator, dtype=torch.float64) * 3
        x[::7] = 0.0
        if n > 10:
            x[3] = x[5]  # ties
        whole = residual_stats(x)
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 0)
        monkeypatch.setattr(gap_pinning, 'STATS_CHUNK', 64)
        for value, absolute in ((x, False), (x.abs(), True)):
            chunked = residual_stats(value, absolute=absolute)
            for key in ('count', 'median', 'p95', 'max'):
                assert chunked[key] == whole[key], (n, key)
            assert chunked['mean'] == pytest.approx(whole['mean'], rel=1e-12)
        mask = torch.rand(n, generator=generator) < 0.6
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 2 ** 26)
        masked_whole = residual_stats(x[mask])
        assert residual_stats(x, mask=mask) == masked_whole
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 0)
        masked = residual_stats(x, mask=mask)
        for key in ('count', 'median', 'p95', 'max'):
            assert masked.get(key) == masked_whole.get(key), (n, key)
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 2 ** 26)
        # float32 input: the same as the whole path on that input.
        f32 = residual_stats(x.float())
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 0)
        chunked32 = residual_stats(x.float())
        for key in ('count', 'median', 'p95', 'max'):
            assert chunked32[key] == f32[key], (n, key)
        monkeypatch.setattr(gap_pinning, 'STATS_WHOLE_LIMIT', 2 ** 26)
