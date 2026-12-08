"""fiber_multiplier_*: the augmented Lagrangian on the fiber residuals
(FiberCCLoss multipliers): validation, the update rule, its clamp and the
half-turn guard, the loss term and its gradient (largest and non-largest
components, horizontal and offset vertical points), the vertical barrier's
exclusion, the schedule (DT-phase training steps only), the resets and what
survives an interactive Run boundary."""
import numpy as np
import pytest
import torch

from config import Config
from tests.test_fiber_satisfaction import C0, fiber_loss, identity, synthetic_solve

DR = 8.0          # a power of two: s is exact in float32 on the axis
DELTA = 1.5 * DR  # fiber_huber_delta_turns (default 1.5) in voxels


def _config(**overrides):
    return Config({'fiber_largest_cc_min_winding': C0, 'sample_count_fiber_ccs': 4,
                   'sample_count_points_per_fiber_cc': 16, **overrides}).as_dict()


def _on(**overrides):
    return _config(fiber_multiplier_enabled=True, **overrides)


def _loss(fibers, **overrides):
    return fiber_loss(synthetic_solve(fibers, on_axis=True, dr=DR), **overrides)


def _huber(r):
    r = abs(r)
    return 0.5 * r * r / DELTA if r <= DELTA else r - 0.5 * DELTA


def _sampled(loss, config, seed):
    """The point indices the loss samples with generator seed ``seed``."""
    _, index = loss.points.sample(
        int(config['sample_count_fiber_ccs']), int(config['sample_count_points_per_fiber_cc']),
        torch.Generator().manual_seed(seed), exponent=config['fiber_sampling_length_exponent'])
    return index.tolist()


def _expected(loss, config, seed, residual, lam):
    """mean over the sampled points of huber(r) + lambda * r, from per-point
    residuals and multipliers (every point valid)."""
    index = _sampled(loss, config, seed)
    return float(np.mean([_huber(residual[i]) + lam[i] * residual[i] for i in index]))


def test_off_by_default_and_validated():
    defaults = Config().as_dict()
    assert defaults['fiber_multiplier_enabled'] is False
    assert defaults['fiber_multiplier_families'] == 'H'
    assert defaults['fiber_multiplier_update_interval'] == 500
    assert defaults['fiber_multiplier_max'] == 0.5
    # max must lie in (0, 1): at 1 the Huber tail on the far side is flat.
    for bad in ({'fiber_multiplier_max': 0.0}, {'fiber_multiplier_max': -1.0},
                {'fiber_multiplier_max': 1.0}, {'fiber_multiplier_max': 1.5},
                {'fiber_multiplier_families': 'V'}, {'fiber_multiplier_update_interval': 0},
                {'fiber_multiplier_step': -1.0}):
        with pytest.raises(ValueError):
            Config(bad)
    Config({'fiber_multiplier_max': 0.99})
    with pytest.raises(ValueError, match='HV'):
        Config({'fiber_multiplier_enabled': True, 'fiber_multiplier_families': 'HV',
                'fiber_vertical_barrier_enabled': True})
    # Either alone is fine, and HV is inert while the option is off.
    Config({'fiber_multiplier_enabled': True, 'fiber_multiplier_families': 'HV'})
    Config({'fiber_multiplier_families': 'HV', 'fiber_vertical_barrier_enabled': True})


def test_the_far_side_tail_keeps_a_restoring_slope():
    # d/dr (huber(r) + lambda r) beyond delta on the side opposite lambda's
    # sign is -(1 - |lambda|): a restoring pull for every allowed bound.
    from spiral_helpers import _huber_abs
    for lam in (0.5, 0.99):
        r = torch.tensor(-3 * DELTA, requires_grad=True)
        (_huber_abs(r, torch.tensor(DELTA)) + lam * r).backward()
        assert float(r.grad) == pytest.approx(-(1 - lam))


FIBERS = [
    (0, False, [(3.25, 0.0), (2.5, 0.0), (3.0, 0.45)]),   # r = 2, -4 voxels; rejected
    (0, False, [(4.5, 0.0), (3.125, 0.0)]),               # r = 12 (> dr / 2), 1
    (1, False, [(7.25, 0.0), (6.75, 0.0)]),               # component 1, target 7
]


def test_disabled_and_zero_multipliers_give_the_plain_loss_bit_for_bit():
    def value(config):
        loss = _loss(FIBERS)
        return loss.loss(identity, torch.tensor(DR), config, iteration=0, dt_active=True,
                         generator=torch.Generator().manual_seed(5))
    plain = value(_config())
    assert torch.equal(value(_on()), plain)  # first step: lambda = 0 everywhere
    # The plain loss is the weighted-mean Huber of the samples (no term).
    assert float(plain) > 0


def test_update_rule_clamp_half_turn_guard_and_invalid_points_unchanged():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_step=2.0, fiber_multiplier_max=0.5)
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    assert loss.multiplier.tolist() == [0.0] * 7
    # A multiplier already at the point a turn off: the guard zeroes it
    # rather than accumulating.
    loss.multiplier[3] = 0.3
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=10)
    # 2 r / delta, clamped to +-0.5; the rejected point keeps its 0; the
    # point with |r| = 12 > dr / 2 = 4 gets 0 (|r| = 4 is not beyond).
    expected = [2 * 2 / DELTA, -0.5, 0.0, 0.0, 2 * 1 / DELTA, 2 * 2 / DELTA, 2 * -2 / DELTA]
    np.testing.assert_allclose(loss.multiplier.numpy(), expected, rtol=1e-6)
    assert '; 1 beyond half a turn reset; corr(r, previous r) ' in lines[-1]
    assert loss.multiplier_targets.tolist()[1] == 7.0
    # Accumulates; a component without a target keeps its multipliers.
    loss.targets[1] = float('nan')
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=20)
    again = [0.5, -0.5, 0.0, 0.0, 4 * 1 / DELTA] + expected[5:]
    np.testing.assert_allclose(loss.multiplier.numpy(), again, rtol=1e-6)
    assert loss.multiplier_targets.tolist()[1] == 7.0  # still what they were measured against
    assert loss.multiplier_updates == 2 and loss.multiplier_iteration == 20
    state = loss.multiplier_state()
    assert state['multiplier'].shape == (7,) and state['carrier'].all()
    np.testing.assert_array_equal(state['fiber_point_count'], [3, 2, 2])
    assert state['fiber_uuid'].shape == (3, 16) and int(state['updates']) == 2


def test_loss_is_huber_plus_lambda_r_and_its_gradient():
    # One largest-component fiber, every point at r = 2 voxels.
    loss = _loss([(0, False, [(3.25, 0.0)] * 4)])
    config = _on()
    loss.sync_multipliers(config)
    loss.multiplier.fill_(0.375)
    shift = torch.zeros(3, requires_grad=True)

    def transform(points):
        return points + shift
    value = loss.loss(transform, torch.tensor(DR), config, iteration=0, dt_active=False,
                      generator=torch.Generator().manual_seed(0))
    assert float(value.detach()) == pytest.approx(_huber(2.0) + 0.375 * 2.0, rel=1e-6)
    value.backward()
    # Moving the points out along x raises r one for one: d/dr = r / delta + lambda.
    assert float(shift.grad[2]) == pytest.approx(2.0 / DELTA + 0.375, rel=1e-5)
    # A negative multiplier pushes the other way.
    shift.grad = None
    loss.multiplier.fill_(-0.375)
    loss.loss(transform, torch.tensor(DR), config, iteration=1, dt_active=False,
              generator=torch.Generator().manual_seed(0)).backward()
    assert float(shift.grad[2]) == pytest.approx(2.0 / DELTA - 0.375, rel=1e-5)


@pytest.mark.parametrize('seed', [0, 5])
def test_loss_and_gradient_with_offset_verticals_and_other_components_in_the_dt_phase(seed):
    # HV, barrier off, a 2-voxel vertical offset: the vertical point's r is
    # 4 - 2 = 2 voxels (the offset is part of the residual); component 1's
    # are measured against T_CC = 7.
    fibers = [(0, False, [(3.125, 0.0)] * 3),   # largest H, r = 1
              (0, True, [(3.5, 0.0)] * 3),      # largest V, r = 4 - 2 = 2
              (1, False, [(6.75, 0.0)] * 2),    # component 1 H, r = -2
              (1, True, [(7.25, 0.0)] * 2)]     # component 1 V, r = 2 - 2 = 0
    offset = dict(fiber_vertical_radial_offset_enabled=True,
                  fiber_vertical_radial_offset_voxels=2.0)
    loss = _loss(fibers, **offset)
    config = _on(fiber_multiplier_families='HV', **offset)
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    assert loss.targets.tolist()[1] == 7.0
    loss.sync_multipliers(config)
    assert bool(loss.multiplier_carrier.all())
    lam = [0.1, 0.2, 0.3, -0.4, -0.3, -0.2, 0.45, -0.45, 0.25, -0.25]
    loss.multiplier.copy_(torch.tensor(lam))
    residual = [1.0] * 3 + [2.0] * 3 + [-2.0] * 2 + [0.0] * 2
    shift = torch.zeros(3, requires_grad=True)

    def transform(points):
        return points + shift
    value = loss.loss(transform, torch.tensor(DR), config, iteration=1, dt_active=True,
                      generator=torch.Generator().manual_seed(seed))
    index = _sampled(loss, config, seed)
    assert {i >= 6 for i in index} == {True, False}  # both components sampled
    assert float(value.detach()) == pytest.approx(
        _expected(loss, config, seed, residual, lam), rel=1e-5, abs=1e-6)
    value.backward()
    # Every point is in Huber's quadratic zone: d/dx = mean(r / delta + lambda).
    assert float(shift.grad[2]) == pytest.approx(
        float(np.mean([residual[i] / DELTA + lam[i] for i in index])), rel=1e-4, abs=1e-6)
    # The update moves the vertical points by their offset residual.
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=2)
    step = float(config['fiber_multiplier_step'])
    np.testing.assert_allclose(
        loss.multiplier.numpy(),
        np.clip(np.array(lam) + step * np.array(residual) / DELTA, -0.5, 0.5), rtol=1e-4,
        atol=1e-6)


def test_other_components_get_the_term_only_in_the_dt_phase():
    # Largest at r = 1; component 1 at s = 7.25: r = 0 against its own step
    # median before DT, r = 2 against T_CC = 7 in the DT phase.
    loss = _loss([(0, False, [(3.125, 0.0)] * 2), (0, False, [(3.125, 0.0)] * 2),
                  (1, False, [(7.25, 0.0)] * 2)])
    config = _on()
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    seed = 1

    def value(dt_active):
        return float(loss.loss(identity, torch.tensor(DR), config, iteration=0,
                               dt_active=dt_active, training=False,
                               generator=torch.Generator().manual_seed(seed)))
    index = _sampled(loss, config, seed)
    assert {i >= 4 for i in index} == {True, False}
    residual_dt = [1.0] * 4 + [2.0] * 2
    for lam_value in (0.0, 0.5):
        loss.multiplier.fill_(lam_value)
        lam = [lam_value] * 6
        # Before DT the other component's points carry no term (and r = 0).
        before = _expected(loss, config, seed, [1.0] * 4 + [0.0] * 2, lam[:4] + [0.0] * 2)
        assert value(False) == pytest.approx(before, rel=1e-6)
        assert value(True) == pytest.approx(_expected(loss, config, seed, residual_dt, lam),
                                            rel=1e-6)
    # The term is what tells them apart: with lambda 0.5 the DT value is
    # above the Huber-only value by 0.5 * mean r.
    huber_only = _expected(loss, config, seed, residual_dt, [0.0] * 6)
    assert value(True) - huber_only == pytest.approx(
        0.5 * np.mean([residual_dt[i] for i in index]), rel=1e-5)


def test_verticals_carry_no_multipliers_under_the_barrier():
    fibers = [(0, False, [(3.25, 0.0)] * 2), (0, True, [(3.5, 0.0)] * 2)]
    barrier = dict(fiber_vertical_barrier_enabled=True, fiber_vertical_barrier_free_voxels=6.0)
    loss = _loss(fibers, **barrier)
    config = _on(**barrier)
    loss.sync_multipliers(config)
    assert loss.multiplier_carrier.tolist() == [True, True, False, False]
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=5)
    assert loss.multiplier[2:].tolist() == [0.0, 0.0]
    assert float(loss.multiplier[0]) == pytest.approx(2 / DELTA)
    # HV without the barrier: verticals carry one on their fixed-offset residual.
    plain = _loss(fibers)
    hv = _on(fiber_multiplier_families='HV')
    plain.sync_multipliers(hv)
    plain.update_multipliers(identity, torch.tensor(DR), hv, iteration=5)
    assert float(plain.multiplier[2]) == pytest.approx(4 / DELTA)


def _stepper(loss, config):
    def step(iteration, dt_active=True, cfg=config, training=True):
        return loss.loss(identity, torch.tensor(DR), cfg, iteration=iteration,
                         dt_active=dt_active, training=training,
                         generator=torch.Generator().manual_seed(iteration))
    return step


def test_schedule_counts_dt_phase_training_steps_only():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_update_interval=3, fiber_dt_target_update_interval=1000)
    step = _stepper(loss, config)
    # A long run before the DT phase counts for nothing: the first update
    # comes one full interval into it, not at its first step.
    for iteration in range(0, 10):
        step(iteration, dt_active=False)
    assert loss.multiplier is not None and loss.multiplier_dt_steps == 0
    for iteration in range(10, 13):
        step(iteration)
    assert loss.multiplier_updates == 0 and float(loss.multiplier.abs().sum()) == 0
    step(13)
    assert loss.multiplier_updates == 1 and loss.multiplier_iteration == 13
    assert any(line.startswith('fiber multipliers (update 1, step 13)') and '% saturated' in line
               for line in lines)
    # Steps outside the DT phase neither update nor count.
    step(14, dt_active=False)
    step(15)
    step(16)
    assert loss.multiplier_updates == 1
    step(17)
    assert loss.multiplier_updates == 2 and loss.multiplier_iteration == 17
    # A changed T_CC restarts its component's multipliers only.
    loss.targets[1] = 6.0
    loss.multiplier_targets[1] = 6.0
    loss.refresh_targets(identity, torch.tensor(DR), iteration=18)
    assert loss.multiplier[5:].tolist() == [0.0, 0.0] and float(loss.multiplier[0]) != 0
    # A new offset setting drops them; the next enabled step starts at 0
    # with a fresh plain interval.
    loss.refill_vertical_offsets(config)
    assert loss.multiplier is None
    step(20)
    assert loss.multiplier_updates == 0 and float(loss.multiplier.abs().sum()) == 0
    assert loss.multiplier_dt_steps == 1
    # Turning the option off drops them.
    step(21, cfg=_config())
    assert loss.multiplier is None and loss.multiplier_state() is None


def test_multipliers_survive_a_run_boundary_unless_their_target_moves():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_update_interval=3, fiber_dt_target_update_interval=1000)
    step = _stepper(loss, config)
    for iteration in range(10, 14):
        step(iteration)
    assert loss.multiplier_updates == 1
    kept = loss.multiplier.clone()
    assert float(kept[5:].abs().sum()) > 0
    # Run boundary (clear_interactive_run_state): the targets go, the
    # multipliers and the step count stay; T_CC is recomputed unchanged.
    loss.reset_targets()
    assert loss.targets is None and torch.equal(loss.multiplier, kept)
    step(14)
    assert torch.equal(loss.multiplier, kept)
    # Runs shorter than the interval still reach the next update.
    loss.reset_targets()
    step(15)
    loss.reset_targets()
    step(16)
    assert loss.multiplier_updates == 2 and loss.multiplier_iteration == 16
    kept = loss.multiplier.clone()
    # A Run boundary after which component 1's T_CC moves by a turn: its
    # points restart at 0 although the refresh has no previous targets to
    # compare with; the largest component's keep theirs.
    loss.reset_targets()

    def moved(points):
        return points + torch.tensor([0.0, 0.0, DR]) * (points[..., 0:1] >= 5)
    loss.refresh_targets(moved, torch.tensor(DR), iteration=17)
    assert loss.targets.tolist()[1] == 8.0
    assert loss.multiplier[5:].tolist() == [0.0, 0.0]
    assert torch.equal(loss.multiplier[:5], kept[:5])
    assert lines[-1].endswith('(2 multipliers reset)')
    assert np.isnan(loss.multiplier_targets.tolist()[1])
    # Back at 7 there is nothing left to restart.
    loss.refresh_targets(identity, torch.tensor(DR), iteration=18)
    assert not lines[-1].endswith('multipliers reset)')


def test_a_preview_evaluation_does_not_move_the_schedule():
    loss = _loss(FIBERS)
    config = _on(fiber_multiplier_update_interval=2, fiber_dt_target_update_interval=1000)
    step = _stepper(loss, config)
    # The preview's call (iteration 0, no DT) before any training step and
    # between them: nothing counted, nothing updated.
    step(0, dt_active=False, training=False)
    assert loss.multiplier is not None and loss.multiplier_dt_steps == 0
    step(10)
    step(0, dt_active=False, training=False)
    step(11)
    for _ in range(5):
        step(0, dt_active=False, training=False)
        step(12, dt_active=True, training=False)
    assert loss.multiplier_updates == 0 and loss.multiplier_dt_steps == 2
    step(12)
    assert loss.multiplier_updates == 1 and loss.multiplier_iteration == 12
    # The preview's value carries the current multipliers.
    lam = loss.multiplier.clone()
    with_term = float(step(0, dt_active=False, training=False))
    loss.multiplier.zero_()
    without = float(step(0, dt_active=False, training=False))
    loss.multiplier.copy_(lam)
    assert with_term != without


# --- fiber_multiplier_cell_voxels: the update from cell-mean residuals ---------


def test_cell_voxels_off_by_default_and_validated():
    assert Config().as_dict()['fiber_multiplier_cell_voxels'] == 0.0
    with pytest.raises(ValueError):
        Config({'fiber_multiplier_cell_voxels': -1.0})
    Config({'fiber_multiplier_cell_voxels': 16.0})


def test_cell_voxels_zero_is_the_per_point_update_bit_for_bit():
    # A transform with non-dyadic residuals; the per-point rule computed
    # here from the residual pass, exactly as before the option.
    loss = _loss(FIBERS)
    config = _on(fiber_multiplier_step=1.7, fiber_multiplier_cell_voxels=0.0)
    dr = torch.tensor(DR)

    def transform(points):
        return points * torch.tensor([1.0, 1.0, 1.0137]) + torch.tensor([0.0, 0.0, 0.31])
    loss.refresh_targets(transform, dr, iteration=0)
    loss.sync_multipliers(config)
    loss.multiplier.copy_(torch.tensor([0.1, -0.2, 0.3, 0.4, -0.05, 0.2, -0.3]))
    for update in range(3):
        before = loss.multiplier.clone()
        residual, valid = loss.multiplier_residuals(transform, dr)
        assert loss.multiplier_pass(transform, dr)[2] is None
        delta = 1.5 * dr
        updated = torch.clamp(before + 1.7 * residual / delta, -0.5, 0.5)
        updated = torch.where(valid & (residual.abs() > 0.5 * dr),
                              torch.zeros_like(updated), updated)
        expected = torch.where(valid, updated, before)
        loss.update_multipliers(transform, dr, config, iteration=10 + update)
        assert torch.equal(loss.multiplier, expected)


def test_a_large_cell_moves_every_valid_point_by_the_mean_and_excludes_the_others():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_cell_voxels=1000.0)
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    loss.multiplier[2] = 0.25   # the rejected point: kept
    loss.multiplier[3] = 0.3    # |r| = 12 > dr / 2: reset, and not in the mean
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=10)
    # Largest component, valid within half a turn: r = 2, -4, 1 (mean -1/3);
    # component 1 (its own cell): r = 2, -2, zero mean, so unchanged.
    mean = -1.0 / 3.0 / DELTA
    np.testing.assert_allclose(loss.multiplier.numpy(),
                               [mean, mean, 0.25, 0.0, mean, 0.0, 0.0], rtol=1e-6, atol=1e-7)
    assert '; 2 cells of 1000 vx; H: |r| mean ' in lines[-1]
    # Point-weighted mean |cell mean|: (3 * 1/3 + 2 * 0) / 5.
    assert 'cell-mean |r| mean 0.200 vx' in lines[-1]
    assert '; 1 beyond half a turn reset; corr(r, previous r) ' in lines[-1]
    # The helper the npz writer uses: NaN where the update leaves r out.
    residual, valid, keys = loss.multiplier_pass(identity, torch.tensor(DR), 1000.0)
    cell_mean, cells = loss.multiplier_cells(residual, valid, keys, torch.tensor(DR))
    assert cells == 2
    np.testing.assert_allclose(
        cell_mean.numpy(), [-1 / 3, -1 / 3, np.nan, np.nan, -1 / 3, 0.0, 0.0], rtol=1e-6)


def _relabelled_solve(fibers, next_sheet=()):
    """synthetic_solve on the axis with the points ``next_sheet`` moved one
    sheet out (label 2, radius + dr): same s, another sheet."""
    solve = synthetic_solve(fibers, on_axis=True, dr=DR)
    for i in next_sheet:
        solve.w_s[i] += 1
        solve.zyx[i, 2] += DR
    return solve


def _update(solve, config, transform=identity):
    loss = fiber_loss(solve, **{k: v for k, v in config.items() if k.startswith('fiber_v')})
    loss.refresh_targets(transform, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    loss.update_multipliers(transform, torch.tensor(DR), config, iteration=10)
    return loss.multiplier.numpy() * DELTA  # the residual each point was driven by


def test_points_share_a_cell_only_within_sheet_family_component_and_bins():
    # Pairs of points at r = +2 and -2 voxels: zero mean if they share a
    # cell, their own r if they do not. All z within one 16-voxel bin and
    # theta = 0 (arc 0) unless a transform moves them.
    pair = [(3.25, 0.0), (2.75, 0.0)]
    hv = _on(fiber_multiplier_families='HV', fiber_multiplier_cell_voxels=16.0)
    shared = [0.0, 0.0]
    own = [2.0, -2.0]
    # Same fiber, sheet, bins: shared.
    np.testing.assert_allclose(_update(_relabelled_solve([(0, False, pair)]), hv), shared,
                               atol=1e-5)
    # Two fibers of one component and family: shared too.
    np.testing.assert_allclose(
        _update(_relabelled_solve([(0, False, pair[:1]), (0, False, pair[1:])]), hv), shared,
        atol=1e-5)
    # Another sheet label.
    np.testing.assert_allclose(_update(_relabelled_solve([(0, False, pair)], [1]), hv), own,
                               rtol=1e-5)
    # Another family (H and V of one component, no offset).
    np.testing.assert_allclose(
        _update(_relabelled_solve([(0, False, pair[:1]), (0, True, pair[1:])]), hv), own,
        rtol=1e-5)
    # Another component (each component's target from its own median: two
    # points per component, at r = +2 and -2 against T_CC = 7 for component 1).
    two = [(0, False, [(3.25, 0.0), (3.25, 0.0)]),
           (1, False, [(7.25, 0.0), (6.75, 0.0)]), (2, False, [(6.75, 0.0), (7.25, 0.0)])]
    per = _update(_relabelled_solve(two), _on(fiber_multiplier_cell_voxels=1000.0))
    np.testing.assert_allclose(per, [2.0, 2.0, 0.0, 0.0, 0.0, 0.0], atol=1e-5)
    mixed = [(0, False, [(3.25, 0.0), (3.25, 0.0)]),
             (1, False, [(7.25, 0.0)]), (2, False, [(6.75, 0.0)]),
             (1, False, [(7.25, 0.0)]), (2, False, [(6.75, 0.0)])]
    per = _update(_relabelled_solve(mixed), _on(fiber_multiplier_cell_voxels=1000.0))
    # Components 1 and 2 hold r = +2 and -2 only: not averaged together.
    np.testing.assert_allclose(per, [2.0, 2.0, 2.0, -2.0, 2.0, -2.0], rtol=1e-5)

    # Far apart along z: the second point 100 voxels up.
    def up(points):
        return points + torch.tensor([100.0, 0.0, 0.0]) * (points[..., 0:1] >= 1)
    np.testing.assert_allclose(_update(_relabelled_solve([(0, False, pair)]), hv, up), own,
                               rtol=1e-5)

    # Far apart along the sheet: the second point turned a quarter turn
    # (its radius raised by dr / 4, so s and the sheet label stay; arc
    # about pi/2 * 26 voxels from the first's 0).
    def turned(points):
        second = points[..., 0:1] >= 1
        radius = points[..., 2:3] + DR / 4
        quarter = torch.cat([points[..., 0:1], radius, torch.zeros_like(radius)], dim=-1)
        return torch.where(second, quarter, points)
    np.testing.assert_allclose(_update(_relabelled_solve([(0, False, pair)]), hv, turned), own,
                               rtol=1e-4)
    # ... which a cell wider than that arc puts back together.
    wide = _on(fiber_multiplier_cell_voxels=64.0)
    np.testing.assert_allclose(_update(_relabelled_solve([(0, False, pair)]), wide, turned),
                               shared, atol=1e-4)


def test_cell_means_helper_is_exact_and_ignores_excluded_points():
    from fiber_cc_loss import cell_means
    values = torch.tensor([1.0, 2.0, 3.0, 10.0, -4.0, 7.0])
    include = torch.tensor([True, True, True, False, True, True])
    keys = torch.tensor([[0, 1], [5, 1], [0, 1], [0, 1], [5, 1], [0, 2]])
    mean, cells = cell_means(values, include, keys)
    assert cells == 3
    np.testing.assert_allclose(mean.numpy(), [2.0, -1.0, 2.0, np.nan, -1.0, 7.0])
    empty, none = cell_means(values, torch.zeros(6, dtype=torch.bool), keys)
    assert none == 0 and bool(torch.isnan(empty).all())


def test_packed_cell_keys_group_exactly_as_the_rows():
    from fiber_cc_loss import _packed_keys
    g = torch.Generator().manual_seed(3)
    keys = torch.randint(-3, 4, (5000, 5), generator=g)
    keys[:, 0] *= 1 << 40   # wide values, few distinct ones
    packed = _packed_keys(keys)
    _, by_rows = np.unique(keys.numpy(), axis=0, return_inverse=True)
    _, by_packed = np.unique(packed.numpy(), return_inverse=True)
    # The same partition (both inverses number the groups in sorted order).
    np.testing.assert_array_equal(by_rows.ravel(), by_packed)


# --- per-update diagnostics: residual persistence between passes ------------


def test_update_statistics_persistence_and_lambda_agreement():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_step=1.0)
    dr = torch.tensor(DR)
    loss.refresh_targets(identity, dr, iteration=0)
    loss.sync_multipliers(config)
    loss.update_multipliers(identity, dr, config, iteration=10)
    history = loss.multiplier_history
    # Valid points' r: 2, -4, 12, 1, 2, -2 (the rejected one left out).
    assert history['iteration'] == [10] and history['points'] == [6]
    assert history['mean_abs_residual'][0] == pytest.approx(23 / 6)
    assert history['median_abs_residual'][0] == 2.0  # torch's lower median
    # -4 / delta is under the 0.5 bound: nothing saturated.
    assert history['saturated_fraction'] == [0.0]
    # First update: no previous pass, no lambda yet.
    assert np.isnan(history['corr_residual_previous'][0])
    assert history['persistent_points'] == [0] and history['lambda_points'] == [0]
    assert np.isnan(history['corr_lambda_residual'][0])
    assert np.isnan(history['sign_agreement'][0])
    assert 'corr(r, previous r) n/a over 0; corr(lambda before, r) n/a, signs agree n/a over 0' \
        in lines[-1]
    # Same residuals again: perfectly persistent, and every non-zero lambda
    # (the five moved points) has r's sign.
    loss.update_multipliers(identity, dr, config, iteration=20)
    assert history['persistent_points'][1] == 5
    assert history['corr_residual_previous'][1] == pytest.approx(1.0)
    assert history['lambda_points'][1] == 5
    assert history['corr_lambda_residual'][1] == pytest.approx(1.0)
    assert history['sign_agreement'][1] == 1.0
    assert 'corr(r, previous r) 1.000 over 5' in lines[-1]
    assert 'signs agree 100.0% over 5' in lines[-1]
    # Residuals flipped against unchanged lambdas: anti-correlated, no
    # sign agreement. Flip the largest component's points about their
    # target by mirroring x about the sheet (x = 32, s = 3); the point at
    # r = 12 lands at -12, still beyond half a turn.
    def mirrored(points):
        return points * torch.tensor([1.0, 1.0, -1.0]) + torch.tensor([0.0, 0.0, 8.0 * DR])
    loss.targets = None  # component 1 then has no target: only the largest's points
    loss.update_multipliers(mirrored, dr, config, iteration=30)
    assert history['lambda_points'][2] == 3
    # (Not exactly -1: the r = -4 point's lambda is clamped at -0.5.)
    assert history['corr_lambda_residual'][2] < -0.99
    assert history['sign_agreement'][2] == 0.0
    assert history['corr_residual_previous'][2] == pytest.approx(-1.0)
    assert len(history['iteration']) == 3
    # The npz state carries one entry per update for every statistic.
    state = loss.multiplier_state()
    assert state['history_iteration'].tolist() == [10, 20, 30]
    for key in ('corr_residual_previous', 'corr_cell_mean_previous', 'sign_agreement',
                'corr_lambda_residual', 'mean_abs_residual', 'median_abs_residual',
                'saturated_fraction', 'points', 'persistent_points', 'lambda_points'):
        assert state[f'history_{key}'].shape == (3,)
    assert np.isnan(state['history_corr_cell_mean_previous']).all()  # no cells
    # Dropping the multipliers forgets the history and the previous pass.
    loss.drop_multipliers()
    assert loss.multiplier_previous is None and loss.multiplier_history['iteration'] == []


def test_update_statistics_cell_mean_persistence():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_cell_voxels=1000.0)
    dr = torch.tensor(DR)

    def shifted(points):
        # A different, non-uniform residual pattern on the second pass.
        return points + torch.tensor([0.0, 0.0, 0.5]) * points[..., 0:1]
    loss.refresh_targets(identity, dr, iteration=0)
    loss.sync_multipliers(config)
    loss.update_multipliers(identity, dr, config, iteration=10)
    assert np.isnan(loss.multiplier_history['corr_cell_mean_previous'][0])
    loss.update_multipliers(identity, dr, config, iteration=20)
    # Cell means -1/3 (largest) and 0 (component 1), unchanged: corr 1.
    assert loss.multiplier_history['corr_cell_mean_previous'][1] == pytest.approx(1.0)
    assert 'cell-mean 1.000' in lines[-1]


def test_step_zero_records_statistics_and_leaves_lambda_at_zero():
    Config({'fiber_multiplier_enabled': True, 'fiber_multiplier_step': 0.0})
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_step=0.0, fiber_multiplier_update_interval=2,
                 fiber_dt_target_update_interval=1000)
    step = _stepper(loss, config)
    for iteration in range(10, 17):
        step(iteration)
    assert loss.multiplier_updates == 3
    assert float(loss.multiplier.abs().sum()) == 0.0
    history = loss.multiplier_history
    assert history['iteration'] == [12, 14, 16]
    # The fit's identity transform does not move: the residuals persist
    # exactly, and with every lambda 0 there is nothing to agree with.
    assert np.isnan(history['corr_residual_previous'][0])
    np.testing.assert_allclose(history['corr_residual_previous'][1:], [1.0, 1.0])
    assert history['lambda_points'] == [0, 0, 0] and history['saturated_fraction'] == [0.0] * 3
    assert all(v > 0 for v in history['mean_abs_residual'])
    assert loss.multiplier_state()['history_points'].tolist() == [6, 6, 6]
