"""fiber_multiplier_*: the augmented Lagrangian on the fiber residuals
(FiberCCLoss multipliers): validation, the update rule and its clamp, the
loss term and its gradient, the vertical barrier's exclusion, the schedule
and the resets."""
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


def test_off_by_default_and_validated():
    defaults = Config().as_dict()
    assert defaults['fiber_multiplier_enabled'] is False
    assert defaults['fiber_multiplier_families'] == 'H'
    assert defaults['fiber_multiplier_update_interval'] == 500
    for bad in ({'fiber_multiplier_max': 0.0}, {'fiber_multiplier_max': -1.0},
                {'fiber_multiplier_families': 'V'}, {'fiber_multiplier_update_interval': 0},
                {'fiber_multiplier_step': -1.0}):
        with pytest.raises(ValueError):
            Config(bad)
    with pytest.raises(ValueError, match='HV'):
        Config({'fiber_multiplier_enabled': True, 'fiber_multiplier_families': 'HV',
                'fiber_vertical_barrier_enabled': True})
    # Either alone is fine, and HV is inert while the option is off.
    Config({'fiber_multiplier_enabled': True, 'fiber_multiplier_families': 'HV'})
    Config({'fiber_multiplier_families': 'HV', 'fiber_vertical_barrier_enabled': True})


FIBERS = [
    (0, False, [(3.25, 0.0), (2.5, 0.0), (3.0, 0.45)]),   # r = 2, -4 voxels; rejected
    (0, False, [(4.5, 0.0), (3.125, 0.0)]),               # r = 12 (= delta), 1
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


def test_update_rule_clamp_and_invalid_points_unchanged():
    loss = _loss(FIBERS)
    config = _on(fiber_multiplier_step=2.0, fiber_multiplier_max=1.5)
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    assert loss.multiplier.tolist() == [0.0] * 7
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=10)
    # 2 r / delta, clamped to +-1.5; the rejected point keeps its 0.
    expected = [2 * 2 / DELTA, 2 * -4 / DELTA, 0.0, 1.5, 2 * 1 / DELTA,
                2 * 2 / DELTA, 2 * -2 / DELTA]
    np.testing.assert_allclose(loss.multiplier.numpy(), expected, rtol=1e-6)
    # Accumulates; a component without a target keeps its multipliers.
    loss.targets[1] = float('nan')
    loss.update_multipliers(identity, torch.tensor(DR), config, iteration=20)
    again = [min(2 * e, 1.5) if i < 5 else e for i, e in enumerate(expected)]
    np.testing.assert_allclose(loss.multiplier.numpy(), again, rtol=1e-6)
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
    loss.multiplier.fill_(0.75)
    shift = torch.zeros(3, requires_grad=True)

    def transform(points):
        return points + shift
    value = loss.loss(transform, torch.tensor(DR), config, iteration=0, dt_active=False,
                      generator=torch.Generator().manual_seed(0))
    assert float(value.detach()) == pytest.approx(_huber(2.0) + 0.75 * 2.0, rel=1e-6)
    value.backward()
    # Moving the points out along x raises r one for one: d/dr = r / delta + lambda.
    assert float(shift.grad[2]) == pytest.approx(2.0 / DELTA + 0.75, rel=1e-5)
    # A negative multiplier pushes the other way.
    shift.grad = None
    loss.multiplier.fill_(-0.75)
    loss.loss(transform, torch.tensor(DR), config, iteration=1, dt_active=False,
              generator=torch.Generator().manual_seed(0)).backward()
    assert float(shift.grad[2]) == pytest.approx(2.0 / DELTA - 0.75, rel=1e-5)


def test_other_components_get_the_term_only_in_the_dt_phase():
    loss = _loss([(0, False, [(3.0, 0.0)] * 2), (0, False, [(3.0, 0.0)] * 2),
                  (1, False, [(7.25, 0.0)] * 2)])
    config = _on()
    loss.refresh_targets(identity, torch.tensor(DR), iteration=0)
    loss.sync_multipliers(config)
    loss.multiplier.fill_(0.5)

    def value(dt_active):
        return float(loss.loss(identity, torch.tensor(DR), config, iteration=0,
                               dt_active=dt_active, generator=torch.Generator().manual_seed(1)))
    # Before DT the other component's reference is its own step median (r = 0
    # either way here); its points' r against T_CC = 7 is 2 in the DT phase.
    assert value(False) == 0.0
    assert value(True) > 0.0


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


def test_schedule_first_update_after_one_interval_and_resets():
    lines = []
    loss = _loss(FIBERS)
    loss.log = lines.append
    config = _on(fiber_multiplier_update_interval=3, fiber_dt_target_update_interval=1000)

    def step(iteration, dt_active=True, cfg=config):
        loss.loss(identity, torch.tensor(DR), cfg, iteration=iteration, dt_active=dt_active,
                  generator=torch.Generator().manual_seed(iteration))
    for iteration in range(10, 13):
        step(iteration)
    assert loss.multiplier_updates == 0 and float(loss.multiplier.abs().sum()) == 0
    step(13)
    assert loss.multiplier_updates == 1 and loss.multiplier_iteration == 13
    assert any(line.startswith('fiber multipliers (update 1, step 13)') and '% saturated' in line
               for line in lines)
    # Outside the DT phase a due update waits.
    step(16, dt_active=False)
    assert loss.multiplier_updates == 1
    step(17)
    assert loss.multiplier_updates == 2
    # A changed T_CC restarts its component's multipliers only.
    loss.targets[1] = 6.0
    loss.refresh_targets(identity, torch.tensor(DR), iteration=18)
    assert loss.multiplier[5:].tolist() == [0.0, 0.0] and float(loss.multiplier[0]) != 0
    # A new offset setting (or a target reset) drops them; the next enabled
    # step starts at 0 with a fresh plain interval.
    loss.refill_vertical_offsets(config)
    assert loss.multiplier is None
    step(20)
    assert loss.multiplier_updates == 0 and float(loss.multiplier.abs().sum()) == 0
    # Turning the option off drops them.
    step(21, cfg=_config())
    assert loss.multiplier is None and loss.multiplier_state() is None
