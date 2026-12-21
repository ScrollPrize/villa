"""fiber_vertical_barrier_*: vertical fibers as one-sided barriers in the
fiber loss (fiber_cc_loss.vertical_barrier_error and FiberCCLoss.loss)."""
import pytest
import torch

from config import Config
from fiber_cc_loss import vertical_barrier_error
from tests.test_fiber_satisfaction import DR, FIBERS, fiber_loss, identity, synthetic_solve


# The settings these cases are written for (the defaults are the scroll
# fits' margin 1, pull 0.25 and offset 3.5).
PLAIN = dict(fiber_vertical_radial_offset_enabled=False,
             fiber_vertical_barrier_margin_voxels=0.0,
             fiber_vertical_barrier_pull_weight=0.0)


def _config(**overrides):
    return Config({'fiber_vertical_barrier_enabled': True, **PLAIN, **overrides}).as_dict()


def test_on_by_default_and_validated():
    assert Config().as_dict()['fiber_vertical_barrier_enabled'] is True
    with pytest.raises(ValueError):
        Config({'fiber_vertical_barrier_pull_weight': 1.5})


def test_error_is_zero_between_the_margin_and_the_free_distance():
    config = _config(fiber_vertical_barrier_margin_voxels=1.0, fiber_vertical_barrier_free_voxels=6.0)
    stretch = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    behind = torch.tensor([-2.0, 0.5, 3.0, 8.0, 19.5, 3.0])
    wall, far, outer = vertical_barrier_error(behind, stretch, torch.tensor(20.0), config)
    # The sheet past the point / inside the margin; free; far behind; the
    # next sheet (20 away) within the margin; and margins scale with stretch.
    torch.testing.assert_close(wall, torch.tensor([3.0, 0.5, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(far, torch.tensor([0.0, 0.0, 0.0, 2.0, 13.5, 0.0]))
    torch.testing.assert_close(outer, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 0.0]))


def _vertical_loss(s, **overrides):
    # One vertical fiber of the largest component at winding offset s from
    # c0 = 3 (the other fibers horizontal and on target), dr = 10.
    overrides = {'fiber_vertical_barrier_enabled': False, **PLAIN, **overrides}
    fibers = [(0, True, [(3.0 + s, 0.0)] * 3), (0, False, [(3.0, 0.0)] * 3)]
    loss = fiber_loss(synthetic_solve(fibers), sample_count_fiber_ccs=1,
                      sample_count_points_per_fiber_cc=64, **overrides)
    config = loss_config(loss, overrides)
    return float(loss.loss(identity, torch.tensor(DR), config, iteration=0, dt_active=False,
                           generator=torch.Generator().manual_seed(0)))


def loss_config(loss, overrides):
    from tests.test_fiber_satisfaction import C0
    return Config({'fiber_largest_cc_min_winding': C0, 'sample_count_fiber_ccs': 1,
                   'sample_count_points_per_fiber_cc': 64, **overrides}).as_dict()


def test_loss_ignores_a_vertical_behind_its_sheet_and_stops_the_sheet_passing_it():
    barrier = dict(fiber_vertical_barrier_enabled=True, fiber_vertical_barrier_free_voxels=6.0)
    assert _vertical_loss(0.3) > 0                      # as a point on the sheet: 3 voxels off
    assert _vertical_loss(0.3, **barrier) == 0.0        # 3 voxels behind: free
    assert _vertical_loss(-0.3, **barrier) == pytest.approx(_vertical_loss(-0.3))  # sheet past it
    far = _vertical_loss(0.8, **barrier)                # 8 behind, beyond free: no pull at weight 0
    assert far == 0.0
    pulled = _vertical_loss(0.8, fiber_vertical_barrier_pull_weight=0.5, **barrier)
    assert 0 < pulled < _vertical_loss(0.8)


def test_far_zone_ends_at_the_next_sheets_margin_in_tight_windings():
    # stretch 3: free = 24 > dr - margin = 17, so the pull starts at 17 and
    # pull * far + (1 - pull) * outer is the full error beyond it.
    config = _config(fiber_vertical_barrier_margin_voxels=1.0, fiber_vertical_barrier_free_voxels=8.0)
    wall, far, outer = vertical_barrier_error(torch.tensor([19.0]), torch.tensor([3.0]),
                                              torch.tensor(20.0), config)
    torch.testing.assert_close(far, outer)
    torch.testing.assert_close(outer, torch.tensor([2.0]))


def _other_component_loss(fibers, dt_active, **overrides):
    barrier = dict(fiber_vertical_barrier_enabled=True, **PLAIN, **overrides)
    loss = fiber_loss(synthetic_solve(fibers), **barrier)
    config = Config({'fiber_largest_cc_min_winding': 3, 'sample_count_fiber_ccs': 64,
                     'sample_count_points_per_fiber_cc': 16, **barrier}).as_dict()
    value = float(loss.loss(identity, torch.tensor(DR), config, iteration=0, dt_active=dt_active,
                            generator=torch.Generator().manual_seed(0)))
    return value, loss


LARGEST = [(0, False, [(3.0, 0.0)] * 4), (0, False, [(3.0, 0.0)] * 4), (0, False, [(3.0, 0.0)] * 4)]


def test_other_components_take_their_reference_from_horizontal_points():
    # Component 1: horizontals on sheet 7, verticals 0.6 to 0.9 of a turn
    # behind it. The median over all points would be 7.6 (charging the
    # horizontals) and round to sheet 8 (the verticals then in front of it).
    mixed = LARGEST + [(1, False, [(7.0, 0.0)] * 2), (1, True, [(7.6, 0.0), (7.7, 0.0), (7.9, 0.0)])]
    for dt_active in (False, True):
        value, loss = _other_component_loss(mixed, dt_active)
        assert value == 0.0
    assert float(loss.targets[1]) == 7.0


def test_a_vertical_only_component_spread_behind_its_sheet_costs_nothing():
    spread = [(7.1, 0.0), (7.3, 0.0), (7.5, 0.0), (7.7, 0.0), (7.9, 0.0)]
    only_v = LARGEST + [(1, True, spread[:3]), (1, True, spread[3:])]
    for dt_active in (False, True):
        value, loss = _other_component_loss(only_v, dt_active)
        assert value == 0.0
    assert float(loss.targets[1]) == 7.0
