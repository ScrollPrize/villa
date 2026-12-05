"""fiber_vertical_barrier_*: vertical fibers as one-sided barriers in the
fiber loss (fiber_cc_loss.vertical_barrier_error and FiberCCLoss.loss)."""
import pytest
import torch

from config import Config
from fiber_cc_loss import vertical_barrier_error
from tests.test_fiber_satisfaction import DR, FIBERS, fiber_loss, identity, synthetic_solve


def _config(**overrides):
    return Config({'fiber_vertical_barrier_enabled': True, **overrides}).as_dict()


def test_off_by_default_and_validated():
    assert Config().as_dict()['fiber_vertical_barrier_enabled'] is False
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
