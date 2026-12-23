"""satisfaction_metrics.FiberRelevance: which spiral-space points have a fiber point within one to two cells."""
import torch

from satisfaction_metrics import FiberRelevance


def test_touch_reaches_one_cell_around_each_fiber_point_and_no_further():
    fibers = torch.tensor([[10.0, 10.0, 10.0], [-50.5, 7.0, 300.0]])
    relevance = FiberRelevance(fibers, cell=3.0, min_quads=4, residual_cap=1.0)
    points = torch.tensor([
        [10.0, 10.0, 10.0],      # the fiber point itself
        [12.9, 7.1, 13.5],       # the neighbouring cell on every axis
        [16.0, 10.0, 10.0],      # two cells away along z
        [-52.0, 5.0, 302.0],     # next to the second point (negative coordinates)
        [100.0, 100.0, 100.0],
    ])
    assert relevance.touch(points).tolist() == [True, True, False, True, False]
    assert (relevance.min_quads, relevance.residual_cap) == (4, 1.0)


def test_no_fiber_relevance_by_default():
    import satisfaction_metrics
    assert satisfaction_metrics.FIBER_RELEVANCE is None
