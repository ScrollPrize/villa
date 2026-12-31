"""The context curves around a chain end, and the features read from them."""
from types import SimpleNamespace

import numpy as np

from vesuvius.fiber_spline_generator.extend.candidates import _context
from vesuvius.fiber_spline_generator.extend.gap_model import (
    FEATURE_NAMES, VOXEL_MICRONS, _unit, clean_curve, geometry_features, sample_curve)


def fake_catalog(curves):
    rows = [dict(id=i, family=i % 2) for i in range(len(curves))]
    db = SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchall=lambda: rows))
    return SimpleNamespace(db=db, source=lambda sid: dict(geometry=curves[sid]))


def test_context_needs_two_points_in_range_and_keeps_one_neighbour_on_each_side():
    one_inside = [[100., 0, 0], [200, 0, 0], [300, 0, 0]]
    outside = [[200., 0, 0], [300, 0, 0]]
    crossing = [[-300., 5, 0], [-200, 5, 0], [-100, 5, 0], [0, 5, 0], [100, 5, 0], [200, 5, 0], [300, 5, 0]]
    excluded = [[0., 1, 0], [10, 1, 0]]
    near = [[0., 2, 0], [10, 2, 0]]
    found = _context(fake_catalog([one_inside, outside, crossing, excluded, near]), np.zeros(3), {3})
    assert [row["sourceId"] for row in found] == [4, 2]
    assert [row["distance"] for row in found] == [2., 5.]
    np.testing.assert_array_equal(found[1]["points"], np.asarray(crossing[1:6], np.float32))


def test_context_without_any_other_source_is_empty():
    assert _context(fake_catalog([[[0., 0, 0], [1, 0, 0]]]), np.zeros(3), {0}) == []


def context_features_one_curve_at_a_time(a, b, context, family):
    """The context part of the feature vector, written as a plain loop over the curves."""
    pa, pb = clean_curve(a)[0], clean_curve(b)[0]
    direction = (pb[0] - pa[0]) * VOXEL_MICRONS
    direction = direction / np.linalg.norm(direction)
    midpoint, bridge = (pa[0] + pb[0]) / 2, np.linspace(pa[0], pb[0], 9)
    values = []
    for same in (True, False):
        rows = []
        for item in context:
            if (item["family"] == family) != same:
                continue
            p, s = clean_curve(item["points"])
            ps = sample_curve(p, np.linspace(0, s[-1], min(64, max(2, int(s[-1] / 3) + 1))))
            dm = np.linalg.norm(ps[:, None] - bridge[None], axis=-1)
            near = int(np.argmin(np.linalg.norm(ps - midpoint, axis=1)))
            tangent = _unit(ps[min(near + 1, len(ps) - 1)] - ps[max(near - 1, 0)])
            rows.append((dm.min(), abs(tangent @ direction), dm[:, 0].min(), dm[:, -1].min(), dm[:, 4].min()))
        r = np.asarray(rows)
        d, tips = r[:, 0], sorted([r[:, 2].min(), r[:, 3].min()])
        values += [min(len(r), 32) / 32, *(np.count_nonzero(d < limit) / 32 for limit in (4, 12, 32)),
                   *(min(v, 64) / 64 for v in (d.min(), np.quantile(d, .25), np.median(d))),
                   r[:, 1].mean(), r[:, 1].max(), *(min(v, 64) / 64 for v in (*tips, r[:, 4].min()))]
    return np.asarray(values, np.float32)


def test_shared_context_gives_the_features_of_a_plain_loop():
    rng = np.random.default_rng(0)

    def curve(start, step, n):
        return (start + np.cumsum(step + rng.normal(0, .3, (n, 3)), axis=0)).astype(np.float32)

    context = [dict(points=curve(rng.uniform(-40, 40, 3), rng.normal(0, 1.5, 3), int(rng.integers(2, 60))), family=i % 2)
               for i in range(40)]
    a = curve(np.zeros(3), np.array([-2., 0, 0]), 30)
    first = FEATURE_NAMES.index("context_same_n")
    prepared = {}
    for i in range(6):
        b = curve(np.array([8. + 3 * i, i, -i]), np.array([2., .2, 0]), 30)
        seen = context[i:]  # each proposal leaves out its own members
        shared = geometry_features(a, b, seen, family=0, prepared=prepared)
        np.testing.assert_array_equal(shared, geometry_features(a, b, seen, family=0))
        np.testing.assert_allclose(shared[first:], context_features_one_curve_at_a_time(a, b, seen, 0), rtol=1e-6, atol=1e-7)
    assert len(prepared) == len(context)


def test_unusable_context_curves_are_ignored():
    a, b = np.array([[0., 0, 0], [-9, 0, 0]]), np.array([[9., 0, 0], [18, 0, 0]])
    good = dict(points=[[0., 4, 0], [9, 4, 0]], family=0)
    bad = [dict(family=0), dict(points=[[0., 0, 0]], family=0), dict(points=[[1., 1, 1], [1, 1, 1]], family=0)]
    np.testing.assert_array_equal(geometry_features(a, b, [*bad, good]), geometry_features(a, b, [good]))
