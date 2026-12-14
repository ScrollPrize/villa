"""fiber_crossing_export against a direct NumPy statement of the label rules (fiber_winding_labels)."""
import numpy as np
import pytest

vc = pytest.importorskip("vc_object_store")


def events(n=400, fibers=60, parallel=False, seed=0):
    rng = np.random.default_rng(seed)
    family = rng.integers(0, 2, fibers).astype(np.int64)
    h, v = np.flatnonzero(family == 0), np.flatnonzero(family == 1)
    a = rng.choice(np.arange(fibers), n)
    b = np.array([rng.choice((h if family[x] == 0 else v) if parallel else (v if family[x] == 0 else h)) for x in a])
    lengths = rng.integers(2, 9, fibers)
    offset = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    return dict(row=np.sort(rng.choice(10 * n, n, replace=False)).astype(np.int64), fiber_a=a.astype(np.int64),
                fiber_b=b.astype(np.int64), transport=rng.integers(-2, 3, n).astype(np.int64),
                arcs=rng.normal(size=2 * n), anchors=rng.normal(size=6 * n), distance=rng.normal(size=n) * 3,
                sign=rng.choice(np.array([-1, 1] if not parallel else [-1, 0, 1], np.int8), n), family=family,
                offset=offset, xyz=rng.normal(size=(offset[-1], 3)), arc=rng.normal(size=offset[-1]))


def reference(e, parallel, winding=None, main=None):
    a, b = e['fiber_a'], e['fiber_b']
    keep = np.ones(len(a), bool) if winding is None else main[a] & main[b]
    if winding is None:
        a_inner = e['sign'] >= 0
        head = (e['family'][np.where(a_inner, a, b)] != 0).astype(np.uint8)
        extra = {}
    else:
        step = winding[b] - winding[a] - e['transport']
        if parallel:
            a_inner, head = step >= 0, (e['family'][a] != 0).astype(np.uint8)
            extra = dict(label=np.minimum(np.abs(step), 2), separation=np.abs(step).astype(float))
        else:
            a_is_h = e['family'][a] == 0
            step_hv = np.where(a_is_h, step, -step)
            h_inner = step_hv >= 0
            separation = np.abs(step_hv + 0.5)
            a_inner, head = a_is_h == h_inner, (~h_inner).astype(np.uint8)
            extra = dict(label=np.minimum(np.rint(separation - 0.5).astype(np.int64), 2), separation=separation)
    pick = lambda first, second: np.where(a_inner.reshape((-1,) + (1,) * (np.ndim(first) - 1)), first, second)
    anchors, arcs = e['anchors'].reshape(-1, 2, 3), e['arcs'].reshape(-1, 2)
    out = dict(row=e['row'], head=head, inner=pick(a, b), outer=pick(b, a), arc_inner=pick(arcs[:, 0], arcs[:, 1]),
               arc_outer=pick(arcs[:, 1], arcs[:, 0]), anchor_inner=pick(anchors[:, 0], anchors[:, 1]),
               anchor_outer=pick(anchors[:, 1], anchors[:, 0]), measured_separation=np.abs(e['distance']), **extra)
    return {k: v[keep] for k, v in out.items()}


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("by_winding", [False, True])
def test_export_matches_rules(parallel, by_winding):
    e = events(parallel=parallel, seed=int(parallel) + 2 * int(by_winding))
    rng = np.random.default_rng(7)
    solve = {}
    if by_winding:
        solve = dict(winding=rng.integers(0, 40, len(e['family'])).astype(np.int64),
                     main=rng.random(len(e['family'])) < 0.8)
    if not parallel and not by_winding:
        e['sign'][e['sign'] == 0] = 1
    got = vc.fiber_crossing_export(**e, **solve, parallel=parallel, workers=4)
    expected = reference(e, parallel, **solve)
    table = got['fibers']
    assert np.all(np.diff(table) > 0)
    assert set(table.tolist()) == set(expected['inner'].tolist()) | set(expected['outer'].tolist())
    for name, value in expected.items():
        column = table[got[name]] if name in ('inner', 'outer') else got[name]
        np.testing.assert_array_equal(column, value, err_msg=name)
    assert ('label' in got) == by_winding
    lengths = np.diff(e['offset'])[table]
    np.testing.assert_array_equal(np.diff(got['fiber_offset']), lengths)
    points = np.concatenate([np.arange(e['offset'][f], e['offset'][f + 1]) for f in table])
    np.testing.assert_array_equal(got['fiber_xyz'], e['xyz'][points].astype(np.float32))
    np.testing.assert_array_equal(got['fiber_arc'], e['arc'][points].astype(np.float32))


def test_rejects_unordered_perpendicular_and_bad_families():
    e = events(seed=5)
    e['sign'][3] = 0
    with pytest.raises(ValueError, match="no sign order"):
        vc.fiber_crossing_export(**e, parallel=False, workers=2)
    e = events(seed=5)
    with pytest.raises(ValueError, match="two families"):
        vc.fiber_crossing_export(**e, parallel=True, workers=2)
