"""Rigid groups in the winding stage: contraction, rewriting and expansion."""
import json

import numpy as np
import pytest

from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import (
    _contract_fixed_groups, aggregate_arcs, arc_residual, fixed_object_groups, fixed_object_settings,
    scaffold_reference_arcs, scaffold_reference_settings,
)


def windings(tmp_path, ids, selected, component):
    path = tmp_path / 'windings.json'
    path.write_text(json.dumps(dict(ids=list(ids), selected_winding=list(selected), component=list(component))))
    return dict(windings=str(path))


def test_groups_need_two_present_fibers(tmp_path):
    ids = ['a', 'b', 'c', 'd']
    settings = dict(fixed_object=windings(tmp_path, ['a', 'b', 'x'], [3, 5, 9], [0, 0, 1]))
    root, offset, report = fixed_object_groups(settings, ids)
    # a and b are one group with b two windings outside a; x is not in this
    # store, so its component fixes nothing.
    assert list(root) == [0, 0, -1, -1]
    assert list(offset) == [0, 2, 0, 0]
    assert report['groups'] == 1 and report['fixed_fibers'] == 2
    assert report['present'] == 2 and report['solve_components'] == 2

    alone = dict(fixed_object=windings(tmp_path, ['a', 'x'], [1, 2], [0, 1]))
    root, offset, report = fixed_object_groups(alone, ids)
    assert root is None and report['groups'] == 0 and report['single_fiber_components'] == 1


def test_arcs_move_to_the_root_and_internal_ones_are_dropped(tmp_path):
    ids = ['a', 'b', 'c']
    settings = dict(fixed_object=windings(tmp_path, ['a', 'b'], [10, 12], [0, 0]))
    root, offset, report = fixed_object_groups(settings, ids)
    merged = dict(a=np.array([0, 1, 0, 1], np.int64), b=np.array([1, 2, 2, 0], np.int64),
                  target=np.array([2, 1, 4, -3], np.int64), weight=np.array([1., 2., 3., 4.]),
                  side=np.zeros(4, np.int64))
    out = _contract_fixed_groups(merged, root, offset, report)
    # The a-b arcs are internal: the group already fixes that relation, and
    # one of them disagrees with it by one turn.
    assert report['internal_arcs'] == 2 and report['internal_weight'] == 5.
    assert report['internal_disagreeing_arcs'] == 1 and report['internal_disagreement_turns'] == 1.
    # b -> c and a -> c both leave the group: b's arc moves to a (the root)
    # with its target shifted by b's offset.
    assert list(out['a']) == [0, 0] and list(out['b']) == [2, 2]
    assert list(out['target']) == [1 + 2, 4]
    assert list(out['weight']) == [2., 3.]
    assert report['rewritten_arcs'] == 2 and report['remaining_arcs'] == 2


def test_a_group_the_store_does_not_hold_is_no_group(tmp_path):
    settings = dict(fixed_object=windings(tmp_path, ['x', 'y'], [0, 1], [0, 0]))
    root, offset, report = fixed_object_groups(settings, ['a', 'b'])
    assert root is None and offset is None and report['groups'] == 0


def test_settings_reject_an_unknown_key_and_a_missing_path():
    assert fixed_object_settings({}) is None
    with pytest.raises(ValueError):
        fixed_object_settings(dict(fixed_object=dict(windings='w.json', extra=1)))
    with pytest.raises(ValueError):
        fixed_object_settings(dict(fixed_object=dict()))


def test_classification_modes_are_validated():
    """run+record is accepted; the sign-free mode still needs the tags alone."""
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import winding_settings
    base = dict(weights=dict(parallel=1, perpendicular=1, enclosure=0, manual=0))
    assert winding_settings(dict(base, classification='run+record'))['classification'] == 'run+record'
    assert winding_settings(dict(base))['classification'] == 'run'
    with pytest.raises(ValueError):
        winding_settings(dict(base, classification='tags'))
    with pytest.raises(ValueError):
        # Without a classification run there is nothing to pin, so a run that
        # solves no signs needs the tags alone.
        winding_settings(dict(weights=dict(parallel=0, perpendicular=0, enclosure=0, manual=1),
                              classification='run+record', normal_sign='none'))


def test_one_sided_constraints_keep_their_side_through_contraction_and_aggregation(tmp_path):
    ids = ['a', 'b', 'c']
    settings = dict(fixed_object=windings(tmp_path, ['a', 'b'], [10, 12], [0, 0]))
    root, offset, report = fixed_object_groups(settings, ids)
    # b -> c at least 1; a -> c at most 4 (twice); a -> b at least 3 is internal and broken by one turn.
    merged = dict(a=np.array([1, 0, 0, 0], np.int64), b=np.array([2, 2, 2, 1], np.int64),
                  target=np.array([1, 4, 4, 3], np.int64), weight=np.array([2., 3., 5., 7.]),
                  side=np.array([1, -1, -1, 1], np.int64))
    out = _contract_fixed_groups(merged, root, offset, report)
    assert report['internal_arcs'] == 1 and report['internal_disagreement_turns'] == 1.
    g = aggregate_arcs(out['a'], out['b'], out['target'], out['weight'], out['side'])
    assert list(zip(g['a'], g['b'], g['side'], g['target'], g['weight'])) == [(0, 2, -1, 4, 8.), (0, 2, 1, 3, 2.)]
    # Stated against node order a one-sided constraint is turned round; an equation only changes sign.
    g = aggregate_arcs([2, 2], [0, 0], [-3, 5], [1., 1.], [1, 0])
    assert list(zip(g['a'], g['b'], g['side'], g['target'])) == [(0, 2, -1, 3), (0, 2, 0, -5)]
    # Cost per unit weight: an equation both ways, a one-sided constraint only on its wrong side.
    step = np.array([2., 2., 2., 5., 5.]); target = np.array([4., 4., 4., 4., 4.]); side = np.array([0, 1, -1, 1, -1])
    assert list(arc_residual(step, target, side)) == [2., 2., 0., 0., 1.]


def test_scaffold_reference_states_cross_constraints_against_one_extra_node(tmp_path):
    # Scaffold fibers s0 (winding 5) and s1 (winding 7) form the largest component; s2 is alone.
    (tmp_path / 'windings.json').write_text(json.dumps(dict(ids=['s0', 's1', 's2'], selected_winding=[5, 7, 40], component=[0, 0, 1])))
    # Rows: scaffold, volume, kind, target, weight, distance, scored, step, residual, arc, arc.
    rows = np.array([[0, 0, 1, 2, .5, 1, 1, 0, 0, 0, 0],      # s0 -> v0 perpendicular, 2 windings
                     [1, 1, 4, -1, 50., 1, 1, 0, 0, 0, 0],    # s1 -> v1 at least -1 (written with sign weight 100)
                     [1, 2, 5, 3, 100., 1, 1, 0, 0, 0, 0],    # s1 -> a fiber outside the graph
                     [2, 0, 1, 9, 1., 1, 1, 0, 0, 0, 0]], float)  # s2: not in the largest component
    rows.tofile(tmp_path / 'cross.bin')
    (tmp_path / 'cross.bin.json').write_text(json.dumps(dict(scaffold=['s0', 's1', 's2'], volume=['v0', 'v1', 'gone'])))
    reference = scaffold_reference_settings(dict(scaffold_reference=dict(constraints=str(tmp_path / 'cross.bin'), windings=str(tmp_path / 'windings.json'))))
    arcs, report = scaffold_reference_arcs(reference, ['v1', 'v0'], dict(perpendicular=1., parallel=.1, sign=4.))
    assert report['scaffold_fibers'] == 2 and report['used'] == 2 and report['outside_graph'] == 1
    # The extra node is index 2; v0 is node 1 and v1 node 0. Targets are the scaffold winding plus the stated step.
    assert list(arcs['a']) == [2, 2] and list(arcs['b']) == [1, 0]
    assert list(arcs['target']) == [5 + 2, 7 - 1] and list(arcs['side']) == [0, 1]
    assert list(arcs['weight']) == [.5, 50. * 4 / 100]
    assert report['nodes'] == 1 and report['piece'] == [0, 0, -1]
    # Own weights for the scaffold's rows: sign 30 instead of the stage's 4; perpendicular keeps the stage's.
    own = scaffold_reference_settings(dict(scaffold_reference=dict(constraints=str(tmp_path / 'cross.bin'), windings=str(tmp_path / 'windings.json'), weights=dict(sign=30.))))
    arcs, _ = scaffold_reference_arcs(own, ['v1', 'v0'], dict(perpendicular=1., parallel=.1, sign=4.))
    assert list(arcs['weight']) == [.5, 50. * 30 / 100]
    with pytest.raises(ValueError, match='Unknown scaffold_reference weights'):
        scaffold_reference_settings(dict(scaffold_reference=dict(constraints='a', windings='b', weights=dict(manual=1.))))
    # Floating: every fiber of the largest component its own node, or the pieces a grouping names (largest first).
    floating = scaffold_reference_settings(dict(scaffold_reference=dict(constraints=str(tmp_path / 'cross.bin'), windings=str(tmp_path / 'windings.json'), pieces='fibers')))
    arcs, report = scaffold_reference_arcs(floating, ['v1', 'v0'], dict(perpendicular=1., parallel=.1, sign=4.))
    assert report['nodes'] == 2 and list(arcs['a']) == [2, 3] and list(arcs['target']) == [5 + 2, 7 - 1]
    (tmp_path / 'windings.json').write_text(json.dumps(dict(ids=['s0', 's1', 's2'], selected_winding=[5, 7, 40], component=[0, 0, 0])))
    (tmp_path / 'pieces.json').write_text(json.dumps(dict(ids=['s0', 's1', 's2'], component=[3, 8, 8])))
    grouped = scaffold_reference_settings(dict(scaffold_reference=dict(constraints=str(tmp_path / 'cross.bin'), windings=str(tmp_path / 'windings.json'), pieces=str(tmp_path / 'pieces.json'))))
    arcs, report = scaffold_reference_arcs(grouped, ['v1', 'v0'], dict(perpendicular=1., parallel=.1, sign=4.))
    assert report['piece'] == [1, 0, 0] and list(arcs['a']) == [3, 2, 2] and list(arcs['b']) == [1, 0, 1]
    with pytest.raises(ValueError, match='use one'):
        scaffold_reference_settings(dict(scaffold_reference=dict(constraints='a', windings='b'), fixed_object=dict(windings='c')))


def test_a_distance_override_replaces_every_measured_distance(tmp_path):
    # Rows it names take its distance (NaN: none, a classifier's "farther"); rows it does not name keep none.
    from types import SimpleNamespace
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import constraint_distances
    graph = SimpleNamespace(distance=np.array([0.4, 1.2, 2.6, 3.1]))
    assert constraint_distances({}, graph) is graph.distance
    np.savez(tmp_path / 'o.npz', row=np.array([0, 2]), distance=np.array([1.5, np.nan]))
    counts = {}
    got = constraint_distances(dict(distance_override=str(tmp_path / 'o.npz')), graph, counts)
    assert got[0] == 1.5 and np.isnan(got[1]) and np.isnan(got[2]) and np.isnan(got[3])
    assert counts['distance_override'] == dict(rows=2, with_distance=1, farther=0)
    # "Farther" rows come from the override's farther column only; a predicted class is never read as one.
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import override_columns
    np.savez(tmp_path / 'p.npz', row=np.array([0, 2]), distance=np.array([0.5, 2.0]), predicted=np.array([0, 2]))
    distance, farther = override_columns(dict(distance_override=str(tmp_path / 'p.npz')), graph)
    assert not farther.any() and distance[2] == 2.0
    np.savez(tmp_path / 'f.npz', row=np.array([0, 2]), distance=np.array([0.5, np.nan]), farther=np.array([False, True]))
    distance, farther = override_columns(dict(distance_override=str(tmp_path / 'f.npz')), graph)
    assert farther.tolist() == [False, False, True, False]
    assert distance[2] == 2.6 and distance[0] == 0.5 and np.isnan(distance[1])  # farther keeps the measured one
    np.savez(tmp_path / 'bad.npz', row=np.array([1]), distance=np.array([-1.0]))
    with pytest.raises(ValueError, match='NaN or finite'):
        constraint_distances(dict(distance_override=str(tmp_path / 'bad.npz')), graph)


def test_at_least_bounds_read_the_overrides_floor_column(tmp_path):
    # With at_least_bounds, the override's at_least column per graph row (NaN: none); a row with a floor has no distance.
    from types import SimpleNamespace
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import override_at_least
    graph = SimpleNamespace(distance=np.array([0.4, 1.2, 2.6, 3.1]))
    np.savez(tmp_path / 'o.npz', row=np.array([0, 2, 3]), distance=np.array([0.5, np.nan, np.nan]), at_least=np.array([np.nan, 4.5, np.nan]))
    assert override_at_least(dict(distance_override=str(tmp_path / 'o.npz')), graph) is None
    counts = {}
    got = override_at_least(dict(distance_override=str(tmp_path / 'o.npz'), at_least_bounds=True), graph, counts)
    assert np.isnan(got[[0, 1, 3]]).all() and got[2] == 4.5 and counts['distance_override']['at_least'] == 1
    np.savez(tmp_path / 'bad.npz', row=np.array([0]), distance=np.array([0.5]), at_least=np.array([4.5]))
    with pytest.raises(ValueError, match='states no distance'):
        override_at_least(dict(distance_override=str(tmp_path / 'bad.npz'), at_least_bounds=True), graph)
    np.savez(tmp_path / 'none.npz', row=np.array([0]), distance=np.array([0.5]))
    with pytest.raises(ValueError, match='no at_least column'):
        override_at_least(dict(distance_override=str(tmp_path / 'none.npz'), at_least_bounds=True), graph)


def test_angle_band_drops_the_band_and_keeps_rows_without_angle():
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_stages import _angle_band

    class Graph:
        ids = np.array(['a', 'b'])
        event_ids = np.arange(5)
        angle = np.array([10., 30., 45., np.nan, 60.])

        def subset(self, fibers, events):
            self.kept = events
            return self

    assert _angle_band({}, Graph()).kept.tolist() == [True, True, False, True, True]
    assert _angle_band({'angle_band': [20, 50]}, Graph()).kept.tolist() == [True, False, False, True, True]
    graph = Graph()
    assert _angle_band({'angle_band': None}, graph) is graph and not hasattr(graph, 'kept')
