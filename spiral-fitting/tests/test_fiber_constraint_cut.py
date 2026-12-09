"""The constraint cut (fiber_constraint_cut) on small synthetic graphs: a
bridge crossing above the threshold splits an island off the largest
component, one below does not, a satisfied parallel crossing keeps a pair
together; with nothing cut the solve's components come back; crossings
between solve components never merge them; connectivity the crossings do not
explain is kept joined and counted, while a cut inside it still splits. Then what the cut does to the largest component's gauge
and outlier backstop, and the checkpoint identity a resume compares."""
from types import SimpleNamespace

import numpy as np
import pytest


def cut(component, edges, cut_turns):
    """cut_components over ``edges`` = [(a, b, violation), ...]: (labels, log line)."""
    from fiber_constraint_cut import cut_components
    a, b, violation = (np.array(column) for column in zip(*edges)) if edges else (
        np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    return cut_components(np.asarray(component), a, b, violation, cut_turns)


# Fibers 0-3 a chain, 4-5 an island tied to it by one crossing 3-4; fiber 6
# a component of its own in the solve.
SOLVE = [7, 7, 7, 7, 7, 7, 9]
CHAIN = [(0, 1, 0.0), (1, 2, 0.5), (2, 3, 1.0), (4, 5, 0.0)]


@pytest.mark.parametrize('bridge, splits', [(5.0, True), (4.0, False), (3.5, False)])
def test_a_bridge_violated_above_the_threshold_splits_the_island_off(bridge, splits):
    component, line = cut(SOLVE, CHAIN + [(3, 4, bridge)], 4.0)
    if splits:
        np.testing.assert_array_equal(component, [0, 0, 0, 0, 1, 1, 2])
        assert 'cut 1 above 4 turns; components 2 -> 3, largest 6 -> 4 fibers, ' \
            '2 left the largest' in line
    else:
        np.testing.assert_array_equal(component, [0, 0, 0, 0, 0, 0, 1])
        assert 'cut 0 above 4 turns; components 2 -> 2, largest 6 -> 6 fibers, ' \
            '0 left the largest' in line
    assert f'> 4: {int(bridge > 4)}, ' in line
    assert 'kept joined' not in line and 'dropped' not in line


def test_a_pair_stays_joined_while_one_of_its_crossings_holds():
    component, line = cut(SOLVE, CHAIN + [(3, 4, 9.0), (4, 3, 0.2)], 4.0)
    assert 'cut 1 above' in line
    np.testing.assert_array_equal(component, [0, 0, 0, 0, 0, 0, 1])


def test_nothing_cut_reproduces_the_solve_components():
    from fiber_constraint_cut import cut_enabled, partition_sha256
    assert not any(cut_enabled(value) for value in (None, 0, 0.0, -1))
    assert cut_enabled(4.0)
    component, line = cut(SOLVE, CHAIN + [(3, 4, 30.0)], 1e9)
    assert 'cut 0 above' in line
    assert partition_sha256(component) == partition_sha256(SOLVE)


def test_crossings_between_solve_components_are_dropped_not_merged():
    component, line = cut(SOLVE, CHAIN + [(3, 4, 0.0), (5, 6, 0.0)], 4.0)
    assert ', dropped 1 joining two solve components;' in line
    np.testing.assert_array_equal(component, [0, 0, 0, 0, 0, 0, 1])


def test_connectivity_the_crossings_do_not_explain_is_kept_joined():
    # The solve's component 7 reads as two pieces, 0-3 and 4-5: something not
    # in the store (a scaffold reference, a fixed group) joined them.
    for cut_turns in (1e9, 4.0):
        component, line = cut(SOLVE, CHAIN, cut_turns)
        np.testing.assert_array_equal(component, [0, 0, 0, 0, 0, 0, 1])
        assert line.endswith('0 left the largest; 1 pieces (2 fibers) the read crossings '
                             'leave apart kept joined')


def test_a_cut_inside_a_joined_piece_still_splits_it():
    # Piece 4-5-6-7 (joined to the main piece only by unread links) loses
    # fiber 7 to a cut crossing; the rest of it stays attached.
    solve = [1] * 8 + [2]
    edges = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (4, 5, 0), (5, 6, 0), (6, 7, 9.0)]
    component, line = cut(solve, edges, 4.0)
    np.testing.assert_array_equal(component, [0, 0, 0, 0, 0, 0, 0, 1, 2])
    assert '1 left the largest' in line
    # A cut inside the main piece: its larger part keeps the joined piece.
    edges = [(0, 1, 0), (1, 2, 0), (2, 3, 9.0), (4, 5, 0)]
    component, _ = cut([1] * 6, edges, 4.0)
    np.testing.assert_array_equal(component, [0, 0, 0, 1, 0, 0])


def test_the_partition_digest_ignores_label_values():
    from fiber_constraint_cut import canonical_labels, partition_sha256
    np.testing.assert_array_equal(canonical_labels([5, 5, 2, 9, 2]), [0, 0, 1, 2, 1])
    assert partition_sha256([5, 5, 2, 9, 2]) == partition_sha256([0, 0, 3, 1, 3])
    assert partition_sha256([5, 5, 2, 9, 2]) != partition_sha256([5, 5, 2, 2, 2])


def test_the_violation_is_the_solve_step_against_the_crossing_target():
    from fiber_constraint_cut import violation
    np.testing.assert_allclose(
        violation([0, 3, -2], np.array([0, 1]), np.array([1, 2]), [2.25, -9.5]), [0.75, 4.5])


def gauge_solve(fiber_cc, w_min, w_max):
    fiber_cc = np.asarray(fiber_cc, dtype=np.int64)
    return SimpleNamespace(c=0.0, fiber_cc=fiber_cc, largest_cc=0,
                           w_min=np.asarray(w_min, float), w_max=np.asarray(w_max, float))


def test_a_cut_island_no_longer_sets_the_gauge_and_the_backstop_drops_nothing():
    """An island whose labels sit five windings below the rest is tied to the
    largest component by one badly violated crossing. Uncut, it sets n_low
    (the backstop's margin does not reach it); cut, it is a component of its
    own and the gauge rests on the correctly labelled fibers."""
    from config import Config
    from fiber_cc_loss import largest_cc_gauge
    config = Config({'fiber_largest_cc_min_percentile': 20.0}).as_dict()
    labels_low = [10, 10, 11, 12, 13, 13, 5, 5]
    labels_high = [20, 20, 21, 22, 23, 23, 6, 6]
    solve = [0] * 8
    edges = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (6, 7, 0), (5, 6, 5.0)]
    for cut_turns, n_low in ((1e9, 5), (4.0, 10)):
        component = cut(solve, edges, cut_turns)[0]
        gauge = largest_cc_gauge(gauge_solve(component, labels_low, labels_high), config)
        assert gauge['n_low'] == n_low and not gauge['dropped'].any()
    # A fiber whose labels are wrong far beyond the margin, with no crossing
    # violated enough to cut it off, is still dropped by the backstop.
    config = Config({'fiber_largest_cc_min_percentile': 20.0,
                     'fiber_outlier_margin_turns': 1.0}).as_dict()
    gauge = largest_cc_gauge(gauge_solve(cut(solve, edges, 1e9)[0],
                                         labels_low, labels_high), config)
    assert gauge['dropped'].tolist() == [False] * 6 + [True, True] and gauge['n_low'] == 10


def test_a_resume_compares_the_cut_threshold_and_components():
    from fit_spiral import winding_solve_identity
    base = dict(run_uuid='run', fiber_store_position={'commit_sequence': 1},
                run_store_position={'commit_sequence': 2})
    assert winding_solve_identity(SimpleNamespace(**base, constraint_cut=None)) == base
    identities = [winding_solve_identity(SimpleNamespace(**base, constraint_cut={
        'identity': {'turns': turns, 'components_sha256': digest}}))
        for turns, digest in ((4.0, 'a'), (4.0, 'b'), (3.0, 'a'), (4.0, 'a'))]
    assert identities[0]['constraint_cut'] == {'turns': 4.0, 'components_sha256': 'a'}
    assert identities[0] != identities[1] and identities[0] != identities[2]
    assert identities[0] == identities[3] and identities[0] != base


def test_the_setting_is_registered_as_a_new_fit_input():
    from config import Config, _PREPARED_INPUT_FIELDS, config_descriptions
    assert Config().fiber_constraint_cut_turns == 4.0
    assert Config({'fiber_constraint_cut_turns': None}).fiber_constraint_cut_turns is None
    assert 'fiber_constraint_cut_turns' in _PREPARED_INPUT_FIELDS
    assert 'fiber_constraint_cut_turns' in config_descriptions()
    with pytest.raises(ValueError):
        Config({'fiber_constraint_cut_turns': -1.0})


def reference_cut_components(solve_component, a, b, violation, cut_turns):
    """cut_components as it was before ComponentCut (all crossings at once)."""
    from fiber_constraint_cut import CUT_HISTOGRAM_TURNS, _components, _first_per_group, \
        canonical_labels
    solve = canonical_labels(solve_component)
    count = len(solve)
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    violation = np.asarray(violation, dtype=np.float64)
    inside = solve[a] == solve[b]
    cut = inside & (violation > float(cut_turns))
    uncut = _components(count, a[inside], b[inside])
    component = kept = _components(count, a[inside & ~cut], b[inside & ~cut])
    joined_pieces = joined_fibers = 0
    if count:
        pairs, sizes = np.unique(np.stack([uncut, kept], 1), axis=0, return_counts=True)
        anchor = _first_per_group(pairs[:, 0], sizes, pairs[:, 1])
        piece_solve = np.zeros(len(anchor), dtype=np.int64)
        piece_solve[uncut] = solve
        piece_size = np.bincount(uncut)
        main_piece = _first_per_group(piece_solve, piece_size, np.arange(len(anchor)))
        joins = _components(int(kept.max()) + 1, anchor, anchor[main_piece[piece_solve]])
        component = canonical_labels(joins[kept])
        joined_pieces = len(anchor) - len(main_piece)
        joined_fibers = count - int(piece_size[main_piece].sum())
    solve_sizes = np.bincount(solve, minlength=1)
    sizes = np.bincount(component, minlength=1)
    left = int(((solve == solve_sizes.argmax()) & (component != sizes.argmax())).sum())
    between = int((~inside).sum())
    histogram = ', '.join(f'> {bound:g}: {int((inside & (violation > bound)).sum()):,}'
                          for bound in CUT_HISTOGRAM_TURNS)
    return component, (
        f'fiber constraints: violation |W_b - W_a - t| {histogram} turns; '
        f'cut {int(cut.sum()):,} above {float(cut_turns):g} turns'
        + (f', dropped {between:,} joining two solve components' if between else '')
        + f'; components {len(np.unique(solve)):,} -> {len(np.unique(component)):,}, '
        f'largest {int(solve_sizes.max()):,} -> {int(sizes.max()):,} fibers, '
        f'{left:,} left the largest'
        + (f'; {joined_pieces:,} pieces ({joined_fibers:,} fibers) the read crossings leave '
           'apart kept joined' if joined_pieces else ''))


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('batch', [1, 7, 1 << 24])
def test_crossings_cut_batch_by_batch_match_the_whole_graph_cut(seed, batch, monkeypatch):
    """ComponentCut fed the crossings in pieces (shuffled, split at random,
    merged every ``batch`` crossings) gives the components and log line of the
    cut over all of them at once."""
    import fiber_constraint_cut
    monkeypatch.setattr(fiber_constraint_cut, 'MERGE_BATCH', batch)
    rng = np.random.default_rng(seed)
    fibers = 300
    solve = rng.integers(0, 4, fibers) * (rng.random(fibers) < 0.9)
    count = 900
    a, b = rng.integers(0, fibers, count), rng.integers(0, fibers, count)
    violation = np.abs(rng.normal(0, 2.5, count))
    for cut_turns in (1.5, 4.0):
        expected, expected_line = reference_cut_components(solve, a, b, violation, cut_turns)
        cut = fiber_constraint_cut.ComponentCut(solve, cut_turns)
        order = rng.permutation(count)
        for part in np.split(order, np.sort(rng.integers(0, count, 5))):
            cut.add(a[part], b[part], violation[part])
        component, line = cut.finish()
        np.testing.assert_array_equal(component, expected)
        assert line == expected_line


def winding_fixture(seed, handedness):
    """Fibers wound around a straight axis and measured crossings between them
    (and a node outside the run), as the store gives them."""
    from vc_object_store import pack_winding_geometry
    rng = np.random.default_rng(seed)
    axis = np.array([[0.0, 0.0, -80.0], [0.0, 0.0, 80.0]])
    curves = []
    for i in range(23):
        radius, z = 8.0 + 0.7 * i, rng.uniform(-30, 30)
        theta = np.linspace(rng.uniform(-4, 0), rng.uniform(1, 9), int(rng.integers(3, 60)))
        curves.append(np.column_stack((radius * np.cos(theta), radius * np.sin(theta),
                                       z + rng.normal(0, 0.3, len(theta)))))
    offsets = np.r_[0, np.cumsum([len(c) for c in curves])].astype(np.int64)
    xyz = np.concatenate(curves)
    packed = pack_winding_geometry(offsets, xyz, axis, -np.pi / 2, handedness)
    fibers = len(curves)
    family = rng.integers(0, 2, fibers).astype(np.int64)
    signs = rng.choice([-1, 1], fibers).astype(np.int64)
    graph_index = np.r_[rng.permutation(fibers), -1].astype(np.int64)
    n = 3000
    endpoints = rng.integers(0, fibers + 1, size=(n, 2)).astype(np.int64)
    catalog = graph_index[endpoints]
    lengths = np.r_[np.asarray(packed['arc'])[offsets[1:] - 1], 1.0]
    arcs = (rng.random((n, 2)) * lengths[np.where(catalog < 0, fibers, catalog)]).astype(
        np.float32).astype(np.float64)
    arcs = np.minimum(arcs, lengths[np.where(catalog < 0, fibers, catalog)])
    unit = lambda v: v / np.linalg.norm(v, axis=1)[:, None]  # noqa: E731
    parallel = (family[np.maximum(catalog[:, 0], 0)] == family[np.maximum(catalog[:, 1], 0)])
    parallel ^= rng.random(n) < 0.05
    events = dict(
        endpoints=endpoints, arcs=arcs,
        distance=rng.integers(1, 81, n) / 16.0, parallel=parallel.astype(np.uint8),
        normal_a=unit(rng.normal(size=(n, 3))), normal_b=unit(rng.normal(size=(n, 3))),
        connector=rng.normal(size=(n, 3)),
        valid_a=(rng.random(n) > 0.03).astype(np.uint8),
        valid_b=(rng.random(n) > 0.03).astype(np.uint8),
        valid_connector=(rng.random(n) > 0.03).astype(np.uint8))
    return axis, offsets, xyz, packed, family, signs, graph_index, events


SETTINGS = dict(weight_parallel=0.1, weight_perpendicular=1.0, normal_dot_weight_power=2.0,
                winding_distance_damped=True)


@pytest.mark.parametrize('handedness', [1, -1])
@pytest.mark.parametrize('chunk', [1, 5, 64])
def test_streamed_crossings_match_the_whole_geometry_builder(handedness, chunk):
    """The crossings rebuilt chunk by chunk (measure_events over slices of the
    measurements, StreamedCrossings over chunks of fibers) are the builder's
    over all of them at once: the same pairs and bit-identical targets."""
    import fiber_constraint_cut as fcc
    if not fcc.streaming_available():
        pytest.skip('vc_object_store without the winding builder\'s split form')
    from vc_object_store import PackedWindingGeometry, pack_winding_geometry
    from fiber_solve_inputs import SEAM_ANGLE
    axis, offsets, xyz, packed, family, signs, graph_index, events = winding_fixture(
        chunk, handedness)
    whole = PackedWindingGeometry(offsets, packed['arc'], xyz, packed['turns'], axis,
                                  SEAM_ANGLE, handedness)
    flag = lambda name: events[name].view(bool)  # noqa: E731
    built = whole.prepare_winding_graph(
        np.ascontiguousarray(events['endpoints'][:, 0]),
        np.ascontiguousarray(events['endpoints'][:, 1]), graph_index, family, signs,
        np.ascontiguousarray(events['arcs'][:, 0]), np.ascontiguousarray(events['arcs'][:, 1]),
        events['distance'], flag('parallel'), events['normal_a'], events['normal_b'],
        events['connector'], flag('valid_a'), flag('valid_b'), flag('valid_connector'),
        parallel_weight=0.1, perpendicular_weight=1.0, dot_weight_power=2.0,
        damp_by_winding_distance=True, event_targets=True, workers=2)
    expected = sorted(zip(np.asarray(built['event_a']).tolist(),
                          np.asarray(built['event_b']).tolist(),
                          np.asarray(built['event_target']).tolist()))
    assert len(expected) > 1000
    parts, read, used = [], 0, 0
    for rows in np.array_split(np.arange(len(events['distance'])), 3):
        part, r, u = fcc.measure_events({k: v[rows] for k, v in events.items()}, graph_index,
                                        family, signs, SETTINGS)
        parts.append(part)
        read, used = read + r, used + u
    assert (read, used) == (int(built['read']), int(built['used']))
    fibers = len(offsets) - 1
    crossings = fcc.StreamedCrossings(parts, fibers, axis, handedness, chunk, read, used)
    got = []
    for begin in range(0, fibers, chunk):
        end = min(begin + chunk, fibers)
        local = offsets[begin:end + 1] - offsets[begin]
        part_xyz = np.ascontiguousarray(xyz[offsets[begin]:offsets[end]])
        columns = pack_winding_geometry(local, part_xyz, axis, SEAM_ANGLE, handedness,
                                        first_owner=begin)
        a, b, t = crossings.add_chunk(begin, local, part_xyz, np.asarray(columns['arc']),
                                      np.asarray(columns['turns']))
        got += zip(a.tolist(), b.tolist(), t.tolist())
    crossings.finish()
    assert sorted(got) == expected
    with pytest.raises(ValueError, match='out of order'):
        crossings.add_chunk(0, local, part_xyz, np.asarray(columns['arc']),
                            np.asarray(columns['turns']))
