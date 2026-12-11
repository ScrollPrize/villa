"""Training labels for the winding classifier: every perpendicular crossing a
winding solve used, with the separation that solve realized there.

The label is the solve's result only, never the crossing's own measurement:
the step the solve put between the two fibers at the crossing is
``w_j - w_i - transport`` (``fiber_crossing_eval.crossing_events``). Oriented
from the H fiber, a step ``s`` places the V fiber ``s + 0.5`` turns outside the
H fiber (the solve's perpendicular offset of half a turn), so

* the inner fiber is the H fiber when ``s >= 0``, else the V fiber;
* the separation is ``|s + 0.5|`` turns: 0.5 direct neighbours (class 0), 1.5
  one sheet over (class 1), 2.5 and more farther (class 2).

The head is named by the inner fiber's family: ``hv`` (H inside V) or ``vh``.

With ``kind='parallel'`` the labels are the parallel constraints instead (two
fibers of one family): the step ``s = w_j - w_i - transport`` is the winding
difference itself (no offset), the separation ``|s|``: 0 same winding (class
0), 1 one over (class 1), 2 and more farther (class 2). The inner fiber is the
one with the lower winding (i when they are equal); the head is the family,
``h`` or ``v``.

Only constraints between two fibers of the solve's largest component count.

With ``order='sign'`` (``sign_ordered_crossings``) there is no winding solve:
every perpendicular crossing a winding solve on the sign-solved store would use,
with no label, ordered by the sign solve alone - the inner fiber is the one the
signed normals put inside (``fiber_signed_order`` of the connector and the two
inward normals: +1 puts the row's fiber i inside). The crossings a classifier
predicts for. With ``kind='parallel'`` they are the parallel constraints, in the
same signed order; a pair the signs do not order (the solve uses it only as
"same winding") has fiber i first, as the labels of two fibers on one winding do.

With ``--scaffold-crossings`` (``scaffold_sign_ordered_crossings``) the crossings are a scaffold
solve's instead, read from its ``crossings_output``: the perpendicular crossings with a measured
separation that pass its crossing filter, ordered by the scaffold's signed normals. ``row`` is the
crossing's event index and ``crossing`` its identity. ``--scaffold-override`` turns a classifier's
result for them into the scaffold solve's ``constraints.distance_override``.

Alongside, ``<out>.fibers.npz`` holds the geometry of every fiber a crossing
names, packed: ``ids`` (sorted), ``offset`` (n + 1 point offsets), ``xyz``
(float32, level-0 voxels) and ``arc`` (float32 arc length per point, the
coordinate of ``arc_inner`` / ``arc_outer``).

Run with the solve's own stage config (its ``.vcobj.work/config.json``), whose
relative paths resolve against ``root`` (the worktree the solve ran in); with
``--order sign`` any winding-stage config whose ``database`` is the sign-solved
store::

    python -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels \\
        --config <solve>.vcobj.work/config.json --root <worktree> --out labels.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

PERPENDICULAR_OFFSET = 0.5
CLASSES = dict(perpendicular=('direct', 'one_over', 'farther'), parallel=('same', 'one_over', 'farther'))
HEADS = dict(perpendicular=('hv', 'vh'), parallel=('h', 'v'))


def _resolved(config, root):
    out = dict(config)
    for key in ('database', 'base_database', 'result_store', 'umbilicus'):
        if out.get(key) and not Path(out[key]).is_absolute():
            out[key] = str(Path(root) / out[key])
    return out


def winding_labels(config, root, kind='perpendicular', workers=32):
    from . import fiber_wgraph_geometry as adapter
    from .fiber_crossing_eval import crossing_events
    from .fiber_wgraph_stages import _fiber_columns, _selected_run
    config = _resolved(config, root)
    if float(config.get('perpendicular_offset', PERPENDICULAR_OFFSET)) != PERPENDICULAR_OFFSET:
        raise ValueError('Labels assume the default perpendicular offset of half a turn')
    settings = adapter.winding_settings(config)
    events = crossing_events(config, settings, distance_cut=None, workers=workers,
                             crossing_filter=bool(settings['crossing_filter']), parallel=kind == 'parallel')
    graph = events['graph']
    store = config['result_store']
    run = _selected_run(store, 'winding', None)
    solved = _fiber_columns(store, run, None, required=('selected_winding', 'component'))
    fiber_i = graph.ids[graph.i[events['row']]]
    fiber_j = graph.ids[graph.j[events['row']]]
    at_i = np.searchsorted(solved['ids'], fiber_i)
    at_j = np.searchsorted(solved['ids'], fiber_j)
    if (at_i >= len(solved['ids'])).any() or (at_j >= len(solved['ids'])).any() \
            or not (np.array_equal(solved['ids'][at_i], fiber_i) and np.array_equal(solved['ids'][at_j], fiber_j)):
        raise ValueError('The solve has no result row for a fiber of its own crossings')
    component = np.asarray(solved['component'], np.int64)
    placed = np.asarray(solved['component_valid'], bool) & np.asarray(solved['selected_winding_valid'], bool)
    largest = np.bincount(component[placed]).argmax()
    main = placed & (component == largest)
    keep = main[at_i] & main[at_j]
    winding = np.asarray(solved['selected_winding'], np.int64)
    step = winding[at_j] - winding[at_i] - events['transport']
    family_of = dict(zip(events['ids'], events['family']))
    family_i = np.array([family_of[u] for u in fiber_i], np.int64)
    family_j = np.array([family_of[u] for u in fiber_j], np.int64)
    classes = CLASSES[kind]
    if kind == 'parallel':
        if (family_i != family_j).any():
            raise ValueError('A parallel constraint joins fibers of two families')
        separation = np.abs(step).astype(np.float64)
        label = np.minimum(np.abs(step), len(classes) - 1)
        i_inner = step >= 0
        head = np.where(family_i == 0, 'h', 'v')
    else:
        if (family_i == family_j).any():
            raise ValueError('A perpendicular crossing joins two fibers of one family')
        i_is_h = family_i == 0
        step_hv = np.where(i_is_h, step, -step)
        h_inner = step_hv >= 0
        separation = np.abs(step_hv + PERPENDICULAR_OFFSET)
        label = np.minimum(np.rint(separation - PERPENDICULAR_OFFSET).astype(np.int64), len(classes) - 1)
        # Inner first: i is inner when it is the H fiber and H is inside, or the V fiber and V is inside.
        i_inner = i_is_h == h_inner
        head = np.where(h_inner, 'hv', 'vh')
    out = _ordered(**_event_columns(events), i_inner=i_inner, columns=dict(head=head, label=label, separation=separation))
    out = {key: value[keep] for key, value in out.items()}
    out.update(solve_run=np.array(run), classes=np.array(classes), heads=np.array(HEADS[kind]))
    return out, fiber_geometry(events['paths'], np.union1d(out['inner'], out['outer']))


def sign_ordered_crossings(config, root, kind='perpendicular', workers=32):
    """Every perpendicular crossing (or parallel constraint) a winding solve on the config's sign-solved
    ``database`` would use (with its crossing filter), inner fiber first by the sign solve, unlabelled; and the
    packed geometry of their fibers."""
    from . import fiber_wgraph_geometry as adapter
    from .fiber_crossing_eval import crossing_events
    from .fiber_uv_layout import signed_order
    from .fiber_wgraph_stages import stage_progress
    config = _resolved(config, root)
    settings = adapter.winding_settings(config)
    with stage_progress('crossing_events'):
        # Chosen and ordered without lasagna: no measured distance enters a classifier's crossings.
        events = crossing_events(config, settings, distance_cut=None, workers=workers,
                                 crossing_filter=bool(settings['crossing_filter']), parallel=kind == 'parallel',
                                 measured=False)
    graph, row = events['graph'], events['row']
    print(json.dumps(dict(stage='crossing_events', crossings=int(len(row)))), flush=True)
    with stage_progress('sign_order'):
        at = lambda names: _positions(events['ids'], names)
        at_i, at_j = at(graph.ids[graph.i[row]]), at(graph.ids[graph.j[row]])
        inward = []
        for normal, valid, fiber in ((graph.normal_a, graph.valid_a, at_i), (graph.normal_b, graph.valid_b, at_j)):
            n = np.asarray(normal)[row].astype(np.float64)
            n[~np.asarray(valid)[row]] = np.nan
            inward.append(n * events['sign'][fiber, None])
        order = np.asarray(signed_order(np.asarray(graph.connector)[row], *inward, config.get('sign_cosine_min', .1)))
    if kind == 'perpendicular' and (order == 0).any():
        raise ValueError(f'{int((order == 0).sum())} used perpendicular crossings have no sign order')
    i_inner = order >= 0
    family_inner = np.where(i_inner, events['family'][at_i], events['family'][at_j])
    with stage_progress('ordered_columns'):
        out = _ordered(**_event_columns(events), i_inner=i_inner,
                       columns=dict(head=np.where(family_inner == 0, *HEADS[kind])), measured=False)
    out.update(classes=np.array(CLASSES[kind]), heads=np.array(HEADS[kind]))
    with stage_progress('fiber_geometry'):
        return out, fiber_geometry(events['paths'], np.union1d(out['inner'], out['outer']))


def scaffold_sign_ordered_crossings(path):
    """The perpendicular crossings of a scaffold solve's ``crossings_output`` that have a signed order and pass
    its crossing filter, inner fiber first by the scaffold's signed normals (the crossing's ``sign``: +1 puts
    fiber a inside); and the packed geometry of their fibers."""
    data = json.loads(Path(path).read_text())
    used = [c for c in data['crossings'] if not c['parallel'] and not c['filtered'] and c['sign']
            and c['family_a'] != c['family_b']]
    column = lambda key, dtype=None: np.array([c[key] for c in used], dtype)
    i_inner = column('sign') > 0
    fibers = column('a'), column('b')
    family_inner = np.where(i_inner, column('family_a'), column('family_b'))
    out = _ordered(row=column('event', np.int64), fibers=fibers, arcs=(column('arc_a', float), column('arc_b', float)),
                   anchors=np.stack([column('point_a', float), column('point_b', float)], axis=1).reshape(-1, 2, 3),
                   distance=None, i_inner=i_inner,
                   columns=dict(head=np.where(family_inner == 0, 'hv', 'vh'), crossing=column('crossing')), measured=False)
    out.update(classes=np.array(CLASSES['perpendicular']), heads=np.array(HEADS['perpendicular']))
    lines = {fiber['id']: fiber for fiber in data['fibers']}
    ids = np.union1d(out['inner'], out['outer'])
    geometry = [(np.asarray(lines[name]['points'], np.float32).reshape(-1, 3), np.asarray(lines[name]['arcs'], np.float32))
                for name in ids]
    points = [g[0] for g in geometry]
    return out, dict(ids=ids, offset=np.r_[0, np.cumsum([len(line) for line in points])].astype(np.int64),
                     xyz=np.concatenate(points) if points else np.zeros((0, 3), np.float32),
                     arc=np.concatenate([g[1] for g in geometry]) if points else np.zeros(0, np.float32))


def field_sign_ordered_crossings(store, scaffold_store, traced_fibers, traced_store):
    """The scaffold x traced crossings of a field crossing store (a scaffold solve's
    ``field_comparison.crossings_store``) that are perpendicular, have a signed order and pass the crossing
    filter, inner fiber first (``sign`` +1: the scaffold fiber inside); and the packed geometry of their fibers:
    the scaffold's lines from `scaffold_store`, the traced ones from `traced_fibers` (the ``.fibers.npz`` of the
    traced volume's sign-ordered crossings) and, for a traced fiber without crossings of its own there, from
    `traced_store` (the traced fibers' store)."""
    import uuid as uuidlib
    from vc_object_store import CollectionReader, read_field_crossing_columns
    c = read_field_crossing_columns(str(store))
    text = lambda column: np.array([str(uuidlib.UUID(bytes=bytes(row))) for row in column])
    use = ~c['parallel'].astype(bool) & ~c['filtered'].astype(bool) & (c['sign'] != 0) \
        & (c['scaffold_family'] != c['traced_family'])
    scaffold, traced = text(c['scaffold_fiber'][use]), text(c['traced_fiber'][use])
    with CollectionReader(str(scaffold_store)) as reader:
        lines = {entry['uuid']: np.frombuffer(entry['data'], entry['dtype']).reshape(entry['shape']).astype(np.float32)
                 for entry in reader.geometry_arrays(sorted(set(scaffold.tolist())), 'line_points', None)}
    inputs = c['inputs']
    i_inner = c['sign'][use] > 0
    out = _ordered(row=np.flatnonzero(use), fibers=(scaffold, traced),
                   arcs=(c['arc_scaffold'][use], c['arc_traced'][use]),
                   anchors=np.stack([c['point_scaffold'][use], c['point_traced'][use]], axis=1), distance=None,
                   i_inner=i_inner, columns=dict(head=np.where(np.where(i_inner, c['scaffold_family'][use],
                                                                         c['traced_family'][use]) == 0, 'hv', 'vh'),
                                                 crossing=text(c['crossing'][use])), measured=False)
    out.update(classes=np.array(CLASSES['perpendicular']), heads=np.array(HEADS['perpendicular']), inputs=np.array(inputs))
    ids = np.union1d(out['inner'], out['outer'])
    # The traced lines: each array of the .npz read once, the fibers found by one vectorized search.
    with np.load(traced_fibers) as volume:
        traced_ids, offset, xyz, arc = volume['ids'], volume['offset'], volume['xyz'], volume['arc']
    names = ids[~np.isin(ids, list(lines))]
    at = np.minimum(np.searchsorted(traced_ids, names), len(traced_ids) - 1)
    present = traced_ids[at] == names
    found = dict(zip(names[present].tolist(), at[present].tolist()))
    with CollectionReader(str(traced_store)) as reader:
        for entry in reader.geometry_arrays(names[~present].tolist(), 'line_points', None):
            lines[entry['uuid']] = np.frombuffer(entry['data'], entry['dtype']).reshape(entry['shape']).astype(np.float32)
    points, arcs = [], []
    for name in ids:
        if name in lines:
            line = lines[name]
            points.append(line); arcs.append(np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))].astype(np.float32))
            continue
        lo, hi = offset[found[name]], offset[found[name] + 1]
        points.append(xyz[lo:hi]); arcs.append(arc[lo:hi])
    return out, dict(ids=ids, offset=np.r_[0, np.cumsum([len(p) for p in points])].astype(np.int64),
                     xyz=np.concatenate(points), arc=np.concatenate(arcs))


def scaffold_distance_override(crossings, inferred):
    """A classifier's distances (``infer_crossings`` result, by ``row``) for scaffold crossings, as the scaffold
    solve's ``constraints.distance_override`` (or ``field_comparison.distance_override``): the crossings'
    identities and their distances in turns. A crossing without a distance is left out, so the solve keeps none
    for it; those classed "farther" are listed (``farther``): they keep their measured separation, floored at
    their class (two steps beyond the adjacent one)."""
    crossings, inferred = np.load(crossings), np.load(inferred)
    at = _positions(crossings['row'], inferred['row'])
    distance = np.asarray(inferred['distance'], float)
    stated = np.isfinite(distance)
    farther = np.asarray(inferred['predicted']) == 2
    names = crossings['crossing'][at]
    return dict(crossing=names[stated].tolist(), distance=distance[stated].tolist(), farther=names[farther].tolist())


def _positions(ids, names):
    order = np.argsort(ids, kind='stable')
    at = np.searchsorted(ids, names, sorter=order)
    if (at >= len(ids)).any() or not np.array_equal(ids[order[at]], names):
        raise ValueError('A crossing names a fiber outside the solve')
    return order[at]


def _event_columns(events):
    """What ``_ordered`` reads of ``crossing_events``' result (row order i, j)."""
    graph, row = events['graph'], events['row']
    return dict(row=row, fibers=(graph.ids[graph.i[row]], graph.ids[graph.j[row]]),
                arcs=(np.asarray(graph.arc_a)[row], np.asarray(graph.arc_b)[row]),
                anchors=events['anchors'], distance=events['distance'])


def _ordered(row, fibers, arcs, anchors, distance, i_inner, columns, measured=True):
    """Per crossing (fibers, arcs and the two anchors in the order i, j) with ``i_inner``: row, fibers, arcs and
    anchors inner first, the measured separation (with `measured`: a classifier's crossings state none), and
    ``columns``."""
    pick = lambda first, second: np.where(i_inner.reshape((-1,) + (1,) * (np.ndim(first) - 1)), first, second)
    return dict(row=row, **columns, inner=pick(*fibers), outer=pick(*fibers[::-1]),
                arc_inner=pick(*arcs), arc_outer=pick(*arcs[::-1]),
                anchor_inner=pick(anchors[:, 0], anchors[:, 1]), anchor_outer=pick(anchors[:, 1], anchors[:, 0]),
                **(dict(measured_separation=np.abs(distance)) if measured else {}))


def fiber_geometry(paths, ids):
    """The packed points and arc lengths of `ids` (sorted UUID strings)."""
    at = np.searchsorted(paths.ids, ids)
    if (at >= len(paths.ids)).any() or not np.array_equal(paths.ids[at], ids):
        raise ValueError('A labelled fiber has no geometry')
    first, last = paths.offset[at], paths.offset[at + 1]
    offset = np.r_[0, np.cumsum(last - first)]
    points = np.concatenate([np.arange(a, b) for a, b in zip(first, last)])
    return dict(ids=ids, offset=offset, xyz=np.asarray(paths.xyz[points], np.float32),
                arc=np.asarray(paths.keys['arc'][points], np.float32))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', help="the solve's stage config (.vcobj.work/config.json)")
    parser.add_argument('--root', help="directory the config's relative paths resolve against")
    parser.add_argument('--scaffold-crossings', help="a scaffold solve's crossings_output: its crossings instead")
    parser.add_argument('--field-crossings', nargs=4,
                        metavar=('CROSSINGS_STORE', 'SCAFFOLD_STORE', 'TRACED_FIBERS', 'TRACED_STORE'),
                        help="a field crossing store (field_comparison.crossings_store), the scaffold store for the "
                             "scaffold lines, the .fibers.npz of the traced sign-ordered crossings for the traced lines "
                             "and the traced fibers' store for the lines of traced fibers not in it")
    parser.add_argument('--scaffold-override', nargs=2, metavar=('CROSSINGS', 'INFERRED'),
                        help="write the scaffold solve's distance_override (JSON) from the --scaffold-crossings "
                             "result and a classifier's result for it (also for a field comparison's crossings)")
    parser.add_argument('--kind', choices=tuple(CLASSES), default='perpendicular')
    parser.add_argument('--order', choices=('winding', 'sign'), default='winding',
                        help="winding: labels from the config's winding solve; sign: unlabelled, ordered by the sign solve")
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args(argv)
    if args.scaffold_override:
        override = scaffold_distance_override(*args.scaffold_override)
        Path(args.out).write_text(json.dumps(override))
        print(json.dumps(dict(crossings=len(override['crossing']))))
        return
    if args.field_crossings:
        crossings, fibers = field_sign_ordered_crossings(*args.field_crossings)
        np.savez(args.out, **crossings)
        np.savez(str(Path(args.out).with_suffix('')) + '.fibers.npz', **fibers)
        print(json.dumps(dict(crossings=int(len(crossings['row'])),
                              per_head={h: int((crossings['head'] == h).sum()) for h in HEADS['perpendicular']})))
        return
    if not args.scaffold_crossings and not (args.config and args.root):
        raise SystemExit('--config and --root are required')
    config = None if args.scaffold_crossings else json.loads(Path(args.config).read_text())
    if args.scaffold_crossings or args.order == 'sign':
        if args.scaffold_crossings and args.kind != 'perpendicular':
            raise SystemExit('--scaffold-crossings are perpendicular crossings only')
        crossings, fibers = (scaffold_sign_ordered_crossings(args.scaffold_crossings)
                             if args.scaffold_crossings
                             else sign_ordered_crossings(config, args.root, args.kind, workers=args.workers))
        from .fiber_wgraph_stages import stage_progress
        with stage_progress('write'):
            np.savez(args.out, **crossings)
            np.savez(str(Path(args.out).with_suffix('')) + '.fibers.npz', **fibers)
        print(json.dumps(dict(crossings=int(len(crossings['row'])),
                              per_head={h: int((crossings['head'] == h).sum()) for h in HEADS[args.kind]})))
        return
    labels, fibers = winding_labels(config, args.root, args.kind, workers=args.workers)
    np.savez(args.out, **labels)
    np.savez(str(Path(args.out).with_suffix('')) + '.fibers.npz', **fibers)
    report = {head: {name: int(((labels['head'] == head) & (labels['label'] == k)).sum())
                     for k, name in enumerate(CLASSES[args.kind])} for head in HEADS[args.kind]}
    print(json.dumps(dict(crossings=int(len(labels['row'])), per_head=report)))


if __name__ == '__main__':
    main()
