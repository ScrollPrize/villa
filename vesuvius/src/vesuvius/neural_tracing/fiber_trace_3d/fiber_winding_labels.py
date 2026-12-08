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
predicts for.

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
    out = _ordered(events, i_inner, dict(head=head, label=label, separation=separation))
    out = {key: value[keep] for key, value in out.items()}
    out.update(solve_run=np.array(run), classes=np.array(classes), heads=np.array(HEADS[kind]))
    return out, fiber_geometry(events['paths'], np.union1d(out['inner'], out['outer']))


def sign_ordered_crossings(config, root, workers=32):
    """Every perpendicular crossing a winding solve on the config's sign-solved ``database`` would use (with its
    crossing filter), inner fiber first by the sign solve, unlabelled; and the packed geometry of their fibers."""
    from . import fiber_wgraph_geometry as adapter
    from .fiber_crossing_eval import crossing_events
    from .fiber_uv_layout import signed_order
    config = _resolved(config, root)
    settings = adapter.winding_settings(config)
    events = crossing_events(config, settings, distance_cut=None, workers=workers,
                             crossing_filter=bool(settings['crossing_filter']), parallel=False)
    graph, row = events['graph'], events['row']
    at = lambda names: _positions(events['ids'], names)
    at_i, at_j = at(graph.ids[graph.i[row]]), at(graph.ids[graph.j[row]])
    inward = []
    for normal, valid, fiber in ((graph.normal_a, graph.valid_a, at_i), (graph.normal_b, graph.valid_b, at_j)):
        n = np.asarray(normal)[row].astype(np.float64)
        n[~np.asarray(valid)[row]] = np.nan
        inward.append(n * events['sign'][fiber, None])
    order = np.asarray(signed_order(np.asarray(graph.connector)[row], *inward, config.get('sign_cosine_min', .1)))
    if (order == 0).any():
        raise ValueError(f'{int((order == 0).sum())} used perpendicular crossings have no sign order')
    i_inner = order > 0
    family_inner = np.where(i_inner, events['family'][at_i], events['family'][at_j])
    out = _ordered(events, i_inner, dict(head=np.where(family_inner == 0, 'hv', 'vh')))
    out.update(classes=np.array(CLASSES['perpendicular']), heads=np.array(HEADS['perpendicular']))
    return out, fiber_geometry(events['paths'], np.union1d(out['inner'], out['outer']))


def _positions(ids, names):
    order = np.argsort(ids, kind='stable')
    at = np.searchsorted(ids, names, sorter=order)
    if (at >= len(ids)).any() or not np.array_equal(ids[order[at]], names):
        raise ValueError('A crossing names a fiber outside the solve')
    return order[at]


def _ordered(events, i_inner, columns):
    """Per crossing of ``events`` (row order i, j) with ``i_inner``: row, fibers, arcs and anchors inner first,
    the measured separation, and ``columns``."""
    graph, row = events['graph'], events['row']
    fiber_i, fiber_j = graph.ids[graph.i[row]], graph.ids[graph.j[row]]
    arc_i, arc_j = np.asarray(graph.arc_a)[row], np.asarray(graph.arc_b)[row]
    anchors = events['anchors']
    pick = lambda first, second: np.where(i_inner.reshape((-1,) + (1,) * (np.ndim(first) - 1)), first, second)
    return dict(row=row, **columns, inner=pick(fiber_i, fiber_j), outer=pick(fiber_j, fiber_i),
                arc_inner=pick(arc_i, arc_j), arc_outer=pick(arc_j, arc_i),
                anchor_inner=pick(anchors[:, 0], anchors[:, 1]), anchor_outer=pick(anchors[:, 1], anchors[:, 0]),
                measured_separation=np.abs(events['distance']))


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
    parser.add_argument('--config', required=True, help="the solve's stage config (.vcobj.work/config.json)")
    parser.add_argument('--root', required=True, help="directory the config's relative paths resolve against")
    parser.add_argument('--kind', choices=tuple(CLASSES), default='perpendicular')
    parser.add_argument('--order', choices=('winding', 'sign'), default='winding',
                        help="winding: labels from the config's winding solve; sign: unlabelled, ordered by the sign solve")
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    if args.order == 'sign':
        if args.kind != 'perpendicular':
            raise SystemExit('--order sign orders perpendicular crossings only')
        crossings, fibers = sign_ordered_crossings(config, args.root, workers=args.workers)
        np.savez(args.out, **crossings)
        np.savez(str(Path(args.out).with_suffix('')) + '.fibers.npz', **fibers)
        print(json.dumps(dict(crossings=int(len(crossings['row'])),
                              per_head={h: int((crossings['head'] == h).sum()) for h in HEADS['perpendicular']})))
        return
    labels, fibers = winding_labels(config, args.root, args.kind, workers=args.workers)
    np.savez(args.out, **labels)
    np.savez(str(Path(args.out).with_suffix('')) + '.fibers.npz', **fibers)
    report = {head: {name: int(((labels['head'] == head) & (labels['label'] == k)).sum())
                     for k, name in enumerate(CLASSES[args.kind])} for head in HEADS[args.kind]}
    print(json.dumps(dict(crossings=int(len(labels['row'])), per_head=report)))


if __name__ == '__main__':
    main()
