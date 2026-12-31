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
with no label, chosen without the measured distances (they are only recorded,
``measured_separation``), ordered by the sign solve alone - the inner fiber is the one the
signed normals put inside (``fiber_signed_order`` of the connector and the two
inward normals: +1 puts the row's fiber i inside). The crossings a classifier
predicts for. With ``kind='parallel'`` they are the parallel constraints, in the
same signed order; a pair the signs do not order (the solve uses it only as
"same winding") has fiber i first, as the labels of two fibers on one winding do.

With ``--scaffold-crossings`` (``scaffold_sign_ordered_crossings``) the crossings are a scaffold
solve's instead, read from its ``crossings_output``: the perpendicular crossings that pass its
crossing filter, ordered by the scaffold's signed normals. ``--field-crossings``
(``field_sign_ordered_crossings``) reads a scaffold solve's scaffold x traced crossings the same way. ``row`` is the
crossing's event index and ``crossing`` its identity. ``--scaffold-override`` turns a classifier's
result for them into the scaffold solve's ``constraints.distance_override``.

``--winding-override`` (``winding_distance_override``) turns a classifier's result for the sign-ordered crossings
(perpendicular and parallel) into the winding solve's ``distance_override``.

The work is native (``vc_object_store.fiber_crossing_export`` on the winding
graph's events). The output is a directory (``write_crossings``, read with
``read_crossings``, memory-mapped): one ``.npy`` per column - ``row`` (graph
row), ``head`` (uint8, into ``meta.json`` ``heads``), ``label`` and
``separation`` (winding order only), ``inner`` / ``outer`` (positions in the
fiber table), ``arc_inner`` / ``arc_outer``, ``anchor_inner`` /
``anchor_outer`` (n x 3 level-0 XYZ), ``measured_separation`` - and in
``fibers/`` the geometry of every fiber a crossing names, packed: ``ids``
(sorted UUIDs), ``offset`` (n + 1 point offsets), ``xyz`` (float32, level-0
voxels) and ``arc`` (float32 arc length per point, the coordinate of
``arc_inner`` / ``arc_outer``); ``meta.json`` names the format, kind, order,
heads, classes and solve run.

Run with the solve's own stage config (its ``.vcobj.work/config.json``), whose
relative paths resolve against ``root`` (the worktree the solve ran in); with
``--order sign`` any winding-stage config whose ``database`` is the sign-solved
store::

    python -m vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels \\
        --config <solve>.vcobj.work/config.json --root <worktree> --out labels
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


FORMAT = 'winding-crossings/1'


def _export(config, root, kind, workers, by_winding):
    """The native crossing export of the config's events (see ``fiber_crossing_export``): inner first by the
    config's winding solve (``by_winding``) or by the sign solve; columns, fiber table, the solve run."""
    from vc_object_store import fiber_crossing_export
    from . import fiber_wgraph_geometry as adapter
    from .fiber_crossing_eval import crossing_events
    from .fiber_wgraph_stages import _fiber_columns, _selected_run, stage_progress
    config = _resolved(config, root)
    if float(config.get('perpendicular_offset', PERPENDICULAR_OFFSET)) != PERPENDICULAR_OFFSET:
        raise ValueError('Labels assume the default perpendicular offset of half a turn')
    if float(config.get('sign_cosine_min', .1)) != .1:
        raise ValueError('The winding graph orders crossings with a sign cosine minimum of 0.1')
    settings = adapter.winding_settings(config)
    with stage_progress('crossing_events'):
        # Chosen and ordered without lasagna: no measured distance enters a classifier's crossings.
        events = crossing_events(config, settings, distance_cut=None, workers=workers,
                                 crossing_filter=bool(settings['crossing_filter']), parallel=kind == 'parallel',
                                 measured=by_winding)
    ids, paths, run, solve = events['ids'], events['paths'], None, {}
    # Without the solve (a classifier's input) the measured distances choose nothing; they are only recorded.
    measured = np.ascontiguousarray(events['distance'] if by_winding else np.asarray(events['graph'].distance)[events['row']],
                                    np.float64)
    if by_winding:
        store = config['result_store']
        run = _selected_run(store, 'winding', None)
        solved = _fiber_columns(store, run, None, required=('selected_winding', 'component'))
        component = np.asarray(solved['component'], np.int64)
        placed = np.asarray(solved['component_valid'], bool) & np.asarray(solved['selected_winding_valid'], bool)
        main = placed & (component == np.bincount(component[placed]).argmax())
        at = np.searchsorted(solved['ids'], ids)
        found = (at < len(solved['ids'])) & (solved['ids'][np.minimum(at, len(solved['ids']) - 1)] == ids)
        # A solve of another extraction of the same fibers (e.g. a shorter gap limit) has no row for the fibers
        # that only this one connects: their crossings get no label (not in the main component).
        unsolved = ~(found[events['fiber_a']] & found[events['fiber_b']])
        print(json.dumps(dict(stage='crossings_without_solved_fiber', crossings=int(unsolved.sum()),
                              of=int(len(unsolved)), fibers=int((~found).sum()), of_fibers=int(len(found)))), flush=True)
        at = np.where(found, at, 0)
        solve = dict(winding=np.ascontiguousarray(np.where(found, solved['selected_winding'][at], 0), np.int64),
                     main=np.ascontiguousarray(found & main[at]))
    with stage_progress('export'):
        out = fiber_crossing_export(
            np.ascontiguousarray(events['row'], np.int64), events['fiber_a'], events['fiber_b'], events['transport'],
            events['arcs'], events['anchors'].reshape(-1), measured,
            events['order'], np.ascontiguousarray(events['family'], np.int64), **solve,
            offset=np.ascontiguousarray(paths.offset, np.int64), xyz=np.ascontiguousarray(paths.xyz, np.float64),
            arc=np.ascontiguousarray(paths.keys['arc'], np.float64), parallel=kind == 'parallel', workers=workers)
    columns = {k: out[k] for k in ('row', 'head', 'label', 'separation', 'inner', 'outer', 'arc_inner', 'arc_outer',
                                   'anchor_inner', 'anchor_outer', 'measured_separation') if k in out}
    fibers = dict(ids=ids[out['fibers']], offset=out['fiber_offset'], xyz=out['fiber_xyz'], arc=out['fiber_arc'])
    return columns, fibers, run


def winding_labels(config, root, kind='perpendicular', workers=32):
    """Every perpendicular crossing (or parallel constraint) of the config's winding solve between two fibers of its
    largest component, labelled by that solve, inner fiber first: (columns, fiber table, meta)."""
    columns, fibers, run = _export(config, root, kind, workers, by_winding=True)
    return columns, fibers, dict(kind=kind, order='winding', solve_run=run)


def sign_ordered_crossings(config, root, kind='perpendicular', workers=32):
    """Every perpendicular crossing (or parallel constraint) a winding solve on the config's sign-solved
    ``database`` would use (with its crossing filter), inner fiber first by the sign solve, unlabelled:
    (columns, fiber table, meta)."""
    columns, fibers, _ = _export(config, root, kind, workers, by_winding=False)
    return columns, fibers, dict(kind=kind, order='sign')


def write_crossings(path, columns, fibers, meta):
    """A crossing set as a directory of ``.npy`` columns (``fibers/``: the fiber table) and ``meta.json``, for
    ``mmap_mode='r'`` readers."""
    path = Path(path)
    (path / 'fibers').mkdir(parents=True, exist_ok=True)
    for name, value in columns.items():
        np.save(path / f'{name}.npy', np.ascontiguousarray(value))
    for name, value in fibers.items():
        np.save(path / 'fibers' / f'{name}.npy', np.ascontiguousarray(value))
    kind = meta['kind']
    (path / 'meta.json').write_text(json.dumps(dict(format=FORMAT, heads=HEADS[kind], classes=CLASSES[kind],
                                                    crossings=int(len(columns['row'])), **meta), indent=1))


def read_crossings(path):
    """(columns, fiber table, meta) of a ``write_crossings`` directory, memory-mapped."""
    path = Path(path)
    meta = json.loads((path / 'meta.json').read_text())
    if meta.get('format') != FORMAT:
        raise ValueError(f'{path}: not a {FORMAT} crossing set')
    load = lambda folder: {f.stem: np.load(f, mmap_mode='r') for f in sorted(folder.glob('*.npy'))}
    return load(path), load(path / 'fibers'), meta


def scaffold_sign_ordered_crossings(path):
    """The perpendicular crossings of a scaffold solve's ``crossings_output`` that have a signed order and pass
    its crossing filter, inner fiber first by the scaffold's signed normals (the crossing's ``sign``: +1 puts
    fiber a inside): (columns, fiber table, meta). The measured separation is recorded (NaN: none), never
    used to choose."""
    data = json.loads(Path(path).read_text())
    used = [c for c in data['crossings'] if not c['parallel'] and not c['filtered'] and c['sign']
            and c['family_a'] != c['family_b']]
    column = lambda key, dtype=None: np.array([c[key] for c in used], dtype)
    a_inner = column('sign') > 0
    a, b = column('a'), column('b')
    inner, outer = np.where(a_inner, a, b), np.where(a_inner, b, a)
    ids = np.union1d(inner, outer)
    pick = lambda first, second: np.where(a_inner[:, None] if np.ndim(first) > 1 else a_inner, first, second)
    point_a, point_b = column('point_a', float).reshape(-1, 3), column('point_b', float).reshape(-1, 3)
    measured = np.array([np.nan if c['distance'] is None else abs(c['distance']) for c in used], float)
    columns = dict(row=column('event', np.int64), crossing=column('crossing'),
                   head=(np.where(a_inner, column('family_a'), column('family_b')) != 0).astype(np.uint8),
                   inner=np.searchsorted(ids, inner).astype(np.int64), outer=np.searchsorted(ids, outer).astype(np.int64),
                   arc_inner=pick(column('arc_a', float), column('arc_b', float)),
                   arc_outer=pick(column('arc_b', float), column('arc_a', float)),
                   anchor_inner=pick(point_a, point_b), anchor_outer=pick(point_b, point_a),
                   measured_separation=measured)
    lines = {fiber['id']: fiber for fiber in data['fibers']}
    points = [np.asarray(lines[name]['points'], np.float32).reshape(-1, 3) for name in ids]
    fibers = dict(ids=ids, offset=np.r_[0, np.cumsum([len(line) for line in points])].astype(np.int64),
                  xyz=np.concatenate(points) if points else np.zeros((0, 3), np.float32),
                  arc=np.concatenate([np.asarray(lines[name]['arcs'], np.float32) for name in ids]) if points
                  else np.zeros(0, np.float32))
    return columns, fibers, dict(kind='perpendicular', order='scaffold sign')


def field_sign_ordered_crossings(store, scaffold_store, traced_crossings, traced_store):
    """The scaffold x traced crossings of a field crossing store (a scaffold solve's
    ``field_comparison.crossings_store``) that are perpendicular, have a signed order and pass the crossing
    filter, inner fiber first (``sign`` +1: the scaffold fiber inside): (columns, fiber table, meta). The
    scaffold's lines come from `scaffold_store`, the traced ones from the fiber table of `traced_crossings` (the
    traced volume's sign-ordered crossing set) and, for a traced fiber without crossings of its own there, from
    `traced_store` (the traced fibers' store). ``row`` is the crossing's row in the field crossing store."""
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
    s_inner = c['sign'][use] > 0
    pick = lambda first, second: np.where(s_inner[:, None] if np.ndim(first) > 1 else s_inner, first, second)
    inner, outer = pick(scaffold, traced), pick(traced, scaffold)
    ids = np.union1d(inner, outer)
    columns = dict(row=np.flatnonzero(use).astype(np.int64), crossing=text(c['crossing'][use]),
                   head=(pick(c['scaffold_family'][use], c['traced_family'][use]) != 0).astype(np.uint8),
                   inner=np.searchsorted(ids, inner).astype(np.int64), outer=np.searchsorted(ids, outer).astype(np.int64),
                   arc_inner=pick(c['arc_scaffold'][use], c['arc_traced'][use]),
                   arc_outer=pick(c['arc_traced'][use], c['arc_scaffold'][use]),
                   anchor_inner=pick(c['point_scaffold'][use], c['point_traced'][use]),
                   anchor_outer=pick(c['point_traced'][use], c['point_scaffold'][use]))
    # The traced lines: the traced set's fiber table, the fibers found by one vectorized search.
    _, volume, _ = read_crossings(traced_crossings)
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
        points.append(np.asarray(xyz[lo:hi], np.float32)); arcs.append(np.asarray(arc[lo:hi], np.float32))
    fibers = dict(ids=ids, offset=np.r_[0, np.cumsum([len(p) for p in points])].astype(np.int64),
                  xyz=np.concatenate(points), arc=np.concatenate(arcs))
    return columns, fibers, dict(kind='perpendicular', order='field sign', inputs=c['inputs'])


def scaffold_distance_override(crossings, inferred):
    """A classifier's distances (``infer_crossings`` result, by ``row``) for scaffold crossings, as the scaffold
    solve's ``constraints.distance_override`` (or ``field_comparison.distance_override``): the crossings'
    identities and their distances in turns. `crossings` is a crossing set (directory) with a ``crossing``
    column. A crossing without a distance (the classifier's open last class, e.g. "4+") is left out, so the solve
    keeps only its sign constraint; ``farther`` is empty (a predicted class is never read as "farther")."""
    columns, _, _ = read_crossings(crossings)
    inferred = np.load(inferred)
    at = _positions(np.asarray(columns['row']), inferred['row'])
    distance = np.asarray(inferred['distance'], float)
    stated = np.isfinite(distance)
    names = np.asarray(columns['crossing'])[at]
    return dict(crossing=names[stated].tolist(), distance=distance[stated].tolist(), farther=[])


OFFSET = dict(perpendicular=0.5, parallel=0.0)  # turns between the two fibers of a distance-0 crossing
CLOSE_VOXELS = 5.0  # anchors closer than this are one contact: distance 0, whatever the classifier says


def winding_distance_override(pairs):
    """A distance classifier's result (``infer_crossings``) for sign-ordered crossing sets, as the winding
    solve's ``distance_override`` columns: ``row``, ``distance``, ``farther`` and ``at_least``, and a report per kind.

    `pairs`: (crossing set, classifier result) per kind. The classes are integer winding distances with an open
    last class ("k or more"). A class below it is a distance in the graph's convention (the class plus the kind's
    offset: perpendicular half a turn, parallel none). The open class states no distance but a floor, ``at_least``
    (k plus the offset), used with the stage's ``at_least_bounds``. A crossing whose anchors are closer than
    ``CLOSE_VOXELS`` is distance 0. ``farther`` is all false: without the column the stage would read class 2 as
    the three-class heads' "farther"."""
    rows, distances, floors, report = [], [], [], {}
    for crossings, inferred in pairs:
        columns, _, meta = read_crossings(crossings)
        kind, inferred = meta['kind'], np.load(inferred)
        classes = [str(c) for c in inferred['classes']]
        if not classes[-1].endswith('+'):
            raise ValueError(f'{crossings}: the classifier has no open last class ("k+"): {classes}')
        if not np.array_equal(inferred['row'], columns['row']):
            raise ValueError(f'{crossings}: the classifier result is not of this crossing set')
        distance, predicted = np.array(inferred['distance'], float), np.asarray(inferred['predicted'])
        gap = np.asarray(columns['anchor_outer'], float) - np.asarray(columns['anchor_inner'], float)
        close = np.linalg.norm(gap, axis=1) < CLOSE_VOXELS
        unbounded = (predicted == len(classes) - 1) & ~close
        distance[close] = OFFSET[kind]
        if not (np.isnan(distance[unbounded]).all() and np.isfinite(distance[~unbounded]).all()):
            raise ValueError(f'{crossings}: distances are stated for exactly the classes below the open one')
        rows.append(np.asarray(inferred['row']))
        distances.append(distance)
        floors.append(np.where(unbounded, OFFSET[kind] + len(classes) - 1, np.nan))
        report[kind] = dict(rows=int(len(distance)), close_percent=round(100 * float(close.mean()), 3),
                            at_least_percent=round(100 * float(unbounded.mean()), 2),
                            class_percent={c: round(100 * float((predicted == k).mean()), 2)
                                           for k, c in enumerate(classes)})
    row = np.concatenate(rows)
    if len(np.unique(row)) != len(row):
        raise ValueError('the crossing sets share graph rows')
    return dict(row=row, distance=np.concatenate(distances), farther=np.zeros(len(row), bool),
                at_least=np.concatenate(floors)), report


def _positions(ids, names):
    order = np.argsort(ids, kind='stable')
    at = np.searchsorted(ids, names, sorter=order)
    if (at >= len(ids)).any() or not np.array_equal(ids[order[np.minimum(at, len(ids) - 1)]], names):
        raise ValueError('An inferred row is not a crossing of the set')
    return order[at]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', help="the solve's stage config (.vcobj.work/config.json)")
    parser.add_argument('--root', help="directory the config's relative paths resolve against")
    parser.add_argument('--scaffold-crossings', help="a scaffold solve's crossings_output: its crossings instead")
    parser.add_argument('--field-crossings', nargs=4,
                        metavar=('CROSSINGS_STORE', 'SCAFFOLD_STORE', 'TRACED_CROSSINGS', 'TRACED_STORE'),
                        help="a field crossing store (field_comparison.crossings_store), the scaffold store for the "
                             "scaffold lines, the traced sign-ordered crossing set (directory) for the traced lines "
                             "and the traced fibers' store for the lines of traced fibers not in it")
    parser.add_argument('--scaffold-override', nargs=2, metavar=('CROSSINGS', 'INFERRED'),
                        help="write the scaffold solve's distance_override (JSON) from the --scaffold-crossings "
                             "result and a classifier's result for it (also for a field comparison's crossings)")
    parser.add_argument('--winding-override', nargs=2, action='append', metavar=('CROSSINGS', 'INFERRED'),
                        help="write the winding solve's distance_override (npz) from a sign-ordered crossing set "
                             "and a distance classifier's result for it; once per kind")
    parser.add_argument('--kind', choices=tuple(CLASSES), default='perpendicular')
    parser.add_argument('--order', choices=('winding', 'sign'), default='winding',
                        help="winding: labels from the config's winding solve; sign: unlabelled, ordered by the sign solve")
    parser.add_argument('--out', required=True, help='output directory (--scaffold-override: a JSON file, --winding-override: an npz)')
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args(argv)
    if args.winding_override:
        override, report = winding_distance_override(args.winding_override)
        np.savez(args.out, **override)
        print(json.dumps(report, indent=1))
        return
    if args.scaffold_override:
        override = scaffold_distance_override(*args.scaffold_override)
        Path(args.out).write_text(json.dumps(override))
        print(json.dumps(dict(crossings=len(override['crossing']))))
        return
    if not args.scaffold_crossings and not args.field_crossings and not (args.config and args.root):
        raise SystemExit('--config and --root are required')
    if args.scaffold_crossings and args.kind != 'perpendicular':
        raise SystemExit('--scaffold-crossings are perpendicular crossings only')
    config = None if args.scaffold_crossings or args.field_crossings else json.loads(Path(args.config).read_text())
    if args.field_crossings:
        columns, fibers, meta = field_sign_ordered_crossings(*args.field_crossings)
    elif args.scaffold_crossings:
        columns, fibers, meta = scaffold_sign_ordered_crossings(args.scaffold_crossings)
    elif args.order == 'sign':
        columns, fibers, meta = sign_ordered_crossings(config, args.root, args.kind, workers=args.workers)
    else:
        columns, fibers, meta = winding_labels(config, args.root, args.kind, workers=args.workers)
    from .fiber_wgraph_stages import stage_progress
    with stage_progress('write'):
        write_crossings(args.out, columns, fibers, meta)
    heads, classes = HEADS[args.kind], CLASSES[args.kind]
    head = np.asarray(columns['head'])
    if 'label' in columns:
        report = {h: np.bincount(columns['label'][head == k], minlength=len(classes)).tolist()
                  for k, h in enumerate(heads)}
    else:
        report = {h: int((head == k).sum()) for k, h in enumerate(heads)}
    print(json.dumps(dict(crossings=int(len(head)), per_head=report)))


if __name__ == '__main__':
    main()
