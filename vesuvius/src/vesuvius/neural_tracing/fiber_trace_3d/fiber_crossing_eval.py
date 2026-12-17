"""Score a winding solve against the crossing measurements themselves.

One row per measured crossing: no fractional expansion, no aggregation by
fiber pair, no clamping of the measured separation. The relation a crossing
asserts is ``k_b - k_a = target`` where the target is the measured winding
separation, corrected for the H/V offset and the seam transport
(``prepare_winding_graph(event_targets=True)``). The residual is reported two
ways:

* unrounded - against the measured target, so a mean or median away from zero
  is a real displacement of one group of fibers against another;
* rounded - against the target rounded to a whole turn, which is the relation
  the L1 problem can actually state. Its median is the headline: a nonzero
  median anywhere means a systematic winding shift.

Crossings are grouped by the winding the solve gives one side (``focus``), so
a drift that only affects part of the scroll is visible. ``focus`` names the
fiber UUIDs of interest (a manual scaffold, say); with it the eval keeps only
crossings between a focus fiber and a non-focus fiber, which is the question
"does this group sit where the rest of the volume says it should".
"""
import json
from pathlib import Path

import numpy as np

DISTANCE_CUTS = (0, 1, 2)


def crossing_events(config, settings, distance_cut=max(DISTANCE_CUTS), workers=32, crossing_filter=False,
                    parallel=False, measured=True):
    """Every perpendicular crossing (or with `parallel` every parallel constraint) within `distance_cut`
    windings (None: all), as measured.

    `crossing_filter` drops what the solve's crossing filter drops (the
    extraction's crossing findings, as ``crossing_filter: true`` applies them).
    Without `measured` the crossings are chosen without their measured
    distances: every crossing of the kind, each with a placeholder distance of
    0 (``distance`` then states nothing), for listing crossings a classifier
    gives the distances of.
    Per crossing also: the constraint row of ``graph`` it came from, the
    whole-fiber transport of the a->b step in that row's order (graph.i ->
    graph.j), so the step a solve realized there is ``w_j - w_i - transport``,
    and the two anchors' xyz (row order); in row order too the two fibers'
    catalog indices (``fiber_a``, ``fiber_b``: into ``ids``), their arcs
    (flat, a then b) and the signed order of the two (``order``: +1 puts a
    inside, 0 unordered). ``graph`` and ``paths`` are the constraint graph and
    fiber geometry they were read from.
    """
    from vc_object_store import CollectionReader
    from . import fiber_wgraph_geometry as adapter
    from .fiber_packed_priors import _geometry
    with CollectionReader(str(config['database'])) as source:
        pinned = source.source
    graph, paths, ids, family, normal_sign, _ = adapter._read_winding_inputs(
        config, pinned, adapter._input_lineage(config, settings=settings), stage='winding', modes=settings)
    # The graph's own columns go to the native preparation as they are: it skips the rows of the other kind (their
    # weight is zero) and those without a distance, so nothing is gathered here. Without `measured` every row
    # gets the placeholder 0, so the measured distances choose nothing.
    distance = graph.distance if measured else np.zeros(len(graph.distance))
    if crossing_filter and not graph.has_crossing_findings:
        raise ValueError('crossing_filter needs an extraction with crossing_findings')
    findings = dict(crossing_findings=graph.crossing_findings, crossing_alternative=graph.crossing_alternative) \
        if crossing_filter else {}
    prepared = _geometry(paths).prepare_winding_graph(
        graph.i, graph.j, np.ascontiguousarray(paths.graph_index, dtype=np.int64), family, normal_sign,
        graph.arc_a, graph.arc_b, distance, graph.parallel, graph.normal_a, graph.normal_b, graph.connector,
        graph.valid_a, graph.valid_b, graph.valid_connector,
        **findings, parallel_weight=float(parallel), perpendicular_weight=float(not parallel), event_targets=True,
        workers=workers, progress=True)
    events = dict(ids=np.asarray(ids, dtype="U36"), family=np.asarray(family, np.int64),
                  sign=np.asarray(normal_sign, np.int64), graph=graph, paths=paths,
                  a=prepared['event_a'], b=prepared['event_b'], target=prepared['event_measured'],
                  distance=prepared['event_distance'], weight=prepared['event_weight'], row=prepared['event_row'],
                  transport=prepared['event_transport'], anchors=prepared['event_anchors'].reshape(-1, 2, 3),
                  fiber_a=prepared['event_fiber_a'], fiber_b=prepared['event_fiber_b'],
                  arcs=prepared['event_arcs'], order=prepared['event_sign'])
    if distance_cut is not None:
        within = np.abs(np.round(events['distance'])) <= distance_cut
        for key in ('a', 'b', 'target', 'distance', 'weight', 'row', 'transport', 'anchors', 'fiber_a', 'fiber_b',
                    'order'):
            events[key] = events[key][within]
        events['arcs'] = events['arcs'].reshape(-1, 2)[within].reshape(-1)
    return events


def metrics(step, target):
    """The four reported numbers for one group of crossings."""
    unrounded = step - target
    rounded = step - np.round(target)
    return dict(crossings=int(len(step)),
                unrounded_mean=float(unrounded.mean()), unrounded_median=float(np.median(unrounded)),
                rounded_median=int(np.median(rounded)), rounded_exact_percent=float(100.0 * (rounded == 0).mean()))


def evaluate(events, winding, component, focus=(), largest_component_only=True):
    """Metrics per distance cut, and per winding for the tightest cut.

    `winding` and `component` map fiber UUID to the solve's winding number and
    component. `focus` is the set of fiber UUIDs whose placement is in
    question; crossings inside it, and crossings that avoid it, are skipped.
    """
    ids, a, b = events['ids'], events['a'], events['b']
    focus = set(str(u) for u in focus)
    placed = np.array([u in winding for u in ids])
    marked = np.array([u in focus for u in ids])
    main = np.ones(len(ids), bool)
    if largest_component_only and component:
        sizes = {}
        for fiber in ids[placed]:
            sizes[component[fiber]] = sizes.get(component[fiber], 0) + 1
        largest = max(sizes, key=lambda k: sizes[k]) if sizes else None
        main = np.array([component.get(u, None) == largest for u in ids])
    keep = placed[a] & placed[b] & main[a] & main[b]
    if focus:
        keep &= marked[a] ^ marked[b]
    turns = np.array([winding.get(u, 0) for u in ids], float)
    step = turns[b] - turns[a]
    report = dict(cuts={}, per_winding={})
    for cut in DISTANCE_CUTS:
        rows = np.flatnonzero(keep & (np.abs(np.round(events['distance'])) <= cut))
        if len(rows):
            report['cuts'][cut] = metrics(step[rows], events['target'][rows])
    rows = np.flatnonzero(keep & (np.abs(np.round(events['distance'])) <= DISTANCE_CUTS[0]))
    side = np.where(marked[a[rows]], a[rows], b[rows]) if focus else a[rows]
    bucket = turns[side].astype(np.int64)
    for value in np.unique(bucket):
        at = rows[bucket == value]
        report['per_winding'][int(value)] = metrics(step[at], events['target'][at])
    return report


def raw_sign_report(events, winding, component, offset=.5, workers=32, largest_component_only=True):
    """Signs on the raw perpendicular crossings (both normals and the connector valid, both fibers in the graph's
    H/V catalog; no crossing filter, no sign-based selection):

    * ``agreement``: whether the two signed normals point the same way (s_a n_a . s_b n_b > 0), as a share of the
      crossings and weighted by |n_a . n_b|;
    * ``sides``: each side's signed normal alone states which side the other fiber lies on; with the measured
      separation that order gives one integer step (FiberWindingGraph.hpp windingCrossingSides). A side is met
      when the solve's w_b - w_a is closer to the step of its own order than to the other order's. Checked: a
      side with an order (normal not too oblique to the connector), a separation whose two steps differ, both
      fibers placed (in the largest component).
    """
    from .fiber_packed_priors import _geometry
    graph, paths, ids = events['graph'], events['paths'], events['ids']
    index = np.asarray(paths.graph_index, np.int64)
    a, b = index[np.asarray(graph.i)], index[np.asarray(graph.j)]
    raw = (~np.asarray(graph.parallel, bool) & np.asarray(graph.valid_a, bool) & np.asarray(graph.valid_b, bool)
           & np.asarray(graph.valid_connector, bool) & (a >= 0) & (b >= 0))
    a, b = a[raw], b[raw]
    sign = np.asarray(events['sign'], np.int64)
    na, nb = np.asarray(graph.normal_a)[raw], np.asarray(graph.normal_b)[raw]
    dot = np.sum(na * nb, 1); wrong = dot * sign[a] * sign[b] < 0
    weight = np.abs(dot)
    agreement = dict(crossings=int(raw.sum()), disagree_percent=float(100 * wrong.mean()) if len(wrong) else None,
                     weighted_disagree_percent=float(100 * weight[wrong].sum() / max(weight.sum(), 1e-12)))
    sides = _geometry(paths).crossing_sides(
        np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(events['family'], dtype=np.int64),
        np.ascontiguousarray(sign), np.ascontiguousarray(np.asarray(graph.arc_a, np.float64)[raw]),
        np.ascontiguousarray(np.asarray(graph.arc_b, np.float64)[raw]),
        np.ascontiguousarray(np.asarray(graph.distance, np.float64)[raw]),
        np.ascontiguousarray(np.asarray(graph.connector, np.float64)[raw]), np.ascontiguousarray(na, dtype=np.float64),
        np.ascontiguousarray(nb, dtype=np.float64), float(offset), int(workers))
    placed = np.array([u in winding for u in ids])
    main = placed.copy()
    if largest_component_only and component:
        labels = np.array([component.get(u, -1) for u in ids])
        values, counts = np.unique(labels[placed], return_counts=True)
        if len(values):main = placed & (labels == values[np.argmax(counts)])
    turns = np.array([winding.get(u, 0) for u in ids], np.float64)
    step = turns[b] - turns[a]
    plus = sides['transport'] + sides['plus']; minus = sides['transport'] + sides['minus']
    usable = np.asarray(sides['decidable'], bool) & main[a] & main[b]
    report = dict(agreement=agreement, sides={})
    met_by = np.zeros(len(a), np.int64); checked_by = np.zeros(len(a), np.int64)
    for name in ('a', 'b'):
        order = np.asarray(sides['order_' + name], np.int64)
        checked = usable & (order != 0)
        own = np.where(order > 0, plus, minus); other = np.where(order > 0, minus, plus)
        d_own, d_other = np.abs(step - own), np.abs(step - other)
        met = checked & (d_own < d_other); tie = checked & (d_own == d_other)
        met_by += met; checked_by += checked
        report['sides'][name] = dict(checked=int(checked.sum()), checked_percent=float(100 * checked.mean()) if len(a) else None,
                                     met_percent=float(100 * met.sum() / max(checked.sum(), 1)),
                                     tie_percent=float(100 * tie.sum() / max(checked.sum(), 1)))
    both = checked_by == 2
    report['sides']['both_checked'] = dict(crossings=int(both.sum()),
                                           both_met_percent=float(100 * (met_by[both] == 2).mean()) if both.any() else None,
                                           one_met_percent=float(100 * (met_by[both] == 1).mean()) if both.any() else None,
                                           none_met_percent=float(100 * (met_by[both] == 0).mean()) if both.any() else None)
    return report


def tables(report, title='crossings'):
    """The summary table, then the expanded per-winding one."""
    head = ('| crossings | unrounded mean | unrounded median | rounded median | rounded exact % |')
    def row(m):
        return (f"| {m['crossings']} | {m['unrounded_mean']:+.3f} | {m['unrounded_median']:+.3f} | "
                f"{m['rounded_median']:+d} | {m['rounded_exact_percent']:.1f} |")
    lines = [f'### {title}', '', '| distance cut ' + head, '| --- ' + '| ---: ' * 5 + '|']
    for cut, m in sorted(report['cuts'].items()):
        lines.append(f'| d<={cut} ' + row(m))
    lines += ['', '<details><summary>per winding, tightest cut</summary>', '',
              '| winding ' + head, '| ---: ' + '| ---: ' * 5 + '|']
    for value, m in sorted(report['per_winding'].items()):
        lines.append(f'| {value} ' + row(m))
    lines += ['', '</details>']
    return '\n'.join(lines)


def run(settings):
    """CLI entry: evaluate one or more result stores against one graph store."""
    from .fiber_wgraph_stages import _selected_run, _fiber_columns
    from . import fiber_wgraph_geometry as adapter
    config = dict(settings['winding'], database=str(settings['graph_store']))
    modes = adapter.winding_settings(config)
    events = crossing_events(config, modes, workers=settings.get('workers', 32))
    focus = settings.get('focus') or ()
    if isinstance(focus, str):
        focus = json.loads(Path(focus).read_text())['ids']
    out = {}
    for label, store in settings['solves'].items():
        run_uuid = _selected_run(str(store), 'winding', None)
        columns = _fiber_columns(str(store), run_uuid, None, required=('selected_winding', 'component'))
        winding = {str(u): int(w) for u, w in zip(columns['ids'], columns['selected_winding'])}
        component = {str(u): int(k) for u, k in zip(columns['ids'], columns['component'])}
        out[label] = evaluate(events, winding, component, focus=focus,
                              largest_component_only=settings.get('largest_component_only', True))
        out[label]['raw_signs'] = raw_sign_report(events, winding, component,
                                                  offset=float(config.get('perpendicular_offset', .5)),
                                                  workers=settings.get('workers', 32),
                                                  largest_component_only=settings.get('largest_component_only', True))
    if settings.get('output'):
        Path(settings['output']).write_text(json.dumps(out, indent=1))
    return out
