"""Cut a winding solve's most violated crossings, then find its components again.

A wgraph winding run (fiber_solve_inputs) solves its fibers' windings from
measured crossings, each stating the winding step ``t`` (turns) between two
fibers; one badly violated crossing can tie a mislabelled group into the
component the fit holds to absolute windings. With
``fiber_constraint_cut_turns`` positive, read_winding_solve therefore:

1. rebuilds the run's crossings with the winding stage's own builder,
   vc_object_store ``prepare_winding_graph``: the run store's measurements,
   the run's fibers and families, the signs of the normal-sign run it pins,
   its recorded weights, and the whole fibers' seam transport around the
   manifest's umbilicus;
2. scores each crossing by ``|W_b - W_a - t|`` under the run's
   ``selected_winding`` W (for an integer step, the solver's two weighted
   integer arcs for ``t`` have exactly this residual);
3. cuts those violated by more than the threshold and finds the components
   of the rest (cut_components, ComponentCut), every fiber of the run a node.

SolveCut does this while read_winding_solve reads the fibers chunk by chunk.
With a vc_object_store that has the builder's split form
(``fiber_graph_column_ranges``, ``fiber_winding_event_measurements``,
``PackedWindingGeometry.samples``, ``NativeWindingSeam.event_targets``) it
streams (StreamedCrossings): the measurements are read in slices of the edge
UUID space and only each usable crossing's fibers, anchors and measured step
are kept (24 bytes); each crossing's anchors are sampled on the fiber chunk
holding them, the first one waiting with its anchor until the second fiber's
chunk is read; the target is the builder's, formed from those anchors by the
builder's own code; and the components are merged a batch of crossings at a
time. Neither the measurement columns, the whole fibers' geometry nor the
crossings' columns are ever held whole. Without that form (or for a run with
enclosures) it falls back to holding them (read_measurements,
build_crossings, cut_components), with identical results.

The solve's components are the starting truth. A crossing between two of
them is one the run's crossing filter removed and is dropped. Constraints
the store does not hold (fixed_object groups, scaffold_reference, manual
links) are not rebuilt, so where the readable crossings leave a solve
component in pieces the missing links count as satisfied: after the cut each
piece's largest kept part stays joined to the largest kept part of the
component's main (largest) piece. With nothing cut the result is the solve's
partition; a fiber leaves its solve component only where cut crossings
disconnect it.
"""
import hashlib

import numpy as np

# The violation histogram's bounds, in turns.
CUT_HISTOGRAM_TURNS = (1, 2, 4, 8, 16)
# Native workers for the measurement read (its transient memory grows with
# them: about 3.3 GB with 4, 4 GB with 16 on PHerc0332's 6.6 M crossings) and
# the graph build.
WORKERS = 8
# The run store's input row naming the run's normal-sign run.
INPUT_ROLE = 'input_0'
SIGN_STAGE = 'normal_sign'
# Recorded run settings the rebuild reads.
WEIGHT_SETTINGS = ('weight_parallel', 'weight_perpendicular', 'normal_dot_weight_power',
                   'winding_distance_damped')


def cut_enabled(cut_turns):
    """Whether ``fiber_constraint_cut_turns`` cuts: None or non-positive
    keeps the solve's components."""
    return cut_turns is not None and float(cut_turns) > 0


def canonical_labels(labels):
    """``labels`` renumbered 0, 1, ... in the order of each label's first fiber."""
    labels = np.asarray(labels)
    if not len(labels):
        return np.zeros(0, dtype=np.int64)
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind='stable')] = np.arange(len(first))
    return rank[inverse.reshape(-1)]


def partition_sha256(labels):
    """A digest of the partition ``labels`` states, whatever its label values."""
    return hashlib.sha256(canonical_labels(labels).astype('<i8').tobytes()).hexdigest()


def _components(count, a, b):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count))
    return canonical_labels(connected_components(graph, directed=False)[1])


def _first_per_group(group, key, value):
    """Per group (0..G-1, every one present), ``value`` at the largest ``key``
    (the smallest ``value`` on a tie)."""
    order = np.lexsort((value, -key, group))
    first = np.flatnonzero(np.r_[True, np.diff(group[order]) != 0])
    return value[order][first]


# Crossings a ComponentCut buffers before merging them into its components.
MERGE_BATCH = 1 << 24


def _merge(labels, a, b):
    """``labels`` (a component per fiber) with the fibers ``a``, ``b`` joined."""
    if not len(a):
        return labels
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    count = int(labels.max()) + 1 if len(labels) else 0
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (labels[a], labels[b])),
                       shape=(count, count))
    return connected_components(graph, directed=False)[1].astype(np.int64)[labels]


class ComponentCut:
    """cut_components over crossings handed over a batch at a time (add):
    their inside/cut counts and the uncut and kept components are kept up to
    date, the crossings themselves are not. finish gives what cut_components
    would for all of them together."""

    def __init__(self, solve_component, cut_turns):
        self.solve = canonical_labels(solve_component)
        self.cut_turns = float(cut_turns)
        count = len(self.solve)
        self.uncut = np.arange(count, dtype=np.int64)
        self.kept = np.arange(count, dtype=np.int64)
        self.exceeding = np.zeros(len(CUT_HISTOGRAM_TURNS), dtype=np.int64)
        self.cut = self.between = 0
        self._inside, self._kept, self._buffered = [], [], 0

    def add(self, a, b, violation):
        """Crossings ``a``, ``b`` (fiber indices) with their ``violation`` in turns."""
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        violation = np.asarray(violation, dtype=np.float64)
        inside = self.solve[a] == self.solve[b]
        self.between += int(len(inside) - inside.sum())
        a, b, violation = a[inside], b[inside], violation[inside]
        for i, bound in enumerate(CUT_HISTOGRAM_TURNS):
            self.exceeding[i] += int((violation > bound).sum())
        keep = ~(violation > self.cut_turns)
        self.cut += int(len(keep) - keep.sum())
        self._inside.append((a.astype(np.int32), b.astype(np.int32)))
        self._kept.append((a[keep].astype(np.int32), b[keep].astype(np.int32)))
        self._buffered += len(a)
        if self._buffered >= MERGE_BATCH:
            self._flush()

    def _flush(self):
        for name, parts in (('uncut', self._inside), ('kept', self._kept)):
            if parts:
                a = np.concatenate([part[0] for part in parts])
                b = np.concatenate([part[1] for part in parts])
                parts.clear()
                setattr(self, name, _merge(getattr(self, name), a, b))
                del a, b
        self._buffered = 0

    def finish(self):
        """The canonical labels int64 [F] and the cut's log line (cut_components)."""
        self._flush()
        solve = self.solve
        count = len(solve)
        uncut = canonical_labels(self.uncut)
        component = kept = canonical_labels(self.kept)
        joined_pieces = joined_fibers = 0
        if count:
            # Each uncut piece's anchor: the kept part holding most of its fibers;
            # every piece's anchor joins that of its solve component's main piece.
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
        between = self.between
        histogram = ', '.join(f'> {bound:g}: {int(exceeding):,}'
                              for bound, exceeding in zip(CUT_HISTOGRAM_TURNS, self.exceeding))
        line = (f'fiber constraints: violation |W_b - W_a - t| {histogram} turns; '
                f'cut {self.cut:,} above {self.cut_turns:g} turns'
                + (f', dropped {between:,} joining two solve components' if between else '')
                + f'; components {len(np.unique(solve)):,} -> {len(np.unique(component)):,}, '
                f'largest {int(solve_sizes.max()):,} -> {int(sizes.max()):,} fibers, '
                f'{left:,} left the largest'
                + (f'; {joined_pieces:,} pieces ({joined_fibers:,} fibers) the read crossings '
                   'leave apart kept joined' if joined_pieces else ''))
        return component, line


def cut_components(solve_component, a, b, violation, cut_turns):
    """The components left after cutting the crossings ``a``, ``b`` (fiber
    indices) violated by more than ``cut_turns`` (``violation`` in turns),
    starting from the run's ``solve_component`` per fiber (module step 3).
    Returns the canonical labels int64 [F] and the cut's log line."""
    cut = ComponentCut(solve_component, cut_turns)
    cut.add(a, b, violation)
    return cut.finish()


def _uuid_keys(uuids):
    return np.ascontiguousarray(uuids, dtype=np.uint8).view('S16').reshape(-1)


def _align(source_uuids, wanted_uuids):
    """Index into ``source_uuids`` (UUID-ordered) of every wanted UUID, -1
    where absent."""
    source, wanted = _uuid_keys(source_uuids), _uuid_keys(wanted_uuids)
    order = np.argsort(source, kind='stable')
    at = np.minimum(np.searchsorted(source[order], wanted), max(len(source) - 1, 0))
    found = len(source) > 0
    hit = (source[order][at] == wanted) if found else np.zeros(len(wanted), dtype=bool)
    return np.where(hit, order[at] if found else -1, -1).astype(np.int64)


def _input_run(reader, run_uuid):
    """The run ``run_uuid``'s pinned input run (its ``input_0`` row)."""
    import uuid
    from vc_object_store import fiber_graph_solve_table
    from fiber_solve_inputs import WindingSolveError
    table = fiber_graph_solve_table('inputs')
    names = [column['name'] for column in table['columns']]
    wanted = uuid.UUID(run_uuid).bytes
    rows = [dict(zip(names, row)) for row in reader.extension_rows(table['name'], [wanted])]
    rows = [row for row in rows if row['role'] == INPUT_ROLE and row['input_run_uuid'] is not None]
    if len(rows) != 1:
        raise WindingSolveError(f'run {run_uuid} pins no single normal-sign run')
    return str(uuid.UUID(bytes=bytes(rows[0]['input_run_uuid'])))


# The measurement columns the graph build reads.
MEASUREMENT_COLUMNS = ('endpoints', 'arcs', 'distance', 'parallel', 'normal_a', 'normal_b',
                       'connector', 'valid_a', 'valid_b', 'valid_connector')


def _normal_signs(reader, run_uuid, settings, fiber_uuid):
    """The run's fibers' normal signs (int64), from the normal-sign run it
    pins; refuses (WindingSolveError) a run whose crossings cannot be rebuilt."""
    from fiber_solve_inputs import WindingSolveError, _run_settings

    missing = [key for key in WEIGHT_SETTINGS if key not in settings]
    if missing:
        raise WindingSolveError(
            f'run {run_uuid} records no {", ".join(missing)}: its crossings cannot be rebuilt; '
            'set fiber_constraint_cut_turns to null to use its components as they are')
    if not settings.get('normal_sign_from_run', True):
        raise WindingSolveError(
            f'run {run_uuid} was solved without a normal-sign run (manual links only): it has '
            'no measured crossings to cut; set fiber_constraint_cut_turns to null')
    sign_run = _input_run(reader, run_uuid)
    stage, _ = _run_settings(reader, sign_run)
    if stage != SIGN_STAGE:
        raise WindingSolveError(f'run {run_uuid}\'s input run {sign_run} is a {stage!r} run, '
                                f'not a {SIGN_STAGE} run')
    signs = reader.fiber_result_columns(sign_run)
    at = _align(signs['fiber_uuid'], fiber_uuid)
    column = list(signs['columns']).index('normal_sign')
    if (at < 0).any() or not signs['valid'][at[at >= 0], column].all():
        raise WindingSolveError(f'the normal-sign run {sign_run} gives no sign to some of '
                                f'run {run_uuid}\'s fibers')
    return np.ascontiguousarray(signs['values'][at, column], dtype=np.int64)


def _check_volume(run_uuid, graph_volume, volume_uuid):
    from fiber_solve_inputs import WindingSolveError
    if str(graph_volume) != str(volume_uuid):
        raise WindingSolveError(
            f'the crossings are measured in the volume {graph_volume!r}, the fibers read '
            f'in {volume_uuid!r}: their anchors would not match')


def _unreadable(run_uuid, error):
    from fiber_solve_inputs import WindingSolveError
    return WindingSolveError(
        f'run {run_uuid}: its crossings cannot be rebuilt ({error}); set '
        'fiber_constraint_cut_turns to null to use its components as they are')


def read_measurements(reader, run_uuid, settings, fiber_uuid, volume_uuid):
    """The measured crossings of the run store's lineage and the run's
    normal signs, for build_crossings (module step 1).

    ``reader`` is open on the run store; ``settings`` the run's recorded
    settings; ``fiber_uuid`` its fibers (the run's rows, UUID order), read
    in ``volume_uuid``'s voxels. Refuses (WindingSolveError) a run whose
    crossings cannot be rebuilt."""
    normal_sign = _normal_signs(reader, run_uuid, settings, fiber_uuid)
    try:
        graph = reader.fiber_graph_columns(WORKERS, False)
    except ValueError as error:
        raise _unreadable(run_uuid, error) from error
    _check_volume(run_uuid, graph['volume'], volume_uuid)
    measurements = {name: graph[name] for name in MEASUREMENT_COLUMNS}
    measurements.update(graph_index=_align(fiber_uuid, graph['fiber_uuid']),
                        normal_sign=normal_sign, run_uuid=run_uuid, settings=dict(settings))
    return measurements


def build_crossings(measurements, family, geometry, axis_xyz, handedness):
    """The crossings the run solved from, rebuilt (module step 1) from
    read_measurements' ``measurements`` (released here), the run's fiber
    ``family`` and the fibers' packed ``geometry`` (offsets, arc, xyz, turns),
    vc_object_store.pack_winding_geometry around ``axis_xyz`` with
    ``handedness``. Returns ``a``, ``b`` int64 (fiber indices), ``target``
    float64 (turns) and the log lines (the counts, what is not rebuilt)."""
    from vc_object_store import PackedWindingGeometry
    from fiber_solve_inputs import SEAM_ANGLE, WindingSolveError
    graph = dict(measurements)
    measurements.clear()
    run_uuid, settings = graph['run_uuid'], graph['settings']
    excluded = int(graph.get('fibers_excluded', 0))
    offsets, arc, xyz, turns = geometry
    axis = np.ascontiguousarray(axis_xyz, dtype=np.float64)
    native = PackedWindingGeometry(offsets, arc, xyz, turns, axis, SEAM_ANGLE, int(handedness))
    flag = lambda name: np.asarray(graph[name]).view(bool)  # noqa: E731
    endpoints, arcs = graph['endpoints'], graph['arcs']
    enclosures = float(settings.get('weight_enclosure', 0.0)) > 0
    try:
        built = native.prepare_winding_graph(
            np.ascontiguousarray(endpoints[:, 0]), np.ascontiguousarray(endpoints[:, 1]),
            graph['graph_index'], np.ascontiguousarray(family, dtype=np.int64),
            graph['normal_sign'],
            np.ascontiguousarray(arcs[:, 0]), np.ascontiguousarray(arcs[:, 1]),
            np.asarray(graph['distance']), flag('parallel'),
            graph['normal_a'], graph['normal_b'], graph['connector'],
            flag('valid_a'), flag('valid_b'), flag('valid_connector'),
            parallel_weight=float(settings['weight_parallel']),
            perpendicular_weight=float(settings['weight_perpendicular']),
            dot_weight_power=float(settings['normal_dot_weight_power']),
            damp_by_winding_distance=bool(settings['winding_distance_damped']),
            enclosures=enclosures, event_targets=True, workers=WORKERS)
    except ValueError as error:
        raise WindingSolveError(f'run {run_uuid}: its crossings cannot be rebuilt: {error}')
    del graph, endpoints, arcs, native
    a = np.asarray(built['event_a'], dtype=np.int64)
    b = np.asarray(built['event_b'], dtype=np.int64)
    target = np.asarray(built['event_target'], dtype=np.float64)
    if enclosures:
        # Exact H -> V relations: one more constraint each, with an integer
        # target, between fibers a crossing already joins.
        a = np.concatenate([a, np.asarray(built['enclosure_a'], dtype=np.int64)])
        b = np.concatenate([b, np.asarray(built['enclosure_b'], dtype=np.int64)])
        target = np.concatenate([target, np.asarray(built['enclosure_target'], dtype=np.float64)])
    read, used = int(built['read']), int(built['used'])
    del built
    lines = crossing_lines(read, used, settings, excluded)
    return a, b, target, lines


def crossing_lines(read, used, settings, excluded):
    """The rebuild's log lines: the counts and what it does not reproduce."""
    recorded = int(settings.get('automatic_used', -1))
    filtered = int(settings.get('automatic_crossing_filtered', 0))
    lines = [f'fiber constraints: {used:,} usable crossings of {read:,} measured '
             + (f'(without the {excluded:,} excluded fibers\' ones; the run recorded '
                f'{recorded:,} with them)' if excluded else f'(the run recorded {recorded:,})')]
    caveats = []
    if filtered and not excluded:
        caveats.append(f'its crossing filter removed {filtered:,} crossings this build cannot '
                       f'identify, so {used - recorded:,} extra ones are rebuilt and scored')
    unread = [name for name, present in (
        ('fixed_object groups', settings.get('fixed_object')),
        ('scaffold_reference constraints', settings.get('scaffold_reference')),
        ('manual links', float(settings.get('weight_manual', 0.0)) > 0)) if present]
    if unread:
        caveats.append(f'its {", ".join(unread)} are not in the store: what only they join is '
                       'kept joined, never cut')
    if caveats:
        lines.append('fiber constraints: NOT FULLY REPRODUCED: the run: ' + '; '.join(caveats))
    if not excluded and not filtered and recorded >= 0 and used != recorded:
        lines.append(f'fiber constraints: WARNING: {used:,} usable crossings rebuilt, the run '
                     f'recorded {recorded:,}: the rebuild does not select the run\'s crossings')
    return lines


def violation(selected_winding, a, b, target):
    """Each crossing's violation under the solve, |W_b - W_a - t| in turns."""
    W = np.asarray(selected_winding, dtype=np.float64)
    return np.abs(W[b] - W[a] - np.asarray(target, dtype=np.float64))


# Measured rows per slice of the edge UUID space StreamedCrossings reads (the
# read's transient memory is about 0.5 KB a row of one slice), sized from the
# run's recorded measured count.
RANGE_ROWS = 1 << 19


def streaming_available():
    """Whether vc_object_store has the builder's split form (module docstring)."""
    import vc_object_store
    return (hasattr(vc_object_store.CollectionReader, 'fiber_graph_column_ranges')
            and hasattr(vc_object_store, 'fiber_winding_event_measurements')
            and hasattr(vc_object_store.PackedWindingGeometry, 'samples')
            and hasattr(vc_object_store.NativeWindingSeam, 'event_targets'))


def _compact_arcs(arcs):
    """Arc lengths as float32 where that is exact (the store holds float32)."""
    arcs = np.asarray(arcs, dtype=np.float64)
    compact = arcs.astype(np.float32)
    return compact if np.array_equal(compact, arcs) else arcs.copy()


def measure_events(events, graph_index, family, normal_sign, settings):
    """One slice of the measurements (fiber_graph_column_ranges' events)
    measured, not anchored (vc_object_store fiber_winding_event_measurements
    with the run's recorded weights): per usable crossing its fibers ``a``,
    ``b`` (int32, run indices), anchors (float32 where exact) and measured
    step (float64), and the slice's read and used counts."""
    from vc_object_store import fiber_winding_event_measurements
    flag = lambda name: np.asarray(events[name]).view(bool)  # noqa: E731
    endpoints, arcs = events['endpoints'], events['arcs']
    measured = fiber_winding_event_measurements(
        np.ascontiguousarray(endpoints[:, 0]), np.ascontiguousarray(endpoints[:, 1]),
        np.ascontiguousarray(graph_index, dtype=np.int64),
        np.ascontiguousarray(family, dtype=np.int64), np.ascontiguousarray(normal_sign, dtype=np.int64),
        np.ascontiguousarray(arcs[:, 0]), np.ascontiguousarray(arcs[:, 1]),
        np.asarray(events['distance']), flag('parallel'),
        events['normal_a'], events['normal_b'], events['connector'],
        flag('valid_a'), flag('valid_b'), flag('valid_connector'),
        parallel_weight=float(settings['weight_parallel']),
        perpendicular_weight=float(settings['weight_perpendicular']),
        dot_weight_power=float(settings['normal_dot_weight_power']),
        damp_by_winding_distance=bool(settings['winding_distance_damped']), workers=WORKERS)
    part = (np.asarray(measured['a'], dtype=np.int32), np.asarray(measured['b'], dtype=np.int32),
            _compact_arcs(measured['arc_a']), _compact_arcs(measured['arc_b']),
            np.array(measured['measured'], dtype=np.float64))
    return part, int(measured['read']), int(measured['used'])


class StreamedCrossings:
    """The run's usable crossings rebuilt while the fibers are read in chunks
    of ``chunk_fibers`` (module docstring): from measure_events' ``parts``
    (released here) it keeps per crossing its fibers, anchors and measured
    step, ordered by the chunk of its first fiber; add_chunk, called for every
    chunk of the ``fiber_count`` fibers in order, samples the anchors on that
    chunk's fibers and returns the crossings it completes: ``a`` < ``b`` (fiber
    indices) and the target ``t`` in turns, prepare_winding_graph's event_a,
    event_b and event_target for them. ``read`` and ``used`` are the counts."""

    @staticmethod
    def read_store(reader, run_uuid, settings, fiber_uuid, volume_uuid, family, ranges=1):
        """The run store's measurements (open in ``reader``), read in ``ranges``
        slices of the edge UUID space and measured (measure_events): the
        constructor's ``parts``, ``read`` and ``used``."""
        from fiber_solve_inputs import WindingSolveError
        normal_sign = _normal_signs(reader, run_uuid, settings, fiber_uuid)
        family = np.ascontiguousarray(family, dtype=np.int64)
        parts, counts, aligned = [], [0, 0], []

        def visit(fibers, events):
            if not aligned:
                _check_volume(run_uuid, fibers['volume'], volume_uuid)
                aligned.append(_align(fiber_uuid, fibers['fiber_uuid']))
            try:
                part, read, used = measure_events(events, aligned[0], family, normal_sign, settings)
            except ValueError as error:
                raise WindingSolveError(
                    f'run {run_uuid}: its crossings cannot be rebuilt: {error}') from error
            parts.append(part)
            counts[0] += read
            counts[1] += used

        try:
            reader.fiber_graph_column_ranges(int(ranges), visit, WORKERS, False, False)
        except WindingSolveError:
            raise
        except ValueError as error:
            raise _unreadable(run_uuid, error) from error
        if not counts[1]:
            raise WindingSolveError(f'run {run_uuid}: its crossings cannot be rebuilt: '
                                    'no usable winding constraints')
        return parts, counts[0], counts[1]

    def __init__(self, parts, fiber_count, axis_xyz, handedness, chunk_fibers, read=0, used=0):
        from vc_object_store import NativeWindingSeam
        from fiber_solve_inputs import SEAM_ANGLE
        self.read, self.used = int(read), int(used)
        self.chunk = int(chunk_fibers)
        chunks = max(1, -(-int(fiber_count) // self.chunk))
        # Ordered by the first fiber's chunk (stably), each slice scattered
        # into place and released in turn: no joined copy, no whole ordering.
        counts = np.zeros(chunks, dtype=np.int64)
        for part in parts:
            counts += np.bincount(np.minimum(part[0], part[1]) // self.chunk, minlength=chunks)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        total = int(self.offsets[-1])
        cursor = self.offsets[:-1].copy()
        dtypes = [np.int32, np.int32,
                  *(np.result_type(*[part[i].dtype for part in parts]) if parts else np.float32
                    for i in (2, 3)), np.float64]
        columns = [np.empty(total, dtype=dtype) for dtype in dtypes]
        for k in range(len(parts)):
            part = parts[k]
            parts[k] = None
            lo = np.minimum(part[0], part[1]) // self.chunk
            order = np.argsort(lo, kind='stable')
            lo = lo[order]
            first = np.searchsorted(lo, lo)  # each row's group start within the slice
            at = cursor[lo] + (np.arange(len(lo)) - first)
            cursor += np.bincount(lo, minlength=chunks)
            for column, values in zip(columns, part):
                column[at] = values[order]
            del part, lo, order, first, at
        parts.clear()
        self.a, self.b, self.arc_a, self.arc_b, self.measured = columns
        self.axis = np.ascontiguousarray(axis_xyz, dtype=np.float64)
        self.handedness = int(handedness)
        self.seam = NativeWindingSeam(self.axis, SEAM_ANGLE, self.handedness)
        self.pending = {}
        self.next_chunk = 0

    def _complete(self, rows, start_xyz, start_turn, finish_xyz, finish_turn):
        rows = np.asarray(rows, dtype=np.int64)
        a, b = self.a[rows].astype(np.int64), self.b[rows].astype(np.int64)
        target = np.asarray(self.seam.event_targets(
            self.measured[rows], a, b, np.ascontiguousarray(start_xyz),
            np.ascontiguousarray(start_turn, dtype=np.int64), np.ascontiguousarray(finish_xyz),
            np.ascontiguousarray(finish_turn, dtype=np.int64), WORKERS))
        return np.minimum(a, b), np.maximum(a, b), target

    def add_chunk(self, begin, offsets, xyz, arc, turns):
        """Fibers ``begin`` ... of the next chunk: their packed ``offsets`` (from
        0), ``xyz``, ``arc`` and ``turns`` (pack_winding_geometry). Returns the
        crossings completed (a, b, t)."""
        from vc_object_store import PackedWindingGeometry
        from fiber_solve_inputs import SEAM_ANGLE
        k = begin // self.chunk
        if begin != k * self.chunk or k != self.next_chunk:
            raise ValueError(f'fiber chunk at {begin} out of order')
        self.next_chunk += 1
        end = begin + len(offsets) - 1
        geometry = PackedWindingGeometry(
            np.ascontiguousarray(offsets, dtype=np.int64), np.ascontiguousarray(arc, dtype=np.float64),
            np.ascontiguousarray(xyz, dtype=np.float64), np.ascontiguousarray(turns, dtype=np.int64),
            self.axis, SEAM_ANGLE, self.handedness)

        def sample(owners, arcs):
            got = geometry.samples(np.ascontiguousarray(owners - begin, dtype=np.int64),
                                   np.ascontiguousarray(arcs, dtype=np.float64), WORKERS)
            return np.asarray(got['xyz']), np.asarray(got['turn'])

        done = []
        # Crossings whose first fiber is here: both anchors here complete now,
        # the others wait, with this anchor, for the other fiber's chunk.
        rows = np.arange(self.offsets[k], self.offsets[k + 1], dtype=np.int64)
        a, b = self.a[rows], self.b[rows]
        first_a = (a >= begin) & (a < end)
        here = first_a & (b >= begin) & (b < end)
        if here.any():
            sa, sb = sample(a[here], self.arc_a[rows[here]]), sample(b[here], self.arc_b[rows[here]])
            done.append(self._complete(rows[here], sa[0], sa[1], sb[0], sb[1]))
        waiting = ~here
        if waiting.any():
            rows, first_a, a, b = rows[waiting], first_a[waiting], a[waiting], b[waiting]
            first = np.where(first_a, a, b)
            xyz_first, turn_first = sample(first, np.where(first_a, self.arc_a[rows], self.arc_b[rows]))
            if len(turn_first) and np.abs(turn_first).max() >= 2 ** 31:
                raise ValueError('anchor turn outside int32')
            later = np.where(first_a, b, a) // self.chunk
            order = np.argsort(later, kind='stable')
            bounds = np.flatnonzero(np.diff(later[order])) + 1
            for group in np.split(order, bounds):
                self.pending.setdefault(int(later[group[0]]), []).append(
                    (rows[group].astype(np.int32), xyz_first[group],
                     turn_first[group].astype(np.int32), first_a[group]))
        # Crossings waiting for this chunk.
        for rows, xyz_first, turn_first, first_a in self.pending.pop(k, []):
            rows = rows.astype(np.int64)
            second = np.where(first_a, self.b[rows], self.a[rows])
            xyz_second, turn_second = sample(
                second, np.where(first_a, self.arc_b[rows], self.arc_a[rows]))
            column = first_a[:, None]
            done.append(self._complete(
                rows, np.where(column, xyz_first, xyz_second), np.where(first_a, turn_first, turn_second),
                np.where(column, xyz_second, xyz_first), np.where(first_a, turn_second, turn_first)))
        if not done:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        return tuple(np.concatenate([part[i] for part in done]) for i in range(3))

    def finish(self):
        """Refuses crossings never completed (a chunk not added)."""
        left = sum(len(part[0]) for parts in self.pending.values() for part in parts)
        if left or self.next_chunk < len(self.offsets) - 1:
            raise ValueError(f'{left:,} crossings never completed: fiber chunks missing')


def _trim_heap():
    """Hand the heap's free pages back to the system (glibc's malloc_trim; a
    no-op elsewhere): the native measurement read frees its buffers and its
    SQLite page caches in its worker threads' arenas, where they would
    otherwise stay resident beside what the fiber loop allocates next."""
    import ctypes
    import ctypes.util
    try:
        trim = getattr(ctypes.CDLL(ctypes.util.find_library('c')), 'malloc_trim', None)
    except (OSError, TypeError):
        return
    if trim is not None:
        trim(0)


class SolveCut:
    """The constraint cut (module steps 1-3) as read_winding_solve reads the
    run's fibers: constructed before its fiber loop (the measurements are
    read), add_chunk for every chunk of fibers in order (their packed whole
    geometry), finish after it. ``consumers`` take every crossing's fiber
    indices and violation (ComponentCut.add); the first is the cut's."""

    def __init__(self, run_store_path, run_uuid, settings, fiber_uuid, volume_uuid, family,
                 selected_winding, component, axis_xyz, handedness, cut_turns, chunk_fibers,
                 excluded=0, streamed=None):
        import time
        from vc_object_store import CollectionReader
        started = time.perf_counter()
        self.run_uuid, self.settings, self.excluded = run_uuid, dict(settings), int(excluded)
        self.family, self.axis_xyz, self.handedness = family, axis_xyz, handedness
        self.selected_winding = np.asarray(selected_winding, dtype=np.float64)
        self.cut_turns = float(cut_turns)
        self.consumers = [ComponentCut(component, cut_turns)]
        enclosures = float(self.settings.get('weight_enclosure', 0.0)) > 0
        if streamed is None:
            streamed = streaming_available() and not enclosures
        self.streamed = bool(streamed)
        with CollectionReader(run_store_path) as reader:
            if self.streamed:
                read = int(self.settings.get('automatic_read', 0))
                measured = StreamedCrossings.read_store(
                    reader, run_uuid, self.settings, fiber_uuid, volume_uuid, family,
                    ranges=max(1, -(-read // RANGE_ROWS)))
            else:
                self.measurements = read_measurements(reader, run_uuid, self.settings, fiber_uuid,
                                                      volume_uuid)
                self.packed = []
        if self.streamed:
            # Ordered once the reader (its page caches) is closed.
            _trim_heap()
            self.crossings = StreamedCrossings(measured[0], len(fiber_uuid), axis_xyz, handedness,
                                               chunk_fibers, measured[1], measured[2])
            del measured
        _trim_heap()
        self.seconds = time.perf_counter() - started

    def _score(self, a, b, target):
        v = violation(self.selected_winding, a, b, target)
        for consumer in self.consumers:
            consumer.add(a, b, v)

    def add_chunk(self, begin, offsets, xyz, arc, turns):
        """The chunk's fibers from ``begin``: packed ``offsets`` (from 0), XYZ,
        arc and turns (pack_winding_geometry)."""
        import time
        started = time.perf_counter()
        if self.streamed:
            a, b, target = self.crossings.add_chunk(begin, offsets, xyz, arc, turns)
            self._score(a, b, target)
            del a, b, target
            # Each chunk's transients come from the heap, not fresh mappings;
            # handed back, they do not pile up beside the waiting anchors.
            _trim_heap()
        else:
            self.packed.append([np.diff(offsets), xyz, arc, turns])
        self.seconds += time.perf_counter() - started

    def finish(self):
        """The fit ``component`` per fiber, the log ``lines`` and the checkpoint
        ``identity``."""
        import time
        started = time.perf_counter()
        if self.streamed:
            self.crossings.finish()
            lines = crossing_lines(self.crossings.read, self.crossings.used, self.settings,
                                   self.excluded)
            del self.crossings
        else:
            packed = self.packed

            def take(column, dtype, shape=(0,)):
                # One column at a time, each chunk's part released once joined.
                if not packed:
                    return np.zeros(shape, dtype)
                joined = np.ascontiguousarray(np.concatenate([part[column] for part in packed]),
                                              dtype=dtype)
                for part in packed:
                    part[column] = None
                return joined

            counts = take(0, np.int64)
            geometry = (np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                        take(2, np.float64), take(1, np.float64, (0, 3)), take(3, np.int64))
            packed.clear()
            self.measurements['fibers_excluded'] = self.excluded
            a, b, target, lines = build_crossings(self.measurements, self.family, geometry,
                                                  self.axis_xyz, self.handedness)
            del geometry
            self._score(a, b, target)
            del a, b, target
        component, line = self.consumers[0].finish()
        self.seconds += time.perf_counter() - started
        return {'component': component, 'lines': lines + [f'{line} ({self.seconds:.1f}s)'],
                'identity': {'turns': self.cut_turns,
                             'components_sha256': partition_sha256(component)}}
