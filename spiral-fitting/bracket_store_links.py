"""Bracket links between auto vertical and manual horizontal fibers, in an object store.

A vertical fiber that sits between two consecutive revolutions of one
horizontal fiber is on the sheet of the inner revolution (see
``bracket_fiber_links.py``, whose detection this uses unchanged). This tool
makes the store's bracket links equal to what that rule gives for the store's
fibers and writes only the differences: a link that is still right is left
exactly as it is, with the control points its anchors name.

    python bracket_store_links.py STORE.vcobj --umbilicus UMB.json --volume ID --report R.json   # plan, writes nothing
    python bracket_store_links.py STORE.vcobj --umbilicus UMB.json --volume ID --report R.json --apply

``--volume`` names the volume the umbilicus belongs to (its fit-voxel frame);
every fiber must declare that volume and one scale factor, from which stored
coordinates are converted.

The rule (the strict one used for PHerc0332): an auto vertical (file name
``auto_*``) bracketed by a manual horizontal, radial gap 10-45 fit voxels,
clearance of at least 4 voxels on both sides, one link per pair (the widest
clearance), no link for a pair that already shares an applicable ordinary
link, none inside a ``gap`` span. Only the span between a fiber's outermost
control points is used; the tails beyond them never are.

Links it makes are ``fiber_branch`` relationships, pending, with
``meta.detector.name == "fiber-bracket"``. Each anchor names a control point by
its stable ID, so a control point is inserted at an anchor that has none: at
the line point's exact coordinates, with a new ID from this tool's own band
(at least ``2**48``, and the store's next free ID once that is higher)
and the span descriptor of the span it splits. Nothing else of a fiber is changed, no relationship is edited in
place (a link that must change is removed and a new one added), and a bracket
link a person approved or rejected is never touched.

Bracket links made before this tool existed (ingested from fiber files, with
no detector metadata) are recognised only from the report of the run that
made them:

    python bracket_store_links.py STORE.vcobj --umbilicus UMBILICUS.json --volume VOLUME \
        --remove-legacy --legacy-report OLD.json --legacy-author IMPORTER --legacy-through COMMIT \
        [--hosted SNAPSHOT.vcobj] --manifest M.json [--apply]

A link the import removed and added again under its UUID is recognised when
the store's history shows that IMPORTER wrote every version of it by COMMIT,
each time the same link. ``--expect M.json`` then makes a later ``--apply``
stop before writing unless it would re-make exactly those links on the fibers
that have not changed since.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import click
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bracket_fiber_links as bfl  # noqa: E402
from umbilicus import json_umbilicus_z_to_yx  # noqa: E402

DETECTOR = 'fiber-bracket'
DETECTOR_VERSION = 1
# The rule's parameters (fit voxels; fit_scale is fit voxels per volume voxel).
PARAMETERS = dict(theta_bin=0.005, z_tolerance=15.0, min_gap=10.0, max_gap=45.0, margin=4.0,
                  fit_scale=0.25, min_z_fraction=0.8, min_auto_certainty=0.5)
# Control points this tool inserts take IDs from here up, away from the small
# numbers a store hands out itself (the next free ID above its largest).
ID_BAND = 1 << 48
ID_LIMIT = 1 << 62
LEGACY_META = {'adjacent': False, 'source_import': 'object-source'}


class BracketStoreError(RuntimeError):
    pass


@dataclass
class StoreFiber:
    uuid: str
    key: str                 # the fiber's file name: what the rule and its reports call it
    version: int
    reference: dict
    revision: str
    ids: np.ndarray          # stable control-point IDs, in order
    controls: np.ndarray     # (n, 3) stored x y z
    line: np.ndarray         # (m, 3) stored x y z
    tags: tuple = ()
    approval: str = 'pending'
    record: dict = field(default=None)
    fiber: object = field(default=None)  # bracket_fiber_links.Fiber, None when detection cannot use it

    @property
    def auto(self) -> bool:
        return self.key.startswith('auto_')


def fiber_key(record: dict) -> str:
    source = (record.get('meta') or {}).get('source') or {}
    return source.get('filename') or f"{record['name']}.json"


def _arrays(store, revision: dict):
    result = {}
    for array in revision['arrays']:
        if array['name'] in ('control_points', 'line_points', 'control_point_ids'):
            data = store.read_geometry_array(revision['uuid'], array['name'])
            result[array['name']] = np.frombuffer(data, dtype=np.dtype(array['dtype'])).reshape(array['shape'])
    missing = {'control_points', 'line_points', 'control_point_ids'} - set(result)
    if missing:
        raise BracketStoreError(f"geometry {revision['uuid']} has no {sorted(missing)} array")
    return result


def read_fiber(store, record: dict, umbilicus, parameters: dict, coordinate_scale: float) -> StoreFiber:
    """``coordinate_scale`` is fit voxels per stored unit (fiber_frame)."""
    from vc_object_store import fiber_hv_classification, object_reference

    revision = store.current_geometry(record['uuid'])
    if revision is None:
        raise BracketStoreError(f"fiber {record['uuid']} ({record.get('name')}) has no geometry")
    arrays = _arrays(store, revision)
    meta = record.get('meta') or {}
    source = meta.get('source') or {}
    key = fiber_key(record)
    item = StoreFiber(
        uuid=record['uuid'], key=key, version=int(record['version']), reference=object_reference(record),
        revision=revision['uuid'], ids=arrays['control_point_ids'].astype(np.int64),
        controls=arrays['control_points'].astype(np.float64), line=arrays['line_points'].astype(np.float64),
        tags=tuple(record.get('tags') or ()), approval=record['approval_state'], record=record)
    hv = source.get('hv_classification') or {}
    if record.get('fiber') is not None:
        hv = fiber_hv_classification(hv, record['fiber']['family'], record['fiber']['manual_family'])
    # `data` carries only what duplicate handling reads; gap spans are filled
    # in for the fibers of candidate links (set_gap_segments).
    item.fiber = bfl.fiber_from_arrays(
        key, {k: source[k] for k in ('username', 'started_at', 'sequence') if k in source},
        item.line, item.controls, hv, umbilicus, gap_segments=(),
        coordinate_scale=coordinate_scale, min_z_fraction=parameters['min_z_fraction'],
        min_auto_certainty=parameters['min_auto_certainty'])
    return item


def fiber_frame(records, volume: str, parameters: dict) -> float:
    """Fit voxels per stored unit, from the frame every fiber must declare:
    the given volume and one scale factor (stored = volume voxel x factor)."""
    frames = set()
    for record in records:
        frame = (record.get('meta') or {}).get('coordinates') or {}
        scale = frame.get('scale_factor')
        frames.add((frame.get('volume_uuid'), None if scale is None else float(scale)))
    if len(frames) != 1:
        raise BracketStoreError(f'the fibers declare different coordinates (volume, scale factor): {sorted(frames, key=str)}')
    declared, scale = next(iter(frames))
    if declared != volume or not scale or scale <= 0:
        raise BracketStoreError(f'the fibers declare volume {declared!r} at scale factor {scale}; the umbilicus is for {volume!r}')
    return parameters['fit_scale'] / scale


def load_fibers(store, umbilicus, parameters: dict, volume: str):
    """({key: StoreFiber} of the store's live fibers in name order, as the
    file form of the rule lists a folder; fit voxels per stored unit)."""
    records = store.select_objects(object_kind='fiber')
    coordinate_scale = fiber_frame(records, volume, parameters) if records else None
    fibers = {}
    for record in records:
        item = read_fiber(store, record, umbilicus, parameters, coordinate_scale)
        if item.key in fibers:
            raise BracketStoreError(f'two live fibers are named {item.key}: {fibers[item.key].uuid} and {item.uuid}')
        fibers[item.key] = item
    return dict(sorted(fibers.items())), coordinate_scale


def control_annotations(store, item: StoreFiber):
    """The control points' annotations as stored, one per point (a row may be
    None), or None when none are stored."""
    annotations = store.geometry_point_annotations(item.revision, 'control_points')
    if annotations is None:
        return None
    if len(annotations) != len(item.ids):
        raise BracketStoreError(f'fiber {item.key}: {len(annotations)} annotations for {len(item.ids)} control points')
    return list(annotations)


def set_gap_segments(store, item: StoreFiber):
    # Every stored `gap` span tag counts. (The file form of the rule reads them only
    # from format-4 documents; a store does not record a document's original format.)
    annotations = control_annotations(store, item) or []
    item.fiber.gap_segments = frozenset(
        k for k, a in enumerate(annotations) if 'gap' in (((a or {}).get('segment_to_next') or {}).get('tags') or []))


def first_line_index(line: np.ndarray, index: int) -> int:
    """The first line point with the coordinates of line[index]: the index a
    control point placed there maps back to. It differs from ``index`` only
    when the line repeats a position."""
    return int(((line - line[index]) ** 2).sum(axis=1).argmin())


def control_of_line_index(item: StoreFiber, line_index: int):
    """Ordinal of the control point at a line index, or None."""
    found = np.flatnonzero(item.fiber.control_line_indices == line_index)
    return int(found[0]) if len(found) else None


# ---------------------------------------------------------------------------
# The store's branch links
# ---------------------------------------------------------------------------

def is_marked(edge: dict) -> bool:
    detector = (edge.get('meta') or {}).get('detector')
    return isinstance(detector, dict) and detector.get('name') == DETECTOR


def is_adjacent(edge: dict) -> bool:
    return bool((edge.get('meta') or {}).get('adjacent'))


def anchor_line_index(item: StoreFiber, anchor: dict):
    """Line index of the control point a branch anchor names, or None when it
    names no single control point of this fiber."""
    from vc_object_store import fiber_branch_control_index

    try:
        control = fiber_branch_control_index([int(v) for v in item.ids], anchor)
    except RuntimeError:
        return None
    return int(item.fiber.control_line_indices[control])


def anchor_for(item: StoreFiber, line_index: int, point_id: int) -> dict:
    return {'points': [{'array': 'control_point_ids', 'index': [int(point_id)]}],
            'position': [float(v) for v in item.line[line_index]],
            'direction': bfl.unit_tangent(item.line, line_index)}


def link_matches(edge: dict, fibers: dict, link) -> bool:
    """Whether a stored branch link is the planned link: same two fibers, each
    anchor naming the control point at the planned line point with that
    point's exact position and tangent."""
    ends = {edge['a']: edge['a_anchor'], edge['b']: edge['b_anchor']}
    for key, line_index in ((link.vertical, link.vertical_line_index), (link.horizontal, link.horizontal_line_index)):
        item = fibers[key]
        anchor = ends.get(item.uuid)
        if anchor is None or anchor_line_index(item, anchor) != line_index:
            return False
        point_id = anchor['points'][0]['index'][0]
        wanted = anchor_for(item, line_index, point_id)
        if list(anchor.get('position') or ()) != wanted['position'] or \
                list(anchor.get('direction') or ()) != wanted['direction']:
            return False
    return True


@dataclass
class Links:
    marked: dict            # (vertical key, horizontal key) -> [pending marked edges]
    reviewed: set           # pairs with a marked link a person approved or rejected
    ordinary: dict          # sorted pair of keys -> [ordinary, non-adjacent, unmarked edges]
    applicable: set         # uuids of applicable branch links
    edges: list


def read_links(store, fibers: dict[str, StoreFiber]) -> Links:
    key_of = {item.uuid: item.key for item in fibers.values()}
    edges = store.select_edges(edge_kind='fiber_branch')
    applicable = {e['uuid'] for e in store.select_edges(edge_kind='fiber_branch', applicable_only=True, fields=['uuid'])}
    links = Links(marked=defaultdict(list), reviewed=set(), ordinary=defaultdict(list), applicable=applicable, edges=edges)
    for edge in edges:
        if edge['a'] not in key_of or edge['b'] not in key_of or is_adjacent(edge):
            continue
        a, b = fibers[key_of[edge['a']]], fibers[key_of[edge['b']]]
        if is_marked(edge):
            vertical, horizontal = (a, b) if a.auto else (b, a)
            pair = (vertical.key, horizontal.key)
            if edge['approval_state'] == 'pending':
                links.marked[pair].append(edge)
            else:
                links.reviewed.add(pair)
        else:
            links.ordinary[tuple(sorted((a.key, b.key)))].append(edge)
    return links


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def wanted_links(store, fibers: dict[str, StoreFiber], links: Links, parameters: dict):
    """(links, skipped): the bracket rule's links for the store's fibers, one
    per pair, sorted, and those left out because an anchor's line position is
    repeated."""
    usable = {key: item.fiber for key, item in fibers.items() if item.fiber is not None}
    bfl.drop_duplicate_copies(usable)
    # Auto verticals against manual horizontals; detection treats every pair
    # on its own, so leaving the other fibers out changes nothing but the time.
    candidates = {key: f for key, f in usable.items()
                  if (f.tag == 'V' and key.startswith('auto_')) or (f.tag == 'H' and not key.startswith('auto_'))}
    found = bfl.find_bracket_links(
        candidates, theta_bin=parameters['theta_bin'], z_tolerance=parameters['z_tolerance'],
        min_gap=parameters['min_gap'], max_gap=parameters['max_gap'], margin=parameters['margin'])
    found = [l for l in found if l.vertical.startswith('auto_') and not l.horizontal.startswith('auto_')]
    # An ordinary link recorded against older geometry is not one the fitter uses.
    linked = {pair for pair, edges in links.ordinary.items() if any(e['uuid'] in links.applicable for e in edges)}
    linked |= {tuple(sorted(pair)) for pair in links.reviewed}
    found = bfl.drop_already_linked(found, usable, existing=linked)
    for key in {l.vertical for l in found} | {l.horizontal for l in found}:
        set_gap_segments(store, fibers[key])
    found = bfl.drop_links_inside_gap_spans(found, usable)
    best = bfl.best_link_per_pair(found)
    # A control point at a repeated line position could not be told from one
    # at the earlier point with those coordinates: such a link is not made.
    repeated = [l for l in best
                if first_line_index(fibers[l.vertical].line, l.vertical_line_index) != l.vertical_line_index or
                first_line_index(fibers[l.horizontal].line, l.horizontal_line_index) != l.horizontal_line_index]
    return [l for l in best if l not in repeated], repeated


def link_row(link, uuid=None) -> dict:
    row = dict(link.__dict__)
    if uuid:
        row['uuid'] = uuid
    return row


def plan(fibers, links: Links, wanted):
    """(equal, add, remove): wanted links a stored pending bracket link already
    is, wanted links to add, and stored pending bracket links to remove."""
    equal, add, remove = [], [], []
    wanted_pairs = set()
    for link in wanted:
        pair = (link.vertical, link.horizontal)
        wanted_pairs.add(pair)
        kept = None
        for edge in links.marked.get(pair, []):
            if kept is None and edge['uuid'] in links.applicable and link_matches(edge, fibers, link):
                kept = edge
            else:
                remove.append((pair, edge))
        if kept is None:
            add.append(link)
        else:
            equal.append((link, kept))
    for pair, edges in links.marked.items():
        if pair not in wanted_pairs:
            remove.extend((pair, edge) for edge in edges)
    return equal, add, remove


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def split_annotation(previous: dict | None) -> dict:
    """Annotation of a control point inserted after ``previous``: a copy of
    the span descriptor of the span it splits. Control tags are the point's
    own and are not copied."""
    segment = (previous or {}).get('segment_to_next')
    if not isinstance(segment, dict):
        return {} if segment is None else {'segment_to_next': json.loads(json.dumps(segment))}
    segment = json.loads(json.dumps(segment))
    if 'gap' in (segment.get('tags') or []):
        raise BracketStoreError('a control point cannot be inserted inside a gap span')
    return {'segment_to_next': segment}


def next_point_id(store, item: StoreFiber) -> int:
    """An ID for a new control point: the store's next free ID for the fiber
    (above every ID its geometry ever held, deleted ones included), and in
    this tool's band."""
    return max(ID_BAND, store.next_geometry_point_id(item.uuid, 'control_points'))


def insert_control_points(store, tx, item: StoreFiber, line_indices) -> dict:
    """Insert a control point at each line index that has none; returns
    {line index: stable point ID} for all of them. Existing points keep their
    IDs, coordinates and annotations."""
    result, missing = {}, []
    for line_index in sorted(set(line_indices)):
        control = control_of_line_index(item, line_index)
        if control is None:
            missing.append(line_index)
        else:
            result[line_index] = int(item.ids[control])
    if not missing:
        return result
    indices = item.fiber.control_line_indices
    span = (int(indices[0]), int(indices[-1]))
    annotations = control_annotations(store, item)
    # Read before this transaction's first edit; the IDs after it follow on.
    next_id = next_point_id(store, item)
    # Highest first, so the positions of the earlier insertions stay valid.
    for k, line_index in enumerate(sorted(missing, reverse=True)):
        if not span[0] < line_index < span[1]:
            raise BracketStoreError(f'fiber {item.key}: line index {line_index} is outside the control span {span}')
        point_id, next_id = next_id, next_id + 1
        if point_id >= ID_LIMIT:
            raise BracketStoreError(f'fiber {item.key}: control-point IDs exhausted')
        position = int(np.searchsorted(indices, line_index))  # the first control point after it
        edit = {'array': 'control_points', 'start': position, 'erase_count': 0,
                'parts': [{'count': 1, 'ids': [point_id], 'data': struct.pack('<3d', *item.line[line_index])}]}
        if annotations is not None:
            annotations = annotations[:position] + [split_annotation(annotations[position - 1])] + annotations[position:]
            edit['transformed_annotations'] = annotations
        # A transaction moves the object one version on, with its first edit.
        tx.edit_geometry_sequence(item.uuid, edit, item.version if k == 0 else item.version + 1)
        result[line_index] = point_id
    # The record's summary follows the points, and a structural edit resets
    # the fiber's approval: state both as they should be.
    record = dict(item.record, fiber=dict(item.record['fiber'], control_point_count=len(item.ids) + len(missing)))
    tx.upsert_object(record)
    if item.approval != 'pending':
        tx.set_approval(item.uuid, item.approval)
    return result


def link_meta(parameters: dict) -> dict:
    return {'adjacent': False,
            'detector': {'name': DETECTOR, 'version': DETECTOR_VERSION, 'parameters': dict(sorted(parameters.items()))}}


def incident_state(store, uuids):
    """{link uuid: (version, applicable)} of the branch links at these fibers."""
    edges = store.select_edges(edge_kind='fiber_branch', endpoint_uuids=sorted(uuids), fields=['uuid', 'version'])
    applicable = {e['uuid'] for e in store.select_edges(
        edge_kind='fiber_branch', endpoint_uuids=sorted(uuids), applicable_only=True, fields=['uuid'])}
    return {e['uuid']: (e['version'], e['uuid'] in applicable) for e in edges}


def apply_horizontal(store, fibers, rule, horizontal: str, add, remove, sequence: int):
    """One checked transaction: the control points this horizontal's new
    links need in, its stale links out, the new links in. ``rule`` is
    (umbilicus, parameters, coordinate scale) as the fibers were read with;
    ``sequence`` is the store's commit sequence as the plan read it (after
    this tool's own commits): any other commit since then stops the write.
    Returns the new links' uuids, in the order of ``add``, and this
    transaction's commit sequence; stops if another writer has committed by
    the time the result was read back."""
    touched = sorted({horizontal} | {l.vertical for l in add})
    ends = {horizontal} | {l.vertical for l in add} | {pair[0] for pair, _ in remove}
    before = incident_state(store, [fibers[key].uuid for key in ends])
    needs = defaultdict(set)
    for link in add:
        needs[link.vertical].add(link.vertical_line_index)
        needs[link.horizontal].add(link.horizontal_line_index)
    removed = {edge['uuid'] for _, edge in remove}
    created, point_ids = [], {}
    with store.write(expected_versions={fibers[key].uuid: fibers[key].reference for key in sorted(ends)},
                     expected_commit_sequence=sequence) as tx:
        # Geometry first: an edit names the version it applies to, and the
        # relationship changes below revise their endpoints.
        for key in touched:
            point_ids[key] = insert_control_points(store, tx, fibers[key], needs[key])
        for uuid in sorted(removed):
            tx.remove_edge(uuid)
        for link in add:
            h, v = fibers[link.horizontal], fibers[link.vertical]
            created.append(tx.add_edge({
                'kind': 'fiber_branch', 'a': h.uuid, 'b': v.uuid,
                'a_anchor': anchor_for(h, link.horizontal_line_index, point_ids[h.key][link.horizontal_line_index]),
                'b_anchor': anchor_for(v, link.vertical_line_index, point_ids[v.key][link.vertical_line_index]),
                'meta': link_meta(rule[1]), 'tags': []}))
    committed = tx.receipt['commit_sequence']
    after = incident_state(store, [fibers[key].uuid for key in ends])
    # Links that stay must be exactly as they were, and still apply if they did.
    for uuid, (version, applicable) in before.items():
        if uuid in removed:
            continue
        if uuid not in after or after[uuid][0] != version or (applicable and not after[uuid][1]):
            raise BracketStoreError(
                f'link {uuid} at {horizontal} changed while its fibers were edited: was version {version}, '
                f'applicable {applicable}; now {after.get(uuid)}. Stop and inspect the store.')
    for uuid in created:
        if uuid not in after or not after[uuid][1]:
            raise BracketStoreError(f'new link {uuid} at {horizontal} is not applicable. Stop and inspect the store.')
    by_uuid = {r['uuid']: r for r in store.select_objects(object_kind='fiber', object_uuids=[fibers[k].uuid for k in sorted(ends)])}
    for key in sorted(ends):
        fresh = read_fiber(store, by_uuid[fibers[key].uuid], rule[0], rule[1], rule[2])
        # A fiber the rule could not use before (only its stale links were removed) stays so.
        if fresh.fiber is None and fibers[key].fiber is not None:
            raise BracketStoreError(f'fiber {key} is unusable after the edit. Stop and inspect the store.')
        fibers[key] = fresh
    # The checks and the fibers above were read after the commit. They, and the rest
    # of the plan, hold only if nobody else has committed since this transaction.
    if store.status()['commit_sequence'] != committed:
        raise BracketStoreError(
            f'another writer committed to the store while {horizontal} was written (commit {committed}). '
            'Its links are in; run again for a fresh plan.')
    return created, committed


def stale_control_points(fibers, edges) -> dict:
    """{key: count} of this tool's control points that no branch link names."""
    named = defaultdict(set)
    for edge in edges:
        for end, anchor in ((edge['a'], edge.get('a_anchor')), (edge['b'], edge.get('b_anchor'))):
            for point in (anchor or {}).get('points') or []:
                if point.get('array') == 'control_point_ids':
                    named[end].update(int(v) for v in point['index'])
    result = {}
    for key, item in fibers.items():
        count = sum(1 for v in item.ids if int(v) >= ID_BAND and int(v) not in named[item.uuid])
        if count:
            result[key] = count
    return result


# ---------------------------------------------------------------------------
# Links made before this tool
# ---------------------------------------------------------------------------

def span_digest(item: StoreFiber) -> str:
    """What the rule reads of a fiber's shape: its line points and control span."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(item.line).tobytes())
    h.update(struct.pack('<2q', *item.fiber.span))
    return h.hexdigest()


def same_json(a, b) -> bool:
    """Equal as JSON values: unlike ``==``, false is not 0 and 1 is not 1.0."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


class LinkHistory:
    """Who wrote each version of the store's links, from its change feed."""

    # What a version of a link says, apart from who wrote it and when.
    CONTENT = ('kind', 'a', 'b', 'a_anchor', 'b_anchor', 'meta', 'tags', 'approval_state')

    def __init__(self, store, uuids):
        self.store, self.uuids, self.status, self.versions = store, frozenset(uuids), store.status(), None

    def read(self):
        """{link uuid: [(version, commit, author, removed)]} for ``uuids``."""
        versions = defaultdict(list)
        cursor = {'store': self.status['store'], 'generation': self.status['generation'],
                  'sequence': self.status['feed_start']}
        while self.status['history_enabled']:
            page = self.store.changes_since(cursor, 1 << 16)
            if not page['cursor_valid']:
                raise BracketStoreError('the store changed while its history was read')
            for commit in page['commits']:
                for change in commit['changes']:
                    if change['kind'] == 'relationship' and change['uuid'] in self.uuids:
                        versions[change['uuid']].append(
                            (change['version'], commit['sequence'], commit['author'], change['deleted']))
            if not page['more']:
                break
            cursor = page['next']
        return versions

    def changed(self, edge: dict, author: str, through: int):
        """None when the history holds every version of the link, each written
        by ``author`` no later than commit ``through``, and each either removes
        the link or holds it exactly as it is now; otherwise what is not so."""
        if self.versions is None:
            self.versions = self.read()
        versions = sorted(self.versions.get(edge['uuid'], []))
        if [v[0] for v in versions] != list(range(1, edge['version'] + 1)):
            return f"the store's history does not hold all {edge['version']} versions of the link"
        for version, commit, who, removed in versions:
            if who != author or commit > through:
                return f'version {version} by {who} at commit {commit}'
            if removed:
                continue
            revision = self.store.relationship_at_version(self.status['store'], self.status['generation'], edge['uuid'], version)
            if revision is None:
                return f"the store's history does not hold version {version} of the link"
            if any(not same_json(revision['record'].get(k), edge.get(k)) for k in self.CONTENT):
                return f'version {version} was not the link as it is now'
        return None


def legacy_links(fibers, links: Links, report: dict, author: str, through: int, hosted_uuids=frozenset(), history=None):
    """(found, ambiguous, absent) against the report of the run that made the
    old bracket links. ``found`` pairs each reported link with its stored
    link: the pair's only ordinary link, pending, never changed since the
    import by ``author`` created it no later than commit ``through`` (the end
    of that import), with the import's metadata and anchors on the reported
    line points. An import that removed the link and put it back under the
    same UUID left several versions of it: ``history`` (a LinkHistory) must
    then show that the import wrote every one, and each time the same link.
    Nothing stored says a link came from the bracket run, so a
    link is taken for one only when every one of these holds. ``ambiguous`` lists reported pairs whose stored
    links are not provably that; ``absent`` those with a missing fiber or no
    link."""
    found, ambiguous, absent = [], [], []
    for row in report['links']:
        link = bfl.PlannedLink(**{k: row[k] for k in bfl.PlannedLink.__dataclass_fields__})
        pair = tuple(sorted((link.vertical, link.horizontal)))
        usable = all(key in fibers and fibers[key].fiber is not None for key in pair)
        edges = links.ordinary.get(pair, []) if usable else []
        if not edges:
            absent.append(link_row(link))
            continue
        why = None
        if len(edges) != 1:
            why = f'{len(edges)} ordinary links join the pair'
        elif (link.vertical, link.horizontal) in links.marked or (link.vertical, link.horizontal) in links.reviewed:
            why = 'the pair also has a marked bracket link'
        elif not (0 <= link.vertical_line_index < len(fibers[link.vertical].line) and
                  0 <= link.horizontal_line_index < len(fibers[link.horizontal].line)):
            why = 'a reported line index is outside the fiber'
        else:
            edge = edges[0]
            link = bfl.PlannedLink(**{
                **link.__dict__,
                'vertical_line_index': first_line_index(fibers[link.vertical].line, link.vertical_line_index),
                'horizontal_line_index': first_line_index(fibers[link.horizontal].line, link.horizontal_line_index)})
            if edge['approval_state'] != 'pending':
                why = f"the link is {edge['approval_state']}"
            elif not same_json(edge.get('meta'), LEGACY_META):
                why = 'the link does not have the import\'s metadata'
            elif edge['created_by'] != author:
                why = f"the link was not left as {author} imported it (by {edge['created_by']}, version {edge['version']})"
            elif edge['commit_sequence'] > through:
                why = f"the link was made at commit {edge['commit_sequence']}, after the import (through {through})"
            elif edge['version'] != 1 and (changed := history.changed(edge, author, through) if history else
                                           'no history to read its earlier versions from'):
                why = f"the link was not left as {author} imported it (version {edge['version']}: {changed})"
            elif edge['uuid'] in hosted_uuids:
                why = 'the hosted store has this link'
            elif not link_matches(edge, fibers, link):
                why = 'its anchors are not the reported line points'
        if why:
            ambiguous.append({**link_row(link), 'links': [e['uuid'] for e in edges], 'why': why})
        else:
            found.append((link, edges[0]))
    return found, ambiguous, absent


def hosted_link_uuids(path: str) -> frozenset:
    from vc_object_store import ObjectStore

    with ObjectStore.open(path, read_only=True) as hosted:
        return frozenset(e['uuid'] for e in hosted.select_edges(edge_kind='fiber_branch', fields=['uuid'], include_retired=True))


def check_expected(fibers, wanted, manifest: dict) -> list[str]:
    """Problems that make the planned links differ from the manifest's on the
    fibers whose line points and control span are what they were."""
    same = {key for key, digest in manifest['fibers'].items()
            if key in fibers and fibers[key].fiber is not None and span_digest(fibers[key]) == digest}
    identity = lambda l: (l['vertical'], l['horizontal'], l['vertical_line_index'], l['horizontal_line_index'])
    old = {identity(l) for l in manifest['links'] if l['vertical'] in same and l['horizontal'] in same}
    horizontals = {l['horizontal'] for l in manifest['links']}
    new = {identity(link_row(l)) for l in wanted
           if l.vertical in same and l.horizontal in same and l.horizontal in horizontals}
    problems = [f'expected link not planned: {l}' for l in sorted(old - new)]
    problems += [f'planned link not expected: {l}' for l in sorted(new - old)]
    return problems


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def check_outputs(stores: dict, outputs: dict, inputs: dict):
    """Refuse an output file that belongs to one of the open ``stores`` (a
    backing database, a journal or lock file, or anything in its artifacts),
    or is an input file, a directory or another output. All three are
    {option: store or path, or None}."""
    def same(a, b):
        return os.path.realpath(a) == os.path.realpath(b) or (os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b))

    outputs = {name: path for name, path in outputs.items() if path}
    for name, path in outputs.items():
        if os.path.isdir(path):
            raise BracketStoreError(f'{name} {path} is a directory')
        for other, store in stores.items():
            try:
                store.validate_export_destination(os.path.abspath(path))
            except RuntimeError as error:
                raise BracketStoreError(f'{name} {path} would overwrite the {other} store: {error}') from error
        for other, input_path in inputs.items():
            if input_path and same(path, input_path):
                raise BracketStoreError(f'{name} {path} would overwrite the {other} input')
        for other, output_path in outputs.items():
            if other != name and same(path, output_path):
                raise BracketStoreError(f'{name} and {other} name the same file: {path}')


def write_json(path, value):
    """Publish a JSON file whole: written beside its destination and renamed
    onto it, so a failure leaves any earlier file there as it was."""
    path = os.path.abspath(path)
    temporary = os.path.join(os.path.dirname(path), f'.{os.path.basename(path)}.{os.getpid()}.tmp')
    with open(temporary, 'xt') as fp:  # never an existing file
        try:
            json.dump(value, fp, indent=1)
            fp.flush()
            os.fsync(fp.fileno())
            os.replace(temporary, path)
        except BaseException:
            os.unlink(temporary)
            raise


def run(store_path, umbilicus_path, volume, *, apply=False, remove_legacy=False, legacy_report=None, legacy_author=None,
        legacy_through=None, hosted=None, manifest=None, expect=None, parameters=None, author='bracket_store_links',
        report_path=None, log=print) -> dict:
    """The command as a function; returns the report. ``report_path`` is where
    the caller will write it: it and ``manifest`` are checked before the store
    is read or anything is written."""
    from vc_object_store import ObjectStore

    parameters = dict(PARAMETERS, **(parameters or {}))
    umbilicus = json_umbilicus_z_to_yx(umbilicus_path)
    with open(umbilicus_path, 'rb') as fp:
        umbilicus_digest = hashlib.sha256(fp.read()).hexdigest()
    report = {'store': os.path.abspath(store_path), 'parameters': parameters, 'volume': volume,
              'umbilicus': {'path': os.path.abspath(umbilicus_path), 'sha256': umbilicus_digest},
              'applied': bool(apply), 'problems': []}
    with ObjectStore.open(store_path, author=author, read_only=not apply) as store:
        outputs = {'--report': report_path, '--manifest': manifest}
        check_outputs({'object': store}, outputs,
                      {'--umbilicus': umbilicus_path, '--legacy-report': legacy_report, '--expect': expect})
        if hosted:
            with ObjectStore.open(hosted, read_only=True) as snapshot:
                check_outputs({'--hosted': snapshot}, outputs, {})
        sequence = store.status()['commit_sequence']
        fibers, coordinate_scale = load_fibers(store, umbilicus, parameters, volume)
        rule = (umbilicus, parameters, coordinate_scale)
        report['coordinate_scale'] = coordinate_scale
        links = read_links(store, fibers)
        report['fibers'] = len(fibers)
        report['unusable_fibers'] = sorted(key for key, item in fibers.items() if item.fiber is None)
        # "Auto" is the file name's `auto_` prefix, as in the rule's file form; the tag is only compared.
        report['auto_tag_disagrees'] = sorted(key for key, item in fibers.items() if ('auto' in item.tags) != item.auto)
        log(f'{len(fibers)} fibers, {len(links.edges)} branch links')

        if remove_legacy:
            with open(legacy_report, 'rt') as fp:
                found, ambiguous, absent = legacy_links(
                    fibers, links, json.load(fp), legacy_author, int(legacy_through),
                    hosted_link_uuids(hosted) if hosted else frozenset(),
                    LinkHistory(store, (e['uuid'] for edges in links.ordinary.values() for e in edges if e['version'] != 1)))
            report.update(mode='remove-legacy', legacy_found=len(found), legacy_ambiguous=ambiguous,
                          legacy_absent=len(absent))
            log(f'old bracket links: {len(found)} recognised, {len(ambiguous)} ambiguous (left alone), '
                f'{len(absent)} reported but not in the store')
            keys = {l.vertical for l, _ in found} | {l.horizontal for l, _ in found}
            out = {'store': report['store'], 'legacy_report': os.path.abspath(legacy_report),
                   'links': [link_row(l, e['uuid']) for l, e in found],
                   'fibers': {key: span_digest(fibers[key]) for key in sorted(keys)}}
            if manifest:
                write_json(manifest, out)
            if apply:
                groups = defaultdict(list)
                for link, edge in found:
                    groups[link.horizontal].append(((link.vertical, link.horizontal), edge))
                for horizontal in sorted(groups):
                    _, sequence = apply_horizontal(store, fibers, rule, horizontal, [], groups[horizontal], sequence)
                report['removed'] = len(found)
            return report

        wanted, repeated = wanted_links(store, fibers, links, parameters)
        equal, add, remove = plan(fibers, links, wanted)
        report.update(
            mode='links', wanted=len(wanted), equal=len(equal), add=[link_row(l) for l in add],
            remove=[{'vertical': pair[0], 'horizontal': pair[1], 'uuid': edge['uuid']} for pair, edge in remove],
            reviewed_pairs=sorted(map(list, links.reviewed)), stale_control_points=stale_control_points(fibers, links.edges),
            skipped_repeated_position=[link_row(l) for l in repeated])
        log(f'bracket links wanted: {len(wanted)} ({len({l.vertical for l in wanted})} auto verticals, '
            f'{len({l.horizontal for l in wanted})} manual horizontals); already there: {len(equal)}, '
            f'to add: {len(add)}, to remove: {len(remove)}')
        if expect:
            with open(expect, 'rt') as fp:
                report['problems'] += check_expected(fibers, wanted, json.load(fp))
        for problem in report['problems']:
            log(f'PROBLEM: {problem}')
        if apply and not report['problems']:
            groups = defaultdict(lambda: ([], []))
            for link in add:
                groups[link.horizontal][0].append(link)
            for pair, edge in remove:
                groups[pair[1]][1].append((pair, edge))
            created = {}
            for horizontal in sorted(groups):
                new, sequence = apply_horizontal(store, fibers, rule, horizontal, *groups[horizontal], sequence)
                created.update({(l.vertical, l.horizontal): uuid for l, uuid in zip(groups[horizontal][0], new)})
            for row in report['add']:
                row['uuid'] = created[(row['vertical'], row['horizontal'])]
            report['transactions'] = len(groups)
            log(f'written: {len(add)} added, {len(remove)} removed in {len(groups)} transactions')
        else:
            report['applied'] = False
            log('nothing written')
    return report


@click.command(help=__doc__.split('\n\n')[0])
@click.argument('store', type=click.Path(exists=True))
@click.option('--umbilicus', required=True, type=click.Path(exists=True, dir_okay=False),
              help='Umbilicus JSON (fit voxel coordinates), as the fitter reads it.')
@click.option('--volume', required=True, help="The volume the umbilicus belongs to: the fibers' declared volume id.")
@click.option('--report', type=click.Path(dir_okay=False), help='Write the JSON report here.')
@click.option('--apply', is_flag=True, help='Write the differences (default: plan only).')
@click.option('--remove-legacy', is_flag=True, help='Remove the old bracket links the legacy report lists.')
@click.option('--legacy-report', type=click.Path(exists=True, dir_okay=False),
              help='Report of the bracket run that made the old links (with --remove-legacy).')
@click.option('--legacy-author', help='Author of the import that created the old links (with --remove-legacy).')
@click.option('--legacy-through', type=int,
              help="The store's commit sequence at the end of that import: a later link is not an old one (with --remove-legacy).")
@click.option('--hosted', type=click.Path(exists=True), help='A hosted-store snapshot: its links are never old bracket links.')
@click.option('--manifest', type=click.Path(dir_okay=False), help='Write the recognised old links here (with --remove-legacy).')
@click.option('--expect', type=click.Path(exists=True, dir_okay=False),
              help='A --manifest file: stop unless the plan re-makes its links on unchanged fibers.')
@click.option('--author', default='bracket_store_links', show_default=True)
def main(store, umbilicus, volume, report, apply, remove_legacy, legacy_report, legacy_author, legacy_through, hosted,
         manifest, expect, author):
    if remove_legacy and not (legacy_report and legacy_author and legacy_through is not None):
        raise click.UsageError('--remove-legacy needs --legacy-report, --legacy-author and --legacy-through')
    if not remove_legacy and (legacy_report or legacy_author or legacy_through is not None or hosted or manifest):
        raise click.UsageError('--legacy-report, --legacy-author, --legacy-through, --hosted and --manifest go with --remove-legacy')
    if remove_legacy and expect:
        raise click.UsageError('--expect does not go with --remove-legacy')
    result = run(store, umbilicus, volume, apply=apply, remove_legacy=remove_legacy, legacy_report=legacy_report,
                 legacy_author=legacy_author, legacy_through=legacy_through, hosted=hosted, manifest=manifest, expect=expect,
                 author=author, report_path=report)
    if report:
        write_json(report, result)
    if result['problems'] or result.get('legacy_ambiguous'):
        sys.exit(1)


if __name__ == '__main__':
    main()
