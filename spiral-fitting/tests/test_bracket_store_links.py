"""bracket_store_links on synthetic stores.

The fibers are written as VC3D fiber files and ingested, so the store holds
what a real one does (derived family, span descriptors, stable point IDs), and
the file form of the rule (bracket_fiber_links, as the PHerc0332 work script
drives it) is run on the same files for comparison.

One manual horizontal spirals 2.5 revolutions at z = 1000. Two auto verticals
stand 10 voxels behind its revolutions 0 and 1 at theta = pi; a manual vertical
stands behind revolution 0 at theta = pi/2 (not linked: not auto); a third auto
vertical only reaches the bracket with its tail, beyond its last control point
(not linked: tails are never used).
"""

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

vc_object_store = pytest.importorskip('vc_object_store')

import bracket_fiber_links as bfl  # noqa: E402
import bracket_store_links as bsl  # noqa: E402
import test_bracket_fiber_links as files  # noqa: E402
from umbilicus import json_umbilicus_z_to_yx  # noqa: E402
from vc_object_store import ObjectStore, object_reference  # noqa: E402

H = 'kb_20260101T000000000_000001.json'
V0, V1, V_TAIL = 'auto_00000001.json', 'auto_00000002.json', 'auto_00000003.json'
V_MANUAL = 'kb_20260101T000000000_000002.json'
P = bsl.PARAMETERS


def _vertical(theta, revolution, z0=700.0, z1=1300.0, n=300):
    r = 1000.0 + files.PITCH * (theta / (2 * np.pi) + revolution) + 10.0
    zs = np.linspace(z0, z1, n)
    return np.stack([zs, np.full(n, files.UMB_YX[0] + r * np.sin(theta)),
                     np.full(n, files.UMB_YX[1] + r * np.cos(theta))], axis=1)


def _write(folder, name, zyx, control_every, tag, controls=None):
    doc, indices = files._fiber_doc(zyx, control_every, tag)
    if controls is not None:
        doc['control_points'] = [doc['control_points'][0] | {'position': doc['line_points'][i]} for i in controls]
        doc['control_points'][-1].pop('segment_to_next', None)
    user, started, sequence = (name[:-5].split('_') + ['', ''])[:3] if not name.startswith('auto_') else ('auto', '0', name[5:-5])
    doc.update(username=user, started_at=started, sequence=int(sequence), filename=name)
    with open(folder / name, 'wt') as fp:
        json.dump(doc, fp)
    return doc


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / 'fibers'
    folder.mkdir()
    with open(tmp_path / 'umbilicus.json', 'wt') as fp:
        json.dump({'control_points': [{'x': files.UMB_YX[1], 'y': files.UMB_YX[0], 'z': z, 'score': 100}
                                      for z in (0.0, 5000.0)]}, fp)
    _write(folder, H, files._spiral(0.0, 2.5 * 2 * np.pi, 1000.0, 1000.0, 9000), 400, 'H')
    _write(folder, V0, _vertical(np.pi, 0), 50, 'V')
    _write(folder, V1, _vertical(np.pi, 1), 50, 'V')
    _write(folder, V_MANUAL, _vertical(np.pi / 2, 0), 50, 'V')
    # Line points from z 700 to 1300, control points only up to z ~ 900.
    _write(folder, V_TAIL, _vertical(3 * np.pi / 2, 0), 50, 'V', controls=[0, 50, 100])
    return tmp_path


THROUGH = 1  # the test stores' import is their first commit


def _ingest(dataset, name='store.vcobj', **options):
    path = str(dataset / name)
    with ObjectStore.create(path, author='test', **options) as db:
        result = db.ingest_geometry_source('fiber', str(dataset / 'fibers'), {'volume_uuid': 'v', 'scale_factor': 1})
        assert not result['problems'] and not result['fatal_error'], result
    return path


def _run(dataset, path, **kwargs):
    return bsl.run(path, str(dataset / 'umbilicus.json'), 'v', log=lambda *_: None, **kwargs)


def _file_links(dataset):
    """The rule in its file form, as the PHerc0332 work script runs it."""
    umbilicus = json_umbilicus_z_to_yx(str(dataset / 'umbilicus.json'))
    fibers = bfl.load_fibers(str(dataset / 'fibers'), umbilicus, coordinate_scale=P['fit_scale'],
                             min_z_fraction=P['min_z_fraction'], min_auto_certainty=P['min_auto_certainty'])
    bfl.drop_duplicate_copies(fibers)
    links = bfl.find_bracket_links(fibers, theta_bin=P['theta_bin'], z_tolerance=P['z_tolerance'],
                                   min_gap=P['min_gap'], max_gap=P['max_gap'], margin=P['margin'])
    links = bfl.drop_links_inside_gap_spans(bfl.drop_already_linked(links, fibers), fibers)
    links = [l for l in links if l.vertical.startswith('auto_') and not l.horizontal.startswith('auto_')]
    return fibers, bfl.best_link_per_pair(links)


def _identity(rows):
    return sorted((r['vertical'], r['horizontal'], r['vertical_line_index'], r['horizontal_line_index']) for r in rows)


def _state(path):
    """Content of every fiber and branch link at the head, by uuid."""
    with ObjectStore.open(path, read_only=True) as db:
        fibers = {}
        for record in db.select_objects(object_kind='fiber'):
            revision = db.current_geometry(record['uuid'])
            fibers[bsl.fiber_key(record)] = dict(
                uuid=record['uuid'], version=record['version'], approval=record['approval_state'],
                count=record['fiber']['control_point_count'],
                # What the store keeps of the record besides its versions and the count above.
                record={k: v for k, v in record.items() if k in ('name', 'kind', 'tags', 'meta', 'format_version', 'retired')} |
                       {'fiber': {k: v for k, v in record['fiber'].items() if k != 'control_point_count'}},
                ids=np.frombuffer(db.read_geometry_array(revision['uuid'], 'control_point_ids'), '<i8').tolist(),
                controls=db.read_geometry_array(revision['uuid'], 'control_points'),
                line=db.read_geometry_array(revision['uuid'], 'line_points'),
                annotations=db.geometry_point_annotations(revision['uuid'], 'control_points'))
        edges = {e['uuid']: e for e in db.select_edges(edge_kind='fiber_branch')}
        applicable = {e['uuid'] for e in db.select_edges(edge_kind='fiber_branch', applicable_only=True)}
        return fibers, edges, applicable, db.status()['commit_sequence']


def _anchor(edge, fiber):
    """The edge's anchor at this fiber (the store orders an edge's ends itself)."""
    return edge['a_anchor'] if edge['a'] == fiber['uuid'] else edge['b_anchor']


def _controls(fiber):
    return np.frombuffer(fiber['controls'], '<f8').reshape(-1, 3)


def test_plan_matches_the_file_rule_and_writes_nothing(dataset):
    _, expected = _file_links(dataset)
    assert sorted((l.vertical, l.horizontal) for l in expected) == [(V0, H), (V1, H)]
    path = _ingest(dataset)
    before = _state(path)
    report = _run(dataset, path)
    assert _identity(report['add']) == _identity(l.__dict__ for l in expected)
    assert report['wanted'] == 2 and report['equal'] == 0 and not report['remove'] and not report['applied']
    after = _state(path)
    assert after[3] == before[3] and after[0] == before[0]


def test_apply_writes_marked_links_and_a_second_run_changes_nothing(dataset):
    path = _ingest(dataset)
    fibers0, _, _, _ = _state(path)
    report = _run(dataset, path, apply=True)
    assert report['applied'] and len(report['add']) == 2 and report['transactions'] == 1
    fibers1, edges1, applicable1, sequence1 = _state(path)
    assert set(edges1) == {row['uuid'] for row in report['add']} == applicable1
    for row in report['add']:
        edge = edges1[row['uuid']]
        assert edge['approval_state'] == 'pending'
        assert edge['meta'] == {'adjacent': False, 'detector': {
            'name': 'fiber-bracket', 'version': 1, 'parameters': dict(sorted(P.items()))}}
        assert {edge['a'], edge['b']} == {fibers1[H]['uuid'], fibers1[row['vertical']]['uuid']}
        for key, index in ((H, row['horizontal_line_index']), (row['vertical'], row['vertical_line_index'])):
            fiber, anchor = fibers1[key], _anchor(edge, fibers1[key])
            line = np.frombuffer(fiber['line'], '<f8').reshape(-1, 3)
            point_id = anchor['points'][0]['index'][0]
            # The anchor names a control point that lies exactly on the planned line point.
            assert _controls(fiber)[fiber['ids'].index(point_id)].tolist() == line[index].tolist() == list(anchor['position'])
            assert list(anchor['direction']) == bfl.unit_tangent(line, index)
    for key in (H, V0, V1):
        old, new = fibers0[key], fibers1[key]
        added = [i for i in new['ids'] if i not in old['ids']]
        assert added and all(i >= bsl.ID_BAND for i in added) and new['line'] == old['line']
        assert new['count'] == len(new['ids']) == old['count'] + len(added)
        assert new['record'] == old['record'] and new['record']['format_version'] == 4
        # Every earlier control point keeps its ID, position and annotation, in order.
        kept = [k for k, i in enumerate(new['ids']) if i in old['ids']]
        assert [new['ids'][k] for k in kept] == old['ids']
        assert _controls(new)[kept].tobytes() == old['controls']
        assert [new['annotations'][k] for k in kept] == old['annotations']
        for k, i in enumerate(new['ids']):
            if i in added:  # the span descriptor of the span it splits
                assert new['annotations'][k] == {'segment_to_next': new['annotations'][k - 1]['segment_to_next']}
    for key in (V_MANUAL, V_TAIL):
        assert fibers1[key] == fibers0[key]

    again = _run(dataset, path, apply=True)
    assert again['equal'] == 2 and not again['add'] and not again['remove'] and not again['stale_control_points']
    fibers2, edges2, _, sequence2 = _state(path)
    assert sequence2 == sequence1 and fibers2 == fibers1 and edges2 == edges1


def test_several_control_points_go_into_one_fiber_in_one_transaction(dataset):
    extra = ['auto_00000005.json', 'auto_00000006.json', 'auto_00000007.json']
    for name, (theta, revolution) in zip(extra, ((np.pi / 4, 0), (np.pi / 4, 1), (3 * np.pi / 4, 0))):
        _write(dataset / 'fibers', name, _vertical(theta, revolution), 50, 'V')
    path = _ingest(dataset)
    before = _state(path)[0]
    report = _run(dataset, path, apply=True)
    assert sorted(r['vertical'] for r in report['add']) == sorted([V0, V1, *extra]) and report['transactions'] == 1
    after, edges, applicable, sequence = _state(path)
    assert len(after[H]['ids']) == len(before[H]['ids']) + 5 == after[H]['count']
    assert len(set(after[H]['ids'])) == len(after[H]['ids']) and len(edges) == 5 == len(applicable)
    again = _run(dataset, path, apply=True)
    assert again['equal'] == 5 and not again['add'] and _state(path)[3] == sequence


def test_an_approved_fiber_stays_approved_and_another_writer_stops_the_run(dataset):
    path = _ingest(dataset)
    fibers, _, _, _ = _state(path)
    with ObjectStore.open(path, author='person') as db:
        db.set_approval(fibers[H]['uuid'], 'approved')
        db.set_approval(fibers[V0]['uuid'], 'rejected')
    reviewed = _state(path)[0]
    # A plan read before somebody else's commit must not be written.
    umbilicus = json_umbilicus_z_to_yx(str(dataset / 'umbilicus.json'))
    with ObjectStore.open(path, author='tool') as db:
        sequence = db.status()['commit_sequence']
        loaded, scale = bsl.load_fibers(db, umbilicus, P, 'v')
        wanted, _ = bsl.wanted_links(db, loaded, bsl.read_links(db, loaded), P)
        db.upsert_object({'kind': 'point_collection', 'name': 'somebody else'})
        with pytest.raises(Exception, match='commit'):
            bsl.apply_horizontal(db, loaded, (umbilicus, P, scale), H, wanted, [], sequence)
    assert _state(path)[0] == reviewed
    report = _run(dataset, path, apply=True)
    assert len(report['add']) == 2
    after = _state(path)[0]
    assert (after[H]['approval'], after[V0]['approval'], after[V1]['approval']) == ('approved', 'rejected', 'pending')
    assert after[H]['count'] == len(after[H]['ids']) == len(fibers[H]['ids']) + 2


def test_a_commit_by_another_writer_right_after_the_tools_own_stops_the_run(dataset, monkeypatch):
    path = _ingest(dataset)
    state, calls = bsl.incident_state, []

    def and_somebody_writes(store, uuids):
        calls.append(1)
        if len(calls) == 2:  # the read-back after the transaction
            with ObjectStore.open(path, author='person') as other:
                other.upsert_object({'kind': 'point_collection', 'name': 'somebody else'})
        return state(store, uuids)
    monkeypatch.setattr(bsl, 'incident_state', and_somebody_writes)
    with pytest.raises(bsl.BracketStoreError, match='another writer committed'):
        _run(dataset, path, apply=True)
    monkeypatch.setattr(bsl, 'incident_state', state)
    # What was committed is whole, and a new run has nothing left to do.
    report = _run(dataset, path, apply=True)
    assert report['equal'] == 2 and not report['add'] and not report['remove']


def test_annotations_already_stored_are_written_back_as_stored(dataset):
    # A stored row may be null or empty; the sync tells the two apart, so neither may turn into the other.
    path = _ingest(dataset)
    with ObjectStore.open(path, author='test') as db:
        for record in db.select_objects(object_kind='fiber'):
            if bsl.fiber_key(record) not in (H, V0):
                continue
            annotations = list(db.geometry_point_annotations(db.current_geometry(record['uuid'])['uuid'], 'control_points'))
            annotations[0], annotations[-1] = None, {}
            with db.write(expected_versions={record['uuid']: object_reference(db.object(record['uuid']))}) as tx:
                tx.edit_geometry_sequence(record['uuid'], {'array': 'control_points', 'start': 0, 'erase_count': 0, 'parts': [],
                                                           'transformed_annotations': annotations}, record['version'])
    old = _state(path)[0]
    assert old[H]['annotations'][0] is None and old[H]['annotations'][-1] == {}
    assert len(_run(dataset, path, apply=True)['add']) == 2
    new = _state(path)[0]
    for key in (H, V0):
        kept = [k for k, i in enumerate(new[key]['ids']) if i < bsl.ID_BAND]
        assert len(new[key]['ids']) > len(kept) == len(old[key]['ids'])
        assert [new[key]['annotations'][k] for k in kept] == old[key]['annotations']
        assert new[key]['annotations'][kept[0]] is None and new[key]['annotations'][kept[-1]] == {}


def test_a_store_without_history_gets_its_links_too(dataset):
    path = _ingest(dataset, 'nohistory.vcobj', history_enabled=False)
    report = _run(dataset, path, apply=True)
    assert len(report['add']) == 2
    fibers, edges, applicable, _ = _state(path)
    assert len(edges) == 2 == len(applicable) and min(i for i in fibers[H]['ids'] if i >= bsl.ID_BAND) == bsl.ID_BAND
    assert _run(dataset, path, apply=True)['equal'] == 2
    # A deleted ID is not given out again without history either.
    assert _rewrite_as_a_sync_update_does(path, V0) == [bsl.ID_BAND]
    assert len(_run(dataset, path, apply=True)['add']) == 1
    assert [i for i in _state(path)[0][V0]['ids'] if i >= bsl.ID_BAND] == [bsl.ID_BAND + 1]


def test_an_output_path_that_is_the_store_or_an_input_is_refused_before_anything_is_written(dataset):
    path = _ingest(dataset)
    umbilicus = str(dataset / 'umbilicus.json')
    link = str(dataset / 'link.vcobj')
    os.symlink(path, link)
    digest = lambda name: hashlib.sha256(open(name, 'rb').read()).hexdigest()
    before = digest(path), digest(umbilicus), _state(path)
    for target in (path, link, path + '-wal', path + '.artifacts/report.json', umbilicus, str(dataset)):
        for apply in (False, True):
            with pytest.raises(bsl.BracketStoreError):
                _run(dataset, path, apply=apply, report_path=target)
            with pytest.raises(bsl.BracketStoreError):
                _run(dataset, path, apply=apply, remove_legacy=True, legacy_report=umbilicus, legacy_author='test',
                     legacy_through=THROUGH, manifest=target)
    with pytest.raises(bsl.BracketStoreError):
        _run(dataset, path, remove_legacy=True, legacy_report=umbilicus, legacy_author='test', legacy_through=THROUGH,
             manifest=str(dataset / 'same.json'), report_path=str(dataset / 'same.json'))
    # The hosted snapshot is a store too: its database, journal files and artifacts.
    hosted = _ingest(dataset, 'hosted.vcobj')
    for target in (hosted, hosted + '-wal', hosted + '.artifacts/blob'):
        for name in ('manifest', 'report_path'):
            with pytest.raises(bsl.BracketStoreError):
                _run(dataset, path, remove_legacy=True, legacy_report=umbilicus, legacy_author='test', legacy_through=THROUGH,
                     hosted=hosted, **{name: target})
    # Another name of the store's file (a store with one cannot be opened for writing at all).
    os.link(path, str(dataset / 'hard.vcobj'))
    with pytest.raises(bsl.BracketStoreError):
        _run(dataset, path, report_path=str(dataset / 'hard.vcobj'))
    assert (digest(path), digest(umbilicus), _state(path)) == before and not os.path.exists(dataset / 'same.json')


def test_a_report_is_published_whole_or_not_at_all(dataset, monkeypatch):
    path = _ingest(dataset)
    target = dataset / 'report.json'
    report = _run(dataset, path, report_path=str(target))
    bsl.write_json(str(target), report)
    assert json.loads(target.read_text()) == report
    earlier = target.read_text()

    def fail(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(bsl.json, 'dump', fail)
    with pytest.raises(OSError):
        bsl.write_json(str(target), report)
    monkeypatch.undo()
    # A failure after the bytes are out (the sync, or the rename) leaves the earlier file too.
    for name in ('fsync', 'replace'):
        monkeypatch.setattr(bsl.os, name, fail)
        with pytest.raises(OSError):
            bsl.write_json(str(target), dict(report, changed=True))
        monkeypatch.undo()
    assert target.read_text() == earlier and sorted(p.name for p in dataset.iterdir() if p.name.endswith('.tmp')) == []


def _branch(db, a, b, fibers, *, adjacent=False):
    anchor = lambda f: {'points': [{'array': 'control_point_ids', 'index': [f['ids'][1]]}], 'direction': [1, 0, 0]}
    return db.add_edge({'kind': 'fiber_branch', 'a': fibers[a]['uuid'], 'b': fibers[b]['uuid'],
                        'a_anchor': anchor(fibers[a]), 'b_anchor': anchor(fibers[b]), 'meta': {'adjacent': adjacent}})


def test_an_ordinary_link_blocks_its_pair_and_an_adjacent_link_does_not(dataset):
    path = _ingest(dataset)
    fibers, _, _, _ = _state(path)
    with ObjectStore.open(path, author='person') as db:
        ordinary = _branch(db, V0, H, fibers)
        adjacent = _branch(db, V1, H, fibers, adjacent=True)
    report = _run(dataset, path, apply=True)
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V1, H)]
    _, edges, _, _ = _state(path)
    assert edges[ordinary]['version'] == 1 and edges[adjacent]['version'] == 1 and len(edges) == 3


def test_an_ordinary_link_kept_on_older_geometry_does_not_block_its_pair(dataset):
    path = _ingest(dataset)
    bracket = {row['vertical']: row['uuid'] for row in _run(dataset, path, apply=True)['add']}[V0]
    fibers, _, _, _ = _state(path)
    with ObjectStore.open(path, author='person') as db:
        ordinary = _branch(db, V0, H, fibers)
        # Move the point the ordinary link names, keeping the link as recorded.
        uuid = fibers[V0]['uuid']
        edits = [{'array': 'control_points', 'element_offset': 3, 'data': (_controls(fibers[V0])[1] + 0.01).tobytes()}]
        version = db.current_version(uuid)
        keep = lambda e: {'edge_uuid': e['uuid'], 'expected_version': e['version'], 'action': 'keep_recorded',
                          'a_revision': db.current_geometry(e['a'])['uuid'], 'b_revision': db.current_geometry(e['b'])['uuid']}
        db.edit_geometry(uuid, edits, version, edge_edits=[keep(db.edge(e['uuid'])) for e in
                                                           db.affected_geometry_edit_edges(uuid, edits, version)])
    _, edges, applicable, _ = _state(path)
    assert ordinary not in applicable and bracket in applicable
    report = _run(dataset, path, apply=True)
    assert not report['remove'] and not report['add'] and report['equal'] == 2
    assert _state(path)[1] == edges


def test_a_reviewed_bracket_link_is_kept_and_stale_ones_are_removed(dataset):
    path = _ingest(dataset)
    report = _run(dataset, path, apply=True)
    uuid_of = {row['vertical']: row['uuid'] for row in report['add']}
    with ObjectStore.open(path, author='person') as db:
        db.set_approval(uuid_of[V0], 'approved')
    _, edges1, _, _ = _state(path)
    # A rule that finds nothing: the pending link goes, the approved one stays as it is.
    report = _run(dataset, path, apply=True, parameters={'max_gap': 11.0})
    assert report['wanted'] == 0 and [r['uuid'] for r in report['remove']] == [uuid_of[V1]]
    assert report['reviewed_pairs'] == [[V0, H]]
    fibers2, edges2, _, _ = _state(path)
    assert edges2 == {uuid_of[V0]: edges1[uuid_of[V0]]}
    # Its control points stay until the fiber is next rewritten, and are counted.
    assert report['stale_control_points'] == {} and _run(dataset, path)['stale_control_points'] == {H: 1, V1: 1}
    # The full rule again: the approved pair counts as linked; only the other link is re-made,
    # on the control points that are still there.
    report = _run(dataset, path, apply=True)
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V1, H)]
    fibers3, edges3, applicable3, _ = _state(path)
    assert edges3[uuid_of[V0]] == edges1[uuid_of[V0]] and len(edges3) == 2 == len(applicable3)
    assert fibers3[H]['ids'] == fibers2[H]['ids'] and fibers3[V1]['ids'] == fibers2[V1]['ids']


def test_stale_links_of_fibers_the_rule_can_no_longer_use_are_removed(dataset):
    path = _ingest(dataset)
    assert len(_run(dataset, path, apply=True)['add']) == 2
    # V0 loses every control point but the one its link stands on: the rule cannot read it.
    with ObjectStore.open(path, author='person') as db:
        record = next(r for r in db.select_objects(object_kind='fiber') if bsl.fiber_key(r) == V0)
        revision = db.current_geometry(record['uuid'])
        ids = np.frombuffer(db.read_geometry_array(revision['uuid'], 'control_point_ids'), '<i8')
        annotations = db.geometry_point_annotations(revision['uuid'], 'control_points')
        with db.write(expected_versions={record['uuid']: object_reference(db.object(record['uuid']))}) as tx:
            for n, k in enumerate([k for k in reversed(range(len(ids))) if ids[k] < bsl.ID_BAND]):
                annotations = annotations[:k] + annotations[k + 1:]
                tx.edit_geometry_sequence(record['uuid'], {'array': 'control_points', 'start': k, 'erase_count': 1,
                                                           'parts': [], 'transformed_annotations': annotations},
                                          record['version'] + (n > 0))
    links = _state(path)[1]
    report = _run(dataset, path, apply=True)
    assert report['unusable_fibers'] == [V0] and report['equal'] == 1
    assert [(r['vertical'], r['horizontal']) for r in report['remove']] == [(V0, H)] and not report['add']
    # Its link is gone, the other one is as it was, and the run got to its end.
    left = _state(path)[1]
    assert len(left) == 1 and all(links[u] == e for u, e in left.items()) and report['transactions'] == 1


def test_a_marked_link_on_other_points_and_a_second_one_for_a_pair_are_put_right(dataset):
    path = _ingest(dataset)
    report = _run(dataset, path, apply=True)
    uuid_of = {row['vertical']: row['uuid'] for row in report['add']}
    fibers, edges, _, _ = _state(path)
    copy = lambda e: {k: e[k] for k in ('kind', 'a', 'b', 'a_anchor', 'b_anchor', 'meta')}
    with ObjectStore.open(path, author='test') as db:
        # V0's link moved to another control point of the vertical; a second marked link for V1's pair.
        wrong = copy(edges[uuid_of[V0]])
        end = 'a_anchor' if wrong['a'] == fibers[V0]['uuid'] else 'b_anchor'
        wrong[end] = {'points': [{'array': 'control_point_ids', 'index': [fibers[V0]['ids'][0]]}], 'direction': [0, 0, 1]}
        db.remove_edge(uuid_of[V0])
        moved = db.add_edge(wrong)
        second = db.add_edge(copy(edges[uuid_of[V1]]))
    before = _state(path)[1]
    report = _run(dataset, path, apply=True)
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V0, H)] and report['equal'] == 1
    # Of V1's two equal links one stays (whichever the store lists first), untouched; V0's is
    # new, on the points the first one had.
    survivor = ({uuid_of[V1], second} - {r['uuid'] for r in report['remove']}).pop()
    assert sorted(r['uuid'] for r in report['remove']) == sorted({moved, uuid_of[V1], second} - {survivor})
    fibers2, edges2, applicable2, _ = _state(path)
    assert edges2[survivor] == before[survivor] and len(edges2) == 2 == len(applicable2)
    assert {k: fibers2[k]['ids'] for k in fibers2} == {k: fibers[k]['ids'] for k in fibers}
    positions = lambda e: sorted([tuple(e['a_anchor']['position']), tuple(e['b_anchor']['position'])])
    new = next(e for u, e in edges2.items() if u != survivor)
    assert positions(new) == positions(edges[uuid_of[V0]])
    assert _run(dataset, path, apply=True)['equal'] == 2


def _rewrite_as_a_sync_update_does(path, key):
    """Remove the fiber's pending bracket links and the control points this
    tool added, as vc_object_sync does when it writes the source's fiber.
    Returns the IDs of the removed points."""
    with ObjectStore.open(path, author='sync') as db:
        record = next(r for r in db.select_objects(object_kind='fiber') if bsl.fiber_key(r) == key)
        for edge in db.select_edges(edge_kind='fiber_branch', endpoint_uuids=[record['uuid']]):
            db.remove_edge(edge['uuid'])
        revision = db.current_geometry(record['uuid'])
        ids = np.frombuffer(db.read_geometry_array(revision['uuid'], 'control_point_ids'), '<i8')
        annotations = db.geometry_point_annotations(revision['uuid'], 'control_points')
        own = [k for k, i in enumerate(ids) if i >= bsl.ID_BAND]
        version = db.current_version(record['uuid'])
        with db.write(expected_versions={record['uuid']: object_reference(db.object(record['uuid']))}) as tx:
            for n, k in enumerate(sorted(own, reverse=True)):
                annotations = annotations[:k] + annotations[k + 1:]
                tx.edit_geometry_sequence(record['uuid'], {'array': 'control_points', 'start': k, 'erase_count': 1,
                                                           'parts': [], 'transformed_annotations': annotations}, version + n)
        return [int(ids[k]) for k in own]


def test_a_rewritten_fiber_gets_its_links_again_with_ids_never_used_before(dataset):
    path = _ingest(dataset)
    _run(dataset, path, apply=True)
    fibers1, edges1, _, _ = _state(path)
    gone = _rewrite_as_a_sync_update_does(path, V0)
    assert gone == [bsl.ID_BAND]
    report = _run(dataset, path, apply=True)
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V0, H)] and report['equal'] == 1
    fibers2, edges2, applicable2, _ = _state(path)
    assert [i for i in fibers2[V0]['ids'] if i >= bsl.ID_BAND] == [bsl.ID_BAND + 1]
    # Outside the pair's closure nothing changed: the other vertical and its link.
    assert fibers2[V1] == fibers1[V1]
    other = next(u for u, e in edges1.items() if fibers1[V1]['uuid'] in (e['a'], e['b']))
    assert edges2[other] == edges1[other] and len(edges2) == 2 == len(applicable2)
    # The horizontal already had the control point the link needs.
    assert fibers2[H]['ids'] == fibers1[H]['ids']
    # The store's allocator never hands out an ID the fiber held, however often it is rewritten.
    for cycle in range(2, 5):
        assert _rewrite_as_a_sync_update_does(path, V0) == [bsl.ID_BAND + cycle - 1]
        before = _state(path)[3]
        report = _run(dataset, path, apply=True)
        assert len(report['add']) == 1 and _state(path)[3] == before + 1
        assert [i for i in _state(path)[0][V0]['ids'] if i >= bsl.ID_BAND] == [bsl.ID_BAND + cycle]


def test_no_link_inside_a_gap_span(dataset):
    plan = {r['vertical']: r for r in _run(dataset, _ingest(dataset))['add']}
    index = plan[V0]['vertical_line_index']
    assert index % 50  # strictly inside a span between two control points
    with open(dataset / 'fibers' / V0) as fp:
        doc = json.load(fp)
    doc['control_points'][index // 50]['segment_to_next']['tags'] = ['gap']
    with open(dataset / 'fibers' / V0, 'wt') as fp:
        json.dump(doc, fp)
    assert [(l.vertical, l.horizontal) for l in _file_links(dataset)[1]] == [(V1, H)]
    report = _run(dataset, _ingest(dataset, 'gap.vcobj'), apply=True)
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V1, H)]
    # A stated difference: the file rule reads span tags only from format-4 documents; a store
    # does not record the document's format, so the tag counts there whatever it was.
    doc['version'] = 3
    with open(dataset / 'fibers' / V0, 'wt') as fp:
        json.dump(doc, fp)
    assert sorted((l.vertical, l.horizontal) for l in _file_links(dataset)[1]) == [(V0, H), (V1, H)]
    report = _run(dataset, _ingest(dataset, 'gap3.vcobj'))
    assert [(r['vertical'], r['horizontal']) for r in report['add']] == [(V1, H)]


def _legacy_store(dataset):
    """Old bracket links as they came to be: written into the fiber files by
    the file form of the rule, then ingested. Returns (store, report)."""
    fibers, links = _file_links(dataset)
    docs = bfl.plan_edits(fibers, links, pending=True)
    assert not bfl.verify_documents(docs, fibers)
    for name, doc in docs.items():
        with open(dataset / 'fibers' / name, 'wt') as fp:
            json.dump(doc, fp)
    report = dataset / 'legacy.json'
    with open(report, 'wt') as fp:
        json.dump({'links': [l.__dict__ for l in links]}, fp)
    return _ingest(dataset, 'legacy.vcobj'), str(report)


def test_old_bracket_links_are_recognised_from_their_report_and_remade(dataset):
    path, legacy = _legacy_store(dataset)
    fibers0, edges0, _, sequence0 = _state(path)
    assert len(edges0) == 2 and all('detector' not in e['meta'] for e in edges0.values())
    # With the old links in place the pairs count as linked: nothing to do.
    report = _run(dataset, path, apply=True)
    assert report['wanted'] == 0 and _state(path)[3] == sequence0

    manifest = str(dataset / 'manifest.json')
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH, manifest=manifest)
    assert report['legacy_found'] == 2 and not report['legacy_ambiguous'] and _state(path)[3] == sequence0
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH, manifest=manifest, apply=True)
    assert report['removed'] == 2
    fibers1, edges1, _, _ = _state(path)
    assert not edges1
    for key in fibers0:  # only the links went; the control points stay
        assert {k: v for k, v in fibers1[key].items() if k != 'version'} == {k: v for k, v in fibers0[key].items() if k != 'version'}
    with open(manifest) as fp:
        assert sorted(l['uuid'] for l in json.load(fp)['links']) == sorted(edges0)

    report = _run(dataset, path, apply=True, expect=manifest)
    assert not report['problems'] and len(report['add']) == 2
    fibers2, edges2, applicable2, _ = _state(path)
    assert len(edges2) == 2 == len(applicable2) and all(bsl.is_marked(e) for e in edges2.values())
    # The new links stand on the control points the old ones used: none was added.
    assert all(fibers2[key]['ids'] == fibers0[key]['ids'] for key in fibers0)
    positions = lambda edges: sorted(sorted([tuple(e['a_anchor']['position']), tuple(e['b_anchor']['position'])])
                                     for e in edges.values())
    assert positions(edges2) == positions(edges0)


def test_old_link_recognition_refuses_what_it_cannot_prove(dataset):
    path, legacy = _legacy_store(dataset)
    fibers, edges, _, _ = _state(path)
    by_vertical = {next(k for k, f in fibers.items() if f['uuid'] in (e['a'], e['b']) and k != H): u for u, e in edges.items()}
    # A reviewed link, and a link the hosted store also has, are not old bracket links.
    with ObjectStore.open(path, author='person') as db:
        db.set_approval(by_vertical[V0], 'approved')
    hosted = str(dataset / 'hosted.vcobj')
    with ObjectStore.create(hosted, author='hosted') as db:
        a = db.upsert_object({'kind': 'fiber', 'name': 'a'})
        b = db.upsert_object({'kind': 'fiber', 'name': 'b'})
        for uuid in (a, b):
            geometry = vc_object_store.Fiber([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]])
            geometry.control_point_ids = [0, 1]
            db.put_geometry(uuid, geometry)
        anchor = {'points': [{'array': 'control_point_ids', 'index': [0]}], 'direction': [1, 0, 0]}
        db.add_edge({'uuid': by_vertical[V1], 'kind': 'fiber_branch', 'a': a, 'b': b, 'a_anchor': anchor,
                     'b_anchor': anchor, 'meta': {'adjacent': False}})
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH, hosted=hosted, apply=True)
    assert report['legacy_found'] == 0 and report['removed'] == 0
    assert sorted(a['why'] for a in report['legacy_ambiguous']) == ['the hosted store has this link', 'the link is approved']
    assert _state(path)[1].keys() == edges.keys()
    # A link somebody else made, or one changed since the import, is not an old bracket link.
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='another importer', legacy_through=THROUGH)
    assert report['legacy_found'] == 0 and any('was not left as another importer imported it' in a['why']
                                                 for a in report['legacy_ambiguous'])
    # Nor one the same author made after the import, though it looks the same.
    with ObjectStore.open(path, author='test') as db:
        copy = {k: edges[by_vertical[V1]][k] for k in ('kind', 'a', 'b', 'a_anchor', 'b_anchor', 'meta')}
        db.remove_edge(by_vertical[V1])
        again = db.add_edge(copy)
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH)
    assert report['legacy_found'] == 0 and any('after the import' in a['why'] and a['links'] == [again]
                                                 for a in report['legacy_ambiguous'])
    by_vertical[V1] = again
    later = _state(path)[3]
    # Without the hosted store the pending one is recognised, unless its anchors are other points.
    with open(legacy) as fp:
        rows = json.load(fp)
    for row in rows['links']:
        row['vertical_line_index'] += 1
    with open(legacy, 'wt') as fp:
        json.dump(rows, fp)
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=later, apply=True)
    assert report['legacy_found'] == 0 and len(report['legacy_ambiguous']) == 2
    assert 'its anchors are not the reported line points' in [a['why'] for a in report['legacy_ambiguous']]
    # Nor is a link that was changed after the import, even back to pending.
    for row in rows['links']:
        row['vertical_line_index'] -= 1
    with open(legacy, 'wt') as fp:
        json.dump(rows, fp)
    with ObjectStore.open(path, author='test') as db:
        db.set_approval(by_vertical[V1], 'approved')
        db.set_approval(by_vertical[V1], 'pending')
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=later)
    assert report['legacy_found'] == 0 and any('after the import' in a['why'] for a in report['legacy_ambiguous'])
    # Not even when the importer itself made the change within the import.
    report = _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=_state(path)[3])
    assert report['legacy_found'] == 0 and any(
        'was not left as test imported it' in a['why'] and 'was not the link as it is now' in a['why']
        for a in report['legacy_ambiguous'])


def _put_back(path, uuid, *, remover='test', times=1):
    """Remove a link and add it again under its UUID, as an import that
    replays a store state by state does."""
    for _ in range(times):
        with ObjectStore.open(path, read_only=True) as db:
            edge = next(e for e in db.select_edges(edge_kind='fiber_branch') if e['uuid'] == uuid)
        with ObjectStore.open(path, author=remover) as db:
            db.remove_edge(uuid)
        with ObjectStore.open(path, author='test') as db:
            assert db.add_edge({k: edge[k] for k in ('uuid', 'kind', 'a', 'b', 'a_anchor', 'b_anchor', 'meta')}) == uuid


def test_an_old_link_the_import_removed_and_put_back_is_recognised_by_its_whole_history(dataset):
    path, legacy = _legacy_store(dataset)
    first, second = sorted(_state(path)[1])
    _put_back(path, first, times=3)
    _put_back(path, second, times=2)
    _, edges, _, through = _state(path)
    assert edges[first]['version'] == 7 and edges[second]['version'] == 5
    run = lambda **kwargs: _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', **kwargs)
    report = run(legacy_through=through)
    assert report['legacy_found'] == 2 and not report['legacy_ambiguous']
    # Every version has to be the import's: one written after it is not.
    report = run(legacy_through=through - 1)
    assert report['legacy_found'] == 1 and ['after the import' in a['why'] for a in report['legacy_ambiguous']] == [True]
    # Nor is a link somebody else once removed, though the importer wrote it last ...
    _put_back(path, second, remover='person')
    _, edges, _, through = _state(path)
    assert edges[second]['created_by'] == 'test' and edges[second]['version'] == 7
    report = run(legacy_through=through)
    assert report['legacy_found'] == 1
    assert [(a['links'], 'version 6 by person' in a['why']) for a in report['legacy_ambiguous']] == [([second], True)]
    # Nor one whose metadata once differed, even by false against 0.
    with ObjectStore.open(path, author='test') as db:
        db.set_meta(first, 'adjacent', 0)
        db.set_meta(first, 'adjacent', False)
    _, edges, _, through = _state(path)
    assert edges[first]['meta'] == bsl.LEGACY_META and edges[first]['version'] == 9
    report = run(legacy_through=through)
    assert report['legacy_found'] == 0
    assert sorted((a['links'], 'version 8 was not the link as it is now' in a['why'] or 'version 6 by person' in a['why'])
                  for a in report['legacy_ambiguous']) == sorted([([first], True), ([second], True)])
    with ObjectStore.open(path, author='test') as db:
        db.set_meta(second, 'adjacent', 0)
    assert 'metadata' in next(a['why'] for a in run(legacy_through=_state(path)[3])['legacy_ambiguous'] if a['links'] == [second])
    # A link that is all the import's is still removed.
    first = _state(path)[1][first]
    with ObjectStore.open(path, author='test') as db:
        db.remove_edge(first['uuid'])
        db.add_edge({k: first[k] for k in ('kind', 'a', 'b', 'a_anchor', 'b_anchor', 'meta')})
    first, through = next(u for u in _state(path)[1] if u != second), _state(path)[3]
    report = run(legacy_through=through, apply=True)
    assert report['removed'] == 1 and sorted(_state(path)[1]) == [second]


def test_an_old_link_with_several_versions_is_left_alone_without_history(dataset):
    path, legacy = _legacy_store(dataset)
    plain = str(dataset / 'plain.vcobj')
    shutil.copy(path, plain)
    first, second = sorted(_state(plain)[1])
    vc_object_store.remove_history_and_disable(plain)
    report = _run(dataset, plain, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH)
    assert report['legacy_found'] == 2
    _put_back(plain, first)
    through = _state(plain)[3]
    report = _run(dataset, plain, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=through)
    assert report['legacy_found'] == 1
    assert [(a['links'], 'does not hold all' in a['why']) for a in report['legacy_ambiguous']] == [([first], True)]


def test_expect_stops_before_writing_when_the_plan_differs(dataset):
    path, legacy = _legacy_store(dataset)
    manifest = str(dataset / 'manifest.json')
    _run(dataset, path, remove_legacy=True, legacy_report=legacy, legacy_author='test', legacy_through=THROUGH, manifest=manifest, apply=True)
    sequence = _state(path)[3]
    report = _run(dataset, path, apply=True, expect=manifest, parameters={'max_gap': 11.0})
    assert len(report['problems']) == 2 and not report['applied'] and _state(path)[3] == sequence


def test_the_frame_is_checked_and_sets_the_conversion(dataset):
    path = _ingest(dataset)
    with pytest.raises(bsl.BracketStoreError, match="the umbilicus is for 'other'"):
        bsl.run(path, str(dataset / 'umbilicus.json'), 'other', log=lambda *_: None)
    assert _run(dataset, path)['coordinate_scale'] == P['fit_scale']
    # The same fibers stored at twice the volume's voxel size convert with half the factor.
    for name in os.listdir(dataset / 'fibers'):
        with open(dataset / 'fibers' / name) as fp:
            doc = json.load(fp)
        scale = lambda xyz: [2.0 * v for v in xyz]
        doc['line_points'] = [scale(p) for p in doc['line_points']]
        doc['control_points'] = [{**c, 'position': scale(c['position'])} for c in doc['control_points']]
        with open(dataset / 'fibers' / name, 'wt') as fp:
            json.dump(doc, fp)
    doubled = str(dataset / 'doubled.vcobj')
    with ObjectStore.create(doubled, author='test') as db:
        assert not db.ingest_geometry_source('fiber', str(dataset / 'fibers'), {'volume_uuid': 'v', 'scale_factor': 2})['problems']
    report = _run(dataset, doubled)
    assert report['coordinate_scale'] == P['fit_scale'] / 2 and _identity(report['add']) == _identity(_run(dataset, path)['add'])
