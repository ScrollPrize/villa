from pathlib import Path
import json
import sqlite3
import struct
import uuid
import subprocess
import sys

import numpy as np
import pytest
from vc_object_store import ObjectStore, PointCollection, Fiber, Track, Surface, Umbilicus, fiber_branch_control_index
from object_helpers import edge_choice


def refs(db, *ids):
    status = db.status()
    return [dict(store=status['store'], generation=status['generation'], object=uid, version=db.current_version(uid))
            for uid in ids]


def versions(db, *ids):
    return {uid: db.current_version(uid) for uid in ids}


def test_graph_geometry_snapshot_reuses_single_reader_and_invalidates_on_close(tmp_path):
    from vc_object_store import object_reference
    with ObjectStore.create(str(tmp_path/'one-reader.vcobj'),author='test',reader_pool_size=1) as db:
        uid=db.upsert_object(dict(kind='fiber',meta=dict(coordinates=dict(volume_uuid='source',scale_factor=1))))
        db.put_geometry(uid,Fiber([],[[0.,0.,0.],[1.,2.,3.]]))
        db.register_volume_transform('source','target',[[2,0,0,10],[0,3,0,-5],[0,0,1,2]])
        ref=object_reference(db.object(uid))
        with db.graph_read(versions=[ref]) as graph:
            snapshot=graph.geometry_snapshot()
            selected=snapshot.fiber(ref)
            transformed=selected.view_transformed_at('target')
            np.testing.assert_array_equal(transformed.points('line_points',0,2),[[10.,-5.,2.],[12.,1.,5.]])
            graph.close()
            assert not snapshot.active
            with pytest.raises(RuntimeError,match='closed'):
                selected.load()
            with pytest.raises(RuntimeError,match='closed'):
                transformed.points('line_points',0,2)


def put(db, geometry, kind='track', **options):
    record = dict(kind=kind)
    if kind == 'track':
        record['track'] = {'external_key': str(db.object_count('track', include_retired=True)), 'family': 'vertical'}
    uid = db.upsert_object(record)
    return uid, db.put_geometry(uid, geometry, **options)


def array(name, values):
    return dict(name=name, dtype=values.dtype.str, shape=list(values.shape), data=values.tobytes())


@pytest.mark.parametrize('kind,geometry,array_name', [
    ('point_collection', PointCollection([42, 7], [[1, 2, 3], [4, 5, 6]]), 'points'),
    ('fiber', Fiber([[1, 2, 3], [4, 5, 6]], []), 'control_points'),
    ('track', Track([[1, 2, 3], [4, 5, 6]]), 'points'),
    ('surface', Surface(1, 2, [1, 1], [[1, 2, 3], [4, 5, 6]]), 'points'),
    ('umbilicus', Umbilicus([[10.5, 20, 3], [11, 21, 400]]), 'points'),
])
def test_owned_views_native_export_and_one_time_ingest(db, tmp_path, kind, geometry, array_name):
    uid, revision = put(db, geometry, kind)
    raw = db.read_geometry_array(revision, array_name)
    with db.geometry_snapshot() as snapshot:
        view = snapshot.geometry(uid)
        owned = view.load()
        clone, copied = put(db, owned, kind)
        assert db.read_geometry_array(copied, array_name) == raw
        with pytest.raises(RuntimeError, match='active'):
            db.close()
    with pytest.raises(RuntimeError, match='closed'):
        view.load()
    coordinates = {'volume_uuid': '20260411134726', 'scale_factor': 2**60 + 1}
    db.set_meta(uid, 'coordinates', coordinates)
    binding = {'active_volume_id': 'display-only', 'shape_zyx': [8, 9, 10]}
    db.set_meta(uid, 'coordinate_binding', binding)
    db.set_meta(uid, 'source', {'coordinates': {'scale_factor': 7}, 'volume_uuid': 'stale', 'coordinate_binding': {'active_volume_id': 'stale'}, 'retained_note': 'native'})
    output = tmp_path / 'native'
    assert db.export_geometry(uid, output) == refs(db, uid)[0]
    with pytest.raises((RuntimeError, ValueError, FileExistsError)):
        db.export_geometry(uid, output)
    with ObjectStore.create(str(tmp_path / 'import.vcobj'), author='import') as other:
        report = other.ingest_geometry_source(kind, output)
        assert not report['problems'] and report['ingested'] == 1
        imported = other.objects_by_kind(kind)[0]['uuid']
        assert other.object(imported)['meta']['coordinates'] == coordinates
        assert other.object(imported)['meta']['coordinate_binding'] == binding
        assert other.object(imported)['meta']['source']['retained_note'] == 'native'
        assert 'coordinates' not in other.object(imported)['meta']['source']
        current = other.current_geometry(imported)['uuid']
        expected = raw if kind != 'point_collection' else np.asarray(geometry.points, dtype='<f8')[np.argsort(geometry.ids)].tobytes()
        assert other.read_geometry_array(current, array_name) == expected
        before = other.journal_since()
        assert other.ingest_geometry_source(kind, output)['problems']
        assert other.journal_since() == before


@pytest.mark.parametrize('tile', [0, 32, 64, 128])
def test_surface_channels_sparse_reads_history_and_resize(db, tile):
    values = np.arange(35 * 37 * 3, dtype='<f4').reshape(35, 37, 3)
    values.view('<u4').flat[3:7] = [0x7fc12345, 0x80000000, 0x7f800000, 0xff800000]
    channel = np.arange(35 * 37, dtype='<u2').reshape(35, 37)
    geometry = dict(kind='surface', attributes={'scale': [1, 1]},
                    arrays=[array('points', values), array('review', channel)])
    uid, first = put(db, geometry, 'surface', surface_tile_size=tile)
    for name, original in [('points', values), ('review', channel)]:
        assert db.read_geometry_array(first, name) == original.tobytes()
        rect = db.read_geometry_rectangle(first, name, 31, 31, 3, 4)
        assert rect == original[31:34, 31:35].tobytes()
        assert db.read_geometry_rectangles(first, name, [[31, 31, 3, 4]] * 2) == [rect] * 2
        ranges = [[1, 7], [0, 0], [3, 11], [1, 7]]
        assert db.read_geometry_ranges(first, name, ranges) == [original.tobytes()[o:o+n] for o, n in ranges]
        packed = db.read_geometry_arrays([first, first], name)
        assert packed.values.tobytes() == original.tobytes() * 2
        assert packed.offsets.tolist() == [0, 35, 70]
    first_version = db.current_version(uid)
    second = db.edit_geometry_rectangle(uid, 'review', 31, 31, 2, 3, b'\xff\xff' * 6, first_version)
    channel[31:33, 31:34] = 65535
    assert db.read_geometry_array(second, 'review') == channel.tobytes()
    assert db.read_geometry_array(first, 'review') != channel.tobytes()
    assert db.edit_geometry(uid, [], db.current_version(uid)) == second
    with pytest.raises(RuntimeError, match='version'):
        db.edit_geometry(uid, [], first_version)
    # An ink channel rendered finer than the grid: 2x rows, 3x columns.
    ink = np.arange(70 * 111, dtype='<f4').reshape(70, 111)
    with pytest.raises(ValueError, match='whole multiple'):
        db.update_surface_channels(uid, [array('ink', ink[:69])], [], db.current_version(uid))
    third = db.update_surface_channels(uid, [array('extra', np.zeros((35, 37), 'u1')), array('ink', ink)], ['review'],
                                       db.current_version(uid))
    assert db.read_geometry_rectangle(third, 'ink', 61, 100, 4, 5) == ink[61:65, 100:105].tobytes()
    fills = [array('points', np.full((1, 1, 3), -1, '<f4')), array('extra', np.ones((1, 1), 'u1')),
             array('ink', np.zeros((1, 1), '<f4'))]
    expected = versions(db, uid)
    with db.write(expected_versions=db.select_expected_versions(expected)) as tx:
        grown = tx.resize_surface(uid, dict(row=-1, column=-1, rows=37, columns=39, fill=fills), expected[uid])
    assert db.read_geometry_rectangle(grown, 'points', 1, 1, 35, 37) == values.tobytes()
    assert db.read_geometry_rectangle(grown, 'extra', 0, 0, 1, 1) == b'\x01'
    assert db.read_geometry_rectangle(grown, 'ink', 2, 3, 70, 111) == ink.tobytes()
    assert db.read_geometry_rectangle(grown, 'ink', 0, 0, 2, 117) == bytes(2 * 117 * 4)
    with pytest.raises(RuntimeError, match='finer channels'):
        expected = versions(db, uid)
        with db.write(expected_versions=db.select_expected_versions(expected)) as tx:
            tx.resize_surface(uid, dict(row=0, column=0, rows=0, columns=39, fill=fills), expected[uid])
    grown = db.update_surface_channels(uid, [], ['ink'], db.current_version(uid))
    assert db.geometry_revision(grown)['grid_origin'] == [-1, -1]
    extra = np.arange(37 * 39, dtype='<u2').reshape(37, 39)
    updated = db.update_surface_channels(uid, [array('extra', extra)], [], db.current_version(uid))
    assert db.read_geometry_array(updated, 'extra') == extra.tobytes()
    changed = db.edit_geometry_rectangle(uid, 'extra', 31, 31, 2, 3, b'\xff\xff' * 6, db.current_version(uid))
    extra[31:33, 31:34] = 65535
    assert db.read_geometry_array(changed, 'extra') == extra.tobytes()
    assert db.read_geometry_rectangle(grown, 'extra', 0, 0, 1, 1) == b'\x01'
    with ObjectStore.open(db.path, read_only=True) as ro:
        assert ro.read_geometry_array(second, 'review') == channel.tobytes()


def test_nearest_surfaces_pick_restrict_and_volume_target(db):
    y, x = np.mgrid[:40, :40].astype('<f4')

    def sheet(z):
        points = np.stack([x, y, np.full_like(x, z)], axis=-1)
        uid, _ = put(db, dict(kind='surface', attributes={'scale': [1, 1]}, arrays=[array('points', points)]), 'surface')
        db.set_meta(uid, 'coordinates', {'volume_uuid': 'vol', 'scale_factor': 2})
        return uid

    near, far = sheet(10), sheet(14)
    hits = db.nearest_surfaces([12.25, 20.5, 11], 5)
    assert [h['object_uuid'] for h in hits] == [near, far]
    assert hits[0]['distance'] == 1 and hits[0]['grid'] == [12.25, 20.5] and hits[0]['point'] == [12.25, 20.5, 10]
    assert db.nearest_surfaces([12.25, 20.5, 11], 0.5) == []
    assert [h['object_uuid'] for h in db.nearest_surfaces([12.25, 20.5, 11], 5, uuids=[far])] == [far]
    assert db.nearest_surfaces([12.25, 20.5, 11], 5, uuids=[]) == []
    # Volume voxels are half the stored coordinates.
    scaled = db.nearest_surfaces([6.125, 10.25, 5.5], 2.5, volume='vol')
    assert [h['object_uuid'] for h in scaled] == [near, far] and scaled[0]['distance'] == 0.5
    assert scaled[0]['point'] == [6.125, 10.25, 5] and scaled[0]['grid'] == [12.25, 20.5]
    # Vertices marked invalid are holes.
    valid = np.ones((40, 40), 'u1')
    valid[19:23, 11:15] = 0
    db.update_surface_channels(near, [array('valid', valid)], [], db.current_version(near))
    hits = db.nearest_surfaces([12.25, 20.5, 11], 5)
    assert hits[0]['object_uuid'] == near and hits[0]['distance'] > 2


def test_remote_registered_surface_is_fetched_once(db, tmp_path):
    import functools, http.server, threading
    points = np.stack([*np.mgrid[:3, :4][::-1], np.full((3, 4), 5)], axis=-1).astype('<f4')
    valid = np.full((3, 4), 255, 'u1')
    valid[1, 2] = 0
    source, _ = put(db, dict(kind='surface', attributes={'scale': [1, 1]},
                             arrays=[array('points', points), array('valid', valid)]), 'surface')
    served = tmp_path / 'served'
    served.mkdir()
    db.export_geometry(source, served / 'segment.tifxyz')
    metadata = served / 'segment.tifxyz' / 'meta.json'
    legacy = json.loads(metadata.read_text())
    legacy['uuid'] = 'legacy-segment-name'
    metadata.write_text(json.dumps(legacy))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{server.server_address[1]}'
        remote = db.upsert_object(dict(kind='surface', name='catalog', storage_kind='url',
                                       storage_ref=f'{base}/segment.tifxyz/'))
        missing = db.upsert_object(dict(kind='surface', storage_kind='url', storage_ref=f'{base}/absent.tifxyz'))
        assert db.ingest_registered_geometry(object_uuids=[missing])['problems']
        report = db.ingest_registered_geometry(object_uuids=[remote])
        assert report['ingested'] == 1 and not report['problems']
    finally:
        server.shutdown()
    revision = db.current_geometry(remote)['uuid']
    assert db.object(remote)['name'] == 'catalog'
    assert db.read_geometry_array(revision, 'points') == points.tobytes()
    assert db.read_geometry_array(revision, 'valid') == valid.tobytes()


def test_surface_point_anchors_observe_selected_validity(db):
    points = np.array([[[1, 1, 1], [2, 1, 1]], [[1, 2, 1], [2, 2, 1]]], dtype='<f4')
    mask = np.full((2, 2), 255, 'u1')
    surface, _ = put(db, dict(kind='surface', attributes={'scale': [1, 1]},
                               arrays=[array('points', points), array('valid', mask)]), 'surface')
    other = db.upsert_object(dict(kind='surface'))
    anchor = dict(points=[dict(array='points', index=(0, 0))], channels=None,
                  position=np.array([1., 1., 1.]))
    edge = db.add_edge(dict(kind='attachment', a=surface, b=other, a_anchor=anchor))
    result = db.edge(edge)
    selected = result['a_anchor'] if result['a'] == surface else result['b_anchor']
    assert selected == {'points': [{'array': 'points', 'index': [0, 0]}], 'position': (1., 1., 1.)}
    mask[1, 1] = 0
    db.update_surface_channels(surface, [array('valid', mask)], [], db.current_version(surface))
    mask[0, 0] = 0
    with pytest.raises(Exception, match='affected edge'):
        db.update_surface_channels(surface, [array('valid', mask)], [], db.current_version(surface))
    masked = dict(points=[dict(array='points', index=[1, 1])])
    with pytest.raises(Exception, match='missing or invalid point'):
        db.add_edge(dict(kind='attachment', a=surface, b=other, a_anchor=masked))


def test_checked_relationships_lifecycle_and_graph(db):
    a, first = put(db, Track([[1, 2, 3], [4, 5, 6]]))
    b, _ = put(db, Track([[1, 2, 3]]))
    anchor = dict(points=[dict(array='points', index=[0])], metadata_keys=['coordinates'])
    edge = db.add_edge(dict(a=a, b=b, kind='fiber_branch', a_anchor=anchor, b_anchor=anchor))
    db.set_approval(edge, 'approved')
    selected = refs(db, a, b)
    assert db.component(a, adjacent=False, applicable_only=True) == [a, b]
    assert db.component(a, adjacent=True) == [a]
    assert db.neighbours(a) == [b] and db.edges_by_kind('fiber_branch')[0]['uuid'] == edge
    before = db.journal_since()
    with pytest.raises(RuntimeError, match='missing or conflicting expected revision'):
        with db.write(expected_versions=db.select_expected_versions({a: db.current_version(a)})) as tx:
            tx.set_meta(a, 'rollback', True)
            tx.remove_edge(edge)  # b is also modified, but has no expectation
    assert db.journal_since() == before and db.edge(edge)
    with db.graph_read(versions=selected, approval_states=[]) as graph:
        assert sorted(graph.versions) == sorted(ref['version'] for ref in selected)
        edits = [dict(array='points', element_offset=0, data=struct.pack('<i', 9))]
        read = selected[0]['version']
        assert db.affected_geometry_edit_edges(a, edits, read)[0]['uuid'] == edge
        with pytest.raises(RuntimeError):
            db.edit_geometry(a, edits, read)
        second = db.edit_geometry(a, edits, read, edge_edits=[edge_choice(db, edge, 'keep_recorded')])
        with pytest.raises(RuntimeError, match='version'):
            db.edit_geometry(a, edits, read, edge_edits=[edge_choice(db, edge, 'keep_recorded')])
        assert graph.read_geometry_arrays('points').values.tolist() in (
            [[1, 2, 3], [4, 5, 6], [1, 2, 3]], [[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        assert graph.component(a) == [a, b]
    assert db.component(a, applicable_only=True) == [a]
    assert db.relationships_at_versions(selected)[0]['applicable']
    with db.write(expected_versions=db.select_expected_versions(versions(db, a, b))) as tx:
        tx.retain_relationship(edge)
    assert db.component(a, applicable_only=True) == [a, b]
    for action in ('retire_object', 'restore_object'):
        with db.write(expected_versions=db.select_expected_versions(versions(db, a, b))) as tx:
            getattr(tx, action)(a)
        assert db.current_geometry(a)['uuid'] == second
        assert db.component(b, applicable_only=True) == [b]
        assert db.edge(edge) is None
    assert not db.object(a)['retired']
    pinned = db.objects_at_versions(selected)[0]
    assert pinned['geometry_revision'] == first
    assert db.versions_at(pinned['published_at_us']) == sorted(selected, key=lambda ref: ref['object'])
    restored = db.current_version(a)
    with db.write(expected_versions=db.select_expected_versions(versions(db, a, b))) as tx:
        tx.restore_object(a, source_reference=selected[0])
    assert db.current_geometry(a)['uuid'] == first and db.current_version(a) == restored + 1
    assert db.edge(edge) is None
    with pytest.raises(ValueError):
        with db.write(expected_versions=db.select_expected_versions(versions(db, a, b))) as tx:
            tx.restore_object(a, source_version=99)


def test_stable_ids_annotations_splice_and_coordinates(db):
    label = {'label': 'A', 'note': 'x' * 70000}
    uid = db.upsert_object(dict(kind='point_collection', meta={'source': {
        'point_attributes': [label, {'label': 'B'}]}}))
    db.put_geometry(uid, PointCollection([10, 20], [[1, 2, 3], [4, 5, 6]]))
    expected = versions(db, uid)
    with db.write(expected_versions=db.select_expected_versions(expected)) as tx:
        second = tx.edit_geometry_sequence(uid, dict(array='points', start=1, erase_count=0,
            parts=[dict(count=1, ids=[30], data=struct.pack('<3d', 7, 8, 9), annotations=[{'label': 'C'}])]), expected[uid])
        tx.set_meta(uid, 'coordinates', {'scale_factor': 4})
    assert db.geometry_point_annotations(second, 'points') == [label, {'label': 'C'}, {'label': 'B'}]
    assert db.read_geometry_array(second, 'point_ids') == struct.pack('<3q', 10, 30, 20)
    assert db.object(uid)['meta']['coordinates'] == {'volume_uuid': None, 'scale_factor': 4}
    with db.geometry_snapshot() as snapshot:
        view = snapshot.point_collection(uid)
        assert view.point(30) == [7, 8, 9]
        with db.write(expected_versions=db.select_expected_versions({uid: view.version})) as tx:
            third = tx.edit_geometry(uid, [dict(array="points", element_offset=3,
                data=struct.pack("<3d", 10, 11, 12))], view.version)
        assert view.point(30) == [7, 8, 9]
    assert db.read_geometry_array(third, 'points')[24:48] == struct.pack('<3d', 10, 11, 12)


def test_next_point_id_counts_deleted_ids_and_reports_are_kept_off_the_store(db, db_path, tmp_path):
    uid = db.upsert_object(dict(kind='point_collection'))
    db.put_geometry(uid, PointCollection([10, 20], [[1, 2, 3], [4, 5, 6]]))
    assert db.next_geometry_point_id(uid, 'points') == 21
    expected = versions(db, uid)
    with db.write(expected_versions=db.select_expected_versions(expected)) as tx:
        tx.edit_geometry_sequence(uid, dict(array='points', start=1, erase_count=1, parts=[]), expected[uid])
    # The deleted 20 stays allocated.
    assert db.read_geometry_array(db.current_geometry(uid)['uuid'], 'point_ids') == struct.pack('<q', 10)
    assert db.next_geometry_point_id(uid, 'points') == 21

    db.validate_export_destination(str(tmp_path / 'report.json'))
    for target in (db_path, db_path + '-wal', db_path + '.artifacts/report.json', str(tmp_path)):
        with pytest.raises(RuntimeError):
            db.validate_export_destination(target)


def test_deleted_point_ids_are_carried_to_a_copy_in_another_store(db, tmp_path):
    uid = db.upsert_object(dict(kind='fiber'))
    geometry = Fiber([[k, 0, 0] for k in range(4)])
    geometry.control_point_ids = [0, 1, 2, 300]
    db.put_geometry(uid, geometry)
    expected = versions(db, uid)
    with db.write(expected_versions=db.select_expected_versions(expected)) as tx:
        revision = tx.edit_geometry_sequence(uid, dict(array='control_points', start=2, erase_count=2, parts=[]), expected[uid])
    assert db.geometry_allocated_point_ids(revision, 'control_points') == [0, 1, 2, 300]
    with pytest.raises(ValueError):
        db.geometry_allocated_point_ids(revision, 'line_points')
    record = db.object(uid)
    arrays = {name: db.read_geometry_array(revision, name) for name in ('control_points', 'control_point_ids')}
    geometry = Fiber(np.frombuffer(arrays['control_points'], '<f8').reshape(-1, 3).tolist())
    geometry.control_point_ids = np.frombuffer(arrays['control_point_ids'], '<i8').tolist()

    def copy(name, source):
        with ObjectStore.create(str(tmp_path / name), author='pytest') as other:
            # One transaction: the IDs never rest in the record's metadata.
            with other.write() as tx:
                tx.upsert_object(dict(uuid=uid, kind='fiber', meta=dict(record['meta'], source=source)))
                tx.put_geometry(uid, geometry)
            assert 'control_points_allocated_ids' not in other.object(uid)['meta'].get('source', {})
            return (other.geometry_allocated_point_ids(other.current_geometry(uid)['uuid'], 'control_points'),
                    other.next_geometry_point_id(uid, 'control_points'))

    assert copy('plain.vcobj', {}) == ([0, 1], 2)
    carried = {'control_points_allocated_ids': db.geometry_allocated_point_ids(revision, 'control_points')}
    assert copy('carried.vcobj', carried) == ([0, 1, 2, 300], 301) == (
        db.geometry_allocated_point_ids(revision, 'control_points'), db.next_geometry_point_id(uid, 'control_points'))
    with pytest.raises(ValueError):
        copy('bad.vcobj', {'control_points_allocated_ids': [-1]})
    with pytest.raises(ValueError):
        copy('wrong_array.vcobj', {'line_points_allocated_ids': [5]})


@pytest.mark.parametrize('damage', ['payload', 'manifest', 'missing_chunk'])
def test_reads_detect_corruption_after_success(db, damage):
    _, revision = put(db, Track([[1, 2, 3]]))
    expected = db.read_geometry_array(revision, 'points')
    sql = {
        'payload': 'DROP TRIGGER geometry_chunks_immutable_update; UPDATE geometry_chunks SET data=zeroblob(length(data));',
        'manifest': "DROP TRIGGER geometry_revisions_immutable_update; UPDATE geometry_revisions SET manifest='{}';",
        'missing_chunk': 'DROP TRIGGER geometry_chunks_immutable_delete; DELETE FROM geometry_chunks;',
    }[damage]
    # Separate SQLite builds must not share POSIX WAL locks in this process.
    subprocess.run([sys.executable, '-c', 'import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.executescript(sys.argv[2]); c.close()', db.path, sql], check=True)
    for read in (lambda: db.read_geometry_array(revision, 'points'),
                 lambda: db.read_geometry_arrays([revision], 'points')):
        with pytest.raises(RuntimeError):
            read()
    assert expected == struct.pack('<3i', 1, 2, 3)


def test_reopen_and_metadata_roundtrip(db, tmp_path):
    uid, revision = put(db, Track([[1, 2, 3]]))
    db.set_meta(uid, 'note', {'value': None})
    db.set_approval(uid, 'approved')
    assert db.object(uid)['approved_by'] == 'pytest'
    db.remove_meta(uid, 'note')
    path = db.path
    db.close()
    with ObjectStore.open(path, author='reopened') as reopened:
        assert reopened.read_geometry_array(revision, 'points') == struct.pack('<3i', 1, 2, 3)
        assert reopened.select_objects(object_kind='track', fields=['name'])[0]['uuid'] == uid
        note = reopened.upsert_object(dict(kind='note', tags=['tag'], meta={'value': None}))
        assert reopened.objects_by_tag('tag')[0]['uuid'] == note
        exported = reopened.export_json(object_kind='note')
        with ObjectStore.create(str(tmp_path / 'metadata.vcobj'), author='import') as other:
            other.import_json(exported)
            assert other.object(note)['meta'] == {'value': None}
        reopened.delete_object(note)
        assert reopened.object(note) is None


@pytest.mark.parametrize('version', [0, 999])
@pytest.mark.parametrize('read_only', [False, True])
def test_unsupported_schema_is_rejected(db, version, read_only):
    path = db.path
    db.close()
    with sqlite3.connect(path) as sql:
        sql.execute(f'PRAGMA user_version={version}')
    sql.close()
    before = Path(path).read_bytes()
    with pytest.raises(RuntimeError, match='unsupported database schema'):
        ObjectStore.open(path, author='test', read_only=read_only)
    assert Path(path).read_bytes() == before


@pytest.mark.parametrize('kind,detail', [
    ('fiber', dict(family='V', manual_family=True, control_point_count=2, line_point_count=3,
                  length=4.5, width=2.5, width_gap_fraction=.3, optimization_mode='fit', bbox=[0., 1., 2., 3., 4., 5.])),
    ('surface', dict(grid_width=3, grid_height=2, scale=(.5, .25), area=0., bbox=None)),
    ('track', dict(dataset_ref='dataset', external_key='track', family='H', point_count=3, length=4.5, bbox=None)),
])
def test_record_fields_and_transaction_bindings(db, kind, detail):
    with db.write() as tx:
        uid = tx.upsert_object(dict(kind=kind, name='sample', format_version=2,
            storage_kind='file', storage_ref='source', data_checksum='checksum',
            tags=iter(['review']), meta={'annotation': None}, **{kind: detail}))
        tx.set_meta(uid, 'remove', True)
        tx.remove_meta(uid, 'remove')
        tx.set_approval(uid, 'approved')
    record = db.object(uid)
    assert record[kind] == detail and record['tags'] == ['review']
    assert record['approved_by'] == 'pytest' and record['approved_version'] == record['version']
    fields = ['name', 'format_version', 'storage_kind', 'storage_ref', 'data_checksum', kind]
    rows = db.select_objects(fields=fields)
    assert rows[0].pop('version') >= 1 and rows[0].pop('version_generation') == db.status()['generation']
    assert rows[0].pop('version_store') == db.status()['store']
    assert rows == [{key: record[key] for key in ['uuid', 'kind', *fields]}]
    with ObjectStore.create(db.path + '.copy', author='copy') as other:
        other.import_json(db.export_json())
        imported = other.object(uid)
        assert imported['version_generation'] == other.status()['generation']
        assert imported['version_generation'] != record['version_generation']
        assert imported['version_store'] == other.status()['store']
        assert imported['version_store'] != record['version_store']
        assert {**imported, 'version_generation': record['version_generation'],
                'version_store': record['version_store']} == record
    with db.write() as tx:
        peer = tx.upsert_object(dict(kind='note'))
        edge = tx.add_edge(dict(a=uid, b=peer, kind='declared_reference'))
        tx.remove_edge(edge)
    assert db.edge(edge) is None
    with pytest.raises(RuntimeError, match='finished'):
        tx.set_meta(uid, 'invalid', True)
    with pytest.raises((RuntimeError, ValueError)):
        with db.write() as tx:
            tx.upsert_object(dict(kind=kind, **{kind: {'bbox': [1, 2]}}))
    assert db.object_count(kind) == 1


def test_fiber_branch_transfer_preserves_identity_approval_and_stable_ids(db, tmp_path):
    import json
    import uuid
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    edge_uuid = str(uuid.uuid4())
    for uid in ids:
        db.upsert_object(dict(uuid=uid, kind='fiber', name='same name'))
        geometry = Fiber([[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]])
        geometry.control_point_ids = [90, 10]
        db.put_geometry(uid, geometry)
    anchor = lambda ident, position: dict(points=[dict(array='control_point_ids', index=[ident])],
                                        position=position, direction=[1, 0, 0])
    db.add_edge(dict(uuid=edge_uuid, kind='fiber_branch', a=ids[0], b=ids[1],
                    a_anchor=anchor(10, [4, 5, 6]), b_anchor=anchor(90, [1, 2, 3])))
    db.set_approval(edge_uuid, 'approved')
    directory = tmp_path / 'fibers'
    directory.mkdir()
    for uid in ids:
        db.export_geometry(uid, directory / (uid + '.json'))
    first = json.loads((directory / (ids[0] + '.json')).read_text())
    branch = first['branches'][0]
    assert branch['edge_uuid'] == edge_uuid and branch['pending'] is False
    assert branch['control_point_index'] == 1 and branch['branch_control_point_index'] == 0
    assert branch['target_uuid'] == ids[1]
    assert 'optimization_mode' not in first
    with ObjectStore.create(str(tmp_path / 'imported.vcobj'), author='test') as other:
        report = other.ingest_geometry_source('fiber', directory)
        assert {k: report[k] for k in ('ingested', 'edges_imported', 'problems')} == dict(ingested=2, edges_imported=1, problems=[])
        edge = other.edges_by_kind('fiber_branch')[0]
        assert edge['uuid'] == edge_uuid and edge['approval_state'] == 'approved'
    # Conflicting reciprocal declarations must roll back the whole batch.
    first['branches'][0]['pending'] = True
    (directory / (ids[0] + '.json')).write_text(json.dumps(first))
    with ObjectStore.create(str(tmp_path / 'conflict.vcobj'), author='test') as other:
        assert other.ingest_geometry_source('fiber', directory)['problems']
        assert other.object_count('fiber') == 0


def test_fiber_branch_control_index_resolves_stable_ids_not_positions(db):
    anchor = lambda array, ident: dict(points=[dict(array=array, index=[ident])])
    # Reordered, noncontiguous IDs: the anchor names an ID, never a position.
    ids = [90, 10, 55]
    assert fiber_branch_control_index(ids, anchor('control_point_ids', 10)) == 1
    assert fiber_branch_control_index(ids, anchor('control_point_ids', 55)) == 2
    for malformed in (10.9, 10.0, 2**64, True):
        with pytest.raises((ValueError, TypeError)):
            fiber_branch_control_index(ids, anchor('control_point_ids', malformed))
    for bad in (anchor('control_point_ids', 1), anchor('control_points', 1)):
        with pytest.raises(RuntimeError, match='absent from selected geometry'):
            fiber_branch_control_index(ids, bad)
    two = dict(points=[dict(array='control_point_ids', index=[90]),
                       dict(array='control_point_ids', index=[10])])
    with pytest.raises(RuntimeError, match='one control point'):
        fiber_branch_control_index(ids, two)


def test_fiber_collection_and_linked_file_import_use_uuid_endpoints(db, tmp_path):
    import json
    import uuid
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    def fiber(uid, target, filename):
        return dict(type='vc3d_fiber', version=4, uuid=uid, name='same label',
                    control_point_ids=[10, 20], control_points=[{'position': [0, 0, 0]}, {'position': [1, 0, 0]}],
                    line_points=[[0, 0, 0], [1, 0, 0]], branches=[dict(
                        target_uuid=target, branch_file=filename, control_point_index=0,
                        branch_control_point_index=0, control_point_position=[0, 0, 0],
                        branch_control_point_position=[0, 0, 0], control_point_direction=[1, 0, 0],
                        branch_control_point_direction=[1, 0, 0])])
    first, second = fiber(a, b, 'peer.json'), fiber(b, a, 'root.json')
    root = tmp_path / 'root.json'
    root.write_text(json.dumps(first))
    (tmp_path / 'peer.json').write_text(json.dumps(second))
    result = db.ingest_geometry_source('fiber', root)
    assert not result['problems'] and result['ingested'] == 2 and result['edges_imported'] == 1
    # Exported UUID-addressed documents can be bundled without their original files.
    documents = []
    for uid in (a, b):
        output = tmp_path / (uid + '.json')
        db.export_geometry(uid, output)
        documents.append(json.loads(output.read_text()))
    db.upsert_object(dict(kind="fiber", name="unrelated pending geometry"))
    historical_pin = db.current_version(a)
    with db.write(expected_versions=db.select_expected_versions(versions(db, a, b))) as tx:
        tx.remove_edge(documents[0]['branches'][0]['edge_uuid'])
    historical = tmp_path / 'historical-graph.json'
    assert db.export_geometry(a, historical, version=historical_pin)['version'] == historical_pin
    assert json.loads(historical.read_text()) == documents[0]
    current = tmp_path / 'current-graph.json'
    db.export_geometry(a, current)
    assert not json.loads(current.read_text())['branches']
    collection = tmp_path / 'collection.json'
    collection.write_text(json.dumps(dict(type='vc3d_fiber_collection', version=1, point_collections=documents)))
    with ObjectStore.create(str(tmp_path / 'roundtrip.vcobj'), author='test') as other:
        result = other.ingest_geometry_source('fiber', collection)
        assert not result['problems'] and result['ingested'] == 2 and result['edges_imported'] == 1
    # A version-4 branch saved with only its branch_file resolves through the peer file's UUID,
    # as published fiber annotations need.
    del first['branches'][0]['target_uuid']
    root.write_text(json.dumps(first))
    with ObjectStore.create(str(tmp_path / 'by-file.vcobj'), author='test') as other:
        result = other.ingest_geometry_source('fiber', root)
        assert not result['problems'] and result['ingested'] == 2 and result['edges_imported'] == 1
    # Not in a collection, where it could resolve to a loose file of that name.
    (tmp_path / 'peer.json').write_text(json.dumps({k: v for k, v in second.items() if k != 'uuid'}))
    collection.write_text(json.dumps(dict(type='vc3d_fiber_collection', version=1, point_collections=[first, second])))
    with ObjectStore.create(str(tmp_path / 'by-file-collection.vcobj'), author='test') as other:
        assert other.ingest_geometry_source('fiber', collection)['problems']
        assert other.object_count('fiber') == 0
    # A branch that names neither a target UUID nor a file is still refused.
    del first['branches'][0]['branch_file']
    root.write_text(json.dumps(first))
    with ObjectStore.create(str(tmp_path / 'invalid.vcobj'), author='test') as other:
        assert other.ingest_geometry_source('fiber', root)['problems']
        assert other.object_count('fiber') == 0
    collection.write_text(json.dumps(documents))
    with ObjectStore.create(str(tmp_path / 'bare.vcobj'), author='test') as other:
        assert other.ingest_geometry_source('fiber', collection)['problems']
        assert other.object_count('fiber') == 0


# VC3D's version 4 files from before the store are written like version 3 ones.
@pytest.mark.parametrize('version', [3, 4])
def test_version3_fiber_directory_import_resolves_links_by_file(tmp_path, version):
    import json
    import uuid
    ids = [str(uuid.uuid4()) for _ in range(3)]
    files = [f'anon_{i}.json' for i in range(3)]

    def branch(target, own, other, direction, branch_direction):
        return dict(branch_file=files[target], branch_fiber_id=target, control_point_index=own,
                    branch_control_point_index=other, control_point_position=[0, 0, 0],
                    branch_control_point_position=[0, 0, 0], control_point_direction=direction,
                    branch_control_point_direction=branch_direction)

    def write(directory, noise):
        directory.mkdir()
        documents = [dict(type='vc3d_fiber', version=version, uuid=uid, filename=name, sequence=i,
                          control_points=[{'position': [i, 0, 0]}, {'position': [i, 1, 0]}],
                          line_points=[[i, 0, 0], [i, 1, 0]], branches=[])
                     for i, (uid, name) in enumerate(zip(ids, files))]
        documents[0].update(vc_open_data_coordinate_space='Sample/20260411134726@L0',
                            vc_open_data_source_coordinate_scale_factor=1)
        # VC3D v3 wrote each link from both ends; directions differ by float noise.
        documents[0]['branches'].append(branch(1, 1, 0, [1, 0, 0], [0, 1, 0]))
        documents[1]['branches'].append(branch(0, 0, 1, [0, 1 + noise, 0], [1, 0, 0]))
        for i, document in enumerate(documents):
            (directory / files[i]).write_text(json.dumps(document))

    write(tmp_path / 'fibers', 1e-16)
    with ObjectStore.create(str(tmp_path / 'v3.vcobj'), author='test') as store:
        report = store.ingest_geometry_source(
            'fiber', tmp_path / 'fibers', coordinate_context=dict(volume_uuid='20260411134726', scale_factor=1))
        assert {k: report[k] for k in ('ingested', 'edges_imported', 'problems')} == dict(ingested=3, edges_imported=1, problems=[])
        edge = store.edges_by_kind('fiber_branch')[0]
        assert {edge['a'], edge['b']} == set(ids[:2]) and edge['approval_state'] == 'approved'
        for uid in ids:
            assert store.object(uid)['meta']['coordinates'] == dict(volume_uuid='20260411134726', scale_factor=1)
        assert ('vc_open_data_coordinate_space' in store.object(ids[0])['meta']['source']) == (version == 4)
    # Reciprocal declarations that genuinely disagree still roll back the batch.
    write(tmp_path / 'conflict', 1e-3)
    with ObjectStore.create(str(tmp_path / 'conflict.vcobj'), author='test') as store:
        assert store.ingest_geometry_source('fiber', tmp_path / 'conflict')['problems']
        assert store.object_count('fiber') == 0


def test_uuidless_fiber_files_are_named_from_their_file_names(tmp_path):
    import json
    import uuid
    files = ['kb_20260713T041915396_000154.json', 'lt_20260707T055926767_000404.json']
    (tmp_path / 'fibers').mkdir()
    for i, name in enumerate(files):
        document = dict(type='vc3d_fiber', version=3, filename=name, sequence=i,
                        control_points=[{'position': [i, 0, 0]}, {'position': [i, 1, 0]}],
                        line_points=[[i, 0, 0], [i, 1, 0]],
                        branches=[dict(branch_file=files[1 - i], branch_fiber_id=1 - i, control_point_index=i,
                                       branch_control_point_index=1 - i, control_point_position=[0, 0, 0],
                                       branch_control_point_position=[0, 0, 0],
                                       control_point_direction=[1, 0, 0] if i == 0 else [0, 1, 0],
                                       branch_control_point_direction=[0, 1, 0] if i == 0 else [1, 0, 0])])
        (tmp_path / 'fibers' / name).write_text(json.dumps(document))
    # Version 1 shares the folder: bare XYZ control points, no optimization_mode.
    version1 = 'kb_20260712T101010101_000003.json'
    (tmp_path / 'fibers' / version1).write_text(json.dumps(dict(
        type='vc3d_fiber', version=1, filename=version1, sequence=3, branches=[],
        control_points=[[5, 0, 0], [5, 1, 0]], line_points=[[5, 0, 0], [5, 1, 0]])))
    # RFC 4122 version 5 in the store's fixed namespace: every machine mints the same UUIDs.
    namespace = uuid.UUID('e14f6968-9145-494d-8b06-ab2f2fac7f3b')
    expected = {str(uuid.uuid5(namespace, 'vc3d_fiber/' + name)) for name in files}
    for store_name in ('a.vcobj', 'b.vcobj'):
        with ObjectStore.create(str(tmp_path / store_name), author='test') as store:
            report = store.ingest_geometry_source('fiber', tmp_path / 'fibers')
            assert {k: report[k] for k in ('ingested', 'edges_imported', 'problems')} == dict(
                ingested=3, edges_imported=1, problems=[])
            assert expected <= set(report['uuids']) and len(report['uuids']) == 3 and report['existing'] == []
            assert report['cancelled'] is False and report['fatal_error'] is None
            edge = store.edges_by_kind('fiber_branch')[0]
            assert {edge['a'], edge['b']} == expected
            assert store.object(str(uuid.uuid5(namespace, 'vc3d_fiber/' + version1)))['kind'] == 'fiber'
    # A single-file import resolves its UUID-less branch peer by file name too.
    with ObjectStore.create(str(tmp_path / 'single.vcobj'), author='test') as store:
        assert store.ingest_geometry_source('fiber', tmp_path / 'fibers' / files[0])['problems'] == []
        assert {store.object(uid)['uuid'] for uid in expected} == expected


@pytest.mark.parametrize('kind,geometry', [
    ('fiber', Fiber([[1, 2, 3], [4, 5, 6]], [])),
    ('point_collection', PointCollection([42, 7], [[1, 2, 3], [4, 5, 6]])),
])
def test_native_export_pins_object_metadata_and_geometry(db, tmp_path, kind, geometry):
    import json
    uid, first_geometry = put(db, geometry, kind)
    db.set_meta(uid, 'coordinates', {'scale_factor': 2})
    before = db.current_version(uid)
    state = db.current_object_revision(uid)
    reference = {"object": uid, **{k: state[k] for k in ("store", "generation", "version")}}
    db.set_meta(uid, 'coordinates', {'scale_factor': 4})
    output = tmp_path / 'historical.json'
    assert db.export_geometry(uid, output, version=before)['version'] == before
    assert db.objects_at_versions([db.export_geometry(uid, output, version=before, overwrite=True)])[0]['geometry_revision'] == first_geometry
    doc = json.loads(output.read_text())
    if kind == 'point_collection':
        doc = next(iter(doc['collections'].values()))
    assert doc['coordinates']['scale_factor'] == 2
    assert db.export_geometry(uid, output, reference=reference, overwrite=True) == reference
    import os
    if build := os.environ.get('VC_OBJECT_STORE_BUILD_PYTHON_PATH'):
        cli = Path(build).parent / 'bin' / 'vc_object_export'
        result = subprocess.run([str(cli), '--db', db.path, '--uuid', uid, '--output', str(output),
                                 '--store', reference['store'], '--generation', reference['generation'],
                                 '--version', str(reference['version']), '--overwrite'], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        exported = json.loads(output.read_text())
        if kind == 'point_collection':
            exported = next(iter(exported['collections'].values()))
        assert exported['coordinates']['scale_factor'] == 2
    with pytest.raises(RuntimeError, match='object version'):
        db.export_geometry(uid, tmp_path / 'wrong.json', version=99)
    with pytest.raises(RuntimeError, match='object version'):
        db.export_geometry(uid, tmp_path / 'wrong.json', version=before, generation=str(uuid.uuid4()))


def test_session_sees_commits_of_another_writer(tmp_path):
    import vc_object_store as vos
    path = tmp_path / 'store.vcobj'
    points = np.stack([*np.mgrid[:4, :5][::-1], np.full((4, 5), 9)], axis=-1).astype('<f4')
    with ObjectStore.create(str(path), author='curator') as origin:
        surface, _ = put(origin, dict(kind='surface', attributes={'scale': [1, 1]}, arrays=[array('points', points)]), 'surface')
    session = vos.ObjectStoreSession()
    attachment = session.attach(str(path), 'service')
    assert session.attachments() == [attachment] and session.writable(attachment)
    assert Path(session.path(attachment)) == path
    with ObjectStore.open(str(path), author='script') as db:
        db.edit_geometry_rectangle(surface, 'points', 1, 1, 1, 1, np.array([7, 7, 7], '<f4').tobytes(),
                                   db.current_version(surface))
    kinds = [event['kind'] for event in session.take_events()]
    assert kinds[0] == 'attached' and 'committed' in kinds
    session.detach(attachment)


def test_surface_vertices_are_missing_by_the_store_rule(db, tmp_path):
    surface = Surface(1, 2, [1, 1], [[1, 2, 3], [-1, -1, -1]])
    assert surface.valid(0, 0) and not surface.valid(0, 1)
    for missing in ([-1, 5, 5], [1, 2, 0], [1, 2, -3]):
        with pytest.raises((RuntimeError, ValueError)):
            Surface(1, 1, [1, 1], [missing]).validate()  # stored missing vertices use exactly (-1,-1,-1)
    grid = Surface.from_arrays(np.array([[[1, 2, 0], [1, 2, 3]]], dtype='<f4'), [1, 1])
    assert grid.points_array()[0, 0].tolist() == [-1, -1, -1] and grid.valid(0, 1)  # z <= 0 is missing
    uid, _ = put(db, grid, 'surface')
    with db.geometry_snapshot() as snapshot:
        assert not snapshot.surface(uid).valid(0, 0) and snapshot.surface(uid).valid(0, 1)
    db.export_geometry(uid, tmp_path / 'out')


def test_attachments_by_role(db):
    owner, _ = put(db, Surface(1, 1, [1, 1], [[1, 2, 3]]), 'surface')
    results, _ = put(db, PointCollection([1], [[1, 2, 3]]), 'point_collection')
    corrections, _ = put(db, PointCollection([1], [[4, 5, 6]]), 'point_collection')
    with db.write(expected_versions=db.select_expected_versions(versions(db, owner, results, corrections))) as tx:
        tx.attach(results, owner, 'fit_results')
        tx.attach(corrections, owner, 'corrections')
    other = lambda edge: edge['b'] if edge['a'] == owner else edge['a']
    assert [other(e) for e in db.attachments(owner, role='corrections')] == [corrections]
    assert sorted(other(e) for e in db.attachments(owner)) == sorted([results, corrections])
    assert db.attachments(owner, role='missing') == []


def test_surface_export_keeps_validity_or_writes_valid_only(db, tmp_path):
    points = np.array([[[1, 2, 3], [4, 5, 6]]], dtype='<f4')
    valid = np.array([[255, 0]], dtype='u1')
    uid = db.upsert_object(dict(kind='surface'))
    db.put_geometry(uid, dict(kind='surface', attributes=dict(scale=[1, 1]), arrays=[
        array('points', points), array('valid', valid)]))
    db.export_geometry(uid, tmp_path / 'masked')
    db.export_geometry(uid, tmp_path / 'valid_only', valid_only=True)
    assert (tmp_path / 'masked' / 'mask.tif').exists() and not (tmp_path / 'valid_only' / 'mask.tif').exists()
    def reingest(name):
        other = ObjectStore.create(str(tmp_path / (name + '.vcobj')), author='t')
        assert not other.ingest_geometry_source('surface', tmp_path / name)['problems']
        return other, other.current_geometry(other.objects_by_kind('surface')[0]['uuid'])
    other, masked = reingest('masked')
    assert np.frombuffer(other.read_geometry_array(masked['uuid'], 'valid'), 'u1').tolist() == [255, 0]
    other.close()
    other, only = reingest('valid_only')
    assert 'valid' not in {a['name'] for a in only['arrays']}
    stored = np.frombuffer(other.read_geometry_array(only['uuid'], 'points'), '<f4').reshape(1, 2, 3)
    assert stored[0, 1].tolist() == [-1, -1, -1] and stored[0, 0].tolist() == [1, 2, 3]
    other.close()


def test_numpy_geometry_and_coordinate_bindings(db):
    from vc_object_store import Umbilicus, geometry_scale_to_volume
    points = np.array([[[1, 2, 3], [-1, -1, -1], [4, 5, 6]]], dtype='<f4')
    surface = Surface.from_arrays(points, [1, 1], np.array([[255, 255, 0]], dtype='u1'))
    assert surface.points_array().tolist() == points.tolist()
    assert surface.valid_mask().tolist() == [[True, False, False]]
    uid, _ = put(db, surface, 'surface')
    bound, _ = put(db, Umbilicus([[1, 2, 3], [4, 5, 6]]), 'umbilicus')
    db.set_meta(bound, 'coordinates', {'volume_uuid': 'vol', 'scale_factor': 4})
    fiber, _ = put(db, Fiber([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0.5, 0, 0], [1, 0, 0]]), 'fiber')
    with db.geometry_snapshot() as snapshot:
        read, valid = snapshot.surface(uid).read_arrays()
        assert read.dtype == np.float32 and read.tolist() == points.tolist()
        assert valid.dtype == bool and valid.tolist() == [[True, False, False]]
        assert snapshot.surface(uid).read_arrays(0, 1, 1, 2)[0].shape == (1, 2, 3)
        assert snapshot.umbilicus(bound).points_array().tolist() == [[1, 2, 3], [4, 5, 6]]
        assert snapshot.fiber(fiber).line_points_array(1).tolist() == [[0.5, 0, 0], [1, 0, 0]]
        assert snapshot.fiber(fiber).control_points_array().shape == (2, 3)
    assert geometry_scale_to_volume(db.object(bound)['meta'], 'vol') == 0.25
    assert geometry_scale_to_volume(db.object(bound)['meta'], 'other') is None
    assert db.unbound_object_count('umbilicus', 'vol') == 0
    assert db.unbound_object_count('surface', 'vol') == 1


def test_numpy_constructors_for_polylines(db):
    from vc_object_store import Umbilicus
    fiber = Fiber.from_arrays(np.array([[0, 0, 0], [2, 0, 0]], '<f8'), np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], '<f8'))
    uid, _ = put(db, fiber, 'fiber')
    with db.geometry_snapshot() as snapshot:
        view = snapshot.fiber(uid)
        assert view.control_point_ids(0, 2) == [0, 1] and view.line_points_array().tolist()[1] == [1, 0, 0]
    assert Umbilicus.from_arrays(np.array([[1, 2, 3]], '<f8')).points == [[1, 2, 3]]


def test_surface_views_read_vertices_without_coordinates_as_the_sentinel(db):
    # The generic schema keeps exact bits; the typed tile read applies the store's rule.
    points = np.array([[[1, 2, 3], [5, -1, 7], [np.nan, 1, 2]]], dtype='<f4')
    uid = db.upsert_object(dict(kind='surface'))
    revision = db.put_geometry(uid, dict(kind='surface', attributes=dict(scale=[1, 1]), arrays=[array('points', points)]))
    assert np.isnan(np.frombuffer(db.read_geometry_array(revision, 'points'), '<f4')[6])
    with db.geometry_snapshot() as snapshot:
        read, valid = snapshot.surface(uid).read_arrays()
    assert read[0, 1].tolist() == [-1, -1, -1] and read[0, 2].tolist() == [-1, -1, -1]
    assert valid.tolist() == [[True, False, False]]
