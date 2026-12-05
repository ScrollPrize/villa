"""Selection, frames and relationship filtering of object-store fit inputs."""
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('vc_object_store')
import object_store_inputs as osi  # noqa: E402
from config import Config  # noqa: E402
from object_store_fixture import (  # noqa: E402
    VOLUME, array, branch, frame, pcl_patch_edge, put_fiber, put_patch, put_pcl)


def _grid(z=20.0, size=6, scale=1):
    rows, cols = np.mgrid[:size, :size]
    return np.stack([np.full(rows.shape, z), rows * 4.0 + 10, cols * 4.0 + 10],
                    axis=-1)


def _line(n=6, z=30.0):
    return [[z, 12.0, 10.0 + 4 * i] for i in range(n)]


def request(**selectors):
    volume = selectors.pop('volume', None)
    approved = selectors.pop('approved', False)
    return osi.InputRequest(
        {kind: osi.Selector(**value) for kind, value in selectors.items()},
        volume, approved)


@pytest.mark.parametrize('value', [True, 1.5, '1', -1, 2**63])
def test_saved_positions_use_native_validation(db, value):
    position = dict(db.status(), commit_sequence=value)
    for decode in (osi.InputPosition.from_provenance, osi.InputPins.from_provenance):
        with pytest.raises((ValueError, RuntimeError), match='commit_sequence'):
            decode({'position': position})
    with pytest.raises((ValueError, RuntimeError), match='commit_sequence'):
        osi.InputPins.from_manifest({'position': position})
    assert osi.InputPosition.from_provenance(dict(db.status(), commit_sequence=0)).commit_sequence == 0


def test_dense_fiber_without_synthetic_controls_materializes_whole_line(db):
    fid = put_fiber(db, _line(), [])
    snapshot = osi.read_snapshot(db, request())
    fibers, links, counts = osi.materialize_fibers(db, snapshot, {}, min_point_spacing=0)
    assert counts['fibers'] == 1 and links == []
    assert fibers[fid]['metadata']['fiber_num_control_points'] == 0
    assert list(fibers[fid]['points']) == list(range(6))
    np.testing.assert_allclose([p['zyx'] for p in fibers[fid]['points'].values()], _line())


@pytest.mark.parametrize('history_enabled', [False, True])
def test_snapshot_uses_numbered_relationship_versions_without_record_generations(tmp_path, history_enabled):
    from vc_object_store import ObjectStore, relationship_reference

    with ObjectStore.create(str(tmp_path / 'input.vcobj'), author='test',
                            history_enabled=history_enabled) as store:
        surface = put_patch(store, _grid())
        collection = put_pcl(store, {3: ([20.0, 14.0, 14.0], None)})
        edge = pcl_patch_edge(store, collection, 3, surface, (1.0, 1.0))
        snapshot = osi.read_snapshot(store, request())
        [relationship] = snapshot.relationships
        assert relationship.uuid == edge
        assert relationship.version == store.edge(edge)['version']
        selected = store.relationships_at_versions(snapshot.request.pins.refs())[0]
        assert relationship.reference == relationship_reference(selected)
        assert relationship.provenance()['reference'] == relationship.reference
        assert relationship.reference['store'] == store.status()['store']
        assert 'generation' not in relationship.provenance()
        assert snapshot.manifest()['position']['generation'] == store.status()['generation']
        # A pinned current snapshot works even without historical storage.
        import dataclasses
        again = osi.read_snapshot(store, dataclasses.replace(
            request(), pins=snapshot.request.pins))
        assert again.digest() == snapshot.digest()
        changed_reference = dict(relationship.reference, store='11111111-1111-4111-8111-111111111111')
        changed = dataclasses.replace(relationship, reference=changed_reference)
        assert changed.provenance()['reference'] != relationship.provenance()['reference']
        assert changed.provenance()['content_sha256'] == relationship.provenance()['content_sha256']
        # Publication provenance does not redefine consumed-content identity.
        manifest = snapshot.manifest()
        manifest['relationships'] = [changed.provenance()]
        assert osi.manifest_digest(manifest) == snapshot.digest()


def test_default_selection_reads_every_active_object_in_uuid_order(db):
    patches = sorted(put_patch(db, _grid(z)) for z in (10.0, 20.0, 30.0))
    pcl = put_pcl(db, {3: ([20.0, 14.0, 14.0], None)})
    fiber = put_fiber(db, _line(), [0, 5])
    db.upsert_object({'kind': 'surface', 'name': 'placeholder'})
    snapshot = osi.read_snapshot(db, request())
    assert [obj.uuid for obj in snapshot.objects_of('surface')] == patches
    assert [obj.uuid for obj in snapshot.objects_of('point_collection')] == [pcl]
    assert [obj.uuid for obj in snapshot.objects_of('fiber')] == [fiber]
    assert snapshot.volume_uuid == VOLUME
    assert snapshot.volume_source == 'inferred'
    assert snapshot.notes == ['skipped 1 surfaces without geometry']


def test_unknown_selector_kind_is_refused():
    # Store kind "patch" became "surface"; a stale key must not select everything.
    with pytest.raises(ValueError, match='unknown object kinds'):
        request(patch={'uuids': ()})


def test_selection_preserves_inherited_source_identity_and_manifest_pins(db):
    """A collection attachment has its own position, not its inherited objects' identities.

    Delegate actual object/geometry/version reads to a real native store while exposing
    a distinct attachment identity. Native collection routing is covered by test_coherent_store.
    """
    import uuid
    import dataclasses
    from vc_object_store import object_reference

    fiber = put_fiber(db, _line(), [0, 5])
    source = object_reference(db.object(fiber))
    class Attachment:
        def __getattr__(self, name):
            return getattr(db, name)

        def status(self):
            return {**db.status(), 'store': owner, 'generation': generation}

        def selected_inputs(self, refs, position, relationship_refs=None):
            # This fixture tests transport, not collection routing. Actual
            # inherited-position validation is native test_coherent_store.
            return db.selected_inputs(refs, dict(position, store=db.status()['store'], generation=db.status()['generation']),
                                      relationship_refs)

    owner, generation = str(uuid.uuid4()), str(uuid.uuid4())
    attachment = Attachment()
    snapshot = osi.read_snapshot(attachment, request())
    assert snapshot.pins().refs() == [source]
    assert snapshot.request.pins.refs() == [source]
    pins = osi.InputPins.from_manifest(snapshot.manifest())
    assert pins.refs() == [source]
    assert osi.InputPins.from_provenance(pins.provenance()).refs() == [source]
    again = osi.read_snapshot(attachment, dataclasses.replace(request(), pins=pins))
    assert again.digest() == snapshot.digest()
    with pytest.raises(ValueError, match='regenerate'):
        osi.InputPins.from_provenance(dict(position=osi.InputPosition.of_status(db.status()).provenance(),
                                          objects={fiber: source['version']}))
    original = dict(source)
    with pytest.raises(ValueError, match='regenerate'):
        osi.InputPins.from_provenance(dict(position=dict(store=owner, generation=generation,
                                                       commit_sequence=0), objects={fiber: 1}))
    assert source == original


def test_reference_only_pins_validate_boundary_and_carry_reference_unchanged(db):
    from vc_object_store import object_reference, TransactionConflict
    fiber = put_fiber(db, _line(), [0, 5])
    reference = object_reference(db.object(fiber))
    value = dict(position=osi.InputPosition.of_status(db.status()).provenance(),
                 references={fiber: reference}, selection={'fiber': [fiber]})
    pins = osi.InputPins.from_provenance(value)
    assert pins.refs()[0] is pins.references[fiber]
    assert pins.provenance()['references'] is pins.references
    assert 'objects' not in pins.provenance()
    assert osi.InputPins.from_provenance(pins.provenance()).refs() == [reference]
    command = osi.link_request(db.status(), {}, author='test', read_references=pins.refs())
    assert command['command_version'] == 3
    assert command['read_dependencies'][fiber] is pins.references[fiber]
    assert 'expected_object_references' not in command
    command['operations'] = []
    db.submit(command)
    assert object_reference(db.object(fiber)) == reference
    wrong_owner = osi.link_request(db.status(), {}, author='test', read_references=[dict(reference, store=fiber)])
    wrong_owner['operations'] = []
    with pytest.raises(TransactionConflict):
        db.submit(wrong_owner)
    with pytest.raises(ValueError, match='inconsistent exact input reference'):
        osi.InputPins.from_provenance(dict(value, references={VOLUME: reference}))
    with pytest.raises(ValueError):
        osi.InputPins.from_provenance(dict(value, references={fiber: dict(reference, version=0)}))


@pytest.mark.parametrize('bad', [[], None, '', 1, True])
def test_saved_pin_maps_are_not_coerced_to_empty(db, bad):
    base = dict(position=osi.InputPosition.of_status(db.status()).provenance())
    for field in ('references', 'selection'):
        with pytest.raises(ValueError, match='maps'):
            osi.InputPins.from_provenance(dict(base, **{field: bad}))


@pytest.mark.parametrize('bad', [{}, None, '', 1, True])
def test_saved_pin_selection_arrays_are_validated_once(db, bad):
    value = dict(position=osi.InputPosition.of_status(db.status()).provenance(),
                 references={}, selection={'fiber': bad})
    with pytest.raises(ValueError, match='arrays'):
        osi.InputPins.from_provenance(value)
    assert osi.InputPins.from_provenance(dict(value, selection={'fiber': []})).refs() == []


def test_marker_read_passes_complete_receipt_reference_unchanged():
    reference = dict(store='11111111-1111-4111-8111-111111111111',
                     generation='22222222-2222-4222-8222-222222222222',
                     object='33333333-3333-4333-8333-333333333333', version=7)
    class Reader:
        def objects_at_versions(self, refs):
            assert refs == [reference]
            assert refs[0] is reference
            return [dict(record=dict(meta=dict(commit_sequence=9)))]
    assert osi._link_marker_at(Reader(), reference) == dict(commit_sequence=9)
    assert osi._link_marker_at(Reader(), None) is None


def test_explicit_selectors_tags_and_empty_matches(db):
    a = put_patch(db, _grid(10.0), tags=['keep'])
    b = put_patch(db, _grid(20.0))
    put_patch(db, _grid(30.0))
    snapshot = osi.read_snapshot(db, request(
        surface={'uuids': (b,), 'tags': ('keep',)},
        fiber={'tags': ('absent',)}, volume=VOLUME))
    assert [obj.uuid for obj in snapshot.objects_of('surface')] == sorted([a, b])
    # A selector matching nothing selects nothing, never everything.
    assert snapshot.objects_of('fiber') == []
    assert snapshot.manifest()['selection']['fiber']['count'] == 0


def test_explicit_selection_problems_are_reported_together(db):
    missing = '00000000-0000-4000-8000-00000000dead'
    empty = db.upsert_object({'kind': 'surface', 'name': 'placeholder'})
    pcl = put_pcl(db, {0: ([20.0, 14.0, 14.0], None)})
    with pytest.raises(osi.ObjectStoreInputError) as error:
        osi.read_snapshot(db, request(surface={'uuids': (missing, pcl)}))
    assert len(error.value.problems) == 2
    with pytest.raises(osi.ObjectStoreInputError, match='has no geometry'):
        osi.read_snapshot(db, request(surface={'uuids': (empty,)}))


def test_the_volume_is_inferred_configured_or_refused(db):
    # Undeclared: it must be configured; an empty selection with one is valid.
    with pytest.raises(osi.ObjectStoreInputError, match='configure fit_volume_uuid'):
        osi.read_snapshot(db, request())
    assert osi.read_snapshot(db, request(volume=VOLUME)).objects == {}
    put_patch(db, _grid())
    put_pcl(db, {0: ([20.0, 14.0, 14.0], None)})
    assert osi.read_snapshot(db, request()).volume_source == 'inferred'
    explicit = osi.read_snapshot(db, request(volume=VOLUME))
    assert (explicit.volume_uuid, explicit.volume_source) == (VOLUME, 'configured')
    with pytest.raises(osi.ObjectStoreInputError, match='does not match'):
        osi.read_snapshot(db, request(volume='other-volume'))
    # Conflicting volumes fail even when one is configured.
    put_patch(db, _grid(30.0), coordinates=frame(volume='other-volume'))
    for volume in (None, VOLUME):
        with pytest.raises(osi.ObjectStoreInputError, match='different volumes'):
            osi.read_snapshot(db, request(volume=volume))


def test_an_undeclared_volume_names_the_command_creating_a_store_declaring_it(db, tmp_path):
    # The refusal names the command; the store it creates holds one empty
    # point collection, from which the fit volume is inferred.
    with pytest.raises(osi.ObjectStoreInputError) as error:
        osi.read_snapshot(db, request())
    command = osi.declare_volume_command(VOLUME, str(tmp_path / 'declared.vcobj'))
    assert error.value.problems == [osi.undeclared_volume_problem()]
    assert osi.declare_volume_command() in error.value.problems[0]
    python, *args = shlex.split(command)
    assert python == sys.executable and args[-1] == '$USER'
    # An unset $USER expands to '': the store's author falls back.
    subprocess.run([python, *args[:-1], ''], check=True)
    from vc_object_store import ObjectStore
    with ObjectStore.open(str(tmp_path / 'declared.vcobj'), read_only=True) as store:
        snapshot = osi.read_snapshot(store, request())
        assert (snapshot.volume_uuid, snapshot.volume_source) == (VOLUME, 'inferred')
        pcls, _ = osi.materialize_point_collections(store, snapshot, {})
    assert [pcl['points'] for pcl in pcls.values()] == [{}]
    # The report reads it as its store argument.
    assert osi.main([str(tmp_path / 'declared.vcobj')]) == 0


@pytest.mark.parametrize('selection', [[], ['--pcl-tag', 'walks']])
def test_the_report_names_its_own_arguments_for_an_undeclared_volume(db, capsys, selection):
    # The report takes the volume as --volume and a store as its positional
    # argument, not the fit's fit_volume_uuid and --object-store; the store
    # command applies only while it selects every point collection.
    window = ['--z-begin', '0', '--z-end', '64']
    assert osi.main([db.path, *window, *selection]) == 1
    error = capsys.readouterr().err
    assert '--object-store' not in error and 'fit_volume_uuid' not in error
    assert "pass the fit volume's UUID as --volume VOLUME" in error
    assert (osi.declare_volume_command() in error) == (not selection)
    assert error == 'error: ' + osi.undeclared_volume_problem(
        every_pcl_selected=not selection, tool='report') + '\n'
    assert osi.main([db.path, *window, *selection, '--volume', VOLUME]) == 0


def test_every_object_without_a_frame_is_reported(db):
    put_patch(db, _grid())
    first = put_patch(db, _grid(30.0), coordinates=None, name='first')
    second = put_pcl(db, {0: ([20.0, 14.0, 14.0], None)},
                     coordinates={'volume_uuid': VOLUME}, name='second')
    with pytest.raises(osi.ObjectStoreInputError) as error:
        osi.read_snapshot(db, request())
    problems = '\n'.join(error.value.problems)
    assert first in problems and second in problems
    assert 'unknown geometry coordinate frame' in problems


@pytest.mark.parametrize('scale', [0.25, 1, 2])
def test_frame_conversion_round_trips_mixed_scales(db, scale):
    grid = _grid()
    grid[0, 0] = -1
    patch = put_patch(db, grid, scale=(0.25, 0.5), coordinates=frame(scale))
    put_patch(db, _grid(40.0), coordinates=frame(1))
    snapshot = osi.read_snapshot(db, request())
    obj = snapshot.objects[patch]
    assert obj.frame.scale_factor == scale
    arrays, attributes = osi.read_geometry(db, obj.geometry_revision, ['points'])
    points = arrays['points']
    invalid = np.all(points == -1, axis=-1)
    zyxs = obj.frame.xyz_to_fit_zyx(points, invalid)
    np.testing.assert_allclose(zyxs, grid, atol=1e-4)
    assert (zyxs[0, 0] == -1).all()
    np.testing.assert_allclose(
        obj.frame.grid_scale_to_fit(attributes['scale']), [0.25, 0.5])


def test_a_fit_level_converts_frames_to_its_voxels(db):
    patch = put_patch(db, _grid(), scale=(0.25, 0.5), coordinates=frame(2))
    config = Config().as_dict()
    config.update(fit_volume_level=2, input_use_outer_shell=False,
                  loss_weight_shell_outer=0, dense_spacing_mode='grad_mag')
    request = osi.request_from_config(config)
    assert request.fit_volume_level == 2 and request.fit_scale == 4
    obj = osi.read_snapshot(db, request).objects[patch]
    arrays, attributes = osi.read_geometry(db, obj.geometry_revision, ['points'])
    # Stored at 2x the volume's voxels; the fit's are 4 of the volume's.
    np.testing.assert_allclose(obj.frame.xyz_to_fit_zyx(arrays['points']),
                               _grid() / 4, atol=1e-4)
    # Grid steps per fit voxel: 4x those per volume voxel.
    np.testing.assert_allclose(obj.frame.grid_scale_to_fit(attributes['scale']),
                               [0.25 * 4, 0.5 * 4])


def test_relationship_filtering_and_endpoint_order(db):
    patch = put_patch(db, _grid())
    other_patch = put_patch(db, _grid(40.0))
    pcl = put_pcl(db, {0: ([20.0, 10.0, 10.0], None), 1: ([20.0, 14.0, 14.0], None),
                       2: ([20.0, 18.0, 18.0], None)})
    a = put_fiber(db, _line(), [0, 5], [10, 20])
    b = put_fiber(db, _line(z=34.0), [0, 5], [30, 40])
    pending = pcl_patch_edge(db, pcl, 0, patch, (0.0, 0.0))
    approved = pcl_patch_edge(db, pcl, 1, patch, (1.0, 1.0))
    db.set_approval(approved, 'approved')
    rejected = pcl_patch_edge(db, pcl, 2, patch, (2.0, 2.0))
    db.set_approval(rejected, 'rejected')
    outside = pcl_patch_edge(db, pcl, 1, other_patch, (1.0, 1.0))
    ordinary = branch(db, b, 30, a, 20)
    adjacent = branch(db, a, 10, b, 40, adjacent=True)

    snapshot = osi.read_snapshot(db, request(surface={'uuids': (patch,)}))
    consumed = {rel.uuid: rel for rel in snapshot.relationships}
    assert set(consumed) == {pending, approved, ordinary, adjacent}
    assert outside not in consumed
    assert snapshot.exclusions == {'rejected': 1, 'endpoint outside selection': 1}
    assert consumed[adjacent].family == 'fiber_branch'
    edge = consumed[pending]
    assert (edge.family, edge.a, edge.b) == ('pcl_patch', patch, pcl)
    assert edge.b_anchor['points'][0]['array'] == 'point_ids'
    fiber_edge = consumed[ordinary]
    assert (fiber_edge.a, fiber_edge.b) == tuple(sorted([a, b]))

    approved_only = osi.read_snapshot(db, request(
        surface={'uuids': (patch,)}, approved=True))
    assert [rel.uuid for rel in approved_only.relationships] == [approved]
    assert approved_only.exclusions['pending (approved-only)'] == 3


def test_manifest_records_frames_and_its_digest_follows_inputs(db, tmp_path):
    patch = put_patch(db, _grid(), coordinates=frame(2))
    pcl = put_pcl(db, {0: ([20.0, 14.0, 14.0], None)})
    edge = pcl_patch_edge(db, pcl, 0, patch, (1.0, 1.0))
    snapshot = osi.read_snapshot(db, request())
    manifest = snapshot.manifest()
    assert manifest['units'] == osi.FIT_UNITS
    assert {obj['uuid']: obj['scale_factor'] for obj in manifest['objects']} == {
        patch: 2, pcl: 1}
    assert manifest['relationships'][0]['uuid'] == edge
    incomplete = json.loads(json.dumps(manifest))
    incomplete['relationships'][0].pop('reference')
    for read in (osi.InputPins.from_manifest, osi.manifest_digest):
        with pytest.raises(ValueError, match='regenerate'):
            read(incomplete)
    assert osi.validated_manifest_references({'relationships': []}) == {}
    original = manifest['objects'][0]
    conflicting = dict(original, version=original['version'] + 1,
                       reference=dict(original['reference'], version=original['version'] + 1))
    for duplicate in (original, conflicting):
        repeated = json.loads(json.dumps(manifest))
        repeated['objects'].append(duplicate)
        for read in (osi.InputPins.from_manifest, osi.manifest_digest):
            with pytest.raises(ValueError, match='regenerate'):
                read(repeated)
    repeated = json.loads(json.dumps(manifest))
    repeated['outer_shell'] = repeated['objects'][0]
    with pytest.raises(ValueError, match='duplicate object'):
        osi.validated_manifest_references(repeated)
    # A position-only request is current/position discovery, not partial pins.
    discovery = osi.InputPins.from_provenance({'position': snapshot.position.provenance()})
    assert not discovery.pinned
    assert snapshot.digest() == osi.read_snapshot(db, request()).digest()
    db.set_approval(edge, 'approved')
    assert snapshot.digest() != osi.read_snapshot(db, request()).digest()

    report = tmp_path / 'report.json'
    assert osi.main([db.path, '--json', str(report)]) == 0
    written = json.loads(report.read_text())
    assert written['manifest']['volume_uuid'] == VOLUME
    assert any('pcl_patch 1' in line for line in written['report'])


def test_manifest_validation_reuses_decoded_references(db, monkeypatch):
    import vc_object_store
    put_patch(db, _grid())
    snapshot = osi.read_snapshot(db, request())
    manifest = snapshot.manifest()
    decode = vc_object_store.manifest_references
    decoded = []
    def counted(value):
        result = decode(value)
        decoded.append(result['objects'])
        return result
    monkeypatch.setattr(vc_object_store, 'manifest_references', counted)
    pins = osi.InputPins.from_manifest(manifest)
    assert len(decoded) == 1 and pins.references is decoded[0]
    assert pins.references == {entry['uuid']: entry['reference'] for entry in manifest['objects']}
    decoded.clear()
    assert osi.resume_problems({'object_store': manifest}, SimpleNamespace(manifest=manifest)) == []
    assert len(decoded) == 2


def test_the_outer_shell_is_read_on_its_own_never_as_a_patch(db):
    patch = put_patch(db, _grid(10.0), tags=['keep'])
    shell = put_patch(db, _grid(30.0, size=8), tags=[osi.OUTER_SHELL_TAG, 'keep'])
    # Neither the default selection nor a tag it shares makes it a patch...
    for selected in (request(), request(surface={'tags': ('keep',)})):
        snapshot = osi.read_snapshot(db, selected)
        assert [obj.uuid for obj in snapshot.objects_of('surface')] == [patch]
        assert snapshot.outer_shell.uuid == shell
    # ...and naming it as one is refused.
    with pytest.raises(osi.ObjectStoreInputError, match='is the outer shell'):
        osi.read_snapshot(db, request(surface={'uuids': (shell,)}))
    # Its revision is part of the manifest and so of the digest.
    snapshot = osi.read_snapshot(db, request())
    assert snapshot.manifest()['outer_shell']['uuid'] == shell
    # Exact pins identify owners without changing the consumed-content digest.
    manifest = snapshot.manifest()
    legacy = json.loads(json.dumps(manifest))
    legacy['outer_shell'].pop('reference')
    for entry in legacy['objects']:
        entry.pop('reference')
    with pytest.raises(ValueError, match='regenerate'):
        osi._compared(legacy)
    assert any(line.startswith('outer shell: ') and shell in line
               for line in osi.snapshot_report(snapshot))
    moved = _grid(31.0, size=8)[..., ::-1].astype('<f4')
    db.put_geometry(shell, {'kind': 'surface', 'attributes': {'scale': [1, 1]},
                            'arrays': [array('points', moved, '<f4')]},
                    expected_version=db.current_version(shell))
    assert osi.read_snapshot(db, request()).digest() != snapshot.digest()
    # It materializes whole, in the fit frame, beside the patches.
    inputs = osi.materialize(db, osi.read_snapshot(db, request()), z_begin=0, z_end=64,
                             z_margin=0, erode_cells_default=0)
    assert list(inputs.patches) == [patch]
    assert inputs.outer_shell.zyxs.shape == (8, 8, 3)
    assert float(inputs.outer_shell.zyxs[0, 0, 0]) == 31.0


def test_a_committed_spiral_fit_is_never_a_fit_input(db):
    patch = put_patch(db, _grid(10.0), tags=['keep'])
    before = osi.read_snapshot(db, request())
    fit = put_patch(db, _grid(30.0, size=8), tags=[osi.SPIRAL_FIT_TAG, 'keep'])
    # Neither the default selection nor a tag it shares takes it in, so the
    # inputs a commit recorded still match the session's after the commit...
    for selected in (request(), request(surface={'tags': ('keep',)})):
        snapshot = osi.read_snapshot(db, selected)
        assert [obj.uuid for obj in snapshot.objects_of('surface')] == [patch]
    assert osi.read_snapshot(db, request()).digest() == before.digest()
    # ...and naming it is refused.
    with pytest.raises(osi.ObjectStoreInputError, match='is a committed Spiral fit'):
        osi.read_snapshot(db, request(surface={'uuids': (fit,)}))


def test_the_outer_shell_is_one_surface_and_required_when_the_fit_needs_it(db):
    put_patch(db, _grid(10.0))
    required = osi.InputRequest(outer_shell='required')
    with pytest.raises(osi.ObjectStoreInputError, match=f'no surface is tagged {osi.OUTER_SHELL_TAG}'):
        osi.read_snapshot(db, required)
    assert osi.read_snapshot(db, request()).outer_shell is None
    first = put_patch(db, _grid(30.0), tags=[osi.OUTER_SHELL_TAG])
    # A fit that does not read the shell ignores it.
    assert osi.read_snapshot(db, osi.InputRequest(outer_shell='off')).outer_shell is None
    second = put_patch(db, _grid(40.0), tags=[osi.OUTER_SHELL_TAG])
    with pytest.raises(osi.ObjectStoreInputError, match='2 surfaces are tagged') as refused:
        osi.read_snapshot(db, request())
    assert first in str(refused.value) and second in str(refused.value)
    # The configuration decides the mode.
    from config import Config
    assert osi.request_from_config(Config().as_dict()).outer_shell == 'required'
    assert osi.request_from_config(Config({
        'loss_weight_shell_outer': 0, 'dense_spacing_mode': 'grad_mag'}).as_dict()
    ).outer_shell == 'optional'
    assert osi.request_from_config(Config({
        'input_use_outer_shell': False, 'loss_weight_shell_outer': 0,
        'dense_spacing_mode': 'grad_mag'}).as_dict()).outer_shell == 'off'
