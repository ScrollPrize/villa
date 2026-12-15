"""Numbered history, checked requests, artifacts and selection records from Python."""
import uuid
from pathlib import Path

import pytest

import vc_object_store as vos


def create(db, name, status):
    obj = str(uuid.uuid4())
    request = dict(command_version=3, request=str(uuid.uuid4()), store=status["store"],
                   generation=status["generation"], author="py", expected_objects={obj: None},
                   expected_relationships={}, read_dependencies={}, expected_commit_sequence=None,
                   operations=[dict(op="create_object", record=dict(uuid=obj, kind="note", name=name))])
    return obj, request, db.submit(request)


def test_checked_request_versions_and_selection_record(db):
    status = db.status()
    a, request, receipt = create(db, "a", status)
    assert db.submit(request)["replayed"] and db.receipt(request["request"]) is not None
    b, _, _ = create(db, "b", status)
    assert db.current_version(a) == 1 and db.status()["commit_sequence"] == status["commit_sequence"] + 2

    stale = dict(request, request=str(uuid.uuid4()), expected_objects={a: None},
                 operations=[dict(op="set_meta", uuid=a, key="x", value=1)])
    with pytest.raises(RuntimeError):
        db.submit(stale)

    rows = {r["uuid"]: r for r in db.select_objects(object_kind="note")}
    assert rows[a]["version"] == 1 and rows[a]["version_generation"] == status["generation"]
    assert rows[a]["version_store"] == status["store"]

    ref = dict(store=status["store"], generation=status["generation"], object=a, version=1)
    missing = dict(ref, version=9)
    found = db.objects_at_versions([ref, missing])
    assert found[0]["record"]["name"] == "a" and found[1] is None
    assert db.relationships_at_versions([ref]) == []
    changes = db.changes_since(dict(store=status["store"], generation=status["generation"], sequence=0))
    assert {c["uuid"] for commit in changes["commits"] for c in commit["changes"]} >= {a, b}

    record = db.record_selection(dict(selection=dict(kind="note")))
    assert record["commit_sequence"] == db.status()["commit_sequence"]
    assert sorted(o["object"] for o in record["objects"]) == sorted([a, b])
    data = vos.encode_selection_record(record)
    assert len(data) < 1024 and vos.decode_selection_record(data) == record
    with pytest.raises(ValueError):
        vos.decode_selection_record(data[:-1])


def test_artifacts_named_by_manifest(db, tmp_path):
    status = db.status()
    obj, _, _ = create(db, "model", status)
    source = tmp_path / "weights.bin"
    source.write_bytes(b"abc" * 1000)
    digest = db.put_artifact(source)
    assert db.artifact_length(digest) == 3000 and db.artifact_length("0" * 64) is None
    assert db.read_artifact(digest, 3, 3) == b"abc"
    manifest = vos.artifact_manifest_json([dict(name="w/weights.bin", sha256=digest, length=3000)])
    request = dict(command_version=3, request=str(uuid.uuid4()), store=status["store"],
                   generation=status["generation"], author="py", expected_objects={obj: vos.object_reference(db.object(obj))},
                   expected_relationships={}, read_dependencies={}, expected_commit_sequence=None,
                   operations=[dict(op="set_meta", uuid=obj, key=vos.ARTIFACTS_META_KEY, value=__import__("json").loads(manifest))])
    db.submit(request)
    assert db.current_object_revision(obj)["record"]["meta"]["artifacts"][0]["sha256"] == digest
    unheld = dict(request, request=str(uuid.uuid4()), expected_objects={obj: vos.object_reference(db.object(obj))},
                  operations=[dict(op="set_meta", uuid=obj, key="artifacts",
                                   value=[dict(name="x", sha256="1" * 64, length=1)])])
    with pytest.raises(Exception):
        db.submit(unheld)
    assert db.current_version(obj) == 2


def test_checked_write_carries_full_handles(db):
    a, _, _ = create(db, "a", db.status())
    b, _, _ = create(db, "b", db.status())
    a_ref = vos.object_reference(db.object(a))
    b_ref = vos.object_reference(db.object(b))
    with db.write(expected_versions={a: a_ref}, read_dependencies={b: b_ref}) as write:
        write.set_meta(a, "derived", 1)
    assert db.current_version(a) == a_ref["version"] + 1
    wrong_owner = dict(b_ref, store=str(uuid.uuid4()))
    with pytest.raises(RuntimeError):
        with db.write(read_dependencies={b: wrong_owner}):
            pass
    with pytest.raises(RuntimeError):
        with db.write(expected_versions={a: a_ref}):
            pass


def test_session_artifacts_across_history_reset(db, db_path, tmp_path):
    status = db.status()
    obj, _, _ = create(db, "model", status)
    session = vos.ObjectStoreSession()
    attachment = session.attach(db_path, "pytest")
    original = tmp_path / "original.bin"
    original.write_bytes(b"old artifact")
    first = session.publish_artifacts(attachment, vos.object_reference(session.current_object(attachment, obj)["record"]), {"original.bin": str(original)})
    version, generation = first["objects"][obj], first["generation"]
    db.start_history_generation("restored backup")
    files = session.artifacts(attachment, obj, version=version, generation=generation)
    assert [f["name"] for f in files] == ["original.bin"]
    newer = tmp_path / "newer.bin"
    newer.write_bytes(b"new artifact")
    session.publish_artifacts(attachment, vos.receipt_object_reference(first, obj), {"newer.bin": str(newer)})
    assert {f["name"] for f in session.artifacts(attachment, obj)} == {"original.bin", "newer.bin"}
    output = tmp_path / "historical"
    assert session.materialize_artifacts(attachment, obj, str(output), version=version, generation=generation) == files
    assert (output / "original.bin").read_bytes() == original.read_bytes()
    cached = session.artifact_file(attachment, obj, "original.bin", str(tmp_path / "cache"),
                                   version=version, generation=generation)
    assert Path(cached).read_bytes() == original.read_bytes()


def test_a_relationship_is_read_as_each_of_its_versions_recorded_it(db):
    status = db.status()
    a, b = (db.upsert_object(dict(kind="note", name=name)) for name in "ab")
    edge = db.add_edge(dict(kind="declared_reference", a=a, b=b, meta=dict(n=1)))
    db.remove_edge(edge)
    assert db.add_edge(dict(uuid=edge, kind="declared_reference", a=a, b=b, meta=dict(n=2))) == edge
    assert db.current_relationship_version(edge) == 3
    at = lambda version: db.relationship_at_version(status["store"], status["generation"], edge, version)
    assert at(1)["record"]["meta"] == dict(n=1) and at(1)["version"] == 1
    assert at(2) is None  # the removal
    assert at(3)["record"]["meta"] == dict(n=2)
    assert at(4) is None
    changes = db.changes_since(dict(store=status["store"], generation=status["generation"], sequence=status["commit_sequence"]))
    assert [(c["version"], c["deleted"]) for commit in changes["commits"] for c in commit["changes"] if c["uuid"] == edge] == \
        [(1, False), (2, True), (3, False)]
