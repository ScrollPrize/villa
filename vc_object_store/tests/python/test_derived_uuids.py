"""Ingest of sources without canonical UUIDs, using uuid5 identities from a namespace."""
import json
import uuid

import pytest
from vc_object_store import ObjectStore, Surface

NAMESPACE = "4d388e94-79e1-5047-aed1-a901c3dcb146"


def derived(name):
    return str(uuid.uuid5(uuid.UUID(NAMESPACE), name))


def write_v3_fibers(directory, kept_uuid=None):
    """Two linked VC3D version-3 fibers named only by file, as in older datasets."""
    directory.mkdir()
    names = ["anon_0", "anon_1"]
    for i, name in enumerate(names):
        other = names[1 - i]
        document = dict(type="vc3d_fiber", version=3, filename=name + ".json", sequence=i,
                        control_points=[{"position": [i, 0, 0]}, {"position": [i, 1, 0]}],
                        line_points=[[i, 0, 0], [i, 1, 0]],
                        branches=[dict(branch_file=other + ".json", branch_fiber_id=1 - i,
                                       control_point_index=i, branch_control_point_index=1 - i,
                                       control_point_position=[0, 0, 0], branch_control_point_position=[0, 0, 0],
                                       control_point_direction=[1, 0, 0] if i == 0 else [0, 1, 0],
                                       branch_control_point_direction=[0, 1, 0] if i == 0 else [1, 0, 0])])
        if i == 1 and kept_uuid:
            document["uuid"] = kept_uuid
        (directory / (name + ".json")).write_text(json.dumps(document))
    return names


@pytest.mark.parametrize("version", [1, 3])
def test_legacy_fibers_without_uuids(tmp_path, version):
    names = write_v3_fibers(tmp_path / "fibers")
    if version == 1:
        for path in (tmp_path / "fibers").glob("*.json"):
            document = json.loads(path.read_text())
            document["version"] = 1
            document["control_points"] = [p["position"] for p in document["control_points"]]
            path.write_text(json.dumps(document))
    with ObjectStore.create(str(tmp_path / "plain.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers")
        assert {k: report[k] for k in ("ingested", "edges_imported", "problems")} == dict(ingested=2, edges_imported=1, problems=[])
        default_namespace = uuid.UUID("e14f6968-9145-494d-8b06-ab2f2fac7f3b")
        for name in names:
            assert store.object(str(uuid.uuid5(default_namespace, "vc3d_fiber/" + name + ".json")))
    with ObjectStore.create(str(tmp_path / "derived.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers", uuid_namespace=NAMESPACE)
        ids = [derived("fiber:" + name) for name in names]
        assert report == dict(ingested=2, edges_imported=1, problems=[], notices=[], uuids=ids, existing=[],
                              cancelled=False, fatal_error=None)
        edge = store.edges_by_kind("fiber_branch")[0]
        assert {edge["a"], edge["b"]} == set(ids)
        source = store.object(ids[0])["meta"]["source"]
        assert source["uuid_derivation"] == dict(namespace=NAMESPACE, name="fiber:anon_0")
        assert store.object(ids[0])["name"] == "anon_0"
        # The same namespace maps the same files to the same identities, so a repeat is refused.
        again = store.ingest_geometry_source("fiber", tmp_path / "fibers", uuid_namespace=NAMESPACE)
        assert again["ingested"] == 0 and "already exists" in " ".join(again["problems"])
        # One clash rejects the whole batch, and every clash is reported.
        assert again["uuids"] == [] and sorted(again["existing"]) == sorted(ids)


def test_version4_fibers_with_branches_named_by_file(tmp_path):
    """Version-4 files that carry a UUID but name branch targets only by file, as published."""
    names = write_v3_fibers(tmp_path / "fibers")
    ids = [str(uuid.uuid4()) for _ in names]
    for name, uid in zip(names, ids):
        path = tmp_path / "fibers" / (name + ".json")
        document = json.loads(path.read_text())
        document.update(version=4, uuid=uid)
        path.write_text(json.dumps(document))
    with ObjectStore.create(str(tmp_path / "v4.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers")
        assert {k: report[k] for k in ("ingested", "edges_imported", "problems")} == dict(ingested=2, edges_imported=1, problems=[])
        edge = store.edges_by_kind("fiber_branch")[0]
        assert {edge["a"], edge["b"]} == set(ids)


def test_version4_fiber_at_a_coarser_level_takes_the_coordinate_context(tmp_path):
    path = tmp_path / "coarse.json"
    path.write_text(json.dumps(dict(
        type="vc3d_fiber", version=4, uuid=str(uuid.uuid4()), control_points=[{"position": [1, 2, 3]}],
        vc_open_data_coordinate_space="PHerc0139/vol@L1", vc_open_data_source_coordinate_scale_factor=2)))
    with ObjectStore.create(str(tmp_path / "coarse.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", path, coordinate_context={"volume_uuid": "vol", "scale_factor": 0.5})
        assert report["problems"] == []
        assert store.object(report["uuids"][0])["meta"]["coordinates"] == {"volume_uuid": "vol", "scale_factor": 0.5}


def test_canonical_fiber_uuids_are_kept_and_branches_resolve_to_them(tmp_path):
    kept = str(uuid.uuid4())
    write_v3_fibers(tmp_path / "fibers", kept_uuid=kept)
    with ObjectStore.create(str(tmp_path / "mixed.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers", uuid_namespace=NAMESPACE)
        assert {k: report[k] for k in ("ingested", "edges_imported", "problems")} == dict(ingested=2, edges_imported=1, problems=[])
        edge = store.edges_by_kind("fiber_branch")[0]
        assert {edge["a"], edge["b"]} == {derived("fiber:anon_0"), kept}
        assert "uuid_derivation" not in store.object(kept)["meta"]["source"]


def test_point_collections_without_uuids(tmp_path):
    source = tmp_path / "same_windings.json"
    source.write_text(json.dumps({"vc_pointcollections_json_version": "1", "collections": {
        "3": {"name": "a", "points": {"10": {"p": [1.0, 2.0, 3.0]}}},
        "4": {"name": "b", "uuid": str(uuid.uuid4()), "points": {"11": {"p": [4.0, 5.0, 6.0]}}},
    }}))
    with ObjectStore.create(str(tmp_path / "pcl.vcobj"), author="test") as store:
        assert store.ingest_geometry_source("point_collection", source)["problems"]
        report = store.ingest_geometry_source("point_collection", source, uuid_namespace=NAMESPACE)
        assert report["ingested"] == 2 and not report["problems"], report
        uid = derived("point_collection:same_windings:3")
        assert store.object(uid)["name"] == "a"
        assert store.object(uid)["meta"]["source"]["source_collection_id"] == "3"


def test_patch_named_by_directory(db, tmp_path):
    uid = db.upsert_object(dict(kind="surface"))
    db.put_geometry(uid, Surface(1, 2, [1, 1], [[1, 2, 3], [4, 5, 6]]))
    directory = tmp_path / "0000_low_band_final"
    db.export_geometry(uid, directory)
    meta = json.loads((directory / "meta.json").read_text())
    # VC3D stores the directory name as a tifxyz "uuid".
    meta["uuid"] = directory.name
    meta.pop("name", None)
    (directory / "meta.json").write_text(json.dumps(meta))
    with ObjectStore.create(str(tmp_path / "patch.vcobj"), author="test") as store:
        assert store.ingest_geometry_source("surface", directory)["problems"]
        report = store.ingest_geometry_source("surface", directory, uuid_namespace=NAMESPACE)
        assert report["ingested"] == 1 and not report["problems"], report
        assert store.object(derived("patch:0000_low_band_final"))["name"] == "0000_low_band_final"

    del meta["uuid"]
    (directory / "meta.json").write_text(json.dumps(meta))
    with ObjectStore.create(str(tmp_path / "unnamed.vcobj"), author="test") as store:
        assert store.ingest_geometry_source("surface", str(directory) + "/", uuid_namespace=NAMESPACE)["ingested"] == 1
        assert store.object(derived("patch:0000_low_band_final"))


def edit_v3_fiber(directory, name, change):
    path = directory / (name + ".json")
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


@pytest.mark.parametrize("declared,ok", [
    ({"volume_uuid": "B"}, True),
    ({"volume_uuid": "A", "scale_factor": 2}, False),
])
def test_v3_coordinate_space_merges_with_declared_coordinates(tmp_path, declared, ok):
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory)
    for name in names:
        edit_v3_fiber(directory, name, lambda d: d.update(
            coordinates=declared, vc_open_data_coordinate_space="PHerc/B@L0"))
    with ObjectStore.create(str(tmp_path / "frames.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", directory, uuid_namespace=NAMESPACE)
        if ok:
            assert report["ingested"] == 2 and not report["problems"], report
            coordinates = store.object(derived("fiber:" + names[0]))["meta"]["coordinates"]
            assert coordinates == {"volume_uuid": "B", "scale_factor": 1}
        else:
            assert "coordinate conflict" in " ".join(report["problems"]), report
            assert store.object_count("fiber") == 0


@pytest.mark.parametrize("namespace", ["spiral", ""])
def test_namespace_must_be_a_uuid(tmp_path, namespace):
    write_v3_fibers(tmp_path / "fibers")
    with ObjectStore.create(str(tmp_path / "bad.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers", uuid_namespace=namespace)
        assert report["ingested"] == 0 and "invalid UUID" in " ".join(report["problems"])



def test_a_fiber_file_naming_allocated_ids_is_an_ordinary_source_problem(tmp_path):
    write_v3_fibers(tmp_path / "fibers")
    document = dict(type="vc3d_fiber", version=3, filename="alone.json", sequence=2,
                    control_points=[{"position": [5, 0, 0]}, {"position": [5, 1, 0]}], line_points=[[5, 0, 0], [5, 1, 0]],
                    control_points_allocated_ids=[7])
    (tmp_path / "fibers" / "alone.json").write_text(json.dumps(document))
    with ObjectStore.create(str(tmp_path / "plain.vcobj"), author="test") as store:
        report = store.ingest_geometry_source("fiber", tmp_path / "fibers")
        # As for any malformed fiber file: the folder is not imported, and nothing is fatal.
        assert report["ingested"] == 0 and report["fatal_error"] is None
        assert len(report["problems"]) == 1 and "allocated point IDs" in report["problems"][0]
