"""Ingest of sources without canonical UUIDs, using uuid5 identities from a namespace."""
import json
import sys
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


def rewrite_fibers(directory, **fields):
    """Set the same top-level fields in every fiber file; None removes one."""
    for path in directory.glob("*.json"):
        document = json.loads(path.read_text())
        document.update(fields)
        path.write_text(json.dumps({k: v for k, v in document.items() if v is not None}))


def ingest_fibers(tmp_path, source, **options):
    """Ingest into a fresh store: the report, the fiber UUIDs and each edge's endpoints."""
    with ObjectStore.create(str(tmp_path / (uuid.uuid4().hex + ".vcobj")), author="test") as store:
        report = store.ingest_geometry_source("fiber", source, **options)
        edges = [{e["a"], e["b"]} for e in store.edges_by_kind("fiber_branch")]
        assert store.object_count("fiber") == report["ingested"]
        return report, set(report["uuids"]), edges


@pytest.mark.parametrize("namespace", [None, NAMESPACE])
@pytest.mark.parametrize("kept_uuid", [None, str(uuid.uuid4())])
@pytest.mark.parametrize("field", ["branches", "adjacent_branches"])
def test_version4_branches_named_only_by_file(tmp_path, namespace, kept_uuid, field):
    """VC3D's version-4 files from before the store, as in the published PHerc0139 and PHerc0332 fibers."""
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory, kept_uuid=kept_uuid)
    if field == "adjacent_branches":
        for name in names:
            path = directory / (name + ".json")
            document = json.loads(path.read_text())
            document["adjacent_branches"] = document.pop("branches")
            path.write_text(json.dumps(document))
    options = {} if namespace is None else dict(uuid_namespace=namespace)
    _, version3_ids, version3_edges = ingest_fibers(tmp_path, directory, **options)
    rewrite_fibers(directory, version=4)
    # The folder, or either file on its own, gives the fibers and link that version 3 gives.
    for source in (directory, *(directory / (name + ".json") for name in names)):
        report, ids, edges = ingest_fibers(tmp_path, source, **options)
        assert report["problems"] == [] and report["ingested"] == 2 and report["edges_imported"] == 1
        assert ids == version3_ids and edges == version3_edges == [ids]
        assert kept_uuid is None or kept_uuid in ids


def test_version4_branch_resolution_is_per_branch(tmp_path):
    """One file can hold a branch with a target UUID next to one that names only a file."""
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory, kept_uuid=str(uuid.uuid4()))
    rewrite_fibers(directory, version=4)
    path = directory / (names[0] + ".json")
    document = json.loads(path.read_text())
    peer = json.loads((directory / (names[1] + ".json")).read_text())["uuid"]
    document["branches"].append({**document["branches"][0], "target_uuid": peer, "branch_file": "not-needed.json"})
    path.write_text(json.dumps(document))
    report, ids, edges = ingest_fibers(tmp_path, directory)
    assert report["problems"] == [] and report["ingested"] == 2 and edges == [ids]
    # A target UUID that is present is never replaced by what branch_file names.
    document["branches"][1].update(target_uuid=str(uuid.uuid4()), branch_file=names[1] + ".json")
    path.write_text(json.dumps(document))
    report, ids, _ = ingest_fibers(tmp_path, directory)
    assert ids == set() and "does not match its artifact" in " ".join(report["problems"])


def test_version4_branch_without_uuid_or_file_is_refused(tmp_path):
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory)
    rewrite_fibers(directory, version=4)
    path = directory / (names[0] + ".json")
    document = json.loads(path.read_text())
    del document["branches"][0]["branch_file"]
    path.write_text(json.dumps(document))
    report, ids, _ = ingest_fibers(tmp_path, directory)
    assert ids == set() and "target_uuid" in " ".join(report["problems"])


def test_version4_level0_frame_binds_like_version3(tmp_path):
    """Pre-store version-4 files name their frame as version 3 does; only level 0 is exactly a store frame."""
    directory = tmp_path / "fibers"
    write_v3_fibers(directory, kept_uuid=str(uuid.uuid4()))
    bound = dict(volume_uuid="20260102150214", scale_factor=1)
    unbound = dict(volume_uuid=None, scale_factor=None)

    def coordinates(**options):
        with ObjectStore.create(str(tmp_path / (uuid.uuid4().hex + ".vcobj")), author="test") as store:
            report = store.ingest_geometry_source("fiber", directory, **options)
            assert report["problems"] == [] and report["ingested"] == 2 and report["edges_imported"] == 1
            metas = [store.object(uid)["meta"] for uid in report["uuids"]]
            return [meta["coordinates"] for meta in metas], [meta["source"] for meta in metas]

    level0 = "PHerc0139/20260102150214@L0"
    rewrite_fibers(directory, version=3, vc_open_data_coordinate_space=level0)
    assert coordinates()[0] == [bound, bound]
    rewrite_fibers(directory, version=4)
    frames, sources = coordinates()
    assert frames == [bound, bound]
    # The file's own fields stay with a version-4 fiber.
    assert all(source["vc_open_data_coordinate_space"] == level0 for source in sources)
    # Anything but level 0 at scale 1 imports as it did before: unbound, or in the frame the import names.
    context = dict(volume_uuid="20260102150214", scale_factor=0.5)
    for fields in (dict(vc_open_data_coordinate_space="PHerc0139/20260102150214@L1"),
                   dict(vc_open_data_source_coordinate_scale_factor=2),
                   dict(vc_open_data_coordinate_space="no frame"), dict(vc_open_data_coordinate_space=7),
                   dict(vc_open_data_coordinate_space=None)):
        rewrite_fibers(directory, **fields)
        assert coordinates()[0] == [unbound, unbound], fields
        assert coordinates(coordinate_context=context)[0] == [context, context], fields
        rewrite_fibers(directory, vc_open_data_coordinate_space=level0,
                       vc_open_data_source_coordinate_scale_factor=None)
    # A file that states its coordinates keeps them.
    rewrite_fibers(directory, coordinates=dict(volume_uuid="other", scale_factor=2))
    assert coordinates()[0] == [dict(volume_uuid="other", scale_factor=2)] * 2


@pytest.fixture()
def folds_case(tmp_path):
    (tmp_path / "Probe").touch()
    return (tmp_path / "pROBE").exists()


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("namespace", [None, NAMESPACE])
def test_fiber_opened_by_another_spelling_keeps_one_identity(tmp_path, folds_case, version, namespace):
    if not folds_case:
        pytest.skip("needs a case-insensitive volume (macOS default, or pytest --basetemp on one)")
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory)
    rewrite_fibers(directory, version=version)
    options = {} if namespace is None else dict(uuid_namespace=namespace)
    _, exact_ids, _ = ingest_fibers(tmp_path, directory, **options)
    # The path given, whose peer links back to the real name.
    report, ids, edges = ingest_fibers(tmp_path, directory / "ANON_0.JSON", **options)
    assert report["problems"] == [] and ids == exact_ids and edges == [ids]
    # The branch_file, from the folder and from each file.
    path = directory / (names[0] + ".json")
    document = json.loads(path.read_text())
    document["branches"][0]["branch_file"] = "Anon_1.json"
    path.write_text(json.dumps(document))
    for source in (directory, path, directory / "aNON_0.json", directory / "ANON_1.json"):
        report, ids, edges = ingest_fibers(tmp_path, source, **options)
        assert report["problems"] == [] and ids == exact_ids and edges == [ids]


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("namespace", [None, NAMESPACE])
def test_fibers_whose_names_differ_only_in_case_stay_distinct(tmp_path, folds_case, version, namespace):
    if folds_case:
        pytest.skip("needs a case-sensitive volume")
    directory = tmp_path / "fibers"
    names = write_v3_fibers(directory)
    rewrite_fibers(directory, version=version)
    options = {} if namespace is None else dict(uuid_namespace=namespace)
    # A spelling that names no file is an absent peer, not a guess at a similar one.
    path = directory / (names[0] + ".json")
    exact = path.read_text()
    path.write_text(exact.replace("anon_1.json", "ANON_1.json"))
    report, ids, _ = ingest_fibers(tmp_path, directory, **options)
    assert ids == set() and "branch target file is absent" in " ".join(report["problems"])
    path.write_text(exact)
    # A third file is its own fiber, linked to nothing, though its name differs only in case.
    other = json.loads(exact)
    other["branches"] = []
    (directory / "ANON_0.json").write_text(json.dumps(other))
    report, ids, edges = ingest_fibers(tmp_path, directory, **options)
    key = (lambda n: derived("fiber:" + n)) if namespace else (
        lambda n: str(uuid.uuid5(uuid.UUID("e14f6968-9145-494d-8b06-ab2f2fac7f3b"), "vc3d_fiber/" + n + ".json")))
    assert report["problems"] == [] and ids == {key(n) for n in ("ANON_0", *names)}
    assert edges == [{key(n) for n in names}]
    report, ids, _ = ingest_fibers(tmp_path, directory / "ANON_0.json", **options)
    assert ids == {key("ANON_0")}


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_linked_fiber_files_are_named_by_the_link(tmp_path):
    """A link is a directory entry of its own, so its name is exact; a broken one is an absent file."""
    directory = tmp_path / "fibers"
    write_v3_fibers(directory)
    rewrite_fibers(directory, version=4)
    links = tmp_path / "links"
    links.mkdir()
    for name in ("anon_0.json", "anon_1.json"):
        (links / name).symlink_to(directory / name)
    report, ids, edges = ingest_fibers(tmp_path, links / "anon_0.json")
    assert report["problems"] == [] and ids == ingest_fibers(tmp_path, directory)[1] and edges == [ids]
    (links / "anon_1.json").unlink()
    (links / "anon_1.json").symlink_to(tmp_path / "nowhere.json")
    report, ids, _ = ingest_fibers(tmp_path, links / "anon_0.json")
    assert ids == set() and "branch target file is absent" in " ".join(report["problems"])
    report, ids, edges = ingest_fibers(tmp_path, links / "anon_0.json", drop_dangling_branches=True)
    assert report["problems"] == [] and len(ids) == 1 and edges == [] and "anon_1.json" in report["notices"][0]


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
