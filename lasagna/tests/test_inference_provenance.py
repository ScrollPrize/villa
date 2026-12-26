from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

from lasagna.inference_provenance import code_commit, base_document, finalize_document, validate_portable_bundle


def test_code_commit_is_full_git_hash() -> None:
    value = code_commit(Path(__file__))
    assert len(value) == 40
    assert set(value) <= set("0123456789abcdef")


@pytest.mark.parametrize("name", ["/inference.json", "../inference.json", "nested/../../inference.json"])
def test_bundle_rejects_nonportable_provenance_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="relative path"):
        validate_portable_bundle(tmp_path, provenance_name=name)


def test_bundle_accepts_named_fiberlet_provenance(tmp_path: Path) -> None:
    (tmp_path / "fiberlets.zarr").mkdir()
    document = {
        "status": "completed", "artifact_kind": "fiberlets",
        "artifacts": [{"kind": "fiberlet-zarr", "path": "fiberlets.zarr"}],
    }
    (tmp_path / "fiberlets.json").write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path, provenance_name="fiberlets.json") == document


@pytest.mark.parametrize("embedded", [False, True])
def test_bundle_checks_manifest_bytes(tmp_path: Path, embedded: bool) -> None:
    manifest = tmp_path / ("result.zarr" if embedded else "result.lasagna.json")
    if embedded:
        manifest.mkdir()
    metadata = manifest / ".zattrs" if embedded else manifest
    metadata.write_text('{"lasagna": {}}' if embedded else '{}')
    provenance = tmp_path / "inference.json"
    document = finalize_document({}, path=provenance, status="completed", manifest_path=manifest)
    entry = document["artifacts"][0]
    entry["sha256"] = entry["sha256"].upper()
    provenance.write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path) == document

    metadata.write_bytes(metadata.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        validate_portable_bundle(tmp_path)

    del entry["sha256"]
    provenance.write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path) == document


@pytest.mark.parametrize("digest", [None, "", "0" * 64])
def test_bundle_rejects_invalid_manifest_digest(tmp_path: Path, digest: str | None) -> None:
    (tmp_path / "result.json").write_text("{}")
    entry = {"kind": "manifest", "path": "result.json", "sha256": digest}
    (tmp_path / "inference.json").write_text(json.dumps({"status": "completed", "artifacts": [entry]}))
    with pytest.raises(ValueError, match="manifest SHA-256"):
        validate_portable_bundle(tmp_path)


def test_bundle_requires_manifest_file_even_without_digest(tmp_path: Path) -> None:
    (tmp_path / "result.json").mkdir()
    entry = {"kind": "manifest", "path": "result.json"}
    (tmp_path / "inference.json").write_text(json.dumps({"status": "completed", "artifacts": [entry]}))
    with pytest.raises(ValueError, match="manifest must be a file"):
        validate_portable_bundle(tmp_path)


@pytest.mark.parametrize("kind", ["ome-zarr-channel", "ome-zarr-resolution-group"])
def test_bundle_checks_declared_level_metadata(tmp_path: Path, kind: str) -> None:
    from lasagna.inference_provenance import sha256_file

    metadata = tmp_path / "out.zarr" / "3" / ".zarray"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}")
    level = {"level": 3, "metadata_sha256": sha256_file(metadata).upper()}
    first = metadata.parent.parent / "2" / ".zarray"
    first.parent.mkdir()
    first.write_text("{}")
    entry = {"kind": kind, "path": "out.zarr", "levels": [{"level": 2}, level]}
    document = {"status": "completed", "artifacts": [entry]}
    provenance = tmp_path / "inference.json"
    provenance.write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path) == document

    metadata.write_text("{}\n")
    with pytest.raises(ValueError, match=r"level metadata SHA-256 mismatch: out.zarr/3/\.zarray"):
        validate_portable_bundle(tmp_path)

    level["metadata_sha256"] = None
    provenance.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="level metadata SHA-256 mismatch"):
        validate_portable_bundle(tmp_path)

    del level["metadata_sha256"]
    provenance.write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path) == document
    metadata.unlink()
    with pytest.raises(ValueError, match="level metadata must be a file"):
        validate_portable_bundle(tmp_path)
    metadata.mkdir()
    with pytest.raises(ValueError, match="level metadata must be a file"):
        validate_portable_bundle(tmp_path)

    del entry["levels"]
    provenance.write_text(json.dumps(document))
    assert validate_portable_bundle(tmp_path) == document


@pytest.mark.parametrize("levels", [None, {}, [None], [{}], [{"level": False}], [{"level": -1}], [{"level": "0"}]])
def test_bundle_rejects_malformed_levels(tmp_path: Path, levels: object) -> None:
    (tmp_path / "out.zarr").mkdir()
    entry = {"kind": "ome-zarr-channel", "path": "out.zarr", "levels": levels}
    (tmp_path / "inference.json").write_text(json.dumps({"status": "completed", "artifacts": [entry]}))
    with pytest.raises(ValueError, match="levels must be a list|level must be a non-negative integer"):
        validate_portable_bundle(tmp_path)


def test_bundle_rejects_level_outside_bundle_before_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "bundle"
    root = bundle / "out.zarr"
    root.mkdir(parents=True)
    (bundle / "manifest.json").write_text("{}")
    (tmp_path / ".zarray").write_text("{}")
    (root / "0").symlink_to(tmp_path, target_is_directory=True)
    artifacts = [
        {"kind": "manifest", "path": "manifest.json", "sha256": "0" * 64},
        {"kind": "ome-zarr-channel", "path": "out.zarr", "levels": [{"level": 0, "metadata_sha256": "0" * 64}]},
    ]
    (bundle / "inference.json").write_text(json.dumps({"status": "completed", "artifacts": artifacts}))
    monkeypatch.setattr("lasagna.inference_provenance.sha256_file", lambda path: pytest.fail(str(path)))
    with pytest.raises(ValueError, match="level metadata escapes bundle"):
        validate_portable_bundle(bundle)


def test_code_commit_accepts_packaged_build_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VILLA_CODE_COMMIT", "a" * 40)
    assert code_commit(Path("/outside/checkout")) == "a" * 40


def test_portable_provenance_is_redacted_and_structural(tmp_path: Path) -> None:
    root = tmp_path / "presence.ome.zarr"
    for level, shape in ((3, [8, 7, 6]), (4, [4, 4, 3])):
        path = root / str(level)
        path.mkdir(parents=True)
        (path / ".zarray").write_text(json.dumps({
            "zarr_format": 2,
            "shape": shape,
            "chunks": [4, 4, 4],
            "dtype": "|u1",
            "compressor": {"id": "blosc", "cname": "zstd", "clevel": 3},
        }), encoding="utf-8")
    manifest = tmp_path / "fiber.lasagna.json"
    manifest.write_text(json.dumps({
        "version": 2,
        "groups": {
            "presence": {
                "zarr": "presence.ome.zarr/3",
                "scaledown": 3,
                "channels": ["presence"],
            }
        },
    }), encoding="utf-8")
    document = base_document(
        artifact_kind="fiber3d-prediction",
        context={
            "run_uuid": "run-1",
            "source": {"volume_id": "v1"},
            "hostname": "private-host",
            "checkpoint_path": "/private/model.pt",
        },
    )
    written = finalize_document(
        document, path=tmp_path / "inference.json", status="completed",
        manifest_path=manifest,
    )

    assert written["status"] == "completed"
    assert "hostname" not in written
    assert "checkpoint_path" not in written
    zarr_entry = written["artifacts"][1]
    assert zarr_entry["path"] == "presence.ome.zarr"
    assert [level["level"] for level in zarr_entry["levels"]] == [3, 4]
    assert zarr_entry["levels"][0]["compressor"]["cname"] == "zstd"


@pytest.mark.parametrize("artifact_kind", ["fiber3d-prediction", "lasagna"])
def test_bundle_is_backend_neutral_and_self_contained_after_move(tmp_path: Path, artifact_kind: str) -> None:
    source = tmp_path / "source"
    root = source / "channel.ome.zarr" / "0"
    root.mkdir(parents=True)
    (root / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [2, 2, 2], "chunks": [2, 2, 2],
        "dtype": "|u1", "compressor": None,
    }), encoding="utf-8")
    manifest = source / "result.lasagna.json"
    manifest.write_text(json.dumps({
        "groups": {"channel": {"zarr": "channel.ome.zarr/0", "channels": ["channel"]}},
    }), encoding="utf-8")
    document = base_document(artifact_kind=artifact_kind, context={"run_uuid": "portable"})
    finalize_document(document, path=source / "inference.json", status="completed", manifest_path=manifest)
    moved = tmp_path / "moved" / "artifacts"
    shutil.copytree(source, moved)

    validated = validate_portable_bundle(moved)
    assert validated["artifact_kind"] == artifact_kind
    assert all(not Path(item["path"]).is_absolute() for item in validated["artifacts"])


@pytest.mark.parametrize("durable", [None, True, False])
def test_atomic_json_optional_durability_preserves_atomic_replace(tmp_path, monkeypatch, durable):
    import lasagna.inference_provenance as provenance
    synced = []
    monkeypatch.setattr(provenance.os, "fsync", lambda fd: synced.append(fd))
    path = tmp_path / "control.json"
    path.write_text('{"old": true}')
    kwargs = {} if durable is None else {"durable": durable}
    provenance.atomic_write(path, {"complete": True}, **kwargs)
    assert json.loads(path.read_text()) == {"complete": True}
    assert len(synced) == (0 if durable is False else 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["control.json"]


def test_atomic_json_durability_failure_keeps_previous_file(tmp_path, monkeypatch):
    import lasagna.inference_provenance as provenance
    def fail(fd):
        raise OSError("injected fsync failure")
    monkeypatch.setattr(provenance.os, "fsync", fail)
    path = tmp_path / "control.json"
    path.write_text('{"old": true}')
    with pytest.raises(OSError, match="injected"):
        provenance.atomic_write(path, {"complete": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["control.json"]
