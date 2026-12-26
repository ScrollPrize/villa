from __future__ import annotations

import json
import os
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
    (root / "5").mkdir()  # A numeric entry without array metadata is not a level.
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


@pytest.mark.parametrize("target", ["manifest", "level"])
def test_stat_error_prevents_completed_inventory(tmp_path, monkeypatch, target):
    manifest = tmp_path / "prediction.zarr"
    group = manifest / "sd0"
    for level in ("0", "1"):
        (group / level).mkdir(parents=True)
        (group / level / ".zarray").write_text(json.dumps({
            "shape": [1, 2, 2, 2], "chunks": [1, 2, 2, 2], "dtype": "|u1",
        }))
    (manifest / ".zattrs").write_text(json.dumps({
        "lasagna": {"groups": {"sd0": {"zarr": "sd0/0"}}},
    }))
    path = tmp_path / "inference.json"
    document = base_document(artifact_kind="lasagna")
    finalize_document(document, path=path, status="completed", manifest_path=manifest)
    previous = path.read_bytes()
    blocked = manifest if target == "manifest" else group / "1" / ".zarray"
    stat = os.stat

    def deny_stat(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("metadata unavailable")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", deny_stat)
    with pytest.raises(PermissionError, match="metadata unavailable"):
        finalize_document(document, path=path, status="completed", manifest_path=manifest)
    assert path.read_bytes() == previous


def test_missing_declared_level_prevents_completion(tmp_path):
    manifest = tmp_path / "result.lasagna.json"
    manifest.write_text(json.dumps({"groups": {"cos": {"zarr": "cos.ome.zarr/1"}}}))
    (tmp_path / "cos.ome.zarr" / "1").mkdir(parents=True)
    path = tmp_path / "inference.json"
    with pytest.raises(ValueError, match="missing array metadata"):
        finalize_document(
            base_document(artifact_kind="lasagna"), path=path, status="completed", manifest_path=manifest,
        )
    assert not path.exists()


@pytest.mark.parametrize("status,error", [("failed", "RuntimeError"), ("interrupted", "KeyboardInterrupt")])
def test_unfinished_manifest_preserves_inference_error(tmp_path, status, error):
    manifest = tmp_path / "result.lasagna.json"
    manifest.write_text("{")
    path = tmp_path / "inference.json"
    finalize_document(
        base_document(artifact_kind="lasagna"), path=path, status=status,
        manifest_path=manifest, error=error,
    )
    written = json.loads(path.read_text())
    assert written["status"] == status
    assert written["error"] == error
    assert "artifacts" not in written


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
