"""Portable, backend-neutral inference provenance helpers."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping


SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_commit(path: str | Path | None = None) -> str | None:
    """Return the checked-out code commit, or ``None`` outside a Git checkout."""
    supplied = os.environ.get("VILLA_CODE_COMMIT", "").strip().lower()
    if supplied:
        if len(supplied) != 40 or any(character not in "0123456789abcdef" for character in supplied):
            raise RuntimeError("VILLA_CODE_COMMIT must be a full hexadecimal Git commit")
        return supplied
    anchor = Path(path).resolve() if path is not None else Path(__file__).resolve()
    cwd = anchor if anchor.is_dir() else anchor.parent
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip().lower()
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise RuntimeError(f"git returned an invalid inference code commit: {commit!r}")
    return commit


def json_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_write(
    path: str | Path,
    value: Mapping[str, Any],
    *,
    durable: bool = True,
) -> None:
    """Atomically replace a JSON file, optionally forcing its data to storage.

    ``durable=False`` retains the temp-file-plus-rename atomicity guarantee but
    avoids coupling regenerable control files to unrelated filesystem writeback.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def load_context(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("provenance context must contain a JSON object")
    return value


def _relative(bundle: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(bundle.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"artifact path is outside portable bundle: {path}") from error


def structural_inventory(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Describe manifest and Zarr metadata without walking data chunks."""
    manifest = Path(manifest_path)
    bundle = manifest.parent
    embedded = manifest.is_dir()
    metadata_file = manifest / ".zattrs" if embedded else manifest
    value = json.loads(metadata_file.read_text(encoding="utf-8"))
    if embedded:
        value = value["lasagna"]
    inventory: list[dict[str, Any]] = [{
        "kind": "manifest",
        "path": _relative(bundle, metadata_file),
        "sha256": sha256_file(metadata_file),
        **({"schema_version": 3, "attribute": "lasagna", "store": manifest.name} if embedded else {}),
    }]
    for name, group in sorted(value.get("groups", {}).items()):
        level_path = (manifest if embedded else bundle) / str(group["zarr"])
        root = level_path.parent
        levels = []
        for candidate in sorted(root.iterdir(), key=lambda item: int(item.name) if item.name.isdigit() else 1 << 30):
            metadata_path = candidate / ".zarray"
            if not candidate.name.isdigit() or not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            levels.append({
                "level": int(candidate.name),
                "shape_zyx": [int(v) for v in metadata["shape"][-3:]],
                "chunks_zyx": [int(v) for v in metadata["chunks"][-3:]],
                **({"shape_czyx": metadata["shape"], "chunks_czyx": metadata["chunks"]} if embedded else {}),
                "dtype": str(metadata["dtype"]),
                "compressor": metadata.get("compressor"),
                "metadata_sha256": sha256_file(metadata_path),
            })
        inventory.append({
            "kind": "ome-zarr-resolution-group" if embedded else "ome-zarr-channel",
            "name": str(name),
            "path": _relative(bundle, root),
            "channels": list(group.get("channels", [name])),
            "levels": levels,
        })
    return inventory


def validate_portable_bundle(
    bundle_path: str | Path, *, provenance_name: str = "inference.json",
) -> dict[str, Any]:
    """Validate bounded provenance references without enumerating Zarr chunks."""
    bundle = Path(bundle_path).resolve()
    provenance_path = Path(provenance_name)
    if provenance_path.is_absolute() or ".." in provenance_path.parts:
        raise ValueError("portable provenance name must be a relative path")
    value = json.loads((bundle / provenance_path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{provenance_path} must contain a JSON object")

    # Check every reference before hashing manifests or array metadata.
    targets: list[Path] = []
    if value.get("status") != "completed":
        raise ValueError(f"inference status must be 'completed', got {value.get('status')!r}")
    artifacts = value.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"{provenance_path} must contain a non-empty artifact inventory")
    for artifact in artifacts:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
            raise ValueError("each artifact must contain a relative path")
        relative = Path(artifact["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"artifact path is not portable: {relative}")
        target = (bundle / relative).resolve()
        try:
            target.relative_to(bundle)
        except ValueError as error:
            raise ValueError(f"artifact path escapes bundle: {relative}") from error
        if not target.exists():
            raise ValueError(f"artifact does not exist: {relative}")
        targets.append(target)

    manifests: list[tuple[Path, object]] = []
    for artifact, target in zip(value["artifacts"], targets, strict=True):
        if artifact.get("kind") == "manifest":
            if not target.is_file():
                raise ValueError(f"manifest must be a file: {artifact['path']}")
            if "sha256" in artifact:
                manifests.append((target, artifact["sha256"]))

    validate_zarr_levels(bundle, value["artifacts"])
    for path, expected in manifests:
        _check_sha256(bundle, path, expected, "manifest")
    return value


def _check_sha256(bundle: Path, path: Path, expected: object, label: str) -> None:
    if not isinstance(expected, str) or expected.lower() != sha256_file(path):
        raise ValueError(f"{label} SHA-256 mismatch: {path.relative_to(bundle).as_posix()}")


def validate_zarr_levels(bundle: Path, artifacts: list[dict[str, Any]]) -> dict[str, Path]:
    """Return each declared .zarray's relative name and validated local path."""
    bundle = bundle.resolve()
    files = {}
    digests: list[tuple[Path, object]] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("each artifact must be an object")
        if artifact.get("kind") not in ("ome-zarr-channel", "ome-zarr-resolution-group"):
            continue
        path = artifact.get("path")
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ValueError("Zarr artifact must contain a relative path")
        root = Path(path)
        if root.is_absolute() or ".." in root.parts:
            raise ValueError(f"artifact path is not portable: {root}")
        levels = artifact.get("levels", [])
        if not isinstance(levels, list):
            raise ValueError(f"levels must be a list: {path}")
        for level in levels:
            index = level.get("level") if isinstance(level, dict) else None
            if type(index) is not int or index < 0:
                raise ValueError(f"level must be a non-negative integer: {path}")
            relative = root / str(index) / ".zarray"
            metadata = (bundle / relative).resolve()
            if not metadata.is_relative_to(bundle):
                raise ValueError(f"level metadata escapes bundle: {relative}")
            if not metadata.is_file():
                raise ValueError(f"level metadata must be a file: {relative}")
            files[relative.as_posix()] = metadata
            if "metadata_sha256" in level:
                digests.append((metadata, level["metadata_sha256"]))

    for metadata, expected in digests:
        _check_sha256(bundle, metadata, expected, "level metadata")
    return files


def base_document(*, artifact_kind: str, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    supplied = dict(context or {})
    allowed = {key: supplied[key] for key in (
        "run_uuid", "source", "catalog", "model", "manager",
    ) if key in supplied}
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": str(artifact_kind),
        "status": "running",
        "generated_at": utc_now(),
        **allowed,
    }


def finalize_document(
    document: Mapping[str, Any],
    *,
    path: str | Path,
    status: str,
    manifest_path: str | Path | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    updated = dict(document)
    updated["status"] = str(status)
    updated["updated_at"] = utc_now()
    if manifest_path is not None and Path(manifest_path).exists():
        updated["artifacts"] = structural_inventory(manifest_path)
    if error:
        updated["error"] = str(error)
    atomic_write(path, updated)
    return updated
