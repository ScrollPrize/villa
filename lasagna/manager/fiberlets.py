"""Managed whole-volume Fiberlet preprocessing jobs."""
from __future__ import annotations

import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import sys
import tempfile
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import urlparse

from vc_reader.reader import ObjectStore

from lasagna.inference_provenance import validate_zarr_levels

from .catalog import (
    CatalogCache, LasagnaPredictionRecord, index_lasagna_predictions,
    normal_predictions_for_volume, resolve_lasagna_prediction,
    parse_catalog_s3_url,
)
from .config import ManagerConfig, config_path
from .runs import (
    SCHEMA_VERSION, _git_revision, _process_matches, _runtime_info,
    _runtime_python, atomic_json, launch_recorded_job, read_runs,
    reserve_managed_run, resolve_run, utc_now,
)
from .tmux import Tmux


_MANAGER_OWNED_OPTIONS = {
    "--anchor-cache",
    "--fiberlet-cache",
    "--normal-manifest",
    "--source-context",
    "--remote-cache-dir",
}


def resolve_bundle_relative(bundle: Path, value: str, *, label: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"{label} must be a safe relative path")
    bundle_resolved = bundle.resolve()
    candidate = (bundle / relative).resolve()
    try:
        candidate.relative_to(bundle_resolved)
    except ValueError as error:
        raise ValueError(f"{label} escapes the artifact bundle") from error
    return candidate


def _fiberlet_inventory(dataset: Path) -> Iterator[tuple[int, int, int]]:
    array = dataset / "fiberlets"
    if not array.is_dir():
        return

    def walk(directory: Path, prefix: tuple[int, ...]) -> Iterator[tuple[int, int, int]]:
        # Only retain siblings at the three active levels, never the full tree.
        children = []
        for path in directory.iterdir():
            if not prefix and path.name == ".zarray":
                continue
            name = path.name
            if (path.is_symlink() or not name.isascii() or not name.isdigit()
                    or str(int(name)) != name):
                raise ValueError(f"published Fiberlet array contains an invalid chunk key: {path}")
            children.append((int(name), path))
        for index, path in sorted(children):
            key = (*prefix, index)
            if len(key) == 3:
                if not path.is_file():
                    raise ValueError(f"published Fiberlet chunk is not a file: {path}")
                yield key
            else:
                if not path.is_dir():
                    raise ValueError(f"published Fiberlet chunk key is incomplete: {path}")
                yield from walk(path, key)

    yield from walk(array, ())


def _fiberlet_inventory_summary(chunks: Iterable[tuple[int, int, int]]) -> tuple[int, str]:
    mask = (1 << 64) - 1
    values = [14695981039346656037 ^ (0x9E3779B97F4A7C15 * (lane + 1) & mask)
              for lane in range(4)]
    count = 0
    for z, y, x in chunks:
        canonical = f"{z}/{y}/{x}\n".encode()
        for lane, value in enumerate(values):
            for byte in canonical:
                value = ((value ^ byte) * 1099511628211) & mask
            values[lane] = value
        count += 1
    encoded = b"".join(value.to_bytes(8, "little") for value in values)
    return count, "fnv256:" + encoded.hex()


def _fiberlet_inventory_digest(chunks: Iterable[tuple[int, int, int]]) -> str:
    return _fiberlet_inventory_summary(chunks)[1]


def validate_published_fiberlet_dataset(dataset: Path) -> dict[str, Any]:
    for relative in (".zgroup", ".zattrs", "fiberlets/.zarray"):
        if not (dataset / relative).is_file():
            raise ValueError(f"native Fiberlet output is missing {relative}")
    attrs = _load_json(dataset / ".zattrs", "Fiberlet dataset metadata")
    if (
        attrs.get("vc_format") != "fiberlet_dataset"
        or attrs.get("format_version") != 3
        or attrs.get("dataset_kind") != "published"
        or attrs.get("build_state") != "complete"
    ):
        raise ValueError(
            "native output is not a complete self-contained Fiberlet dataset"
        )
    array = _load_json(dataset / "fiberlets" / ".zarray", "Fiberlet array metadata")
    if (
        array.get("zarr_format") != 2
        or array.get("dtype") != "|O"
        or array.get("dimension_separator") != "/"
    ):
        raise ValueError("native Fiberlet output has an invalid published array")
    count, digest = _fiberlet_inventory_summary(_fiberlet_inventory(dataset))
    if attrs.get("expected_chunk_count") != count:
        raise ValueError("published Fiberlet chunk count does not match metadata")
    if attrs.get("expected_chunk_digest") != digest:
        raise ValueError("published Fiberlet chunk inventory does not match metadata")
    return attrs


def _validate_native_options(values: Sequence[str], *, source: str) -> None:
    for value in values:
        option = str(value).split("=", 1)[0]
        if option in _MANAGER_OWNED_OPTIONS:
            raise ValueError(
                f"{source} cannot override manager-owned Fiberlet option {option}"
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _lasagna_manifest(document: dict[str, Any], *, label: str) -> dict[str, Any]:
    """The manifest of a sidecar, or the validated one a compact store's .zattrs embeds."""
    if "lasagna" not in document:
        return document
    from lasagna.lasagna_volume import LasagnaVolume

    manifest = document["lasagna"]
    if not isinstance(manifest, dict):
        raise ValueError(f"{label} embeds an invalid Lasagna manifest")
    try:
        LasagnaVolume.validate_compact(manifest)
    except ValueError as error:
        raise ValueError(f"{label} embeds an invalid Lasagna manifest: {error}") from error
    return manifest


def _manifest_channels(manifest: dict[str, Any]) -> set[str]:
    return {
        str(channel)
        for group in manifest.get("groups", {}).values()
        if isinstance(group, dict)
        for channel in group.get("channels", ())
        if isinstance(channel, str)
    }


def _validate_prediction_manifest(
    manifest: dict[str, Any], *, expected_kind: str, label: str,
) -> None:
    channels = _manifest_channels(manifest)
    required = (
        {"presence", "nx", "ny"}
        if expected_kind == "fiber3d-prediction"
        else {"grad_mag", "nx", "ny"}
    )
    missing = sorted(required - channels)
    if missing:
        raise ValueError(f"{label} is missing channels: {', '.join(missing)}")
    if expected_kind == "lasagna" and "presence" in channels:
        raise ValueError(f"{label} is a Fiber prediction, not regular Lasagna normals")
    crops = manifest.get("crops") or (
        [] if manifest.get("crop_xyzwhd") is None else [manifest["crop_xyzwhd"]]
    )
    if crops:
        raise ValueError("whole-volume Fiberlet preprocessing does not accept cropped prediction bundles")
    shape = manifest.get("base_shape_zyx")
    if not isinstance(shape, list) or len(shape) != 3 or not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in shape
    ):
        raise ValueError(f"{label} has no valid base_shape_zyx")
    source_to_base = manifest.get("source_to_base")
    if (
        not isinstance(source_to_base, (int, float))
        or isinstance(source_to_base, bool)
        or not math.isfinite(float(source_to_base))
        or source_to_base <= 0
    ):
        raise ValueError(f"{label} has no valid source_to_base")


def _completed_dependency(
    config: ManagerConfig, selector: str, *, expected_kind: str,
) -> dict[str, Any]:
    run_dir, record = resolve_run(config, selector)
    phase = str(record.get("active_lifecycle_phase") or "inference")
    if record.get("status") != "completed" or record.get("lifecycle", {}).get(phase) != "completed":
        raise ValueError(f"input run {record.get('run_name', selector)!r} is not completed")
    if record.get("artifact_kind") != expected_kind:
        raise ValueError(
            f"input run {record.get('run_name', selector)!r} has artifact_kind "
            f"{record.get('artifact_kind')!r}, expected {expected_kind!r}"
        )
    artifacts = record.get("artifacts") if isinstance(record.get("artifacts"), dict) else {}
    bundle = run_dir / str(artifacts.get("root", "artifacts"))
    provenance_path = run_dir / str(artifacts.get("provenance", "artifacts/inference.json"))
    provenance = _load_json(provenance_path, "portable provenance")
    if provenance.get("status") != "completed" or provenance.get("artifact_kind") != expected_kind:
        raise ValueError(f"input run {record.get('run_name', selector)!r} has incomplete portable provenance")
    manifest_entries = [
        entry for entry in provenance.get("artifacts", ())
        if isinstance(entry, dict) and entry.get("kind") == "manifest"
    ]
    if len(manifest_entries) != 1 or not isinstance(manifest_entries[0].get("path"), str):
        raise ValueError(f"input run {record.get('run_name', selector)!r} must contain exactly one manifest")
    relative = Path(manifest_entries[0]["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("input manifest path is not portable")
    manifest_path = bundle / relative
    manifest = _lasagna_manifest(
        _load_json(manifest_path, "Lasagna manifest"),
        label=f"input run {record.get('run_name', selector)!r}",
    )
    _validate_prediction_manifest(
        manifest, expected_kind=expected_kind,
        label=f"input run {record.get('run_name', selector)!r}",
    )
    inference = provenance.get("inference") if isinstance(provenance.get("inference"), dict) else {}
    if inference.get("crop_xyzwhd_base") is not None:
        raise ValueError("whole-volume Fiberlet preprocessing does not accept cropped prediction bundles")
    try:
        levels = validate_zarr_levels(bundle, provenance["artifacts"])
    except ValueError as error:
        raise ValueError(f"input run {record.get('run_name', selector)!r}: {error}") from error
    source = provenance.get("source") if isinstance(provenance.get("source"), dict) else {}
    model = provenance.get("model") if isinstance(provenance.get("model"), dict) else {}
    if not model.get("atlas_model_id"):
        # Use the same verified checkpoint identity as inference publication.
        # Import locally because open_data also validates Fiberlet bundles.
        from .open_data import resolve_model_id

        model = {**model, "atlas_model_id": resolve_model_id(config, provenance)}
    source_scale = provenance.get("source_scale") if isinstance(provenance.get("source_scale"), dict) else {}
    return {
        "run_dir": run_dir,
        "run_name": str(record.get("run_name") or run_dir.name),
        "run_uuid": str(record.get("run_uuid") or ""),
        "dependency_kind": "manager-run",
        "artifact_kind": expected_kind,
        "manifest_path": manifest_path,
        "manifest_sha256": _sha256(manifest_path),
        "manifest": manifest,
        "level_files": levels,
        "source": source,
        "model": model,
        "source_scale": source_scale,
    }


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _remote_bytes(url: str) -> bytes:
    parent, _, name = url.rpartition("/")
    raw = ObjectStore(parent, auth=None).read(name)
    if raw is None:
        raise FileNotFoundError(url)
    return raw


def _discover_published_manifest(
    record: LasagnaPredictionRecord,
) -> str:
    artifact_s3 = record.s3_url
    artifact_url = record.artifact_url
    if not artifact_s3 or not artifact_url:
        raise ValueError(f"published prediction {record.selector} has no usable S3 origin")
    bucket, prefix, region = parse_catalog_s3_url(artifact_s3)
    names: set[str] = set()
    stores: set[str] = set()
    try:
        # Anonymous listing names the bucket's region in the location. One level
        # only: the arrays below hold up to millions of chunks.
        root = ObjectStore(f"s3+{region}://{bucket}/{prefix.strip('/')}", auth=None)
        token = ""
        while True:
            page = root.list_page(continuation_token=token)
            names.update(item["key"] for item in page["objects"])
            stores.update(name.rstrip("/") for name in page["children"])
            token = page["next_continuation_token"]
            if not token:
                break
    except Exception as error:
        raise RuntimeError(
            f"could not list published prediction {record.selector} at {artifact_s3}: {error}"
        ) from error
    sidecars = sorted(name for name in names if name.endswith(".lasagna.json"))
    compact = sorted(name for name in stores if name.endswith(".zarr"))
    if not sidecars and len(compact) == 1:
        return artifact_url.rstrip("/") + "/" + compact[0] + "/.zattrs"
    if len(sidecars) != 1:
        raise ValueError(
            f"published prediction {record.selector} must contain exactly one root "
            f".lasagna.json or compact .zarr; found {len(sidecars)} and {len(compact)} "
            f"below {artifact_s3}"
        )
    return artifact_url.rstrip("/") + "/" + sidecars[0]


def _safe_cache_component(value: str) -> str:
    value = "".join(
        character if character.isascii() and (
            character.isalnum() or character in "-_ ."
        ) else "_"
        for character in value
    ).replace(" ", "_")
    return value.lstrip("._") or "unnamed"


def _fnv1a64(value: str) -> str:
    result = 14695981039346656037
    for byte in value.encode("utf-8"):
        result ^= byte
        result = (result * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{result:016x}"


def _vc_lasagna_cache_dir(
    config: ManagerConfig, *, sample_id: str, volume_id: str,
    artifact_url: str, model_id: str, lasagna_version: int | None,
    source_to_base: float | None, base_shape_zyx: Sequence[int],
) -> Path:
    if (
        not sample_id or not volume_id or not artifact_url or not model_id
        or not isinstance(lasagna_version, (int, type(None)))
        or isinstance(lasagna_version, bool)
        or not isinstance(source_to_base, (int, float, type(None)))
        or isinstance(source_to_base, bool)
        or len(base_shape_zyx) != 3
        or not all(
            isinstance(extent, int) and not isinstance(extent, bool) and extent > 0
            for extent in base_shape_zyx
        )
    ):
        raise ValueError("published Lasagna cache identity is incomplete or invalid")
    cache_root = config.resolved_path("cache_dir", required=True)
    assert cache_root is not None
    identity = "\n".join([
        artifact_url,
        model_id,
        str(-1 if lasagna_version is None else lasagna_version),
        "-1" if source_to_base is None else format(source_to_base, ".17g"),
        *(str(int(extent)) for extent in base_shape_zyx),
    ])
    return (
        cache_root / "open_data" / "lasagna" /
        _safe_cache_component(sample_id) / _safe_cache_component(volume_id) /
        _fnv1a64(identity)
    )


def _published_cache_values(record: LasagnaPredictionRecord) -> dict[str, Any]:
    artifact_url = record.artifact_url
    if artifact_url is None:
        raise ValueError(f"published prediction {record.selector} has no usable remote origin")
    return {
        "sample_id": record.sample_id,
        "volume_id": record.volume_id,
        "artifact_url": artifact_url,
        "model_id": record.model_id,
        "source_level": record.source_level,
        "lasagna_version": record.lasagna_version,
        "source_to_base": record.source_to_base,
        "base_shape_zyx": list(record.base_shape_zyx),
    }


def _validate_published_manifest(
    manifest: dict[str, Any], *, cache_values: dict[str, Any], label: str,
) -> None:
    _validate_prediction_manifest(manifest, expected_kind="lasagna", label=label)
    if manifest.get("version") not in (2, 3):
        raise ValueError(f"{label} must use Lasagna manifest version 2 or 3")
    outer_version = cache_values.get("lasagna_version")
    if outer_version is not None and manifest.get("version") != outer_version:
        raise ValueError(f"{label} disagrees with catalogue creation_info.lasagna_version")
    outer_source_to_base = cache_values.get("source_to_base")
    if outer_source_to_base is not None and abs(
        float(manifest["source_to_base"]) - float(outer_source_to_base)
    ) > 1.0e-12:
        raise ValueError(f"{label} disagrees with catalogue creation_info.source_to_base")
    outer_shape = cache_values.get("base_shape_zyx")
    if not isinstance(outer_shape, list) or len(outer_shape) != 3 or any(
        abs(int(left) - int(right)) > 1
        for left, right in zip(outer_shape, manifest["base_shape_zyx"], strict=True)
    ):
        raise ValueError(f"{label} base_shape_zyx does not match its catalogue parent volume")


def _decode_published_manifest(raw: bytes, *, url: str) -> dict[str, Any]:
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"published normal manifest is invalid JSON: {url}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"published normal manifest must contain an object: {url}")
    return _lasagna_manifest(manifest, label=f"published normal manifest {url}")


def _safe_manifest_file(value: Any) -> bool:
    """A root sidecar's name, or ``<store>.zarr/.zattrs`` of a compact bundle."""
    if not isinstance(value, str):
        return False
    name, separator, rest = value.partition("/")
    return (
        Path(name).name == name and name not in ("", "..")
        and (rest == ".zattrs" and name.endswith(".zarr") if separator
             else name.endswith(".lasagna.json"))
    )


def _validate_remote_group_descriptors(
    manifest: dict[str, Any], *, directory: Path, artifact_url: str,
) -> None:
    base_shape = manifest["base_shape_zyx"]
    source_to_base = float(manifest["source_to_base"])
    # Schema v3 packs a resolution's channels into one CZYX array.
    packed = manifest.get("version") == 3
    seen: set[str] = set()
    for name, group in manifest.get("groups", {}).items():
        if not isinstance(group, dict):
            raise ValueError(f"published normal group {name!r} must be an object")
        channels = group.get("channels")
        if not (
            isinstance(channels, list) and (packed or len(channels) == 1)
            and channels and all(isinstance(channel, str) for channel in channels)
        ):
            raise ValueError(f"published normal group {name!r} must describe exactly one channel")
        relative = group.get("zarr")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"published normal group {name!r} has no Zarr location")
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"published normal group {name!r} has an unsafe Zarr location")
        key = relative_path.as_posix().strip("/")
        if key in seen:
            continue
        seen.add(key)
        descriptor_path = directory / key / ".zarray"
        descriptor_url = artifact_url.rstrip("/") + "/" + key + "/.zarray"
        if descriptor_path.is_file():
            raw = descriptor_path.read_bytes()
        else:
            try:
                raw = _remote_bytes(descriptor_url)
            except Exception as error:
                raise RuntimeError(
                    f"cannot resolve published normal Zarr descriptor {descriptor_url}: {error}"
                ) from error
            _atomic_bytes(descriptor_path, raw)
        try:
            descriptor = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"published normal Zarr descriptor is invalid JSON: {descriptor_url}: {error}"
            ) from error
        if not isinstance(descriptor, dict) or descriptor.get("dtype") != "|u1":
            raise ValueError(f"published normal Zarr descriptor is not uint8: {descriptor_url}")
        shape = descriptor.get("shape")
        chunks = descriptor.get("chunks")
        if not all(
            isinstance(values, list) and len(values) == (4 if packed else 3)
            and all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in values)
            for values in (shape, chunks)
        ):
            raise ValueError(
                f"published normal Zarr descriptor is not a valid {4 if packed else 3}D array: {descriptor_url}"
            )
        if packed:
            if shape[0] != len(channels) or chunks[0] != shape[0]:
                raise ValueError(
                    f"published normal Zarr does not store its channels in whole chunks: {descriptor_url}"
                )
            shape, chunks = shape[1:], chunks[1:]
        scaledown = group.get("scaledown")
        if (
            not isinstance(scaledown, int) or isinstance(scaledown, bool)
            or not 0 <= scaledown <= 30
        ):
            raise ValueError(f"published normal group {name!r} has an invalid scaledown")
        spacing = float(1 << scaledown) * source_to_base
        for extent, actual, chunk in zip(base_shape, shape, chunks, strict=True):
            expected = math.ceil(float(extent) / spacing)
            if actual < expected or actual > expected + chunk:
                raise ValueError(
                    f"published normal Zarr shape is incompatible with base_shape_zyx: {descriptor_url}"
                )


def _prepare_published_manifest(
    config: ManagerConfig, *, cache_values: dict[str, Any],
    record: LasagnaPredictionRecord | None = None,
    manifest_url: str | None = None, expected_sha256: str | None = None,
) -> tuple[Path, str, bytes]:
    source_level = cache_values.get("source_level")
    if (
        not isinstance(source_level, int) or isinstance(source_level, bool)
        or not 0 <= source_level <= 5
    ):
        raise ValueError("published Lasagna source coordinate level is incomplete or invalid")
    artifact_url = str(cache_values.get("artifact_url") or "").rstrip("/")
    directory = _vc_lasagna_cache_dir(
        config,
        sample_id=str(cache_values.get("sample_id") or ""),
        volume_id=str(cache_values.get("volume_id") or ""),
        artifact_url=artifact_url,
        model_id=str(cache_values.get("model_id") or ""),
        lasagna_version=cache_values.get("lasagna_version"),
        source_to_base=cache_values.get("source_to_base"),
        base_shape_zyx=cache_values.get("base_shape_zyx") or (),
    )
    marker_path = directory / "lasagna-remote.json"
    if marker_path.is_file():
        marker = _load_json(marker_path, "VC3D Lasagna remote marker")
        filename = marker.get("manifest_file")
        if not (
            marker.get("artifact_url") == artifact_url
            and marker.get("sample_id") == cache_values["sample_id"]
            and marker.get("volume_id") == cache_values["volume_id"]
            and marker.get("model_id") == cache_values["model_id"]
            and _safe_manifest_file(filename)
        ):
            raise ValueError(
                f"VC3D Lasagna remote marker does not match catalogue identity: {marker_path}"
            )
        cached_path = directory / filename
        if cached_path.is_file():
            raw = cached_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(
                    "cached published normal manifest differs from the recorded "
                    f"dependency: expected {expected_sha256}, got {digest}"
                )
            cached_url = artifact_url + "/" + filename
            if manifest_url is not None and cached_url != manifest_url:
                raise ValueError("cached published normal manifest URL differs from the recorded dependency")
            cached_manifest = _decode_published_manifest(raw, url=cached_url)
            _validate_published_manifest(
                cached_manifest, cache_values=cache_values,
                label="cached published normal manifest",
            )
            _validate_remote_group_descriptors(
                cached_manifest, directory=cached_path.parent,
                artifact_url=cached_url.rpartition("/")[0],
            )
            marker_changed = False
            if marker.get("anonymous") is not True:
                marker["anonymous"] = True
                marker_changed = True
            if marker.get("source_coordinate_level") != cache_values["source_level"]:
                marker["source_coordinate_level"] = cache_values["source_level"]
                marker_changed = True
            if marker_changed:
                atomic_json(marker_path, marker)
            return cached_path, cached_url, raw

    if manifest_url is None:
        if record is None:
            raise ValueError("cannot discover a published manifest without its catalogue record")
        manifest_url = _discover_published_manifest(record)
    raw = _remote_bytes(manifest_url)
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"published normal manifest changed: expected {expected_sha256}, got {digest}"
        )
    parts = Path(urlparse(manifest_url).path).parts
    filename = "/".join(parts[-2:] if parts and parts[-1] == ".zattrs" else parts[-1:])
    if not _safe_manifest_file(filename):
        raise ValueError(f"published normal manifest URL has an invalid filename: {manifest_url}")
    downloaded_manifest = _decode_published_manifest(raw, url=manifest_url)
    _validate_published_manifest(
        downloaded_manifest, cache_values=cache_values,
        label="downloaded published normal manifest",
    )
    manifest_path = directory / filename
    _validate_remote_group_descriptors(
        downloaded_manifest, directory=manifest_path.parent,
        artifact_url=manifest_url.rpartition("/")[0],
    )
    _atomic_bytes(manifest_path, raw)
    marker = {
        "version": 1,
        "anonymous": True,
        "artifact_url": artifact_url,
        "sample_id": cache_values["sample_id"],
        "volume_id": cache_values["volume_id"],
        "model_id": cache_values["model_id"],
        "source_coordinate_level": cache_values["source_level"],
        "manifest_file": filename,
    }
    if cache_values.get("lasagna_version") is not None:
        marker["lasagna_version"] = cache_values["lasagna_version"]
    if cache_values.get("source_to_base") is not None:
        marker["source_to_base"] = cache_values["source_to_base"]
    if cache_values.get("base_shape_zyx"):
        marker["base_shape_zyx"] = cache_values["base_shape_zyx"]
    atomic_json(marker_path, marker)
    return manifest_path, manifest_url, raw


def _published_dependency(
    config: ManagerConfig, record: LasagnaPredictionRecord,
) -> dict[str, Any]:
    cache_values = _published_cache_values(record)
    manifest_path, manifest_url, raw = _prepare_published_manifest(
        config, cache_values=cache_values, record=record,
    )
    manifest = _decode_published_manifest(raw, url=manifest_url)
    _validate_published_manifest(
        manifest, cache_values=cache_values,
        label=f"published prediction {record.selector}",
    )
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    return {
        "run_dir": None,
        "run_name": record.selector,
        "dependency_kind": "atlas",
        "artifact_kind": "lasagna",
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha256,
        "manifest": manifest,
        "source": {
            "sample_id": record.sample_id,
            "volume_id": record.volume_id,
            "license": record.license,
            "requested_group": record.source_level,
        },
        "model": {"atlas_model_id": record.model_id},
        "source_scale": {"requested_group": record.source_level},
        "catalog": {
            "sha256": record.catalog_sha256,
            "fetched_at": record.catalog_fetched_at,
        },
        "artifact_url": cache_values["artifact_url"],
        "manifest_url": manifest_url,
        "lasagna_version": record.lasagna_version,
        "source_to_base": record.source_to_base,
        "base_shape_zyx": list(record.base_shape_zyx),
    }


def _restore_published_dependency(
    config: ManagerConfig, dependency: dict[str, Any], source: dict[str, Any],
) -> dict[str, Any]:
    manifest_url = str(dependency.get("manifest_url") or "")
    artifact_url = str(dependency.get("artifact_url") or "")
    expected_sha256 = str(dependency.get("manifest_sha256") or "")
    if not manifest_url or not artifact_url or len(expected_sha256) != 64:
        raise ValueError("recorded Atlas normal dependency is incomplete")
    cache_values = {
        "sample_id": source.get("sample_id"),
        "volume_id": source.get("volume_id"),
        "artifact_url": artifact_url,
        "model_id": dependency.get("model_id"),
        "source_level": dependency.get("requested_group"),
        "lasagna_version": dependency.get("lasagna_version"),
        "source_to_base": dependency.get("source_to_base"),
        "base_shape_zyx": dependency.get("base_shape_zyx"),
    }
    manifest_path, _resolved_url, raw = _prepare_published_manifest(
        config, cache_values=cache_values, manifest_url=manifest_url,
        expected_sha256=expected_sha256,
    )
    manifest = _decode_published_manifest(raw, url=manifest_url)
    _validate_prediction_manifest(
        manifest, expected_kind="lasagna", label="recorded published normal prediction",
    )
    model_id = dependency.get("model_id")
    requested_group = dependency.get("requested_group")
    return {
        "run_dir": None,
        "run_name": str(dependency.get("run_name") or f"atlas:{model_id}@L{requested_group}"),
        "dependency_kind": "atlas",
        "artifact_kind": "lasagna",
        "manifest_path": manifest_path,
        "manifest_sha256": expected_sha256,
        "manifest": manifest,
        "source": source,
        "model": {"atlas_model_id": model_id},
        "source_scale": {"requested_group": requested_group},
        "catalog": dependency.get("catalog") if isinstance(dependency.get("catalog"), dict) else {},
        "artifact_url": artifact_url,
        "manifest_url": manifest_url,
        "lasagna_version": dependency.get("lasagna_version"),
        "source_to_base": dependency.get("source_to_base"),
        "base_shape_zyx": dependency.get("base_shape_zyx"),
    }


def _select_published_normal(
    config: ManagerConfig, cache: CatalogCache, fiber: dict[str, Any],
    selector: str | None,
) -> dict[str, Any]:
    source = fiber["source"]
    sample_id = str(source.get("sample_id") or "")
    volume_id = str(source.get("volume_id") or "")
    records = index_lasagna_predictions(cache)
    if selector is not None:
        record = resolve_lasagna_prediction(
            records, selector, sample_id=sample_id, volume_id=volume_id,
        )
    else:
        candidates = normal_predictions_for_volume(
            records, sample_id=sample_id, volume_id=volume_id,
        )
        if len(candidates) > 1:
            choices = ", ".join(record.selector for record in candidates)
            raise ValueError(
                f"multiple published regular Lasagna normal predictions match "
                f"{sample_id}/{volume_id}; pass one explicitly: {choices}"
            )
        if not candidates:
            invalid = [
                record.validation_error for record in records
                if record.sample_id == sample_id and record.volume_id == volume_id
                and record.validation_error
            ]
            detail = f" Invalid catalogue entries: {'; '.join(sorted(set(invalid)))}" if invalid else ""
            raise ValueError(
                f"no published regular Lasagna normal prediction exists for "
                f"{sample_id}/{volume_id}; Fiberlet processing requires "
                f"grad_mag/nx/ny from a regular Lasagna model.{detail}"
            )
        record = candidates[0]
    return _published_dependency(config, record)


def resolve_fiberlet_inputs(
    config: ManagerConfig, fiber_selector: str, normal_selector: str | None = None,
    *, catalog_cache: CatalogCache | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fiber = _completed_dependency(config, fiber_selector, expected_kind="fiber3d-prediction")
    if normal_selector is not None and not normal_selector.startswith("atlas:"):
        normal = _completed_dependency(config, normal_selector, expected_kind="lasagna")
    else:
        if catalog_cache is None:
            from .catalog import get_catalog

            catalog_cache = get_catalog(config)
            if catalog_cache.warning:
                print(f"warning: {catalog_cache.warning}", file=sys.stderr)
        normal = _select_published_normal(
            config, catalog_cache, fiber, normal_selector,
        )
    _validate_fiberlet_pair(fiber, normal)
    return fiber, normal


def _validate_fiberlet_pair(
    fiber: dict[str, Any], normal: dict[str, Any],
) -> None:
    for field in ("sample_id", "volume_id"):
        if not fiber["source"].get(field) or fiber["source"].get(field) != normal["source"].get(field):
            raise ValueError(f"Fiber and normal inputs must identify the same source {field}")
    fiber_shape = fiber["manifest"].get("base_shape_zyx")
    normal_shape = normal["manifest"].get("base_shape_zyx")
    if not fiber_shape or not normal_shape or any(
        abs(int(left) - int(right)) > 1
        for left, right in zip(fiber_shape, normal_shape, strict=True)
    ):
        raise ValueError(
            "Fiber and normal manifests must identify base_shape_zyx values "
            "that differ by at most one voxel per axis"
        )


def _resolve_binary(config: ManagerConfig) -> Path:
    configured = config.fiberlet_binary.strip()
    if configured:
        candidate = Path(os.path.expandvars(configured)).expanduser()
        if not candidate.is_absolute():
            candidate = config_path().parent / candidate
        candidate = candidate.resolve()
    else:
        venv = config.resolved_path("venv")
        installed = venv / "bin" / "vc_fiberlets" if venv is not None else None
        found = (
            str(installed)
            if installed is not None and installed.is_file()
            else shutil.which("vc_fiberlets")
        )
        if found is None:
            raise FileNotFoundError(
                "vc_fiberlets is not installed in the configured venv or on PATH; "
                "set fiberlet_binary in the las_manager config"
            )
        candidate = Path(found).resolve()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(f"configured Fiberlet executable is not executable: {candidate}")
    return candidate


def _dependency_identity(value: dict[str, Any]) -> dict[str, Any]:
    model = value["model"]
    model_id = model.get("atlas_model_id")
    if isinstance(model_id, str) and len(model_id) >= 14 and model_id[:14].isdigit():
        model_id = model_id[:14]
    identity = {
        "dependency_kind": value.get("dependency_kind", "manager-run"),
        "artifact_kind": value["artifact_kind"],
        "manifest_sha256": value["manifest_sha256"],
        "model_id": model_id,
        "model_sha256": model.get("sha256"),
        "model_run": model.get("run"),
        "snapshot": model.get("snapshot"),
        "requested_group": value["source_scale"].get("requested_group", value["source"].get("requested_group")),
        **({
            "catalog": value.get("catalog", {}),
            "artifact_url": value.get("artifact_url"),
            "manifest_url": value.get("manifest_url"),
            "lasagna_version": value.get("lasagna_version"),
            "source_to_base": value.get("source_to_base"),
            "base_shape_zyx": value.get("base_shape_zyx"),
        } if value.get("dependency_kind") == "atlas" else {}),
    }
    if value.get("dependency_kind") != "atlas":
        identity["run_uuid"] = value["run_uuid"]
    return identity


def _input_levels_sha256(fiber: dict[str, Any], normal: dict[str, Any]) -> str:
    # Ignore inventory order and JSON formatting, but bind each level to its input and path.
    levels = {
        name: {
            key: _load_json(path, "Zarr level metadata")
            for key, path in source.get("level_files", {}).items()
        }
        for name, source in (("fiber", fiber), ("normal", normal))
    }
    canonical = json.dumps(levels, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _source_context(fiber: dict[str, Any], normal: dict[str, Any]) -> dict[str, Any]:
    # The native dataset fingerprint includes this entire object.
    return {
        "source_volume": {
            "sample_id": str(fiber["source"]["sample_id"]),
            "volume_id": str(fiber["source"]["volume_id"]),
            "base_shape_zyx": list(fiber["manifest"]["base_shape_zyx"]),
        },
        "fiber_prediction": _dependency_identity(fiber),
        "normal_prediction": _dependency_identity(normal),
    }


def _fiberlet_command(
    run_dir: Path, binary: str, fiber_manifest: str, normal_manifest: str,
    output: Path, arguments: Sequence[str],
) -> list[str]:
    cache = run_dir / "cache"
    return [
        binary, "preprocess-volume", fiber_manifest, str(output),
        "--normal-manifest", normal_manifest,
        "--anchor-cache", str(cache / "fiberlets.anchors.zarr"),
        "--fiberlet-cache", str(cache / "fiberlets.paths.zarr"),
        "--source-context", str(run_dir / "source_context.json"),
        *arguments,
    ]


def launch_fiberlet(
    config: ManagerConfig,
    fiber_selector: str,
    normal_selector: str | None = None,
    *,
    original_argv: Sequence[str],
    extra_args: Sequence[str] = (),
    tmux: Tmux | None = None,
    catalog_cache: CatalogCache | None = None,
) -> Path:
    fiber, normal = resolve_fiberlet_inputs(
        config, fiber_selector, normal_selector, catalog_cache=catalog_cache,
    )
    _validate_native_options(config.fiberlet_params, source="fiberlet_params")
    _validate_native_options(extra_args, source="explicit arguments")
    binary = _resolve_binary(config)
    input_levels_sha256 = _input_levels_sha256(fiber, normal)
    client = tmux or Tmux()
    source_context = _source_context(fiber, normal)
    volume = source_context["source_volume"]
    sample_id, volume_id = volume["sample_id"], volume["volume_id"]
    run_uuid, run_name, session, run_dir = reserve_managed_run(
        config,
        name_stem=f"{sample_id}-{volume_id}-fiberlets",
        session_prefix="flt",
        tmux=client,
    )
    artifacts = run_dir / "artifacts"
    artifacts.mkdir()
    (run_dir / "cache").mkdir()
    dataset_name = f"{run_name}.fiberlets.zarr"
    output = artifacts / dataset_name
    context_path = run_dir / "source_context.json"
    atomic_json(context_path, source_context)
    effective_args = (
        "--threads", str(config.fiberlet_threads),
        *config.fiberlet_params,
        *extra_args,
    )
    command = _fiberlet_command(
        run_dir, str(binary), str(fiber["manifest_path"]), str(normal["manifest_path"]),
        output, effective_args,
    )
    python = _runtime_python(config)
    source_license = fiber["source"].get("license")
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "job_kind": "fiberlet",
        "active_lifecycle_phase": "fiberlet_preprocess",
        "run_uuid": run_uuid,
        "run_name": run_name,
        "backend": "vc_fiberlets",
        "artifact_kind": "fiberlets",
        "status": "created",
        "created_at": utc_now(),
        "started_at": None,
        "ended_at": None,
        "exit_code": None,
        "pid": None,
        "process_start_time": None,
        "tmux_session": session,
        "tmux_window_id": None,
        "private": {
            "hostname": socket.gethostname(), "user": getpass.getuser(),
            "input_levels_sha256": input_levels_sha256,
        },
        "manager": {"version": "0.1", **_git_revision(Path(__file__).resolve().parents[2])},
        "runtime": _runtime_info(python),
        "source": {**volume, "license": source_license},
        "dependencies": {
            "fiber_prediction": {**source_context["fiber_prediction"], "run_name": fiber["run_name"]},
            "normal_prediction": {**source_context["normal_prediction"], "run_name": normal["run_name"]},
        },
        "processor": {
            "path": str(binary),
            "sha256": _sha256(binary),
            "arguments": list(effective_args),
        },
        "source_context_path": "source_context.json",
        "command_path": "command.json",
        "log_path": "run.log",
        "artifacts": {
            "root": "artifacts",
            "provenance": "artifacts/fiberlets.json",
            "dataset": f"artifacts/{dataset_name}",
            "inventory": [],
        },
        "lifecycle": {
            "fiberlet_preprocess": "created",
            "staging_upload": "not_started",
            "atlas_ingest": "not_started",
            "atlas_publication": "not_started",
        },
    }
    command_record = {
        "schema_version": 1,
        "original_argv": list(original_argv),
        "resolved_argv": command,
        "display": " ".join(shlex.quote(value) for value in command),
        "cwd": str(run_dir),
        "venv_activation": f"source {config.resolved_path('venv', required=True)}/bin/activate",
        "prefetch": None,
    }
    return launch_recorded_job(
        config,
        run_dir=run_dir,
        record=record,
        command_record=command_record,
        window_name=f"flt-{sample_id}-{run_uuid[:4]}"[:24],
        tmux=client,
    )


def finalize_fiberlet_provenance(run_dir: Path, record: dict[str, Any]) -> None:
    artifact_root = Path(str(record["artifacts"]["root"]))
    dataset_record = Path(str(record["artifacts"]["dataset"]))
    try:
        dataset_relative = dataset_record.relative_to(artifact_root)
    except ValueError as error:
        raise ValueError("recorded Fiberlet dataset must be inside the artifact bundle") from error
    bundle = resolve_bundle_relative(
        run_dir, artifact_root.as_posix(), label="artifact root",
    )
    dataset = resolve_bundle_relative(
        bundle, dataset_relative.as_posix(), label="Fiberlet dataset path",
    )
    attrs = validate_published_fiberlet_dataset(dataset)
    if not isinstance(attrs.get("processing"), dict):
        raise ValueError("native Fiberlet output has no processing contract")
    dataset_fingerprint = str(attrs.get("dataset_fingerprint") or "")
    if len(dataset_fingerprint) != 64 or any(
        value not in "0123456789abcdef" for value in dataset_fingerprint.lower()
    ):
        raise ValueError("native Fiberlet output has an invalid dataset fingerprint")
    sources = attrs.get("sources") if isinstance(attrs.get("sources"), dict) else {}
    source_volume = sources.get("source_volume") if isinstance(sources.get("source_volume"), dict) else {}
    if source_volume.get("base_shape_zyx") != record["source"].get("base_shape_zyx"):
        raise ValueError(
            "native Fiberlet output base_shape_zyx differs from the recorded fiber prediction"
        )
    for name in ("fiber_prediction", "normal_prediction"):
        stored = sources.get(name) if isinstance(sources.get(name), dict) else {}
        expected = record["dependencies"][name]
        for field in ("run_uuid", "manifest_sha256"):
            if stored.get(field) != expected.get(field):
                raise ValueError(
                    f"native Fiberlet output {name}.{field} differs from the recorded input"
                )
    document = {
        "schema_version": 1,
        "artifact_kind": "fiberlets",
        "status": "completed",
        "run_uuid": record["run_uuid"],
        "generated_at": utc_now(),
        "source": record["source"],
        "dependencies": record["dependencies"],
        "processor": {
            "sha256": record["processor"]["sha256"],
            "arguments": record["processor"]["arguments"],
        },
        "fiberlet_dataset": {
            "dataset_fingerprint": attrs.get("dataset_fingerprint"),
            "algorithm_fingerprint": attrs.get("algorithm_fingerprint"),
            "format_version": attrs.get("format_version"),
        },
        "artifacts": [{
            "kind": "fiberlet-zarr",
            "path": dataset_relative.as_posix(),
            "metadata_sha256": _sha256(dataset / ".zattrs"),
        }],
    }
    atomic_json(run_dir / str(record["artifacts"]["provenance"]), document)


def _check_manifest_argument(run_dir: Path, argument: str, dependency: dict[str, Any]) -> None:
    expected = dependency["manifest_path"]
    if not argument:
        raise ValueError("empty recorded manifest path")
    path = run_dir / argument
    try:
        # Native treats a directory or .zattrs as a compact store. It opens
        # the given path, then normalizes it for hashing and group lookup.
        if path.is_dir():
            path /= ".zattrs"
        native = Path(os.path.abspath(path))
        matches = (
            (path.name == ".zattrs") == (expected.name == ".zattrs")
            and path.samefile(expected)
            and native.parent.samefile(expected.parent)
            and native.samefile(expected)
        )
        if dependency.get("dependency_kind") == "atlas":
            # The remote marker names the sidecar or <store>/.zattrs.
            depth = 2 if expected.name == ".zattrs" else 1
            matches = (
                matches and native.parts[-depth:] == expected.parts[-depth:]
                and native.parents[depth - 1].samefile(expected.parents[depth - 1])
            )
    except OSError:
        matches = False
    if not matches:
        raise ValueError(
            f"recorded manifest {path} no longer matches {expected}. Restore the input or start a new job."
        )


def validate_fiberlet_processor(run_dir: Path, record: dict[str, Any], argv: list[str]) -> None:
    """Finalization publishes the original processor hash and arguments."""
    if not isinstance(argv, list) or len(argv) < 6 or argv[4] != "--normal-manifest":
        raise ValueError("invalid recorded Fiberlet command")
    processor = record.get("processor")
    if not isinstance(processor, dict) or not isinstance(processor.get("arguments"), list):
        raise ValueError("missing recorded Fiberlet processor arguments")
    if argv[0] != processor.get("path"):
        raise ValueError("recorded Fiberlet executable path changed")
    expected_command = _fiberlet_command(
        run_dir, argv[0], argv[2], argv[5],
        run_dir / record["artifacts"]["dataset"], processor["arguments"],
    )
    if argv != expected_command:
        raise ValueError("recorded Fiberlet command differs from the original job")
    binary = Path(argv[0])
    if not binary.is_absolute() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"recorded Fiberlet executable is unavailable: {binary}")
    try:
        digest = _sha256(binary)
    except OSError as error:
        raise ValueError(f"cannot read recorded Fiberlet executable: {binary}") from error
    if digest != processor.get("sha256"):
        raise ValueError("Fiberlet executable changed. Restore the original binary or start a new job.")


def resume_fiberlet(
    config: ManagerConfig, selector: str, *, tmux: Tmux | None = None,
) -> Path:
    run_dir, record = resolve_run(config, selector)
    if record.get("job_kind") != "fiberlet":
        raise ValueError(f"run {selector!r} is not a Fiberlet job")
    if _process_matches(record):
        raise ValueError(f"Fiberlet run {record.get('run_name')!r} is still active")
    dependencies = record.get("dependencies", {})
    fiber = dependencies.get("fiber_prediction", {})
    normal = dependencies.get("normal_prediction", {})
    resolved_fiber = _completed_dependency(
        config, str(fiber.get("run_name") or fiber.get("run_uuid")),
        expected_kind="fiber3d-prediction",
    )
    if normal.get("dependency_kind") == "atlas":
        normal_source = {
            **(record.get("source") if isinstance(record.get("source"), dict) else {}),
            "requested_group": normal.get("requested_group"),
        }
        resolved_normal = _restore_published_dependency(
            config, normal, normal_source,
        )
    else:
        resolved_normal = _completed_dependency(
            config, str(normal.get("run_name") or normal.get("run_uuid")),
            expected_kind="lasagna",
        )
    _validate_fiberlet_pair(resolved_fiber, resolved_normal)
    expected = _source_context(resolved_fiber, resolved_normal)
    source = record.get("source")
    if not isinstance(source, dict) or any(
        source.get(key) != value for key, value in expected["source_volume"].items()
    ):
        raise ValueError("recorded source volume differs from the Fiberlet inputs")
    fiber_identity = expected["fiber_prediction"]
    normal_identity = expected["normal_prediction"]
    if fiber_identity != {key: fiber.get(key) for key in fiber_identity}:
        raise ValueError("Fiber prediction dependency changed since the original run")
    if normal_identity != {key: normal.get(key) for key in normal_identity}:
        raise ValueError("normal prediction dependency changed since the original run")
    private = record.get("private", {})
    if "input_levels_sha256" in private:
        if _input_levels_sha256(resolved_fiber, resolved_normal) != private["input_levels_sha256"]:
            raise ValueError("input level metadata changed since the original run. Start a new Fiberlet job.")

    command_record = _load_json(run_dir / "command.json", "recorded command")
    argv = command_record.get("resolved_argv")
    context_path = run_dir / "source_context.json"
    if not isinstance(argv, list) or not all(isinstance(arg, str) and "\0" not in arg for arg in argv):
        raise ValueError("invalid recorded Fiberlet arguments")
    if len(argv) < 4 or argv[1] != "preprocess-volume":
        raise ValueError("invalid recorded Fiberlet command")

    def option(name: str) -> str:
        if argv.count(name) != 1 or any(arg.startswith(name + "=") for arg in argv):
            raise ValueError(f"recorded command must specify {name} exactly once")
        index = argv.index(name)
        if index < 4 or index + 1 == len(argv):
            raise ValueError(f"invalid recorded {name} argument")
        return argv[index + 1]

    _check_manifest_argument(run_dir, argv[2], resolved_fiber)
    _check_manifest_argument(run_dir, option("--normal-manifest"), resolved_normal)
    if option("--source-context") != str(context_path):
        raise ValueError(f"recorded --source-context must point to {context_path}")
    context = _load_json(context_path, "source context")
    # Compare JSON types too. Python treats True and 1 as equal.
    if json.dumps(context, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"source context no longer matches the Fiberlet inputs: {context_path}")

    validate_fiberlet_processor(run_dir, record, argv)

    client = tmux or Tmux()
    session = str(record.get("tmux_session") or "")
    if session and client.has_session(session):
        raise ValueError(f"Fiberlet run {record.get('run_name')!r} still has a live tmux session")
    record.update(status="created", started_at=None, ended_at=None, exit_code=None, pid=None, process_start_time=None, tmux_window_id=None)
    record.setdefault("lifecycle", {})["fiberlet_preprocess"] = "created"
    return launch_recorded_job(
        config,
        run_dir=run_dir,
        record=record,
        command_record=command_record,
        window_name=str(record.get("tmux_window_name") or f"flt-{record['run_uuid'][:4]}"),
        tmux=client,
    )


def fiberlet_runs(config: ManagerConfig) -> list[tuple[Path, dict[str, Any]]]:
    return [item for item in read_runs(config) if item[1].get("job_kind") == "fiberlet"]
