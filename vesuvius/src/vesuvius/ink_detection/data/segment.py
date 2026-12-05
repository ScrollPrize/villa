"""Discover segment directories and select versioned label assets."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import warnings

from vesuvius.ink_detection.config import InkDataConfig
from vesuvius.ink_detection.types import Segment


_LABEL_SUFFIXES = (
    ("_inklabels", "inklabels"),
    ("_supervision_mask", "supervision_mask"),
    ("_validation_mask", "validation_mask"),
)
_LABEL_EXTENSIONS = {".tif", ".tiff", ".zarr"}
_REMOTE_VOLUME_PREFIXES = ("s3://", "http://", "https://")


def parse_label_asset_path(path: str | Path) -> dict[str, object] | None:
    """Parse the label basename vocabulary; unversioned means v1."""
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in _LABEL_EXTENSIONS:
        return None
    stem = path.stem
    version_num = 1
    stem_parts = stem.rsplit("_", 1)
    if (
        len(stem_parts) == 2
        and stem_parts[1].startswith("v")
        and stem_parts[1][1:].isdigit()
    ):
        version_num = int(stem_parts[1][1:])
        stem = stem_parts[0]
    for suffix, label_kind in _LABEL_SUFFIXES:
        if stem.endswith(suffix):
            return {
                "path": path,
                "dir_prefix": path.parent,
                "name": path.name,
                "prefix": stem[: -len(suffix)],
                "label_kind": label_kind,
                "version_num": version_num,
                "extension": extension,
            }
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def interrupted_vc3d_save(label_path: str | Path) -> str | None:
    """Explain why a VC3D-written label TIFF must not be read, or return None.

    VC3D writes ``<segment>_inklabels[_vN].json.saving`` before a save
    replaces any label TIFF and removes it after writing the sidecar. While
    it exists, the TIFFs are one save's labels only if every file it lists
    matches the hashes that save wrote, or the hashes of the files it
    replaced. Anything else mixes masks from different edits.
    """
    label_path = Path(label_path)
    parsed = parse_label_asset_path(label_path)
    if parsed is None:
        return None
    version_num = int(parsed["version_num"])
    version_suffix = f"_v{version_num}" if version_num > 1 else ""
    prefix = str(parsed["prefix"])
    directory = label_path.parent
    record_path = directory / f"{prefix}_inklabels{version_suffix}.json.saving"
    if not record_path.exists():
        return None
    problem = (
        f"{directory}: an interrupted VC3D save left {prefix} label files that "
        f"may come from two different saves ({record_path.name}); open the "
        f"labels in VC3D to complete the save or put the previous one back"
    )
    try:
        record = json.loads(record_path.read_text())
        written = record["sidecar"]["files"]
        replaced = record["replaces"]
        if not isinstance(written, dict) or not isinstance(replaced, dict) or not replaced:
            return problem
    except (OSError, ValueError, KeyError, TypeError):
        return problem

    all_written = True
    all_replaced = True
    for kind, before in replaced.items():
        after = written.get(kind)
        after_sha = after.get("sha256") if isinstance(after, dict) else None
        before_sha = before.get("sha256") if isinstance(before, dict) else None
        path = directory / f"{prefix}_{kind}{version_suffix}.tif"
        current = _file_sha256(path) if path.is_file() else None
        all_written = all_written and current == after_sha
        all_replaced = all_replaced and current == before_sha
    return None if all_written or all_replaced else problem


VC3D_GENERATION_ATTR = "vc3d_label_generation"
# The label kinds of the VC3D save a Zarr was converted from: a complete
# conversion has a Zarr of each, all from that save.
VC3D_KINDS_ATTR = "vc3d_label_kinds"


def _vc3d_label_files(label_path: str | Path) -> dict[str, Path] | None:
    """The label TIFFs of a VC3D save by kind, or None outside a VC3D store.

    A label TIFF belongs to a VC3D store when its version's
    ``<segment>_inklabels[_vN].json`` sidecar or ``.json.saving`` record
    exists. VC3D writes ``.tif``; a ``.tiff`` beside them (a validation
    mask added by hand, for example) belongs to the set too.
    """
    label_path = Path(label_path)
    parsed = parse_label_asset_path(label_path)
    if parsed is None or str(parsed["extension"]) not in {".tif", ".tiff"}:
        return None
    version_num = int(parsed["version_num"])
    version_suffix = f"_v{version_num}" if version_num > 1 else ""
    prefix = str(parsed["prefix"])
    directory = label_path.parent
    sidecar = directory / f"{prefix}_inklabels{version_suffix}.json"
    if not sidecar.exists() and not sidecar.with_name(sidecar.name + ".saving").exists():
        return None
    files: dict[str, Path] = {}
    for suffix, kind in _LABEL_SUFFIXES:
        for extension in (".tif", ".tiff"):
            path = directory / f"{prefix}{suffix}{version_suffix}{extension}"
            if path.is_file():
                files[kind] = path
                break
    return files


def vc3d_label_generation(label_path: str | Path) -> str | None:
    """Content hash of a VC3D store's label TIFF set, or None outside one.

    The hash covers every label kind of the TIFF's version, so a save that
    replaces any of them changes it. Other TIFFs have no generation.
    """
    files = _vc3d_label_files(label_path)
    if files is None:
        return None
    digest = hashlib.sha256()
    for _, kind in _LABEL_SUFFIXES:
        path = files.get(kind)
        sha = _file_sha256(path) if path is not None else "-"
        digest.update(f"{kind}:{sha}\n".encode())
    return digest.hexdigest()


def vc3d_label_kinds(label_path: str | Path) -> list[str] | None:
    """The label kinds of a VC3D save, in label order, or None outside one."""
    files = _vc3d_label_files(label_path)
    if files is None:
        return None
    return [kind for _, kind in _LABEL_SUFFIXES if kind in files]


def _zarr_attrs(zarr_path: Path) -> dict | None:
    for name, key in ((".zattrs", None), ("zarr.json", "attributes")):
        metadata = zarr_path / name
        if not metadata.is_file():
            continue
        try:
            attrs = json.loads(metadata.read_text())
        except (OSError, ValueError):
            return None
        if key is not None:
            attrs = attrs.get(key) or {}
        return attrs if isinstance(attrs, dict) else None
    return None


def recorded_vc3d_generation(zarr_path: str | Path) -> str | None:
    """The VC3D generation a label Zarr was converted from, if recorded."""
    attrs = _zarr_attrs(Path(zarr_path)) or {}
    value = attrs.get(VC3D_GENERATION_ATTR)
    return None if value in (None, "") else str(value)


def recorded_vc3d_label_kinds(zarr_path: str | Path) -> list[str] | None:
    """The label kinds of the VC3D save a Zarr was converted from, if recorded."""
    attrs = _zarr_attrs(Path(zarr_path)) or {}
    value = attrs.get(VC3D_KINDS_ATTR)
    if not isinstance(value, list):
        return None
    return [str(kind) for kind in value]


def _refuse_incomplete_vc3d_sets(selected: dict[str, Path | None]) -> None:
    """Refuse selected label Zarrs that are not one complete VC3D conversion.

    Once any selected Zarr was converted from a VC3D save, every selected
    Zarr must be of that version and save, and each kind the save has must
    be selected. Anything else pairs masks from different edits: a
    conversion that stopped partway, or a newer save's ink with an older
    supervision mask. Zarrs without a VC3D generation pair as before.
    """
    chosen = {
        kind: path
        for kind, path in selected.items()
        if path is not None and path.suffix.lower() == ".zarr"
    }
    recorded = {
        kind: (path, recorded_vc3d_generation(path)) for kind, path in chosen.items()
    }
    vc3d = {kind: entry for kind, entry in recorded.items() if entry[1] is not None}
    if not vc3d:
        return
    directory = next(iter(chosen.values())).parent
    names = ", ".join(sorted(path.name for path in chosen.values()))
    if len({generation for _, generation in recorded.values()}) > 1:
        raise ValueError(
            f"{directory}: {names} were converted from different VC3D saves; "
            f"convert the label TIFFs again with --overwrite"
        )
    versions = {
        int(parse_label_asset_path(path)["version_num"]) for path in chosen.values()
    }
    if len(versions) > 1:
        raise ValueError(
            f"{directory}: {names} are different label versions of a VC3D save; "
            f"convert that version's label TIFFs again with --overwrite, or set "
            f"label_version"
        )
    for path, _ in vc3d.values():
        kinds = recorded_vc3d_label_kinds(path)
        if kinds is None:
            continue
        missing = sorted(kind for kind in kinds if kind not in chosen)
        if missing:
            raise ValueError(
                f"{directory}: the VC3D save {path.name} was converted from also "
                f"has {', '.join(missing)}, which has no label Zarr of that "
                f"version; convert the label TIFFs again with --overwrite"
            )


def _refuse_interrupted_vc3d_saves(paths: list[Path | None]) -> None:
    for path in paths:
        if path is None or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        problem = interrupted_vc3d_save(path)
        if problem is not None:
            raise ValueError(problem)


def _warn_if_validation_unused(
    segment: Segment, selected: Path | None, extension: str
) -> None:
    """Warn when the directory holds validation masks but none was selected."""
    if selected is not None:
        return
    unused = sorted(
        path.name
        for path in segment.segment_dir.iterdir()
        if (parsed := parse_label_asset_path(path)) is not None
        and parsed["label_kind"] == "validation_mask"
    )
    if unused:
        warnings.warn(
            f"{segment.segment_dir}: no validation mask selected, but found "
            f"{unused}; label files must be named "
            f"{segment.segment_name}_<kind>[_vN]{extension} "
            f"(and match label_version if set). This segment has no validation.",
            stacklevel=3,
        )


def discover_segment_labels(
    segment: Segment, *, extension: str = ".zarr", required: bool = True
) -> Segment:
    """Resolve independently greatest versions, or one matching explicit version."""
    normalized_extension = str(extension).lower()
    requested = segment.source.label_version or segment.data_config.label_version
    candidates_by_version: dict[int, dict[str, Path]] = {}
    candidates_by_kind: dict[str, dict[int, Path]] = {
        "inklabels": {},
        "supervision_mask": {},
        "validation_mask": {},
    }
    for path in segment.segment_dir.iterdir():
        parsed = parse_label_asset_path(path)
        if parsed is None:
            continue
        if parsed["prefix"] != segment.segment_name:
            continue
        if str(parsed["extension"]).lower() != normalized_extension:
            continue
        version_num = int(parsed["version_num"])
        kind = str(parsed["label_kind"])
        candidates_by_version.setdefault(version_num, {})[kind] = path
        candidates_by_kind[kind][version_num] = path

    if requested:
        selected = None
        for version_num, record in candidates_by_version.items():
            if (
                "inklabels" in record
                and "supervision_mask" in record
                and f"v{version_num}" == requested
            ):
                selected = record
                break
        if selected is None:
            if required:
                raise ValueError(
                    f"{segment.segment_dir} does not contain matching "
                    f"{normalized_extension} labels for version {requested}"
                )
            return replace(
                segment,
                inklabels=None, supervision_mask=None, validation_mask=None
            )
        _warn_if_validation_unused(
            segment, selected.get("validation_mask"), normalized_extension
        )
        chosen = {
            "inklabels": selected["inklabels"],
            "supervision_mask": selected["supervision_mask"],
            "validation_mask": selected.get("validation_mask"),
        }
        _refuse_interrupted_vc3d_saves(list(chosen.values()))
        _refuse_incomplete_vc3d_sets(chosen)
        return replace(
            segment,
            inklabels=selected["inklabels"],
            supervision_mask=selected["supervision_mask"],
            validation_mask=selected.get("validation_mask"),
        )

    if required:
        if not candidates_by_kind["inklabels"]:
            raise ValueError(
                f"{segment.segment_dir} must contain at least one inklabels "
                f"{normalized_extension} asset"
            )
        if not candidates_by_kind["supervision_mask"]:
            raise ValueError(
                f"{segment.segment_dir} must contain at least one supervision_mask "
                f"{normalized_extension} asset"
            )
    selected_paths: dict[str, Path | None] = {}
    for kind, candidates in candidates_by_kind.items():
        selected_paths[kind] = candidates[max(candidates)] if candidates else None
    if selected_paths["inklabels"] is not None:
        _warn_if_validation_unused(
            segment, selected_paths["validation_mask"], normalized_extension
        )
    _refuse_interrupted_vc3d_saves(list(selected_paths.values()))
    _refuse_incomplete_vc3d_sets(selected_paths)
    return replace(
        segment,
        inklabels=selected_paths["inklabels"],
        supervision_mask=selected_paths["supervision_mask"],
        validation_mask=selected_paths["validation_mask"],
    )


def gather_segments(config: InkDataConfig) -> tuple[Segment, ...]:
    """Discover usable segment representations in stable directory-name order."""
    segments: list[Segment] = []
    native_mode = config.mode in {"full_3d", "full_3d_single_wrap"}
    for dataset_idx, source in enumerate(config.active_datasets):
        allowlist = set(source.segment_names)
        for segment_dir in sorted(source.segments_path.iterdir()):
            if not segment_dir.is_dir() or segment_dir.name == "unused":
                continue
            if allowlist and segment_dir.name not in allowlist:
                continue
            explicit_surface = bool(
                source.surface_volume_paths or source.surface_volume_path is not None
            )
            if (native_mode or not explicit_surface) and not any(
                segment_dir.rglob("x.tif")
            ):
                continue
            relpath = segment_dir.relative_to(source.segments_path).as_posix()
            if native_mode:
                if source.volume_path is None:
                    raise ValueError(
                        f"datasets[{dataset_idx}].volume_path is required for {config.mode}"
                    )
                image_volume: str | Path = source.volume_path
            elif source.surface_volume_paths:
                explicit = source.surface_volume_paths.get(
                    relpath, source.surface_volume_paths.get(segment_dir.name)
                )
                if explicit is None:
                    raise KeyError(
                        "surface_volume_paths has no entry for "
                        f"segment {relpath!r}"
                    )
                image_volume = explicit
            elif source.surface_volume_path is not None:
                if len(allowlist) != 1:
                    raise ValueError(
                        "surface_volume_path is only unambiguous with exactly one "
                        "allowlisted segment; use surface_volume_paths for multiple segments"
                    )
                image_volume = source.surface_volume_path
            else:
                image_volume = segment_dir / f"{segment_dir.name}.zarr"

            segment = Segment(
                data_config=config,
                source=source,
                dataset_idx=dataset_idx,
                segment_relpath=relpath,
                segment_dir=segment_dir,
                segment_name=segment_dir.name,
                image_volume=image_volume,
            )
            segment = discover_segment_labels(
                segment,
                extension=".zarr",
                required=config.discovery_mode != "unlabeled",
            )
            image_is_remote = str(image_volume).lower().startswith(
                _REMOTE_VOLUME_PREFIXES
            )
            if not image_is_remote and not Path(image_volume).exists():
                if config.discovery_mode == "unlabeled":
                    continue
                raise ValueError(
                    f"{segment_dir.name} is missing its image volume {image_volume}"
                )
            if config.discovery_mode != "unlabeled":
                if not (
                    segment.supervision_mask is not None
                    and segment.inklabels is not None
                    and segment.supervision_mask.exists()
                    and segment.inklabels.exists()
                ):
                    raise ValueError(
                        f"{segment_dir.name} is missing required image, supervision, or labels"
                    )
            segments.append(segment)
    return tuple(segments)
