"""Discover segment directories and select versioned label assets."""

from __future__ import annotations

from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class Vc3dLabelMember:
    """One mask of a VC3D save: its TIFF and the SHA-256 of its bytes."""

    path: Path
    sha256: str
    # True when the save's manifest names the file. A label TIFF beside the
    # save that the manifest does not name (a validation mask added by hand)
    # joins the set with the hash it had when the set was read.
    in_manifest: bool = True


@dataclass(frozen=True)
class Vc3dLabelSet:
    """The masks of one complete VC3D save, read from its sidecar manifest.

    VC3D writes ``<segment>_inklabels[_vN].json`` last and atomically, after
    every label TIFF of the save is in place, and names each kind with the
    SHA-256 of its bytes (null for a kind the save does not have). While a
    save runs, a ``.json.saving`` record exists. So a sidecar read with no
    ``.saving`` record describes one complete save; a converter that checks
    the bytes it decodes against these hashes reads that save or nothing.
    """

    directory: Path
    prefix: str
    version: int
    members: dict[str, Vc3dLabelMember]
    generation: str

    @property
    def kinds(self) -> list[str]:
        return [kind for _, kind in _LABEL_SUFFIXES if kind in self.members]


# Label image extensions the converters accept, matched without regard to case.
LABEL_IMAGE_EXTENSIONS = (".tif", ".tiff", ".png")


def parse_label_image_path(path: str | Path) -> dict[str, object] | None:
    """Parse a label image name as the converters do: any letter case, .png too.

    Returns parse_label_asset_path's fields with the prefix spelled as in
    the file name and the extension lower-cased, or None.
    """
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in LABEL_IMAGE_EXTENSIONS:
        return None
    parser_suffix = ".tif" if extension == ".png" else extension
    parsed = parse_label_asset_path(path.with_name(path.stem.lower() + parser_suffix))
    if parsed is None:
        return None
    parsed["prefix"] = path.stem[: len(str(parsed["prefix"]))]
    parsed["extension"] = extension
    parsed["path"] = path
    parsed["name"] = path.name
    return parsed


def _vc3d_sidecar_paths(label_path: Path) -> tuple[Path, Path, str, int, str] | None:
    parsed = parse_label_image_path(label_path)
    if parsed is None:
        return None
    version_num = int(parsed["version_num"])
    version_suffix = f"_v{version_num}" if version_num > 1 else ""
    prefix = str(parsed["prefix"])
    sidecar = label_path.parent / f"{prefix}_inklabels{version_suffix}.json"
    if not sidecar.exists() and not sidecar.with_name(sidecar.name + ".saving").exists():
        # The sidecar is VC3D's spelling of the prefix; a label image named
        # in another case belongs to it too, and so does a .saving record
        # written before the first sidecar exists.
        marker = vc3d_store_marker(label_path.parent, prefix, version_num)
        if marker is not None:
            prefix = marker.name[: len(prefix)]
            sidecar = label_path.parent / f"{prefix}_inklabels{version_suffix}.json"
    saving = sidecar.with_name(sidecar.name + ".saving")
    return sidecar, saving, prefix, version_num, version_suffix


def vc3d_store_marker(directory: str | Path, prefix: str, version: int) -> Path | None:
    """The sidecar or .saving record of a VC3D store, in any letter case, or None.

    Either one means VC3D has saved these labels or is saving them now.
    """
    directory = Path(directory)
    version_suffix = f"_v{version}" if version > 1 else ""
    sidecar = f"{prefix}_inklabels{version_suffix}.json".lower()
    found = sorted(
        path
        for path in directory.iterdir()
        if path.name.lower() in (sidecar, sidecar + ".saving")
    )
    # The sidecar's own spelling first.
    found.sort(key=lambda path: path.name.lower().endswith(".saving"))
    return found[0] if found else None


def vc3d_output_name(prefix: str, kind: str, version: int) -> str:
    """The Zarr name trainer discovery selects for a mask of a VC3D save."""
    version_suffix = f"_v{version}" if version > 1 else ""
    return f"{prefix}_{kind}{version_suffix}.zarr"


def _standalone_label_image(
    directory: Path, prefix: str, suffix: str, version_suffix: str
) -> Path | None:
    """A label image of this kind beside a save, matched as the converters match.

    The converters accept .tif, .tiff and .png in any letter case; when
    several spellings exist, .tif comes first, then .tiff, then .png.
    """
    stem = f"{prefix}{suffix}{version_suffix}".lower()
    found = [
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.stem.lower() == stem
        and path.suffix.lower() in LABEL_IMAGE_EXTENSIONS
    ]
    found.sort(key=lambda path: (LABEL_IMAGE_EXTENSIONS.index(path.suffix.lower()), path.name))
    return found[0] if found else None


def read_vc3d_manifest(sidecar: str | Path) -> dict:
    """A VC3D sidecar whose "files" map names every mask kind with its hash.

    Each kind maps to {"name", "sha256"} or null. Raises ValueError for
    anything else.
    """
    sidecar = Path(sidecar)
    problem = (
        f"{sidecar}: not a complete VC3D label manifest; save the labels in VC3D "
        f"again before converting them"
    )
    try:
        manifest = json.loads(sidecar.read_text())
        files = manifest["files"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(problem) from None
    if not isinstance(files, dict):
        raise ValueError(problem)
    for _, kind in _LABEL_SUFFIXES:
        entry = files.get(kind)
        if entry is not None and (
            not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str)
        ):
            raise ValueError(problem)
    return manifest


def vc3d_generation(members: dict[str, "Vc3dLabelMember"]) -> str:
    """The generation of a set of masks: a hash of each kind's hash."""
    digest = hashlib.sha256()
    for _, kind in _LABEL_SUFFIXES:
        member = members.get(kind)
        digest.update(f"{kind}:{member.sha256 if member else '-'}\n".encode())
    return digest.hexdigest()


def read_vc3d_label_set(label_path: str | Path) -> Vc3dLabelSet | None:
    """The VC3D save a label TIFF belongs to, or None outside a VC3D store.

    Raises ValueError while a save is in progress or was interrupted (a
    ``.saving`` record exists), or when the sidecar is not a complete
    manifest. Label TIFFs of the version that the manifest does not name are
    added with their current hashes.
    """
    label_path = Path(label_path)
    paths = _vc3d_sidecar_paths(label_path)
    if paths is None:
        return None
    sidecar, saving, prefix, version_num, version_suffix = paths
    directory = label_path.parent
    if saving.exists():
        raise ValueError(
            interrupted_vc3d_save(label_path)
            or f"{directory}: a VC3D save of the {prefix} labels is in progress or "
            f"was interrupted ({saving.name}); convert again once it has finished, "
            f"or open the labels in VC3D to complete it"
        )
    if not sidecar.exists():
        return None
    files = read_vc3d_manifest(sidecar)["files"]
    members: dict[str, Vc3dLabelMember] = {}
    for suffix, kind in _LABEL_SUFFIXES:
        entry = files.get(kind)
        if entry is None:
            # Not part of the save; a label image of this kind beside it
            # joins the set as it is now.
            path = _standalone_label_image(directory, prefix, suffix, version_suffix)
            if path is not None:
                members[kind] = Vc3dLabelMember(path, _file_sha256(path), False)
            continue
        name = Path(str(entry.get("name") or "")).name
        path = directory / (name or f"{prefix}{suffix}{version_suffix}.tif")
        members[kind] = Vc3dLabelMember(path, entry["sha256"])
    return Vc3dLabelSet(directory, prefix, version_num, members, vc3d_generation(members))


def vc3d_label_generation(label_path: str | Path) -> str | None:
    """The generation of the VC3D save a label TIFF belongs to, or None.

    A hash of the save's mask hashes, so any save that changes a mask
    changes it. Other TIFFs have no generation.
    """
    label_set = read_vc3d_label_set(label_path)
    return None if label_set is None else label_set.generation


def vc3d_label_kinds(label_path: str | Path) -> list[str] | None:
    """The label kinds of a VC3D save, in label order, or None outside one."""
    label_set = read_vc3d_label_set(label_path)
    return None if label_set is None else label_set.kinds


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
