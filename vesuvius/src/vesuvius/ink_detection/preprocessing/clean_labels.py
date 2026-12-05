#!/usr/bin/env python3
"""Normalize label rasters and publish cleaned TIFFs with recoverable backups."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Dict, List, Sequence

import numpy as np
from vc_reader import images
from vc_reader.geometry import fill_holes as fill_mask_holes, label_components
from tqdm.auto import tqdm

from vesuvius.ink_detection.data.segment import (
    Vc3dLabelSet,
    read_vc3d_label_set,
    read_vc3d_manifest,
)
from vesuvius.ink_detection.preprocessing.vc3d_store_lock import vc3d_store_lock
from vesuvius.ink_detection.preprocessing.staged_write import (
    create_staged_output,
    discard_staged_output,
    publish_staged_output,
)
from vesuvius.utils.cli import HyphenUnderscoreParser


TARGET_IMAGE_RE = re.compile(
    r"^(?P<prefix>.*)_(?P<label_kind>supervision_mask|validation_mask|inklabels)"
    r"(?:_v(?P<version_num>\d+))?(?P<extension>\.(?:tif|tiff|png))$",
    re.IGNORECASE,
)
SKIP_DIR_NAMES = {".git", "__pycache__"}
DEFAULT_MIN_COMPONENT_SIZE = 1
DEFAULT_TILE_SHAPE = (256, 256)
SUFFIX_PRIORITY = {
    ".png": 0,
    ".tif": 1,
    ".tiff": 2,
}

def parse_version_id(value: str) -> int:
    normalized = str(value).strip().lower()
    if normalized in {"base", "unversioned", "v1"}:
        return 1
    if normalized.startswith("v") and normalized[1:].isdigit():
        version_num = int(normalized[1:])
        if version_num >= 1:
            return version_num
    raise argparse.ArgumentTypeError(
        "--version-id must be one of 'base', 'unversioned', or 'vN' (for example 'v2')"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = HyphenUnderscoreParser(
        description=(
            "Normalize label and supervision-mask images, remove small connected "
            "components, optionally fill holes, and write tiled LZW-compressed TIFFs."
        )
    )
    parser.add_argument("root", type=Path, help="Root folder to scan recursively.")
    parser.add_argument(
        "--target-folder",
        type=Path,
        default=None,
        help=(
            "Optional specific folder to process instead of scanning the whole root. "
            "Can be absolute or relative to root."
        ),
    )
    parser.add_argument(
        "--min-component-size",
        type=int,
        default=DEFAULT_MIN_COMPONENT_SIZE,
        help="Remove connected components smaller than this many pixels. Default: 1.",
    )
    parser.add_argument(
        "--fill-holes",
        action="store_true",
        help="Fill all enclosed 2D holes after connected-component filtering.",
    )
    parser.add_argument(
        "--max-hole-area",
        type=int,
        default=0,
        help=(
            "Fill only enclosed holes up to this many pixels. "
            "Set to 0 to disable selective hole filling."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes to use. Defaults to min(CPU count, number of files, 8).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output TIFF if present.",
    )
    parser.add_argument(
        "--version-id",
        type=parse_version_id,
        default=None,
        help=(
            "Optional label version selector. Use 'base' for unversioned files or "
            "'vN' such as 'v2' to process only that version."
        ),
    )
    return parser.parse_args(argv)


def parse_target_image(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None

    match = TARGET_IMAGE_RE.match(path.name)
    if match is None:
        return None

    version_num_raw = match.group("version_num")
    return {
        "prefix": match.group("prefix"),
        "label_kind": match.group("label_kind").lower(),
        "version_num": 1 if version_num_raw is None else int(version_num_raw),
        "extension": match.group("extension").lower(),
    }


def is_target_image(path: Path, *, version_id: int | None = None) -> bool:
    parsed = parse_target_image(path)
    if parsed is None:
        return False
    if version_id is None:
        return True
    return int(parsed["version_num"]) == int(version_id)


def find_target_images(root: Path, *, version_id: int | None = None) -> List[Path]:
    matches: List[Path] = []
    for current_root, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            dirname
            for dirname in dirnames
            if dirname not in SKIP_DIR_NAMES and not dirname.lower().endswith(".zarr")
        )
        per_stem: Dict[str, Path] = {}
        for filename in sorted(filenames):
            candidate = Path(current_root) / filename
            parsed = parse_target_image(candidate)
            if parsed is None:
                continue
            if version_id is not None and int(parsed["version_num"]) != int(version_id):
                continue

            stem_key = (
                f"{str(parsed['prefix']).lower()}::{str(parsed['label_kind']).lower()}"
                f"::v{int(parsed['version_num'])}"
            )
            existing = per_stem.get(stem_key)
            if existing is None:
                per_stem[stem_key] = candidate
                continue

            existing_rank = SUFFIX_PRIORITY.get(existing.suffix.lower(), 99)
            candidate_rank = SUFFIX_PRIORITY.get(candidate.suffix.lower(), 99)
            if candidate_rank < existing_rank:
                per_stem[stem_key] = candidate
        matches.extend(per_stem[key] for key in sorted(per_stem))
    return matches


def load_image(path: Path) -> np.ndarray:
    return images.read(path, page=0)


def normalize_mask_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    image = np.squeeze(image)

    if image.ndim == 0:
        raise ValueError("Expected an image with at least one dimension")

    if image.ndim == 3:
        channels = image.shape[-1]
        if channels in {2, 4}:
            image = image[..., :-1]
        image = np.max(image, axis=-1)
    elif image.ndim > 3:
        raise ValueError(f"Expected a 2D or channel-last image, got shape={tuple(image.shape)}")

    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image after normalization, got shape={tuple(image.shape)}")

    binary = image != 0
    return np.ascontiguousarray(binary.astype(np.uint8) * 255)


def remove_small_components(mask_u8: np.ndarray, min_component_size: int) -> np.ndarray:
    if min_component_size <= 1:
        return np.ascontiguousarray(mask_u8)

    # One thread: this runs in process-pool workers.
    labels, count = label_components(mask_u8, connectivity=8, threads=1)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    keep = areas >= int(min_component_size)
    keep[0] = False
    filtered = keep[labels]
    return np.ascontiguousarray(filtered.astype(np.uint8) * 255)


def fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    # One thread: this runs in process-pool workers.
    filled = fill_mask_holes(mask_u8, threads=1)
    return np.ascontiguousarray(filled.astype(np.uint8) * 255)


def fill_small_holes(mask_u8: np.ndarray, max_hole_area: int) -> np.ndarray:
    if max_hole_area <= 0:
        return np.ascontiguousarray(mask_u8)

    background = mask_u8 == 0
    labels, count = label_components(background, connectivity=8, threads=1)
    num_labels = count + 1
    areas = np.bincount(labels.ravel(), minlength=num_labels)
    if num_labels <= 1:
        return np.ascontiguousarray(mask_u8)

    border_labels = np.unique(
        np.concatenate(
            [
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1],
            ]
        )
    )
    touches_border = np.zeros(num_labels, dtype=bool)
    touches_border[border_labels] = True

    fill = np.zeros(num_labels, dtype=bool)
    candidate_labels = np.arange(1, num_labels)
    candidate_areas = areas[1:]
    fill[candidate_labels] = (~touches_border[candidate_labels]) & (candidate_areas <= int(max_hole_area))

    filled = (mask_u8 != 0) | fill[labels]
    return np.ascontiguousarray(filled.astype(np.uint8) * 255)


def clean_mask_image(
    image: np.ndarray,
    *,
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
) -> np.ndarray:
    cleaned = normalize_mask_image(image)
    cleaned = remove_small_components(cleaned, min_component_size=min_component_size)
    if max_hole_area > 0:
        cleaned = fill_small_holes(cleaned, max_hole_area=max_hole_area)
    elif do_fill_holes:
        cleaned = fill_holes(cleaned)
    return cleaned


def output_path_for_input(input_path: Path) -> Path:
    suffix = input_path.suffix.lower()
    if suffix == ".png":
        return input_path.with_suffix(".tif")
    if suffix in {".tif", ".tiff"}:
        return input_path
    raise ValueError(f"Unsupported input suffix for {input_path}")


def backup_path_for_input(root: Path, input_path: Path) -> Path:
    relative_path = input_path.relative_to(root)
    return root.parent / "label_backup" / relative_path


def write_tiff(output_path: Path, image: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images.write_tiff(output_path, image, compression="lzw", tile=DEFAULT_TILE_SHAPE)


def process_one(
    root: Path,
    input_path: Path,
    *,
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
    overwrite: bool,
) -> Dict[str, str]:
    output_path = output_path_for_input(input_path)
    backup_path = backup_path_for_input(root, input_path)
    output_conflict = output_path != input_path and output_path.exists()

    if not overwrite:
        if backup_path.exists() and (output_conflict or output_path == input_path):
            return {
                "status": "skipped",
                "input": str(input_path),
                "output": str(output_path),
                "backup": str(backup_path),
            }
        if backup_path.exists() or output_conflict:
            raise FileExistsError(
                "Refusing to continue with partial prior output: "
                f"backup_exists={backup_path.exists()} output_exists={output_conflict} "
                f"for input {input_path}"
            )

    image = load_image(input_path)
    cleaned = clean_mask_image(
        image,
        min_component_size=min_component_size,
        do_fill_holes=do_fill_holes,
        max_hole_area=max_hole_area,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staged_output = create_staged_output(output_path)
    try:
        write_tiff(staged_output, cleaned)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and backup_path.exists():
            backup_path.unlink()
        shutil.move(str(input_path), str(backup_path))
        publish_staged_output(staged_output, output_path)
    finally:
        discard_staged_output(staged_output)
    return {
        "status": "written",
        "input": str(input_path),
        "output": str(output_path),
        "backup": str(backup_path),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomically(path: Path, value: dict) -> None:
    staged = create_staged_output(path)
    try:
        staged.write_text(json.dumps(value, indent=2))
        publish_staged_output(staged, path)
    finally:
        discard_staged_output(staged)


def _vc3d_paths(label_set: Vc3dLabelSet) -> tuple[Path, Path]:
    version_suffix = f"_v{label_set.version}" if label_set.version > 1 else ""
    sidecar = label_set.directory / f"{label_set.prefix}_inklabels{version_suffix}.json"
    return sidecar, sidecar.with_name(sidecar.name + ".saving")


# VC3D replaces a save's files in this order, ink last.
_REPLACE_ORDER = ("validation_mask", "supervision_mask", "inklabels")


def process_vc3d_set(
    root: Path,
    label_set: Vc3dLabelSet,
    input_paths: Sequence[Path],
    *,
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
    overwrite: bool,
) -> List[Dict[str, str]]:
    """Clean masks of one VC3D save the way a VC3D save replaces them.

    Under VC3D's store lock (so VC3D cannot save these labels meanwhile, and
    cleanup refuses while VC3D has them open), the save is read again and
    must still be the one planned. The cleaned masks go to temp files named
    as VC3D names its own, then, as in a VC3D save:

    1. a .json.saving record names the new sidecar, each replaced file's
       hash and its temp file;
    2. each replaced file is copied to its .tif.prev (VC3D's previous
       generation) and to label_backup, and the temp file is renamed over
       it, ink last; a file that no longer has the hash read is not
       replaced, and the cleanup is undone;
    3. the sidecar is written atomically with the new hashes and a "curated"
       entry naming the generation they came from;
    4. the record is removed.

    A failure puts every replaced file back from its .prev. If the process
    stops in between, the record and the .prev copies are what VC3D's
    repair of an interrupted save needs to finish or undo it, and readers
    refuse the store until then.
    """
    sidecar, saving = _vc3d_paths(label_set)
    with vc3d_store_lock(label_set.directory, label_set.prefix):
        # Under the lock: the save must still be the one planned.
        first = next(iter(label_set.members.values())).path
        current = read_vc3d_label_set(first)
        if current is None or current.generation != label_set.generation:
            raise ValueError(
                f"{label_set.directory}: VC3D saved new {label_set.prefix} labels "
                f"after cleanup read them; nothing was changed, run again"
            )
        by_path = {member.path.resolve(): kind for kind, member in label_set.members.items()}
        results: List[Dict[str, str]] = []
        todo: Dict[str, tuple[Path, Path]] = {}
        for input_path in input_paths:
            kind = by_path[input_path.resolve()]
            member = label_set.members[kind]
            backup_path = backup_path_for_input(root, input_path)
            if not overwrite and backup_path.exists():
                results.append(
                    {
                        "status": "skipped",
                        "input": str(input_path),
                        "output": str(input_path),
                        "backup": str(backup_path),
                    }
                )
                continue
            if _file_sha256(input_path) != member.sha256:
                raise ValueError(
                    f"{input_path} is not the file its VC3D save names; open the labels "
                    f"in VC3D and save them before cleaning"
                )
            todo[kind] = (input_path, backup_path)
        if not todo:
            return results

        temps: Dict[str, tuple[Path, str]] = {}
        replaced: List[str] = []
        record_written = False
        try:
            for kind, (input_path, _) in todo.items():
                cleaned = clean_mask_image(
                    load_image(input_path),
                    min_component_size=min_component_size,
                    do_fill_holes=do_fill_holes,
                    max_hole_area=max_hole_area,
                )
                temp = input_path.with_name(f"{input_path.name}.tmp-clean-{os.getpid()}.tif")
                temps[kind] = (temp, "")
                write_tiff(temp, cleaned)
                temps[kind] = (temp, _file_sha256(temp))

            updated = copy.deepcopy(read_vc3d_manifest(sidecar))
            replaces: Dict[str, Dict[str, str]] = {}
            for kind, (input_path, _) in todo.items():
                updated["files"][kind] = {"name": input_path.name, "sha256": temps[kind][1]}
                replaces[kind] = {
                    "sha256": label_set.members[kind].sha256,
                    "temp": temps[kind][0].name,
                }
            updated["curated"] = {
                "by": "vesuvius clean_labels",
                "from_generation": label_set.generation,
                "kinds": sorted(todo),
                "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            _write_json_atomically(
                saving,
                {"schema": "vc3d.ink_labels.saving/1", "sidecar": updated, "replaces": replaces},
            )
            record_written = True
            for kind in _REPLACE_ORDER:
                if kind not in todo:
                    continue
                input_path, backup_path = todo[kind]
                if _file_sha256(input_path) != label_set.members[kind].sha256:
                    raise ValueError(
                        f"{input_path} changed during cleanup; it was kept and the "
                        f"cleanup was undone"
                    )
                prev = input_path.with_name(input_path.name + ".prev")
                prev_temp = input_path.with_name(f"{input_path.name}.tmp-prev-{os.getpid()}")
                shutil.copy2(input_path, prev_temp)
                os.replace(prev_temp, prev)
                backup_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(input_path, backup_path)
                os.replace(temps[kind][0], input_path)
                replaced.append(kind)
            _write_json_atomically(sidecar, updated)
            saving.unlink()
        except BaseException:
            for kind in reversed(replaced):
                input_path, _ = todo[kind]
                prev = input_path.with_name(input_path.name + ".prev")
                try:
                    os.replace(prev, input_path)
                except OSError:
                    # The record stays: VC3D's repair, or a later run, settles it.
                    raise
            if record_written:
                saving.unlink(missing_ok=True)
            raise
        finally:
            for temp, _ in temps.values():
                temp.unlink(missing_ok=True)
            for kind, (input_path, _) in todo.items():
                input_path.with_name(f"{input_path.name}.tmp-prev-{os.getpid()}").unlink(
                    missing_ok=True
                )
    for kind, (input_path, backup_path) in todo.items():
        results.append(
            {
                "status": "written",
                "input": str(input_path),
                "output": str(input_path),
                "backup": str(backup_path),
            }
        )
    return results


def _process_set_worker(
    root: str,
    label_set: Vc3dLabelSet,
    input_paths: List[str],
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
    overwrite: bool,
) -> List[Dict[str, str]]:
    return process_vc3d_set(
        Path(root),
        label_set,
        [Path(path) for path in input_paths],
        min_component_size=min_component_size,
        do_fill_holes=do_fill_holes,
        max_hole_area=max_hole_area,
        overwrite=overwrite,
    )


def _plan(
    image_paths: Sequence[Path], errors: List[Dict[str, str]], results: List[Dict[str, str]]
) -> tuple[List[Path], List[tuple[Vc3dLabelSet, List[Path]]]]:
    """Split inputs into single images and the masks of each VC3D save.

    Membership goes by the file written as well as the file read: an image
    whose cleaned output is a mask a VC3D save's manifest names (the scan
    prefers seg_inklabels.png over the seg_inklabels.tif beside it) is
    cleaned as that mask, from the TIFF the manifest names, with the rest
    of its save, so the manifest is updated once and stays true. The other
    image is then left as it is. Other images, including a label image
    beside a save that its manifest does not name, are cleaned on their own.
    """
    singles: List[Path] = []
    groups: Dict[tuple[Path, str, int], tuple[Vc3dLabelSet, List[Path]]] = {}
    for image_path in image_paths:
        try:
            label_set = read_vc3d_label_set(image_path)
            if label_set is None and output_path_for_input(image_path) != image_path:
                label_set = read_vc3d_label_set(output_path_for_input(image_path))
        except ValueError as exc:
            errors.append({"input": str(image_path), "error": str(exc)})
            continue
        destination = output_path_for_input(image_path).resolve()
        member_path = None
        if label_set is not None:
            for member in label_set.members.values():
                if member.in_manifest and member.path.resolve() in (
                    image_path.resolve(),
                    destination,
                ):
                    member_path = member.path
                    break
        if member_path is None:
            singles.append(image_path)
            continue
        if member_path.resolve() != image_path.resolve():
            results.append(
                {
                    "status": "skipped",
                    "input": str(image_path),
                    "output": str(member_path),
                    "reason": f"{member_path.name} is the mask its VC3D save names; it is cleaned instead",
                }
            )
        key = (label_set.directory.resolve(), label_set.prefix.lower(), label_set.version)
        paths = groups.setdefault(key, (label_set, []))[1]
        if member_path not in paths:
            paths.append(member_path)
    return singles, list(groups.values())


def _process_worker(
    root: str,
    input_path: str,
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
    overwrite: bool,
) -> Dict[str, str]:
    return process_one(
        Path(root),
        Path(input_path),
        min_component_size=min_component_size,
        do_fill_holes=do_fill_holes,
        max_hole_area=max_hole_area,
        overwrite=overwrite,
    )


def run_processing(
    root: Path,
    image_paths: Sequence[Path],
    *,
    workers: int,
    min_component_size: int,
    do_fill_holes: bool,
    max_hole_area: int,
    overwrite: bool,
) -> Dict[str, List[Dict[str, str]]]:
    results: List[Dict[str, str]] = []
    errors: List[Dict[str, str]] = []
    singles, groups = _plan(image_paths, errors, results)
    options = dict(
        min_component_size=min_component_size,
        do_fill_holes=do_fill_holes,
        max_hole_area=max_hole_area,
        overwrite=overwrite,
    )

    if workers <= 1:
        for label_set, paths in groups:
            try:
                results.extend(process_vc3d_set(root, label_set, paths, **options))
            except Exception as exc:
                for path in paths:
                    errors.append({"input": str(path), "error": str(exc)})
        iterator = tqdm(singles, total=len(singles), desc="Cleaning", unit="file")
        for image_path in iterator:
            try:
                results.append(process_one(root, image_path, **options))
            except Exception as exc:
                errors.append({"input": str(image_path), "error": str(exc)})
        return {"results": results, "errors": errors}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                _process_worker,
                str(root),
                str(image_path),
                min_component_size,
                do_fill_holes,
                max_hole_area,
                overwrite,
            ): [image_path]
            for image_path in singles
        }
        for label_set, paths in groups:
            future_map[
                executor.submit(
                    _process_set_worker,
                    str(root),
                    label_set,
                    [str(path) for path in paths],
                    min_component_size,
                    do_fill_holes,
                    max_hole_area,
                    overwrite,
                )
            ] = paths
        for future in tqdm(
            concurrent.futures.as_completed(future_map),
            total=len(future_map),
            desc="Cleaning",
            unit="file",
        ):
            paths = future_map[future]
            try:
                outcome = future.result()
            except Exception as exc:
                for path in paths:
                    errors.append({"input": str(path), "error": str(exc)})
                continue
            if isinstance(outcome, list):
                results.extend(outcome)
            else:
                results.append(outcome)
    return {"results": results, "errors": errors}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root}")
    if args.min_component_size < 1:
        raise ValueError("--min-component-size must be at least 1")
    if args.max_hole_area < 0:
        raise ValueError("--max-hole-area must be at least 0")

    scan_root = root
    if args.target_folder is not None:
        candidate = args.target_folder.expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        scan_root = candidate.resolve()
        if not scan_root.exists():
            raise FileNotFoundError(f"Target folder does not exist: {scan_root}")
        if not scan_root.is_dir():
            raise NotADirectoryError(f"Target folder is not a directory: {scan_root}")
        try:
            scan_root.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Target folder must be inside the root folder: root={root} target={scan_root}"
            ) from exc

    image_paths = find_target_images(scan_root, version_id=args.version_id)
    if not image_paths:
        print(f"No matching images found under {scan_root}")
        return 0

    max_workers = args.workers
    if max_workers is None:
        max_workers = min(len(image_paths), os.cpu_count() or 1, 8)
    if max_workers < 1:
        raise ValueError("--workers must be at least 1")

    outcome = run_processing(
        root,
        image_paths,
        workers=max_workers,
        min_component_size=args.min_component_size,
        do_fill_holes=args.fill_holes,
        max_hole_area=args.max_hole_area,
        overwrite=args.overwrite,
    )
    results = outcome["results"]
    errors = outcome["errors"]
    written = sum(1 for result in results if result["status"] == "written")
    skipped = sum(1 for result in results if result["status"] == "skipped")

    print(
        f"Processed {len(image_paths)} image(s): "
        f"{written} written, {skipped} skipped, {len(errors)} failed."
    )
    if errors:
        for error in errors:
            print(f"ERROR {error['input']}: {error['error']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
