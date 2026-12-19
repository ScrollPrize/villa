"""Convert flat label images into multiscale ZYX OME-Zarr label volumes."""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import hashlib
import logging
from multiprocessing.process import BaseProcess
import os
from pathlib import Path
import shutil
from typing import Iterable, Literal, Sequence

import numpy as np
from vc_reader import images
from tqdm.auto import tqdm
from vc_reader.reader import ZarrWriter, create_group, ome_multiscales, write_pyramid_level

from vesuvius.ink_detection.data.segment import (
    VC3D_GENERATION_ATTR,
    VC3D_KINDS_ATTR,
    Vc3dLabelMember,
    Vc3dLabelSet,
    parse_label_asset_path,
    parse_label_image_path,
    vc3d_output_name,
    vc3d_store_marker,
    read_vc3d_label_set,
    recorded_vc3d_generation,
    recorded_vc3d_label_kinds,
)
from vesuvius.ink_detection.label_zarr import (
    ARRAY_DIMENSIONS,
    CHUNK_SHAPE,
    DEFAULT_LEVELS,
    LABEL_CODEC,
    LABEL_SLICE as DEFAULT_LABEL_SLICE,
    VOLUME_DEPTH as DEFAULT_DEPTH,
    pyramid_shapes,
)
from vesuvius.utils.cli import HyphenUnderscoreParser

LOGGER = logging.getLogger(__name__)


STREAM_BLOCK_SIZE = 1024
STREAM_DECODED_BYTES = 1 << 30
SKIP_DIR_NAMES = {".git", "__pycache__"}


def parse_target_image(path: Path) -> dict[str, object] | None:
    """Parse a supported label image name, preserving its source spelling."""
    if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff", ".png"}:
        return None

    parser_suffix = ".tif" if path.suffix.lower() == ".png" else path.suffix.lower()
    normalized = path.with_name(path.stem.lower() + parser_suffix)
    parsed = parse_label_asset_path(normalized)
    if parsed is None:
        return None
    unversioned_stem = f"{parsed['prefix']}_{parsed['label_kind']}"
    version_num = (
        None
        if normalized.stem == unversioned_stem
        else int(parsed["version_num"])
    )
    prefix_length = len(str(parsed["prefix"]))
    return {
        "prefix": path.stem[:prefix_length],
        "label_kind": parsed["label_kind"],
        "version_num": version_num,
        "extension": path.suffix,
    }


def is_target_image(path: Path) -> bool:
    """Return whether a file is a supported flat label image."""
    return parse_target_image(path) is not None


def is_composite_image(path: Path) -> bool:
    """Return whether a TIFF is the folder's max/composite context image."""
    if not path.is_file():
        return False
    stem = path.stem.lower()
    return (
        path.suffix.lower() in {".tif", ".tiff"}
        and any(token in stem for token in ("max", "composite"))
        and stem.startswith(path.parent.name.lower())
    )


def find_target_images(root: Path) -> list[Path]:
    """Find labels and one context composite per labeled directory in stable order."""
    matches: list[Path] = []
    for current_root, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            dirname
            for dirname in dirnames
            if dirname not in SKIP_DIR_NAMES
            and not dirname.lower().endswith(".zarr")
        )
        current_dir = Path(current_root)
        target_images: list[Path] = []
        composite_candidates: list[Path] = []
        for filename in sorted(filenames):
            candidate = current_dir / filename
            if is_target_image(candidate):
                target_images.append(candidate)
            elif is_composite_image(candidate):
                composite_candidates.append(candidate)
        matches.extend(target_images)
        if target_images and composite_candidates:
            matches.append(composite_candidates[0])
    return matches


def _normalize_to_2d(image: np.ndarray, source_path: Path) -> np.ndarray:
    image = np.squeeze(np.asarray(image))
    if image.ndim == 3:
        image = image[..., 0]
    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D image at {source_path}, but got shape={tuple(image.shape)}"
        )
    return np.ascontiguousarray(image)


def _normalized_2d_shape(
    shape: Sequence[int], source_path: Path
) -> tuple[int, int]:
    squeezed = tuple(dimension for dimension in shape if dimension != 1)
    if len(squeezed) == 3:
        squeezed = squeezed[:-1]
    if len(squeezed) != 2:
        raise ValueError(
            f"Expected a 2D image at {source_path}, but got shape={tuple(shape)}"
        )
    return int(squeezed[0]), int(squeezed[1])


def _image_page_count(reader) -> int:
    """Number of pages in the file's first series."""
    return int(reader.shape[0]) if reader.axes[0] == "z" else 1


def _warn_extra_pages(path: Path, page_count: int) -> None:
    """Say so when only the first page of a multi-page TIFF is converted."""
    if page_count > 1:
        ignored = "page 2 is" if page_count == 2 else f"pages 2-{page_count} are"
        LOGGER.warning(
            "%s has %d pages; converting page 1 only (%s ignored). "
            "Export a single-page image if that is not what you meant.",
            path,
            page_count,
            ignored,
        )


def load_image(path: Path) -> np.ndarray:
    """Read a TIFF or PNG as one contiguous two-dimensional array.

    A multi-page TIFF is read as its first page (#1738).
    """
    with images.open(path) as reader:
        _warn_extra_pages(path, _image_page_count(reader))
    return _normalize_to_2d(images.read(path, page=0), path)


def _embed_label_volume(
    image_2d: np.ndarray,
    *,
    depth: int = DEFAULT_DEPTH,
    label_slice: int = DEFAULT_LABEL_SLICE,
) -> np.ndarray:
    if not 0 <= label_slice < depth:
        raise ValueError(f"label_slice must be within [0, {depth}), got {label_slice}")
    volume_ZYX = np.zeros(
        (depth, image_2d.shape[0], image_2d.shape[1]), dtype=image_2d.dtype
    )
    volume_ZYX[label_slice] = image_2d
    return volume_ZYX


def _create_ome_zarr_datasets(
    output_path: Path,
    *,
    image_shape: tuple[int, int],
    dtype: np.dtype,
    levels: int,
    reduction: str,
    overwrite: bool = False,
    name: str | None = None,
    extra_attrs: dict[str, object] | None = None,
) -> list[ZarrWriter]:
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output_path}")
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()
    shapes = pyramid_shapes(image_shape, levels)
    multiscales = ome_multiscales(
        name=name or output_path.stem,
        levels=levels - 1,
        factors=(1, 2, 2),
        reduction=reduction,
    )
    group = create_group(
        output_path,
        attrs={"multiscales": [multiscales], **(extra_attrs or {})},
        overwrite=True,
        auth=None,
    )
    datasets = []
    # Keep fixed chunks even for levels smaller than CHUNK_SHAPE.
    for level, shape in enumerate(shapes):
        array = group.create_array(
            str(level),
            shape=shape,
            chunks=CHUNK_SHAPE,
            dtype=np.dtype(dtype),
            fill_value=0,
            separator="/",
            overwrite=True,
            skip_empty=True,
            **LABEL_CODEC,
        )
        array.attrs["_ARRAY_DIMENSIONS"] = ARRAY_DIMENSIONS
        datasets.append(array)
    return datasets


def write_label_pyramid(
    image_2d: np.ndarray,
    output_path: Path,
    *,
    levels: int = DEFAULT_LEVELS,
    downsample_mode: Literal["nearest", "mean"] = "nearest",
    overwrite: bool = False,
    chunk_workers: int = 1,
    name: str | None = None,
    extra_attrs: dict[str, object] | None = None,
) -> None:
    """Embed a label at Z=32 and write it with XY pyramid levels, without Z pooling."""
    if levels < 1:
        raise ValueError("levels must be at least 1")
    level_zero = _embed_label_volume(image_2d)
    datasets = _create_ome_zarr_datasets(
        output_path,
        image_shape=tuple(int(value) for value in level_zero.shape[1:]),
        dtype=level_zero.dtype,
        levels=levels,
        reduction=downsample_mode,
        overwrite=overwrite,
        name=name,
        extra_attrs=extra_attrs,
    )
    datasets[0][...] = level_zero
    _write_levels_above_zero(output_path, levels, downsample_mode, chunk_workers)


def _write_levels_above_zero(
    output_path: Path, levels: int, downsample_mode: str, chunk_workers: int
) -> None:
    for level in range(1, levels):
        write_pyramid_level(
            output_path, level, factors=(1, 2, 2), reduction=downsample_mode, threads=chunk_workers
        )


def _get_streamable_tiff_metadata(
    path: Path,
) -> tuple[tuple[int, int], np.dtype] | None:
    """Shape and dtype of a TIFF, which is converted without loading the whole image."""
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    with images.open(path) as reader:
        pages = _image_page_count(reader)
        _warn_extra_pages(path, pages)
        shape = reader.shape[1:] if reader.axes[0] == "z" else reader.shape
        return _normalized_2d_shape(shape, path), np.dtype(reader.dtype)


def _write_streamed_tiff_level_zero(input_path: Path, dataset: ZarrWriter) -> None:
    """Copy a TIFF's first page into ``dataset`` block by block."""
    # Retained strips and tiles keep a block's neighbours from decoding one twice.
    with images.open(input_path, decoded_cache_bytes=STREAM_DECODED_BYTES) as reader:
        stack = reader.axes[0] == "z"
        height, width = _normalized_2d_shape(reader.shape[1:] if stack else reader.shape, input_path)
        channels = reader.axes[-1] == "c"
        for by in range(0, height, STREAM_BLOCK_SIZE):
            for bx in range(0, width, STREAM_BLOCK_SIZE):
                window = (*((0,) if stack else ()), slice(by, by + STREAM_BLOCK_SIZE), slice(bx, bx + STREAM_BLOCK_SIZE), *((0,) if channels else ()))
                block_YX = reader[window]
                dataset[
                    DEFAULT_LABEL_SLICE,
                    by : by + block_YX.shape[0],
                    bx : bx + block_YX.shape[1],
                ] = block_YX


def _staging_path(output_path: Path) -> Path:
    """Where a VC3D label Zarr is written before it is published."""
    return output_path.with_name(f".{output_path.name}.converting-{os.getpid()}")


def _snapshot_path(input_path: Path, output_path: Path) -> Path:
    """Where a VC3D label TIFF is copied to be checked and decoded."""
    return output_path.with_name(
        f".{input_path.name}.snapshot-{os.getpid()}{input_path.suffix}"
    )


def _remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _copy_and_hash(source: Path, destination: Path) -> str:
    """Copy source to destination and return the SHA-256 of the bytes copied."""
    digest = hashlib.sha256()
    with source.open("rb") as reader, destination.open("wb") as writer:
        for block in iter(lambda: reader.read(1 << 20), b""):
            digest.update(block)
            writer.write(block)
    return digest.hexdigest()


def _publish_staged_set(pairs: list[tuple[Path, Path]]) -> None:
    """Install each staged Zarr at its output, all of them or none.

    The outputs in place are moved aside first and put back if any step
    fails, so a failure leaves the previous conversion as it was. A reader
    between two renames sees Zarrs from two saves, which label discovery
    refuses rather than pairs.
    """
    moved: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for _, output_path in pairs:
            if output_path.exists():
                previous = output_path.with_name(
                    f".{output_path.name}.previous-{os.getpid()}"
                )
                _remove_tree(previous)
                os.replace(output_path, previous)
                moved.append((previous, output_path))
        for staged, output_path in pairs:
            os.replace(staged, output_path)
            installed.append(output_path)
    except BaseException:
        for output_path in installed:
            _remove_tree(output_path)
        for previous, output_path in moved:
            os.replace(previous, output_path)
        raise
    for previous, _ in moved:
        _remove_tree(previous)


def _vc3d_output_problem(output_path: Path, label_set: Vc3dLabelSet) -> str | None:
    """Explain why output_path is not this VC3D save's Zarr, or return None."""
    if not output_path.exists():
        return (
            f"{output_path} is missing, but the VC3D save of these labels has that "
            f"mask; convert the labels again"
        )
    if (
        recorded_vc3d_generation(output_path) == label_set.generation
        and recorded_vc3d_label_kinds(output_path) == label_set.kinds
    ):
        return None
    return (
        f"{output_path} was not converted from the current VC3D save of these "
        f"labels; convert again with --overwrite so the masks come from one save"
    )


@dataclass(frozen=True)
class PlainLabelSet:
    """Label images of one segment version with no VC3D save: converted as found.

    The run decides up front that a set is plain. Its Zarrs are staged and
    published together, and only if the folder is still not a VC3D store
    then; a first VC3D save made during the run fails the set instead.
    """

    directory: Path
    prefix: str
    version: int
    paths: tuple[Path, ...]


def _vc3d_output_path(label_set: Vc3dLabelSet, input_path: Path) -> Path:
    """Where a mask of a VC3D save is converted to: the name trainer discovery
    selects, with the save's prefix and the kind spelled as discovery spells it,
    whatever the case of the image's own name."""
    parsed = parse_target_image(input_path)
    kind = str(parsed["label_kind"]) if parsed else ""
    return label_set.directory / vc3d_output_name(label_set.prefix, kind, label_set.version)


def _output_path_for(image_path: Path, label_set: "Vc3dLabelSet | PlainLabelSet | None") -> Path:
    if isinstance(label_set, Vc3dLabelSet):
        return _vc3d_output_path(label_set, image_path)
    return image_path.with_suffix(".zarr")


def _set_member(label_set: Vc3dLabelSet, input_path: Path) -> Vc3dLabelMember:
    parsed = parse_target_image(input_path)
    member = label_set.members.get(str(parsed["label_kind"])) if parsed else None
    if member is None or member.path.resolve() != input_path.resolve():
        raise ValueError(
            f"{input_path} is not a mask of the VC3D save of these labels "
            f"({label_set.directory / (label_set.prefix + '_inklabels.json')}); "
            f"save the labels in VC3D again, or move the file aside"
        )
    return member


def _convert_to(
    source_path: Path,
    target_path: Path,
    *,
    name: str,
    downsample_mode: Literal["nearest", "mean"],
    levels: int,
    overwrite: bool,
    chunk_workers: int,
    extra_attrs: dict[str, object] | None,
) -> bool:
    """Write source_path's image as a label Zarr; return whether it streamed."""
    streamable_metadata = _get_streamable_tiff_metadata(source_path)
    if streamable_metadata is not None:
        image_shape, dtype = streamable_metadata
        datasets = _create_ome_zarr_datasets(
            target_path,
            image_shape=image_shape,
            dtype=dtype,
            levels=levels,
            reduction=downsample_mode,
            overwrite=overwrite,
            name=name,
            extra_attrs=extra_attrs,
        )
        _write_streamed_tiff_level_zero(source_path, datasets[0])
        _write_levels_above_zero(target_path, levels, downsample_mode, chunk_workers)
        return True
    write_label_pyramid(
        load_image(source_path),
        target_path,
        levels=levels,
        downsample_mode=downsample_mode,
        overwrite=overwrite,
        chunk_workers=chunk_workers,
        name=name,
        extra_attrs=extra_attrs,
    )
    return False


def convert_image(
    input_path: Path,
    *,
    levels: int = DEFAULT_LEVELS,
    overwrite: bool = False,
    chunk_workers: int = 1,
    label_set: Vc3dLabelSet | PlainLabelSet | None = None,
    stage_only: bool = False,
) -> dict[str, str]:
    """Convert one label or context image, skipping an existing output by default.

    label_set is what the run decided the image belongs to: a VC3D save, a
    plain set (no VC3D save; nothing is read to decide again), or None to
    decide here for one image.

    A label TIFF of a VC3D save (label_set, read here when not given) is
    copied aside, and the copy is decoded only if its SHA-256 is the one the
    save's manifest names, so the Zarr holds exactly that save's mask. The
    Zarr is written to a staging path and records the save's generation and
    kinds. With ``stage_only`` the staging Zarr is left for the caller to
    publish together with the rest of its set.
    """
    output_path = input_path.with_suffix(".zarr")
    downsample_mode: Literal["nearest", "mean"] = (
        "mean" if is_composite_image(input_path) else "nearest"
    )
    if label_set is None:
        label_set = read_vc3d_label_set(input_path)
    if isinstance(label_set, PlainLabelSet):
        if not overwrite and output_path.exists():
            return {"status": "skipped", "input": str(input_path), "output": str(output_path)}
        staged = _staging_path(output_path)
        _remove_tree(staged)
        try:
            streamed = _convert_to(
                input_path,
                staged,
                name=output_path.stem,
                downsample_mode=downsample_mode,
                levels=levels,
                overwrite=True,
                chunk_workers=chunk_workers,
                extra_attrs=None,
            )
            if not stage_only:
                _publish_staged_set([(staged, output_path)])
        except BaseException:
            _remove_tree(staged)
            raise
        result = {
            "status": "staged" if stage_only else "written",
            "input": str(input_path),
            "output": str(output_path),
            "downsample_mode": downsample_mode,
            "streamed_tiled_tiff": str(streamed).lower(),
        }
        if stage_only:
            result["staged"] = str(staged)
        return result
    if label_set is None:
        if not overwrite and output_path.exists():
            return {"status": "skipped", "input": str(input_path), "output": str(output_path)}
        streamed = _convert_to(
            input_path,
            output_path,
            name=output_path.stem,
            downsample_mode=downsample_mode,
            levels=levels,
            overwrite=overwrite,
            chunk_workers=chunk_workers,
            extra_attrs=None,
        )
        return {
            "status": "written",
            "input": str(input_path),
            "output": str(output_path),
            "downsample_mode": downsample_mode,
            "streamed_tiled_tiff": str(streamed).lower(),
        }

    member = _set_member(label_set, input_path)
    output_path = _vc3d_output_path(label_set, input_path)
    if not overwrite and output_path.exists():
        # An existing Zarr is kept only when it is this save's conversion;
        # keeping an older one would pair masks of two saves.
        stale = _vc3d_output_problem(output_path, label_set)
        if stale is not None:
            raise ValueError(stale)
        return {"status": "skipped", "input": str(input_path), "output": str(output_path)}

    staged = _staging_path(output_path)
    snapshot = _snapshot_path(input_path, output_path)
    _remove_tree(staged)
    _remove_tree(snapshot)
    try:
        if _copy_and_hash(input_path, snapshot) != member.sha256:
            raise ValueError(
                f"{input_path} is not the file its VC3D save names: VC3D saved new "
                f"labels after this conversion read the save; nothing was "
                f"published, convert again"
            )
        streamed = _convert_to(
            snapshot,
            staged,
            name=output_path.stem,
            downsample_mode=downsample_mode,
            levels=levels,
            overwrite=True,
            chunk_workers=chunk_workers,
            extra_attrs={
                VC3D_GENERATION_ATTR: label_set.generation,
                VC3D_KINDS_ATTR: label_set.kinds,
            },
        )
        if not stage_only:
            _publish_staged_set([(staged, output_path)])
    except BaseException:
        _remove_tree(staged)
        raise
    finally:
        _remove_tree(snapshot)
    result = {
        "status": "written",
        "input": str(input_path),
        "output": str(output_path),
        "downsample_mode": downsample_mode,
        "streamed_tiled_tiff": str(streamed).lower(),
    }
    if stage_only:
        result["status"] = "staged"
        result["staged"] = str(staged)
        result["generation"] = label_set.generation
    return result


def _convert_image_worker(
    input_path: str,
    levels: int,
    overwrite: bool,
    chunk_workers: int,
    label_set: Vc3dLabelSet | PlainLabelSet | None = None,
) -> dict[str, str]:
    return convert_image(
        Path(input_path),
        levels=levels,
        overwrite=overwrite,
        chunk_workers=chunk_workers,
        label_set=label_set,
        stage_only=label_set is not None,
    )


class _DiscardedBlocks:
    """Takes the blocks a streamed TIFF decodes and keeps none of them."""

    def __setitem__(self, key, value) -> None:
        pass


def _decode_problem(input_path: Path) -> str | None:
    """Why input_path cannot be converted, or None. Nothing is written.

    The image is read as its conversion reads it (block by block for a
    streamable TIFF, whole otherwise, with the same page and shape checks),
    so a check takes no disk and no more memory than converting the image
    would.
    """
    try:
        if _get_streamable_tiff_metadata(input_path) is not None:
            _write_streamed_tiff_level_zero(input_path, _DiscardedBlocks())
        else:
            load_image(input_path)
    except Exception as exc:
        return str(exc)
    return None


def _convert_candidates(
    input_paths: list[str],
    levels: int,
    overwrite: bool,
    chunk_workers: int,
    label_set: Vc3dLabelSet | PlainLabelSet | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Convert the first of images with one output that decodes.

    input_paths are in order of preference. An image that fails is
    reported; when a later one converts, its error carries "replaced_by" so
    the set it belongs to is still published. The images after the one
    converted are skipped. With overwrite, main's serial loop decoded every
    one of them (each conversion replaced the one before), so they are
    still decoded, in memory and with nothing written, and any that cannot
    be is reported the same way; what is exported does not change.
    """
    results: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    for index, path in enumerate(input_paths):
        try:
            result = convert_image(
                Path(path),
                levels=levels,
                overwrite=overwrite,
                chunk_workers=chunk_workers,
                label_set=label_set,
                stage_only=label_set is not None,
            )
        except Exception as exc:
            errors.append({"input": path, "error": str(exc)})
            continue
        for error in errors:
            error["replaced_by"] = path
            error["error"] += f"; {Path(path).name} was converted to the same output instead"
        results.append(result)
        for other in input_paths[index + 1 :]:
            if overwrite:
                problem = _decode_problem(Path(other))
                if problem is not None:
                    errors.append(
                        {
                            "input": other,
                            "error": (
                                f"{problem}; {Path(path).name} was converted to the same "
                                f"output instead"
                            ),
                            "replaced_by": path,
                        }
                    )
                    continue
            results.append(
                {
                    "status": "skipped",
                    "input": other,
                    "output": result["output"],
                    "reason": f"{Path(path).name} is converted to the same output",
                }
            )
        break
    return {"results": results, "errors": errors}


def _vc3d_set_key(image_path: Path) -> tuple[Path, str, int] | None:
    """The segment version a label image belongs to, matched as the scan matches."""
    parsed = parse_label_image_path(image_path)
    if parsed is None:
        return None
    return (
        image_path.parent.resolve(),
        str(parsed["prefix"]).lower(),
        int(parsed["version_num"]),
    )


def _vc3d_work(
    image_paths: Sequence[Path],
    errors: list[dict[str, str]],
    results: list[dict[str, str]] | None = None,
    overwrite: bool = False,
    alternates: dict[Path, list[Path]] | None = None,
) -> tuple[
    list[tuple[Path, Vc3dLabelSet | PlainLabelSet | None]],
    dict[tuple[Path, str, int], Vc3dLabelSet | PlainLabelSet],
]:
    """Decide, once and before converting anything, what each label set is.

    Each segment version's label images are either one VC3D save, read from
    its manifest (its masks come from the manifest, not the scan, so a mask
    the scan missed is converted too), or a plain set of the images the scan
    found. Workers convert what this decides and never read a manifest on
    their own. A set whose save cannot be read (one in progress, for
    example) fails. Images that are not labels (context composites) are
    converted on their own.

    Each output is converted once. A mask of a VC3D save always takes its
    output. Otherwise, of the images with the same output (seg_inklabels.png
    beside seg_inklabels.tif), the one main's serial conversion leaves there
    is converted: the first in scan order, or the last with overwrite, since
    each conversion replaced the one before. When alternates is given, the
    others are recorded there, in the order to try them should the chosen
    image fail to decode (main went on to the next image then); otherwise
    they are skipped, and reported in results when given.
    """
    report_skipped = alternates is None
    if alternates is None:
        alternates = {}
    sets: dict[tuple[Path, str, int], Vc3dLabelSet | PlainLabelSet] = {}
    refused: dict[tuple[Path, str, int], str] = {}
    plain_paths: dict[tuple[Path, str, int], list[Path]] = {}
    keyed: list[tuple[Path, tuple[Path, str, int] | None]] = []
    for image_path in image_paths:
        key = _vc3d_set_key(image_path)
        if key is not None and key not in sets and key not in refused and key not in plain_paths:
            try:
                found = read_vc3d_label_set(image_path)
            except ValueError as exc:
                refused[key] = str(exc)
            else:
                if found is not None:
                    sets[key] = found
                else:
                    plain_paths[key] = []
        keyed.append((image_path, key))

    candidates: list[tuple[Path, tuple[Path, str, int] | None]] = []
    for key, label_set in sets.items():
        for member in label_set.members.values():
            candidates.append((member.path, key))
    candidates.extend(keyed)
    work: list[tuple[Path, Vc3dLabelSet | PlainLabelSet | None]] = []
    claimed: dict[Path, Path] = {}
    member_outputs: set[Path] = set()
    queued: set[Path] = set()
    for image_path, key in candidates:
        if image_path.resolve() in queued:
            continue
        queued.add(image_path.resolve())
        if key in refused:
            errors.append({"input": str(image_path), "error": refused[key]})
            continue
        label_set = sets.get(key) if key is not None else None
        if isinstance(label_set, Vc3dLabelSet):
            parsed = parse_target_image(image_path)
            kind = str(parsed["label_kind"]) if parsed else ""
            member = label_set.members.get(kind)
            if member is None or member.path.resolve() != image_path.resolve():
                # An image beside a save that the save does not take for its
                # kind (seg_inklabels.png beside the TIFF its manifest names).
                if results is not None:
                    results.append(
                        {
                            "status": "skipped",
                            "input": str(image_path),
                            "output": str(_vc3d_output_path(label_set, image_path)),
                            "reason": (
                                f"the VC3D save converts {member.path.name} for this mask"
                                if member is not None
                                else "not a mask of the VC3D save beside it"
                            ),
                        }
                    )
                continue
        output = _output_path_for(image_path, label_set).resolve()
        if output in claimed:
            earlier = claimed[output]
            if output not in member_outputs and not overwrite:
                alternates.setdefault(earlier, []).append(image_path)
                if report_skipped and results is not None:
                    results.append(
                        {
                            "status": "skipped",
                            "input": str(image_path),
                            "output": str(output),
                            "reason": f"{earlier.name} is converted to the same output",
                        }
                    )
                continue
            if output in member_outputs:
                if results is not None:
                    results.append(
                        {
                            "status": "skipped",
                            "input": str(image_path),
                            "output": str(output),
                            "reason": f"{earlier.name} is converted to the same output",
                        }
                    )
                continue
            # With overwrite, main converted both in scan order and the later
            # one replaced the earlier: convert the later one only.
            work = [entry for entry in work if entry[0] != earlier]
            for paths in plain_paths.values():
                if earlier in paths:
                    paths.remove(earlier)
            alternates[image_path] = [earlier] + alternates.pop(earlier, [])
            if report_skipped and results is not None:
                results.append(
                    {
                        "status": "skipped",
                        "input": str(earlier),
                        "output": str(output),
                        "reason": (
                            f"{image_path.name} is converted to the same output after it "
                            f"and, with --overwrite, replaces it"
                        ),
                    }
                )
        claimed[output] = image_path
        if isinstance(label_set, Vc3dLabelSet):
            member_outputs.add(output)
        if key is not None and key in plain_paths:
            plain_paths[key].append(image_path)
        work.append((image_path, label_set))
    for key, paths in plain_paths.items():
        if not paths:
            continue
        parsed = parse_label_image_path(paths[0])
        plain = PlainLabelSet(
            paths[0].parent, str(parsed["prefix"]), int(parsed["version_num"]), tuple(paths)
        )
        sets[key] = plain
        work = [
            (path, plain if path in paths else label_set) for path, label_set in work
        ]
    return work, sets


def _publish_plain_set(
    label_set: PlainLabelSet,
    members: list[dict[str, str]],
    failed: bool,
    errors: list[dict[str, str]],
    published: list[dict[str, str]],
) -> None:
    """Publish a plain set's staged Zarrs together, if it is still plain."""
    problem = "another label image of this segment failed to convert" if failed else None
    if problem is None and members:
        # A sidecar or .saving record in any spelling of the prefix means VC3D
        # saved, or is saving, these labels.
        if vc3d_store_marker(label_set.directory, label_set.prefix, label_set.version):
            problem = (
                f"{label_set.directory}: VC3D saved the {label_set.prefix} labels "
                f"during conversion, so the images read may come from before and "
                f"after that save; nothing was published, convert again"
            )
    if problem is None and members:
        try:
            _publish_staged_set(
                [(Path(result["staged"]), Path(result["output"])) for result in members]
            )
        except OSError as exc:
            problem = f"could not publish these label Zarrs ({exc}); the previous ones were kept"
    if problem is not None:
        reported = {Path(error["input"]).resolve() for error in errors}
        for result in members:
            _remove_tree(Path(result["staged"]))
        for path in label_set.paths:
            if path.resolve() not in reported:
                errors.append({"input": str(path), "error": problem})
        return
    for result in members:
        result.pop("staged")
        result["status"] = "written"
        published.append(result)


def _publish_vc3d_sets(
    results: list[dict[str, str]],
    errors: list[dict[str, str]],
    sets: dict[tuple[Path, str, int], Vc3dLabelSet | PlainLabelSet],
) -> list[dict[str, str]]:
    """Publish each VC3D save's staged Zarrs together, or none of them.

    A set is published only when every mask converted and the save is still
    the one read before conversion began. Then every mask of the save must
    have this save's Zarr, skipped outputs included, or the run fails.
    """
    # An image another one with the same output replaced did not fail its set.
    failed_keys = {
        _vc3d_set_key(Path(error["input"])) for error in errors if "replaced_by" not in error
    }
    staged_by_set: dict[tuple[Path, str, int], list[dict[str, str]]] = {}
    published: list[dict[str, str]] = []
    for result in results:
        if result["status"] == "staged":
            key = _vc3d_set_key(Path(result["input"]))
            staged_by_set.setdefault(key, []).append(result)
        else:
            published.append(result)
    for key, label_set in sets.items():
        members = staged_by_set.get(key, [])
        if isinstance(label_set, PlainLabelSet):
            _publish_plain_set(label_set, members, key in failed_keys, errors, published)
            continue
        problem = None
        if key in failed_keys:
            problem = "another mask of this VC3D save failed to convert"
        else:
            first = next(iter(label_set.members.values())).path
            try:
                current = read_vc3d_label_set(first)
            except ValueError as exc:
                current, problem = None, str(exc)
            if problem is None and (
                current is None or current.generation != label_set.generation
            ):
                problem = (
                    f"{label_set.directory}: VC3D saved new {label_set.prefix} labels "
                    f"during conversion, so the masks would come from different "
                    f"saves; nothing was published, convert again"
                )
        if problem is None and members:
            try:
                _publish_staged_set(
                    [(Path(result["staged"]), Path(result["output"])) for result in members]
                )
            except OSError as exc:
                problem = (
                    f"could not publish this VC3D save's label Zarrs ({exc}); the "
                    f"previous ones were kept"
                )
        if problem is not None:
            reported = {Path(error["input"]).resolve() for error in errors}
            for result in members:
                _remove_tree(Path(result["staged"]))
            for member in label_set.members.values():
                if member.path.resolve() not in reported:
                    errors.append({"input": str(member.path), "error": problem})
            continue
        for result in members:
            result.pop("staged")
            result["status"] = "written"
            published.append(result)
        # Success means every mask of the save is converted from it, the
        # outputs this run skipped included.
        for member in label_set.members.values():
            missing = _vc3d_output_problem(_vc3d_output_path(label_set, member.path), label_set)
            if missing is not None:
                errors.append({"input": str(member.path), "error": missing})
    return published


def _terminate_process_pool(
    executor: concurrent.futures.ProcessPoolExecutor,
) -> None:
    processes = [
        process
        for process in getattr(executor, "_processes", {}).values()
        if isinstance(process, BaseProcess)
    ]
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=0.2)
    for process in processes:
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
    for process in processes:
        process.join(timeout=0.2)


def run_conversion(
    image_paths: Sequence[Path],
    *,
    workers: int,
    levels: int,
    overwrite: bool,
) -> dict[str, Iterable[dict[str, str]]]:
    """Convert discovered inputs, collecting per-file failures for command reporting."""
    results: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    # Each VC3D save is read from its manifest before any of it is
    # converted, so its Zarrs are published from that one save or not at all.
    alternates: dict[Path, list[Path]] = {}
    work, sets = _vc3d_work(image_paths, errors, results, overwrite, alternates)

    def candidates(image_path: Path) -> list[str]:
        return [str(path) for path in [image_path, *alternates.get(image_path, [])]]

    def collect(outcome: dict[str, list[dict[str, str]]]) -> None:
        results.extend(outcome["results"])
        errors.extend(outcome["errors"])

    if workers <= 1:
        chunk_workers = min(os.cpu_count() or 1, 8)
        for image_path, label_set in tqdm(
            work, total=len(work), desc="Converting", unit="file"
        ):
            collect(
                _convert_candidates(
                    candidates(image_path), levels, overwrite, chunk_workers, label_set
                )
            )
        results = _publish_vc3d_sets(results, errors, sets)
        return {"results": results, "errors": errors}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                _convert_candidates,
                candidates(image_path),
                levels,
                overwrite,
                1,
                label_set,
            ): image_path
            for image_path, label_set in work
        }
        try:
            for future in tqdm(
                concurrent.futures.as_completed(future_map),
                total=len(future_map),
                desc="Converting",
                unit="file",
            ):
                image_path = future_map[future]
                try:
                    collect(future.result())
                except Exception as exc:
                    errors.append({"input": str(image_path), "error": str(exc)})
        except KeyboardInterrupt:
            _terminate_process_pool(executor)
            for result in results:
                if result.get("staged"):
                    _remove_tree(Path(result["staged"]))
            raise
    results = _publish_vc3d_sets(results, errors, sets)
    return {"results": results, "errors": errors}


def parse_args(argv: Sequence[str] | None = None):
    """Parse the recursive label-conversion command line."""
    parser = HyphenUnderscoreParser(
        description=(
            "Recursively convert supervision-mask, validation-mask, and inklabel "
            "images into six-level OME-Zarr pyramids."
        )
    )
    parser.add_argument("root", type=Path, help="Root folder to scan recursively.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes to use. Defaults to min(CPU count, files, 8).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=DEFAULT_LEVELS,
        help=f"Number of pyramid levels to write. Default: {DEFAULT_LEVELS}.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output .zarr directory if present.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run recursive label conversion and return one when any input fails."""
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root}")
    image_paths = find_target_images(root)
    if not image_paths:
        print(f"No matching images found under {root}")
        return 0
    workers = args.workers
    if workers is None:
        workers = min(len(image_paths), os.cpu_count() or 1, 8)
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    outcome = run_conversion(
        image_paths,
        workers=workers,
        levels=args.levels,
        overwrite=args.overwrite,
    )
    results = list(outcome["results"])
    errors = list(outcome["errors"])
    written = sum(result["status"] == "written" for result in results)
    skipped = sum(result["status"] == "skipped" for result in results)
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
