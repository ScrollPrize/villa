"""Convert flat label images into multiscale ZYX OME-Zarr label volumes."""

from __future__ import annotations

import concurrent.futures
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
    interrupted_vc3d_save,
    parse_label_asset_path,
    recorded_vc3d_generation,
    recorded_vc3d_label_kinds,
    vc3d_label_generation,
    vc3d_label_kinds,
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


def _remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _vc3d_generation_problem(input_path: Path, generation: str) -> str | None:
    """Explain why a VC3D TIFF set is no longer ``generation``, or return None."""
    problem = interrupted_vc3d_save(input_path)
    if problem is not None:
        return problem
    if vc3d_label_generation(input_path) != generation:
        return (
            f"{input_path.parent}: VC3D saved new {input_path.name} labels during "
            f"conversion, so the converted masks would come from different saves; "
            f"nothing was published, convert again"
        )
    return None


def _publish_staged(staged: Path, output_path: Path) -> None:
    _remove_tree(output_path)
    os.replace(staged, output_path)


def _previous_path(output_path: Path) -> Path:
    """Where a published Zarr waits while its set is replaced."""
    return output_path.with_name(f".{output_path.name}.previous-{os.getpid()}")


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
                previous = _previous_path(output_path)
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


def _vc3d_output_problem(output_path: Path, generation: str, kinds: list[str]) -> str | None:
    """Explain why an existing Zarr is not this VC3D save's, or return None."""
    if (
        recorded_vc3d_generation(output_path) == generation
        and recorded_vc3d_label_kinds(output_path) == kinds
    ):
        return None
    return (
        f"{output_path} was not converted from the current VC3D save of these "
        f"labels; convert again with --overwrite so the masks come from one save"
    )


def convert_image(
    input_path: Path,
    *,
    levels: int = DEFAULT_LEVELS,
    overwrite: bool = False,
    chunk_workers: int = 1,
    expected_generation: str | None = None,
    stage_only: bool = False,
) -> dict[str, str]:
    """Convert one label or context image, skipping an existing output by default.

    A label TIFF from a VC3D store is converted to a staging Zarr that records
    the store's generation, and published only if the TIFF set is still that
    generation afterwards. With ``stage_only`` the staging Zarr is left for the
    caller to publish together with the rest of its set.
    """
    problem = interrupted_vc3d_save(input_path)
    if problem is not None:
        raise ValueError(problem)
    output_path = input_path.with_suffix(".zarr")
    generation = vc3d_label_generation(input_path)
    kinds = vc3d_label_kinds(input_path) if generation is not None else None
    if not overwrite and output_path.exists():
        # An existing Zarr of a VC3D save is kept only when it is this save's
        # conversion; keeping an older one would pair masks of two saves.
        if generation is not None:
            stale = _vc3d_output_problem(output_path, generation, kinds or [])
            if stale is not None:
                raise ValueError(stale)
        return {
            "status": "skipped",
            "input": str(input_path),
            "output": str(output_path),
        }
    if expected_generation is not None and generation != expected_generation:
        raise ValueError(
            _vc3d_generation_problem(input_path, expected_generation)
            or f"{input_path}: VC3D labels changed before conversion"
        )
    target_path = output_path if generation is None else _staging_path(output_path)
    extra_attrs = (
        None
        if generation is None
        else {VC3D_GENERATION_ATTR: generation, VC3D_KINDS_ATTR: kinds}
    )
    if generation is not None:
        _remove_tree(target_path)
    downsample_mode: Literal["nearest", "mean"] = (
        "mean" if is_composite_image(input_path) else "nearest"
    )
    try:
        streamable_metadata = _get_streamable_tiff_metadata(input_path)
        if streamable_metadata is not None:
            image_shape, dtype = streamable_metadata
            datasets = _create_ome_zarr_datasets(
                target_path,
                image_shape=image_shape,
                dtype=dtype,
                levels=levels,
                reduction=downsample_mode,
                overwrite=overwrite,
                name=output_path.stem,
                extra_attrs=extra_attrs,
            )
            _write_streamed_tiff_level_zero(input_path, datasets[0])
            _write_levels_above_zero(target_path, levels, downsample_mode, chunk_workers)
        else:
            write_label_pyramid(
                load_image(input_path),
                target_path,
                levels=levels,
                downsample_mode=downsample_mode,
                overwrite=overwrite,
                chunk_workers=chunk_workers,
                name=output_path.stem,
                extra_attrs=extra_attrs,
            )
        if generation is not None:
            problem = _vc3d_generation_problem(input_path, generation)
            if problem is not None:
                raise ValueError(problem)
            if not stage_only:
                _publish_staged(target_path, output_path)
    except BaseException:
        if generation is not None:
            _remove_tree(target_path)
        raise
    result = {
        "status": "written",
        "input": str(input_path),
        "output": str(output_path),
        "downsample_mode": downsample_mode,
        "streamed_tiled_tiff": str(streamable_metadata is not None).lower(),
    }
    if generation is not None and stage_only:
        result["status"] = "staged"
        result["staged"] = str(target_path)
        result["generation"] = generation
    return result


def _convert_image_worker(
    input_path: str,
    levels: int,
    overwrite: bool,
    chunk_workers: int,
    expected_generation: str | None = None,
) -> dict[str, str]:
    return convert_image(
        Path(input_path),
        levels=levels,
        overwrite=overwrite,
        chunk_workers=chunk_workers,
        expected_generation=expected_generation,
        stage_only=expected_generation is not None,
    )


def _vc3d_set_key(image_path: Path) -> tuple[Path, str, int] | None:
    parsed = parse_label_asset_path(image_path)
    if parsed is None:
        return None
    return image_path.parent, str(parsed["prefix"]), int(parsed["version_num"])


def _publish_vc3d_sets(
    results: list[dict[str, str]],
    errors: list[dict[str, str]],
    generations: dict[Path, str],
) -> list[dict[str, str]]:
    """Publish each VC3D set's staged Zarrs together, or none of them.

    A set is published only when every member converted and the TIFF set is
    still the generation read before conversion began.
    """
    failed = {Path(error["input"]) for error in errors}
    staged_by_set: dict[tuple[Path, str, int], list[dict[str, str]]] = {}
    published: list[dict[str, str]] = []
    for result in results:
        if result["status"] != "staged":
            published.append(result)
            continue
        key = _vc3d_set_key(Path(result["input"]))
        staged_by_set.setdefault(key, []).append(result)
    failed_sets = {_vc3d_set_key(path) for path in failed}
    for key, members in staged_by_set.items():
        first = Path(members[0]["input"])
        problem = None
        if key in failed_sets:
            problem = "another label file of this VC3D save failed to convert"
        else:
            problem = _vc3d_generation_problem(first, generations[first])
        if problem is not None:
            for result in members:
                _remove_tree(Path(result["staged"]))
                errors.append({"input": result["input"], "error": problem})
            continue
        try:
            _publish_staged_set(
                [(Path(result["staged"]), Path(result["output"])) for result in members]
            )
        except OSError as exc:
            for result in members:
                _remove_tree(Path(result["staged"]))
                errors.append(
                    {
                        "input": result["input"],
                        "error": f"could not publish this VC3D save's label Zarrs "
                        f"({exc}); the previous ones were kept",
                    }
                )
            continue
        for result in members:
            result.pop("staged")
            result["status"] = "written"
            published.append(result)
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
    # Each VC3D store's TIFF set is read as one generation before any of it
    # is converted, so its Zarrs are published from one save or not at all.
    generations: dict[Path, str] = {}
    set_generations: dict[tuple[Path, str, int], str | None] = {}
    for image_path in image_paths:
        key = _vc3d_set_key(image_path)
        if key is None:
            continue
        if key not in set_generations:
            set_generations[key] = vc3d_label_generation(image_path)
        if set_generations[key] is not None:
            generations[image_path] = set_generations[key]
    if workers <= 1:
        chunk_workers = min(os.cpu_count() or 1, 8)
        for image_path in tqdm(
            image_paths, total=len(image_paths), desc="Converting", unit="file"
        ):
            try:
                results.append(
                    convert_image(
                        image_path,
                        levels=levels,
                        overwrite=overwrite,
                        chunk_workers=chunk_workers,
                        expected_generation=generations.get(image_path),
                        stage_only=image_path in generations,
                    )
                )
            except Exception as exc:
                errors.append({"input": str(image_path), "error": str(exc)})
        results = _publish_vc3d_sets(results, errors, generations)
        return {"results": results, "errors": errors}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                _convert_image_worker,
                str(image_path),
                levels,
                overwrite,
                1,
                generations.get(image_path),
            ): image_path
            for image_path in image_paths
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
                    results.append(future.result())
                except Exception as exc:
                    errors.append({"input": str(image_path), "error": str(exc)})
        except KeyboardInterrupt:
            _terminate_process_pool(executor)
            for result in results:
                if result.get("staged"):
                    _remove_tree(Path(result["staged"]))
            raise
    results = _publish_vc3d_sets(results, errors, generations)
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
