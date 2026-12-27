"""CPU witnesses for the five ink-detection curation command leaves."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import tifffile
from vc_reader.reader import create_group, open_group

from vesuvius.ink_detection.config import InkDataConfig
from vesuvius.ink_detection.data.segment import discover_segment_labels
from vesuvius.ink_detection.preprocessing import clean_labels
from vesuvius.ink_detection.preprocessing import composite_from_zarr
from vesuvius.ink_detection.preprocessing import download_required_zarr_chunks
from vesuvius.ink_detection.preprocessing import merge_predictions
from vesuvius.ink_detection.preprocessing import validate_segments
from vesuvius.ink_detection.types import Segment
from vc_reader import tifxyz


def _write_group(path: Path, arrays: dict[str, np.ndarray], *, chunks: tuple[int, ...]) -> None:
    group = create_group(path, overwrite=True)
    for key, array in arrays.items():
        group.create_array(key, shape=array.shape, chunks=chunks, dtype=array.dtype)[...] = array


def _set_tiny_pillow_limit() -> None:
    Image.MAX_IMAGE_PIXELS = 1


def test_clean_labels_preserves_categorical_foreground() -> None:
    source = np.array([[0, 1, 255], [0, 0, 0]], dtype=np.uint8)
    assert clean_labels.normalize_mask_image(source).tolist() == [[0, 255, 255], [0, 0, 0]]


def test_composite_projection_encodes_reference_uint8_range() -> None:
    source = np.array([[[0, 100]], [[255, 200]]], dtype=np.uint8)
    assert composite_from_zarr._project_block(source, "max").tolist() == [[255, 200]]
    assert composite_from_zarr._to_uint8(np.array([[0.0, 255.0]])).tolist() == [[0, 255]]


def test_prediction_merge_and_chunk_coverage_are_deterministic() -> None:
    inputs = [np.array([[0, 255]], dtype=np.uint8), np.array([[255, 0]], dtype=np.uint8)]
    assert merge_predictions.merge_soft_mean_chunk(inputs).tolist() == [[128, 128]]
    assert download_required_zarr_chunks.collect_unique_chunk_ids(
        [{"world_bbox": (0, 1, 1, 4, 5, 5)}],
        chunk_shape_zyx=(2, 2, 2),
        array_shape_zyx=(4, 6, 6),
    ) == ((0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 1, 2), (0, 2, 0), (0, 2, 1), (0, 2, 2), (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, 0), (1, 1, 1), (1, 1, 2), (1, 2, 0), (1, 2, 1), (1, 2, 2))


def test_validate_segments_accepts_reference_binary_values() -> None:
    assert validate_segments._normalize_version_id("v2") == 2
    assert validate_segments.ALLOWED_BINARY_LABEL_VALUES == frozenset({0, 1, 255})


def test_all_curation_parsers_use_required_aliases() -> None:
    clean = clean_labels.parse_args([".", "--target_folder", "."])
    validate = validate_segments.parse_args([".", "--no_progress"])
    composite = composite_from_zarr.parse_args(
        ["--input_root", ".", "--start-z", "1", "--method", "max"]
    )
    download = download_required_zarr_chunks.parse_args(
        ["--datasets_root", ".", "--volumes_json", "volumes.json", "--output_root", "."]
    )
    assert clean.target_folder == Path(".")
    assert validate.no_progress
    assert composite.input_root == "." and composite.start_z == 1
    assert download.datasets_root == "."


def test_clean_labels_exports_backup_is_rerunnable_and_preserves_source_on_failure(
    tmp_path: Path,
) -> None:
    root = tmp_path / "labels"
    root.mkdir()
    source = root / "segment_inklabels.tif"
    original = np.zeros((32, 32), dtype=np.uint8)
    original[4:12, 4:12] = 1
    tifffile.imwrite(source, original)

    with patch.object(clean_labels, "write_tiff", side_effect=OSError("injected write failure")):
        with pytest.raises(OSError, match="injected write failure"):
            clean_labels.process_one(
                root,
                source,
                min_component_size=1,
                do_fill_holes=False,
                max_hole_area=0,
                overwrite=False,
            )
    backup = clean_labels.backup_path_for_input(root, source)
    assert source.is_file()
    assert not backup.exists()

    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    np.testing.assert_array_equal(tifffile.imread(source), original * 255)
    np.testing.assert_array_equal(tifffile.imread(backup), original)
    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    np.testing.assert_array_equal(tifffile.imread(source), original * 255)


def test_clean_labels_publish_failure_keeps_original_in_backup(tmp_path: Path) -> None:
    root = tmp_path / "labels"
    root.mkdir()
    source = root / "segment_inklabels.tif"
    original = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    tifffile.imwrite(source, original)
    backup = clean_labels.backup_path_for_input(root, source)

    with patch.object(
        clean_labels,
        "publish_staged_output",
        side_effect=OSError("injected publish failure"),
    ):
        with pytest.raises(OSError, match="injected publish failure"):
            clean_labels.process_one(
                root,
                source,
                min_component_size=1,
                do_fill_holes=False,
                max_hole_area=0,
                overwrite=False,
            )

    assert not source.exists()
    np.testing.assert_array_equal(tifffile.imread(backup), original)


def test_spawned_clean_worker_applies_the_same_pillow_policy(tmp_path: Path) -> None:
    root = tmp_path / "labels"
    root.mkdir()
    source = root / "segment_supervision_mask.png"
    Image.fromarray(np.ones((32, 32), dtype=np.uint8)).save(source)

    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1,
        mp_context=context,
        initializer=_set_tiny_pillow_limit,
    ) as executor:
        result = executor.submit(
            clean_labels._process_worker,
            str(root),
            str(source),
            1,
            False,
            0,
            False,
        ).result()
    assert result["status"] == "written"
    assert source.with_suffix(".tif").is_file()


def test_validate_segments_reports_content_despite_unrelated_metadata_failure(
    tmp_path: Path,
) -> None:
    root = tmp_path / "labels"
    good = root / "scroll" / "good"
    bad = root / "scroll" / "bad"
    good.mkdir(parents=True)
    bad.mkdir()
    _write_group(
        good / "good.zarr",
        {"0": np.zeros((1, 16, 16), dtype=np.uint8)},
        chunks=(1, 16, 16),
    )
    invalid = np.zeros((16, 16), dtype=np.uint8)
    invalid[0, 0] = 2
    tifffile.imwrite(good / "good_inklabels.tif", invalid)
    tifffile.imwrite(good / "good_supervision_mask.tif", np.zeros_like(invalid))

    results = validate_segments.validate_root(root, workers=1, show_progress=False)
    issues = {
        result.segment_dir.name: [issue.message for issue in result.issues]
        for result in results
    }
    assert any("missing" in message.lower() for message in issues["bad"])
    assert any("non-binary values: 2" in message for message in issues["good"])
    repeated = validate_segments.validate_root(root, workers=1, show_progress=False)
    assert [result.issues for result in repeated] == [result.issues for result in results]
    assert validate_segments.main([str(root), "--workers", "1", "--no-progress"]) == 1


def test_merge_predictions_exports_expected_values_reruns_and_rejects_invalid_inputs(
    tmp_path: Path,
) -> None:
    preds = tmp_path / "preds"
    preds.mkdir()
    tifffile.imwrite(
        preds / "model_a_forward_prediction.tif",
        np.array([[0, 255], [10, 20]], dtype=np.uint8),
    )
    tifffile.imwrite(
        preds / "model_b_forward_prediction.tif",
        np.array([[255, 0], [30, 40]], dtype=np.uint8),
    )
    args = [str(preds), "--workers", "1", "--direction", "forward", "--method", "soft_mean"]
    assert merge_predictions.main(args) == 0
    output = preds / "merged_soft_mean_forward.tif"
    expected = np.array([[128, 128], [20, 30]], dtype=np.uint8)
    np.testing.assert_array_equal(tifffile.imread(output), expected)
    # A rerun must ignore its own previous output: corrupt the merged file and
    # verify the merge is recomputed from the two model predictions alone.
    tifffile.imwrite(output, np.full((2, 2), 255, dtype=np.uint8))
    assert merge_predictions.main(args) == 0
    np.testing.assert_array_equal(tifffile.imread(output), expected)

    empty = tmp_path / "empty" / "preds"
    empty.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="No matching prediction files"):
        merge_predictions.main([str(empty), "--workers", "1", "--direction", "forward"])
    with pytest.raises(ValueError, match="non-finite"):
        merge_predictions.normalize_prediction_array(
            np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32),
            path=Path("bad.tif"),
        )
    nonfinite = tmp_path / "nonfinite" / "preds"
    nonfinite.mkdir(parents=True)
    tifffile.imwrite(
        nonfinite / "model_a_forward_prediction.tif",
        np.array([[np.nan, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-finite"):
        merge_predictions.main(
            [str(nonfinite), "--workers", "1", "--direction", "forward"]
        )


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("max", np.array([[255, 201], [9, 10]], dtype=np.uint8)),
        ("mean", np.array([[128, 150], [7, 8]], dtype=np.uint8)),
    ],
)
def test_composite_cli_exports_reference_values_and_has_safe_error_paths(
    tmp_path: Path,
    method: str,
    expected: np.ndarray,
) -> None:
    folder = tmp_path / method
    folder.mkdir()
    first = np.zeros((16, 16), dtype=np.uint8)
    second = np.zeros((16, 16), dtype=np.uint8)
    first[:2, :2] = np.array([[0, 100], [5, 6]], dtype=np.uint8)
    second[:2, :2] = np.array([[255, 201], [9, 10]], dtype=np.uint8)
    _write_group(folder / "surface.zarr", {"0": np.stack([first, second])}, chunks=(1, 16, 16))
    args = ["--input-root", str(folder), "--method", method, "--workers", "1", "--no-progress"]
    assert composite_from_zarr.main(args) == 0
    output = folder / f"{folder.name}_{method}_0_2.tif"
    np.testing.assert_array_equal(tifffile.imread(output)[:2, :2], expected)
    with pytest.raises(FileExistsError):
        composite_from_zarr.main(args)
    assert composite_from_zarr.main([*args, "--overwrite"]) == 0
    with pytest.raises(NotADirectoryError):
        composite_from_zarr.main(
            ["--input-root", str(tmp_path / "missing"), "--method", "max", "--no-progress"]
        )


def test_composite_failure_leaves_no_published_or_partial_tiff(tmp_path: Path) -> None:
    folder = tmp_path / "dataset"
    folder.mkdir()
    _write_group(
        folder / "surface.zarr",
        {"0": np.zeros((1, 16, 16), dtype=np.uint8)},
        chunks=(1, 16, 16),
    )
    args = composite_from_zarr.parse_args(
        ["--input-root", str(folder), "--method", "max", "--workers", "1", "--no-progress"]
    )
    job = composite_from_zarr._build_jobs(
        input_root=folder,
        start_z=args.start_z,
        end_z=args.end_z,
        method=args.method,
        resolution=args.resolution,
        overwrite=args.overwrite,
        parallelism=args.parallelism,
        workers=args.workers,
        no_progress=args.no_progress,
        compression=args.compression,
    )[0]
    with patch.object(composite_from_zarr, "_project_chunk", side_effect=OSError("injected")):
        with pytest.raises(OSError, match="injected"):
            composite_from_zarr._write_projection(job)
    assert list(folder.glob("*.tif")) == []


def test_downloader_writes_v2_manifest_resumes_and_rejects_source_drift(
    tmp_path: Path,
) -> None:
    datasets_root = tmp_path / "datasets"
    segment = datasets_root / "dataset" / "segment"
    segment.mkdir(parents=True)
    grid_y, grid_x = np.mgrid[1:5, 1:5].astype(np.float32)
    surface = tifxyz.Surface(np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1), uuid="segment")
    tifxyz.write(segment, surface, overwrite=True)
    label = np.zeros((3, 4, 4), dtype=np.uint8)
    label[1] = 255
    _write_group(segment / "segment_inklabels.zarr", {"0": label}, chunks=(1, 2, 2))
    _write_group(segment / "segment_supervision_mask.zarr", {"0": label}, chunks=(1, 2, 2))

    source_path = tmp_path / "source.zarr"
    source_data = np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8) % 251
    source_data = source_data.astype(np.uint8)
    _write_group(source_path, {"0": source_data}, chunks=(2, 2, 2))
    volumes_json = tmp_path / "volumes.json"
    volumes_json.write_text(
        json.dumps({"dataset": {"volume_path": str(source_path), "volume_scale": 0}})
    )
    output_root = tmp_path / "output"
    args = [
        "--datasets-root", str(datasets_root),
        "--volumes-json", str(volumes_json),
        "--output-root", str(output_root),
        "--patch-size", "2",
        "--overlap-fraction", "0.5",
        "--download-workers", "1",
    ]
    assert download_required_zarr_chunks.main(args) == 0
    output_path = output_root / "dataset.zarr"
    assert json.loads((output_path / ".zgroup").read_text()) == {"zarr_format": 2}
    output = open_group(output_path)
    plan = output.attrs[download_required_zarr_chunks.DOWNLOAD_PLAN_ATTR]
    progress = output.attrs[download_required_zarr_chunks.DOWNLOAD_PROGRESS_ATTR]
    assert plan["source"]["volume_path"] == str(source_path.resolve())
    assert progress["completed_chunk_ids_by_scale"]["0"] == plan["chunk_ids_by_scale"]["0"]
    assert download_required_zarr_chunks.Segment is Segment
    first_export = np.asarray(output["0"])
    assert np.count_nonzero(first_export) > 0
    assert download_required_zarr_chunks.main(args) == 0
    np.testing.assert_array_equal(open_group(output_path)["0"], first_export)

    with pytest.raises(ValueError, match="source, chunk plan, array schema"):
        download_required_zarr_chunks.copy_chunks_to_output(
            volume_path=str(source_path),
            volume_scale=0,
            volume_auth_json=None,
            output_path=output_path,
            chunk_ids_by_scale={0: ()},
            worker_count=1,
            tqdm_desc="test",
            overwrite=False,
            recompress="balanced",
        )

    array_metadata_path = output_path / "0" / ".zarray"
    array_metadata_text = array_metadata_path.read_text()
    array_metadata = json.loads(array_metadata_text)
    array_metadata["chunks"] = [1, 2, 2]
    array_metadata_path.write_text(json.dumps(array_metadata))
    with pytest.raises(ValueError, match="output schema for array"):
        download_required_zarr_chunks.main(args)
    array_metadata_path.write_text(array_metadata_text)

    other_source = tmp_path / "other.zarr"
    _write_group(other_source, {"0": np.zeros_like(source_data)}, chunks=(2, 2, 2))
    volumes_json.write_text(
        json.dumps({"dataset": {"volume_path": str(other_source), "volume_scale": 0}})
    )
    with pytest.raises(ValueError, match="source, chunk plan, array schema"):
        download_required_zarr_chunks.main(args)


def test_downloader_plans_the_trainer_crop_at_volume_scale_one(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    segment = datasets_root / "dataset" / "segment"
    segment.mkdir(parents=True)
    # Level-0 tifxyz grid whose positions are offset from its row/column indices.
    grid_y, grid_x = np.mgrid[0:16, 0:16].astype(np.float32)
    surface = tifxyz.Surface(
        np.stack([grid_x + 8, grid_y + 4, np.full_like(grid_x, 12.0)], axis=-1),
        uuid="segment",
    )
    tifxyz.write(segment, surface, overwrite=True)
    label_levels = {"0": np.zeros((3, 16, 16), dtype=np.uint8), "1": np.zeros((3, 8, 8), dtype=np.uint8)}
    label_levels["0"][1, 8:10, 8:10] = 255
    label_levels["1"][1, 4, 4] = 255
    _write_group(segment / "segment_inklabels.zarr", label_levels, chunks=(1, 2, 2))
    _write_group(segment / "segment_supervision_mask.zarr", label_levels, chunks=(1, 2, 2))

    source_path = tmp_path / "source.zarr"
    source = {
        "0": (np.arange(16 * 32 * 32) % 250 + 1).astype(np.uint8).reshape(16, 32, 32),
        "1": (np.arange(8 * 16 * 16) % 250 + 1).astype(np.uint8).reshape(8, 16, 16),
    }
    _write_group(source_path, source, chunks=(2, 2, 2))
    volumes_json = tmp_path / "volumes.json"
    volumes_json.write_text(
        json.dumps({"dataset": {"volume_path": str(source_path), "volume_scale": 1}})
    )
    output_root = tmp_path / "output"

    assert download_required_zarr_chunks.main(
        [
            "--datasets-root", str(datasets_root),
            "--volumes-json", str(volumes_json),
            "--output-root", str(output_root),
            "--patch-size", "2",
            "--overlap-fraction", "0.5",
            "--download-workers", "1",
        ]
    ) == 0

    # The only patch starts at level-1 flat (4, 4). The trainer samples tifxyz
    # rows/columns 8 and 10 and halves their positions: z 6, y 6..7, x 8..9.
    crop = (slice(6, 8), slice(6, 8), slice(8, 10))
    output = open_group(output_root / "dataset.zarr")
    plan = output.attrs[download_required_zarr_chunks.DOWNLOAD_PLAN_ATTR]
    planned = plan["chunk_ids_by_scale"]["1"]
    assert [3, 3, 4] in planned and all(chunk[0] == 3 for chunk in planned)
    np.testing.assert_array_equal(np.asarray(output["1"])[crop], source["1"][crop])


@pytest.mark.parametrize(
    "dataset_name",
    [
        "",
        ".",
        "..",
        "/tmp/escape",
        "../escape",
        "family/segment",
        r"family\segment",
        r"C:\escape",
        r"C:relative",
    ],
)
@pytest.mark.parametrize("list_style", [False, True])
def test_downloader_rejects_dataset_paths_at_json_boundary(
    tmp_path: Path,
    dataset_name: str,
    list_style: bool,
) -> None:
    volumes_json = tmp_path / "volumes.json"
    entry = {"volume_path": "unused.zarr"}
    payload = [{"dataset": dataset_name, **entry}] if list_style else {dataset_name: entry}
    volumes_json.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="one directory name, not a path"):
        download_required_zarr_chunks.load_dataset_sources(volumes_json)


def test_downloader_accepts_dots_inside_dataset_basename(tmp_path: Path) -> None:
    volumes_json = tmp_path / "volumes.json"
    volumes_json.write_text(json.dumps({"dataset..v2": "source.zarr"}))

    sources = download_required_zarr_chunks.load_dataset_sources(volumes_json)

    assert sources["dataset..v2"].dataset_name == "dataset..v2"


def test_downloader_overwrite_cannot_escape_output_root(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    datasets_root.mkdir()
    output_root = tmp_path / "output"
    escaped_output = tmp_path / "escape.zarr"
    escaped_output.mkdir()
    sentinel = escaped_output / "sentinel"
    sentinel.write_text("preserve")
    volumes_json = tmp_path / "volumes.json"
    volumes_json.write_text(
        json.dumps({"../escape": {"volume_path": "unused.zarr"}})
    )

    with pytest.raises(ValueError, match="one directory name, not a path"):
        download_required_zarr_chunks.main(
            [
                "--datasets-root", str(datasets_root),
                "--volumes-json", str(volumes_json),
                "--output-root", str(output_root),
                "--overwrite",
            ]
        )

    assert sentinel.read_text() == "preserve"


def test_downloader_records_only_completed_writes_and_resumes_after_failure(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.zarr"
    output_path = tmp_path / "output.zarr"
    source = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    _write_group(source_path, {"0": source}, chunks=(2, 2, 2))
    kwargs = {
        "volume_path": str(source_path),
        "volume_scale": 0,
        "volume_auth_json": None,
        "output_path": output_path,
        "chunk_ids_by_scale": {0: ((0, 0, 0), (1, 1, 1))},
        "worker_count": 1,
        "tqdm_desc": "test",
        "overwrite": False,
        "recompress": "fast",
    }
    original_copy = download_required_zarr_chunks._copy_one_chunk
    call_count = 0

    def fail_second(chunk_id: tuple[int, int, int]) -> tuple[int, int, int]:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("injected chunk failure")
        return original_copy(chunk_id)

    with patch.object(
        download_required_zarr_chunks,
        "_copy_one_chunk",
        side_effect=fail_second,
    ):
        with pytest.raises(OSError, match="injected chunk failure"):
            download_required_zarr_chunks.copy_chunks_to_output(**kwargs)
    progress = open_group(output_path).attrs[
        download_required_zarr_chunks.DOWNLOAD_PROGRESS_ATTR
    ]
    assert progress["completed_chunk_ids_by_scale"] == {"0": [[0, 0, 0]]}

    stats = download_required_zarr_chunks.copy_chunks_to_output(**kwargs)
    assert stats == {
        "copied_counts_by_scale": {0: 1},
        "existing_counts_by_scale": {0: 1},
    }
    np.testing.assert_array_equal(
        open_group(output_path)["0"][2:4, 2:4, 2:4],
        source[2:4, 2:4, 2:4],
    )


def _make_label_segment(
    tmp_path: Path,
    *,
    sup_vol: np.ndarray,
    ink_vol: np.ndarray,
    val_vol: np.ndarray | None = None,
    patch_size: int = 4,
    overlap: float = 0.5,
    finding_type: str = "default",
    tile_size: int | None = None,
    stride: int | None = None,
    filter_empty_tile: bool = False,
    min_labeled_coverage: float = 0.0,
) -> Segment:
    segment_dir = tmp_path / "dataset" / "segment"
    segment_dir.mkdir(parents=True, exist_ok=True)
    h, w = sup_vol.shape[1:]
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    surface = tifxyz.Surface(
        np.stack([grid_x, grid_y, np.full_like(grid_x, 4.0)], axis=-1),
        uuid="segment",
    )
    tifxyz.write(segment_dir, surface, overwrite=True)
    _write_group(segment_dir / "segment_supervision_mask.zarr", {"0": sup_vol}, chunks=(1, 4, 4))
    _write_group(segment_dir / "segment_inklabels.zarr", {"0": ink_vol}, chunks=(1, 4, 4))
    if val_vol is not None:
        _write_group(segment_dir / "segment_validation_mask.zarr", {"0": val_vol}, chunks=(1, 4, 4))
    cfg = {
        "patch_size": [patch_size, patch_size, patch_size],
        "patch_overlap": overlap,
        "patch_finding_type": finding_type,
        "patch_min_labeled_coverage": min_labeled_coverage,
        "datasets": [
            {
                "segments_path": str(segment_dir.parent),
                "volume_scale": 0,
                "volume_path": "unused.zarr",
            }
        ],
    }
    if tile_size is not None:
        cfg["patch_finding_tile_size"] = tile_size
    if stride is not None:
        cfg["patch_finding_stride"] = stride
    if filter_empty_tile:
        cfg["patch_finding_filter_empty_tile"] = True
    data_config = InkDataConfig.from_mapping(cfg)
    segment = Segment(
        data_config=data_config,
        source=data_config.datasets[0],
        dataset_idx=0,
        segment_relpath="segment",
        segment_dir=segment_dir,
        segment_name="segment",
        image_volume="unused.zarr",
    )
    return discover_segment_labels(segment, extension=".zarr", required=True)


@pytest.mark.parametrize(
    ("sup_depth", "ink_depth", "val_depth"),
    [
        (3, 5, 7),
        (9, 3, 5),
    ],
)
@pytest.mark.parametrize("finding_type", ["default", "subtiling"])
def test_downloader_reads_each_label_mask_at_its_own_mid_plane(
    tmp_path: Path,
    sup_depth: int,
    ink_depth: int,
    val_depth: int,
    finding_type: str,
) -> None:
    sup = np.zeros((sup_depth, 8, 8), dtype=np.uint8)
    ink = np.zeros((ink_depth, 8, 8), dtype=np.uint8)
    val = np.zeros((val_depth, 8, 8), dtype=np.uint8)
    # Nonzero strictly at each store's own mid-plane (shape[0] // 2).
    sup[sup_depth // 2, :, :] = 255
    ink[ink_depth // 2, 0:4, 0:4] = 255
    val[val_depth // 2, 0:4, 4:8] = 255

    segment = _make_label_segment(
        tmp_path,
        sup_vol=sup,
        ink_vol=ink,
        val_vol=val,
        patch_size=4,
        overlap=1.0,
        finding_type=finding_type,
        tile_size=4 if finding_type == "subtiling" else None,
        stride=4 if finding_type == "subtiling" else None,
        filter_empty_tile=(finding_type == "subtiling"),
        min_labeled_coverage=0.1,
    )
    patches, candidate_count = download_required_zarr_chunks._build_segment_download_patches(
        segment,
        patch_filter="positive",
    )
    if finding_type == "default":
        assert candidate_count == 4
        # (0, 0) is positive ink (non-validation); (0, 4) is validation.
        by_origin = {(p["flat_bbox"][1], p["flat_bbox"][2]): p["is_validation"] for p in patches}
        assert by_origin == {(0, 0): False, (0, 4): True}
    else:
        assert candidate_count == 1
        assert len(patches) == 1
        assert (patches[0]["flat_bbox"][1], patches[0]["flat_bbox"][2]) == (0, 0)
        assert patches[0]["is_validation"] is False


@pytest.mark.parametrize(
    ("finding_type", "patch_filter", "expected_kinds"),
    [
        ("default", "supervision", {"supervision_mask": 1, "validation_mask": 1}),
        ("default", "positive", {"supervision_mask": 1, "inklabels": 1, "validation_mask": 1}),
        ("subtiling", "supervision", {"supervision_mask": 1, "validation_mask": 1}),
        ("subtiling", "positive", {"supervision_mask": 1, "inklabels": 1, "validation_mask": 1}),
    ],
)
def test_downloader_opens_and_reads_each_required_mask_plane_once(
    tmp_path: Path,
    finding_type: str,
    patch_filter: str,
    expected_kinds: dict[str, int],
) -> None:
    sup = np.zeros((5, 16, 16), dtype=np.uint8)
    ink = np.zeros((5, 16, 16), dtype=np.uint8)
    val = np.zeros((5, 16, 16), dtype=np.uint8)
    sup[2, :, :] = 255
    ink[2, :, :] = 255
    val[2, 0:4, 0:4] = 255

    segment = _make_label_segment(
        tmp_path,
        sup_vol=sup,
        ink_vol=ink,
        val_vol=val,
        patch_size=4,
        overlap=1.0,
        finding_type=finding_type,
        tile_size=4 if finding_type == "subtiling" else None,
        stride=4 if finding_type == "subtiling" else None,
        filter_empty_tile=(finding_type == "subtiling"),
    )

    open_counts: dict[str, int] = {}
    getitem_counts: dict[str, int] = {}
    real_open = download_required_zarr_chunks.open_volume

    class CountingArray:
        def __init__(self, kind: str, inner):
            self._kind = kind
            self._inner = inner
            self.shape = inner.shape
            self.chunks = inner.chunks
            self.dtype = inner.dtype

        def __getitem__(self, key):
            getitem_counts[self._kind] = getitem_counts.get(self._kind, 0) + 1
            return self._inner[key]

    def counting_open(path, resolution=0, auth_json_path=None, **kwargs):
        text = str(path)
        for kind in ("supervision_mask", "inklabels", "validation_mask"):
            if kind in text:
                open_counts[kind] = open_counts.get(kind, 0) + 1
                return CountingArray(
                    kind,
                    real_open(path, resolution=resolution, auth_json_path=auth_json_path, **kwargs),
                )
        raise AssertionError(f"unexpected volume open: {path}")

    with patch.object(download_required_zarr_chunks, "open_volume", side_effect=counting_open):
        patches, candidate_count = download_required_zarr_chunks._build_segment_download_patches(
            segment,
            patch_filter=patch_filter,
        )

    assert candidate_count == 16
    assert len(patches) == 16
    assert open_counts == expected_kinds
    assert getitem_counts == expected_kinds


def test_downloader_progress_journal_checkpoints_resumes_and_stays_backcompat(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.zarr"
    output_path = tmp_path / "output.zarr"
    chunk_ids = tuple((z, 0, 0) for z in range(130))
    source = np.arange(130, dtype=np.uint8).reshape(130, 1, 1)
    _write_group(source_path, {"0": source}, chunks=(1, 1, 1))
    kwargs = {
        "volume_path": str(source_path),
        "volume_scale": 0,
        "volume_auth_json": None,
        "output_path": output_path,
        "chunk_ids_by_scale": {0: chunk_ids},
        "worker_count": 1,
        "tqdm_desc": "journal-test",
        "overwrite": False,
        "recompress": "fast",
    }

    zattrs_writes = 0
    orig_write_progress = download_required_zarr_chunks._write_progress

    def count_write_progress(path, completed):
        nonlocal zattrs_writes
        zattrs_writes += 1
        return orig_write_progress(path, completed)

    with patch.object(
        download_required_zarr_chunks,
        "_write_progress",
        side_effect=count_write_progress,
    ):
        stats = download_required_zarr_chunks.copy_chunks_to_output(**kwargs)

    assert stats == {
        "copied_counts_by_scale": {0: 130},
        "existing_counts_by_scale": {0: 0},
    }
    # Checkpoints go to the append-only journal; .zattrs is rewritten only once on exit.
    assert zattrs_writes == 1
    journal_path = download_required_zarr_chunks._progress_journal_path(output_path)
    assert not journal_path.exists()
    progress = open_group(output_path).attrs[download_required_zarr_chunks.DOWNLOAD_PROGRESS_ATTR]
    assert progress == {
        "format": download_required_zarr_chunks.DOWNLOAD_PLAN_FORMAT,
        "completed_chunk_ids_by_scale": {"0": [list(cid) for cid in chunk_ids]},
    }

    # Simulate a legacy .zattrs-only interrupted state (no journal file) resuming cleanly.
    root = create_group(output_path, auth=None)
    root.attrs[download_required_zarr_chunks.DOWNLOAD_PROGRESS_ATTR] = {
        "format": download_required_zarr_chunks.DOWNLOAD_PLAN_FORMAT,
        "completed_chunk_ids_by_scale": {"0": [[0, 0, 0], [1, 0, 0]]},
    }
    # Simulate a mid-run SIGKILL after flushing one journal batch + an unterminated trailing line.
    journal_path.write_text(
        json.dumps(
            {
                "format": download_required_zarr_chunks.DOWNLOAD_PLAN_FORMAT,
                "scale": 0,
                "chunks": [[2, 0, 0], [3, 0, 0]],
            }
        )
        + '\n{"format":"vesuvius-ink-sparse-download-v1","scale":0,"chunks":[[4,0,0]',
        encoding="utf-8",
    )
    resumed = download_required_zarr_chunks.copy_chunks_to_output(**kwargs)
    assert resumed == {
        "copied_counts_by_scale": {0: 126},
        "existing_counts_by_scale": {0: 4},
    }
    assert not journal_path.exists()
    final_progress = open_group(output_path).attrs[
        download_required_zarr_chunks.DOWNLOAD_PROGRESS_ATTR
    ]
    assert final_progress["completed_chunk_ids_by_scale"]["0"] == [list(cid) for cid in chunk_ids]

    # Unplanned chunk IDs in the journal must be rejected.
    journal_path.write_text(
        json.dumps(
            {
                "format": download_required_zarr_chunks.DOWNLOAD_PLAN_FORMAT,
                "scale": 0,
                "chunks": [[999, 0, 0]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unplanned chunks"):
        download_required_zarr_chunks.copy_chunks_to_output(**kwargs)


def test_downloader_progress_journal_truncates_torn_utf8_tail_before_append(
    tmp_path: Path,
) -> None:
    journal_path = tmp_path / download_required_zarr_chunks.DOWNLOAD_PROGRESS_JOURNAL_FILENAME
    planned = {0: {(0, 0, 0), (1, 0, 0), (2, 0, 0)}}
    valid_prefix = (
        json.dumps(
            {
                "format": download_required_zarr_chunks.DOWNLOAD_PLAN_FORMAT,
                "scale": 0,
                "chunks": [[0, 0, 0]],
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    # Simulate a torn write leaving an unterminated fragment with invalid UTF-8 bytes.
    torn_tail = b'{"format":"vesuvius-ink-sparse-download-v1","scale":0,"chunks":[[1,0,0]\xff\xfe'
    journal_path.write_bytes(valid_prefix + torn_tail)

    completed = {0: set()}
    download_required_zarr_chunks._replay_progress_journal(
        journal_path,
        planned=planned,
        completed=completed,
    )
    assert completed == {0: {(0, 0, 0)}}
    assert journal_path.read_bytes() == valid_prefix

    # Appending after replay must produce clean JSONL that replays across a second crash.
    download_required_zarr_chunks._append_progress_journal(
        journal_path,
        0,
        [(1, 0, 0), (2, 0, 0)],
    )
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["chunks"] for line in lines] == [[[0, 0, 0]], [[1, 0, 0], [2, 0, 0]]]

    completed_second = {0: set()}
    download_required_zarr_chunks._replay_progress_journal(
        journal_path,
        planned=planned,
        completed=completed_second,
    )
    assert completed_second == planned
