from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tifffile
from vc_reader.reader import open_group

from vesuvius.ink_detection.preprocessing import (
    create_label_zarrs as create_label_zarrs_module,
)
from vesuvius.ink_detection.preprocessing.create_label_zarrs import (
    DEFAULT_LABEL_SLICE,
    write_label_pyramid,
    convert_image,
    find_target_images,
    main,
    parse_target_image,
)


def _zarr_format(path: Path) -> int:
    metadata = path / ".zgroup"
    assert metadata.is_file()
    import json

    return int(json.loads(metadata.read_text())["zarr_format"])


def test_label_image_names_share_segment_vocabulary_and_accept_png(tmp_path):
    paths = [
        tmp_path / "Segment-A_InkLabels.TIFF",
        tmp_path / "segment-a_supervision_mask_v3.png",
        tmp_path / "segment-a_validation_mask.tif",
    ]
    for path in paths:
        path.touch()

    assert parse_target_image(paths[0]) == {
        "prefix": "Segment-A",
        "label_kind": "inklabels",
        "version_num": None,
        "extension": ".TIFF",
    }
    assert parse_target_image(paths[1])["version_num"] == 3
    assert parse_target_image(paths[2])["label_kind"] == "validation_mask"
    padded_version = tmp_path / "segment-a_inklabels_v01.tif"
    padded_version.touch()
    assert parse_target_image(padded_version)["version_num"] == 1
    assert parse_target_image(tmp_path / "missing_inklabels.tif") is None


def test_discovery_is_stable_skips_zarr_trees_and_adds_one_composite(tmp_path):
    segment = tmp_path / "segment-a"
    segment.mkdir()
    labels = [
        segment / "segment-a_inklabels.tif",
        segment / "segment-a_supervision_mask.tif",
    ]
    composites = [
        segment / "segment-a_composite-b.tif",
        segment / "segment-a_max-a.tif",
    ]
    for path in [*labels, *composites]:
        path.touch()
    hidden = segment / "old.zarr"
    hidden.mkdir()
    (hidden / "inside_inklabels.tif").touch()

    assert find_target_images(tmp_path) == [
        labels[0],
        labels[1],
        composites[0],
    ]


def test_label_and_composite_pyramids_keep_nearest_and_mean_rounding(tmp_path):
    image_YX = np.array(
        [[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.uint8
    )
    write_label_pyramid(image_YX, tmp_path / "nearest.zarr", levels=2)
    write_label_pyramid(image_YX, tmp_path / "mean.zarr", levels=2, downsample_mode="mean")
    nearest = open_group(tmp_path / "nearest.zarr")
    mean = open_group(tmp_path / "mean.zarr")

    assert nearest["0"].shape == (65, 3, 3)
    np.testing.assert_array_equal(nearest["0"][DEFAULT_LABEL_SLICE], image_YX)
    np.testing.assert_array_equal(
        nearest["1"][DEFAULT_LABEL_SLICE], np.array([[0, 2], [6, 8]])
    )
    np.testing.assert_array_equal(
        mean["1"][DEFAULT_LABEL_SLICE], np.array([[2, 4], [6, 8]])
    )
    assert np.count_nonzero(nearest["1"][:DEFAULT_LABEL_SLICE]) == 0


def test_conversion_writes_v2_ome_metadata_and_preserves_skip_overwrite(tmp_path):
    label_path = tmp_path / "segment-a_inklabels.tif"
    first_YX = np.arange(35, dtype=np.uint8).reshape(5, 7)
    tifffile.imwrite(label_path, first_YX)

    first = convert_image(label_path, levels=3)
    output = label_path.with_suffix(".zarr")
    assert first["status"] == "written"
    assert _zarr_format(output) == 2
    group = open_group(output)
    assert sorted(group.array_keys()) == ["0", "1", "2"]
    assert group.attrs["multiscales"][0]["axes"] == [
        {"name": "z", "type": "space"},
        {"name": "y", "type": "space"},
        {"name": "x", "type": "space"},
    ]
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], first_YX)
    assert group["0"].attrs["_ARRAY_DIMENSIONS"] == ["z", "y", "x"]

    replacement_YX = np.full((5, 7), 99, dtype=np.uint8)
    tifffile.imwrite(label_path, replacement_YX)
    assert convert_image(label_path, levels=3)["status"] == "skipped"
    np.testing.assert_array_equal(
        open_group(output)["0"][DEFAULT_LABEL_SLICE], first_YX
    )

    assert convert_image(label_path, levels=3, overwrite=True)["status"] == "written"
    np.testing.assert_array_equal(
        open_group(output)["0"][DEFAULT_LABEL_SLICE],
        replacement_YX,
    )


def test_tiled_tiff_streaming_matches_flat_image(tmp_path):
    label_path = tmp_path / "segment-a_supervision_mask.tif"
    image_YX = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    tifffile.imwrite(label_path, image_YX, tile=(16, 16))

    result = convert_image(label_path, levels=2)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)
    np.testing.assert_array_equal(
        group["1"][DEFAULT_LABEL_SLICE], image_YX[::2, ::2]
    )


def test_striped_tiff_streaming_matches_flat_image(tmp_path):
    """A plain ``tifffile.imwrite`` with no ``tile=`` writes a striped TIFF --
    this is the input shape #1231's second half reports OOMing on, because the
    old streaming gate checked only ``page.is_tiled``.
    """
    label_path = tmp_path / "segment-a_validation_mask.tif"
    image_YX = np.arange(64 * 96, dtype=np.uint16).reshape(64, 96)
    tifffile.imwrite(label_path, image_YX)  # no tile= -> striped by default

    with tifffile.TiffFile(label_path) as tif:
        assert not tif.pages[0].is_tiled, "fixture must actually be striped"

    result = convert_image(label_path, levels=2)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)
    np.testing.assert_array_equal(
        group["1"][DEFAULT_LABEL_SLICE], image_YX[::2, ::2]
    )


@pytest.mark.parametrize("compression", ["lzw", "deflate", "packbits"])
def test_striped_tiff_streaming_covers_common_codecs(tmp_path, compression):
    """Block decode must round-trip for every codec the streaming path
    claims to support, not just uncompressed strips."""
    label_path = tmp_path / f"segment-a_{compression}_supervision_mask.tif"
    image_YX = np.random.default_rng(0).integers(
        0, 255, size=(80, 120), dtype=np.uint8
    )
    tifffile.imwrite(label_path, image_YX, compression=compression)

    result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)


def test_jpeg_tiff_streams(tmp_path):
    """Every codec the reader decodes streams: it needs no per-codec gate."""
    label_path = tmp_path / "segment-a_jpeg_inklabels.tif"
    image_YX = np.random.default_rng(1).integers(
        0, 255, size=(64, 64), dtype=np.uint8
    )
    tifffile.imwrite(label_path, image_YX, compression="jpeg")

    result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    # JPEG is lossy, so this is a sanity check on shape/dtype, not exact
    # pixel equality.
    assert group["0"][DEFAULT_LABEL_SLICE].shape == image_YX.shape


def test_one_row_strip_streams_correctly(tmp_path):
    """A strip containing exactly one row must not lose its row axis.

    ``page.decode`` returns ``(depth, rows, columns, samples)``; when
    ``rows == 1`` that is ``(1, 1, width, 1)``, and squeezing it drops the row
    axis to give ``(width,)`` -- which the 2D guard then rejects with
    ``ValueError``. This arises whenever ``height % rowsperstrip == 1`` (only
    the final strip is affected) or ``rowsperstrip == 1`` (every strip is).
    Tiles cannot hit it, because TIFF tile heights are multiples of 16, which
    is why the old ``is_tiled`` gate hid it.

    These files converted before this PR, slowly, through the in-memory path,
    so a crash here would be a regression.
    """
    label_path = tmp_path / "segment-a_validation_mask.tif"
    # 65 rows at 32 per strip -> strips of 32, 32, 1. The last strip is the
    # one that decodes as (1, 1, width, 1).
    image_YX = np.arange(65 * 48, dtype=np.uint16).reshape(65, 48)
    tifffile.imwrite(label_path, image_YX, rowsperstrip=32)

    with tifffile.TiffFile(label_path) as tif:
        page = tif.pages[0]
        assert not page.is_tiled, "fixture must actually be striped"
        assert page.chunked[0] == 3, "fixture must have a one-row final strip"

    result = convert_image(label_path, levels=2)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)
    np.testing.assert_array_equal(
        group["1"][DEFAULT_LABEL_SLICE], image_YX[::2, ::2]
    )


def test_every_strip_one_row_streams_correctly(tmp_path):
    """``rowsperstrip=1`` makes every strip a one-row strip, not just the last.

    Separate from the case above because it exercises the same decode shape on
    every block rather than only the remainder, and because a writer that
    produces it does so for every image it writes, not by accident of height.
    """
    label_path = tmp_path / "segment-a_validation_mask.tif"
    image_YX = np.arange(24 * 40, dtype=np.uint16).reshape(24, 40)
    tifffile.imwrite(label_path, image_YX, rowsperstrip=1)

    with tifffile.TiffFile(label_path) as tif:
        assert tif.pages[0].chunked[0] == 24, "fixture must be one row per strip"

    result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)


def test_tiled_input_streams_regardless_of_page_count_and_codec(tmp_path):
    """Tiled input streamed unconditionally before this PR; it still must.

    The first version of this change gated *both* tiled and striped input on a
    single-page check and a codec whitelist. That silently sent tiled
    multi-page files, and tiled files using a codec outside the whitelist,
    back to the in-memory path they had always been exempt from -- which is
    the allocation #1231 reports. Both are regressions rather than new
    behaviour, so they are asserted here explicitly.
    """
    multipage_path = tmp_path / "segment-a_multipage_supervision_mask.tif"
    volume_ZYX = np.random.default_rng(2).integers(
        0, 2, size=(5, 32, 48), dtype=np.uint8
    )
    tifffile.imwrite(multipage_path, volume_ZYX, tile=(16, 16))
    with tifffile.TiffFile(multipage_path) as tif:
        assert len(tif.pages) == 5, "fixture must actually be multi-page"
        assert tif.pages[0].is_tiled, "fixture must actually be tiled"

    result = convert_image(multipage_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(multipage_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(
        group["0"][DEFAULT_LABEL_SLICE], volume_ZYX[0]
    )

    zstd_path = tmp_path / "segment-b_supervision_mask.tif"
    image_YX = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    tifffile.imwrite(zstd_path, image_YX, tile=(16, 16), compression="zstd")
    with tifffile.TiffFile(zstd_path) as tif:
        page = tif.pages[0]
        assert page.is_tiled, "fixture must actually be tiled"

    result = convert_image(zstd_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(zstd_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)


@pytest.mark.parametrize(
    "name,shape,layout",
    [
        ("whole_image_strip", (2049, 3073), {}),
        ("strip_1024", (2049, 2051), {"rowsperstrip": 1024}),
        ("tiled", (2048, 2048), {"tile": (256, 256)}),
    ],
)
def test_streaming_decodes_each_source_chunk_exactly_once(
    tmp_path, monkeypatch, name, shape, layout
):
    """The streaming writer must not re-decode a source chunk.

    Iterating destination blocks and decoding every intersecting source chunk
    is correct but pathological for striped input: a strip spans the full
    width, so it is decoded once per horizontal destination block. A default
    uncompressed ``tifffile.imwrite`` writes ONE whole-image strip, which was
    once decoded once per destination block -- 12 times for the 2049x3073 case
    below, and 416 times for the 16125x25690 image in #1231.

    This is invisible to a correctness test: the old code produced byte-exact
    output while doing all that redundant work. Assert the decode count
    directly instead.
    """
    label_path = tmp_path / f"segment-a_{name}_supervision_mask.tif"
    height, width = shape
    image_YX = (
        np.arange(height * width, dtype=np.int64) % 251
    ).reshape(height, width).astype(np.uint8)
    tifffile.imwrite(label_path, image_YX, compression="lzw", **layout)

    with tifffile.TiffFile(label_path) as tif:
        expected_decodes = tif.pages[0].chunked[0] * tif.pages[0].chunked[1]

    decodes = []
    real_open = create_label_zarrs_module.images.open

    class _Counting:
        def __init__(self, *args, **kwargs):
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            return self.reader

        def __exit__(self, *exc):
            decodes.append(self.reader.stats()["decoded_cache"]["misses"])
            self.reader.close()

    monkeypatch.setattr(create_label_zarrs_module.images, "open", _Counting)
    result = convert_image(label_path, levels=1)

    assert result["streamed_tiled_tiff"] == "true"
    assert max(decodes) == expected_decodes, (
        f"{name}: decoded {max(decodes)} times for {expected_decodes} source "
        f"chunks; each chunk must be decoded exactly once"
    )

    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], image_YX)


def test_label_command_reports_failure_and_cli_module_help(tmp_path, capsys):
    bad = tmp_path / "bad_inklabels.tif"
    bad.write_bytes(b"not a tiff")
    assert main([str(tmp_path), "--workers", "1", "--levels", "2"]) == 1
    output = capsys.readouterr().out
    assert "1 failed" in output
    assert f"ERROR {bad}" in output

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "vesuvius.ink_detection.preprocessing.create_label_zarrs",
            "-h",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "--overwrite" in completed.stdout


def test_label_command_rerun_counts_existing_output_as_skipped(tmp_path, capsys):
    label_path = tmp_path / "segment-a_inklabels.png"
    import cv2

    assert cv2.imwrite(
        str(label_path), np.array([[0, 255], [255, 0]], dtype=np.uint8)
    )
    assert main([str(tmp_path), "--workers", "1", "--levels", "1"]) == 0
    assert main([str(tmp_path), "--workers", "1", "--levels", "1"]) == 0
    assert "0 written, 1 skipped, 0 failed" in capsys.readouterr().out


def test_label_command_validates_scan_root(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Root folder does not exist"):
        main([str(missing)])
    file_path = tmp_path / "file"
    file_path.touch()
    with pytest.raises(NotADirectoryError, match="Root path is not a directory"):
        main([str(file_path)])


def test_multipage_striped_tiff_converts_page_one_and_warns(tmp_path, caplog):
    """A multi-page striped TIFF used to become a (pages, height) zarr (#1738).

    tifffile.imread stacks the pages and the channel squeeze then takes the
    page axis for height. The converter now reads page 1 explicitly, so the
    label keeps its (height, width), and it says which pages it ignored.
    """
    label_path = tmp_path / "segment-a_multipage_supervision_mask.tif"
    volume_ZYX = np.random.default_rng(3).integers(
        0, 2, size=(5, 20, 30), dtype=np.uint8
    )
    tifffile.imwrite(label_path, volume_ZYX)  # striped, 5 pages
    with tifffile.TiffFile(label_path) as tif:
        assert len(tif.pages) == 5, "fixture must actually be multi-page"
        assert not tif.pages[0].is_tiled, "fixture must actually be striped"

    with caplog.at_level("WARNING"):
        result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    converted = group["0"][DEFAULT_LABEL_SLICE]
    assert converted.shape == (20, 30), "page count must not become the height"
    np.testing.assert_array_equal(converted, volume_ZYX[0])
    assert "has 5 pages; converting page 1 only" in caplog.text


def test_multipage_tiled_tiff_streams_page_one_and_warns(tmp_path, caplog):
    """The tiled streaming path always converted page 1; now it says so."""
    label_path = tmp_path / "segment-a_multipage_supervision_mask.tif"
    volume_ZYX = np.random.default_rng(4).integers(
        0, 2, size=(5, 32, 48), dtype=np.uint8
    )
    tifffile.imwrite(label_path, volume_ZYX, tile=(16, 16))
    with caplog.at_level("WARNING"):
        result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    np.testing.assert_array_equal(group["0"][DEFAULT_LABEL_SLICE], volume_ZYX[0])
    assert "has 5 pages; converting page 1 only" in caplog.text


def test_single_page_tiff_conversion_is_unchanged_and_silent(tmp_path, caplog):
    label_path = tmp_path / "segment-a_supervision_mask.tif"
    image_YX = np.random.default_rng(5).integers(0, 2, size=(20, 30), dtype=np.uint8)
    tifffile.imwrite(label_path, image_YX, compression="jpeg")
    with caplog.at_level("WARNING"):
        result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    assert group["0"][DEFAULT_LABEL_SLICE].shape == (20, 30)
    assert "converting page 1 only" not in caplog.text


def test_pyramid_sub_ifds_are_not_extra_pages(tmp_path, caplog):
    """libvips/QuPath-style pyramids keep reduced levels as subfiletype=1 IFDs.

    ``tifffile.imread`` already returned the base level for those, so the
    output is unchanged and no multi-page warning is due.
    """
    label_path = tmp_path / "segment-a_supervision_mask.tif"
    base_YX = np.random.default_rng(6).integers(0, 2, size=(64, 64), dtype=np.uint8)
    with tifffile.TiffWriter(label_path) as writer:
        writer.write(base_YX, compression="jpeg")
        writer.write(base_YX[::2, ::2], subfiletype=1, compression="jpeg")
    with tifffile.TiffFile(label_path) as tif:
        assert len(tif.pages) == 2 and tif.pages[1].subfiletype & 1

    with caplog.at_level("WARNING"):
        result = convert_image(label_path, levels=1)
    assert result["streamed_tiled_tiff"] == "true"
    group = open_group(label_path.with_suffix(".zarr"))
    assert group["0"][DEFAULT_LABEL_SLICE].shape == (64, 64)
    assert "converting page 1 only" not in caplog.text


def test_two_page_tiff_warning_names_the_one_ignored_page(tmp_path, caplog):
    label_path = tmp_path / "segment-a_two_supervision_mask.tif"
    volume_ZYX = np.random.default_rng(7).integers(0, 2, size=(2, 20, 30), dtype=np.uint8)
    tifffile.imwrite(label_path, volume_ZYX)
    with tifffile.TiffFile(label_path) as tif:
        assert len(tif.pages) == 2, "fixture must actually be two pages"
    with caplog.at_level("WARNING"):
        convert_image(label_path, levels=1)
    assert "has 2 pages; converting page 1 only (page 2 is ignored)" in caplog.text


def test_conversion_refuses_masks_from_an_interrupted_vc3d_save(tmp_path):
    import hashlib
    import json

    old_ink = tmp_path / "old_ink.tif"
    tifffile.imwrite(old_ink, np.zeros((4, 4), dtype=np.uint8))
    new_ink = tmp_path / "new_ink.tif"
    tifffile.imwrite(new_ink, np.full((4, 4), 255, dtype=np.uint8))
    ink = tmp_path / "seg_inklabels.tif"
    ink.write_bytes(old_ink.read_bytes())

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # The save put a new supervision mask in place but stopped before the ink.
    supervision = tmp_path / "seg_supervision_mask.tif"
    tifffile.imwrite(supervision, np.full((4, 4), 255, dtype=np.uint8))
    record = {
        "schema": "vc3d.ink_labels.saving/1",
        "sidecar": {
            "files": {
                "inklabels": {"sha256": sha(new_ink)},
                "supervision_mask": {"sha256": sha(supervision)},
            }
        },
        "replaces": {"inklabels": {"sha256": sha(old_ink)}, "supervision_mask": {"sha256": None}},
    }
    (tmp_path / "seg_inklabels.json.saving").write_text(json.dumps(record))

    with pytest.raises(ValueError, match="interrupted VC3D save"):
        convert_image(ink)
    assert not (tmp_path / "seg_inklabels.zarr").exists()


def _write_vc3d_manifest(directory: Path, prefix: str = "seg") -> None:
    """Write the sidecar VC3D writes last: every mask kind with its SHA-256."""
    import hashlib
    import json

    files = {}
    for kind in ("inklabels", "supervision_mask", "validation_mask"):
        path = directory / f"{prefix}_{kind}.tif"
        files[kind] = (
            {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if path.is_file()
            else None
        )
    (directory / f"{prefix}_inklabels.json").write_text(
        json.dumps({"schema": "vc3d.ink_labels/1", "files": files})
    )


def _vc3d_store(directory: Path, ink_value: int, supervised_at: tuple[int, int]) -> None:
    """Write one VC3D save: ink everywhere ink_value, one supervised pixel."""
    tifffile.imwrite(
        directory / "seg_inklabels.tif", np.full((16, 16), ink_value, dtype=np.uint8)
    )
    supervision = np.zeros((16, 16), dtype=np.uint8)
    supervision[supervised_at] = 255
    tifffile.imwrite(directory / "seg_supervision_mask.tif", supervision)
    _write_vc3d_manifest(directory)


def test_vc3d_save_during_conversion_publishes_no_mixed_set(tmp_path, monkeypatch):
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    inputs = find_target_images(tmp_path)
    assert [path.name for path in inputs] == [
        "seg_inklabels.tif",
        "seg_supervision_mask.tif",
    ]
    real_convert = create_label_zarrs_module.convert_image
    calls = []

    def convert_then_save(path, **kwargs):
        result = real_convert(path, **kwargs)
        calls.append(path)
        if len(calls) == 1:
            # VC3D completes a save after the first file is converted.
            _vc3d_store(tmp_path, 2, (12, 12))
        return result

    monkeypatch.setattr(create_label_zarrs_module, "convert_image", convert_then_save)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=True)
    errors = list(outcome["errors"])
    assert {Path(error["input"]).name for error in errors} == {
        "seg_inklabels.tif",
        "seg_supervision_mask.tif",
    }
    assert not any(result["status"] == "written" for result in outcome["results"])
    assert sorted(path.name for path in tmp_path.iterdir() if "zarr" in path.name) == []

    # Converting again reads the one settled save.
    monkeypatch.setattr(create_label_zarrs_module, "convert_image", real_convert)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=True)
    assert list(outcome["errors"]) == []
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    supervision = open_group(tmp_path / "seg_supervision_mask.zarr")["0"][
        DEFAULT_LABEL_SLICE
    ]
    assert int(ink[3, 3]) == 2 and supervision[12, 12] == 255
    assert int(supervision.sum()) == 255


def test_vc3d_label_zarrs_record_their_generation(tmp_path):
    from vesuvius.ink_detection.data.segment import (
        recorded_vc3d_generation,
        vc3d_label_generation,
    )

    _vc3d_store(tmp_path, 1, (3, 3))
    generation = vc3d_label_generation(tmp_path / "seg_inklabels.tif")
    assert generation is not None
    for name in ("seg_inklabels.tif", "seg_supervision_mask.tif"):
        assert convert_image(tmp_path / name, levels=2)["status"] == "written"
        output = (tmp_path / name).with_suffix(".zarr")
        assert recorded_vc3d_generation(output) == generation
        assert open_group(output).attrs["multiscales"][0]["name"] == output.stem
    assert not [path for path in tmp_path.iterdir() if "converting" in path.name]

    # TIFFs without a VC3D sidecar convert as before, with no generation.
    plain = tmp_path / "plain"
    plain.mkdir()
    tifffile.imwrite(plain / "plain_inklabels.tif", np.ones((4, 4), dtype=np.uint8))
    assert convert_image(plain / "plain_inklabels.tif", levels=2)["status"] == "written"
    assert recorded_vc3d_generation(plain / "plain_inklabels.zarr") is None


def test_vc3d_set_publishes_all_masks_or_keeps_the_previous_ones(tmp_path, monkeypatch):
    import os

    from vesuvius.ink_detection.data.segment import recorded_vc3d_generation
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    inputs = find_target_images(tmp_path)
    assert list(run_conversion(inputs, workers=1, levels=2, overwrite=True)["errors"]) == []
    first = recorded_vc3d_generation(tmp_path / "seg_inklabels.zarr")

    # A newer save whose publication fails after the first Zarr is installed.
    _vc3d_store(tmp_path, 2, (12, 12))
    real_replace = os.replace
    installs = []

    def failing_replace(source, destination):
        if ".converting-" in Path(source).name:
            installs.append(destination)
            if len(installs) == 2:
                raise OSError("disk full")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", failing_replace)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=True)
    monkeypatch.setattr(os, "replace", real_replace)
    assert len(list(outcome["errors"])) == 2
    assert not any(result["status"] == "written" for result in outcome["results"])
    # Both masks are still the first save's, and nothing is left behind.
    for name in ("seg_inklabels.zarr", "seg_supervision_mask.zarr"):
        assert recorded_vc3d_generation(tmp_path / name) == first
    assert sorted(path.name for path in tmp_path.iterdir() if path.name.startswith(".")) == []
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[3, 3]) == 1


def test_retry_without_overwrite_refuses_outputs_of_an_older_vc3d_save(tmp_path, capsys):
    from vesuvius.ink_detection.data.segment import recorded_vc3d_generation
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    inputs = find_target_images(tmp_path)
    assert list(run_conversion(inputs, workers=1, levels=2, overwrite=False)["errors"]) == []
    first = recorded_vc3d_generation(tmp_path / "seg_inklabels.zarr")
    # A new save, and only part of the earlier conversion left in place.
    _vc3d_store(tmp_path, 2, (12, 12))
    import shutil

    shutil.rmtree(tmp_path / "seg_supervision_mask.zarr")

    # Without --overwrite the old ink Zarr is not kept beside a new
    # supervision mask: the run fails and publishes nothing.
    assert main([str(tmp_path), "--workers", "1", "--levels", "2"]) == 1
    assert "--overwrite" in capsys.readouterr().out
    assert recorded_vc3d_generation(tmp_path / "seg_inklabels.zarr") == first
    assert not (tmp_path / "seg_supervision_mask.zarr").exists()

    # With --overwrite both come from the new save.
    assert main([str(tmp_path), "--workers", "1", "--levels", "2", "--overwrite"]) == 0
    second = recorded_vc3d_generation(tmp_path / "seg_inklabels.zarr")
    assert second != first
    assert recorded_vc3d_generation(tmp_path / "seg_supervision_mask.zarr") == second

    # A retry of the settled save skips its outputs, as for any label.
    assert main([str(tmp_path), "--workers", "1", "--levels", "2"]) == 0
    assert "0 written, 2 skipped, 0 failed" in capsys.readouterr().out


def test_v1_vc3d_export_with_a_tiff_validation_mask_converts_as_one_set(tmp_path):
    from vesuvius.ink_detection.data.segment import (
        recorded_vc3d_generation,
        recorded_vc3d_label_kinds,
    )
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(tmp_path / "seg_validation_mask.tiff", validation)
    inputs = find_target_images(tmp_path)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    assert sum(result["status"] == "written" for result in outcome["results"]) == 3
    outputs = [
        tmp_path / f"seg_{kind}.zarr"
        for kind in ("inklabels", "supervision_mask", "validation_mask")
    ]
    assert len({recorded_vc3d_generation(path) for path in outputs}) == 1
    for path in outputs:
        assert recorded_vc3d_label_kinds(path) == [
            "inklabels",
            "supervision_mask",
            "validation_mask",
        ]


def test_masks_are_decoded_from_the_bytes_their_vc3d_save_names(tmp_path, monkeypatch):
    """Save, undo, save again while a mask is decoded: the Zarr is still that save's."""
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    supervision_path = tmp_path / "seg_supervision_mask.tif"
    first_save = supervision_path.read_bytes()
    edited = np.zeros((16, 16), dtype=np.uint8)
    edited[12, 12] = 255
    other = tmp_path / "other"
    other.mkdir()
    tifffile.imwrite(other / "edited.tif", edited)
    edited_save = (other / "edited.tif").read_bytes()

    inputs = find_target_images(tmp_path)
    real_open = create_label_zarrs_module.images.open
    real_levels = create_label_zarrs_module._write_levels_above_zero
    swap = {"state": "waiting"}

    def open_during_edit(path, *args, **kwargs):
        # An edit is saved over the supervision mask as it is decoded...
        if swap["state"] == "waiting" and "supervision" in Path(path).name:
            supervision_path.write_bytes(edited_save)
            swap["state"] = "edited"
        return real_open(path, *args, **kwargs)

    def levels_after_undo(*args, **kwargs):
        # ...and undone, putting the save's bytes back, before any recheck.
        if swap["state"] == "edited":
            supervision_path.write_bytes(first_save)
            swap["state"] = "undone"
        return real_levels(*args, **kwargs)

    monkeypatch.setattr(create_label_zarrs_module.images, "open", open_during_edit)
    monkeypatch.setattr(create_label_zarrs_module, "_write_levels_above_zero", levels_after_undo)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=True)
    assert swap["state"] == "undone"
    assert list(outcome["errors"]) == []

    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    supervision = open_group(tmp_path / "seg_supervision_mask.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[3, 3]) == 1
    # The supervision mask is the save's, not the edit that was undone.
    assert int(supervision[3, 3]) == 255
    assert int(supervision[12, 12]) == 0
    assert not [path for path in tmp_path.iterdir() if "snapshot" in path.name]


def test_a_mask_saved_after_the_folder_scan_is_converted_or_the_run_fails(tmp_path):
    from vesuvius.ink_detection.data.segment import recorded_vc3d_label_kinds
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    inputs = find_target_images(tmp_path)
    assert len(inputs) == 2
    # The first validation mark: VC3D saves a validation mask after the scan.
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(tmp_path / "seg_validation_mask.tif", validation)
    _write_vc3d_manifest(tmp_path)

    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    kinds = ["inklabels", "supervision_mask", "validation_mask"]
    for kind in kinds:
        output = tmp_path / f"seg_{kind}.zarr"
        assert output.exists(), output
        assert recorded_vc3d_label_kinds(output) == kinds

    # The manifest decides what the save holds, not the files present: with
    # the validation mask gone from disk, the run fails rather than
    # reporting the save's other two outputs as complete.
    import shutil

    shutil.rmtree(tmp_path / "seg_validation_mask.zarr")
    (tmp_path / "seg_validation_mask.tif").rename(tmp_path / "moved.tif")
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=False)
    errors = list(outcome["errors"])
    assert {Path(error["input"]).name for error in errors} >= {"seg_validation_mask.tif"}
    assert not (tmp_path / "seg_validation_mask.zarr").exists()


def test_conversion_trusts_only_a_complete_vc3d_manifest(tmp_path):
    _vc3d_store(tmp_path, 1, (3, 3))
    (tmp_path / "seg_inklabels.json").write_text('{"schema": "vc3d.ink_labels/1"}')
    with pytest.raises(ValueError, match="not a complete VC3D label manifest"):
        convert_image(tmp_path / "seg_inklabels.tif", levels=2)
    assert not (tmp_path / "seg_inklabels.zarr").exists()


def _first_vc3d_save(directory: Path) -> None:
    """VC3D's first save over plain label TIFFs: new supervision, a validation mask."""
    supervision = np.zeros((16, 16), dtype=np.uint8)
    supervision[12, 12] = 255
    tifffile.imwrite(directory / "seg_supervision_mask.tif", supervision)
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(directory / "seg_validation_mask.tif", validation)
    _write_vc3d_manifest(directory)


def _plain_labels(directory: Path) -> None:
    tifffile.imwrite(directory / "seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    supervision = np.zeros((16, 16), dtype=np.uint8)
    supervision[3, 3] = 255
    tifffile.imwrite(directory / "seg_supervision_mask.tif", supervision)


def _assert_one_complete_vc3d_set(directory: Path) -> None:
    from vesuvius.ink_detection.data.segment import (
        recorded_vc3d_generation,
        recorded_vc3d_label_kinds,
    )

    kinds = ["inklabels", "supervision_mask", "validation_mask"]
    outputs = [directory / f"seg_{kind}.zarr" for kind in kinds]
    assert all(path.exists() for path in outputs)
    assert len({recorded_vc3d_generation(path) for path in outputs}) == 1
    assert all(recorded_vc3d_label_kinds(path) == kinds for path in outputs)


def test_a_first_vc3d_save_during_a_one_worker_conversion_publishes_nothing(
    tmp_path, monkeypatch
):
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _plain_labels(tmp_path)
    inputs = find_target_images(tmp_path)
    real_convert = create_label_zarrs_module.convert_image
    calls = []

    def convert_then_first_save(path, **kwargs):
        result = real_convert(path, **kwargs)
        calls.append(path)
        if len(calls) == 1:
            _first_vc3d_save(tmp_path)
        return result

    monkeypatch.setattr(create_label_zarrs_module, "convert_image", convert_then_first_save)
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=False)
    # The run decided the folder was plain TIFFs; it cannot publish that set
    # once VC3D has saved over it.
    assert list(outcome["errors"])
    assert not [path for path in tmp_path.iterdir() if path.suffix == ".zarr"]
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".")]

    monkeypatch.setattr(create_label_zarrs_module, "convert_image", real_convert)
    outcome = run_conversion(find_target_images(tmp_path), workers=1, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    _assert_one_complete_vc3d_set(tmp_path)


def test_a_first_vc3d_save_during_a_four_worker_conversion_publishes_nothing(
    tmp_path, monkeypatch
):
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _plain_labels(tmp_path)
    inputs = find_target_images(tmp_path)
    real_plan = create_label_zarrs_module._vc3d_work

    def plan_then_first_save(*args, **kwargs):
        # The save lands after the run decided what it converts, before any
        # worker reads a file.
        planned = real_plan(*args, **kwargs)
        _first_vc3d_save(tmp_path)
        return planned

    monkeypatch.setattr(create_label_zarrs_module, "_vc3d_work", plan_then_first_save)
    outcome = run_conversion(inputs, workers=4, levels=2, overwrite=False)
    assert list(outcome["errors"])
    assert not [path for path in tmp_path.iterdir() if path.suffix == ".zarr"]

    monkeypatch.setattr(create_label_zarrs_module, "_vc3d_work", real_plan)
    outcome = run_conversion(find_target_images(tmp_path), workers=4, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    _assert_one_complete_vc3d_set(tmp_path)


def test_cleaned_vc3d_labels_still_convert_and_interrupted_saves_are_refused(tmp_path):
    import json

    from vesuvius.ink_detection.data.segment import read_vc3d_label_set
    from vesuvius.ink_detection.preprocessing import clean_labels

    root = tmp_path / "labels"
    store = root / "seg"
    store.mkdir(parents=True)
    _vc3d_store(store, 1, (3, 3))
    before = read_vc3d_label_set(store / "seg_inklabels.tif")
    assert main([str(root), "--workers", "1", "--levels", "2"]) == 0

    # clean_labels rewrites the TIFFs and records them in the save's manifest.
    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    after = read_vc3d_label_set(store / "seg_inklabels.tif")
    assert after.generation != before.generation
    manifest = json.loads((store / "seg_inklabels.json").read_text())
    assert manifest["curated"]["from_generation"] == before.generation
    assert not (store / "seg_inklabels.json.saving").exists()
    assert main([str(root), "--workers", "1", "--levels", "2", "--overwrite"]) == 0
    from vesuvius.ink_detection.data.segment import recorded_vc3d_generation

    assert recorded_vc3d_generation(store / "seg_inklabels.zarr") == after.generation

    # A save in progress is still refused by both commands.
    (store / "seg_inklabels.json.saving").write_text("{}")
    tiff_bytes = (store / "seg_inklabels.tif").read_bytes()
    assert clean_labels.main([str(root), "--workers", "1", "--overwrite"]) == 1
    assert (store / "seg_inklabels.tif").read_bytes() == tiff_bytes
    assert main([str(root), "--workers", "1", "--levels", "2", "--overwrite"]) == 1


def test_an_uppercase_tiff_validation_mask_joins_its_v1_vc3d_save(tmp_path):
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    _vc3d_store(tmp_path, 1, (3, 3))
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(tmp_path / "seg_validation_mask.TIFF", validation)
    inputs = find_target_images(tmp_path)
    assert len(inputs) == 3
    outcome = run_conversion(inputs, workers=1, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    _assert_one_complete_vc3d_set(tmp_path)


@pytest.mark.parametrize("workers", [1, 4])
def test_an_in_progress_first_save_in_any_spelling_stops_publication(
    tmp_path, monkeypatch, workers
):
    """Seg_ images with a seg_ validation mask: the .saving record of VC3D's
    first save, spelled as VC3D spells the prefix, fails the plain set."""
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    tifffile.imwrite(tmp_path / "Seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    supervision = np.zeros((16, 16), dtype=np.uint8)
    supervision[3, 3] = 255
    tifffile.imwrite(tmp_path / "Seg_supervision_mask.tif", supervision)
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(tmp_path / "seg_validation_mask.TIFF", validation)
    inputs = find_target_images(tmp_path)
    assert len(inputs) == 3

    def first_save_in_progress() -> None:
        # The save has written its record and installed its new supervision.
        (tmp_path / "Seg_inklabels.json.saving").write_text("{}")
        edited = np.zeros((16, 16), dtype=np.uint8)
        edited[12, 12] = 255
        tifffile.imwrite(tmp_path / "Seg_supervision_mask.tif", edited)

    if workers == 1:
        real_convert = create_label_zarrs_module.convert_image
        calls = []

        def convert_then_save(path, **kwargs):
            result = real_convert(path, **kwargs)
            calls.append(path)
            if len(calls) == 1:
                first_save_in_progress()
            return result

        monkeypatch.setattr(create_label_zarrs_module, "convert_image", convert_then_save)
    else:
        real_plan = create_label_zarrs_module._vc3d_work

        def plan_then_save(*args, **kwargs):
            planned = real_plan(*args, **kwargs)
            first_save_in_progress()
            return planned

        monkeypatch.setattr(create_label_zarrs_module, "_vc3d_work", plan_then_save)
    outcome = run_conversion(inputs, workers=workers, levels=2, overwrite=False)
    assert len(list(outcome["errors"])) == 3
    assert not [path for path in tmp_path.iterdir() if path.suffix == ".zarr"]


@pytest.mark.parametrize("workers", [1, 4])
def test_same_stem_plain_images_convert_once(tmp_path, workers):
    """seg_inklabels.png and seg_inklabels.tif claim one output; as on main,
    the first in scan order is converted and the other is skipped."""
    from PIL import Image

    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(tmp_path / "seg_inklabels.png")
    tifffile.imwrite(tmp_path / "seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    tifffile.imwrite(tmp_path / "seg_supervision_mask.tif", np.full((16, 16), 255, dtype=np.uint8))
    outcome = run_conversion(find_target_images(tmp_path), workers=workers, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    assert (tmp_path / "seg_inklabels.zarr").exists()
    assert (tmp_path / "seg_supervision_mask.zarr").exists()
    skipped = [result for result in outcome["results"] if result["status"] == "skipped"]
    assert [Path(result["input"]).name for result in skipped] == ["seg_inklabels.tif"]
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == 255


def test_a_standalone_mask_in_any_case_converts_to_a_name_discovery_selects(tmp_path):
    from vesuvius.ink_detection.config import InkDataConfig
    from vesuvius.ink_detection.data.segment import discover_segment_labels
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion
    from vesuvius.ink_detection.types import Segment

    store = tmp_path / "seg"
    store.mkdir()
    _vc3d_store(store, 1, (3, 3))
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 255
    tifffile.imwrite(store / "seg_VALIDATION_MASK.TIFF", validation)
    outcome = run_conversion(find_target_images(store), workers=1, levels=2, overwrite=False)
    assert list(outcome["errors"]) == []
    assert (store / "seg_validation_mask.zarr").exists()
    assert not (store / "seg_VALIDATION_MASK.zarr").exists()
    _assert_one_complete_vc3d_set(store)

    config = InkDataConfig.from_mapping(
        {
            "mode": "flat",
            "patch_size": [3, 2, 2],
            "patch_overlap": 0.5,
            "patch_min_labeled_coverage": 0.0,
            "image_normalization": "none",
            "out_dir": str(tmp_path),
            "dataloader_workers": 1,
            "datasets": [{"segments_path": str(tmp_path), "volume_scale": 0}],
        }
    )
    segment = Segment(
        data_config=config,
        source=config.datasets[0],
        dataset_idx=0,
        segment_relpath="seg",
        segment_dir=store,
        segment_name="seg",
        image_volume="image.zarr",
    )
    discovered = discover_segment_labels(segment)
    assert discovered.validation_mask == store / "seg_validation_mask.zarr"


def _clean_store(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "labels"
    store = root / "seg"
    store.mkdir(parents=True)
    _vc3d_store(store, 1, (3, 3))
    return root, store


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cleanup_refuses_labels_vc3d_has_open(tmp_path):
    import os
    import socket
    import sys

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    # VC3D's QLockFile: pid, application name, host name. This process runs.
    (store / "seg_inklabels.lock").write_text(
        f"{os.getpid()}\n{Path(sys.executable).name}\n{socket.gethostname()}\n"
    )
    before = {path.name: _sha(path) for path in store.iterdir()}
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    after = {path.name: _sha(path) for path in store.iterdir()}
    assert after == before


def test_cleanup_keeps_a_newer_save_made_while_it_ran(tmp_path, monkeypatch):
    import json

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    manifest = (store / "seg_inklabels.json").read_text()
    ink = (store / "seg_inklabels.tif").read_bytes()
    newer = np.zeros((16, 16), dtype=np.uint8)
    newer[12, 12] = 255
    real_write = clean_labels.write_tiff
    writes = []

    def write_then_another_writer_saves(path, image):
        real_write(path, image)
        writes.append(path)
        if len(writes) == 2:
            # Another writer replaces supervision after cleanup staged both.
            tifffile.imwrite(store / "seg_supervision_mask.tif", newer)

    monkeypatch.setattr(clean_labels, "write_tiff", write_then_another_writer_saves)
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    # The newer supervision mask and everything else stay as they were.
    supervision = tifffile.imread(store / "seg_supervision_mask.tif")
    assert int(supervision[12, 12]) == 255
    assert (store / "seg_inklabels.tif").read_bytes() == ink
    assert (store / "seg_inklabels.json").read_text() == manifest
    assert not (store / "seg_inklabels.json.saving").exists()
    assert not [path for path in store.iterdir() if ".tmp-" in path.name]
    assert json.loads(manifest)["files"]["supervision_mask"]["sha256"] != _sha(
        store / "seg_supervision_mask.tif"
    )


def test_an_interrupted_cleanup_leaves_what_vc3d_needs_to_roll_it_back(tmp_path):
    import json
    import os
    import subprocess
    import sys

    root, store = _clean_store(tmp_path)
    old = {
        kind: _sha(store / f"seg_{kind}.tif") for kind in ("inklabels", "supervision_mask")
    }
    # The cleaner stops dead after installing the new ink TIFF, before the sidecar.
    script = (
        "import os, sys\n"
        "from vesuvius.ink_detection.preprocessing import clean_labels\n"
        "real = clean_labels._write_json_atomically\n"
        "def stop_before_sidecar(path, value):\n"
        "    if path.name.endswith('.json'):\n"
        "        os._exit(3)\n"
        "    real(path, value)\n"
        "clean_labels._write_json_atomically = stop_before_sidecar\n"
        "sys.exit(clean_labels.main([sys.argv[1], '--workers', '1']))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    run = subprocess.run([sys.executable, "-c", script, str(root)], env=env)
    assert run.returncode == 3

    # What VC3D's repair of an interrupted save reads: the record, each file's
    # current hash, and the .tif.prev it restores from.
    record = json.loads((store / "seg_inklabels.json.saving").read_text())
    assert record["schema"] == "vc3d.ink_labels.saving/1"
    for kind, replaced in record["replaces"].items():
        path = store / f"seg_{kind}.tif"
        new = record["sidecar"]["files"][kind]["sha256"]
        assert replaced["sha256"] == old[kind]
        assert _sha(path) in (new, old[kind])
        if _sha(path) == new:
            # Rolled back from .prev, which must hold exactly the previous save.
            assert _sha(path.with_name(path.name + ".prev")) == old[kind]
        assert replaced["temp"].startswith(path.name + ".tmp-")
    # Readers refuse the store until it is settled.
    assert main([str(root), "--workers", "1", "--levels", "2"]) == 1


def test_a_legacy_png_does_not_replace_the_tiff_a_vc3d_save_names(tmp_path):
    import json

    from PIL import Image

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(store / "seg_inklabels.png")
    png = (store / "seg_inklabels.png").read_bytes()
    assert clean_labels.main([str(root), "--workers", "1", "--overwrite"]) == 0
    manifest = json.loads((store / "seg_inklabels.json").read_text())
    # The TIFF the save names was cleaned and recorded; the PNG was left alone.
    assert manifest["files"]["inklabels"]["sha256"] == _sha(store / "seg_inklabels.tif")
    assert int(tifffile.imread(store / "seg_inklabels.tif")[3, 3]) in (0, 255)
    assert (store / "seg_inklabels.png").read_bytes() == png
    assert main([str(root), "--workers", "1", "--levels", "2", "--overwrite"]) == 0


def _vc3d_repair(store: Path, prefix: str = "seg") -> str:
    """What VC3D's repairInterruptedSave does with a store, in Python.

    Mirrors InkLabelStore.cpp: all files new finishes the save from the
    record, all old drops the record, and a mix is put back from each
    file's .prev only when every changed file can be.
    """
    import json

    saving = store / f"{prefix}_inklabels.json.saving"
    if not saving.exists():
        return "settled"
    record = json.loads(saving.read_text())
    files = record["sidecar"]["files"]
    touched = {
        kind: (files[kind]["sha256"], entry["sha256"]) for kind, entry in record["replaces"].items()
    }
    path = {kind: store / files[kind]["name"] for kind in touched}
    current = {kind: _sha(path[kind]) for kind in touched}

    def drop_record() -> None:
        saving.unlink()
        for entry in record["replaces"].values():
            if entry.get("temp"):
                (store / entry["temp"]).unlink(missing_ok=True)

    if all(current[kind] == new for kind, (new, _) in touched.items()):
        (store / f"{prefix}_inklabels.json").write_text(json.dumps(record["sidecar"]))
        drop_record()
        return "finished"
    restore = []
    for kind, (new, old) in touched.items():
        if current[kind] == old:
            continue
        prev = path[kind].with_name(path[kind].name + ".prev")
        assert current[kind] == new and prev.exists() and _sha(prev) == old, (
            f"VC3D cannot repair {path[kind].name}"
        )
        restore.append(kind)
    for kind in restore:
        prev = path[kind].with_name(path[kind].name + ".prev")
        prev.replace(path[kind])
    drop_record()
    return "rolled back"


def _assert_store_consistent(store: Path, prefix: str = "seg") -> None:
    import json

    sidecar = json.loads((store / f"{prefix}_inklabels.json").read_text())
    assert not (store / f"{prefix}_inklabels.json.saving").exists()
    for kind, entry in sidecar["files"].items():
        if entry is not None:
            assert _sha(store / entry["name"]) == entry["sha256"], kind


def test_cleanup_never_removes_a_lock_it_did_not_take(tmp_path):
    """A lock whose process has gone is left for VC3D to replace: removing it
    could remove the lock VC3D has just taken in its place."""
    import socket

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    lock = store / "seg_inklabels.lock"
    lock.write_text(f"{gone.pid}\nVC3D\n{socket.gethostname()}\n")
    before = {path.name: _sha(path) for path in store.iterdir()}
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    assert {path.name: _sha(path) for path in store.iterdir()} == before


def test_the_lock_is_closed_before_it_is_removed_and_a_failed_removal_is_reported(
    tmp_path, monkeypatch
):
    import os

    from vesuvius.ink_detection.preprocessing import vc3d_store_lock as lock_module

    steps = []
    real_close = os.close
    real_unlink = Path.unlink

    def close(fd):
        steps.append("close")
        real_close(fd)

    def unlink(self, *args, **kwargs):
        if self.name.endswith(".lock"):
            steps.append("unlink")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(lock_module.os, "close", close)
    monkeypatch.setattr(Path, "unlink", unlink)
    with lock_module.vc3d_store_lock(tmp_path, "seg"):
        pass
    # Windows cannot remove a file that is still open.
    assert steps == ["close", "unlink"]

    def refuse(self, *args, **kwargs):
        if self.name.endswith(".lock"):
            raise PermissionError("in use")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(PermissionError):
        with lock_module.vc3d_store_lock(tmp_path, "seg"):
            pass


def _standalone_validation(store: Path) -> np.ndarray:
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[5, 5] = 7
    tifffile.imwrite(store / "seg_validation_mask.tif", validation)
    return validation


def test_a_single_image_beside_a_vc3d_save_is_cleaned_under_its_lock(tmp_path):
    import os
    import socket

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    _standalone_validation(store)
    (store / "seg_inklabels.lock").write_text(
        f"{os.getpid()}\nVC3D\n{socket.gethostname()}\n"
    )
    before = {path.name: _sha(path) for path in store.iterdir()}
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    assert {path.name: _sha(path) for path in store.iterdir()} == before
    assert not (root.parent / "label_backup").exists()


def test_a_single_image_replaced_during_cleanup_is_kept(tmp_path, monkeypatch):
    """The reviewer's case: a newer standalone validation TIFF written while
    cleanup staged its copy is not replaced by the staged copy."""
    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    _standalone_validation(store)
    newer = np.zeros((16, 16), dtype=np.uint8)
    newer[9, 9] = 255
    real_write = clean_labels.write_tiff

    def write_then_validation_is_replaced(path, image):
        real_write(path, image)
        if "validation" in path.name:
            tifffile.imwrite(store / "seg_validation_mask.tif", newer)

    monkeypatch.setattr(clean_labels, "write_tiff", write_then_validation_is_replaced)
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    assert np.array_equal(tifffile.imread(store / "seg_validation_mask.tif"), newer)
    assert not (root.parent / "label_backup" / "seg" / "seg_validation_mask.tif").exists()
    # The save's own masks were cleaned and recorded.
    _assert_store_consistent(store)


@pytest.mark.parametrize("workers", ["1", "2"])
def test_parallel_cleanup_of_a_store_needs_no_other_writer_to_succeed(tmp_path, workers):
    """Two versions of one store, and a standalone validation TIFF beside a
    save: one lock covers them all, and cleaning one is not a new save."""
    import json

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    _standalone_validation(store)
    tifffile.imwrite(store / "seg_inklabels_v2.tif", np.full((16, 16), 3, dtype=np.uint8))
    tifffile.imwrite(store / "seg_supervision_mask_v2.tif", np.full((16, 16), 255, dtype=np.uint8))
    (store / "seg_inklabels_v2.json").write_text(
        json.dumps(
            {
                "schema": "vc3d.ink_labels/1",
                "files": {
                    "inklabels": {"name": "seg_inklabels_v2.tif", "sha256": _sha(store / "seg_inklabels_v2.tif")},
                    "supervision_mask": {
                        "name": "seg_supervision_mask_v2.tif",
                        "sha256": _sha(store / "seg_supervision_mask_v2.tif"),
                    },
                    "validation_mask": None,
                },
            }
        )
    )
    assert clean_labels.main([str(root), "--workers", workers]) == 0
    for sidecar in ("seg_inklabels.json", "seg_inklabels_v2.json"):
        manifest = json.loads((store / sidecar).read_text())
        assert sorted(manifest["curated"]["kinds"]) == ["inklabels", "supervision_mask"]
        for entry in manifest["files"].values():
            if entry is not None:
                assert _sha(store / entry["name"]) == entry["sha256"]
    assert int(tifffile.imread(store / "seg_validation_mask.tif")[5, 5]) == 255
    assert not (store / "seg_inklabels.lock").exists()


def test_every_interrupt_of_a_cleanup_leaves_a_store_vc3d_can_repair(tmp_path, monkeypatch):
    """Interrupt the cleanup after each file operation it makes (and before
    it removes its record): VC3D's repair always ends with masks that match
    the sidecar, either all cleaned or all as they were."""
    import os

    from vesuvius.ink_detection.preprocessing import clean_labels

    real_replace = os.replace
    real_unlink = Path.unlink
    calls = {"replace": 0}

    def counting_replace(src, dst, *args, **kwargs):
        real_replace(src, dst, *args, **kwargs)
        calls["replace"] += 1

    monkeypatch.setattr(clean_labels.os, "replace", counting_replace)
    root, store = _clean_store(tmp_path / "count")
    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    total = calls["replace"]
    assert total >= 5

    points = [("replace", n) for n in range(1, total + 1)] + [("record", 0)]
    for point, n in points:
        root, store = _clean_store(tmp_path / f"{point}{n}")
        original = {kind: _sha(store / f"seg_{kind}.tif") for kind in ("inklabels", "supervision_mask")}
        calls["replace"] = 0

        def interrupting_replace(src, dst, *args, **kwargs):
            real_replace(src, dst, *args, **kwargs)
            calls["replace"] += 1
            if point == "replace" and calls["replace"] == n:
                raise KeyboardInterrupt

        def interrupting_unlink(self, *args, **kwargs):
            if point == "record" and self.name.endswith(".json.saving"):
                raise KeyboardInterrupt
            return real_unlink(self, *args, **kwargs)

        monkeypatch.setattr(clean_labels.os, "replace", interrupting_replace)
        monkeypatch.setattr(Path, "unlink", interrupting_unlink)
        try:
            with pytest.raises(KeyboardInterrupt):
                clean_labels.main([str(root), "--workers", "1"])
        finally:
            monkeypatch.setattr(clean_labels.os, "replace", real_replace)
            monkeypatch.setattr(Path, "unlink", real_unlink)
        outcome = _vc3d_repair(store)
        try:
            _assert_store_consistent(store)
        except AssertionError as exc:
            raise AssertionError(f"interrupted at {point} {n} ({outcome})") from exc
        now = {kind: _sha(store / f"seg_{kind}.tif") for kind in original}
        assert now == original or all(now[kind] != original[kind] for kind in now), (point, n, outcome)
        assert not (store / "seg_inklabels.lock").exists()


def test_a_cleanup_that_was_undone_is_redone_on_retry(tmp_path, monkeypatch):
    """The reviewer's case: backups left by an undone cleanup do not make the
    retry skip masks and report success."""
    import json
    import os

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    original = {kind: _sha(store / f"seg_{kind}.tif") for kind in ("inklabels", "supervision_mask")}
    real_replace = os.replace

    def ink_fails(src, dst, *args, **kwargs):
        if Path(dst).name == "seg_inklabels.tif" and ".tmp-clean" in Path(src).name:
            raise OSError("disk full")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(clean_labels.os, "replace", ink_fails)
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    monkeypatch.setattr(clean_labels.os, "replace", real_replace)
    assert {kind: _sha(store / f"seg_{kind}.tif") for kind in original} == original
    assert (root.parent / "label_backup" / "seg" / "seg_supervision_mask.tif").exists()
    _assert_store_consistent(store)

    outcome = clean_labels.run_processing(
        root,
        clean_labels.find_target_images(root),
        workers=1,
        min_component_size=1,
        do_fill_holes=False,
        max_hole_area=0,
        overwrite=False,
    )
    assert outcome["errors"] == []
    assert sorted(Path(result["input"]).name for result in outcome["results"] if result["status"] == "written") == [
        "seg_inklabels.tif",
        "seg_supervision_mask.tif",
    ]
    _assert_store_consistent(store)
    assert all(_sha(store / f"seg_{kind}.tif") != original[kind] for kind in original)
    # The backups hold the masks as they were before any cleanup.
    for kind in original:
        assert _sha(root.parent / "label_backup" / "seg" / f"seg_{kind}.tif") == original[kind]

    # Now that the sidecar records the cleaned masks, a rerun skips them.
    cleaned = (store / "seg_inklabels.json").read_text()
    again = clean_labels.run_processing(
        root,
        clean_labels.find_target_images(root),
        workers=1,
        min_component_size=1,
        do_fill_holes=False,
        max_hole_area=0,
        overwrite=False,
    )
    assert again["errors"] == []
    assert {result["status"] for result in again["results"]} == {"skipped"}
    assert (store / "seg_inklabels.json").read_text() == cleaned
    assert json.loads(cleaned)["curated"]["sha256"]["inklabels"] == _sha(store / "seg_inklabels.tif")


@pytest.mark.parametrize("overwrite", [False, True])
def test_same_stem_images_export_what_main_exports(tmp_path, overwrite):
    """main converted seg_inklabels.png, then seg_inklabels.tif, one after the
    other into one Zarr: without --overwrite the TIFF was skipped and the PNG
    (255) stayed; with it the TIFF (1) replaced the PNG. The same is exported."""
    from PIL import Image

    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(tmp_path / "seg_inklabels.png")
    tifffile.imwrite(tmp_path / "seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    outcome = run_conversion(find_target_images(tmp_path), workers=1, levels=2, overwrite=overwrite)
    assert list(outcome["errors"]) == []
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == (1 if overwrite else 255)
    skipped = [Path(result["input"]).name for result in outcome["results"] if result["status"] == "skipped"]
    assert skipped == (["seg_inklabels.png"] if overwrite else ["seg_inklabels.tif"])


def _first_edit_store(tmp_path: Path, folder: str) -> tuple[Path, Path]:
    """Labels VC3D has opened but not yet saved: no sidecar, mixed-case names."""
    from PIL import Image

    root = tmp_path / "labels"
    store = root / folder
    store.mkdir(parents=True)
    Image.fromarray(np.full((16, 16), 1, dtype=np.uint8)).save(store / "seg_inklabels.png")
    validation = np.zeros((16, 16), dtype=np.uint8)
    validation[4, 4] = 9
    tifffile.imwrite(store / "Seg_validation_mask.tif", validation)
    return root, store


def test_cleanup_refuses_the_lock_vc3d_holds_before_its_first_save(tmp_path):
    """The reviewer's case: VC3D holds Seg_inklabels.lock, named after its
    store folder Seg, before its first sidecar; the images are spelled seg_
    and Seg_. Cleanup takes VC3D's lock name, so it refuses."""
    import os
    import socket

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _first_edit_store(tmp_path, "Seg")
    (store / "Seg_inklabels.lock").write_text(f"{os.getpid()}\nVC3D\n{socket.gethostname()}\n")
    before = {path.name: _sha(path) for path in store.iterdir()}
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    assert {path.name: _sha(path) for path in store.iterdir()} == before
    assert not (root.parent / "label_backup").exists()


def test_cleanup_takes_the_lock_under_the_store_folders_spelling(tmp_path, monkeypatch):
    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _first_edit_store(tmp_path, "Seg")
    held = []
    real_write = clean_labels.write_tiff

    def write_and_look(path, image):
        held.extend(path.name for path in store.iterdir() if path.name.endswith(".lock"))
        real_write(path, image)

    monkeypatch.setattr(clean_labels, "write_tiff", write_and_look)
    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    assert set(held) == {"Seg_inklabels.lock"}
    assert not [path for path in store.iterdir() if path.name.endswith(".lock")]


def test_cleanup_stops_when_vc3d_locks_another_spelling_while_it_runs(tmp_path, monkeypatch):
    """A lock VC3D takes in another spelling after cleanup started stops the
    cleanup before it replaces anything."""
    import os
    import socket

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _first_edit_store(tmp_path, "segment_folder")
    before = {path.name: _sha(path) for path in store.iterdir()}
    real_write = clean_labels.write_tiff

    def write_then_vc3d_locks(path, image):
        real_write(path, image)
        lock = store / "Seg_inklabels.lock"
        if not lock.exists():
            lock.write_text(f"{os.getpid()}\nVC3D\n{socket.gethostname()}\n")

    monkeypatch.setattr(clean_labels, "write_tiff", write_then_vc3d_locks)
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    after = {path.name: _sha(path) for path in store.iterdir() if path.name != "Seg_inklabels.lock"}
    assert after == before
    assert not (root.parent / "label_backup").exists()


def test_cleanup_does_not_take_a_changed_tiff_for_a_cleaned_one(tmp_path):
    """The reviewer's case: after a cleanup, the original ink TIFF is put
    back from label_backup; a rerun reports it and keeps every file."""
    import shutil

    from vesuvius.ink_detection.preprocessing import clean_labels

    root, store = _clean_store(tmp_path)
    assert clean_labels.main([str(root), "--workers", "1"]) == 0
    shutil.copy2(root.parent / "label_backup" / "seg" / "seg_inklabels.tif", store / "seg_inklabels.tif")
    before = {path.name: _sha(path) for path in store.iterdir()}
    assert clean_labels.main([str(root), "--workers", "1"]) == 1
    assert {path.name: _sha(path) for path in store.iterdir()} == before


@pytest.mark.parametrize("workers", [1, 2])
def test_an_unreadable_duplicate_does_not_stop_the_usable_export(tmp_path, workers):
    """The reviewer's case, as main ran it: with --overwrite the TIFF is
    preferred, but it cannot be decoded; it is reported, and the PNG and
    the supervision mask are exported."""
    from PIL import Image

    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(tmp_path / "seg_inklabels.png")
    (tmp_path / "seg_inklabels.tif").write_bytes(b"II*\x00not a tiff")
    tifffile.imwrite(tmp_path / "seg_supervision_mask.tif", np.full((16, 16), 255, dtype=np.uint8))
    outcome = run_conversion(find_target_images(tmp_path), workers=workers, levels=2, overwrite=True)
    assert [Path(error["input"]).name for error in outcome["errors"]] == ["seg_inklabels.tif"]
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == 255
    assert (tmp_path / "seg_supervision_mask.zarr").exists()
    written = sorted(Path(result["input"]).name for result in outcome["results"] if result["status"] == "written")
    assert written == ["seg_inklabels.png", "seg_supervision_mask.tif"]


def test_an_unreadable_image_overwrite_replaced_is_still_reported_as_on_main(tmp_path):
    """main at eb294084 converted seg_inklabels.png, then seg_inklabels.tif,
    under --overwrite: a bad PNG was reported and the TIFF (1) exported."""
    from vesuvius.ink_detection.preprocessing.create_label_zarrs import run_conversion

    (tmp_path / "seg_inklabels.png").write_bytes(b"\x89PNG\r\n\x1a\nnot a png")
    tifffile.imwrite(tmp_path / "seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    tifffile.imwrite(tmp_path / "seg_supervision_mask.tif", np.full((16, 16), 255, dtype=np.uint8))
    outcome = run_conversion(find_target_images(tmp_path), workers=1, levels=2, overwrite=True)
    assert [Path(error["input"]).name for error in outcome["errors"]] == ["seg_inklabels.png"]
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == 1
    assert (tmp_path / "seg_supervision_mask.zarr").exists()
    assert not [path for path in tmp_path.iterdir() if "check" in path.name]

    # Without --overwrite main converted the first image, the PNG; it fails,
    # so the TIFF is converted, and nothing else is decoded.
    for path in tmp_path.glob("*.zarr"):
        import shutil

        shutil.rmtree(path)
    outcome = run_conversion(find_target_images(tmp_path), workers=1, levels=2, overwrite=False)
    assert [Path(error["input"]).name for error in outcome["errors"]] == ["seg_inklabels.png"]
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == 1


def test_checking_overwrite_replaced_duplicates_needs_no_disk(tmp_path, monkeypatch):
    """The reviewer's case: with room for the exports and their staging, and
    no more, --overwrite succeeds. A disk that cannot take a third pyramid
    (ENOSPC on it) does not fail the run, and no scratch output is made."""
    import errno

    from PIL import Image

    from vesuvius.ink_detection.preprocessing import create_label_zarrs as module

    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(tmp_path / "seg_inklabels.png")
    tifffile.imwrite(tmp_path / "seg_inklabels.tif", np.ones((16, 16), dtype=np.uint8))
    tifffile.imwrite(tmp_path / "seg_supervision_mask.tif", np.full((16, 16), 255, dtype=np.uint8))
    real_create = module._create_ome_zarr_datasets
    created = []

    def disk_for_two_pyramids(output_path, **kwargs):
        created.append(Path(output_path).name)
        if len(created) > 2:
            raise OSError(errno.ENOSPC, "No space left on device", str(output_path))
        return real_create(output_path, **kwargs)

    monkeypatch.setattr(module, "_create_ome_zarr_datasets", disk_for_two_pyramids)
    assert module.main([str(tmp_path), "--workers", "1", "--overwrite"]) == 0
    assert len(created) == 2
    assert not [name for name in created if "check" in name]
    ink = open_group(tmp_path / "seg_inklabels.zarr")["0"][DEFAULT_LABEL_SLICE]
    assert int(ink[0, 0]) == 1
    assert (tmp_path / "seg_supervision_mask.zarr").exists()
    assert sorted(path.name for path in tmp_path.iterdir() if path.suffix == ".zarr") == [
        "seg_inklabels.zarr",
        "seg_supervision_mask.zarr",
    ]

    # A PNG that cannot be decoded is still reported, with nothing written for it.
    (tmp_path / "seg_inklabels.png").write_bytes(b"\x89PNG\r\n\x1a\nnot a png")
    created.clear()
    outcome = module.run_conversion(find_target_images(tmp_path), workers=1, levels=2, overwrite=True)
    assert [Path(error["input"]).name for error in outcome["errors"]] == ["seg_inklabels.png"]
    assert len(created) == 2
