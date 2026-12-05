"""Regression: folder ROI outputs must not enter full-parent merging."""

import numpy as np
import pytest
import tifffile

from vesuvius.ink_detection.preprocessing import merge_predictions as merge


@pytest.mark.parametrize("damage", ["missing", "empty", "truncated", "valid"])
def test_full_frame_merge_ignores_tagged_roi_outputs(tmp_path, damage):
    preds = tmp_path / "preds"
    preds.mkdir()
    full = preds / "segment_weights_forward_041226.tif"
    roi_a = preds / "segment_weights_roi_r2-70_c4-76_forward_041226.tif"
    roi_b = preds / "segment_weights_roi_r3-71_c5-77_of80x80_forward_041226.tif"
    # Equal-sized crops with distinct offsets must never be merged together.
    tifffile.imwrite(full, np.full((80, 80), 73, dtype=np.uint8))
    tifffile.imwrite(roi_a, np.full((68, 72), 10, dtype=np.uint8))
    tifffile.imwrite(roi_b, np.full((68, 72), 220, dtype=np.uint8))
    metadata = roi_a.with_suffix(".tif.roi.json")
    if damage == "empty":
        metadata.write_text("", encoding="utf-8")
    elif damage == "truncated":
        metadata.write_text('{"roi":', encoding="utf-8")
    elif damage == "valid":
        metadata.write_text('{"parent_shape_yx": [80, 80]}', encoding="utf-8")

    selected = merge.collect_prediction_files(preds, direction="forward")
    assert selected == [full]
    result = merge.process_preds_folder(
        preds, requested_direction="forward", merge_method="soft_mean"
    )
    assert result.directions[0].matched_files == 1
    merged_path = preds / "merged_soft_mean_forward.tif"
    np.testing.assert_array_equal(
        tifffile.imread(merged_path), np.full((80, 80), 73, dtype=np.uint8)
    )


def test_legacy_roi_with_bad_sidecar_is_excluded(tmp_path):
    preds = tmp_path / "preds"
    preds.mkdir()
    old_roi = preds / "segment_weights_forward_010126.tif"
    tifffile.imwrite(old_roi, np.zeros((68, 72), dtype=np.uint8))
    old_roi.with_suffix(".tif.roi.json").write_text("{bad json", encoding="utf-8")
    assert merge.collect_prediction_files(preds, direction="forward") == []
    result = merge.process_preds_folder(
        preds, requested_direction="forward", merge_method="soft_mean"
    )
    assert result.directions[0].matched_files == 0
    assert result.directions[0].output_path is None


def test_full_image_and_roi_of_same_shape_still_cannot_mix(tmp_path):
    preds = tmp_path / "preds"
    preds.mkdir()
    full = preds / "segment_weights_forward_041226.tif"
    roi = preds / "segment_weights_roi_r0-80_c0-80_of80x80_forward_041226.tif"
    tifffile.imwrite(full, np.full((80, 80), 20, dtype=np.uint8))
    tifffile.imwrite(roi, np.full((80, 80), 220, dtype=np.uint8))
    assert merge.collect_prediction_files(preds, direction="forward") == [full]
