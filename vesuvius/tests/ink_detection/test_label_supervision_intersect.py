from __future__ import annotations

import numpy as np

from vesuvius.ink_detection.data.geometry import project_labels_and_supervision
from vesuvius.ink_detection.data.normalization import exclude_validation_voxels

CROP = (0, 0, 0, 10, 10, 10)


def _strip(ink, supervision):
    """Project a 1 by 4 pixel strip along z; pixel i lands in voxel column x = i + 2."""
    width = len(ink)
    positions = np.zeros((1, width, 3), dtype=np.float32)
    positions[0, :, 0] = 5
    positions[0, :, 1] = 5
    positions[0, :, 2] = np.arange(width) + 2
    normals = np.zeros((1, width, 3), dtype=np.float32)
    normals[..., 0] = 1
    return project_labels_and_supervision(
        positions_zyx=positions,
        valid_mask=np.ones((1, width), dtype=bool),
        inklabels_flat=np.array([ink], dtype=np.uint8),
        supervision_flat=np.array([supervision], dtype=np.uint8),
        crop_bbox_zyx=CROP,
        normals_zyx=normals,
        label_half_thickness=0.5,
        background_half_thickness=0.5,
    )


def _supervised_positive(labels, supervision, pixel):
    return int(((labels > 0) & (supervision > 0))[:, :, pixel + 2].sum())


def test_ink_in_a_held_out_pixel_is_not_a_supervised_positive():
    supervision = exclude_validation_voxels(
        np.ones(4, dtype=np.uint8), np.array([1, 0, 0, 0])
    )
    labels, supervised = _strip([1, 1, 0, 0], supervision)
    assert _supervised_positive(labels, supervised, 0) == 0


def test_ink_outside_the_supervision_mask_is_not_a_supervised_positive():
    labels, supervised = _strip([1, 1, 0, 0], [0, 1, 1, 1])
    assert _supervised_positive(labels, supervised, 0) == 0


def test_ink_inside_the_supervision_mask_stays_positive():
    supervision = exclude_validation_voxels(
        np.ones(4, dtype=np.uint8), np.array([1, 0, 0, 0])
    )
    labels, supervised = _strip([1, 1, 0, 0], supervision)
    assert _supervised_positive(labels, supervised, 1) > 0
    # Supervised background pixels stay negatives.
    assert ((labels == 0) & (supervised > 0))[:, :, 4].any()
