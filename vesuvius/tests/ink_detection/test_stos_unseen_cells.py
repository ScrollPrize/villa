from __future__ import annotations

import numpy as np
import torch

from vesuvius.ink_detection.stos.infer import infer_bbox
from vesuvius.ink_detection.stos.model import stos, stos_config
from tests.ink_detection.test_stos_infer import _ArrayVolume


def test_cells_without_a_valid_window_are_marked_not_written_as_zero() -> None:
    torch.manual_seed(0)
    config = stos_config(widths=(4, 4, 8, 8, 8, 8), blocks=(1, 1, 1, 1, 1, 1), stem="strided",
                         field_width=8, field_stride=4, ink_head="linear", view_side=64)
    model = stos(config).eval()
    data = np.random.default_rng(3).integers(40, 220, size=(64, 64, 192), dtype=np.uint8)
    data[:, :, 96:] = 0  # masked: no valid voxel to the right of x = 96
    kw = dict(batch_size=2, step=32, device=torch.device("cpu"), use_autocast=False, output_stride=4)
    plain = infer_bbox(model, _ArrayVolume(data), (0, 0, 0, 64, 64, 192), **kw)
    marked = infer_bbox(model, _ArrayVolume(data), (0, 0, 0, 64, 64, 192), unseen=float("nan"), **kw)
    unseen = np.isnan(marked)
    assert unseen[:, :, -8:].all() and not unseen[:, :, :8].any()
    np.testing.assert_array_equal(plain[~unseen], marked[~unseen])  # the default output is unchanged
    assert (plain[unseen] == 0).all()  # and is what the cells held before: 0, as confident background
