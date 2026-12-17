"""Eligibility and numerical fallback of the measured-view HA/TA motion fit."""
import numpy as np
import pytest

from helpers import raw_scan
from test_sirt_pipeline import recon


@pytest.mark.parametrize("count,reason", [(257, "insufficient_overlap"), (449, "insufficient_texture")])
def test_fallback_keeps_unmodified_slices_and_debug_arrays(tmp_path, device, count, reason):
    # The short scan cannot cover a revolution of 128-view windows. The
    # longer scan has full angular support, but no useful case texture.
    angles = np.arange(count) * (360. / 256)
    y, x = np.ogrid[:88, :192]
    raw = (35000 + 31 * y + 7 * x + np.arange(len(angles))[:, None, None]).astype(np.uint16)
    scans = [raw_scan(tmp_path / f"{i}.h5", raw, angles, shift_x=shift)
             for i, shift in enumerate([48, 0])]
    cfg = dict(backprojector="fbp", angle_interp="views", n_grid=256, grid_size=241,
               fan_per_column=1.e-6, rot_center=119.5, margin=32)
    a, b = [recon(scans, device, **cfg, motion_3d=on) for on in (False, True)]
    assert not a.info["motion_3d"] and b.info["motion_3d"]
    ref, test = [r.reconstruct(40, 43, debug=True) for r in (a, b)]
    assert test["motion_3d"] == [reason] * 3
    for k in ref:
        if isinstance(ref[k], np.ndarray):
            np.testing.assert_array_equal(ref[k], test[k], err_msg=k)
    if count == 449:
        # Measurements made before the ramp must stay indexed by height
        # when the output mask skips the middle slice.
        mask = np.ones(test["slices"].shape, dtype=np.uint8)
        mask[1] = 0
        kw = dict(mask=mask, uint8=(-.06, .29, True), float32=False)
        masked = b.reconstruct(40, 43, timing=True, **kw)
        assert masked["motion_3d"] == [reason, "empty", reason]
        np.testing.assert_array_equal(masked["uint8"], a.reconstruct(40, 43, **kw))
    for override in (dict(angle_interp="nearest"), dict(fan_per_column=0.), dict(margin=0)):
        unsupported = recon(scans, device, **(cfg | override), motion_3d=True)
        assert not unsupported.info["motion_3d"]
