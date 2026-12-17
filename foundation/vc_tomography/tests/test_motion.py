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


@pytest.mark.parametrize("direction", [-1, 1])
def test_motion_windows_and_read_ahead(tmp_path, device, direction):
    # Holes at the same phase on every turn exercise the per-height angle
    # updates. The detector cannot support a complete motion observation,
    # so the underlying filtered rows must match the ordinary pipeline.
    p = np.arange(570)
    p = p[p % 128 != 31]
    z = direction * (p - 285) * .36
    angles = p * (360. / 128)
    rng = np.random.default_rng(71)
    scans = [raw_scan(tmp_path / f"{i}.h5", rng.integers(24000, 47000, (len(p), 84, 160), dtype=np.uint16),
                      angles, .01 * z, shift_x=shift) for i, shift in enumerate([24, 0])]
    cfg = dict(backprojector="fbp", angle_interp="views", n_grid=128, grid_size=161, margin=32,
               fan_per_column=1.e-6, rot_center=91.5, rolling_shutter=-.6, exposure_arc=.8,
               sharpness_weighting=".01:0:0:.01:0:0", block_angles=23)
    same = recon(scans, device, motion_3d=False, **cfg)
    ahead = recon(scans, device, motion_3d=True, **cfg)
    mid = sum(ahead.info["doable"]) // 2
    # Vary the packing stride both ways while keeping the first allocation.
    split = mid + (1 if direction < 0 else 3)
    chunks = [(mid - 4, mid), (mid, split), (split, mid + 4)]
    ahead.plan(chunks)
    for i, (lo, hi) in enumerate(chunks):
        expected = same.reconstruct(lo, hi, debug=True)
        result = ahead.reconstruct(lo, hi, debug=True, next=chunks[i + 1] if i + 1 < len(chunks) else None)
        assert result["motion_3d"] == ["incomplete_turn"] * (hi - lo)
        for key, data in expected.items():
            if isinstance(data, np.ndarray):
                np.testing.assert_array_equal(result[key], data, err_msg=key)
    if direction < 0:
        # A caller can skip a predicted range. Its staging buffer must
        # be refilled even though the allocation itself is reusable.
        ahead.reconstruct(*chunks[0], next=chunks[1])
        after_skip = ahead.reconstruct(*chunks[2], next=chunks[0])
        np.testing.assert_array_equal(after_skip, expected["slices"])
