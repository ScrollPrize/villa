"""Signed distance-to-surface encoding shared by the ``pred_dt`` builders.

Kept free of heavy imports so it can be tested with NumPy/SciPy alone and
called with CuPy/cupyx arrays on the GPU.
"""
from __future__ import annotations

MAX_DT = 48  # farthest distance (voxels) the uint8 channel encodes


def encode_pred_dt(mask, edt, xp, max_dt: int = MAX_DT):
	"""Encode a predicted-surface mask as the ``pred_dt`` uint8 channel.

	Outside the surface (mask == 0): ``128 - clip(round(d), 1, max_dt)``, where
	``d`` is the distance to the nearest predicted voxel, giving [80, 127].
	Inside (mask != 0): ``127 + clip(round(d), 1, max_dt)``, where ``d`` is the
	distance to the nearest background voxel, giving [128, 175].

	``mask`` may be bool or any integer dtype (nonzero = surface). It is
	converted to bool first: ``~`` on a uint8 0/1 mask yields 255/254, which
	``distance_transform_edt`` treats as all foreground (see #3069).
	``edt`` is ``scipy.ndimage.distance_transform_edt`` or its cupyx twin and
	``xp`` the matching array module (``numpy`` or ``cupy``).
	"""
	fg = mask != 0
	outer_dt = edt(~fg)
	inner_dt = edt(fg)
	outer_enc = (128 - xp.clip(xp.round(outer_dt), 1, max_dt)).astype(xp.uint8)
	inner_enc = (127 + xp.clip(xp.round(inner_dt), 1, max_dt)).astype(xp.uint8)
	return xp.where(fg, inner_enc, outer_enc)
