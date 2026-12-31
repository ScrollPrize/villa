"""pred_dt encoding: distance to the predicted surface, not to the array corner (#3069)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from lasagna.pred_dt_encode import MAX_DT, encode_pred_dt


def _sheet(dtype):
	m = np.zeros((96, 96, 96), dtype)
	m[48] = 1  # one predicted sheet, the plane z = 48
	return m


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
def test_off_surface_voxels_encode_their_distance(dtype):
	enc = encode_pred_dt(_sheet(dtype), ndimage.distance_transform_edt, np)
	assert enc.dtype == np.uint8
	for d in (1, 8, 28, 47):
		assert enc[48 + d, 48, 48] == 128 - d
		assert enc[48 - d, 48, 48] == 128 - d
	assert enc[48 - MAX_DT, 48, 48] == 128 - MAX_DT
	assert enc[48, 48, 48] == 128  # inside: distance 1 to background


def test_uint8_and_bool_masks_agree():
	f = ndimage.distance_transform_edt
	np.testing.assert_array_equal(
		encode_pred_dt(_sheet(np.uint8), f, np),
		encode_pred_dt(_sheet(np.bool_), f, np),
	)


def test_off_surface_range_is_not_constant():
	# The #3069 symptom: every off-surface voxel encoded the same value (80).
	enc = encode_pred_dt(_sheet(np.uint8), ndimage.distance_transform_edt, np)
	off = enc[_sheet(np.uint8) == 0]
	assert len(np.unique(off)) == MAX_DT
	assert off.min() == 128 - MAX_DT and off.max() == 127



def test_cupy_matches_numpy():
	cupy = pytest.importorskip("cupy")
	cnd = pytest.importorskip("cupyx.scipy.ndimage")
	m = _sheet(np.uint8)
	got = cupy.asnumpy(encode_pred_dt(cupy.asarray(m), cnd.distance_transform_edt, cupy))
	want = encode_pred_dt(m, ndimage.distance_transform_edt, np)
	np.testing.assert_array_equal(got, want)
