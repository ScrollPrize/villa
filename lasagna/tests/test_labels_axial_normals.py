"""A missing normal and a valid z-axis normal must behave differently under `--normal-mask-zero 1`.

vc_ngrids writes (128, 128, 128) where it has no normal; a valid normal along z
is (128, 128, 255) or (128, 128, 1). run_batch.sh fits label data with
`--normal-mask-zero 1`, which drops vertices whose stored (nx, ny) is (128, 128).
Before, both kinds stored as (128, 128), so valid z-axis constraints were dropped.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

import numpy as np
import torch


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

import fit_data
import opt_loss_dir
from labels_to_lasagna_normals import _hemisphere_encode


def _decode(nx_u8: np.ndarray, ny_u8: np.ndarray) -> torch.Tensor:
	"""Stored uint8 (nx, ny) -> unit normals, as fit_data's sampler and FitData3D.normal_3d do."""
	dec = lambda a: (torch.from_numpy(a.astype(np.float32)) - 128.0) / 127.0
	data = types.SimpleNamespace(nx=dec(nx_u8)[None, None], ny=dec(ny_u8)[None, None])
	return fit_data.FitData3D.normal_3d.fget(data)


def _tilted_result(gt_normal: torch.Tensor) -> types.SimpleNamespace:
	"""A tilted 3x4 sheet (12 vertices), positive density everywhere."""
	h, w = 3, 4
	ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
	xyz = torch.stack([xs, ys, 0.5 * xs], dim=-1).unsqueeze(0)
	return types.SimpleNamespace(xyz_lr=xyz, gt_normal_lr=gt_normal, mask_lr=torch.ones(1, 1, h, w))


class AxialNormalTest(unittest.TestCase):
	def tearDown(self) -> None:
		opt_loss_dir.set_mask_zero_normals(False)

	def test_encoding_keeps_missing_and_axial_apart(self) -> None:
		# missing, +z, -z, and a tilted normal
		nx = np.array([128, 128, 128, 218], dtype=np.uint8)
		ny = np.array([128, 128, 128, 128], dtype=np.uint8)
		nz = np.array([128, 255, 1, 218], dtype=np.uint8)
		sx, sy, n_flipped, n_axial = _hemisphere_encode(nx, ny, nz)
		self.assertEqual((int(sx[0]), int(sy[0])), (128, 128))
		self.assertEqual((int(sx[1]), int(sy[1])), (128, 129))
		self.assertEqual((int(sx[2]), int(sy[2])), (128, 129))
		self.assertEqual((int(sx[3]), int(sy[3])), (218, 128))
		self.assertEqual((n_flipped, n_axial), (1, 2))
		n = _decode(sx, sy)
		self.assertGreater(float(n[1, 2]), 0.9999)           # still z within one encoding step

	def _gt_all(self, nz_value: int) -> torch.Tensor:
		shape = (1, 3, 4)
		sx, sy, _, _ = _hemisphere_encode(
			np.full(shape, 128, np.uint8), np.full(shape, 128, np.uint8), np.full(shape, nz_value, np.uint8))
		return _decode(sx, sy)

	def test_valid_axial_targets_still_constrain_the_tilted_sheet(self) -> None:
		opt_loss_dir.set_mask_zero_normals(True)
		res = _tilted_result(self._gt_all(255))
		res.xyz_lr.requires_grad_(True)
		loss, _, (mask,) = opt_loss_dir.normal_loss(res=res)
		loss.backward()
		self.assertEqual(float(mask.sum()), 12.0)
		self.assertGreater(float(loss.detach()), 0.1)
		self.assertGreater(float(res.xyz_lr.grad.abs().max()), 0.0)

	def test_missing_normals_are_still_dropped(self) -> None:
		opt_loss_dir.set_mask_zero_normals(True)
		res = _tilted_result(self._gt_all(128))
		res.xyz_lr.requires_grad_(True)
		loss, _, (mask,) = opt_loss_dir.normal_loss(res=res)
		loss.backward()
		self.assertEqual(float(mask.sum()), 0.0)
		self.assertEqual(float(loss.detach()), 0.0)
		self.assertEqual(float(res.xyz_lr.grad.abs().max()), 0.0)

	def test_mixed_window_drops_only_the_missing_vertex(self) -> None:
		shape = (1, 3, 4)
		nz = np.full(shape, 255, np.uint8)
		nz[0, 1, 2] = 128
		sx, sy, _, _ = _hemisphere_encode(np.full(shape, 128, np.uint8), np.full(shape, 128, np.uint8), nz)
		opt_loss_dir.set_mask_zero_normals(True)
		_, mask = opt_loss_dir.normal_loss_maps(res=_tilted_result(_decode(sx, sy)))
		self.assertEqual(float(mask.sum()), 11.0)
		self.assertEqual(float(mask[0, 0, 1, 2]), 0.0)


if __name__ == "__main__":
	unittest.main()
