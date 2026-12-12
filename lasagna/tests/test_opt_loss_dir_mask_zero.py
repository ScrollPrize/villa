"""`--normal-mask-zero 1` must mask vertices whose stored normal pair is (128, 128).

`fit.py` passes `opt_cfg.normal_mask_zero` to `opt_loss_dir.set_mask_zero_normals`.
With it on, `normal_loss_maps` read `data_nx` / `data_ny`, names left over from
the 2D fitter that do not exist in the 3D module, so every fit with a non-zero
`normal` weight stopped with a NameError on its first loss evaluation.

`FitData3D.normal_3d` decodes the stored (nx, ny) with nz >= 0, so a stored
(128, 128) arrives as (0, 0, 1), never as zero. These results carry no
normal_valid channel, so they exercise the fallback rule for older volumes;
test_labels_axial_normals.py covers the channel.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

import torch


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

import opt_loss_dir


def _flat_result(gt_normal: torch.Tensor) -> types.SimpleNamespace:
	"""A flat 1x3x4 sheet in the y=0 plane (normal along y); only the fields the loss reads."""
	d, h, w = 1, 3, 4
	ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
	xyz = torch.stack([xs, torch.zeros_like(xs), ys], dim=-1).unsqueeze(0)
	return types.SimpleNamespace(
		xyz_lr=xyz,
		gt_normal_lr=gt_normal,
		mask_lr=torch.ones(d, 1, h, w),
	)


class NormalMaskZeroTest(unittest.TestCase):
	def tearDown(self) -> None:
		opt_loss_dir.set_mask_zero_normals(False)

	def _gt(self) -> torch.Tensor:
		gt = torch.zeros(1, 3, 4, 3)
		gt[..., 1] = 1.0                                  # stored normal along y ...
		gt[0, 1, 2] = torch.tensor([0.0, 0.0, 1.0])       # ... one vertex stored as (128, 128), as normal_3d decodes it
		return gt

	def test_default_keeps_every_vertex_with_grad_mag(self) -> None:
		_, mask = opt_loss_dir.normal_loss_maps(res=_flat_result(self._gt()))
		self.assertEqual(float(mask.sum()), 12.0)

	def test_mask_zero_drops_only_zero_normal_vertices(self) -> None:
		opt_loss_dir.set_mask_zero_normals(True)
		lm, mask = opt_loss_dir.normal_loss_maps(res=_flat_result(self._gt()))
		self.assertEqual(tuple(mask.shape), (1, 1, 3, 4))
		self.assertEqual(float(mask.sum()), 11.0)
		self.assertEqual(float(mask[0, 0, 1, 2]), 0.0)
		# the sheet's normal is along y like the data normals: zero loss where kept
		self.assertLess(float((lm * mask).abs().max()), 1e-6)

	def test_mask_zero_normal_loss_runs(self) -> None:
		opt_loss_dir.set_mask_zero_normals(True)
		loss, _, _ = opt_loss_dir.normal_loss(res=_flat_result(self._gt()))
		self.assertTrue(torch.isfinite(loss))

	def test_mask_zero_all_masked_gives_zero_loss_and_grad(self) -> None:
		opt_loss_dir.set_mask_zero_normals(True)
		gt = torch.zeros(1, 3, 4, 3)
		gt[..., 2] = 1.0
		res = _flat_result(gt)
		res.xyz_lr.requires_grad_(True)
		loss, _, _ = opt_loss_dir.normal_loss(res=res)
		loss.backward()
		self.assertEqual(float(loss.detach()), 0.0)
		self.assertEqual(float(res.xyz_lr.grad.abs().max()), 0.0)


if __name__ == "__main__":
	unittest.main()
