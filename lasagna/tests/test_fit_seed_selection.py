from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import torch


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

import fit


class FitDeviceAvailabilityTest(unittest.TestCase):
	def test_cpu_device_does_not_require_cuda(self) -> None:
		with mock.patch.object(fit.torch.cuda, "is_available", return_value=False):
			fit._require_torch_device_available(torch.device("cpu"))

	def test_requested_cuda_fails_fast_when_not_visible(self) -> None:
		with mock.patch.object(fit.torch.cuda, "is_available", return_value=False):
			with self.assertRaisesRegex(RuntimeError, "CUDA device was requested"):
				fit._require_torch_device_available(torch.device("cuda"))

	def test_requested_cuda_index_must_be_visible(self) -> None:
		with (
			mock.patch.object(fit.torch.cuda, "is_available", return_value=True),
			mock.patch.object(fit.torch.cuda, "device_count", return_value=1),
		):
			with self.assertRaisesRegex(RuntimeError, "only 1 visible CUDA"):
				fit._require_torch_device_available(torch.device("cuda:1"))

	def test_bool_mask_probe_passes_on_cpu(self) -> None:
		self.assertTrue(fit._bool_mask_nonzero_ok(torch.device("cpu")))

	@staticmethod
	def _faulty_nonzero(damage):
		"""Patch torch.nonzero so its result is passed through damage(result, mask)."""
		real = torch.nonzero

		def fake(mask, *args, **kwargs):
			return damage(real(mask, *args, **kwargs).clone(), mask)

		return mock.patch.object(fit.torch, "nonzero", side_effect=fake)

	def test_bool_mask_probe_reports_wrong_row_count(self) -> None:
		with self._faulty_nonzero(lambda rows, mask: rows[:-3]):
			self.assertFalse(fit._bool_mask_nonzero_ok(torch.device("cpu")))

	def test_bool_mask_probe_reports_out_of_range_position(self) -> None:
		# Right row count, one position past the end: the probe must report it
		# without ever indexing with it (no IndexError, no device-side gather).
		def damage(rows, mask):
			rows[-1] = mask.numel() + 7
			return rows

		with self._faulty_nonzero(damage):
			self.assertFalse(fit._bool_mask_nonzero_ok(torch.device("cpu")))

	def test_bool_mask_probe_reports_wrong_in_range_position(self) -> None:
		def damage(rows, mask):
			rows[0] += 1
			return rows

		with self._faulty_nonzero(damage):
			self.assertFalse(fit._bool_mask_nonzero_ok(torch.device("cpu")))

	def test_requested_xpu_names_the_driver_for_an_out_of_range_position(self) -> None:
		def damage(rows, mask):
			rows[-1] = mask.numel() + 7
			return rows

		probe = fit._bool_mask_nonzero_ok
		with (
			mock.patch.object(fit.torch, "xpu", mock.Mock(is_available=lambda: True), create=True),
			# No Intel GPU in the test: run the real probe on CPU tensors.
			mock.patch.object(fit, "_bool_mask_nonzero_ok", side_effect=lambda device: probe(torch.device("cpu"))),
			self._faulty_nonzero(damage),
		):
			with self.assertRaisesRegex(RuntimeError, "Update the Intel graphics driver"):
				fit._require_torch_device_available(torch.device("xpu"))

	def test_requested_xpu_fails_fast_when_not_visible(self) -> None:
		with mock.patch.object(fit.torch, "xpu", mock.Mock(is_available=lambda: False), create=True):
			with self.assertRaisesRegex(RuntimeError, "XPU device was requested"):
				fit._require_torch_device_available(torch.device("xpu"))

	def test_requested_xpu_fails_fast_on_wrong_mask_sizes(self) -> None:
		with (
			mock.patch.object(fit.torch, "xpu", mock.Mock(is_available=lambda: True), create=True),
			mock.patch.object(fit, "_bool_mask_nonzero_ok", return_value=False),
		):
			with self.assertRaisesRegex(RuntimeError, "wrong number of rows"):
				fit._require_torch_device_available(torch.device("xpu"))


class _GridModel:
	def __init__(self, xyz: torch.Tensor) -> None:
		self._xyz = xyz

	def _grid_xyz(self) -> torch.Tensor:
		return self._xyz


class FitSeedSelectionTest(unittest.TestCase):
	def test_model_init_model_uses_grid_center_not_config_seed(self) -> None:
		mdl = _GridModel(torch.tensor([
			[
				[[0.0, 0.0, 0.0], [0.0, 20.0, 0.0]],
				[[10.0, 0.0, 0.0], [10.0, 20.0, 40.0]],
			]
		]))

		seed = fit._optimization_seed_xyz(
			model_init="model",
			config_seed=(999.0, 999.0, 999.0),
			mdl=mdl,
		)

		self.assertEqual(seed, (5.0, 10.0, 10.0))

	def test_non_init_modes_use_grid_center_and_seed_mode_uses_config_seed(self) -> None:
		mdl = _GridModel(torch.tensor([
			[
				[[1.0, 2.0, 3.0], [1.0, 4.0, 3.0]],
				[[3.0, 2.0, 3.0], [3.0, 4.0, 7.0]],
			]
		]))

		self.assertEqual(
			fit._optimization_seed_xyz(
				model_init="ext",
				config_seed=(999.0, 999.0, 999.0),
				mdl=mdl,
			),
			(2.0, 3.0, 4.0),
		)
		self.assertEqual(
			fit._optimization_seed_xyz(
				model_init="seed",
				config_seed=(9.0, 8.0, 7.0),
				mdl=mdl,
			),
			(9.0, 8.0, 7.0),
		)


if __name__ == "__main__":
	unittest.main()
