"""`--normal-mask-zero 1` must drop missing normals and keep valid ones, through sampling.

vc_ngrids writes (128, 128, 128) where it has no normal; a valid normal along z
is (128, 128, 255) or (128, 128, 1). Both store as (nx, ny) = (128, 128), so the
converter records validity in its own `normal_valid` channel while all three
components are still known, and the direction loss reads that channel. These
tests sample through FitData3D's dense sampler, so interpolation is included.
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


Z, Y, X = 6, 6, 6


def _volume(nx_u8: np.ndarray, ny_u8: np.ndarray, valid: np.ndarray | None) -> fit_data.FitData3D:
	t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint8))[None, None]
	return fit_data.FitData3D(
		cos=None,
		grad_mag=t(np.full((Z, Y, X), 128)),
		nx=t(nx_u8),
		ny=t(ny_u8),
		pred_dt=None,
		corr_points=None,
		winding_volume=None,
		origin_fullres=(0.0, 0.0, 0.0),
		spacing=(1.0, 1.0, 1.0),
		grad_mag_scale=128.0,
		cuda_gridsample=False,
		normal_valid=None if valid is None else t(np.where(valid, 255, 0)),
	)


def _tilted_mesh() -> torch.Tensor:
	"""A tilted 3x4 sheet (12 vertices), x at voxel MIDPOINTS (0.5, 1.5, ...)."""
	ys, xs = torch.meshgrid(torch.arange(3, dtype=torch.float32) + 1.0,
							torch.arange(4, dtype=torch.float32) + 0.5, indexing="ij")
	return torch.stack([xs, ys, 1.0 + 0.5 * xs], dim=-1).unsqueeze(0)  # (1, 3, 4, 3) as (D, H, W, xyz)


def _loss(vol: fit_data.FitData3D) -> tuple[float, float, float]:
	xyz = _tilted_mesh().requires_grad_(True)
	s = vol.grid_sample_fullres(xyz.detach(), channels={"grad_mag", "nx", "ny", "normal_valid"})
	nv = s.normal_valid
	res = types.SimpleNamespace(
		xyz_lr=xyz,
		gt_normal_lr=s.normal_3d,
		mask_lr=(s.grad_mag.squeeze(0).squeeze(0) > 0.0).float().unsqueeze(1),
		normal_valid_lr=None if nv is None else nv.squeeze(0).squeeze(0).unsqueeze(1),
	)
	opt_loss_dir.set_mask_zero_normals(True)
	loss, _, (mask,) = opt_loss_dir.normal_loss(res=res)
	loss.backward()
	return float(mask.sum()), float(loss.detach()), float(xyz.grad.abs().max())


def _encode(nx, ny, nz):
	return _hemisphere_encode(np.asarray(nx, np.uint8), np.asarray(ny, np.uint8), np.asarray(nz, np.uint8))


class NormalValidityTest(unittest.TestCase):
	def tearDown(self) -> None:
		opt_loss_dir.set_mask_zero_normals(False)

	def test_valid_normals_keep_their_exact_encoding(self) -> None:
		# missing, +z, -z, tilted
		sx, sy, n_flipped, valid = _encode([128, 128, 128, 218], [128, 128, 128, 128], [128, 255, 1, 218])
		self.assertEqual([(int(a), int(b)) for a, b in zip(sx, sy)], [(128, 128), (128, 128), (128, 128), (218, 128)])
		self.assertEqual(valid.tolist(), [False, True, True, True])
		self.assertEqual(n_flipped, 1)

	def _cancelling(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Valid normals (+0.6, 0, 0.8) and (-0.6, 0, 0.8) in alternating x columns: their x cancels halfway."""
		col = np.where(np.arange(X) % 2 == 0, 204, 52)               # 128 +- round(0.6 * 127)
		nx = np.broadcast_to(col, (Z, Y, X))
		sx, sy, _, valid = _encode(nx, np.full((Z, Y, X), 128), np.full((Z, Y, X), 230))
		return sx, sy, valid

	def test_midpoint_between_valid_normals_that_cancel_is_kept(self) -> None:
		sx, sy, valid = self._cancelling()
		self.assertTrue(valid.all())
		n, loss, grad = _loss(_volume(sx, sy, valid))
		self.assertEqual(n, 12.0)          # sampled pair is (0, 0) at every vertex, but all sources are valid
		self.assertGreater(loss, 0.1)
		self.assertGreater(grad, 0.0)

	def test_all_missing_neighbourhood_is_dropped(self) -> None:
		m = np.full((Z, Y, X), 128)
		sx, sy, _, valid = _encode(m, m, m)
		self.assertFalse(valid.any())
		n, loss, grad = _loss(_volume(sx, sy, valid))
		self.assertEqual((n, loss, grad), (0.0, 0.0, 0.0))

	def test_valid_z_axis_normals_are_kept(self) -> None:
		m = np.full((Z, Y, X), 128)
		sx, sy, _, valid = _encode(m, m, np.full((Z, Y, X), 255))
		n, loss, grad = _loss(_volume(sx, sy, valid))
		self.assertEqual(n, 12.0)
		self.assertGreater(loss, 0.1)
		self.assertGreater(grad, 0.0)

	def test_a_missing_voxel_drops_only_the_vertices_it_touches(self) -> None:
		sx, sy, valid = self._cancelling()
		valid = valid.copy()
		valid[:, 2, 3] = False             # voxels at y = 2, x = 3 (every z) have no normal
		# mesh rows sit exactly on y = 1, 2, 3, so only the y = 2 row samples them, and only the
		# two vertices whose x (2.5, 3.5) interpolates from x = 3
		n, _, _ = _loss(_volume(sx, sy, valid))
		self.assertEqual(n, 10.0)


class _FakeCache:
	"""Stands in for a streaming chunk cache: fixed channel list, every sample returns `value`."""
	def __init__(self, channels: list[str], value: int):
		self.channels = channels
		self.value = value

	def grid_sample(self, xyz, origin, inv_scale, *, diff=False, context=""):
		d, h, w, _ = xyz.shape
		return torch.full((len(self.channels), d, h, w), self.value, dtype=torch.uint8)


class LayoutTest(unittest.TestCase):
	def test_normal_valid_is_last_so_old_manifests_keep_their_indices(self) -> None:
		from labels_to_lasagna_normals import _channel_stack
		arr = {n: np.full((2, 2, 2), v, np.uint8) for n, v in
			   (("cos", 255), ("grad_mag", 128), ("nx", 140), ("ny", 120), ("pred_dt", 7), ("normal_valid", 255))}
		chans, names = _channel_stack(arr["cos"], arr["grad_mag"], arr["nx"], arr["ny"], arr["pred_dt"], arr["normal_valid"])
		self.assertEqual(names, ["cos", "grad_mag", "nx", "ny", "pred_dt", "normal_valid"])
		stacked = np.stack(chans)
		# a manifest saved for the five-channel layout reads slots 0-4 by name: pred_dt must still be 7, not 255
		for i, name in enumerate(["cos", "grad_mag", "nx", "ny", "pred_dt"]):
			self.assertTrue((stacked[i] == arr[name]).all(), name)
		_, names = _channel_stack(arr["cos"], arr["grad_mag"], arr["nx"], arr["ny"], None, arr["normal_valid"])
		self.assertEqual(names, ["cos", "grad_mag", "nx", "ny", "normal_valid"])

	def _streaming(self, groups: dict[str, _FakeCache]) -> fit_data.FitData3D:
		return fit_data.FitData3D(
			cos=None, grad_mag=None, nx=None, ny=None, pred_dt=None, corr_points=None, winding_volume=None,
			origin_fullres=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0), grad_mag_scale=128.0,
			sparse_caches=groups, _vol_size=(Z, Y, X),
		)

	def test_separate_normal_valid_array_is_selected_prefetched_and_sampled(self) -> None:
		import model as fit_model
		opt_loss_dir.set_mask_zero_normals(True)
		self.addCleanup(opt_loss_dir.set_mask_zero_normals, False)
		data = self._streaming({"normals": _FakeCache(["grad_mag", "nx", "ny"], 128),
								"validity": _FakeCache(["normal_valid"], 255)})
		needs = fit_model.ModelForwardNeeds(lr_data_channels=frozenset({"grad_mag", "nx", "ny"})).with_normal_validity(data)
		self.assertIn("normal_valid", needs.lr_data_channels)
		self.assertIn("normal_valid", needs.prefetch_channels())
		# the optimizer keeps a streaming cache only if the stage's prefetch channels name one of its channels
		active = [k for k, c in data.sparse_caches.items() if set(needs.prefetch_channels()) & set(c.channels)]
		self.assertEqual(sorted(active), ["normals", "validity"])
		s = data.grid_sample_fullres(_tilted_mesh(), channels=set(needs.lr_data_channels))
		self.assertTrue(torch.allclose(s.normal_valid, torch.ones_like(s.normal_valid)))

	def test_volumes_without_the_channel_are_unchanged(self) -> None:
		import model as fit_model
		data = self._streaming({"normals": _FakeCache(["grad_mag", "nx", "ny"], 128)})
		base = fit_model.ModelForwardNeeds(lr_data_channels=frozenset({"grad_mag", "nx", "ny"}))
		self.assertIs(base.with_normal_validity(data), base)
		no_normals = fit_model.ModelForwardNeeds(lr_data_channels=frozenset({"grad_mag"}))
		data2 = self._streaming({"validity": _FakeCache(["normal_valid"], 255)})
		self.assertIs(no_normals.with_normal_validity(data2), no_normals)


class ManifestLayoutTest(unittest.TestCase):
	"""A saved manifest must not read a regenerated flat array by the wrong positions."""

	WITH_DT = ["cos", "grad_mag", "nx", "ny", "pred_dt", "normal_valid"]
	NO_DT = ["cos", "grad_mag", "nx", "ny", "normal_valid"]

	def _check(self, declared: list[str], written: list[str] | None) -> None:
		attrs = {} if written is None else {"preprocess_params": {"channels": written}}
		fit_data._validate_group_zarr_shape(
			vol=types.SimpleNamespace(base_shape_zyx=None),
			group_name="labels",
			group=types.SimpleNamespace(channels=declared, scaledown=1),
			zarr_path="normals.zarr",
			shape=(len(written or declared), 4, 4, 4),
			attrs=attrs,
		)

	def test_regenerated_without_pred_dt_under_a_manifest_that_declares_it_stops(self) -> None:
		with self.assertRaisesRegex(ValueError, r"normal_valid.*--no-pred-dt"):
			self._check(["cos", "grad_mag", "nx", "ny", "pred_dt"], self.NO_DT)

	def test_validity_only_manifest_on_a_volume_with_pred_dt_stops(self) -> None:
		with self.assertRaisesRegex(ValueError, r"written with channels \['cos', 'grad_mag', 'nx', 'ny', 'pred_dt', 'normal_valid'\]"):
			self._check(self.NO_DT, self.WITH_DT)

	def test_matching_and_older_manifests_load(self) -> None:
		self._check(self.WITH_DT, self.WITH_DT)
		self._check(self.NO_DT, self.NO_DT)
		self._check(["cos", "grad_mag", "nx", "ny", "pred_dt"], self.WITH_DT)   # saved before normal_valid existed
		self._check(["cos", "grad_mag", "nx", "ny"], self.NO_DT)
		self._check(["cos", "grad_mag", "nx", "ny", "pred_dt"], None)           # arrays that record no layout

	def test_per_channel_3d_arrays_are_not_checked(self) -> None:
		fit_data._validate_group_zarr_shape(
			vol=types.SimpleNamespace(base_shape_zyx=None), group_name="nv",
			group=types.SimpleNamespace(channels=["normal_valid"], scaledown=1),
			zarr_path="nv.zarr", shape=(4, 4, 4), attrs={"preprocess_params": {"channels": ["pred_dt"]}},
		)


class MetadataTest(unittest.TestCase):
	def test_fit_help_renders_with_the_cutoff(self) -> None:
		import argparse, cli_opt
		p = argparse.ArgumentParser(prog="fit.py")
		cli_opt.add_args(p)
		text = " ".join(p.format_help().split())
		self.assertIn("99.8 % of its sample", text)
		self.assertIn("valid normals along z", text)

	def test_per_channel_3d_arrays_never_read_their_metadata(self) -> None:
		def unreadable():
			raise PermissionError("HTTP 403 on .zattrs")
		fit_data._validate_group_zarr_shape(
			vol=types.SimpleNamespace(base_shape_zyx=None), group_name="grad_mag",
			group=types.SimpleNamespace(channels=["grad_mag"], scaledown=1),
			zarr_path="grad_mag.zarr", shape=(4, 4, 4), attrs=unreadable,
		)

	def _unreadable_flat(self, declared: list[str]) -> None:
		def unreadable():
			raise PermissionError("HTTP 403 on .zattrs")
		fit_data._validate_group_zarr_shape(
			vol=types.SimpleNamespace(base_shape_zyx=None), group_name="labels",
			group=types.SimpleNamespace(channels=declared, scaledown=1),
			zarr_path="normals.zarr", shape=(5, 4, 4, 4), attrs=unreadable,
		)

	def test_flat_array_with_unreadable_metadata_stops_when_slot_4_is_declared(self) -> None:
		for declared in (["cos", "grad_mag", "nx", "ny", "pred_dt"], ["cos", "grad_mag", "nx", "ny", "normal_valid"]):
			with self.assertRaisesRegex(ValueError, r"could not be read \(PermissionError: HTTP 403"):
				self._unreadable_flat(declared)

	def test_flat_array_with_unreadable_metadata_loads_its_first_four_channels(self) -> None:
		self._unreadable_flat(["cos", "grad_mag", "nx", "ny"])

	def test_lazy_metadata_is_still_checked(self) -> None:
		with self.assertRaisesRegex(ValueError, "--no-pred-dt"):
			fit_data._validate_group_zarr_shape(
				vol=types.SimpleNamespace(base_shape_zyx=None), group_name="labels",
				group=types.SimpleNamespace(channels=["cos", "grad_mag", "nx", "ny", "pred_dt"], scaledown=1),
				zarr_path="normals.zarr", shape=(5, 4, 4, 4),
				attrs=lambda: {"preprocess_params": {"channels": ["cos", "grad_mag", "nx", "ny", "normal_valid"]}},
			)


class ReplaceWhenCompleteTest(unittest.TestCase):
	"""An interrupted regeneration must leave the previous volume readable (villa-review on e2c69fc), and
	the converter may only remove staging / backup directories it created (review on b14c773)."""

	def _volume(self, root: str, tag: str):
		import pathlib
		out = pathlib.Path(root) / "normals.zarr"
		out.mkdir()
		(out / "layout").write_text(tag)
		return out

	def _interrupted(self, root: str, state: str):
		"""The converter's own journal and directories, as a killed run leaves them."""
		import json, pathlib
		out = pathlib.Path(root) / "normals.zarr"
		tag = "0123456789abcdef0123456789abcdef"
		part, prev = out.with_name(f"normals.zarr.partial-{tag}"), out.with_name(f"normals.zarr.previous-{tag}")
		out.with_name("normals.zarr.replace-journal.json").write_text(json.dumps(
			{"tool": "labels_to_lasagna_normals", "state": state, "partial": part.name, "previous": prev.name}))
		return out, part, prev

	def _user_siblings(self, root: str):
		"""Directories the user made with the names earlier versions of this converter used."""
		import pathlib
		made = []
		for name in ("normals.zarr.previous", "normals.zarr.partial"):
			d = pathlib.Path(root) / name
			d.mkdir()
			(d / "mine").write_text("user backup")
			made.append(d)
		return made

	def _complete(self, path):
		path.mkdir()
		(path / "layout").write_text("cos,grad_mag,nx,ny,normal_valid")

	def test_failed_write_leaves_the_previous_volume_untouched(self) -> None:
		import tempfile
		from labels_to_lasagna_normals import _replace_when_complete
		with tempfile.TemporaryDirectory() as root:
			out = self._volume(root, "cos,grad_mag,nx,ny,pred_dt")

			def crash_before_metadata(path):
				path.mkdir()
				(path / "data").write_text("half of the new channels")
				raise KeyboardInterrupt

			with self.assertRaises(KeyboardInterrupt):
				_replace_when_complete(out, crash_before_metadata)
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,pred_dt")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr"])

			_replace_when_complete(out, self._complete)
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,normal_valid")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr"])

	def test_a_stop_between_the_renames_is_restored_even_if_the_retry_fails(self) -> None:
		import tempfile
		from labels_to_lasagna_normals import _replace_when_complete
		with tempfile.TemporaryDirectory() as root:
			out, part, prev = self._interrupted(root, "swapping")
			# state after `output.rename(previous)` and before `partial.rename(output)`
			self._volume(root, "cos,grad_mag,nx,ny,pred_dt").rename(prev)
			self._complete(part)
			self.assertFalse(out.exists())

			def crash(path):
				path.mkdir()
				raise KeyboardInterrupt

			with self.assertRaises(KeyboardInterrupt):
				_replace_when_complete(out, crash)
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,pred_dt")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr"])

			_replace_when_complete(out, self._complete)
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,normal_valid")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr"])

	def test_a_finished_swap_with_missed_cleanup_keeps_the_new_volume(self) -> None:
		import tempfile
		from labels_to_lasagna_normals import _replace_when_complete
		with tempfile.TemporaryDirectory() as root:
			out, _, prev = self._interrupted(root, "swapping")
			self._volume(root, "new")
			prev.mkdir()
			(prev / "layout").write_text("old")

			def crash(path):
				raise KeyboardInterrupt

			with self.assertRaises(KeyboardInterrupt):
				_replace_when_complete(out, crash)
			self.assertEqual((out / "layout").read_text(), "new")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr"])

	def test_a_retry_that_fails_before_writing_still_restores_the_volume(self) -> None:
		import pathlib, tempfile
		import labels_to_lasagna_normals as conv
		with tempfile.TemporaryDirectory() as root:
			out, _, prev = self._interrupted(root, "swapping")
			self._volume(root, "cos,grad_mag,nx,ny,pred_dt").rename(prev)
			with self.assertRaises(FileNotFoundError):     # the label TIFF does not exist: fails while reading input
				conv.main(["--input", str(pathlib.Path(root) / "missing.tif"), "--work-dir", str(pathlib.Path(root) / "work"),
						   "--output", str(out)])
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,pred_dt")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["normals.zarr", "work"])

	def test_user_created_siblings_are_preserved(self) -> None:
		"""The reviewer's case: a user's own normals.zarr.previous survives a failed and a successful run."""
		import pathlib, tempfile
		import labels_to_lasagna_normals as conv
		with tempfile.TemporaryDirectory() as root:
			out = self._volume(root, "cos,grad_mag,nx,ny,pred_dt")
			mine = self._user_siblings(root)
			with self.assertRaises(FileNotFoundError):
				conv.main(["--input", str(pathlib.Path(root) / "missing.tif"), "--work-dir", str(pathlib.Path(root) / "work"),
						   "--output", str(out)])

			def crash(path):
				path.mkdir()
				raise KeyboardInterrupt

			with self.assertRaises(KeyboardInterrupt):
				conv._replace_when_complete(out, crash)
			conv._replace_when_complete(out, self._complete)
			self.assertEqual((out / "layout").read_text(), "cos,grad_mag,nx,ny,normal_valid")
			for d in mine:
				self.assertEqual((d / "mine").read_text(), "user backup", d.name)
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()),
							 ["normals.zarr", "normals.zarr.partial", "normals.zarr.previous", "work"])

	def test_user_siblings_are_preserved_when_an_interrupted_swap_is_restored(self) -> None:
		import tempfile
		from labels_to_lasagna_normals import _restore_interrupted_output
		with tempfile.TemporaryDirectory() as root:
			out, part, prev = self._interrupted(root, "swapping")
			self._volume(root, "old").rename(prev)
			self._complete(part)
			mine = self._user_siblings(root)
			_restore_interrupted_output(out)
			self.assertEqual((out / "layout").read_text(), "old")
			self.assertEqual(sorted(p.name for p in out.parent.iterdir()),
							 ["normals.zarr", "normals.zarr.partial", "normals.zarr.previous"])
			for d in mine:
				self.assertEqual((d / "mine").read_text(), "user backup", d.name)

	def test_a_journal_the_converter_did_not_write_stops_before_touching_anything(self) -> None:
		import json, tempfile
		from labels_to_lasagna_normals import _replace_when_complete
		with tempfile.TemporaryDirectory() as root:
			out = self._volume(root, "old")
			mine = self._user_siblings(root)
			for body in ("not json", json.dumps({"tool": "labels_to_lasagna_normals", "state": "swapping",
												  "partial": "normals.zarr.partial", "previous": "normals.zarr.previous"})):
				out.with_name("normals.zarr.replace-journal.json").write_text(body)
				with self.assertRaises(RuntimeError):
					_replace_when_complete(out, self._complete)
				self.assertEqual((out / "layout").read_text(), "old")
				for d in mine:
					self.assertEqual((d / "mine").read_text(), "user backup", d.name)


class OptInExportTest(unittest.TestCase):
	"""normal_valid is written only with --export-normal-valid, and read only under --normal-mask-zero 1."""

	def _convert(self, root: str, export: bool, pred_dt: bool = True):
		import pathlib
		from unittest import mock
		import labels_to_lasagna_normals as conv
		ng = {"x/0": np.full((2, 4, 4), 128, np.uint8), "y/0": np.full((2, 4, 4), 128, np.uint8),
			  "z/0": np.where(np.arange(32).reshape(2, 4, 4) % 2, 255, 128).astype(np.uint8)}
		out = pathlib.Path(root) / "normals.zarr"
		binary = np.ones((8, 16, 16), np.uint8)
		with mock.patch.object(conv, "open_group", lambda _p: ng):
			conv._write_lasagna_zarr(pathlib.Path(root) / "ngrids", binary, out, step=4, density=128, chunk_size=4,
									 pred_dt_u8=np.full((2, 4, 4), 3, np.uint8) if pred_dt else None,
									 export_normal_valid=export)
		import json
		return out, json.loads((out / ".zattrs").read_text())["preprocess_params"]

	@staticmethod
	def _read(out):
		"""The converter's array, read back through vc_reader as the fitter reads it."""
		from vc_reader.reader import open_zarr
		r = open_zarr(str(out))
		return np.stack([np.asarray(r[c, :, :, :]) for c in range(int(r.shape[0]))])

	def test_new_output_directory_is_created(self) -> None:
		import pathlib, tempfile
		from labels_to_lasagna_normals import _replace_when_complete
		with tempfile.TemporaryDirectory() as root:
			out = pathlib.Path(root) / "new" / "subdir" / "normals.zarr"
			_replace_when_complete(out, lambda p: (p.mkdir(), (p / "layout").write_text("v1")))
			self.assertEqual((out / "layout").read_text(), "v1")
			self.assertEqual(sorted(x.name for x in out.parent.iterdir()), ["normals.zarr"])

	def test_default_layout_is_unchanged(self) -> None:
		import tempfile
		with tempfile.TemporaryDirectory() as root:
			out, pp = self._convert(root, export=False)
			self.assertEqual(pp["channels"], ["cos", "grad_mag", "nx", "ny", "pred_dt"])
			self.assertEqual(self._read(out).shape[0], 5)

	def test_flag_appends_normal_valid_last(self) -> None:
		import tempfile
		with tempfile.TemporaryDirectory() as root:
			out, pp = self._convert(root, export=True)
			self.assertEqual(pp["channels"], ["cos", "grad_mag", "nx", "ny", "pred_dt", "normal_valid"])
			a = self._read(out)
			self.assertEqual(a[4].tolist(), np.full((2, 4, 4), 3).tolist())     # pred_dt keeps slot 4
			self.assertEqual(sorted(np.unique(a[5]).tolist()), [0, 255])

	def test_cli_flag_reaches_the_writer(self) -> None:
		import labels_to_lasagna_normals as conv
		from unittest import mock
		seen = {}
		with mock.patch.object(conv, "_write_lasagna_zarr", lambda *a, **k: seen.update(k)), \
				mock.patch.object(conv.images, "read", lambda _p: np.ones((4, 4, 4), np.uint8)), \
				mock.patch.object(conv, "_compute_pred_dt", lambda *a: None):
			for argv, want in (([], False), (["--export-normal-valid"], True)):
				conv.main(["--input", "x.tif", "--work-dir", "unused", "--output", "unused.zarr",
						   "--skip-gen-normalgrids", "--skip-fit-normals"] + argv)
				self.assertIs(seen["export_normal_valid"], want)

	def test_validity_is_sampled_and_prefetched_only_under_mask_zero(self) -> None:
		import model as fit_model
		data = LayoutTest._streaming(None, {"normals": _FakeCache(["grad_mag", "nx", "ny", "normal_valid"], 128)})
		base = fit_model.ModelForwardNeeds(lr_data_channels=frozenset({"grad_mag", "nx", "ny"}))
		before = opt_loss_dir.mask_zero_normals_enabled()
		try:
			opt_loss_dir.set_mask_zero_normals(False)
			self.assertIs(base.with_normal_validity(data), base)
			opt_loss_dir.set_mask_zero_normals(True)
			self.assertIn("normal_valid", base.with_normal_validity(data).prefetch_channels())
		finally:
			opt_loss_dir.set_mask_zero_normals(before)


class ManifestExampleTest(unittest.TestCase):
	"""The converter-to-fitter manifest in docs/labels_to_fit_pipeline.md loads against the converter's output."""

	def test_documented_manifest_matches_the_converter_output(self) -> None:
		import json, pathlib, re, shutil, tempfile
		from lasagna_volume import LasagnaVolume
		doc = (pathlib.Path(ROOT) / "docs" / "labels_to_fit_pipeline.md").read_text()
		blocks = [json.loads(b) for b in re.findall(r"```json\n(\{.*?\})\n```", doc, re.S)]
		manifest = next(b for b in blocks if "groups" in b)
		with tempfile.TemporaryDirectory() as root:
			out, pp = OptInExportTest._convert(None, root, export=True)
			path = pathlib.Path(root) / "normals.lasagna.json"
			path.write_text(json.dumps(manifest))
			vol = LasagnaVolume.load(path)
			(name, group), = vol.groups.items()
			self.assertEqual(group.sd_fac, pp["scaledown"])                       # --step 4 -> scaledown 2
			self.assertEqual(vol.grad_mag_encode_scale / vol.grad_mag_factor, pp["grad_mag_encode_scale"])
			self.assertEqual(group.channels, pp["channels"])
			src = fit_data.resolve_streaming_zarr_source(vol, group)
			self.assertEqual(pathlib.Path(src.zarr_path).resolve(), out.resolve())
			from vc_reader.reader import open_zarr
			reader = open_zarr(src.zarr_path)
			fit_data._validate_group_zarr_shape(vol=vol, group_name=name, group=group, zarr_path=src.zarr_path,
												shape=tuple(reader.shape), attrs=lambda: reader.attrs)

	def test_documented_fit_command_parses_and_runs_the_normal_loss(self) -> None:
		"""The guide's stage config loads, its stage weights the normal loss, and its fit.py command
		parses with the config file it names (cannot run a fit here: no volume)."""
		import json, pathlib, re, shlex, tempfile
		import cli_json, fit, optimizer
		doc = (pathlib.Path(ROOT) / "docs" / "labels_to_fit_pipeline.md").read_text()
		stage_cfg = next(json.loads(b) for b in re.findall(r"```json\n(\{.*?\})\n```", doc, re.S) if "stages" in b)
		stages = optimizer.load_stages_cfg(dict(stage_cfg))
		self.assertTrue(stages)
		cmd = next(c for c in re.findall(r"```bash\n(.*?)\n```", doc, re.S)
				   if "normal_fit.json" in c and "--normal-mask-zero 1" in c)
		argv = shlex.split(cmd.replace("\\\n", " "))
		self.assertEqual(argv[:2], ["python", "lasagna/fit.py"])
		with tempfile.TemporaryDirectory() as root:
			cfg_path = pathlib.Path(root) / "normal_fit.json"
			cfg_path.write_text(json.dumps(stage_cfg))
			argv = [str(cfg_path) if a == "normal_fit.json" else a for a in argv[2:]]
			self.assertFalse(any(a.endswith(".json") and not pathlib.Path(a).exists()
								 for a in argv if a != "normals.lasagna.json"))
			parser = fit._build_parser()
			cfg_paths, rest = cli_json.split_cfg_argv(argv, parser)
			cfg = cli_json.merge_cfgs([str(p) for p in cfg_paths])
			cli_json.apply_defaults_from_cfg_args(parser, cfg)
			args = parser.parse_args(rest)
		self.assertEqual(args.model_init, "model")
		self.assertEqual(args.normal_mask_zero, 1)
		self.assertEqual(args.input, "normals.lasagna.json")
		self.assertEqual(args.model_input, "model.pt")


if __name__ == "__main__":
	unittest.main()
