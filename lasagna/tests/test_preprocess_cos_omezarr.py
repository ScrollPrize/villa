import json
import io
import unittest
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
import types
import builtins
from contextlib import chdir
from unittest import mock

import numpy as np
import torch
from vc_reader.reader import ZarrWriter, create_group, open_zarr

import tiled_predict3d as shared_predict3d


common_stub = types.ModuleType("common")
common_stub.load_unet = None
common_stub.unet_infer_tiled = None
sys.modules.setdefault("common", common_stub)

train_stub = types.ModuleType("train_unet_3d")
train_stub.build_model = None
sys.modules.setdefault("train_unet_3d", train_stub)


def _train_module():
	"""The module predict3d imports build_model from: the stub, or the real one when
	another test imported train_unet_3d first (the suite order must not matter)."""
	return sys.modules["train_unet_3d"]

from preprocess_cos_omezarr import (
	LasagnaCosPredict3DAdapter,
	_grad_mag_factor_from_input_sd,
	cli_main,
	run_preprocess_3d,
)
from input_level import InputLevel
from tiled_predict3d import (
	DEFAULT_FLUSH_WORKERS,
	DEFAULT_ACCUMULATOR_WORKERS,
	ModelAdapter,
	OmeZarrOutputAdapter,
	OutputAdapter,
	OutputChannelSpec,
	OutputProductSpec,
	PYRAMID_POLICY_CUSTOM,
	PYRAMID_POLICY_NONE,
	PYRAMID_POLICY_SCALAR,
	_CircularZBand,
	_read_tile_zarr,
	_plan_circular_z_depth,
	_atomic_zarr_write,
	_canonical_local_tile_positions,
	_canonical_tile_positions_for_output_region,
	_cleanup_predict3d_temp_files,
	_create_omezarr,
	run_tiled_inference_3d,
	resolve_inference_devices,
	_omezarr_chunk_exists,
	_omezarr_chunk_group_complete,
	_predict3d_overall_eta,
	_predict3d_tile_eta,
)
import preprocess_cos_omezarr as preprocess_wrapper
from omezarr_pyramid import (
	_pool_chunks,
	build_normal_omezarr_pyramid,
	build_scalar_omezarr_pyramid,
	invalidate_coarser_chunks,
)
from lasagna.tests.predict3d_spawn_helpers import (
	SpawnFileOutputAdapter,
	SpawnHardExitAdapter,
	SpawnIdentityAdapter,
)


class _StopAfterManifest(Exception):
	pass


def _write_zarr_array(path: Path, shape: tuple[int, int, int], value: int = 1) -> Path:
	ZarrWriter.create(path, shape=shape, chunks=(4, 4, 4), dtype="uint8", overwrite=True)[:] = np.full(shape, value, dtype=np.uint8)
	return path


def _write_predict3d_manifest(path: Path, groups: dict) -> None:
	path.write_text(
		json.dumps(
			{
				"version": 2,
				"source_to_base": 2.5,
				"base_shape_zyx": [8, 8, 8],
				"grad_mag_encode_scale": 1000.0,
				"grad_mag_factor": 9.0,
				"umbilicus_json": "umbilicus.json",
				"init_shell_dir": "init_shells",
				"crops": [[1, 2, 3, 4, 5, 6]],
				"groups": groups,
			}
		)
		+ "\n",
		encoding="utf-8",
	)


class _ConstantPredict3dModel:
	def eval(self):
		return self

	def __call__(self, tile_t: torch.Tensor) -> torch.Tensor:
		return torch.zeros(
			(tile_t.shape[0], 8, tile_t.shape[2], tile_t.shape[3], tile_t.shape[4]),
			dtype=torch.float32,
			device=tile_t.device,
		)


class _OnesPredict3dModel:
	def eval(self):
		return self

	def __call__(self, tile_t: torch.Tensor) -> torch.Tensor:
		return torch.ones(
			(tile_t.shape[0], 8, tile_t.shape[2], tile_t.shape[3], tile_t.shape[4]),
			dtype=torch.float32,
			device=tile_t.device,
		)


class _FakeModelAdapter:
	@property
	def output_products(self):
		return (
			OutputProductSpec(
				name="fiber_option0",
				level=2,
				scaledown=4,
				channels=("dir0_z", "dir1_z", "dir0_y", "dir1_y", "dir0_x", "dir1_x", "presence"),
				chunk_size=32,
			),
		)

	def load_model(self, *, device: torch.device):
		return object()

	def run_tile_inference(self, model, tile: torch.Tensor, *, device: torch.device):
		return tile

	def product_tensors_from_output(self, raw_output):
		return {self.output_products[0].name: raw_output}

	def finalize_product_slab(self, product, raw_slab):
		return {channel.name: raw_slab[index] for index, channel in enumerate(product.channels)}


class _FakeOutputAdapter:
	def product_chunk_complete(self, product: OutputProductSpec, *, chunk_origin_zyx):
		return False

	def write_product_chunk(self, product: OutputProductSpec, *, chunk_origin_zyx, data):
		pass

	def update_metadata(self, products):
		pass


class _SpyPredict3dAdapter:
	def __init__(self):
		self.calls = 0

	def run_tile_inference(self, model, tile: torch.Tensor, *, device: torch.device):
		self.calls += 1
		return model(tile)


class _IdentityProductAdapter:
	def __init__(self, product: OutputProductSpec):
		self._products = (product,)
		self.calls = 0

	@property
	def output_products(self):
		return self._products

	def load_model(self, *, device: torch.device):
		return object()

	def run_tile_inference(self, model, tile: torch.Tensor, *, device: torch.device):
		self.calls += 1
		_ = model
		return tile

	def product_tensors_from_output(self, raw_output):
		return {self._products[0].name: raw_output}


class _NativeStrideProductAdapter(_IdentityProductAdapter):
	def __init__(self, product: OutputProductSpec, native_output_stride: int):
		super().__init__(product)
		self.native_output_stride = int(native_output_stride)

	def run_tile_inference(self, model, tile: torch.Tensor, *, device: torch.device):
		self.calls += 1
		_ = model, device
		return torch.nn.functional.avg_pool3d(
			tile,
			kernel_size=self.native_output_stride,
			stride=self.native_output_stride,
			ceil_mode=True,
		)


class _RaisingProductAdapter(_IdentityProductAdapter):
	def run_tile_inference(self, model, tile: torch.Tensor, *, device: torch.device):
		self.calls += 1
		_ = model, tile, device
		raise AssertionError("resume should skip completed product chunks")


class PreprocessCosOmezarrTests(unittest.TestCase):
	def test_native_accumulator_matches_numpy_for_half_float_and_strides(self):
		module = shared_predict3d._accumulator_native_module()
		if not module:
			self.skipTest("optional accumulator_add extension is not built")
		rng = np.random.default_rng(712)
		for dtype in (np.float16, np.float32):
			base = np.zeros((5, 9, 43), dtype=dtype)
			destination = base[1:4, 1:8:2, 2:39]
			destination[:] = rng.standard_normal(destination.shape).astype(dtype)
			source = (rng.standard_normal(destination.shape) * 0.125).astype(np.float32)
			reference = np.array(destination, copy=True)
			np.add(reference, source, out=reference, casting="unsafe")
			for backend in ("scalar", "auto"):
				actual_base = base.copy()
				actual = actual_base[1:4, 1:8:2, 2:39]
				module.add_inplace(actual, source, backend)
				np.testing.assert_array_equal(actual, reference)
		self.assertIn(module.backend(), {"scalar", "avx512"})
		# Exercise every binary16 input, including subnormals, infinities and
		# NaNs; finite values must match NumPy bit-for-bit for one add.
		all_half = np.arange(65536, dtype=np.uint16).view(np.float16).reshape(1, 256, 256)
		increment = np.full(all_half.shape, 0.00031, dtype=np.float32)
		with np.errstate(invalid="ignore", over="ignore"):
			reference = np.add(all_half, increment, out=np.empty_like(all_half), casting="unsafe")
		for backend in ("scalar", "auto"):
			actual = all_half.copy()
			module.add_inplace(actual, increment, backend)
			finite = np.isfinite(reference)
			np.testing.assert_array_equal(actual[finite], reference[finite])
			np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))

	def test_input_tile_cpu_conversion_preserves_uint8_and_uint16_mapping(self):
		u8 = np.array([0, 1, 127, 255], dtype=np.uint8).reshape(1, 2, 2)
		actual_u8 = shared_predict3d._input_tile_to_device(u8, torch.device("cpu")).numpy()[0, 0]
		np.testing.assert_array_equal(actual_u8, u8.astype(np.float32) / 255.0)
		u16 = np.array([0, 256, 257, 65534, 65535], dtype=np.uint16).reshape(1, 1, 5)
		actual_u16 = shared_predict3d._input_tile_to_device(u16, torch.device("cpu")).numpy()[0, 0]
		expected_u16 = (u16 // 257).astype(np.uint8).astype(np.float32) / 255.0
		np.testing.assert_array_equal(actual_u16, expected_u16)

	def test_serial_prefetch_inference_outputs_input_values(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Output:
			def __init__(self):
				self.chunks = {}

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.chunks[chunk_origin_zyx] = np.array(data["value"], copy=True)

		with tempfile.TemporaryDirectory() as td:
			path = Path(td) / "input.zarr"
			path.mkdir()
			data = (np.arange(8 * 4 * 4, dtype=np.uint16) * np.uint16(257)).reshape(8, 4, 4)
			(path / ".zarray").write_text(json.dumps({
				"zarr_format": 2, "shape": [8, 4, 4], "chunks": [4, 4, 4],
				"dtype": "<u2", "compressor": None, "fill_value": 0,
				"order": "C", "filters": None, "dimension_separator": ".",
			}))
			for zc in range(2):
				(path / f"{zc}.0.0").write_bytes(data[zc*4:(zc+1)*4].tobytes(order="C"))
			common = dict(
				crop_slices=(0, 8, 0, 4, 0, 4), device=torch.device("cpu"),
				products=(product,), output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
				full_output_shapes_zyx={"identity": (8, 4, 4)}, tile_size=4,
				overlap=0, border=0, tmp_dir=td,
			)
			outputs = []
			for prefetch in (1, 2):
				adapter = _IdentityProductAdapter(product)
				output = Output()
				run_tiled_inference_3d(
					adapter.load_model(device=torch.device("cpu")), open_zarr(path),
					model_adapter=adapter, output_adapter=output,
						
					prefetch_tiles_per_gpu=prefetch, **common,
				)
				outputs.append(output.chunks)
			self.assertEqual(set(outputs[0]), set(outputs[1]))
			for origin in outputs[0]:
				np.testing.assert_array_equal(outputs[0][origin], outputs[1][origin])

	def test_shared_multi_gpu_device_resolution(self):
		self.assertEqual(
			resolve_inference_devices(device=None, cuda_available=False, cuda_count=0, mps_available=False),
			(torch.device("cpu"),),
		)
		self.assertEqual(
			resolve_inference_devices(devices="all", cuda_available=True, cuda_count=3),
			(torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:2")),
		)
		self.assertEqual(
			resolve_inference_devices(devices="cuda,cuda:2", cuda_available=True, cuda_count=3),
			(torch.device("cuda:0"), torch.device("cuda:2")),
		)
		with self.assertRaisesRegex(ValueError, "either --device or --devices"):
			resolve_inference_devices(device="cuda", devices="all", cuda_available=True, cuda_count=2)
		with self.assertRaisesRegex(ValueError, "duplicate"):
			resolve_inference_devices(devices="cuda,cuda:0", cuda_available=True, cuda_count=2)

	def test_auto_device_keeps_shared_cuda_then_cpu_default(self):
		# Other callers (including Fiber inference) have not opted into MPS.
		with mock.patch.object(torch.backends.mps, "is_available", side_effect=AssertionError("MPS queried")):
			for device in (None, "auto"):
				for cuda in (False, True):
					with self.subTest(device=device, cuda=cuda):
						self.assertEqual(
							resolve_inference_devices(device=device, cuda_available=cuda, cuda_count=int(cuda)),
							(torch.device("cuda:0" if cuda else "cpu"),),
						)
		for auto_mps in (False, True):
			with self.subTest(auto_mps=auto_mps):
				self.assertEqual(
					resolve_inference_devices(device="mps", auto_mps=auto_mps, cuda_available=False, cuda_count=0),
					(torch.device("mps"),),
				)

	def test_auto_device_opt_in_prefers_cuda_then_mps_then_cpu(self):
		# Auto selection asks torch, so both backends are mocked and no GPU is touched.
		def resolve(*, cuda: bool, mps: bool, **kwargs):
			with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
				 mock.patch.object(torch.cuda, "device_count", return_value=1 if cuda else 0), \
				 mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
				return resolve_inference_devices(auto_mps=True, **kwargs)

		self.assertEqual(resolve(cuda=False, mps=True), (torch.device("mps"),))
		self.assertEqual(resolve(cuda=False, mps=True, device="auto"), (torch.device("mps"),))
		self.assertEqual(resolve(cuda=True, mps=True), (torch.device("cuda:0"),))
		self.assertEqual(resolve(cuda=False, mps=False), (torch.device("cpu"),))
		# An explicit device still wins over the automatic choice.
		self.assertEqual(resolve(cuda=False, mps=True, device="cpu"), (torch.device("cpu"),))
		self.assertEqual(resolve(cuda=True, mps=True, device="cpu"), (torch.device("cpu"),))
		self.assertEqual(resolve(cuda=True, mps=False, device="cuda"), (torch.device("cuda:0"),))
		self.assertEqual(
			resolve_inference_devices(auto_mps=True, cuda_available=False, cuda_count=0, mps_available=True),
			(torch.device("mps"),),
		)
		# CUDA hosts resolve exactly as before, without asking about MPS.
		with mock.patch.object(torch.backends.mps, "is_available", side_effect=AssertionError("MPS queried")):
			self.assertEqual(
				resolve_inference_devices(auto_mps=True, cuda_available=True, cuda_count=2),
				(torch.device("cuda:0"),),
			)

	def test_shared_tile_events_are_lazy_and_mark_row_flushes(self):
		events = shared_predict3d._iter_canonical_tile_events((0, 4), (0, 4), (0, 4), 8)
		self.assertNotIsInstance(events, (list, tuple))
		self.assertEqual(next(events), (0, 0, 0, False, 4))
		self.assertEqual(next(events), (0, 0, 4, False, 4))
		self.assertEqual(next(events), (0, 4, 0, False, 4))
		self.assertEqual(next(events), (0, 4, 4, True, 4))
		self.assertEqual(next(events), (4, 0, 0, False, 8))

	def test_accumulation_frontier_reserves_capacity_from_later_results(self):
		events = {
			10: {"status": "done_skip"},
			11: {"status": "reading"},
			**{sequence: {"status": "ready"} for sequence in range(12, 28)},
		}
		self.assertEqual(shared_predict3d._frontier_slot_reservation(events, 10), 1)
		free_inputs = free_results = 16
		for sequence in range(12, 27):
			self.assertTrue(shared_predict3d._shared_slot_pair_available(
				events=events, frontier_sequence=10, sequence=sequence,
				free_input_count=free_inputs, free_result_count=free_results,
			))
			free_inputs -= 1
			free_results -= 1
		self.assertEqual((free_inputs, free_results), (1, 1))
		self.assertFalse(shared_predict3d._shared_slot_pair_available(
			events=events, frontier_sequence=10, sequence=27,
			free_input_count=free_inputs, free_result_count=free_results,
		))
		events[11]["status"] = "ready"
		self.assertTrue(shared_predict3d._shared_slot_pair_available(
			events=events, frontier_sequence=10, sequence=11,
			free_input_count=1, free_result_count=1,
		))
		events[11]["status"] = "assigned"
		self.assertEqual(shared_predict3d._frontier_slot_reservation(events, 10), 0)
		events[11]["status"] = "ready"
		message = shared_predict3d._frontier_capacity_deadlock(
			events=events, frontier_sequence=10, free_inputs=(0,), free_results=(),
			slot_owners={
				("result", 0): (0, 12, "gpu-result"),
				("result", 1): (0, 13, "gpu"),
			},
		)
		self.assertIn("raw_frontier=10 effective_frontier=11", message)
		self.assertIn("skipped_prefix=[10] status=ready", message)
		self.assertIsNone(shared_predict3d._frontier_capacity_deadlock(
			events=events, frontier_sequence=10, free_inputs=(0,), free_results=(2,),
			slot_owners={("result", 0): (0, 12, "gpu-result")},
		))
		self.assertIsNone(shared_predict3d._frontier_capacity_deadlock(
			events=events, frontier_sequence=10, free_inputs=(), free_results=(),
			slot_owners={("result", 0): (0, 10, "accumulating")},
		))

	def test_progress_refresh_is_not_suppressed_for_piped_stdout(self):
		ticks = iter((0.0, 0.5, 1.1, 61.1))
		emitter = shared_predict3d._Predict3dProgressEmitter(clock=lambda: next(ticks))
		with mock.patch.object(sys.stdout, "isatty", return_value=False), mock.patch(
			"sys.stdout", new_callable=io.StringIO,
		) as output:
			emitter.emit("first", done=1, total=4)
			emitter.emit("second", done=2, total=4)
			emitter.emit("third", done=3, total=4)
		self.assertEqual(output.getvalue(), "\rsecond  \rthird\n")

	def test_progress_force_reports_flush_completion_without_more_tiles(self):
		emitter = shared_predict3d._Predict3dProgressEmitter(clock=lambda: 0.0)
		with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
			emitter.emit("tiles done, flushing", done=2, total=2)
			emitter.emit("suppressed", done=2, total=2)
			emitter.emit("final_z=8/8", done=2, total=2, force=True)
		self.assertEqual(output.getvalue(), "tiles done, flushing\nfinal_z=8/8\n")

	def test_shared_result_layout_is_packed_without_queue_payloads(self):
		layouts, total = shared_predict3d._packed_layouts((
			("product:a", (7, 16, 16, 16), np.float32),
			("weight:4", (16, 16, 16), np.float32),
		))
		self.assertEqual(layouts[0].offset, 0)
		self.assertGreaterEqual(layouts[1].offset, layouts[0].nbytes)
		self.assertGreaterEqual(total, layouts[1].offset + layouts[1].nbytes)
		self.assertEqual(total % 64, 0)

	def test_lasagna_calibrated_worker_prepares_instance_norm_buffers(self):
		cos = OutputProductSpec(name="cos", level=0, scaledown=1, channels=("cos",), chunk_size=4)
		normal = OutputProductSpec(
			name="normal", level=0, scaledown=1,
			channels=("grad_mag", "nx", "ny"), accumulator_channel_count=7,
			chunk_size=4,
		)
		adapter = LasagnaCosPredict3DAdapter(
			checkpoint="unused.pt", tile_size=4, device_name="cpu",
			cos_product=cos, normal_product=normal,
		)
		adapter.calibrated_instance_norm = True
		layer = torch.nn.InstanceNorm3d(3, track_running_stats=False)
		adapter.prepare_model_for_state_load(layer, {}, device=torch.device("cpu"))
		self.assertTrue(layer.track_running_stats)
		self.assertEqual(tuple(layer.running_mean.shape), (3,))
		self.assertEqual(tuple(layer.running_var.shape), (3,))

	def test_shared_worker_uses_descriptor_queues_and_shared_results(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		input_layouts, input_bytes = shared_predict3d._packed_layouts((("input", (4, 4, 4), np.uint8),))
		result_layouts, result_bytes = shared_predict3d._packed_layouts((
			("product:identity", (1, 4, 4, 4), np.float32),
			("weight:1", (4, 4, 4), np.float32),
		))
		input_shm = shared_predict3d.shared_memory.SharedMemory(create=True, size=input_bytes)
		result_shm = shared_predict3d.shared_memory.SharedMemory(create=True, size=result_bytes)
		ctx = shared_predict3d.mp.get_context("spawn")
		work_queue = ctx.Queue(maxsize=1)
		result_queue = ctx.Queue(maxsize=4)
		input_specs = (shared_predict3d._SharedSlotSpec(input_shm.name, input_bytes, input_layouts),)
		result_specs = (shared_predict3d._SharedSlotSpec(result_shm.name, result_bytes, result_layouts),)
		process = ctx.Process(
			target=shared_predict3d._multi_gpu_worker_main,
			args=(0, "cpu", SpawnIdentityAdapter(product), {"gain": torch.tensor(2.0)}, 4,
				np.ones(4, dtype=np.float32), {"identity": 1}, 1, input_specs,
				result_specs, work_queue, result_queue),
		)
		try:
			shared_predict3d._slot_array(input_shm, input_layouts[0])[:] = 255
			process.start()
			work_queue.put((0, (0, 0, 0), 0, 0, ("identity",)))
			messages = [result_queue.get(timeout=20), result_queue.get(timeout=20)]
			self.assertEqual([message[0] for message in messages], ["input_released", "result"])
			layouts = {layout.name: layout for layout in result_layouts}
			np.testing.assert_array_equal(
				shared_predict3d._slot_array(result_shm, layouts["product:identity"]),
				np.full((1, 4, 4, 4), 2.0, dtype=np.float32),
			)
			np.testing.assert_array_equal(
				shared_predict3d._slot_array(result_shm, layouts["weight:1"]),
				np.ones((4, 4, 4), dtype=np.float32),
			)
		finally:
			try:
				work_queue.put_nowait(None)
			except Exception:
				pass
			process.join(timeout=10)
			if process.is_alive():
				process.terminate()
				process.join(timeout=10)
			work_queue.close()
			result_queue.close()
			input_shm.close()
			input_shm.unlink()
			result_shm.close()
			result_shm.unlink()

	def test_shared_parallel_pipeline_matches_serial_output_exactly(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Output:
			def __init__(self):
				self.chunks = {}

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.chunks[chunk_origin_zyx] = np.array(data["value"], copy=True)

		# Four Z bands and four tiles per band exceed both the two shared slots
		# and the bounded read window, while the delayed first tile forces
		# out-of-order GPU completion.
		volume = (np.arange(16 * 8 * 8, dtype=np.uint16) * np.uint16(257)).reshape(16, 8, 8)
		serial_output = Output()

		class DelayedCacheTask:
			def __init__(self, polls):
				self.polls = int(polls)

			def done(self):
				if self.polls > 0:
					self.polls -= 1
					return False
				return True

			def result(self):
				if self.polls > 0:
					raise RuntimeError("live-cache result collected before completion")
				return None

			def cancel(self):
				return False

		class RemoteInputLevel:
			shape = (16, 8, 8)
			remote = True
			read_ahead_tiles = 10

			def __init__(self):
				self.requests = []

			def request_region(self, bounds):
				self.requests.append(bounds)
				return DelayedCacheTask(1 + len(self.requests) % 3)

			def region_has_chunks(self, bounds):
				return True

			def snapshot(self):
				return {"remote": True}

		common = dict(
			crop_slices=(0, 16, 0, 8, 0, 8), device=torch.device("cpu"),
			products=(product,), output_regions_zyx={"identity": (0, 0, 0, 16, 8, 8)},
			full_output_shapes_zyx={"identity": (16, 8, 8)}, tile_size=4,
			overlap=0, border=0, product_accumulator_dtype="float16",
		)
		with tempfile.TemporaryDirectory() as td:
			remote_input = RemoteInputLevel()
			serial_adapter = _IdentityProductAdapter(product)
			run_tiled_inference_3d(
				serial_adapter.load_model(device=torch.device("cpu")), volume,
				model_adapter=serial_adapter, output_adapter=serial_output,
				tmp_dir=td, **common,
			)
			for label, selected_input in (("local", None), ("live", remote_input)):
				parallel_root = Path(td) / f"parallel-output-{label}"
				parallel_output = SpawnFileOutputAdapter(str(parallel_root), delay_s=0.01)
				parallel_adapter = SpawnIdentityAdapter(product, delay_zero_origin=True)
				run_tiled_inference_3d(
					None, volume, model_adapter=parallel_adapter,
					output_adapter=parallel_output, tmp_dir=td,
					devices=(torch.device("cpu"), torch.device("cpu")),
					slots_per_gpu=1, prefetch_workers=2, prefetch_tiles_per_gpu=1,
					accumulator_workers=2, flush_workers=2,
					input_level=selected_input, **common,
				)
				self.assertEqual(
					len(list(parallel_root.glob("chunk_*.npy"))), len(serial_output.chunks),
				)
				for origin, expected in serial_output.chunks.items():
					path = parallel_root / ("chunk_" + "_".join(str(v) for v in origin) + ".npy")
					np.testing.assert_array_equal(expected, np.load(path))
		self.assertEqual(len(remote_input.requests), 16)

	def test_shared_runner_composes_native_and_requested_output_stride(self):
		product = OutputProductSpec(
			name="identity", level=2, scaledown=4, inference_scaledown=4,
			channels=("value",), chunk_size=2,
		)

		class Output:
			def __init__(self):
				self.chunks = {}

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.chunks[chunk_origin_zyx] = np.array(data["value"], copy=True)

		volume = np.full((8, 8, 8), 255, dtype=np.uint8)
		adapter = _NativeStrideProductAdapter(product, native_output_stride=4)
		output = Output()
		with tempfile.TemporaryDirectory() as td:
			with mock.patch(f"{run_tiled_inference_3d.__module__}._accumulator_native_module", return_value=None):
				run_tiled_inference_3d(
					adapter.load_model(device=torch.device("cpu")), volume,
					crop_slices=(0, 8, 0, 8, 0, 8), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=output, products=(product,),
					output_regions_zyx={"identity": (0, 0, 0, 2, 2, 2)},
					full_output_shapes_zyx={"identity": (2, 2, 2)},
					tile_size=8, overlap=0, border=0, tmp_dir=td,
				)
		self.assertEqual(set(output.chunks), {(0, 0, 0)})
		self.assertEqual(output.chunks[(0, 0, 0)].shape, (2, 2, 2))
		self.assertTrue(np.all(output.chunks[(0, 0, 0)] > 0))

		incompatible = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=2,
		)
		with tempfile.TemporaryDirectory() as td:
			with self.assertRaisesRegex(ValueError, "native model output stride 4"):
				run_tiled_inference_3d(
					object(), volume,
					crop_slices=(0, 8, 0, 8, 0, 8), device=torch.device("cpu"),
					model_adapter=_NativeStrideProductAdapter(incompatible, 4),
					output_adapter=Output(), products=(incompatible,),
					output_regions_zyx={"identity": (0, 0, 0, 8, 8, 8)},
					full_output_shapes_zyx={"identity": (8, 8, 8)},
					tile_size=8, overlap=0, border=0, tmp_dir=td,
				)

	def test_shared_parallel_pipeline_matches_serial_exactly(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Output:
			def __init__(self):
				self.chunks = {}

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.chunks[chunk_origin_zyx] = np.array(data["value"], copy=True)

		volume = (np.arange(8 * 4 * 4, dtype=np.uint16) * np.uint16(257)).reshape(8, 4, 4)
		with tempfile.TemporaryDirectory() as td:
			path = Path(td) / "input.zarr"
			path.mkdir()
			(path / ".zarray").write_text(json.dumps({
				"zarr_format": 2, "shape": [8, 4, 4], "chunks": [4, 4, 4],
				"dtype": "<u2", "compressor": None, "fill_value": 0,
				"order": "C", "filters": None, "dimension_separator": ".",
			}))
			for zc in range(2):
				(path / f"{zc}.0.0").write_bytes(volume[zc*4:(zc+1)*4].tobytes(order="C"))
			outputs = []
			for devices in ((torch.device("cpu"),), (torch.device("cpu"), torch.device("cpu"))):
				output = Output()
				adapter = SpawnIdentityAdapter(product)
				run_tiled_inference_3d(
					adapter.load_model(device=torch.device("cpu")) if len(devices) == 1 else None,
					open_zarr(path), crop_slices=(0, 8, 0, 4, 0, 4),
					device=torch.device("cpu"), model_adapter=adapter, output_adapter=output,
					products=(product,), output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
					full_output_shapes_zyx={"identity": (8, 4, 4)}, tile_size=4,
					overlap=0, border=0, tmp_dir=td,
					devices=devices, slots_per_gpu=1,
						
					prefetch_tiles_per_gpu=2,
				)
				outputs.append(output.chunks)
			self.assertEqual(set(outputs[0]), set(outputs[1]))
			for origin in outputs[0]:
				np.testing.assert_array_equal(outputs[0][origin], outputs[1][origin])

	def test_shared_parallel_pipeline_profile_reports_bounded_stage_aggregates(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Output:
			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				pass

		with tempfile.TemporaryDirectory() as td:
			stream = io.StringIO()
			with mock.patch("sys.stdout", stream):
				run_tiled_inference_3d(
					None, np.ones((8, 4, 4), dtype=np.uint8),
					crop_slices=(0, 8, 0, 4, 0, 4), device=torch.device("cpu"),
					model_adapter=SpawnIdentityAdapter(product), output_adapter=Output(),
					products=(product,), output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
					full_output_shapes_zyx={"identity": (8, 4, 4)}, tile_size=4,
					overlap=0, border=0, tmp_dir=td,
					devices=(torch.device("cpu"), torch.device("cpu")),
					slots_per_gpu=1, prefetch_workers=2, profile_pipeline=True,
				)
			text = stream.getvalue()
		self.assertIn("[predict3d:profile] loader reads=2", text)
		self.assertIn("effective_request_concurrency=", text)
		self.assertIn("cpu_convert_wall_s=", text)
		self.assertIn("result_receive_lag_sum=", text)

	def test_shared_parallel_pipeline_detects_hard_worker_exit(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Output:
			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				raise AssertionError("a crashed worker must not produce output")

		with tempfile.TemporaryDirectory() as td:
			with self.assertRaisesRegex(RuntimeError, "exited unexpectedly with code 23"):
				run_tiled_inference_3d(
					None, np.ones((4, 4, 4), dtype=np.uint8),
					crop_slices=(0, 4, 0, 4, 0, 4), device=torch.device("cpu"),
					model_adapter=SpawnHardExitAdapter(product), output_adapter=Output(),
					products=(product,), output_regions_zyx={"identity": (0, 0, 0, 4, 4, 4)},
					full_output_shapes_zyx={"identity": (4, 4, 4)}, tile_size=4,
					overlap=0, border=0, tmp_dir=td,
					devices=(torch.device("cpu"), torch.device("cpu")),
					slots_per_gpu=1, prefetch_workers=1,
				)

	def test_predict3d_has_no_legacy_inference_entry_point(self):
		self.assertFalse(hasattr(shared_predict3d, "_infer_tiled_3d"))

	def test_output_product_spec_normalizes_and_validates_bundle(self):
		spec = OutputProductSpec(
			name="fiber_option0",
			level=2,
			scaledown=4,
			channels=(
				"dir0_z",
				OutputChannelSpec("dir1_z", relative_path="option0/dir1_z.ome.zarr"),
				"dir0_y",
				"dir1_y",
				"dir0_x",
				"dir1_x",
				"presence",
			),
			chunk_size=32,
			dtype="uint8",
			value_range=(0, 255),
			pyramid_policy=PYRAMID_POLICY_NONE,
		)

		self.assertEqual(spec.channel_count, 7)
		self.assertEqual(
			spec.channel_names,
			("dir0_z", "dir1_z", "dir0_y", "dir1_y", "dir0_x", "dir1_x", "presence"),
		)
		self.assertEqual(spec.dtype, np.dtype("uint8"))
		self.assertEqual(spec.value_range, (0.0, 255.0))

		with self.assertRaises(ValueError):
			OutputProductSpec(
				name="bad",
				level=0,
				scaledown=1,
				channels=("presence", "presence"),
				chunk_size=32,
			)
		with self.assertRaises(ValueError):
			OutputProductSpec(
				name="bad",
				level=0,
				scaledown=0,
				channels=("presence",),
				chunk_size=32,
			)

	def test_product_manifest_does_not_write_trace_scale_aliases(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			output_path = root / "fiber.lasagna.json"
			product = OutputProductSpec(
				name="fiber_option_000",
				level=4,
				scaledown=16,
				inference_scaledown=4,
				channels=(
					OutputChannelSpec("presence", relative_path=str(root / "presence.ome.zarr")),
					OutputChannelSpec("nx", relative_path=str(root / "nx.ome.zarr")),
					OutputChannelSpec("ny", relative_path=str(root / "ny.ome.zarr")),
				),
				chunk_size=64,
			)

			shared_predict3d.write_lasagna_product_manifest(
				output_path=output_path,
				products=(product,),
				base_shape_zyx=(64, 64, 64),
			)

			raw = json.loads(output_path.read_text(encoding="utf-8"))
			self.assertNotIn("trace_to_base_scale", raw)
			self.assertNotIn("prediction_to_base_scale", raw)
			self.assertNotIn("prediction_spacing_in_trace_voxels", raw)
			self.assertNotIn("inference_scaledown_factor", raw)
			self.assertEqual(raw["groups"]["presence"]["scaledown"], 4)
			self.assertNotIn("inference_scaledown", raw["groups"]["presence"])
			self.assertNotIn("inference_scaledown", raw["groups"]["nx"])
			self.assertNotIn("inference_scaledown", raw["groups"]["ny"])

			from lasagna_volume import LasagnaVolume

			loaded = LasagnaVolume.load(output_path)
			self.assertEqual(loaded.groups["presence"].scaledown, 4)

	def test_predict3d_adapter_protocols_are_runtime_checkable(self):
		self.assertIsInstance(_FakeModelAdapter(), ModelAdapter)
		self.assertIsInstance(_FakeOutputAdapter(), OutputAdapter)

	def test_lasagna_predict3d_adapter_schema_keeps_current_products(self):
		adapter = LasagnaCosPredict3DAdapter(
			checkpoint="model.pt",
			tile_size=64,
			device_name="cpu",
			cos_product=OutputProductSpec(
				name=LasagnaCosPredict3DAdapter.COS_PRODUCT,
				level=1,
				scaledown=2,
				channels=(OutputChannelSpec("cos", relative_path="cos.ome.zarr"),),
				chunk_size=32,
				pyramid_policy=PYRAMID_POLICY_SCALAR,
			),
			normal_product=OutputProductSpec(
				name=LasagnaCosPredict3DAdapter.NORMAL_PRODUCT,
				level=2,
				scaledown=4,
				channels=(
					OutputChannelSpec("grad_mag", relative_path="grad_mag.ome.zarr"),
					OutputChannelSpec("nx", relative_path="nx.ome.zarr"),
					OutputChannelSpec("ny", relative_path="ny.ome.zarr"),
				),
				chunk_size=32,
				pyramid_policy=PYRAMID_POLICY_CUSTOM,
				accumulator_channel_count=LasagnaCosPredict3DAdapter.NORMAL_RAW_CHANNEL_COUNT,
			),
			pred_dt_product=OutputProductSpec(
				name=LasagnaCosPredict3DAdapter.PRED_DT_PRODUCT,
				level=1,
				scaledown=2,
				channels=(OutputChannelSpec("pred_dt", relative_path="pred_dt.ome.zarr"),),
				chunk_size=32,
				pyramid_policy=PYRAMID_POLICY_SCALAR,
			),
		)

		self.assertIsInstance(adapter, ModelAdapter)
		self.assertEqual(
			[product.name for product in adapter.model_output_products],
			[
				LasagnaCosPredict3DAdapter.COS_PRODUCT,
				LasagnaCosPredict3DAdapter.NORMAL_PRODUCT,
			],
		)
		self.assertEqual(
			adapter.normal_product.channel_names,
			("grad_mag", "nx", "ny"),
		)
		self.assertEqual(adapter.normal_product.channel_count, 3)
		self.assertEqual(
			adapter.normal_product.raw_channel_count,
			LasagnaCosPredict3DAdapter.NORMAL_RAW_CHANNEL_COUNT,
		)
		self.assertEqual(
			[product.name for product in adapter.derived_output_products],
			[LasagnaCosPredict3DAdapter.PRED_DT_PRODUCT],
		)

	def test_lasagna_adapter_rejects_three_channel_normal_accumulator(self):
		cos = OutputProductSpec(
			name=LasagnaCosPredict3DAdapter.COS_PRODUCT,
			level=1,
			scaledown=2,
			channels=(OutputChannelSpec("cos", relative_path="cos.ome.zarr"),),
			chunk_size=32,
		)
		normal = OutputProductSpec(
			name=LasagnaCosPredict3DAdapter.NORMAL_PRODUCT,
			level=2,
			scaledown=4,
			channels=(
				OutputChannelSpec("grad_mag", relative_path="grad_mag.ome.zarr"),
				OutputChannelSpec("nx", relative_path="nx.ome.zarr"),
				OutputChannelSpec("ny", relative_path="ny.ome.zarr"),
			),
			chunk_size=32,
		)
		with self.assertRaisesRegex(ValueError, "accumulate 7 raw channels"):
			LasagnaCosPredict3DAdapter(
				checkpoint="model.pt",
				tile_size=64,
				device_name="cpu",
				cos_product=cos,
				normal_product=normal,
			)

	def test_lasagna_normal_finalize_uses_seven_raw_channels(self):
		product = OutputProductSpec(
			name=LasagnaCosPredict3DAdapter.NORMAL_PRODUCT,
			level=2,
			scaledown=4,
			channels=(
				OutputChannelSpec("grad_mag", relative_path="grad_mag.ome.zarr"),
				OutputChannelSpec("nx", relative_path="nx.ome.zarr"),
				OutputChannelSpec("ny", relative_path="ny.ome.zarr"),
			),
			chunk_size=32,
			accumulator_channel_count=LasagnaCosPredict3DAdapter.NORMAL_RAW_CHANNEL_COUNT,
		)
		adapter = LasagnaCosPredict3DAdapter(
			checkpoint="model.pt",
			tile_size=64,
			device_name="cpu",
			cos_product=OutputProductSpec(
				name=LasagnaCosPredict3DAdapter.COS_PRODUCT,
				level=1,
				scaledown=2,
				channels=(OutputChannelSpec("cos", relative_path="cos.ome.zarr"),),
				chunk_size=32,
			),
			normal_product=product,
		)
		with self.assertRaisesRegex(ValueError, "shape 7,D,H,W"):
			adapter.finalize_product_slab(product, np.zeros((3, 4, 4, 4), dtype=np.float32))
		raw = torch.rand(1, 8, 2, 2, 2)
		tensors = adapter.product_tensors_from_output(raw)
		self.assertEqual(tuple(tensors[product.name].shape), (1, 7, 2, 2, 2))
		persisted = adapter.finalize_product_slab(
			product, tensors[product.name][0].detach().numpy(),
		)
		self.assertEqual(set(persisted), {"grad_mag", "nx", "ny"})
		for name, arr in persisted.items():
			self.assertEqual(arr.dtype, np.uint8, name)
			self.assertEqual(arr.shape, (2, 2, 2), name)

	def test_lasagna_output_adapter_requires_complete_normal_bundle(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			paths = {
				name: str(root / f"{name}.ome.zarr")
				for name in ("grad_mag", "nx", "ny")
			}
			for path in paths.values():
				_create_omezarr(path, (16, 16, 16), 0, 1, 16, "test")

			product = OutputProductSpec(
				name=LasagnaCosPredict3DAdapter.NORMAL_PRODUCT,
				level=0,
				scaledown=1,
				channels=(
					OutputChannelSpec("grad_mag", relative_path=paths["grad_mag"]),
					OutputChannelSpec("nx", relative_path=paths["nx"]),
					OutputChannelSpec("ny", relative_path=paths["ny"]),
				),
				chunk_size=16,
			)
			adapter = OmeZarrOutputAdapter(products=(product,), n_levels=1)
			block = np.ones((16, 16, 16), dtype=np.uint8)

			self.assertIsInstance(adapter, OutputAdapter)
			self.assertFalse(
				adapter.product_chunk_complete(product, chunk_origin_zyx=(0, 0, 0))
			)
			adapter.write_product_chunk(
				product,
				chunk_origin_zyx=(0, 0, 0),
				data={"grad_mag": block},
			)
			self.assertTrue(
				adapter.channel_chunk_exists(
					product, "grad_mag", chunk_origin_zyx=(0, 0, 0)
				)
			)
			self.assertFalse(
				adapter.product_chunk_complete(product, chunk_origin_zyx=(0, 0, 0))
			)
			adapter.write_product_chunk(
				product,
				chunk_origin_zyx=(0, 0, 0),
				data={"nx": block, "ny": block},
			)
			self.assertTrue(
				adapter.product_chunk_complete(product, chunk_origin_zyx=(0, 0, 0))
			)

	def _run_predict3d_until_model_build(
		self,
		*,
		input_path: Path,
		output_path: Path,
		pred_dt_path: Path | None = None,
		crop_xyzwhd: tuple[int, int, int, int, int, int] | None = None,
		device: str | None = "cpu",
	) -> None:
		gpu_pause_stub = types.ModuleType("gpu_pause")
		gpu_pause_stub.gpu_pause_context = lambda: None
		with mock.patch.dict(sys.modules, {"gpu_pause": gpu_pause_stub}):
			with mock.patch.object(_train_module(), "build_model", side_effect=_StopAfterManifest):
				with self.assertRaises(_StopAfterManifest):
					run_preprocess_3d(
						input_path=str(input_path),
						output_path=str(output_path),
						unet3d_checkpoint=str(output_path.parent / "missing_model.pt"),
						device=device,
						crop_xyzwhd=crop_xyzwhd,
						tile_size=8,
						overlap=0,
						border=0,
						cos_scaledown=1,
						scaledown=2,
						source_to_base=8.0,
						pred_dt_path=str(pred_dt_path) if pred_dt_path is not None else None,
						base_ref=str(input_path),
						n_levels=3,
						ome_chunk=4,
					)

	def test_predict3d_opts_into_mps_without_overriding_explicit_cpu(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = _write_zarr_array(root / "input.zarr", (8, 8, 8))
			for device in (None, "auto", "cpu"):
				with self.subTest(device=device), \
					 mock.patch.object(torch.cuda, "is_available", return_value=False), \
					 mock.patch.object(torch.cuda, "device_count", return_value=0), \
					 mock.patch.object(torch.backends.mps, "is_available", return_value=True), \
					 mock.patch.object(LasagnaCosPredict3DAdapter, "load_model", side_effect=_StopAfterManifest) as load_model:
					self._run_predict3d_until_model_build(
						input_path=input_path, output_path=root / f"{device}.lasagna.json", device=device,
					)
					load_model.assert_called_once_with(device=torch.device("cpu" if device == "cpu" else "mps"))

	def test_predict3d_resume_keeps_the_conv3d_kernels_an_output_started_with(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = _write_zarr_array(root / "input.zarr", (8, 8, 8))

			def kernels_used(output_path, *, keep_native=False):
				seen = []

				def stop(adapter, *, device):
					seen.append(adapter.conv3d_2d_kernels)
					raise _StopAfterManifest

				env = {"VESUVIUS_MPS_NATIVE_CONV3D": "1"} if keep_native else {}
				with mock.patch.object(torch.cuda, "is_available", return_value=False), \
					 mock.patch.object(torch.cuda, "device_count", return_value=0), \
					 mock.patch.object(torch.backends.mps, "is_available", return_value=True), \
					 mock.patch.dict(os.environ, env), \
					 mock.patch.object(LasagnaCosPredict3DAdapter, "load_model", autospec=True, side_effect=stop):
					self._run_predict3d_until_model_build(input_path=input_path, output_path=output_path, device=None)
				return seen[0]

			def write_chunk(store):
				array = ZarrWriter.open(next(Path(store).rglob(".zarray")).parent)
				array[tuple(slice(0, c) for c in array.chunks)] = 1

			fresh = root / "predict3d_scan.zarr"  # cleanup treats sibling ".predict3d_*" names as scratch
			self.assertTrue(kernels_used(fresh))
			write_chunk(fresh)
			_cleanup_predict3d_temp_files(root)
			self.assertTrue(kernels_used(fresh), "a resume keeps the 2-D kernels its output started with")
			extensionless = root / "predict3d_scan"
			self.assertFalse(kernels_used(extensionless, keep_native=True))
			write_chunk(extensionless)
			self.assertTrue(kernels_used(fresh), "a sibling store cannot clear the marker")
			self.assertFalse(kernels_used(extensionless), "a sibling store cannot select kernels on resume")
			copied = root / "copy" / fresh.name
			shutil.copytree(fresh, copied)
			self.assertTrue(kernels_used(copied), "a copied output keeps its kernel path")

			shutil.rmtree(fresh)
			self.assertTrue(kernels_used(fresh))  # interrupted before its first chunk
			self.assertFalse(kernels_used(fresh, keep_native=True))
			write_chunk(fresh)
			self.assertFalse(kernels_used(fresh), "a recreated native output keeps PyTorch's kernels")

			legacy = root / "legacy.lasagna.json"
			_write_predict3d_manifest(legacy, {})
			self.assertTrue(kernels_used(legacy))
			write_chunk(root / "legacy_cos.ome.zarr")
			ny = root / "legacy_ny.ome.zarr"
			del create_group(ny).attrs[preprocess_wrapper.CONV3D_2D_KERNELS_MARKER]  # setup interrupted
			self.assertTrue(kernels_used(legacy), "an empty store does not decide a resume")
			del create_group(ny).attrs[preprocess_wrapper.CONV3D_2D_KERNELS_MARKER]
			write_chunk(ny)
			with self.assertRaises(ValueError):
				kernels_used(legacy)

	def test_predict3d_input_location_keeps_remote_levels_distinct(self):
		digest = preprocess_wrapper._input_location_sha256
		url = "s3://bucket/volume.zarr/2"
		self.assertEqual(digest(url), digest(url + "/"))
		self.assertNotEqual(digest(url), digest("s3://bucket/volume.zarr/3"))
		self.assertNotEqual(digest(url), digest("s3:/bucket/volume.zarr/2"))

	def test_predict3d_does_not_redirect_an_unreadable_legacy_manifest(self):
		from lasagna.compact_zarr import resolve_output

		with tempfile.TemporaryDirectory() as td:
			path = Path(td) / "volume.lasagna.json"
			path.write_text("{}")
			with mock.patch.object(Path, "stat", side_effect=PermissionError("unreadable manifest")):
				with self.assertRaisesRegex(PermissionError, "unreadable manifest"):
					resolve_output(path)

	def test_predict3d_resume_checks_checkpoint_input_and_chunk_grid(self):
		for layout, name in (("compact", "volume.zarr"), ("legacy", "volume.lasagna.json")):
			with self.subTest(layout=layout), tempfile.TemporaryDirectory() as td:
				root = Path(td)
				bundle = root / "bundle"
				bundle.mkdir()
				output = bundle / name
				scan = _write_zarr_array(root / "input.zarr", (8, 8, 8))
				other = _write_zarr_array(root / "other.zarr", (8, 8, 8), value=2)
				alias = root / "alias.zarr"
				alias.symlink_to(scan, target_is_directory=True)
				model = root / "model.pt"
				torch.save({"patch_size": 8}, model)
				original = root / "original.pt"
				shutil.copyfile(model, original)
				args = [
					"predict3d", "--base-ref", str(scan),
					"--output", str(output), "--output-format", layout, "--device", "cpu",
					"--border", "0", "--overlap", "0", "--levels", "2",
					"--cos-scaledown", "1", "--scaledown", "2", "--ome-compressor", "blosc-zstd",
					"--flush-workers", "0", "--input-cache-gib", "0", "--input-io-threads", "1",
					"--unet-checkpoint",
				]

				def snapshot():
					return {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}

				def predict(source, checkpoint, chunk=8, *, options=()):
					return cli_main(args + [str(checkpoint), "--input", str(source), "--ome-chunk", str(chunk), *options])

				def reject_change(source, checkpoint, reason, chunk=8, *, options=()):
					before = snapshot()
					with self.assertRaisesRegex(ValueError, "different " + reason):
						predict(source, checkpoint, chunk, options=options)
					self.assertEqual(snapshot(), before)

				pause = types.ModuleType("gpu_pause")
				pause.gpu_pause_context = lambda: None
				with mock.patch.dict(sys.modules, {"gpu_pause": pause}), mock.patch.object(
					_train_module(), "build_model", return_value=(_ConstantPredict3dModel(), None, None, False),
				):
					self.assertEqual(predict(scan, model), 0)
					reject_change(scan, model, "chunk grid", chunk=4)
					# Both 8 and 16 clamp to the same grid on this small volume.
					self.assertEqual(predict(alias, original, chunk=16), 0)
					torch.save({"patch_size": 8, "step": 2}, model)
					sidecar = bundle / "inference.json"
					saved = sidecar.read_bytes()
					sidecar.unlink()  # Copied stores must carry their own input and checkpoint identities.

					reject_change(scan, model, "checkpoint")
					reject_change(other, original, "input")

					def reject_tiling(options, reason="different tiling"):
						before = snapshot()
						with self.assertRaisesRegex(ValueError, reason):
							cli_main(args + [str(original), "--input", str(scan), "--ome-chunk", "8"] + options)
						self.assertEqual(snapshot(), before)

					reject_tiling(["--tile-size", "16"])
					reject_tiling(["--overlap", "2", "--adopt-unrecorded-tiling"])
					reject_tiling(["--overlap", "2", "--border", "2"], "requires")
					reject_tiling(["--overlap", "8"], "requires")
					sidecar.write_bytes(saved)
					# A single incompatible store must override a matching sidecar.
					store = output if layout == "compact" else bundle / "volume_ny.ome.zarr"
					attrs = create_group(store).attrs
					key = preprocess_wrapper.TILING_MARKER
					tiling = attrs[key]
					self.assertEqual(tiling, {"tile_size": 8, "overlap": 0, "border": 0})
					attrs[key] = dict(tiling, overlap=4)
					reject_tiling(["--overlap", "4", "--border", "2"])
					attrs[key] = dict(tiling, border=False)
					reject_tiling(["--adopt-unrecorded-tiling"], "recorded tiling")
					del attrs[key]
					reject_tiling(["--tile-size", "16"])
					# A later attempt can replace inference.json without writing any chunks.
					reject_tiling([], "--adopt-unrecorded-tiling")
					reject_tiling(["--tile-size", "16", "--adopt-unrecorded-tiling"])
					sidecar.unlink()
					reject_tiling([], "no recorded tiling")
					self.assertEqual(cli_main(args + [str(original), "--input", str(scan), "--ome-chunk", "8",
						"--adopt-unrecorded-tiling"]), 0)
					self.assertEqual(create_group(store).attrs[key], tiling)
					sidecar.write_bytes(saved)
					# A failed scan must not hide a populated channel or a pyramid level.
					scandir = os.scandir
					coarse = output / "sd1" if layout == "compact" else bundle / "volume_ny.ome.zarr"

					store = output if layout == "compact" else coarse

					def deny_scan(path="."):
						if not isinstance(path, int) and Path(path) == store:
							raise PermissionError("unreadable store")
						return scandir(path)

					before = snapshot()
					with mock.patch.object(os, "scandir", deny_scan):
						with self.assertRaisesRegex(ValueError, "cannot resume.*unreadable store"):
							predict(scan, original)
					self.assertEqual(snapshot(), before)

					# Chunk discovery can stop at any chunk. Fail the level listing directly.
					iterdir = Path.iterdir

					def deny_levels(path):
						if path == coarse:
							raise PermissionError("unreadable levels")
						return iterdir(path)

					with mock.patch.object(Path, "iterdir", deny_levels):
						with self.assertRaisesRegex(ValueError, "cannot resume.*unreadable levels"):
							predict(scan, original)
					self.assertEqual(snapshot(), before)

					# A failed stat after output resolution must not hide existing metadata.
					stat = Path.stat
					check_store = preprocess_wrapper._store_has_chunks

					def deny_stat(path, *args, **kwargs):
						if path == blocked and scanned.called:
							raise PermissionError("unreadable metadata")
						return stat(path, *args, **kwargs)

					marker = (output if layout == "compact" else coarse) / ".zattrs"
					for blocked in (marker, output):
						with self.subTest(blocked=blocked), mock.patch.object(
							preprocess_wrapper, "_store_has_chunks", wraps=check_store,
						) as scanned, mock.patch.object(Path, "stat", deny_stat):
							with self.assertRaisesRegex(ValueError, "cannot resume.*unreadable metadata"):
								predict(scan, original)
						self.assertEqual(snapshot(), before)

					# A matching sidecar cannot identify chunks in even one unmarked store.
					attrs = create_group(store).attrs
					for field in ("checkpoint_sha256", "input_location_sha256"):
						value = attrs[field]
						del attrs[field]
						before = snapshot()
						with self.assertRaisesRegex(ValueError, "--adopt-unrecorded-identity"):
							predict(scan, original, options=["--adopt-unrecorded-tiling"])
						self.assertEqual(snapshot(), before)
						attrs[field] = value

					for store in bundle.glob("*.zarr"):
						attrs = create_group(store).attrs
						del attrs["checkpoint_sha256"]
						del attrs["input_location_sha256"]
					adopt = ["--adopt-unrecorded-identity"]
					reject_change(scan, model, "checkpoint", options=adopt)
					reject_change(other, original, "input", options=adopt)
					# An unreadable fallback must not become a new running or failed record.
					for broken in (
						b"{", b"null", b'{"manifest": []}', json.dumps({"manifest": name, "checkpoint": []}).encode(),
					):
						sidecar.write_bytes(broken)
						before = snapshot()
						with self.assertRaisesRegex(ValueError, "inference[.]json: cannot resume"):
							predict(scan, original)
						self.assertEqual(snapshot(), before)
					sidecar.write_bytes(saved)
					read_text = Path.read_text

					def deny_sidecar(path, *args, **kwargs):
						if path == sidecar:
							raise PermissionError("unreadable provenance")
						return read_text(path, *args, **kwargs)

					before = snapshot()
					with mock.patch.object(Path, "read_text", deny_sidecar):
						with self.assertRaisesRegex(ValueError, "inference[.]json: cannot resume"):
							predict(scan, original)
					self.assertEqual(snapshot(), before)
					# Another output in the same directory can own the sidecar.
					sidecar.write_text(json.dumps({
						"manifest": "other.zarr", "checkpoint": {"sha256": "0" * 64},
						"inference": {"input": {"location": str(other)}},
					}))
					before = snapshot()
					with self.assertRaisesRegex(ValueError, "--adopt-unrecorded-identity"):
						predict(alias, original)
					self.assertEqual(snapshot(), before)
					self.assertEqual(predict(alias, original, options=adopt), 0)
					reject_change(scan, model, "checkpoint")
					reject_change(other, original, "input")
					alias.unlink()
					alias.symlink_to(other, target_is_directory=True)
					reject_change(alias, original, "input")
					# --scaledown 2 already forced three levels. Only compact can add a fourth.
					args[args.index("--levels") + 1] = "3"
					self.assertEqual(predict(scan, original), 0)
					args[args.index("--levels") + 1] = "4"
					if layout == "compact":
						self.assertEqual(predict(scan, original), 0)
						# Simulate an older resume hiding a stale level in the last group.
						metadata = output / "sd1" / ".zattrs"
						attrs = json.loads(metadata.read_text())
						attrs["multiscales"][0]["datasets"].pop()
						metadata.write_text(json.dumps(attrs))
					reject_change(scan, original, "pyramid depth")

	def test_predict3d_resume_checks_coarse_levels_before_writing(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			scan = _write_zarr_array(root / "input.zarr", (8, 8, 8))
			output = root / "volume.lasagna.json"
			_write_predict3d_manifest(output, {})
			self._run_predict3d_until_model_build(input_path=scan, output_path=output)
			# Leave every native grid intact, changing only the last level of ny.
			level = root / "volume_ny.ome.zarr" / "2"
			metadata = level / ".zarray"
			original = metadata.read_text()
			changed = json.loads(original)
			changed["shape"][0] += 1
			metadata.write_text(json.dumps(changed))
			with self.assertRaisesRegex(ValueError, r"volume_ny.*different array shape"):
				self._run_predict3d_until_model_build(input_path=scan, output_path=output)

			metadata.write_text(original)
			ZarrWriter.create_like(level, ZarrWriter.open(level), chunks=(1, 1, 1), overwrite=True)
			with self.assertRaisesRegex(ValueError, r"volume_ny.*--ome-chunk"):
				self._run_predict3d_until_model_build(input_path=scan, output_path=output)

	def test_predict3d_rejected_resume_preserves_completed_bundle(self):
		from lasagna.inference_provenance import validate_portable_bundle

		for layout, name in (("compact", "volume.zarr"), ("legacy", "volume.lasagna.json")):
			with self.subTest(layout=layout), tempfile.TemporaryDirectory() as td:
				root = Path(td)
				bundle = root / "bundle"
				bundle.mkdir()
				output = bundle / name
				input_path = _write_zarr_array(root / "input.zarr", (16, 8, 8))
				checkpoint = root / "fixture.pt"
				torch.save({"patch_size": 8}, checkpoint)
				args = [
					"predict3d", "--input", str(input_path), "--base-ref", str(input_path),
					"--output", str(output), "--output-format", layout,
					"--unet-checkpoint", str(checkpoint), "--device", "cpu",
					"--tile-size", "8", "--overlap", "0", "--border", "0",
					"--cos-scaledown", "1", "--scaledown", "2", "--levels", "4",
					"--ome-chunk", "4", "--ome-compressor", "blosc-zstd",
					"--flush-workers", "0", "--input-cache-gib", "0", "--input-io-threads", "1",
				]
				first_crop = ["--crop", "0", "0", "0", "8", "8", "8"]
				second_crop = ["--crop", "0", "0", "8", "8", "8", "8"]
				pause = types.ModuleType("gpu_pause")
				pause.gpu_pause_context = lambda: None
				model = _ConstantPredict3dModel()
				with mock.patch.dict(sys.modules, {"gpu_pause": pause}), mock.patch.object(
					_train_module(), "build_model", return_value=(model, None, None, False),
				):
					self.assertEqual(cli_main(args + first_crop), 0)
					# Both bases have the same chunk sizes at every level.
					other_base = _write_zarr_array(root / "other_base.zarr", (18, 8, 8))
					(bundle / ".predict3d_stale").write_bytes(b"stale scratch")
					before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
					for option, value, mismatch in (
						("--base-ref", str(other_base), "base shape"),
						("--cos-scaledown", "2", "native level"),
						("--scaledown", "1", "native level"),
						("--levels", "3", "pyramid depth"),
					):
						with self.subTest(option=option):
							changed = args.copy()
							changed[changed.index(option) + 1] = value
							with self.assertRaisesRegex(ValueError, f"different {mismatch}"):
								cli_main(changed + second_crop)
							self.assertEqual(
								{p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}, before,
							)

					def check_rejection(options, mismatch):
						files = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
						with self.assertRaisesRegex(ValueError, mismatch):
							cli_main(options + second_crop)
						self.assertEqual(
							{p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}, files,
						)

					metadata_path = output / ".zattrs" if layout == "compact" else output
					original = before[metadata_path.relative_to(bundle)]
					for field, value in (("groups", {"sd1": None}), ("crops", [[0, 0, None, 8, 8, 8]])):
						with self.subTest(field=field):
							attrs = json.loads(original)
							manifest = attrs["lasagna"] if layout == "compact" else attrs
							manifest[field] = value
							metadata_path.write_text(json.dumps(attrs))
							check_rejection(args, "cannot resume from existing metadata")
					metadata_path.write_bytes(original)

					if layout == "compact":
						for option, value in (("--source-to-base", "2"), ("--pred-dt", str(input_path))):
							with self.subTest(option=option):
								check_rejection(args + [option, value], "packed manifest differs")

						for crops in ({"old": []}, [[0.5, 0, 0, 8, 8, 8]], [[0, 0, 0, 8, 8, 0]]):
							with self.subTest(crops=crops):
								attrs = json.loads(original)
								attrs["lasagna"]["crops"] = crops
								metadata_path.write_text(json.dumps(attrs))
								check_rejection(args, "invalid packed crop history")
						metadata_path.write_bytes(original)

						changed = args.copy()
						codec = changed.index("--ome-compressor")
						changed[codec + 1] = "none"
						check_rejection(changed, "incompatible encoding")

						# A conflict in the last group must not extend an earlier pyramid.
						coarse = output / "sd1" / "3" / ".zarray"
						metadata = json.loads(coarse.read_bytes())
						del changed[codec:codec + 2]  # Inherit the native compressor.
						changed[changed.index("--levels") + 1] = "5"
						for field, value in (
							("compressor", None), ("dtype", "<u2"),
							("shape", [4, *metadata["shape"][1:]]),
							("chunks", [1, *metadata["chunks"][1:]]),
						):
							with self.subTest(field=field):
								coarse.write_text(json.dumps({**metadata, field: value}))
								mismatch = "encoding" if field == "compressor" else "layout"
								check_rejection(changed, f"incompatible {mismatch}")
						coarse.write_bytes(before[coarse.relative_to(bundle)])

					coarse_store = output / "sd1" if layout == "compact" else bundle / "volume_ny.ome.zarr"
					header = coarse_store / "3" / ".zarray"
					saved = header.read_bytes()
					for invalid in (None, {}, {**json.loads(saved), "compressor": 1}):
						with self.subTest(header=invalid):
							header.write_text(json.dumps(invalid))
							check_rejection(args, "cannot resume from existing metadata")
					header.write_bytes(saved)

					stores = [output] if layout == "compact" else list(bundle.glob("*.ome.zarr"))
					if layout == "legacy":
						create_group(coarse_store).attrs[preprocess_wrapper.CONV3D_2D_KERNELS_MARKER] = True
						check_rejection(args, "both 3-D convolution kernel paths")
					for store in stores:
						create_group(store).attrs[preprocess_wrapper.CONV3D_2D_KERNELS_MARKER] = True
					validate_portable_bundle(bundle)
					before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
					with mock.patch.object(type(model), "__call__", side_effect=model.__call__) as forward:
						with self.assertRaisesRegex(ValueError, "Resume inference on MPS"):
							cli_main(args + second_crop)
						self.assertEqual(
							{p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()},
							before,
						)
						validate_portable_bundle(bundle)
						self.assertEqual(cli_main(args + first_crop), 0)
						forward.assert_not_called()
					validate_portable_bundle(bundle)

	def test_conv3d_2d_kernels_only_for_fresh_mps_outputs_or_marked_resumes(self):
		decide = preprocess_wrapper._conv3d_2d_kernels_for_run
		for device, exists, marked, keep_native, expected in (
			("mps", False, False, False, True),
			("mps", True, False, False, False),
			("mps", True, True, False, True),
			("mps", False, False, True, False),
			("cpu", False, False, False, False),
			("cuda", True, True, False, True),  # swapped layers run PyTorch's kernels off MPS
		):
			with self.subTest(device=device, exists=exists, marked=marked, keep_native=keep_native):
				self.assertEqual(decide(device=device, output_exists=exists, marker_exists=marked,
					keep_native=keep_native), expected)

	def _dispatch_predict3d_fixture(self, args):
		"""Exercise real CLI provenance I/O; mock only expensive inference/procfs."""
		with tempfile.TemporaryDirectory() as td, chdir(td):
			for flag in ("--input", "--base-ref", "--pred-dt"):
				if flag in args:
					_write_zarr_array(Path(args[args.index(flag) + 1]), (8, 8, 8))
			checkpoint = Path(args[args.index("--unet-checkpoint") + 1])
			torch.save({"state_dict": {}, "patch_size": 64}, checkpoint)
			def fake_run(**kwargs):
				manifest = Path(kwargs["output_path"])
				_write_zarr_array(manifest.parent / "cos.ome.zarr" / "0", (2, 2, 2))
				manifest.write_text(json.dumps({"version": 2, "groups": {
					"cos": {"zarr": "cos.ome.zarr/0", "scaledown": 0, "channels": ["cos"]}
				}}))
			real_open = builtins.open
			def deny_proc_adjustment(path, *positional, **keywords):
				if str(path) == "/proc/self/oom_score_adj":
					raise PermissionError("test must not change process OOM policy")
				return real_open(path, *positional, **keywords)
			with mock.patch("builtins.open", side_effect=deny_proc_adjustment), \
				 mock.patch("preprocess_cos_omezarr.run_preprocess_3d", side_effect=fake_run) as run:
				self.assertEqual(cli_main(args), 0)
			manifest = Path(args[args.index("--output") + 1])
			provenance = json.loads((manifest.parent / "inference.json").read_text())
			self.assertEqual(provenance["status"], "completed")
			self.assertEqual(provenance["checkpoint"]["name"], checkpoint.name)
			self.assertEqual(len(provenance["checkpoint"]["sha256"]), 64)
			self.assertTrue(provenance["artifacts"])
			return run

	def test_predict3d_cli_dispatch_preserves_legacy_args(self):
		args = [
			"predict3d",
			"--output-format", "legacy",
			"--input", "in.zarr",
			"--output", "out.lasagna.json",
			"--unet-checkpoint", "model.pt",
			"--tile-size", "64",
			"--overlap", "8",
			"--border", "4",
			"--cos-scaledown", "2",
			"--scaledown", "4",
			"--source-to-base", "3.5",
			"--crop", "1", "2", "3", "4", "5", "6",
			"--pred-dt", "pred.zarr",
			"--device", "cpu",
			"--chunk-z", "16",
			"--chunk-yx", "24",
			"--edt-chunk-depth", "40",
			"--edt-chunk-yx", "48",
			"--calibrate-norm",
			"--base-ref", "base.zarr",
			"--base-scale", "1",
			"--levels", "3",
			"--ome-chunk", "32",
		]
		run = self._dispatch_predict3d_fixture(args)

		run.assert_called_once()
		kwargs = run.call_args.kwargs
		self.assertEqual(kwargs["input_path"], "in.zarr")
		self.assertEqual(kwargs["output_path"], "out.lasagna.json")
		self.assertEqual(kwargs["unet3d_checkpoint"], "model.pt")
		self.assertEqual(kwargs["device"], "cpu")
		self.assertIsNone(kwargs["devices"])
		self.assertEqual(kwargs["prefetch_workers"], 0)
		self.assertEqual(kwargs["slots_per_gpu"], 2)
		self.assertEqual(kwargs["flush_workers"], DEFAULT_FLUSH_WORKERS)
		self.assertEqual(kwargs["accumulator_workers"], DEFAULT_ACCUMULATOR_WORKERS)
		self.assertEqual(kwargs["prefetch_tiles_per_gpu"], 4)
		self.assertEqual(kwargs["input_cache_gib"], 4.0)
		self.assertEqual(kwargs["input_io_threads"], 16)
		self.assertEqual(kwargs["input_connections"], 64)
		self.assertIsNone(kwargs["input_disk_cache_dir"])
		self.assertIsNone(kwargs["input_disk_cache_gib"])
		self.assertEqual(kwargs["crop_xyzwhd"], (1, 2, 3, 4, 5, 6))
		self.assertEqual(kwargs["tile_size"], 64)
		self.assertEqual(kwargs["overlap"], 8)
		self.assertEqual(kwargs["border"], 4)
		self.assertEqual(kwargs["cos_scaledown"], 2)
		self.assertEqual(kwargs["scaledown"], 4)
		self.assertEqual(kwargs["source_to_base"], 3.5)
		self.assertEqual(kwargs["pred_dt_path"], "pred.zarr")
		self.assertEqual(kwargs["chunk_z"], 16)
		self.assertEqual(kwargs["chunk_yx"], 24)
		self.assertEqual(kwargs["edt_chunk_depth"], 40)
		self.assertEqual(kwargs["edt_chunk_yx"], 48)
		self.assertTrue(kwargs["calibrate_norm"])
		self.assertEqual(kwargs["base_ref"], "base.zarr")
		self.assertEqual(kwargs["base_scale"], 1)
		self.assertEqual(kwargs["n_levels"], 3)
		self.assertEqual(kwargs["ome_chunk"], 32)
		self.assertIsNone(kwargs["ome_compressor"])

	def test_predict3d_cli_forwards_shared_multi_gpu_pipeline_options(self):
		args = [
			"predict3d", "--input", "in.zarr", "--output", "out.lasagna.json",
			"--unet-checkpoint", "model.pt", "--tile-size", "64",
			"--devices", "cuda:0,cuda:2", "--prefetch-workers", "6",
			"--slots-per-gpu", "3",
			"--flush-workers", "6",
			"--accumulator-workers", "9",
			"--prefetch-tiles-per-gpu", "7",
			"--input-cache-gib", "2.5", "--input-io-threads", "11",
			"--profile-pipeline",
			"--product-accumulator-dtype", "float32",
			"--input-connections", "123", "--input-disk-cache-dir", "cache",
			"--input-disk-cache-gib", "1.5", "--read-ahead-tiles", "77",
			"--ome-compressor", "none",
		]
		run = self._dispatch_predict3d_fixture(args)
		kwargs = run.call_args.kwargs
		self.assertIsNone(kwargs["device"])
		self.assertEqual(kwargs["devices"], "cuda:0,cuda:2")
		self.assertEqual(kwargs["prefetch_workers"], 6)
		self.assertEqual(kwargs["slots_per_gpu"], 3)
		self.assertEqual(kwargs["flush_workers"], 6)
		self.assertEqual(kwargs["accumulator_workers"], 9)
		self.assertEqual(kwargs["prefetch_tiles_per_gpu"], 7)
		self.assertEqual(kwargs["input_cache_gib"], 2.5)
		self.assertEqual(kwargs["input_io_threads"], 11)
		self.assertTrue(kwargs["profile_pipeline"])
		self.assertEqual(kwargs["product_accumulator_dtype"], "float32")
		self.assertEqual(kwargs["input_connections"], 123)
		self.assertEqual(kwargs["input_disk_cache_dir"], "cache")
		self.assertEqual(kwargs["input_disk_cache_gib"], 1.5)
		self.assertEqual(kwargs["read_ahead_tiles"], 77)
		self.assertIsNotNone(kwargs["input_level"])
		self.assertEqual(kwargs["ome_compressor"], "none")

	def test_predict3d_overall_eta_uses_processed_counts_for_dense_work(self):
		progress = {
			"tiles_total": 100,
			"tiles_done": 90,
			"tiles_processed": 10,
			"tile_time_sum": 20.0,
			"edt_total_est": 100,
			"edt_done": 50,
			"edt_processed": 10,
			"edt_time_sum": 30.0,
		}

		self.assertEqual(_predict3d_overall_eta(progress), " | overall eta 02:50")

	def test_predict3d_tile_eta_extrapolates_observed_empty_fraction(self):
		progress = {
			"tiles_total": 100,
			"tiles_done": 60,
			"tiles_processed": 15,
			"tiles_skipped_empty": 45,
			"tiles_skipped_resume": 0,
			"tile_time_sum": 30.0,
		}

		# 75% of clean-run candidates were empty, so only 10 of the 40
		# remaining candidates are predicted to consume processed-tile time.
		self.assertEqual(_predict3d_tile_eta(progress), 20.0)
		self.assertEqual(_predict3d_overall_eta(progress), " | overall eta 00:20")

	def test_predict3d_tile_eta_does_not_extrapolate_resume_skips(self):
		progress = {
			"tiles_total": 100,
			"tiles_done": 90,
			"tiles_processed": 5,
			"tiles_skipped_empty": 5,
			"tiles_skipped_resume": 80,
			"tile_time_sum": 10.0,
		}

		# Resume skips are commonly a completed prefix. They do not imply that
		# the unfinished suffix will also be skipped; only the 50% empty fraction
		# observed among clean-run candidates reduces the remaining estimate.
		self.assertEqual(_predict3d_tile_eta(progress), 10.0)

	def test_predict3d_tile_eta_waits_for_nonresume_observation(self):
		progress = {
			"tiles_total": 100,
			"tiles_done": 80,
			"tiles_processed": 0,
			"tiles_skipped_empty": 0,
			"tiles_skipped_resume": 80,
			"tile_time_sum": 0.0,
		}

		self.assertIsNone(_predict3d_tile_eta(progress))

	def test_predict3d_status_reports_finalized_z_after_band_flush(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = _write_zarr_array(root / "input.zarr", (8, 4, 4))
			output_path = root / "vol.lasagna.json"
			gpu_pause_stub = types.ModuleType("gpu_pause")
			gpu_pause_stub.gpu_pause_context = lambda: None
			stdout = io.StringIO()

			with mock.patch.dict(sys.modules, {"gpu_pause": gpu_pause_stub}):
				with mock.patch.object(
					_train_module(),
					"build_model",
					return_value=(_ConstantPredict3dModel(), None, None, False),
				):
					with mock.patch("preprocess_cos_omezarr.build_product_omezarr_pyramids"):
						with mock.patch("sys.stdout", stdout):
							run_preprocess_3d(
								input_path=str(input_path),
								output_path=str(output_path),
								output_format="legacy",
								unet3d_checkpoint=str(root / "missing_model.pt"),
								device="cpu",
								crop_xyzwhd=None,
								tile_size=4,
								overlap=0,
								border=0,
								cos_scaledown=1,
								scaledown=1,
								source_to_base=1.0,
								base_ref=str(input_path),
								n_levels=2,
								ome_chunk=4,
							)

			out = stdout.getvalue()
			self.assertIn(
				"ring sd=1 zyx=(8,4,4) logical_z=8 products=2",
				out,
			)
			# Flush acknowledgements may occur after the last tile progress line.
			self.assertIn("flush complete sd=1 z=4", out)
			self.assertIn("flush complete sd=1 z=8", out)
			self.assertIn("final_z=8/8", out)
			self.assertNotIn("\n[predict3d] final_z=", out)

	def test_grad_mag_factor_uses_input_scale_not_output_level(self):
		self.assertEqual(_grad_mag_factor_from_input_sd(1), 1.0)
		self.assertEqual(_grad_mag_factor_from_input_sd(4), 0.25)

	def test_output_chunk_group_requires_all_channel_chunks(self):
		with tempfile.TemporaryDirectory() as td:
			paths = []
			for name in ("gm", "nx", "ny"):
				path = str(Path(td) / f"{name}.ome.zarr")
				_create_omezarr(path, (32, 32, 32), 0, 1, 16, name)
				paths.append(path)

			block = np.ones((16, 16, 16), dtype=np.uint8)
			_atomic_zarr_write(paths[0], 0, 0, 0, 0, 16, 16, 16, block, 16)
			self.assertFalse(_omezarr_chunk_group_complete(tuple(paths), 0, 0, 0, 0, 16))
			_atomic_zarr_write(paths[1], 0, 0, 0, 0, 16, 16, 16, block, 16)
			self.assertFalse(_omezarr_chunk_group_complete(tuple(paths), 0, 0, 0, 0, 16))
			_atomic_zarr_write(paths[2], 0, 0, 0, 0, 16, 16, 16, block, 16)
			self.assertTrue(_omezarr_chunk_group_complete(tuple(paths), 0, 0, 0, 0, 16))

	def test_atomic_zarr_write_cleans_unique_temp_dir(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "cos.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 1, 16, "cos")
			block = np.full((16, 16, 16), 7, dtype=np.uint8)
			_atomic_zarr_write(path, 0, 0, 0, 0, 16, 16, 16, block, 16)
			arr = open_zarr(Path(path) / "0")
			self.assertEqual(int(np.asarray(arr[0, 0, 0])), 7)
			self.assertEqual([p.name for p in Path(td).iterdir() if p.name.startswith(".tmp.")], [])

	def test_atomic_zarr_write_invalidates_before_replacing_chunk(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "cos.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 2, 16, "cos")
			block = np.full((16, 16, 16), 7, dtype=np.uint8)
			events: list[str] = []
			real_write_chunk = ZarrWriter.write_chunk

			def _write_chunk(writer, chunk, data):
				events.append("replace")
				return real_write_chunk(writer, chunk, data)

			def _invalidate(*_args, **_kwargs):
				events.append("invalidate")

			with mock.patch.object(ZarrWriter, "write_chunk", _write_chunk):
				with mock.patch(f"{_atomic_zarr_write.__module__}._invalidate_pyramid_chunks", side_effect=_invalidate):
					_atomic_zarr_write(path, 0, 0, 0, 0, 16, 16, 16, block, 16, n_levels=2)

			self.assertEqual(events[:2], ["invalidate", "replace"])

	def test_pyramid_full_source_scan_schedules_missing_chunk_outside_crop(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "cos.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 3, 4, "cos")
			arr = ZarrWriter.open(Path(path) / "0")
			arr[8:12, 0:4, 0:4] = np.full((4, 4, 4), 9, dtype=np.uint8)
			target = ZarrWriter.open(Path(path) / "1")

			crop_work = _pool_chunks([Path(path) / "0"], target.shape, target.chunks, (0, 0, 0, 4, 4, 4), True)
			full_work = _pool_chunks([Path(path) / "0"], target.shape, target.chunks, None, True)

			self.assertEqual(crop_work, [])
			self.assertIn((1, 0, 0), full_work)

	def test_pyramid_coarser_chunks_are_invalidated(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "cos.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 3, 4, "cos")
			arr2 = ZarrWriter.open(Path(path) / "2")
			arr2[0:4, 0:4, 0:4] = np.full((4, 4, 4), 5, dtype=np.uint8)
			self.assertTrue(arr2.chunk_exists((0, 0, 0)))

			invalidate_coarser_chunks({2: arr2}, 1, (0, 0, 0))

			self.assertFalse(arr2.chunk_exists((0, 0, 0)))

	def test_pyramid_full_source_stream_writes_missing_chunk_outside_crop(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "cos.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 3, 4, "cos")
			arr0 = ZarrWriter.open(Path(path) / "0")
			arr0[8:12, 0:4, 0:4] = np.full((4, 4, 4), 8, dtype=np.uint8)
			stdout = io.StringIO()

			with mock.patch("sys.stdout", stdout):
				build_scalar_omezarr_pyramid(
					path,
					0,
					2,
					4,
					workers=1,
					crop_zyx=(0, 0, 0, 4, 4, 4),
					label="cos",
					scan_existing_source_chunks=True,
				)

			arr1 = open_zarr(Path(path) / "1")
			self.assertEqual(int(np.asarray(arr1[4, 0, 0])), 8)
			out = stdout.getvalue()
			self.assertIn("[pyramid cos L1]", out)

	def test_zero_override_pyramid_reports_skip_and_write_statuses(self):
		with tempfile.TemporaryDirectory() as td:
			path = str(Path(td) / "grad.ome.zarr")
			_create_omezarr(path, (16, 16, 16), 0, 2, 4, "grad_mag")
			arr0 = ZarrWriter.open(Path(path) / "0")
			arr0[0:4, 0:4, 0:4] = np.full((4, 4, 4), 12, dtype=np.uint8)

			def build():
				stdout = io.StringIO()
				with mock.patch("sys.stdout", stdout):
					build_scalar_omezarr_pyramid(path, 0, 2, workers=1, label="grad", zero_overrides=True, scan_existing_source_chunks=True)
				return stdout.getvalue()

			self.assertIn("write=1", build())
			arr1 = open_zarr(Path(path) / "1")
			self.assertEqual(int(arr1[0, 0, 0]), 12)
			self.assertIn("skip_existing=1", build())

	def test_normal_pyramid_requires_both_source_channels_and_keeps_existing(self):
		with tempfile.TemporaryDirectory() as td:
			nx_path = str(Path(td) / "nx.ome.zarr")
			ny_path = str(Path(td) / "ny.ome.zarr")
			_create_omezarr(nx_path, (16, 16, 16), 0, 2, 4, "nx")
			_create_omezarr(ny_path, (16, 16, 16), 0, 2, 4, "ny")

			def build():
				stdout = io.StringIO()
				with mock.patch("sys.stdout", stdout):
					build_normal_omezarr_pyramid(nx_path, ny_path, 0, 2, workers=1, scan_existing_source_chunks=True)
				return stdout.getvalue()

			ZarrWriter.open(Path(nx_path) / "0")[0:4, 0:4, 0:4] = np.full((4, 4, 4), 128, dtype=np.uint8)
			build()
			self.assertFalse(ZarrWriter.open(Path(nx_path) / "1").chunk_exists((0, 0, 0)))

			ZarrWriter.open(Path(ny_path) / "0")[0:4, 0:4, 0:4] = np.full((4, 4, 4), 128, dtype=np.uint8)
			self.assertIn("write=1", build())
			self.assertTrue(ZarrWriter.open(Path(nx_path) / "1").chunk_exists((0, 0, 0)))
			self.assertIn("skip_existing=1", build())

	def test_normal_pyramid_full_source_stream_writes_outside_crop(self):
		with tempfile.TemporaryDirectory() as td:
			nx_path = str(Path(td) / "nx.ome.zarr")
			ny_path = str(Path(td) / "ny.ome.zarr")
			_create_omezarr(nx_path, (16, 16, 16), 0, 2, 4, "nx")
			_create_omezarr(ny_path, (16, 16, 16), 0, 2, 4, "ny")
			for path in (nx_path, ny_path):
				arr0 = ZarrWriter.open(Path(path) / "0")
				arr0[8:12, 0:4, 0:4] = np.full((4, 4, 4), 128, dtype=np.uint8)

			with mock.patch("sys.stdout", io.StringIO()):
				build_normal_omezarr_pyramid(
					nx_path,
					ny_path,
					0,
					2,
					4,
					workers=1,
					crop_zyx=(0, 0, 0, 4, 4, 4),
					scan_existing_source_chunks=True,
				)

			nx1 = open_zarr(Path(nx_path) / "1")
			ny1 = open_zarr(Path(ny_path) / "1")
			self.assertTrue(ZarrWriter.open(Path(nx_path) / "1").chunk_exists((1, 0, 0)))
			self.assertTrue(ZarrWriter.open(Path(ny_path) / "1").chunk_exists((1, 0, 0)))
			self.assertEqual(int(np.asarray(nx1[4, 0, 0])), 128)
			self.assertEqual(int(np.asarray(ny1[4, 0, 0])), 128)

	def test_predict3d_temp_cleanup_is_output_directory_wide(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			(root / ".tmp.foo_cos.ome.zarr.0.1").mkdir()
			(root / ".tmp.foo_grad_mag.ome.zarr.0.1").mkdir()
			(root / ".predict3d_foo_acc_fine.tmp").write_text("")
			(root / ".tmp.bar_cos.ome.zarr.0.1").mkdir()
			live_current = root / f".predict3d_pid{os.getpid()}_acc_fine.tmp"
			live_current.write_text("")
			removed = _cleanup_predict3d_temp_files(root, "foo_")
			self.assertEqual(removed, 4)
			self.assertFalse((root / ".tmp.foo_cos.ome.zarr.0.1").exists())
			self.assertFalse((root / ".tmp.bar_cos.ome.zarr.0.1").exists())
			self.assertTrue(live_current.exists())
			removed = _cleanup_predict3d_temp_files(root, "foo_", remove_current_process=True)
			self.assertEqual(removed, 1)
			self.assertFalse(live_current.exists())

	def test_rolling_z_band_discards_without_cross_channel_release(self):
		with tempfile.TemporaryDirectory() as td:
			band = _CircularZBand(
				name="test", channel_count=2, z_size=4, y_size=2, x_size=2,
				tmp_dir=td, prefix="unit_",
			)
			band.add(0, 0, 4, 0, 2, 0, 2, np.ones((4, 2, 2), dtype=np.float32))
			band.add(1, 0, 4, 0, 2, 0, 2, np.full((4, 2, 2), 5, dtype=np.float32))
			band.discard_before(2)
			np.testing.assert_array_equal(band.view(0, 2, 4), np.ones((2, 2, 2), dtype=np.float32))
			np.testing.assert_array_equal(band.view(1, 2, 4), np.full((2, 2, 2), 5, dtype=np.float32))
			band.cleanup()
			self.assertEqual([p for p in Path(td).iterdir() if p.name.startswith(".predict3d_")], [])

	def test_float16_product_band_widens_and_validates_storage_dtype(self):
		with tempfile.TemporaryDirectory() as td:
			band = _CircularZBand(
				name="product", channel_count=1, z_size=4, y_size=2, x_size=2,
				tmp_dir=td, prefix="unit_", dtype=np.float16,
			)
			values = np.array([1.0, -0.75, 2.0 ** -14, 2.0 ** -20], dtype=np.float32).reshape(1, 2, 2)
			expected = np.zeros((4, 2, 2), dtype=np.float32)
			for _ in range(8):
				data = np.broadcast_to(values, (4, 2, 2))
				band.add(0, 0, 4, 0, 2, 0, 2, data)
				expected += data
			actual = band.read(0, 0, 4, 0, 2, 0, 2)
			self.assertEqual(actual.dtype, np.float32)
			self.assertTrue(np.all(np.isfinite(actual)))
			np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=1e-6)
			descriptor = band.mmap_descriptor()
			self.assertEqual(descriptor.dtype, "float16")
			self.assertEqual(Path(descriptor.paths[0]).stat().st_size, 4 * 2 * 2 * 2)
			cache = {}
			try:
				widened = shared_predict3d._read_mmap_band_chunk(descriptor, 0, 0, 4, 0, 2, 0, 2, cache)
				self.assertEqual(widened.dtype, np.float32)
				np.testing.assert_array_equal(widened, actual)
			finally:
				for array in cache.values():
					array._mmap.close()
			band.cleanup()

		with tempfile.TemporaryDirectory() as td:
			with self.assertRaisesRegex(ValueError, "float16 or float32"):
				_CircularZBand(
					name="bad", channel_count=1, z_size=1, y_size=1, x_size=1,
					tmp_dir=td, prefix="unit_", dtype=np.float64,
				)

	def test_rolling_z_band_sparse_ranges_read_as_zero(self):
		with tempfile.TemporaryDirectory() as td:
			band = _CircularZBand(
				name="test", channel_count=1, z_size=6, y_size=2, x_size=2,
				tmp_dir=td, prefix="unit_",
			)
			np.testing.assert_array_equal(
				band.view(0, 0, 6),
				np.zeros((6, 2, 2), dtype=np.float32),
			)

			band.add(0, 2, 4, 0, 2, 0, 2, np.full((2, 2, 2), 7, dtype=np.float32))
			np.testing.assert_array_equal(
				band.view(0, 0, 2),
				np.zeros((2, 2, 2), dtype=np.float32),
			)
			np.testing.assert_array_equal(
				band.view(0, 2, 4),
				np.full((2, 2, 2), 7, dtype=np.float32),
			)

			band.add(0, 5, 6, 0, 2, 0, 2, np.full((1, 2, 2), 3, dtype=np.float32))
			np.testing.assert_array_equal(
				band.view(0, 4, 5),
				np.zeros((1, 2, 2), dtype=np.float32),
			)
			np.testing.assert_array_equal(
				band.view(0, 5, 6),
				np.full((1, 2, 2), 3, dtype=np.float32),
			)
			band.cleanup()

	def test_circular_z_band_wraps_and_rejects_unflushed_overwrite(self):
		with tempfile.TemporaryDirectory() as td:
			band = _CircularZBand(
				name="test", channel_count=1, z_size=12, y_size=2, x_size=2,
				tmp_dir=td, prefix="unit_", ring_depth=4,
			)
			band.add(0, 0, 4, 0, 2, 0, 2, np.full((4, 2, 2), 9, dtype=np.float32))
			with self.assertRaises(ValueError):
				band.add(0, 4, 5, 0, 2, 0, 2, np.ones((1, 2, 2), dtype=np.float32))
			band.clear(0, 2, 0, 2, 0, 2)
			band.discard_before(2)
			band.add(0, 4, 6, 0, 2, 0, 2, np.full((2, 2, 2), 7, dtype=np.float32))
			np.testing.assert_array_equal(
				band.read(0, 4, 6, 0, 2, 0, 2),
				np.full((2, 2, 2), 7, dtype=np.float32),
			)
			with self.assertRaises(ValueError):
				band.read(0, 0, 1, 0, 2, 0, 2)
			paths = list(Path(td).glob(".predict3d_*.tmp"))
			self.assertEqual(len(paths), 1)
			self.assertEqual(paths[0].stat().st_size, 4 * 2 * 2 * 4)
			band.cleanup()

	def test_circular_depth_is_independent_of_full_output_z(self):
		kwargs = dict(
			z_positions=(0, 192, 384, 576), tile_size=256, scaledown=1,
			chunk_size=32, output_begin=32, output_end=800,
		)
		self.assertEqual(
			_plan_circular_z_depth(z_size=832, **kwargs),
			_plan_circular_z_depth(z_size=8_000_032, **kwargs),
		)

	def test_circular_depth_keeps_prefix_until_flush_frontier_advances(self):
		self.assertEqual(
			_plan_circular_z_depth(
				z_positions=(-64, 96, 256, 416),
				tile_size=256,
				scaledown=4,
				z_size=592,
				chunk_size=64,
				output_begin=8,
				output_end=584,
			),
			168,
		)

	def test_async_circular_depth_for_256_tile_inference_scales(self):
		z_positions = _canonical_local_tile_positions(
			volume_size=4096, crop_start=0, crop_padded_size=4160,
			tile_size=256, stride=160, border=32, scaledown_multiple=4,
		)
		expected = {1: 448, 2: 256, 4: 184}
		for sd, depth in expected.items():
			with self.subTest(sd=sd):
				self.assertEqual(
					_plan_circular_z_depth(
						z_positions=z_positions, tile_size=256, scaledown=sd,
						z_size=4160 // sd, chunk_size=64,
						output_begin=32 // sd,
						output_end=32 // sd + 4096 // sd,
					),
					depth,
				)

	def test_shared_runner_overlaps_one_mmap_flush_with_next_z_band(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		progress = {}
		with tempfile.TemporaryDirectory() as td:
			marker = str(Path(td) / "next-band-started")
			adapter = SpawnIdentityAdapter(product, marker_on_second_call=marker)
			output = SpawnFileOutputAdapter(td, wait_for_marker=marker)
			run_tiled_inference_3d(
				adapter.load_model(device=torch.device("cpu")), np.ones((12, 4, 4), dtype=np.uint8),
				crop_slices=(0, 12, 0, 4, 0, 4), device=torch.device("cpu"),
				model_adapter=adapter, output_adapter=output, products=(product,),
				output_regions_zyx={"identity": (0, 0, 0, 12, 4, 4)},
				full_output_shapes_zyx={"identity": (12, 4, 4)},
				output_scaledown_base=1, tile_size=4, overlap=0, border=0,
				tmp_dir=td, progress=progress, flush_workers=1,
			)
			self.assertEqual(list(Path(td).glob(".predict3d_*.tmp")), [])
			self.assertEqual(
				{path.stem.removeprefix("chunk_") for path in Path(td).glob("chunk_*.npy")},
				{"0_0_0", "4_0_0", "8_0_0"},
			)

		self.assertEqual(adapter.calls, 3)
		self.assertEqual(progress["finalized_base_z"], 12)

	def test_shared_runner_propagates_process_flush_failure_and_cleans_mmaps(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		with tempfile.TemporaryDirectory() as td:
			adapter = SpawnIdentityAdapter(product)
			with self.assertRaisesRegex(RuntimeError, "forced process flush failure"):
				run_tiled_inference_3d(
					adapter.load_model(device=torch.device("cpu")), np.ones((8, 4, 4), dtype=np.uint8),
					crop_slices=(0, 8, 0, 4, 0, 4), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=SpawnFileOutputAdapter(td, fail=True),
					products=(product,), output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
					full_output_shapes_zyx={"identity": (8, 4, 4)}, tile_size=4,
					overlap=0, border=0, tmp_dir=td, flush_workers=1,
				)
			self.assertEqual(list(Path(td).glob(".predict3d_*.tmp")), [])

	def test_shared_runner_detects_hard_process_flush_exit_and_cleans_mmaps(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		with tempfile.TemporaryDirectory() as td:
			adapter = SpawnIdentityAdapter(product)
			with self.assertRaisesRegex(RuntimeError, "flush worker 0 exited unexpectedly with code 24"):
				run_tiled_inference_3d(
					adapter.load_model(device=torch.device("cpu")), np.ones((8, 4, 4), dtype=np.uint8),
					crop_slices=(0, 8, 0, 4, 0, 4), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=SpawnFileOutputAdapter(td, hard_exit=True),
					products=(product,), output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
					full_output_shapes_zyx={"identity": (8, 4, 4)}, tile_size=4,
					overlap=0, border=0, tmp_dir=td, flush_workers=1,
				)
			self.assertEqual(list(Path(td).glob(".predict3d_*.tmp")), [])

	def test_shared_runner_flushes_distinct_chunks_in_multiple_processes(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		with tempfile.TemporaryDirectory() as td:
			adapter = SpawnIdentityAdapter(product)
			run_tiled_inference_3d(
				adapter.load_model(device=torch.device("cpu")), np.ones((4, 8, 8), dtype=np.uint8),
				crop_slices=(0, 4, 0, 8, 0, 8), device=torch.device("cpu"),
				model_adapter=adapter, output_adapter=SpawnFileOutputAdapter(td, rendezvous_workers=2),
				products=(product,), output_regions_zyx={"identity": (0, 0, 0, 4, 8, 8)},
				full_output_shapes_zyx={"identity": (4, 8, 8)}, tile_size=4,
				overlap=0, border=0, tmp_dir=td, flush_workers=2,
			)
			pids = {path.read_text() for path in Path(td).glob("chunk_*.pid")}
			self.assertEqual(len(list(Path(td).glob("chunk_*.npy"))), 4)
			self.assertEqual(len(pids), 2)

	def test_shared_runner_propagates_async_flush_failure_and_cleans_mmaps(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)

		class Adapter:
			def run_tile_inference(self, model, tile, *, device):
				return tile

			def product_tensors_from_output(self, output):
				return {"identity": output}

			def finalize_product_slab(self, product, raw):
				return {"value": raw[0]}

		class FailingOutput:
			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				raise OSError("forced asynchronous write failure")

		with tempfile.TemporaryDirectory() as td:
			with self.assertRaisesRegex(OSError, "forced asynchronous write failure"):
				run_tiled_inference_3d(
					object(), np.ones((8, 4, 4), dtype=np.uint8),
					crop_slices=(0, 8, 0, 4, 0, 4), device=torch.device("cpu"),
					model_adapter=Adapter(), output_adapter=FailingOutput(), products=(product,),
					output_regions_zyx={"identity": (0, 0, 0, 8, 4, 4)},
					full_output_shapes_zyx={"identity": (8, 4, 4)},
					tile_size=4, overlap=0, border=0, tmp_dir=td,
				)
			self.assertEqual(list(Path(td).glob(".predict3d_*.tmp")), [])

	def test_shared_runner_ring_survives_initial_noop_flushes(self):
		product = OutputProductSpec(
			name="identity", level=2, scaledown=4, inference_scaledown=4,
			channels=("value",), chunk_size=4,
		)
		adapter = _IdentityProductAdapter(product)

		class Output:
			def __init__(self):
				self.written = []

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.written.append(chunk_origin_zyx)

		with tempfile.TemporaryDirectory() as td:
			input_path = Path(td) / "input.zarr"
			arr = ZarrWriter.create(input_path, shape=(24, 24, 24),
				chunks=(8, 8, 8), dtype="uint8", overwrite=True)
			arr[:] = 1
			output = Output()
			run_tiled_inference_3d(
				object(), open_zarr(input_path),
				crop_slices=(4, 20, 0, 16, 0, 16), device=torch.device("cpu"),
				model_adapter=adapter, output_adapter=output, products=(product,),
				output_regions_zyx={"identity": (1, 0, 0, 5, 4, 4)},
				full_output_shapes_zyx={"identity": (6, 6, 6)},
				tile_size=16, overlap=8, border=4,
				tmp_dir=td,
			)

		self.assertGreater(adapter.calls, 0)
		self.assertGreater(len(output.written), 0)

	def test_shared_runner_infers_multiscale_products_once_per_tile(self):
		fine = OutputProductSpec(
			name="fine", level=0, scaledown=1, inference_scaledown=1,
			channels=("fine",), chunk_size=2,
		)
		coarse = OutputProductSpec(
			name="coarse", level=1, scaledown=2, inference_scaledown=2,
			channels=("coarse",), chunk_size=2,
		)

		class Adapter:
			calls = 0

			def run_tile_inference(self, model, tile, *, device):
				self.calls += 1
				return tile

			def product_tensors_from_output(self, output):
				return {"fine": output, "coarse": output}

			def finalize_product_slab(self, product, raw):
				return {product.channels[0].name: raw[0]}

		class Output:
			def __init__(self):
				self.complete = set()

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return (product.name, chunk_origin_zyx) in self.complete

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.complete.add((product.name, chunk_origin_zyx))
				self.assert_data = data

		adapter = Adapter()
		output = Output()
		with tempfile.TemporaryDirectory() as td:
			run_tiled_inference_3d(
				object(), np.ones((8, 8, 8), dtype=np.uint8),
				crop_slices=(0, 8, 0, 8, 0, 8), device=torch.device("cpu"),
				model_adapter=adapter, output_adapter=output,
				products=(fine, coarse),
				output_regions_zyx={"fine": (0, 0, 0, 8, 8, 8), "coarse": (0, 0, 0, 4, 4, 4)},
				full_output_shapes_zyx={"fine": (8, 8, 8), "coarse": (4, 4, 4)},
				tile_size=4, overlap=0, border=0, tmp_dir=td,
			)
		self.assertEqual(adapter.calls, 8)
		self.assertEqual(len([key for key in output.complete if key[0] == "fine"]), 64)
		self.assertEqual(len([key for key in output.complete if key[0] == "coarse"]), 8)

	def test_predict3d_sparse_skipped_z_prefix_flushes_later_suffix(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = root / "input.zarr"
			arr = ZarrWriter.create(input_path, shape=(8, 4, 4), chunks=(4, 4, 4),
				dtype="uint8", overwrite=True)
			arr[4:8, :, :] = np.full((4, 4, 4), 1, dtype=np.uint8)
			output_path = root / "vol.lasagna.json"
			gpu_pause_stub = types.ModuleType("gpu_pause")
			gpu_pause_stub.gpu_pause_context = lambda: None
			stdout = io.StringIO()

			with mock.patch.dict(sys.modules, {"gpu_pause": gpu_pause_stub}):
				with mock.patch.object(
					_train_module(),
					"build_model",
					return_value=(_OnesPredict3dModel(), None, None, False),
				):
					with mock.patch("preprocess_cos_omezarr.build_product_omezarr_pyramids"):
						with mock.patch("sys.stdout", stdout):
							run_preprocess_3d(
								input_path=str(input_path),
								output_path=str(output_path),
								output_format="legacy",
								unet3d_checkpoint=str(root / "missing_model.pt"),
								device="cpu",
								crop_xyzwhd=None,
								tile_size=4,
								overlap=0,
								border=0,
								cos_scaledown=1,
								scaledown=1,
								source_to_base=1.0,
								base_ref=str(input_path),
								n_levels=2,
								ome_chunk=4,
							)

			cos_path = str(root / "vol_cos.ome.zarr")
			gm_path = str(root / "vol_grad_mag.ome.zarr")
			nx_path = str(root / "vol_nx.ome.zarr")
			ny_path = str(root / "vol_ny.ome.zarr")
			self.assertFalse(_omezarr_chunk_exists(cos_path, 0, 0, 0, 0, 4))
			self.assertTrue(_omezarr_chunk_exists(cos_path, 0, 4, 0, 0, 4))
			for path in (gm_path, nx_path, ny_path):
				self.assertFalse(_omezarr_chunk_exists(path, 0, 0, 0, 0, 4))
				self.assertTrue(_omezarr_chunk_exists(path, 0, 4, 0, 0, 4))
			out = stdout.getvalue()
			self.assertIn("flush complete sd=1 z=4", out)
			self.assertIn("flush complete sd=1 z=8", out)

	def test_shared_runner_does_not_clear_or_write_unsupported_xy_chunks(self):
		product = OutputProductSpec(
			name="identity", level=0, scaledown=1, inference_scaledown=1,
			channels=("value",), chunk_size=4,
		)
		adapter = _IdentityProductAdapter(product)

		class Output:
			def __init__(self):
				self.written = []

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.written.append(chunk_origin_zyx)

		output = Output()
		clear_calls = []
		original_clear = _CircularZBand.clear

		def spy_clear(band, *args):
			clear_calls.append((band.name, args))
			return original_clear(band, *args)

		with tempfile.TemporaryDirectory() as td:
			input_path = Path(td) / "input.zarr"
			arr = ZarrWriter.create(input_path, shape=(4, 8, 8), chunks=(4, 4, 4), dtype="uint8", overwrite=True)
			arr[0:4, 0:4, 0:4] = 1
			with mock.patch.object(_CircularZBand, "clear", new=spy_clear), InputLevel(input_path) as input_level:
				run_tiled_inference_3d(
					object(), input_level.reader,
					crop_slices=(0, 4, 0, 8, 0, 8), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=output, products=(product,),
					output_regions_zyx={"identity": (0, 0, 0, 4, 8, 8)},
					full_output_shapes_zyx={"identity": (4, 8, 8)},
					tile_size=4, overlap=0, border=0,
					tmp_dir=td, input_level=input_level,
				)
		self.assertEqual(output.written, [(0, 0, 0)])
		# Clearing belongs to the flush task, never the coordinator's band objects.
		self.assertEqual(clear_calls, [])

	def test_shared_runner_supports_global_crop_beyond_local_ring_at_sd4(self):
		product = OutputProductSpec(
			name="identity", level=2, scaledown=4, inference_scaledown=4,
			channels=("value",), chunk_size=2,
		)
		adapter = _IdentityProductAdapter(product)

		class Output:
			def __init__(self):
				self.written = []

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.written.append(chunk_origin_zyx)

		with tempfile.TemporaryDirectory() as td:
			input_path = Path(td) / "input.zarr"
			arr = ZarrWriter.create(input_path, shape=(16, 16, 16),
				chunks=(8, 8, 8), dtype="uint8", overwrite=True)
			arr[8:16, 8:16, 8:16] = 1
			output = Output()
			with InputLevel(input_path) as input_level:
				run_tiled_inference_3d(
					object(), input_level.reader,
					crop_slices=(8, 16, 8, 16, 8, 16), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=output, products=(product,),
					output_regions_zyx={"identity": (2, 2, 2, 4, 4, 4)},
					full_output_shapes_zyx={"identity": (4, 4, 4)},
					tile_size=8, overlap=0, border=0,
					tmp_dir=td, input_level=input_level,
				)

		self.assertGreater(adapter.calls, 0)
		self.assertEqual(output.written, [(2, 2, 2)])

	def test_shared_runner_skips_absent_global_crop_source_at_sd4(self):
		product = OutputProductSpec(
			name="identity", level=2, scaledown=4, inference_scaledown=4,
			channels=("value",), chunk_size=2,
		)
		adapter = _IdentityProductAdapter(product)

		class Output:
			def __init__(self):
				self.written = []

			def product_chunk_complete(self, product, *, chunk_origin_zyx):
				return False

			def write_product_chunk(self, product, *, chunk_origin_zyx, data):
				self.written.append(chunk_origin_zyx)

		with tempfile.TemporaryDirectory() as td:
			input_path = Path(td) / "input.zarr"
			ZarrWriter.create(input_path, shape=(16, 16, 16),
				chunks=(8, 8, 8), dtype="uint8", overwrite=True)
			output = Output()
			with InputLevel(input_path) as input_level:
				run_tiled_inference_3d(
					object(), input_level.reader,
					crop_slices=(8, 16, 8, 16, 8, 16), device=torch.device("cpu"),
					model_adapter=adapter, output_adapter=output, products=(product,),
					output_regions_zyx={"identity": (2, 2, 2, 4, 4, 4)},
					full_output_shapes_zyx={"identity": (4, 4, 4)},
					tile_size=8, overlap=0, border=0,
					tmp_dir=td, input_level=input_level,
				)

		self.assertEqual(adapter.calls, 0)
		self.assertEqual(output.written, [])

	def test_canonical_tile_positions_do_not_shift_with_crop_origin(self):
		kwargs = {
			"volume_size": 512,
			"tile_size": 128,
			"stride": 96,
			"border": 16,
			"scaledown_multiple": 4,
		}
		crop_a = _canonical_local_tile_positions(crop_start=0, crop_padded_size=192, **kwargs)
		crop_b = _canonical_local_tile_positions(crop_start=64, crop_padded_size=192, **kwargs)
		global_a = {p + 0 for p in crop_a}
		global_b = {p + 64 for p in crop_b}
		shared = global_a & global_b
		self.assertGreater(len(shared), 0)
		self.assertTrue(all((p - 0) in crop_a for p in shared))
		self.assertTrue(all((p - 64) in crop_b for p in shared))

	def test_output_region_tile_support_is_global(self):
		kwargs = {
			"volume_size": 512,
			"scaledown": 4,
			"tile_size": 128,
			"stride": 96,
			"border": 16,
			"scaledown_multiple": 4,
		}
		a = _canonical_tile_positions_for_output_region(
			output_start=16, output_end=48, **kwargs,
		)
		b = _canonical_tile_positions_for_output_region(
			output_start=16, output_end=48, **kwargs,
		)
		self.assertEqual(a, b)
		self.assertIn(96, a)

	def test_shared_product_runner_is_crop_composable_and_resumable(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = root / "input.zarr"
			arr = ZarrWriter.create(input_path, shape=(16, 16, 16),
				chunks=(4, 4, 4),
				dtype=np.uint8, overwrite=True)
			zz, yy, xx = np.indices((16, 16, 16), dtype=np.int32)
			arr[:] = ((zz * 17 + yy * 5 + xx * 3) % 251).astype(np.uint8)

			def _run_product_crop(
				output_root: Path,
				*,
				crop_slices: tuple[int, int, int, int, int, int],
				output_region_zyx: tuple[int, int, int, int, int, int],
				adapter_cls=_IdentityProductAdapter,
			):
				channel_path = output_root / "identity.ome.zarr"
				product = OutputProductSpec(
					name="identity",
					level=0,
					scaledown=1,
					channels=(
						OutputChannelSpec("value", relative_path=str(channel_path)),
					),
					chunk_size=4,
				)
				if not channel_path.exists():
					_create_omezarr(str(channel_path), (16, 16, 16), 0, 1, 4, "value")
				model_adapter = adapter_cls(product)
				output_adapter = OmeZarrOutputAdapter(products=(product,), n_levels=1)
				run_tiled_inference_3d(
					model_adapter.load_model(device=torch.device("cpu")),
					open_zarr(input_path),
					crop_slices=crop_slices,
					device=torch.device("cpu"),
					model_adapter=model_adapter,
					output_adapter=output_adapter,
					products=model_adapter.output_products,
					output_regions_zyx={product.name: output_region_zyx},
					full_output_shapes_zyx={product.name: (16, 16, 16)},
					tile_size=8,
					overlap=4,
					border=0,
					tmp_dir=str(root),
					temp_prefix=f"{output_root.name}_",
				)
				return model_adapter, open_zarr(channel_path / "0")

			full_adapter, full_arr = _run_product_crop(
				root / "out_full",
				crop_slices=(0, 16, 0, 16, 0, 16),
				output_region_zyx=(0, 0, 0, 16, 16, 16),
			)
			crop_adapter, crop_arr = _run_product_crop(
				root / "out_crop",
				crop_slices=(4, 12, 4, 12, 4, 12),
				output_region_zyx=(4, 4, 4, 12, 12, 12),
			)

			self.assertGreater(full_adapter.calls, 0)
			self.assertGreater(crop_adapter.calls, 0)
			np.testing.assert_array_equal(
				np.asarray(full_arr[4:8, 4:8, 4:8]),
				np.asarray(crop_arr[4:8, 4:8, 4:8]),
			)

			resume_adapter, _ = _run_product_crop(
				root / "out_full",
				crop_slices=(0, 16, 0, 16, 0, 16),
				output_region_zyx=(0, 0, 0, 16, 16, 16),
				adapter_cls=_RaisingProductAdapter,
			)
			self.assertEqual(resume_adapter.calls, 0)

	def test_predict3d_early_manifest_removes_stale_pred_dt_and_preserves_metadata(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = _write_zarr_array(root / "input.zarr", (8, 8, 8))
			output_path = root / "vol.lasagna.json"
			pred_dt_output = root / "vol_pred_dt.ome.zarr"
			pred_dt_output.mkdir()
			(pred_dt_output / "sentinel").write_text("keep\n", encoding="utf-8")
			_write_predict3d_manifest(
				output_path,
				{
					"cos": {"zarr": "old_cos.ome.zarr/0", "scaledown": 0, "channels": ["cos"]},
					"pred_dt": {"zarr": "vol_pred_dt.ome.zarr/0", "scaledown": 0, "channels": ["pred_dt"]},
					"obsolete": {"zarr": "obsolete.ome.zarr/0", "scaledown": 0, "channels": ["obsolete"]},
				},
			)

			self._run_predict3d_until_model_build(
				input_path=input_path,
				output_path=output_path,
				crop_xyzwhd=(0, 0, 0, 8, 8, 8),
			)

			raw = json.loads(output_path.read_text(encoding="utf-8"))
			self.assertEqual(list(raw["groups"]), ["cos", "grad_mag", "nx", "ny"])
			self.assertEqual(raw["umbilicus_json"], "umbilicus.json")
			self.assertEqual(raw["init_shell_dir"], "init_shells")
			self.assertEqual(raw["source_to_base"], 2.5)
			self.assertIn([1, 2, 3, 4, 5, 6], raw["crops"])
			self.assertIn([0, 0, 0, 8, 8, 8], raw["crops"])
			self.assertTrue((pred_dt_output / "sentinel").exists())
			backups = sorted(root.glob("vol_old.*.lasagna.json"))
			self.assertEqual(len(backups), 1)
			old_raw = json.loads(backups[0].read_text(encoding="utf-8"))
			self.assertIn("pred_dt", old_raw["groups"])

	def test_predict3d_later_pred_dt_run_readds_manifest_group_and_reuses_output(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = _write_zarr_array(root / "input.zarr", (8, 8, 8))
			pred_dt_source = _write_zarr_array(root / "pred_source.zarr", (8, 8, 8))
			output_path = root / "vol.lasagna.json"
			_write_predict3d_manifest(
				output_path,
				{
					"cos": {"zarr": "vol_cos.ome.zarr/0", "scaledown": 0, "channels": ["cos"]},
					"grad_mag": {"zarr": "vol_grad_mag.ome.zarr/1", "scaledown": 1, "channels": ["grad_mag"]},
					"nx": {"zarr": "vol_nx.ome.zarr/1", "scaledown": 1, "channels": ["nx"]},
					"ny": {"zarr": "vol_ny.ome.zarr/1", "scaledown": 1, "channels": ["ny"]},
				},
			)
			_create_omezarr(str(root / "vol_pred_dt.ome.zarr"), (8, 8, 8), 0, 3, 4, "pred_dt")
			dt_arr = ZarrWriter.open(root / "vol_pred_dt.ome.zarr" / "0")
			dt_arr[0:4, 0:4, 0:4] = np.full((4, 4, 4), 13, dtype=np.uint8)

			self._run_predict3d_until_model_build(
				input_path=input_path,
				output_path=output_path,
				pred_dt_path=pred_dt_source,
			)

			raw = json.loads(output_path.read_text(encoding="utf-8"))
			self.assertIn("pred_dt", raw["groups"])
			self.assertEqual(raw["groups"]["pred_dt"]["zarr"], "vol_pred_dt.ome.zarr/0")
			self.assertEqual(int(np.asarray(dt_arr[0, 0, 0])), 13)

	def test_direct_predict3d_writes_portable_lasagna_provenance(self):
		with tempfile.TemporaryDirectory() as td:
			root = Path(td)
			input_path = root / "volume.ome.zarr" / "1"
			input_path.mkdir(parents=True)
			checkpoint = root / "model.pt"
			torch.save({"state_dict": {}, "patch_size": 256, "norm_type": "group"}, checkpoint)
			output = root / "artifacts" / "result.lasagna.json"
			context = root / "context.json"
			context.write_text(json.dumps({
				"run_uuid": "run-lasagna",
				"source": {"volume_id": "vol", "requested_group": 1},
				"model": {"atlas_model_id": "20260806123000"},
			}), encoding="utf-8")

			def fake_run(**kwargs):
				manifest = Path(kwargs["output_path"])
				channel = manifest.parent / "result_cos.ome.zarr" / "2"
				channel.mkdir(parents=True)
				(channel / ".zarray").write_text(json.dumps({
					"shape": [2, 2, 2], "chunks": [2, 2, 2], "dtype": "|u1",
					"compressor": {"id": "blosc", "cname": "zstd", "clevel": 3},
				}), encoding="utf-8")
				manifest.write_text(json.dumps({
					"version": 2, "source_to_base": 1.0,
					"grad_mag_encode_scale": 1000.0, "grad_mag_factor": 2.0,
					"base_shape_zyx": [16, 16, 16], "crops": [],
					"provenance": "inference.json",
					"groups": {"cos": {
						"zarr": "result_cos.ome.zarr/2", "scaledown": 2,
						"channels": ["cos"],
					}},
				}), encoding="utf-8")

			with mock.patch.object(preprocess_wrapper, "run_preprocess_3d", side_effect=fake_run), \
				 mock.patch.object(preprocess_wrapper, "InputLevel", return_value=types.SimpleNamespace(
					 shape=(8, 8, 8), remote=False, reader=None, close=lambda: None, snapshot=lambda: {})), \
				 mock.patch.object(preprocess_wrapper, "_resolve_base_shape", return_value=(16, 16, 16)), \
				 mock.patch.object(preprocess_wrapper, "_predict3d_repository_state", return_value={"revision": "abc", "dirty": False}):
				result = preprocess_wrapper.main_predict3d([
					"--input", str(input_path), "--output", str(output),
					"--unet-checkpoint", str(checkpoint),
					"--provenance-context", str(context),
				])

			self.assertEqual(result, 0)
			provenance = json.loads((output.parent / "inference.json").read_text())
			self.assertEqual(provenance["artifact_kind"], "lasagna")
			self.assertEqual(provenance["status"], "completed")
			self.assertEqual(provenance["source_scale"]["source_to_base_factor"], 2)
			self.assertEqual(provenance["inference"]["tile_size"], 256)
			self.assertRegex(provenance["inference"]["code_commit"], r"^[0-9a-f]{40}$")
			self.assertEqual(provenance["product"]["groups"]["cos"]["scaledown"], 2)
			self.assertEqual(provenance["atlas_model_identity"]["model_id"], "20260806123000")
			self.assertEqual(provenance["artifacts"][1]["path"], "result_cos.ome.zarr")


	def test_base_shape_of_a_remote_level(self):
		"""A URL must not pass through pathlib, which turns s3:// into s3:/."""
		import functools
		from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
		import preprocess_cos_omezarr as preprocess_wrapper

		class Quiet(SimpleHTTPRequestHandler):
			def log_message(self, *args):
				pass

		with tempfile.TemporaryDirectory() as td:
			group = Path(td) / "volume.zarr"
			for level, shape in ((0, (17, 33, 31)), (2, (5, 9, 8))):
				ZarrWriter.create(group / str(level), shape=shape, chunks=(8, 8, 8), dtype="uint8")
			server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=td))
			thread = threading.Thread(target=server.serve_forever, daemon=True)
			thread.start()
			try:
				url = f"http://127.0.0.1:{server.server_port}/volume.zarr/2"
				for location in (url, url + "/", str(group / "2")):
					self.assertEqual(
						preprocess_wrapper._resolve_base_shape(location, None, None), (17, 33, 31),
					)
			finally:
				server.shutdown()
				thread.join()
				server.server_close()


class ValidateLocalOutputTests(unittest.TestCase):
	def test_rejects_output_that_would_replace_an_input(self):
		from preprocess_cos_omezarr import _validate_local_output

		with tempfile.TemporaryDirectory() as tmp:
			root = Path(tmp)
			volume = root / "scan" / "volume.zarr"
			volume.mkdir(parents=True)
			(root / "link.zarr").symlink_to(volume, target_is_directory=True)
			for output in (volume, root / "link.zarr", root / "scan", root):
				with self.subTest(output=str(output)):
					with self.assertRaisesRegex(ValueError, "would overwrite the input"):
						_validate_local_output(str(output), str(volume))
			run = root / "run.zarr"
			run.mkdir()
			(run / "scan.zarr").symlink_to(volume, target_is_directory=True)
			for input_path in (run / "scan.zarr", run / "sparse_level"):
				with self.subTest(input=str(input_path)):
					with self.assertRaisesRegex(ValueError, "would overwrite the input"):
						_validate_local_output(str(run), str(input_path))

	def test_allows_separate_or_missing_outputs(self):
		from preprocess_cos_omezarr import _validate_local_output

		with tempfile.TemporaryDirectory() as tmp:
			root = Path(tmp)
			volume = root / "scan" / "volume.zarr"
			volume.mkdir(parents=True)
			other = root / "out" / "cos.zarr"
			other.mkdir(parents=True)
			_validate_local_output(str(other), str(volume))
			_validate_local_output(str(root / "missing.zarr"), str(volume), None)
			_validate_local_output(str(other), "s3://bucket/volume.zarr")


if __name__ == "__main__":
	unittest.main()
