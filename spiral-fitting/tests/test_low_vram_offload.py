"""Unit and CUDA parity tests for opt-in low-VRAM spiral-fitting offload controls:

- FIT_SPIRAL_LASAGNA_POOL_DEVICE={auto,cpu,cuda} (spiral-fitting/lasagna_data.py)
- FIT_SPIRAL_HOST_ADAMW_MIN_BYTES / FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS
  (spiral-fitting/lazy_moment_adamw.py)

All CPU tests run without a GPU. CUDA tests verify bit-exact parity against
fused torch.optim.AdamW, disk and in-memory bidirectional resident/host
checkpoint reloads, LR scheduler parity, and fail-closed guard rejection on
real CUDA hardware when available.
"""

import copy
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zarr

import lasagna_data
from lasagna_source import LasagnaSource
from lazy_moment_adamw import LazyMomentAdamW
from pack_resident_pools import pack_arrays


class _ParamDesc:
    def __init__(self, *shape, dev="cuda:0", dtype=torch.float32, contiguous=True):
        self.shape = shape
        self.ndim = len(shape)
        self.device = torch.device(dev)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = dtype
        self._contiguous = contiguous

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def element_size(self):
        return torch.empty((), dtype=self.dtype).element_size()


class _RecordingProgress:
    def __init__(self):
        self.begins = []
        self.updates = []

    def begin(self, operation, stage_name, **kwargs):
        self.begins.append((operation, stage_name, kwargs))

    def update(self, step=None, **kwargs):
        self.updates.append((step, kwargs))


def _write_uint8_zarr(path: Path, data: np.ndarray) -> str:
    arr = zarr.open(
        str(path),
        mode="w",
        shape=data.shape,
        chunks=(16, 16, 16),
        dtype="|u1",
        compressor=None,
        fill_value=0,
        zarr_format=2,
        dimension_separator="/",
    )
    arr[:] = data
    return str(path)


def _bit_diffs(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())


class TestLasagnaPoolDeviceOverride(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("FIT_SPIRAL_LASAGNA_POOL_DEVICE", None)
        self.addCleanup(self._env.stop)

    def test_default_and_auto_preserve_fit_device(self):
        cuda1 = torch.device("cuda:1")
        cpu = torch.device("cpu")
        self.assertEqual(lasagna_data._resolve_pool_device(cuda1), cuda1)
        self.assertEqual(lasagna_data._resolve_pool_device(cpu), cpu)
        for val in ("", "   ", "auto", "AUTO"):
            with self.subTest(val=val):
                os.environ["FIT_SPIRAL_LASAGNA_POOL_DEVICE"] = val
                self.assertEqual(lasagna_data._resolve_pool_device(cuda1), cuda1)

    def test_cpu_override_returns_cpu(self):
        cuda0 = torch.device("cuda:0")
        for val in ("cpu", " CPU ", "Cpu"):
            with self.subTest(val=val):
                os.environ["FIT_SPIRAL_LASAGNA_POOL_DEVICE"] = val
                self.assertEqual(lasagna_data._resolve_pool_device(cuda0), torch.device("cpu"))

    def test_cuda_override_preserves_rank_and_checks_availability(self):
        os.environ["FIT_SPIRAL_LASAGNA_POOL_DEVICE"] = "cuda"
        self.assertEqual(
            lasagna_data._resolve_pool_device(torch.device("cuda:2")),
            torch.device("cuda:2"),
        )
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                lasagna_data._resolve_pool_device(torch.device("cpu"))
        with patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(
                lasagna_data._resolve_pool_device(torch.device("cpu")),
                torch.device("cuda"),
            )

    def test_invalid_values_rejected(self):
        for bad in ("mps", "gpu", "1", "cuda:0", "host"):
            with self.subTest(bad=bad):
                os.environ["FIT_SPIRAL_LASAGNA_POOL_DEVICE"] = bad
                with self.assertRaisesRegex(ValueError, "FIT_SPIRAL_LASAGNA_POOL_DEVICE"):
                    lasagna_data._resolve_pool_device(torch.device("cpu"))

    def test_prepare_lasagna_volume_cpu_pool_gather_parity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shape = (32, 32, 32)
            z, y, x = np.indices(shape)
            nx = ((z * 7 + y * 3 + x) % 250 + 1).astype(np.uint8)
            ny = ((z * 5 + y * 11 + x * 2) % 250 + 1).astype(np.uint8)
            gm = ((z * 13 + y + x * 3) % 250 + 1).astype(np.uint8)

            cache_dir = root / "cache"
            source = LasagnaSource(
                identity="low-vram-synth",
                location=str(root / "s.lasagna.json"),
                group="4",
                stores={
                    "normal_x": str(root / "nx"),
                    "normal_y": str(root / "ny"),
                    "gradient_magnitude": str(root / "gm"),
                },
            )
            pack_arrays(
                [_write_uint8_zarr(root / "nx_z", nx), _write_uint8_zarr(root / "ny_z", ny)],
                source.pack_directory(str(cache_dir), "normals"),
                label="normals",
                lasagna_identity="low-vram-synth",
            )
            pack_arrays(
                [_write_uint8_zarr(root / "gm_z", gm)],
                source.pack_directory(str(cache_dir), "grad_mag"),
                label="grad_mag",
                lasagna_identity="low-vram-synth",
            )

            scroll_zarr = SimpleNamespace(shape=(128, 128, 128))
            os.environ["FIT_SPIRAL_LASAGNA_POOL_DEVICE"] = "cpu"
            progress = _RecordingProgress()
            vol = lasagna_data.prepare_lasagna_volume(
                scroll_zarr,
                use_normals=True,
                use_spacing=True,
                source=source,
                cache_directory=str(cache_dir),
                z_begin=0,
                z_end=128,
                lasagna_scale=4,
                device="cpu",
                progress=progress,
            )
            try:
                self.assertEqual(vol["backend"], "sparse_cuda")
                self.assertEqual(vol["store"].normal_cache.device, torch.device("cpu"))
                self.assertEqual(vol["store"].grad_cache.device, torch.device("cpu"))
                self.assertEqual(
                    [stage for _, stage, _ in progress.begins],
                    ["Loading normal volumes onto CPU", "Loading gradient volume onto CPU"],
                )

                q = torch.tensor([[0, 0, 0], [5, 17, 29], [31, 31, 31]], dtype=torch.long)
                got_n, got_g = vol["store"].gather_pair(q, q, torch.device("cpu"))
                exp_n = torch.from_numpy(
                    np.stack([nx[tuple(q.numpy().T)], ny[tuple(q.numpy().T)]], axis=-1)
                )
                exp_g = torch.from_numpy(gm[tuple(q.numpy().T)])
                self.assertTrue(torch.equal(got_n, exp_n))
                self.assertTrue(torch.equal(got_g, exp_g))

                empty = torch.zeros((0, 3), dtype=torch.long)
                en, eg = vol["store"].gather_pair(empty, empty, torch.device("cpu"))
                self.assertEqual(tuple(en.shape), (0, 2))
                self.assertEqual(tuple(eg.shape), (0,))
            finally:
                vol["store"].close()


class TestHostAdamWOffloadCPU(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("FIT_SPIRAL_HOST_ADAMW_MIN_BYTES", None)
        os.environ.pop("FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS", None)
        self.addCleanup(self._env.stop)

    def test_eligibility_predicate_and_guards(self):
        big = _ParamDesc(2, 3, 520, 512, 512, dev="cuda:0", dtype=torch.float32)
        small = _ParamDesc(2, 3, 87, 85, 85, dev="cuda:0", dtype=torch.float32)
        threshold = 512 * 1024 * 1024
        ok_group = {"fused": True, "lazy_moments": False, "shared_second_moment": False}

        self.assertTrue(LazyMomentAdamW._is_host_offload_eligible(ok_group, big, threshold))
        self.assertFalse(LazyMomentAdamW._is_host_offload_eligible(ok_group, small, threshold))
        self.assertFalse(LazyMomentAdamW._is_host_offload_eligible(ok_group, big, 0))

        for bad_group in (
            {"fused": False},
            {"fused": True, "lazy_moments": True},
            {"fused": True, "shared_second_moment": True},
            {"fused": True, "amsgrad": True},
            {"fused": True, "maximize": True},
            {"fused": True, "capturable": True},
            {"fused": True, "differentiable": True},
        ):
            with self.subTest(bad_group=bad_group):
                self.assertFalse(LazyMomentAdamW._is_host_offload_eligible(bad_group, big, threshold))

        for bad_param in (
            _ParamDesc(2, 3, 520, 512, 512, dev="cpu"),
            _ParamDesc(2, 3, 520, 512, 512, dtype=torch.float16),
            _ParamDesc(2, 3, 520, 512, 512, contiguous=False),
        ):
            with self.subTest(bad_param=bad_param):
                self.assertFalse(LazyMomentAdamW._is_host_offload_eligible(ok_group, bad_param, threshold))

    def test_disabled_default_matches_torch_adamw_and_locks_policy(self):
        p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32))
        q = torch.nn.Parameter(p.detach().clone())
        opt = LazyMomentAdamW([p], lr=0.01)
        ref = torch.optim.AdamW([q], lr=0.01)

        for step in range(4):
            g = torch.tensor([0.25 * (step + 1), -0.5, 0.1 * step], dtype=torch.float32)
            p.grad = g.clone()
            q.grad = g.clone()
            opt.step()
            ref.step()
            self.assertTrue(torch.equal(p, q))

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "256"
        with self.assertRaisesRegex(ValueError, "threshold"):
            opt.step()

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "-1"
        with self.assertRaisesRegex(ValueError, "Negative"):
            opt.step()

    def test_malformed_host_env_strings_raise(self):
        p = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
        p.grad = torch.ones_like(p)
        opt = LazyMomentAdamW([p], lr=1e-3)

        for bad_min in ("512MiB", "abc", "1.5", "", "0x100"):
            with self.subTest(bad_min=bad_min):
                os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = bad_min
                with self.assertRaises(ValueError):
                    LazyMomentAdamW._host_offload_min_bytes()
                with self.assertRaises(ValueError):
                    opt.step()
                self.assertIsNone(opt._host_policy)
                self.assertEqual(len(opt.state), 0)

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "16"
        for bad_chunk in ("8M", "abc", "0", "-4"):
            with self.subTest(bad_chunk=bad_chunk):
                os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = bad_chunk
                with self.assertRaises(ValueError):
                    opt.step()
                self.assertIsNone(opt._host_policy)
                self.assertEqual(len(opt.state), 0)

    def test_cpu_host_mode_rejects_lazy_moments_noncontiguous_and_reload_guards(self):
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "16"

        # lazy_moments=True raises fail-closed under host mode without latching policy
        p_lazy = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        p_lazy.grad = torch.randn_like(p_lazy)
        opt_lazy = LazyMomentAdamW([{"params": [p_lazy], "lr": 1e-3, "lazy_moments": True}])
        with self.assertRaisesRegex(ValueError, "dense fused CUDA FP32"):
            opt_lazy.step()
        self.assertIsNone(opt_lazy._host_policy)
        self.assertEqual(len(opt_lazy.state), 0)

        # Non-contiguous p.grad raises fail-closed under host mode without latching policy
        p_nc = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        nc_grad = torch.randn(8, 8, dtype=torch.float32).t()
        self.assertFalse(nc_grad.is_contiguous())
        p_nc.grad = nc_grad
        opt_nc = LazyMomentAdamW([p_nc], lr=1e-3)
        with self.assertRaisesRegex(ValueError, "dense fused CUDA FP32"):
            opt_nc.step()
        self.assertIsNone(opt_nc._host_policy)
        self.assertEqual(len(opt_nc.state), 0)

        # Disk save/load round-trip in default disabled mode + guard rejection in host mode
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
        p_a = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
        p_b = torch.nn.Parameter(p_a.detach().clone())
        opt_a = LazyMomentAdamW([p_a], lr=1e-2)
        opt_ref = torch.optim.AdamW([p_b], lr=1e-2)
        for _ in range(2):
            g = torch.randn_like(p_a)
            p_a.grad, p_b.grad = g.clone(), g.clone()
            opt_a.step()
            opt_ref.step()

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "opt_cpu.pt"
            torch.save(opt_a.state_dict(), ckpt)
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)

        p_c = torch.nn.Parameter(p_a.detach().clone())
        opt_c = LazyMomentAdamW([p_c], lr=1e-2)
        opt_c.load_state_dict(loaded)
        g_next = torch.randn_like(p_a)
        p_b.grad, p_c.grad = g_next.clone(), g_next.clone()
        opt_ref.step()
        opt_c.step()
        self.assertTrue(torch.equal(p_b, p_c))

        # Enabling host mode on a CPU param must reject load_state_dict fail-closed
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "16"
        p_guard = torch.nn.Parameter(p_a.detach().clone())
        opt_guard = LazyMomentAdamW([p_guard], lr=1e-2)
        with self.assertRaisesRegex(ValueError, "Incompatible live or saved host group"):
            opt_guard.load_state_dict(loaded)
        self.assertIsNone(opt_guard._host_policy)

        # Registered load_state_dict pre-hook must also be rejected under host mode
        handle = opt_guard.register_load_state_dict_pre_hook(lambda _opt, sd: sd)
        try:
            with self.assertRaisesRegex(ValueError, "load hooks"):
                opt_guard.load_state_dict(loaded)
        finally:
            handle.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for host-moment AdamW parity tests")
@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for host-moment AdamW parity tests")
class TestHostAdamWOffloadCUDA(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(
            os.environ,
            {
                "FIT_SPIRAL_HOST_ADAMW_MIN_BYTES": "0",
                "FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS": "8388608",
            },
            clear=False,
        )
        self._env.start()
        self.addCleanup(self._env.stop)

    def test_mixed_groups_nonaligned_chunks_and_bidirectional_reload(self):
        torch.manual_seed(43)
        p_small_ref = torch.nn.Parameter(torch.randn(1024, device="cuda"))
        p_big_ref = torch.nn.Parameter(torch.randn(100_003, device="cuda"))
        p_small_h = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_h = torch.nn.Parameter(p_big_ref.detach().clone())

        opt_ref = torch.optim.AdamW(
            [
                {"params": [p_small_ref], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_ref], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_h = LazyMomentAdamW(
            [
                {"params": [p_small_h], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_h], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "65536"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "32768"

        for _ in range(5):
            gs = torch.randn_like(p_small_ref)
            gb = torch.randn_like(p_big_ref)
            p_small_ref.grad, p_big_ref.grad = gs.clone(), gb.clone()
            p_small_h.grad, p_big_h.grad = gs.clone(), gb.clone()
            opt_ref.step()
            opt_h.step()

            self.assertEqual(_bit_diffs(p_small_ref, p_small_h), 0)
            self.assertEqual(_bit_diffs(p_big_ref, p_big_h), 0)
            st_big = opt_h.state[p_big_h]
            self.assertEqual(st_big["exp_avg"].device.type, "cpu")
            self.assertTrue(st_big["exp_avg"].is_pinned())
            self.assertEqual(st_big["exp_avg_sq"].device.type, "cpu")
            self.assertTrue(st_big["exp_avg_sq"].is_pinned())
            self.assertEqual(st_big["step"].device.type, "cuda")
            self.assertEqual(_bit_diffs(opt_ref.state[p_big_ref]["exp_avg"].cpu(), st_big["exp_avg"]), 0)
            self.assertEqual(_bit_diffs(opt_ref.state[p_big_ref]["exp_avg_sq"].cpu(), st_big["exp_avg_sq"]), 0)

        # Resident -> Host reload parity
        sd_ref_cpu = {
            "param_groups": opt_ref.state_dict()["param_groups"],
            "state": {
                k: {sk: sv.cpu().clone() for sk, sv in v.items()}
                for k, v in opt_ref.state_dict()["state"].items()
            },
        }
        p_small_h2 = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_h2 = torch.nn.Parameter(p_big_ref.detach().clone())
        opt_h2 = LazyMomentAdamW(
            [
                {"params": [p_small_h2], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_h2], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_h2.load_state_dict(sd_ref_cpu)
        self.assertTrue(opt_h2.state[p_big_h2]["exp_avg"].is_pinned())
        self.assertEqual(opt_h2.state[p_big_h2]["exp_avg"].device.type, "cpu")

        # Host -> Resident reload parity
        sd_host = copy.deepcopy(opt_h2.state_dict())
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
        p_small_r2 = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_r2 = torch.nn.Parameter(p_big_ref.detach().clone())
        opt_r2 = LazyMomentAdamW(
            [
                {"params": [p_small_r2], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_r2], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_r2.load_state_dict(sd_host)
        self.assertTrue(opt_r2.state[p_big_r2]["exp_avg"].is_cuda)

        # Step 6 bitwise parity across ref, host-reloaded, and resident-reloaded
        gs6, gb6 = torch.randn_like(p_small_ref), torch.randn_like(p_big_ref)
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "65536"
        p_small_ref.grad, p_big_ref.grad = gs6.clone(), gb6.clone()
        p_small_h2.grad, p_big_h2.grad = gs6.clone(), gb6.clone()
        p_small_r2.grad, p_big_r2.grad = gs6.clone(), gb6.clone()
        opt_ref.step()
        opt_h2.step()
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
        opt_r2.step()

        self.assertEqual(_bit_diffs(p_small_ref, p_small_h2), 0)
        self.assertEqual(_bit_diffs(p_big_ref, p_big_h2), 0)
        self.assertEqual(_bit_diffs(p_small_ref, p_small_r2), 0)
        self.assertEqual(_bit_diffs(p_big_ref, p_big_r2), 0)

    def test_failed_step_does_not_latch_policy_and_rejects_bad_grads(self):
        p = torch.nn.Parameter(torch.randn(2048, device="cuda"))
        opt = LazyMomentAdamW([p], lr=1e-3, fused=True)
        p.grad = torch.randn_like(p)

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "1024"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "0"
        with self.assertRaises(ValueError):
            opt.step()
        self.assertIsNone(opt._host_policy)
        self.assertEqual(len(opt.state), 0)

        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "1024"
        p.grad = torch.sparse_coo_tensor([[0]], [1.0], (2048,), device="cuda")
        with self.assertRaisesRegex(ValueError, "dense fused CUDA FP32"):
            opt.step()
        self.assertIsNone(opt._host_policy)

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
        p.grad = torch.randn_like(p)
        opt.step()
        self.assertEqual(opt._host_policy, 0)

    def test_malformed_reload_leaves_live_state_untouched(self):
        torch.manual_seed(42)
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "1024"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "333"
        p = torch.nn.Parameter(torch.randn(2048, device="cuda"))
        p.grad = torch.ones_like(p)
        opt = LazyMomentAdamW([p], lr=1e-3, fused=True)
        opt.step()
        sd = copy.deepcopy(opt.state_dict())

        def assert_rejected(bad_sd):
            live = opt.state[p]
            grp = opt.param_groups[0]
            with self.assertRaises(ValueError):
                opt.load_state_dict(bad_sd)
            self.assertIs(opt.state[p], live)
            self.assertIs(opt.param_groups[0], grp)
            self.assertEqual(opt._host_policy, 1024)
            for name, val in live.items():
                self.assertTrue(torch.equal(val, sd["state"][0][name]))

        assert_rejected({"param_groups": sd["param_groups"]})
        for val in (None, "bad", []):
            assert_rejected(dict(sd, state=val))
        for bad_step in (0.0, -1.0, float("nan"), float("inf"), 0.5):
            bad = copy.deepcopy(sd)
            bad["state"][0]["step"] = torch.tensor(bad_step, dtype=torch.float32)
            assert_rejected(bad)
        for bad_clock in (1.0, torch.tensor(1), torch.tensor([1.0])):
            bad = copy.deepcopy(sd)
            bad["state"][0]["step"] = bad_clock
            assert_rejected(bad)
        missing_m = copy.deepcopy(sd)
        del missing_m["state"][0]["exp_avg"]
        assert_rejected(missing_m)

        # Live optimizer remains fully functional after all rejected loads
        opt.step()
        self.assertEqual(opt.state[p]["step"].item(), 2.0)

    def test_disk_checkpoint_save_load_roundtrip_parity(self):
        torch.manual_seed(101)
        p_small_ref = torch.nn.Parameter(torch.randn(1024, device="cuda"))
        p_big_ref = torch.nn.Parameter(torch.randn(65_539, device="cuda"))
        p_small_h = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_h = torch.nn.Parameter(p_big_ref.detach().clone())

        opt_ref = torch.optim.AdamW(
            [
                {"params": [p_small_ref], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_ref], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_h = LazyMomentAdamW(
            [
                {"params": [p_small_h], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_h], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "65536"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "32768"

        for _ in range(3):
            gs, gb = torch.randn_like(p_small_ref), torch.randn_like(p_big_ref)
            p_small_ref.grad, p_big_ref.grad = gs.clone(), gb.clone()
            p_small_h.grad, p_big_h.grad = gs.clone(), gb.clone()
            opt_ref.step()
            opt_h.step()

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "host_adamw.pt"
            torch.save(opt_h.state_dict(), ckpt_path)
            loaded_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        # Reload from disk into a fresh host-mode optimizer
        p_small_h2 = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_h2 = torch.nn.Parameter(p_big_ref.detach().clone())
        opt_h2 = LazyMomentAdamW(
            [
                {"params": [p_small_h2], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_h2], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_h2.load_state_dict(copy.deepcopy(loaded_sd))
        self.assertEqual(opt_h2.state[p_big_h2]["exp_avg"].device.type, "cpu")
        self.assertTrue(opt_h2.state[p_big_h2]["exp_avg"].is_pinned())
        self.assertEqual(opt_h2.state[p_big_h2]["exp_avg_sq"].device.type, "cpu")
        self.assertTrue(opt_h2.state[p_big_h2]["exp_avg_sq"].is_pinned())
        self.assertEqual(opt_h2.state[p_big_h2]["step"].device.type, "cuda")

        # Reload from disk into a fresh resident-mode optimizer
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
        p_small_r2 = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_r2 = torch.nn.Parameter(p_big_ref.detach().clone())
        opt_r2 = LazyMomentAdamW(
            [
                {"params": [p_small_r2], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_r2], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_r2.load_state_dict(copy.deepcopy(loaded_sd))
        self.assertTrue(opt_r2.state[p_big_r2]["exp_avg"].is_cuda)
        self.assertTrue(opt_r2.state[p_big_r2]["exp_avg_sq"].is_cuda)

        # Two post-reload steps must stay bitwise identical to fused AdamW
        for _ in range(2):
            gs, gb = torch.randn_like(p_small_ref), torch.randn_like(p_big_ref)
            p_small_ref.grad, p_big_ref.grad = gs.clone(), gb.clone()
            p_small_h2.grad, p_big_h2.grad = gs.clone(), gb.clone()
            p_small_r2.grad, p_big_r2.grad = gs.clone(), gb.clone()
            os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "65536"
            opt_ref.step()
            opt_h2.step()
            os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "0"
            opt_r2.step()

            self.assertEqual(_bit_diffs(p_small_ref, p_small_h2), 0)
            self.assertEqual(_bit_diffs(p_big_ref, p_big_h2), 0)
            self.assertEqual(_bit_diffs(p_small_ref, p_small_r2), 0)
            self.assertEqual(_bit_diffs(p_big_ref, p_big_r2), 0)
            self.assertEqual(
                _bit_diffs(opt_ref.state[p_big_ref]["exp_avg"].cpu(), opt_h2.state[p_big_h2]["exp_avg"]),
                0,
            )
            self.assertEqual(
                _bit_diffs(opt_ref.state[p_big_ref]["exp_avg_sq"].cpu(), opt_h2.state[p_big_h2]["exp_avg_sq"]),
                0,
            )

    def test_host_mode_rejects_lazy_moments_and_noncontiguous_grad_cuda(self):
        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "1024"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "1024"

        # lazy_moments=True isolated on an otherwise eligible dense fused CUDA FP32 param
        p_lazy = torch.nn.Parameter(torch.randn(2048, device="cuda"))
        p_lazy.grad = torch.randn_like(p_lazy)
        opt_lazy = LazyMomentAdamW(
            [{"params": [p_lazy], "lr": 1e-3, "lazy_moments": True}],
            fused=True,
        )
        with self.assertRaisesRegex(ValueError, "dense fused CUDA FP32"):
            opt_lazy.step()
        self.assertIsNone(opt_lazy._host_policy)
        self.assertEqual(len(opt_lazy.state), 0)
        with self.assertRaisesRegex(ValueError, "Incompatible live or saved host group"):
            opt_lazy.load_state_dict(opt_lazy.state_dict())

        # Non-contiguous p.grad isolated on a contiguous dense fused CUDA FP32 param
        p_nc = torch.nn.Parameter(torch.randn(64, 64, device="cuda"))
        nc_grad = torch.randn(64, 64, device="cuda").t()
        self.assertFalse(nc_grad.is_contiguous())
        p_nc.grad = nc_grad
        opt_nc = LazyMomentAdamW([p_nc], lr=1e-3, fused=True)
        with self.assertRaisesRegex(ValueError, "dense fused CUDA FP32"):
            opt_nc.step()
        self.assertIsNone(opt_nc._host_policy)
        self.assertEqual(len(opt_nc.state), 0)

    def test_exponential_lr_scheduler_step_parity(self):
        torch.manual_seed(202)
        p_small_ref = torch.nn.Parameter(torch.randn(1024, device="cuda"))
        p_big_ref = torch.nn.Parameter(torch.randn(65_539, device="cuda"))
        p_small_h = torch.nn.Parameter(p_small_ref.detach().clone())
        p_big_h = torch.nn.Parameter(p_big_ref.detach().clone())

        opt_ref = torch.optim.AdamW(
            [
                {"params": [p_small_ref], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_ref], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        opt_h = LazyMomentAdamW(
            [
                {"params": [p_small_h], "lr": 1e-3, "weight_decay": 1e-2},
                {"params": [p_big_h], "lr": 2e-4, "weight_decay": 5e-3},
            ],
            fused=True,
        )
        sched_ref = torch.optim.lr_scheduler.ExponentialLR(opt_ref, gamma=0.85)
        sched_h = torch.optim.lr_scheduler.ExponentialLR(opt_h, gamma=0.85)

        os.environ["FIT_SPIRAL_HOST_ADAMW_MIN_BYTES"] = "65536"
        os.environ["FIT_SPIRAL_HOST_ADAMW_CHUNK_ELEMS"] = "32768"

        for _ in range(6):
            gs, gb = torch.randn_like(p_small_ref), torch.randn_like(p_big_ref)
            p_small_ref.grad, p_big_ref.grad = gs.clone(), gb.clone()
            p_small_h.grad, p_big_h.grad = gs.clone(), gb.clone()
            opt_ref.step()
            opt_h.step()
            sched_ref.step()
            sched_h.step()

            for g_ref, g_h in zip(opt_ref.param_groups, opt_h.param_groups):
                self.assertEqual(g_ref["lr"], g_h["lr"])
            self.assertEqual(_bit_diffs(p_small_ref, p_small_h), 0)
            self.assertEqual(_bit_diffs(p_big_ref, p_big_h), 0)
            self.assertEqual(
                _bit_diffs(opt_ref.state[p_big_ref]["exp_avg"].cpu(), opt_h.state[p_big_h]["exp_avg"]),
                0,
            )
            self.assertEqual(
                _bit_diffs(opt_ref.state[p_big_ref]["exp_avg_sq"].cpu(), opt_h.state[p_big_h]["exp_avg_sq"]),
                0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
