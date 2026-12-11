"""render_surface_embeddings picks its device: CUDA, else an Apple GPU, else the CPU."""
import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from dinovol_2.eval import render_surface_embeddings as rse


def _args(**overrides):
    base = ["--volume", "v_2.0um.zarr", "--level", "0", "--tifxyz", "s.tifxyz", "--checkpoint", "ck.pt",
            "--out", "out"]
    args = rse.parse_args(base)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class DeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda_then_mps_then_cpu(self):
        for cuda, mps, expected in ((True, True, torch.device("cuda", 0)), (False, True, torch.device("mps")),
                                    (False, False, torch.device("cpu"))):
            with mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
                    mock.patch.object(torch.backends.mps, "is_available", return_value=mps):
                self.assertEqual(rse._device("auto"), expected)

    def test_explicit_device_and_cli_default(self):
        self.assertEqual(rse._device("cpu"), torch.device("cpu"))
        self.assertEqual(rse._device("cuda"), torch.device("cuda", 0))
        args = _args()
        self.assertEqual(args.device, "auto")
        self.assertIsNone(args.strip_device)
        with self.assertRaises(SystemExit):
            rse.parse_args(["--volume", "v", "--level", "0", "--tifxyz", "s", "--checkpoint", "c", "--out", "o",
                            "--device", "xpu"])

    def test_empty_cache_is_safe_without_cuda(self):
        rse._empty_cache(torch.device("cpu"))
        with mock.patch.object(torch.cuda, "empty_cache") as cuda_empty:
            rse._empty_cache(torch.device("cpu"))
        cuda_empty.assert_not_called()


class EmbedWorkersTests(unittest.TestCase):
    def _embed(self, device, gpus):
        procs = []

        class Proc:
            def __init__(self, cmd, env=None):
                procs.append((cmd, env))

            def wait(self):
                return 0

        reader = mock.Mock(shape=(64, 64, 64))
        shell = mock.Mock(voxels=np.array([[10, 5, 5], [20, 6, 6]], np.int32))
        lattice = [rse.AxisLattice(32, 8, 8)] * 3
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(rse, "load_backbone_from_checkpoint") as load, \
                mock.patch.object(rse, "RegionEmbedder"), mock.patch.object(rse, "ZarrGroupWriter"), \
                mock.patch.object(rse.subprocess, "Popen", Proc), \
                mock.patch.object(rse.sys, "argv", ["prog", "--volume", "v"]):
            work = Path(tmp)
            for rank in range(len(gpus.split(",")) if device == "cuda" else 1):
                (work / f"worker{rank}.json").write_text('{"tiles": 2}')
            with mock.patch.object(rse, "_device", return_value=torch.device("cuda", 0) if device == "cuda"
                                   else torch.device(device)), \
                    mock.patch.object(rse, "_empty_cache"):
                stats = rse.embed(_args(gpus=gpus, device=device), work, shell, None, reader, lattice)
        return procs, stats, load

    def test_one_worker_off_cuda_without_cuda_visible_devices(self):
        for device in ("mps", "cpu"):
            procs, stats, load = self._embed(device, "0,1,2")
            self.assertEqual(len(procs), 1)
            cmd, env = procs[0]
            self.assertIsNone(env)  # inherits the parent's environment; no CUDA_VISIBLE_DEVICES pinning
            self.assertEqual(cmd[cmd.index("--worker-count") + 1], "1")
            self.assertEqual(cmd[-2:], ["--device", device])
            self.assertEqual(load.call_args.kwargs["device"], torch.device(device))
            self.assertEqual(stats["tiles"], 2)

    def test_one_worker_per_cuda_gpu(self):
        procs, stats, _ = self._embed("cuda", "5,6,7")
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for _, env in procs], ["5", "6", "7"])
        self.assertTrue(all(cmd[-2:] == ["--device", "cuda"] for cmd, _ in procs))
        self.assertEqual(stats["tiles"], 6)


class WorkerAndRenderTests(unittest.TestCase):
    def test_worker_strips_default_to_the_embedding_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "plan.json").write_text('{"slabs": [], "array_z": [0, 8], "statistics": null}')
            rse.Shell(np.array([[1, 1, 1]], np.int32), 8).save(work / "shell.npz")
            loaded = mock.Mock(normalization_scheme="none", intensity_properties=None)
            with mock.patch.object(rse, "_open"), \
                    mock.patch.object(rse, "_model_and_lattice", return_value=(loaded, [None] * 3)) as model, \
                    mock.patch.object(rse, "global_normalization", return_value=[]), \
                    mock.patch.object(rse, "RegionEmbedder") as embedder, mock.patch.object(rse, "ZarrGroupWriter"):
                rse.worker(_args(device="cpu", work=str(work), worker_rank=0, worker_count=1))
                self.assertEqual(model.call_args.args[1], torch.device("cpu"))
                self.assertEqual(embedder.call_args.kwargs["strip_device"], "cpu")
                rse.worker(_args(device="cpu", work=str(work), worker_rank=0, worker_count=1, strip_device="cuda"))
                self.assertEqual(embedder.call_args.kwargs["strip_device"], "cuda")

    def test_render_samples_on_the_cpu_backend_without_cuda(self):
        class Stop(Exception):
            pass

        seen = {}

        def open_sample(reference, targets, *, backend, **kwargs):
            seen["backend"] = backend
            raise Stop

        with mock.patch.object(rse, "_sources", return_value=(None, {}, None)), \
                mock.patch("vc_reader.sampling.open_sample", open_sample):
            for device in ("cpu", "mps"):
                with self.assertRaises(Stop):
                    rse.render(_args(device=device, labels=None), Path("w"), Path("o"), "n", {"scale": [1, 1]},
                               2.0, 0, 1, (8, 8), False)
                self.assertEqual(seen.pop("backend"), "cpu")


if __name__ == "__main__":
    unittest.main()
