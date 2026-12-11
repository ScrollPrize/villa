"""The napari visualizer and normalize_batch without CUDA (CPU or Apple GPU)."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dinovol_2.dataset.cuda_pipeline import normalize_batch
from dinovol_2.eval import napari_visualizer as nv
from dinovol_2.training.trainer import Trainer
from test_training import tiny_batch, tiny_config

HAS_MPS = torch.backends.mps.is_available()


def robust_reference(raw):
    lo, hi = np.percentile(raw, (1, 99))
    clipped = np.clip(raw.astype(np.float32), lo, hi).astype(np.float32)
    median = np.median(clipped)
    return (clipped - median) / (1.4826 * np.median(np.abs(clipped - median)))


class SelectDeviceTests(unittest.TestCase):
    def test_prefers_cuda_then_mps_then_cpu(self):
        for cuda, mps, expected in ((True, True, 'cuda'), (False, True, 'mps'), (False, False, 'cpu')):
            with patch.object(torch.cuda, 'is_available', return_value=cuda), \
                    patch.object(torch.backends.mps, 'is_available', return_value=mps):
                self.assertEqual(nv._select_device().type, expected)


class NormalizeWithoutCudaTests(unittest.TestCase):
    def test_cpu_matches_reference(self):
        raw = np.random.default_rng(9).integers(0, 256, (2, 1, 6, 7, 9), dtype=np.uint8)
        result = normalize_batch(torch.from_numpy(raw), 'robust', device='cpu')
        self.assertEqual((result.device.type, result.dtype, tuple(result.shape)), ('cpu', torch.float32, raw.shape))
        for i in range(2):
            torch.testing.assert_close(result[i, 0], torch.from_numpy(robust_reference(raw[i, 0])), atol=2e-6, rtol=1e-5)
        expected = torch.linspace(0, 1, 64).reshape(1, 1, 4, 4, 4)
        for dtype in (torch.uint8, torch.uint16, torch.int16, torch.float32, torch.float64):
            minmax = normalize_batch(torch.arange(64).reshape(1, 1, 4, 4, 4).to(dtype), 'minmax', device='cpu')
            torch.testing.assert_close(minmax, expected)

    def test_volume_lands_on_the_requested_device(self):
        raw = np.arange(5 * 7 * 9, dtype=np.float32).reshape(1, 5, 7, 9)
        for device in ('cpu',) + (('mps',) if HAS_MPS else ()):
            image = nv.normalize_volume(raw, normalization_scheme='minmax', device=torch.device(device))
            self.assertEqual(image.device.type, device)
            self.assertEqual(float(image.min()), 0.)
            self.assertEqual(float(image.max()), 1.)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_cpu_matches_cuda(self):
        raw = torch.from_numpy(np.random.default_rng(3).integers(0, 255, (2, 1, 12, 8, 20), dtype=np.uint8))
        for scheme in ('robust', 'zscore', 'minmax', 'none'):
            torch.testing.assert_close(normalize_batch(raw, scheme, device='cpu'),
                                       normalize_batch(raw, scheme, device='cuda').cpu(), atol=2e-6, rtol=1e-5)


class EmbeddingWithoutCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.folder = tempfile.TemporaryDirectory()
        trainer = Trainer(tiny_config(cls.folder.name))
        trainer.train_step(tiny_batch(), 0)
        cls.path = trainer.save_checkpoint(0)
        cls.volume = np.random.default_rng(0).integers(0, 255, (12, 16, 20)).astype(np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_default_device_without_gpu_runs_on_cpu(self):
        with patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(torch.backends.mps, 'is_available', return_value=False):
            loaded = nv.load_backbone_from_checkpoint(self.path)
        self.assertEqual(loaded.device.type, 'cpu')
        grid, shape, padded = nv.compute_patch_embedding_grid(self.volume, loaded)
        self.assertEqual((grid.shape, shape, padded), ((3, 4, 5, 36), (12, 16, 20), (12, 16, 20)))
        self.assertTrue(np.isfinite(grid).all())

    @unittest.skipUnless(HAS_MPS and not torch.cuda.is_available(), 'needs an Apple GPU and no CUDA')
    def test_default_device_on_apple_gpu_matches_cpu(self):
        loaded = nv.load_backbone_from_checkpoint(self.path)
        self.assertEqual(loaded.device.type, 'mps')
        cpu = nv.load_backbone_from_checkpoint(self.path, device=torch.device('cpu'))
        grid, _, _ = nv.compute_patch_embedding_grid(self.volume, loaded)
        expected, _, _ = nv.compute_patch_embedding_grid(self.volume, cpu)
        np.testing.assert_allclose(grid, expected, atol=1e-5, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
