"""Regression tests for the inference paths touched by the ResNet3D-152 3D-decoder optimizations.

- predict_fn: the CUDA uint8 device-normalization path equals the host float32 path
  bit-for-bit, and Hann-window blending normalizes back to the model output.
- model_resnet3d.py (resnet3d-50 / -152 without the 3D decoder) shares models/resnetall.py:
  the eval stem micro-chunking also runs there and must equal the unchunked stem.
- torch.compile(fullgraph=True) of the BN-folded 3D-decoder model (COMPILE=1 default).
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model_resnet3d_3d_decoder as dec_mod  # noqa: E402
from models import resnetall  # noqa: E402

HAS_VC_READER = importlib.util.find_spec("vc_reader") is not None
HAS_TRITON = importlib.util.find_spec("triton") is not None

_CFG_FIELDS = ("workers", "in_chans", "num_parts", "part_id", "tile_size", "size", "stride", "batch_size",
               "prefetch_factor", "zarr_output_dir")


class _SensitiveModel(nn.Module):
    """InferenceModel stand-in, (B,1,C,H,W) -> (B,1,H/4,W/4).

    The (x - 0.5) * 1000 term on one raw input layer amplifies 1-ULP input differences
    (e.g. reciprocal multiply instead of IEEE division) far above the output ULP.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 1, 3, padding=1)
        with torch.no_grad():
            self.conv.weight.fill_(0.05)
            self.conv.bias.fill_(-1.0)

    def forward(self, x):
        y = self.conv(x).mean(dim=2)
        return F.avg_pool2d(y, 4) * 8.0 + (x[:, :, 3, ::4, ::4] - 0.5) * 1000.0


class _ConstModel(nn.Module):
    """Constant logit: after blending, mask_pred / mask_count must equal sigmoid(0.7)."""

    def forward(self, x):
        return torch.full((x.shape[0], 1, x.shape[-2] // 4, x.shape[-1] // 4), 0.7, device=x.device)


@unittest.skipUnless(HAS_VC_READER, "vc_reader required to import inference.py")
@unittest.skipUnless(torch.cuda.is_available(), "CUDA required (the uint8 path is CUDA-only)")
class PredictFnTests(unittest.TestCase):
    def _predict(self, layers, model_cls, force_float=False):
        import inference as inf

        saved = {k: getattr(inf.CFG, k) for k in _CFG_FIELDS}
        tmp = tempfile.TemporaryDirectory(prefix="predict_fn_test_")
        self.addCleanup(tmp.cleanup)
        captured = {}

        class _Writer:
            def __init__(self, path):
                self.path = path

            def __setitem__(self, key, value):
                captured[os.path.basename(self.path)] = np.array(value, copy=True)

        dev = torch.device("cuda")
        model = model_cls().to(dev).eval()

        class _Wrapper:
            def forward(self, x):
                return model(x)

            def get_output_scale_factor(self):
                return 4

            def eval(self):
                model.eval()

        try:
            inf.CFG.workers, inf.CFG.in_chans, inf.CFG.num_parts, inf.CFG.part_id = 0, layers.shape[2], 1, 0
            inf.CFG.tile_size = inf.CFG.size = 32
            inf.CFG.stride, inf.CFG.batch_size, inf.CFG.prefetch_factor = 16, 5, 2
            inf.CFG.zarr_output_dir = tmp.name
            loader, pred_shape, _ = inf.create_inference_dataloader(inf.LayersSource(layers), None, False)
            self.assertTrue(loader.dataset.return_uint8)
            if force_float:
                loader.dataset.return_uint8 = False
            with mock.patch.object(inf.ZarrWriter, "create", side_effect=lambda path, **_k: _Writer(path)):
                inf.predict_fn(loader, _Wrapper(), dev, pred_shape)
        finally:
            for k, v in saved.items():
                setattr(inf.CFG, k, v)
        return captured["mask_pred_part_000.zarr"], captured["mask_count_part_000.zarr"]

    def test_uint8_device_normalization_equals_host_float32_path(self):
        rng = np.random.default_rng(3)
        layers = rng.integers(0, 256, size=(96, 112, 8), dtype=np.uint8)
        layers[:20, :30, :] = 0  # empty corner exercises the validity mask
        pred_u8, cnt_u8 = self._predict(layers, _SensitiveModel)
        pred_f32, cnt_f32 = self._predict(layers, _SensitiveModel, force_float=True)
        self.assertTrue(np.array_equal(pred_u8, pred_f32))
        self.assertTrue(np.array_equal(cnt_u8, cnt_f32))
        self.assertGreater(float(cnt_u8.max()), 0.0)

    def test_blending_normalizes_constant_prediction(self):
        pred, cnt = self._predict(np.full((96, 112, 8), 90, dtype=np.uint8), _ConstModel)
        pred = pred.astype(np.float64)
        cnt = cnt.astype(np.float64)
        covered = cnt > 1e-6
        self.assertGreater(int(covered.sum()), 0)
        expected = 1.0 / (1.0 + np.exp(-0.7))
        self.assertLess(float(np.abs(pred[covered] / cnt[covered] - expected).max()), 1e-5)
        self.assertTrue(np.all(pred[covered] > 0))


class ResNet3DWithoutDecoderStemChunkTests(unittest.TestCase):
    """model_resnet3d.py builds generate_model(depth, n_input_channels=1, forward_features=True,
    n_classes=1039) and never folds BatchNorm; only the eval stem micro-chunking reaches it."""

    def _check(self, dev, dtype, tol):
        torch.manual_seed(21)
        bb = resnetall.generate_model(model_depth=50, n_input_channels=1, forward_features=True, n_classes=1039)
        for m in bb.modules():
            if isinstance(m, nn.BatchNorm3d):
                with torch.no_grad():
                    m.running_mean.uniform_(-0.5, 0.5)
                    m.running_var.uniform_(0.5, 2.0)
        bb = bb.eval().to(dev)
        x = torch.randn(9, 1, 16, 64, 64, device=dev)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=dtype, enabled=dtype != torch.float32):
            bb._eval_stem_chunk_size = 0
            ref = [t.float() for t in bb(x)]
            bb._eval_stem_chunk_size = 4
            out = [t.float() for t in bb(x)]
        self.assertIsInstance(bb.bn1, nn.BatchNorm3d)
        for a, b in zip(ref, out):
            rel = (a - b).abs().mean().item() / max(a.abs().mean().item(), 1e-6)
            self.assertLess(rel, tol, msg=f"{dev} {dtype}")

    def test_cpu_fp32(self):
        self._check(torch.device("cpu"), torch.float32, 1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_strict_fp32_and_fp16(self):
        prev = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            self._check(torch.device("cuda"), torch.float32, 1e-5)
        finally:
            torch.backends.cudnn.allow_tf32 = prev
        self._check(torch.device("cuda"), torch.float16, 5e-3)


@unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "CUDA and Triton required for torch.compile")
class CompileTests(unittest.TestCase):
    def test_folded_decoder_model_compiles_fullgraph_and_matches_eager(self):
        torch.manual_seed(5)
        m = dec_mod.RegressionModel(with_norm=True).eval()
        m.requires_grad_(False)
        # Randomly initialized ResNet-152 activations grow to ~1e6 and overflow fp16 even in
        # the unmodified model; damp each residual branch so all precisions stay finite.
        for blk in m.backbone.modules():
            if isinstance(blk, resnetall.Bottleneck):
                blk.bn3.weight.data.fill_(0.1)
        self.assertEqual(m.optimize_for_inference(), 155)
        m = m.cuda()
        x = torch.rand(2, 1, 16, 64, 64, device="cuda")
        import torch._inductor.config as inductor_config

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            amp = dtype != torch.float32
            # torch 2.12's FX graph cache does not key on the ambient autocast dtype, so a
            # graph compiled under fp16 would be reused for bf16. Compile each dtype afresh.
            torch._dynamo.reset()
            with inductor_config.patch(fx_graph_cache=False):
                compiled = torch.compile(m, fullgraph=True, dynamic=False)
                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=amp):
                    eager = m(x)
                    comp = compiled(x)
            self.assertEqual(comp.dtype, eager.dtype, msg=str(dtype))
            self.assertEqual(comp.dtype, dtype, msg=str(dtype))
            eager, comp = eager.float(), comp.float()
            self.assertTrue(bool(torch.isfinite(eager).all()), msg=str(dtype))
            rel = (eager - comp).abs().mean().item() / max(eager.abs().mean().item(), 1e-6)
            self.assertLess(rel, 5e-3 if dtype == torch.float32 else 3e-2, msg=str(dtype))


if __name__ == "__main__":
    unittest.main()
