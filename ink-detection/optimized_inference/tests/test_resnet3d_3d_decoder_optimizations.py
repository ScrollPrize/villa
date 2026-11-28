import copy
import importlib.util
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


class ResNet3D3DDecoderOptimizationTests(unittest.TestCase):
    def test_fuse_conv3d_bn3d_eval_exact_on_cpu(self):
        torch.manual_seed(0)
        conv = nn.Conv3d(4, 8, kernel_size=3, padding=1, bias=False).eval()
        bn = nn.BatchNorm3d(8).eval()
        with torch.no_grad():
            bn.running_mean.uniform_(-1.0, 1.0)
            bn.running_var.uniform_(0.2, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)

        fused = resnetall.fuse_conv3d_bn3d_eval(conv, bn)
        x = torch.randn(2, 4, 5, 6, 6)
        with torch.inference_mode():
            y_ref = bn(conv(x))
            y_fus = fused(x)

        max_err = (y_ref - y_fus).abs().max().item()
        self.assertLess(max_err, 5e-6)

    def test_fuse_rejects_train_mode_and_guards_returning_to_train(self):
        bb = resnetall.generate_model(model_depth=18, n_input_channels=1, forward_features=True)
        self.assertTrue(bb.training)
        with self.assertRaises(RuntimeError):
            resnetall.fuse_resnet_bn_eval(bb)

        bb.eval()
        folded = resnetall.fuse_resnet_bn_eval(bb)
        self.assertGreater(folded, 0)
        self.assertTrue(getattr(bb, "_eval_bn_fused", False))
        # Calling .eval() / .train(False) remains valid.
        bb.eval()
        bb.train(False)
        # Switching a folded inference backbone back to .train(True) must fail loudly.
        with self.assertRaises(RuntimeError):
            bb.train(True)

    def test_normalization_not_folded_into_padded_conv1(self):
        model = dec_mod.RegressionModel(with_norm=True)
        model.eval()
        folded = model.optimize_for_inference()
        # ResNet-152 has 1 stem + 50*3 bottleneck + 4 downsample = 155 pairs.
        self.assertEqual(folded, 155)
        self.assertIsInstance(model.normalization, nn.BatchNorm3d)
        self.assertIsInstance(model.backbone.bn1, nn.Identity)

    def test_resconvblock3d_forward_split_matches_concat_exact(self):
        torch.manual_seed(1)
        block = dec_mod.ResConvBlock3D(in_ch=12, out_ch=4).eval()
        x_up_src = torch.randn(2, 8, 4, 4, 4)
        f_skip = torch.randn(2, 4, 8, 8, 8)
        with torch.inference_mode():
            x_up = F.interpolate(x_up_src, size=f_skip.shape[2:], mode="trilinear", align_corners=False)
            y_ref = block.forward(torch.cat([x_up, f_skip], dim=1))
            y_split = block.forward_split(x_up_src, f_skip)

        max_err = (y_ref - y_split).abs().max().item()
        self.assertLess(max_err, 5e-6)

    def test_resconvblock3d_forward_split_identity_shortcut_fallback(self):
        torch.manual_seed(2)
        block = dec_mod.ResConvBlock3D(in_ch=8, out_ch=8).eval()
        self.assertIsInstance(block.shortcut, nn.Identity)
        x_up_src = torch.randn(1, 4, 4, 4, 4)
        f_skip = torch.randn(1, 4, 8, 8, 8)
        with torch.inference_mode():
            x_up = F.interpolate(x_up_src, size=f_skip.shape[2:], mode="trilinear", align_corners=False)
            y_ref = block.forward(torch.cat([x_up, f_skip], dim=1))
            y_split = block.forward_split(x_up_src, f_skip)
        self.assertTrue(torch.allclose(y_ref, y_split, atol=1e-6))

    def test_decoder_preserves_caller_list_and_training_deep_supervision(self):
        torch.manual_seed(3)
        dec = dec_mod.Decoder3DUNet(
            encoder_dims=(8, 16, 32, 64),
            decoder_dims=(4, 8, 16, 32),
            deep_supervision=True,
        )
        # 1. Training mode: deep supervision returns (logits, [aux_s2, aux_s1]) and supports backward.
        dec.train()
        feats_train = [
            torch.randn(2, 8, 8, 16, 16, requires_grad=True),
            torch.randn(2, 16, 4, 8, 8, requires_grad=True),
            torch.randn(2, 32, 2, 4, 4, requires_grad=True),
            torch.randn(2, 64, 1, 2, 2, requires_grad=True),
        ]
        out, aux = dec(feats_train)
        self.assertEqual(len(aux), 2)
        loss = out.sum() + aux[0].sum() + aux[1].sum()
        loss.backward()
        for f in feats_train:
            self.assertIsNotNone(f.grad)

        # 2. Eval mode: release_inputs=False must NOT mutate caller's list; release_inputs=True clears it.
        dec.eval()
        feats_eval = [f.detach().clone() for f in feats_train]
        with torch.inference_mode():
            y_keep = dec(feats_eval, release_inputs=False)
            self.assertEqual(len(feats_eval), 4)
            feats_consume = list(feats_eval)
            y_rel = dec(feats_consume, release_inputs=True)
            self.assertEqual(len(feats_consume), 0)
        self.assertTrue(torch.equal(y_keep, y_rel))

    def test_decoder_eval_stage2_chunking_matches_unchunked_non_multiple_batch(self):
        torch.manual_seed(4)
        dec = dec_mod.Decoder3DUNet(
            encoder_dims=(8, 16, 32, 64),
            decoder_dims=(4, 8, 16, 32),
            deep_supervision=False,
        ).eval()
        feats = [
            torch.randn(5, 8, 8, 16, 16),
            torch.randn(5, 16, 4, 8, 8),
            torch.randn(5, 32, 2, 4, 4),
            torch.randn(5, 64, 1, 2, 2),
        ]
        with torch.inference_mode():
            dec._eval_stage2_chunk_size = 0
            y_unchunked = dec(feats)
            dec._eval_stage2_chunk_size = 2
            y_chunked = dec(feats)
        self.assertLess((y_unchunked - y_chunked).abs().max().item(), 5e-6)

    def test_resnet_stem_chunking_matches_unchunked(self):
        torch.manual_seed(5)
        bb = resnetall.generate_model(model_depth=18, n_input_channels=1, forward_features=True).eval()
        x = torch.randn(5, 1, 8, 32, 32)
        with torch.inference_mode():
            bb._eval_stem_chunk_size = 0
            f_unchunked = bb(x)
            bb._eval_stem_chunk_size = 2
            f_chunked = bb(x)
        for a, b in zip(f_unchunked, f_chunked):
            self.assertLess((a - b).abs().max().item(), 1e-6)

    def test_checkpoint_load_and_state_dict_compatibility(self):
        torch.manual_seed(6)
        # Use lightweight small model checkpoint round-trip via load_model's state_dict helpers
        model_ref = dec_mod.RegressionModel(with_norm=True)
        sd_keys = set(model_ref.state_dict().keys())
        self.assertIn("normalization.weight", sd_keys)
        self.assertIn("backbone.bn1.running_mean", sd_keys)
        self.assertIn("decoder.decoder_blocks.2.conv1.weight", sd_keys)

        # Verify load_model loads a saved state_dict and folds 155 BN pairs when fuse_bn=True
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test.ckpt"
            torch.save({"state_dict": {"model." + k: v for k, v in model_ref.state_dict().items()}}, ckpt_path)
            wrapped_unfused = dec_mod.load_model(str(ckpt_path), torch.device("cpu"), fuse_bn=False)
            self.assertIsInstance(wrapped_unfused.model.backbone.bn1, nn.BatchNorm3d)
            wrapped_fused = dec_mod.load_model(str(ckpt_path), torch.device("cpu"), fuse_bn=True)
            self.assertIsInstance(wrapped_fused.model.backbone.bn1, nn.Identity)
            self.assertIsInstance(wrapped_fused.model.normalization, nn.BatchNorm3d)

    def test_uint8_gpu_tensor_div_exact_zero_ulp(self):
        u = np.arange(256, dtype=np.uint8)
        for div in (200.0, 255.0):
            cpu_ref = u.astype(np.float32) / div
            u_t = torch.from_numpy(u)
            div_t = torch.tensor(div, dtype=torch.float32)
            out_cpu = torch.div(u_t.to(torch.float32), div_t).numpy()
            self.assertTrue(np.array_equal(cpu_ref, out_cpu))
            if torch.cuda.is_available():
                out_cuda = torch.div(u_t.cuda().to(torch.float32), div_t.cuda()).cpu().numpy()
                self.assertTrue(np.array_equal(cpu_ref, out_cuda))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fused_bf16_fp16_equivalence_and_vram(self):
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        _ = torch.empty(1, device=dev)
        bb_ref = resnetall.generate_model(model_depth=50, n_input_channels=1, forward_features=True).eval()
        for m in bb_ref.modules():
            if isinstance(m, nn.BatchNorm3d):
                with torch.no_grad():
                    m.running_mean.uniform_(-0.5, 0.5)
                    m.running_var.uniform_(0.5, 2.0)
                    m.weight.uniform_(0.5, 1.5)
                    m.bias.uniform_(-0.2, 0.2)
        bb_opt = copy.deepcopy(bb_ref).eval()
        folded = resnetall.fuse_resnet_bn_eval(bb_opt)
        self.assertEqual(folded, 53)  # ResNet-50: 1 + 16*3 + 4 = 53

        bb_ref.to(dev)
        bb_opt.to(dev)
        x = torch.randn(6, 1, 16, 64, 64, device=dev)

        # Thresholds keep >= 1.4x margin over values measured on an RTX 4070 Ti SUPER
        # (torch 2.12.1+cu130, cuDNN 9.20): fp32/TF32 rel-L1 1.4e-3, cos 0.9999989;
        # fp16 rel-L1 1.8e-3, cos 0.9999984; bf16 rel-L1 1.35e-2, cos 0.99990.
        for dtype, max_rel_l1, min_cos in (
            (torch.float32, 2e-3, 0.99999),
            (torch.float16, 5e-3, 0.99999),
            (torch.bfloat16, 2.5e-2, 0.9998),
        ):
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                y_ref = bb_ref(x)
                y_opt = bb_opt(x)
            for a, b in zip(y_ref, y_opt):
                self.assertEqual(a.shape, b.shape)
                af = a.float().flatten()
                bf = b.float().flatten()
                rel_l1 = (af - bf).abs().mean().item() / max(af.abs().mean().item(), 1e-6)
                cos = F.cosine_similarity(af, bf, dim=0).item()
                self.assertLess(rel_l1, max_rel_l1)
                self.assertGreater(cos, min_cos)

        # Also verify exactness in strict IEEE-754 fp32 (TF32 disabled)
        prev_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            with torch.inference_mode():
                y_ref = bb_ref(x)
                y_opt = bb_opt(x)
            for a, b in zip(y_ref, y_opt):
                rel_l1 = (a - b).abs().mean().item() / max(a.abs().mean().item(), 1e-6)
                # Measured 2.6e-6: folding is exact up to fp32 re-association.
                self.assertLess(rel_l1, 1e-5)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    @staticmethod
    def _random_bn_resnet50(dev):
        torch.manual_seed(7)
        bb_ref = resnetall.generate_model(model_depth=50, n_input_channels=1, forward_features=True).eval()
        for m in bb_ref.modules():
            if isinstance(m, nn.BatchNorm3d):
                with torch.no_grad():
                    m.running_mean.uniform_(-0.5, 0.5)
                    m.running_var.uniform_(0.5, 2.0)
                    m.weight.uniform_(0.5, 1.5)
                    m.bias.uniform_(-0.2, 0.2)
        bb_opt = copy.deepcopy(bb_ref).eval()
        resnetall.fuse_resnet_bn_eval(bb_opt)
        return bb_ref.to(dev), bb_opt.to(dev)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_lowp_error_bounded_by_stock_precision_noise(self):
        """The optimized low-precision path must not drift further from an IEEE fp32
        reference than the unmodified (unfused, NCDHW) model does in the same precision.

        This anchors the tolerance to the stock model's own precision error instead
        of a free-standing constant.
        """
        dev = torch.device("cuda:0")
        bb_ref, bb_opt = self._random_bn_resnet50(dev)
        x = torch.randn(6, 1, 16, 64, 64, device=dev)
        prev_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            with torch.inference_mode():
                y_strict = [t.float() for t in bb_ref(x)]
            torch.backends.cudnn.allow_tf32 = True
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                    y_stock = bb_ref(x)
                    y_opt = bb_opt(x)
                for ref, s, o in zip(y_strict, y_stock, y_opt):
                    denom = max(ref.abs().mean().item(), 1e-6)
                    err_stock = (s.float() - ref).abs().mean().item() / denom
                    err_opt = (o.float() - ref).abs().mean().item() / denom
                    # Measured ratio err_opt / err_stock: 0.86-0.97.
                    self.assertLessEqual(err_opt, 1.5 * err_stock + 1e-7, msg=f"{dtype}: {err_opt} vs stock {err_stock}")
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    def test_lowp_cudnn_dispatch_predicate(self):
        """Fused cuDNN epilogue + channels_last_3d only on CUDA bf16/fp16 with cuDNN enabled."""
        x_cpu = torch.zeros(1)
        self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x_cpu))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x_cpu))
        if not torch.cuda.is_available():
            return
        x = torch.zeros(1, device="cuda")
        self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x))
        self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x.double()))
        for dt in (torch.float16, torch.bfloat16):
            with torch.autocast("cuda", dtype=dt):
                self.assertEqual(resnetall._active_cudnn_lowp_dtype(x), dt)
            self.assertEqual(resnetall._active_cudnn_lowp_dtype(x.to(dt)), dt)
        prev = torch.backends.cudnn.enabled
        try:
            torch.backends.cudnn.enabled = False
            with torch.autocast("cuda", dtype=torch.float16):
                self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x))
        finally:
            torch.backends.cudnn.enabled = prev
        # ROCm (MIOpen behind torch.backends.cudnn) must use the plain path.
        with mock.patch.object(torch.version, "hip", "6.0"), torch.autocast("cuda", dtype=torch.float16):
            self.assertIsNone(resnetall._active_cudnn_lowp_dtype(x))

    def test_cpu_fallback_folded_backbone_matches_unfolded(self):
        """CPU (fp32 and autocast bf16) runs the plain folded Conv3d path in NCDHW."""
        bb_ref, bb_opt = self._random_bn_resnet50(torch.device("cpu"))
        x = torch.randn(2, 1, 8, 32, 32)
        with torch.inference_mode():
            y_ref = bb_ref(x)
            y_opt = bb_opt(x)
        for a, b in zip(y_ref, y_opt):
            self.assertTrue(b.is_contiguous())
            rel_l1 = (a - b).abs().mean().item() / max(a.abs().mean().item(), 1e-6)
            self.assertLess(rel_l1, 1e-5)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            y_ref_bf = bb_ref(x)
            y_opt_bf = bb_opt(x)
        for ref, s, o in zip(y_ref, y_ref_bf, y_opt_bf):
            self.assertTrue(o.is_contiguous())
            denom = max(ref.abs().mean().item(), 1e-6)
            err_stock = (s.float() - ref).abs().mean().item() / denom
            err_opt = (o.float() - ref).abs().mean().item() / denom
            self.assertLessEqual(err_opt, 1.5 * err_stock + 1e-7)

    @unittest.skipUnless(importlib.util.find_spec("vc_reader") is not None, "vc_reader required to import inference.py")
    def test_sliding_window_uint8_path_bit_exact(self):
        """uint8 tiles normalized on device equal the original float32 CPU path bit-for-bit,
        including clipping (> max_clip_value), resizing and reversed layer order."""
        import inference as inf

        rng = np.random.default_rng(11)
        layers = rng.integers(0, 256, size=(70, 90, 6), dtype=np.uint8)
        layers[:12, :12, :] = 0  # fully empty corner -> exercises the validity mask
        src = inf.LayersSource(layers)
        xyxys = np.array([[0, 0, 48, 48], [30, 20, 78, 68], [42, 22, 90, 70]], dtype=np.int32)
        clip = float(inf.CFG.max_clip_value)
        for reverse in (False, True):
            for size in (48, 32):
                ds_f32 = inf.SlidingWindowDataset(src, xyxys, reverse, size, clip, return_uint8=False)
                ds_u8 = inf.SlidingWindowDataset(src, xyxys, reverse, size, clip, return_uint8=True)
                div = torch.tensor(clip, dtype=torch.float32)
                for i in range(len(xyxys)):
                    t_f32, xy_f32, v_f32 = ds_f32[i]
                    t_u8, xy_u8, v_u8 = ds_u8[i]
                    self.assertEqual(t_u8.dtype, torch.uint8)
                    self.assertTrue(np.array_equal(xy_f32, xy_u8))
                    self.assertTrue(np.array_equal(v_f32, v_u8))
                    self.assertTrue(torch.equal(t_f32, torch.div(t_u8.to(torch.float32), div)))
                    if torch.cuda.is_available():
                        on_dev = torch.div(t_u8.cuda().to(torch.float32), div.cuda()).cpu()
                        self.assertTrue(torch.equal(t_f32, on_dev))

        # The loader only defers normalization to the device when CUDA is present.
        prev = (inf.CFG.workers, inf.CFG.in_chans, inf.CFG.num_parts)
        try:
            inf.CFG.workers, inf.CFG.in_chans, inf.CFG.num_parts = 0, layers.shape[2], 1
            loader, _, _ = inf.create_inference_dataloader(src, None, False)
            self.assertEqual(loader.dataset.return_uint8, torch.cuda.is_available())
        finally:
            inf.CFG.workers, inf.CFG.in_chans, inf.CFG.num_parts = prev


if __name__ == "__main__":
    unittest.main()
