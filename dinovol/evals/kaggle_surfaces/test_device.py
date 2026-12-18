"""Surface decoder training and full-volume inference without CUDA (Apple GPU or CPU)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import tifffile
import torch
from vc_reader.reader import open_zarr

from dinovol_2.eval.embed_volume import ZarrGroupWriter
from dinovol_2.model.backbone import build_backbone
from . import infer_volume, train
from .data import SurfaceData
from .infer_volume import SurfacePredictor
from .model import SurfaceModel, compile_supported, load_encoder, resolve_device
from .prepare import prepare
from .test_surfaces import source_checkout
from .vesuvius import components

MPS = torch.backends.mps.is_available()
BACKBONE = dict(
    model_type="v3", input_channels=1, global_crops_size=[16, 16, 16], local_crops_size=[16, 16, 16],
    embedding_type="deeper", patch_size=[8, 8, 8], embed_dim=36, depth=1, num_heads=3, mlp_ratio=2,
    num_reg_tokens=0, deeper_embed_stage_channels=[4, 8, 12, 16], deeper_embed_stage_strides=[1, 2, 2, 2],
    deeper_embed_depth_per_level=[1, 1, 1, 1], deeper_embed_stem_channels=4, attention_backend="math")


def write_encoder(path):
    torch.manual_seed(0)
    encoder = build_backbone(dict(BACKBONE))
    state = {f"backbone.{k}": v for k, v in encoder.state_dict().items()}
    torch.save({"config": {"backbone": dict(BACKBONE)}, "teacher": state}, path)


def write_volume(path, ct):
    multiscales = [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"],
                    "datasets": [{"path": "0", "coordinateTransformations": [
                        {"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]
    writer = ZarrGroupWriter(path, attrs={"multiscales": multiscales}, workers=1)
    writer.create("0", ct.shape, (8, 8, 8), "uint8", codec="vc-delta3d", channel_axis=None)
    writer.write("0", (0, 0, 0), ct)
    writer.close()


def write_dataset(root):
    image = np.arange(19 * 21 * 23, dtype=np.uint8).reshape(19, 21, 23)
    label = np.zeros_like(image)
    label[:, 8:12, 4:20] = 1
    label[:3] = 2
    for split, name in (("", "train_case"), ("val", "val_case")):
        for kind, values, suffix in (("images", image, ""), ("labels", label, "_surface")):
            directory = root / "source" / split / kind
            directory.mkdir(parents=True)
            tifffile.imwrite(directory / f"{name}{suffix}.tif", values, photometric="minisblack")
    prepare(root / "source", root / "data", chunk=8, workers=1)
    return root / "data"


class DeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.source = source_checkout()
        components(cls.source)

    def test_auto_device_prefers_cuda_then_mps_then_cpu(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(torch.backends.mps, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), torch.device("mps"))
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(torch.backends.mps, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "current_device", return_value=1):
            self.assertEqual(resolve_device("auto"), torch.device("cuda", 1))
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        self.assertEqual(resolve_device("cuda:2"), torch.device("cuda", 2))

    def test_compile_is_skipped_only_for_half_precision_on_mps(self):
        for device in ("cuda", "cpu"):
            for precision in ("float32", "bfloat16", "float16"):
                self.assertTrue(compile_supported(torch.device(device), precision))
        self.assertTrue(compile_supported(torch.device("mps"), "float32"))
        self.assertFalse(compile_supported(torch.device("mps"), "bfloat16"))
        self.assertFalse(compile_supported(torch.device("mps"), "float16"))

    def test_predictor_autocasts_on_the_tile_device(self):
        seen = []

        def model(x):
            seen.append((torch.is_autocast_enabled(x.device.type), torch.get_autocast_dtype(x.device.type)))
            return torch.stack([torch.zeros_like(x[:, 0]), x[:, 0]], 1)

        tile = torch.randint(1, 255, (16, 16, 16), dtype=torch.uint8)
        SurfacePredictor(model, tta=2, dtype=torch.bfloat16)(tile)
        self.assertEqual(seen, [(True, torch.bfloat16)] * 2)
        seen.clear()
        SurfacePredictor(model, tta=1, dtype=torch.float32)(tile)
        self.assertFalse(seen[0][0])

    def run_inference(self, root, device, ct):
        write_encoder(root / "encoder.pt")
        encoder, _ = load_encoder(root / "encoder.pt")
        torch.manual_seed(1)
        model = SurfaceModel(encoder, blocks=2, vesuvius_source=self.source)  # as infer_volume.main builds it
        torch.save({"decoder": model.decoder.state_dict()}, root / "decoder.pt")
        args = ["--volume", str(root / "ct.zarr"), "--level", "0", "--occupancy-level", "0",
                "--checkpoint", str(root / "encoder.pt"), "--decoder", str(root / "decoder.pt"),
                "--tile", "16", "--stride", "8", "--tta", "2", "--precision", "float32", "--no-compile",
                "--threads", "1", "--writer-workers", "1", "--device", device,
                "--output", str(root / f"out_{device}.zarr")]
        if self.source is not None:
            args += ["--vesuvius-source", str(self.source)]
        infer_volume.main(args)
        return np.asarray(open_zarr(str(root / f"out_{device}.zarr" / "0"))[:])

    def test_infer_volume_runs_without_cuda(self):
        rng = np.random.default_rng(0)
        ct = rng.integers(1, 256, size=(24, 20, 20), dtype=np.uint8)
        ct[:, :, :5] = 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_volume(root / "ct.zarr", ct)
            cpu = self.run_inference(root, "cpu", ct)
            attrs = json.loads((root / "out_cpu.zarr" / ".zattrs").read_text())
            self.assertEqual(attrs["completed_chunks"], 3)
            self.assertEqual(cpu.shape, ct.shape)
            self.assertTrue((cpu[ct == 0] == 0).all())
            self.assertTrue(cpu[ct > 0].any())
            if MPS:
                mps = self.run_inference(root, "mps", ct)
                self.assertLessEqual(int(np.abs(mps.astype(int) - cpu).max()), 1)

    @unittest.skipUnless(MPS, "Apple GPU required")
    def test_surface_data_batches_on_mps_match_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = write_dataset(Path(directory))
            cpu = SurfaceData(data_root, (16, 16, 16), device="cpu", normalization="zscore")
            gpu = SurfaceData(data_root, (16, 16, 16), device="mps", normalization="zscore")
            try:
                a, info_a = next(cpu.validation(seed=3, crops_per_case=1))
                b, info_b = next(gpu.validation(seed=3, crops_per_case=1))
                self.assertEqual(info_a, info_b)
                for key in a:
                    self.assertEqual(b[key].device.type, "mps")
                    torch.testing.assert_close(a[key], b[key].cpu())
                batch = gpu.training_batch(np.random.default_rng(5), 2)
                self.assertEqual(batch["image"].device.type, "mps")
            finally:
                cpu.close()
                gpu.close()

    @unittest.skipUnless(MPS, "Apple GPU required")
    def test_training_runs_on_mps_with_mixed_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = write_dataset(root)
            write_encoder(root / "encoder.pt")
            for precision in ("float16", "bfloat16"):
                out = root / f"run_{precision}"
                args = ["--checkpoint", str(root / "encoder.pt"), "--data", str(data_root), "--output", str(out),
                        "--device", "mps", "--precision", precision, "--patch-size", "16", "16", "16",
                        "--blocks", "1", "--batch-size", "1", "--steps", "2", "--val-every", "2",
                        "--val-case-limit", "1", "--val-crops-per-case", "1", "--preview-count", "0",
                        "--normalization", "zscore", "--cpu-threads", "1"]
                if self.source is not None:
                    args += ["--vesuvius-source", str(self.source)]
                train.main(args)
                records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
                self.assertTrue(all(np.isfinite(r["loss"]) for r in records if "loss" in r))
                state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(state["step"], 2)
                run = json.loads((out / "run.json").read_text())["args"]
                self.assertEqual((run["device"], run["compile"]), ("mps", False))


if __name__ == "__main__":
    unittest.main()
