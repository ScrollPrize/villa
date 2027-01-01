import argparse
import copy
import io
import os
import pathlib
import pickle
import random
import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np
import torch

from dinovol_2.training.trainer import Trainer
from dinovol_2.training.config import normalize_config, as_legacy_config
from dinovol_2.training.checkpoint import load_torch_checkpoint, method_state, backbone_state
from dinovol_2.eval.napari_visualizer import load_backbone_from_checkpoint
from test_training import tiny_config, tiny_batch, RegressionMethod


def _write_raw_pickle_zip(path: Path, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        archive.writestr("archive/version", b"3\n")
        archive.writestr("archive/byteorder", b"little")


def _write_raw_pickle_legacy(path: Path, payload: bytes) -> None:
    # Match torch.save(..., _use_new_zipfile_serialization=False) header pickles.
    buf = io.BytesIO()
    pickle.dump(0x1950a86a20f9469cfc6c, buf, protocol=2)
    pickle.dump(1001, buf, protocol=2)
    pickle.dump({"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}, buf, protocol=2)
    buf.write(payload)
    pickle.dump([], buf, protocol=2)
    path.write_bytes(buf.getvalue())


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_centering_rng_and_next_update_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            config = tiny_config(folder)
            config['centering'] = 'centering'
            trainer = Trainer(config)
            batch = tiny_batch()
            trainer.train_step(batch, 0)
            self.assertFalse(trainer.method.dino_loss.updated)
            trainer._train_sampler_epoch = 3
            trainer._next_monitor_seed()
            path = trainer.save_checkpoint(0)
            saved = load_torch_checkpoint(path)
            self.assertEqual(saved['format_version'], 2)
            self.assertNotIn('student', saved)
            self.assertTrue(trainer.method.dino_loss.updated)
            rng_draws = (random.random(), np.random.rand(), torch.rand(2))
            monitor_seed = trainer._next_monitor_seed()
            expected = trainer.train_step(batch, 1)
            expected_state = copy.deepcopy(trainer.method.checkpoint_state())
            resumed = Trainer(config)
            resumed.load_checkpoint(path)
            self.assertEqual(resumed._train_sampler_epoch, 3)
            self.assertEqual(random.random(),rng_draws[0])
            self.assertEqual(np.random.rand(),rng_draws[1])
            torch.testing.assert_close(torch.rand(2),rng_draws[2],rtol=0,atol=0)
            self.assertEqual(resumed._next_monitor_seed(),monitor_seed)
            self.assertEqual(expected,resumed.train_step(batch,1))
            for key in ('student','teacher','dino_loss','ibot_patch_loss'):
                for name,value in expected_state[key].items():
                    torch.testing.assert_close(value,resumed.method.checkpoint_state()[key][name],rtol=0,atol=0)

    def test_legacy_loading_and_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            config = tiny_config(folder)
            trainer = Trainer(config)
            trainer.train_step(tiny_batch(),0)
            new_path = trainer.save_checkpoint(0)
            legacy_path = Path(folder)/'legacy.pt'
            torch.save(dict(step=0, config=as_legacy_config(trainer.config),
                **trainer.method.checkpoint_state(), optimizer=trainer.optimizer.state_dict()),legacy_path)
            for path in (new_path,legacy_path):
                resumed = Trainer(config)
                self.assertEqual(resumed.load_checkpoint(path),0)
                loaded = load_backbone_from_checkpoint(path,device=torch.device('cpu'))
                for name,value in trainer.method.evaluation_backbone().state_dict().items():
                    torch.testing.assert_close(value,loaded.backbone.state_dict()[name],rtol=0,atol=0)
                # Pretrained backbone initialization shares the versioned reader.
                resumed.method.model_module.student.backbone.load_pretrained_weights(str(path),backbone_only=True)

    def test_teacher_free_checkpoint_and_wrong_method(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(device='cpu',use_amp=False,output_dir=folder,warmup_steps=0)
            trainer = Trainer(config,method=RegressionMethod())
            trainer.train_step(torch.randn(2,3),0)
            path = trainer.save_checkpoint(0)
            saved = load_torch_checkpoint(path)
            state,source = backbone_state(saved)
            self.assertEqual(source,'evaluation_backbone')
            self.assertEqual(set(state),{'weight','bias'})
            restored = Trainer(config,method=RegressionMethod())
            restored.load_checkpoint(path)
            for a,b in zip(trainer.method.parameters(),restored.method.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,'does not match'):
                Trainer(tiny_config(folder)).load_checkpoint(path)
            with self.assertRaisesRegex(ValueError,'Unsupported checkpoint'):
                method_state({'format_version': 999})

    def test_gram_teacher_ramp_and_ink_queues(self):
        with tempfile.TemporaryDirectory() as folder:
            config = tiny_config(folder)
            config['model'].update(embedding_type='deeper',deeper_embed_stage_channels=[4,8],
                deeper_embed_stage_strides=[2,2],deeper_embed_depth_per_level=[1,1])
            config['object_losses'] = dict(enabled=True,head=dict(hidden_dim=8,out_dim=8,ink_dim=4,fpn_dim=4))
            config['gram'] = dict(enabled=True)
            trainer = Trainer(config)
            trainer.method.object_heads_start_step = 7
            trainer.method.object_loss.ink_pos_queue = torch.randn(3,4)
            trainer.method.object_loss.ink_neg_queue = torch.randn(2,4)
            trainer.method.gram_teacher_backbone.eval()
            path = trainer.save_checkpoint(8)
            restored = Trainer(config)
            restored.load_checkpoint(path)
            self.assertEqual(restored.method.object_heads_start_step,7)
            for name in ('ink_pos_queue','ink_neg_queue'):
                torch.testing.assert_close(getattr(trainer.method.object_loss,name),getattr(restored.method.object_loss,name),rtol=0,atol=0)
            restored.method.train()
            self.assertFalse(restored.method.gram_teacher_backbone.training)
            for a,b in zip(trainer.method.gram_teacher_backbone.parameters(),restored.method.gram_teacher_backbone.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)


class SafeCheckpointLoadTests(unittest.TestCase):
    def test_roundtrips_rng_numeric_numpy_paths_and_namespace(self):
        rng_state = np.random.get_state()
        payload = {
            "tensor": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "numpy_rng": rng_state,
            "array_f32": np.array([1.5, -2.25], dtype=np.float32),
            "array_bool": np.array([True, False], dtype=np.bool_),
            "array_c64": np.array([1.0 + 2.0j], dtype=np.complex64),
            "scalar_f64": np.float64(3.125),
            "scalar_u32": np.uint32(17),
            "scalar_i8": np.int8(-4),
            "dtype_u32": np.dtype("uint32"),
            "posix_path": pathlib.PosixPath("/tmp/example.pt"),
            "pure_posix": pathlib.PurePosixPath("relative/file.pt"),
            "pure_windows": pathlib.PureWindowsPath("C:/scrolls/a.pt"),
            "args": argparse.Namespace(lr=1e-4, tag="run"),
        }
        with tempfile.TemporaryDirectory() as folder:
            zip_path = Path(folder) / "checkpoint.pt"
            legacy_path = Path(folder) / "legacy.pt"
            torch.save(payload, zip_path)
            torch.save(payload, legacy_path, _use_new_zipfile_serialization=False)
            for path in (zip_path, legacy_path):
                with self.subTest(path=path.name):
                    loaded = load_torch_checkpoint(path, map_location="cpu", mmap=True)
                    torch.testing.assert_close(loaded["tensor"], payload["tensor"], rtol=0, atol=0)
                    self.assertEqual(loaded["numpy_rng"][0], rng_state[0])
                    np.testing.assert_array_equal(loaded["numpy_rng"][1], rng_state[1])
                    self.assertEqual(loaded["numpy_rng"][2:], rng_state[2:])
                    np.testing.assert_array_equal(loaded["array_f32"], payload["array_f32"])
                    np.testing.assert_array_equal(loaded["array_bool"], payload["array_bool"])
                    np.testing.assert_array_equal(loaded["array_c64"], payload["array_c64"])
                    self.assertEqual(loaded["scalar_f64"], payload["scalar_f64"])
                    self.assertEqual(loaded["scalar_u32"], payload["scalar_u32"])
                    self.assertEqual(loaded["scalar_i8"], payload["scalar_i8"])
                    self.assertEqual(loaded["dtype_u32"], payload["dtype_u32"])
                    self.assertEqual(loaded["posix_path"], payload["posix_path"])
                    self.assertEqual(loaded["pure_posix"], payload["pure_posix"])
                    self.assertEqual(loaded["pure_windows"], payload["pure_windows"])
                    self.assertEqual(loaded["args"], payload["args"])

    def test_rejects_disallowed_numpy_dtypes(self):
        disallowed = {
            "object_dtype": np.dtype("object"),
            "object_array_none": np.array([None], dtype=object),
            "object_array_obj": np.array([object()], dtype=object),
            "structured_object_dtype": np.dtype([("x", "O")]),
            "string_dtype": np.dtype("U4"),
            "bytes_dtype": np.dtype("S4"),
            "void_dtype": np.dtype("V4"),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, obj in disallowed.items():
                path = Path(folder) / f"{name}.pt"
                torch.save({"bad": obj}, path)
                with self.subTest(case=name), self.assertRaises(pickle.UnpicklingError):
                    load_torch_checkpoint(path)

    def test_rejects_arbitrary_callable_rce(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "pwned"

            class Exploit:
                def __reduce__(self):
                    return (os.system, (f"touch {marker}",))

            for legacy in (False, True):
                path = Path(folder) / f"rce_{legacy}.pt"
                torch.save({"x": Exploit()}, path, _use_new_zipfile_serialization=not legacy)
                with self.subTest(legacy=legacy), self.assertRaises(pickle.UnpicklingError):
                    load_torch_checkpoint(path)
                self.assertFalse(marker.exists())

    def test_rejects_direct_ndarray_construction_opcodes(self):
        # Craft raw protocol-2 pickles attempting NEWOBJ/REDUCE (including via memo)
        # on numpy.ndarray, which must be rejected before unpickler execution.
        cases = {
            "newobj": (
                b"\x80\x02cnumpy\nndarray\n"
                b"K\x01\x85U\x01OU\x0801234567\x87\x81."
            ),
            "reduce": (
                b"\x80\x02cnumpy\nndarray\n"
                b"K\x01\x85U\x01OU\x0801234567\x87R."
            ),
            "memo_newobj": (
                b"\x80\x02cnumpy\nndarray\nq\x00"
                b"h\x00K\x01\x85U\x01OU\x0801234567\x87\x81."
            ),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, payload in cases.items():
                for fmt, writer in (("zip", _write_raw_pickle_zip), ("legacy", _write_raw_pickle_legacy)):
                    path = Path(folder) / f"{name}_{fmt}.pt"
                    writer(path, payload)
                    with self.subTest(case=name, fmt=fmt):
                        with self.assertRaisesRegex(pickle.UnpicklingError, "Direct np.ndarray construction"):
                            load_torch_checkpoint(path)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA RNG state")
class RngRestoreTests(unittest.TestCase):
    def test_restores_checkpoints_saved_with_more_gpus(self):
        saved = torch.cuda.get_rng_state(0)
        extra = [saved] * (torch.cuda.device_count() + 3)
        torch.rand(4, device="cuda")
        Trainer._restore_rng_state({"cuda": extra})
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(0), saved))
