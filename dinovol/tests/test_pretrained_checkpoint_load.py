import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dinovol_2.methods.dino import DinoMethod


class _RunsOnLoad:
    def __reduce__(self):
        return (os.getcwd, ())


class _BuildsObjectArray:
    def __reduce__(self):
        return (np.ndarray, ((1,), 'O', b'01234567'))


class PretrainedCheckpointLoadTest(unittest.TestCase):
    def test_loads_weights_next_to_numpy_rng_state(self):
        from dinovol_2.training.checkpoint import load_pretrained_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            rng = np.random.get_state()
            torch.save({'teacher': {'w': torch.ones(2)}, 'rng': rng}, path)

            checkpoint = load_pretrained_checkpoint(path)

        self.assertTrue(torch.equal(checkpoint['teacher']['w'], torch.ones(2)))
        np.testing.assert_array_equal(checkpoint['rng'][1], rng[1])

    def test_does_not_run_pickled_code_or_build_arrays_from_bytes(self):
        for payload in (_RunsOnLoad(), _BuildsObjectArray()):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'checkpoint.pt'
                torch.save({'extra': payload}, path)

                method = SimpleNamespace(gram_teacher_backbone=object(), name='dino')
                with self.assertRaises(pickle.UnpicklingError):
                    DinoMethod._load_gram_teacher_from_checkpoint(method, path)


if __name__ == '__main__':
    unittest.main()
