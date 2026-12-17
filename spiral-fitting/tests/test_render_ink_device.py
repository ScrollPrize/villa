"""Which --device render_ink hands the lasagna full-scroll flatten."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from click.testing import CliRunner


SPIRAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPIRAL_DIR))

import render_ink


def _no_device_override():
    env = {k: v for k, v in os.environ.items() if k != 'FIT_SPIRAL_DEVICE'}
    return patch.dict(os.environ, env, clear=True)


def _accelerators(cuda, mps):
    return (
        patch.object(torch.cuda, 'is_available', return_value=cuda),
        patch.object(torch.backends.mps, 'is_available', return_value=mps),
    )


class ResolveLasagnaDeviceTests(unittest.TestCase):
    def _resolve(self, *, cuda, mps, requested=''):
        with _no_device_override():
            c, m = _accelerators(cuda, mps)
            with c, m:
                return render_ink.resolve_lasagna_device(requested)

    def test_default_prefers_cuda(self):
        self.assertEqual(self._resolve(cuda=True, mps=True), 'cuda')

    def test_default_uses_the_apple_gpu_without_cuda(self):
        self.assertEqual(self._resolve(cuda=False, mps=True), 'mps')

    def test_default_falls_back_to_the_cpu(self):
        self.assertEqual(self._resolve(cuda=False, mps=False), 'cpu')

    def test_explicit_device_passes_through_unchanged(self):
        for requested in ('cuda', 'cuda:1', 'mps', 'cpu'):
            self.assertEqual(self._resolve(cuda=False, mps=False, requested=requested), requested)

    def test_fit_spiral_device_overrides_the_default(self):
        c, m = _accelerators(True, True)
        with patch.dict(os.environ, {'FIT_SPIRAL_DEVICE': 'cpu'}), c, m:
            self.assertEqual(render_ink.resolve_lasagna_device(''), 'cpu')


class FullScrollFlattenDeviceTests(unittest.TestCase):
    """The device main() passes to lasagna_flatten, and on to fit.py's argv."""

    def _flatten_device(self, extra_args=(), *, cuda, mps):
        seen = []

        def fake_flatten(_concat, _flat, _dir, _cfg, _fit, device):
            seen.append(device)
            raise subprocess.CalledProcessError(1, ['lasagna'])

        with CliRunner().isolated_filesystem(), _no_device_override():
            mesh = Path('meshes') / 'w001_spliced'
            mesh.mkdir(parents=True)
            (mesh / 'meta.json').write_text(json.dumps({'format': 'tifxyz'}))
            c, m = _accelerators(cuda, mps)
            with c, m, \
                 patch.object(render_ink, 'read_step_and_voxel', return_value=(1, 1.0)), \
                 patch.object(render_ink, 'build_full_concat',
                              return_value=('w001-001', 'meshes/concat/w001-001', 10)), \
                 patch.object(render_ink, 'lasagna_flatten', side_effect=fake_flatten):
                result = CliRunner().invoke(
                    render_ink.main, ['meshes', '--volume', 'ink.zarr', *extra_args])
        self.assertEqual(len(seen), 1, result.output)
        return seen[0], result

    def test_mac_without_cuda_flattens_on_the_apple_gpu(self):
        device, result = self._flatten_device(cuda=False, mps=True)
        self.assertEqual(device, 'mps')
        self.assertIn('device mps', result.output)

    def test_machine_without_accelerators_flattens_on_the_cpu(self):
        device, _ = self._flatten_device(cuda=False, mps=False)
        self.assertEqual(device, 'cpu')

    def test_cuda_machine_still_flattens_on_cuda(self):
        device, _ = self._flatten_device(cuda=True, mps=False)
        self.assertEqual(device, 'cuda')

    def test_explicit_lasagna_device_is_kept(self):
        device, _ = self._flatten_device(['--lasagna-device', 'cuda:1'], cuda=False, mps=True)
        self.assertEqual(device, 'cuda:1')

    def test_lasagna_flatten_passes_the_device_to_fit(self):
        calls = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            raise subprocess.CalledProcessError(1, cmd)

        with CliRunner().isolated_filesystem():
            Path('concat').mkdir()
            with patch.object(render_ink.subprocess, 'run', side_effect=fake_run):
                with self.assertRaises(subprocess.CalledProcessError):
                    render_ink.lasagna_flatten(
                        'concat', 'flat', '.', 'cfg.json', 'fit.py', 'mps')
        cmd = calls[0]
        self.assertEqual(cmd[cmd.index('--device') + 1], 'mps')


if __name__ == '__main__':
    unittest.main()
