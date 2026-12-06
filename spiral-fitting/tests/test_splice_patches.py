"""splice_patches.py: a finished patch-free fit's outputs written again with
the store's patches loaded for the splice only (test_refit_gap_table's
fixture fit, trained with the patches off)."""
import os

import torch

from tests.test_refit_gap_table import _finished_fixture_fit


def test_splice_config_switches_patches_on_for_the_outputs_only():
    import splice_patches
    config = splice_patches.splice_config(
        {'input_use_verified_patches': False, 'fit_volume_uuid': 'v', 'object_store_location': 'a'},
        object_store='b', patch_tags=['t'])
    assert config['input_use_verified_patches'] is True and config['fit_volume_uuid'] is None
    assert config['object_store_location'] == 'b' and config['object_store_patch_tags'] == ['t']
    assert config['object_store_allow_changed_inputs'] is True
    kept = splice_patches.splice_config({'object_store_location': 'a'})
    assert kept['object_store_location'] == 'a' and kept['object_store_patch_tags'] is None


def test_patches_are_spliced_into_a_patch_free_fits_outputs(tmp_path, monkeypatch, capsys):
    import splice_patches
    from checkpoint_io import load_checkpoint_cpu
    from object_store_fixture import VOLUME
    checkpoint, manifest, _ = _finished_fixture_fit(
        tmp_path, monkeypatch, input_use_verified_patches=False, fit_volume_uuid=VOLUME)
    before = load_checkpoint_cpu(checkpoint)['spiral_and_transform']
    capsys.readouterr()
    out = tmp_path / 'spliced'
    assert splice_patches.main(['--checkpoint', checkpoint, '--inputs', manifest,
                                '--cache', str(tmp_path / 'cache'), '--out-dir', str(out)]) == 0
    log = capsys.readouterr().out
    # The fit loaded no patch; the splice pass loads the store's one.
    assert 'loaded 1 patches' in log or 'fitting 1 patches' in log
    meshes = [name for root, dirs, _ in os.walk(out) for name in dirs if '_spliced' in name]
    assert meshes
    after = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))['spiral_and_transform']
    for key, value in before.items():
        assert torch.equal(after[key], value), key
