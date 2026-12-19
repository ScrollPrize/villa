"""splice_patches.py: a finished patch-free fit's outputs written again with
the store's patches loaded for the splice only (test_refit_gap_table's
fixture fit, trained with the patches off)."""
import json
import os

import numpy as np
import pytest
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
    # The fit loads no patch; the splice pass reads the store's one in a batch.
    assert 'loaded 0 patches' in log
    assert 'splicing 1 patches' in log and 'patch batch 0: 1 patches' in log
    recorded = json.loads((out / 'splice_inputs.json').read_text())
    assert recorded['selected_patches'] == 1
    from satisfaction_metrics import SPLICING_METRICS_CONFIG
    assert recorded['splicing_thresholds'] == {**SPLICING_METRICS_CONFIG, 'splice_satisfied_quads_only': False}
    meshes = [name for root, dirs, _ in os.walk(out) for name in dirs if '_spliced' in name]
    assert meshes
    after = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))['spiral_and_transform']
    for key, value in before.items():
        assert torch.equal(after[key], value), key


def test_splice_threshold_options_override_the_splicing_profile():
    import splice_patches
    parser = splice_patches.build_parser()
    required = ['--checkpoint', 'c', '--inputs', 'i', '--cache', 'd', '--out-dir', 'o']
    assert splice_patches.splicing_overrides(parser.parse_args(required)) == {}
    args = parser.parse_args(required + ['--splice-radius-tolerance', '0.6', '--splice-quad-fraction', '0.8',
                                         '--splice-distance-tolerance', '18', '--splice-boundary-fraction', '0.85'])
    assert splice_patches.splicing_overrides(args) == {
        'satisfaction_radius_tolerance': 0.6, 'satisfied_patch_quad_fraction': 0.8,
        'satisfaction_distance_tolerance': 18.0, 'boundary_satisfied_patch_quad_fraction': 0.85}
    gated = parser.parse_args(required + ['--splice-satisfied-quads-only'])
    assert splice_patches.splicing_overrides(gated) == {'splice_satisfied_quads_only': True}


def test_a_fit_with_patches_is_refused():
    import splice_patches
    with pytest.raises(ValueError):
        splice_patches.fitted_config({'input_use_verified_patches': True})
    assert splice_patches.fitted_config({'input_use_verified_patches': False})[
        'input_use_verified_patches'] is False


@pytest.mark.parametrize('workers', [1, 2])
def test_patch_batches_are_the_patches_load_fit_inputs_materializes(tmp_path, workers):
    """PatchBatches pins the selection once and materializes it batch by
    batch (in worker processes or not): together the batches are, in order,
    the patches load_fit_inputs materializes for the same configuration."""
    pytest.importorskip('vc_object_store')
    import object_store_inputs as osi
    from object_store_fixture import fit_config, put_patch, write_walk_store
    from vc_object_store import ObjectStore
    path = write_walk_store(tmp_path / 'patches.vcobj')
    config = fit_config(path, input_use_verified_patches=True)
    whole = osi.load_fit_inputs(config).patches
    batches = osi.PatchBatches(config, batch_size=2, workers=workers)
    assert len(batches) == 3 and batches.lines
    # A patch added after the pin is not read.
    with ObjectStore.open(str(path), author='editor') as db:
        put_patch(db, np.full((4, 4, 3), 20.0) + np.arange(4)[:, None, None], (0.25, 0.25),
                  name='late')
    batched = list(batches)
    assert [len(patches) for patches, _ in batched] == [2, 1]
    assert sum(counts['patches'] for _, counts in batched) == 3
    merged = {uuid: patch for patches, _ in batched for uuid, patch in patches.items()}
    assert list(merged) == list(whole)
    for uuid, patch in whole.items():
        assert torch.equal(merged[uuid].zyxs, patch.zyxs)
        assert torch.equal(merged[uuid].valid_quad_mask, patch.valid_quad_mask)
        assert np.array_equal(merged[uuid]._sampling_valid_quad_mask_np,
                              patch._sampling_valid_quad_mask_np)


def test_patch_batches_read_the_configured_position(tmp_path):
    """object_store_input_position pins the batches at an earlier position
    of the store (as it pins a fit's inputs); a patch added since is not
    read."""
    pytest.importorskip('vc_object_store')
    import object_store_inputs as osi
    from object_store_fixture import fit_config, put_patch, write_walk_store
    from vc_object_store import ObjectStore
    path = write_walk_store(tmp_path / 'patches.vcobj')
    with ObjectStore.open(str(path), read_only=True) as db:
        status = db.status()
    position = {'store': str(status['store']), 'generation': str(status['generation']),
                'commit_sequence': int(status['commit_sequence'])}
    with ObjectStore.open(str(path), author='editor') as db:
        put_patch(db, np.full((4, 4, 3), 20.0) + np.arange(4)[:, None, None], (0.25, 0.25),
                  name='late')
    config = fit_config(path, input_use_verified_patches=True)
    assert len(osi.PatchBatches(config, batch_size=10)) == 4
    pinned = osi.PatchBatches(dict(config, object_store_input_position=position), batch_size=10)
    assert len(pinned) == 3
    assert pinned.pins.position.commit_sequence == position['commit_sequence']
    assert sum(len(patches) for patches, _ in pinned) == 3
