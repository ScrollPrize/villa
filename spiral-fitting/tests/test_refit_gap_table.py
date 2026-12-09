"""refit_gap_table.py: a finished fit's gap table re-fitted alone, on the
object-store fixture (test_fiber_smoke_fit's fit, 12 CPU steps)."""
import json
import math
import types

import numpy as np
import pytest
import torch

from config import Config, FitConfig


def _finished_fixture_fit(tmp_path, monkeypatch, with_fibers=False, vertical_component=1,
                          **extra_config):
    """A 12-step CPU fit with the fiber loss on the object-store fixture
    (test_fiber_smoke_fit's), saved finished, and its input manifest. The
    vertical fiber is in its own component (``vertical_component`` 0: in the
    horizontal one's)."""
    pytest.importorskip('vc_object_store')
    from vc_object_store import ObjectStore
    import object_store_reference as reference
    from object_store_fixture import VOLUME, put_patch, write_winding_solve
    from fit_session import SpiralInputPaths
    from fit_spiral import FitContext
    monkeypatch.setenv('FIT_SPIRAL_DEVICE', 'cpu')
    store = str(tmp_path / 'fit.vcobj')
    patch = reference.PATCHES[0]
    with ObjectStore.create(store, author='ingest', hostname='host') as db:
        put_patch(db, patch['zyxs'], patch['scale'], name=patch['name'])
    umbilicus = str(tmp_path / 'umbilicus.json')
    reference.write_umbilicus(umbilicus)

    def sheet(winding, theta0, theta1, z0, z1, count=40):
        return np.array([reference.spiral_zyx(theta, winding, z) for theta, z in zip(
            np.linspace(theta0, theta1, count), np.linspace(z0, z1, count))])[:, ::-1].copy()

    spec = reference.scroll_spec()
    solve = write_winding_solve(
        tmp_path, [(sheet(8, 0.4, 5.0, 8, 56), 0, 0, 0),
                   (sheet(9, 0.2, 1.4, 10, 50), 0, vertical_component, 1)],
        handedness=1 if spec.spiral_outward_sense == 'CW' else -1)
    steps = 12
    config = {**reference.fit_config(), 'object_store_location': store,
              'optimizer_num_training_steps': steps, 'model_flow_bounds_radius': 256,
              'loss_start_fiber_dt': 6, 'fiber_dt_target_update_interval': 5,
              'sample_count_fiber_ccs': 8, 'sample_count_points_per_fiber_cc': 8,
              'fiber_constraint_cut_turns': None, **extra_config}
    fit = FitContext(
        FitConfig(config), scroll=spec,
        paths=SpiralInputPaths(volume_uuid=VOLUME, umbilicus=umbilicus,
                               winding_solve_fibers=solve['fibers'],
                               winding_solve_run_store=solve['run_store'],
                               winding_solve_run_uuid=solve['run_uuid']),
        cache_dir=str(tmp_path / 'cache'), out_base_dir=str(tmp_path / 'out'))
    fit.load_host_inputs()
    fit.prepare_output()
    fit.build_device_state()
    for iteration in range(steps):
        fit.step(iteration)
    checkpoint = fit._save_model('fitted', steps)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps({
        'schema_version': 1, 'volume_uuid': VOLUME,
        'scroll': {'name': spec.name, 'voxel_size_um': spec.voxel_size_um,
                   'spiral_outward_sense': spec.spiral_outward_sense,
                   'base_shape_zyx': list(spec.base_shape_zyx)},
        'umbilicus': {'path': umbilicus},
        'winding_solve': {'fibers': solve['fibers'], 'run_store': solve['run_store'],
                          'run_uuid': solve['run_uuid']}}))
    source = fit.spiral_and_transform.gap_expander_params.combined_logits().detach().clone()
    if with_fibers:
        return checkpoint, str(manifest), source, fit.fiber_solve
    return checkpoint, str(manifest), source


def test_refit_harness_trains_only_the_gap_table_and_writes_a_single_scale_fit(
        tmp_path, monkeypatch):
    import refit_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, source = _finished_fixture_fit(tmp_path, monkeypatch)
    before = load_checkpoint_cpu(checkpoint)['spiral_and_transform']
    out = tmp_path / 'refit'
    overrides = {'model_gap_expander_coarse_logit_resolution': 48,
                 'loss_weight_gap_fine_residual': 10.0, 'loss_gap_fine_residual_norm': 'l1',
                 'loss_weight_gap_surface_smoothness': 1.0,
                 'loss_gap_surface_smoothness_order': 1,
                 'sample_count_gap_surface_smoothness_points': 500}
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '6', '--init', 'warm', '--lr', '1e-4',
        '--overrides', json.dumps(overrides), '--no-export', '--log-every', '2']) == 0
    report = json.loads((out / 'refit_report.json').read_text())
    assert report['warm_start_max_logit_error'] < 1e-5
    assert report['training']['steps'] == 6
    assert all(math.isfinite(row['loss']) for row in report['training']['history'])
    assert 'gap_fine_residual' in report['training']['history'][-1]
    saved = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))
    state = saved['spiral_and_transform']
    # Collapsed into a plain single-scale table; nothing else moved.
    assert 'gap_expander_params.coarse_logits' not in state
    assert saved['resolved_config']['model_gap_expander_coarse_logit_resolution'] == 0
    assert saved['resolved_config']['loss_weight_gap_fine_residual'] == 10.0
    assert saved['annotations']['gap_refit']['gap_lattice'][
        'model_gap_expander_coarse_logit_resolution'] == 48
    for key, value in before.items():
        if key != 'gap_expander_params.logits':
            assert torch.equal(state[key], value), key
    assert not torch.equal(state['gap_expander_params.logits'], source)
    # The usual tools take it: it is a finished fit of its own configuration.
    import pin_gap_table
    args = types.SimpleNamespace(checkpoint=str(out / 'checkpoint_fitted.ckpt'), inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'again'), run_tag='again')
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args)
    torch.testing.assert_close(ctx.spiral_and_transform.gap_expander_params.logits,
                               state['gap_expander_params.logits'], rtol=0, atol=0)


def test_refit_harness_refuses_frozen_model_keys(tmp_path):
    import refit_gap_table
    with pytest.raises(SystemExit, match='frozen model'):
        refit_gap_table.check_overrides(Config().as_dict(), {'model_flow_voxel_resolution': 16})
    with pytest.raises(SystemExit, match='unknown'):
        refit_gap_table.check_overrides(Config().as_dict(), {'no_such_key': 1})
    with pytest.raises(SystemExit, match='invalid'):
        refit_gap_table.check_overrides(Config().as_dict(),
                                        {'model_gap_expander_coarse_logit_resolution': 30})


def test_refit_harness_cold_single_scale_writes_the_final_outputs(tmp_path, monkeypatch):
    import refit_gap_table
    checkpoint, manifest, _ = _finished_fixture_fit(tmp_path, monkeypatch)
    out = tmp_path / 'refit'
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '3', '--init', 'cold']) == 0
    report = json.loads((out / 'refit_report.json').read_text())
    assert report['satisfaction_after'] is not None
    assert (out / 'checkpoint_fitted.ckpt').is_file()
    assert (out / 'satisfaction_metrics_fitted.json').is_file()
    assert any((out / 'meshes').iterdir())


def test_pin_load_context_collapses_a_multi_scale_checkpoint(tmp_path, monkeypatch):
    # An interactive session saves both levels; the pinning tools read one table.
    import pin_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, combined = _finished_fixture_fit(
        tmp_path, monkeypatch, model_gap_expander_coarse_logit_resolution=48)
    assert 'gap_expander_params.coarse_logits' in load_checkpoint_cpu(checkpoint)['spiral_and_transform']
    args = types.SimpleNamespace(checkpoint=checkpoint, inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'pin'), run_tag='pin')
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args)
    params = ctx.spiral_and_transform.gap_expander_params
    assert params.coarse_logits is None
    assert ctx.config['model_gap_expander_coarse_logit_resolution'] == 0
    assert torch.equal(params.logits.detach(), combined)
    assert float(combined.abs().max()) > 0


def test_refit_harness_train_all_continues_the_whole_model_with_the_slice_penalty(tmp_path, monkeypatch):
    import refit_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, _ = _finished_fixture_fit(tmp_path, monkeypatch)
    before = load_checkpoint_cpu(checkpoint)['spiral_and_transform']
    out = tmp_path / 'all'
    overrides = {'loss_weight_gap_surface_smoothness': 1.0,
                 'loss_gap_surface_smoothness_space': 'slice',
                 'sample_count_gap_surface_smoothness_points': 200}
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '4', '--init', 'warm', '--train', 'all', '--lr', '1e-3',
        '--overrides', json.dumps(overrides), '--no-export', '--log-every', '1']) == 0
    report = json.loads((out / 'refit_report.json').read_text())
    assert 'gap_surface_smoothness' in report['training']['history'][-1]
    after = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))['spiral_and_transform']
    assert not torch.equal(after['gap_expander_params.logits'], before['gap_expander_params.logits'])
    assert any(not torch.equal(after[k], before[k]) for k in after if k.startswith('flow_field'))
    with pytest.raises(SystemExit):
        refit_gap_table.main(['--checkpoint', checkpoint, '--inputs', manifest, '--cache', 'c',
                              '--out-dir', str(tmp_path / 'x'), '--steps', '1', '--train', 'all'])


def test_refit_harness_train_flow_freezes_the_gap_table(tmp_path, monkeypatch):
    import refit_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, _ = _finished_fixture_fit(tmp_path, monkeypatch)
    before = load_checkpoint_cpu(checkpoint)['spiral_and_transform']
    out = tmp_path / 'flow'
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '5', '--init', 'warm', '--train', 'flow',
        '--no-export', '--metric-points', '2000', '--log-every', '1']) == 0
    after = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))['spiral_and_transform']
    assert torch.equal(after['gap_expander_params.logits'], before['gap_expander_params.logits'])
    assert any(not torch.equal(after[k], before[k]) for k in after if k.startswith('flow_field'))
    report = json.loads((out / 'refit_report.json').read_text())
    # Without --lr a continuation runs at the rate the fit ended at, held.
    resolved = load_checkpoint_cpu(checkpoint)['resolved_config']
    assert report['lr'] == {'initial': refit_gap_table.ended_lr(resolved, 12),
                            'final_factor': 1.0, 'initial_source': 'fit_end'}
    assert report['gap_expander_optimizer_state_on_load'] is True
    for label in ('measured_before', 'measured_after'):
        measured = report[label]
        assert math.isfinite(measured['sym_dirichlet'])
        assert measured['dense_normals'] is None  # the fixture fit has no normals loss
        assert 'median_voxels' in measured['fiber_voxels']['All']


def test_ended_lr_follows_the_fit_schedule():
    from fit_spiral import get_exponential_lr_at_step
    from refit_gap_table import ended_lr
    config = Config({'optimizer_learning_rate': 0.01, 'optimizer_lr_final_factor': 0.25,
                     'optimizer_num_training_steps': 100, 'optimizer_exp_lr_schedule': True}).as_dict()
    assert ended_lr(config, 100) == get_exponential_lr_at_step(0.01, 0.25, 100, 100)
    assert ended_lr(config, 100) == pytest.approx(0.0025)
    assert ended_lr(config, 50) == pytest.approx(0.005)
    config['optimizer_exp_lr_schedule'] = False
    assert ended_lr(config, 100) == 0.01


def test_metric_sample_counts_are_exact_and_a_stand_in_normals_value_is_none(monkeypatch):
    import losses
    import pin_gap_table
    from refit_gap_table import dense_normals_value
    assert pin_gap_table.chunk_sizes(2000) == [2000]
    assert pin_gap_table.chunk_sizes(400_000) == [50_000] * 8
    assert pin_gap_table.chunk_sizes(120_000) == [50_000, 50_000, 20_000]
    assert pin_gap_table.chunk_sizes(0) == [1]
    seen = []

    def fake(transform, dr, volume, outer, num_points, **kwargs):
        seen.append(num_points)
        yield 'dense_normals', torch.tensor(float(num_points))
    monkeypatch.setattr(losses, 'iter_lasagna_losses', fake)
    ctx = types.SimpleNamespace(
        dense_normals_enabled=True, config={'loss_weight_dense_normals': 1.0},
        lasagna_volume=object(), shell_outer_winding_idx=5, device=torch.device('cpu'),
        z_begin=0, z_end=10)
    # Size-weighted: (50000^2 + 50000^2 + 20000^2) / 120000.
    assert dense_normals_value(ctx, None, torch.tensor(1.0), 120_000) == pytest.approx(
        (2 * 50_000 ** 2 + 20_000 ** 2) / 120_000)
    assert seen == [50_000, 50_000, 20_000]
    # Where iter_lasagna_losses would yield its stand-in 0: None.
    ctx.shell_outer_winding_idx = None
    assert dense_normals_value(ctx, None, torch.tensor(1.0), 2000) is None
    ctx.shell_outer_winding_idx, ctx.lasagna_volume = 5, None
    assert dense_normals_value(ctx, None, torch.tensor(1.0), 2000) is None


def test_collect_points_chunked_on_the_cpu_equals_one_chunk_on_the_model_device(
        tmp_path, monkeypatch):
    """collect_points evaluates per point: chunks of any size, gathered on
    another device, give the same arrays (V points with an offset included),
    and pin_fields=False gathers the same distance fields alone."""
    import pin_gap_table
    from refit_gap_table import fiber_voxel_distances
    checkpoint, manifest, _ = _finished_fixture_fit(tmp_path, monkeypatch)
    args = types.SimpleNamespace(checkpoint=checkpoint, inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'again'), run_tag='again')
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args)
    loss = ctx.fiber_cc_loss
    # Every other point vertical, with an offset, so the V pin radii are exercised.
    loss.vertical = torch.arange(loss.vertical.numel(), device=loss.vertical.device) % 2 == 1
    pin_gap_table.apply_v_offset(ctx, 4.0)
    whole = pin_gap_table.collect_points(ctx, chunk=10**9)
    assert whole['index'].numel() > 20 and bool(whole['vertical'].any())
    assert not torch.equal(whole['r_pin'][whole['vertical']], whole['r'][whole['vertical']])
    # Chunks of 16: CPU kernels round a vector's scalar tail differently from
    # its vectorised body (sin, atan2, ...), so here each chunk keeps the
    # whole run's vector alignment; on CUDA every element is computed alike.
    chunked = pin_gap_table.collect_points(ctx, out_device='cpu', chunk=16)
    lean = pin_gap_table.collect_points(ctx, out_device='cpu', pin_fields=False, chunk=16)
    assert set(chunked) == set(whole)
    for key, value in whole.items():
        if isinstance(value, torch.Tensor):
            assert chunked[key].device.type == 'cpu'
            assert torch.equal(chunked[key], value.cpu()), key
        else:
            assert chunked[key] == value, key
    assert set(lean) == {'index', 's', 'ok', 'fiber', 'vertical', 'stretch', 'offset',
                         'scroll_z', 'split_check'}
    for key in ('index', 's', 'ok', 'fiber', 'vertical', 'stretch', 'scroll_z'):
        assert torch.equal(lean[key], whole[key].cpu()), key
    # The refit's fiber distances (CPU, lean) are those of the whole arrays.
    tolerances = (1.0, 2.0)
    dr = float(ctx.spiral_and_transform.get_dr_per_winding().detach())
    distance = pin_gap_table.normal_distance_fit_voxels(whole['s'], loss.c0, dr, whole['stretch'])
    vertical = whole['vertical']
    expected = {name: pin_gap_table.voxel_metrics(distance, whole['ok'], whole['fiber'], mask,
                                                  tolerances)
                for name, mask in (('All', torch.ones_like(vertical)), ('H', ~vertical),
                                   ('V', vertical))}
    assert fiber_voxel_distances(ctx, tolerances) == expected


@pytest.mark.parametrize('extra', [
    ['--attribution', '--holdout-fraction', '0.5'],
    ['--v-barrier', '1.0', '--reject-mode', 'local'],
])
def test_pin_runs_end_to_end_with_its_points_on_the_cpu(tmp_path, monkeypatch, extra):
    """pin_gap_table.main on a finished fit (the reference options): the
    per-point arrays on the CPU, the dense volumes released, the report and
    checkpoint written."""
    import pin_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, source = _finished_fixture_fit(tmp_path, monkeypatch,
                                                         vertical_component=0)
    out = tmp_path / 'pin'
    assert pin_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--no-export', '--pin-families', 'H', '--v-offset', '4.0',
        '--fill-mode', 'holes', '--refine-iterations', '3', '--write-mode', 'direct',
        '--direct-steps', '5', '--direct-smoothing', '0.1', '--dirichlet-points', '2000',
        '--core-sheets', '0', '200', '--reject-turns', 'inf',
        *extra]) == 0
    report = json.loads((out / 'pinning_report.json').read_text())
    assert report['pins']['used_h'] > 0
    assert report['table']['logits_changed'] > 0
    assert report['table']['target']['row_blocks'] == 1
    assert 'after' in report['fiber_metrics_voxels']['all sheets H']
    assert ('attribution' in report) == ('--attribution' in extra)
    assert report['fiber_metrics_voxels']['all sheets V']['after']['points'] > 0
    if '--v-barrier' in extra:
        assert report['pins']['barrier_v'] > 0
    saved = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))
    assert not torch.equal(saved['spiral_and_transform']['gap_expander_params.logits'],
                           source.cpu())
    assert report['saved_checkpoint_preflight']['accepted']
