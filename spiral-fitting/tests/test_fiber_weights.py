"""fiber_weights_path: per-fiber weights of the fiber CC loss (read_fiber_weights,
FiberCCLoss.point_weight), for the fit, refit_gap_table.py and pin_gap_table.py."""
import json
import types

import numpy as np
import pytest
import torch

from fiber_solve_inputs import WindingSolveError, read_fiber_weights
from test_fiber_satisfaction import C0, FIBERS, evaluate, synthetic_solve

UNKNOWN = np.full((1, 16), 0xAB, dtype=np.uint8)


def _loss(solve, weights=None):
    from config import Config
    from fiber_cc_loss import FiberCCLoss
    config = Config({'fiber_largest_cc_min_winding': C0}).as_dict()
    extra = {} if weights is None else {'fiber_weights': weights, 'weights_source': 'w.npz'}
    return FiberCCLoss(solve, config, torch.device('cpu'), log=lambda line: None, **extra), config


def _weights(solve, values):
    """(uuid, weight) for the solve's fibers plus one UUID not in it."""
    return (np.concatenate([UNKNOWN, solve.fiber_uuid]),
            np.concatenate([[0.5], np.asarray(values, dtype=np.float64)]))


def _step(loss, config, scale):
    generator = torch.Generator().manual_seed(11)
    value = loss.loss(lambda points: points * scale, torch.tensor(10.0), config,
                      iteration=0, dt_active=False, generator=generator)
    value.backward()
    return value.detach(), scale.grad.clone()


def _scale():
    return torch.tensor(1.0, requires_grad=True)


@pytest.mark.parametrize('value', [1.0, 0.25])
def test_uniform_weights_leave_the_loss_unchanged(value):
    solve = synthetic_solve()
    plain, config = _loss(solve)
    weighted, _ = _loss(solve, _weights(solve, [value] * len(FIBERS)))
    assert plain.point_weight is None
    assert weighted.weights['matched'] == len(FIBERS) and weighted.weights['not_in_run'] == 1
    assert any('1 not in the run' in line for line in weighted.report())
    a, b = _step(plain, config, _scale()), _step(weighted, config, _scale())
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    # Metrics and the satisfaction pass stay unweighted.
    assert plain.metrics(lambda p: p, torch.tensor(10.0), 0) == weighted.metrics(
        lambda p: p, torch.tensor(10.0), 0)
    assert evaluate(plain).summary == evaluate(weighted).summary


def test_a_zero_weight_fiber_does_not_affect_the_loss_or_its_gradient():
    # Fiber C (largest component, target c0) moved: weighted at 0, the loss
    # and its gradient are those of the unmoved solve.
    moved = list(FIBERS)
    moved[2] = (0, False, [(1.0, 0.0), (5.5, 0.1)])
    weights = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    base, config = _loss(synthetic_solve(), _weights(synthetic_solve(), weights))
    other, _ = _loss(synthetic_solve(moved), _weights(synthetic_solve(moved), weights))
    a, b = _step(base, config, _scale()), _step(other, config, _scale())
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    plain, _ = _loss(synthetic_solve(moved))
    assert not torch.equal(_step(plain, config, _scale())[0], b[0])
    assert base.weights['mean_fiber'] == pytest.approx(5 / 6)


def _write(path, uuid, weight):
    np.savez(path, fiber_uuid=uuid, weight=weight)
    return path


def test_the_reader_sorts_and_refuses_bad_files(tmp_path):
    rows = np.arange(48, dtype=np.uint8).reshape(3, 16)[::-1]
    uuid, weight = read_fiber_weights(_write(tmp_path / 'ok.npz', rows, np.array([0, 1, 2.5])))
    assert np.array_equal(uuid, rows[::-1]) and weight.dtype == np.float64
    assert np.array_equal(weight, [2.5, 1, 0])
    for name, ((u, w), match) in {
            'nan': ((rows, np.array([1, np.nan, 1])), 'not finite'),
            'negative': ((rows, np.array([1, -0.1, 1])), 'not finite'),
            'repeated': ((rows[[0, 1, 0]], np.ones(3)), 'repeated'),
            'shape': ((rows[:, :8], np.ones(3)), 'uint8'),
            'length': ((rows, np.ones(2)), 'uint8')}.items():
        with pytest.raises(WindingSolveError, match=match):
            read_fiber_weights(_write(tmp_path / f'{name}.npz', u, w))
    np.savez(tmp_path / 'missing.npz', fiber_uuid=rows)
    with pytest.raises(WindingSolveError, match='needs arrays'):
        read_fiber_weights(tmp_path / 'missing.npz')


def test_the_config_key():
    from config import Config, rebuild_stage
    assert Config().as_dict()['fiber_weights_path'] == ''
    assert Config({'fiber_weights_path': '/x/w.npz'}).as_dict()['fiber_weights_path'] == '/x/w.npz'
    assert rebuild_stage(['fiber_weights_path']) == 'all'


def test_refit_and_pin_take_the_weights(tmp_path, monkeypatch):
    import pin_gap_table
    import refit_gap_table
    from checkpoint_io import load_checkpoint_cpu
    from test_refit_gap_table import _finished_fixture_fit
    checkpoint, manifest, _, full = _finished_fixture_fit(tmp_path, monkeypatch, with_fibers=True)
    path = str(_write(tmp_path / 'w.npz', full.fiber_uuid[:1], np.array([0.0])))
    out = tmp_path / 'refit'
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '3', '--init', 'warm', '--no-export',
        '--overrides', json.dumps({'fiber_weights_path': path})]) == 0
    saved = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))
    assert saved['resolved_config']['fiber_weights_path'] == path
    # The refit's checkpoint carries the key into the next stage's loader.
    args = types.SimpleNamespace(checkpoint=str(out / 'checkpoint_fitted.ckpt'), inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'pin'), run_tag='pin')
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args)
    loss = ctx.fiber_cc_loss
    assert loss.weights['matched'] == 1 and loss.point_weight is not None
    zero = np.flatnonzero([row.tobytes() == full.fiber_uuid[0].tobytes()
                           for row in loss.fiber_uuid])
    assert len(zero) == 1
    start = int(np.cumsum(loss.fiber_point_count)[zero[0]] - loss.fiber_point_count[zero[0]])
    assert float(loss.point_weight[start:start + loss.fiber_point_count[zero[0]]].sum()) == 0
