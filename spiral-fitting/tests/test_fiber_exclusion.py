"""fiber_exclude_uuids_path: winding-solve fibers listed by UUID are dropped
when the solve is read, for the fit, refit_gap_table.py and pin_gap_table.py."""
import json
import types
import uuid

import numpy as np
import pytest

from fiber_solve_inputs import WindingSolveError, read_fiber_uuid_list
from test_refit_gap_table import _finished_fixture_fit

UNKNOWN = '0123456789abcdef0123456789abcdef'


def test_the_list_reads_hex_and_dashed_uuids_and_refuses_a_malformed_line(tmp_path):
    rows = np.arange(32, dtype=np.uint8).reshape(2, 16)
    path = tmp_path / 'list.txt'
    path.write_text(f'# strict\n{rows[1].tobytes().hex()}\n\n'
                    f'{uuid.UUID(bytes=rows[0].tobytes())}  # dashed\n{rows[1].tobytes().hex()}\n')
    listed = read_fiber_uuid_list(path)
    assert listed.dtype == np.uint8 and np.array_equal(listed, rows)
    (tmp_path / 'empty.txt').write_text('# nothing\n')
    assert read_fiber_uuid_list(tmp_path / 'empty.txt').shape == (0, 16)
    (tmp_path / 'broken.txt').write_text('not-a-uuid\n')
    with pytest.raises(WindingSolveError, match='broken.txt:1'):
        read_fiber_uuid_list(tmp_path / 'broken.txt')


def _list(tmp_path, solve, index, *extra):
    path = tmp_path / 'exclude.txt'
    path.write_text('\n'.join([solve.fiber_uuid[index].tobytes().hex(), *extra]) + '\n')
    return str(path)


def test_off_by_default_and_listed_fibers_are_gone_from_the_fit(tmp_path, monkeypatch):
    import pin_gap_table
    from config import Config
    assert Config().as_dict()['fiber_exclude_uuids_path'] == ''
    checkpoint, manifest, _, full = _finished_fixture_fit(tmp_path, monkeypatch, with_fibers=True)
    assert full.exclusion is None and len(full.fiber_uuid) == 2
    largest = int(np.flatnonzero(full.fiber_cc == full.largest_cc)[0])
    exclude = _list(tmp_path, full, largest, UNKNOWN)
    # The fit's own loader (FitContext, as a resumed fit builds it) with the list.
    args = types.SimpleNamespace(checkpoint=checkpoint, inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'again'), run_tag='again')
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args,
                                     config_updates={'fiber_exclude_uuids_path': exclude})
    solve = ctx.fiber_solve
    # The largest component's only fiber is gone; the other is all that is left.
    assert [row.tobytes() for row in solve.fiber_uuid] == [full.fiber_uuid[1 - largest].tobytes()]
    assert set(np.unique(solve.point_fiber)) == {0} and len(solve.cc_component) == 1
    assert solve.exclusion['dropped'] == 1 and solve.exclusion['not_in_run'] == 1
    assert solve.exclusion['window_points'] > 0
    assert any('1 of the run' in line and '1 not in the run' in line
               and str(uuid.UUID(UNKNOWN)) in line for line in solve.report())
    loss = ctx.fiber_cc_loss
    assert len(loss.fiber_point_count) == 1 and int(loss.fiber_point_count.sum()) == len(solve.w)
    assert ctx._fiber_satisfaction('check')['total_fibers'] == 1


def test_refit_and_pin_take_the_list_and_measure_only_the_kept_fibers(tmp_path, monkeypatch):
    import pin_gap_table
    import refit_gap_table
    from checkpoint_io import load_checkpoint_cpu
    checkpoint, manifest, _, full = _finished_fixture_fit(tmp_path, monkeypatch, with_fibers=True)
    exclude = _list(tmp_path, full, 0, UNKNOWN)
    out = tmp_path / 'refit'
    # The checkpoint was fitted to both fibers; the refit reads one.
    assert refit_gap_table.main([
        '--checkpoint', checkpoint, '--inputs', manifest, '--cache', str(tmp_path / 'cache'),
        '--out-dir', str(out), '--steps', '3', '--init', 'warm', '--no-export',
        '--overrides', json.dumps({'fiber_exclude_uuids_path': exclude})]) == 0
    report = json.loads((out / 'refit_report.json').read_text())
    for key in ('satisfaction_reference', 'satisfaction_after'):
        assert report[key]['total_fibers'] == 1
    saved = load_checkpoint_cpu(str(out / 'checkpoint_fitted.ckpt'))
    assert saved['resolved_config']['fiber_exclude_uuids_path'] == exclude
    assert saved['input_manifest']['winding_solve']['fiber_exclusion']['fibers'] == 1
    # The pin's loader takes the list (and resumes the refit's checkpoint with it).
    args = types.SimpleNamespace(checkpoint=checkpoint, inputs=manifest,
                                 cache=str(tmp_path / 'cache'), object_store=None,
                                 out_dir=str(tmp_path / 'pin'), run_tag='pin',
                                 exclude_fibers=exclude)
    ctx = pin_gap_table.load_context(pin_gap_table.build_parser(), args)
    assert len(ctx.fiber_solve.fiber_uuid) == 1
    assert ctx.config['fiber_exclude_uuids_path'] == exclude
    assert ctx.fiber_cc_loss.fiber_point_count.sum() == len(ctx.fiber_solve.w)
    assert pin_gap_table.build_parser().parse_args(
        ['--checkpoint', 'c', '--inputs', 'i', '--cache', 'x', '--out-dir', 'o',
         '--exclude-fibers', exclude]).exclude_fibers == exclude


def test_an_exclusion_change_alone_does_not_block_a_resume():
    from fit_spiral import winding_solve_differs_only_by_exclusion as differs
    base = {'run_uuid': 'r', 'fiber_store_position': {'a': 1}, 'run_store_position': {'b': 2},
            'constraint_cut': {'turns': 4.0, 'components_sha256': 'x'}}
    excluded = {**base, 'constraint_cut': {'turns': 4.0, 'components_sha256': 'y'},
                'fiber_exclusion': {'fibers': 3, 'sha256': 'z'}}
    assert differs(base, excluded) and differs(excluded, base)
    assert not differs(base, base)
    assert not differs(base, {**excluded, 'run_uuid': 'other'})
    assert not differs(base, {**excluded, 'constraint_cut': {'turns': 2.0, 'components_sha256': 'y'}})
