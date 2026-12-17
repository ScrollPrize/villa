import json

import numpy as np

from vesuvius.neural_tracing.fiber_trace_3d.fiber_scaffold_eval import evaluate
from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_geometry import read_scaffold_reference


def _row(scaffold, volume, kind, target):
    return [scaffold, volume, kind, target, 1., 0., 1., 0., 0., 0., 0.]


def _reference(tmp_path):
    """Piece 0: scaffold fibers 0-2 at windings 10-12. Piece 1: fibers 3-4, numbered 0-1 on their own but
    really at 60-61. Volume fiber v sits one winding outside scaffold fiber v."""
    scaffold = [f's{i}' for i in range(5)]
    json.dump(dict(ids=scaffold, selected_winding=[10, 11, 12, 0, 1], component=[0] * 5), open(tmp_path / 'windings.json', 'w'))
    json.dump(dict(ids=scaffold, component=[7, 7, 7, 9, 9]), open(tmp_path / 'pieces.json', 'w'))
    rows = []
    for s in range(5):
        rows += [_row(s, s, 1, 1), _row(s, s, 4, 1), _row(s, s, 5, 1)]
    rows.append(_row(0, 0, 4, 2))  # states the volume fiber two windings out: unmet
    np.asarray(rows, np.float64).tofile(tmp_path / 'cross.bin')
    json.dump(dict(scaffold=scaffold, volume=[f'v{i}' for i in range(5)]), open(tmp_path / 'cross.bin.json', 'w'))
    return dict(constraints=str(tmp_path / 'cross.bin'), windings=str(tmp_path / 'windings.json'), pieces=str(tmp_path / 'pieces.json'))


def test_every_piece_is_scored_at_its_own_offset_however_far_its_numbering_is(tmp_path):
    reference = read_scaffold_reference(_reference(tmp_path))
    truth = np.array([11, 12, 13, 61, 62]) + 7  # the solve numbers everything 7 windings further out
    report = evaluate(reference, truth, np.ones(5, bool), bands=[(10, 12), (60, 61)])
    assert report['piece_offsets'] == {0: 0, 1: 60}
    assert report['total']['sign_met'] == 10 and report['total']['sign_constraints'] == 11
    assert report['total']['step_exact_percent'] == 100.
    assert report['bands']['10-12']['sign_constraints'] == 7 and report['bands']['60-61']['sign_met_percent'] == 100.


def test_a_rigid_scaffold_is_one_piece(tmp_path):
    settings = _reference(tmp_path); settings.pop('pieces')
    reference = read_scaffold_reference(settings)
    truth = np.array([11, 12, 13, 61, 62])
    report = evaluate(reference, truth, np.ones(5, bool), bands=[(0, 100)])
    assert report['piece_offsets'] == {0: 0}
    assert report['total']['sign_met'] < 10  # fibers 3-4 numbered 60 windings off stay unmet


def test_fibers_outside_the_largest_component_are_not_scored(tmp_path):
    reference = read_scaffold_reference(_reference(tmp_path))
    placed = np.array([True, True, True, False, True])
    report = evaluate(reference, np.array([11, 12, 13, 61, 62]), placed, bands=[(0, 100)])
    assert report['total']['sign_constraints'] == 9
