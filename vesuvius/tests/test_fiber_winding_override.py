import json

import numpy as np
import pytest

from vesuvius.neural_tracing.fiber_trace_3d.fiber_winding_labels import FORMAT, main, winding_distance_override


def crossing_set(path, kind, rows, gaps):
    (path / 'fibers').mkdir(parents=True)
    (path / 'meta.json').write_text(json.dumps(dict(format=FORMAT, kind=kind, order='sign')))
    np.save(path / 'row.npy', np.asarray(rows))
    np.save(path / 'anchor_inner.npy', np.zeros((len(rows), 3), np.float32))
    np.save(path / 'anchor_outer.npy', np.asarray([[gap, 0, 0] for gap in gaps], np.float32))
    return str(path)


def inferred(path, rows, predicted, offset, classes=('0', '1', '2+')):
    predicted = np.asarray(predicted)
    distance = np.where(predicted == len(classes) - 1, np.nan, predicted + offset)
    np.savez(path, row=np.asarray(rows), predicted=predicted, distance=distance, classes=np.asarray(classes))
    return str(path)


def test_classes_become_distances_floors_and_close_contacts(tmp_path):
    perpendicular = crossing_set(tmp_path / 'perpendicular', 'perpendicular', [3, 5, 7], [40, 40, 2])
    parallel = crossing_set(tmp_path / 'parallel', 'parallel', [4, 6], [40, 40])
    pairs = [(perpendicular, inferred(tmp_path / 'a.npz', [3, 5, 7], [1, 2, 2], 0.5)),
             (parallel, inferred(tmp_path / 'b.npz', [4, 6], [0, 2], 0.0))]
    override, report = winding_distance_override(pairs)
    np.testing.assert_array_equal(override['row'], [3, 5, 7, 4, 6])
    np.testing.assert_array_equal(override['distance'], [1.5, np.nan, 0.5, 0.0, np.nan])
    np.testing.assert_array_equal(override['at_least'], [np.nan, 2.5, np.nan, np.nan, 2.0])
    assert not override['farther'].any() and report['perpendicular']['at_least_percent'] == 33.33
    main(['--winding-override', *pairs[0], '--winding-override', *pairs[1], '--out', str(tmp_path / 'override.npz')])
    np.testing.assert_array_equal(np.load(tmp_path / 'override.npz')['at_least'], override['at_least'])


def test_rejects_a_result_of_another_crossing_set_or_without_an_open_class(tmp_path):
    crossings = crossing_set(tmp_path / 'parallel', 'parallel', [4, 6], [40, 40])
    with pytest.raises(ValueError, match='not of this crossing set'):
        winding_distance_override([(crossings, inferred(tmp_path / 'a.npz', [4, 9], [0, 1], 0.0))])
    with pytest.raises(ValueError, match='open last class'):
        winding_distance_override([(crossings, inferred(tmp_path / 'b.npz', [4, 6], [0, 1], 0.0, ('0', '1', '2')))])
