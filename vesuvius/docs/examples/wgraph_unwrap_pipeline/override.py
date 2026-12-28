"""override.py LISTINGS INFERENCE OUT: the winding solve's distance_override from the five-class classifier.

LISTINGS holds the perpendicular/ and parallel/ crossing listings (fiber_winding_labels --order sign), INFERENCE the
classifier outputs perpendicular.npz and parallel.npz (dinovol_2.winding.infer_crossings). Classes 0-3 become
distances in the graph's convention (perpendicular d + 0.5 turns, parallel d). Class 4 ("4 or more") gives no
distance but an at_least bound (4.5 / 4), used with the stage's at_least_bounds. Crossings whose anchors are closer
than 5 voxels are direct / same (0.5 / 0). farther is written as all false: without it the stage would read class 2
as the three-class heads' "farther"."""
import json
import sys

import numpy as np

listings, inference, out = sys.argv[1:4]
rows, distances, bounds, report = [], [], [], {}
for kind, floor, direct in (('perpendicular', 4.5, 0.5), ('parallel', 4.0, 0.0)):
    result = np.load(f'{inference}/{kind}.npz')
    row, distance, predicted = result['row'], result['distance'].copy(), result['predicted']
    inner = np.load(f'{listings}/{kind}/anchor_inner.npy', mmap_mode='r')
    outer = np.load(f'{listings}/{kind}/anchor_outer.npy', mmap_mode='r')
    assert np.array_equal(row, np.load(f'{listings}/{kind}/row.npy'))
    close = np.linalg.norm(np.asarray(outer, np.float64) - np.asarray(inner, np.float64), axis=1) < 5.0
    unbounded = (predicted == 4) & ~close
    distance[close] = direct
    assert np.isnan(distance[unbounded]).all() and np.isfinite(distance[~unbounded]).all()
    rows.append(row)
    distances.append(distance)
    bounds.append(np.where(unbounded, floor, np.nan))
    report[kind] = dict(rows=int(len(row)), close_percent=round(100 * close.mean(), 3),
                        at_least_percent=round(100 * unbounded.mean(), 2),
                        class_percent={c: round(100 * (predicted == c).mean(), 2) for c in range(5)})
row = np.concatenate(rows)
assert len(np.unique(row)) == len(row)
np.savez(out, row=row, distance=np.concatenate(distances), farther=np.zeros(len(row), bool),
         at_least=np.concatenate(bounds))
print(json.dumps(report, indent=1))
