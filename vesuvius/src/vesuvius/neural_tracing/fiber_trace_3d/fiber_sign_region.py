"""Sign stage options on crossing geometry (native: vc_object_store FiberSignRegion.hpp).

- ``region`` [x0, y0, z0, x1, y1, z1] (volume voxels): only the crossings whose midpoint lies in the box and the
  fibres they join. A crossing's two points are its fibres' extraction strip samples at its arcs.
- ``folds`` {path, dilate}: each crossing's weight times 1 - p, p the largest fold probability (a uint8 array on a
  grid of ``cell`` voxels, default 32; p = v / 255) along the segment between its two points, the array
  max-dilated by ``dilate`` cells first. Needs ``region``.
- ``consensus_output`` (prefix; needs ``region``): the solved signs' local consensus per cell of ``consensus_cell``
  voxels (default 128), contradiction above ``consensus_contradiction`` (0.2), cells with at least
  ``consensus_min_crossings`` (3) crossings: <prefix>_cells.tsv and <prefix>_arrows.obj.
"""
import json
import time

import numpy as np


def region_box(config):
    box = config.get('region')
    if box is None:
        if config.get('folds') or config.get('consensus_output'):
            raise ValueError('folds and consensus_output need region')
        return None
    box = [float(v) for v in box]
    if len(box) != 6 or not all(box[a] < box[a + 3] for a in range(3)):
        raise ValueError('region must be [x0, y0, z0, x1, y1, z1] with x0 < x1, y0 < y1, z0 < z1')
    return box


def select_region(config, base, graph, keep, box):
    """The sign-eligible crossings (perpendicular, both normals valid, both fibres enabled) whose midpoint lies in
    the box: (fibre mask, crossing mask, the selected crossings' points [M, 2, 3])."""
    from vc_object_store import CollectionReader
    started = time.monotonic()
    keep = np.asarray(keep) > .5
    i, j = np.asarray(graph.i), np.asarray(graph.j)
    eligible = np.flatnonzero(~np.asarray(graph.parallel) & np.asarray(graph.valid_a) & np.asarray(graph.valid_b) & keep[i] & keep[j])
    with CollectionReader(str(base)) as store:
        points = store.crossing_strip_points(np.ascontiguousarray(graph.uuid_bytes, dtype=np.uint8),
                                             np.ascontiguousarray(np.stack([i[eligible], j[eligible]], 1), dtype=np.int64),
                                             np.ascontiguousarray(np.stack([np.asarray(graph.arc_a)[eligible],
                                                                            np.asarray(graph.arc_b)[eligible]], 1), dtype=np.float64),
                                             box, int(config.get('workers', 32)))
    mid = points.mean(axis=1)
    inside = np.isfinite(mid).all(1) & np.all((mid >= box[:3]) & (mid < box[3:]), axis=1)
    events = np.zeros(len(graph.event_ids), bool); events[eligible[inside]] = True
    fibers = np.zeros(len(graph.ids), bool); fibers[i[events]] = True; fibers[j[events]] = True
    print(json.dumps(dict(stage='sign_region', region=box, eligible_crossings=int(len(eligible)),
                          region_crossings=int(events.sum()), region_crossings_percent=float(100 * inside.mean()) if len(eligible) else 0.,
                          fibers=int(fibers.sum()), seconds=time.monotonic() - started)), flush=True)
    return fibers, events, np.ascontiguousarray(points[inside])


def fold_scale(config, box, points):
    """Per crossing 1 - p (see the module doc), and a summary."""
    from vc_object_store import crossing_grid_max
    from vc_reader.reader import open_zarr
    folds = config['folds']; dilate = int(folds.get('dilate', 0)); cell = float(folds.get('cell', 32.))
    started = time.monotonic()
    array = open_zarr(folds['path'])
    shape = np.asarray(array.shape[-3:], np.int64)
    margin = dilate + 1
    lo = np.maximum(0, np.floor(np.array(box[2::-1]) / cell).astype(np.int64) - margin)  # zyx cells
    hi = np.minimum(shape, np.ceil(np.array(box[:2:-1]) / cell).astype(np.int64) + margin)
    grid = np.ascontiguousarray(np.asarray(array.read_regions([(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo))])[0]),
                                dtype=np.uint8)
    p = crossing_grid_max(grid, tuple(float(v) * cell for v in lo[::-1]), cell, points, dilate,
                          int(config.get('workers', 32))).astype(np.float64) / 255.
    report = dict(path=folds['path'], dilate_cells=dilate, cell_voxels=cell,
                  crossings_with_fold_p_ge_half_percent=float(100 * np.mean(p >= .5)) if len(p) else 0.,
                  mean_scale=float(np.mean(1 - p)) if len(p) else 1., seconds=time.monotonic() - started)
    print(json.dumps(dict(stage='sign_folds', **report)), flush=True)
    return 1 - p, report


def write_consensus(config, graph, data, points, saved):
    """The consensus files of the solved signs over the crossings the solve used (``data``, ordered as the
    graph's selected crossings, ``points`` in that order)."""
    from vc_object_store import write_sign_consensus
    position = np.searchsorted(np.asarray(graph.event_ids), data['event_ids'])
    if not np.array_equal(np.asarray(graph.event_ids)[position], data['event_ids']):
        raise ValueError('Solved crossings are not the region graph\'s')
    sign = np.asarray(saved['normal_sign'], np.float64)
    i, j = np.asarray(graph.i)[position], np.asarray(graph.j)[position]
    normals = np.stack([sign[i, None] * np.asarray(graph.normal_a)[position],
                        sign[j, None] * np.asarray(graph.normal_b)[position]], 1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True).clip(1e-12)
    scale = np.asarray(data.get('scale', np.ones(len(position))), np.float64)
    return dict(write_sign_consensus(str(config['consensus_output']), np.ascontiguousarray(points[position]),
                                     np.ascontiguousarray(normals), np.ascontiguousarray(saved['event_weight'], dtype=np.float64),
                                     np.ascontiguousarray(scale), float(config.get('consensus_cell', 128.)),
                                     float(config.get('consensus_contradiction', .2)),
                                     int(config.get('consensus_min_crossings', 3))))
