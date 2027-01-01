"""Region graphs and per-crossing geometry, shared by the sign and winding stages and the crossing eval
(native: vc_object_store FiberGraphRegion.hpp).

- ``region`` [x0, y0, z0, x1, y1, z1] (volume voxels): the graph of the crossings whose midpoint lies in the box
  and the fibers they join. The read is filtered natively (``strip_fibers_in_box``: the fibers with extraction
  strip samples near the box; only constraints between two of them are decoded and ordered); a crossing's two
  points are its fibers' strip samples at its arcs (the graph stores arcs only).
- ``folds`` {path, dilate, cell} (sign stage, whole graph or ``region``): each crossing's weight times 1 - p, p the largest
  fold probability (a uint8 array on a grid of ``cell`` voxels, default 32; p = v / 255) along the segment between
  its two points, the array max-dilated by ``dilate`` cells first (default 1).
- ``consensus_output`` (sign stage, prefix, whole graph or ``region``): the solved signs' local consensus per cell of
  ``consensus_cell`` voxels (default 128), contradiction above ``consensus_contradiction`` (0.2), cells with at least
  ``consensus_min_crossings`` (3) crossings: <prefix>_cells.tsv and <prefix>_arrows.obj.
"""
import json
import time

import numpy as np


def region_box(config):
    box = config.get('region')
    if box is None:
        return None
    box = [float(v) for v in box]
    if len(box) != 6 or not all(box[a] < box[a + 3] for a in range(3)):
        raise ValueError('region must be [x0, y0, z0, x1, y1, z1] with x0 < x1, y0 < y1, z0 < z1')
    if config.get('distance_override'):
        raise ValueError('region does not support distance_override (its rows index the whole graph)')
    return box


def region_graph(config, base, box):
    """The region's graph (FiberGraph of the crossings with their midpoint in the box and their fibers), with
    ``points`` [M, 2, 3]: its crossings' two points."""
    from vc_object_store import CollectionReader
    from .fiber_graph_store import FiberGraph
    from .fiber_wgraph_stages import stage_progress
    workers = int(config.get('workers', 32))
    started = time.monotonic()
    with stage_progress('region_fibers_near'), CollectionReader(str(base)) as store:
        fibers = store.strip_fibers_in_box(box)
    near = time.monotonic()
    graph = FiberGraph(base, workers=workers, progress=True, fibers=fibers)
    read = time.monotonic()
    with stage_progress('region_crossing_points'), CollectionReader(str(base)) as store:
        points = store.crossing_strip_points(np.ascontiguousarray(graph.uuid_bytes, dtype=np.uint8),
                                             np.ascontiguousarray(np.stack([graph.i, graph.j], 1), dtype=np.int64),
                                             np.ascontiguousarray(np.stack([graph.arc_a, graph.arc_b], 1), dtype=np.float64),
                                             box, workers)
    mid = points.mean(axis=1)
    events = np.isfinite(mid).all(1) & np.all((mid >= box[:3]) & (mid < box[3:]), axis=1)
    joined = np.zeros(len(graph.ids), bool); joined[graph.i[events]] = True; joined[graph.j[events]] = True
    region = graph.subset(joined, events)
    region.points = np.ascontiguousarray(points[events])
    print(json.dumps(dict(stage='region_graph', region=box, fibers_near=int(len(fibers)),
                          read_fibers=int(len(graph.ids)), read_constraints=int(len(graph.event_ids)),
                          fibers=int(len(region.ids)), constraints=int(len(region.event_ids)),
                          perpendicular=int((~np.asarray(region.parallel)).sum()),
                          seconds=dict(fibers_near=near - started, read=read - near, points=time.monotonic() - read))), flush=True)
    return region


def attach_points(graph, base, workers):
    """``graph.points`` [M, 2, 3] of a whole graph: its perpendicular crossings' two points from every strip sample of
    their fibers (one parallel read of the run), NaN for the parallel rows. A region graph has them already."""
    from vc_object_store import CollectionReader
    from .fiber_wgraph_stages import stage_progress
    rows = np.flatnonzero(~np.asarray(graph.parallel))
    points = np.full((len(graph.event_ids), 2, 3), np.nan)
    with stage_progress('crossing_points'), CollectionReader(str(base)) as store:
        points[rows] = store.crossing_strip_points(np.ascontiguousarray(graph.uuid_bytes, dtype=np.uint8),
                                                   np.ascontiguousarray(np.stack([graph.i[rows], graph.j[rows]], 1), dtype=np.int64),
                                                   np.ascontiguousarray(np.stack([graph.arc_a[rows], graph.arc_b[rows]], 1), dtype=np.float64),
                                                   None, workers)
    graph.points = points
    print(json.dumps(dict(stage='crossing_points', crossings=int(len(rows)),
                          without_points=int((~np.isfinite(points[rows]).all(axis=(1, 2))).sum()))), flush=True)


def rows_of(graph, event_ids):
    """The graph rows of the given event ids (both ascending)."""
    position = np.searchsorted(np.asarray(graph.event_ids), event_ids)
    if np.any(position >= len(graph.event_ids)) or not np.array_equal(np.asarray(graph.event_ids)[position], event_ids):
        raise ValueError('Crossings outside the region graph')
    return position


def fold_scale(config, box, points):
    """Per crossing 1 - p (see the module doc), and a summary."""
    from vc_object_store import crossing_grid_max
    from vc_reader.reader import open_zarr
    from .fiber_wgraph_stages import stage_progress
    folds = config['folds']; dilate = int(folds.get('dilate', 1)); cell = float(folds.get('cell', 32.))
    started = time.monotonic()
    array = open_zarr(folds['path'])
    shape = np.asarray(array.shape[-3:], np.int64)
    # The fold grid must be the volume's: one cell per `cell` voxels over the volume's own grid.
    from .fiber_graph_store import require_volume_cell_grid, volume_shape_zyx
    require_volume_cell_grid(volume_shape_zyx(config), shape, cell, 'The fold grid')
    margin = dilate + 1
    if box is None:  # the whole array
        lo, hi = np.zeros(3, np.int64), shape
    else:  # zyx cells of the box plus the margin
        lo = np.maximum(0, np.floor(np.array(box[2::-1]) / cell).astype(np.int64) - margin)
        hi = np.minimum(shape, np.ceil(np.array(box[:2:-1]) / cell).astype(np.int64) + margin)
    with stage_progress('sign_folds_sampling'):
        grid = np.ascontiguousarray(np.asarray(array.read_regions([(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo))])[0]),
                                    dtype=np.uint8)
        p = crossing_grid_max(grid, tuple(float(v) * cell for v in lo[::-1]), cell, np.ascontiguousarray(points), dilate,
                              int(config.get('workers', 32))).astype(np.float64) / 255.
    report = dict(path=folds['path'], dilate_cells=dilate, cell_voxels=cell,
                  crossings_with_fold_p_ge_half_percent=float(100 * np.mean(p >= .5)) if len(p) else 0.,
                  mean_scale=float(np.mean(1 - p)) if len(p) else 1., seconds=time.monotonic() - started)
    print(json.dumps(dict(stage='sign_folds', **report)), flush=True)
    return 1 - p, report


def write_consensus(config, graph, data, saved):
    """The consensus files of the solved signs over the crossings the solve used (``data``) between two enabled
    fibers (``data['keep']``: a disabled fiber's crossings carry no weight in the solve)."""
    from vc_object_store import write_sign_consensus
    position = rows_of(graph, data['event_ids'])
    keep = np.asarray(data['keep']) > .5
    enabled = keep[np.asarray(graph.i)[position]] & keep[np.asarray(graph.j)[position]]
    position = position[enabled]
    sign = np.asarray(saved['normal_sign'], np.float64)
    i, j = np.asarray(graph.i)[position], np.asarray(graph.j)[position]
    normals = np.stack([sign[i, None] * np.asarray(graph.normal_a)[position],
                        sign[j, None] * np.asarray(graph.normal_b)[position]], 1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True).clip(1e-12)
    scale = np.asarray(data['scale'], np.float64)[enabled] if 'scale' in data else np.ones(len(position))
    return dict(write_sign_consensus(str(config['consensus_output']), np.ascontiguousarray(graph.points[position]),
                                     np.ascontiguousarray(normals), np.ascontiguousarray(np.asarray(saved['event_weight'], np.float64)[enabled]),
                                     np.ascontiguousarray(scale), float(config.get('consensus_cell', 128.)),
                                     float(config.get('consensus_contradiction', .2)),
                                     int(config.get('consensus_min_crossings', 3))))
