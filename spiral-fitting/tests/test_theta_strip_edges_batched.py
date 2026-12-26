"""_make_theta_crossing_map registers all PCL strip edges in one call.

register_edges filters row by row and appends, so one call with every
strip's edges must give the same edge rows, the same finalized topology and
the same node ids as the original one call per strip (kept below as the
reference), including empty and one-point strips, junctions and
cross-patch chains.
"""

import copy
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fit_spiral
from theta_crossing_map import ThetaCrossingMap


def _reference_make_theta_crossing_map(self):
    # FitContext._make_theta_crossing_map before the batching, verbatim.
    crossing_map = ThetaCrossingMap(
        self.device,
        self.config['theta_crossing_map_update_interval'])
    self.patch_atlas.register_theta_topology(crossing_map)

    flat = fit_spiral.get_or_build_unattached_pcl_flat(
        self.unattached_pcl_strips, self.device)
    if flat is not None:
        start = crossing_map.register_nodes(
            flat['total'],
            lambda lo, hi, points=flat['zyxs']: points[lo:hi])
        starts = flat['starts_cpu'].numpy()
        for strip_idx, strip in enumerate(self.unattached_pcl_strips):
            node_ids = start + np.arange(
                starts[strip_idx], starts[strip_idx + 1], dtype=np.int64)
            strip['_theta_node_ids'] = node_ids
            if len(node_ids) > 1:
                crossing_map.register_edges(
                    np.stack([node_ids[:-1], node_ids[1:]], axis=1))
        for edges in self.unattached_component_edges:
            junctions = []
            for strip_a, pos_a, strip_b, pos_b in edges:
                junctions.append((
                    self.unattached_pcl_strips[strip_a]['_theta_node_ids'][pos_a],
                    self.unattached_pcl_strips[strip_b]['_theta_node_ids'][pos_b]))
            if junctions:
                crossing_map.register_edges(junctions)

    points = []
    seen = set()
    for pcl in self.cross_patch_pcls:
        for point in pcl['points'].values():
            if id(point) not in seen:
                seen.add(id(point))
                points.append(point)
    if points:
        point_zyxs = torch.as_tensor(
            np.stack([p['zyx'] for p in points]).astype(np.float32),
            device=self.device)
        start = crossing_map.register_nodes(
            len(points), lambda lo, hi, values=point_zyxs: values[lo:hi])
        for local, point in enumerate(points):
            point['_theta_node_id'] = start + local
        for pcl in self.cross_patch_pcls:
            chain = list(pcl['chain'].iter_chain())
            if len(chain) > 1:
                ids = np.fromiter(
                    (p['_theta_node_id'] for p in chain), dtype=np.int64)
                crossing_map.register_edges(
                    np.stack([ids[:-1], ids[1:]], axis=1))

    return crossing_map


def _fake_flat(strips, device):
    lengths = [len(strip['zyxs']) for strip in strips]
    if not lengths:
        return None
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return {'total': int(starts[-1]), 'zyxs': torch.zeros((int(starts[-1]), 3)),
            'starts_cpu': torch.from_numpy(starts)}


class _PatchAtlas:
    def __init__(self, count):
        self.count = count

    def register_theta_topology(self, crossing_map):
        return crossing_map.register_nodes(
            self.count, lambda lo, hi: torch.zeros((hi - lo, 3)))


class _Chain:
    def __init__(self, points):
        self.points = points

    def iter_chain(self):
        return iter(self.points)


def _inputs(rng, n_strips, max_len, n_components, n_pcls):
    strips = [{'zyxs': np.zeros((int(rng.integers(0, max_len + 1)), 3), np.float32)}
              for _ in range(n_strips)]
    nonempty = [i for i, strip in enumerate(strips) if len(strip['zyxs'])]
    components = []
    for _ in range(n_components if nonempty else 0):
        edges = []
        for _ in range(int(rng.integers(0, 4))):
            a, b = int(rng.choice(nonempty)), int(rng.choice(nonempty))
            edges.append((a, int(rng.integers(len(strips[a]['zyxs']))),
                          b, int(rng.integers(len(strips[b]['zyxs'])))))
        components.append(edges)
    pool = [{'zyx': rng.random(3)} for _ in range(max(1, n_pcls * 3))]
    pcls = []
    for _ in range(n_pcls):
        chosen = [pool[i] for i in rng.choice(
            len(pool), size=min(len(pool), int(rng.integers(1, 6))), replace=False)]
        pcls.append({'points': {f'p{j}': p for j, p in enumerate(chosen)},
                     'chain': _Chain(chosen)})
    return strips, components, pcls


def _build(make, strips, components, pcls, patch_nodes):
    context = types.SimpleNamespace(
        config={'theta_crossing_map_update_interval': 100},
        device=torch.device('cpu'), patch_atlas=_PatchAtlas(patch_nodes),
        unattached_pcl_strips=strips, unattached_component_edges=components,
        cross_patch_pcls=pcls)
    crossing_map = make(context)
    rows = (torch.cat(crossing_map._edge_chunks) if crossing_map._edge_chunks
            else torch.empty((0, 2), dtype=torch.int64))
    crossing_map._finalize_topology()
    return crossing_map, rows


def test_batched_strip_edges_match_one_call_per_strip(monkeypatch):
    monkeypatch.setattr(fit_spiral, 'get_or_build_unattached_pcl_flat', _fake_flat)
    rng = np.random.default_rng(20261207)
    for case in range(60):
        inputs = _inputs(rng, int(rng.integers(0, 300)), [0, 1, 2, 5, 40][case % 5],
                         int(rng.integers(0, 20)), int(rng.integers(0, 15)))
        patch_nodes = int(rng.integers(0, 400))
        got_inputs, want_inputs = copy.deepcopy(inputs), copy.deepcopy(inputs)
        got, got_rows = _build(fit_spiral.FitContext._make_theta_crossing_map,
                               *got_inputs, patch_nodes)
        want, want_rows = _build(_reference_make_theta_crossing_map,
                                 *want_inputs, patch_nodes)
        assert got.num_nodes == want.num_nodes
        assert torch.equal(got_rows, want_rows)
        assert torch.equal(got.edge_nodes, want.edge_nodes)
        assert torch.equal(got._edge_keys, want._edge_keys)
        for a, b in zip(got_inputs[0], want_inputs[0]):
            np.testing.assert_array_equal(a['_theta_node_ids'], b['_theta_node_ids'])
        for pa, pb in zip(got_inputs[2], want_inputs[2]):
            for a, b in zip(pa['points'].values(), pb['points'].values()):
                assert a.get('_theta_node_id') == b.get('_theta_node_id')
