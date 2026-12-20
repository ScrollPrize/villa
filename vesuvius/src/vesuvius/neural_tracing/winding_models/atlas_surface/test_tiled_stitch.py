import numpy as np

from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import _solve_z2_from_edges


def _consistent_edges(raw, rng):
    """Pairwise sign edges that agree with the tiles' raw orientation.

    Tile 0 is joined to every other tile by the heaviest edges, so the union-find grows from tile 0 and
    tile 0 stays the root. The other edges are lighter and only add redundancy.
    """
    n = len(raw)
    edges = [(0, j, int(raw[0] * raw[j]), 10.0 - 0.01 * j) for j in range(1, n)]
    for i in range(1, n):
        for j in range(i + 1, n):
            if rng.random() < 0.3:
                edges.append((i, j, int(raw[i] * raw[j]), float(rng.random() + 0.1)))
    return edges


def test_z2_orientation_does_not_depend_on_tile_order():
    rng = np.random.default_rng(0)
    n = 40
    raw = np.ones(n, dtype=np.int64)
    raw[rng.choice(n, 10, replace=False)] = -1  # a quarter of the tiles came out of the network flipped

    flipped_first = int(np.flatnonzero(raw < 0)[0])
    unflipped_first = int(np.flatnonzero(raw > 0)[0])
    for first in (flipped_first, unflipped_first):
        order = [first] + [i for i in range(n) if i != first]
        signs, stats = _solve_z2_from_edges(n, _consistent_edges(raw[order], rng))
        assert stats["frustrated"] == 0
        per_tile = np.empty(n, dtype=np.int64)
        per_tile[order] = signs
        # every tile is aligned to the majority orientation, whichever tile the solve started from
        assert np.array_equal(per_tile, raw), f"first tile {first}"
        assert stats["majority_frac"] == 0.75


def test_z2_single_tile():
    signs, stats = _solve_z2_from_edges(1, [])
    assert signs.tolist() == [1]
    assert stats["majority_frac"] == 1.0
