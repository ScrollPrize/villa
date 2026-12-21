import numpy as np
import pytest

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


def _consistent_group_edges(tiles, need, rng):
    """_consistent_edges on one group of tiles: the group's first tile is the root of its solve."""
    first, rest = tiles[0], tiles[1:]
    edges = [(first, j, int(need[first] * need[j]), 10.0 - 0.01 * k) for k, j in enumerate(rest)]
    for a, i in enumerate(rest):
        for j in rest[a + 1:]:
            if rng.random() < 0.3:
                edges.append((i, j, int(need[i] * need[j]), float(rng.random() + 0.1)))
    return edges


@pytest.mark.parametrize("b_starts_flipped", [False, True])
def test_z2_orients_groups_with_no_edge_between_them_separately(b_starts_flipped):
    rng = np.random.default_rng(1)
    need = np.ones(16, dtype=np.int64)  # the sign that gives each tile its group's majority orientation
    need[[0, 3, 6]] = -1  # group A (tiles 0 to 9), its solve starts at a flipped tile
    need[10 if b_starts_flipped else 11] = -1  # group B (tiles 10 to 14)
    # tile 15 has no usable overlap with any other tile
    edges = _consistent_group_edges(list(range(10)), need, rng) + _consistent_group_edges(list(range(10, 15)), need, rng)
    signs, stats = _solve_z2_from_edges(16, edges)
    assert stats["frustrated"] == 0
    # each group keeps the orientation most of its own tiles have, and the lone tile keeps its own
    assert np.array_equal(signs, need)
    assert stats["components"] == 3
