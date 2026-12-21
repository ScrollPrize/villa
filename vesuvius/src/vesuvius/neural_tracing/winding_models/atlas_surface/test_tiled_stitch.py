import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import _solve_z2_from_edges, stitch_tiles_volume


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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("raw", [[1, -1, -1, 1], [-1, 1, 1, 1], [1, -1, -1, -1]])
def test_z2_weak_overlap_keeps_a_small_group_aligned(raw, reverse):
    # a chain of four tiles whose last overlap is too weak for a sign edge: tiles 0 to 2 are one group with
    # a two to one tile majority and tile 3 is a group of its own. reverse puts tile 3 first in the solve.
    raw = np.array(raw)
    at = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]  # index of each chain tile in the solve
    edges = [(at[0], at[1], int(raw[0] * raw[1]), 5.0), (at[1], at[2], int(raw[1] * raw[2]), 4.0)]
    weak = [(at[2], at[3], int(raw[2] * raw[3]), 0.5)]
    signs, stats = _solve_z2_from_edges(4, edges, weak)
    per_tile = signs[at]
    assert stats["frustrated"] == 0 and stats["components"] == 2
    # one orientation on all four tiles, so the weak overlap agrees with the signs and feeds the offset sync
    assert len(set((per_tile * raw).tolist())) == 1
    # the group of three keeps the orientation two of its tiles have, and the lone tile follows it
    assert int((per_tile[:3] > 0).sum()) == 2
    assert stats["groups_by_rule"] == {"overlap": 1, "tile_majority": 1}


@pytest.mark.parametrize("group_raw", [[1, 1, 1], [1, 1, -1]])
def test_z2_noisy_weak_overlap_does_not_turn_a_group(group_raw):
    # two groups of three tiles, both mostly +1, joined only by one weak overlap whose sign is wrong and
    # which is heavier than every sign edge
    raw = np.array(group_raw + group_raw)
    edges = [(a, b, int(raw[a] * raw[b]), 5.0) for a, b in ((0, 1), (1, 2), (3, 4), (4, 5))]
    weak = [(2, 3, -int(raw[2] * raw[3]), 50.0)]
    signs, stats = _solve_z2_from_edges(6, edges, weak)
    assert stats["components"] == 2
    # each group keeps the orientation most of its own tiles have, so the noisy overlap disagrees with the
    # signs and the offset sync drops it
    assert np.all(signs * raw == 1)
    assert signs[2] * signs[3] != weak[0][2]


@pytest.mark.parametrize("raw", [[1, -1, -1, 1], [-1, 1, 1, 1], [1, -1, -1, -1]])
def test_stitch_aligns_a_tile_joined_by_an_overlap_without_band(raw):
    # four tiles in a row on one exact phase ramp, with arbitrary signs and offsets. The last tile has no
    # band where it overlaps the third, so that overlap gives no sign edge, while the offset sync uses it.
    D, H, W = 24, 36, 96
    _, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    phi = (0.15 * xx + 0.05 * yy + 0.3).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2).astype(np.float32)
    tiles = []
    for i, (s, off) in enumerate(zip(raw, (0.0, 4.6, -2.3, 7.9))):
        bp = band[:, :, 20 * i : 20 * i + 36].copy()
        if i == 3:
            bp[:, :, :16] = 0.0
        ph = (s * phi[:, :, 20 * i : 20 * i + 36] + off).astype(np.float32)
        tiles.append({"origin_96_zyx": (0, 0, 20 * i), "phi_96": ph, "band_96": bp})
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert out["z2_stats"]["components"] == 2
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    aligned = out["phi_96_aligned"]
    err = min(float(np.std(aligned - phi)), float(np.std(aligned + phi)))
    assert err < 1e-3, f"stitched phase std {err}"
