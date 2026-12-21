import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _overlap_fit_sign,
    _solve_z2_from_edges,
    stitch_tiles_volume,
)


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


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("raw", [[1, -1, -1, 1], [-1, 1, 1, 1], [1, -1, -1, -1]])
def test_z2_weak_overlap_keeps_a_small_group_aligned(raw, reverse, swap):
    # a chain of four tiles whose last overlap is too weak for a sign edge but whose phase settles its sign:
    # tiles 0 to 2 are one group with a two to one tile majority and tile 3 is a group of its own. reverse
    # puts tile 3 first in the solve, swap lists the overlap from tile 3's side.
    raw = np.array(raw)
    at = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]  # index of each chain tile in the solve
    edges = [(at[0], at[1], int(raw[0] * raw[1]), 5.0), (at[1], at[2], int(raw[1] * raw[2]), 4.0)]
    a, b = (at[3], at[2]) if swap else (at[2], at[3])
    weak = [(a, b, int(raw[2] * raw[3]), 0.5, 2)]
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
    # two groups of three tiles, both mostly +1, joined only by one weak overlap whose sign is wrong, whose
    # phase does not settle its sign and which is heavier than every sign edge
    raw = np.array(group_raw + group_raw)
    edges = [(a, b, int(raw[a] * raw[b]), 5.0) for a, b in ((0, 1), (1, 2), (3, 4), (4, 5))]
    weak = [(2, 3, -int(raw[2] * raw[3]), 50.0, 0)]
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


@pytest.mark.parametrize("level", [2, 1, 0])
@pytest.mark.parametrize("reverse", [False, True])
def test_z2_usable_overlap_keeps_disagreeing_majorities_continuous(reverse, level):
    # eight tiles of one ramp: tiles 0 to 2 are a group whose tiles all agree, tiles 3 to 7 (+1, -1, -1, -1,
    # -1) a group with a clear majority the other way round, joined only by an overlap below the sign cutoff
    raw = np.array([1, 1, 1, 1, -1, -1, -1, -1])
    at = list(range(8))[::-1] if reverse else list(range(8))  # index of each chain tile in the solve
    pairs = ((0, 1), (1, 2), (3, 4), (4, 5), (5, 6), (6, 7))
    edges = [(at[a], at[b], int(raw[a] * raw[b]), 5.0) for a, b in pairs]
    weak = [(at[2], at[3], int(raw[2] * raw[3]), 3.0, level)]
    signs, stats = _solve_z2_from_edges(8, edges, weak)
    per_tile = signs[at] * raw
    assert stats["components"] == 2 and stats["frustrated"] == 0
    # the group whose tiles all agree keeps its direction either way
    assert np.all(per_tile[:3] == 1)
    if level:
        # the overlap's phase settles its sign (level 2), or fits the gradient vote's sign and is too shallow
        # to tell the signs apart (level 1): it joins the groups, one orientation on all eight tiles
        assert stats["joined_overlaps"] == 1 and np.all(per_tile == 1)
        assert stats["groups_by_rule"] == {"overlap": 1, "tile_majority": 1}
    else:
        # an overlap that orients nothing joins nothing: the other group keeps its own majority
        assert stats["joined_overlaps"] == 0 and np.all(per_tile[3:] == -1)


@pytest.mark.parametrize("weak_sign", [1, -1])
def test_z2_unsettled_overlap_does_not_turn_a_pair_that_agrees(weak_sign):
    # groups of three and two tiles, all +1, joined only by a heavy overlap whose phase does not settle its
    # sign: no umbilicus, and two tiles that agree are too few for a clear majority
    edges = [(0, 1, 1, 5.0), (1, 2, 1, 5.0), (3, 4, 1, 5.0)]
    weak = [(2, 3, weak_sign, 50.0, 0)]
    signs, stats = _solve_z2_from_edges(5, edges, weak)
    assert stats["joined_overlaps"] == 0
    assert np.all(signs == 1)


@pytest.mark.parametrize("other", [[1, 1, 1], [-1, -1, -1, -1, -1, -1, -1, 1]])
def test_z2_usable_overlap_never_turns_a_group_of_three_that_agree(other):
    # a group of three tiles that agree joined by a usable overlap to a group whose tiles all agree the
    # other way round (the overlap would turn one of them, so it joins nothing), or to a group of eight
    # with a seven to one majority, whose cluster would otherwise take the pooled majority
    raw = np.array([1, 1, 1] + other)
    m = len(raw)
    edges = [(a, a + 1, int(raw[a] * raw[a + 1]), 5.0) for a in range(3, m - 1)] + [(0, 1, 1, 5.0), (1, 2, 1, 5.0)]
    if len(other) == 3:
        weak = [(2, 3, -1, 50.0, 2)]
        signs, stats = _solve_z2_from_edges(m, edges, weak)
        assert stats["joined_overlaps"] == 0 and np.all(signs == 1)
    else:
        weak = [(2, 3, int(raw[2] * raw[3]), 50.0, 2)]
        signs, stats = _solve_z2_from_edges(m, edges, weak)
        assert stats["joined_overlaps"] == 1
        assert np.all(signs * raw == 1)


def test_z2_settled_overlaps_join_before_shallow_ones():
    # three groups of two tiles: settled overlaps join groups 0 and 1 and groups 1 and 2, and a heavier
    # shallow overlap between groups 2 and 0 votes against them, so it comes last and joins nothing
    edges = [(0, 1, 1, 5.0), (2, 3, 1, 5.0), (4, 5, 1, 5.0)]
    weak = [(1, 2, 1, 3.0, 2), (3, 4, 1, 3.0, 2), (5, 0, -1, 50.0, 1)]
    signs, stats = _solve_z2_from_edges(6, edges, weak)
    assert stats["joined_overlaps"] == 2 and stats["shallow_overlaps"] == 1
    assert len(set(signs.tolist())) == 1


def _ramp_tiles(raw, *, quiet=(), cut=(), flat=None):
    """Tiles in a row on one exact phase ramp with arbitrary signs and offsets, 36 voxels wide at stride 20.

    Tile i in ``cut`` has no band where it overlaps tile i - 1, so that overlap gives no sign edge. In
    ``quiet`` it also has its phase there replaced by noise around a reversed ramp, so the gradient vote
    of that overlap points the wrong way and its phase settles nothing. With ``flat`` = k the ramp rises only
    0.003 wraps a voxel across the overlap of tiles k - 1 and k (and 0.002 a voxel along y everywhere), so the
    phase there fits both relative signs.
    """
    D, H = 24, 36
    W = 20 * (len(raw) - 1) + 36
    _, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    phi = (0.15 * xx + 0.05 * yy + 0.3).astype(np.float32)
    if flat is not None:
        run = np.clip(xx - 20 * flat, 0, 16)  # columns of the flat overlap passed so far
        phi = (0.15 * (xx - run) + 0.003 * run + 0.002 * yy + 0.3).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2).astype(np.float32)
    rng = np.random.default_rng(7)
    offs = rng.uniform(-8.0, 8.0, len(raw))
    tiles = []
    for i, s in enumerate(raw):
        bp = band[:, :, 20 * i : 20 * i + 36].copy()
        ph = (s * phi[:, :, 20 * i : 20 * i + 36] + offs[i]).astype(np.float32)
        if i in cut or i in quiet:
            bp[:, :, :16] = 0.0
        if i in quiet:
            noise = rng.normal(0.0, 1.0, (D, H, 16)).astype(np.float32)
            ph[:, :, :16] = s * (-0.05 * xx[:, :, :16] + noise) + offs[i]
        tiles.append({"origin_96_zyx": (0, 0, 20 * i), "phi_96": ph, "band_96": bp})
    return tiles, phi


@pytest.mark.parametrize(
    "raw", [[1, 1, 1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, 1, 1, 1], [1, -1, 1, 1, -1, -1, -1, -1]]
)
def test_stitch_keeps_a_usable_overlap_between_disagreeing_majorities(raw):
    # review case: tiles 0 to 2 and 3 to 7 are two groups whose majorities disagree, joined only by an
    # overlap without band whose phase settles its sign
    tiles, phi = _ramp_tiles(raw, cut=(3,))
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert out["z2_stats"]["components"] == 2 and out["z2_stats"]["joined_overlaps"] == 1
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    aligned = out["phi_96_aligned"]
    err = min(float(np.std(aligned - phi)), float(np.std(aligned + phi)))
    assert err < 1e-3, f"stitched phase std {err}"


@pytest.mark.parametrize(
    "raw", [[1, 1, 1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, 1, 1, 1], [1, -1, 1, 1, -1, -1, -1, -1]]
)
def test_stitch_keeps_a_shallow_overlap_between_disagreeing_majorities_continuous(raw):
    # review case: tiles 0 to 2 and 3 to 7 are two groups whose majorities disagree, joined only by an
    # overlap without band where the phase is so shallow that it fits both relative signs
    tiles, phi = _ramp_tiles(raw, cut=(3,), flat=3)
    w = np.ones((24, 36, 16), dtype=np.float32)
    for vote in (1, -1):
        assert _overlap_fit_sign(tiles[2]["phi_96"][:, :, 20:], tiles[3]["phi_96"][:, :, :16], w, vote)[:2] == (vote, 1)
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    st = out["z2_stats"]
    assert st["components"] == 2 and st["joined_overlaps"] == 1 and st["shallow_overlaps"] == 1
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    aligned = out["phi_96_aligned"]
    err = min(float(np.std(aligned - phi)), float(np.std(aligned + phi)))
    assert err < 1e-3, f"stitched phase std {err}"


def test_stitch_unsettled_overlap_does_not_turn_a_pair_that_agrees():
    # review case: five tiles of one ramp, all +1, where the overlap between tiles 2 and 3 holds noise whose
    # gradient vote points the wrong way, so tiles 0 to 2 and tiles 3 and 4 are two groups
    raw = [1, 1, 1, 1, 1]
    tiles, _ = _ramp_tiles(raw, quiet=(3,))
    a, b = tiles[2], tiles[3]
    w = np.ones((24, 36, 16), dtype=np.float32)
    assert _overlap_fit_sign(a["phi_96"][:, :, 20:], b["phi_96"][:, :, :16], w)[1] == 0
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert out["z2_stats"]["components"] == 2 and out["z2_stats"]["joined_overlaps"] == 0
    assert np.all(np.asarray(out["signs"]) == 1)


def test_overlap_fit_sign_levels_and_offsets():
    _, yy, xx = np.meshgrid(np.arange(8), np.arange(16), np.arange(16), indexing="ij")
    ramp = 0.15 * xx + 0.05 * yy
    w = np.ones_like(ramp)
    # a ramp settles its sign whatever the gradient vote says, with the offset for that sign
    s, level, off = _overlap_fit_sign(ramp + 2.0, ramp - 1.3, w, -1)
    assert (s, level) == (1, 2) and off == pytest.approx(3.3)
    assert _overlap_fit_sign(ramp + 2.0, -ramp + 0.7, w, 1)[:2] == (-1, 2)
    # phase that hardly changes across the overlap fits both signs and keeps the gradient vote's sign
    for vote in (1, -1):
        assert _overlap_fit_sign(0.01 * xx + 2.0, 0.01 * xx, w, vote)[:2] == (vote, 1)
    # a gentle ramp fits +1 and half the weight for -1: it keeps a vote for +1 and orients nothing for -1
    assert _overlap_fit_sign(0.02 * xx + 2.0, 0.02 * xx, w, 1)[:2] == (1, 1)
    assert _overlap_fit_sign(0.02 * xx + 2.0, 0.02 * xx, w, -1)[1] == 0
    # noise fits neither sign, and too little weight orients nothing
    noise = np.random.default_rng(3).normal(0.0, 1.0, ramp.shape)
    assert _overlap_fit_sign(ramp, noise, w, 1)[1] == 0
    assert _overlap_fit_sign(ramp, ramp, np.zeros_like(w), 1)[1] == 0
    small = np.zeros_like(w)
    small[0, :4, :4] = 1.0
    assert _overlap_fit_sign(ramp + 2.0, ramp, small, 1)[1] == 0
