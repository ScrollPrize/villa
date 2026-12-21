import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _orient_sign_groups,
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
    weak = [(a, b, int(raw[2] * raw[3]), 0.5, True)]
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
    weak = [(2, 3, -int(raw[2] * raw[3]), 50.0, False)]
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


@pytest.mark.parametrize("settled", [True, False])
@pytest.mark.parametrize("raw", [[1, 1, 1, 1, -1, -1, -1, -1], [1, 1, -1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, -1, -1]])
def test_z2_only_a_settled_overlap_changes_the_solve(raw, settled):
    # one ramp in two groups, tiles 0 to 2 and the rest, joined only by an overlap below the sign cutoff whose
    # sign is right when the phase settles it and wrong when it does not
    raw = np.array(raw)
    edges = [(a, a + 1, int(raw[a] * raw[a + 1]), 5.0) for a in range(len(raw) - 1) if a != 2]
    s = int(raw[2] * raw[3])
    signs, stats = _solve_z2_from_edges(len(raw), edges, [(2, 3, s if settled else -s, 50.0, settled)])
    assert stats["components"] == 2 and stats["clusters"] == 1 and stats["joined_by_overlap"] == int(settled)
    # the solve roots the groups at tiles 0 and 3: a settled overlap aligns all tiles, any other one leaves the
    # two groups the way main does, aligned when their first tiles were written alike
    aligned = len(set((signs * raw).tolist())) == 1
    assert aligned == (settled or raw[0] == raw[3])


def test_z2_overlap_never_turns_two_groups_of_three_that_agree_against_each_other():
    # two groups of three tiles, all +1, joined by a heavy overlap whose phase settles the wrong sign
    edges = [(0, 1, 1, 5.0), (1, 2, 1, 5.0), (3, 4, 1, 5.0), (4, 5, 1, 5.0)]
    signs, stats = _solve_z2_from_edges(6, edges, [(2, 3, -1, 50.0, True)])
    assert stats["joined_by_overlap"] == 0 and np.all(signs == 1)


def test_z2_cluster_takes_the_direction_of_its_pooled_majority():
    # a group of three tiles that agree and a group of eight with seven tiles the other way, joined by a settled
    # overlap: eleven aligned tiles, in the direction seven of them were written
    raw = np.array([1, 1, 1] + [-1] * 7 + [1])
    edges = [(a, a + 1, int(raw[a] * raw[a + 1]), 5.0) for a in range(10) if a != 2]
    signs, stats = _solve_z2_from_edges(11, edges, [(2, 3, int(raw[2] * raw[3]), 50.0, True)])
    assert stats["joined_by_overlap"] == 1 and stats["clusters"] == 1
    assert np.all(signs * raw == -1)


@pytest.mark.parametrize("cosine, joins", [(0.3, 1), (0.2, 0)])
def test_z2_only_clear_radial_votes_change_the_solve(cosine, joins):
    # two groups of two tiles whose tiles disagree, left opposed by the solve and by an overlap that settles
    # nothing. Their radial votes align them once both reach _Z2_RADIAL_MIN.
    signs, comps = np.array([1, -1, -1, 1]), np.array([0, 0, 1, 1])
    grows = np.array([1, 1, -1, -1])  # every tile of the second group ends up growing the other way
    radial = (-cosine * grows * signs.astype(np.float64), np.ones(4))
    out, stats = _orient_sign_groups(signs, comps, [(1, 2, 1, 5.0, False)], radial)
    assert stats["joined_by_umbilicus"] == joins
    assert (out[1] * out[2] == signs[1] * signs[2]) == (not joins)


def test_z2_weak_radial_vote_follows_the_largest_cluster():
    # five tiles written outward and a pair whose tiles disagree and whose radial vote is too weak to join them:
    # the pair grows the way the five do, not inward
    signs, comps = np.array([1, 1, 1, 1, 1, 1, -1]), np.array([0, 0, 0, 0, 0, 1, 1])
    out, stats = _orient_sign_groups(signs, comps, [], (np.array([1.0] * 5 + [0.1, -0.1]), np.ones(7)))
    assert out.tolist() == signs.tolist() and stats["joined_by_umbilicus"] == 0


def test_z2_group_turns_with_the_group_it_overlaps():
    # three groups of two tiles. The solve leaves the second and third aligned and both opposed to the first, a
    # settled overlap turns the second, and the third turns with it across an overlap that settles nothing.
    raw = np.array([1, 1, -1, -1, -1, -1])
    edges = [(0, 1, 1, 5.0), (2, 3, 1, 5.0), (4, 5, 1, 5.0)]
    signs, stats = _solve_z2_from_edges(6, edges, [(1, 2, -1, 3.0, True), (3, 4, -1, 50.0, False)])
    assert stats["joined_by_overlap"] == 1 and stats["clusters"] == 1
    assert len(set((signs * raw).tolist())) == 1


def test_z2_settled_overlaps_join_heaviest_first():
    # three groups of two tiles: settled overlaps join groups 0 and 1 and groups 1 and 2, and a lighter settled
    # overlap between groups 2 and 0 votes against them, so it comes last and changes nothing
    edges = [(0, 1, 1, 5.0), (2, 3, 1, 5.0), (4, 5, 1, 5.0)]
    weak = [(1, 2, 1, 3.0, True), (3, 4, 1, 3.0, True), (5, 0, -1, 1.0, True)]
    signs, stats = _solve_z2_from_edges(6, edges, weak)
    assert stats["joined_by_overlap"] == 2 and stats["clusters"] == 1
    assert len(set(signs.tolist())) == 1


def _ramp_tiles(raw, *, quiet=(), cut=(), flat=None, ripple=0.0):
    """Tiles in a row on one exact phase ramp with arbitrary signs and offsets, 36 voxels wide at stride 20.

    Tile i in ``cut`` has no band where it overlaps tile i - 1, so that overlap gives no sign edge. In
    ``quiet`` it also has its phase there replaced by noise around a reversed ramp, so the gradient vote
    of that overlap points the wrong way and its phase settles nothing. With ``flat`` = k the ramp rises only
    0.003 wraps a voxel across the overlap of tiles k - 1 and k (and 0.002 a voxel along y everywhere), so the
    phase there fits both relative signs. ``ripple`` adds a wave of that height along y to the same overlap,
    upside down in tile k, which turns the gradient vote the wrong way.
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
        if ripple and i in (flat - 1, flat):
            side = slice(20, 36) if i == flat - 1 else slice(0, 16)
            wave = ripple * np.sin(0.3 * yy[:, :, :16]).astype(np.float32)
            ph[:, :, side] += s * wave if i == flat - 1 else -s * wave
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
    assert out["z2_stats"]["components"] == 2 and out["z2_stats"]["joined_by_overlap"] == 1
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
    _, settled, _, other = _overlap_fit_sign(tiles[2]["phi_96"][:, :, 20:], tiles[3]["phi_96"][:, :, :16], w)
    assert not settled and other is not None
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    st = out["z2_stats"]
    assert st["components"] == 2 and st["settled_overlaps"] == 0
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    aligned = out["phi_96_aligned"]
    err = min(float(np.std(aligned - phi)), float(np.std(aligned + phi)))
    assert err < 1e-3, f"stitched phase std {err}"


@pytest.mark.parametrize(
    "raw", [[1, 1, 1, 1, 1], [1, 1, -1, 1, 1], [1, 1, 1, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 1, 1, 1, 1]]
)
@pytest.mark.parametrize("ripple", [0.0, 0.02])
def test_stitch_shallow_overlap_stays_aligned_whatever_its_gradient_vote(raw, ripple):
    # review cases: tiles of one ramp in two groups that the solve aligns, where the phase of the shallow overlap
    # between tiles 2 and 3 fits both signs and ripples turn its gradient vote the wrong way
    tiles, phi = _ramp_tiles(raw, cut=(3,), flat=3, ripple=ripple)
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert out["z2_stats"]["components"] == 2 and out["z2_stats"]["settled_overlaps"] == 0
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    aligned = out["phi_96_aligned"]
    err = min(float(np.std(aligned - phi)), float(np.std(aligned + phi)))
    assert err < 0.02, f"stitched phase std {err}"


def test_stitch_unsettled_overlap_does_not_turn_a_pair_that_agrees():
    # review case: five tiles of one ramp, all +1, where the overlap between tiles 2 and 3 holds noise whose
    # gradient vote points the wrong way, so tiles 0 to 2 and tiles 3 and 4 are two groups
    raw = [1, 1, 1, 1, 1]
    tiles, _ = _ramp_tiles(raw, quiet=(3,))
    a, b = tiles[2], tiles[3]
    w = np.ones((24, 36, 16), dtype=np.float32)
    assert not _overlap_fit_sign(a["phi_96"][:, :, 20:], b["phi_96"][:, :, :16], w)[1]
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert out["z2_stats"]["components"] == 2 and out["z2_stats"]["joined_by_overlap"] == 0
    assert np.all(np.asarray(out["signs"]) == 1)


def test_overlap_fit_sign_settles_a_sign_and_fits_offsets():
    _, yy, xx = np.meshgrid(np.arange(8), np.arange(16), np.arange(16), indexing="ij")
    ramp = 0.15 * xx + 0.05 * yy
    w = np.ones_like(ramp)
    # a ramp settles its sign whatever the gradient vote says, with the offset for that sign
    s, settled, off, other = _overlap_fit_sign(ramp + 2.0, ramp - 1.3, w, -1)
    assert (s, settled, other) == (1, True, None) and off == pytest.approx(3.3)
    assert _overlap_fit_sign(ramp + 2.0, -ramp + 0.7, w, 1)[:2] == (-1, True)
    # phase that hardly changes across the overlap fits both signs: nothing is settled and each sign has an offset
    for vote in (1, -1):
        s, settled, off, other = _overlap_fit_sign(0.01 * xx + 2.0, 0.01 * xx, w, vote)
        assert (s, settled) == (vote, False)
        assert (off, other) == pytest.approx((2.0, 2.15) if vote > 0 else (2.15, 2.0), abs=0.01)
    # a gentle ramp fits +1 and half the weight for -1: not settled, and only +1 has an offset to fall back on
    assert _overlap_fit_sign(0.02 * xx + 2.0, 0.02 * xx, w, 1)[1:4:2] == (False, None)
    s, settled, _, other = _overlap_fit_sign(0.02 * xx + 2.0, 0.02 * xx, w, -1)
    assert (s, settled) == (-1, False) and other == pytest.approx(2.0, abs=0.01)
    # noise fits neither sign, and too little weight settles nothing
    noise = np.random.default_rng(3).normal(0.0, 1.0, ramp.shape)
    assert _overlap_fit_sign(ramp, noise, w, 1)[1:4:2] == (False, None)
    assert not _overlap_fit_sign(ramp, ramp, np.zeros_like(w), 1)[1]
    small = np.zeros_like(w)
    small[0, 0, :] = 1.0
    assert not _overlap_fit_sign(ramp + 2.0, ramp, small, 1)[1]
