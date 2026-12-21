import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _linked_tiles,
    _orient_tile_sets,
    _solve_z2_from_edges,
    stitch_tiles_volume,
)


def _agreeing_edges(raw, pairs, rng):
    """Sign edges over ``pairs`` that agree with the direction each tile was written in."""
    return [(int(i), int(j), int(raw[i] * raw[j]), float(rng.random() + 0.1)) for i, j in pairs]


def test_z2_orientation_does_not_depend_on_tile_order():
    rng = np.random.default_rng(0)
    n = 40
    raw = np.ones(n, dtype=np.int64)
    raw[rng.choice(n, 10, replace=False)] = -1  # a quarter of the tiles came out of the network flipped
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if j == i + 1 or rng.random() < 0.2])
    for _ in range(20):
        order = rng.permutation(n)  # tile order[k] of the crop is tile k of the solve
        place = np.argsort(order)
        signs, stats = _solve_z2_from_edges(n, _agreeing_edges(raw[order], place[pairs], rng))
        assert stats["frustrated"] == 0
        # every tile ends the way most tiles were written, whichever tile the solve started from
        assert np.array_equal(signs[place], raw)
        assert stats["majority_frac"] == 0.75 and stats["orientation_rule"] == "tile_majority"


def test_z2_single_tile():
    signs, _ = _solve_z2_from_edges(1, [])
    assert signs.tolist() == [1]


def test_z2_linked_tiles_keep_every_relative_sign_of_the_solve():
    # random tile graphs with wrong edges and sign groups joined only by overlaps without a sign edge. When all
    # tiles are linked the solve is free to turn once, so that run holds its relative signs, and any other choice
    # of links gives the same signs up to one flip per linked set.
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(2, 30))
        raw = rng.choice([-1, 1], n)
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 1.5 / n]).reshape(-1, 2)
        edges = [(i, j, s if rng.random() < 0.8 else -s, w) for i, j, s, w in _agreeing_edges(raw, pairs, rng)]
        solved, _ = _solve_z2_from_edges(n, edges, [(i, i + 1) for i in range(n - 1)])
        links = [(int(i), int(j)) for i, j in rng.integers(0, n, (int(rng.integers(0, n)), 2)) if i != j]
        sets = _linked_tiles(n, [e[:2] for e in edges] + links)
        radial = (rng.normal(size=n), np.full(n, 2.0))
        for signs in (_solve_z2_from_edges(n, edges, links)[0], _orient_tile_sets(solved, sets, radial)[0]):
            for k in range(sets.max() + 1):
                assert len(set((signs * solved)[sets == k].tolist())) == 1


def test_z2_tile_with_no_overlap_is_not_turned_with_the_crop():
    raw = np.array([1, -1, -1, -1, -1, -1])
    signs, stats = _solve_z2_from_edges(7, _agreeing_edges(raw, [(i, i + 1) for i in range(5)], np.random.default_rng(2)))
    assert signs.tolist() == [-1, 1, 1, 1, 1, 1, 1] and stats["tile_sets"] == 2


@pytest.mark.parametrize("cosine, signs", [(0.3, [-1, -1, 1]), (0.2, [1, 1, -1]), (-0.3, [1, 1, -1])])
def test_z2_clear_radial_vote_goes_before_the_tile_majority(cosine, signs):
    # three linked tiles, two written one way and one the other, whose phase grows outward with this mean cosine
    solved = np.array([1, 1, -1])
    out, stats = _orient_tile_sets(solved, np.zeros(3, dtype=int), (cosine * solved * 5.0, np.full(3, 5.0)))
    assert out.tolist() == signs
    assert stats["orientation_rule"] == ("umbilicus" if abs(cosine) >= 0.25 else "tile_majority")
    assert stats["radial_vote"] == pytest.approx(cosine if signs[0] > 0 else -cosine)


def _ramp_tiles(raw, *, cut=(), flat=None, ripple=0.0):
    """Tiles in a row on one exact phase ramp with arbitrary signs and offsets, 36 voxels wide at stride 20.

    Tile i in ``cut`` has no band where it overlaps tile i - 1, so that overlap gives no sign edge. With ``flat`` = k
    the ramp rises only 0.003 wraps a voxel across the overlap of tiles k - 1 and k (and 0.002 a voxel along y
    everywhere). ``ripple`` adds a wave of that height along y to the same overlap, upside down in tile k, which
    turns the gradient vote the wrong way.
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
        if i in cut:
            bp[:, :, :16] = 0.0
        if ripple and i in (flat - 1, flat):
            side = slice(20, 36) if i == flat - 1 else slice(0, 16)
            wave = ripple * np.sin(0.3 * yy[:, :, :16]).astype(np.float32)
            ph[:, :, side] += s * wave if i == flat - 1 else -s * wave
        tiles.append({"origin_96_zyx": (0, 0, 20 * i), "phi_96": ph, "band_96": bp})
    return tiles, phi


@pytest.mark.parametrize("overlap_fg, signs", [(False, [1, -1, 1, 1]), (True, [1, 1, -1, -1])])
def test_stitch_links_only_tiles_with_a_usable_overlap(overlap_fg, signs):
    # tile 0 overlaps tile 1 without a band. Without foreground there either, no offset ties it to the others, so it
    # stays as written while they turn to the way most of them were written.
    tiles, _ = _ramp_tiles([1, 1, -1, -1], cut=(1,))
    for t in tiles:
        t["fg_96"] = np.ones(t["phi_96"].shape, bool)
    tiles[0]["fg_96"][:, :, 20:] = overlap_fg
    assert stitch_tiles_volume(tiles, taper_margin_96=4)["signs"].tolist() == signs


@pytest.mark.parametrize("raw", [[1, 1, 1, 1, 1], [1, 1, -1, 1, 1], [-1, 1, -1, -1, 1], [1, 1, 1, 1, -1, -1, -1, -1]])
@pytest.mark.parametrize("ripple", [0.0, 0.02])
def test_stitch_shallow_overlap_keeps_tiles_aligned(raw, ripple):
    # tiles of one ramp in two groups that the solve aligns, joined by an overlap where the ramp runs flat, there is
    # no band, and ripples can turn the overlap's gradient vote the wrong way
    tiles, phi = _ramp_tiles(raw, cut=(3,), flat=3, ripple=ripple)
    out = stitch_tiles_volume(tiles, taper_margin_96=4)
    assert len(set((np.asarray(out["signs"]) * np.array(raw)).tolist())) == 1
    err = out["phi_96_aligned"] - phi * (1 if sum(raw) > 0 else -1 if sum(raw) < 0 else out["signs"][0] * raw[0])
    assert np.std(err) < 0.05
