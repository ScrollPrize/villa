import numpy as np
import pytest

from vesuvius.neural_tracing.winding_models.atlas_surface import tiled_stitch
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import (
    _linked_tiles,
    _solve_z2_from_edges,
    _tile_set_flips,
    stitch_tiles_volume,
)


def test_orientation_does_not_depend_on_tile_order():
    rng = np.random.default_rng(0)
    n = 40
    raw = np.ones(n, dtype=np.int64)
    raw[rng.choice(n, 10, replace=False)] = -1  # a quarter of the tiles came out of the network flipped
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if j == i + 1 or rng.random() < 0.2])
    for _ in range(20):
        order = rng.permutation(n)  # tile order[k] of the crop is tile k of the solve
        place = np.argsort(order)
        edges = [(int(place[i]), int(place[j]), int(raw[i] * raw[j]), float(rng.random() + 0.1)) for i, j in pairs]
        signs, _ = _solve_z2_from_edges(n, edges)
        flips, stats = _tile_set_flips(signs, _linked_tiles(n, [e[:2] for e in edges]))
        # every tile ends the way most tiles were written, whichever tile the solve started from
        assert np.array_equal((signs * flips)[place], raw)
        assert stats["majority_frac"] == 0.75 and stats["orientation_rule"] == "tile_majority"


def test_linked_sets_turn_as_a_whole_and_on_their_own():
    signs = np.array([1, -1, -1, -1, 1, 1, 1, -1])
    sets = _linked_tiles(8, [(0, 1), (1, 2), (2, 3), (4, 6), (6, 5)])
    assert len(set(sets.tolist())) == 3 and len(set(sets[:4].tolist())) == 1 and len(set(sets[4:7].tolist())) == 1
    flips, stats = _tile_set_flips(signs, sets)
    assert flips.tolist() == [-1, -1, -1, -1, 1, 1, 1, -1]  # tile 7 overlaps nothing and stays as written
    assert stats["tile_sets"] == 3


@pytest.mark.parametrize("cosine, signs", [(0.3, [-1, -1, 1]), (0.2, [1, 1, -1]), (-0.3, [1, 1, -1])])
def test_clear_radial_vote_goes_before_the_tile_majority(cosine, signs):
    # three linked tiles, two written one way and one the other, whose phase grows outward with this mean cosine
    solved = np.array([1, 1, -1])
    flips, stats = _tile_set_flips(solved, np.zeros(3, dtype=int), (cosine * solved * 5.0, np.full(3, 5.0)))
    assert (solved * flips).tolist() == signs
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


def _as_solved(monkeypatch, tiles):
    """The stitch without the last step that mirrors whole sets."""
    with monkeypatch.context() as m:
        m.setattr(tiled_stitch, "_tile_set_flips", lambda signs, sets, radial=None: (np.ones(len(signs), np.int8), {}))
        return stitch_tiles_volume(tiles, taper_margin_96=4)


def test_stitch_only_mirrors_whole_sets(monkeypatch):
    # two rows of tiles that do not touch, the first with most of its tiles turned against its first tile, both with
    # their band ridges 0.2 wraps off the integers. The alignment puts every ridge on an integer and mirroring one row
    # must leave them there.
    raws = [1, -1, -1, -1], [1, 1, -1, 1]
    tiles = []
    for r, raw in enumerate(raws):
        row, phi = _ramp_tiles(raw)
        for i, (t, s) in enumerate(zip(row, raw)):
            t["origin_96_zyx"] = (0, 100 * r, 20 * i)
            t["phi_96"] = (s * (phi[:, :, 20 * i : 20 * i + 36] + 0.2)).astype(np.float32)
        tiles += row
    out, solved = stitch_tiles_volume(tiles, taper_margin_96=4), _as_solved(monkeypatch, tiles)
    assert solved["c_global"] == pytest.approx(0.2, abs=0.01) and out["c_global"] == solved["c_global"]
    for r, flip in enumerate((-1, 1)):
        row = np.s_[:, 100 * r : 100 * r + 36]
        assert np.array_equal(out["phi_96_aligned"][row], flip * solved["phi_96_aligned"][row])
        assert np.abs(out["phi_96_aligned"][row] - flip * phi).max() < 0.02
    assert out["phi_96_raw"] - out["c_global"] == pytest.approx(out["phi_96_aligned"], abs=1e-5)
    flips = np.array([-1] * 4 + [1] * 4)
    assert np.array_equal(out["signs"], solved["signs"] * flips)
    assert out["offsets"] - out["c_global"] == pytest.approx(flips * (solved["offsets"] - out["c_global"]))


def _reblend(tiles, out):
    """The tiles blended again with the returned signs, offsets and global shift."""
    num, den = np.zeros(out["phi_96_raw"].shape), np.zeros(out["phi_96_raw"].shape)
    for t, s, o in zip(tiles, out["signs"], out["offsets"]):
        lo = np.array(t["origin_96_zyx"]) - out["origin_96_zyx"]
        box = tuple(slice(a, a + n) for a, n in zip(lo, t["phi_96"].shape))
        w = tiled_stitch._raised_cosine_taper_3d(t["phi_96"].shape, margin=4) + 1e-4
        num[box] += w * (s * t["phi_96"] + o)
        den[box] += w
    return num / np.maximum(den, 1e-12) - out["c_global"]


@pytest.mark.parametrize("shift", [0, 3])
@pytest.mark.parametrize("move, turned", [(0, True), (-14, True), (-16, True), (-17, False)])
def test_stitch_turns_connected_tiles_together(monkeypatch, shift, move, turned):
    # Tile 0 shares neither band nor foreground with tile 1, so nothing in the solve ties it to the others, which turn to
    # the way most of them were written. The output still joins them, over an overlap 16 or 2 voxels wide or where their
    # faces touch, so tile 0 turns with them whether their phases agree there or not. Behind a gap it stays as written.
    raw = [1, 1, -1, -1, -1]
    tiles, _ = _ramp_tiles(raw, cut=(1,))
    tiles[0]["phi_96"] = tiles[0]["phi_96"] + np.float32(shift)
    tiles[0]["origin_96_zyx"] = (0, 0, move)
    for i, t in enumerate(tiles):
        t["fg_96"] = np.ones(t["phi_96"].shape, bool)
        t["fg_96"][:, :, slice(20, 36) if i == 0 else slice(0, 16 * (i == 1))] = False
    out, solved = stitch_tiles_volume(tiles, taper_margin_96=4), _as_solved(monkeypatch, tiles)
    assert solved["signs"].tolist() == raw
    assert out["signs"].tolist() == [-1 if turned else 1, -1, 1, 1, 1]
    flip = np.full(out["phi_96_aligned"].shape, -1)
    if not turned:
        flip[:, :, : 20 - move] = 1
    assert np.array_equal(out["phi_96_aligned"], flip * solved["phi_96_aligned"])
    assert _reblend(tiles, out) == pytest.approx(out["phi_96_aligned"], abs=1e-4)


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
