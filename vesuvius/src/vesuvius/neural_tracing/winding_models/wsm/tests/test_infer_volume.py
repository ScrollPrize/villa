"""Focused tests for Atlas v2/v3/v15 checkpoint loading, CT normalization, and volume inference."""
from __future__ import annotations

import math
import sqlite3

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, create_group, open_zarr

from vesuvius.neural_tracing.winding_models.wsm import infer_volume as IV
from vesuvius.neural_tracing.winding_models.wsm.model import (
    DEFAULT_CT_NORM,
    AtlasV9Model,
    normalize_ct,
)


def test_normalize_ct_and_infer_training_parity(tmp_path):
    rng = np.random.default_rng(1234)
    ct_u8 = rng.integers(20, 220, size=(2, 32, 32, 32), dtype=np.uint8)
    ct_u8[0, :, :, :16] = 0
    ct_u16 = ct_u8.astype(np.uint16) * np.uint16(257)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_u8 = normalize_ct(torch.from_numpy(ct_u8).to(dev), mode="zscore_nonzero")
    n_u16 = normalize_ct(torch.from_numpy(ct_u16).to(dev), mode="zscore_nonzero")
    assert n_u8.shape == (2, 1, 32, 32, 32)
    fg0 = torch.from_numpy(ct_u8[0] > 0).to(dev)
    assert float(n_u8[0, 0][~fg0].abs().max()) == 0.0
    assert float((n_u8 - n_u16).abs().max()) < 1e-4

    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=4, ct_norm=DEFAULT_CT_NORM).to(dev).eval()
    with torch.no_grad():
        train_out = net(torch.from_numpy(ct_u8).to(dev))
    inf_u8 = IV.predict_tile_batch(net, ct_u8, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)
    inf_u16 = IV.predict_tile_batch(net, ct_u16, dev, use_bf16=False, q_half_res=False, emit_tifxyz=True)

    train_band_u8 = np.clip(np.rint(train_out["band"].float().sigmoid()[:, 0].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(inf_u8["band_u8"], train_band_u8)
    np.testing.assert_allclose(inf_u8["Q"], train_out["Q"].float().cpu().numpy(), atol=1e-5)
    np.testing.assert_allclose(inf_u8["Q"], inf_u16["Q"], atol=1e-4)

    # Checkpoint cfg ct_norm roundtrip + legacy wsm_v2 fallback ("zscore")
    ckpt_new = tmp_path / "new.pt"
    torch.save({"step": 10, "cfg": {"pooled_phasor_grid": 4, "ct_norm": "zscore_nonzero"}, "ema_model": net.state_dict()}, ckpt_new)
    loaded_new, meta_new = IV.load_atlas_checkpoint(ckpt_new, torch.device("cpu"))
    assert loaded_new.ct_norm == "zscore_nonzero" and meta_new["ct_norm"] == "zscore_nonzero"

    ckpt_legacy = tmp_path / "legacy.pt"
    torch.save({"step": 25000, "cfg": {"pooled_phasor_grid": 4}, "ema_model": net.state_dict()}, ckpt_legacy)
    loaded_old, meta_old = IV.load_atlas_checkpoint(ckpt_legacy, torch.device("cpu"))
    assert loaded_old.ct_norm == "zscore" and meta_old["ct_norm"] == "zscore"


def test_load_atlas_checkpoint_with_sheet_snap_head(tmp_path):
    torch.manual_seed(0)
    cfg = {
        "side": 32,
        "pooled_phasor_grid": 8,
        "pooled_phasor_max_turns": 0.55,
        "channels_last_3d": False,
        "phase_snap_width": 4,
        "phase_snap_max_turns": 0.3,
    }
    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8, phase_snap_width=4)
    torch.nn.init.normal_(net.heads["snap"].out_proj.weight, std=0.5)
    ckpt_path = tmp_path / "snap.pt"
    torch.save({"step": 1, "cfg": cfg, "ema_model": net.state_dict()}, ckpt_path)

    model, _ = IV.load_atlas_checkpoint(ckpt_path, torch.device("cpu"))
    assert "snap" in model.heads
    ct = np.random.default_rng(0).integers(20, 220, size=(1, 32, 32, 32), dtype=np.uint8)
    tile = IV.predict_tile_batch(model, ct, torch.device("cpu"), use_bf16=False)
    with torch.no_grad():
        out = model(torch.from_numpy(ct)[:, None])
    snap96 = torch.nn.functional.avg_pool3d(out["snap_192"].float(), 2, 2)[0, 0]
    pre96 = (out["base_96"].float() + out["phasor_delta_96"].float())[0, 0]
    assert np.allclose(tile["phi_96"][0], (pre96 + snap96).numpy(), atol=1e-5)


def test_infer_volume_smoke_and_int8_q(tmp_path):
    zpath = tmp_path / "vol.zarr"
    create_group(zpath, version=2)
    ct = np.random.default_rng(7).integers(30, 210, size=(32, 32, 32), dtype=np.uint8)
    w = ZarrWriter.create(zpath / "0", shape=ct.shape, chunks=(32, 32, 32), dtype="uint8", version=2)
    w[:] = ct

    net = AtlasV9Model(init_backbone="none", pooled_phasor_grid=8)
    ckpt_path = tmp_path / "v2_smoke.pt"
    torch.save(
        {
            "step": 100,
            "cfg": {"side": 32, "pooled_phasor_grid": 8, "pooled_phasor_max_turns": 0.55, "channels_last_3d": False},
            "ema_model": net.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "out_infer"
    summary = IV.run_volume_inference(
        volume=str(zpath),
        out_dir=out_dir,
        ckpt=ckpt_path,
        volume_scale=0,
        side=32,
        overlap=8,
        chunk_size=32,
        q_dtype="int8",
        gpus=[],
        fp32=True,
        emit_tifxyz=False,
    )
    assert summary["stage2_sync"]["n_active_tiles"] >= 1
    q_arr = open_zarr(out_dir / "fields.zarr" / "Q")[:]
    assert q_arr.dtype == np.int8 and q_arr.shape[0] == 5


def test_median_phase_preserves_supported_crossings():
    base = torch.linspace(-0.7, 0.7, 32).expand(8, 8, 32).contiguous()
    views = [base - 0.12, base + 0.04, base + 0.08]
    bands = [torch.ones_like(base)] * 3
    qs = [torch.zeros(5, *base.shape)] * 3
    b, q, mean = IV._fuse_tta_views_single(views, bands, qs)
    bm, qm, median = IV._fuse_tta_views_single(views, bands, qs, median_phase=True)
    assert torch.equal(b, bm) and torch.equal(q, qm)
    assert not torch.equal(mean, median)


def _ring_tiles(raw, *, side=192, radius=600.0, centre=(2000.0, 2000.0), g_step=8):
    """Tiles on a ring around the umbilicus, binned unit gradients pointing inward where raw is +1."""
    n_bin = (side // 2) // g_step
    centres = (np.arange(n_bin) + 0.5) * (2 * g_step)
    specs, grads = [], []
    for i, r_i in enumerate(raw):
        ang = 2.0 * math.pi * i / len(raw)
        oy = int(round(centre[0] + radius * math.sin(ang) - side / 2))
        ox = int(round(centre[1] + radius * math.cos(ang) - side / 2))
        specs.append(IV.TileSpec(idx=i, grid_zyx=(0, 0, i), origin_zyx=(0, oy, ox), valid_shape_zyx=(side, side, side)))
        ry = oy - centre[0] + centres[:, None]
        rx = ox - centre[1] + centres[None, :]
        r = np.hypot(ry, rx)
        grads.append(((-r_i * ry / r).astype(np.float32), (-r_i * rx / r).astype(np.float32), np.ones((n_bin, n_bin), np.float32)))
    return specs, grads


def test_tile_radial_votes_read_inward_and_outward_phase():
    raw = np.array([1, -1, 1, -1, 1, 1, 1, 1])
    specs, grads = _ring_tiles(raw)
    outward, weight = IV._tile_radial_votes(specs, grads, (2000.0, 2000.0), side=192, g_step=8)
    # one bin is a unit gradient, so a tile counts its 12 by 12 bins and its cosine is -1 inward and 1 outward
    assert np.all(weight == 144.0) and outward / weight == pytest.approx(-raw.astype(np.float64))
    # a tile without gradient bins, or with every bin within min_radius of the umbilicus, has no weight
    grads[0] = None
    assert IV._tile_radial_votes(specs, grads, (2000.0, 2000.0), side=192, g_step=8)[1][0] == 0.0
    assert not IV._tile_radial_votes(specs, grads, (2000.0, 2000.0), side=192, g_step=8, min_radius=1000.0)[1].any()


@pytest.mark.parametrize("raw", [[1, 1, 1, 1, 1], [1, 1, -1, 1, 1], [-1, 1, -1, -1, 1], [-1, 1, -1, -1, -1]])
@pytest.mark.parametrize("side_x", [1e5, -1e5])
@pytest.mark.parametrize("flat, noise", [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_stage2_phase_grows_towards_the_umbilicus(tmp_path, raw, side_x, flat, noise):
    # cached tiles of one ramp, each written in either direction. Whatever tile the solve starts from, the stored
    # phase grows towards the umbilicus, and signs and offsets put every tile on the same ramp. With flat the
    # overlap of tiles 2 and 3 has next to no slope and no band, so it gives no sign edge and only links the halves,
    # also when noise a wrap high hides that their phases meet there.
    s2, step = 96, 77
    _, yy, xx = np.meshgrid(np.arange(s2), np.arange(s2), np.arange(s2), indexing="ij")
    specs, ramps = [], []
    for t, s in enumerate(raw):
        g = xx + step * t
        phi = 0.15 * g - 0.147 * np.clip(g - 3 * step, 0, s2 - step) * flat + 0.3
        ramps.append(phi)
        band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2) * 255.0
        if flat and t in (2, 3):
            wave = 0.016 * np.sin(0.25 * yy) * (1 if t == 2 else -1) + noise * np.random.default_rng(t).normal(size=phi.shape)
            phi = phi + wave * ((g >= 3 * step) & (g < 2 * step + s2))
        if flat and t == 3:
            band[:, :, : s2 - step] = 0.0
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", (s * phi + 1.7 * t).astype(np.float32), band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=(0, 0, t), origin_zyx=(0, 0, 2 * step * t), valid_shape_zyx=(192, 192, 192)))
    out = IV.run_stage2_phase_sync(specs, tmp_path, side=192, overlap=38, umbilicus_yx=(96.0, side_x), sync_workers=1)
    signs = np.array([out["signs"][str(t)] for t in range(len(raw))])
    grows = 1 if side_x > 0 else -1
    assert np.array_equal(signs * np.array(raw), np.full(len(raw), grows))
    assert out["z2_stats"]["orientation_rule"] == "umbilicus" and out["z2_stats"]["radial_vote"] < -0.9
    assert out["z2_stats"]["tile_sets"] == 1 and out["z2_stats"]["edges"] == len(raw) - 1 - flat
    shift = [
        float(np.median(signs[t] * IV._load_phase_tile(tmp_path / f"t{t:07d}.bin")[0] + out["offsets"][str(t)] - grows * ramps[t]))
        for t in range(len(raw))
    ]
    assert np.ptp(shift) < 0.1, shift


def _two_slab_scroll(raw):
    """Cached 3 by 3 tiles of two far apart Z slabs of a round scroll, tile t written in the direction raw[t]."""
    s2, step = 96, 77
    _, yy, xx = np.meshgrid(np.arange(s2), np.arange(s2), np.arange(s2), indexing="ij")
    specs, tiles = [], []
    for t, s in enumerate(raw):
        i, j = divmod(t % 9, 3)
        phi = 20.0 - 0.12 * np.hypot(yy + step * i - 125.0, xx + step * j - 125.0)
        tiles.append((phi, s, 0.0))
        specs.append(((5 * (t // 9), i, j), (1000 * (t // 9), 2 * step * i, 2 * step * j)))
    return specs, tiles


def _two_ramp_rows(raw):
    """Cached tiles of two far apart rows of three, one ramp each, with the band of each last tile 0.3 wraps off."""
    s2, step = 96, 77
    _, yy, xx = np.meshgrid(np.arange(s2), np.arange(s2), np.arange(s2), indexing="ij")
    specs, tiles = [], []
    for t, s in enumerate(raw):
        i = t % 3
        tiles.append((0.11 * (xx + step * i) + 0.02 * yy + 0.3, s, 0.3 if i == 2 else 0.0))
        specs.append(((5 * (t // 3), 0, i), (1000 * (t // 3), 0, 2 * step * i)))
    return specs, tiles


@pytest.mark.parametrize(
    "crop, raw, umbilicus",
    [
        (_two_slab_scroll, [1] + [-1] * 8 + [1] * 9, None),
        (_two_ramp_rows, [1, 1, 1, -1, -1, -1], (96.0, 1e5)),
        (_two_ramp_rows, [1, 1, 1, 1, -1, 1], (96.0, -1e5)),
    ],
)
def test_stage2_orients_a_set_without_changing_the_solve(tmp_path, monkeypatch, crop, raw, umbilicus):
    # turning one set must not move the umbilicus estimate, the branch cut or the rounded offsets of any set
    specs = []
    for t, ((grid, origin), (phi, s, ridge)) in enumerate(zip(*crop(raw))):
        band = np.exp(-0.5 * ((phi - ridge - np.round(phi - ridge)) / 0.1) ** 2) * 255.0
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", (s * phi + 1.7 * t).astype(np.float32), band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=grid, origin_zyx=origin, valid_shape_zyx=(192, 192, 192)))
    kw = dict(side=192, overlap=38, umbilicus_yx=umbilicus, sync_workers=1)
    out = IV.run_stage2_phase_sync(specs, tmp_path, **kw)
    monkeypatch.setattr(IV, "_tile_set_flips", lambda signs, sets, radial=None: (np.ones(len(signs), np.int8), {}))
    solved = IV.run_stage2_phase_sync(specs, tmp_path, **kw)
    assert out["umbilicus_curve"] == solved["umbilicus_curve"] and out["offset_stats"] == solved["offset_stats"]

    def written(sync):
        # sign and offset the writer applies to each tile
        ids = [str(t) for t in range(len(raw))]
        return np.array([sync["signs"][t] for t in ids]), np.array([sync["offsets"][t] + sync["c_global"] for t in ids])

    (signs, offsets), (signs0, offsets0) = written(out), written(solved)
    flips = (signs * signs0).reshape(2, -1)
    assert np.all(flips == flips[:, :1])  # one flip per set
    assert offsets == pytest.approx(signs * signs0 * offsets0, abs=1e-12)
    # raw is the direction towards the axis for the slabs and along x for the rows, so every tile ends inward
    assert np.array_equal(signs * np.array(raw), np.full(len(raw), -1 if umbilicus and umbilicus[1] < 0 else 1))


@pytest.mark.parametrize("raw", [[1, -1, -1, 1], [1, -1, -1, -1, 1]])
@pytest.mark.parametrize("bars", [[0], [3], [0, 2], []])
def test_stage2_turns_tiles_with_a_thin_contact_together(tmp_path, monkeypatch, raw, bars):
    # Tiles of one ramp whose last tile shares only bars of foreground one voxel wide with its neighbour, too little for
    # the solve but blended by the writer, each with the solved phases that many wraps apart. Whatever they are, all
    # tiles turn together. Without a bar the last tile stays as the model wrote it.
    s2, step, last = 96, 77, len(raw) - 1
    ramp = 0.125 * np.broadcast_to(np.arange(s2 + step * last), (s2, s2, s2 + step * last))
    specs = []
    for t, s in enumerate(raw):
        phi = ramp[:, :, step * t : step * t + s2]
        band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2) * 255.0
        phi = s * phi + 5 * (t == last - 1)
        fg = np.ones(phi.shape, bool)
        if t >= last - 1:
            shared = np.s_[:, :, step:] if t == last - 1 else np.s_[:, :, : s2 - step]
            fg[shared] = False
            for k, wraps in enumerate(bars):
                fg[shared][48, 30 + 30 * k] = True
                phi[shared][48, 30 + 30 * k] += wraps * (t == last)
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", np.where(fg, phi, 40.0).astype(np.float32), band, fg)
        specs.append(IV.TileSpec(idx=t, grid_zyx=(0, 0, t), origin_zyx=(0, 0, 2 * step * t), valid_shape_zyx=(192, 192, 192)))
    # an umbilicus along y says nothing about a ramp along x, so the tile majority decides
    kw = dict(side=192, overlap=38, umbilicus_yx=(1e5, 96.0), sync_workers=1)
    out = IV.run_stage2_phase_sync(specs, tmp_path, **kw)
    monkeypatch.setattr(IV, "_tile_set_flips", lambda signs, sets, radial=None: (np.ones(len(signs), np.int8), {}))
    solved = IV.run_stage2_phase_sync(specs, tmp_path, **kw)

    def written(sync, t):
        phi = IV._load_phase_tile(tmp_path / f"t{t:07d}.bin")[0]
        return sync["signs"][str(t)] * phi + sync["offsets"][str(t)] + sync["c_global"]

    for k, wraps in enumerate(bars):
        apart = written(solved, last - 1)[48, 30 + 30 * k, step:] - written(solved, last)[48, 30 + 30 * k, : s2 - step]
        assert np.abs(np.abs(apart) - wraps).max() < 0.02
    assert out["z2_stats"]["orientation_rule"] == "tile_majority" and out["z2_stats"]["tile_sets"] == (1 if bars else 2)
    for t in range(len(raw)):
        flip = -1 if sum(raw if bars else raw[:last]) < 0 and (bars or t < last) else 1
        assert np.abs(written(out, t) - flip * written(solved, t)).max() < 1e-5


@pytest.mark.parametrize("overlap, sets", [(4, 1), (0, 1), (-2, 3)])
def test_stage2_turns_tiles_that_touch_together(tmp_path, overlap, sets):
    # Tiles that overlap by 2 voxels at half resolution, less than the solve looks at, that only touch, or that leave a gap
    # of one voxel. The writer joins the first two, so there the tiles have to turn together.
    phi = 0.1 * np.broadcast_to(np.arange(96), (96, 96, 96)).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2) * 255.0
    specs = []
    for t, s in enumerate([1, -1, 1]):
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", s * phi, band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=(0, 0, t), origin_zyx=(0, 0, (192 - overlap) * t), valid_shape_zyx=(192, 192, 192)))
    out = IV.run_stage2_phase_sync(specs, tmp_path, side=192, overlap=overlap, umbilicus_yx=(96.0, 1e5), sync_workers=1)
    assert out["z2_stats"]["edges"] == 0 and out["z2_stats"]["tile_sets"] == sets
    assert list(out["signs"].values()) == ([1, 1, 1] if sets == 1 else [1, -1, 1])


def test_stage2_reads_every_tile_once(tmp_path, monkeypatch):
    # A grid whose overlaps are too narrow for the solve. Every pair is checked for contact, with the tiles the pass over
    # the pairs already holds.
    phi = 0.1 * np.broadcast_to(np.arange(96), (96, 96, 96)).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2) * 255.0
    specs, read = [], []
    for t, g in enumerate(np.ndindex(2, 2, 2)):
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", (-1) ** t * phi, band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=g, origin_zyx=tuple(188 * v for v in g), valid_shape_zyx=(192, 192, 192)))
    load = IV._load_phase_tile
    monkeypatch.setattr(IV, "_load_phase_tile", lambda path: read.append(path.name) or load(path))
    out = IV.run_stage2_phase_sync(specs, tmp_path, side=192, overlap=4, umbilicus_yx=(96.0, 1e5), sync_workers=1)
    assert out["z2_stats"]["edges"] == 0 and out["z2_stats"]["tile_sets"] == 1
    assert sorted(read) == [f"t{t:07d}.bin" for t in range(8)]


def test_stage2_workers_find_the_same_contacts(tmp_path):
    # 64 small tiles in four slabs, enough for one process per slab. Their overlaps are too narrow for the solve, a pair
    # across two slabs belongs to one worker only, and every contact has to come back from it.
    rng = np.random.default_rng(3)
    phi = 0.1 * np.broadcast_to(np.arange(24), (24, 24, 24)).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.18) ** 2) * 255.0
    specs = []
    for t, g in enumerate(np.ndindex(4, 4, 4)):
        IV._save_phase_tile(tmp_path / f"t{t:07d}.bin", rng.choice([-1, 1]) * phi, band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=g, origin_zyx=tuple(44 * v for v in g), valid_shape_zyx=(48, 48, 48)))
    one, four = (
        IV.run_stage2_phase_sync(specs, tmp_path, side=48, overlap=4, umbilicus_yx=(24.0, 1e5), sync_workers=n) for n in (1, 4)
    )
    assert one["z2_stats"]["edges"] == 0 and one["z2_stats"]["tile_sets"] == four["z2_stats"]["tile_sets"] == 1
    assert one["signs"] == four["signs"] and one["offsets"] == four["offsets"]


@pytest.mark.parametrize("gap, meets", [((0, 0, 1), True), ((1, 1, 1), True), ((0, 0, 0), True), ((0, 0, 2), False), ((2, 1, 0), False)])
@pytest.mark.parametrize("origin", [(0, 0, 0), (0, 0, 6), (6, 6, 6), (-3, 5, 7)])
def test_foreground_touches(gap, meets, origin):
    # one foreground voxel in each of two tiles of 8 voxels, the second tile at origin, the voxels gap apart
    n = 0
    for v in np.ndindex(8, 8, 8):
        w = tuple(v[a] + gap[a] - origin[a] for a in range(3))
        if min(w) < 0 or max(w) > 7:
            continue
        i, j = np.zeros((2, 8, 8, 8), bool)
        i[v] = j[w] = True
        assert IV._foreground_touches(i, (0, 0, 0), j, origin) == meets
        assert IV._foreground_touches(j, origin, i, (0, 0, 0)) == meets
        n += 1
    assert n


def test_sheet_graph_keeps_the_signs_of_the_solve(tmp_path, monkeypatch):
    # A row of tiles along y with the sheets across x, and one verso fiber along y that lies 0.4138 wraps before its sheet.
    # The graph moves the fiber along the growing phase, so with the turned signs it would miss that sheet.
    from vesuvius.neural_tracing.winding_models.wsm import sheet_graph_sync as SGS

    s2, step, raw = 96, 77, [1, -1, -1, -1]
    (tmp_path / "tiles").mkdir()
    phi = 0.1 * np.broadcast_to(np.arange(s2), (s2, s2, s2)).astype(np.float32)
    band = np.exp(-0.5 * ((phi - np.round(phi)) / 0.12) ** 2) * 255.0
    specs = []
    for t, s in enumerate(raw):
        IV._save_phase_tile(tmp_path / "tiles" / f"t{t:07d}.bin", s * phi, band, np.ones(phi.shape, bool))
        specs.append(IV.TileSpec(idx=t, grid_zyx=(0, t, 0), origin_zyx=(0, 2 * step * t, 0), valid_shape_zyx=(192, 192, 192)))
    shape = (192, 192 + 2 * step * 3, 192)
    q = np.zeros((5, *(v // 2 for v in shape)), dtype=np.int8)
    q[:2] = -42  # the normal points along x
    ZarrWriter.create(str(tmp_path / "Q"), shape=q.shape, chunks=q.shape, dtype="int8", version=2, overwrite=True)[:] = q
    y = np.arange(8, q.shape[2] - 8, 0.5)
    fiber = 8.0 * np.stack([np.full(y.shape, 40 - 4.138), y, np.full(y.shape, 48.0)], axis=-1) + 3.5  # x, y, z at scale 0
    con = sqlite3.connect(tmp_path / "fibers.afv")
    con.execute("CREATE TABLE fibers (id INTEGER, family TEXT, min_z REAL, max_z REAL, length REAL)")
    con.execute("CREATE TABLE blocks (fiber_id INTEGER, first_segment INTEGER, points BLOB)")
    con.execute("INSERT INTO fibers VALUES (1, 'V', ?, ?, 2500.0)", (fiber[0, 2], fiber[0, 2]))
    con.execute("INSERT INTO blocks VALUES (1, 0, ?)", (fiber.astype(np.float64).tobytes(),))
    con.commit()
    con.close()

    def run(name):
        sync = IV.run_stage2_phase_sync(specs, tmp_path / "tiles", side=192, overlap=38, umbilicus_yx=(1e5, 96.0), sync_workers=1)
        stats = SGS.reconstruct_sheet_graph_phase_zarr(
            specs, sync, tmp_path / "tiles", tmp_path / "Q", tmp_path / name, vol_shape=shape, side=192, overlap=38,
            umbilicus_yx=(1e5, 96.0), afv_path=tmp_path / "fibers.afv", work_dir=tmp_path / f"{name}_work", workers=1,
        )
        return sync, stats, np.asarray(open_zarr(str(tmp_path / name))[:])

    sync, stats, phase = run("turned")
    assert list(sync["signs"].values()) == [-1, 1, 1, 1] and list(sync["solved_signs"].values()) == raw
    monkeypatch.setattr(IV, "_tile_set_flips", lambda signs, sets, radial=None: (np.ones(len(signs), np.int8), {}))
    _, stats_solved, phase_solved = run("solved")
    assert stats["afv_V_stars"] == stats_solved["afv_V_stars"] > 0
    assert np.ptp(phase) > 8 and np.array_equal(phase, phase_solved)
