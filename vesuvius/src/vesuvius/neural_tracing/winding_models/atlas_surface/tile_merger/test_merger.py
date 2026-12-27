"""Unit and GPU smoke tests for the 3x3x3 unblended Tile Merger."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger import (
    MERGER_IN_CHANNELS,
    TileMergerNet,
    align_block_tiles,
    corrupt_block_tiles,
    pack_block_features,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.block_index import (
    unify_window_wrap_ids,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.dataset import (
    apply_oh_to_block_tiles,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.extract_tiles import (
    load_cached_tile,
    save_cached_tile,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.losses import (
    evaluate_merger_field,
    merger_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.ops import (
    NUM_TILES,
    compute_clean_reference,
    compute_tile_agreement_torch,
    tile_grid_coords,
    tile_linear_index,
)


def _make_synthetic_block(tile_side=32, tile_stride=24, spacing=6.0, seed=0):
    """Create a 3x3x3 grid of synthetic planar-wrap tiles with random per-tile signs & offsets."""
    rng = np.random.default_rng(seed)
    full = tile_side + 2 * tile_stride  # e.g. 80
    z = np.arange(full, dtype=np.float32)[:, None, None]
    phi_true = np.broadcast_to((z - 10.0) / spacing, (full, full, full)).copy()
    # Band peaks on integer planes
    dist = np.abs(phi_true - np.rint(phi_true)) * spacing
    band_true = np.clip(1.0 - dist / 2.5, 0.0, 1.0).astype(np.float32)
    q_true = np.zeros((5, full, full, full), dtype=np.float32)
    q_true[0] = 2.0 / 3.0  # normal along Z: Q_zz = 1 - 1/3 = 2/3, Q_yy = -1/3
    q_true[1] = -1.0 / 3.0
    ct_true = rng.integers(50, 220, size=(full, full, full), dtype=np.uint8)

    phi_tiles = np.zeros((NUM_TILES, tile_side, tile_side, tile_side), dtype=np.float32)
    band_tiles = np.zeros((NUM_TILES, tile_side, tile_side, tile_side), dtype=np.float32)
    q_tiles = np.zeros((NUM_TILES, 5, tile_side, tile_side, tile_side), dtype=np.float32)
    ct_tiles = np.zeros((NUM_TILES, tile_side, tile_side, tile_side), dtype=np.uint8)
    present = np.ones((NUM_TILES,), dtype=bool)
    true_signs = rng.choice([-1, 1], size=NUM_TILES).astype(np.int8)
    true_offsets = rng.integers(-8, 9, size=NUM_TILES).astype(np.int32)

    for ti in range(NUM_TILES):
        gz, gy, gx = tile_grid_coords(ti)
        z0, y0, x0 = gz * tile_stride, gy * tile_stride, gx * tile_stride
        sl = (slice(z0, z0 + tile_side), slice(y0, y0 + tile_side), slice(x0, x0 + tile_side))
        phi_tiles[ti] = true_signs[ti] * phi_true[sl] + true_offsets[ti]
        band_tiles[ti] = band_true[sl]
        q_tiles[ti] = q_true[(slice(None), *sl)]
        ct_tiles[ti] = ct_true[sl]

    return phi_true, phi_tiles, band_tiles, q_tiles, ct_tiles, present


def test_unify_window_wrap_ids_handles_sign_flips_and_offsets():
    # Three overlapping windows covering wraps 0..5 with flipped sign on window 1 and shifted offset on window 2
    w0 = {"wrap_ids": {"10": 0, "11": 1, "12": 2}}
    w1 = {"wrap_ids": {"11": 7, "12": 6, "13": 5, "14": 4}}  # -k + 8
    w2 = {"wrap_ids": {"13": 10, "14": 11, "15": 12}}       # +k + 7
    unified, stats = unify_window_wrap_ids([w0, w1, w2], anchor_window=w0)
    assert stats["n_unified_windows"] == 3
    assert stats["conflicts"] == 0
    assert unified == {"10": 0, "11": 1, "12": 2, "13": 3, "14": 4, "15": 5}


def test_align_block_tiles_recovers_exact_global_field():
    phi_true, phi_tiles, band_tiles, q_tiles, ct_tiles, present = _make_synthetic_block()
    signs, offsets, conf, k0 = align_block_tiles(
        phi_tiles, band_tiles, ct_tiles, present, tile_side=32, tile_stride=24
    )
    assert (conf > 0.5).all()
    phi_al = signs[:, None, None, None] * phi_tiles + offsets[:, None, None, None]
    packed = pack_block_features(
        torch.from_numpy(phi_al),
        torch.from_numpy(band_tiles),
        torch.from_numpy(q_tiles),
        torch.from_numpy(ct_tiles),
        torch.from_numpy(present),
        torch.from_numpy(conf),
        tile_side=32,
        tile_stride=24,
    )
    assert packed["x"].shape == (MERGER_IN_CHANNELS, 80, 80, 80)
    # Zero disagreement across all 27 tiles once locally aligned
    assert packed["x"][17].max().item() < 1e-5   # max_abs_diff
    assert packed["x"][19].min().item() > 0.999  # R_tiles
    # Check global phase matches phi_true up to single sign + integer shift
    p = packed["phi_ref"][0].numpy()
    err_pos = np.abs((p - phi_true) - np.rint(np.median(p - phi_true))).max()
    err_neg = np.abs((p + phi_true) - np.rint(np.median(p + phi_true))).max()
    assert min(err_pos, err_neg) < 1e-4


def test_corrupt_block_tiles_lights_up_conflict_channels():
    _, phi_tiles, band_tiles, q_tiles, ct_tiles, present = _make_synthetic_block()
    signs, offsets, conf, _ = align_block_tiles(
        phi_tiles, band_tiles, ct_tiles, present, tile_side=32, tile_stride=24
    )
    phi_al = signs[:, None, None, None] * phi_tiles + offsets[:, None, None, None]
    rng = np.random.default_rng(42)
    phi_c, band_c, pres_c, conf_c, corr_t = corrupt_block_tiles(
        phi_al, band_tiles, ct_tiles, present, conf, rng, p_corrupt=1.0, max_corrupt_tiles=3
    )
    assert corr_t.sum() >= 1
    packed = pack_block_features(
        torch.from_numpy(phi_c),
        torch.from_numpy(band_c),
        torch.from_numpy(q_tiles),
        torch.from_numpy(ct_tiles),
        torch.from_numpy(pres_c),
        torch.from_numpy(conf_c),
        tile_side=32,
        tile_stride=24,
        corrupted_tile=torch.from_numpy(corr_t),
    )
    assert packed["corrupted_mask"].any()
    assert packed["x"][17].max().item() > 0.25  # max_abs_diff lights up on corrupted seam!
    # Single-tile interiors must NEVER be pinned by agree_mask!
    single_tile = packed["valid_mask"] & (~packed["overlap_mask"])
    assert single_tile.any()
    assert not (packed["agree_mask"] & single_tile).any()


def test_fit_block_gt_gauge_avoids_even_median_cliff():
    from vesuvius.neural_tracing.winding_models.atlas_surface.tile_merger.losses import fit_block_gt_gauge
    # Reproduces cube0's exact 4-sheet values: [5.997, 7.957, 7.881, 7.270] -> k must stay +8 (2 inliers vs 1)!
    phi = torch.zeros((1, 1, 16, 16, 16), dtype=torch.float32)
    phi[0, 0, 2] = 7.997   # wid=2 -> diff=5.997
    phi[0, 0, 5] = 7.957   # wid=0 -> diff=7.957
    phi[0, 0, 8] = 9.881   # wid=2 -> diff=7.881
    phi[0, 0, 11] = 8.270  # wid=1 -> diff=7.270
    pts = torch.full((4, 4, 3), 16.0)
    for i, z in enumerate((2, 5, 8, 11)):
        pts[i, :, 0] = z * 2.0 + 0.5
    val = torch.ones((4, 4), dtype=torch.bool)
    cidx = torch.zeros((4,), dtype=torch.long)
    wids = torch.tensor([2, 0, 2, 1], dtype=torch.long)
    s, k, ok = fit_block_gt_gauge(phi, pts, val, cidx, wids, coord_shape=(32, 32, 32))
    assert bool(ok[0]) and s[0].item() == 1.0 and k[0].item() == 8.0


def test_dense_restore_loss_supervises_corrupted_interior_and_healthy_seam_separately():
    # Smooth linear phase field along Z (`phi_clean[z] = z * 0.1`)
    z = torch.arange(16, dtype=torch.float32).view(1, 1, 16, 1, 1).expand(1, 1, 16, 16, 16)
    phi_clean = z * 0.1
    phi_in = phi_clean.clone()
    # Corrupted tile owns z >= 8 (shifted by -1.0); healthy tile owns z < 8; overlap covers z in [6, 10)
    phi_in[:, :, 8:, :, :] -= 1.0
    delta = torch.zeros_like(phi_clean, requires_grad=True)
    # Give healthy seam a bad -0.3 blue halo to verify `l_restore_seam_zero` pushes it back to 0!
    with torch.no_grad():
        delta[:, :, 6:8, :, :] = -0.3
    phi_merged = phi_in + delta
    valid_m = torch.ones((1, 1, 16, 16, 16), dtype=torch.bool)
    ov_m = torch.zeros_like(valid_m)
    ov_m[:, :, 6:10, :, :] = True
    agree_m = torch.zeros_like(valid_m)
    corr_m = torch.zeros_like(valid_m)
    corr_m[:, :, 6:, :, :] = True  # entire corrupted tile footprint including healthy half [6, 8)
    clean_rel = torch.ones_like(valid_m)
    # Mark x < 4 as pre-existing real Pass-1 conflict (`clean_reliable = False`)
    clean_rel[:, :, :, :, :4] = False

    empty_pts = torch.zeros((0, 4, 3), dtype=torch.float32)
    loss, m = merger_loss(
        phi_merged, delta, phi_clean, valid_m, ov_m, agree_m, corr_m,
        empty_pts, empty_pts, torch.zeros((0, 4), dtype=torch.bool),
        torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long),
        phi_ref_in=phi_in,
        clean_reliable=clean_rel,
        coord_shape=(32, 32, 32),
    )
    assert m["restore_loss"].item() > 0.5
    assert m["restore_seam_loss"].item() > 0.1
    loss.backward()
    # Corrupted interior (z >= 10, x >= 4): grad must pull delta POSITIVE (+1.0)
    assert delta.grad[:, :, 10:, :, 4:].mean().item() < -1e-4
    # Healthy seam side (z in [6, 8), x >= 4) currently at -0.3: grad must pull delta UP toward 0!
    assert delta.grad[:, :, 6:8, :, 4:].mean().item() < -1e-4

    # Verify `l_lap` on `phi_merged` is EXACTLY ZERO when delta fixes the step cliff!
    delta_exact = torch.zeros_like(phi_clean)
    delta_exact[:, :, 8:, :, :] = 1.0
    _, m_exact = merger_loss(
        phi_in + delta_exact, delta_exact, phi_clean, valid_m, ov_m, agree_m, corr_m,
        empty_pts, empty_pts, torch.zeros((0, 4), dtype=torch.bool),
        torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long),
        phi_ref_in=phi_in,
        clean_reliable=clean_rel,
        coord_shape=(32, 32, 32),
    )
    assert m_exact["lap_loss"].item() == 0.0
    assert m_exact["restore_loss"].item() == 0.0
    assert m_exact["restore_seam_loss"].item() == 0.0


def test_live_tile_agreement_identifies_slipped_outlier_tile():
    _, phi_tiles, band_tiles, q_tiles, ct_tiles, present = _make_synthetic_block()
    signs, offsets, _, _ = align_block_tiles(
        phi_tiles, band_tiles, ct_tiles, present, tile_side=32, tile_stride=24
    )
    phi_al = signs[:, None, None, None] * phi_tiles + offsets[:, None, None, None]
    # Slip the bottom-middle tile (1, 2, 1) by -1.0
    bad_ti = tile_linear_index(1, 2, 1)
    phi_bad = phi_al.copy()
    phi_bad[bad_ti] -= 1.0
    agree = compute_tile_agreement_torch(
        torch.from_numpy(phi_bad), torch.from_numpy(band_tiles),
        torch.from_numpy(ct_tiles), torch.from_numpy(present),
        tile_side=32, tile_stride=24,
    )
    assert agree[bad_ti].item() < 0.05
    assert agree[tile_linear_index(1, 1, 1)].item() > 0.75
    # And clean_reliable masks out the conflicting region when it's in `phi_clean`!
    _, rel_bad = compute_clean_reference(
        torch.from_numpy(phi_bad), torch.from_numpy(band_tiles),
        torch.from_numpy(ct_tiles), torch.from_numpy(present),
        tile_side=32, tile_stride=24,
    )
    _, rel_clean = compute_clean_reference(
        torch.from_numpy(phi_al), torch.from_numpy(band_tiles),
        torch.from_numpy(ct_tiles), torch.from_numpy(present),
        tile_side=32, tile_stride=24,
    )
    assert rel_clean.float().mean().item() > 0.99
    assert rel_bad.float().mean().item() < 0.96


def test_oh_block_transform_equivariance():
    _, phi_tiles, band_tiles, q_tiles, ct_tiles, present = _make_synthetic_block()
    signs, offsets, conf, _ = align_block_tiles(
        phi_tiles, band_tiles, ct_tiles, present, tile_side=32, tile_stride=24
    )
    phi_al = signs[:, None, None, None] * phi_tiles + offsets[:, None, None, None]
    flips = (True, False, True)
    perm = (2, 0, 1)
    p2, b2, q2, c2, pr2, cf2 = apply_oh_to_block_tiles(phi_al, band_tiles, q_tiles, ct_tiles, present, conf, flips, perm)
    pk1 = pack_block_features(
        torch.from_numpy(phi_al), torch.from_numpy(band_tiles), torch.from_numpy(q_tiles),
        torch.from_numpy(ct_tiles), torch.from_numpy(present), torch.from_numpy(conf),
        tile_side=32, tile_stride=24,
    )
    pk2 = pack_block_features(
        torch.from_numpy(p2), torch.from_numpy(b2), torch.from_numpy(q2),
        torch.from_numpy(c2), torch.from_numpy(pr2), torch.from_numpy(cf2),
        tile_side=32, tile_stride=24,
    )
    from vesuvius.neural_tracing.winding_models.atlas_surface.model import apply_oh_to_vol
    torch.testing.assert_close(apply_oh_to_vol(pk1["phi_ref"], flips, perm), pk2["phi_ref"], atol=1e-5, rtol=0)
    # Live tile_agree channels (ch 4 = conf_ref) must also be O_h-equivariant!
    torch.testing.assert_close(apply_oh_to_vol(pk1["x"][4:5], flips, perm), pk2["x"][4:5], atol=1e-4, rtol=0)


def test_tile_cache_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    phi = rng.normal(0, 3, size=(16, 16, 16)).astype(np.float32)
    band = rng.uniform(0, 1, size=(16, 16, 16)).astype(np.float32)
    q = rng.uniform(-0.6, 0.6, size=(5, 16, 16, 16)).astype(np.float32)
    ct = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    p = tmp_path / "tile.amt1"
    save_cached_tile(p, phi, band, q, ct)
    phi2, band2, q2, ct2 = load_cached_tile(p)
    np.testing.assert_allclose(phi2, phi, atol=1e-2)
    np.testing.assert_allclose(band2, band, atol=1.0 / 254.0)
    np.testing.assert_allclose(q2, q, atol=1.0 / 126.0)
    np.testing.assert_array_equal(ct2, ct)


def test_merger_net_zero_init_and_backward_cpu():
    net = TileMergerNet(widths=(8, 16, 32, 64, 64), attn_depth=2, attn_heads=4, grad_ckpt_top=False)
    x = torch.randn(1, MERGER_IN_CHANNELS, 32, 32, 32)
    phi_ref = torch.randn(1, 1, 32, 32, 32)
    out = net(x, phi_ref)
    # Zero-initialized delta_head -> exact identity at step 0
    assert torch.equal(out["phi_merged"], phi_ref)
    assert out["delta_phi"].abs().max().item() == 0.0

    # Loss & backward pass with synthetic sheets
    pts = torch.full((2, 16, 3), 16.0)
    pts[1, :, 0] += 8.0
    nrm = torch.zeros_like(pts)
    nrm[..., 0] = 1.0
    val = torch.ones((2, 16), dtype=torch.bool)
    cidx = torch.zeros((2,), dtype=torch.long)
    wids = torch.tensor([0, 1], dtype=torch.long)
    valid_m = torch.ones((1, 1, 32, 32, 32), dtype=torch.bool)
    ov_m = valid_m.clone()
    agree_m = valid_m.clone()
    corr_m = torch.zeros_like(valid_m)
    loss, metrics = merger_loss(
        out["phi_merged"], out["delta_phi"], phi_ref, valid_m, ov_m, agree_m, corr_m,
        pts, nrm, val, cidx, wids, coord_shape=(64, 64, 64),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert net.delta_head.weight.grad is not None and net.delta_head.weight.grad.abs().max() > 0

    ev = evaluate_merger_field(out["phi_merged"], ov_m, pts, nrm, val, wids, coord_shape=(64, 64, 64))
    assert "cert_anchor_rec" in ev and "seam_anchor_rec" in ev


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_merger_net_full_224_cuda_forward_backward():
    """Verify full 3x3x3 (`224^3` half-res = `448^3` native) fits easily on the RTX 5090."""
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    net = TileMergerNet(widths=(16, 48, 96, 192, 256), attn_depth=4, grad_ckpt_top=True).to(device)
    net.enable_channels_last_3d()
    x = torch.randn(1, MERGER_IN_CHANNELS, 224, 224, 224, device=device, dtype=torch.bfloat16)
    phi_ref = torch.randn(1, 1, 224, 224, 224, device=device, dtype=torch.float32)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = net(x, phi_ref)
    loss = out["phi_merged"].mean()
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1 << 30)
    print(f"  [224^3 B=1 CUDA peak VRAM = {peak_gb:.2f} GB, params = {sum(p.numel() for p in net.parameters())/1e6:.2f}M]")
    assert out["phi_merged"].shape == (1, 1, 224, 224, 224)
    assert torch.isfinite(out["phi_merged"]).all()
    assert peak_gb < 10.0, f"Unexpectedly high VRAM for 224^3 B=1: {peak_gb:.2f} GB"
