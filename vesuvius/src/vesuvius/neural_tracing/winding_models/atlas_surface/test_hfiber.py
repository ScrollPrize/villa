"""Unit tests for Pure-H fiber sidecar cache, O_h augmentation, and supervision losses."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import (
    _transform_sheet_points,
    collate_v9_batch,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.hfiber_cache import (
    HFiberCache,
    HFiberCacheWriter,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.losses import (
    evaluate_hfiber_cube,
    hfiber_supervision_loss,
)
from vesuvius.neural_tracing.winding_models.atlas_surface.model import normal_to_Q


def test_hfiber_cache_roundtrip_crop_and_layer_override(tmp_path: Path) -> None:
    # Build layer 1 with one horizontal fiber along x at z=40, y=50 (cube-local ZYX)
    xs = np.linspace(-10.0, 200.0, 106, dtype=np.float32)
    fib1 = np.stack([np.full_like(xs, 40.0), np.full_like(xs, 50.0), xs], axis=-1)

    d1 = tmp_path / "layer1"
    w1 = HFiberCacheWriter(d1, metadata={"layer": 1})
    w1.add_cube("PHerc0826", (1000, 2000, 3000), [fib1], gate_ok=True)
    s1 = w1.finalize()
    assert s1["n_cubes"] == 1
    assert s1["n_fibers"] == 1

    # Build layer 2 overriding the same cube with a shifted fiber at z=80
    fib2 = np.stack([np.full_like(xs, 80.0), np.full_like(xs, 60.0), xs], axis=-1)
    d2 = tmp_path / "layer2"
    w2 = HFiberCacheWriter(d2, metadata={"layer": 2})
    w2.add_cube("PHerc0826", (1000, 2000, 3000), [fib2], gate_ok=True)
    w2.finalize()

    # Single layer read with crop offset (10, 5, 12)
    c1 = HFiberCache([d1])
    pts, tans, val = c1.sample_crop("PHerc0826", (1000, 2000, 3000), (10, 5, 12), 192, points_per_fiber=32)
    assert pts.shape == (1, 32, 3)
    assert val.all()
    assert np.allclose(pts[0, :, 0], 30.0, atol=0.1)
    assert np.allclose(pts[0, :, 1], 45.0, atol=0.1)
    assert pts[0, :, 2].min() >= 0.5 and pts[0, :, 2].max() < 191.5
    # Unit tangent along +x -> (0, 0, 1)
    assert np.allclose(tans[0, :, 2], 1.0, atol=0.02)

    # Multi-layer override: layer 2 wins
    c12 = HFiberCache([d1, d2])
    pts2, _, val2 = c12.sample_crop("PHerc0826", (1000, 2000, 3000), (0, 0, 0), 192, points_per_fiber=32)
    assert pts2.shape == (1, 32, 3) and val2.all()
    assert np.allclose(pts2[0, :, 0], 80.0, atol=0.1)

    # Layer 3 with empty/gate-failed entry must NOT clobber valid fibers from layer 2
    d3 = tmp_path / "layer3"
    w3 = HFiberCacheWriter(d3, metadata={"layer": 3})
    w3.add_cube("PHerc0826", (1000, 2000, 3000), [], gate_ok=False)
    w3.add_cube("PHerc0826", (2000, 2000, 3000), [fib1], gate_ok=False)  # non-empty fibers with gate_ok=False!
    w3.finalize()
    c123 = HFiberCache([d1, d2, d3])
    pts3, _, val3 = c123.sample_crop("PHerc0826", (1000, 2000, 3000), (0, 0, 0), 192, points_per_fiber=32)
    assert pts3.shape == (1, 32, 3) and val3.all()
    assert np.allclose(pts3[0, :, 0], 80.0, atol=0.1)
    # gate_ok=False cube must return empty even if fibers were stored in the layer
    pts_g, _, val_g = c123.sample_crop("PHerc0826", (2000, 2000, 3000), (0, 0, 0), 192, points_per_fiber=32)
    assert pts_g.shape == (0, 32, 3) and not val_g.any()


def test_split_pure_h_runs_xyz_chord_units() -> None:
    from vesuvius.neural_tracing.winding_models.atlas_surface.build_hfiber_cache import (
        split_pure_h_runs_xyz,
    )

    v_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    a_sc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Straight 30-pt horizontal fiber along +x at 2.0 vx spacing -> arc = 58 vx, chord = 58 vx -> kept
    straight = np.stack([np.arange(30, dtype=np.float64) * 2.0, np.zeros(30), np.zeros(30)], axis=-1)
    kept = split_pure_h_runs_xyz(straight, v_ax, a_sc, min_pts=24, spacing_vx=2.0, min_chord_ratio=0.75)
    assert len(kept) == 1 and len(kept[0]) == 30

    # Semicircular/U-turn horizontal fiber in XY (always orthogonal to Z) with chord << 0.75 * arc -> rejected!
    theta = np.linspace(0.0, math.pi * 1.4, 40)
    r = (39 * 2.0) / (math.pi * 1.4)  # ~2.0 vx per step
    uturn = np.stack([r * np.cos(theta), r * np.sin(theta), np.zeros_like(theta)], axis=-1)
    assert split_pure_h_runs_xyz(uturn, v_ax, a_sc, min_pts=24, spacing_vx=2.0, min_chord_ratio=0.75) == []


def test_hfiber_supervision_loss_exact_minima_and_translation_invariance() -> None:
    side = 32
    d96 = 16
    # Linear phase ramp along y: phi(z, y, x) = y / 4.0 (period = 4 vx, normal = (0, 1, 0))
    zz, yy, xx = torch.meshgrid(
        torch.arange(side, dtype=torch.float32),
        torch.arange(side, dtype=torch.float32),
        torch.arange(side, dtype=torch.float32),
        indexing="ij",
    )
    phi_192 = (yy / 4.0)[None, None].requires_grad_(True)
    # 96-grid corresponds to cell centers (2*i + 0.5)
    yy96 = (torch.arange(d96, dtype=torch.float32) * 2.0 + 0.5).view(1, 1, 1, d96, 1).expand(1, 1, d96, d96, d96)
    # Add arbitrary global DC shift (+3.37) to phi_96 to test translation invariance
    phi_96 = (yy96 / 4.0 + 3.37).clone().requires_grad_(True)

    band_logits = torch.full((1, 1, side, side, side), 8.0, requires_grad=True)
    n_gt = torch.tensor([0.0, 1.0, 0.0]).view(1, 3, 1, 1, 1).expand(1, 3, side, side, side)
    Q_pred = normal_to_Q(n_gt, channel_dim=1).clone().requires_grad_(True)

    # Two H-fibers sitting at exact integer wraps y = 8 (k=2) and y = 16 (k=4), running along +x
    xs = torch.linspace(4.0, 27.0, 16)
    f0 = torch.stack([torch.full_like(xs, 12.0), torch.full_like(xs, 8.0), xs], dim=-1)
    f1 = torch.stack([torch.full_like(xs, 20.0), torch.full_like(xs, 16.0), xs], dim=-1)
    hf_pts = torch.stack([f0, f1], dim=0)
    hf_tan = torch.zeros_like(hf_pts)
    hf_tan[..., 2] = 1.0  # tangent along x, orthogonal to normal y
    hf_val = torch.ones((2, 16), dtype=torch.bool)
    hf_cidx = torch.zeros((2,), dtype=torch.long)

    loss, met = hfiber_supervision_loss(
        phi_96, band_logits, Q_pred, hf_pts, hf_tan, hf_val, hf_cidx,
        coord_shape=(side, side, side), phi_192=phi_192,
    )
    assert float(met["hfiber_const_loss"]) < 1e-4
    assert float(met["hfiber_int_loss"]) < 1e-3
    assert float(met["hfiber_band_loss"]) < 1e-3
    assert float(met["hfiber_tan_loss"]) < 1e-5
    loss.backward()
    assert phi_96.grad is not None and phi_192.grad is not None
    assert band_logits.grad is not None and Q_pred.grad is not None

    # Now evaluate val helper
    ev = evaluate_hfiber_cube(phi_192[0].detach(), band_logits[0].sigmoid().detach(), hf_pts, hf_val, coord_shape=(side, side, side))
    assert ev["hfiber_k0_pct"] == 1.0
    assert ev["hfiber_abs_frac_p50"] < 0.01
    assert ev["hfiber_band_mean"] > 0.99

    # Verify non-zero penalty when fiber sits at half-wrap (y=10, phi=2.5) and tangent aligns with normal
    f_bad = torch.stack([torch.full_like(xs, 12.0), torch.full_like(xs, 10.0), xs], dim=-1)[None]
    t_bad = torch.zeros_like(f_bad)
    t_bad[..., 1] = 1.0  # parallel to normal!
    _, met_bad = hfiber_supervision_loss(
        phi_96.detach(), torch.full_like(band_logits, -4.0), Q_pred.detach(),
        f_bad, t_bad, torch.ones((1, 16), dtype=torch.bool), torch.zeros((1,), dtype=torch.long),
        coord_shape=(side, side, side), phi_192=phi_192.detach(),
    )
    assert float(met_bad["hfiber_int_loss"]) > 0.90
    assert float(met_bad["hfiber_band_loss"]) > 3.5
    assert float(met_bad["hfiber_tan_loss"]) > 0.90

    # Verify int_on_phi96=False applies zero integer-lock gradient to phi_96 while pushing phi_192
    p96_test = (yy96 / 4.0 + 0.25).clone().detach().requires_grad_(True)
    p192_test = (yy / 4.0 + 0.25)[None, None].clone().detach().requires_grad_(True)
    l_int_only, _ = hfiber_supervision_loss(
        p96_test, band_logits.detach(), Q_pred.detach(),
        hf_pts, hf_tan, hf_val, hf_cidx,
        coord_shape=(side, side, side), phi_192=p192_test,
        const_weight=0.0, int_weight=1.0, int_on_phi96=False, band_weight=0.0, tan_weight=0.0,
    )
    l_int_only.backward()
    assert float(p96_test.grad.abs().max()) == 0.0
    assert float(p192_test.grad.abs().max()) > 1e-4

    # Verify per-cube fiber balancing: cube 0 (1 fiber at logit=0 -> softplus(0)=ln2) + cube 1 (7 fibers at logit=4)
    # must weight cube 0 and cube 1 equally 0.5:0.5 (not 1:7)!
    bl_2 = torch.zeros((2, 1, side, side, side))
    bl_2[1] = 4.0
    pts_bal = f0[None].expand(8, -1, -1).contiguous()
    tan_bal = hf_tan[:1].expand(8, -1, -1).contiguous()
    val_bal = torch.ones((8, 16), dtype=torch.bool)
    cidx_bal = torch.tensor([0] + [1] * 7, dtype=torch.long)
    _, met_bal = hfiber_supervision_loss(
        phi_96.detach().expand(2, -1, -1, -1, -1),
        bl_2,
        Q_pred.detach().expand(2, -1, -1, -1, -1),
        pts_bal, tan_bal, val_bal, cidx_bal,
        coord_shape=(side, side, side),
    )
    expected_band_bal = 0.5 * (math.log(2.0) + float(torch.nn.functional.softplus(torch.tensor(-4.0))))
    assert math.isclose(float(met_bal["hfiber_band_loss"]), expected_band_bal, rel_tol=1e-5)


def test_hfiber_empty_batch_and_oh_transform() -> None:
    side = 16
    phi_96 = torch.zeros((2, 1, 8, 8, 8), requires_grad=True)
    band = torch.zeros((2, 1, side, side, side), requires_grad=True)
    Q = torch.zeros((2, 5, side, side, side), requires_grad=True)
    loss, met = hfiber_supervision_loss(
        phi_96, band, Q,
        torch.zeros((0, 16, 3)), torch.zeros((0, 16, 3)),
        torch.zeros((0, 16), dtype=torch.bool), torch.zeros((0,), dtype=torch.long),
        coord_shape=(side, side, side),
    )
    assert float(loss) == 0.0
    loss.backward()
    assert phi_96.grad is not None and float(phi_96.grad.abs().max()) == 0.0

    # O_h transform preserves unit tangent norm and maps positions inside [0, side-1]
    pts = np.array([[[2.0, 5.0, 10.0], [2.0, 5.0, 12.0]]], dtype=np.float32)
    tans = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
    val = np.ones((1, 2), dtype=np.bool_)
    p2, t2 = _transform_sheet_points(pts, tans, val, side, (False, True, True), (2, 0, 1))
    assert np.allclose(p2[0, 0], [side - 1.0 - 10.0, 2.0, side - 1.0 - 5.0])
    assert np.allclose(t2[0, 0], [-1.0, 0.0, 0.0])
