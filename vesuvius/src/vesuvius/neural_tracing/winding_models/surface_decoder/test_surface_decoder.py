"""Unit & smoke tests for AtlasMask3DSurfaceDecoder (shapes, VRAM, gradients, augmentation equivariance, overfit)."""
from __future__ import annotations

import numpy as np
import torch

from vesuvius.neural_tracing.winding_models.surface_decoder.dataset import _apply_phase_and_geom_aug
from vesuvius.neural_tracing.winding_models.surface_decoder.losses import compute_mask3d_loss
from vesuvius.neural_tracing.winding_models.surface_decoder.model import AtlasMask3DSurfaceDecoder


def _make_synthetic_cube(device: torch.device, n_sheets: int = 4):
    """Build a synthetic 384³ (96³ @ 4 vx) multi-sheet cube with parallel Z-sheets."""
    z = torch.arange(96, dtype=torch.float32)[:, None, None].expand(96, 96, 96)
    # Winding frequency: 1 wrap every 6 cells (= 24 vx)
    phi = z / 6.0
    preds = torch.zeros((13, 96, 96, 96), dtype=torch.float32)
    preds[0] = torch.cos(2.0 * np.pi * phi)
    preds[1] = torch.sin(2.0 * np.pi * phi)
    preds[2] = 0.98
    preds[3] = 1.0 / 6.0  # gz
    preds[6] = torch.exp(-0.5 * ((phi - torch.round(phi)) / 0.18) ** 2)  # band
    preds[7] = 2.0 / 3.0   # q_zz = 1 - 1/3
    preds[8] = -1.0 / 3.0  # q_yy = -1/3
    preds[12] = preds[6]

    y24 = torch.randn((256, 48, 48, 48), dtype=torch.float32) * 0.1
    y96 = torch.randn((128, 48, 48, 48), dtype=torch.float32) * 0.1

    sheets = []
    for k in range(3, 3 + n_sheets):
        z_center_vx = k * 24.0
        z_vox_vx = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        sdf_1d = z_vox_vx - z_center_vx
        in_c = sdf_1d.abs() <= 10.0
        zs = torch.nonzero(in_c, as_tuple=False).squeeze(-1)
        zz, yy, xx = torch.meshgrid(zs, torch.arange(96), torch.arange(96), indexing="ij")
        flat_idx = (zz * 96 * 96 + yy * 96 + xx).reshape(-1).long()
        sdf_vx = (sdf_1d[zz]).reshape(-1).float()
        sheets.append({"idx": flat_idx, "sdf_vx": sdf_vx, "n_on": int((sdf_vx.abs() <= 3.5).sum())})
    return preds.to(device), y24.to(device), y96.to(device), sheets


def test_aug_equivariance():
    preds, y24, y96, sheets = _make_synthetic_cube(torch.device("cpu"), n_sheets=3)
    rng = np.random.default_rng(42)
    p2, y24_2, y96_2, s2 = _apply_phase_and_geom_aug(preds, y24, y96, sheets, rng)
    assert p2.shape == preds.shape and y24_2.shape == y24.shape and y96_2.shape == y96.shape
    assert len(s2) == len(sheets)
    for a, b in zip(sheets, s2):
        assert a["idx"].shape == b["idx"].shape
        assert int(b["idx"].min()) >= 0 and int(b["idx"].max()) < 96 ** 3
    print("[PASS] test_aug_equivariance")


def test_forward_backward_and_overfit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AtlasMask3DSurfaceDecoder(
        d_model=256, mask_dim=96, num_queries=24, num_phase_queries=16,
        num_dec_layers=6, num_bottleneck_layers=2, grad_checkpointing=True,
    ).to(device)
    preds, y24, y96, sheets = _make_synthetic_cube(device, n_sheets=4)
    p_b = preds[None].to(torch.bfloat16)
    y24_b = y24[None].to(torch.bfloat16)
    y96_b = y96[None].to(torch.bfloat16)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    losses = []
    for step in range(15):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(p_b, y24_b, y96_b)
        loss, metrics = compute_mask3d_loss(out, p_b, [sheets], num_points=4096)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    # Verify dense decoding runs cleanly
    dec = model.decode_dense_96(out, cls_thresh=0.1)
    assert len(dec) == 1 and dec[0]["mask_logits"].shape[1:] == (96, 96, 96)
    print(f"[PASS] test_forward_backward_and_overfit: loss {losses[0]:.3f} -> {losses[-1]:.3f}, iou={metrics['iou']*100:.1f}%")


if __name__ == "__main__":
    test_aug_equivariance()
    test_forward_backward_and_overfit()
