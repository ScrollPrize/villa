"""Unit tests & RTX 5090 benchmark for PromptedMeshHead."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_dataset import (
    PromptedMeshDataset,
    canonical_frame_from_normal,
    collate_mesh_batch,
    resample_gt_sheet_canonical,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_losses import compute_prompted_mesh_loss
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_model import PromptedMeshHead
from vesuvius.neural_tracing.winding_models.surface_decoder.train_mesh import export_quad_mesh_obj


def test_canonical_resample_and_obj_export():
    # Construct a curved cylindrical papyrus wrap in cube-local ZYX
    H, W = 60, 60
    R = 140.0
    zs = np.linspace(40.0, 340.0, H)
    thetas = np.linspace(-0.7, 0.7, W)
    zz, tt = np.meshgrid(zs, thetas, indexing="ij")
    yy = 192.0 + R * (np.cos(tt) - 1.0)
    xx = 192.0 + R * np.sin(tt)
    pts = np.stack([zz, yy, xx], axis=-1).astype(np.float32)
    nrm = np.stack([np.zeros_like(tt), np.cos(tt), np.sin(tt)], axis=-1).astype(np.float32)
    valid = np.ones((H, W), dtype=bool)

    e_u, e_v, n0 = canonical_frame_from_normal(nrm[30, 30])
    out = resample_gt_sheet_canonical(pts, nrm, valid, 30, 30, e_u, e_v, n0)
    assert out is not None
    gt_pts, gt_nrm, gt_val = out
    assert gt_pts.shape == (41, 41, 3)
    assert gt_val[20, 20]
    assert np.allclose(gt_pts[20, 20], pts[30, 30], atol=1e-3)
    # Check 8-vx edge length near center
    du = np.linalg.norm(gt_pts[20, 21] - gt_pts[20, 20])
    dv = np.linalg.norm(gt_pts[21, 20] - gt_pts[20, 20])
    assert abs(du - 8.0) < 0.3 and abs(dv - 8.0) < 0.3, f"du={du}, dv={dv}"

    with tempfile.TemporaryDirectory() as td:
        nv, nf = export_quad_mesh_obj(gt_pts, gt_val, Path(td) / "test.obj")
        assert nv > 100 and nf > 80
    print(f"[PASS] test_canonical_resample_and_obj_export: du={du:.2f}vx, dv={dv:.2f}vx, OBJ=({nv}v, {nf}f)")


def test_forward_backward_and_5090_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path("/mnt/raid_nvme/atlas_surface_decoder_cache")
    ds = PromptedMeshDataset(cache_dir, split="val", augment=False)
    batch = collate_mesh_batch([ds[i] for i in range(4)])

    model = PromptedMeshHead(hidden_dim=256, num_iters=6).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, fused=(device.type == "cuda"))

    preds_96 = batch["preds_96"].to(device, dtype=torch.bfloat16)
    y24_48 = batch["y24_48"].to(device, dtype=torch.bfloat16)
    y96_48 = batch["y96_48"].to(device, dtype=torch.bfloat16)
    seed = batch["seed_zyx"].to(device)
    frame = batch["frame_uvn"].to(device)
    gt_pts = batch["gt_pts"].to(device)
    gt_nrm = batch["gt_nrm"].to(device)
    gt_val = batch["gt_valid"].to(device)

    torch.cuda.reset_peak_memory_stats()
    losses = []
    t0 = time.monotonic()
    for step in range(8):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(preds_96, y24_48, y96_48, seed, frame)
        loss, m = compute_prompted_mesh_loss(out, preds_96, gt_pts, gt_nrm, gt_val)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append((m["loss_total"], m["mean_err_vx"]))
    torch.cuda.synchronize()
    dt = (time.monotonic() - t0) / 8.0
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    assert losses[-1][0] < losses[0][0], f"Did not overfit: {losses}"
    print(
        f"[PASS] PromptedMeshHead ({n_params:.2f}M params) batch=4 on {torch.cuda.get_device_name(0)}: "
        f"loss {losses[0][0]:.2f}->{losses[-1][0]:.2f}, err {losses[0][1]:.2f}->{losses[-1][1]:.2f}vx, "
        f"{dt*1000:.1f} ms/step ({4.0/dt:.1f} meshes/s), peak VRAM={vram_gb:.2f} GB"
    )


if __name__ == "__main__":
    test_canonical_resample_and_obj_export()
    test_forward_backward_and_5090_benchmark()
