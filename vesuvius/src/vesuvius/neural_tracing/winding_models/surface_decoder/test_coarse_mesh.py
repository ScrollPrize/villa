"""End-to-end smoke test for PromptedMeshCoarseHead (coarse-only + self-prediction continuation)."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_dataset import (
    PromptedMeshCoarseDataset,
    collate_coarse_mesh_batch,
)
from vesuvius.neural_tracing.winding_models.surface_decoder.coarse_mesh_model import PromptedMeshCoarseHead
from vesuvius.neural_tracing.winding_models.surface_decoder.mesh_losses import compute_prompted_mesh_loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PromptedMeshCoarseDataset(Path("/mnt/raid_nvme/atlas_surface_decoder_coarse_cache"), "val", augment=True)
    batch = collate_coarse_mesh_batch([ds[i] for i in range(4)])

    model = PromptedMeshCoarseHead().to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    ct_192 = batch["ct_192"].to(device, dtype=torch.bfloat16)
    fg_48 = batch["fg_48"].to(device)
    phi_24 = batch["phi_24"].to(device, dtype=torch.bfloat16)
    grad_24 = batch["grad_24"].to(device, dtype=torch.bfloat16)
    cfeat_24 = batch["cfeat_24"].to(device, dtype=torch.bfloat16)
    seed = batch["seed_zyx"].to(device)
    frame = batch["frame_uvn"].to(device)
    gt_pts = batch["gt_pts"].to(device)
    gt_nrm = batch["gt_nrm"].to(device)
    gt_val = batch["gt_valid"].to(device)
    prev_pts = batch["prev_pts"].to(device)
    prev_mask = batch["prev_mask"].to(device)
    band_96 = F.interpolate(fg_48[:, None].float(), size=(96, 96, 96), mode="nearest")

    # Verify 2-pass self-prediction continuation works cleanly with zero NaNs
    model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out1 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame)
        self_pts = out1["pts_list"][-1].float()
        out2 = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, prev_pts=self_pts, prev_mask=prev_mask)
    assert torch.isfinite(out2["pts_list"][-1]).all(), "NaN in self-continuation forward!"

    model.train()
    losses, errs = [], []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(ct_192, phi_24, grad_24, cfeat_24, seed, frame, prev_pts=prev_pts, prev_mask=prev_mask)
        loss, m = compute_prompted_mesh_loss(out, None, gt_pts, gt_nrm, gt_val, band_96=band_96)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        losses.append(float(loss.item()))
        errs.append(float(m["norm_err_vx"]))
    torch.cuda.synchronize()
    ms = (time.monotonic() - t0) * 1000.0 / 3.0
    vram = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[PASS] PromptedMeshCoarseHead ({n_p:.2f}M params) batch=4 on {torch.cuda.get_device_name(0)}: "
        f"loss {losses[0]:.2f}->{losses[-1]:.2f}, n_err {errs[0]:.2f}->{errs[-1]:.2f}vx, "
        f"{ms:.1f} ms/step ({4000.0/ms:.1f} meshes/s), peak VRAM={vram:.2f} GB"
    )


if __name__ == "__main__":
    main()
