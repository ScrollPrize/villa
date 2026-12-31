"""Build compact 384^3 coarse-only feature cache (ZERO fine winding-model passes!).

Runs ONLY the frozen coarse ViT branch (`predict_coarse_with_features`, 1 ViT forward per 384^3 cube!)
on the exact same `atlas30k` large-surface cubes as `atlas_surface_decoder_cache`, saving:
  - `ct_192`:   fp16 [192, 192, 192]   z-scored nonzero CT at 2-vx spacing (context_ct)
  - `fg_48`:    bool [48, 48, 48]      foreground mask (raw_ct > 0) at 8-vx spacing
  - `phi_24`:   fp16 [1, 24, 24, 24]   globally unwrapped coarse phase (16-vx spacing)
  - `grad_24`:  fp16 [3, 24, 24, 24]   central-diff gradient of phi_24 (wraps per 16-vx cell)
  - `cfeat_24`: fp16 [256, 24, 24, 24] frozen coarse decoder token features (16-vx spacing)
  - `meta`:     dict                   scroll, origin_zyx, etc.

Reuses `mesh_sidecar_{train,val}.pt` directly via symlink.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vc_reader.reader import MemoryCache, open_group

from vesuvius.neural_tracing.winding_models.wsm.checkpoint_io import load_torch_checkpoint
from vesuvius.neural_tracing.winding_models.wsm.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.wsm.model import build_v9_model, normalize_ct, trilinear_upsample_3d


@torch.inference_mode()
def predict_coarse_with_features(
    winding_model,
    context_ct: torch.Tensor,  # [B, 192, 192, 192] or [B, 1, 192, 192, 192] raw CT
) -> dict[str, torch.Tensor]:
    """Run ONLY the frozen coarse 384^3 ViT branch (1 forward pass -> ct_norm, phi, grad, cfeat, optional q_48).

    When `winding_model.coarse_48_heads=True`, outputs 2x sharper `48^3` `phi_24` (8-vx), `grad_24`
    (scaled to wraps per 16-vx cell for unit parity), and `q_48` (`[B, 5, 48, 48, 48]` surface-normal Q).
    """
    ct_norm = normalize_ct(context_ct, mode=winding_model.ct_norm)  # [B, 1, 192, 192, 192]
    x = ct_norm
    if getattr(winding_model, "_channels_last_3d", False) and x.is_cuda:
        x = x.contiguous(memory_format=torch.channels_last_3d)

    has_c48 = bool(getattr(winding_model, "coarse_48_heads", False))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        if has_c48:
            coarse_tokens, skip2 = winding_model._encode_coarse_tokens(x, return_skip2=True)
            coarse_feat = winding_model.decoder.token_features(coarse_tokens)  # [B, 256, 24, 24, 24]
            y_c48 = winding_model.coarse_48_decoder(coarse_feat, skip2)        # [B, W48, 48, 48, 48]
        else:
            coarse_tokens = winding_model._encode_coarse_tokens(x)
            coarse_feat = (
                winding_model.coarse_token_features(coarse_tokens)
                if getattr(winding_model, "coarse_token_features", None) is not None
                else winding_model.decoder.token_features(coarse_tokens)
            )
            y_c48 = None

    cf = coarse_feat.float()
    phi_24 = winding_model.heads["phi_coarse"](cf)  # [B, 1, 24, 24, 24]
    phi_24 = phi_24 - phi_24.mean(dim=(2, 3, 4), keepdim=True)

    q_48 = None
    if has_c48 and y_c48 is not None:
        y48_f = y_c48.float()
        raw_d48 = winding_model.heads["delta_phi_coarse_48"](y48_f)
        m_c48 = float(getattr(winding_model, "coarse_48_delta_max_turns", 1.0))
        delta_c48 = m_c48 * torch.tanh(raw_d48 / m_c48) if m_c48 > 0.0 else raw_d48
        phi_out = trilinear_upsample_3d(phi_24, tuple(y48_f.shape[2:])) + delta_c48
        phi_out = phi_out - phi_out.mean(dim=(2, 3, 4), keepdim=True)
        # Scale 8-vx cell diff by 2.0 -> exact wraps per 16-vx cell (unit parity with 24^3 grad!)
        grad_scale = 2.0
        if "Q_coarse" in winding_model.heads:
            q_48 = winding_model.heads["Q_coarse"](y48_f).float()  # [B, 5, 48, 48, 48]
    else:
        phi_out = phi_24
        grad_scale = 1.0

    # Central finite difference (wraps per 16-vx cell)
    gz = 0.5 * grad_scale * (phi_out[:, :, 2:, 1:-1, 1:-1] - phi_out[:, :, :-2, 1:-1, 1:-1])
    gy = 0.5 * grad_scale * (phi_out[:, :, 1:-1, 2:, 1:-1] - phi_out[:, :, 1:-1, :-2, 1:-1])
    gx = 0.5 * grad_scale * (phi_out[:, :, 1:-1, 1:-1, 2:] - phi_out[:, :, 1:-1, 1:-1, :-2])
    grad_out = F.pad(torch.cat([gz, gy, gx], dim=1), (1, 1, 1, 1, 1, 1), mode="replicate")

    res = {
        "ct_192": ct_norm[:, 0],    # [B, 192, 192, 192] float32
        "phi_24": phi_out,          # [B, 1, 24^3 or 48^3] float32
        "grad_24": grad_out,        # [B, 3, 24^3 or 48^3] float32 (wraps per 16-vx cell)
        "cfeat_24": cf,             # [B, 256, 24, 24, 24] float32
    }
    if q_48 is not None:
        res["q_48"] = q_48          # [B, 5, 48, 48, 48] float32
    return res


def _load_winding_model(ckpt_path: Path, device: torch.device):
    ck = load_torch_checkpoint(ckpt_path, map_location="cpu")
    cfg = dict(ck["cfg"])
    model = build_v9_model(cfg, init_backbone="none", grad_checkpointing=False).to(device)
    sd_raw = ck.get("ema_model", ck["model"])
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd_raw.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda":
        model.enable_channels_last_3d()
    model.eval()
    return model


def _read_ctx_384(ctx_vol, origin_zyx: tuple[int, int, int]) -> np.ndarray:
    c0 = tuple(int(c) // 2 for c in origin_zyx)
    return _coerce_raw_ct(ctx_vol.read_region(c0, (192, 192, 192)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine-cache", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_cache"))
    ap.add_argument("--sidecar-src", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_coarse_cache_s16k"))
    ap.add_argument("--out", type=Path, default=Path("/mnt/raid_nvme/atlas_surface_decoder_coarse_cache"))
    ap.add_argument("--ckpt", type=Path, default=Path("local/checkpoints/atlas30k_coarse_pyramid_slim_dec96_15k/last.pt"))
    ap.add_argument("--index", type=Path, default=Path("/mnt/raid_nvme/atlas_v14_data/atlas30k_context_window_index_local.json"))
    ap.add_argument("--vol-cache", type=str, default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_data = json.loads(args.index.read_text())
    scrolls_meta = {s["scroll"]: s for s in idx_data["scrolls"]}

    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (args.out / split).mkdir(parents=True, exist_ok=True)
        src_sc = args.fine_cache / f"mesh_sidecar_{split}.pt"
        dst_sc = args.out / f"mesh_sidecar_{split}.pt"
        if src_sc.is_file() and not dst_sc.exists():
            os.symlink(src_sc, dst_sc)
        for extra_name in (f"mesh_sidecar_3sheet_{split}.pt", f"hfiber_sidecar_{split}.pt"):
            src_ex = args.sidecar_src / extra_name
            dst_ex = args.out / extra_name
            if src_ex.exists() and not dst_ex.exists():
                os.symlink(src_ex.resolve(), dst_ex)
    src_pf = args.sidecar_src / "atlas30k_patch_hfibers.pkl"
    dst_pf = args.out / "atlas30k_patch_hfibers.pkl"
    if src_pf.exists() and not dst_pf.exists():
        os.symlink(src_pf.resolve(), dst_pf)

    manifest = json.loads((args.fine_cache / "manifest.json").read_text())
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Collect all cubes listed in mesh_sidecar_{train,val}.pt (grouped by scroll for volume reuse!)
    jobs_by_scroll: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
    total_jobs = 0
    skipped = 0
    for split in ("train", "val"):
        sc_dict = torch.load(args.fine_cache / f"mesh_sidecar_{split}.pt", map_location="cpu", weights_only=False)
        for fname in sorted(sc_dict.keys()):
            if not sc_dict[fname]:
                continue
            out_path = args.out / split / fname
            if out_path.is_file():
                skipped += 1
                continue
            # Read lightweight meta from manifest index (cube_XXXXX.pt -> manifest[split][XXXXX])
            ci = int(fname.split("_")[1].split(".")[0])
            entry = manifest[split][ci]
            meta = {
                "scroll": entry["scroll"],
                "scroll_idx": int(entry["scroll_idx"]),
                "source": entry.get("source", "atlas30k"),
                "origin_zyx": list(entry["origin_zyx"]),
                "n_sheets": len(sc_dict[fname]),
            }
            jobs_by_scroll[entry["scroll"]].append((split, fname, meta))
            total_jobs += 1

    print(f"[coarse-cache] todo={total_jobs} cubes across {len(jobs_by_scroll)} scrolls (already_done={skipped})", flush=True)
    if total_jobs == 0:
        return

    winding_model = _load_winding_model(args.ckpt, device)
    mem_cache = MemoryCache(4 * 1024**3)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=10)
    done = 0

    try:
        for scroll_name in sorted(jobs_by_scroll.keys()):
            jobs = jobs_by_scroll[scroll_name]
            sc = scrolls_meta[scroll_name]
            lvl = int(sc.get("volume_level", 0))
            grp = open_group(sc["volume"], cache_dir=args.vol_cache, memory_cache=mem_cache, cache_writes=True, threads=8, connections=8)
            ctx_vol = grp[str(lvl + 1)]

            for i0 in range(0, len(jobs), args.batch):
                sub = jobs[i0 : i0 + args.batch]
                futs = [pool.submit(_read_ctx_384, ctx_vol, tuple(j[2]["origin_zyx"])) for j in sub]
                raws = [f.result() for f in futs]
                ct_t = torch.from_numpy(np.stack(raws, axis=0)).to(device, non_blocking=True)  # [B, 192, 192, 192]
                fg_48 = (
                    F.max_pool3d((ct_t[:, None] > 0).float(), kernel_size=4, stride=4)[:, 0] > 0.5
                ).cpu().numpy()  # [B, 48, 48, 48] bool

                out = predict_coarse_with_features(winding_model, ct_t)
                ct_192 = out["ct_192"].half().cpu()
                phi_24 = out["phi_24"].half().cpu()
                grad_24 = out["grad_24"].half().cpu()
                cfeat_24 = out["cfeat_24"].half().cpu()
                q_48 = out["q_48"].half().cpu() if "q_48" in out else None

                for bi, (split, fname, meta) in enumerate(sub):
                    out_p = args.out / split / fname
                    tmp_p = out_p.with_suffix(".tmp.pt")
                    payload = {
                        "ct_192": ct_192[bi].clone(),
                        "fg_48": torch.from_numpy(fg_48[bi].copy()),
                        "phi_24": phi_24[bi].clone(),
                        "grad_24": grad_24[bi].clone(),
                        "cfeat_24": cfeat_24[bi].clone(),
                        "meta": meta,
                    }
                    if q_48 is not None:
                        payload["q_48"] = q_48[bi].clone()
                    torch.save(payload, tmp_p)
                    tmp_p.replace(out_p)
                    done += 1

                if done % 60 < args.batch or done == total_jobs:
                    dt = max(1e-3, time.monotonic() - t0)
                    print(
                        f"  [coarse-cache] {done:4d}/{total_jobs} ({done/dt:.1f} cubes/s, {dt:.1f}s) | scroll={scroll_name}",
                        flush=True,
                    )
    finally:
        pool.shutdown(wait=False)

    print(f"[DONE] Built {done} coarse 384^3 cubes in {time.monotonic()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
