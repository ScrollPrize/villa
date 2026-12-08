"""Offline 2-view geometric consensus pseudo-GT sheet generator from a trained AtlasSurfaceModel.

For each pre-cached 224^3 unlabeled CT block:
  1. View 1: runs `infer_cube_all_windings` on the center 192^3 crop (offset 16, 16, 16).
  2. View 2: applies a non-trivial 3D flip + axis permutation and a shifted 192^3 crop inside
     the 224^3 block, runs `infer_cube_all_windings`, and maps decoded meshes back to 224^3 coords.
  3. Consensus filter: keeps only vertices where View 1 and View 2 agree to <= `max_view_dist`
     (default 1.25 vx) with aligned normals (`|n1 . n2| >= 0.90`) and `band_p >= 0.55`, averages
     matched coordinates for sub-voxel precision, rejects small fragments (`< min_verts`), and
     enforces strict non-overlap (`>= min_sheet_sep` vx) across all accepted sheets.
  4. Saves compact `.npz` files (`pts_zyx` float16/float32, `valid` bool) in 224^3 block coordinates
     plus a `pseudo_manifest.json` directly consumable by `JointAtlasDataset`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import grid_normals_torch
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel


def _invert_3d_sym_pts(
    pts_zyx: torch.Tensor,
    side: int,
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
) -> torch.Tensor:
    """Invert `_apply_3d_sym_ct_and_pts` (first undo perm, then undo flips) on (..., 3) ZYX coords."""
    inv_perm = [0, 0, 0]
    for new_ax, old_ax in enumerate(perm):
        inv_perm[old_ax] = new_ax
    p = pts_zyx[..., inv_perm].clone()
    for ax, fl in enumerate(flips):
        if fl:
            p[..., ax] = float(side - 1) - p[..., ax]
    return p


@torch.no_grad()
def _extract_view_sheets(
    model: AtlasSurfaceModel,
    ct_192: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Run unprompted inference on one 192^3 cube -> (pts_33, val_33, norm_33, band_p_3d)."""
    ct_t = torch.from_numpy(np.ascontiguousarray(ct_192)).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inf = model.infer_cube_all_windings(ct_t, residual_pass=False)
    band_p = inf["enc"]["band_p"][0, 0].float()
    pred = inf["pred"]
    if pred is None or pred["pts_33"].shape[0] == 0:
        return None, None, None, band_p
    pts = pred["pts_33"].float()
    val = pred["valid_33"].float().sigmoid() > 0.5
    fb_n = torch.stack([w["frame_zyx"][2] for w in inf["windings"]], dim=0).to(device=device, dtype=torch.float32)
    nrms = grid_normals_torch(pts, fb_n, valid=val)
    return pts, val, nrms, band_p


@torch.no_grad()
def build_two_view_consensus_sheets(
    pts1_224: torch.Tensor,
    val1: torch.Tensor,
    nrm1: torch.Tensor,
    band1_192: torch.Tensor,
    off1: tuple[int, int, int],
    pts2_224: torch.Tensor,
    val2: torch.Tensor,
    nrm2: torch.Tensor,
    *,
    max_view_dist: float = 1.25,
    min_normal_cos: float = 0.90,
    min_band_p: float = 0.50,
    min_verts: int = 80,
    min_sheet_sep: float = 1.8,
    max_overlap_frac: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Filter View-1 sheets against View-2 consensus & non-overlap -> (K, G, G, 3) float32, (K, G, G) bool."""
    device = pts1_224.device
    m1, g, _, _ = pts1_224.shape
    side = int(band1_192.shape[0])

    # Gather all valid View-2 surface points (upsampled 2x so grid-cell shifts never miss a match)
    g_up = (g - 1) * 2 + 1
    p2_up = F.interpolate(
        pts2_224.permute(0, 3, 1, 2), size=(g_up, g_up), mode="bilinear", align_corners=True
    ).permute(0, 2, 3, 1)
    v2_up = (
        F.interpolate(val2[:, None].float(), size=(g_up, g_up), mode="bilinear", align_corners=True)[:, 0] > 0.95
    )
    n2_up = F.normalize(
        F.interpolate(nrm2.permute(0, 3, 1, 2), size=(g_up, g_up), mode="bilinear", align_corners=True).permute(0, 2, 3, 1),
        dim=-1,
        eps=1e-6,
    )
    v2_pts = p2_up[v2_up]  # (N2, 3)
    v2_nrm = n2_up[v2_up]  # (N2, 3)
    if v2_pts.shape[0] < 64:
        return np.zeros((0, g, g, 3), dtype=np.float32), np.zeros((0, g, g), dtype=bool), {"raw": float(m1), "kept": 0.0}

    # Sample View-1 band_p at View-1 vertices (convert 224 coords -> View-1 192 coords)
    off1_t = torch.tensor(off1, device=device, dtype=torch.float32)
    p1_loc = pts1_224 - off1_t[None, None, None, :]
    gz = p1_loc[..., 0] / max(side - 1, 1) * 2.0 - 1.0
    gy = p1_loc[..., 1] / max(side - 1, 1) * 2.0 - 1.0
    gx = p1_loc[..., 2] / max(side - 1, 1) * 2.0 - 1.0
    grid1 = torch.stack((gx, gy, gz), dim=-1).view(1, m1 * g * g, 1, 1, 3)
    b1_samp = F.grid_sample(
        band1_192[None, None], grid1, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0, 0, :, 0, 0].reshape(m1, g, g)

    # Chunked nearest-neighbor lookup from all View-1 vertices to View-2 dense surface points
    cand_sheets: list[tuple[int, torch.Tensor, torch.Tensor, float]] = []
    for wi in range(m1):
        vm = val1[wi]
        n_v1 = int(vm.sum().item())
        if n_v1 < min_verts:
            continue
        p_w = pts1_224[wi, vm]  # (Nv, 3)
        n_w = nrm1[wi, vm]  # (Nv, 3)
        b_w = b1_samp[wi, vm]

        # Chunked cdist to keep peak memory tiny even when N2 is ~40k
        best_d = torch.full((p_w.shape[0],), 1e6, device=device, dtype=torch.float32)
        best_idx = torch.zeros((p_w.shape[0],), device=device, dtype=torch.long)
        chunk = 4096
        for s0 in range(0, v2_pts.shape[0], chunk):
            s1 = min(v2_pts.shape[0], s0 + chunk)
            d_c = torch.cdist(p_w, v2_pts[s0:s1])
            min_c, idx_c = d_c.min(dim=1)
            better = min_c < best_d
            best_d = torch.where(better, min_c, best_d)
            best_idx = torch.where(better, idx_c + s0, best_idx)

        matched_n = v2_nrm[best_idx]
        ncos = (n_w * matched_n).sum(dim=-1).abs()
        ok_v = (best_d <= float(max_view_dist)) & (ncos >= float(min_normal_cos)) & (b_w >= float(min_band_p))
        n_ok = int(ok_v.sum().item())
        if n_ok < min_verts:
            continue

        # Average matched View-1 + View-2 positions on verified vertices for sub-voxel accuracy
        pts_out = pts1_224[wi].clone()
        p_avg = 0.5 * (p_w + v2_pts[best_idx])
        p_upd = torch.where(ok_v[:, None], p_avg, p_w)
        pts_out[vm] = p_upd

        val_out = torch.zeros_like(vm)
        val_out[vm] = ok_v
        cand_sheets.append((n_ok, pts_out, val_out, float(best_d[ok_v].mean().item())))

    if not cand_sheets:
        return np.zeros((0, g, g, 3), dtype=np.float32), np.zeros((0, g, g), dtype=bool), {"raw": float(m1), "kept": 0.0}

    # Greedy non-overlap acceptance sorted by consensus vertex count descending
    cand_sheets.sort(key=lambda item: -item[0])
    accepted_pts: list[torch.Tensor] = []
    accepted_val: list[torch.Tensor] = []
    accepted_cloud: list[torch.Tensor] = []
    agree_dists: list[float] = []

    for n_ok, pts_w, val_w, mean_d in cand_sheets:
        if accepted_cloud:
            cloud = torch.cat(accepted_cloud, dim=0)
            pw = pts_w[val_w]
            min_sep = torch.full((pw.shape[0],), 1e6, device=device, dtype=torch.float32)
            for s0 in range(0, cloud.shape[0], 4096):
                s1 = min(cloud.shape[0], s0 + 4096)
                d_c = torch.cdist(pw, cloud[s0:s1]).min(dim=1).values
                min_sep = torch.minimum(min_sep, d_c)
            ov_mask = min_sep < float(min_sheet_sep)
            ov_frac = float(ov_mask.float().mean().item())
            if ov_frac > float(max_overlap_frac):
                continue
            if bool(ov_mask.any()):
                val_w = val_w.clone()
                keep_v = ~ov_mask
                val_w[val_w.clone()] = keep_v
                if int(val_w.sum().item()) < min_verts:
                    continue

        accepted_pts.append(pts_w)
        accepted_val.append(val_w)
        # Store 2x upsampled cloud of accepted sheet for crisp non-overlap checking
        pw_up = F.interpolate(
            pts_w[None].permute(0, 3, 1, 2), size=(g_up, g_up), mode="bilinear", align_corners=True
        )[0].permute(1, 2, 0)
        vw_up = (
            F.interpolate(val_w[None, None].float(), size=(g_up, g_up), mode="bilinear", align_corners=True)[0, 0] > 0.95
        )
        accepted_cloud.append(pw_up[vw_up])
        agree_dists.append(mean_d)

    if not accepted_pts:
        return np.zeros((0, g, g, 3), dtype=np.float32), np.zeros((0, g, g), dtype=bool), {"raw": float(m1), "kept": 0.0}

    pts_np = torch.stack(accepted_pts, dim=0).cpu().numpy().astype(np.float32)
    val_np = torch.stack(accepted_val, dim=0).cpu().numpy().astype(bool)
    stats = {
        "raw": float(m1),
        "kept": float(len(accepted_pts)),
        "mean_verts": float(val_np.sum(axis=(1, 2)).mean()),
        "mean_agree_vx": float(np.mean(agree_dists)),
    }
    return pts_np, val_np, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained v3 joint checkpoint (e.g. ckpt_017000.pt)")
    ap.add_argument("--manifest", type=Path, required=True, help="Input unlabeled_crops_224/manifest.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz sheets + pseudo_manifest.json")
    ap.add_argument("--max-crops", type=int, default=3000, help="Total number of 224^3 crops to pseudo-label (strided)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--min-sheets", type=int, default=3, help="Skip crops with fewer than this many consensus sheets")
    ap.add_argument("--max-view-dist", type=float, default=1.25)
    ap.add_argument("--min-verts", type=int, default=80)
    ap.add_argument("--merge-only", action="store_true", help="Merge shard_rank*.json into pseudo_manifest.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merged = []
        for sf in sorted(args.out_dir.glob("shard_rank*.json")):
            merged.extend(json.loads(sf.read_text()))
        out_m = args.out_dir / "pseudo_manifest.json"
        out_m.write_text(json.dumps({"block_size": 224, "side": 192, "items": merged}, indent=2))
        print(f"Merged {len(merged)} pseudo-labeled crops -> {out_m}", flush=True)
        return

    src_m = json.loads(args.manifest.read_text())
    items = src_m["items"]
    if args.max_crops > 0 and len(items) > args.max_crops:
        idx_sel = np.linspace(0, len(items) - 1, args.max_crops, dtype=int)
        items = [items[i] for i in idx_sel]

    my_items = [(i, items[i]) for i in range(args.rank, len(items), args.world)]
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    model = AtlasSurfaceModel(
        winding_ckpt=None,
        pretrained_atlas=False,
        dim=int(cfg.get("surface_dim", 384)),
        heads=int(cfg.get("surface_heads", 12)),
        num_layers=int(cfg.get("surface_layers", 6)),
        coarse_grid=int(cfg.get("coarse_grid", 25)),
        fine_grid=int(cfg.get("fine_grid", 49)),
        spacing=float(cfg.get("spacing", 5.0)),
        refine_radii=tuple(tuple(r) for r in cfg.get("refine_radii", ((-16,-10,-5,0,5,10,16),(-6,-3,-1.5,0,1.5,3,6),(-3,-1.5,-0.75,0,0.75,1.5,3)))),
        refine_caps=tuple(float(c) for c in cfg.get("refine_caps", (24.0, 8.0, 3.0))),
        refine_channels=int(cfg.get("refine_channels", 160)),
        refine_dilations=tuple(int(d) for d in cfg.get("refine_dilations", (1, 2, 4, 1))),
        use_local_normal_input=bool(cfg.get("use_local_normal_input", True)),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        freeze_encoder=True,
    ).to(device)
    model.load_joint_resume_state_dict(ck["model"])
    if "ema" in ck:
        pmap = dict(model.named_parameters())
        for k, v in ck["ema"].items():
            kc = k.replace("_orig_mod.", "")
            if kc in pmap and pmap[kc].shape == v.shape:
                pmap[kc].data.copy_(v.to(device))
    model.enable_channels_last_3d()
    model.eval()
    print(f"[rank {args.rank}/{args.world}] Loaded {args.ckpt} (step={ck.get('step')}), processing {len(my_items)} crops...", flush=True)

    # Deterministic diverse View-2 transforms (flips + axis perms + shifted offsets inside 224^3)
    view2_specs = [
        ((True, False, False), (1, 2, 0), (4, 28, 12)),
        ((False, True, False), (2, 0, 1), (28, 4, 20)),
        ((False, False, True), (0, 2, 1), (8, 24, 28)),
        ((True, True, False), (2, 1, 0), (24, 8, 4)),
    ]

    kept_records = []
    tot_raw = tot_kept = tot_agree = 0.0
    t0 = time.time()

    for local_i, (global_i, item) in enumerate(my_items):
        ct_path = Path(item["path"])
        if not ct_path.is_file():
            continue
        blk = np.load(ct_path)
        if blk.shape != (224, 224, 224):
            continue

        # View 1: center 192^3 crop
        off1 = (16, 16, 16)
        ct1 = blk[16:208, 16:208, 16:208]
        p1, v1, n1, b1 = _extract_view_sheets(model, ct1, device)
        if p1 is None or v1 is None or n1 is None:
            continue

        # View 2: shifted + flipped + permuted 192^3 crop
        flips, perm, off2 = view2_specs[global_i % len(view2_specs)]
        ct2 = blk[off2[0] : off2[0] + 192, off2[1] : off2[1] + 192, off2[2] : off2[2] + 192]
        flip_axes = tuple(ax for ax, fl in enumerate(flips) if fl)
        if flip_axes:
            ct2 = np.flip(ct2, axis=flip_axes)
        if perm != (0, 1, 2):
            ct2 = np.transpose(ct2, perm)
        p2, v2, n2, _ = _extract_view_sheets(model, ct2, device)
        if p2 is None or v2 is None or n2 is None:
            continue

        # Map View-1 and View-2 back to shared 224^3 block coords
        p1_224 = p1 + torch.tensor(off1, device=device, dtype=torch.float32)[None, None, None, :]
        p2_un = _invert_3d_sym_pts(p2, 192, flips, perm)
        p2_224 = p2_un + torch.tensor(off2, device=device, dtype=torch.float32)[None, None, None, :]
        # Invert symmetry on View-2 normals (sign-invariant; only permute + flip sign)
        inv_perm = [0, 0, 0]
        for new_ax, old_ax in enumerate(perm):
            inv_perm[old_ax] = new_ax
        n2_un = n2[..., inv_perm].clone()
        for ax, fl in enumerate(flips):
            if fl:
                n2_un[..., ax] = -n2_un[..., ax]

        pts_np, val_np, st = build_two_view_consensus_sheets(
            p1_224, v1, n1, b1, off1, p2_224, v2, n2_un,
            max_view_dist=args.max_view_dist, min_verts=args.min_verts,
        )
        tot_raw += st["raw"]
        tot_kept += st["kept"]
        if pts_np.shape[0] >= args.min_sheets:
            tot_agree += st.get("mean_agree_vx", 0.0)
            npz_path = args.out_dir / f"pseudo_{global_i:05d}.npz"
            np.savez_compressed(
                npz_path,
                pts_zyx=pts_np.astype(np.float16),
                valid=val_np.astype(np.bool_),
            )
            kept_records.append({
                "scroll": item.get("scroll", "unlabeled"),
                "ct_path": str(ct_path),
                "sheets_path": str(npz_path),
                "num_sheets": int(pts_np.shape[0]),
                "mean_verts": round(st.get("mean_verts", 0.0), 1),
                "mean_agree_vx": round(st.get("mean_agree_vx", 0.0), 3),
            })

        if (local_i + 1) % 50 == 0 or (local_i + 1) == len(my_items):
            dt = max(time.time() - t0, 1e-3)
            n_k = max(len(kept_records), 1)
            print(
                f"[rank {args.rank}] {local_i+1}/{len(my_items)} | kept={len(kept_records)} "
                f"| avg_sheets={tot_kept/max(local_i+1,1):.1f}/{tot_raw/max(local_i+1,1):.1f} "
                f"| agree={tot_agree/n_k:.2f}vx | {(local_i+1)/dt:.2f} blk/s",
                flush=True,
            )

    shard_path = args.out_dir / f"shard_rank{args.rank}.json"
    shard_path.write_text(json.dumps(kept_records, indent=2))
    print(f"[rank {args.rank}] Done: saved {len(kept_records)} crops -> {shard_path}", flush=True)


if __name__ == "__main__":
    main()
