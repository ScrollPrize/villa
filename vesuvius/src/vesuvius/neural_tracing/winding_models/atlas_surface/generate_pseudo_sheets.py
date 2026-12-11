"""Offline 2-view geometric consensus pseudo-GT sheet generator from a trained AtlasSurfaceModel.

For each pre-cached 224^3 unlabeled CT block:
  1. View 1: center 192^3 crop (offset 16, 16, 16).
  2. View 2: non-trivial 3D flip + axis permutation + shifted 192^3 crop inside 224^3.
  3. Batched compiled eval: encodes `blocks_per_batch * 2` views in a single `torch.compile`-d
     `encode_cube` call (default `blocks_per_batch=2` -> `B=4` views), discovers windings per
     view, and decodes all windings across all views in ONE batched `decode_windings` call.
  4. Consensus filter: keeps only vertices where View 1 and View 2 agree to <= `max_view_dist`
     (default 1.25 vx) with aligned normals (`|n1 . n2| >= 0.90`) and `band_p >= 0.50`, averages
     matched coordinates for sub-voxel precision, rejects small fragments (`< min_verts`), and
     enforces strict non-overlap (`>= min_sheet_sep` vx) across all accepted sheets.
  5. Async background threads write compact `.npz` files (`pts_zyx` float16, `valid` bool) in
     224^3 block coords plus per-rank `shard_rank*.json` merged into `pseudo_manifest.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import (
    certify_two_view_wrap_ids,
    discover_windings_from_integer_phase,
    discover_windings_in_cube,
    grid_normals_torch,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import sample_volume_points
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel


# Deterministic diverse View-2 transforms (flips + axis perms + shifted offsets inside 224^3)
_VIEW2_SPECS: list[tuple[tuple[bool, bool, bool], tuple[int, int, int], tuple[int, int, int]]] = [
    ((True, False, False), (1, 2, 0), (4, 28, 12)),
    ((False, True, False), (2, 0, 1), (28, 4, 20)),
    ((False, False, True), (0, 2, 1), (8, 24, 28)),
    ((True, True, False), (2, 1, 0), (24, 8, 4)),
]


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


class _BlockPairDataset(Dataset):
    """Prefetches 224^3 unlabeled blocks and prepares (View-1, View-2) 192^3 uint8 crops off-GPU."""

    def __init__(self, indexed_items: list[tuple[int, dict]]):
        self.items = indexed_items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict | None:
        global_i, item = self.items[idx]
        ct_path = Path(item["path"])
        if not ct_path.is_file():
            return None
        blk = np.load(ct_path)
        if blk.shape != (224, 224, 224):
            return None
        ct1 = np.ascontiguousarray(blk[16:208, 16:208, 16:208], dtype=np.uint8)
        flips, perm, off2 = _VIEW2_SPECS[global_i % len(_VIEW2_SPECS)]
        ct2 = blk[off2[0] : off2[0] + 192, off2[1] : off2[1] + 192, off2[2] : off2[2] + 192]
        flip_axes = tuple(ax for ax, fl in enumerate(flips) if fl)
        if flip_axes:
            ct2 = np.flip(ct2, axis=flip_axes)
        if perm != (0, 1, 2):
            ct2 = np.transpose(ct2, perm)
        ct2 = np.ascontiguousarray(ct2, dtype=np.uint8)
        return {
            "global_i": global_i,
            "ct_path": str(ct_path),
            "scroll": item.get("scroll", "unlabeled"),
            "ct1": torch.from_numpy(ct1),
            "ct2": torch.from_numpy(ct2),
            "flips": flips,
            "perm": perm,
            "off2": off2,
        }


def _collate_keep_valid(batch: list[dict | None]) -> list[dict]:
    return [b for b in batch if b is not None]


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

    # Batched nearest-neighbor lookup for ALL valid View-1 vertices at once (avoids m1 GPU->CPU syncs)
    flat_pts = pts1_224[val1]  # (N1, 3)
    flat_nrm = nrm1[val1]  # (N1, 3)
    flat_b1 = b1_samp[val1]  # (N1,)
    if flat_pts.shape[0] < min_verts:
        return np.zeros((0, g, g, 3), dtype=np.float32), np.zeros((0, g, g), dtype=bool), {"raw": float(m1), "kept": 0.0}

    n1_tot = flat_pts.shape[0]
    best_d = torch.full((n1_tot,), 1e6, device=device, dtype=torch.float32)
    best_idx = torch.zeros((n1_tot,), device=device, dtype=torch.long)
    q_chunk = 4096
    k_chunk = 4096
    for q0 in range(0, n1_tot, q_chunk):
        q1 = min(n1_tot, q0 + q_chunk)
        pq = flat_pts[q0:q1]
        bd = best_d[q0:q1]
        bi = best_idx[q0:q1]
        for s0 in range(0, v2_pts.shape[0], k_chunk):
            s1 = min(v2_pts.shape[0], s0 + k_chunk)
            d_c = torch.cdist(pq, v2_pts[s0:s1])
            min_c, idx_c = d_c.min(dim=1)
            better = min_c < bd
            bd = torch.where(better, min_c, bd)
            bi = torch.where(better, idx_c + s0, bi)
        best_d[q0:q1] = bd
        best_idx[q0:q1] = bi

    matched_pts = v2_pts[best_idx]
    matched_n = v2_nrm[best_idx]
    ncos = (flat_nrm * matched_n).sum(dim=-1).abs()
    ok_flat = (best_d <= float(max_view_dist)) & (ncos >= float(min_normal_cos)) & (flat_b1 >= float(min_band_p))

    # Scatter back into (m1, g, g) tensors in one shot
    p_avg_all = pts1_224.clone()
    p_avg_all[val1] = torch.where(ok_flat[:, None], 0.5 * (flat_pts + matched_pts), flat_pts)
    val_ok_all = torch.zeros_like(val1)
    val_ok_all[val1] = ok_flat
    dist_all = torch.zeros((m1, g, g), device=device, dtype=torch.float32)
    dist_all[val1] = best_d

    ok_counts = val_ok_all.sum(dim=(1, 2)).tolist()
    dist_sums = (dist_all * val_ok_all.float()).sum(dim=(1, 2)).tolist()
    cand_sheets: list[tuple[int, torch.Tensor, torch.Tensor, float]] = []
    for wi in range(m1):
        n_ok = int(ok_counts[wi])
        if n_ok < min_verts:
            continue
        cand_sheets.append((n_ok, p_avg_all[wi], val_ok_all[wi], float(dist_sums[wi]) / float(n_ok)))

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


def _save_npz(
    path: Path, pts_f16: np.ndarray, val_b: np.ndarray, wrap_id: np.ndarray, compress: bool
) -> None:
    if compress:
        np.savez_compressed(path, pts_zyx=pts_f16, valid=val_b, wrap_id=wrap_id)
    else:
        np.savez(path, pts_zyx=pts_f16, valid=val_b, wrap_id=wrap_id)


def _apply_3d_sym_pts(
    pts_zyx: torch.Tensor, side: int, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    p = pts_zyx.clone()
    for ax, fl in enumerate(flips):
        if fl:
            p[..., ax] = float(side - 1) - p[..., ax]
    if perm != (0, 1, 2):
        p = p[..., list(perm)]
    return p


@torch.no_grad()
def _sample_sheet_phases_two_view(
    pts_224: np.ndarray,
    val_mask: np.ndarray,
    phase1_192: torch.Tensor,
    off1: tuple[int, int, int],
    phase2_192: torch.Tensor,
    off2: tuple[int, int, int],
    flips: tuple[bool, bool, bool],
    perm: tuple[int, int, int],
) -> np.ndarray:
    """Sample View-1 & View-2 phases on accepted consensus sheets -> certified int16 wrap_id (K,)."""
    k = int(pts_224.shape[0])
    if k < 2:
        return np.full((k,), -1, dtype=np.int16)
    device = phase1_192.device
    side = int(phase1_192.shape[0])
    off1_t = torch.tensor(off1, device=device, dtype=torch.float32)
    off2_t = torch.tensor(off2, device=device, dtype=torch.float32)
    p1_med = np.full((k,), np.nan, dtype=np.float64)
    p2_med = np.full((k,), np.nan, dtype=np.float64)
    p1_std = np.full((k,), np.nan, dtype=np.float64)
    p2_std = np.full((k,), np.nan, dtype=np.float64)
    ph1 = phase1_192[None, None].float()
    ph2 = phase2_192[None, None].float()
    for si in range(k):
        vm = val_mask[si]
        if int(vm.sum()) < 8:
            continue
        p_t = torch.from_numpy(pts_224[si][vm]).to(device=device, dtype=torch.float32)
        q1 = p_t - off1_t[None, :]
        in1 = (q1 >= 1.0).all(dim=-1) & (q1 <= float(side - 2)).all(dim=-1)
        q2 = _apply_3d_sym_pts(p_t - off2_t[None, :], side, flips, perm)
        in2 = (q2 >= 1.0).all(dim=-1) & (q2 <= float(side - 2)).all(dim=-1)
        both = in1 & in2
        if int(both.sum().item()) < 8:
            continue
        v1 = sample_volume_points(ph1, q1[both][None])[0, :, 0]
        v2 = sample_volume_points(ph2, q2[both][None])[0, :, 0]
        p1_med[si] = float(v1.median().item())
        p2_med[si] = float(v2.median().item())
        p1_std[si] = float(v1.std(unbiased=False).item())
        p2_std[si] = float(v2.std(unbiased=False).item())
    return certify_two_view_wrap_ids(p1_med, p2_med, std_v1=p1_std, std_v2=p2_std)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained v3 joint checkpoint (e.g. ckpt_017000.pt)")
    ap.add_argument("--manifest", type=Path, required=True, help="Input unlabeled_crops_224/manifest.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz sheets + pseudo_manifest.json")
    ap.add_argument("--max-crops", type=int, default=0, help="Total 224^3 crops to process (0 = ALL crops in manifest)")
    ap.add_argument("--blocks-per-batch", type=int, default=2, help="Blocks per GPU forward (2 -> B=4 views; keep <=2 for int32 3D conv)")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader CPU prefetch workers per rank")
    ap.add_argument("--max-candidates", type=int, default=24000, help="Band voxel budget in discover_windings_in_cube")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile on eval encode_cube")
    ap.add_argument("--compress", action="store_true", help="Use gzip np.savez_compressed instead of uncompressed np.savez")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--min-sheets", type=int, default=3, help="Skip crops with fewer than this many consensus sheets")
    ap.add_argument("--max-view-dist", type=float, default=1.25)
    ap.add_argument("--min-verts", type=int, default=80)
    ap.add_argument("--disable-cross-sheet", action="store_true", help="Disable cross_sheet_blocks during pseudo generation")
    ap.add_argument("--merge-only", action="store_true", help="Merge shard_rank*.json into pseudo_manifest.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merged = []
        for sf in sorted(args.out_dir.glob("shard_rank*.json")):
            merged.extend(json.loads(sf.read_text()))
        out_m = args.out_dir / "pseudo_manifest.json"
        out_m.write_text(json.dumps({"block_size": 224, "side": 192, "items": merged}, indent=2))
        if merged:
            avg_s = float(np.mean([it["num_sheets"] for it in merged]))
            avg_v = float(np.mean([it["mean_verts"] for it in merged]))
            avg_a = float(np.mean([it["mean_agree_vx"] for it in merged]))
            print(
                f"Merged {len(merged)} pseudo-labeled crops -> {out_m} "
                f"(avg_sheets={avg_s:.1f}, avg_verts={avg_v:.0f}, avg_agree={avg_a:.3f}vx)",
                flush=True,
            )
        else:
            print(f"Merged 0 pseudo-labeled crops -> {out_m}", flush=True)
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
    # Keep cudnn.benchmark=False: variable winding count M across crops otherwise triggers multi-second autotune stalls!
    torch.backends.cudnn.benchmark = False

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
        use_local_refine_frame=bool(cfg.get("use_local_refine_frame", False)),
        use_pooled_kv_deformable=bool(cfg.get("use_pooled_kv_deformable", False)),
        use_cross_sheet_attn=(False if args.disable_cross_sheet else bool(cfg.get("use_cross_sheet_attn", False))),
        cross_sheet_pool_grid=int(cfg.get("cross_sheet_pool_grid", 5)),
        coarse_span_scale=float(cfg.get("coarse_span_scale", 1.0)),
        embed_dim=int(cfg.get("embed_dim", 32)),
        half_res_winding_heads=bool(cfg.get("half_res_winding_heads", False)),
        winding_head_mode=cfg.get("winding_head_mode"),
        discovery_mode=str(cfg.get("discovery_mode", "cluster")),
        surface_decoder_mode=str(cfg.get("surface_decoder_mode", "transformer")),
        stack3d_channels=tuple(int(v) for v in cfg.get("stack3d_channels", (48, 80, 112))),
        max_stack_sheets=int(cfg.get("max_stack_sheets", 24)),
        tps_n_ctrl=int(cfg.get("tps_n_ctrl", 256)),
        tps_reg=float(cfg.get("tps_reg", 0.05)),
        tps_clip_res_vx=float(cfg.get("tps_clip_res_vx", 4.0)),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        refine_final_dphi_scale=float(cfg.get("refine_final_dphi_scale", 1.0)),
        coarse_dphi_sigma=float(cfg.get("coarse_dphi_sigma", 0.35)),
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

    encode_fn = model._encode_cube_impl if args.no_compile else torch.compile(model._encode_cube_impl)
    b_per = max(1, int(args.blocks_per_batch))
    loader = DataLoader(
        _BlockPairDataset(my_items),
        batch_size=b_per,
        shuffle=False,
        num_workers=max(0, int(args.workers)),
        collate_fn=_collate_keep_valid,
        prefetch_factor=2 if int(args.workers) > 0 else None,
        persistent_workers=False,
    )
    print(
        f"[rank {args.rank}/{args.world}] Loaded {args.ckpt} (step={ck.get('step')}), "
        f"processing {len(my_items)} crops (blocks_per_batch={b_per}, compile={not args.no_compile})...",
        flush=True,
    )

    kept_records: list[dict] = []
    tot_raw = tot_kept = tot_agree = 0.0
    processed = 0
    next_log = 100
    off1 = (16, 16, 16)
    off1_t = torch.tensor(off1, device=device, dtype=torch.float32)

    writer_pool = ThreadPoolExecutor(max_workers=2)
    pending_writes: list[Future] = []
    t0 = time.time()
    t_warm: float | None = None

    for batch_items in loader:
        if not batch_items:
            continue
        nb = len(batch_items)
        # Stack [v1_0, v2_0, v1_1, v2_1, ...] -> (2*nb, 192, 192, 192)
        views_ct = []
        for it in batch_items:
            views_ct.append(it["ct1"])
            views_ct.append(it["ct2"])
        ct_batch = torch.stack(views_ct, dim=0).to(device, non_blocking=True)

        # Pad trailing short batch to fixed B = 2*b_per so torch.compile never recompiles on tail
        real_views = ct_batch.shape[0]
        if real_views < 2 * b_per and not args.no_compile:
            pad = ct_batch[-1:].expand(2 * b_per - real_views, -1, -1, -1)
            ct_in = torch.cat((ct_batch, pad), dim=0)
        else:
            ct_in = ct_batch

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc = encode_fn(ct_in)
            if t_warm is None:
                # Start steady-state throughput timer after the first compiled batch
                torch.cuda.synchronize()
                t_warm = time.time()

            # Discover windings for every real view, then batch ALL views into ONE decode_windings call
            view_windings: list[list[dict[str, torch.Tensor]]] = []
            all_cidx, all_anc, all_frm, all_phi, all_emb = [], [], [], [], []
            view_slices: list[tuple[int, int]] = []
            cursor = 0
            d_sz, h_sz, w_sz = enc["band_p"].shape[2:]
            emb_raw = enc["embedding"]
            half_emb = emb_raw.shape[2:] != (d_sz, h_sz, w_sz)

            for vi in range(real_views):
                if half_emb:
                    emb_3d = F.normalize(
                        F.interpolate(emb_raw[vi : vi + 1].float(), size=(d_sz, h_sz, w_sz), mode="trilinear", align_corners=False),
                        dim=1,
                        eps=1e-6,
                    )[0]
                else:
                    emb_3d = emb_raw[vi]
                discover_fn = (
                    discover_windings_from_integer_phase
                    if model.discovery_mode == "integer_phase"
                    else discover_windings_in_cube
                )
                ws = discover_fn(
                    enc["band_p"][vi, 0],
                    enc["normal_zyx"][vi],
                    emb_3d,
                    enc["phase"][vi, 0],
                    max_candidates=args.max_candidates,
                )
                view_windings.append(ws)
                n_w = len(ws)
                view_slices.append((cursor, cursor + n_w))
                cursor += n_w
                if n_w > 0:
                    all_cidx.append(torch.full((n_w,), vi, dtype=torch.long, device=device))
                    all_anc.append(torch.stack([w["anchor_zyx"] for w in ws], dim=0))
                    all_frm.append(torch.stack([w["frame_zyx"] for w in ws], dim=0))
                    all_phi.append(torch.stack([w["phi_m"] for w in ws], dim=0))
                    all_emb.append(torch.stack([w["emb_m"] for w in ws], dim=0))

            if cursor == 0:
                processed += nb
                continue

            pred_all = model.decode_windings(
                enc,
                torch.cat(all_cidx, dim=0),
                torch.cat(all_anc, dim=0),
                torch.cat(all_frm, dim=0),
                torch.cat(all_phi, dim=0),
                torch.cat(all_emb, dim=0),
            )

        pts_all = pred_all["pts_33"].float()
        if "valid_mask" in pred_all:
            val_all = pred_all["valid_mask"].bool()
        elif "valid_33" in pred_all:
            val_all = pred_all["valid_33"].float().sigmoid() > 0.5
        else:
            from vesuvius.neural_tracing.winding_models.atlas_surface.losses import compute_surface_valid_mask

            val_all = compute_surface_valid_mask(
                pts_all, enc, torch.cat(all_cidx, dim=0), spacing=float(model.spacing)
            )
        band_all = enc["band_p"][:, 0].float()

        for bi, it in enumerate(batch_items):
            v1_i = 2 * bi
            v2_i = 2 * bi + 1
            s1_a, s1_b = view_slices[v1_i]
            s2_a, s2_b = view_slices[v2_i]
            processed += 1
            if s1_b <= s1_a or s2_b <= s2_a:
                continue

            p1 = pts_all[s1_a:s1_b]
            v1 = val_all[s1_a:s1_b]
            fb1 = torch.stack([w["frame_zyx"][2] for w in view_windings[v1_i]], dim=0).to(device=device, dtype=torch.float32)
            n1 = grid_normals_torch(p1, fb1, valid=v1)

            p2 = pts_all[s2_a:s2_b]
            v2 = val_all[s2_a:s2_b]
            fb2 = torch.stack([w["frame_zyx"][2] for w in view_windings[v2_i]], dim=0).to(device=device, dtype=torch.float32)
            n2 = grid_normals_torch(p2, fb2, valid=v2)

            flips = it["flips"]
            perm = it["perm"]
            off2 = it["off2"]

            p1_224 = p1 + off1_t[None, None, None, :]
            p2_un = _invert_3d_sym_pts(p2, 192, flips, perm)
            p2_224 = p2_un + torch.tensor(off2, device=device, dtype=torch.float32)[None, None, None, :]
            inv_perm = [0, 0, 0]
            for new_ax, old_ax in enumerate(perm):
                inv_perm[old_ax] = new_ax
            n2_un = n2[..., inv_perm].clone()
            for ax, fl in enumerate(flips):
                if fl:
                    n2_un[..., ax] = -n2_un[..., ax]

            pts_np, val_np, st = build_two_view_consensus_sheets(
                p1_224, v1, n1, band_all[v1_i], off1, p2_224, v2, n2_un,
                max_view_dist=args.max_view_dist, min_verts=args.min_verts,
            )
            tot_raw += st["raw"]
            tot_kept += st["kept"]
            if pts_np.shape[0] >= args.min_sheets:
                tot_agree += st.get("mean_agree_vx", 0.0)
                wrap_id_np = _sample_sheet_phases_two_view(
                    pts_np, val_np, enc["phase"][v1_i, 0], off1, enc["phase"][v2_i, 0], off2, flips, perm
                )
                npz_path = args.out_dir / f"pseudo_{it['global_i']:05d}.npz"
                pending_writes.append(
                    writer_pool.submit(
                        _save_npz,
                        npz_path,
                        pts_np.astype(np.float16),
                        val_np.astype(np.bool_),
                        wrap_id_np,
                        args.compress,
                    )
                )
                kept_records.append({
                    "scroll": it["scroll"],
                    "ct_path": it["ct_path"],
                    "sheets_path": str(npz_path),
                    "num_sheets": int(pts_np.shape[0]),
                    "mean_verts": round(st.get("mean_verts", 0.0), 1),
                    "mean_agree_vx": round(st.get("mean_agree_vx", 0.0), 3),
                })

        # Drain completed futures so memory stays bounded
        if len(pending_writes) > 64:
            for fut in pending_writes[:32]:
                fut.result()
            pending_writes = pending_writes[32:]

        if processed >= next_log or processed >= len(my_items):
            dt = max(time.time() - (t_warm or t0), 1e-3)
            n_k = max(len(kept_records), 1)
            print(
                f"[rank {args.rank}] {processed}/{len(my_items)} | kept={len(kept_records)} "
                f"| avg_sheets={tot_kept/max(processed,1):.1f}/{tot_raw/max(processed,1):.1f} "
                f"| agree={tot_agree/n_k:.2f}vx | {max(processed - b_per, 1)/dt:.2f} blk/s",
                flush=True,
            )
            next_log += 100

    for fut in pending_writes:
        fut.result()
    writer_pool.shutdown(wait=True)

    shard_path = args.out_dir / f"shard_rank{args.rank}.json"
    shard_path.write_text(json.dumps(kept_records, indent=2))
    print(f"[rank {args.rank}] Done: saved {len(kept_records)} crops -> {shard_path} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
