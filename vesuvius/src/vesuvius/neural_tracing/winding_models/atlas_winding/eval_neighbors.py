"""Evaluate AtlasWindingModel on held-out 28-scroll tiles and unseen PHerc1667 regions.

Measures:
  1. Same-winding (Delta=0) vs different-winding (Delta>=1) separation (overall & adjacent <= 22 vx).
  2. Neighboring-winding (Delta=1) vs multi-wrap (Delta>=2) accuracy (sheet-pair & single-point-pair).
  3. Unseen PHerc1667 (level 2, 9.6 um/vx): dense phase agreement vs winding_model_9um,
     consecutive band-peak phase step (ideal = 1.00), and visual neighbor-highlight PNGs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vc_reader.reader import open_zarr
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    AtlasWindingDataset,
    build_or_load_window_index,
    load_scroll_sources,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import (
    _estimate_intervening_band_peaks,
    sample_volume_points,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.model import (
    AtlasWindingModel,
    infer_teacher_phase,
    load_winding_teacher,
)


def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    pred = scores >= threshold
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    # Exact rank-based AUROC
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        auroc = (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    else:
        auroc = float("nan")
    return {"prec": prec, "rec": rec, "f1": f1, "auroc": auroc, "n_pos": n_pos, "n_neg": n_neg}


def save_neighbor_figure(
    out_path: Path,
    ct_3d: np.ndarray,
    out: dict[str, torch.Tensor],
    title: str,
    anchor_zyx: tuple[int, int, int] | None = None,
    pts_zyx: np.ndarray | None = None,
    pts_sid: np.ndarray | None = None,
) -> None:
    band = out["band"][0, 0].sigmoid().float().cpu().numpy()
    phase = out["phase"][0, 0].float().cpu().numpy()
    emb = out["embedding"][0].float().cpu().numpy()

    if anchor_zyx is None:
        s_z, s_y, s_x = ct_3d.shape
        z_sl = s_z // 2
        y0, y1 = s_y // 3, s_y - s_y // 3
        x0, x1 = s_x // 3, s_x - s_x // 3
        # Pick highest-confidence band pixel near center
        sub = band[z_sl, y0:y1, x0:x1]
        iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
        ay, ax = y0 + int(iy), x0 + int(ix)
    else:
        z_sl, ay, ax = anchor_zyx

    ct_sl = ct_3d[z_sl]
    band_sl = band[z_sl]
    phase_sl = phase[z_sl]
    emb_sl = emb[:, z_sl]

    avec = emb_sl[:, ay, ax]
    avec = avec / max(float(np.linalg.norm(avec)), 1e-6)
    cos_map = np.tensordot(avec, emb_sl, axes=(0, 0))
    dphi = phase_sl - phase_sl[ay, ax]
    adphi = np.abs(dphi)

    # RGB overlay on CT: Red = same wrap, Green = +1 neighbor, Cyan = -1 neighbor
    ct_norm = np.clip(ct_sl.astype(np.float32) / max(float(np.percentile(ct_sl, 99)), 1.0), 0.0, 1.0)
    overlay = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    on_sheet = band_sl > 0.35
    same_m = on_sheet & (cos_map > 0.5) & (adphi < 0.45)
    nbr_p1 = on_sheet & (cos_map < 0.45) & (dphi > 0.55) & (dphi < 1.45)
    nbr_m1 = on_sheet & (cos_map < 0.45) & (dphi < -0.55) & (dphi > -1.45)
    overlay[same_m] = 0.35 * overlay[same_m] + 0.65 * np.array([1.0, 0.15, 0.15])
    overlay[nbr_p1] = 0.35 * overlay[nbr_p1] + 0.65 * np.array([0.1, 0.95, 0.2])
    overlay[nbr_m1] = 0.35 * overlay[nbr_m1] + 0.65 * np.array([0.1, 0.8, 1.0])

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(ct_sl, cmap="gray")
    if pts_zyx is not None and pts_sid is not None:
        near = np.abs(pts_zyx[:, 0] - z_sl) <= 2.5
        if near.any():
            axes[0, 0].scatter(pts_zyx[near, 2], pts_zyx[near, 1], c=pts_sid[near], cmap="tab10", s=8, alpha=0.8)
    axes[0, 0].plot(ax, ay, "r*", markersize=11)
    axes[0, 0].set_title(f"CT + query star (z={z_sl})")

    axes[0, 1].imshow(overlay)
    axes[0, 1].plot(ax, ay, "y*", markersize=11)
    axes[0, 1].set_title("Red=same, Green=+1 wrap, Cyan=-1 wrap")

    im_c = axes[0, 2].imshow(cos_map, cmap="coolwarm", vmin=-0.5, vmax=1.0)
    axes[0, 2].plot(ax, ay, "k*", markersize=10)
    fig.colorbar(im_c, ax=axes[0, 2], fraction=0.046)
    axes[0, 2].set_title("Cosine sim to star")

    axes[1, 0].imshow(band_sl, cmap="inferno", vmin=0, vmax=1)
    axes[1, 0].set_title("Predicted recto band")

    im_p = axes[1, 1].imshow(dphi, cmap="turbo", vmin=-4.0, vmax=4.0)
    fig.colorbar(im_p, ax=axes[1, 1], fraction=0.046)
    axes[1, 1].set_title("Relative phase phi - phi(star)")

    axes[1, 2].imshow(np.sin(2.0 * np.pi * phase_sl), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 2].set_title("sin(2 pi phi) wrap bands")

    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", nargs="?", type=Path, default=Path("/scratch/sean/winding_atlas/runs/atlas_winding_v1/last.pt"))
    ap.add_argument("out_dir", nargs="?", type=Path, default=Path("/scratch/sean/winding_atlas/runs/atlas_winding_v1/eval_latest"))
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--index-path", type=Path, default=None)
    ap.add_argument("--max-val-crops", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cuda")
    side = int(args.side)
    ckpt_path = args.ckpt
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.index_path or Path(
        f"/scratch/sean/winding_atlas/window_index_{side}.json" if side != 128 else "/scratch/sean/winding_atlas/window_index.json"
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step = int(ckpt.get("step", -1))
    print(f"Evaluating {ckpt_path} (side={side}, step={step}, best_score={ckpt.get('best_score', 0):.4f})", flush=True)

    model = AtlasWindingModel(embed_dim=32, trainable_blocks=0, grad_checkpointing=False, pretrained=True).to(device).eval()
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    if "ema" in ckpt:
        pmap = dict(model.named_parameters())
        for k, v in ckpt["ema"].items():
            kc = k.replace("_orig_mod.", "")
            if kc in pmap:
                pmap[kc].data.copy_(v.to(device))
    teacher = load_winding_teacher(device=device)

    # ---------------- PART 1: Held-out 1024^3-tile validation crops ----------------
    sources = load_scroll_sources("/scratch/sean/sheets_output/atlas15k_l0_prior/config.json")
    index_data = build_or_load_window_index(sources, index_path, side=side)
    val_ds = AtlasWindingDataset(index_data, "val", cache_dir="/scratch/sean/volume_cache", multiview_fraction=0.0, side=side)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_same_cos, all_same_dphi, all_same_lbl, all_adj_mask = [], [], [], []
    # Sheet-pair records: (pred_dphi_mean, pred_cos, k_band, peak_std, teacher_dphi, t_std, med_dist)
    sheet_pairs = []
    # Single point-pair records on certified pairs: (pt_dphi, pt_cos)
    point_pairs_by_k: dict[int, list[tuple[float, float]]] = {1: [], 2: [], 3: []}
    n_saved_val = 0
    max_batches = max(1, (args.max_val_crops + args.batch_size - 1) // args.batch_size)

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        ct = batch["ct"].to(device)
        pts_zyx = batch["pts_zyx"].to(device)
        pts_sid = batch["pts_sid"].to(device)
        pts_valid = batch["pts_valid"].to(device)
        dom_axis = batch["dominant_axis"].to(device)

        tphi = infer_teacher_phase(teacher, ct, dom_axis) if side == 128 else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ct)

        phi_pts = sample_volume_points(out["phase"], pts_zyx)[..., 0]
        tphi_pts = sample_volume_points(tphi[:, None], pts_zyx)[..., 0] if tphi is not None else None
        emb_pts = F.normalize(sample_volume_points(out["embedding"], pts_zyx), dim=-1, eps=1e-6)
        band_prob = out["band"][:, 0].sigmoid()

        for i in range(ct.shape[0]):
            v = pts_valid[i]
            if int(v.sum()) < 8:
                continue
            pos = pts_zyx[i, v]
            sid = pts_sid[i, v]
            ep = emb_pts[i, v]
            pp = phi_pts[i, v]
            tp = tphi_pts[i, v] if tphi_pts is not None else None
            usids = torch.unique(sid)
            if usids.numel() < 2:
                continue

            # Save up to 4 held-out visual overlays
            if n_saved_val < 4 and usids.numel() >= 3:
                pos_np = pos.cpu().numpy()
                sid_np = sid.cpu().numpy()
                z_sl = int(np.clip(np.median(pos_np[:, 0]), 12, side - 13))
                s0 = pos_np[sid_np == int(usids[0].item())]
                a_pt = s0[np.argmin(np.abs(s0[:, 0] - z_sl))]
                anchor = (z_sl, int(np.clip(round(a_pt[1]), 0, side - 1)), int(np.clip(round(a_pt[2]), 0, side - 1)))
                single_out = {k: val[i : i + 1] for k, val in out.items()}
                save_neighbor_figure(
                    out_dir / f"val_heldout_{n_saved_val}.png",
                    batch["ct"][i].numpy(),
                    single_out,
                    f"Held-out val crop #{n_saved_val} ({side}^3, {usids.numel()} GT sheets, step {step})",
                    anchor_zyx=anchor,
                    pts_zyx=pos_np,
                    pts_sid=sid_np,
                )
                n_saved_val += 1

            # Point-level same vs different metrics (subsample up to 256 pts)
            m = pos.shape[0]
            if m > 256:
                sel = torch.linspace(0, m - 1, 256, device=device).long()
                pos_s, sid_s, ep_s, pp_s = pos[sel], sid[sel], ep[sel], pp[sel]
            else:
                pos_s, sid_s, ep_s, pp_s = pos, sid, ep, pp
            tri = torch.triu(torch.ones(len(pos_s), len(pos_s), device=device, dtype=torch.bool), diagonal=1)
            sim = (ep_s @ ep_s.t())[tri].cpu().numpy()
            dphi = (pp_s[:, None] - pp_s[None, :]).abs()[tri].cpu().numpy()
            dist = torch.cdist(pos_s, pos_s)[tri].cpu().numpy()
            same = (sid_s[:, None] == sid_s[None, :])[tri].cpu().numpy()
            all_same_cos.append(sim)
            all_same_dphi.append(dphi)
            all_same_lbl.append(same)
            all_adj_mask.append(dist <= 22.0)

            # Sheet-pair Delta=1 vs Delta>=2 analysis
            sheets = []
            for s in usids:
                ms = sid == s
                if int(ms.sum()) < 8:
                    continue
                sheets.append((pp[ms], tp[ms] if tp is not None else None, ep[ms], pos[ms]))
            for a_i in range(len(sheets)):
                pa, ta, ea, xa = sheets[a_i]
                for b_i in range(a_i + 1, len(sheets)):
                    pb, tb, eb, xb = sheets[b_i]
                    k_band, med_dist, peak_std = _estimate_intervening_band_peaks(band_prob[i], xa, xb)
                    d_pred = float((pb.mean() - pa.mean()).abs().item())
                    if ta is not None and tb is not None:
                        d_t = float((tb.mean() - ta.mean()).abs().item())
                        t_std = float((ta.std(unbiased=False).square() + tb.std(unbiased=False).square()).sqrt().item())
                    else:
                        d_t, t_std = float("nan"), float("nan")
                    cos_ab = float((ea @ eb.t()).mean().item())
                    sheet_pairs.append((d_pred, cos_ab, k_band, peak_std, d_t, t_std, med_dist))

                    # High-confidence proxy for true integer wrap separation
                    if side == 128:
                        cert = k_band is not None and t_std <= 0.35 and abs(d_t - k_band) <= 0.30
                    else:
                        cert = k_band is not None and peak_std <= 0.45 and med_dist <= 120.0
                    if cert:
                        true_k = int(round(k_band))
                        bucket = min(true_k, 3)
                        k_s = min(32, len(pa), len(pb))
                        pt_dphi = (pb[:k_s] - pa[:k_s]).abs().cpu().numpy()
                        pt_cos = (ea[:k_s] * eb[:k_s]).sum(dim=-1).cpu().numpy()
                        for v_dp, v_c in zip(pt_dphi.tolist(), pt_cos.tolist()):
                            point_pairs_by_k[bucket].append((v_dp, v_c))

    cos_arr = np.concatenate(all_same_cos)
    dphi_arr = np.concatenate(all_same_dphi)
    lbl_arr = np.concatenate(all_same_lbl)
    adj_arr = np.concatenate(all_adj_mask)

    print(f"\n================ PART 1: HELD-OUT 1024^3 VAL CROPS ({side}^3, up to {args.max_val_crops} crops) ================")
    print("Task A — Same winding (Delta=0) vs Different winding (Delta>=1):")
    for tag, mask in [("ALL point pairs", np.ones_like(lbl_arr, dtype=bool)), ("HARD nearby pairs (<=22 vx)", adj_arr | lbl_arr)]:
        m_cos = binary_metrics(cos_arr[mask], lbl_arr[mask], 0.5)
        m_phi = binary_metrics(-dphi_arr[mask], lbl_arr[mask], -0.45)
        comb = (cos_arr[mask] >= 0.5) & (dphi_arr[mask] <= 0.45)
        tp = int((comb & lbl_arr[mask]).sum())
        fp = int((comb & ~lbl_arr[mask]).sum())
        fn = int((~comb & lbl_arr[mask]).sum())
        p_c = tp / max(tp + fp, 1)
        r_c = tp / max(tp + fn, 1)
        f1_c = 2 * p_c * r_c / max(p_c + r_c, 1e-9)
        print(f"  [{tag}]")
        print(f"    cos>=0.50:          prec={m_cos['prec']:.4f} rec={m_cos['rec']:.4f} F1={m_cos['f1']:.4f} AUROC={m_cos['auroc']:.4f}")
        print(f"    |dphi|<=0.45:       prec={m_phi['prec']:.4f} rec={m_phi['rec']:.4f} F1={m_phi['f1']:.4f} AUROC={m_phi['auroc']:.4f}")
        print(f"    cos>=0.5 & phi<=.45: prec={p_c:.4f} rec={r_c:.4f} F1={f1_c:.4f}")

    if side == 128:
        print("\nTask B — Neighboring winding (Delta=1) vs Multi-wrap (Delta>=2) on agreed pairs (band peaks == teacher):")
        agreed = [p for p in sheet_pairs if p[2] is not None and p[5] <= 0.35 and abs(p[4] - p[2]) <= 0.30]
    else:
        print("\nTask B — Neighboring winding (Delta=1) vs Multi-wrap (Delta>=2) on certified band-peak pairs (peak_std<=0.45):")
        agreed = [p for p in sheet_pairs if p[2] is not None and p[3] <= 0.45 and p[6] <= 120.0]
    for k_lbl, pred_fn in [("k=1 (TRUE NEIGHBORS)", lambda k: k == 1), ("k=2 (2 wraps apart)", lambda k: k == 2), ("k>=3 (3+ wraps apart)", lambda k: k >= 3)]:
        sub = [p for p in agreed if pred_fn(int(round(p[2])))]
        if not sub:
            continue
        dps = np.array([p[0] for p in sub])
        coss = np.array([p[1] for p in sub])
        exact = np.mean(np.rint(dps) == np.array([round(p[2]) for p in sub]))
        in_nbr = np.mean((dps >= 0.55) & (dps <= 1.45))
        print(
            f"  {k_lbl:22s} (n={len(sub):3d}): |dphi| mean={dps.mean():.3f} med={np.median(dps):.3f} "
            f"[p10={np.percentile(dps,10):.2f}, p90={np.percentile(dps,90):.2f}] exact_int={exact:.1%} in_[0.55,1.45]={in_nbr:.1%} mean_cos={coss.mean():.3f}"
        )

    # Single-point-pair Delta=1 classification accuracy (no sheet averaging!)
    if point_pairs_by_k[1] and (point_pairs_by_k[2] or point_pairs_by_k[3]):
        pts_1 = np.array(point_pairs_by_k[1])
        pts_gt1 = np.array(point_pairs_by_k[2] + point_pairs_by_k[3])
        all_dp = np.concatenate([pts_1[:, 0], pts_gt1[:, 0]])
        all_cs = np.concatenate([pts_1[:, 1], pts_gt1[:, 1]])
        is_1 = np.concatenate([np.ones(len(pts_1), dtype=bool), np.zeros(len(pts_gt1), dtype=bool)])
        pred_1_phi = (all_dp >= 0.55) & (all_dp <= 1.45) & (all_cs < 0.45)
        tp = int((pred_1_phi & is_1).sum())
        fp = int((pred_1_phi & ~is_1).sum())
        fn = int((~pred_1_phi & is_1).sum())
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        print(
            f"  Single-point-pair (NO sheet averaging, NO band ray!) Delta=1 vs Delta>=2 "
            f"(n1={len(pts_1)}, n2+={len(pts_gt1)}): prec={pr:.4f} rec={rc:.4f} F1={f1:.4f}"
        )

    # ---------------- PART 2: Unseen scroll PHerc1667 (level 2, 9.6 um/vx) ----------------
    print(f"\n================ PART 2: UNSEEN SCROLL PHerc1667 ({side}^3, level 2, 9.6 um/vx) ================")
    v1667 = open_zarr(
        "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
        level=2,
        cache_dir=None,
        memory_cache=128 << 20,
    )
    Z, Y, X = v1667.shape
    candidates = [
        (int(Z * 0.30), int(Y * 0.50), int(X * 0.40)),
        (int(Z * 0.45), int(Y * 0.38), int(X * 0.55)),
        (int(Z * 0.55), int(Y * 0.62), int(X * 0.48)),
        (int(Z * 0.70), int(Y * 0.48), int(X * 0.62)),
        (int(Z * 0.40), int(Y * 0.55), int(X * 0.35)),
        (int(Z * 0.60), int(Y * 0.42), int(X * 0.45)),
    ]
    evaluated_1667 = 0
    for idx_c, (z0, y0, x0) in enumerate(candidates):
        if evaluated_1667 >= 4:
            break
        ct_np = np.asarray(v1667[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side], dtype=np.uint8)
        if ct_np.shape != (side, side, side) or (ct_np > 15).mean() < 0.35 or ct_np.std() < 15.0:
            continue
        ct_t = torch.from_numpy(ct_np)[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ct_t)

        band_p = out["band"][0, 0].sigmoid()
        nrm = out["normal"][0]  # (3, Z, Y, X) in (x, y, z)
        on_b = band_p > 0.5
        if int(on_b.sum()) < 200:
            continue
        mean_n_xyz = nrm[:, on_b].abs().mean(dim=1).cpu().numpy()
        dom_ax = int(np.argmax([mean_n_xyz[2], mean_n_xyz[1], mean_n_xyz[0]]))
        # Run 128^3 teacher on center 128^3 sub-crop for cross-check
        c0 = (side - 128) // 2
        c1 = c0 + 128
        ct_center = ct_t[:, c0:c1, c0:c1, c0:c1]
        tphi = infer_teacher_phase(teacher, ct_center, torch.tensor([dom_ax], device=device))[0]

        phi = out["phase"][0, 0].float()
        emb = out["embedding"][0].float()
        phi_c = phi[c0:c1, c0:c1, c0:c1]
        fg = ct_center[0] > 10
        p_c = phi_c[fg] - phi_c[fg].mean()
        t_c = tphi[fg] - tphi[fg].mean()
        sign = 1.0 if float((p_c * t_c).sum().item()) >= 0 else -1.0
        mae_vs_wm = float((sign * p_c - t_c).abs().mean().item())
        corr_vs_wm = float(torch.corrcoef(torch.stack([sign * p_c, t_c]))[0, 1].item())

        # Cast 64 rays along dom_ax across the full side^3 volume
        band_np = band_p.cpu().numpy()
        phi_np = (sign * phi).cpu().numpy()
        emb_np = emb.cpu().numpy()
        step_dphis, adj_coss = [], []
        coords = np.linspace(16, side - 16, 8, dtype=int)
        for u in coords:
            for v_c in coords:
                if dom_ax == 0:
                    b_line = band_np[:, u, v_c]
                    p_line = phi_np[:, u, v_c]
                    e_line = emb_np[:, :, u, v_c]
                elif dom_ax == 1:
                    b_line = band_np[u, :, v_c]
                    p_line = phi_np[u, :, v_c]
                    e_line = emb_np[:, u, :, v_c]
                else:
                    b_line = band_np[u, v_c, :]
                    p_line = phi_np[u, v_c, :]
                    e_line = emb_np[:, u, v_c, :]
                peaks = []
                for t in range(3, side - 3):
                    if b_line[t] > 0.5 and b_line[t] >= b_line[t - 1] and b_line[t] >= b_line[t + 1]:
                        if not peaks or t - peaks[-1] >= 5:
                            peaks.append(t)
                for a_t, b_t in zip(peaks[:-1], peaks[1:]):
                    if 5 <= (b_t - a_t) <= 35:
                        step_dphis.append(abs(p_line[b_t] - p_line[a_t]))
                        adj_coss.append(float(np.dot(e_line[:, a_t], e_line[:, b_t])))

        sd = np.array(step_dphis) if step_dphis else np.array([np.nan])
        ac = np.array(adj_coss) if adj_coss else np.array([np.nan])
        in_one = float(np.mean((sd >= 0.6) & (sd <= 1.4))) if step_dphis else float("nan")
        print(
            f"  PHerc1667 region #{evaluated_1667} (z={z0},y={y0},x={x0}, dom_ax={dom_ax}): "
            f"vs_wm9um(center128) MAE={mae_vs_wm:.3f} r={corr_vs_wm:.3f} | "
            f"consec_band_step (n={len(step_dphis)}): med={np.nanmedian(sd):.3f} mean={np.nanmean(sd):.3f} "
            f"in_[0.6,1.4]={in_one:.1%} | adj_peak_cos={np.nanmean(ac):.3f}"
        )
        save_neighbor_figure(
            out_dir / f"pherc1667_{evaluated_1667}.png",
            ct_np,
            out,
            f"Unseen PHerc1667 ({side}^3, z={z0}, y={y0}, x={x0}) — step {step} | vs wm9um r={corr_vs_wm:.3f}",
        )
        evaluated_1667 += 1

    print(f"\nSaved visual overlays to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
