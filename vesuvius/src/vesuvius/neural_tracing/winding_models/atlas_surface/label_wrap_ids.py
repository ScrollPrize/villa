"""Offline 2-view consensus integer wrap_id labeler for human-GT window indices and pseudo-GT .npz crops.

Runs ONLY the frozen AtlasWindingModel encoder (no surface decoding) on 2 independent 3D views of
each cube and certifies cycle-consistent relative integer wrap IDs via `certify_two_view_wrap_ids`:

  - `--mode pseudo`: updates existing `.npz` pseudo-GT crops in-place (adds `wrap_id: int16 (M,)`)
    alongside `pts_zyx` and `valid`.
  - `--mode human`: labels all multi-patch windows in `window_index_192_fixed.json`, writing
    `wrap_ids: {patch_idx_str: int_wrap_id}` per window into `--out-index`.

Supports multi-GPU sharding via `--rank` / `--world` and `--merge-only` (for `--mode human`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vc_reader import tifxyz
from vc_reader.reader import MemoryCache, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_surface.geometry import certify_two_view_wrap_ids
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasSurfaceModel
from vesuvius.neural_tracing.winding_models.atlas_winding.dataset import (
    MARGIN,
    _draw_surface_in_box,
    _merge_physical_sheets,
)
from vesuvius.neural_tracing.winding_models.atlas_winding.losses import sample_volume_points


def _apply_3d_sym_vol(
    ct: np.ndarray, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> np.ndarray:
    out = ct
    flip_axes = tuple(i for i, fl in enumerate(flips) if fl)
    if flip_axes:
        out = np.flip(out, axis=flip_axes)
    if perm != (0, 1, 2):
        out = np.transpose(out, perm)
    return np.ascontiguousarray(out)


def _apply_3d_sym_pts_torch(
    pts_zyx: torch.Tensor, side: int, flips: tuple[bool, bool, bool], perm: tuple[int, int, int]
) -> torch.Tensor:
    p = pts_zyx.clone()
    for ax, fl in enumerate(flips):
        if fl:
            p[..., ax] = float(side - 1) - p[..., ax]
    if perm != (0, 1, 2):
        p = p[..., list(perm)]
    return p


def _load_winding_encoder(ckpt_path: Path, device: torch.device, *, compile_encoder: bool = True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
        refine_radii=tuple(
            tuple(r)
            for r in cfg.get(
                "refine_radii",
                (
                    (-16.0, -10.0, -5.0, 0.0, 5.0, 10.0, 16.0),
                    (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0),
                    (-3.0, -1.5, -0.75, 0.0, 0.75, 1.5, 3.0),
                ),
            )
        ),
        refine_caps=tuple(float(c) for c in cfg.get("refine_caps", (24.0, 8.0, 3.0))),
        refine_channels=int(cfg.get("refine_channels", 160)),
        refine_dilations=tuple(int(d) for d in cfg.get("refine_dilations", (1, 2, 4, 1))),
        use_local_normal_input=bool(cfg.get("use_local_normal_input", True)),
        use_local_refine_frame=bool(cfg.get("use_local_refine_frame", False)),
        use_pooled_kv_deformable=bool(cfg.get("use_pooled_kv_deformable", False)),
        use_cross_sheet_attn=False,
        coarse_span_scale=float(cfg.get("coarse_span_scale", 1.0)),
        embed_dim=int(cfg.get("embed_dim", 32)),
        half_res_winding_heads=bool(cfg.get("half_res_winding_heads", False)),
        winding_head_mode=cfg.get("winding_head_mode"),
        token_refine_dilations=tuple(int(d) for d in cfg.get("token_refine_dilations", ())),
        freeze_encoder=True,
    )
    model.load_joint_resume_state_dict(ck["model"])
    if "ema" in ck:
        pmap = dict(model.named_parameters())
        for k, v in ck["ema"].items():
            kc = k.replace("_orig_mod.", "")
            if kc in pmap and pmap[kc].shape == v.shape:
                pmap[kc].data.copy_(v)
    winding = model.winding.to(device).eval()
    winding.enable_channels_last_3d()
    del model
    fwd_fn = (
        torch.compile(lambda x: winding.forward_with_features(x, allow_grad=False)["phase"])
        if compile_encoder and device.type == "cuda"
        else (lambda x: winding.forward_with_features(x, allow_grad=False)["phase"])
    )
    return winding, fwd_fn, int(ck.get("step", -1))


def _collate_keep(batch: list[dict | None]) -> list[dict]:
    return [b for b in batch if b is not None]


class _PseudoWrapDataset(Dataset):
    def __init__(self, items: list[dict], side: int = 192, overwrite: bool = False):
        self.items = items
        self.side = int(side)
        self.overwrite = bool(overwrite)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict | None:
        it = self.items[idx]
        ct_p = Path(it["ct_path"])
        sh_p = Path(it["sheets_path"])
        if not ct_p.is_file() or not sh_p.is_file():
            return None
        try:
            with np.load(sh_p) as npz:
                if (not self.overwrite) and ("wrap_id" in npz):
                    return None
                pts_all = np.asarray(npz["pts_zyx"], dtype=np.float32)
                val_all = np.asarray(npz["valid"], dtype=bool)
            blk = np.load(ct_p, mmap_mode="r")
            bs = int(blk.shape[0])
            s = self.side
            c0 = max((bs - s) // 2, 0)
            off1 = (c0, c0, c0)
            v1 = np.array(blk[off1[0] : off1[0] + s, off1[1] : off1[1] + s, off1[2] : off1[2] + s], dtype=np.uint8)
            rng = np.random.default_rng(77000 + idx)
            max_off = max(bs - s, 0)
            off2 = tuple(int(rng.integers(0, max_off + 1)) if max_off > 0 else 0 for _ in range(3))
            flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
            perm = tuple(int(v) for v in rng.permutation(3))
            if flips == (False, False, False) and perm == (0, 1, 2):
                flips = (True, False, False)
            v2_raw = np.array(
                blk[off2[0] : off2[0] + s, off2[1] : off2[1] + s, off2[2] : off2[2] + s], dtype=np.uint8
            )
            v2 = _apply_3d_sym_vol(v2_raw, flips, perm)
        except Exception:
            return None
        return {
            "sheets_path": str(sh_p),
            "pts_zyx": pts_all,
            "valid": val_all,
            "v1": torch.from_numpy(np.ascontiguousarray(v1)),
            "v2": torch.from_numpy(np.ascontiguousarray(v2)),
            "off1": off1,
            "off2": off2,
            "flips": flips,
            "perm": perm,
        }


def _atomic_write_npz(path: str, pts_f16: np.ndarray, val_b: np.ndarray, wrap_id: np.ndarray, compress: bool) -> None:
    p = Path(path)
    tmp = p.with_suffix(".tmp.npz")
    if compress:
        np.savez_compressed(tmp, pts_zyx=pts_f16, valid=val_b, wrap_id=wrap_id)
    else:
        np.savez(tmp, pts_zyx=pts_f16, valid=val_b, wrap_id=wrap_id)
    os.replace(tmp, p)


def _run_pseudo_mode(args: argparse.Namespace, device: torch.device, fwd_fn) -> None:
    man = json.loads(args.pseudo_manifest.read_text())
    items = man["items"]
    side = int(man.get("side", 192))
    my_items = [items[i] for i in range(args.rank, len(items), args.world)]
    ds = _PseudoWrapDataset(my_items, side=side, overwrite=args.overwrite)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(args.blocks_per_batch)),
        shuffle=False,
        num_workers=max(0, int(args.workers)),
        collate_fn=_collate_keep,
        prefetch_factor=2 if int(args.workers) > 0 else None,
    )
    pool = ThreadPoolExecutor(max_workers=4)
    pending = []
    t0 = time.time()
    n_done = 0
    n_sheets_tot = 0
    n_sheets_cert = 0

    for batch in loader:
        if not batch:
            continue
        views = []
        for it in batch:
            views.append(it["v1"])
            views.append(it["v2"])
        ct_t = torch.stack(views, dim=0).to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ph_all = fwd_fn(ct_t).float()

        for bi, it in enumerate(batch):
            ph1 = ph_all[2 * bi : 2 * bi + 1]
            ph2 = ph_all[2 * bi + 1 : 2 * bi + 2]
            pts_all = it["pts_zyx"]
            val_all = it["valid"]
            k = int(pts_all.shape[0])
            off1_t = torch.tensor(it["off1"], device=device, dtype=torch.float32)
            off2_t = torch.tensor(it["off2"], device=device, dtype=torch.float32)
            flips = it["flips"]
            perm = it["perm"]

            p1_med = np.full((k,), np.nan, dtype=np.float64)
            p2_med = np.full((k,), np.nan, dtype=np.float64)
            p1_std = np.full((k,), np.nan, dtype=np.float64)
            p2_std = np.full((k,), np.nan, dtype=np.float64)

            for si in range(k):
                vm = val_all[si]
                if int(vm.sum()) < 8:
                    continue
                p_t = torch.from_numpy(pts_all[si][vm]).to(device=device, dtype=torch.float32)
                q1 = p_t - off1_t[None, :]
                in1 = (q1 >= 1.0).all(dim=-1) & (q1 <= float(side - 2)).all(dim=-1)
                q2 = _apply_3d_sym_pts_torch(p_t - off2_t[None, :], side, flips, perm)
                in2 = (q2 >= 1.0).all(dim=-1) & (q2 <= float(side - 2)).all(dim=-1)
                both = in1 & in2
                if int(both.sum().item()) < 8:
                    continue
                v1_p = sample_volume_points(ph1, q1[both][None])[0, :, 0]
                v2_p = sample_volume_points(ph2, q2[both][None])[0, :, 0]
                p1_med[si] = float(v1_p.median().item())
                p2_med[si] = float(v2_p.median().item())
                p1_std[si] = float(v1_p.std(unbiased=False).item())
                p2_std[si] = float(v2_p.std(unbiased=False).item())

            wids = certify_two_view_wrap_ids(
                p1_med,
                p2_med,
                std_v1=p1_std,
                std_v2=p2_std,
                max_sheet_std=args.max_sheet_std,
                max_round_err=args.max_round_err,
                max_view_disagree=args.max_view_disagree,
            )
            n_done += 1
            n_sheets_tot += k
            n_sheets_cert += int((wids >= 0).sum())
            pending.append(
                pool.submit(
                    _atomic_write_npz,
                    it["sheets_path"],
                    pts_all.astype(np.float16),
                    val_all.astype(np.bool_),
                    wids,
                    args.compress,
                )
            )
        if len(pending) > 64:
            for f in pending:
                f.result()
            pending.clear()
        if n_done % 100 < len(batch):
            dt = max(time.time() - t0, 1e-3)
            frac = n_sheets_cert / max(n_sheets_tot, 1)
            print(
                f"[rank {args.rank}/{args.world} pseudo] {n_done}/{len(my_items)} "
                f"({n_done/dt:.2f} crops/s) cert_sheets={100*frac:.1f}%",
                flush=True,
            )

    for f in pending:
        f.result()
    pool.shutdown(wait=True)
    dt = max(time.time() - t0, 1e-3)
    print(
        f"[rank {args.rank}/{args.world} pseudo DONE] labeled={n_done} crops in {dt:.1f}s "
        f"| cert_sheets={n_sheets_cert}/{n_sheets_tot} ({100*n_sheets_cert/max(n_sheets_tot,1):.1f}%)",
        flush=True,
    )


class _HumanWrapDataset(Dataset):
    def __init__(self, index_data: dict, tasks: list[tuple[str, int]], cache_dir: Path | None):
        self.side = int(index_data["side"])
        self.scrolls = index_data["scrolls"]
        self.index_data = index_data
        self.tasks = tasks
        self.cache_dir = cache_dir
        self._volumes: dict[int, object] = {}
        self._mem_cache = None
        self._patch_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.scroll_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for s_meta in self.scrolls:
            ps = s_meta["patches"]
            if ps:
                lo = np.array([p["bbox_min"] for p in ps], dtype=np.float32)
                hi = np.array([p["bbox_max"] for p in ps], dtype=np.float32)
            else:
                lo = np.zeros((0, 3), dtype=np.float32)
                hi = np.zeros((0, 3), dtype=np.float32)
            self.scroll_boxes.append((lo, hi))

    def _get_vol(self, s_idx: int):
        if s_idx not in self._volumes:
            if self._mem_cache is None:
                self._mem_cache = MemoryCache(256 << 20)
            self._volumes[s_idx] = open_zarr(
                self.scrolls[s_idx]["volume"],
                level=0,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
                memory_cache=self._mem_cache,
            )
        return self._volumes[s_idx]

    def _get_patch(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        if path not in self._patch_cache:
            if len(self._patch_cache) >= 512:
                self._patch_cache.pop(next(iter(self._patch_cache)))
            surf = tifxyz.read(path)
            self._patch_cache[path] = (
                np.asarray(surf.xyz, dtype=np.float32),
                np.asarray(surf.valid, dtype=bool),
            )
        return self._patch_cache[path]

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, idx: int) -> dict | None:
        split_key, win_idx = self.tasks[idx]
        win = self.index_data[split_key][win_idx]
        s_idx = int(win["scroll_idx"])
        low_xyz = np.array(win["low_xyz"], dtype=np.int64)
        s = self.side
        try:
            vol = self._get_vol(s_idx)
            x0, y0, z0 = int(low_xyz[0]), int(low_xyz[1]), int(low_xyz[2])
            if x0 < 0 or y0 < 0 or z0 < 0:
                return None
            ct = np.asarray(vol[z0 : z0 + s, y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)
            if ct.shape != (s, s, s) or (ct == 0).mean() > 0.65:
                return None
        except Exception:
            return None

        lower = (low_xyz - MARGIN).astype(np.float32)
        upper = (low_xyz + s + MARGIN).astype(np.float32)
        box_lo, box_hi = self.scroll_boxes[s_idx]
        near = np.flatnonzero(((box_lo < upper) & (box_hi + 1.0 > lower)).all(axis=1))
        if near.size < 2:
            return None

        patches = self.scrolls[s_idx]["patches"]
        drawn = []
        drawn_pidx: list[int] = []
        for p_i in near:
            try:
                xyz, valid = self._get_patch(patches[int(p_i)]["path"])
            except Exception:
                continue
            pts, nrms = _draw_surface_in_box(xyz, valid, lower, upper)
            if len(pts) == 0:
                continue
            local = np.rint(pts - lower).astype(np.int64)
            keep = ((local >= 0) & (local < s + 2 * MARGIN)).all(axis=1)
            if int(keep.sum()) >= 50:
                drawn.append((local[keep], nrms[keep]))
                drawn_pidx.append(int(p_i))
        if len(drawn) < 2:
            return None

        ids = _merge_physical_sheets(drawn)
        sheet_pts: dict[int, list[np.ndarray]] = {}
        sheet_patches: dict[int, list[int]] = {}
        for k_i, (pts_xyz, _) in enumerate(drawn):
            sid = ids[k_i]
            pts_zyx = pts_xyz[:, ::-1]
            in_core = ((pts_zyx >= MARGIN + 2) & (pts_zyx < s + MARGIN - 2)).all(axis=1)
            if in_core.any():
                sheet_pts.setdefault(sid, []).append((pts_zyx[in_core] - MARGIN).astype(np.float32))
                sheet_patches.setdefault(sid, []).append(drawn_pidx[k_i])

        sids = sorted(sheet_pts.keys())
        if len(sids) < 2:
            return None

        rng = np.random.default_rng(91000 + idx)
        pts_list: list[np.ndarray] = []
        patches_list: list[list[int]] = []
        for sid in sids:
            arr = np.concatenate(sheet_pts[sid], axis=0)
            if arr.shape[0] < 16:
                continue
            if arr.shape[0] > 256:
                pick = rng.choice(arr.shape[0], size=256, replace=False)
                arr = arr[pick]
            pts_list.append(arr)
            patches_list.append(sheet_patches[sid])
        if len(pts_list) < 2:
            return None

        flips = tuple(bool(v) for v in rng.integers(0, 2, size=3))
        perm = tuple(int(v) for v in rng.permutation(3))
        if flips == (False, False, False) and perm == (0, 1, 2):
            flips = (True, False, False)
        v2 = _apply_3d_sym_vol(ct, flips, perm)

        return {
            "split_key": split_key,
            "win_idx": win_idx,
            "pts_list": pts_list,
            "patches_list": patches_list,
            "v1": torch.from_numpy(np.ascontiguousarray(ct)),
            "v2": torch.from_numpy(np.ascontiguousarray(v2)),
            "flips": flips,
            "perm": perm,
        }


def _run_human_mode(args: argparse.Namespace, device: torch.device, fwd_fn) -> None:
    index_data = json.loads(args.index_path.read_text())
    side = int(index_data["side"])
    shard_dir = args.shard_dir or (args.out_index.parent / f"{args.out_index.stem}_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        merged_count = 0
        for sf in sorted(shard_dir.glob("shard_rank*.json")):
            rec_list = json.loads(sf.read_text())
            for rec in rec_list:
                index_data[rec["split_key"]][int(rec["win_idx"])]["wrap_ids"] = rec["wrap_ids"]
                merged_count += 1
        tmp = args.out_index.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(index_data))
        os.replace(tmp, args.out_index)
        print(f"Merged {merged_count} certified human windows -> {args.out_index}", flush=True)
        return

    all_tasks: list[tuple[str, int]] = []
    for sk in ("train_windows", "val_windows"):
        for wi, w in enumerate(index_data.get(sk, [])):
            if int(w.get("n_patches", 0)) >= 2:
                all_tasks.append((sk, wi))
    # Sort by (scroll_idx, low_xyz) for Zarr disk-cache locality across consecutive windows
    all_tasks.sort(
        key=lambda t: (
            int(index_data[t[0]][t[1]]["scroll_idx"]),
            tuple(int(v) for v in index_data[t[0]][t[1]]["low_xyz"]),
        )
    )
    my_tasks = [all_tasks[i] for i in range(args.rank, len(all_tasks), args.world)]
    ds = _HumanWrapDataset(index_data, my_tasks, args.cache_dir)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(args.blocks_per_batch)),
        shuffle=False,
        num_workers=max(0, int(args.workers)),
        collate_fn=_collate_keep,
        prefetch_factor=2 if int(args.workers) > 0 else None,
    )

    t0 = time.time()
    records: list[dict] = []
    n_done = 0
    n_cert_win = 0
    for batch in loader:
        if not batch:
            continue
        views = []
        for it in batch:
            views.append(it["v1"])
            views.append(it["v2"])
        ct_t = torch.stack(views, dim=0).to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ph_all = fwd_fn(ct_t).float()

        for bi, it in enumerate(batch):
            ph1 = ph_all[2 * bi : 2 * bi + 1]
            ph2 = ph_all[2 * bi + 1 : 2 * bi + 2]
            pts_list = it["pts_list"]
            patches_list = it["patches_list"]
            k = len(pts_list)
            p1_med = np.full((k,), np.nan, dtype=np.float64)
            p2_med = np.full((k,), np.nan, dtype=np.float64)
            p1_std = np.full((k,), np.nan, dtype=np.float64)
            p2_std = np.full((k,), np.nan, dtype=np.float64)
            for si in range(k):
                p_t = torch.from_numpy(pts_list[si]).to(device=device, dtype=torch.float32)
                q2 = _apply_3d_sym_pts_torch(p_t, side, it["flips"], it["perm"])
                v1_p = sample_volume_points(ph1, p_t[None])[0, :, 0]
                v2_p = sample_volume_points(ph2, q2[None])[0, :, 0]
                p1_med[si] = float(v1_p.median().item())
                p2_med[si] = float(v2_p.median().item())
                p1_std[si] = float(v1_p.std(unbiased=False).item())
                p2_std[si] = float(v2_p.std(unbiased=False).item())

            wids = certify_two_view_wrap_ids(
                p1_med,
                p2_med,
                std_v1=p1_std,
                std_v2=p2_std,
                max_sheet_std=args.max_sheet_std,
                max_round_err=args.max_round_err,
                max_view_disagree=args.max_view_disagree,
            )
            wrap_map: dict[str, int] = {}
            for si, wid in enumerate(wids.tolist()):
                if wid >= 0:
                    for p_i in patches_list[si]:
                        wrap_map[str(int(p_i))] = int(wid)
            n_done += 1
            if len(set(wrap_map.values())) >= 2:
                n_cert_win += 1
                records.append({
                    "split_key": it["split_key"],
                    "win_idx": int(it["win_idx"]),
                    "wrap_ids": wrap_map,
                })
        if n_done % 100 < len(batch):
            dt = max(time.time() - t0, 1e-3)
            print(
                f"[rank {args.rank}/{args.world} human] {n_done}/{len(my_tasks)} "
                f"({n_done/dt:.2f} win/s) cert_win={100*n_cert_win/max(n_done,1):.1f}%",
                flush=True,
            )

    shard_path = shard_dir / f"shard_rank{args.rank:02d}.json"
    shard_path.write_text(json.dumps(records))
    dt = max(time.time() - t0, 1e-3)
    print(
        f"[rank {args.rank}/{args.world} human DONE] {n_done} windows in {dt:.1f}s "
        f"| certified={n_cert_win} -> {shard_path}",
        flush=True,
    )
    if args.world == 1:
        for rec in records:
            index_data[rec["split_key"]][int(rec["win_idx"])]["wrap_ids"] = rec["wrap_ids"]
        tmp = args.out_index.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(index_data))
        os.replace(tmp, args.out_index)
        print(f"Wrote updated index -> {args.out_index}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("pseudo", "human"), required=True)
    ap.add_argument("--ckpt", type=Path, default=None, help="Teacher checkpoint (e.g. v5/ckpt_020000.pt)")
    ap.add_argument("--pseudo-manifest", type=Path, default=None, help="pseudo_manifest.json (for --mode pseudo)")
    ap.add_argument("--index-path", type=Path, default=None, help="window_index_192_fixed.json (for --mode human)")
    ap.add_argument("--out-index", type=Path, default=None, help="Output index JSON path (for --mode human)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Zarr disk cache dir (for --mode human)")
    ap.add_argument("--shard-dir", type=Path, default=None, help="Shard directory for multi-GPU --mode human")
    ap.add_argument("--blocks-per-batch", type=int, default=2, help="Cubes per GPU forward (2 => 4 views)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true", help="Re-label .npz files that already have wrap_id")
    ap.add_argument("--compress", action="store_true", help="Use np.savez_compressed when writing .npz")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--merge-only", action="store_true", help="Merge human shards into --out-index")
    ap.add_argument("--max-sheet-std", type=float, default=0.25)
    ap.add_argument("--max-round-err", type=float, default=0.28)
    ap.add_argument("--max-view-disagree", type=float, default=0.25)
    args = ap.parse_args()

    if args.mode == "human":
        if args.index_path is None:
            ap.error("--index-path is required for --mode human")
        if args.out_index is None:
            args.out_index = args.index_path.with_name(f"{args.index_path.stem}_wrapids.json")
        if args.merge_only:
            _run_human_mode(args, torch.device("cpu"), None)
            return

    if args.mode == "pseudo" and args.pseudo_manifest is None:
        ap.error("--pseudo-manifest is required for --mode pseudo")
    if args.ckpt is None:
        ap.error("--ckpt is required unless --merge-only is set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, fwd_fn, step = _load_winding_encoder(args.ckpt, device, compile_encoder=(not args.no_compile))
    print(f"[rank {args.rank}/{args.world}] Loaded encoder from {args.ckpt} (step={step}) on {device}", flush=True)

    if args.mode == "pseudo":
        _run_pseudo_mode(args, device, fwd_fn)
    else:
        _run_human_mode(args, device, fwd_fn)


if __name__ == "__main__":
    main()
