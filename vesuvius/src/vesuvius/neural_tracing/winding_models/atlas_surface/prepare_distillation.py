"""Build a fixed training-only v9 target pool. No model updates or validation sampling."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from .dataset import AtlasV9Dataset
from .losses import _placement_levels, _trace_gt_normal_ray_dists
from .model import AtlasV9Model, sample_grouped_3d
from .train import _disable_thp, _v9_worker_init_fn, _warm_start_from_ema, load_v9_config
from ..triton_kernels import trilinear_upsample_3d


def candidate_windows(index, seed, limit):
    """Draw without replacement from certified training windows, balancing scrolls."""
    pool = []
    seen = set()
    for w in index["train_windows"]:
        key = (w["scroll_idx"], tuple(w["low_xyz"]))
        if key in seen or len({v for v in (w.get("wrap_ids") or {}).values() if v >= 0}) < 2:
            continue
        seen.add(key)
        pool.append(w)
    if not pool:
        raise ValueError("No multi-level certified training windows")
    order = np.random.default_rng(seed).choice(
        len(pool), size=min(limit or len(pool), len(pool)), replace=False,
        p=AtlasV9Dataset._compute_pool_probs(pool, .5),
    )
    return [pool[i] for i in order]


def extend_candidates(index, seed, previous):
    """Reconstruct a limited first draw and append only unseen training origins."""
    initial = candidate_windows(index, seed, previous["candidates"])
    for row in previous["windows"]:
        w = initial[row["id"]]
        if (w["scroll_idx"], w["low_xyz"]) != (row["scroll_idx"], row["low_xyz"]):
            raise ValueError("Prior cache does not match the candidate order")
    seen = {(w["scroll_idx"], tuple(w["low_xyz"])) for w in initial}
    remaining = [w for w in candidate_windows(index, seed, 0)
                 if (w["scroll_idx"], tuple(w["low_xyz"])) not in seen]
    return initial + remaining


@torch.no_grad()
def score_target(field, item):
    """Fit one offset from linked sheets and check the resulting crossings on every sheet."""
    device = field.device
    ids = item["sheet_wrap_id"].tolist()
    known = [i for i, k in enumerate(ids) if k >= 0]
    if len({ids[i] for i in known}) < 2:
        return None
    pts, normals, valid = (item[k].to(device) for k in ("sheet_pts_zyx", "sheet_normals", "sheet_valid"))
    valid = valid & ((pts >= 1) & (pts <= field.shape[-1] - 2)).all(-1)
    if not (valid.sum(1) >= 8).all() or not field.isfinite().all():
        return None
    samples = sample_grouped_3d(field[None], torch.zeros(len(ids), device=device, dtype=torch.long), pts)[..., 0]
    samples = [s[v] for s, v in zip(samples, valid)]
    levels = _placement_levels(samples, ids)
    shift = (levels[known] - torch.stack([samples[i].mean() for i in known])).mean()
    medians = torch.stack([s.median() for s in samples]) + shift
    # Unknown sheets have no shared ID. Check the nearest level after translation.
    targets = medians.round()
    targets[known] = levels[known]
    d = _trace_gt_normal_ray_dists(
        field[0] + shift, pts[valid], normals[valid], targets[:, None].expand_as(valid)[valid][:, None],
    )
    sheets = d.split(valid.sum(1).tolist())
    recall = torch.stack([(s <= 1.5).float().mean() for s in sheets])
    p90 = torch.stack([torch.quantile(s, .9) for s in sheets])
    return dict(shift=float(shift), sheets=len(ids), max_bias=float((medians - targets).abs().max()),
                min_recall=float(recall.min()), worst_p90=float(p90.max()),
                certified=known, bias=(medians - targets).abs().tolist(), recall=recall.tolist(),
                p90=p90.tolist(), mean_error=float(d.mean()), crop_recall=float((d <= 1.5).float().mean()),
                crop_p90=float(torch.quantile(d, .9)))


def accepted(score, pooled_p90=None):
    if score is None:
        return False
    if pooled_p90 is None:
        return score["max_bias"] <= .25 and score["min_recall"] >= .5 and score["worst_p90"] <= 4.
    return (score["crop_recall"] >= .5 and score["crop_p90"] <= pooled_p90
            and len(score["certified"]) >= 2
            and all(score["bias"][i] <= .25 and score["recall"][i] >= .5 and score["p90"][i] <= 4.
                    for i in score["certified"]))


def reselect(index, previous, pool, pooled_p90):
    """Partition approved origins into reusable fields and new inference requests."""
    available = {w["id"]: w for w in previous["windows"]}
    allowed = {(w["scroll_idx"], tuple(w["low_xyz"])) for w in index["train_windows"]}
    if len(pool) != previous["candidates"]:
        raise ValueError("Reselection requires scores for every candidate in the source cache")
    reuse, missing = [], []
    for i, w in enumerate(pool):
        key = (w["scroll_idx"], tuple(w["low_xyz"]))
        if key not in allowed:
            raise ValueError("Duplicate score or origin outside the training split")
        allowed.remove(key)
        if not accepted(w["score"], pooled_p90):
            continue
        if i not in available:
            missing.append(i)
            continue
        old = available[i]
        if (old["scroll_idx"], tuple(old["low_xyz"])) != key or old["shift"] != w["score"]["shift"]:
            raise ValueError("Stored target and score disagree")
        reuse.append(i)
    return reuse, missing


class _ScoredWindows(AtlasV9Dataset):
    def __getitem__(self, idx):
        return {"ct": torch.from_numpy(self.fixed_ct(self.windows[idx]))}


def _collate(items):
    keys = ("ct", "sheet_pts_zyx", "sheet_normals", "sheet_valid", "sheet_wrap_id")
    return [None if x is None else {k: x[k] for k in keys if k in x} for x in items]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Maximum candidates (0 scans all certified windows)")
    parser.add_argument("--pooled-p90", type=float, help="Check certified sheets individually and all points together")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scores-only", type=Path, help="Write candidate scores without caching targets")
    mode.add_argument("--extend-from", type=Path, help="Reuse a limited cache and score all remaining candidates")
    mode.add_argument("--reselect-from", type=Path, help="Use saved scores and generate only missing fields")
    args = parser.parse_args()
    if args.pooled_p90 is not None and not 0 < args.pooled_p90 < 12:
        parser.error("Pooled p90 must be positive and below the 12-voxel miss distance")
    cfg = load_v9_config(args.config)
    if not cfg["distill_cache"] or not cfg["warm_start"]:
        raise ValueError("Use the distillation config with the original v9 checkpoint")
    if cfg["disable_thp"]:
        _disable_thp()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    root = Path(cfg["distill_cache"])
    if rank == 0 and not args.scores_only:
        root.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    raw = Path(cfg["index_path"]).read_bytes()
    index = json.loads(raw)
    previous = None
    first = 0
    source = args.extend_from or args.reselect_from
    if source:
        previous = json.loads((source / "manifest.json").read_text())
        if (args.limit or previous["seed"] != cfg["seed"] or previous["side"] != cfg["side"]
                or previous["index_sha256"] != hashlib.sha256(raw).hexdigest()
                or previous["teacher"] != str(Path(cfg["warm_start"]).resolve())):
            raise ValueError("Cache reuse requires matching seed, side, training index and teacher with no limit")
    if args.reselect_from:
        path = source / "all_scores.json"
        pool = json.loads((path if path.exists() else source / "scores.json").read_text())
        reuse, missing = reselect(index, previous, pool, args.pooled_p90)
        if rank == 0:
            print(f"Reusing {len(reuse)} targets. Generating {len(missing)} more.", flush=True)
            for i in reuse:
                shutil.copyfile(source / f"{i}.npy", root / f"{i}.npy")
    elif args.extend_from:
        if previous.get("pooled_p90") != args.pooled_p90:
            raise ValueError("Use the original thresholds when extending a limited cache")
        pool = extend_candidates(index, cfg["seed"], previous)
        first = previous["candidates"]
        if rank == 0:
            for row in previous["windows"]:
                name = f"{row['id']}.npy"
                shutil.copyfile(args.extend_from / name, root / name)
            print(f"Reused {len(previous['windows'])} targets. Scoring {len(pool) - first} new windows.", flush=True)
    else:
        pool = candidate_windows(index, cfg["seed"], args.limit)
    dataset_type = _ScoredWindows if args.reselect_from else AtlasV9Dataset
    ds = dataset_type(dict(index, train_windows=pool), "train", indexed_training=True,
                        multiview_every_n_batches=0, jitter_vx=0, base_seed=cfg["seed"],
                        **{k: cfg[k] for k in ("cache_dir", "worker_cache_mb", "surface_cache_mb",
                                              "points_per_sheet", "side")})
    indices = missing[rank::world] if args.reselect_from else range(first + rank, len(pool), world)
    loader = DataLoader(Subset(ds, indices), batch_size=cfg["batch"], num_workers=cfg["workers"],
                        collate_fn=_collate, worker_init_fn=_v9_worker_init_fn, pin_memory=True)
    teacher = AtlasV9Model(init_backbone="none").to(device)
    ck = torch.load(cfg["warm_start"], weights_only=True, map_location="cpu", mmap=True)
    _warm_start_from_ema(teacher, ck)
    teacher.eval().requires_grad_(False)
    if cfg["channels_last_3d"]:
        teacher.enable_channels_last_3d()
    rows = []
    for step, batch in enumerate(loader):
        pairs = [(indices[step * cfg["batch"] + i], x) for i, x in enumerate(batch) if x is not None]
        if not pairs:
            continue
        ct = torch.stack([x["ct"] for _, x in pairs]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            phase = teacher(ct, phase_only=True)["phi_96"].float()
        if not args.reselect_from:
            fields = trilinear_upsample_3d(phase, ct.shape[-3:])
        for j, (idx, item) in enumerate(pairs):
            score = pool[idx]["score"] if args.reselect_from else score_target(fields[j], item)
            rows.append(dict(id=idx, score=score))
            if not args.scores_only and accepted(score, args.pooled_p90):
                np.save(root / f"{idx}.npy", (phase[j, 0] + score["shift"]).cpu().numpy())
        if step % 25 == 0:
            print(f"rank {rank} batches {step+1}/{len(loader)}, records {len(rows)}", flush=True)
    if world > 1:
        shards = [None] * world
        dist.all_gather_object(shards, rows)
        rows = [row for shard in shards for row in shard]
        dist.destroy_process_group()
    if rank == 0:
        scores = {row["id"]: row["score"] for row in rows}
        if args.reselect_from:
            if set(scores) != set(missing):
                raise RuntimeError("Missing inference results")
            scores = {i: w["score"] for i, w in enumerate(pool)}
        write_results(args, cfg, raw, pool, scores, ck["step"], first, previous)


def write_results(args, cfg, raw, pool, scores, step, first=0, previous=None):
    """Publish the accepted manifest last, after recording one score per candidate."""
    root = Path(cfg["distill_cache"])
    score_path = args.scores_only or root / "scores.json"
    serialized = json.dumps([dict(pool[i], score=scores.get(i)) for i in range(first, len(pool))])
    with score_path.open("x") as f:
        f.write(serialized)
    if args.scores_only:
        print(f"Scored {len(pool)} candidates")
        return
    rows = list(previous["windows"]) if args.extend_from else []
    for i, score in scores.items():
        if accepted(score, args.pooled_p90):
            w = pool[i]
            rows.append(dict(id=i, scroll_idx=w["scroll_idx"], low_xyz=w["low_xyz"], **score))
    if not rows:
        raise RuntimeError("No reliable teacher targets found")
    manifest = dict(index_sha256=hashlib.sha256(raw).hexdigest(), side=cfg["side"],
                    teacher=str(Path(cfg["warm_start"]).resolve()), step=step,
                    candidates=len(pool), seed=cfg["seed"], pooled_p90=args.pooled_p90,
                    windows=sorted(rows, key=lambda x: x["id"]))
    tmp = root / "manifest.tmp.json"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(root / "manifest.json")
    print(f"Kept {len(rows)}/{len(pool)} across {len({r['scroll_idx'] for r in rows})} scrolls")


if __name__ == "__main__":
    main()
