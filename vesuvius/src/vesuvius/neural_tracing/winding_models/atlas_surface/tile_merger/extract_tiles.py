"""Offline Pass-1 raw tile cache extractor for the 3x3x3 Tile Merger.

Runs a trained `AtlasV9Model` checkpoint (CT-only, `neighbor=None`) over every unique
`192^3` tile listed in a `block_index.json` and stores compact zstd-compressed half-res
(`96^3`) raw tile payloads (`phi_96` fp16, `band_96` uint8, `Q_96` int8, `ct_96` uint8).

Resumable: existing tiles are skipped. Uses `vc_reader` for Zarr reading and zstd compression.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vc_reader.reader import MemoryCache, compress_bytes, decompress_bytes, open_zarr
from vesuvius.neural_tracing.winding_models.atlas_surface.dataset import _coerce_raw_ct
from vesuvius.neural_tracing.winding_models.atlas_surface.model import build_v9_model
from .ops import TILE_HALF_SIDE, TILE_NATIVE_SIDE

_TILE_MAGIC = b"AMT1"
_TILE_CODEC = {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 1}


def tile_cache_path(cache_root: Path, scroll: str, low_zyx: tuple[int, int, int]) -> Path:
    z, y, x = (int(v) for v in low_zyx)
    return cache_root / scroll / f"z{z:06d}_y{y:06d}_x{x:06d}.amt1"


def save_cached_tile(
    path: Path,
    phi_96: np.ndarray,
    band_96: np.ndarray,
    q_96: np.ndarray,
    ct_96: np.ndarray,
) -> None:
    """Write a compact zstd-compressed `96^3` raw tile atomically."""
    s = int(phi_96.shape[0])
    assert phi_96.shape == (s, s, s) and band_96.shape == (s, s, s)
    assert q_96.shape == (5, s, s, s) and ct_96.shape == (s, s, s)
    phi_f16 = np.ascontiguousarray(phi_96, dtype=np.float16)
    band_u8 = np.ascontiguousarray(np.clip(np.rint(band_96 * 255.0), 0, 255), dtype=np.uint8)
    q_i8 = np.ascontiguousarray(np.clip(np.rint(q_96 * 127.0), -127, 127), dtype=np.int8)
    ct_u8 = np.ascontiguousarray(ct_96, dtype=np.uint8)

    raw = phi_f16.tobytes() + band_u8.tobytes() + q_i8.tobytes() + ct_u8.tobytes()
    comp = compress_bytes(raw, _TILE_CODEC, itemsize=1)
    header = struct.pack("<4sH", _TILE_MAGIC, s)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(header + comp)
    os.replace(tmp, path)


def load_cached_tile(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a cached `96^3` tile -> `(phi_96 f32, band_96 f32, q_96 f32, ct_96 u8)`."""
    blob = path.read_bytes()
    magic, s = struct.unpack_from("<4sH", blob, 0)
    if magic != _TILE_MAGIC:
        raise ValueError(f"Bad tile cache magic in {path}: {magic!r}")
    n = s * s * s
    raw = decompress_bytes(blob[6:], _TILE_CODEC, n * 9)
    o0 = 0
    o1 = o0 + 2 * n
    o2 = o1 + n
    o3 = o2 + 5 * n
    o4 = o3 + n
    phi_96 = np.frombuffer(raw, dtype=np.float16, count=n, offset=o0).reshape(s, s, s).astype(np.float32)
    band_96 = np.frombuffer(raw, dtype=np.uint8, count=n, offset=o1).reshape(s, s, s).astype(np.float32) * (1.0 / 255.0)
    q_96 = np.frombuffer(raw, dtype=np.int8, count=5 * n, offset=o2).reshape(5, s, s, s).astype(np.float32) * (1.0 / 127.0)
    ct_96 = np.frombuffer(raw, dtype=np.uint8, count=n, offset=o3).reshape(s, s, s).copy()
    return phi_96, band_96, q_96, ct_96


def _load_pass1_model(ckpt_path: Path, device: torch.device, *, compile_model: bool = False):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    cfg = dict(ck["cfg"])
    model = build_v9_model(
        dict(cfg, phase_snap_triton=False),
        init_backbone="none",
        grad_checkpointing=False,
    )
    raw_sd = ck.get("ema_model") or ck["model"]
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw_sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        model.enable_channels_last_3d()
    if compile_model and device.type == "cuda":
        model = torch.compile(model)
    return model, cfg


def _read_ct_crop(vol, low_zyx: tuple[int, int, int], side: int = TILE_NATIVE_SIDE) -> np.ndarray | None:
    z0, y0, x0 = (int(v) for v in low_zyx)
    d, h, w = (int(v) for v in vol.shape)
    if z0 < 0 or y0 < 0 or x0 < 0 or z0 + side > d or y0 + side > h or x0 + side > w:
        return None
    raw = _coerce_raw_ct(vol[z0 : z0 + side, y0 : y0 + side, x0 : x0 + side])
    if raw.shape != (side, side, side) or not raw.any():
        return None
    return raw


@torch.inference_mode()
def extract_tiles_for_index(
    block_index_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    *,
    volume_cache_dir: str = "/mnt/raid_nvme/volume_cache",
    device: torch.device,
    batch_size: int = 2,
    compile_model: bool = False,
    max_tiles: int = 0,
    split: str = "all",
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict[str, int]:
    """Run Pass-1 model on all tiles required by `block_index_path` and cache them in `out_dir`."""
    idx = json.loads(block_index_path.read_bytes())
    scrolls = idx["scrolls"]

    # Determine which tiles to extract
    if split == "all":
        tiles = list(idx["required_tiles"])
    else:
        blk_key = "train_blocks" if split == "train" else "val_blocks"
        stride = int(idx["tile_native_stride"])
        tset = set()
        for blk in idx[blk_key]:
            si = int(blk["scroll_idx"])
            cz, cy, cx = blk["center_zyx"]
            for dz in (-stride, 0, stride):
                for dy in (-stride, 0, stride):
                    for dx in (-stride, 0, stride):
                        tset.add((si, cz + dz, cy + dy, cx + dx))
        tiles = [{"scroll_idx": si, "low_zyx": [z, y, x]} for (si, z, y, x) in sorted(tset)]

    if num_shards > 1:
        tiles = tiles[shard_idx::num_shards]
    if max_tiles > 0:
        tiles = tiles[:max_tiles]

    # Group by scroll so Zarr chunk caches stay hot!
    by_scroll: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    skipped = 0
    for t in tiles:
        si = int(t["scroll_idx"])
        low = tuple(int(v) for v in t["low_zyx"])
        sc_name = str(scrolls[si]["scroll"])
        if tile_cache_path(out_dir, sc_name, low).is_file():
            skipped += 1
            continue
        by_scroll[si].append(low)

    todo = sum(len(v) for v in by_scroll.values())
    print(f"Pass-1 tile extraction: {todo} to run, {skipped} already cached (out={out_dir})", flush=True)
    if todo == 0:
        return {"extracted": 0, "skipped": skipped, "empty": 0}

    model, cfg = _load_pass1_model(ckpt_path, device, compile_model=compile_model)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    side = int(cfg.get("side", TILE_NATIVE_SIDE))
    mem_cache = MemoryCache(2048 << 20)  # 2 GB chunk cache

    extracted = 0
    empty = 0
    t0 = time.time()

    for si in sorted(by_scroll):
        sc = scrolls[si]
        sc_name = str(sc["scroll"])
        try:
            vol = open_zarr(
                sc["volume"],
                level=int(sc.get("volume_level", 0)),
                cache_dir=volume_cache_dir,
                cache_writes=True,
                memory_cache=mem_cache,
                threads=4,
                connections=8,
            )
        except Exception as exc:
            print(f"[EXTRACT] WARN skipping scroll={sc_name} ({sc['volume']}): {exc}", flush=True)
            continue
        # Spatial Z-Y-X order maximizes Zarr chunk cache hits
        coords = sorted(by_scroll[si])
        buf_ct: list[np.ndarray] = []
        buf_low: list[tuple[int, int, int]] = []

        def _flush() -> None:
            nonlocal extracted
            if not buf_ct:
                return
            arr = np.stack(buf_ct, axis=0)
            ct_t = torch.from_numpy(arr)
            if ct_t.dtype == torch.uint16:
                ct_t = ct_t.float()
            ct_dev = ct_t.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ct_dev)
            phi_192 = out["phi_192"].float()  # (B, 1, 192, 192, 192)
            band_192 = out["band"].float().sigmoid()
            q_192 = out["Q"].float()
            # Pool cleanly 2x -> 96^3 on GPU
            phi_96 = F.avg_pool3d(phi_192, 2, 2)[:, 0].cpu().numpy()
            band_96 = F.avg_pool3d(band_192, 2, 2)[:, 0].cpu().numpy()
            q_96 = F.avg_pool3d(q_192, 2, 2).cpu().numpy()
            # Pool CT 2x -> 96^3 uint8 (zero where any sub-voxel is background so fg mask stays strict)
            ct_f = ct_dev.float()[:, None]
            ct_max = ct_f.amax(dim=(2, 3, 4), keepdim=True).clamp_min(1.0)
            ct_u8_scale = torch.where(ct_max > 255.0, 255.0 / ct_max, torch.ones_like(ct_max))
            ct_fg = (F.avg_pool3d((ct_f > 0).float(), 2, 2) > 0.5).float()
            ct_96 = (F.avg_pool3d(ct_f * ct_u8_scale, 2, 2) * ct_fg)[:, 0].round().clamp(0, 255).to(torch.uint8).cpu().numpy()

            for i, low in enumerate(buf_low):
                save_cached_tile(tile_cache_path(out_dir, sc_name, low), phi_96[i], band_96[i], q_96[i], ct_96[i])
                extracted += 1
            buf_ct.clear()
            buf_low.clear()
            if extracted % 50 < batch_size or extracted == todo:
                dt = max(time.time() - t0, 1e-3)
                rate = extracted / dt
                eta = (todo - extracted - empty) / max(rate, 1e-6)
                print(
                    f"[EXTRACT] {extracted + empty}/{todo} (saved={extracted}, empty={empty}) "
                    f"| {rate:.2f} tiles/s | ETA {eta/60:.1f}m | scroll={sc_name}",
                    flush=True,
                )

        for low in coords:
            raw = _read_ct_crop(vol, low, side=side)
            if raw is None:
                empty += 1
                continue
            buf_ct.append(raw)
            buf_low.append(low)
            if len(buf_ct) >= batch_size:
                _flush()
        _flush()

    return {"extracted": extracted, "skipped": skipped, "empty": empty}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block-index", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", default="/mnt/raid_nvme/volume_cache")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--split", choices=("all", "train", "val"), default="all")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    res = extract_tiles_for_index(
        args.block_index,
        args.ckpt,
        args.out,
        volume_cache_dir=args.cache_dir,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        compile_model=args.compile,
        max_tiles=args.max_tiles,
        split=args.split,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )
    print(f"Done: {res}", flush=True)


if __name__ == "__main__":
    main()
