"""Dense AFV fibre labels for atlas_surface training (see `fiber_labels.py` for the stored encoding).

Runs the AFV v2 fibre model (Qualzz20/afv_fiber_9um_v2: residual-encoder nnU-Net, 1 CT channel at ~9 um, 4-class seg
background/vertical/horizontal/intersection and a sign-free fibre axis in xyz) over

  * every training and validation window of the index: its 192^3 core, which is 64-aligned, written into one
    per-scroll grid `<out>/grid/<scroll>.zarr`; absent chunks read as 255 (= missing). The ±jitter margins of a
    training crop are therefore unlabelled unless a neighbouring window covers them.
  * every standalone pseudo cube (224^3 block) of the pseudo manifests, written as its own group
    `<out>/pseudo/<key>.zarr`, key = the item's sheets file stem.
Each output is a group of four 3-D uint8 arrays, one per channel of `fiber_labels.py` (CHANNELS), because vc-delta3d
compresses 3-D chunks: grid arrays (Z, Y, X) with 64^3 chunks, pseudo arrays (224, 224, 224) in one chunk.

Each tile is predicted from a 320^3 input centred on the core (64 voxels of context for window cores, 48 for pseudo
blocks; measured: context below 64 voxels shifts the predicted class at 0.4-3% of voxels). Input normalisation is the
model's own: (ct - mean) / max(std, 10) over the tile's non-zero voxels. Volume edges are zero-padded. Inference is
bf16 with channels_last_3d and torch.compile (class agreement with fp32 99.93%, axis difference < 0.6 deg at p99).

Chunks are compressed with vc-delta3d (lossless). CT is read through vc_reader from the same cache as training.
The run resumes: tiles whose output already exists are skipped. Progress, rate and ETA are printed every --log-every s.

usage: python -m vesuvius.neural_tracing.winding_models.atlas_surface.build_fiber_labels \
          --index <window_index.json> --pseudo-manifest <m.json> [...] --afv-dir <dir> --out <dir> --cache-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vc_reader.reader import MemoryCache, open_zarr
from vc_reader.reader.writer import ZarrWriter
from vesuvius.neural_tracing.winding_models.atlas_surface.fiber_labels import CHANNELS, MISSING, encode_fiber_labels

AFV_SHA256 = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967"
TILE = 320
CHUNK = 64
WIN_CORE = 192
PSEUDO_CORE = 224
_ALLOWED_IMPORTS = ("torch.nn.",)


# ---------------------------------------------------------------------------------------------------------------------
# AFV model (built here from the repository's plans.json and weights; the repository's own model.py is not executed)
# ---------------------------------------------------------------------------------------------------------------------


class AFVFiberNet(torch.nn.Module):
    def __init__(self, plans: dict):
        super().__init__()
        from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

        arch = plans["configurations"]["3d_fullres"]["architecture"]
        args = dict(arch["arch_kwargs"])
        for key in arch["_kw_requires_import"]:
            if args[key] is not None:
                if not str(args[key]).startswith(_ALLOWED_IMPORTS):
                    raise ValueError(f"unexpected import {args[key]!r} in plans.json")
                module, name = args[key].rsplit(".", 1)
                args[key] = getattr(importlib.import_module(module), name)
        self.backbone = ResidualEncoderUNet(input_channels=1, num_classes=4, deep_supervision=False, **args)
        ch = args["features_per_stage"][0]
        self.centre = torch.nn.Conv3d(ch, 1, 1)
        self.affinity = torch.nn.Conv3d(ch, 6, 1)
        self.direction = torch.nn.Conv3d(ch, 3, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised CT (B,1,Z,Y,X) -> seg logits (B,4,...) and the raw fibre axis (B,3,...) in xyz order."""
        skips = self.backbone.encoder(x)
        dec = self.backbone.decoder
        y = skips[-1]
        for i, (up, stage) in enumerate(zip(dec.transpconvs, dec.stages)):
            y = stage(torch.cat((up(y), skips[-i - 2]), dim=1))
        return dec.seg_layers[-1](y), self.direction(y)


def load_afv(afv_dir: Path, device: torch.device) -> AFVFiberNet:
    ckpt = afv_dir / "checkpoint_final.pth"
    h = hashlib.sha256()
    with open(ckpt, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != AFV_SHA256:
        raise ValueError(f"{ckpt}: sha256 {h.hexdigest()} is not the AFV v2 checkpoint {AFV_SHA256}")
    model = AFVFiberNet(json.loads((afv_dir / "plans.json").read_text()))
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = {"backbone." + k: v for k, v in ck["network_weights"].items()}
    state.update(ck["auxiliary_weights"])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().to(memory_format=torch.channels_last_3d)


def normalize_ct(x: torch.Tensor) -> torch.Tensor:
    """The AFV model's normalisation, (ct - mean) / max(std, 10), with mean and std over non-zero voxels."""
    fg = x[x > 0]
    if fg.numel() < 2:
        return torch.zeros_like(x)
    return (x - fg.mean()) / fg.std().clamp_min(10.0)


# ---------------------------------------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------------------------------------


def plan_jobs(index: dict, pseudo_manifests: list[str]) -> list[dict]:
    """One job per window core and per pseudo block, grouped by scroll."""
    scrolls = index["scrolls"]
    jobs = []
    for split in ("val_windows", "train_windows"):
        for w in index[split]:
            s = int(w["scroll_idx"])
            jobs.append(dict(kind="win", scroll=scrolls[s]["scroll"], volume=scrolls[s]["volume"],
                             volume_level=int(scrolls[s].get("volume_level", 0)),
                             core_lo=tuple(int(v) for v in w["low_xyz"][::-1]), core=WIN_CORE))
    vol_by_name = {s["scroll"]: (s["volume"], int(s.get("volume_level", 0))) for s in scrolls}
    seen = set()
    for m in pseudo_manifests:
        data = json.loads(Path(m).read_text())
        for it in data["items"]:
            key = Path(str(it["sheets_path"])).stem
            if key in seen:
                continue
            seen.add(key)
            ct_path = str(it.get("ct_path", ""))
            npy = bool(ct_path) and os.path.isfile(ct_path)
            vol_info = vol_by_name.get(str(it.get("scroll")))
            if not npy and vol_info is None:
                continue
            volume = vol_info[0] if vol_info is not None else None
            volume_level = vol_info[1] if vol_info is not None else 0
            jobs.append(dict(kind="pseudo", scroll=str(it["scroll"]), volume=volume, volume_level=volume_level, key=key,
                             core_lo=tuple(int(v) for v in it["zyx"]), core=PSEUDO_CORE, ct_path=ct_path if npy else ""))
    jobs.sort(key=lambda j: (j["scroll"], j["kind"], j["core_lo"]))
    return jobs


def _create_group(path: Path, shape: tuple[int, int, int], chunks: tuple[int, int, int], overwrite: bool) -> list[ZarrWriter]:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".zgroup").write_text('{"zarr_format": 2}')
    return [ZarrWriter.create(path / name, shape=shape, chunks=chunks, dtype=np.uint8, compressor="vc-delta3d",
                              fill_value=MISSING, separator="/", version=2, overwrite=overwrite) for name in CHANNELS]


class Outputs:
    def __init__(self, out: Path, shapes: dict[str, tuple[int, int, int]]):
        self.out = out
        self.shapes = shapes
        self._grids: dict[str, list[ZarrWriter]] = {}
        self._lock = threading.Lock()

    def grid(self, scroll: str) -> list[ZarrWriter]:
        with self._lock:
            if scroll not in self._grids:
                path = self.out / "grid" / f"{scroll}.zarr"
                if all((path / name / ".zarray").exists() for name in CHANNELS):
                    self._grids[scroll] = [ZarrWriter.open(path / name) for name in CHANNELS]
                else:
                    self._grids[scroll] = _create_group(path, self.shapes[scroll], (CHUNK, CHUNK, CHUNK), overwrite=False)
            return self._grids[scroll]

    def pseudo_path(self, key: str) -> Path:
        return self.out / "pseudo" / f"{key}.zarr"

    def done(self, job: dict) -> bool:
        if job["kind"] == "pseudo":
            return (self.pseudo_path(job["key"]) / CHANNELS[0] / "0" / "0" / "0").exists()
        if job["scroll"] not in self.shapes:
            return False
        c = [v // CHUNK for v in job["core_lo"]]
        n = job["core"] // CHUNK
        # `write` stores channel 0 last and its last chunk last, so that chunk marks a finished tile
        return self.grid(job["scroll"])[0].chunk_exists([c[0] + n - 1, c[1] + n - 1, c[2] + n - 1])

    def write(self, job: dict, code: np.ndarray) -> None:
        """Write the channels last-to-first, so a tile counts as done only once its first channel is complete."""
        if job["kind"] == "pseudo":
            arrays = _create_group(self.pseudo_path(job["key"]), code.shape[1:], code.shape[1:], overwrite=True)
            for ch in reversed(range(len(CHANNELS))):
                arrays[ch].write_chunk((0, 0, 0), code[ch])
            return
        g = self.grid(job["scroll"])
        c = [v // CHUNK for v in job["core_lo"]]
        n = job["core"] // CHUNK
        for ch in reversed(range(len(CHANNELS))):
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        g[ch].write_chunk((c[0] + i, c[1] + j, c[2] + k),
                                          code[ch, i * CHUNK:(i + 1) * CHUNK, j * CHUNK:(j + 1) * CHUNK, k * CHUNK:(k + 1) * CHUNK])


# ---------------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------------


class Reader:
    def __init__(self, cache_dir: str, cache_mb: int, connections: int = 4):
        self.cache_dir = cache_dir
        self.cache_mb = cache_mb
        self.connections = connections
        self._local = threading.local()

    def _vol(self, url: str, level: int = 0):
        vols = getattr(self._local, "vols", None)
        if vols is None:
            vols = self._local.vols = {}
            self._local.mem = MemoryCache(self.cache_mb << 20)
        key = (url, int(level))
        if key not in vols:
            vols[key] = open_zarr(url, level=int(level), cache_dir=self.cache_dir, memory_cache=self._local.mem, threads=4,
                                  connections=self.connections, cache_writes=False)
        return vols[key]

    def tile(self, job: dict) -> np.ndarray:
        """The 320^3 uint8 input around the job's core, zero outside the volume (or around a saved pseudo crop)."""
        halo = (TILE - job["core"]) // 2
        out = np.zeros((TILE, TILE, TILE), np.uint8)
        if job["kind"] == "pseudo" and job["ct_path"]:
            a = np.load(job["ct_path"], allow_pickle=False)
            a = np.clip(a, 0, 255).astype(np.uint8) if a.dtype != np.uint8 else a
            s = [min(n, job["core"]) for n in a.shape]
            out[halo:halo + s[0], halo:halo + s[1], halo:halo + s[2]] = a[:s[0], :s[1], :s[2]]
            return out
        vol = self._vol(job["volume"], int(job.get("volume_level", 0)))
        lo = np.array(job["core_lo"]) - halo
        src_lo = np.maximum(lo, 0)
        src_hi = np.minimum(lo + TILE, np.array(vol.shape))
        if (src_hi <= src_lo).any():
            return out
        a = np.asarray(vol[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]])
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        d = src_lo - lo
        out[d[0]:d[0] + a.shape[0], d[1]:d[1] + a.shape[1], d[2]:d[2] + a.shape[2]] = a
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", required=True)
    ap.add_argument("--pseudo-manifest", action="append", default=[])
    ap.add_argument("--afv-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--readers", type=int, default=24, help="reader threads; pseudo blocks outside the local cache come from S3")
    ap.add_argument("--connections", type=int, default=8, help="S3 connections per reader thread and volume")
    ap.add_argument("--writers", type=int, default=16)
    ap.add_argument("--cache-mb", type=int, default=256, help="in-memory chunk cache per reader thread")
    ap.add_argument("--max-jobs", type=int, default=0, help="stop after this many tiles (0 = all)")
    ap.add_argument("--only", default="", help="win, pseudo or empty for both")
    ap.add_argument("--scrolls", default="", help="comma-separated scroll names to include (empty = all)")
    ap.add_argument("--batch", type=int, default=2, help="GPU inference batch size (default 2)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--log-every", type=float, default=30.0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"{time.strftime('%H:%M:%S')} stage: planning", flush=True)
    index = json.loads(Path(args.index).read_bytes())
    jobs = plan_jobs(index, args.pseudo_manifest)
    if args.only:
        jobs = [j for j in jobs if j["kind"] == args.only]
    if args.scrolls:
        keep_sc = {s.strip() for s in args.scrolls.split(",") if s.strip()}
        jobs = [j for j in jobs if j["scroll"] in keep_sc]
    reader = Reader(args.cache_dir, args.cache_mb, args.connections)
    shapes = {}
    for s in index["scrolls"]:
        shapes[s["scroll"]] = (
            tuple(int(v) for v in s["vol_shape_zyx"])
            if s.get("vol_shape_zyx")
            else tuple(reader._vol(s["volume"], int(s.get("volume_level", 0))).shape)
        )
    outputs = Outputs(args.out, shapes)
    todo = [j for j in jobs if not outputs.done(j)]
    n_written = len(jobs) - len(todo)
    if args.max_jobs:
        todo = todo[: args.max_jobs]
    n_win = sum(j["kind"] == "win" for j in todo)
    print(f"{time.strftime('%H:%M:%S')} stage done ({time.time() - t0:.0f}s): {len(jobs)} tiles planned, {n_written} already "
          f"written, {len(todo)} to do now ({n_win} window cores, {len(todo) - n_win} pseudo blocks)", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(model="Qualzz20/afv_fiber_9um_v2", checkpoint_sha256=AFV_SHA256, tile=TILE, window_core=WIN_CORE,
                pseudo_core=PSEUDO_CORE, chunk=CHUNK, encoding="fiber_labels.py", index=str(args.index),
                pseudo_manifests=list(args.pseudo_manifest), precision="bf16 autocast, channels_last_3d")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    if not todo:
        return

    print(f"{time.strftime('%H:%M:%S')} stage: loading and compiling the AFV model", flush=True)
    model = load_afv(args.afv_dir, dev)
    fn = model if args.no_compile else torch.compile(model, dynamic=False)

    in_q: queue.Queue = queue.Queue(maxsize=2 * args.readers)
    stop = threading.Event()

    def produce(part: list[dict]) -> None:
        for j in part:
            if stop.is_set():
                return
            try:
                in_q.put((j, reader.tile(j)))
            except Exception as e:  # a failed read leaves the tile for the next run
                print(f"read failed {j['scroll']} {j['core_lo']}: {e}", flush=True)
                in_q.put((j, None))

    parts = [todo[i::args.readers] for i in range(args.readers)]
    producers = [threading.Thread(target=produce, args=(p,), daemon=True) for p in parts]
    for p in producers:
        p.start()
    pool = ThreadPoolExecutor(max_workers=args.writers)
    pending: list = []
    stats = dict(done=0, empty=0, failed=0, gpu_s=0.0, wait_s=0.0)
    t_start = time.time()
    t_log = t_start
    bs = max(1, int(args.batch))
    buf: list[tuple[dict, np.ndarray]] = []

    def _flush_batch(items: list[tuple[dict, np.ndarray]]) -> None:
        if not items:
            return
        tg = time.time()
        real_b = len(items)
        xs = []
        for job_i, ct_i in items:
            x_i = torch.from_numpy(ct_i).to(dev, non_blocking=True).float()[None, None]
            xs.append(normalize_ct(x_i))
        x_b = torch.cat(xs, dim=0)
        if not args.no_compile and real_b < bs:
            x_in = torch.cat([x_b, x_b[-1:].expand(bs - real_b, -1, -1, -1, -1)], dim=0)
        else:
            x_in = x_b
        x_in = x_in.contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            seg_b, axis_xyz_b = fn(x_in)
        for bi, (job_i, _) in enumerate(items):
            halo = (TILE - job_i["core"]) // 2
            core = slice(halo, halo + job_i["core"])
            p = torch.softmax(seg_b[bi, :, core, core, core].float(), dim=0)
            axis = axis_xyz_b[bi, [2, 1, 0], core, core, core].float()
            code = encode_fiber_labels(p[2], p[1], axis, ignore=p.argmax(dim=0) == 3).cpu()
            pending.append(pool.submit(outputs.write, job_i, code.numpy()))
        stats["gpu_s"] += time.time() - tg

    last_scroll = ""
    for idx_t in range(len(todo)):
        tw = time.time()
        job, ct = in_q.get()
        stats["wait_s"] += time.time() - tw
        last_scroll = job["scroll"]
        if ct is None:
            stats["failed"] += 1
            continue
        halo = (TILE - job["core"]) // 2
        core = slice(halo, halo + job["core"])
        if not ct[core, core, core].any():
            code = torch.full((4, job["core"], job["core"], job["core"]), 0, dtype=torch.uint8)
            stats["empty"] += 1
            pending.append(pool.submit(outputs.write, job, code.numpy()))
            stats["done"] += 1
        else:
            buf.append((job, ct))
            if len(buf) >= bs:
                _flush_batch(buf)
                stats["done"] += len(buf)
                buf = []
        if idx_t == len(todo) - 1 and buf:
            _flush_batch(buf)
            stats["done"] += len(buf)
            buf = []
        pending = [f for f in pending if not f.done() or f.result() is not None]
        while len(pending) > 4 * args.writers:  # bound the backlog of compressed writes
            pending.pop(0).result()
        now = time.time()
        if now - t_log >= args.log_every or stats["done"] == len(todo):
            el = now - t_start
            rate = stats["done"] / max(el, 1e-6)
            print(f"{time.strftime('%H:%M:%S')} tiles {stats['done']}/{len(todo)} ({stats['empty']} empty, {stats['failed']} failed), "
                  f"{rate:.2f} tiles/s, elapsed {el / 60:.1f} min, ETA {(len(todo) - stats['done']) / max(rate, 1e-9) / 60:.1f} min | "
                  f"GPU {stats['gpu_s'] / max(el, 1e-6):.0%} busy, waiting for input {stats['wait_s'] / max(el, 1e-6):.0%}, write backlog {len(pending)}, "
                  f"current {last_scroll}", flush=True)
            t_log = now
    if buf:
        _flush_batch(buf)
        stats["done"] += len(buf)
        buf = []
    for f in pending:
        f.result()
    pool.shutdown()
    print(f"{time.strftime('%H:%M:%S')} done: {stats['done']} tiles in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
