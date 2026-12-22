"""Whole-volume fold inference: a --planes3 fold probe over every token of a stored embedding, written as uint8 zarr.

Output: a zarr group on the embedding's token grid (same shape, ``index_to_voxel`` and level as the embedding's
``tokens``), one uint8 array per channel, 0 everywhere the embedding is empty (fold 0 there marks no data):

- ``fold``: fold probability * 255;
- ``normal_nx``, ``normal_ny``: the fold-plane normal, Lasagna's compact hemisphere encoding (flipped to n_z >= 0,
  round(n * 127 + 128); n_z = sqrt(1 - n_x^2 - n_y^2)); components in the volume's x, y, z;
- ``limb_a_nx``, ``limb_a_ny``, ``limb_b_nx``, ``limb_b_ny``: the two limb-plane normals, same encoding, unordered
  (a: the one with the larger encoded x, so the order is deterministic);
- ``turn``: the turn between the limbs, 0..180 deg -> 0..255 (fold_probe.turn_angle);
- ``peak``: the bend's apex from the token along the closing direction, level-0 voxels / 2 (255 = 510 voxels and
  beyond); meaningful near the fold only.

Blocks of --block tokens per axis (whole embedding chunks) are skipped when the embedding's scales are all zero; the
others are decoded chunk by chunk in a thread pool, run through the probe on the GPU and written by a writer pool.
Progress (blocks, tokens, rate, ETA) is logged at least every --progress-every seconds.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dinovol_2.folds.fold_probe import PEAK_SCALE, fold_fields
from dinovol_2.winding.train import head_model

CHANNELS = ('fold', 'normal_nx', 'normal_ny', 'limb_a_nx', 'limb_a_ny', 'limb_b_nx', 'limb_b_ny', 'turn', 'peak')


def hemisphere_u8(n):
    """Unit vectors (..., 3: x, y, z) -> Lasagna's (nx, ny) uint8 (flipped to n_z >= 0)."""
    n = torch.where(n[..., 2:3] < 0, -n, n)
    return [(n[..., i] * 127 + 128).round().clamp(0, 255).to(torch.uint8) for i in (0, 1)]


def encode(out, batch=1 << 16):
    """Head outputs (n, 14) -> the uint8 channels (len(CHANNELS), n); decoded in batches (batched eigh workspace)."""
    u8 = lambda v: v.round().clamp(0, 255).to(torch.uint8)
    parts = []
    for i in range(0, len(out), batch):
        f = fold_fields(out[i:i + batch].float())
        a, b = hemisphere_u8(f['limbs'][:, 0]), hemisphere_u8(f['limbs'][:, 1])
        swap = b[0] > a[0]  # limb a: the larger encoded x
        a, b = [torch.where(swap, v, w) for v, w in zip(b, a)], [torch.where(swap, w, v) for v, w in zip(b, a)]
        parts.append(torch.stack([u8(255 * f['fold']), *hemisphere_u8(f['normal']), *a, *b, u8(255 * f['turn'] / np.pi),
                                  u8(f['peak'] / 2)]))
    return torch.cat(parts, 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--probe', required=True, help='fold_rotated --planes3 probe directory (probe.pt)')
    p.add_argument('--embedding', required=True)
    p.add_argument('--out', required=True, help='output zarr group')
    p.add_argument('--device', default='cuda')
    p.add_argument('--threads', type=int, default=24, help='chunk decoding threads')
    p.add_argument('--block', type=int, default=68, help='tokens per axis per block (a multiple of the chunk side)')
    p.add_argument('--progress-every', type=float, default=60)
    p.add_argument('--z-range', type=int, nargs=2, help='only blocks starting in this token z range (a test slab)')
    args = p.parse_args(argv)
    log = lambda m: print(m, flush=True)
    from vc_reader.reader import open_zarr
    from vc_reader.reader.writer import ZarrWriter, create_group

    saved = torch.load(Path(args.probe) / 'probe.pt', map_location='cpu', weights_only=False)
    s = saved['settings']
    if not s.get('planes3') or s.get('pool', 'token') != 'token':
        raise SystemExit(f'{args.probe}: needs a --planes3 probe on single tokens')
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    tokens = open_zarr(str(Path(args.embedding) / 'tokens'), threads=args.threads)
    scales = open_zarr(str(Path(args.embedding) / 'tokens_scale'), threads=args.threads)
    grid, channels, chunk = tokens.shape[:3], int(tokens.shape[3]), int(tokens.chunks[0])
    if args.block % chunk or tokens.chunks[:3] != (chunk,) * 3:
        raise SystemExit(f'--block {args.block} must be a multiple of the cubic chunk side {chunk}')
    device = torch.device(args.device)
    model = head_model(channels, s['hidden'], s['layers'], s['dropout'], classes=14)
    model.load_state_dict(saved['state'])
    model = model.to(device).eval()

    out = Path(args.out)
    create_group(out, attrs=dict(
        description=__doc__.split('\n\n')[1], channels=list(CHANNELS), peak_voxels_per_unit=2, peak_scale=PEAK_SCALE,
        probe=str(Path(args.probe).resolve()),
        probe_settings={k: v for k, v in s.items() if isinstance(v, (int, float, str, bool, list))},
        embedding=str(Path(args.embedding).resolve()), level=attrs['level'], tokens=attrs['outputs']['tokens']))
    writers = [ZarrWriter.create(out / name, shape=grid, chunks=(args.block,) * 3, dtype=np.uint8, compressor='zstd',
                                 skip_empty=True, overwrite=True) for name in CHANNELS]

    b = args.block
    z0, z1 = args.z_range or (0, grid[0])
    blocks = [(z, y, x) for z in range(0, grid[0], b) if z0 <= z < z1 for y in range(0, grid[1], b)
              for x in range(0, grid[2], b)]
    chunk_pool, write_pool = ThreadPoolExecutor(args.threads), ThreadPoolExecutor(8)

    def read(origin):
        """The block's dequantization inputs (int8 tokens, scales) or None when empty."""
        size = tuple(min(b, n - o) for o, n in zip(origin, grid))
        s_block = np.asarray(scales.read_regions([(origin, size)])[0])
        if not s_block.any():
            return origin, size, None
        cs = [(origin[0] + dz, origin[1] + dy, origin[2] + dx) for dz in range(0, size[0], chunk)
              for dy in range(0, size[1], chunk) for dx in range(0, size[2], chunk)]
        regions = [(c + (0,), tuple(min(chunk, n - v) for v, n in zip(c, grid)) + (channels,)) for c in cs]
        q = np.empty(size + (channels,), np.int8)
        parts = tokens.read_regions(regions)

        def place(k):  # decode on first access, one chunk per thread
            c, part = cs[k], np.asarray(parts[k])
            q[tuple(slice(v - o, v - o + n) for v, o, n in zip(c, origin, part.shape[:3]))] = part
        list(chunk_pool.map(place, range(len(cs))))
        return origin, size, (q, s_block)

    started = last = time.monotonic()
    done = full = tokens_done = 0
    pending_writes = []
    with ThreadPoolExecutor(2) as ahead:
        queue = [ahead.submit(read, o) for o in blocks[:3]]
        for k in range(len(blocks)):
            origin, size, data = queue.pop(0).result()
            if k + 3 < len(blocks):
                queue.append(ahead.submit(read, blocks[k + 3]))
            done += 1
            if data is not None:
                q, s_block = data
                with torch.no_grad():
                    x = torch.from_numpy(q).to(device).reshape(-1, channels)
                    sc = torch.from_numpy(s_block).to(device).reshape(-1)
                    valid = sc > 0
                    res = torch.zeros((len(CHANNELS), len(sc)), dtype=torch.uint8, device=device)
                    idx = torch.nonzero(valid).squeeze(1)
                    for i in range(0, len(idx), 1 << 19):
                        at = idx[i:i + (1 << 19)]
                        res[:, at] = encode(model(x[at].float() * sc[at, None].float()))
                    res = res.reshape(len(CHANNELS), *size).cpu().numpy()
                region = tuple(slice(o, o + n) for o, n in zip(origin, size))
                pending_writes += [write_pool.submit(w.__setitem__, region, res[c]) for c, w in enumerate(writers)]
                full += 1
                tokens_done += int(valid.sum())
            for f in [f for f in pending_writes if f.done()]:
                f.result()  # raises a failed write
            pending_writes = [f for f in pending_writes if not f.done()]
            if time.monotonic() - last >= args.progress_every or done == len(blocks):
                last = time.monotonic()
                el = last - started
                log(f'{done}/{len(blocks)} blocks ({full} non-empty), {tokens_done / 1e6:.0f} M tokens, {el:.0f} s, '
                    f'ETA {el / done * (len(blocks) - done):.0f} s')
    for f in pending_writes:
        f.result()
    log(f'done: {out}, {tokens_done / 1e6:.0f} M tokens in {time.monotonic() - started:.0f} s')


if __name__ == '__main__':
    main()
