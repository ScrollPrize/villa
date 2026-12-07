"""Frozen-backbone features of perpendicular crossings, pooled by fiber masks.

Per crossing one canonical crop (see `crossings`) goes through the frozen
backbone; its patch tokens are pooled five ways:

0. CLS token,
1. mean of the register tokens,
2. Gaussian mask of the inner fiber,
3. Gaussian mask of the outer fiber,
4. Gaussian mask of the connector, the segment from the inner to the outer anchor.

Writes ``features`` (n, 5, embed) float16 and the crossing ``index`` (rows of
the label file) to one ``.npz`` per split.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dinovol_2.dataset.cuda_pipeline import normalize_batch
from dinovol_2.eval.napari_visualizer import load_backbone_from_checkpoint
from dinovol_2.winding.crossings import (Crossings, balanced, crop_grid, segments_near, to_crop, token_masks,
                                         z_band_split)

POOLS = ('cls', 'registers', 'inner', 'outer', 'connector')


class CropReader:
    """Canonical crops of crossings from one pyramid level, read on a thread pool."""

    def __init__(self, crossings, volume, level, size, cache_dir, threads):
        from vc_reader.reader.zarr_group import open_group
        group = open_group(volume, cache_dir=cache_dir)
        self.array = group.array(str(level))
        self.placement = group.placement(str(level))
        self.scale = float(self.placement[0][0])
        self.crossings, self.size = crossings, size
        self.pool = ThreadPoolExecutor(threads)

    def _one(self, k):
        centre, axes = self.crossings.frame(k)
        shape, origin, columns = crop_grid(centre, axes, self.placement, self.size)
        crop = self.array.read_affine(shape, origin, columns, order=1, dtype=np.float32)
        labels = self.crossings.labels
        segments = [segments_near(self.crossings, labels[name][k], centre, axes, self.scale, self.size)
                    for name in ('inner', 'outer')]
        ends = to_crop(np.stack([labels['anchor_inner'][k], labels['anchor_outer'][k]]), centre, axes,
                       self.scale, self.size)
        segments.append(ends[None])
        return crop, segments

    def batches(self, indices, batch, lookahead):
        return prefetched(self.pool, self._one, indices, batch, lookahead)


def prefetched(pool, load, indices, batch, lookahead):
    """Batches of (crossings, [load(k)]) from the iterator `indices`, in its order;
    `lookahead` crossings are loaded ahead on `pool`, one task each."""
    from collections import deque
    pending = deque()
    def fill():
        while len(pending) < lookahead:
            k = next(indices, None)
            if k is None:
                return
            pending.append((k, pool.submit(load, k)))
    fill()
    while pending:
        taken = [pending.popleft() for _ in range(min(batch, len(pending)))]
        fill()
        yield [k for k, _ in taken], [future.result() for _, future in taken]


@torch.no_grad()
def pooled_features(loaded, reader, indices, *, batch, sigma_tokens, lookahead, log=None, log_every=50):
    """Pooled features of the crossings the iterator `indices` yields: (crossings, (n, pools, embed) float16)."""
    patch = loaded.patch_size[0]
    grid = (reader.size // patch,) * 3
    done, rows_out = [], []
    at, started = 0, time.monotonic()
    for step, (chunk, items) in enumerate(reader.batches(indices, batch, lookahead)):
        crops = torch.from_numpy(np.stack([crop for crop, _ in items]))[:, None]
        x = normalize_batch(crops, loaded.normalization_scheme, device=loaded.device,
                            intensity_properties=loaded.intensity_properties)
        with torch.autocast(loaded.device.type, dtype=torch.bfloat16):
            result = loaded.backbone(x)
        tokens = result['x_norm_patchtokens'].float()  # (b, prod(grid), embed), C order over (z, y, x)
        masks = token_masks([s for _, segments in items for s in segments], grid, patch,
                            sigma_tokens * patch, loaded.device).reshape(len(items), 3, -1)
        pooled = torch.einsum('bmn,bne->bme', masks, tokens)
        rows = torch.cat([result['x_norm_clstoken'].float()[:, None],
                          result['x_norm_regtokens'].float().mean(1, keepdim=True), pooled], dim=1)
        rows_out.append(rows.cpu().numpy().astype(np.float16))
        done.extend(chunk)
        at += len(chunk)
        if step % log_every == 0:
            rate = at / (time.monotonic() - started)
            print(json.dumps(dict(device=str(loaded.device), done=at, crossings_per_second=round(rate, 2))),
                  flush=True)
            if log is not None:
                log(at, rate)
    features = np.concatenate(rows_out) if rows_out else np.empty((0, len(POOLS), loaded.backbone.embed_dim), np.float16)
    return np.asarray(done, np.int64), features


def claimed(indices, counter):
    """The crossings of `indices` this process claims from the shared `counter`, one at a time."""
    while True:
        with counter.get_lock():
            at = counter.value
            counter.value += 1
        if at >= len(indices):
            return
        yield int(indices[at])


def _worker(rank, args, splits, counters):
    """One device: the crossings it claims from each split's shared queue, written as a shard."""
    from torch.utils.tensorboard import SummaryWriter
    device = torch.device(args.devices[rank])
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    crossings = Crossings.load(args.labels, args.fibers)
    loaded = load_backbone_from_checkpoint(args.checkpoint, device=device)
    if loaded.normalization_scheme != 'robust' or loaded.input_channels != 1:
        raise ValueError('Expected a one-channel backbone with robust normalization')
    reader = CropReader(crossings, args.volume, args.level, args.size, args.cache_dir, args.threads)
    out = Path(args.out)
    writer = SummaryWriter(str(out / 'tensorboard' / f'features-{rank}'))
    for name in ('test', 'train'):
        def log(done, rate, name=name):
            writer.add_scalar(f'features/{name}/done', done, done)
            writer.add_scalar(f'features/{name}/crossings_per_second', rate, done)
        index, features = pooled_features(loaded, reader, claimed(splits[name], counters[name]), batch=args.batch,
                                          sigma_tokens=args.sigma_tokens, lookahead=args.lookahead, log=log)
        np.savez(out / f'{name}.shard{rank}.npz', features=features, index=index)
    writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', required=True)
    parser.add_argument('--fibers', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--volume', required=True, help='OME-Zarr group of the scan the fibers live in')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--level', type=int, default=2)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--test-band', type=float, nargs=2, required=True, help='level-0 z range held out')
    parser.add_argument('--margin', type=float, required=True, help='level-0 voxels kept out of training around the band')
    parser.add_argument('--train-per-class', type=int, required=True, help='per head and class')
    parser.add_argument('--test-per-class', type=int, required=True, help='per head and class')
    parser.add_argument('--sigma-tokens', type=float, default=1.0)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--threads', type=int, default=32, help='reader threads in total, split over the devices')
    parser.add_argument('--lookahead', type=int, default=64, help='crossings read ahead of each GPU')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--extend', help='an earlier run of the same settings: its test set and training '
                        'crossings are kept with their features; only the added training crossings are computed')
    parser.add_argument('--out', required=True, help='output directory')
    args = parser.parse_args(argv)
    earlier = {}
    if args.extend:
        before = json.loads((Path(args.extend) / 'settings.json').read_text())
        same = ('labels', 'fibers', 'checkpoint', 'volume', 'level', 'size', 'test_band', 'margin', 'sigma_tokens')
        if any(before[key] != getattr(args, key) for key in same):
            raise ValueError('--extend needs a run with the same crossings, backbone and crops')
        for name in ('train', 'test'):
            data = np.load(Path(args.extend) / f'{name}.npz')
            if tuple(data['pools']) != POOLS:
                raise ValueError('--extend needs a run with the same pools')
            earlier[name] = (data['index'], data['features'])
    crossings = Crossings.load(args.labels, args.fibers)
    train, test = z_band_split(crossings, args.test_band, args.margin)
    usable = crossings.usable()
    labels, heads = crossings.labels['label'], crossings.labels['head']
    if earlier:
        chosen = dict(train=balanced(np.flatnonzero(train & usable), labels, heads, args.train_per_class, args.seed,
                                     crossings.heads, len(crossings.classes), keep=earlier['train'][0]),
                      test=earlier['test'][0])
    else:
        chosen = dict(train=balanced(np.flatnonzero(train & usable), labels, heads, args.train_per_class, args.seed,
                                     crossings.heads, len(crossings.classes)),
                      test=balanced(np.flatnonzero(test & usable), labels, heads, args.test_per_class, args.seed,
                                    crossings.heads, len(crossings.classes)))
    # What the devices compute: the chosen crossings an extended run does not have yet.
    splits = {name: np.setdiff1d(indices, earlier[name][0]) if earlier else indices
              for name, indices in chosen.items()}
    del crossings
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=1))
    for name, indices in splits.items():
        print(json.dumps(dict(split=name, crossings=int(len(chosen[name])), computed=int(len(indices)))), flush=True)
    total_threads = args.threads
    args.threads = max(1, total_threads // len(args.devices))
    context = torch.multiprocessing.get_context('spawn')
    counters = {name: context.Value('q', 0) for name in splits}
    torch.multiprocessing.spawn(_worker, args=(args, splits, counters), nprocs=len(args.devices), join=True)
    for name in splits:
        shards = [np.load(out / f'{name}.shard{rank}.npz') for rank in range(len(args.devices))]
        index = np.concatenate([shard['index'] for shard in shards] + ([earlier[name][0]] if earlier else []))
        features = np.concatenate([shard['features'] for shard in shards] + ([earlier[name][1]] if earlier else []))
        order = np.argsort(index)
        if not np.array_equal(index[order], chosen[name]):
            raise RuntimeError(f'The {name} shards do not cover the split exactly once')
        np.savez(out / f'{name}.npz', features=features[order], index=index[order], pools=np.array(POOLS))
        for rank in range(len(args.devices)):
            (out / f'{name}.shard{rank}.npz').unlink()


if __name__ == '__main__':
    main()
