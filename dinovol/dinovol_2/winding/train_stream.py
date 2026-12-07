"""Train the winding classifier on samples streamed from the embedding (no pre-extracted features).

Input (``--input``):

* ``tokens``: a crop of ``--crop`` tokens per side around the crossing (the ``tokens`` array), each token its
  dequantized vector plus 6 geometric channels (Gaussian distance to the inner fiber, outer fiber and connector;
  position in the crossing frame) - ``vc_object_store.FiberCrossingSampler.token_crops``;
* ``dense``: the ``dense`` array at ``--samples`` points along the line through both anchors (from ``--from`` to
  ``--to``, 0 the inner anchor, 1 the outer), each sample its vector plus its position on the line -
  ``FiberCrossingSampler.dense_rays``.

Model: the sequence (tokens or ray samples) is projected, a CLS token added, a transformer encoder run, and the
CLS output classified by the head of the crossing (``hv`` or ``vh``: two 3-class outputs on one trunk). A learned
embedding of the sequence position is added unless ``--no-position`` (the model then sees the tokens as a set; for
token crops their position is left to the geometric channels).

Splits: the test crossings of an earlier features run (``--like``), the training crossings outside its test band
and margin; of those, the ones in ``--val-band`` are held out for validation (and those within ``--val-margin``
dropped). An epoch is ``--epoch-samples`` random training crossings; after each the validation subset and the
test set are scored, the epoch with the lowest validation loss is kept. ``--augment`` (tokens only) maps each
training crop by a random one of the 48 symmetries of the cube (axis permutations and flips of the token grid; every
token keeps its vector and geometric channels - the embedding itself is not rotated). Error rates go to TensorBoard
(``<out>/tensorboard``) and ``report.json``.

Multi-GPU: started by ``torchrun --nproc-per-node N``, every process trains on its own GPU (its local rank) with
its own sampler (``--memory-fraction`` of the RAM for its cache) on 1/N of each epoch's crossings, ``--batch`` / N
per step (the global batch stays ``--batch``); gradients are averaged (DDP). Rank 0 evaluates and writes.
"""
import argparse
import copy
import itertools
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from dinovol_2.winding.crossings import Crossings, z_band_split


class SequenceClassifier(nn.Module):
    def __init__(self, width_in, width, layers, heads, dropout, length, outputs, classes, position=True):
        super().__init__()
        self.norm = nn.LayerNorm(width_in)
        self.project = nn.Linear(width_in, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.position = None
        if position:
            self.position = nn.Parameter(torch.zeros(1, length + 1, width))
            nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.outputs, self.classes = outputs, classes
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs * classes))

    def forward(self, x, head):
        tokens = self.project(self.norm(x))
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        if self.position is not None:
            tokens = tokens + self.position
        logits = self.out(self.encoder(tokens)[:, 0]).view(len(x), self.outputs, self.classes)
        return logits[torch.arange(len(x), device=x.device), head]


def cube_symmetries(crop):
    """(48, crop^3) token orders of a crop^3 grid (row-major ZYX), one per axis permutation and flip."""
    grid = np.arange(crop ** 3).reshape(crop, crop, crop)
    out = []
    for axes in itertools.permutations(range(3)):
        for flips in itertools.product((False, True), repeat=3):
            g = grid.transpose(axes)
            for k, f in enumerate(flips):
                if f:
                    g = np.flip(g, k)
            out.append(g.reshape(-1))
    return np.stack(out)


class Stream:
    """Batches of (inputs, head, label) from the native sampler, prepared on a background thread."""

    def __init__(self, sampler, args, labels, heads, value_scale, device):
        self.sampler, self.args, self.labels, self.heads = sampler, args, labels, heads
        self.value_scale, self.device = value_scale, device
        self.symmetries = torch.from_numpy(cube_symmetries(args.crop)).to(device) if args.augment else None

    def fetch(self, index):
        a = self.args
        if a.input == 'tokens':
            b = self.sampler.token_crops(np.ascontiguousarray(index, np.int64), a.crop, a.sigma_tokens)
            return dict(tokens=torch.from_numpy(b['tokens']), scale=torch.from_numpy(b['scale']),
                        geometry=torch.from_numpy(b['geometry']))
        values = self.sampler.dense_rays(np.ascontiguousarray(index, np.int64), a.samples, a.ray_from, a.ray_to)
        return dict(values=torch.from_numpy(values))

    def inputs(self, raw):
        """Device tensors (batch, length, width) from a fetched batch."""
        d = self.device
        if 'tokens' in raw:
            x = raw['tokens'].to(d, non_blocking=True).float() * raw['scale'].to(d)[..., None]
            return torch.cat([x, raw['geometry'].to(d)], dim=-1)
        x = raw['values'].to(d, non_blocking=True).float() * self.value_scale
        a = self.args
        t = torch.linspace(a.ray_from, a.ray_to, a.samples, device=d)[None, :, None].expand(len(x), -1, 1)
        return torch.cat([x, t], dim=-1)

    def batches(self, index, batch, depth=6, augment=False):
        """(inputs, head, label) per batch of `index`, fetched ahead on a thread; `augment`: random cube symmetries."""
        chunks = [index[i:i + batch] for i in range(0, len(index), batch)]
        q = queue.Queue(depth)
        def work():
            for chunk in chunks:
                q.put((chunk, self.fetch(chunk)))
            q.put(None)
        threading.Thread(target=work, daemon=True).start()
        while (item := q.get()) is not None:
            chunk, raw = item
            x = self.inputs(raw)
            if augment:
                order = self.symmetries[torch.randint(len(self.symmetries), (len(x),), device=self.device)]
                x = torch.gather(x, 1, order[..., None].expand(-1, -1, x.shape[-1]))
            yield (x, torch.from_numpy(self.heads[chunk]).to(self.device),
                   torch.from_numpy(self.labels[chunk]).to(self.device))


def evaluate(model, stream, index, batch, loss_fn, HEADS, CLASSES):
    model.eval()
    logits, heads, labels = [], [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for x, h, y in stream.batches(index, batch):
            logits.append(model(x, h).float()); heads.append(h); labels.append(y)
    logits, heads, labels = torch.cat(logits), torch.cat(heads), torch.cat(labels)
    out = {}
    for k, name in enumerate(HEADS):
        s = heads == k
        pred = logits[s].argmax(1)
        confusion = np.zeros((len(CLASSES), len(CLASSES)), np.int64)
        np.add.at(confusion, (labels[s].cpu().numpy(), pred.cpu().numpy()), 1)
        out[name] = dict(loss=float(loss_fn[k](logits[s], labels[s])), error=float((pred != labels[s]).float().mean()),
                         crossings=int(s.sum()), confusion=confusion.tolist())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', required=True)
    parser.add_argument('--fibers', required=True)
    parser.add_argument('--embedding', required=True)
    parser.add_argument('--volume', required=True, help='the scan of the embedding (for its level placement)')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--like', required=True, help='an earlier features run: its test crossings, test band and margin')
    parser.add_argument('--input', choices=('tokens', 'dense'), required=True)
    parser.add_argument('--crop', type=int, default=12)
    parser.add_argument('--sigma-tokens', type=float, default=1.0)
    parser.add_argument('--augment', action='store_true', help='random cube symmetries of the training token crops')
    parser.add_argument('--no-position', action='store_true', help='no learned position embedding')
    parser.add_argument('--samples', type=int, default=48)
    parser.add_argument('--from', dest='ray_from', type=float, default=-0.5)
    parser.add_argument('--to', dest='ray_to', type=float, default=1.5)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--attention-heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--epoch-samples', type=int, default=200000)
    parser.add_argument('--val-band', type=float, nargs=2, default=(9000., 10000.))
    parser.add_argument('--val-margin', type=float, default=1800.)
    parser.add_argument('--val-samples', type=int, default=20000)
    parser.add_argument('--sampler-workers', type=int, default=32)
    parser.add_argument('--reader-threads', type=int, default=16)
    parser.add_argument('--memory-fraction', type=float, default=0.5, help='RAM fraction for the sampler cache (per process)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.augment and args.input != 'tokens':
        parser.error('--augment needs --input tokens')
    if args.augment and args.no_position:
        parser.error('--augment does nothing without a position embedding (the model sees the tokens as a set)')
    from torch.utils.tensorboard import SummaryWriter
    from vc_object_store import FiberCrossingSampler
    from vc_reader.reader.zarr_group import open_group
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if world > 1:
        if args.batch % world:
            parser.error('--batch must be a multiple of the number of processes')
        dist.init_process_group('nccl')
        args.device = f"cuda:{os.environ['LOCAL_RANK']}"
    torch.manual_seed(args.seed + rank)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    crossings = Crossings.load(args.labels, args.fibers)
    L, F = crossings.labels, crossings.fibers
    HEADS, CLASSES = crossings.heads, crossings.classes
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    scale, offset = open_group(args.volume, cache_dir=args.cache_dir).placement(str(attrs['level']))
    fiber = lambda names: np.ascontiguousarray(np.searchsorted(F['ids'], names), np.int64)
    sampler = FiberCrossingSampler(args.embedding, np.ascontiguousarray(F['offset'], np.int64),
                                   np.ascontiguousarray(F['xyz'], np.float32), fiber(L['inner']), fiber(L['outer']),
                                   np.ascontiguousarray(L['anchor_inner'], np.float64),
                                   np.ascontiguousarray(L['anchor_outer'], np.float64), float(scale[0]), float(offset[0]),
                                   workers=args.sampler_workers, reader_threads=args.reader_threads,
                                   memory_fraction=args.memory_fraction)
    value_scale = json.loads((Path(args.embedding) / 'dense' / '.zattrs').read_text())['value_scale'] \
        if args.input == 'dense' else 1.0
    labels = np.asarray(L['label'], np.int64)
    heads = np.array([HEADS.index(h) for h in L['head']], np.int64)
    like = json.loads((Path(args.like) / 'settings.json').read_text())
    test = np.load(Path(args.like) / 'test.npz')['index']
    train, _ = z_band_split(crossings, like['test_band'], like['margin'])
    train &= crossings.usable()
    z = L['anchor_inner'][:, 2]
    lo, hi = args.val_band
    val = train & (z >= lo) & (z < hi)
    train &= (z < lo - args.val_margin) | (z >= hi + args.val_margin)
    train, val = np.flatnonzero(train), np.flatnonzero(val)
    val = np.sort(rng.choice(val, min(args.val_samples, len(val)), replace=False))
    stream = Stream(sampler, args, labels, heads, value_scale, device)
    width_in = (int(attrs['outputs']['tokens']['shape_zyxc'][3]) + 6 if args.input == 'tokens'
                else int(attrs['outputs']['dense']['shape_zyxc'][3]) + 1)
    length = args.crop ** 3 if args.input == 'tokens' else args.samples
    model = SequenceClassifier(width_in, args.width, args.layers, args.attention_heads, args.dropout, length,
                               len(HEADS), len(CLASSES), position=not args.no_position).to(device)
    trained = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    per_rank = args.epoch_samples // world
    steps = args.epochs * int(np.ceil(per_rank / (args.batch // world)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    loss_fn = []
    for k in range(len(HEADS)):
        counts = np.bincount(labels[train][heads[train] == k], minlength=len(CLASSES)).astype(np.float32)
        loss_fn.append(nn.CrossEntropyLoss(weight=torch.from_numpy(counts.sum() / (len(CLASSES) * counts)).to(device)))
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'settings.json').write_text(json.dumps(dict(vars(args), processes=world), indent=1))
        writer = SummaryWriter(str(out / 'tensorboard'))
        print(json.dumps(dict(train=len(train), val=len(val), test=len(test), processes=world,
                              parameters=sum(p.numel() for p in model.parameters()))), flush=True)
    best = dict(loss=float('inf'))
    step = 0
    for epoch in range(args.epochs):
        model.train()
        started, seen, total = time.monotonic(), 0, 0.0
        epoch_index = rng.choice(train, per_rank * world, replace=False)[rank::world]
        for x, h, y in stream.batches(epoch_index, args.batch // world, augment=args.augment):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = trained(x, h).float()
            loss = sum(loss_fn[k](logits[h == k], y[h == k]) * (h == k).float().mean()
                       for k in range(len(HEADS)) if (h == k).any())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            seen += len(y)
            total += float(loss.detach()) * len(y)
            if rank == 0 and step % 100 == 0:
                writer.add_scalar('train/loss', float(loss), step)
                writer.add_scalar('train/crossings_per_second', world * seen / (time.monotonic() - started), step)
        if rank != 0:
            dist.barrier()
            continue
        v = evaluate(model, stream, val, args.batch * 2, loss_fn, HEADS, CLASSES)
        t = evaluate(model, stream, test, args.batch * 2, loss_fn, HEADS, CLASSES)
        for name in HEADS:
            for split, r in (('val', v), ('test', t)):
                writer.add_scalar(f'{name}/error/{split}', 100 * r[name]['error'], epoch)
                writer.add_scalar(f'{name}/loss/{split}', r[name]['loss'], epoch)
        val_loss = float(np.mean([v[name]['loss'] for name in HEADS]))
        print(json.dumps(dict(epoch=epoch + 1, seconds=round(time.monotonic() - started), train_loss=round(total / seen, 4),
                              **{f'{n}_val_error': round(100 * v[n]['error'], 2) for n in HEADS},
                              **{f'{n}_test_error': round(100 * t[n]['error'], 2) for n in HEADS})), flush=True)
        if val_loss < best['loss']:
            best = dict(loss=val_loss, epoch=epoch + 1, val=v, test=t, state=copy.deepcopy(model.state_dict()))
            torch.save(dict(model=best['state'], settings=vars(args)), out / 'model.pt')
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()
    if rank != 0:
        return
    report = {name: dict(epoch=best['epoch'], val_error=100 * best['val'][name]['error'],
                         test_error=100 * best['test'][name]['error'], test_confusion=best['test'][name]['confusion'],
                         val_crossings=best['val'][name]['crossings'], test_crossings=best['test'][name]['crossings'])
              for name in HEADS}
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    writer.close()
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
