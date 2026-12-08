"""Train the winding classifier on samples streamed from the embedding (no pre-extracted features).

Input (``--input``):

* ``tokens``: a crop of ``--crop`` tokens per side around the crossing (the ``tokens`` array), each token its
  dequantized vector plus 6 geometric channels (Gaussian distance to the inner fiber, outer fiber and connector;
  position in the crossing frame) - ``vc_object_store.FiberCrossingSampler.token_crops``;
* ``dense``: the ``dense`` array at ``--samples`` points along the line through both anchors (from ``--from`` to
  ``--to``, 0 the inner anchor, 1 the outer), each sample its vector plus its position on the line -
  ``FiberCrossingSampler.dense_rays``.

Model: the sequence (tokens or ray samples) is projected, a CLS token added, a transformer encoder run, and the
CLS output classified by the head of the crossing (``hv`` or ``vh``: two 3-class outputs on one trunk).

Position and geometry (token crops):

* ``--position grid`` adds a learned embedding per sequence slot, ``none`` none (the model sees the tokens as a set);
* ``--geometry``: ``shared`` - the token vector and its 6 geometric channels share one LayerNorm and projection;
  ``raw`` - only the vector is normalized, the geometric channels get their own (unnormalized) projection;
  ``fourier`` - only the vector is normalized, an MLP on the distance Gaussians and Fourier features of the
  crossing-frame position adds the geometry;
* ``--rope``: the attention rotates queries and keys by the crossing-frame position of their token (3D RoPE, in
  tokens; the CLS token sits at the origin, the anchor midpoint).

Augmentation (``--augment``, training crops only; the embedding itself is never rotated, every token keeps its
vector, and its crossing-frame position - intrinsic to the fibers - is unchanged by a rotation of the scene):

* ``cube``: the token grid mapped by a random one of the 48 symmetries of the cube (rotations and mirrors; the frame
  is left as it is, so the mirrored half is not consistent with it);
* ``rotate``: a random one of the 24 rotations of the cube;
* ``rotate-mirror``: all 48, with the crossing-frame y negated for the mirrors (a mirror flips the frame's
  handedness, y = z x x);
* ``flip``: the crossing-frame x (along the inner fiber) and y (across it) negated independently at random, never z
  (the connector, inner to outer); the grid is left as it is.

Splits: the test crossings of an earlier features run (``--like``), the training crossings outside its test band
and margin; of those, the ones in ``--val-band`` are held out for validation (and those within ``--val-margin``
dropped). An epoch is ``--epoch-samples`` random training crossings; after each the validation subset and the
test set are scored, the epoch with the lowest validation loss is kept. Error rates go to TensorBoard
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


GEOMETRY = 6  # token crop channels after the vector: 3 distance Gaussians, crossing-frame x, y, z (tokens)


class FrameEncoder(nn.Module):
    """Token geometry -> width: the distance Gaussians and Fourier features of the crossing-frame position."""

    def __init__(self, width, frequencies=8):
        super().__init__()
        # Cycles per token, 1/64 .. 1/2.
        self.register_buffer('frequency', 2 * np.pi * torch.logspace(-6, -1, frequencies, base=2))
        self.mlp = nn.Sequential(nn.Linear(3 + 3 * 2 * frequencies, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, geometry):
        angle = (geometry[..., 3:, None] * self.frequency).flatten(-2)
        return self.mlp(torch.cat([geometry[..., :3], angle.sin(), angle.cos()], dim=-1))


class FrameRope(nn.Module):
    """3D rotary embedding of crossing-frame positions (tokens): per head, `pairs` channel pairs per axis rotated by
    the axis coordinate at wavelengths 1 .. 32 tokens; leftover channels are not rotated."""

    def __init__(self, head_dim, pairs):
        super().__init__()
        if 6 * pairs > head_dim:
            raise ValueError('head dimension too small for the rotary pairs')
        self.pairs = pairs
        self.register_buffer('frequency', 2 * np.pi / torch.logspace(0, 5, pairs, base=2))

    def forward(self, q, position):
        """q: (batch, heads, length, head_dim), position: (batch, length, 3)."""
        angle = (position[:, None, :, :, None] * self.frequency).flatten(-2)  # batch, 1, length, 3 * pairs
        cos, sin = angle.cos(), angle.sin()
        n = 3 * self.pairs
        a, b, rest = q[..., :n], q[..., n:2 * n], q[..., 2 * n:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], dim=-1)


class RopeBlock(nn.Module):
    """Pre-norm transformer encoder layer (as nn.TransformerEncoderLayer, GELU) with FrameRope on queries and keys."""

    def __init__(self, width, heads, dropout, rope):
        super().__init__()
        self.heads, self.rope, self.dropout = heads, rope, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, position):
        B, L, W = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, position), self.rope(k, position)
        a = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop1(self.proj(a.transpose(1, 2).reshape(B, L, W)))
        return x + self.drop2(self.mlp(self.norm2(x)))


class SequenceClassifier(nn.Module):
    def __init__(self, width_in, width, layers, heads, dropout, length, outputs, classes, position='grid',
                 geometry='shared', rope=False):
        super().__init__()
        self.geometry = geometry
        vector = width_in if geometry == 'shared' else width_in - GEOMETRY
        self.norm = nn.LayerNorm(vector)
        self.project = nn.Linear(vector, width)
        self.encode_geometry = {'shared': None, 'raw': lambda: nn.Linear(GEOMETRY, width),
                                'fourier': lambda: FrameEncoder(width)}[geometry]
        if self.encode_geometry is not None:
            self.encode_geometry = self.encode_geometry()
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.position = None
        if position == 'grid':
            self.position = nn.Parameter(torch.zeros(1, length + 1, width))
            nn.init.trunc_normal_(self.position, std=0.02)
        if rope:
            frame_rope = FrameRope(width // heads, pairs=(width // heads) // 6)
            self.blocks = nn.ModuleList(RopeBlock(width, heads, dropout, frame_rope) for _ in range(layers))
            self.encoder = None
        else:
            layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation='gelu', batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers)
        self.outputs, self.classes = outputs, classes
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, outputs * classes))

    def forward(self, x, head):
        if self.encode_geometry is not None:
            tokens = self.project(self.norm(x[..., :-GEOMETRY])) + self.encode_geometry(x[..., -GEOMETRY:])
        else:
            tokens = self.project(self.norm(x))
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        if self.position is not None:
            tokens = tokens + self.position
        if self.encoder is not None:
            tokens = self.encoder(tokens)
        else:
            position = nn.functional.pad(x[..., -3:], (0, 0, 1, 0))  # CLS at the origin
            for block in self.blocks:
                tokens = block(tokens, position)
        logits = self.out(tokens[:, 0]).view(len(x), self.outputs, self.classes)
        return logits[torch.arange(len(x), device=x.device), head]


def cube_symmetries(crop):
    """(48, crop^3) token orders of a crop^3 grid (row-major ZYX), one per axis permutation and flip, and per order
    whether it is a mirror (determinant -1)."""
    grid = np.arange(crop ** 3).reshape(crop, crop, crop)
    out, mirror = [], []
    for axes in itertools.permutations(range(3)):
        parity = sum(axes[i] > axes[j] for i in range(3) for j in range(i + 1, 3)) % 2
        for flips in itertools.product((False, True), repeat=3):
            g = grid.transpose(axes)
            for k, f in enumerate(flips):
                if f:
                    g = np.flip(g, k)
            out.append(g.reshape(-1))
            mirror.append((parity + sum(flips)) % 2 == 1)
    return np.stack(out), np.array(mirror)


class Stream:
    """Batches of (inputs, head, label) from the native sampler, prepared on a background thread."""

    def __init__(self, sampler, args, labels, heads, value_scale, device):
        self.sampler, self.args, self.labels, self.heads = sampler, args, labels, heads
        self.value_scale, self.device = value_scale, device
        self.symmetries = self.mirror = None
        if args.augment in ('cube', 'rotate', 'rotate-mirror'):
            orders, mirror = cube_symmetries(args.crop)
            if args.augment == 'rotate':
                orders, mirror = orders[~mirror], mirror[~mirror]
            self.symmetries = torch.from_numpy(orders).to(device)
            self.mirror = torch.from_numpy(mirror).to(device)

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
            return crop_inputs(raw['tokens'], raw['scale'], raw['geometry'], d)
        x = raw['values'].to(d, non_blocking=True).float() * self.value_scale
        a = self.args
        t = torch.linspace(a.ray_from, a.ray_to, a.samples, device=d)[None, :, None].expand(len(x), -1, 1)
        return torch.cat([x, t], dim=-1)

    def batches(self, index, batch, depth=6, augment='none'):
        """(inputs, head, label) per batch of `index`, fetched ahead on a thread, augmented (``--augment``)."""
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
            if augment == 'flip':
                sign = torch.ones(len(x), 1, x.shape[-1], device=self.device)
                sign[:, 0, -3:-1] = torch.randint(0, 2, (len(x), 2), device=self.device) * 2 - 1
                x = x * sign
            elif augment in ('cube', 'rotate', 'rotate-mirror'):
                pick = torch.randint(len(self.symmetries), (len(x),), device=self.device)
                x = torch.gather(x, 1, self.symmetries[pick][..., None].expand(-1, -1, x.shape[-1]))
                if augment == 'rotate-mirror':
                    x[..., -2] = torch.where(self.mirror[pick][:, None], -x[..., -2], x[..., -2])
            yield (x, torch.from_numpy(self.heads[chunk]).to(self.device),
                   torch.from_numpy(self.labels[chunk]).to(self.device))


def crop_inputs(tokens, scale, geometry, device):
    """The model input (batch, crop^3, channels + 6) on `device` from token crops (int8), their scales and geometry."""
    x = tokens.to(device, non_blocking=True).float() * scale.to(device, non_blocking=True)[..., None]
    return torch.cat([x, geometry.to(device, non_blocking=True)], dim=-1)


def trained_model(run, heads, classes, device):
    """The settings and trained SequenceClassifier (eval, on `device`) of a train_stream run directory."""
    run = Path(run)
    s = argparse.Namespace(**json.loads((run / 'settings.json').read_text()))
    attrs = json.loads((Path(s.embedding) / '.zattrs').read_text())
    model = build_model(s, attrs, heads, classes).to(device)
    model.load_state_dict(torch.load(run / 'model.pt', map_location=device)['model'])
    return s, model.eval()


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


def open_sampler(args, crossings):
    """The native sampler of `crossings` on the embedding of ``args``, the embedding's attributes, the dense scale."""
    from vc_object_store import FiberCrossingSampler
    from dinovol_2.winding.dense_features import level_placement
    L, F = crossings.labels, crossings.fibers
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    scale, offset = level_placement(args.embedding, args.volume, args.cache_dir)
    fiber = lambda names: np.ascontiguousarray(np.searchsorted(F['ids'], names), np.int64)
    sampler = FiberCrossingSampler(args.embedding, np.ascontiguousarray(F['offset'], np.int64),
                                   np.ascontiguousarray(F['xyz'], np.float32), fiber(L['inner']), fiber(L['outer']),
                                   np.ascontiguousarray(L['anchor_inner'], np.float64),
                                   np.ascontiguousarray(L['anchor_outer'], np.float64), scale, offset,
                                   workers=args.sampler_workers, reader_threads=args.reader_threads,
                                   memory_fraction=args.memory_fraction)
    value_scale = json.loads((Path(args.embedding) / 'dense' / '.zattrs').read_text())['value_scale'] \
        if args.input == 'dense' else 1.0
    return sampler, attrs, value_scale


def build_model(args, attrs, heads, classes):
    """The SequenceClassifier of ``args`` (untrained, on the CPU)."""
    width_in = (int(attrs['outputs']['tokens']['shape_zyxc'][3]) + GEOMETRY if args.input == 'tokens'
                else int(attrs['outputs']['dense']['shape_zyxc'][3]) + 1)
    length = args.crop ** 3 if args.input == 'tokens' else args.samples
    return SequenceClassifier(width_in, args.width, args.layers, args.attention_heads, args.dropout, length,
                              heads, classes, position=args.position, geometry=args.geometry, rope=args.rope)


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
    parser.add_argument('--position', choices=('grid', 'none'), default='grid')
    parser.add_argument('--geometry', choices=('shared', 'raw', 'fourier'), default='shared')
    parser.add_argument('--rope', action='store_true', help='3D RoPE of the crossing-frame position in the attention')
    parser.add_argument('--augment', choices=('none', 'cube', 'rotate', 'rotate-mirror', 'flip'), default='none')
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
    if (args.augment != 'none' or args.geometry != 'shared' or args.rope) and args.input != 'tokens':
        parser.error('--augment, --geometry and --rope need --input tokens')
    if args.augment in ('cube', 'rotate', 'rotate-mirror') and args.position != 'grid':
        parser.error('grid symmetries do nothing without the grid embedding (the model sees the tokens as a set)')
    from torch.utils.tensorboard import SummaryWriter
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
    L = crossings.labels
    HEADS, CLASSES = crossings.heads, crossings.classes
    sampler, attrs, value_scale = open_sampler(args, crossings)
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
    model = build_model(args, attrs, len(HEADS), len(CLASSES)).to(device)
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
