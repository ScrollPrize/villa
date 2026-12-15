"""Linear / MLP fold probe on frozen DINO tokens, trained on fitted fold planes.

Samples: per fold-plane vertex (``fold_planes.tsv``, vertices with data) a line of token cells along the plane normal
e_v, offsets -reach..reach tokens (one token = one embedding cell). Labels per line (multiple instance): the cells with
|offset| <= --band form one positive bag, scored by its maximum (the plane may be off by up to --band tokens); cells
with |offset| >= --negative-from tokens that are also that far from every plane vertex are negatives; the rest is
ignored. Empty (zero) cells are dropped. With --random-negatives, random non-empty cells in the planes' z range
(as far from every plane) are negatives too.

Inputs per cell: the cell's token (``--pool token``) or the maximum over its 3x3x3 cell neighbourhood (``max3``).
Test: the lines of the --test traces; training lines' cells within --test-margin voxels of a test vertex are dropped.
No validation set: a fixed number of epochs. Reports, per split, the positive-bag miss rate, the negative false-fold
rate and the mean fold probability per offset.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dinovol_2.winding.dense_features import level_placement
from dinovol_2.winding.train import head_model

OFFSETS3 = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)


def load_planes(path):
    t = np.genfromtxt(path, names=True, delimiter='\t')
    return dict(trace=t['trace'].astype(np.int64), xyz=np.stack([t['x'], t['y'], t['z']], 1),
                normal=np.stack([t['ev_x'], t['ev_y'], t['ev_z']], 1), data=t['data'].astype(bool))


def read_cells(embedding, cells, threads, batch=64, log=print):
    """Dequantized float16 tokens (len(cells), channels) of zyx token cells (unique rows); zero outside."""
    from vc_reader.reader import open_zarr
    tokens = open_zarr(str(Path(embedding) / 'tokens'), threads=threads)
    scales = open_zarr(str(Path(embedding) / 'tokens_scale'), threads=threads)
    chunk = np.asarray(tokens.chunks[:3])
    channels = int(tokens.shape[3])
    out = np.zeros((len(cells), channels), np.float16)
    owner = cells // chunk
    order = np.lexsort(owner.T[::-1])
    keys, starts = np.unique(owner[order], axis=0, return_index=True)
    ends = np.append(starts[1:], len(order))
    started = time.monotonic()
    for b in range(0, len(keys), batch):
        part = range(b, min(b + batch, len(keys)))
        origins = [tuple(int(v) for v in keys[k] * chunk) for k in part]
        blocks = tokens.read_regions([(o + (0,), tuple(chunk) + (channels,)) for o in origins])
        scale_blocks = scales.read_regions([(o, tuple(chunk)) for o in origins])
        for k, block, scale in zip(part, blocks, scale_blocks):
            rows = order[starts[k]:ends[k]]
            z, y, x = (cells[rows] - keys[k] * chunk).T
            out[rows] = block[z, y, x].astype(np.float32) * scale[z, y, x, None].astype(np.float32)
        if (b // batch) % 50 == 0:
            log(f'read {min(b + batch, len(keys))}/{len(keys)} chunks, {time.monotonic() - started:.0f} s')
    return out


def lookup(table, keys):
    """Row of each key in the sorted unique int64 `table` (keys must be present)."""
    at = np.searchsorted(table, keys)
    assert np.all(table[at] == keys)
    return at


def cell_features(embedding, cells, pool, threads, log=print):
    """(features float16 (n, channels), empty (n,)) of zyx token cells: the token or the 3x3x3 max (``max3``)."""
    shape = np.asarray(json.loads((Path(embedding) / 'tokens' / '.zarray').read_text())['shape'][:3])
    key = lambda c: np.ravel_multi_index(tuple(np.clip(c, 0, shape - 1).T), tuple(shape))
    need = (cells[:, None] + OFFSETS3[None]).reshape(-1, 3) if pool == 'max3' else cells
    table, first = np.unique(key(need), return_index=True)
    log(f'{len(table)} unique cells to read')
    features = read_cells(embedding, np.clip(need[first], 0, shape - 1), threads, log=log)
    own = features[lookup(table, key(cells))]
    empty = ~np.any(own != 0, axis=1)
    if pool == 'max3':
        own = np.full(own.shape, -np.inf, np.float16)
        for o in OFFSETS3:
            np.maximum(own, features[lookup(table, key(cells + o))], out=own)
    return own, empty


def extract(args, log=print):
    planes = load_planes(args.planes)
    keep = planes['data']
    xyz, normal, trace = planes['xyz'][keep], planes['normal'][keep], planes['trace'][keep]
    scale, offset = level_placement(args.embedding, args.volume, args.cache_dir)
    step = json.loads((Path(args.embedding) / '.zattrs').read_text())['outputs']['tokens']['step_zyx'][0]
    token = scale * step  # level-0 voxels per token
    t = np.arange(-args.reach, args.reach + 1)
    points = xyz[:, None] + t[None, :, None] * token * normal[:, None]  # (lines, offsets, xyz)
    cells = np.floor((points[..., ::-1] - offset) / scale / step).astype(np.int64)  # zyx token cells
    log(f'{len(xyz)} lines x {len(t)} offsets ({args.pool})')
    x, empty = cell_features(args.embedding, cells.reshape(-1, 3), args.pool, args.threads, log)
    x = x.reshape(len(xyz), len(t), -1)
    # distance of every line point to the nearest vertex of any plane, and to the nearest test-trace vertex
    from scipy.spatial import cKDTree
    flat = points.reshape(-1, 3)
    nearest = cKDTree(planes['xyz']).query(flat, workers=args.threads)[0].reshape(len(xyz), len(t))
    test_vertices = planes['xyz'][np.isin(planes['trace'], args.test)]
    to_test = cKDTree(test_vertices).query(flat, workers=args.threads)[0].reshape(len(xyz), len(t))
    d = dict(x=x, empty=empty.reshape(len(xyz), len(t)), t=t, trace=trace, nearest=nearest, to_test=to_test,
             token=token)
    if args.random_negatives:
        # random cells in the planes' z range: random chunks, random cells per chunk (each chunk read once)
        rng = np.random.default_rng(args.seed)
        shape = np.asarray(json.loads((Path(args.embedding) / 'tokens' / '.zarray').read_text())['shape'][:3])
        chunk, per_chunk = 17, 128
        z = np.floor((xyz[:, 2] - offset) / scale / step)
        lo, hi = np.array([z.min(), 0, 0], np.int64), np.array([z.max() + 1, *shape[1:]], np.int64)
        want = 4 * args.random_negatives  # most random cells are outside the scroll
        chunks = rng.integers(lo // chunk, -(-hi // chunk), size=(want // per_chunk, 3))
        rcells = np.clip(chunks[:, None] * chunk + rng.integers(0, chunk, size=(len(chunks), per_chunk, 3)),
                         lo, hi - 1).reshape(-1, 3)
        rcells = np.unique(rcells, axis=0)
        log(f'{len(rcells)} random cells in token z {lo[0]:.0f}-{hi[0]:.0f}')
        rx, rempty = cell_features(args.embedding, rcells, args.pool, args.threads, log)
        take = np.flatnonzero(~rempty)
        take = rng.permutation(take)[:args.random_negatives]
        centre = ((rcells[take] + 0.5) * step * scale + offset)[:, ::-1]  # xyz
        d.update(r_x=rx[take], r_nearest=cKDTree(planes['xyz']).query(centre, workers=args.threads)[0],
                 r_to_test=cKDTree(test_vertices).query(centre, workers=args.threads)[0])
        log(f'{len(take)} non-empty random cells kept')
    return d


def split_masks(d, args, test):
    """(bag mask, negative mask) per (line, offset) for the test lines (test=True) or the training lines."""
    lines = np.isin(d['trace'], args.test) == test
    near = np.abs(d['t'])[None] <= args.band
    far = (np.abs(d['t'])[None] >= args.negative_from) & (d['nearest'] >= args.negative_from * d['token'])
    usable = ~d['empty'] & lines[:, None]
    if not test:
        usable &= d['to_test'] >= args.test_margin
    return near & usable, far & usable


def random_masks(d, args):
    """(train, test) masks of the random negative cells: far enough from every plane; test = near a test trace."""
    if 'r_x' not in d:
        return np.zeros(0, bool), np.zeros(0, bool)
    far = d['r_nearest'] >= args.negative_from * d['token']
    near_test = d['r_to_test'] < args.test_margin
    return far & ~near_test, far & near_test


def evaluate(model, d, args, device):
    """Per split (train / test lines): positive-bag miss rate, negative and random-negative false-fold rates, and the
    mean fold probability per offset; on the stored embedding."""
    model.eval()
    bag_tr, neg_tr = split_masks(d, args, False)
    bag_te, neg_te = split_masks(d, args, True)
    x = d['x']
    with torch.no_grad():
        prob = torch.cat([torch.sigmoid(model(torch.from_numpy(x[i:i + 4096]).to(device).float()).squeeze(-1))
                          for i in range(0, len(x), 4096)]).cpu().numpy()
    report = {}
    if 'r_x' in d:
        with torch.no_grad():
            rprob = torch.sigmoid(model(torch.from_numpy(d['r_x']).to(device).float()).squeeze(-1)).cpu().numpy()
    for name, (bag, neg) in dict(train=(bag_tr, neg_tr), test=(bag_te, neg_te)).items():
        has = bag.any(1)
        bag_max = np.where(bag, prob, -1).max(1)[has]
        seen = ~d['empty'] & (np.isin(d['trace'], args.test) == (name == 'test'))[:, None]
        report[name] = dict(
            positive_bags=int(has.sum()), negative_cells=int(neg.sum()),
            bag_miss_percent=float(100 * (bag_max < 0.5).mean()),
            negative_false_fold_percent=float(100 * (prob[neg] >= 0.5).mean()),
            mean_fold_probability_by_offset={int(o): float(prob[:, k][seen[:, k]].mean())
                                             for k, o in enumerate(d['t'])})
        if 'r_x' in d:
            m = random_masks(d, args)[name == 'test']
            report[name].update(random_negative_cells=int(m.sum()),
                                random_false_fold_percent=float(100 * (rprob[m] >= 0.5).mean()))
    return report


def train(d, args, log=print):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    bag_tr, neg_tr = split_masks(d, args, False)
    bag_te, neg_te = split_masks(d, args, True)
    x = torch.from_numpy(d['x']).to(device)
    rows = lambda m: torch.from_numpy(np.flatnonzero(m.any(1))).to(device)
    lines_tr = rows(bag_tr)
    neg_tr_t = torch.from_numpy(neg_tr).to(device)
    bag_tr_t = torch.from_numpy(bag_tr).to(device)
    negatives = torch.nonzero(neg_tr_t)
    rand_tr, rand_te = random_masks(d, args)
    rx = torch.from_numpy(d['r_x'][rand_tr] if len(rand_tr) else np.zeros((0, x.shape[2]), np.float16)).to(device)
    log(f'train: {len(lines_tr)} positive bags, {len(negatives)} negative cells, {len(rx)} random negatives; '
        f'test: {int(bag_te.any(1).sum())} bags, {int(neg_te.sum())} negative cells, {int(rand_te.sum())} random')
    model = head_model(x.shape[2], args.hidden, args.layers, args.dropout, classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=device).manual_seed(args.seed)
    neg_per_batch = max(1, len(negatives) * args.batch // max(len(lines_tr), 1))
    rand_per_batch = -(-len(rx) * args.batch // max(len(lines_tr), 1))
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(lines_tr), device=device, generator=g)
        neg_order = torch.randperm(len(negatives), device=device, generator=g)
        rand_order = torch.randperm(len(rx), device=device, generator=g)
        total = 0.0
        for b, i in enumerate(range(0, len(order), args.batch)):
            lines = lines_tr[order[i:i + args.batch]]
            logits = model(x[lines].float()).squeeze(-1)  # (batch, offsets)
            bag = logits.masked_fill(~bag_tr_t[lines], -torch.inf).amax(1)
            neg = negatives[neg_order[b * neg_per_batch:(b + 1) * neg_per_batch]]
            neg_x = torch.cat([x[neg[:, 0], neg[:, 1]], rx[rand_order[b * rand_per_batch:(b + 1) * rand_per_batch]]])
            neg_logits = model(neg_x.float()).squeeze(-1)
            loss = loss_fn(bag, torch.ones_like(bag)) + loss_fn(neg_logits, torch.zeros_like(neg_logits))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss)
        log(f'epoch {epoch + 1}: loss {total / max(b + 1, 1):.4f}')
    return model, evaluate(model, d, args, device)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--planes', required=True, help='fold_planes.tsv')
    p.add_argument('--embedding', required=True)
    p.add_argument('--volume', required=True, help='the scan the embedding was computed from (level placement)')
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--pool', choices=('token', 'max3'), default='token')
    p.add_argument('--reach', type=int, default=24, help='line half length, tokens')
    p.add_argument('--band', type=int, default=3, help='positive bag half width, tokens')
    p.add_argument('--negative-from', type=int, default=16, help='negatives at least this many tokens from any plane')
    p.add_argument('--test', type=int, nargs='+', default=[14], help='test traces')
    p.add_argument('--test-margin', type=float, default=1024., help='level-0 voxels between training cells and test vertices')
    p.add_argument('--random-negatives', type=int, default=0,
                   help='non-empty random cells in the planes\' z range, negatives if --negative-from from every plane')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--layers', type=int, default=0, help='0: linear probe')
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=256, help='lines per batch')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--cache', help='npz of the extracted lines (written if missing, reused otherwise)')
    p.add_argument('--out', required=True)
    return p


def lines(args, log=print):
    """The extracted lines (from --cache if it exists, else extracted and written there)."""
    if args.cache and Path(args.cache).exists():
        d = dict(np.load(args.cache))
        d['token'] = float(d['token'])
        return d
    d = extract(args, log)
    if args.cache:
        Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache, **d)
    return d


def save(model, report, args, log=print):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), settings=vars(args)), out / 'probe.pt')
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    for name, r in report.items():
        log(f"{name}: {r['positive_bags']} bags, miss {r['bag_miss_percent']:.2f} %; {r['negative_cells']} negative "
            f"cells, false fold {r['negative_false_fold_percent']:.2f} %"
            + (f"; {r['random_negative_cells']} random negatives, false fold {r['random_false_fold_percent']:.2f} %"
               if 'random_negative_cells' in r else ''))


def main(argv=None):
    args = parser(__doc__.split('\n\n')[0]).parse_args(argv)
    torch.set_num_threads(min(args.threads, 8))
    log = lambda s: print(s, flush=True)
    d = lines(args, log)
    model, report = train(d, args, log)
    save(model, report, args, log)


if __name__ == '__main__':
    main()
