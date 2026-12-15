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
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dinovol_2.winding.dense_features import level_placement
from dinovol_2.winding.train import head_model

OFFSETS3 = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)


def load_planes(path, test):
    """The fold-plane vertices of all slices: fold id (index of '<slice>:<trace>' in `names`), position, plane normal
    e_v, turn strength |Theta| / 180, whether the vertex had data, and whether its fold is one of `test`
    ('<slice>:<trace>')."""
    t = np.genfromtxt(path, names=True, delimiter='\t', dtype=None, encoding=None)
    label = np.char.add(np.char.add(t['slice'].astype(str), ':'), t['trace'].astype(str))
    names, fold = np.unique(label, return_inverse=True)
    missing = set(test) - set(names)
    if missing:
        raise SystemExit(f'test folds not in {path}: {sorted(missing)}')
    return dict(fold=fold.astype(np.int64), names=names, xyz=np.stack([t['x'], t['y'], t['z']], 1).astype(float),
                normal=np.stack([t['ev_x'], t['ev_y'], t['ev_z']], 1).astype(float),
                strength=np.abs(t['theta_deg'].astype(float)) / 180, data=t['data'] > 0, test=np.isin(label, test))


def read_cells(embedding, cells, threads, batch=64, log=print, scales_only=False):
    """Dequantized float16 tokens (len(cells), channels) of zyx token cells (unique rows); zero outside. With
    scales_only just their quantization scales (len(cells),) float32 (0: empty), read from tokens_scale alone."""
    from vc_reader.reader import open_zarr
    tokens = open_zarr(str(Path(embedding) / 'tokens'), threads=threads)
    scales = open_zarr(str(Path(embedding) / 'tokens_scale'), threads=threads)
    chunk = np.asarray(tokens.chunks[:3])
    channels = int(tokens.shape[3])
    out = np.zeros(len(cells), np.float32)  # scales
    q = None if scales_only else np.zeros((len(cells), channels), np.int8)
    owner = cells // chunk
    order = np.lexsort(owner.T[::-1])
    keys, starts = np.unique(owner[order], axis=0, return_index=True)
    ends = np.append(starts[1:], len(order))
    started = time.monotonic()
    pool = ThreadPoolExecutor(threads)
    for b in range(0, len(keys), batch):
        part = range(b, min(b + batch, len(keys)))
        origins = [tuple(int(v) for v in keys[k] * chunk) for k in part]
        blocks = [None] * len(origins) if scales_only else \
            tokens.read_regions([(o + (0,), tuple(chunk) + (channels,)) for o in origins])
        scale_blocks = scales.read_regions([(o, tuple(chunk)) for o in origins])
        # the regions decode on first access: materialize them in parallel
        blocks = list(pool.map(lambda b: None if b is None else np.asarray(b), blocks))
        scale_blocks = list(pool.map(np.asarray, scale_blocks))
        for k, block, scale in zip(part, blocks, scale_blocks):
            rows = order[starts[k]:ends[k]]
            z, y, x = (cells[rows] - keys[k] * chunk).T
            flat = (z * chunk[1] + y) * chunk[2] + x  # one flat row index (3-axis fancy indexing was the bottleneck)
            out[rows] = np.asarray(scale).reshape(-1)[flat]
            if not scales_only:
                q[rows] = np.asarray(block).reshape(-1, channels)[flat]
        if (b // batch) % 50 == 0:
            log(f'read {min(b + batch, len(keys))}/{len(keys)} chunks, {time.monotonic() - started:.0f} s')
    if scales_only:
        return out
    # dequantized once, vectorized (numpy's per-chunk float16 conversion was the bottleneck)
    return (torch.from_numpy(q).float() * torch.from_numpy(out)[:, None]).half().numpy()


def lookup(table, keys):
    """Row of each key in the sorted unique int64 `table` (keys must be present)."""
    at = np.searchsorted(table, keys)
    assert np.all(table[at] == keys)
    return at


def cell_features(embedding, cells, pool, threads, log=print):
    """Features of zyx token cells as (table float16 (rows, channels), index (n, parts) into it, empty (n,)): parts the
    token (1), or the 3x3x3 neighbourhood's tokens in OFFSETS3 order (``cat3``, 27, gathered at use: see Table); for
    ``max3`` the table holds each cell's 3x3x3 max."""
    shape = np.asarray(json.loads((Path(embedding) / 'tokens' / '.zarray').read_text())['shape'][:3])
    key = lambda c: np.ravel_multi_index(tuple(np.clip(c, 0, shape - 1).T), tuple(shape))
    need = (cells[:, None] + OFFSETS3[None]).reshape(-1, 3) if pool in ('max3', 'cat3') else cells
    table, first = np.unique(key(need), return_index=True)
    log(f'{len(table)} unique cells to read')
    features = read_cells(embedding, np.clip(need[first], 0, shape - 1), threads, log=log)
    at = lookup(table, key(cells))
    empty = ~np.any(features[at] != 0, axis=1)
    if pool == 'cat3':
        return features, np.stack([lookup(table, key(cells + o)) for o in OFFSETS3], 1), empty
    if pool == 'max3':
        own = np.full((len(cells), features.shape[1]), -np.inf, np.float16)
        for o in OFFSETS3:
            np.maximum(own, features[lookup(table, key(cells + o))], out=own)
        return own, np.arange(len(cells))[:, None], empty
    return features, at[:, None], empty


def extract(args, log=print, tokens='all'):
    """The lines through the plane vertices: geometry (offsets, fold, test, distances), and with `tokens` their tokens
    read from the embedding (and the random negatives): 'all' lines, only the 'test' lines (x then holds the rows
    ``x_lines``, the other lines count as empty; random negatives only near the test traces), or None."""
    planes = load_planes(args.planes, args.test)
    keep = planes['data']
    xyz, normal, trace, test = planes['xyz'][keep], planes['normal'][keep], planes['fold'][keep], planes['test'][keep]
    scale, offset = level_placement(args.embedding, args.volume, args.cache_dir)
    step = json.loads((Path(args.embedding) / '.zattrs').read_text())['outputs']['tokens']['step_zyx'][0]
    token = scale * step  # level-0 voxels per token
    t = np.arange(-args.reach, args.reach + 1)
    points = xyz[:, None] + t[None, :, None] * token * normal[:, None]  # (lines, offsets, xyz)
    cells = np.floor((points[..., ::-1] - offset) / scale / step).astype(np.int64)  # zyx token cells
    log(f'{len(xyz)} lines x {len(t)} offsets ({args.pool})')
    # distance of every line point to the nearest vertex of any plane, and to the nearest test-trace vertex
    from scipy.spatial import cKDTree
    flat = points.reshape(-1, 3)
    nearest = cKDTree(planes['xyz']).query(flat, workers=args.threads)[0].reshape(len(xyz), len(t))
    test_vertices = planes['xyz'][planes['test']]
    to_test = cKDTree(test_vertices).query(flat, workers=args.threads)[0].reshape(len(xyz), len(t))
    d = dict(t=t, fold=trace, test=test, nearest=nearest, to_test=to_test, token=token)
    if not tokens:
        return d
    read = np.flatnonzero(test) if tokens == 'test' else np.arange(len(xyz))
    x, index, empty = cell_features(args.embedding, cells[read].reshape(-1, 3), args.pool, args.threads, log)
    d.update(x=x, x_index=index.reshape(len(read), len(t), -1), empty=np.ones((len(xyz), len(t)), bool))
    d['empty'][read] = empty.reshape(len(read), len(t))
    if tokens == 'test':
        d['x_lines'] = read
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
        # chosen from the scales alone (0: empty cell); full tokens are read only for the kept cells
        take = np.flatnonzero(read_cells(args.embedding, rcells, args.threads, log=log, scales_only=True) > 0)
        take = rng.permutation(take)[:args.random_negatives]
        centre = ((rcells[take] + 0.5) * step * scale + offset)[:, ::-1]  # xyz
        r_nearest = cKDTree(planes['xyz']).query(centre, workers=args.threads)[0]
        r_to_test = cKDTree(test_vertices).query(centre, workers=args.threads)[0]
        log(f'{len(take)} non-empty random cells kept')
        if tokens == 'test':
            near = r_to_test < args.test_margin
            take, r_nearest, r_to_test = take[near], r_nearest[near], r_to_test[near]
            log(f'{len(take)} of them near the test traces kept')
        rx, rindex, rempty = cell_features(args.embedding, rcells[take], args.pool, args.threads, log)
        assert not rempty.any(), 'cells with a scale but no token'
        d.update(r_x=rx, r_index=rindex, r_nearest=r_nearest, r_to_test=r_to_test)
    return d


def split_masks(d, args, test):
    """(bag mask, negative mask) per (line, offset) for the test lines (test=True) or the training lines."""
    lines = d['test'] == test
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


SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))  # e e^T as 6 channels; off-diagonals x sqrt 2 (Frobenius)


def sym6(e):
    """Unit vectors (n, 3) -> e e^T as (n, 6), sign-free."""
    f = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    return np.stack([e[:, i] * e[:, j] for i, j in SYM], 1) * f


def unsym6(c):
    """(n, 6) -> the leading eigenvector (n, 3) of the symmetric matrix."""
    m = np.zeros((len(c), 3, 3))
    for k, (i, j) in enumerate(SYM):
        v = c[:, k] / (1 if i == j else np.sqrt(2))
        m[:, i, j] = m[:, j, i] = v
    return np.linalg.eigh(m)[1][:, :, -1]


def fold_targets(args, d):
    """Per line: the turn strength |Theta| / 180 (also the loss weight) and the sign-free plane normal e_v e_v^T."""
    planes = load_planes(args.planes, args.test)
    keep = planes['data']
    assert np.array_equal(planes['fold'][keep], d['fold'])
    return dict(strength=planes['strength'][keep], normal=sym6(planes['normal'][keep]))


def outputs(args):
    """Head outputs: the fold logit, plus with --plane the turn strength (1) and the plane normal e_v e_v^T (6)."""
    return 8 if args.plane else 1


def candidate_loss(out, target, args):
    """(lines, candidates) loss of each candidate token as the plane position: BCE of the fold logit against 1; with
    --plane plus the squared errors of the strength and of the plane normal tensor."""
    loss = nn.functional.binary_cross_entropy_with_logits(out[..., 0], torch.ones_like(out[..., 0]), reduction='none')
    if args.plane:
        loss = loss + args.strength_weight * (out[..., 1] - target['strength'][:, None]) ** 2
        loss = loss + args.normal_weight * ((out[..., 2:8] - target['normal'][:, None]) ** 2).sum(-1)
    return loss


def chosen(out, target, bag, args):
    """Per line the band token with the lowest candidate loss (the plane position the data fits best), and its loss
    weighted by the turn strength (with --plane; else 1)."""
    loss = candidate_loss(out, target, args).masked_fill(~bag, torch.inf)
    best, at = loss.min(1)
    return at, best * target['strength'] if args.plane else best


def evaluate(model, d, args, device):
    """Per split (train / test lines), on the stored embedding: positive-bag miss rate (band maximum < 0.5),
    negative and random-negative false-fold rates, mean fold probability per offset; with --plane at the chosen
    token the median turn-strength error (deg of |Theta|) and plane-normal angle error (deg, sign-free)."""
    model.eval()
    bag_tr, neg_tr = split_masks(d, args, False)
    bag_te, neg_te = split_masks(d, args, True)
    lines = Table(torch.from_numpy(d['x']).to(device), torch.from_numpy(d['x_index']).to(device))
    with torch.no_grad():
        out = lines.apply(model, 4096 // d['x_index'].shape[-1])
        if 'x_lines' in d:  # only these lines were read; the others are empty
            full = torch.zeros((len(d['test']), *out.shape[1:]), device=device)
            full[torch.from_numpy(d['x_lines']).to(device)] = out
            out = full
    prob = torch.sigmoid(out[..., 0]).cpu().numpy()
    report = {}
    if 'r_x' in d:
        with torch.no_grad():
            rx = Table(torch.from_numpy(d['r_x']).to(device), torch.from_numpy(d['r_index']).to(device))
            rprob = torch.sigmoid(rx.apply(model, 65536 // d['r_index'].shape[-1])[:, 0]).cpu().numpy()
    target = {k: torch.from_numpy(v).float().to(device) for k, v in fold_targets(args, d).items()} if args.plane else None
    for name, (bag, neg) in dict(train=(bag_tr, neg_tr), test=(bag_te, neg_te)).items():
        has = bag.any(1)
        if not has.any():  # split not read
            continue
        bag_max = np.where(bag, prob, -1).max(1)[has]
        seen = ~d['empty'] & (d['test'] == (name == 'test'))[:, None]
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
        if args.plane:
            rows = torch.from_numpy(np.flatnonzero(has)).to(device)
            tg = {k: v[rows] for k, v in target.items()}
            with torch.no_grad():
                at, _ = chosen(out[rows], tg, torch.from_numpy(bag[has]).to(device), args)
                o = out[rows, at].cpu().double().numpy()
            truth = {k: v.cpu().double().numpy() for k, v in tg.items()}
            cos = np.abs((unsym6(o[:, 2:8]) * unsym6(truth['normal'])).sum(1))
            report[name].update(
                chosen_offset_median_abs_tokens=float(np.median(np.abs(d['t'][at.cpu().numpy()]))),
                strength_error_deg_median=float(np.median(180 * np.abs(o[:, 1] - truth['strength']))),
                plane_normal_error_deg_median=float(np.median(np.degrees(np.arccos(np.clip(cos, 0, 1))))))
    return report


class Table:
    """Fixed tokens as rows of a table on the device: `table` float16 (rows, channels), `index` (n, ..., parts) its
    rows per position part (the token, or its 3x3x3 neighbourhood); take() gathers (..., parts * channels) float32, so
    neighbourhoods are never stored expanded."""

    def __init__(self, table, index):
        self.table, self.index = table, index
        self.channels, self.device = index.shape[-1] * table.shape[-1], table.device

    def __len__(self):
        return len(self.index)

    def take(self, sel, generator=None):
        x = self.table[self.index[sel]].float()
        return x.reshape(*x.shape[:-2], -1)

    def apply(self, model, batch):
        """model over all positions, `batch` rows at a time."""
        return torch.cat([model(self.take(slice(i, i + batch))) for i in range(0, len(self), batch)])


def fit(parts, channels, device, args, log=print):
    """Train the head over --epochs passes; `parts(epoch)` yields the pass's training data in parts (bags, bag_mask,
    target, negatives), each shuffled on its own: per positive line (bags: a token source of (lines, candidates,
    channels), see Table; bag_mask its usable candidates; target its per-line targets) the candidate with the lowest
    loss, weighted by the turn strength with --plane; negatives (a token source of (n, channels)) towards no fold,
    weighted --negative-weight. Token sources are drawn through take(rows, generator), so they may augment."""
    torch.manual_seed(args.seed)
    model = head_model(channels, args.hidden, args.layers, args.dropout, classes=outputs(args)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=device).manual_seed(args.seed)
    drop = lambda x: nn.functional.dropout(x, args.input_dropout) if args.input_dropout else x  # token channels
    for epoch in range(args.epochs):
        model.train()
        total, steps = 0.0, 0
        for bags, bag_mask, target, negatives in parts(epoch):
            order = torch.randperm(len(bags), device=device, generator=g)
            neg_order = torch.randperm(len(negatives), device=device, generator=g)
            for i in range(0, len(order), args.batch):
                sel = order[i:i + args.batch]
                line_target = {k: v[sel] for k, v in target.items()}
                _, best = chosen(model(drop(bags.take(sel, g))), line_target, bag_mask[sel], args)
                neg = neg_order[i * len(negatives) // len(bags):(i + len(sel)) * len(negatives) // len(bags)]  # share
                neg_logits = model(drop(negatives.take(neg, g)))[:, 0]
                loss = (best.sum() / line_target['strength'].sum() if args.plane else best.mean()) \
                    + args.negative_weight * loss_fn(neg_logits, torch.zeros_like(neg_logits))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss.detach())
                steps += 1
        log(f'epoch {epoch + 1}: loss {total / max(steps, 1):.4f}')
    return model


def train(d, args, log=print):
    device = torch.device(args.device)
    bag_tr, neg_tr = split_masks(d, args, False)
    bag_te, neg_te = split_masks(d, args, True)
    table, index = torch.from_numpy(d['x']).to(device), torch.from_numpy(d['x_index']).to(device)
    lines = torch.from_numpy(np.flatnonzero(bag_tr.any(1))).to(device)
    negatives = torch.nonzero(torch.from_numpy(neg_tr).to(device))
    rand_tr, rand_te = random_masks(d, args)
    rx, rindex = (torch.from_numpy(d['r_x']).to(device), torch.from_numpy(d['r_index'][rand_tr]).to(device)) \
        if len(rand_tr) else (table[:0], index[:0, 0])
    target = {k: torch.from_numpy(v).float().to(device)[lines]
              for k, v in fold_targets(args, d).items()} if args.plane else {}
    log(f'train: {len(lines)} positive bags, {len(negatives)} negative cells, {len(rx)} random negatives; '
        f'test: {int(bag_te.any(1).sum())} bags, {int(neg_te.sum())} negative cells, {int(rand_te.sum())} random')
    bags = Table(table, index[lines])
    data = (bags, torch.from_numpy(bag_tr).to(device)[lines], target,
            Table(torch.cat([table, rx]), torch.cat([index[negatives[:, 0], negatives[:, 1]], rindex + len(table)])))
    model = fit(lambda epoch: [data], bags.channels, device, args, log)
    return model, evaluate(model, d, args, device)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--planes', required=True, help='fold_planes.tsv')
    p.add_argument('--embedding', required=True)
    p.add_argument('--volume', required=True, help='the scan the embedding was computed from (level placement)')
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--pool', choices=('token', 'max3', 'cat3'), default='token',
                   help='per position the token, the 3x3x3 max, or the 3x3x3 tokens concatenated')
    p.add_argument('--reach', type=int, default=24, help='line half length, tokens')
    p.add_argument('--band', type=int, default=3, help='positive bag half width, tokens')
    p.add_argument('--negative-from', type=int, default=16, help='negatives at least this many tokens from any plane')
    p.add_argument('--test', nargs='+', default=['fit1000_17500_9000_19000:14'], help='test folds, <slice>:<trace>')
    p.add_argument('--test-margin', type=float, default=1024., help='level-0 voxels between training cells and test vertices')
    p.add_argument('--random-negatives', type=int, default=0,
                   help='non-empty random cells in the planes\' z range, negatives if --negative-from from every plane')
    p.add_argument('--plane', action='store_true',
                   help='also output the turn strength |Theta|/180 and the sign-free plane normal e_v e_v^T; positive '
                        'lines weighted by the strength')
    p.add_argument('--negative-weight', type=float, default=1.0,
                   help='weight of the negatives\' fold loss (< 1: rather false folds than missed ones)')
    p.add_argument('--strength-weight', type=float, default=1.0)
    p.add_argument('--normal-weight', type=float, default=1.0)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--layers', type=int, default=0, help='0: linear probe')
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=256, help='lines per batch')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--input-dropout', type=float, default=0, help='dropout on the input token channels (training)')
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    return p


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
    d = extract(args, log)
    model, report = train(d, args, log)
    save(model, report, args, log)


if __name__ == '__main__':
    main()
