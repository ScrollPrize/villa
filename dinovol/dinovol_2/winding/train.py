"""Train the two heads (hv, vh) on pooled crossing features, classifying the winding distance.

The training data can come from several sources (scrolls): one label file and features directory each, with the
same heads and classes; the test error is then reported per source too.

Each head is an MLP over the concatenated pools; the heads and classes are the
label file's (perpendicular: hv / vh, parallel: h / v). The classes are integer winding distances
(``Crossings.distance``): ``--classes N`` gives 0 .. N - 2 and ``N-1+`` (that distance or more). With ``--val-band`` the
training crossings whose inner anchor lies in that level-0 z range are held
out for validation (and those within ``--val-margin`` of it dropped): every
epoch is scored on them, the epoch with the lowest validation loss is kept,
and only that one is evaluated on the test set.

Reports per head: validation and test accuracy and the test confusion matrix
(rows: solved class, columns: predicted), and writes the weights. Loss and
accuracies per epoch go to TensorBoard under ``<out>/tensorboard``.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dinovol_2.winding.crossings import Crossings, distance_classes



def head_model(width, hidden, layers, dropout, classes=3):
    parts = [nn.LayerNorm(width)]
    for k in range(layers):
        parts += [nn.Linear(width if k == 0 else hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*parts, nn.Linear(hidden if layers else width, classes))


class PoolTransformer(nn.Module):
    """Each pooled vector is one token, with a learned embedding of which pool it is (its mask: kind, sigma,
    position along the connector), plus a CLS token; a small transformer encoder, then the 3 classes."""

    def __init__(self, pools, embed, width, layers, heads, dropout, classes=3):
        super().__init__()
        self.pools, self.embed = pools, embed
        self.norm = nn.LayerNorm(embed)
        self.project = nn.Linear(embed, width)
        self.position = nn.Parameter(torch.zeros(1, pools + 1, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))

    def forward(self, x):
        tokens = self.project(self.norm(x.reshape(len(x), self.pools, self.embed)))
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1) + self.position
        return self.out(self.encoder(tokens)[:, 0])


def split(path, labels, heads, pools):
    """(features (n, len(pools) * embed) float16, labels, heads, crossing index) of one split file."""
    data = np.load(path)
    names = list(data['pools'])
    pools = names if pools is None else pools
    take = [names.index(p) for p in pools]
    x = data['features'][:, take].reshape(len(data['index']), -1).astype(np.float16)
    return x, labels[data['index']], heads[data['index']], data['index']


def feature_settings(features, pools):
    """What a run needs from its training features to be used on its own: the pooling window and the pools."""
    roots = [Path(f) for f in ([features] if isinstance(features, str) else features)]
    windows = {json.loads((root / 'settings.json').read_text())['window'] for root in roots}
    if len(windows) != 1:
        raise SystemExit(f'the features directories differ in their pooling window: {sorted(windows)}')
    return dict(window=windows.pop(), pools=pools or [str(p) for p in np.load(roots[0] / 'test.npz')['pools']])


def trained_heads(saved, device):
    """The pools a ``heads.pt`` was trained on and its per-head models (eval, on `device`), by head name."""
    s = saved['settings']
    used = saved['pools']
    state = next(iter(saved['heads'].values()))
    embed = int(state['0.weight'].shape[0]) // len(used) if s.get('model', 'mlp') == 'mlp' else int(state['norm.weight'].shape[0])
    models = {}
    for head, state in saved['heads'].items():
        if s.get('model', 'mlp') == 'mlp':
            model = head_model(len(used) * embed, s['hidden'], s['layers'], s['dropout'], len(saved['classes']))
        else:
            model = PoolTransformer(len(used), embed, s['hidden'], s['layers'], s['attention_heads'], s['dropout'],
                                    len(saved['classes']))
        model.load_state_dict(state)
        models[head] = model.to(device).eval()
    return [str(p) for p in used], models


def evaluate(model, x, y, loss_fn, batch=65536):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + batch].float()) for i in range(0, len(x), batch)])
    return float(loss_fn(logits, y)), logits.argmax(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', required=True, nargs='+',
                        help='crossing sets (fiber_winding_labels output directories), one per source (scroll)')
    parser.add_argument('--features', required=True, nargs='+',
                        help='per label file, the directory with its train.npz and test.npz')
    parser.add_argument('--pools', nargs='+', help='pools to use (default: all in the files)')
    parser.add_argument('--classes', type=int, default=3,
                        help='distance classes: 0 .. N - 2 and N-1+ (that distance or more)')
    parser.add_argument('--model', choices=('mlp', 'transformer'), default='mlp')
    parser.add_argument('--hidden', type=int, default=512, help='MLP hidden width, transformer token width')
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--attention-heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--noise', type=float, default=0.0,
                        help='Gaussian noise on the training features, in units of each feature\'s std')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--val-band', type=float, nargs='+',
                        help='per source, the level-0 z range (lo hi) of training crossings held out for validation')
    parser.add_argument('--val-margin', type=float, default=1800.)
    parser.add_argument('--exclude', help='npz whose `index` names crossings left out of training and validation')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    sources = len(args.labels)
    if len(args.features) != sources or (args.val_band and len(args.val_band) != 2 * sources):
        raise SystemExit('one --features directory and (with --val-band) one lo hi pair per label file')
    if args.exclude and sources > 1:
        raise SystemExit('--exclude names crossings of a single label file')
    train, test, kinds = [], [], set()
    for k, (path, root) in enumerate(zip(args.labels, map(Path, args.features))):
        crossings = Crossings.load(path)
        kinds.add((crossings.heads, crossings.meta['kind']))
        labels = crossings.labels
        y_all = np.minimum(crossings.distance(), args.classes - 1)
        h_all, z_all = labels['head'], labels['anchor_inner'][:, 2]
        x, y, h, i = split(root / 'train.npz', y_all, h_all, args.pools)
        if args.exclude:
            keep = ~np.isin(i, np.load(args.exclude)['index'])
            x, y, h, i = x[keep], y[keep], h[keep], i[keep]
        v = np.zeros(len(y), bool)
        if args.val_band:
            lo, hi = args.val_band[2 * k:2 * k + 2]
            z = z_all[i]
            v = (z >= lo) & (z < hi)
            keep = v | (z < lo - args.val_margin) | (z >= hi + args.val_margin)
            x, y, h, v = x[keep], y[keep], h[keep], v[keep]
        train.append((x, y, h, v))
        x, y, h, _ = split(root / 'test.npz', y_all, h_all, args.pools)
        test.append((x, y, h, np.full(len(y), k)))
    if len(kinds) != 1:
        raise SystemExit('the label files differ in heads or kind')
    (HEADS, KIND), = kinds
    CLASSES = distance_classes(args.classes)
    xtr, ytr, htr, val = (np.concatenate(c) for c in zip(*train))
    xte, yte, hte, ste = (np.concatenate(c) for c in zip(*test))
    del train, test
    pool_count = len(args.pools) if args.pools else len(np.load(Path(args.features[0]) / 'test.npz')['pools'])
    from torch.utils.tensorboard import SummaryWriter
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out / 'tensorboard'))
    report, state = {}, {}
    for code, head in enumerate(HEADS):
        tr, va, te = (htr == code) & ~val, (htr == code) & val, hte == code
        x = torch.from_numpy(xtr[tr]).to(device)
        y = torch.from_numpy(ytr[tr]).to(device)
        x_val, y_val = torch.from_numpy(xtr[va]).to(device), torch.from_numpy(ytr[va]).to(device)
        x_test, y_test = torch.from_numpy(xte[te]).to(device), torch.from_numpy(yte[te]).to(device)
        std = x.float().std(0) if args.noise > 0 else None
        if args.model == 'mlp':
            model = head_model(x.shape[1], args.hidden, args.layers, args.dropout, len(CLASSES)).to(device)
        else:
            model = PoolTransformer(pool_count, x.shape[1] // pool_count, args.hidden, args.layers,
                                    args.attention_heads, args.dropout, len(CLASSES)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps = args.epochs * int(np.ceil(len(y) / args.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
        counts = torch.bincount(y, minlength=len(CLASSES)).float()
        loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (len(CLASSES) * counts.clamp_min(1)))
        g = torch.Generator(device=device).manual_seed(args.seed)
        best = dict(loss=float('inf'), epoch=-1, state=None)
        for epoch in range(args.epochs):
            model.train()
            order = torch.randperm(len(y), device=device, generator=g)
            total, hits = 0.0, 0
            for i in range(0, len(y), args.batch):
                at = order[i:i + args.batch]
                xb = x[at].float()
                if std is not None:
                    xb = xb + args.noise * std * torch.randn(xb.shape, device=device, generator=g)
                logits = model(xb)
                loss = loss_fn(logits, y[at])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += float(loss) * len(at)
                hits += int((logits.argmax(1) == y[at]).sum())
            test_loss, test_pred = evaluate(model, x_test, y_test, loss_fn)
            writer.add_scalar(f'{head}/loss/train', total / len(y), epoch)
            writer.add_scalar(f'{head}/accuracy/train', hits / len(y), epoch)
            writer.add_scalar(f'{head}/loss/test', test_loss, epoch)
            writer.add_scalar(f'{head}/accuracy/test', float((test_pred == y_test).float().mean()), epoch)
            writer.add_scalar(f'{head}/lr', sched.get_last_lr()[0], epoch)
            if len(y_val):
                val_loss, val_pred = evaluate(model, x_val, y_val, loss_fn)
                writer.add_scalar(f'{head}/loss/val', val_loss, epoch)
                writer.add_scalar(f'{head}/accuracy/val', float((val_pred == y_val).float().mean()), epoch)
            else:
                val_loss = -epoch  # no validation: the last epoch
            if val_loss < best['loss']:
                best = dict(loss=val_loss, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        model.load_state_dict(best['state'])
        _, pred = evaluate(model, x_test, y_test, loss_fn)
        pred, truth = pred.cpu().numpy(), y_test.cpu().numpy()
        confusion = np.zeros((len(CLASSES), len(CLASSES)), np.int64)
        np.add.at(confusion, (truth, pred), 1)
        entry = dict(train_crossings=int(len(y)), val_crossings=int(len(y_val)), test_crossings=int(len(truth)),
                     epoch=best['epoch'] + 1, test_accuracy=float((pred == truth).mean()),
                     test_error_percent=float(100 * (pred != truth).mean()),
                     test_recall=[float(confusion[k, k] / max(confusion[k].sum(), 1)) for k in range(len(CLASSES))],
                     confusion=confusion.tolist())
        if sources > 1:
            source = ste[te]
            entry['test_error_percent_by_source'] = [  # in --labels order
                float(100 * (pred[source == k] != truth[source == k]).mean()) for k in range(sources)]
        if len(y_val):
            _, val_pred = evaluate(model, x_val, y_val, loss_fn)
            entry.update(val_loss=best['loss'], val_accuracy=float((val_pred == y_val).float().mean()),
                         val_error_percent=float(100 * (val_pred != y_val).float().mean()))
        report[head] = entry
        state[head] = model.state_dict()
    writer.close()
    torch.save(dict(heads=state, classes=CLASSES, kind=KIND, settings=vars(args),
                    **feature_settings(args.features, args.pools)), out / 'heads.pt')
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
