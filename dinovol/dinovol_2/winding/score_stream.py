"""Score trained streaming classifiers (``train_stream`` runs) on every usable crossing of their test band.

The runs' test set is balanced (a fixed number per head and class); this scores the whole band of the ``--like``
features run instead - the crossings as they occur there. Per run and head: the error over all crossings, the
class-balanced error (mean of the per-class errors) and the confusion matrix; written to ``<run>/band_score.json``.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dinovol_2.winding.crossings import Crossings, z_band_split
from dinovol_2.winding.train_stream import Stream, evaluate, open_sampler, trained_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('runs', nargs='+', help='train_stream output directories (settings.json, model.pt)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--sampler-workers', type=int, default=32)
    parser.add_argument('--reader-threads', type=int, default=16)
    parser.add_argument('--memory-fraction', type=float, default=0.1)
    args = parser.parse_args(argv)
    runs = [Path(r) for r in args.runs]
    settings = [argparse.Namespace(**json.loads((r / 'settings.json').read_text())) for r in runs]
    common = {k: {getattr(s, k) for s in settings} for k in ('labels', 'fibers', 'embedding', 'volume', 'like', 'input')}
    if any(len(v) != 1 for v in common.values()):
        raise SystemExit('the runs differ in labels, embedding, splits or input: ' + json.dumps({k: sorted(map(str, v)) for k, v in common.items()}))
    first = argparse.Namespace(**{**vars(settings[0]), 'sampler_workers': args.sampler_workers,
                                   'reader_threads': args.reader_threads, 'memory_fraction': args.memory_fraction})
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    crossings = Crossings.load(first.labels, first.fibers)
    L = crossings.labels
    HEADS, CLASSES = crossings.heads, crossings.classes
    sampler, _, value_scale = open_sampler(first, crossings)
    like = json.loads((Path(first.like) / 'settings.json').read_text())
    _, band = z_band_split(crossings, like['test_band'], like['margin'])
    band = np.flatnonzero(band & crossings.usable())
    labels = np.asarray(L['label'], np.int64)
    heads = np.array([HEADS.index(h) for h in L['head']], np.int64)
    loss_fn = [nn.CrossEntropyLoss() for _ in HEADS]
    print(json.dumps(dict(band=like['test_band'], crossings=len(band),
                          **{h: int((heads[band] == k).sum()) for k, h in enumerate(HEADS)})), flush=True)
    for run, s in zip(runs, settings):
        _, model = trained_model(run, len(HEADS), len(CLASSES), device)
        stream = Stream(sampler, s, labels, heads, value_scale, device)
        r = evaluate(model, stream, band, args.batch, loss_fn, HEADS, CLASSES)
        write_band_score(run, {name: r[name]['confusion'] for name in HEADS})


def write_band_score(run, confusions):
    """Per head from its confusion matrix (rows: solved class): error over all crossings and class-balanced error,
    in percent; written to ``<run>/band_score.json`` and printed."""
    score = {}
    for name, confusion in confusions.items():
        c = np.asarray(confusion, np.float64)
        score[name] = dict(error=100 * float(1 - np.trace(c) / c.sum()), balanced_error=100 * float(np.mean(1 - np.diag(c) / c.sum(1))),
                           crossings=int(c.sum()), confusion=np.asarray(confusion).tolist())
    (Path(run) / 'band_score.json').write_text(json.dumps(score, indent=1))
    print(json.dumps({'run': str(run), **{n: dict(error=round(v['error'], 2), balanced_error=round(v['balanced_error'], 2),
                                                  crossings=v['crossings']) for n, v in score.items()}}), flush=True)


if __name__ == '__main__':
    main()
