"""Score trained pooled-feature heads (``train`` runs, MLP or pool transformer) on every crossing of a test band.

The features are a ``dense_features --band`` output (``band.npz``) with the same pools as the run's features; per run
and head the error over all crossings, the class-balanced error and the confusion matrix go to
``<run>/band_score.json``.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dinovol_2.winding.crossings import Crossings
from dinovol_2.winding.score_stream import write_band_score
from dinovol_2.winding.train import split, trained_heads


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('runs', nargs='+', help='train output directories (heads.pt)')
    parser.add_argument('--band', required=True, help='band.npz of dense_features --band')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    pools = list(np.load(args.band)['pools'])
    for run in map(Path, args.runs):
        saved = torch.load(run / 'heads.pt', map_location=device, weights_only=False)
        used, models = trained_heads(saved, device)
        if not set(used) <= set(pools):
            raise SystemExit(f'{run}: its pools are not all in {args.band}')
        crossings = Crossings.load(json.loads((Path(args.band).parent / 'settings.json').read_text())['labels'])
        labels = np.minimum(crossings.distance(), len(saved['classes']) - 1)
        x, y, h, _ = split(args.band, labels, crossings.labels['head'], used)
        confusions = {}
        for head, model in models.items():
            at = h == crossings.heads.index(head)
            xs, ys = torch.from_numpy(x[at]).to(device), y[at]
            with torch.no_grad():
                pred = torch.cat([model(xs[i:i + 65536].float()).argmax(1) for i in range(0, len(xs), 65536)]).cpu().numpy()
            confusion = np.zeros((len(saved['classes']),) * 2, np.int64)
            np.add.at(confusion, (ys, pred), 1)
            confusions[head] = confusion
        write_band_score(run, confusions)


if __name__ == '__main__':
    main()
