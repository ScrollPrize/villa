"""Write a ``train`` run as a self-contained snapshot: ``heads.pt`` with the pooling window and pools it was trained on.

Runs trained before ``heads.pt`` carried them name their features directories instead; run this from the directory
those paths are relative to. The snapshot (``heads.pt``, ``report.json``) loads anywhere and is what gets published:
the settings that name the training host's files and device are left out of it.
"""
import argparse
import shutil
from pathlib import Path

import torch

from dinovol_2.winding.train import feature_settings


HOST_SETTINGS = ('labels', 'features', 'exclude', 'device', 'out')  # the training host's files and device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run', help='a train output directory (heads.pt)')
    parser.add_argument('out', help='the snapshot directory')
    args = parser.parse_args(argv)
    run, out = Path(args.run), Path(args.out)
    saved = torch.load(run / 'heads.pt', map_location='cpu', weights_only=False)
    if 'window' not in saved:
        saved.update(feature_settings(saved['settings']['features'], saved['pools']))
    saved['settings'] = {k: v for k, v in saved['settings'].items() if k not in HOST_SETTINGS}
    out.mkdir(parents=True, exist_ok=True)
    torch.save(saved, out / 'heads.pt')
    if (run / 'report.json').exists():
        shutil.copy(run / 'report.json', out / 'report.json')
    print(f'{out}: window {saved["window"]}, pools {saved["pools"]}, classes {list(saved["classes"])}')


if __name__ == '__main__':
    main()
