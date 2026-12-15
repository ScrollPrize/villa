"""Render fold probes on an annotated slice as a multi-page tif.

Pages (uint8, one pixel = one embedding token, i.e. the slice's pixels binned by the token size): ``ct`` (the
slice's CT, mean over each bin), ``fold`` (the painted fold traces, max over each bin), then one fold probability page
per probe (255 = probability 1; 0 where the embedding is empty), and for --plane probes their turn strength |Theta| / 180
(255 = 180 deg), for --planes3 probes the fold weight of the predicted planes (turn_weight: 255 = hairpin, 0 = turn <= 90 deg) and the peak (255 = 500 voxels).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dinovol_2.folds.fold_probe import Table, cell_features, turn_weight, unsym6, unsym_pair
from dinovol_2.winding.dense_features import level_placement
from dinovol_2.winding.train import head_model


def bin_image(image, k, reduce):
    h, w = (s // k * k for s in image.shape)
    return reduce(image[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--slice-dir', required=True, help='directory with slice.json, slice_ct.jpg, annotation.tif')
    p.add_argument('--probes', required=True, nargs='+', help='fold_probe output directories')
    p.add_argument('--embedding', required=True)
    p.add_argument('--volume', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True, help='multi-page tif')
    args = p.parse_args(argv)
    import tifffile
    root = Path(args.slice_dir)
    sl = json.loads((root / 'slice.json').read_text())
    scale, offset = level_placement(args.embedding, args.volume, args.cache_dir)
    step = json.loads((Path(args.embedding) / '.zattrs').read_text())['outputs']['tokens']['step_zyx'][0]
    k = int(round(scale * step / sl['voxels_per_px']))  # slice pixels per token
    ct = np.asarray(Image.open(root / 'slice_ct.jpg').convert('L'), np.float32)
    with tifffile.TiffFile(root / 'annotation.tif') as tif:
        fold, = [page.asarray() for page in tif.pages if 'PageName' in page.tags and page.tags['PageName'].value == 'fold']
    h, w = ct.shape[0] // k, ct.shape[1] // k
    rows, cols = np.mgrid[0:h, 0:w]
    px = (np.stack([cols, rows], -1).reshape(-1, 2) + 0.5) * k * sl['voxels_per_px']
    xyz = np.asarray(sl['origin']) + px[:, :1] * np.asarray(sl['u']) + px[:, 1:] * np.asarray(sl['v'])
    cells = np.floor((xyz[:, ::-1] - offset) / scale / step).astype(np.int64)
    layers = {'ct': bin_image(ct, k, np.mean).astype(np.uint8), 'fold': bin_image(fold, k, np.max).astype(np.uint8)}
    device = torch.device(args.device)
    features = {}
    probes = list(map(Path, args.probes))
    for probe in probes:
        name = probe.name if [q.name for q in probes].count(probe.name) == 1 else f'{probe.parent.name}-{probe.name}'
        saved = torch.load(probe / 'probe.pt', map_location='cpu', weights_only=False)
        s = saved['settings']
        if s['pool'] not in features:
            features[s['pool']] = cell_features(args.embedding, cells, s['pool'], args.threads)
        table, index, empty = features[s['pool']]
        x = Table(torch.from_numpy(table).to(device), torch.from_numpy(index).to(device))
        classes = int(list(saved['state'].values())[-1].shape[0])  # the last layer's bias
        model = head_model(x.channels, s['hidden'], s['layers'], s['dropout'], classes=classes)
        model.load_state_dict(saved['state'])
        model = model.to(device).eval()
        with torch.no_grad():
            out = x.apply(model, 65536 // index.shape[1]).cpu().numpy()
        out[empty] = 0
        layers[name] = np.round(255 / (1 + np.exp(-out[:, 0].reshape(h, w)))).astype(np.uint8)
        layers[name][empty.reshape(h, w)] = 0
        if classes == 14:  # --planes3: the fold weight of the predicted planes (turn_weight) and the peak (255 = 2 x scale)
            pair = unsym_pair(out[:, 7:13].astype(np.float64))
            weight = turn_weight(unsym6(out[:, 1:7].astype(np.float64)), pair[:, 0], pair[:, 1])
            peak = np.clip(out[:, 13] / 2, 0, 1)
            for page, v in ((name + '-weight', weight), (name + '-peak', peak)):
                v[empty] = 0
                layers[page] = np.round(255 * v.reshape(h, w)).astype(np.uint8)
        elif classes > 1:  # plane outputs: the turn strength |Theta| / 180
            strength = np.clip(out[:, 1], 0, 1)
            strength[empty] = 0
            layers[name + '-strength'] = np.round(255 * strength.reshape(h, w)).astype(np.uint8)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(args.out) as tif:
        for name, image in layers.items():
            tif.write(image, metadata=None, extratags=[(285, 's', 0, name, True)])  # PageName
    print(f'{args.out}: pages {list(layers)}, {w} x {h} px, {k * sl["voxels_per_px"]:.0f} level-0 voxels per px')


if __name__ == '__main__':
    main()
