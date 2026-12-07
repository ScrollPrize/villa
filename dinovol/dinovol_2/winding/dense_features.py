"""Crossing features from a precomputed, axis-aligned token embedding of the whole volume.

The variant of `features` without the canonical rotation: no crop is read and no
backbone runs. Per crossing a window of the volume's own token grid
(``window`` tokens per side, axis-aligned, the inner anchor's token at its
centre) is pooled by Gaussian masks (``--masks``, each ``kind:sigma[:t]`` with
sigma in tokens): ``inner`` / ``outer`` fiber, ``connector`` (the segment from
the inner to the outer anchor), ``connector_point`` (the point at fraction t
along it). A mask's spec is its pool's name. The work is native
(``vc_object_store.pool_fiber_tokens``): it streams the tokens once in z slabs
and pools each crossing from memory on its own workers.

Input: a ``dinovol-embeddings/1`` zarr (``embed_volume``) of the scan the fibers
live in. Splits: the test crossings of an earlier `features` run (``--like``),
training that run's too or with ``--all-train`` every usable crossing outside its
test band and margin; or, for a label set of its own (``--test-band``,
``--margin``, ``--test-per-class``), a balanced test sample (per head and class)
in the band and every usable crossing outside band and margin for training.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from dinovol_2.winding.crossings import Crossings, balanced, z_band_split

DEFAULT_MASKS = ('inner:1', 'outer:1', 'connector:1')


def parse_mask(spec):
    kind, sigma, *t = spec.split(':')
    if kind not in ('inner', 'outer', 'connector', 'connector_point') or len(t) != (kind == 'connector_point'):
        raise ValueError(f'Bad mask {spec!r}: kind:sigma, or connector_point:sigma:t')
    return kind, float(sigma), float(t[0]) if t else 0.0


def pooled(crossings, index, *, embedding, placement, window, masks, workers, reader_threads, slab_chunk_rows):
    from vc_object_store import pool_fiber_tokens
    labels, fibers = crossings.labels, crossings.fibers
    ids = fibers['ids']
    def fiber_index(names):
        at = np.searchsorted(ids, names)
        if (at >= len(ids)).any() or not np.array_equal(ids[at], names):
            raise ValueError('A crossing names a fiber without geometry')
        return np.ascontiguousarray(at, np.int64)
    scale, offset = placement
    return pool_fiber_tokens(
        embedding, np.ascontiguousarray(fibers['offset'], np.int64),
        np.ascontiguousarray(fibers['xyz'], np.float32),
        fiber_index(labels['inner'][index]), fiber_index(labels['outer'][index]),
        np.ascontiguousarray(labels['anchor_inner'][index], np.float64),
        np.ascontiguousarray(labels['anchor_outer'][index], np.float64),
        float(scale), float(offset), window=window, masks=[parse_mask(m) for m in masks], workers=workers,
        reader_threads=reader_threads, slab_chunk_rows=slab_chunk_rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', required=True)
    parser.add_argument('--fibers', required=True)
    parser.add_argument('--embedding', required=True, help='dinovol-embeddings/1 zarr of the scan')
    parser.add_argument('--volume', required=True, help='the scan the embedding was computed from (for its level placement)')
    parser.add_argument('--cache-dir', required=True)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument('--like', help='an earlier features run: its test crossings (and train, see --all-train)')
    split.add_argument('--test-band', type=float, nargs=2, help='level-0 z range of the test crossings')
    parser.add_argument('--all-train', action='store_true',
                        help="train on every usable crossing outside the --like run's test band and margin")
    parser.add_argument('--margin', type=float, help='with --test-band: level-0 voxels kept out of training around it')
    parser.add_argument('--test-per-class', type=int, help='with --test-band: test crossings per head and class')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--window', type=int, default=32, help='window side in tokens')
    parser.add_argument('--masks', nargs='+', default=list(DEFAULT_MASKS))
    parser.add_argument('--workers', type=int, default=32, help='crossings pooled in parallel')
    parser.add_argument('--reader-threads', type=int, default=32, help='threads decoding a slab')
    parser.add_argument('--slab-chunk-rows', type=int, default=8, help='chunk rows of window starts per slab')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    from vc_reader.reader.zarr_group import open_group
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    scale, offset = open_group(args.volume, cache_dir=args.cache_dir).placement(str(attrs['level']))
    if len(set(scale)) != 1 or len(set(offset)) != 1:
        raise ValueError('Expected an isotropic level placement')
    crossings = Crossings.load(args.labels, args.fibers)
    if args.like:
        like = Path(args.like)
        splits = {name: np.load(like / f'{name}.npz')['index'] for name in ('test', 'train')}
        if args.all_train:
            settings = json.loads((like / 'settings.json').read_text())
            train, _ = z_band_split(crossings, settings['test_band'], settings['margin'])
            splits['train'] = np.flatnonzero(train & crossings.usable())
    else:
        if args.margin is None or args.test_per_class is None or args.all_train:
            raise ValueError('--test-band takes --margin and --test-per-class (training is every crossing outside)')
        train, test = z_band_split(crossings, args.test_band, args.margin)
        usable = crossings.usable()
        splits = dict(test=balanced(np.flatnonzero(test & usable), crossings.labels['label'], crossings.labels['head'],
                                    args.test_per_class, args.seed, crossings.heads, len(crossings.classes)),
                      train=np.flatnonzero(train & usable))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=1))
    for name, index in splits.items():
        started = time.monotonic()
        features = pooled(crossings, index, embedding=args.embedding, placement=(scale[0], offset[0]),
                          window=args.window, masks=args.masks, workers=args.workers,
                          reader_threads=args.reader_threads, slab_chunk_rows=args.slab_chunk_rows)
        seconds = time.monotonic() - started
        print(json.dumps(dict(split=name, crossings=int(len(index)), seconds=round(seconds, 1),
                              crossings_per_second=round(len(index) / seconds, 1))), flush=True)
        np.savez(out / f'{name}.npz', features=features.astype(np.float16), index=index, pools=np.array(args.masks))


if __name__ == '__main__':
    main()
