"""Crossing features from a precomputed, axis-aligned token embedding of the whole volume.

The variant of `features` without the canonical rotation: no crop is read and no
backbone runs. Per crossing a window of the volume's own token grid
(``window`` tokens per side, axis-aligned, the inner anchor's token at its
centre) is pooled by Gaussian masks (``--masks``, each ``kind:sigma[:t]`` with
sigma in tokens): ``inner`` / ``outer`` fiber, ``connector`` (the segment from
the inner to the outer anchor), ``connector_point`` (the point at fraction t
along it). A mask's spec is its pool's name. The work is native
(``vc_object_store.FiberCrossingStream``): it streams the tokens once in z slabs
and pools each crossing from memory on its own workers.

Input: a ``dinovol-embeddings/1`` zarr (``embed_volume``) of the scan the fibers
live in. ``crossing_stream`` is the native stream itself (pools or token crops, into caller
buffers), shared with ``infer_crossings``. Splits: the test crossings of an earlier `features` run (``--like``),
training that run's too or with ``--all-train`` every crossing outside its
test band and margin, or with ``--band`` only every crossing in that test
band (``band.npz``, for scoring); or, for a label set of its own (``--test-band``,
``--margin``, ``--test-per-class``), a balanced test sample (per head and class)
in the band and every crossing outside band and margin for training.
``--train-limit`` pools only a random sample of the training crossings (large scrolls).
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


def level_placement(embedding, volume, cache_dir):
    """(scale, offset) of the embedded level of `volume`: level0 = scale * index + offset (isotropic)."""
    from vc_reader.reader.zarr_group import open_group
    attrs = json.loads((Path(embedding) / '.zattrs').read_text())
    group = open_group(volume, cache_dir=cache_dir)
    # The embedding must be of this volume: it records the shape of the level it was computed from.
    level_shape = [int(v) for v in group.array(str(attrs['level'])).shape]
    if [int(v) for v in attrs['volume_shape']] != level_shape:
        raise ValueError(f"The embedding was computed from a level-{attrs['level']} grid {list(attrs['volume_shape'])} (z, y, x), "
                         f"the volume's is {level_shape}")
    scale, offset = group.placement(str(attrs['level']))
    if len(set(scale)) != 1 or len(set(offset)) != 1:
        raise ValueError('Expected an isotropic level placement')
    return float(scale[0]), float(offset[0])


def crossing_stream(crossings, index, *, embedding, placement, masks=None, window=32, crop=None, sigma_tokens=1.0,
                    workers=24, reader_threads=8, slab_chunk_rows=8, cuda_device=-1):
    """The native stream of crossings `index` of `crossings`: pooled by `masks` (specs, see parse_mask) in a
    `window`, or token crops of side `crop`. With `cuda_device` the pools are computed on that GPU."""
    from vc_object_store import FiberCrossingStream
    labels, fibers = crossings.labels, crossings.fibers
    scale, offset = placement
    return FiberCrossingStream(
        embedding, np.ascontiguousarray(fibers['offset'], np.int64), np.ascontiguousarray(fibers['xyz'], np.float32),
        np.ascontiguousarray(labels['inner'], np.int64), np.ascontiguousarray(labels['outer'], np.int64),
        np.ascontiguousarray(labels['anchor_inner'], np.float64), np.ascontiguousarray(labels['anchor_outer'], np.float64),
        np.ascontiguousarray(index, np.int64), float(scale), float(offset),
        masks=None if masks is None else [parse_mask(m) for m in masks], window=window, crop=crop,
        sigma_tokens=sigma_tokens, workers=workers, reader_threads=reader_threads, slab_chunk_rows=slab_chunk_rows,
        cuda_device=cuda_device)


def pooled(crossings, index, *, embedding, placement, window, masks, workers, reader_threads, slab_chunk_rows,
           cuda_device=-1, batch=4096):
    """(features, order): the pooled features of crossings `index`, float16 (len(index), masks, channels), in the
    stream's order, and the crossing of each row. The native stream writes straight into the output (no copy, and its
    worker threads, not this one, first touch the memory); the float16 conversion runs in parallel chunks."""
    from concurrent.futures import ThreadPoolExecutor
    stream = crossing_stream(crossings, index, embedding=embedding, placement=placement, masks=masks, window=window,
                             workers=workers, reader_threads=reader_threads, slab_chunk_rows=slab_chunk_rows,
                             cuda_device=cuda_device)
    out = np.empty((len(index), len(masks), stream.channels), np.float32)
    order = np.empty(len(index), np.int64)
    at, started = 0, time.monotonic()
    reported = started
    while n := stream.next_pools(order[at:at + batch], out[at:at + batch]):
        at += n
        if time.monotonic() - reported >= 60:
            reported = time.monotonic()
            print(json.dumps(dict(pooled=at, of=int(len(index)), seconds=round(reported - started))), flush=True)
    if at != len(index):
        raise RuntimeError(f'the stream returned {at} of {len(index)} crossings')
    half = np.empty(out.shape, np.float16)
    step = max(1, len(out) // (4 * workers) + 1)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: half.__setitem__(slice(i, i + step), out[i:i + step]), range(0, len(out), step)))
    return half, order


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--labels', required=True, help='crossing set (fiber_winding_labels output directory)')
    parser.add_argument('--embedding', required=True, help='dinovol-embeddings/1 zarr of the scan')
    parser.add_argument('--volume', required=True, help='the scan the embedding was computed from (for its level placement)')
    parser.add_argument('--cache-dir', required=True)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument('--like', help='an earlier features run: its test crossings (and train, see --all-train)')
    split.add_argument('--test-band', type=float, nargs=2, help='level-0 z range of the test crossings')
    parser.add_argument('--all-train', action='store_true',
                        help="train on every crossing outside the --like run's test band and margin")
    parser.add_argument('--band', action='store_true',
                        help="only every crossing in the --like run's test band, to band.npz")
    parser.add_argument('--margin', type=float, help='with --test-band: level-0 voxels kept out of training around it')
    parser.add_argument('--test-per-class', type=int, help='with --test-band: test crossings per head and class')
    parser.add_argument('--train-limit', type=int,
                        help='pool a reproducible random sample of this many training crossings (seed --seed)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--window', type=int, default=32, help='window side in tokens')
    parser.add_argument('--masks', nargs='+', default=list(DEFAULT_MASKS))
    parser.add_argument('--workers', type=int, default=24, help='crossings pooled in parallel')
    parser.add_argument('--reader-threads', type=int, default=8, help='threads decoding a slab')
    parser.add_argument('--slab-chunk-rows', type=int, default=8, help='chunk rows of window starts per slab')
    parser.add_argument('--cuda-device', type=int, default=-1,
                        help='pool on this GPU (the CPU then only reads the embedding); -1: pool on the CPU')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    placement = level_placement(args.embedding, args.volume, args.cache_dir)
    crossings = Crossings.load(args.labels)
    if args.like:
        like = Path(args.like)
        if args.band and args.all_train:
            raise ValueError('--band pools no training crossings')
        splits = {name: np.load(like / f'{name}.npz')['index'] for name in ('test', 'train')}
        if args.all_train:
            settings = json.loads((like / 'settings.json').read_text())
            train, _ = z_band_split(crossings, settings['test_band'], settings['margin'])
            splits['train'] = np.flatnonzero(train)
        if args.band:
            settings = json.loads((like / 'settings.json').read_text())
            _, band = z_band_split(crossings, settings['test_band'], settings['margin'])
            splits = dict(band=np.flatnonzero(band))
    else:
        if args.margin is None or args.test_per_class is None or args.all_train or args.band:
            raise ValueError('--test-band takes --margin and --test-per-class (training is every crossing outside)')
        train, test = z_band_split(crossings, args.test_band, args.margin)
        splits = dict(test=balanced(np.flatnonzero(test), crossings.labels['label'], crossings.labels['head'],
                                    args.test_per_class, args.seed, len(crossings.heads), len(crossings.classes)),
                      train=np.flatnonzero(train))
    if args.train_limit and len(splits.get('train', ())) > args.train_limit:
        rng = np.random.default_rng(args.seed)
        splits['train'] = np.sort(rng.choice(splits['train'], args.train_limit, replace=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=1))
    for name, index in splits.items():
        started = time.monotonic()
        features, order = pooled(crossings, index, embedding=args.embedding, placement=placement,
                          window=args.window, masks=args.masks, workers=args.workers,
                          reader_threads=args.reader_threads, slab_chunk_rows=args.slab_chunk_rows,
                          cuda_device=args.cuda_device)
        seconds = time.monotonic() - started
        print(json.dumps(dict(split=name, crossings=int(len(index)), seconds=round(seconds, 1),
                              crossings_per_second=round(len(index) / seconds, 1))), flush=True)
        np.savez(out / f'{name}.npz', features=features, index=order, pools=np.array(args.masks))


if __name__ == '__main__':
    main()
