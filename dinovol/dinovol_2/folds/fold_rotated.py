"""Fold probe trained on DINO tokens of randomly rotated and flipped CT crops, computed on the fly.

Per step one crop (``--crop`` voxels of the embedding's level, the embedding's tile size) with a random orientation
from O(3) (a random rotation, mirrored with probability 1/2) goes through the frozen backbone, normalized with the
embedding's volume-wide statistics. Half the crops are centred near a random training vertex (jittered), half at a
random point of the planes' bounding box. In the crop's interior (``--margin`` tokens from its faces):

- each training vertex whose positive band (|offset| <= --band tokens along its plane normal) lies inside is a positive
  bag, scored by its maximum (as in ``fold_probe``);
- non-empty tokens at least --negative-from tokens from every plane vertex are negatives (up to --negatives-per-crop).

The backbone runs on --embed-devices (one thread per GPU, crops in completion order, so the step order is not
reproducible); the probe trains on --device. Training cells within --test-margin of a test-trace vertex are never used. The test (and the reported train scores)
use the stored, unrotated embedding lines of ``fold_probe`` (--cache), so the output plugs into ``fold_render``.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dinovol_2.eval.embed_volume import global_normalization
from dinovol_2.eval.napari_visualizer import _configure_backbone_for_spatial_shape, load_backbone_from_checkpoint
from dinovol_2.folds.fold_probe import evaluate, lines, load_planes, parser, save
from dinovol_2.winding.crossings import crop_grid, to_crop
from dinovol_2.winding.features import prefetched
from dinovol_2.winding.train import head_model


def random_orientation(rng):
    """Rows: crop x, y, z axes in level-0 XYZ; a uniform rotation, mirrored with probability 1/2."""
    from scipy.spatial.transform import Rotation
    axes = Rotation.random(random_state=rng).as_matrix()
    if rng.random() < 0.5:
        axes[0] *= -1
    return axes


class Crops:
    """Rotated CT crops with their training bags and negatives (token indices into the crop's token grid)."""

    def __init__(self, args, planes, d, placement, level, patch):
        from scipy.spatial import cKDTree
        from vc_reader.reader.zarr_group import open_group
        self.array = open_group(args.volume, cache_dir=args.cache_dir).array(str(level))
        self.placement, self.scale = placement, float(placement[0][0])
        self.args, self.patch, self.size = args, patch, args.crop
        self.grid = self.size // patch
        keep = planes['data']
        self.xyz, self.normal = planes['xyz'][keep], planes['normal'][keep]
        test_line = np.isin(planes['trace'][keep], args.test)
        band = np.arange(-args.band, args.band + 1)
        at = band + d['t'].tolist().index(0)
        # a training vertex: not a test line, and its whole band at least --test-margin from the test traces
        self.train = np.flatnonzero(~test_line & (d['to_test'][:, at] >= args.test_margin).all(1))
        self.band = band
        self.planes = cKDTree(planes['xyz'])
        self.test = cKDTree(planes['xyz'][np.isin(planes['trace'], args.test)])
        self.lo, self.hi = planes['xyz'].min(0), planes['xyz'].max(0)
        self.token = self.scale * patch

    def load(self, seed):
        rng = np.random.default_rng(seed)
        if rng.random() < 0.5:
            centre = self.xyz[rng.choice(self.train)] + rng.uniform(-256, 256, 3)
        else:
            centre = rng.uniform(self.lo, self.hi)
        axes = random_orientation(rng)
        shape, origin, columns = crop_grid(centre, axes, self.placement, self.size)
        crop = self.array.read_affine(shape, origin, columns, order=1, dtype=np.float32)
        g, m = self.grid, self.args.margin
        empty = crop.reshape(g, self.patch, g, self.patch, g, self.patch).max(axis=(1, 3, 5)) == 0
        inside = lambda c: np.all((c >= m) & (c < g - m), axis=-1)
        flat = lambda c: np.ravel_multi_index(tuple(np.moveaxis(c, -1, 0)), (g, g, g))
        # positive bags: training vertices whose band lies in the interior
        near = self.train[np.linalg.norm(self.xyz[self.train] - centre, axis=1) < self.token * g]
        pts = self.xyz[near, None] + self.band[None, :, None] * self.token * self.normal[near, None]
        cells = np.floor(to_crop(pts.reshape(-1, 3), centre, axes, self.scale, self.size) / self.patch).astype(np.int64)
        cells = cells.reshape(len(near), len(self.band), 3)
        ok = inside(cells).all(1)
        bags = flat(cells[ok])
        bags = bags[~empty.reshape(-1)[bags].all(1)]
        # negatives: interior, non-empty tokens far from every plane and from the test traces
        idx = np.stack(np.meshgrid(*[np.arange(m, g - m)] * 3, indexing='ij'), -1).reshape(-1, 3)
        idx = idx[~empty[tuple(idx.T)]]
        xyz = centre + self.scale * ((idx[:, ::-1] * self.patch + (self.patch - 1) / 2 - self.size // 2) @ axes)
        far = ((self.planes.query(xyz)[0] >= self.args.negative_from * self.token)
               & (self.test.query(xyz)[0] >= self.args.test_margin))
        negatives = flat(idx[far])
        if len(negatives) > self.args.negatives_per_crop:
            negatives = rng.choice(negatives, self.args.negatives_per_crop, replace=False)
        return crop, bags, negatives


class Embedder:
    """The frozen backbone and the embedding's normalization on one GPU: crop -> patch tokens (grid^3, embed)."""

    def __init__(self, checkpoint, attrs, crop, device):
        from vc_reader import transforms as A
        self.device = torch.device(device)
        self.loaded = load_backbone_from_checkpoint(checkpoint, device=self.device)
        self.backbone = self.loaded.backbone.eval()
        _configure_backbone_for_spatial_shape(self.backbone, (crop,) * 3)
        self.norm = A.Pipeline(global_normalization(attrs['normalization']['scheme'],
                                                    attrs['normalization']['statistics'],
                                                    self.loaded.intensity_properties),
                               targets={'image': A.Image(valid=None)}, backend='cuda', compact=False)

    @torch.no_grad()
    def __call__(self, crop):
        x = torch.from_numpy(crop)[None, None].to(self.device)
        x = self.norm.batch({'image': x}, seeds=[0], device=self.device)['image']
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.backbone.forward_features(x, masks=None, view_kind='global')['x_norm_patchtokens'][0]


def embedded(args, crops, embedders, seeds):
    """(bag tokens (bags, band, embed), negative tokens (n, embed)) per crop, bfloat16 on --device, in completion
    order: one thread per GPU, each embedding its share of the crop seeds (read ahead on its own pool)."""
    import queue
    import threading
    out, done = queue.Queue(maxsize=4 * len(embedders)), object()
    target = torch.device(args.device)

    def work(embedder, share):
        try:
            pool = ThreadPoolExecutor(args.read_threads)
            for _, [(crop, bags, negatives)] in prefetched(pool, crops.load, iter(share), 1, 2 * args.read_threads):
                tokens = embedder(crop)
                take = lambda i: tokens[torch.from_numpy(i).to(embedder.device)].to(target)
                out.put((take(bags), take(negatives)))
            out.put(done)
        except BaseException as error:  # surface it in the training loop
            out.put(error)

    for k, embedder in enumerate(embedders):
        threading.Thread(target=work, args=(embedder, seeds[k::len(embedders)]), daemon=True).start()
    finished = 0
    while finished < len(embedders):
        item = out.get()
        if item is done:
            finished += 1
        elif isinstance(item, BaseException):
            raise item
        else:
            yield item


def main(argv=None):
    p = parser(__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', default='embedding',
                   help="the backbone checkpoint; 'embedding': the one the embedding was computed with")
    p.add_argument('--embed-devices', nargs='+', required=True, help='GPUs running the backbone, one thread each')
    p.add_argument('--crop', type=int, default=256, help='crop side, voxels of the embedding level')
    p.add_argument('--margin', type=int, default=5, help='tokens left out at the crop faces')
    p.add_argument('--crops', type=int, default=3000)
    p.add_argument('--negatives-per-crop', type=int, default=4096)
    p.add_argument('--read-threads', type=int, default=4, help='crop reader threads per GPU')
    p.add_argument('--eval-every', type=int, default=500)
    args = p.parse_args(argv)
    torch.set_num_threads(min(args.threads, 8))
    log = lambda s: print(s, flush=True)
    d = lines(args, log)
    device = torch.device(args.device)
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    checkpoint = attrs['checkpoint'] if args.checkpoint == 'embedding' else args.checkpoint
    embedders = [Embedder(checkpoint, attrs, args.crop, gpu) for gpu in args.embed_devices]
    from vc_reader.reader.zarr_group import open_group
    placement = open_group(args.volume, cache_dir=args.cache_dir).placement(str(attrs['level']))
    crops = Crops(args, load_planes(args.planes), d, placement, attrs['level'], embedders[0].loaded.patch_size[0])
    log(f'{len(crops.train)} training vertices; crops of {args.crop} voxels at level {attrs["level"]}; '
        f'backbone on {args.embed_devices}')
    torch.manual_seed(args.seed)
    model = head_model(embedders[0].backbone.embed_dim, args.hidden, args.layers, args.dropout, classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    seeds = np.random.default_rng(args.seed).integers(0, 2 ** 63, args.crops).tolist()
    started, total, n_bags, n_neg = time.monotonic(), 0.0, 0, 0
    for step, (bags, negatives) in enumerate(embedded(args, crops, embedders, seeds)):
        model.train()
        loss = torch.zeros((), device=device)
        if len(bags):
            logits = model(bags.float()).squeeze(-1)  # (bags, band)
            loss = loss + loss_fn(logits.amax(1), torch.ones(len(bags), device=device))
        if len(negatives):
            logits = model(negatives.float()).squeeze(-1)
            loss = loss + loss_fn(logits, torch.zeros(len(negatives), device=device))
        if len(bags) or len(negatives):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        total, n_bags, n_neg = total + float(loss.detach()), n_bags + len(bags), n_neg + len(negatives)
        if (step + 1) % 50 == 0:
            log(f'crop {step + 1}: loss {total / 50:.4f}, {n_bags} bags, {n_neg} negatives, '
                f'{(step + 1) / (time.monotonic() - started):.2f} crops/s')
            total, n_bags, n_neg = 0.0, 0, 0
        if (step + 1) % args.eval_every == 0 or step + 1 == args.crops:
            report = evaluate(model, d, args, device)
            save(model, report, args, log)


if __name__ == '__main__':
    main()
