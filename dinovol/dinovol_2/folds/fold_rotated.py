"""Fold probe on DINO tokens of randomly rotated and mirrored CT crops, kept as whole crops in a re-usable store.

Generation (``--generate`` train views, ``--generate-test`` test views, appended to ``--store`` until --max-store-gb or
--min-free-gb stops it): per view a random orientation from O(3) (uniform rotation, mirrored with probability 1/2) and
``--crops-per-view`` crops (``--crop`` voxels of the embedding's level) on the same rotated grid, the first at the view
centre, the others shifted by random whole tokens (up to ``--shift`` per axis), so their token grids coincide. Each
crop: CT resampled trilinearly (vc_reader ``read_affine``), normalized with the embedding's volume-wide statistics,
through the frozen backbone (one thread per GPU of --embed-devices), tokens quantized to int8 per vector exactly as the
stored embedding (empty blocks: scale 0). Train views are centred at a random training vertex plus a uniform offset
over the crop interior, or with probability --random-views at a random point of the planes' bounding box; test views
at test vertices. One ``.npz`` per view (``<store>/<split>/<seed>.npz``: axes, centre, shifts, ``q`` int8 (crops,
tokens, channels), ``s`` float16 scales (crops, tokens)) and ``meta.json`` (the generation settings, checked when
appending). Nothing about the samples is decided at generation.

Training (``Stream``, ``fold_probe.fit``): the samples are made from the plane geometry at training time. A token
position has one version per crop whose interior (``--margin`` tokens from its faces, as the export) holds it; the
versions differ in context and distance to the faces, and blending them reproduces the export's tile blending. In the
union of a view's crop interiors:

- positive bags: the vertices of the split (train: not a test fold and the whole band at least --test-margin from every
  test vertex; test: the test folds) whose plane token is held by some crop: the band's tokens (|offset| <= --band
  along the plane normal), each with its versions (missing ones scale 0);
- negatives: --negatives-per-view drawn anew per pass from the positions at least --negative-from tokens from every
  plane vertex (train: at least --test-margin from every test vertex; test: within it), with the positives' share of
  several-version tokens (so blending says nothing about the class).

Per token and draw either one random available version (probability --single) or a Dirichlet(1)-weighted blend of the
available ones. The plane-normal target is rotated into the crop frame (crop x, y, z; the stored embedding's frame is
the volume's x, y, z). Views stream in shards of --shard-views. Reported: the test views (``test_rotated``, first
available version, one fixed negative draw) and the stored embedding's test lines of ``fold_probe``.
"""
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dinovol_2.eval.embed_volume import global_normalization, quantize
from dinovol_2.eval.napari_visualizer import _configure_backbone_for_spatial_shape, load_backbone_from_checkpoint
from dinovol_2.folds.fold_probe import (OFFSETS3, chosen, evaluate, extract, fit, load_planes, parser, save, sym6,
                                         unsym6)
from dinovol_2.winding.crossings import crop_grid, to_crop
from dinovol_2.winding.features import prefetched

STORE_KEYS = ('crop', 'margin', 'crops_per_view', 'shift', 'test', 'test_margin', 'random_views', 'planes')


def random_orientation(rng):
    """Rows: crop x, y, z axes in level-0 XYZ; a uniform rotation, mirrored with probability 1/2."""
    from scipy.spatial.transform import Rotation
    axes = Rotation.random(random_state=rng).as_matrix()
    if rng.random() < 0.5:
        axes[0] *= -1
    return axes


class Views:
    """Rotated views (several aligned crops on one token grid): placement for generation, and the training samples of
    a stored view (per crop flat token indices, -1: none) from the plane geometry."""

    def __init__(self, args, planes, d, placement, level, patch, volume=True):
        from scipy.spatial import cKDTree
        if volume:
            from vc_reader.reader.zarr_group import open_group
            self.array = open_group(args.volume, cache_dir=args.cache_dir).array(str(level))
        self.placement, self.scale = placement, float(placement[0][0])
        self.args, self.patch, self.size = args, patch, args.crop
        self.grid = self.size // patch
        keep = planes['data']
        self.xyz, self.normal = planes['xyz'][keep], planes['normal'][keep]
        self.test_line, self.to_test, self.t = planes['test'][keep], d['to_test'], d['t']
        self.anchors = dict(train=np.flatnonzero(~self.test_line & (self.to_test[:, self.t.tolist().index(0)]
                                                                     >= args.test_margin)),
                            test=np.flatnonzero(self.test_line))
        self.planes = cKDTree(planes['xyz'])
        self.test = cKDTree(planes['xyz'][planes['test']])
        self.lo, self.hi = planes['xyz'].min(0), planes['xyz'].max(0)
        self.token = self.scale * patch

    def lines(self, split, band):
        """Lines usable as positives: train: not a test fold and the whole band at least --test-margin from every
        test vertex; test: the test folds."""
        if split == 'test':
            return np.flatnonzero(self.test_line)
        at = np.arange(-band, band + 1) + self.t.tolist().index(0)
        return np.flatnonzero(~self.test_line & (self.to_test[:, at] >= self.args.test_margin).all(1))

    def held(self, pos, shifts, empties):
        """Per crop the flat token index of crop-0 token positions `pos` (..., 3 zyx), -1 where outside its interior
        or empty: (..., crops)."""
        g, m = self.grid, self.args.margin
        out = []
        for shift, empty in zip(shifts, empties):
            idx = pos - shift
            ok = np.all((idx >= m) & (idx < g - m), axis=-1)
            flat = np.ravel_multi_index(tuple(np.moveaxis(np.clip(idx, 0, g - 1), -1, 0)), (g, g, g))
            ok &= ~empty.reshape(-1)[flat]
            out.append(np.where(ok, flat, -1))
        return np.stack(out, -1)

    def place(self, job):
        """A view of `job` (seed, split): random orientation; centred at a random anchor vertex of the split plus a
        uniform offset over the crop interior, or (train, probability --random-views) at a random point of the
        planes' bounding box; crops shifted by whole tokens. -> crops, their empty-token masks, geometry."""
        seed, split = job
        args, g, m = self.args, self.grid, self.args.margin
        rng = np.random.default_rng(seed)
        axes = random_orientation(rng)
        if split == 'test' or rng.random() >= args.random_views:
            reach = (g // 2 - m) * self.token
            centre = self.xyz[rng.choice(self.anchors[split])] + rng.uniform(-reach, reach, 3) @ axes
        else:
            centre = rng.uniform(self.lo, self.hi)
        shifts = np.zeros((args.crops_per_view, 3), np.int64)
        shifts[1:] = rng.integers(-args.shift, args.shift + 1, (args.crops_per_view - 1, 3))
        crops, empties = [], []
        for shift in shifts:
            c = centre + self.token * (shift[::-1] @ axes)
            shape, origin, columns = crop_grid(c, axes, self.placement, self.size)
            crop = self.array.read_affine(shape, origin, columns, order=1, dtype=np.float32)
            crops.append(crop)
            empties.append(crop.reshape(g, self.patch, g, self.patch, g, self.patch).max(axis=(1, 3, 5)) == 0)
        return crops, empties, dict(axes=axes, centre=centre, shifts=shifts)

    def candidates(self, view, split, band, negative_from):
        """Training candidates of a stored view (axes, centre, shifts, s: per crop token scales, 0 = empty), in the
        union of the crop interiors:

        - positive bags: the split's lines (see lines()) whose plane token is held by some crop: the band's tokens
          (|offset| <= band along the plane normal), per crop version;
        - negative pools: the positions at least `negative_from` tokens from every plane vertex (train: at least
          --test-margin from every test vertex; test: within it), held by several crops / by one, and the positives'
          share of several-version tokens (draw() matches it, so blending says nothing about the class)."""
        args, g, m = self.args, self.grid, self.args.margin
        axes, centre, shifts = view['axes'], view['centre'], view['shifts']
        empties = [s.reshape(g, g, g) == 0 for s in view['s']]
        own = self.lines(split, band)
        offsets = np.arange(-band, band + 1)
        token_of = lambda xyz: np.floor(to_crop(xyz, centre, axes, self.scale, self.size) / self.patch).astype(np.int64)
        near = own[np.linalg.norm(self.xyz[own] - centre, axis=1) < self.token * (g + 2 * args.shift)]
        pts = self.xyz[near, None] + offsets[None, :, None] * self.token * self.normal[near, None]
        bags = self.held(token_of(pts.reshape(-1, 3)).reshape(len(near), len(offsets), 3), shifts, empties)
        keep = (bags[:, band] >= 0).any(-1)
        lo, hi = shifts.min(0) + m, shifts.max(0) + g - m
        pos = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
        versions = self.held(pos, shifts, empties)
        pos, versions = pos[(versions >= 0).any(1)], versions[(versions >= 0).any(1)]
        xyz = centre + self.scale * ((pos[:, ::-1] * self.patch + (self.patch - 1) / 2 - self.size // 2) @ axes)
        near_test = self.test.query(xyz)[0] < args.test_margin
        far = (self.planes.query(xyz)[0] >= negative_from * self.token) & (near_test == (split == 'test'))
        held_bags = (bags[keep] >= 0).sum(-1)
        share = (held_bags > 1).sum() / max((held_bags > 0).sum(), 1) if keep.any() else 0.5
        multi = (versions >= 0).sum(1) > 1
        return dict(lines=near[keep], bags=bags[keep].astype(np.int32), share=share,
                    pools=[versions[far & multi].astype(np.int32), versions[far & ~multi].astype(np.int32)])

    @staticmethod
    def draw(cand, rng, n):
        """`n` negatives (versions, (n, crops)) of a view's candidates, with the positives' multi-version share."""
        multi, single = cand['pools']
        want = min(n, len(multi) + len(single))
        n_multi = max(min(len(multi), int(round(cand['share'] * want))), want - len(single))
        return np.concatenate([multi[rng.choice(len(multi), n_multi, replace=False)],
                               single[rng.choice(len(single), want - n_multi, replace=False)]])


class Embedder:
    """The frozen backbone and the embedding's normalization on one GPU: crop -> int8 tokens + scales, as stored."""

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
    def __call__(self, crop, empty):
        x = torch.from_numpy(crop)[None, None].to(self.device)
        x = self.norm.batch({'image': x}, seeds=[0], device=self.device)['image']
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            tokens = self.backbone.forward_features(x, masks=None, view_kind='global')['x_norm_patchtokens'][0]
        valid = ~torch.from_numpy(empty.reshape(-1)).to(self.device)
        return quantize(tokens.float(), valid, 'int8')


def generate(args, views, embedders, jobs, store, log=print):
    """Embed the views of `jobs` ((seed, split)) on all GPUs (one thread each) and write one file per view: geometry
    and every token of every crop (q: int8 (crops, tokens, channels), s: float16 scales (crops, tokens), 0 = empty).
    Stops when the store holds --max-store-gb or the disk has less than --min-free-gb free."""
    import queue
    import threading
    out, done = queue.Queue(maxsize=4 * len(embedders)), object()

    def work(embedder, share):
        try:
            pool = ThreadPoolExecutor(args.read_threads)
            for [job], [(crops, empties, rec)] in prefetched(pool, views.place, iter(share), 1, 2 * args.read_threads):
                q, s = zip(*[embedder(crop, empty) for crop, empty in zip(crops, empties)])
                rec['q'], rec['s'] = torch.stack(q).cpu().numpy(), torch.stack(s).cpu().numpy()
                out.put((job, rec))
            out.put(done)
        except BaseException as error:
            out.put(error)

    for k, embedder in enumerate(embedders):
        threading.Thread(target=work, args=(embedder, jobs[k::len(embedders)]), daemon=True).start()
    size = sum(f.stat().st_size for f in store.glob('*/*.npz'))
    finished, written, started = 0, 0, time.monotonic()
    while finished < len(embedders):
        item = out.get()
        if item is done:
            finished += 1
            continue
        if isinstance(item, BaseException):
            raise item
        (seed, split), rec = item
        part = store / split / f'{seed}.part'
        with open(part, 'wb') as fh:  # complete files only, also when the run is killed
            np.savez(fh, **rec)
        size += part.stat().st_size
        part.replace(store / split / f'{seed}.npz')
        written += 1
        if written % 100 == 0:
            log(f'{written}/{len(jobs)} views, {written / (time.monotonic() - started):.2f} views/s, '
                f'store {size / 2 ** 30:.0f} GiB')
        free = shutil.disk_usage(store).free / 2 ** 30
        if size / 2 ** 30 >= args.max_store_gb or free < args.min_free_gb:
            log(f'stopping: store {size / 2 ** 30:.0f} GiB (--max-store-gb {args.max_store_gb}), {free:.0f} GiB free '
                f'(--min-free-gb {args.min_free_gb})')
            return


class Versions:
    """Stored token versions on the training device: int8 (n, ..., crops, parts, channels) and scales (n, ..., crops,
    parts; 0 = none), parts: the position's token (1) or its 3x3x3 neighbourhood (27, centre in the middle). take()
    blends per position, all parts with the same weights: one random version available at the centre with probability
    `single`, else Dirichlet(1) weights over those; first() takes the first available. Returns (..., parts *
    channels)."""

    def __init__(self, q, s, single):
        self.q, self.s, self.single = q, s, single
        self.channels, self.device = q.shape[-2] * q.shape[-1], q.device
        self.centre = s.shape[-1] // 2

    def __len__(self):
        return len(self.q)

    def _blend(self, sel, w):
        q, s = self.q[sel], self.s[sel].float()
        w = w * (s[..., self.centre] > 0)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        out = (q.float() * (w[..., None] * s)[..., None]).sum(-3)
        return out.reshape(*out.shape[:-2], -1)

    def take(self, sel, generator=None):
        s = self.s[sel][..., self.centre]
        w = -torch.log(torch.rand(s.shape, device=self.device, generator=generator).clamp_min(1e-12))  # Exp(1)
        one = torch.rand(s.shape[:-1], device=self.device, generator=generator) < self.single
        w_one = torch.zeros_like(w).scatter_(-1, (w * (s > 0)).argmax(-1, keepdim=True), 1.0)
        return self._blend(sel, torch.where(one[..., None], w_one, w))

    def first(self, sel):
        s = self.s[sel][..., self.centre]
        w = torch.zeros(s.shape, device=self.device).scatter_(-1, (s > 0).float().argmax(-1, keepdim=True), 1.0)
        return self._blend(sel, w)


NPY_HEADER = re.compile(rb"'descr': '([^']+)', 'fortran_order': (True|False), 'shape': \(([^)]*)\)")


def read_npz(path, names=None, mmap=False):
    """{name: array} of an uncompressed npz (the store's views), read by walking the zip's local headers (no zipfile,
    no CRC pass); with `names` only those members; with `mmap` memory-mapped (only the pages indexed are read)."""
    import struct
    fd = os.open(path, os.O_RDONLY)
    try:
        out, off = {}, 0
        while (head := os.pread(fd, 30, off))[:4] == b'PK\x03\x04':
            flag, method = struct.unpack_from('<HH', head, 6)
            name_len, extra_len = struct.unpack_from('<HH', head, 26)
            assert method == 0 and not flag & 8, path  # stored, sizes known
            name = os.pread(fd, name_len, off + 30).decode()[:-4]
            start = off + 30 + name_len + extra_len
            npy = os.pread(fd, 256, start)  # the .npy header (numpy's own parser, literal_eval, is the bottleneck)
            assert npy[:6] == b'\x93NUMPY', path
            size, at = (struct.unpack_from('<H', npy, 8)[0], 10) if npy[6] == 1 else (struct.unpack_from('<I', npy, 8)[0], 12)
            m = NPY_HEADER.search(npy[at:at + size])
            assert m and m[2] == b'False', path
            dtype, shape = np.dtype(m[1].decode()), tuple(int(v) for v in m[3].split(b',') if v.strip())
            nbytes = int(np.prod(shape)) * dtype.itemsize
            if mmap and (names is None or name in names):
                out[name] = np.memmap(path, dtype, 'r', start + at + size, shape)
            elif names is None or name in names:
                out[name] = np.frombuffer(os.pread(fd, nbytes, start + at + size), dtype).reshape(shape)
            off = start + at + size + nbytes
        return out
    finally:
        os.close(fd)


class Stream:
    """Training samples streamed from a full-crop store (one split). At start the geometry and scales of every view
    give its candidates (Views.candidates: positive bags, negative pools); each pass then reads the views in shards of
    --shard-views (shuffled per pass; the next shard is read while one trains), draws --negatives-per-view new negatives
    per view and gathers the token versions of the bags and negatives. Targets: turn strength and the plane normal in
    the crop frame."""

    def __init__(self, store, split, args, planes, d, placement, log=print, views=0):
        self.args, self.split = args, split
        self.files = sorted((store / split).glob('*.npz'), key=lambda f: f.stat().st_mtime)[:views or None]
        first = read_npz(self.files[0], ('s',))['s']
        grid = round(first.shape[1] ** (1 / 3))
        self.views = Views(args, planes, d, placement, None, args.crop // grid, volume=False)
        self.ev = planes['normal'][planes['data']]
        if args.pool not in ('token', 'cat3'):
            raise SystemExit(f'--pool {args.pool}: the store streams token or cat3')
        self.offsets = (OFFSETS3 @ [grid * grid, grid, 1] if args.pool == 'cat3' else np.zeros(1)).astype(np.int64)
        self.strength = planes['strength'][planes['data']]

        def candidates(f):
            v = read_npz(f, ('axes', 'centre', 'shifts', 's'))
            c = self.views.candidates(v, split, args.band, args.negative_from)
            c['normal'] = sym6(self.ev[c['lines']] @ v['axes'].T).astype(np.float32)
            # tokens mapped once for all passes (pages stay mapped; torch indexing runs without the GIL)
            r = read_npz(f, ('q', 's'), mmap=True)
            c['q'], c['s'] = (torch.from_numpy(np.asarray(r[n])) for n in ('q', 's'))
            return c

        started = time.monotonic()
        with ThreadPoolExecutor(args.threads) as pool:
            self.cands = list(pool.map(candidates, self.files))
        log(f'{split}: {len(self.files)} views, {sum(len(c["lines"]) for c in self.cands)} positive bags per pass, '
            f'candidates in {time.monotonic() - started:.0f} s')

    def _view(self, k, rng):
        """Bag and negative token versions of view k (fresh negatives from `rng`)."""
        c = self.cands[k]
        neg = Views.draw(c, rng, self.args.negatives_per_view)
        crops, tokens, channels = c['q'].shape
        q_all, s_all = c['q'].view(crops * tokens, channels), c['s'].view(crops * tokens)
        base = (np.arange(crops) * tokens)[:, None]

        def gather(idx):  # (..., crops) flat indices -> (..., crops, parts, channels), (..., crops, parts)
            # rows of the flattened (crops * tokens) arrays; centres are interior, so neighbours are inside the crop
            safe = np.where(idx >= 0, idx, tokens // 2)  # missing versions (zeroed below) read an interior token
            at = torch.from_numpy((safe[..., None] + self.offsets + base).reshape(-1))
            shape = (*idx.shape, len(self.offsets))
            q = q_all.index_select(0, at).view(*shape, channels).numpy()
            s = s_all.index_select(0, at).view(shape).numpy()
            q[idx < 0], s[idx < 0] = 0, 0
            return q, s

        return gather(c['bags']), gather(neg)

    def _shard(self, ks, seed):
        with ThreadPoolExecutor(self.args.threads) as pool:
            parts = list(pool.map(lambda k: self._view(k, np.random.default_rng([seed, int(k)])), ks))
        cat = lambda i, j: np.concatenate([p[i][j] for p in parts])
        return (cat(0, 0), cat(0, 1), cat(1, 0), cat(1, 1), np.concatenate([self.cands[k]['lines'] for k in ks]),
                np.concatenate([self.cands[k]['normal'] for k in ks]))

    def _device(self, shard, device):
        bag_q, bag_s, neg_q, neg_s, lines, normal = shard
        t = lambda a: torch.from_numpy(a).to(device)
        bag_s = t(bag_s)
        bags = Versions(t(bag_q), bag_s, self.args.single)
        return (bags, (bag_s[..., bags.centre] > 0).any(-1),
                dict(strength=t(self.strength[lines].astype(np.float32)), normal=t(normal)),
                Versions(t(neg_q), t(neg_s), self.args.single))

    def parts(self, epoch, device):
        """One pass in shards on `device`: (bags, bag_mask, target, negatives), as fold_probe.fit takes."""
        order = np.random.default_rng([self.args.seed, epoch]).permutation(len(self.files))
        shards = [order[i:i + self.args.shard_views] for i in range(0, len(order), self.args.shard_views)]
        with ThreadPoolExecutor(1) as ahead:
            pending = ahead.submit(self._shard, shards[0], [self.args.seed, epoch, 0])
            for n in range(len(shards)):
                shard = pending.result()
                if n + 1 < len(shards):
                    pending = ahead.submit(self._shard, shards[n + 1], [self.args.seed, epoch, n + 1])
                yield self._device(shard, device)

    def whole(self, device):
        """All views as one fixed sample (evaluation): dict(views, bags, mask, rows, normal, negatives)."""
        fixed = [self.args.seed, 2 ** 31]  # one fixed negative draw, apart from the training passes' draws
        bags, mask, target, negs = self._device(self._shard(np.arange(len(self.files)), fixed), device)
        return dict(views=len(self.files), bags=bags, mask=mask, strength=target['strength'], normal=target['normal'],
                    negatives=negs)


def evaluate_views(model, data, strength, args):
    """Test views (first available version per token): positive-bag miss rate (band maximum < 0.5), negative
    false-fold rate, and at the chosen token the median turn-strength and plane-normal errors (deg)."""
    model.eval()
    bags, negs = data['bags'], data['negatives']
    batches = lambda n, size: [torch.arange(i, min(i + size, n), device=bags.device) for i in range(0, n, size)]
    with torch.no_grad():
        out = torch.cat([model(bags.first(i)) for i in batches(len(bags), 4096)])
        neg = torch.cat([torch.sigmoid(model(negs.first(i))[:, 0]) for i in batches(len(negs), 65536)]).cpu().numpy()
        prob = torch.sigmoid(out[..., 0]).masked_fill(~data['mask'], -1)
        report = dict(views=data['views'], positive_bags=len(out), negative_cells=len(neg),
                      bag_miss_percent=float(100 * (prob.amax(1) < 0.5).float().mean()),
                      negative_false_fold_percent=float(100 * (neg >= 0.5).mean()))
        if args.plane:
            at, _ = chosen(out, dict(strength=strength, normal=data['normal']), data['mask'], args)
            o = out[torch.arange(len(out), device=out.device), at].cpu().double().numpy()
            cos = np.abs((unsym6(o[:, 2:8]) * unsym6(data['normal'].cpu().double().numpy())).sum(1))
            report.update(strength_error_deg_median=float(np.median(180 * np.abs(o[:, 1] - strength.cpu().numpy()))),
                          plane_normal_error_deg_median=float(np.median(np.degrees(np.arccos(np.clip(cos, 0, 1))))))
    return report


def train_and_report(args, store, d, planes, out, log):
    device = torch.device(args.device)
    attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
    from vc_reader.reader.zarr_group import open_group
    placement = open_group(args.volume, cache_dir=args.cache_dir).placement(str(attrs['level']))
    train = Stream(store, 'train', args, planes, d, placement, log, args.views)
    test = Stream(store, 'test', args, planes, d, placement, log)
    started = time.monotonic()
    channels = int(attrs['outputs']['tokens']['shape_zyxc'][3]) * len(train.offsets)
    model = fit(lambda epoch: train.parts(epoch, device), channels, device, args, log)
    log(f'training {time.monotonic() - started:.0f} s')
    report = evaluate(model, d, args, device)
    data = test.whole(device)
    report['test_rotated'] = evaluate_views(model, data, data['strength'], args)
    args.out = str(out)
    save(model, report, args, log)
    log(f"views {len(train.files)}: test_rotated " + json.dumps({k: round(v, 3) for k, v in report['test_rotated'].items()}))


def main(argv=None):
    p = parser(__doc__.split('\n\n')[0])
    p.add_argument('--store', required=True, help='token store directory (appended to by --generate)')
    p.add_argument('--generate', type=int, default=0, help='train views to add to the store')
    p.add_argument('--generate-test', type=int, default=0, help='test views to add to the store')
    p.add_argument('--views', type=int, default=0, help='train on the first this many written train views (0: all)')
    p.add_argument('--generate-only', action='store_true', help='only add views to the store, no training')
    p.add_argument('--min-free-gb', type=float, default=300, help='stop generating below this much free disk')
    p.add_argument('--max-store-gb', type=float, default=200, help='stop generating when the store holds this much')
    p.add_argument('--random-views', type=float, default=0.1,
                   help='share of train views placed at random in the planes\' bounding box (others at a vertex)')
    p.add_argument('--checkpoint', default='embedding',
                   help="the backbone checkpoint; 'embedding': the one the embedding was computed with")
    p.add_argument('--embed-devices', nargs='+', help='GPUs running the backbone (generation), one thread each')
    p.add_argument('--crop', type=int, default=256, help='crop side, voxels of the embedding level')
    p.add_argument('--margin', type=int, default=5, help='tokens left out at the crop faces')
    p.add_argument('--crops-per-view', type=int, default=2)
    p.add_argument('--shift', type=int, default=8, help='largest shift of a view\'s further crops, tokens per axis')
    p.add_argument('--negatives-per-view', type=int, default=1024, help='negatives drawn per view and pass')
    p.add_argument('--shard-views', type=int, default=1000, help='views per streamed training shard')
    p.add_argument('--single', type=float, default=0.35,
                   help='probability of one unblended version per token (the export: 35 %% of tokens)')
    p.add_argument('--read-threads', type=int, default=4, help='crop reader threads per GPU')
    args = p.parse_args(argv)
    torch.set_num_threads(min(args.threads, 8))
    log = lambda s: print(s, flush=True)
    d = extract(args, log, tokens=None if args.generate_only else 'test')
    store, out = Path(args.store), Path(args.out)
    settings = {k: getattr(args, k) for k in STORE_KEYS}
    if (store / 'meta.json').exists():
        if json.loads((store / 'meta.json').read_text()) != settings:
            raise SystemExit(f'{store}: generated with other settings ({store / "meta.json"})')
    else:
        (store / 'train').mkdir(parents=True)
        (store / 'test').mkdir()
        (store / 'meta.json').write_text(json.dumps(settings, indent=1))
    planes = load_planes(args.planes, args.test)
    if args.generate or args.generate_test:
        attrs = json.loads((Path(args.embedding) / '.zattrs').read_text())
        checkpoint = attrs['checkpoint'] if args.checkpoint == 'embedding' else args.checkpoint
        embedders = [Embedder(checkpoint, attrs, args.crop, gpu) for gpu in args.embed_devices]
        from vc_reader.reader.zarr_group import open_group
        placement = open_group(args.volume, cache_dir=args.cache_dir).placement(str(attrs['level']))
        views = Views(args, planes, d, placement, attrs['level'], embedders[0].loaded.patch_size[0])

        def add(n, split):
            taken = {int(f.stem) for f in store.glob('*/*.npz')}
            rng = np.random.default_rng([args.seed, len(taken)])
            seeds = [s for s in rng.integers(0, 2 ** 62, 2 * n).tolist() if s not in taken][:n]
            log(f'generating {n} {split} views on {args.embed_devices}')
            generate(args, views, embedders, [(s, split) for s in seeds], store, log)

        if args.generate_test:
            add(args.generate_test, 'test')
        if args.generate:
            add(args.generate, 'train')
    if args.generate_only:
        return
    train_and_report(args, store, d, planes,
                     out / f'views-{args.views or len(list((store / "train").glob("*.npz")))}', log)


if __name__ == '__main__':
    main()
