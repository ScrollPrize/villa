"""Fold probe on DINO tokens of randomly rotated and mirrored CT crops, kept in a re-usable token store.

Generation (``--generate`` train views, ``--generate-test`` test views, appended to ``--store``): per view a random
orientation from O(3) (uniform rotation, mirrored with probability 1/2) and ``--crops-per-view`` crops (``--crop``
voxels of the embedding's level) on the same rotated grid, the first at the view centre, the others shifted by random
whole tokens (up to ``--shift`` per axis), so their token grids coincide. Each crop: CT resampled trilinearly
(vc_reader ``read_affine``), normalized with the embedding's volume-wide statistics, through the frozen backbone (one
thread per GPU of --embed-devices), tokens quantized to int8 per vector exactly as the stored embedding (empty blocks
zero). A token position has one version per crop whose interior (``--margin`` tokens from its faces, as the export)
holds it; the versions differ in context and distance to the faces, and blending them reproduces the export's tile
blending.

Train views are centred at a random training vertex plus a uniform offset over the crop interior (half of them), or at
a random point of the planes' bounding box; test views likewise at test vertices. In the union of the crop interiors:

- positive bags: the vertices of the split (train: not a test fold and the whole band at least --test-margin from every
  test vertex; test: the test folds) whose plane token is held by some crop: the band's tokens (|offset| <= --band
  along the plane normal), each with its versions (missing ones scale 0);
- negatives: a sample (at most --negatives-per-crop) of the positions at least --negative-from tokens from every plane
  vertex (train: at least --test-margin from every test vertex; test: within it), uniform within the positions held
  by one crop and within those held by several, with the positives' share of several-version tokens (so blending
  says nothing about the class).

One ``.npz`` per view (``<store>/<split>/<seed>.npz``: axes, centre, shifts, line rows, band and negative token
versions and scales, negative positions) and ``meta.json`` (the generation settings, checked when appending).

Training (``fold_probe.fit``) uses every stored train view: per token and draw either one random available version
(probability --single) or a Dirichlet(1)-weighted blend of the available ones. The plane-normal target is rotated into
the crop frame (crop x, y, z; the stored embedding's frame is the volume's x, y, z). With --report-every the train views
are generated in chunks and the model retrained and reported after each (``<out>/views-<n>``). Reported: the test views
(``test_rotated``, first available version) and the stored embedding lines of ``fold_probe`` (``train`` / ``test``).
"""
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dinovol_2.eval.embed_volume import global_normalization, quantize
from dinovol_2.eval.napari_visualizer import _configure_backbone_for_spatial_shape, load_backbone_from_checkpoint
from dinovol_2.folds.fold_probe import chosen, evaluate, extract, fit, load_planes, parser, save, sym6, unsym6
from dinovol_2.winding.crossings import crop_grid, to_crop
from dinovol_2.winding.features import prefetched

STORE_KEYS = ('crop', 'margin', 'crops_per_view', 'shift', 'band', 'negative_from', 'test', 'test_margin',
              'negatives_per_crop', 'planes')


def random_orientation(rng):
    """Rows: crop x, y, z axes in level-0 XYZ; a uniform rotation, mirrored with probability 1/2."""
    from scipy.spatial.transform import Rotation
    axes = Rotation.random(random_state=rng).as_matrix()
    if rng.random() < 0.5:
        axes[0] *= -1
    return axes


class Views:
    """Rotated views (several aligned crops) with their bags and negatives (per crop flat token indices, -1: none)."""

    def __init__(self, args, planes, d, placement, level, patch):
        from scipy.spatial import cKDTree
        from vc_reader.reader.zarr_group import open_group
        self.array = open_group(args.volume, cache_dir=args.cache_dir).array(str(level))
        self.placement, self.scale = placement, float(placement[0][0])
        self.args, self.patch, self.size = args, patch, args.crop
        self.grid = self.size // patch
        keep = planes['data']
        self.xyz, self.normal = planes['xyz'][keep], planes['normal'][keep]
        test_line = planes['test'][keep]
        self.band = np.arange(-args.band, args.band + 1)
        at = self.band + d['t'].tolist().index(0)
        self.lines = dict(train=np.flatnonzero(~test_line & (d['to_test'][:, at] >= args.test_margin).all(1)),
                          test=np.flatnonzero(test_line))
        self.planes = cKDTree(planes['xyz'])
        self.test = cKDTree(planes['xyz'][planes['test']])
        self.lo, self.hi = planes['xyz'].min(0), planes['xyz'].max(0)
        self.token = self.scale * patch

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

    def load(self, job):
        seed, split = job
        args, g, m = self.args, self.grid, self.args.margin
        rng = np.random.default_rng(seed)
        own = self.lines[split]
        axes = random_orientation(rng)
        if split == 'test' or rng.random() < 0.5:
            reach = (g // 2 - m) * self.token
            centre = self.xyz[rng.choice(own)] + rng.uniform(-reach, reach, 3) @ axes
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
        token_of = lambda xyz: np.floor(to_crop(xyz, centre, axes, self.scale, self.size) / self.patch).astype(np.int64)
        # positives: vertices whose plane token is held by some crop; their band tokens' versions
        near = own[np.linalg.norm(self.xyz[own] - centre, axis=1) < self.token * (g + 2 * args.shift)]
        pts = self.xyz[near, None] + self.band[None, :, None] * self.token * self.normal[near, None]
        bags = self.held(token_of(pts.reshape(-1, 3)).reshape(len(near), len(self.band), 3), shifts, empties)
        keep = (bags[:, args.band] >= 0).any(-1)
        # negatives: uniform over the union of the interiors
        lo, hi = shifts.min(0) + m, shifts.max(0) + g - m
        pos = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
        versions = self.held(pos, shifts, empties)
        pos, versions = pos[(versions >= 0).any(1)], versions[(versions >= 0).any(1)]
        xyz = centre + self.scale * ((pos[:, ::-1] * self.patch + (self.patch - 1) / 2 - self.size // 2) @ axes)
        near_test = self.test.query(xyz)[0] < args.test_margin
        far = (self.planes.query(xyz)[0] >= args.negative_from * self.token) & (near_test == (split == 'test'))
        # as many multi-version negatives (blendable) as the positives' band tokens have, in share
        held_bags = (bags[keep] >= 0).sum(-1)
        share = (held_bags > 1).sum() / max((held_bags > 0).sum(), 1) if keep.any() else 0.5
        multi = (versions >= 0).sum(1) > 1
        pools = [np.flatnonzero(far & multi), np.flatnonzero(far & ~multi)]
        want = min(args.negatives_per_crop, len(pools[0]) + len(pools[1]))
        n_multi = min(len(pools[0]), int(round(share * want)))
        n_multi = max(n_multi, want - len(pools[1]))
        pick = np.concatenate([rng.choice(pools[0], n_multi, replace=False),
                               rng.choice(pools[1], want - n_multi, replace=False)]).astype(np.int64)
        return crops, empties, dict(axes=axes, centre=centre, shifts=shifts, lines=near[keep], bags=bags[keep],
                                    negatives=versions[pick], negative_xyz=xyz[pick].astype(np.float32))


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

    def gather(self, crops, empties, index):
        """Token versions at per-crop flat indices `index` (..., crops; -1: none): int8 (..., crops, channels) and
        scales (..., crops; 0 where none)."""
        qs, ss = [], []
        for k, (crop, empty) in enumerate(zip(crops, empties)):
            q, scale = self(crop, empty)
            at = torch.from_numpy(index[..., k]).to(self.device)
            ok = at >= 0
            qs.append(torch.where(ok[..., None], q[at.clamp_min(0)], 0))
            ss.append(torch.where(ok, scale[at.clamp_min(0)], 0))
        return torch.stack(qs, -2).cpu().numpy(), torch.stack(ss, -1).cpu().numpy()


def generate(args, views, embedders, jobs, store, log=print):
    """Embed the views of `jobs` ((seed, split)) on all GPUs (one thread each) and write one file per view."""
    import queue
    import threading
    out, done = queue.Queue(maxsize=4 * len(embedders)), object()

    def work(embedder, share):
        try:
            pool = ThreadPoolExecutor(args.read_threads)
            for [job], [(crops, empties, rec)] in prefetched(pool, views.load, iter(share), 1, 2 * args.read_threads):
                both = np.concatenate([rec['bags'].reshape(-1, len(crops)), rec['negatives']])
                q, s = embedder.gather(crops, empties, both)
                n = rec['bags'].shape[0] * rec['bags'].shape[1]
                rec['bag_q'] = q[:n].reshape(*rec['bags'].shape, q.shape[-1])
                rec['bag_s'] = s[:n].reshape(rec['bags'].shape)
                rec['neg_q'], rec['neg_s'] = q[n:], s[n:]
                del rec['bags'], rec['negatives']
                out.put((job, rec))
            out.put(done)
        except BaseException as error:
            out.put(error)

    for k, embedder in enumerate(embedders):
        threading.Thread(target=work, args=(embedder, jobs[k::len(embedders)]), daemon=True).start()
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
        part.replace(store / split / f'{seed}.npz')
        written += 1
        if written % 250 == 0:
            log(f'{written}/{len(jobs)} views, {written / (time.monotonic() - started):.2f} views/s')
            free = shutil.disk_usage(store).free / 2 ** 30
            if free < args.min_free_gb:
                log(f'stopping: {free:.0f} GB free on the store disk (--min-free-gb {args.min_free_gb})')
                return


class Versions:
    """Stored token versions on the training device: int8 (n, ..., crops, channels) and scales (n, ..., crops; 0 =
    none). take() blends per token: one random available version with probability `single`, else Dirichlet(1) weights
    over the available ones; first() takes the first available version."""

    def __init__(self, q, s, single):
        self.q, self.s, self.single = q, s, single
        self.channels, self.device = q.shape[-1], q.device

    def __len__(self):
        return len(self.q)

    def _blend(self, sel, w):
        q, s = self.q[sel], self.s[sel].float()
        w = w * (s > 0)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        return (q.float() * (w * s)[..., None]).sum(-2)

    def take(self, sel, generator=None):
        s = self.s[sel]
        w = -torch.log(torch.rand(s.shape, device=self.device, generator=generator).clamp_min(1e-12))  # Exp(1)
        one = torch.rand(s.shape[:-1], device=self.device, generator=generator) < self.single
        w_one = torch.zeros_like(w).scatter_(-1, (w * (s > 0)).argmax(-1, keepdim=True), 1.0)
        return self._blend(sel, torch.where(one[..., None], w_one, w))

    def first(self, sel):
        s = self.s[sel]
        w = torch.zeros(s.shape, device=self.device).scatter_(-1, (s > 0).float().argmax(-1, keepdim=True), 1.0)
        return self._blend(sel, w)


NPY_HEADER = re.compile(rb"'descr': '([^']+)', 'fortran_order': (True|False), 'shape': \(([^)]*)\)")


def read_npz(path, data=True):
    """{name: array} of an uncompressed npz (the store's views), wrapped straight from the file bytes by walking the
    zip's local headers (no zipfile, no CRC pass); with data=False only {name: shape}, reading just the headers."""
    import os
    import struct
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = os.read(fd, os.fstat(fd).st_size) if data else None
        get = (lambda off, n: raw[off:off + n]) if data else (lambda off, n: os.pread(fd, n, off))
        out, off = {}, 0
        while (head := get(off, 30))[:4] == b'PK\x03\x04':
            flag, method = struct.unpack_from('<HH', head, 6)
            name_len, extra_len = struct.unpack_from('<HH', head, 26)
            assert method == 0 and not flag & 8, path  # stored, sizes known
            name = get(off + 30, name_len).decode()[:-4]
            start = off + 30 + name_len + extra_len
            npy = get(start, 256)  # the .npy header (numpy's own parser, literal_eval, is the bottleneck)
            assert npy[:6] == b'\x93NUMPY', path
            size, at = (struct.unpack_from('<H', npy, 8)[0], 10) if npy[6] == 1 else (struct.unpack_from('<I', npy, 8)[0], 12)
            m = NPY_HEADER.search(npy[at:at + size])
            assert m and m[2] == b'False', path
            dtype, shape = np.dtype(m[1].decode()), tuple(int(v) for v in m[3].split(b',') if v.strip())
            count = int(np.prod(shape))
            out[name] = np.frombuffer(raw, dtype, count, start + at + size).reshape(shape) if data else shape
            off = start + at + size + count * dtype.itemsize
        return out
    finally:
        os.close(fd)


def load_store(store, split, ev, device, single, views=0, threads=8):
    """All views of a split (with `views` the first that many written): band token versions, their usable mask (any
    version), line rows, plane-normal target in the crop frame (bags, 6), negative token versions; on `device`.
    Each view is copied straight into its slice of the preallocated arrays (no host-side concatenation)."""
    files = sorted((store / split).glob('*.npz'), key=lambda f: f.stat().st_mtime)[:views or None]  # creation order
    with ThreadPoolExecutor(threads) as pool:
        shapes = list(pool.map(lambda f: read_npz(f, data=False), files))
    nb = np.array([sh['lines'][0] for sh in shapes])
    nn_ = np.array([sh['neg_q'][0] for sh in shapes])
    ob, on = np.concatenate([[0], np.cumsum(nb)]), np.concatenate([[0], np.cumsum(nn_)])
    first = shapes[0]
    bag_q = torch.empty((ob[-1], *first['bag_q'][1:]), dtype=torch.int8, device=device)
    bag_s = torch.empty((ob[-1], *first['bag_s'][1:]), dtype=torch.float16, device=device)
    neg_q = torch.empty((on[-1], *first['neg_q'][1:]), dtype=torch.int8, device=device)
    neg_s = torch.empty((on[-1], *first['neg_s'][1:]), dtype=torch.float16, device=device)
    rows = np.empty(ob[-1], np.int64)
    normal = np.empty((ob[-1], 6))

    def fill(k):
        r = read_npz(files[k])
        b, n = slice(ob[k], ob[k + 1]), slice(on[k], on[k + 1])
        if nb[k]:
            bag_q[b] = torch.from_numpy(r['bag_q'])
            bag_s[b] = torch.from_numpy(r['bag_s'])
            rows[b] = r['lines']
            normal[b] = sym6(ev[r['lines']] @ r['axes'].T)
        neg_q[n] = torch.from_numpy(r['neg_q'])
        neg_s[n] = torch.from_numpy(r['neg_s'])

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, range(len(files))))
    return dict(views=len(files), bags=Versions(bag_q, bag_s, single), mask=(bag_s > 0).any(-1), rows=rows,
                normal=torch.from_numpy(normal).float().to(device), negatives=Versions(neg_q, neg_s, single))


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
    ev, strength = planes['normal'][planes['data']], planes['strength'][planes['data']]
    train = load_store(store, 'train', ev, device, args.single, args.views)
    test = load_store(store, 'test', ev, device, args.single)
    log(f"store: {train['views']} train views ({len(train['bags'])} bags, {len(train['negatives'])} negatives), "
        f"{test['views']} test views ({len(test['bags'])} bags, {len(test['negatives'])} negatives)")
    target = dict(strength=torch.from_numpy(strength[train['rows']]).float().to(device), normal=train['normal'])
    model = fit(train['bags'], train['mask'], target if args.plane else {}, train['negatives'], args, log)
    report = evaluate(model, d, args, device)
    report['test_rotated'] = evaluate_views(model, test, torch.from_numpy(strength[test['rows']]).float().to(device),
                                            args)
    args.out = str(out)
    save(model, report, args, log)
    log(f"views {train['views']}: test_rotated " + json.dumps({k: round(v, 3) for k, v in report['test_rotated'].items()}))
    del train, test
    torch.cuda.empty_cache()


def main(argv=None):
    p = parser(__doc__.split('\n\n')[0])
    p.add_argument('--store', required=True, help='token store directory (appended to by --generate)')
    p.add_argument('--generate', type=int, default=0, help='train views to add to the store')
    p.add_argument('--generate-test', type=int, default=0, help='test views to add to the store')
    p.add_argument('--report-every', type=int, default=0, help='retrain and report after every this many new views')
    p.add_argument('--views', type=int, default=0, help='train on the first this many written train views (0: all)')
    p.add_argument('--generate-only', action='store_true', help='only add views to the store, no training')
    p.add_argument('--min-free-gb', type=float, default=300, help='stop generating below this much free disk')
    p.add_argument('--checkpoint', default='embedding',
                   help="the backbone checkpoint; 'embedding': the one the embedding was computed with")
    p.add_argument('--embed-devices', nargs='+', help='GPUs running the backbone (generation), one thread each')
    p.add_argument('--crop', type=int, default=256, help='crop side, voxels of the embedding level')
    p.add_argument('--margin', type=int, default=5, help='tokens left out at the crop faces')
    p.add_argument('--crops-per-view', type=int, default=2)
    p.add_argument('--shift', type=int, default=8, help='largest shift of a view\'s further crops, tokens per axis')
    p.add_argument('--negatives-per-crop', type=int, default=1024, help='negatives per view')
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
        step = args.report_every or args.generate
        for done in range(0, args.generate, step):
            add(min(step, args.generate - done), 'train')
            if args.report_every:
                train_and_report(args, store, d, planes, out / f'views-{len(list((store / "train").glob("*.npz")))}', log)
        if args.report_every:
            return
    if args.generate_only:
        return
    train_and_report(args, store, d, planes,
                     out / f'views-{args.views or len(list((store / "train").glob("*.npz")))}', log)


if __name__ == '__main__':
    main()
