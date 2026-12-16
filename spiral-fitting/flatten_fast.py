#!/usr/bin/env python3
"""flatten_fast.py CONCAT OUT_FLAT: flatten_coarse.py's method without its dead weight, plus options.

Same solver (lasagna/fit.py forward flattener, run in-process) on a decimated copy of the concat, same bilinear
upsampling of the map to every source vertex (flatten_coarse.upsample_map), same output lattice. Differences:

  * lasagna runs without --out-dir, so it never computes its per-stage snapshot states or model_final.pt
    (each is a full CPU cKDTree inversion of the map plus a 34 GB torch.save: ~50 min each, 4 per run on the
    full scroll, and none is used: flatten_coarse re-inverts on the full-resolution concat anyway). The solved
    map is taken from the model in memory (map.pt, ~8 B per solver vertex, is kept next to the output).
  * the final inversion is raster_invert.rasterize (GPU scanline, minutes) instead of lasagna's CPU cKDTree
    inversion (3 h on the full scroll).
  * --levels F1,F2,..: coarse-to-fine; each level is solved on every F-th row/col with the previous level's map
    (bilinearly upsampled) as initial map; --steps-scale per level scales the stage step counts.
  * --init grid (lasagna's: grid index x measured mean edge, one scale for rows and columns) | aniso (separate
    median row and column steps): initial map of the first level.
  * the concat's half_in / half_out channels (half_thickness.py), when it has them, are carried to the output:
    interpolated with the rasteriser's xyz weights over valid (!= -1) source values only, -1 where none.

  CUDA_VISIBLE_DEVICES=6 $PY flatten_fast.py CONCAT OUT_FLAT [--levels 2] [--config CFG] [--init grid]
"""
import nohuge  # noqa: F401
import argparse
import json
import math
import os
import sys
import time
import uuid as uuidlib

import numpy as np
import tifffile
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LASAGNA = os.path.normpath(os.path.join(HERE, '..', 'lasagna'))
for p in (HERE, LASAGNA):
    if p not in sys.path:
        sys.path.insert(0, p)

import flatten_coarse as fc  # noqa: E402  (decimate_tifxyz, map_from_checkpoint, upsample_map, map_stats)
import half_thickness  # noqa: E402
import raster_invert as rv  # noqa: E402

T0 = time.time()
TIMES = {}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time() - T0:7.0f}s] {msg}', flush=True)


class timed:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()

    def __exit__(self, *a):
        TIMES[self.name] = TIMES.get(self.name, 0) + round(time.time() - self.t, 1)
        log(f'{self.name}: {time.time() - self.t:.1f} s')


def edge_medians(xyz, valid):
    """median row-edge and column-edge lengths over valid edges (subsampled)."""
    P = xyz
    v = valid
    er = (P[1:] - P[:-1]).norm(dim=-1)[v[1:] & v[:-1]]
    ec = (P[:, 1:] - P[:, :-1]).norm(dim=-1)[v[:, 1:] & v[:, :-1]]
    sub = lambda t: t[torch.randperm(t.numel())[:5_000_000]]  # noqa: E731
    return float(sub(er).median()), float(sub(ec).median())


def init_map(xyz, valid, out_step):
    """(H, W, 2) initial UV (output pixels, y = row direction) for --init aniso: separate row and column steps."""
    H, W = valid.shape
    sh, sw = edge_medians(xyz, valid)
    yy = torch.arange(H, dtype=torch.float64)[:, None].expand(H, W) * sh
    xx = torch.arange(W, dtype=torch.float64)[None, :].expand(H, W) * sw
    return torch.stack([yy, xx], -1).float() / out_step, {'row_step': sh, 'col_step': sw}


def solve_level(dec_path, cfg_path, device, init_uv=None, steps_scale=1.0, out_cfg=None):
    """Run lasagna fit.main in-process (no --out-dir); returns (uv (h,w,2) CPU, valid (h,w) CPU, info)."""
    import fit
    import optimizer
    import model as lmodel
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    if steps_scale != 1.0:
        for s in cfg['stages']:
            s['steps'] = max(1, int(round(s['steps'] * steps_scale)))
    overlay = {'external_surfaces': [{'path': os.path.abspath(dec_path)}]}
    tmp_cfg = out_cfg
    with open(tmp_cfg, 'w') as fh:
        json.dump({**cfg, **overlay}, fh, indent=1)
    captured = {}
    orig = optimizer.optimize

    def wrapped(*a, **kw):
        mdl = kw['model']
        captured['model'] = mdl
        if init_uv is not None:
            with torch.no_grad():
                u = init_uv.to(mdl.flatten_source_xyz.device, torch.float32)
                h, w = u.shape[:2]
                flat = u.permute(2, 0, 1).unsqueeze(1).contiguous()
                new = lmodel.Model3D._construct_pyramid_from_flat_3d(flat, len(mdl.flatten_map_ms), pyramid_d=False)
                for dst, src in zip(mdl.flatten_map_ms, new, strict=True):
                    dst.copy_(src)
                mdl.flatten_initial_avg_offset = lmodel.Model3D._flatten_avg_offset(
                    u, mdl.flatten_avg_offset_mask).detach()
        t = time.time()
        r = orig(*a, **kw)
        captured['optimize_s'] = time.time() - t
        return r

    optimizer.optimize = wrapped
    cwd = os.getcwd()
    try:
        os.chdir(LASAGNA)
        fit.main([tmp_cfg, '--device', device])
    finally:
        os.chdir(cwd)
        optimizer.optimize = orig
    mdl = captured['model']
    st = {f'flatten_map_ms.{i}': p.detach().cpu() for i, p in enumerate(mdl.flatten_map_ms)}
    uv = fc.map_from_checkpoint(st)
    valid = mdl.flatten_source_valid.detach().cpu().bool()
    info = {'optimize_s': round(captured['optimize_s'], 1), 'shape': list(valid.shape),
            'steps': [s['steps'] for s in cfg['stages']],
            'measured_source_step': float(mdl.flatten_measured_source_step)}
    del captured, mdl
    torch.cuda.empty_cache()
    return uv, valid, info


def load_channels(concat, shape):
    """The concat's half-thickness channels as one (H, W, C) float32 tensor, NaN where invalid, and their names;
    (None, []) without them."""
    names = [n for n in half_thickness.CHANNELS if os.path.exists(os.path.join(concat, f'{n}.tif'))]
    if not names:
        return None, []
    ch = np.empty(tuple(shape) + (len(names),), np.float32)
    for i, n in enumerate(names):
        a = tifffile.imread(os.path.join(concat, f'{n}.tif'), maxworkers=8)
        if a.shape != tuple(shape):
            raise SystemExit(f'{n}.tif {a.shape} does not match the concat grid {tuple(shape)}')
        a[a == half_thickness.INVALID] = np.nan
        ch[..., i] = a
        del a
    return torch.from_numpy(ch), names


def write_channels(path, channels, names, mask):
    """<name>.tif (BigTIFF float32) for each rasterised channel, -1 (half_thickness.INVALID) where invalid."""
    for i, n in enumerate(names):
        a = np.ascontiguousarray(channels[..., i])
        a[~(mask & np.isfinite(a))] = half_thickness.INVALID
        tifffile.imwrite(os.path.join(path, f'{n}.tif'), a, bigtiff=True)


def write_tifxyz(path, xyz, mask, meta_extra, channels=None, names=()):
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    os.makedirs(path + '.tmp', exist_ok=True)
    sub = xyz[r0:r1, c0:c1]
    for i, a in enumerate('xyz'):
        tifffile.imwrite(os.path.join(path + '.tmp', f'{a}.tif'), np.ascontiguousarray(sub[..., i]), bigtiff=True)
    v = mask[r0:r1, c0:c1]
    if channels is not None:
        write_channels(path + '.tmp', channels[r0:r1, c0:c1], names, v)
    pts = sub[v]
    meta = {'uuid': str(uuidlib.uuid4()), 'name': os.path.basename(path), 'type': 'seg', 'format': 'tifxyz',
            'scale': [1.0 / meta_extra['output_step']] * 2,
            'bbox': [pts.min(0).tolist(), pts.max(0).tolist()], 'flatten_fast': meta_extra}
    with open(os.path.join(path + '.tmp', 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    os.rename(path + '.tmp', path)
    return [int(mask.shape[0]), int(mask.shape[1])], [int(r1 - r0), int(c1 - c0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('concat')
    ap.add_argument('out')
    ap.add_argument('--levels', default='2', help='comma list of decimation factors, coarse to fine')
    ap.add_argument('--steps-scale', default='1', help='comma list (one per level) scaling the stage steps')
    ap.add_argument('--config', default=os.path.join(LASAGNA, 'configs', 'flatten_fast_nofilter_nosnap.json'))
    ap.add_argument('--configs', default=None, help='comma list of per-level configs (overrides --config)')
    ap.add_argument('--init', choices=('grid', 'aniso'), default='grid')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--work', default=None, help='scratch dir for decimated copies (default OUT.work)')
    ap.add_argument('--stretch-vox', type=float, default=40.0,
                    help='--metric reports cells next to a source row interval longer than this (scan voxels; '
                         'nominal step 20) as a separate group')
    ap.add_argument('--no-write', action='store_true')
    ap.add_argument('--metric', action='store_true', help='run flat_metric on the result')
    ap.add_argument('--reuse-map', default=None, help='skip the solve: map.pt of an earlier run')
    a = ap.parse_args()
    torch.set_num_threads(32)
    from tifxyz_io import load_tifxyz
    import model as lmodel

    levels = [int(x) for x in a.levels.split(',')]
    scales = [float(x) for x in a.steps_scale.split(',')]
    if len(scales) == 1:
        scales = scales * len(levels)
    cfgs = a.configs.split(',') if a.configs else [a.config] * len(levels)
    work = a.work or a.out + '.work'
    os.makedirs(work, exist_ok=True)
    rec = {'concat': os.path.abspath(a.concat), 'levels': levels, 'steps_scale': scales, 'configs': cfgs,
           'init': a.init, 'level_info': []}
    with timed('load_concat'):
        xyz, valid, meta = load_tifxyz(a.concat, device='cpu')
    H, W = valid.shape
    out_step = 20.0
    with timed('load_channels'):
        channels, channel_names = load_channels(a.concat, (H, W))
    rec['channels'] = channel_names

    if a.reuse_map:
        m = torch.load(a.reuse_map)
        uv_prev, valid_prev, f_prev = m['uv'], m['valid'], m['factor']
        rec['reused_map'] = a.reuse_map
    else:
        uv_prev = valid_prev = f_prev = None
        for li, (f, sc, cfg) in enumerate(zip(levels, scales, cfgs)):
            dec = os.path.join(work, f'dec{f}')
            with timed(f'decimate_f{f}'):
                if f == 1:
                    dec = a.concat
                elif not os.path.exists(dec):
                    fc.decimate_tifxyz(a.concat, dec, f)
            hf, wf = (H + f - 1) // f, (W + f - 1) // f
            init = None
            with timed(f'init_f{f}'):
                if uv_prev is not None:
                    r = f_prev // f
                    init, _ = fc.upsample_map(uv_prev, valid_prev, r, hf, wf)
                elif a.init != 'grid':
                    init, iinfo = init_map(xyz[::f, ::f].contiguous(), valid[::f, ::f].contiguous(), out_step)
                    rec['init_info'] = iinfo
            with timed(f'solve_f{f}'):
                uv_prev, valid_prev, info = solve_level(dec, cfg, a.device, init, sc,
                                                        os.path.join(work, f'cfg_f{f}.json'))
            info['factor'] = f
            rec['level_info'].append(info)
            f_prev = f
            log(f'level f={f}: {info}')
        torch.save({'uv': uv_prev, 'valid': valid_prev, 'factor': f_prev}, os.path.join(work, 'map.pt'))

    with timed('upsample'):
        uv, ok = fc.upsample_map(uv_prev, valid_prev, f_prev, H, W) if f_prev > 1 else (uv_prev, valid_prev)
        used = valid & ok
        cell = used[:-1, :-1] & used[1:, :-1] & used[:-1, 1:] & used[1:, 1:]
    with timed('map_stats'):
        rec['map_stats'] = fc.map_stats(uv, xyz, used, out_step)
        log(f'map stats {rec["map_stats"]}')
    with timed('measured_step'):
        ms = float(lmodel.Model3D._measured_flatten_target_step(xyz, used, fallback=20.0, cell_valid=cell))
        min_shape = lmodel.Model3D._flatten_output_shape_for_source(H, W, source_step=ms, output_step=out_step)
    with timed('rasterize'):
        r = rv.rasterize(uv, xyz, cell, min_shape, margin=0.0, device=a.device, want_src=True, channels=channels)
    del channels
    rec['output_pixels'] = int(r['mask'].sum())
    rec['times_s'] = TIMES
    rec['output_step'] = out_step
    if not a.no_write:
        with timed('write'):
            rec['shape_before_after_trim'] = write_tifxyz(a.out, r['xyz'], r['mask'], rec,
                                                          r['channels'], channel_names)
    if a.metric:
        import flat_metric
        with timed('metric'):
            m = r['mask']
            rows = np.flatnonzero(m.any(1)); cols = np.flatnonzero(m.any(0))
            sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            sub = r['xyz'][sl]
            # tear groups: flat cells with a corner pixel inside a source cell bounded by a long row interval
            ys, xs = np.nonzero(m[sl])
            src = r['src'][sl]
            rr_ = np.clip(np.floor(src[ys, xs, 0]).astype(np.int64), 0, H - 2)
            cc_ = np.clip(np.floor(src[ys, xs, 1]).astype(np.int64), 0, W - 2)
            lr = flat_metric.long_rows(xyz, a.stretch_vox, device=a.device).numpy()
            tp = np.zeros(sub.shape[:2], bool)
            tp[ys, xs] = lr[rr_, cc_] | lr[rr_, cc_ + 1]
            tc = tp[:-1, :-1] | tp[1:, :-1] | tp[:-1, 1:] | tp[1:, 1:]
            del ys, xs, rr_, cc_, tp
            rec['metric'] = flat_metric.grid_metric(sub[..., 0], sub[..., 1], sub[..., 2], out_step,
                                                    dev=a.device, groups={'tear': tc, 'non_tear': ~tc})
            log(flat_metric.fmt(rec['metric'], ['all', 'tear', 'non_tear']))
    rec['times_s'] = TIMES
    rec['total_s'] = round(time.time() - T0, 1)
    rec['peak_gpu_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    js = (a.out if not a.no_write else a.out + '.work') + ('/flatten_fast.json' if not a.no_write else '/flatten_fast.json')
    with open(js, 'w') as fh:
        json.dump(rec, fh, indent=1)
    log(f'done: {js} total {rec["total_s"]} s, peak GPU (this process) {rec["peak_gpu_gib"]} GiB')


if __name__ == '__main__':
    main()
