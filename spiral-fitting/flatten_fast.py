#!/usr/bin/env python3
"""flatten_fast.py MESHES_DIR | CONCAT [OUT_FLAT]: flatten the full-scroll concat of a spiral export.

Given a meshes directory (the per-winding _spliced tifxyz of an export) it first builds render_ink's full
concat (concat/wLLL-HHH) if missing; given a concat tifxyz it uses that. OUT_FLAT defaults to CONCAT_flat.

The flatten map (source vertex -> output UV) is solved with the lasagna forward flattener (lasagna/fit.py, run
in-process) on decimated copies of the concat, because the solver's GPU state (~180 B per source cell) does not
fit one GPU for a full scroll at full resolution. The map is smooth, so it is solved coarse to fine on every
F-th row and column (--levels, default 8,4,2; each level starts from the previous level's map, bilinearly
upsampled; --steps-scale scales the stage step counts per level), then bilinearly upsampled to every source
vertex. The output is rasterised from the full-resolution concat (raster_invert.rasterize, GPU scanline), so
output geometry is never taken from a decimated mesh. A level of 1 solves at full resolution where it fits.

  * lasagna runs without --out-dir, so it computes no per-stage snapshots; the solved map is taken from the
    model in memory (map.pt is kept in the work dir and can be reused with --reuse-map).
  * --init profile (default): the first level starts from the measured step of every row and every column
    (median edge length over its valid edges, accumulated), so output length follows the surface where the
    export's row or column spacing drifts along the scroll; the solve does not remove such long-range scale
    drift by itself. aniso starts from one median row step and one median column step; grid is lasagna's own
    start (grid index x mean edge, one scale for rows and columns).

  * --config defaults to lasagna/configs/flatten_fast_nofilter_nosnap_reledge.json: the edge term scores each
    edge by its relative error (flatten_edge_step_error = relative) and the periodic UV renorm is off, so the
    long row intervals at tears do not dominate the solve on tall meshes. flatten_fast_nofilter_nosnap.json is
    the former default (absolute edge error, renorm every 500 steps).

  * tall meshes: with the default levels the solve cannot move the map far from its first-level start at long
    range (Adam moves every pyramid scale of the map by about lr output pixels per step), so where the surface's
    row lengths drift with z (whole-height scroll exports) rows keep the start's column spacing and the flat is
    distorted band by band. Coarser levels first, down to a grid of a few tens of rows (e.g. --levels
    128,64,32,16,8,4,2 for ~3000 rows, 32,16,8,4,2 for ~1000; each coarse grid is small, so they are cheap), let
    the long-range layout settle before the fine levels. With --handoff residual each level starts
    from its own --init start plus the previous level's correction to that level's start, instead of from the
    previous map itself: a coarse grid's edges are chords that shorten as it coarsens, and handing over the
    absolute map would carry that shortening (a few % at f=32 on a tightly wound scroll) into the flat for
    good. lasagna/configs/flatten_fast_nofilter_nosnap_reledge_stretchconf.json also weights each source edge and
    cell by its stretch confidence (lasagna stage arg flatten_stretch_confidence_power; a source edge s times its
    class median counts 1 / (1 + max(0, s-1)^4)), so torn strips can open or shear instead of spreading their
    distortion into the intact surface around them. For a whole-height export of ~3000 rows:
      --levels 128,64,32,16,8,4,2 --steps-scale 1,1,1,1,1,0.5,0.3 --handoff residual
      --config ../lasagna/configs/flatten_fast_nofilter_nosnap_reledge_stretchconf.json

  * --metric also reports the non-tear within10 share per 4000-voxel z band ('non_tear zLO-HI').

  * the concat's half_in / half_out channels (half_thickness.py), when it has them, are carried to the output:
    interpolated with the rasteriser's xyz weights over valid (!= -1) source values only, -1 where none.

  CUDA_VISIBLE_DEVICES=6 $PY flatten_fast.py MESHES_DIR [--metric]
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
DEFAULT_CONFIG = os.path.join(LASAGNA, 'configs', 'flatten_fast_nofilter_nosnap_reledge.json')
for p in (HERE, LASAGNA):
    if p not in sys.path:
        sys.path.insert(0, p)

import half_thickness  # noqa: E402
import render_ink as ri  # noqa: E402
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


def decimate_tifxyz(src, dst, f):
    os.makedirs(dst + '.tmp', exist_ok=True)
    for c in 'xyz':
        a = tifffile.imread(os.path.join(src, c + '.tif'))
        tifffile.imwrite(os.path.join(dst + '.tmp', c + '.tif'), np.ascontiguousarray(a[::f, ::f]),
                         compression='zlib')
    with open(os.path.join(src, 'meta.json')) as fh:
        meta = json.load(fh)
    meta['scale'] = [float(s) / f for s in meta['scale']]
    meta['uuid'] = str(uuidlib.uuid4())
    meta['source'] = f'every {f}th row/col of {os.path.basename(src)} (flatten_fast.py)'
    for k in ('area_vx2', 'area_cm2'):
        meta.pop(k, None)
    with open(os.path.join(dst + '.tmp', 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=4)
    os.rename(dst + '.tmp', dst)


def map_from_checkpoint(st):
    import model
    n = len([k for k in st if k.startswith('flatten_map_ms.')])
    levels = [st[f'flatten_map_ms.{i}'].float() for i in range(n)]
    flat = model.Model3D._integrate_pyramid_3d(levels, pyramid_d=False)
    return flat[:, 0].permute(1, 2, 0).contiguous()  # (H, W, 2) as Model3D.flatten_map


def upsample_map(uv_dec, valid_dec, f, H, W):
    """uv at full vertex (i, j) = bilinear uv_dec at (i/f, j/f); linear extrapolation past the last
    decimated row/col. ok marks vertices whose stencil uses only valid decimated vertices."""
    H2, W2 = uv_dec.shape[:2]
    hh, ww = (H2 - 1) * f + 1, (W2 - 1) * f + 1
    uv = torch.nn.functional.interpolate(uv_dec.permute(2, 0, 1)[None], size=(hh, ww), mode='bilinear', align_corners=True)[0]
    vd = valid_dec.float()[None, None]
    ok = torch.nn.functional.interpolate(vd, size=(hh, ww), mode='bilinear', align_corners=True)[0, 0] > 1 - 1e-4
    if H > hh:
        g = (uv[:, -1:] - uv[:, -1 - f:-f]) / f
        uv = torch.cat([uv] + [uv[:, -1:] + k * g for k in range(1, H - hh + 1)], 1)
        okr = ok[-1:] & ok[-1 - f:-f]
        ok = torch.cat([ok] + [okr] * (H - hh), 0)
    if W > ww:
        g = (uv[:, :, -1:] - uv[:, :, -1 - f:-f]) / f
        uv = torch.cat([uv] + [uv[:, :, -1:] + k * g for k in range(1, W - ww + 1)], 2)
        okc = ok[:, -1:] & ok[:, -1 - f:-f]
        ok = torch.cat([ok] + [okc] * (W - ww), 1)
    return uv.permute(1, 2, 0).contiguous(), ok


def map_stats(uv, xyz, valid, out_step, cols=8192):
    """Per valid cell: edge stretch |dxyz| / (|duv| * out_step) along both grid axes (1 = isometric)
    and the sign of the UV Jacobian (flipped = orientation against the majority)."""
    H, W = valid.shape
    rs, dets = [], []
    for c0 in range(0, W - 1, cols):
        c1 = min(W, c0 + cols + 1)
        u = uv[:, c0:c1].double()
        p = xyz[:, c0:c1].double()
        v = valid[:, c0:c1]
        cv = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]
        du_h = u[1:, :-1] - u[:-1, :-1]
        du_w = u[:-1, 1:] - u[:-1, :-1]
        dp_h = p[1:, :-1] - p[:-1, :-1]
        dp_w = p[:-1, 1:] - p[:-1, :-1]
        for dp, du in ((dp_h, du_h), (dp_w, du_w)):
            r = dp.norm(dim=-1) / (du.norm(dim=-1) * out_step).clamp_min(1e-12)
            rs.append(r[cv].float())
        dets.append((du_h[..., 0] * du_w[..., 1] - du_h[..., 1] * du_w[..., 0])[cv].float())
    r = torch.cat(rs)
    d = torch.cat(dets)
    sgn = 1.0 if (d > 0).sum() >= (d < 0).sum() else -1.0
    q = torch.quantile(r[torch.randperm(r.numel())[:10_000_000]], torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99]))
    return {'cells': int(d.numel()), 'flipped_cells': int((d * sgn <= 0).sum()),
            'stretch_p01_p05_p50_p95_p99': [round(float(x), 4) for x in q],
            'stretch_mean_abs_log': round(float(r.clamp_min(1e-6).log().abs().mean()), 5)}


def edge_medians(xyz, valid):
    """median row-edge and column-edge lengths over valid edges (subsampled)."""
    P = xyz
    v = valid
    er = (P[1:] - P[:-1]).norm(dim=-1)[v[1:] & v[:-1]]
    ec = (P[:, 1:] - P[:, :-1]).norm(dim=-1)[v[:, 1:] & v[:, :-1]]
    sub = lambda t: t[torch.randperm(t.numel())[:5_000_000]]  # noqa: E731
    return float(sub(er).median()), float(sub(ec).median())


def edge_profiles(xyz, valid):
    """median row-edge length per row interval (H-1,) and column-edge length per column interval (W-1,), float64;
    an interval without valid edges takes the median of the others."""
    def profile(e, ok, dim):
        e = e.double()
        e[~ok] = float('nan')
        m = e.nanmedian(dim=dim).values
        return torch.where(m.isnan(), m.nanmedian(), m)
    rows = profile((xyz[1:] - xyz[:-1]).norm(dim=-1), valid[1:] & valid[:-1], 1)
    cols = profile((xyz[:, 1:] - xyz[:, :-1]).norm(dim=-1), valid[:, 1:] & valid[:, :-1], 0)
    return rows, cols


def init_map(xyz, valid, out_step, profile=True):
    """(H, W, 2) initial UV (output pixels, y = row direction). profile: each row and column interval gets its own
    median edge length (--init profile); otherwise one median row step and one median column step (aniso)."""
    H, W = valid.shape
    sh, sw = edge_medians(xyz, valid)
    info = {'row_step': sh, 'col_step': sw}
    if profile:
        rs, cs = edge_profiles(xyz, valid)
        zero = torch.zeros(1, dtype=torch.float64)
        y, x = torch.cat([zero, rs.cumsum(0).cpu()]), torch.cat([zero, cs.cumsum(0).cpu()])
        q = torch.tensor([0.01, 0.5, 0.99], dtype=torch.float64)
        info.update(row_step_p01_p50_p99=[round(float(t), 3) for t in torch.quantile(rs.cpu(), q)],
                    col_step_p01_p50_p99=[round(float(t), 3) for t in torch.quantile(cs.cpu(), q)])
    else:
        y, x = torch.arange(H, dtype=torch.float64) * sh, torch.arange(W, dtype=torch.float64) * sw
    return torch.stack([y[:, None].expand(H, W), x[None, :].expand(H, W)], -1).float() / out_step, info


def level_handoff(uv_prev, valid_prev, start_prev, start, r):
    """--handoff residual: start of a level = its own start map + the previous level's correction to its start
    (uv_prev - start_prev), bilinearly upsampled by r. The start maps are built from each level's decimated grid,
    whose edges are chords of the surface and shorten as the grid coarsens; the correction carries the
    long-range layout a coarse level found without carrying that level's chord shortening into the finer ones."""
    H, W = start.shape[:2]
    d, _ = upsample_map(uv_prev - start_prev, valid_prev, r, H, W)
    return start + d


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
    # every level has new tensor shapes; start torch.compile afresh so the compiled flatten kernels do not hit
    # dynamo's recompile limit (which falls back to slower, larger eager code) after a few levels
    torch._dynamo.reset()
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
    uv = map_from_checkpoint(st)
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


def build_concat(meshes_dir):
    """render_ink's full concat of an export's _spliced winding meshes (built if missing); returns its path."""
    meshes_dir = os.path.abspath(meshes_dir)
    meshes = sorted((ri.winding_idx(n), n) for n in os.listdir(meshes_dir)
                    if '_spliced' in n and ri.winding_idx(n) is not None
                    and ri.is_tifxyz(os.path.join(meshes_dir, n)))
    if not meshes:
        raise SystemExit(f'{meshes_dir} is neither a tifxyz nor a dir of _spliced tifxyz meshes')
    concat_dir = os.path.join(meshes_dir, 'concat')
    concat = os.path.join(concat_dir, f'w{meshes[0][0]:03d}-{meshes[-1][0]:03d}')
    if not ri.is_tifxyz(concat):
        os.makedirs(concat_dir, exist_ok=True)
        with timed('build_concat'):
            step_size, voxel_size_um = ri.read_step_and_voxel(os.path.join(meshes_dir, meshes[0][1], 'meta.json'))
            ri.build_full_concat(meshes_dir, meshes, concat_dir, step_size, voxel_size_um)
    return concat


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('concat', help='concat tifxyz, or an export meshes dir (its concat is built if missing)')
    ap.add_argument('out', nargs='?', default=None, help='default CONCAT_flat')
    ap.add_argument('--levels', default='8,4,2', help='comma list of decimation factors, coarse to fine')
    ap.add_argument('--steps-scale', default='1,0.5,0.3', help='comma list (one per level) scaling the stage steps')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--configs', default=None, help='comma list of per-level configs (overrides --config)')
    ap.add_argument('--init', choices=('grid', 'aniso', 'profile'), default='profile')
    ap.add_argument('--handoff', choices=('absolute', 'residual'), default='absolute',
                    help='how a level starts from the previous one: absolute = the upsampled previous map; residual = '
                         'this level\'s own --init start plus the upsampled (previous map - previous start)')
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
    if not ri.is_tifxyz(a.concat):
        a.concat = build_concat(a.concat)
    a.out = a.out or a.concat.rstrip('/') + '_flat'
    if os.path.exists(a.out) and not a.no_write:
        raise SystemExit(f'{a.out} exists; remove it to rebuild')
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
           'init': a.init, 'handoff': a.handoff, 'level_info': []}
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
        uv_prev = valid_prev = f_prev = start_prev = None
        for li, (f, sc, cfg) in enumerate(zip(levels, scales, cfgs)):
            dec = os.path.join(work, f'dec{f}')
            with timed(f'decimate_f{f}'):
                if f == 1:
                    dec = a.concat
                elif not os.path.exists(dec):
                    decimate_tifxyz(a.concat, dec, f)
            hf, wf = (H + f - 1) // f, (W + f - 1) // f
            init = start = None
            with timed(f'init_f{f}'):
                if a.init != 'grid' and (uv_prev is None or a.handoff == 'residual'):
                    start, iinfo = init_map(xyz[::f, ::f].contiguous(), valid[::f, ::f].contiguous(), out_step,
                                            a.init == 'profile')
                    rec.setdefault('init_info', iinfo)
                if uv_prev is None:
                    init = start
                elif start is not None:
                    init = level_handoff(uv_prev, valid_prev, start_prev, start, f_prev // f)
                else:
                    init, _ = upsample_map(uv_prev, valid_prev, f_prev // f, hf, wf)
            with timed(f'solve_f{f}'):
                uv_prev, valid_prev, info = solve_level(dec, cfg, a.device, init, sc,
                                                        os.path.join(work, f'cfg_f{f}.json'))
            info['factor'] = f
            rec['level_info'].append(info)
            f_prev, start_prev = f, start
            log(f'level f={f}: {info}')
        torch.save({'uv': uv_prev, 'valid': valid_prev, 'factor': f_prev}, os.path.join(work, 'map.pt'))

    with timed('upsample'):
        uv, ok = upsample_map(uv_prev, valid_prev, f_prev, H, W) if f_prev > 1 else (uv_prev, valid_prev)
        used = valid & ok
        cell = used[:-1, :-1] & used[1:, :-1] & used[:-1, 1:] & used[1:, 1:]
    with timed('map_stats'):
        rec['map_stats'] = map_stats(uv, xyz, used, out_step)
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
                                                    dev=a.device, groups={'tear': tc, 'non_tear': ~tc},
                                                    band_groups=('non_tear',))
            log(flat_metric.fmt(rec['metric'], ['all', 'tear', 'non_tear']))
            log('non_tear within10 by z band: ' + ', '.join(
                f'{k.split()[1]} {v["within10"]}' for k, v in sorted(rec['metric'].items())
                if k.startswith('non_tear ')))
    rec['times_s'] = TIMES
    rec['total_s'] = round(time.time() - T0, 1)
    rec['peak_gpu_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    js = (a.out if not a.no_write else a.out + '.work') + ('/flatten_fast.json' if not a.no_write else '/flatten_fast.json')
    with open(js, 'w') as fh:
        json.dump(rec, fh, indent=1)
    log(f'done: {js} total {rec["total_s"]} s, peak GPU (this process) {rec["peak_gpu_gib"]} GiB')


if __name__ == '__main__':
    main()
