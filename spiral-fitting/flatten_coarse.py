#!/usr/bin/env python3
"""flatten_coarse.py MESHES_DIR: render_ink's full-scroll concat + Lasagna forward flatten, with the
flatten map solved on a decimated copy of the concat and the output sampled from the full one.

Why: the forward flattener keeps ~180 B of GPU state per source cell (bottom window, 352 M cells:
62 GiB peak), so the full PHercParis4 concat (2764 x 245490 = 679 M cells) does not fit an 80 GB
A100. The flatten *map* (source vertex -> output UV, in output pixels) is smooth, so it is solved on
every FACTOR-th row and column (FACTOR^2 fewer cells), then bilinearly upsampled to every source vertex
and inverted against the full-resolution xyz with Lasagna's own export (Model3D's forward inversion,
fit._export_flatten_result). Output geometry is therefore sampled from the full-resolution mesh;
decimating the xyz itself instead would move vertices by p50 1.7 / p90 6.3 / p99 19 voxels.

Steps (each reuses its output if present, so a rerun resumes):
  1. MESHES_DIR/concat/wLLL-HHH            render_ink.build_full_concat (as render_ink.py)
  2. .../wLLL-HHH_dec{F}                   every F-th row/col of it, meta scale / F
  3. .../wLLL-HHH_dec{F}_lasagna/          lasagna/fit.py CONFIG overlay --out-dir (model_final.pt kept)
  4. .../wLLL-HHH_flat                     upsampled map inverted on the full concat; id set and trimmed
                                           to its valid bbox as render_ink does; flatten_coarse.json
                                           records the method and map-quality statistics.
A full-res vertex gets a map value only where every decimated vertex its interpolation uses is
valid; the others (a rim of < FACTOR cells along holes and edges) are left out of the flatten.

--reference-checkpoint: a Lasagna flatten checkpoint solved directly on the same full concat; its map
statistics are reported next to the coarse map's (validation).

Run from spiral-fitting/ with env.sh sourced (PYTHONPATH=spiral-fitting).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid as uuidlib

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

import render_ink as ri

HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
    meta['source'] = f'every {f}th row/col of {os.path.basename(src)} (flatten_coarse.py)'
    for k in ('area_vx2', 'area_cm2'):
        meta.pop(k, None)
    with open(os.path.join(dst + '.tmp', 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=4)
    os.rename(dst + '.tmp', dst)


def run_lasagna(dec, scratch, l_dir, l_cfg, device):
    overlay = dec + '_lasagna_overlay.json'
    with open(overlay, 'w') as fh:
        json.dump({'external_surfaces': [{'path': os.path.abspath(dec)}]}, fh, indent=2)
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    env = os.environ.copy()
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    subprocess.run([sys.executable, os.path.join(l_dir, 'fit.py'), l_cfg, overlay, '--out-dir', scratch,
                    '--device', device], check=True, cwd=l_dir, env=env)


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
    uv = F.interpolate(uv_dec.permute(2, 0, 1)[None], size=(hh, ww), mode='bilinear', align_corners=True)[0]
    vd = valid_dec.float()[None, None]
    ok = F.interpolate(vd, size=(hh, ww), mode='bilinear', align_corners=True)[0, 0] > 1 - 1e-4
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


def trim_tifxyz_bigtiff(path):
    """render_ink.trim_tifxyz_to_valid (crop x/y/z to the valid-cell bbox, recompute meta bbox) for
    channels over 4 GB: render_ink writes through PIL, which cannot write BigTIFF and truncates the
    file it fails on. Writes each channel to a temp file, then renames it into place."""
    axes = {a: tifffile.imread(os.path.join(path, f'{a}.tif')) for a in 'xyz'}
    valid = axes['x'] != -1
    if not valid.any():
        return None
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    h, w = valid.shape
    for a in 'xyz':
        tmp = os.path.join(path, f'{a}.tif.tmp')
        tifffile.imwrite(tmp, np.ascontiguousarray(axes[a][r0:r1, c0:c1]), bigtiff=True)
        os.replace(tmp, os.path.join(path, f'{a}.tif'))
    with open(os.path.join(path, 'meta.json')) as fh:
        meta = json.load(fh)
    xyz = np.stack([axes[a][r0:r1, c0:c1] for a in 'xyz'], axis=-1)[valid[r0:r1, c0:c1]]
    meta['bbox'] = [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()]
    with open(os.path.join(path, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=4)
    return (h, w), (int(r1 - r0), int(c1 - c0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('meshes_dir')
    ap.add_argument('--factor', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--lasagna-config', default=os.path.join(HERE, '..', 'lasagna', 'configs', 'flatten_fast_nofilter_nosnap.json'))
    ap.add_argument('--reference-checkpoint', default=None)
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--flat-suffix', default='', help='write wLLL-HHH_flat<SUFFIX> (validation next to a direct flatten)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    f = a.factor
    meshes_dir = os.path.abspath(a.meshes_dir)
    meshes = sorted((ri.winding_idx(n), n) for n in os.listdir(meshes_dir)
                    if '_spliced' in n and ri.winding_idx(n) is not None
                    and ri.is_tifxyz(os.path.join(meshes_dir, n)))
    if not meshes:
        raise SystemExit(f'no _spliced tifxyz meshes in {meshes_dir}')
    concat_dir = os.path.join(meshes_dir, 'concat')
    os.makedirs(concat_dir, exist_ok=True)
    name = f'w{meshes[0][0]:03d}-{meshes[-1][0]:03d}'
    concat = os.path.join(concat_dir, name)
    dec = f'{concat}_dec{f}'
    scratch = dec + '_lasagna'
    flat = concat + '_flat' + a.flat_suffix
    l_dir = ri.default_lasagna_dir()
    sys.path.insert(0, l_dir)
    l_cfg = os.path.abspath(a.lasagna_config)
    if os.path.exists(flat):
        raise SystemExit(f'{flat} exists; remove it to rebuild')

    if not ri.is_tifxyz(concat):
        t = time.time()
        step_size, voxel_size_um = ri.read_step_and_voxel(os.path.join(meshes_dir, meshes[0][1], 'meta.json'))
        ri.build_full_concat(meshes_dir, meshes, concat_dir, step_size, voxel_size_um)
        log(f'concat {concat}: {len(meshes)} windings ({time.time() - t:.0f} s)')
    if not ri.is_tifxyz(dec):
        t = time.time()
        decimate_tifxyz(concat, dec, f)
        log(f'decimated {dec} ({time.time() - t:.0f} s)')
    final = os.path.join(scratch, 'model_final.pt')
    if not os.path.exists(final):
        t = time.time()
        log(f'flattening {dec} with {l_cfg} on {a.device}')
        run_lasagna(dec, scratch, l_dir, l_cfg, a.device)
        log(f'flattened ({time.time() - t:.0f} s)')

    import fit
    import model
    from tifxyz_io import load_tifxyz

    t = time.time()
    st = torch.load(final, map_location='cpu', mmap=True, weights_only=False)
    uv_dec = map_from_checkpoint(st)
    valid_dec = st['flatten_source_valid'].bool()
    fit_config = dict(st['_fit_config_'])
    out_step = float(st['_model_params_']['flatten_output_step'])
    xyz, valid, meta = load_tifxyz(concat, device='cpu')
    H, W = valid.shape
    if tuple(valid_dec.shape) != ((H + f - 1) // f, (W + f - 1) // f):
        raise SystemExit(f'decimated map {tuple(valid_dec.shape)} does not match concat {H}x{W} / {f}')
    uv, ok = upsample_map(uv_dec, valid_dec, f, H, W)
    del st, uv_dec
    used = valid & ok
    log(f'map upsampled to {H}x{W}: {int(used.sum())}/{int(valid.sum())} valid vertices kept '
        f'({time.time() - t:.0f} s)')

    report = {'method': f'flatten map solved on every {f}th row/col ({os.path.basename(dec)}), bilinearly '
                        f'upsampled, inverted on the full-resolution concat {os.path.basename(concat)}',
              'factor': f, 'lasagna_config': l_cfg, 'decimated_checkpoint': final,
              'output_step': out_step, 'concat_shape': [H, W], 'valid_vertices': int(valid.sum()),
              'mapped_vertices': int(used.sum())}
    t = time.time()
    report['coarse_map'] = map_stats(uv, xyz, used, out_step)
    log(f'coarse map stats {report["coarse_map"]} ({time.time() - t:.0f} s)')
    if a.reference_checkpoint:
        rst = torch.load(a.reference_checkpoint, map_location='cpu', mmap=True, weights_only=False)
        ruv = map_from_checkpoint(rst)
        rvalid = rst['flatten_source_valid'].bool()
        if tuple(ruv.shape[:2]) != (H, W):
            raise SystemExit('reference checkpoint is not on this concat grid')
        report['reference_checkpoint'] = os.path.abspath(a.reference_checkpoint)
        report['reference_map_same_cells'] = map_stats(ruv, xyz, used & rvalid, out_step)
        log(f'reference map stats {report["reference_map_same_cells"]}')
        del rst, ruv

    t = time.time()
    flt = fit_config.get('args', {})
    mdl = model.Model3D.from_flatten_tifxyz_crop(
        xyz, used, device=torch.device('cpu'),
        mesh_step=fit._flatten_source_step_from_tifxyz_meta(meta, 20),
        flatten_filter_source_angles=False,
        flatten_direction='forward',
        flatten_output_margin=float(flt.get('flatten_output_margin', 0.10)),
        flatten_output_step=out_step,
    )
    mdl.flatten_map = lambda: uv
    log(f'full-resolution model built ({time.time() - t:.0f} s); inverting')
    t = time.time()
    fit_config['external_surfaces'] = [{'path': concat}]
    tmp_out = flat + '.tmp'
    fit._export_flatten_result(
        mdl=mdl, data=None, out_dir=__import__('pathlib').Path(tmp_out),
        scale=fit._scale_from_tifxyz_meta(meta, 20), voxel_size_um=None,
        fit_config=fit_config, model_source=__import__('pathlib').Path(final), state=None)
    shutil.move(os.path.join(tmp_out, 'flatten.tifxyz'), flat)
    shutil.rmtree(tmp_out, ignore_errors=True)
    if os.path.exists(os.path.join(flat, 'model.pt')):
        os.remove(os.path.join(flat, 'model.pt'))  # fit2tifxyz's copy of the decimated checkpoint (kept in _lasagna)
    ri.set_tifxyz_id(flat, os.path.basename(flat))
    shapes = trim_tifxyz_bigtiff(flat)
    report['flat_shape_before_after_trim'] = [list(s) for s in shapes] if shapes else None
    with open(os.path.join(flat, 'flatten_coarse.json'), 'w') as fh:
        json.dump(report, fh, indent=2)
    log(f'wrote {flat}: {shapes} ({time.time() - t:.0f} s)')


if __name__ == '__main__':
    main()
