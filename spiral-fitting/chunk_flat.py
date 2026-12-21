#!/usr/bin/env python3
"""chunk_flat.py FLAT_TIFXYZ [--width-cm 20] [--voxel-um UM]: cut a flattened tifxyz into equal-width column chunks.

The flat mesh (flatten_fast.py's concat/wLLL-HHH_flat) is a regular grid whose columns run along the unrolled
scroll. Its physical column spacing is measured, not assumed: the median 3D distance between horizontally
adjacent valid cells, in scan voxels, times the voxel size. The width is divided into k = round(width / width-cm)
chunks of ceil(columns / k) columns each (the last one up to k-1 columns narrower), so every chunk is about
width-cm wide and all share one width. Rows are kept whole (every chunk has the flat mesh's full height).

Each chunk is written as a tifxyz folder FLAT_chunks/<flat name>.cNNN/ (x/y/z.tif plus every sibling .tif channel
whose size is a whole multiple of the grid, e.g. half_in / half_out, cropped in lockstep; meta.json from the flat
mesh with the chunk's name as its uuid, its own bbox, area and a "chunk" record). FLAT_chunks/chunks.json lists
each chunk's column range, width in cells and cm, and valid-cell fraction. An existing chunks folder is refused.
Surfaces and channels are read and written with vc_reader (tifxyz.read / tifxyz.write, images.read).
"""
import argparse
import json
import math
import os

import numpy as np

DEFAULT_VOXEL_UM = 2.4


def quad_area_vx2(xyz, valid):
    """Total area (scan voxels^2) of the grid quads whose four corners are valid, as two triangles each."""
    p = xyz.astype(np.float64)
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    t1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    t2 = 0.5 * np.linalg.norm(np.cross(b - d, c - d), axis=-1)
    return float(((t1 + t2) * q).sum())


def voxel_um_of(extra, voxel_um=None):
    """The scan voxel size: ``voxel_um`` if given, else from the flat's area_cm2 / area_vx2, else 2.4 um."""
    if voxel_um is not None:
        return voxel_um
    if extra.get('area_vx2') and extra.get('area_cm2'):
        return (extra['area_cm2'] / extra['area_vx2'] * 1e8) ** 0.5
    return DEFAULT_VOXEL_UM


def chunk_flat(flat, width_cm=20.0, voxel_um=None, log=print):
    """Cut the flat tifxyz ``flat`` into FLAT_chunks/; returns the chunks.json index."""
    from vc_reader import images, tifxyz

    flat = os.path.abspath(os.fspath(flat).rstrip('/'))
    name = os.path.basename(flat)
    out = flat + '_chunks'
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; remove it first')
    surface = tifxyz.read(flat)
    xyz = np.asarray(surface.xyz)
    valid = np.asarray(surface.valid)
    extra = dict(surface.extra or {})
    voxel_um = voxel_um_of(extra, voxel_um)
    h, w = valid.shape

    # Column spacing: median 3D distance between horizontally adjacent valid cells.
    both = valid[:, :-1] & valid[:, 1:]
    d = np.sqrt((((xyz[:, 1:] - xyz[:, :-1]) ** 2).sum(axis=-1)))[both]
    step_vx = float(np.median(d))
    step_cm = step_vx * voxel_um * 1e-4
    total_cm = w * step_cm
    k = max(1, round(total_cm / width_cm))
    cw = math.ceil(w / k)
    k = math.ceil(w / cw)
    log(f'{name}: {h} x {w} cells, column spacing {step_vx:.3f} vx = {step_vx * voxel_um:.1f} um '
        f'(voxel {voxel_um:.4g} um), width {total_cm:.1f} cm -> {k} chunks of {cw} cells ({cw * step_cm:.2f} cm)')

    channels = []
    for fn in sorted(os.listdir(flat)):
        stem, ext = os.path.splitext(fn)
        if ext != '.tif' or stem in ('x', 'y', 'z', 'mask'):
            continue
        data = images.read(os.path.join(flat, fn))
        ch, cwid = data.shape[:2]
        if ch % h or cwid % w:
            log(f'{fn}: {cwid}x{ch} is not a multiple of the {w}x{h} grid, not chunked')
            continue
        channels.append((stem, data, ch // h, cwid // w))

    os.makedirs(out)
    index = {'source': flat, 'grid_hw': [h, w], 'column_spacing_vx': step_vx, 'voxel_um': voxel_um,
             'column_spacing_um': step_vx * voxel_um, 'target_width_cm': width_cm, 'chunk_width_cells': cw,
             'chunk_width_cm': cw * step_cm, 'chunks': []}
    for i in range(k):
        c0, c1 = i * cw, min(w, (i + 1) * cw)
        cname = f'{name}.c{i:03d}'
        v = valid[:, c0:c1]
        cxyz = np.ascontiguousarray(xyz[:, c0:c1])
        area_vx2 = quad_area_vx2(cxyz, v)
        m = dict(extra)
        if 'name' in m:
            m['name'] = cname
        m['area_vx2'] = area_vx2
        m['area_cm2'] = area_vx2 * (voxel_um * 1e-4) ** 2
        m['chunk'] = {'source': name, 'index': i, 'columns': [c0, c1], 'of': k}
        # tifxyz.write derives the bbox from the valid vertices.
        chunk = tifxyz.Surface(cxyz, None, surface.scale, cname, None, None, m, '')
        # Uncompressed, as the flat mesh is, so readers without an LZW codec take them too.
        tifxyz.write(os.path.join(out, cname), chunk, compression='none', mask=False, channels={
            stem: np.ascontiguousarray(data[:, c0 * sx:c1 * sx]) for stem, data, sy, sx in channels})
        rec = {'name': cname, 'columns': [c0, c1], 'width_cells': c1 - c0, 'width_cm': (c1 - c0) * step_cm,
               'valid_fraction': float(v.mean()), 'area_cm2': m['area_cm2']}
        index['chunks'].append(rec)
        log(f"{cname}: columns {c0}-{c1}, {rec['width_cm']:.2f} cm, valid {rec['valid_fraction']:.1%}, "
            f"area {rec['area_cm2']:.1f} cm2")
    with open(os.path.join(out, 'chunks.json'), 'w') as stream:
        json.dump(index, stream, indent=1)
    return index


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('flat')
    ap.add_argument('--width-cm', type=float, default=20.0)
    ap.add_argument('--voxel-um', type=float, default=None,
                    help=f'scan voxel size; default: from the flat meta.json (area_cm2 / area_vx2), '
                         f'else {DEFAULT_VOXEL_UM}')
    a = ap.parse_args(argv)
    try:
        chunk_flat(a.flat, a.width_cm, a.voxel_um, log=lambda line: print(line, flush=True))
    except FileExistsError as exc:
        raise SystemExit(str(exc))


if __name__ == '__main__':
    main()
