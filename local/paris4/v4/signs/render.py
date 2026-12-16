"""render.py <cells.tsv> <out prefix> <z> [ct level] [cell] [baseline cells.tsv]: drawing only. The sign consensus cells that
vc_fiber_sign wrote (consensus_output) and the z-slice cuts (the cell layer containing z), over the CT z-slice
(PHercParis4 level <ct level>, default 3) and the fold probability of the fold detection
(/data/shared/hendrik/PHercParis4-folds-2026-12-15, magenta, alpha = p). Arrows from the cell centre along each
sign side's mean direction projected onto x/y, length share * 0.8 cell, 2 px lines: white-grey = the cell agrees, red =
contradiction, yellow = the cell's dominant direction is reversed against the baseline run's same cell (weight
share-weighted mean direction, dot < 0). Out: <prefix>_z<z>.tif (GIMP layers ct | fold | arrows) and <prefix>_z<z>.jpg."""
import sys, numpy as np, cv2, tifffile
from vc_reader.reader import open_zarr
CT = 's3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr'
FOLDS = '/data/shared/hendrik/PHercParis4-folds-2026-12-15/folds.zarr'
TOKEN = 32
C = np.genfromtxt(sys.argv[1], names=True); out = sys.argv[2]; z = float(sys.argv[3])
level = int(sys.argv[4]) if len(sys.argv) > 4 else 3; cell = float(sys.argv[5]) if len(sys.argv) > 5 else 128.
px = 2 ** level
mean = lambda c: np.stack([c['share_1'] * c[f'm1_{a}'] + c['share_2'] * c[f'm2_{a}'] for a in 'xyz'], -1)
flipped = np.zeros(len(C), bool)
if len(sys.argv) > 6:
    B = np.genfromtxt(sys.argv[6], names=True)
    key = lambda c: np.stack([c['cx'], c['cy'], c['cz']], -1).round().astype(np.int64)
    look = {tuple(k): m for k, m in zip(key(B), mean(B))}
    m = mean(C)
    flipped = np.array([tuple(k) in look and float(np.dot(look[tuple(k)], v)) < 0 for k, v in zip(key(C), m)])
    print(f'cells reversed against the baseline: {100 * flipped.mean():.2f} % of {len(C)} cells (whole range)')
cut = np.floor(C['cz'] / cell) == np.floor(z / cell); C = C[cut]; flipped = flipped[cut]
lo = np.array([C['cx'].min(), C['cy'].min()]) - cell; hi = np.array([C['cx'].max(), C['cy'].max()]) + cell
x0, y0 = (lo // px).astype(int); x1, y1 = np.ceil(hi / px).astype(int)
ct = np.asarray(open_zarr(f'{CT}/{level}').read_regions([((int(z // px), int(y0), int(x0)), (1, int(y1 - y0), int(x1 - x0)))])[0])[0]
ct = ct.astype(np.uint8) if ct.dtype == np.uint8 else (ct.astype(np.float32) / 257).clip(0, 255).astype(np.uint8)
t0 = (np.array([x0, y0]) * px) // TOKEN; t1 = -(-(np.array([x1, y1]) * px) // TOKEN)
p = np.asarray(open_zarr(f'{FOLDS}/fold').read_regions([((int(z // TOKEN), int(t0[1]), int(t0[0])),
                                                          (1, int(t1[1] - t0[1]), int(t1[0] - t0[0])))])[0])[0]
p = cv2.resize(p, None, fx=TOKEN / px, fy=TOKEN / px, interpolation=cv2.INTER_NEAREST)
off = ((np.array([x0, y0]) * px - t0 * TOKEN) // px).astype(int)
p = p[off[1]:off[1] + ct.shape[0], off[0]:off[0] + ct.shape[1]]
fold = np.zeros(ct.shape + (4,), np.uint8); fold[..., 0] = 255; fold[..., 2] = 255; fold[..., 3] = (p * .8).astype(np.uint8)
arrows = np.zeros(ct.shape + (4,), np.uint8)
for c, f in zip(C, flipped):
    col = (255, 230, 0, 255) if f else (255, 40, 40, 255) if c['contradiction'] else (235, 235, 235, 255)
    a = (np.array([c['cx'], c['cy']]) - np.array([x0, y0]) * px) / px
    for s in (1, 2):
        share = c[f'share_{s}']
        if share <= 0: continue
        b = a + np.array([c[f'm{s}_x'], c[f'm{s}_y']]) * share * cell * .8 / px
        cv2.arrowedLine(arrows, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), col, 2, cv2.LINE_AA, tipLength=.35)
name = f'{out}_z{int(z)}'
pages = [('ct', np.repeat(ct[..., None], 3, 2)), ('fold', fold), ('arrows', arrows)]
with tifffile.TiffWriter(name + '.tif') as tw:  # all pages RGB(A), GIMP page tags; ct a true RGB JPEG
    for k, (nm, im) in enumerate(pages):
        tw.write(im, photometric='rgb', compression='jpeg' if k == 0 else 'lzw',
                 compressionargs={'level': 80, 'outcolorspace': 'RGB'} if k == 0 else None,
                 extrasamples=[2] if im.shape[2] == 4 else None, subfiletype=2, metadata=None,
                 extratags=[(285, 's', 0, nm, True), (297, 'H', 2, (k, len(pages)), True)])
rgb = np.repeat(ct[..., None], 3, 2).astype(np.float32)
for im in (fold, arrows):
    al = im[..., 3:4] / 255.; rgb = rgb * (1 - al) + im[..., :3] * al
cv2.imwrite(name + '.jpg', rgb[..., ::-1].astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f'{name}: {len(C)} cells cut, contradiction {100 * C["contradiction"].mean():.2f} %, reversed {100 * flipped.mean():.2f} % of them, '
      f'{ct.shape[1]} x {ct.shape[0]} px at {px} voxels/px')
