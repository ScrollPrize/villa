#!/usr/bin/env python
"""
Stack the textured (bottom) row of every mesh_views_ir/<id>_mesh_views.png into one sheet.

Rows are fragments, columns are the six views. Whitespace is trimmed per grid line: each column is
cropped to the widest content in that column and each row to the tallest content in that row, so
the grid stays aligned. Writes mesh_views_ir/stacked_mesh_views.png and .jpg.

Usage:
    stack_views.py REGISTRATION_DIR
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(sys.argv[1]) / "mesh_views_ir"
IDS = ["0525", "0608", "1482", "1585", "1592", "1756", "sncass94"]
GAP = 24  # px of white between grid cells and around the sheet

rows = []
for i in IDS:
    im = np.array(Image.open(D / f"{i}_mesh_views.png").convert("RGB"))
    h, w = im.shape[0] // 2, im.shape[1] // 6
    rows.append([im[h:, j * w:(j + 1) * w] for j in range(6)])

ink = [[(t < 250).any(2) for t in r] for r in rows]
xr = []
for j in range(6):
    cols = np.any([m[j].any(0) for m in ink], axis=0).nonzero()[0]
    xr.append((cols[0], cols[-1] + 1))
yr = []
for m in ink:
    r = np.any([t.any(1) for t in m], axis=0).nonzero()[0]
    yr.append((r[0], r[-1] + 1))

W = sum(b - a for a, b in xr) + GAP * 7
H = sum(b - a for a, b in yr) + GAP * (len(IDS) + 1)
sheet = np.full((H, W, 3), 255, np.uint8)
y = GAP
for r, (y0, y1) in zip(rows, yr):
    x = GAP
    for t, (x0, x1) in zip(r, xr):
        sheet[y:y + y1 - y0, x:x + x1 - x0] = t[y0:y1, x0:x1]
        x += x1 - x0 + GAP
    y += y1 - y0 + GAP
Image.fromarray(sheet).save(D / "stacked_mesh_views.png")
Image.fromarray(sheet).save(D / "stacked_mesh_views.jpg", quality=92)
print(sheet.shape[1], "x", sheet.shape[0], "rows:", ", ".join(IDS))
