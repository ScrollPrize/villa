"""draw_spiral_fibers.py RUN [TURN_LOW TURN_HIGH]: the solved fibers on the flattened spiral, one picture per family.

RUN is the output of ``vc_winding_unwrap`` with ``fibers: true`` (spiral.bin, spiral_fibers_h_*.f32,
spiral_fibers_v_*.f32). Every fiber point is drawn at its column and row on the sheet of its solved winding, 32 voxels
a pixel at the default coarse step: a pixel with one fiber is grey (127), with two or more white (255). Columns run
along the spiral from the innermost turn outward, rows along the scroll axis. Writes spiral_fibers_<h|v>.tif (the whole
spiral) and, with a turn range, spiral_fibers_<h|v>_turns_<low>-<high>.jpg of those turns.
"""
import glob
import json
import sys

import cv2
import numpy as np

run, scale = sys.argv[1], 8  # pixels per spiral grid cell
with open(f'{run}/spiral.bin', 'rb') as file:
    head = json.loads(file.readline())
    turns = np.fromfile(file, np.float64, head['turns'])  # the turn at every column
crop = [float(v) for v in sys.argv[2:4]]
height, width = (head['rows'] - 1) * scale + 1, (head['columns'] - 1) * scale + 1
for family in 'hv':
    # Per point: column, row, fiber, own turn less the map's, distance from its place, x, y, z, winding.
    points = np.memmap(glob.glob(f'{run}/spiral_fibers_{family}_*.f32')[0], np.float32).reshape(-1, 9)
    x = np.round(np.asarray(points[:, 0]) * scale).astype(np.int64)
    y = np.round(np.asarray(points[:, 1]) * scale).astype(np.int64)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixel_fiber = np.unique(((y * width + x)[inside] << 22) | np.asarray(points[:, 2]).astype(np.int64)[inside])
    pixels, fibers = np.unique(pixel_fiber >> 22, return_counts=True)
    image = np.zeros(height * width, np.uint8)
    image[pixels] = np.where(fibers >= 2, 255, 127)
    image = image.reshape(height, width)
    cv2.imwrite(f'{run}/spiral_fibers_{family}.tif', image, [cv2.IMWRITE_TIFF_COMPRESSION, 5])
    if crop:
        low, high = np.searchsorted(turns, crop) * scale
        cv2.imwrite(f'{run}/spiral_fibers_{family}_turns_{crop[0]:g}-{crop[1]:g}.jpg', image[:, low:high],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f'{family}: {width} x {height} pixels, {len(points):,} points, {100 * inside.mean():.1f} % drawn; '
          f'pixels with one fiber {100 * np.mean(image == 127):.1f} %, with two or more {100 * np.mean(image == 255):.1f} %')
