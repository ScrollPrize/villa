"""Check coarse OBJ faces against connected complete quads in raw TIFXYZ.

Usage: python component_safe_obj_oracle.py SOURCE_DIR STOCK.obj FIXED.obj
Requires numpy, Pillow, and scipy. This is an independent data check, not an
exporter implementation; it reads source TIFFs and the two emitted OBJ files.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def read_obj(path):
    vertices, uv, faces = [], [], []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("v "):
            vertices.append(line)
        elif line.startswith("vt "):
            uv.append(line)
        elif line.startswith("f "):
            face = []
            for corner in line.split()[1:]:
                ids = [int(part) for part in corner.split("/")]
                assert len(ids) == 3 and ids[0] == ids[1] == ids[2]
                face.append(ids[0] - 1)
            assert len(face) == 3
            faces.append(tuple(face))
    assert len(vertices) == len(uv)
    assert all(0 <= i < len(vertices) for face in faces for i in face)
    return vertices, uv, faces


def main(source, stock_path, fixed_path):
    grid = np.stack([np.array(Image.open(source / f"{axis}.tif")) for axis in "xyz"], axis=-1)
    valid = np.isfinite(grid).all(axis=2) & (grid != -1).all(axis=2) & (grid[:, :, 2] > 0)
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    labels, ncomponents = ndimage.label(complete, structure=np.ones((3, 3), dtype=np.uint8))
    scale = json.loads((source / "meta.json").read_text())["scale"]
    stock_v, stock_uv, stock_faces = read_obj(stock_path)
    fixed_v, fixed_uv, fixed_faces = read_obj(fixed_path)
    stride = 8  # --keep=1.5: round(1 / sqrt(0.015))

    component = []
    for vertex, texcoord in zip(stock_v, stock_uv):
        u, v = map(float, texcoord.split()[1:])
        col = round(u * scale[0] / stride) * stride
        row = round(v * scale[1] / stride) * stride
        assert 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]
        assert abs(u - col / scale[0]) < 1e-3 and abs(v - row / scale[1]) < 1e-3
        assert np.max(np.abs(np.array(list(map(float, vertex.split()[1:]))) - grid[row, col])) < 3e-4
        touching = set(int(i) for i in labels[max(0, row - 1):row + 1,
                                              max(0, col - 1):col + 1].flat if i)
        assert len(touching) <= 1
        component.append(next(iter(touching), 0))

    supported = [face for face in stock_faces
                 if component[face[0]] > 0 and
                 component[face[0]] == component[face[1]] == component[face[2]]]
    referenced = sorted({i for face in supported for i in face})
    index = {old: new for new, old in enumerate(referenced)}
    assert fixed_v == [stock_v[i] for i in referenced]
    assert fixed_uv == [stock_uv[i] for i in referenced]
    assert fixed_faces == [tuple(index[i] for i in face) for face in supported]
    assert len(referenced) == len(fixed_v)
    print(json.dumps({"source_components": int(ncomponents),
                      "stock_faces": len(stock_faces),
                      "fixed_faces": len(fixed_faces),
                      "unsupported_faces_removed": len(stock_faces) - len(supported),
                      "fixed_unused_vertices": len(fixed_v) - len(referenced)}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*map(Path, sys.argv[1:]))
