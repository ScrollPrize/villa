"""Quad meshing, barycentric triangle rasterization, and C++17 library loading."""
from __future__ import annotations

import ctypes as C
from importlib.util import find_spec

import numpy as np
from scipy import ndimage as ndi

TILE_HALF_WIDTH = 200
TILE_HALF_DEPTH = 120
DEFAULT_VOXEL_MM = 9.362e-3


def load_native(base_name: str) -> C.CDLL:
    """Open a C ABI library built by the package installer."""
    spec = find_spec(f"{__package__}._{base_name}")
    if spec is None or spec.origin is None:
        raise ImportError(
            f"Missing native library {base_name!r}. Install the package or "
            "run ./build_native.sh to use it directly from the source checkout."
        )
    return C.CDLL(spec.origin)


def build_quad_mesh(height_map: np.ndarray, valid_mask: np.ndarray) -> dict | None:
    """Build a triangle mesh from the largest 4-connected component of full 2x2 quads."""
    cells = (
        valid_mask[:-1, :-1] & valid_mask[:-1, 1:]
        & valid_mask[1:, :-1] & valid_mask[1:, 1:]
    )
    labels, n_comp = ndi.label(cells)
    if not n_comp:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    z, x = np.where(labels == counts.argmax())

    names = np.arange(valid_mask.size).reshape(valid_mask.shape)
    a, b = names[z, x], names[z, x + 1]
    c, d = names[z + 1, x], names[z + 1, x + 1]
    faces = np.vstack((np.c_[a, b, c], np.c_[b, d, c]))
    inds, remap = np.unique(faces, return_inverse=True)

    Z, X = np.indices(valid_mask.shape)
    world = np.stack([X, height_map, Z], axis=-1).reshape(-1, 3)[inds].astype(np.float64)
    faces = remap.reshape(-1, 3)

    w = world[faces]
    nrm = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    med_ny = float(np.median(nrm[:, 1])) if len(nrm) else 1.0
    sign_y = 1.0 if med_ny >= 0.0 else -1.0
    return {
        "world": world,
        "faces": faces,
        "vertices": int(len(world)),
        "triangles": int(len(faces)),
        "area_vx2": float(area.sum()),
        "flipped_3d": int((nrm[:, 1] * sign_y <= 0.0).sum()),
        "quad_components": int(n_comp),
    }


def rasterize_triangles(
    world: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Rasterize 2D UV triangles at 1-px spacing via barycentric coordinates and count overlaps."""
    start = np.floor(uv.min(0)) - 1
    W, Hh = (np.ceil(uv.max(0)) - start + 2).astype(int)
    t = uv[faces] - start
    A = t[:, 0]
    M = np.stack((t[:, 1] - A, t[:, 2] - A), axis=2)
    Mi = np.linalg.inv(M)
    i0 = np.ceil(t.min(1)).astype(int)
    i1 = np.floor(t.max(1)).astype(int)
    K = (i1 - i0).max(0) + 1

    ident = np.full((Hh, W), -1, dtype=np.int64)
    strict_hits = np.zeros((Hh, W), dtype=np.int32)
    for dy in range(K[1]):
        for dx in range(K[0]):
            px, py = i0[:, 0] + dx, i0[:, 1] + dy
            ok = (px <= i1[:, 0]) & (py <= i1[:, 1])
            if not ok.any():
                continue
            k = np.flatnonzero(ok)
            q = np.c_[px[k], py[k]] - A[k]
            l = np.einsum("nij,nj->ni", Mi[k], q)
            l3 = 1.0 - l.sum(1)
            inside = (l[:, 0] >= -1e-9) & (l[:, 1] >= -1e-9) & (l3 >= -1e-9)
            strict = (l[:, 0] > 1e-9) & (l[:, 1] > 1e-9) & (l3 > 1e-9)
            ident[py[k][inside], px[k][inside]] = k[inside]
            np.add.at(strict_hits, (py[k][strict], px[k][strict]), 1)

    valid = ident >= 0
    k = ident[valid]
    yy, xx = np.nonzero(valid)
    q = np.c_[xx, yy] - A[k]
    coef = np.einsum("nij,nj->ni", Mi[k], q)
    f = faces[k]
    xyz = (
        world[f[:, 0]]
        + coef[:, 0, None] * (world[f[:, 1]] - world[f[:, 0]])
        + coef[:, 1, None] * (world[f[:, 2]] - world[f[:, 0]])
    )
    normals = np.cross(world[f[:, 1]] - world[f[:, 0]], world[f[:, 2]] - world[f[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    med_ny = float(np.median(normals[:, 1])) if len(normals) else 1.0
    normals *= 1.0 if med_ny >= 0.0 else -1.0
    stats = {
        "pixels": int(valid.sum()),
        "overlap_pixels": int((strict_hits > 1).sum()),
        "max_triangle_span_px": [int(K[0]), int(K[1])],
    }
    return xyz, normals, valid, stats
