"""Sample native CT in XYZ geometry coordinates with vc_reader's resident sampler."""
from __future__ import annotations

import math
import os
import time

import numpy as np
from vc_reader import cuda, resident


# A uint8 CT crop can occupy gigabytes. Convert at most 32 MiB to float32 per
# resident call. Coordinates in each window include the linear interpolation halo.
_MAX_WINDOW_VOXELS = (32 << 20) // np.dtype(np.float32).itemsize


def detect_best_backend() -> str:
    """Use a configured backend or the native CUDA sampler when available."""
    forced = os.environ.get("VESUVIUS_ACCEL_BACKEND", "").strip().lower()
    return forced or ("cuda" if cuda.is_available() else "cpp_cpu")


class VolumeSampler:
    """Trilinear samples at crop-local XYZ indices, with edge replication.

    ``cpp_cpu`` and ``cuda`` use the same vc_reader sampling contract. Its
    shared CPU pool manages sampling threads independently of the unroller.
    """

    def __init__(self, backend: str = "auto", nthreads: int = 8, chunk_points: int = 3_145_728):
        self.backend = detect_best_backend() if backend == "auto" else backend
        if self.backend not in ("cpp_cpu", "cuda"):
            raise ValueError(f"Unknown sampling backend {self.backend!r}; choose cpp_cpu or cuda")
        if self.backend == "cuda" and not cuda.is_available():
            raise ValueError("The CUDA backend requires a CUDA-enabled vc_reader and a CUDA device")
        if nthreads < 1 or chunk_points < 1:
            raise ValueError("nthreads and chunk_points must be positive")
        self.chunk_points = int(chunk_points)
        self.stats = {"backend": self.backend, "points_total": 0, "wall_interp_s": 0.0}

    def _sample_window(self, volume: np.ndarray, points_zyx: np.ndarray) -> np.ndarray:
        # Points have already been clamped to the full volume. The smallest
        # containing integer box includes both neighbors of fractional indices.
        start = np.array([int(axis.min()) for axis in points_zyx.T])
        stop = np.array([math.ceil(float(axis.max())) + 1 for axis in points_zyx.T])
        extent = stop - start
        if math.prod(extent.tolist()) > _MAX_WINDOW_VOXELS:
            # Split spatially, so even two distant queries never convert the
            # entire bounding volume to float32. Restore the original order.
            axis = int(np.argmax(extent))
            lower = points_zyx[:, axis] < (start[axis] + stop[axis]) // 2
            out = np.empty(len(points_zyx), dtype=np.float32)
            out[lower] = self._sample_window(volume, points_zyx[lower])
            out[~lower] = self._sample_window(volume, points_zyx[~lower])
            return out

        selection = tuple(slice(a, b) for a, b in zip(start, stop))
        values = np.ascontiguousarray(volume[selection], dtype=np.float32)
        local = np.ascontiguousarray(points_zyx - start.astype(np.float32))
        if self.backend == "cuda":
            return resident.sample_array(cuda.asarray(values), cuda.asarray(local),
                                         order=1, boundary="border").numpy()
        return resident.sample_array(values, local, order=1, boundary="border")

    def interp(self, vol: np.ndarray, pts_xyz: np.ndarray) -> np.ndarray:
        """Return float32 CT values at (N,3) XYZ voxel coordinates, in input order."""
        t0 = time.perf_counter()
        volume = np.asarray(vol)
        points = np.asarray(pts_xyz)
        if volume.ndim != 3 or min(volume.shape) < 1:
            raise ValueError("Expected a non-empty 3D ZYX volume")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected an (N,3) array of XYZ points")
        upper = np.asarray(volume.shape, dtype=np.float32) - 1
        out = np.empty(len(points), dtype=np.float32)
        for start in range(0, len(points), self.chunk_points):
            batch = slice(start, start + self.chunk_points)
            zyx = np.asarray(points[batch, ::-1], dtype=np.float32)
            if not np.isfinite(zyx).all():
                raise ValueError("Sampling coordinates must be finite")
            out[batch] = self._sample_window(volume, np.clip(zyx, 0, upper))
        self.stats["points_total"] += len(points)
        self.stats["wall_interp_s"] += time.perf_counter() - t0
        return out

    def extract_slab(
        self,
        center_xyz: np.ndarray,
        frame_uvn: np.ndarray,
        vol: np.ndarray,
        origin_xyz: np.ndarray,
        half_width: int = 200,
        half_depth: int = 120,
        u_offset: float = 0.0,
    ) -> tuple[np.ndarray, dict]:
        """Sample a straightened uint8 slab [v,n,u], with zeros outside the CT crop."""
        if half_width < 0 or half_depth < 0:
            raise ValueError("Slab half-width and half-depth must be non-negative")
        t0 = time.perf_counter()
        U, V, N = np.asarray(frame_uvn, dtype=np.float64)
        center = (np.asarray(center_xyz) + u_offset * U - np.asarray(origin_xyz)).astype(np.float32)
        a = np.arange(-half_width, half_width + 1, dtype=np.float32)
        n = np.arange(-half_depth, half_depth + 1, dtype=np.float32)
        nu = n[:, None, None] * N.astype(np.float32) + a[None, :, None] * U.astype(np.float32)
        v_centers = center + a[:, None] * V.astype(np.float32)
        upper = np.asarray(vol.shape[::-1], dtype=np.float32) - 1
        out = np.zeros((len(a), len(n), len(a)), dtype=np.uint8)
        oob = 0

        # Adjacent V planes share a single resident float32 window and its
        # halo. Limit query allocations even when the requested slab is large.
        plane_batch = max(1, min(8, self.chunk_points // (len(n) * len(a))))
        for start in range(0, len(a), plane_batch):
            batch = slice(start, start + plane_batch)
            points = (v_centers[batch, None, None, :] + nu).reshape(-1, 3)
            inside = ((points >= 0) & (points <= upper)).all(axis=1)
            flat = out[batch].reshape(-1)
            oob += len(points) - int(np.count_nonzero(inside))
            if inside.all():
                values = self.interp(vol, points)
                flat[:] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
            elif inside.any():
                values = self.interp(vol, points[inside])
                flat[inside] = np.clip(np.rint(values), 0, 255).astype(np.uint8)

        return out, {
            "shape_vnu": list(out.shape),
            "points": int(out.size),
            "oob_fraction": round(oob / out.size, 4),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "backend": self.backend,
        }
