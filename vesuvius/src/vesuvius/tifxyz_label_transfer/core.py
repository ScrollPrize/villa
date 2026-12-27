"""Transfer labels between TIFXYZ surfaces using their shared 3D coordinates.

For each target pixel:
1. Sample its XYZ position on the target surface.
2. Find the nearest triangle on the source surface.
3. Use triangle barycentrics to recover source canvas coordinates.
4. Sample the source label with nearest-neighbour interpolation.

TIFXYZ arrays store vertices; the renderer samples pixel centres between
vertices. Match that convention with:

    grid_coordinate = (pixel_index + 0.5) * stored_size / rendered_size

Labels must cover the complete, unrotated, uncropped source canvas.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from vc_reader.tifxyz import full_extent
from vc_reader.resident import sample_field_tile as bilinear_field_tile
import vc_reader.transforms as A


FloatArray = NDArray[np.floating]
BoolArray = NDArray[np.bool_]

# Default seam-fill distance limit, in target vertices.
DEFAULT_MAX_SEAM_DISTANCE = 25.0


def _positive_lround(value: float) -> int:
    """Match C++ std::lround for a known-positive value."""

    return int(math.floor(value + 0.5))


def _surface_coordinate_fingerprint(
    x: FloatArray, y: FloatArray, z: FloatArray
) -> str:
    """Digest of a strided coordinate sample, identifying a surface.

    Shapes alone cannot distinguish two segments, so UV-cache keys include
    this. A 64x64 stride sample keeps the cost negligible for any raster.
    """

    digest = hashlib.sha256()
    for array in (x, y, z):
        row_stride = max(1, array.shape[0] // 64)
        col_stride = max(1, array.shape[1] // 64)
        sample = np.ascontiguousarray(
            array[::row_stride, ::col_stride], dtype=np.float32
        )
        digest.update(sample.shape[0].to_bytes(4, "little"))
        digest.update(sample.shape[1].to_bytes(4, "little"))
        digest.update(sample.tobytes())
    return digest.hexdigest()[:16]


def _resolve_worker_count(workers: Optional[int], item_count: int) -> int:
    if workers is None:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError(f"workers must be positive; got {workers}")
    return max(1, min(workers, item_count))


def _run_ordered(process, items, worker_count, on_result=None):
    """Run ``process`` over ``items``, delivering results in item order.

    Workers may only write to disjoint output regions; ``on_result`` runs on
    the calling thread in submission order, so order-sensitive accumulation
    (statistics, progress) stays deterministic regardless of thread timing.
    The submission window is bounded to keep pending results from piling up.
    """

    if worker_count <= 1:
        for item in items:
            result = process(item)
            if on_result is not None:
                on_result(result)
        return
    window = worker_count * 2
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        pending: deque = deque()
        for item in items:
            pending.append(pool.submit(process, item))
            if len(pending) >= window:
                result = pending.popleft().result()
                if on_result is not None:
                    on_result(result)
        while pending:
            result = pending.popleft().result()
            if on_result is not None:
                on_result(result)


def close_memmap(array: object) -> None:
    """Release the file mapping behind ``array``, if it has one.

    POSIX lets a mapped file be unlinked or replaced while the mapping is live;
    Windows refuses with a sharing violation (``WinError 32``), so a mapping
    that is still open when its backing file, or an enclosing temporary
    directory, is removed makes the removal fail. Dropping the last reference
    is not enough: the mapping closes at an unspecified garbage collection, not
    deterministically, so the file stays locked in the meantime.

    ``array`` may be a ``numpy.memmap`` or a plain array that views one:
    ``numpy.asarray`` on a memmap strips the subclass but keeps the mapping
    reachable through ``base``. The underlying mapping is found along the
    ``base`` chain and closed. Closing it is shared state, so pass an array
    whose mapping nothing else still needs; an owned array has no mapping and
    is ignored.
    """
    seen: set[int] = set()
    obj = array
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        mapping = getattr(obj, "_mmap", None)
        if mapping is not None:
            if not mapping.closed:
                mapping.close()
            return
        obj = getattr(obj, "base", None)


@dataclass
class Surface:
    """A stored-resolution TIFXYZ coordinate grid."""

    x: FloatArray
    y: FloatArray
    z: FloatArray
    scale_yx: Tuple[float, float] = (1.0, 1.0)
    valid: Optional[BoolArray] = None
    name: str = ""

    def close(self) -> None:
        """Release any file mappings behind the coordinate grids.

        ``load_surface`` may hand back ``x``/``y``/``z`` as live memory maps of
        the stored ``x/y/z.tif`` grids. On Windows those mappings block removal
        of the surface directory until they are closed, so a caller that is done
        with the surface closes it. Harmless when the grids are owned arrays.
        """
        for grid in (self.x, self.y, self.z):
            close_memmap(grid)

    def __enter__(self) -> "Surface":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __post_init__(self) -> None:
        if self.x.ndim != 2 or self.y.ndim != 2 or self.z.ndim != 2:
            raise ValueError("TIFXYZ coordinate arrays must be two-dimensional")
        if self.x.shape != self.y.shape or self.x.shape != self.z.shape:
            raise ValueError(
                "TIFXYZ coordinate shapes differ: "
                f"x={self.x.shape}, y={self.y.shape}, z={self.z.shape}"
            )
        if self.x.shape[0] < 2 or self.x.shape[1] < 2:
            raise ValueError(
                f"TIFXYZ coordinate grid must be at least 2x2; got {self.x.shape}"
            )
        if len(self.scale_yx) != 2 or any(
            not math.isfinite(float(value)) or float(value) <= 0
            for value in self.scale_yx
        ):
            raise ValueError(f"invalid TIFXYZ scale: {self.scale_yx}")

        coordinate_valid = (
            np.isfinite(self.x)
            & np.isfinite(self.y)
            & np.isfinite(self.z)
            & (self.x != -1)
            & (self.y != -1)
            & (self.z > 0)
        )
        if self.valid is None:
            self.valid = coordinate_valid
        else:
            if self.valid.shape != self.x.shape:
                raise ValueError(
                    f"valid mask shape {self.valid.shape} does not match "
                    f"coordinate shape {self.x.shape}"
                )
            self.valid = np.asarray(self.valid, dtype=bool) & coordinate_valid

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.x.shape[0]), int(self.x.shape[1])

    @property
    def full_resolution_shape(self) -> Tuple[int, int]:
        height, width = self.shape
        scale_y, scale_x = self.scale_yx
        return full_extent(height, scale_y), full_extent(width, scale_x)


@dataclass(frozen=True)
class AffineChoice:
    """Selected affine and the evidence used to select its direction."""

    matrix: NDArray[np.float64]
    direction: str
    forward_median: Optional[float] = None
    forward_p95: Optional[float] = None
    inverse_median: Optional[float] = None
    inverse_p95: Optional[float] = None


@dataclass
class MappingStats:
    """Streaming mapping statistics."""

    target_pixels: int = 0
    target_surface_valid: int = 0
    mapped_pixels: int = 0
    seam_filled_pixels: int = 0
    seam_blocked_pixels: int = 0
    inherited_filled_pixels: int = 0
    distance_sum: float = 0.0
    distance_min: float = math.inf
    distance_max: float = 0.0
    _distance_samples: Optional[list[NDArray[np.float32]]] = None
    _distance_sample_count: int = 0

    def __post_init__(self) -> None:
        if self._distance_samples is None:
            self._distance_samples = []

    def add(
        self,
        target_pixels: int,
        target_surface_valid: int,
        distances: FloatArray,
        sample_limit: int = 1_000_000,
    ) -> None:
        self.target_pixels += int(target_pixels)
        self.target_surface_valid += int(target_surface_valid)
        if distances.size == 0:
            return
        finite = np.asarray(distances[np.isfinite(distances)], dtype=np.float32)
        if finite.size == 0:
            return
        self.mapped_pixels += int(finite.size)
        self.distance_sum += float(finite.sum(dtype=np.float64))
        self.distance_min = min(self.distance_min, float(finite.min()))
        self.distance_max = max(self.distance_max, float(finite.max()))

        assert self._distance_samples is not None
        remaining = max(0, sample_limit - self._distance_sample_count)
        if remaining:
            if finite.size <= remaining:
                self._distance_samples.append(finite.copy())
                self._distance_sample_count += int(finite.size)
            else:
                indices = np.linspace(
                    0, finite.size - 1, num=remaining, dtype=np.int64
                )
                self._distance_samples.append(finite[indices].copy())
                self._distance_sample_count += int(remaining)

    def as_dict(self) -> dict:
        coverage = (
            self.mapped_pixels / self.target_surface_valid
            if self.target_surface_valid
            else 0.0
        )
        result = {
            "target_pixels": self.target_pixels,
            "target_surface_valid_pixels": self.target_surface_valid,
            "mapped_pixels": self.mapped_pixels,
            "seam_filled_pixels": self.seam_filled_pixels,
            "seam_blocked_pixels": self.seam_blocked_pixels,
            "inherited_filled_pixels": self.inherited_filled_pixels,
            "mapping_coverage": coverage,
            "distance_mean": (
                self.distance_sum / self.mapped_pixels
                if self.mapped_pixels
                else None
            ),
            "distance_min": (
                self.distance_min if self.mapped_pixels else None
            ),
            "distance_max": (
                self.distance_max if self.mapped_pixels else None
            ),
        }
        assert self._distance_samples is not None
        if self._distance_samples:
            samples = np.concatenate(self._distance_samples)
            result["distance_p50"] = float(np.percentile(samples, 50))
            result["distance_p95"] = float(np.percentile(samples, 95))
            result["distance_p99"] = float(np.percentile(samples, 99))
        else:
            result["distance_p50"] = None
            result["distance_p95"] = None
            result["distance_p99"] = None
        return result


def load_affine(path: Path | str) -> NDArray[np.float64]:
    """Load a registration JSON affine as a 4x4 matrix."""

    affine_path = Path(path)
    with affine_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "transformation_matrix" not in data:
        raise ValueError(
            f"{affine_path} does not contain 'transformation_matrix'"
        )
    matrix = np.asarray(data["transformation_matrix"], dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, np.array([0.0, 0.0, 0.0, 1.0])))
    if matrix.shape != (4, 4):
        raise ValueError(
            f"affine must be 3x4 or 4x4; got shape {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("affine contains non-finite values")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12):
        raise ValueError("affine bottom row must be [0, 0, 0, 1]")
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-15:
        raise ValueError("affine is singular")
    return matrix


def apply_affine(
    points: FloatArray, matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply an XYZ homogeneous affine to an ``(N, 3)`` point array."""

    points_array = np.asarray(points)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3); got {points_array.shape}")
    linear = matrix[:3, :3]
    translation = matrix[:3, 3]
    return points_array.astype(np.float64, copy=False) @ linear.T + translation


def _sample_valid_points(
    surface: Surface, limit: int
) -> NDArray[np.float64]:
    assert surface.valid is not None
    flat_indices = np.flatnonzero(surface.valid)
    if flat_indices.size == 0:
        raise ValueError(f"surface {surface.name!r} has no valid points")
    if flat_indices.size > limit:
        selection = np.linspace(
            0, flat_indices.size - 1, num=limit, dtype=np.int64
        )
        flat_indices = flat_indices[selection]
    return np.column_stack(
        (
            surface.x.ravel()[flat_indices],
            surface.y.ravel()[flat_indices],
            surface.z.ravel()[flat_indices],
        )
    ).astype(np.float64, copy=False)


def _alignment_score(
    source_points: FloatArray,
    target_tree: cKDTree,
    matrix: NDArray[np.float64],
) -> Tuple[float, float]:
    transformed = apply_affine(source_points, matrix)
    distances, _ = target_tree.query(transformed, k=1, workers=-1)
    finite = distances[np.isfinite(distances)]
    if finite.size == 0:
        return math.inf, math.inf
    return float(np.median(finite)), float(np.percentile(finite, 95))


def choose_affine_direction(
    source: Surface,
    target: Surface,
    matrix: NDArray[np.float64],
    direction: str = "auto",
    sample_limit: int = 100_000,
    ambiguity_ratio: float = 0.9,
) -> AffineChoice:
    """Choose whether a registration affine should be used forward or inverted.

    ``forward`` means ``p_target = M @ p_source``.  In ``auto`` mode both
    directions are scored using sampled nearest target-vertex distances.
    """

    if direction not in {"auto", "forward", "inverse"}:
        raise ValueError(
            "affine direction must be 'auto', 'forward', or 'inverse'"
        )
    inverse = np.linalg.inv(matrix)
    if direction == "forward":
        return AffineChoice(matrix=matrix, direction="forward")
    if direction == "inverse":
        return AffineChoice(matrix=inverse, direction="inverse")

    source_points = _sample_valid_points(source, sample_limit)
    target_points = _sample_valid_points(target, sample_limit)
    target_tree = cKDTree(target_points, compact_nodes=True, balanced_tree=True)
    forward_median, forward_p95 = _alignment_score(
        source_points, target_tree, matrix
    )
    inverse_median, inverse_p95 = _alignment_score(
        source_points, target_tree, inverse
    )

    if not math.isfinite(forward_median) and not math.isfinite(inverse_median):
        raise ValueError("could not score either affine direction")
    best = min(forward_median, inverse_median)
    worst = max(forward_median, inverse_median)
    if worst == 0.0 or best / worst > ambiguity_ratio:
        raise ValueError(
            "affine direction is ambiguous from surface geometry: "
            f"forward median={forward_median:.4g}, "
            f"inverse median={inverse_median:.4g}; "
            "pass --affine-direction forward or inverse"
        )

    if forward_median < inverse_median:
        selected, selected_direction = matrix, "forward"
    else:
        selected, selected_direction = inverse, "inverse"
    return AffineChoice(
        matrix=selected,
        direction=selected_direction,
        forward_median=forward_median,
        forward_p95=forward_p95,
        inverse_median=inverse_median,
        inverse_p95=inverse_p95,
    )


def infer_output_shape(
    source: Surface,
    source_label_shape: Sequence[int],
    target: Surface,
    explicit_shape: Optional[Sequence[int]] = None,
) -> Tuple[int, int]:
    """Infer the target label shape from TIFXYZ and source-label dimensions.

    The source label reveals the effective render scale:

    ``render_scale_y = label_height * source_scale_y / source_stored_height``

    Applying that render scale to the target TIFXYZ gives the corresponding
    target canvas.  Stored-resolution and full-resolution labels are therefore
    handled without special cases.
    """

    if explicit_shape is not None:
        if len(explicit_shape) != 2:
            raise ValueError("explicit output shape must contain HEIGHT WIDTH")
        output = int(explicit_shape[0]), int(explicit_shape[1])
        if output[0] <= 0 or output[1] <= 0:
            raise ValueError(f"invalid explicit output shape: {output}")
        return output

    if len(source_label_shape) < 2:
        raise ValueError(f"invalid source label shape: {source_label_shape}")
    label_height = int(source_label_shape[-2])
    label_width = int(source_label_shape[-1])
    if label_height <= 0 or label_width <= 0:
        raise ValueError(f"invalid source label shape: {source_label_shape}")

    source_height, source_width = source.shape
    source_scale_y, source_scale_x = source.scale_yx
    target_height, target_width = target.shape
    target_scale_y, target_scale_x = target.scale_yx

    render_scale_y = label_height * source_scale_y / source_height
    render_scale_x = label_width * source_scale_x / source_width
    inferred = (
        max(
            1,
            _positive_lround(
                target_height * render_scale_y / target_scale_y
            ),
        ),
        max(
            1,
            _positive_lround(
                target_width * render_scale_x / target_scale_x
            ),
        ),
    )

    # Treat near-native dimensions as a crop/offset to avoid introducing
    # a small scale change that forces downstream resampling.
    native_candidates = (
        (
            full_extent(target_height, target_scale_y),
            full_extent(target_width, target_scale_x),
        ),
        (target_height, target_width),
    )
    for candidate in native_candidates:
        if all(
            abs(actual - expected) <= max(2.0, 0.005 * expected)
            for actual, expected in zip(inferred, candidate)
        ):
            return candidate
    return inferred


def estimate_surface_spacing(
    surface: Surface,
    matrix: Optional[NDArray[np.float64]] = None,
    sample_limit: int = 200_000,
) -> float:
    """Estimate median stored-grid edge length in the mapped coordinate space."""

    assert surface.valid is not None
    distances: list[FloatArray] = []
    for axis in (0, 1):
        if axis == 0:
            edge_valid = surface.valid[:-1, :] & surface.valid[1:, :]
            a = (
                surface.x[:-1, :],
                surface.y[:-1, :],
                surface.z[:-1, :],
            )
            b = (
                surface.x[1:, :],
                surface.y[1:, :],
                surface.z[1:, :],
            )
        else:
            edge_valid = surface.valid[:, :-1] & surface.valid[:, 1:]
            a = (
                surface.x[:, :-1],
                surface.y[:, :-1],
                surface.z[:, :-1],
            )
            b = (
                surface.x[:, 1:],
                surface.y[:, 1:],
                surface.z[:, 1:],
            )

        indices = np.flatnonzero(edge_valid)
        if indices.size == 0:
            continue
        per_axis_limit = max(1, sample_limit // 2)
        if indices.size > per_axis_limit:
            take = np.linspace(
                0, indices.size - 1, num=per_axis_limit, dtype=np.int64
            )
            indices = indices[take]
        pa = np.column_stack(tuple(component.ravel()[indices] for component in a))
        pb = np.column_stack(tuple(component.ravel()[indices] for component in b))
        if matrix is not None:
            pa = apply_affine(pa, matrix)
            pb = apply_affine(pb, matrix)
        edge_distances = np.linalg.norm(pb - pa, axis=1)
        edge_distances = edge_distances[
            np.isfinite(edge_distances) & (edge_distances > 0)
        ]
        if edge_distances.size:
            distances.append(edge_distances)
    if not distances:
        raise ValueError(f"cannot estimate spacing for surface {surface.name!r}")
    return float(np.median(np.concatenate(distances)))


def automatic_max_distance(target: Surface) -> float:
    """Derive the matching radius from target spacing.

    Matching measures distance to source triangles, not source vertices.
    A denser source describes the surface more accurately; using its smaller
    spacing would shrink the radius and reject valid target matches.
    A much coarser source may need an explicit radius for triangulation error.
    """

    return max(1e-3, 0.75 * estimate_surface_spacing(target))


def _maximum_edge_length(
    surface: Surface,
    matrix: Optional[NDArray[np.float64]] = None,
) -> float:
    """Upper-bound the mapped stored-grid edge length over the whole surface.

    Unlike :func:`estimate_surface_spacing` this examines every valid edge
    (no sampling) because it feeds a completeness guarantee: stretched or
    folded TIFXYZ grids have edges far above the median. Affine mapping is
    bounded by the linear part's spectral norm, since
    ``|A(p) - A(q)| = |M (p - q)|``.
    """

    assert surface.valid is not None
    best = 0.0
    for axis in (0, 1):
        if axis == 0:
            edge_valid = surface.valid[:-1, :] & surface.valid[1:, :]
            dx = surface.x[1:, :] - surface.x[:-1, :]
            dy = surface.y[1:, :] - surface.y[:-1, :]
            dz = surface.z[1:, :] - surface.z[:-1, :]
        else:
            edge_valid = surface.valid[:, :-1] & surface.valid[:, 1:]
            dx = surface.x[:, 1:] - surface.x[:, :-1]
            dy = surface.y[:, 1:] - surface.y[:, :-1]
            dz = surface.z[:, 1:] - surface.z[:, :-1]
        lengths = np.sqrt(
            np.square(dx, dtype=np.float64)
            + np.square(dy, dtype=np.float64)
            + np.square(dz, dtype=np.float64)
        )[edge_valid]
        lengths = lengths[np.isfinite(lengths)]
        if lengths.size:
            best = max(best, float(lengths.max()))
    if best <= 0.0:
        raise ValueError(
            f"cannot bound edge length for surface {surface.name!r}"
        )
    if matrix is not None:
        linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
        best *= float(
            np.linalg.svd(linear, compute_uv=False)[0]
        )
    return best


def _closest_points_on_triangles(
    points: FloatArray,
    a: FloatArray,
    b: FloatArray,
    c: FloatArray,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return squared distances and barycentric weights for N point/triangle pairs."""

    p = np.asarray(points, dtype=np.float64)
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)
    count = p.shape[0]
    best_distance = np.full(count, np.inf, dtype=np.float64)
    best_bary = np.zeros((count, 3), dtype=np.float64)
    if count == 0:
        return best_distance, best_bary

    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    ax = np.ascontiguousarray(a64[:, 0])
    ay = np.ascontiguousarray(a64[:, 1])
    az = np.ascontiguousarray(a64[:, 2])
    bx = np.ascontiguousarray(b64[:, 0])
    by = np.ascontiguousarray(b64[:, 1])
    bz = np.ascontiguousarray(b64[:, 2])
    cx = np.ascontiguousarray(c64[:, 0])
    cy = np.ascontiguousarray(c64[:, 1])
    cz = np.ascontiguousarray(c64[:, 2])

    def consider_segment(
        sx: NDArray[np.float64],
        sy: NDArray[np.float64],
        sz: NDArray[np.float64],
        dx: NDArray[np.float64],
        dy: NDArray[np.float64],
        dz: NDArray[np.float64],
        length_sq: NDArray[np.float64],
        dot_ps: NDArray[np.float64],
        start_weights: Tuple[float, float, float],
        end_weights: Tuple[float, float, float],
    ) -> None:
        safe = length_sq > 1e-20
        safe_len_sq = np.where(safe, length_sq, 1.0)
        t = np.where(safe, dot_ps / safe_len_sq, 0.0)
        np.clip(t, 0.0, 1.0, out=t)
        rx = px - (sx + t * dx)
        ry = py - (sy + t * dy)
        rz = pz - (sz + t * dz)
        distance = rx * rx + ry * ry + rz * rz
        update = distance < best_distance
        if not np.any(update):
            return
        tu = t[update]
        one_minus_t = 1.0 - tu
        best_distance[update] = distance[update]
        best_bary[update, 0] = (
            one_minus_t * start_weights[0] + tu * end_weights[0]
        )
        best_bary[update, 1] = (
            one_minus_t * start_weights[1] + tu * end_weights[1]
        )
        best_bary[update, 2] = (
            one_minus_t * start_weights[2] + tu * end_weights[2]
        )

    abx = bx - ax
    aby = by - ay
    abz = bz - az
    d00 = abx * abx + aby * aby + abz * abz
    apx = px - ax
    apy = py - ay
    apz = pz - az
    d20 = apx * abx + apy * aby + apz * abz
    consider_segment(
        ax, ay, az, abx, aby, abz, d00, d20,
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    )

    bcx = cx - bx
    bcy = cy - by
    bcz = cz - bz
    bc_len_sq = bcx * bcx + bcy * bcy + bcz * bcz
    bc_dot = (px - bx) * bcx + (py - by) * bcy + (pz - bz) * bcz
    consider_segment(
        bx, by, bz, bcx, bcy, bcz, bc_len_sq, bc_dot,
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    )

    cax = ax - cx
    cay = ay - cy
    caz = az - cz
    d11 = cax * cax + cay * cay + caz * caz
    ca_dot = (px - cx) * cax + (py - cy) * cay + (pz - cz) * caz
    consider_segment(
        cx, cy, cz, cax, cay, caz, d11, ca_dot,
        (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
    )

    acx = cx - ax
    acy = cy - ay
    acz = cz - az
    d01 = abx * acx + aby * acy + abz * acz
    d21 = apx * acx + apy * acy + apz * acz
    denominator = d00 * d11 - d01 * d01
    nondegenerate = np.abs(denominator) > 1e-20
    safe_denom = np.where(nondegenerate, denominator, 1.0)
    v = np.where(nondegenerate, (d11 * d20 - d01 * d21) / safe_denom, 0.0)
    w = np.where(nondegenerate, (d00 * d21 - d01 * d20) / safe_denom, 0.0)
    u = 1.0 - v - w
    inside = nondegenerate & (u >= 0.0) & (v >= 0.0) & (w >= 0.0)
    if np.any(inside):
        idx = np.flatnonzero(inside)
        vi = v[idx]
        wi = w[idx]
        rx = px[idx] - (ax[idx] + vi * abx[idx] + wi * acx[idx])
        ry = py[idx] - (ay[idx] + vi * aby[idx] + wi * acy[idx])
        rz = pz[idx] - (az[idx] + vi * abz[idx] + wi * acz[idx])
        distance = rx * rx + ry * ry + rz * rz
        update = distance < best_distance[idx]
        if np.any(update):
            ui = idx[update]
            best_distance[ui] = distance[update]
            best_bary[ui, 0] = u[ui]
            best_bary[ui, 1] = v[ui]
            best_bary[ui, 2] = w[ui]
    return best_distance, best_bary


def _closest_points_on_quads(
    px: NDArray[np.float64],
    py: NDArray[np.float64],
    pz: NDArray[np.float64],
    x00: NDArray[np.float64],
    y00: NDArray[np.float64],
    z00: NDArray[np.float64],
    x10: NDArray[np.float64],
    y10: NDArray[np.float64],
    z10: NDArray[np.float64],
    x01: NDArray[np.float64],
    y01: NDArray[np.float64],
    z01: NDArray[np.float64],
    x11: NDArray[np.float64],
    y11: NDArray[np.float64],
    z11: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return squared distance and quad-local ``(row_offset, col_offset)``.

    Evaluates both triangles ``(p00, p10, p01)`` and ``(p10, p11, p01)`` in
    structure-of-arrays form without recomputing the shared diagonal
    ``(p10, p01)`` twice, preserving strict ``<`` tie-breaking between edges,
    interiors, and the two triangles.
    """

    count = px.shape[0]
    best_distance = np.full(count, np.inf, dtype=np.float64)
    best_u = np.zeros(count, dtype=np.float64)
    best_v = np.zeros(count, dtype=np.float64)
    if count == 0:
        return best_distance, best_u, best_v

    def consider_segment(
        sx: NDArray[np.float64],
        sy: NDArray[np.float64],
        sz: NDArray[np.float64],
        dx: NDArray[np.float64],
        dy: NDArray[np.float64],
        dz: NDArray[np.float64],
        length_sq: NDArray[np.float64],
        dot_ps: NDArray[np.float64],
        su: float,
        sv: float,
        eu: float,
        ev: float,
    ) -> None:
        safe = length_sq > 1e-20
        safe_len_sq = np.where(safe, length_sq, 1.0)
        t = np.where(safe, dot_ps / safe_len_sq, 0.0)
        np.clip(t, 0.0, 1.0, out=t)
        rx = px - (sx + t * dx)
        ry = py - (sy + t * dy)
        rz = pz - (sz + t * dz)
        distance = rx * rx + ry * ry + rz * rz
        update = distance < best_distance
        if not np.any(update):
            return
        tu = t[update]
        best_distance[update] = distance[update]
        if su == eu:
            best_u[update] = su
        elif su == 0.0 and eu == 1.0:
            best_u[update] = tu
        else:
            best_u[update] = 1.0 - tu
        if sv == ev:
            best_v[update] = sv
        elif sv == 0.0 and ev == 1.0:
            best_v[update] = tu
        else:
            best_v[update] = 1.0 - tu

    # Triangle 1: (p00, p10, p01) -> UV corners (0,0), (0,1), (1,0)
    ab1x = x10 - x00
    ab1y = y10 - y00
    ab1z = z10 - z00
    d00_1 = ab1x * ab1x + ab1y * ab1y + ab1z * ab1z
    ap1x = px - x00
    ap1y = py - y00
    ap1z = pz - z00
    d20_1 = ap1x * ab1x + ap1y * ab1y + ap1z * ab1z
    consider_segment(
        x00, y00, z00, ab1x, ab1y, ab1z, d00_1, d20_1,
        0.0, 0.0, 0.0, 1.0,
    )

    # Shared diagonal (p10, p01) -> UV (0,1) to (1,0); reused as ac2 in Tri 2.
    diag_x = x01 - x10
    diag_y = y01 - y10
    diag_z = z01 - z10
    d11_2 = diag_x * diag_x + diag_y * diag_y + diag_z * diag_z
    ap2x = px - x10
    ap2y = py - y10
    ap2z = pz - z10
    d21_2 = ap2x * diag_x + ap2y * diag_y + ap2z * diag_z
    consider_segment(
        x10, y10, z10, diag_x, diag_y, diag_z, d11_2, d21_2,
        0.0, 1.0, 1.0, 0.0,
    )

    ca1x = x00 - x01
    ca1y = y00 - y01
    ca1z = z00 - z01
    d11_1 = ca1x * ca1x + ca1y * ca1y + ca1z * ca1z
    ca1_dot = (px - x01) * ca1x + (py - y01) * ca1y + (pz - z01) * ca1z
    consider_segment(
        x01, y01, z01, ca1x, ca1y, ca1z, d11_1, ca1_dot,
        1.0, 0.0, 0.0, 0.0,
    )

    # Interior of Triangle 1
    ac1x = x01 - x00
    ac1y = y01 - y00
    ac1z = z01 - z00
    d01_1 = ab1x * ac1x + ab1y * ac1y + ab1z * ac1z
    d21_1 = ap1x * ac1x + ap1y * ac1y + ap1z * ac1z
    denom1 = d00_1 * d11_1 - d01_1 * d01_1
    nondeg1 = np.abs(denom1) > 1e-20
    safe_denom1 = np.where(nondeg1, denom1, 1.0)
    v1 = np.where(nondeg1, (d11_1 * d20_1 - d01_1 * d21_1) / safe_denom1, 0.0)
    w1 = np.where(nondeg1, (d00_1 * d21_1 - d01_1 * d20_1) / safe_denom1, 0.0)
    u1 = 1.0 - v1 - w1
    inside1 = nondeg1 & (u1 >= 0.0) & (v1 >= 0.0) & (w1 >= 0.0)
    if np.any(inside1):
        idx = np.flatnonzero(inside1)
        vi = v1[idx]
        wi = w1[idx]
        rx = px[idx] - (x00[idx] + vi * ab1x[idx] + wi * ac1x[idx])
        ry = py[idx] - (y00[idx] + vi * ab1y[idx] + wi * ac1y[idx])
        rz = pz[idx] - (z00[idx] + vi * ab1z[idx] + wi * ac1z[idx])
        distance = rx * rx + ry * ry + rz * rz
        update = distance < best_distance[idx]
        if np.any(update):
            ui = idx[update]
            best_distance[ui] = distance[update]
            best_u[ui] = w1[ui]
            best_v[ui] = v1[ui]

    # Triangle 2: (p10, p11, p01) -> UV corners (0,1), (1,1), (1,0)
    # Shared diagonal (p01, p10) was already evaluated above.
    ab2x = x11 - x10
    ab2y = y11 - y10
    ab2z = z11 - z10
    d00_2 = ab2x * ab2x + ab2y * ab2y + ab2z * ab2z
    d20_2 = ap2x * ab2x + ap2y * ab2y + ap2z * ab2z
    consider_segment(
        x10, y10, z10, ab2x, ab2y, ab2z, d00_2, d20_2,
        0.0, 1.0, 1.0, 1.0,
    )

    bc2x = x01 - x11
    bc2y = y01 - y11
    bc2z = z01 - z11
    bc2_len_sq = bc2x * bc2x + bc2y * bc2y + bc2z * bc2z
    bc2_dot = (px - x11) * bc2x + (py - y11) * bc2y + (pz - z11) * bc2z
    consider_segment(
        x11, y11, z11, bc2x, bc2y, bc2z, bc2_len_sq, bc2_dot,
        1.0, 1.0, 1.0, 0.0,
    )

    # Interior of Triangle 2 (reusing diag as ac2, d11_2, d21_2, ab2, d00_2, d20_2)
    d01_2 = ab2x * diag_x + ab2y * diag_y + ab2z * diag_z
    denom2 = d00_2 * d11_2 - d01_2 * d01_2
    nondeg2 = np.abs(denom2) > 1e-20
    safe_denom2 = np.where(nondeg2, denom2, 1.0)
    v2 = np.where(nondeg2, (d11_2 * d20_2 - d01_2 * d21_2) / safe_denom2, 0.0)
    w2 = np.where(nondeg2, (d00_2 * d21_2 - d01_2 * d20_2) / safe_denom2, 0.0)
    u2 = 1.0 - v2 - w2
    inside2 = nondeg2 & (u2 >= 0.0) & (v2 >= 0.0) & (w2 >= 0.0)
    if np.any(inside2):
        idx = np.flatnonzero(inside2)
        vi = v2[idx]
        wi = w2[idx]
        rx = px[idx] - (x10[idx] + vi * ab2x[idx] + wi * diag_x[idx])
        ry = py[idx] - (y10[idx] + vi * ab2y[idx] + wi * diag_y[idx])
        rz = pz[idx] - (z10[idx] + vi * ab2z[idx] + wi * diag_z[idx])
        distance = rx * rx + ry * ry + rz * rz
        update = distance < best_distance[idx]
        if np.any(update):
            ui = idx[update]
            best_distance[ui] = distance[update]
            best_u[ui] = v2[ui] + w2[ui]
            best_v[ui] = u2[ui] + v2[ui]

    return best_distance, best_u, best_v


_GRID_QUERY_BUCKET_EDGES = np.array(
    [16, 32, 64, 128, 256, 512, 1024, 2048, 4096], dtype=np.int64
)
_GRID_QUERY_MAX_SLOTS = 262_144
_QUAD_PROJECTION_CHUNK_SIZE = 65_536


_CELL_NEIGHBOR_OFFSETS = np.array(
    [
        (di, dj, dk)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        for dk in (-1, 0, 1)
    ],
    dtype=np.int64,
)


class GridVertexIndex:
    """Uniform 3D bucket index over near-uniformly spaced points.

    TIFXYZ stored grids have near-constant vertex spacing, so nearest-vertex
    search does not need a general KD-tree: bucketing the points into a
    uniform grid and scanning each query's 3x3x3 cell neighbourhood finds
    every point within ``cell_size`` of the query (the neighbourhood covers
    at least ``cell_size`` beyond the query's own cell along every axis).
    Queries in empty regions return no candidates instead of walking to a
    distant winding, which the distance threshold would reject anyway.
    """

    def __init__(self, points: FloatArray, cell_size: float) -> None:
        candidate_points = np.asarray(points, dtype=np.float64)
        if candidate_points.ndim != 2 or candidate_points.shape[1] != 3:
            raise ValueError(
                f"points must have shape (N, 3); got {candidate_points.shape}"
            )
        if candidate_points.shape[0] == 0:
            raise ValueError("cannot index zero points")
        if not math.isfinite(cell_size) or cell_size <= 0:
            raise ValueError(f"cell_size must be positive; got {cell_size}")
        self.count = int(candidate_points.shape[0])
        self.cell_size = float(cell_size)
        self.origin = candidate_points.min(axis=0)
        cells = np.floor(
            (candidate_points - self.origin) / self.cell_size
        ).astype(np.int64)
        self.grid_shape = tuple(int(v) for v in cells.max(axis=0) + 1)
        cell_ids = np.ravel_multi_index(
            (cells[:, 0], cells[:, 1], cells[:, 2]), self.grid_shape
        )
        self.order = np.argsort(cell_ids, kind="stable")
        self.sorted_cell_ids = cell_ids[self.order]
        self.sorted_points = candidate_points[self.order]
        self.sorted_x = np.ascontiguousarray(self.sorted_points[:, 0])
        self.sorted_y = np.ascontiguousarray(self.sorted_points[:, 1])
        self.sorted_z = np.ascontiguousarray(self.sorted_points[:, 2])
        (
            self.unique_cell_ids,
            self.cell_starts,
            self.cell_counts,
        ) = np.unique(
            self.sorted_cell_ids, return_index=True, return_counts=True
        )

    def query(
        self,
        points: FloatArray,
        k: int,
        chunk_size: int = 16_384,
        workers: int = -1,
    ) -> Tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Return ``(distances, indices)`` of up to ``k`` nearest candidates.

        Matches ``cKDTree.query`` conventions for missing neighbours: their
        index is ``self.count`` and their distance is ``inf``. Only points in
        the query's 3x3x3 cell neighbourhood are candidates.
        """

        if k < 1:
            raise ValueError("k must be positive")
        query = np.asarray(points, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != 3:
            raise ValueError(f"query points must be (N, 3); got {query.shape}")
        total = query.shape[0]
        distances = np.full((total, k), np.inf, dtype=np.float64)
        indices = np.full((total, k), self.count, dtype=np.int64)
        spans = [
            (start, min(total, start + max(1, chunk_size)))
            for start in range(0, total, max(1, chunk_size))
        ]
        max_workers = (
            os.cpu_count() or 1
            if workers < 0
            else max(1, int(workers))
        )
        if len(spans) <= 1 or max_workers <= 1:
            for start, end in spans:
                self._query_chunk(
                    query[start:end],
                    k,
                    distances[start:end],
                    indices[start:end],
                )
            return distances, indices
        # Chunks write to disjoint output slices; the large NumPy kernels
        # release the GIL, so threads parallelise like cKDTree's workers=-1.
        with ThreadPoolExecutor(max_workers=min(len(spans), max_workers)) as pool:
            futures = [
                pool.submit(
                    self._query_chunk,
                    query[start:end],
                    k,
                    distances[start:end],
                    indices[start:end],
                )
                for start, end in spans
            ]
            for future in futures:
                future.result()
        return distances, indices

    def _query_subbatch(
        self,
        chunk_x: NDArray[np.float64],
        chunk_y: NDArray[np.float64],
        chunk_z: NDArray[np.float64],
        sub_q: NDArray[np.int64],
        sub_starts: NDArray[np.int64],
        sub_counts: NDArray[np.int64],
        sub_per_query: NDArray[np.int64],
        k: int,
        distances_out: NDArray[np.float64],
        indices_out: NDArray[np.int64],
    ) -> None:
        sub_count = sub_q.size
        sub_width = int(sub_per_query.max(initial=0))
        if sub_width == 0:
            return

        range_ends = np.cumsum(sub_counts)
        candidate_total = int(range_ends[-1])
        flat = np.arange(candidate_total, dtype=np.int64)
        within_range = flat - np.repeat(range_ends - sub_counts, sub_counts)
        candidate_sorted = np.repeat(sub_starts, sub_counts) + within_range

        if sub_count == 1:
            q_idx = int(sub_q[0])
            dx = self.sorted_x[candidate_sorted] - chunk_x[q_idx]
            dy = self.sorted_y[candidate_sorted] - chunk_y[q_idx]
            dz = self.sorted_z[candidate_sorted] - chunk_z[q_idx]
            distance_sq = dx * dx + dy * dy + dz * dz
            if sub_width > k:
                keep = np.argpartition(distance_sq, k - 1)[:k]
                selected_distance = distance_sq[keep]
                selected_index = self.order[candidate_sorted[keep]]
            else:
                selected_distance = distance_sq
                selected_index = self.order[candidate_sorted]
            cols = selected_distance.size
            distances_out[q_idx, :cols] = np.sqrt(selected_distance)
            indices_out[q_idx, :cols] = selected_index
            return

        query_ends = np.cumsum(sub_per_query)
        local_query = np.repeat(
            np.arange(sub_count, dtype=np.int64), sub_per_query
        )
        column = flat - np.repeat(query_ends - sub_per_query, sub_per_query)
        orig_query = sub_q[local_query]

        dx = self.sorted_x[candidate_sorted] - chunk_x[orig_query]
        dy = self.sorted_y[candidate_sorted] - chunk_y[orig_query]
        dz = self.sorted_z[candidate_sorted] - chunk_z[orig_query]
        distance_sq = dx * dx + dy * dy + dz * dz

        padded_distance = np.full(
            (sub_count, sub_width), np.inf, dtype=np.float64
        )
        padded_index = np.full(
            (sub_count, sub_width), self.count, dtype=np.int64
        )
        padded_distance[local_query, column] = distance_sq
        padded_index[local_query, column] = self.order[candidate_sorted]

        if sub_width > k:
            keep = np.argpartition(padded_distance, k - 1, axis=1)[:, :k]
            selected_distance = np.take_along_axis(padded_distance, keep, 1)
            selected_index = np.take_along_axis(padded_index, keep, 1)
        else:
            selected_distance = padded_distance
            selected_index = padded_index
        found = np.isfinite(selected_distance)
        columns = selected_distance.shape[1]
        sub_dist = np.full((sub_count, columns), np.inf, dtype=np.float64)
        sub_idx = np.full((sub_count, columns), self.count, dtype=np.int64)
        sub_dist[found] = np.sqrt(selected_distance[found])
        sub_idx[found] = selected_index[found]
        distances_out[sub_q, :columns] = sub_dist
        indices_out[sub_q, :columns] = sub_idx

    def _query_chunk(
        self,
        chunk: NDArray[np.float64],
        k: int,
        distances_out: NDArray[np.float64],
        indices_out: NDArray[np.int64],
    ) -> None:
        count = chunk.shape[0]
        if count == 0:
            return
        grid_shape = np.asarray(self.grid_shape, dtype=np.int64)
        cell_float = np.floor((chunk - self.origin) / self.cell_size)
        # Non-finite or absurdly distant queries must not wrap during the
        # int64 cast; anything outside [-2, shape + 1] has no candidates.
        cell_float = np.where(np.isfinite(cell_float), cell_float, -10.0)
        cells = np.clip(cell_float, -2.0, grid_shape + 1.0).astype(np.int64)

        neighbors = cells[:, None, :] + _CELL_NEIGHBOR_OFFSETS[None, :, :]
        in_grid = np.all(
            (neighbors >= 0) & (neighbors < grid_shape[None, None, :]), axis=2
        )
        safe = np.clip(neighbors, 0, grid_shape[None, None, :] - 1)
        ids = np.ravel_multi_index(
            (safe[..., 0], safe[..., 1], safe[..., 2]), self.grid_shape
        ).ravel()

        unique_ids = self.unique_cell_ids
        pos = np.searchsorted(unique_ids, ids, side="left")
        matched = in_grid.ravel() & (pos < unique_ids.size)
        if np.any(matched):
            matched_idx = np.flatnonzero(matched)
            matched[matched_idx] = (
                unique_ids[pos[matched_idx]] == ids[matched_idx]
            )
        safe_pos = np.where(matched, pos, 0)
        starts_2d = np.where(
            matched, self.cell_starts[safe_pos], 0
        ).reshape(count, 27)
        counts_2d = np.where(
            matched, self.cell_counts[safe_pos], 0
        ).reshape(count, 27)
        per_query = counts_2d.sum(axis=1)
        max_width = int(per_query.max(initial=0))
        if max_width == 0:
            return

        chunk_x = np.ascontiguousarray(chunk[:, 0])
        chunk_y = np.ascontiguousarray(chunk[:, 1])
        chunk_z = np.ascontiguousarray(chunk[:, 2])

        active = np.flatnonzero(per_query > 0)
        active_counts = per_query[active]
        if active.size * max_width <= _GRID_QUERY_MAX_SLOTS and max_width <= 64:
            self._query_subbatch(
                chunk_x,
                chunk_y,
                chunk_z,
                active,
                starts_2d[active].ravel(),
                counts_2d[active].ravel(),
                active_counts,
                k,
                distances_out,
                indices_out,
            )
            return

        # Bucket queries by candidate count so rare dense outliers cannot
        # inflate the padded (sub_count, sub_width) matrix for normal queries,
        # and sub-batch each bucket to bound working memory.
        bucket_ids = np.searchsorted(
            _GRID_QUERY_BUCKET_EDGES, active_counts, side="left"
        )
        for bucket in np.unique(bucket_ids):
            in_bucket = active[bucket_ids == bucket]
            bucket_width = int(per_query[in_bucket].max())
            step = max(1, _GRID_QUERY_MAX_SLOTS // bucket_width)
            for start in range(0, in_bucket.size, step):
                sub_q = in_bucket[start : start + step]
                self._query_subbatch(
                    chunk_x,
                    chunk_y,
                    chunk_z,
                    sub_q,
                    starts_2d[sub_q].ravel(),
                    counts_2d[sub_q].ravel(),
                    per_query[sub_q],
                    k,
                    distances_out,
                    indices_out,
                )


class SurfaceMapper:
    """Nearest-triangle lookup from target XYZ points to source grid UV."""

    def __init__(
        self,
        source: Surface,
        affine: Optional[NDArray[np.float64]] = None,
        nearest_vertices: int = 8,
        vertex_index: str = "kdtree",
        index_max_distance: Optional[float] = None,
    ) -> None:
        if nearest_vertices < 1:
            raise ValueError("nearest_vertices must be positive")
        if vertex_index not in {"grid", "kdtree"}:
            raise ValueError(
                f"vertex_index must be 'grid' or 'kdtree'; got {vertex_index!r}"
            )
        self.source = source
        self.affine = (
            np.eye(4, dtype=np.float64)
            if affine is None
            else np.asarray(affine, dtype=np.float64)
        )
        self.nearest_vertices = int(nearest_vertices)
        self.vertex_index = vertex_index

        assert source.valid is not None
        self.valid_flat = np.flatnonzero(source.valid)
        if self.valid_flat.size == 0:
            raise ValueError(f"source surface {source.name!r} has no valid points")
        source_points = np.column_stack(
            (
                source.x.ravel()[self.valid_flat],
                source.y.ravel()[self.valid_flat],
                source.z.ravel()[self.valid_flat],
            )
        )
        transformed = apply_affine(source_points, self.affine)
        self.tree: Optional[cKDTree] = None
        self.grid_index: Optional[GridVertexIndex] = None
        self.index_guaranteed_distance = math.inf
        if vertex_index == "kdtree":
            self.tree = cKDTree(
                transformed, compact_nodes=True, balanced_tree=True, leafsize=32
            )
        else:
            try:
                spacing = estimate_surface_spacing(source, self.affine)
                max_edge = _maximum_edge_length(source, self.affine)
            except ValueError:
                # Without a single valid stored-grid edge no quad can map
                # anywhere, so any bucket size is correct; keep construction
                # usable with a bounding-box heuristic.
                extent = transformed.max(axis=0) - transformed.min(axis=0)
                spacing = max(
                    1e-6,
                    float(np.max(extent))
                    / max(1.0, transformed.shape[0] ** (1.0 / 3.0)),
                )
                max_edge = spacing
            if index_max_distance is None:
                index_max_distance = 0.75 * spacing
            self.index_guaranteed_distance = float(index_max_distance)
            # A triangle whose closest point is within the acceptance
            # distance has all vertices within that distance plus one quad
            # diagonal. The diagonal is bounded by two edges, so use the
            # true maximum edge length — stretched or folded grids exceed
            # the median spacing by large factors.
            cell_size = self.index_guaranteed_distance + 2.0 * max_edge
            self.grid_index = GridVertexIndex(transformed, cell_size)

        height, width = source.shape
        self.tx = np.full((height, width), np.nan, dtype=np.float64)
        self.ty = np.full((height, width), np.nan, dtype=np.float64)
        self.tz = np.full((height, width), np.nan, dtype=np.float64)
        self.tx.ravel()[self.valid_flat] = transformed[:, 0]
        self.ty.ravel()[self.valid_flat] = transformed[:, 1]
        self.tz.ravel()[self.valid_flat] = transformed[:, 2]

    def locate(
        self,
        points: FloatArray,
        max_distance: float,
        query_workers: int = -1,
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        BoolArray,
        NDArray[np.float64],
    ]:
        """Map target XYZ points to source ``(row, col)`` grid coordinates.

        ``query_workers`` bounds the KDTree query's internal threads; callers
        that already parallelise across batches should pass 1 to avoid
        oversubscription.
        """

        query = np.asarray(points, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != 3:
            raise ValueError(f"query points must be (N, 3); got {query.shape}")
        count = query.shape[0]
        best_distance_sq = np.full(count, np.inf, dtype=np.float64)
        best_row = np.full(count, np.nan, dtype=np.float64)
        best_col = np.full(count, np.nan, dtype=np.float64)
        if count == 0:
            return (
                best_row,
                best_col,
                np.zeros(0, dtype=bool),
                np.full(0, np.inf, dtype=np.float64),
            )

        k = min(self.nearest_vertices, self.valid_flat.size)
        if self.grid_index is not None:
            if (
                math.isfinite(max_distance)
                and max_distance > self.index_guaranteed_distance * (1 + 1e-9)
            ):
                raise ValueError(
                    f"max_distance {max_distance} exceeds the grid vertex "
                    "index guarantee "
                    f"{self.index_guaranteed_distance}; construct the "
                    "SurfaceMapper with index_max_distance=max_distance or "
                    "vertex_index='kdtree'"
                )
            _, neighbor_indices = self.grid_index.query(
                query, k=k, workers=query_workers
            )
        else:
            assert self.tree is not None
            _, neighbor_indices = self.tree.query(
                query,
                k=k,
                workers=query_workers,
            )
        if neighbor_indices.ndim == 1:
            neighbor_indices = neighbor_indices[:, None]

        source_height, source_width = self.source.shape
        assert self.source.valid is not None

        # Neighboring vertices share quads; evaluate each (query, quad) pair once.
        neighbor_exists = neighbor_indices < self.valid_flat.size
        safe_neighbors = np.where(neighbor_exists, neighbor_indices, 0)
        flat = self.valid_flat[safe_neighbors]
        vertex_rows = (flat // source_width).astype(np.int64)
        vertex_cols = (flat % source_width).astype(np.int64)
        offset_rows = np.array([-1, -1, 0, 0], dtype=np.int64)
        offset_cols = np.array([-1, 0, -1, 0], dtype=np.int64)
        cell_rows = vertex_rows[:, :, None] + offset_rows[None, None, :]
        cell_cols = vertex_cols[:, :, None] + offset_cols[None, None, :]
        cell_exists = (
            neighbor_exists[:, :, None]
            & (cell_rows >= 0)
            & (cell_cols >= 0)
            & (cell_rows < source_height - 1)
            & (cell_cols < source_width - 1)
        )
        cell_ids = np.where(
            cell_exists, cell_rows * (source_width - 1) + cell_cols, -1
        ).reshape(count, -1)
        cell_ids.sort(axis=1)
        keep = cell_ids >= 0
        keep[:, 1:] &= cell_ids[:, 1:] != cell_ids[:, :-1]

        pair_query, pair_slot = np.nonzero(keep)
        if pair_query.size:
            pair_cell = cell_ids[pair_query, pair_slot]
            cell_row = pair_cell // (source_width - 1)
            cell_col = pair_cell % (source_width - 1)
            quad_valid = (
                self.source.valid[cell_row, cell_col]
                & self.source.valid[cell_row, cell_col + 1]
                & self.source.valid[cell_row + 1, cell_col]
                & self.source.valid[cell_row + 1, cell_col + 1]
            )
            pair_query = pair_query[quad_valid]
            cell_row = cell_row[quad_valid]
            cell_col = cell_col[quad_valid]
        if pair_query.size:
            query_x = np.ascontiguousarray(query[:, 0])
            query_y = np.ascontiguousarray(query[:, 1])
            query_z = np.ascontiguousarray(query[:, 2])
            tx = self.tx
            ty = self.ty
            tz = self.tz
            total_pairs = pair_query.size
            for start in range(0, total_pairs, _QUAD_PROJECTION_CHUNK_SIZE):
                end = min(total_pairs, start + _QUAD_PROJECTION_CHUNK_SIZE)
                cq = pair_query[start:end]
                cr = cell_row[start:end]
                cc = cell_col[start:end]
                cr1 = cr + 1
                cc1 = cc + 1

                chunk_dist, chunk_u, chunk_v = _closest_points_on_quads(
                    query_x[cq],
                    query_y[cq],
                    query_z[cq],
                    tx[cr, cc],
                    ty[cr, cc],
                    tz[cr, cc],
                    tx[cr, cc1],
                    ty[cr, cc1],
                    tz[cr, cc1],
                    tx[cr1, cc],
                    ty[cr1, cc],
                    tz[cr1, cc],
                    tx[cr1, cc1],
                    ty[cr1, cc1],
                    tz[cr1, cc1],
                )

                # pair_query is non-decreasing, so each query forms a contiguous
                # run within the chunk; reduceat finds the exact per-query min,
                # and strict '<' across chunks preserves first-occurrence order.
                group_starts = np.flatnonzero(
                    np.r_[True, cq[1:] != cq[:-1]]
                )
                min_dist = np.minimum.reduceat(chunk_dist, group_starts)
                group_counts = np.diff(np.r_[group_starts, cq.size])
                min_indices = np.flatnonzero(
                    chunk_dist == np.repeat(min_dist, group_counts)
                )
                if min_indices.size:
                    min_queries = cq[min_indices]
                    first_min = np.r_[
                        True, min_queries[1:] != min_queries[:-1]
                    ]
                    selected = min_indices[first_min]
                    chosen = cq[selected]
                    sel_dist = chunk_dist[selected]
                    better = sel_dist < best_distance_sq[chosen]
                    if np.any(better):
                        b_sel = selected[better]
                        b_chosen = chosen[better]
                        best_distance_sq[b_chosen] = sel_dist[better]
                        best_row[b_chosen] = cr[b_sel] + chunk_u[b_sel]
                        best_col[b_chosen] = cc[b_sel] + chunk_v[b_sel]

        accepted = best_distance_sq <= max_distance * max_distance
        distances = np.sqrt(best_distance_sq)
        distances[~accepted] = np.inf
        return best_row, best_col, accepted, distances

    def build_target_uv_map(
        self,
        target: Surface,
        max_distance: float,
        query_batch_size: int = 65_536,
        progress: Optional[Callable[[int, int], None]] = None,
        workers: Optional[int] = None,
    ) -> Tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        BoolArray,
    ]:
        """Map target stored-grid vertices to source stored-grid coordinates.

        Batches run on ``workers`` threads (default: all cores); each batch
        writes a disjoint slice of the output fields, so results are
        identical to the serial order regardless of thread count.
        """

        if query_batch_size <= 0:
            raise ValueError("query_batch_size must be positive")
        assert target.valid is not None
        target_valid_flat = np.flatnonzero(target.valid)
        target_height, target_width = target.shape
        mapped_rows = np.full(target.shape, np.nan, dtype=np.float32)
        mapped_cols = np.full(target.shape, np.nan, dtype=np.float32)
        mapped_distances = np.full(target.shape, np.inf, dtype=np.float32)
        mapped_valid = np.zeros(target.shape, dtype=bool)
        batch_count = max(
            1, math.ceil(target_valid_flat.size / query_batch_size)
        )
        worker_count = _resolve_worker_count(workers, batch_count)

        target_x_flat = target.x.ravel()
        target_y_flat = target.y.ravel()
        target_z_flat = target.z.ravel()
        mapped_rows_flat = mapped_rows.ravel()
        mapped_cols_flat = mapped_cols.ravel()
        mapped_distances_flat = mapped_distances.ravel()
        mapped_valid_flat = mapped_valid.ravel()

        def process_batch(start: int) -> None:
            indices = target_valid_flat[start : start + query_batch_size]
            points = np.column_stack(
                (
                    target_x_flat[indices],
                    target_y_flat[indices],
                    target_z_flat[indices],
                )
            )
            rows, cols, accepted, distances = self.locate(
                points,
                max_distance=max_distance,
                query_workers=1 if worker_count > 1 else -1,
            )
            accepted_indices = indices[accepted]
            mapped_rows_flat[accepted_indices] = rows[accepted].astype(
                np.float32
            )
            mapped_cols_flat[accepted_indices] = cols[accepted].astype(
                np.float32
            )
            mapped_distances_flat[accepted_indices] = distances[
                accepted
            ].astype(np.float32)
            mapped_valid_flat[accepted_indices] = True

        completed = 0

        def on_batch_done(_: None) -> None:
            nonlocal completed
            completed += 1
            if progress is not None:
                progress(completed, batch_count)

        _run_ordered(
            process_batch,
            range(0, target_valid_flat.size, query_batch_size),
            worker_count,
            on_result=on_batch_done,
        )

        # Keep shape references explicit for static checkers and catch accidental
        # ravel/indexing mistakes during future refactors.
        assert mapped_rows.shape == (target_height, target_width)
        return mapped_rows, mapped_cols, mapped_distances, mapped_valid

    def _points_at(
        self, rows: NDArray[np.int64], cols: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        return np.column_stack(
            (self.tx[rows, cols], self.ty[rows, cols], self.tz[rows, cols])
        )


def iter_tiles(
    shape: Tuple[int, int], tile_size: int
) -> Iterator[Tuple[int, int, int, int]]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    height, width = shape
    for row_start in range(0, height, tile_size):
        row_end = min(height, row_start + tile_size)
        for col_start in range(0, width, tile_size):
            col_end = min(width, col_start + tile_size)
            yield row_start, row_end, col_start, col_end



def _fill_uv_field(
    rows: NDArray[np.float32],
    cols: NDArray[np.float32],
    valid: BoolArray,
    smoothing_iterations: int = 64,
) -> Tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    BoolArray,
    NDArray[np.float64],
]:
    """Fill UV gaps from nearest valid vertices, then smooth only the gaps.

    Start each gap at its nearest measured value, then use Jacobi relaxation
    to smooth the filled region while keeping measured vertices fixed.
    Returns float64 row/column fields, the filled mask, and distances to
    measured vertices in grid cells. Callers use distances to limit filling.
    """

    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("cannot fill a UV field with no valid vertices")
    fill_mask = ~valid
    filled_rows = np.asarray(rows, dtype=np.float64).copy()
    filled_cols = np.asarray(cols, dtype=np.float64).copy()
    if not fill_mask.any():
        return (
            filled_rows,
            filled_cols,
            fill_mask,
            np.zeros(valid.shape, dtype=np.float64),
        )
    # Nearest valid vertex of every grid cell, and its distance.
    nearest_valid = A.DistanceTransform(mode="outside", indices="_nearest", implicit_background=True)({"mask": valid[None]})
    anchor_distance = np.asarray(nearest_valid["mask_sdt"][0], dtype=np.float64)
    nearest = nearest_valid["mask_nearest"]
    filled_rows = filled_rows[tuple(nearest)]
    filled_cols = filled_cols[tuple(nearest)]
    for _ in range(max(0, smoothing_iterations)):
        for field in (filled_rows, filled_cols):
            padded = np.pad(field, 1, mode="edge")
            neighbours = 0.25 * (
                padded[:-2, 1:-1]
                + padded[2:, 1:-1]
                + padded[1:-1, :-2]
                + padded[1:-1, 2:]
            )
            field[fill_mask] = neighbours[fill_mask]
    return filled_rows, filled_cols, fill_mask, anchor_distance


def _content_anchor_distance(
    rows: NDArray[np.float32],
    cols: NDArray[np.float32],
    valid: BoolArray,
    labels: Sequence[NDArray],
    label_validity: Optional[BoolArray],
    source_shape: Tuple[int, int],
    label_shape: Tuple[int, int],
    label_offset_yx: Tuple[float, float],
) -> NDArray[np.float64]:
    """Return grid-cell distances to matches with nonzero annotation.

    Anchoring on annotation rather than all matches keeps filled labels near
    observed content. Any label in the pass can supply an anchor; with none,
    return infinity. Nearby wrong matches can still fall within the limit,
    so this distance cannot distinguish seam gaps from mesh mismatch.
    """

    valid = np.asarray(valid, dtype=bool)
    source_height, source_width = source_shape
    label_height, label_width = label_shape
    # NaNs at invalid vertices would trip the integer cast; the mask below
    # discards them either way.
    safe_rows = np.where(valid, np.asarray(rows, dtype=np.float64), 0.0)
    safe_cols = np.where(valid, np.asarray(cols, dtype=np.float64), 0.0)
    label_rows = np.floor(
        safe_rows * label_height / source_height - label_offset_yx[0]
    ).astype(np.int64)
    label_cols = np.floor(
        safe_cols * label_width / source_width - label_offset_yx[1]
    ).astype(np.int64)
    in_range = (
        valid
        & (label_rows >= 0)
        & (label_rows < label_height)
        & (label_cols >= 0)
        & (label_cols < label_width)
    )
    sample_rows = label_rows[in_range]
    sample_cols = label_cols[in_range]
    content = np.zeros(sample_rows.shape, dtype=bool)
    for item in labels:
        content |= np.asarray(item)[sample_rows, sample_cols] != 0
    if label_validity is not None:
        content &= label_validity[sample_rows, sample_cols]
    anchor = np.zeros(valid.shape, dtype=bool)
    anchor[in_range] = content
    if not anchor.any():
        return np.full(valid.shape, np.inf, dtype=np.float64)
    return np.asarray(
        A.DistanceTransform(mode="outside", implicit_background=True)(anchor[None])[0],
        dtype=np.float64,
    )


def transfer_array(
    source: Surface,
    target: Surface,
    source_label: NDArray,
    output_shape: Optional[Sequence[int]] = None,
    affine: Optional[NDArray[np.float64]] = None,
    max_distance: Optional[float] = None,
    nearest_vertices: int = 8,
    tile_size: int = 256,
    fill_value: int | float = 0,
    output: Optional[NDArray] = None,
    valid_output: Optional[NDArray[np.uint8]] = None,
    distance_output: Optional[NDArray[np.float32]] = None,
    query_batch_size: int = 65_536,
    progress: Optional[Callable[[int, int], None]] = None,
    source_validity: Optional[NDArray] = None,
    label_offset_yx: Tuple[float, float] = (0.0, 0.0),
    vertex_index: str = "kdtree",
    fill_seams: bool = False,
    max_seam_distance: float = DEFAULT_MAX_SEAM_DISTANCE,
    seam_anchor: str = "matched",
    seam_anchor_distance_output: Optional[NDArray[np.float32]] = None,
    workers: Optional[int] = None,
    uv_cache: Optional[str | Path] = None,
    additional_source_labels: Optional[Sequence[NDArray]] = None,
    additional_outputs: Optional[Sequence[NDArray]] = None,
    materialize_output: bool = True,
    rasterizer: str = "auto",
    tile_callback: Optional[
        Callable[
            [
                Tuple[int, int, int, int],
                Sequence[NDArray],
                NDArray[np.uint8],
            ],
            None,
        ]
    ] = None,
) -> Tuple[
    Optional[NDArray],
    Optional[NDArray[np.uint8]],
    Optional[NDArray[np.float32]],
    MappingStats,
]:
    """Transfer a complete 2D categorical label image between surfaces.

    Output arrays may be disk-backed memmaps. ``workers`` writes disjoint
    regions; statistics accumulate in submission order for deterministic output.
    ``uv_cache`` stores geometry mappings independently of label values, so
    multiple labels can reuse them. Changed surfaces or parameters invalidate it.

    ``label_offset_yx`` maps label pixel ``(i, j)`` to source canvas position
    ``(i + dy, j + dx)`` in label pixels. Out-of-bounds samples are invalid.

    ``fill_seams`` continues the mapping into gaps, marked as validity 128
    rather than measured validity 255. ``max_seam_distance`` limits reach in
    target vertices; ``math.inf`` disables it. ``seam_anchor`` uses all matches
    ("matched") or matches with nonzero annotation in any label ("content").
    Neither mode corrects mesh mismatch. ``seam_anchor_distance_output`` must
    be float32 with the target stored-grid shape and receives grid-cell distances.

    With ``materialize_output=False``, ``tile_callback`` receives
    ``(bounds, labels, validity)`` in row-major order without full output arrays.
    ``rasterizer="auto"`` uses vc_reader with prepared surface geometry.
    """

    label = np.asarray(source_label)
    if label.ndim != 2:
        raise ValueError(f"source label must be 2D; got shape {label.shape}")
    extra_labels = [
        np.asarray(item) for item in (additional_source_labels or ())
    ]
    if any(item.shape != label.shape for item in extra_labels):
        raise ValueError("all source labels must have the same 2D shape")
    if additional_outputs is None:
        extra_outputs: list[NDArray] = []
    else:
        extra_outputs = list(additional_outputs)
    if materialize_output and len(extra_outputs) != len(extra_labels):
        raise ValueError(
            "additional_outputs must contain one array per additional label"
        )
    if not materialize_output:
        if tile_callback is None:
            raise ValueError(
                "tile_callback is required when materialize_output is false"
            )
        if output is not None or valid_output is not None or extra_outputs:
            raise ValueError(
                "full output arrays cannot be supplied when streaming tiles"
            )
        if distance_output is not None:
            raise ValueError(
                "distance output is not supported by the tile streaming path"
            )
    all_labels = [label] + extra_labels
    propagated_validity = (
        None
        if source_validity is None
        else np.asarray(source_validity, dtype=bool)
    )
    if (
        propagated_validity is not None
        and propagated_validity.shape != label.shape
    ):
        raise ValueError(
            "source validity shape must match source label shape; "
            f"got {propagated_validity.shape} and {label.shape}"
        )
    # Pixels the previous stage seam-filled (value 128) must stay 128 in
    # this stage's output even when the mapping here is measured:
    # interpolated provenance survives the whole chain.
    source_validity_values = (
        None
        if source_validity is None
        else np.asarray(source_validity, dtype=np.uint8)
    )
    resolved_shape = infer_output_shape(
        source, label.shape, target, explicit_shape=output_shape
    )
    if not materialize_output:
        output = None
    elif output is None:
        output = np.full(resolved_shape, fill_value, dtype=label.dtype)
    elif output.shape != resolved_shape or output.dtype != label.dtype:
        raise ValueError(
            f"output must have shape {resolved_shape} and dtype {label.dtype}; "
            f"got shape={output.shape}, dtype={output.dtype}"
        )
    for index, (extra_label, extra_output) in enumerate(
        zip(extra_labels, extra_outputs)
    ):
        if (
            extra_output.shape != resolved_shape
            or extra_output.dtype != extra_label.dtype
        ):
            raise ValueError(
                f"additional output {index} must have shape {resolved_shape} "
                f"and dtype {extra_label.dtype}; got "
                f"shape={extra_output.shape}, dtype={extra_output.dtype}"
            )
    if not materialize_output:
        valid_output = None
    elif valid_output is None:
        valid_output = np.zeros(resolved_shape, dtype=np.uint8)
    elif valid_output.shape != resolved_shape:
        raise ValueError("valid output shape does not match resolved output shape")
    if distance_output is not None and distance_output.shape != resolved_shape:
        raise ValueError("distance output shape does not match resolved output shape")

    effective_affine = (
        np.eye(4, dtype=np.float64) if affine is None else affine
    )
    if max_distance is None:
        max_distance = automatic_max_distance(target)
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError(f"max_distance must be positive; got {max_distance}")

    mapper = SurfaceMapper(
        source,
        affine=effective_affine,
        nearest_vertices=nearest_vertices,
        vertex_index=vertex_index,
        index_max_distance=max_distance,
    )
    stats = MappingStats()
    source_height, source_width = source.shape
    label_height, label_width = label.shape

    tiles = list(iter_tiles(resolved_shape, tile_size))
    assert target.valid is not None
    target_vertex_count = int(target.valid.sum())
    mapping_batches = max(1, math.ceil(target_vertex_count / query_batch_size))
    progress_offset = 0

    def mapping_progress(complete: int, total: int) -> None:
        if progress is not None:
            progress(complete, mapping_batches + len(tiles))

    cache_meta = json.dumps(
        {
            "source_stored_shape": list(source.shape),
            "target_stored_shape": list(target.shape),
            "source_fingerprint": _surface_coordinate_fingerprint(
                source.x, source.y, source.z
            ),
            "target_fingerprint": _surface_coordinate_fingerprint(
                target.x, target.y, target.z
            ),
            "affine": np.asarray(effective_affine, dtype=np.float64)
            .ravel()
            .tolist(),
            "max_distance": float(max_distance),
            "nearest_vertices": int(nearest_vertices),
        },
        sort_keys=True,
    )
    uv_cache_path = None if uv_cache is None else Path(uv_cache)
    cached_uv = None
    if uv_cache_path is not None and uv_cache_path.exists():
        with np.load(uv_cache_path, allow_pickle=False) as data:
            if str(data["meta"]) == cache_meta:
                cached_uv = (
                    np.asarray(data["rows"], dtype=np.float32),
                    np.asarray(data["cols"], dtype=np.float32),
                    np.asarray(data["valid"], dtype=bool),
                )
            else:
                print(
                    f"UV cache {uv_cache_path} does not match this "
                    "surface pair / matching configuration; recomputing"
                )
    if cached_uv is not None:
        uv_rows, uv_cols, uv_valid = cached_uv
        mapping_progress(mapping_batches, mapping_batches)
    else:
        uv_rows, uv_cols, _, uv_valid = mapper.build_target_uv_map(
            target,
            max_distance=max_distance,
            query_batch_size=query_batch_size,
            progress=mapping_progress,
            workers=workers,
        )
        if uv_cache_path is not None:
            # Unique per writer: concurrent jobs sharing a cache path must
            # not clobber each other's partial file (os.replace stays the
            # atomic publish step; last writer wins with identical content).
            temporary = uv_cache_path.with_name(
                f"{uv_cache_path.name}.partial.{os.getpid()}"
            )
            with open(temporary, "wb") as handle:
                np.savez(
                    handle,
                    rows=uv_rows,
                    cols=uv_cols,
                    valid=uv_valid,
                    meta=cache_meta,
                )
            os.replace(temporary, uv_cache_path)
    progress_offset = mapping_batches

    filled_uv_rows: Optional[NDArray[np.float64]] = None
    filled_uv_cols: Optional[NDArray[np.float64]] = None
    filled_uv_anchor_distance: Optional[NDArray[np.float64]] = None
    seam_limit = float(max_seam_distance)
    if not seam_limit > 0.0:
        raise ValueError(
            f"max_seam_distance must be positive; got {max_seam_distance}"
        )
    if seam_anchor not in ("matched", "content"):
        raise ValueError(
            f"seam_anchor must be 'matched' or 'content'; got {seam_anchor!r}"
        )
    if seam_anchor_distance_output is not None:
        if not fill_seams:
            raise ValueError(
                "seam_anchor_distance_output requires fill_seams"
            )
        if seam_anchor_distance_output.dtype != np.float32:
            raise ValueError(
                "seam_anchor_distance_output must be float32; got "
                f"{seam_anchor_distance_output.dtype}"
            )
        if seam_anchor_distance_output.shape != uv_valid.shape:
            raise ValueError(
                "seam_anchor_distance_output must match the target stored "
                f"grid shape {uv_valid.shape}; got "
                f"{seam_anchor_distance_output.shape}"
            )
    if fill_seams:
        (
            filled_uv_rows,
            filled_uv_cols,
            _,
            anchor_distance,
        ) = _fill_uv_field(uv_rows, uv_cols, uv_valid)
        if seam_anchor == "content":
            anchor_distance = _content_anchor_distance(
                uv_rows,
                uv_cols,
                uv_valid,
                all_labels,
                propagated_validity,
                (source_height, source_width),
                (label_height, label_width),
                label_offset_yx,
            )
        if math.isfinite(seam_limit):
            filled_uv_anchor_distance = anchor_distance
        if seam_anchor_distance_output is not None:
            seam_anchor_distance_output[...] = anchor_distance

    from .native import NativeRasterizer, resolve_rasterizer

    resolve_rasterizer(rasterizer)
    native_rasterizer = NativeRasterizer(
        target_fields=(target.x, target.y, target.z),
        target_valid=target.valid,
        uv_rows=uv_rows,
        uv_cols=uv_cols,
        uv_valid=uv_valid,
        source_fields=(mapper.tx, mapper.ty, mapper.tz),
        source_valid=mapper.source.valid,
        label_shape=label.shape,
        output_shape=resolved_shape,
        label_offset_yx=label_offset_yx,
        max_distance=max_distance,
        filled_uv_rows=filled_uv_rows,
        filled_uv_cols=filled_uv_cols,
        filled_uv_anchor_distance=filled_uv_anchor_distance,
        max_seam_distance=seam_limit,
        source_validity=source_validity_values,
    )
    native_flat_labels = [current_label.ravel() for current_label in all_labels]

    def process_tile(
        tile: Tuple[int, int, int, int],
    ) -> Tuple[
        int,
        int,
        NDArray[np.float64],
        int,
        int,
        int,
        Tuple[int, int, int, int],
        Optional[list[NDArray]],
        Optional[NDArray[np.uint8]],
    ]:
        row_start, row_end, col_start, col_end = tile
        native = native_rasterizer.rasterize(tile)
        tile_shape = row_end - row_start, col_end - col_start
        if materialize_output:
            assert output is not None
            assert valid_output is not None
            tile_label = output[row_start:row_end, col_start:col_end]
            tile_labels = [tile_label] + [
                item[row_start:row_end, col_start:col_end]
                for item in extra_outputs
            ]
            tile_valid = valid_output[
                row_start:row_end, col_start:col_end
            ]
        else:
            tile_labels = [
                np.full(
                    tile_shape,
                    np.asarray(
                        fill_value, dtype=current_label.dtype
                    ).item(),
                    dtype=current_label.dtype,
                )
                for current_label in all_labels
            ]
            tile_valid = np.zeros(tile_shape, dtype=np.uint8)
        tile_valid[...] = native.validity
        sampled_rows, sampled_cols = np.nonzero(
            native.source_indices >= 0
        )
        sampled_indices = native.source_indices[
            sampled_rows, sampled_cols
        ]
        for flat_label, current_output in zip(
            native_flat_labels, tile_labels
        ):
            current_output[sampled_rows, sampled_cols] = (
                flat_label[sampled_indices]
            )
        measured = np.isfinite(native.distances)
        if distance_output is not None:
            tile_distance = distance_output[
                row_start:row_end, col_start:col_end
            ]
            tile_distance[measured] = native.distances[measured]
        return (
            native.validity.size,
            native.target_surface_valid,
            native.distances[measured],
            native.seam_filled_pixels,
            native.seam_blocked_pixels,
            native.inherited_filled_pixels,
            tile,
            tile_labels if not materialize_output else None,
            tile_valid if not materialize_output else None,
        )

    tiles_done = 0

    def on_tile_done(
        result: Tuple[
            int,
            int,
            NDArray[np.float64],
            int,
            int,
            int,
            Tuple[int, int, int, int],
            Optional[list[NDArray]],
            Optional[NDArray[np.uint8]],
        ],
    ) -> None:
        nonlocal tiles_done
        (
            target_pixels,
            target_surface_valid,
            tile_distances,
            seams,
            blocked,
            inherited,
            tile_bounds,
            streamed_labels,
            streamed_validity,
        ) = result
        stats.add(
            target_pixels=target_pixels,
            target_surface_valid=target_surface_valid,
            distances=tile_distances,
        )
        stats.seam_filled_pixels += seams
        stats.seam_blocked_pixels += blocked
        stats.inherited_filled_pixels += inherited
        if tile_callback is not None:
            if streamed_labels is None or streamed_validity is None:
                raise RuntimeError("streaming tile payload was not produced")
            tile_callback(tile_bounds, streamed_labels, streamed_validity)
        tiles_done += 1
        if progress is not None:
            progress(
                progress_offset + tiles_done, mapping_batches + len(tiles)
            )

    _run_ordered(
        process_tile,
        tiles,
        _resolve_worker_count(workers, len(tiles)),
        on_result=on_tile_done,
    )
    return output, valid_output, distance_output, stats
