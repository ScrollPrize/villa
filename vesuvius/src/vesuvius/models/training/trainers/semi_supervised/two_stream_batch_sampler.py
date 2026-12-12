"""
Two-stream batch sampler and split isolation helpers for semi-supervised learning.

This sampler creates batches containing both labeled and unlabeled data,
following the SSL4MIS implementation pattern, and enforces source-identity
isolation when an external validation dataset is supplied.
"""

from dataclasses import dataclass, field
import itertools
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from torch.utils.data import Sampler


VALID_EXTERNAL_VAL_POLICIES = ("strict", "transductive")
_UNKNOWN_FRAMES = {"", "unknown", "none", "null", "unassigned"}
_PACKED_PLACEHOLDER_FRAMES = _UNKNOWN_FRAMES | {"volume"}


def is_same_data_path(left: Any, right: Any) -> bool:
    """Compare two dataset data_path values robustly across str/Path/trailing slashes."""
    if not left or not right:
        return False
    left_str = os.path.normpath(os.fspath(left))
    right_str = os.path.normpath(os.fspath(right))
    if left_str == right_str:
        return True
    try:
        lp, rp = Path(left_str), Path(right_str)
        if lp.exists() and rp.exists():
            return lp.resolve() == rp.resolve()
    except OSError:
        pass
    return False


@dataclass(frozen=True)
class SourceRegion:
    """Canonical half-open [start, end) spatial region in a named source frame."""

    source_frame_id: str
    bounds: Tuple[Tuple[float, ...], Tuple[float, ...]]
    raw_level: int = 0
    has_explicit_scale: bool = False


@dataclass
class ExternalValidationIsolationReport:
    """Structured audit record for external-validation overlap filtering."""

    policy: str
    is_independent_holdout: bool
    kept_labeled_indices: List[int]
    kept_unlabeled_indices: List[int]
    excluded_labeled_indices: List[int] = field(default_factory=list)
    excluded_unlabeled_indices: List[int] = field(default_factory=list)
    transductive_unlabeled_overlap_indices: List[int] = field(default_factory=list)
    validation_region_count: int = 0
    checked_source_identity: bool = True


def _to_float_tuple(values: Sequence[Any], label: str) -> Tuple[float, ...]:
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f"Invalid {label}: expected numeric sequence, got {values!r}.")
    out = tuple(float(v) for v in values)
    if len(out) not in (2, 3) or any(not math.isfinite(v) for v in out):
        raise ValueError(f"Invalid {label}: expected 2 or 3 finite numbers, got {out!r}.")
    return out


def _normalize_scale(scale: Any, ndim: int) -> Tuple[float, ...]:
    if scale is None:
        return (1.0,) * ndim
    if isinstance(scale, (int, float)):
        val = float(scale)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid scalar source_scale: {scale!r}.")
        return (val,) * ndim
    out = _to_float_tuple(scale, "source_scale")
    if len(out) != ndim or any(v <= 0.0 for v in out):
        raise ValueError(f"Invalid source_scale {out!r} for {ndim}D bounds.")
    return out


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def normalize_source_bounds(
    start: Sequence[Any],
    end: Sequence[Any],
    scale: Any = None,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Normalize half-open [start, end) coordinates to a canonical float tuple pair."""
    lo = _to_float_tuple(start, "source_bounds start")
    hi = _to_float_tuple(end, "source_bounds end")
    if len(lo) != len(hi):
        raise ValueError(f"Mismatched bound dimensions: {len(lo)} vs {len(hi)}.")
    scales = _normalize_scale(scale, len(lo))
    norm_lo = tuple(a * s for a, s in zip(lo, scales))
    norm_hi = tuple(b * s for b, s in zip(hi, scales))
    if any(a >= b for a, b in zip(norm_lo, norm_hi)):
        raise ValueError(
            f"Half-open source bounds must have positive extent: start={norm_lo}, end={norm_hi}."
        )
    return (norm_lo, norm_hi)


def regions_overlap(left: SourceRegion, right: SourceRegion) -> bool:
    """Return True iff two source regions share a frame and have positive-volume intersection."""
    if left.source_frame_id != right.source_frame_id:
        return False
    l_lo, l_hi = left.bounds
    r_lo, r_hi = right.bounds
    if len(l_lo) != len(r_lo):
        raise ValueError(
            f"Cannot compare {len(l_lo)}D and {len(r_lo)}D source regions in frame "
            f"'{left.source_frame_id}'."
        )
    return all(max(a, c) < min(b, d) for a, b, c, d in zip(l_lo, l_hi, r_lo, r_hi))


def _is_unknown_frame_id(frame_id: Any, *, is_packed: bool = False) -> bool:
    if frame_id is None:
        return True
    disallowed = _PACKED_PLACEHOLDER_FRAMES if is_packed else _UNKNOWN_FRAMES
    s = str(frame_id).strip().lower()
    if s in disallowed:
        return True
    base = s.split(":z=", 1)[0].strip()
    return base in disallowed


def extract_patch_source_region(patch: Any, dataset: Any = None) -> SourceRegion:
    """Resolve a patch's canonical SourceRegion or raise ValueError if unresolved.

    Packed sparse-zarr exports must carry explicit source_frame_id and source_bounds
    (or source_origin + actual extent); packed volume_name/position are never used
    as source identity.
    """
    invalid_mapping_reason = getattr(dataset, "_invalid_packed_mapping_reason", None)
    if invalid_mapping_reason:
        raise ValueError(
            f"Packed sparse-zarr dataset has missing or invalid samples_mapping.json "
            f"({invalid_mapping_reason}); cannot guarantee external validation independence. "
            "To recover: copy or regenerate samples_mapping.json alongside the packed store "
            "with valid 'layout.sample_shape', 'samples', 'original_shape', 'source_frame_id', "
            "and 'source_bounds'."
        )

    unsupported_pyramid_reason = getattr(dataset, "_unsupported_packed_pyramid_reason", None)
    if unsupported_pyramid_reason:
        raise ValueError(unsupported_pyramid_reason)

    is_packed = bool(_get_field(patch, "is_packed", False)) or bool(
        getattr(dataset, "_is_packed_mapping", False)
    )
    dataset_zarr_res = int(getattr(dataset, "ome_zarr_resolution", 0) or 0) if dataset is not None else 0
    if is_packed and dataset_zarr_res != 0:
        raise ValueError(
            f"Packed sparse-zarr dataset was opened at ome_zarr_resolution={dataset_zarr_res}, "
            "but packed sample positions in samples_mapping.json are level-0 coordinates; "
            "slicing a downsampled packed pyramid level reads different voxels than mapped. "
            "To recover: set ome_zarr_resolution=0 for packed sparse-zarr exports (or pack "
            "pre-downsampled TIFs at level 0 with explicit source_scale and source_bounds)."
        )

    raw_level_val = _get_field(patch, "raw_level", None)
    if raw_level_val is None and dataset is not None:
        raw_level_val = getattr(dataset, "ome_zarr_resolution", None)
    raw_level = int(raw_level_val) if raw_level_val is not None else 0
    source_scale = _get_field(patch, "source_scale", None)
    has_explicit_scale = source_scale is not None
    bounds_are_canonical = bool(_get_field(patch, "source_bounds_are_canonical", False))
    source_filename = _get_field(patch, "source_filename", None)
    file_hint = f" (filename={source_filename!r})" if source_filename else ""

    if is_packed and raw_level != 0 and not has_explicit_scale:
        raise ValueError(
            f"Unresolved scale transform for packed patch{file_hint} at raw_level={raw_level}: explicit "
            "source_scale is required before source overlap checks."
        )

    frame_id = _get_field(patch, "source_frame_id", None)
    bounds = _get_field(patch, "source_bounds", None)
    origin = _get_field(patch, "source_origin", None)
    extent = _get_field(patch, "source_shape", None)
    if extent is None:
        extent = _get_field(patch, "patch_size", None)

    if frame_id is not None:
        frame_str = str(frame_id).strip()
        if _is_unknown_frame_id(frame_str, is_packed=is_packed):
            raise ValueError(
                f"Unresolved source_frame_id ({frame_id!r}){file_hint}; cannot guarantee "
                "external validation independence. To recover: set a non-placeholder "
                "'source_frame_id' (or 'source.source_frame_id') and per-sample "
                "'source_bounds' (plus 'original_shape', and 'source_z' or 3D bounds for 2D slices) "
                "in samples_mapping.json."
            )
        if bounds is None and (origin is None or extent is None):
            raise ValueError(
                f"Patch in frame '{frame_str}'{file_hint} is missing source_bounds "
                "(and source_origin/extent); cannot guarantee external validation independence. "
                "To recover: add per-sample 'source_bounds' (and 'original_shape', plus 'source_z' "
                "or 3D bounds for 2D slices) in samples_mapping.json, or rename source TIFs to "
                "coordinate-encoded names ('{segment}_z{z}_y{y}_x{x}.tif') before packing."
            )
        if bool(_get_field(patch, "source_plane_unresolved", False)):
            raise ValueError(
                f"Packed 2D patch{file_hint} in frame '{frame_str}' is missing Z plane identity; "
                "XY-only bounds cannot guarantee external validation independence across 2D slices. "
                "To recover: provide 'source_z' alongside 2D 'source_bounds', supply 3D "
                "'source_bounds' ([[z0, y0, x0], [z1, y1, x1]]), or use coordinate-encoded "
                "'{segment}_z{z}_y{y}_x{x}.tif' filenames."
            )
        if is_packed and bool(_get_field(patch, "source_geometry_unverified", False)):
            raise ValueError(
                f"Packed sparse-zarr patch{file_hint} in frame '{frame_str}' is missing verified "
                "pre-resize 'original_shape' (legacy samples_mapping.json without 'original_shape' "
                "and source TIFF could not be verified at an unambiguous absolute source.path); "
                "cannot guarantee resized or interpolated voxels do not overlap external validation. "
                "To recover: repack with pack_tifs_to_sparse_zarr.py or record each sample's "
                "pre-resize 'original_shape' in samples_mapping.json."
            )
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError(f"Expected (start, end) pair for source_bounds, got {bounds!r}.")
            bounds_scale = None if bounds_are_canonical else source_scale
            return SourceRegion(
                source_frame_id=frame_str,
                bounds=normalize_source_bounds(bounds[0], bounds[1], scale=bounds_scale),
                raw_level=raw_level,
                has_explicit_scale=has_explicit_scale,
            )
        orig_t = _to_float_tuple(origin, "source_origin")
        ext_t = _to_float_tuple(extent, "source_shape")
        if len(orig_t) != len(ext_t):
            raise ValueError(f"Mismatched origin/shape dims: {len(orig_t)} vs {len(ext_t)}.")
        end_t = tuple(o + e for o, e in zip(orig_t, ext_t))
        return SourceRegion(
            source_frame_id=frame_str,
            bounds=normalize_source_bounds(orig_t, end_t, scale=source_scale),
            raw_level=raw_level,
            has_explicit_scale=has_explicit_scale,
        )

    if is_packed:
        raise ValueError(
            f"Packed sparse-zarr patch{file_hint} is missing source_frame_id/source_bounds. "
            "Packed volume_name and zarr position cannot be used as source identity. "
            "To recover: populate 'source_frame_id' (or 'source.source_frame_id'), "
            "'original_shape', and per-sample 'source_bounds' (plus 'source_z' or 3D bounds "
            "for 2D slices) in samples_mapping.json, or rename source TIFs to "
            "coordinate-encoded names ('{segment}_z{z}_y{y}_x{x}.tif') before packing."
        )

    # Non-packed direct volume fallback: volume_name + position + patch_size
    volume_name = _get_field(patch, "volume_name", None)
    position = _get_field(patch, "position", None)
    patch_size = _get_field(patch, "patch_size", None)
    if volume_name is None or _is_unknown_frame_id(volume_name):
        raise ValueError(
            "Patch is missing both source_frame_id and valid volume_name; "
            "cannot guarantee external validation independence."
        )
    if position is None or patch_size is None:
        raise ValueError(
            f"Patch in volume '{volume_name}' is missing position or patch_size; "
            "cannot determine source bounds."
        )
    pos_t = _to_float_tuple(position, "position")
    size_t = _to_float_tuple(patch_size, "patch_size")
    if len(pos_t) != len(size_t):
        raise ValueError(f"Mismatched position/patch_size dims: {len(pos_t)} vs {len(size_t)}.")
    end_t = tuple(p + s for p, s in zip(pos_t, size_t))
    return SourceRegion(
        source_frame_id=str(volume_name).strip(),
        bounds=normalize_source_bounds(pos_t, end_t, scale=source_scale),
        raw_level=raw_level,
        has_explicit_scale=has_explicit_scale,
    )


def filter_external_val_overlap(
    train_dataset: Any,
    val_dataset: Any,
    labeled_indices: Sequence[int],
    unlabeled_indices: Sequence[int],
    *,
    policy: str = "strict",
    min_labeled: int = 1,
    min_unlabeled: int = 0,
    require_source_identity: bool = False,
) -> ExternalValidationIsolationReport:
    """Exclude training patches whose source regions overlap an external validation set.

    Parameters
    ----------
    policy : {"strict", "transductive"}
        - "strict": excludes overlapping patches from both labeled and unlabeled
          training streams so validation remains an independent holdout.
        - "transductive": excludes overlapping patches from the labeled stream,
          retains unlabeled overlap intentionally, and marks
          ``is_independent_holdout = False``.
    """
    if policy not in VALID_EXTERNAL_VAL_POLICIES:
        raise ValueError(
            f"Unknown external validation policy {policy!r}; "
            f"expected one of {VALID_EXTERNAL_VAL_POLICIES}."
        )

    train_has_patches = hasattr(train_dataset, "valid_patches")
    val_has_patches = hasattr(val_dataset, "valid_patches")

    if not train_has_patches and not val_has_patches:
        if require_source_identity:
            raise ValueError(
                "External validation source-identity check required, but neither "
                "train_dataset nor val_dataset exposes valid_patches."
            )
        return ExternalValidationIsolationReport(
            policy=policy,
            is_independent_holdout=False,
            kept_labeled_indices=list(labeled_indices),
            kept_unlabeled_indices=list(unlabeled_indices),
            checked_source_identity=False,
        )

    if not train_has_patches or not val_has_patches:
        raise ValueError(
            "Both train_dataset and val_dataset must expose valid_patches to "
            "verify external validation source isolation."
        )

    for ds_label, ds_obj in (("train_dataset", train_dataset), ("val_dataset", val_dataset)):
        invalid_reason = getattr(ds_obj, "_invalid_packed_mapping_reason", None)
        if invalid_reason:
            raise ValueError(
                f"{ds_label} has missing or invalid packed samples_mapping.json ({invalid_reason}); "
                "cannot verify external validation source isolation. To recover: copy or regenerate "
                "samples_mapping.json alongside the packed store with valid 'layout.sample_shape', "
                "'samples', 'original_shape', 'source_frame_id', and 'source_bounds'."
            )
        pyramid_reason = getattr(ds_obj, "_unsupported_packed_pyramid_reason", None)
        if pyramid_reason:
            raise ValueError(f"{ds_label}: {pyramid_reason}")

    train_patches = train_dataset.valid_patches
    val_patches = val_dataset.valid_patches
    if not train_patches:
        raise ValueError("train_dataset.valid_patches is empty; cannot verify external validation isolation.")
    if not val_patches:
        raise ValueError("val_dataset.valid_patches is empty; cannot verify external validation isolation.")

    val_regions_by_frame: Dict[str, List[SourceRegion]] = {}
    for idx, patch in enumerate(val_patches):
        try:
            region = extract_patch_source_region(patch, dataset=val_dataset)
        except ValueError as exc:
            raise ValueError(
                f"External validation patch index {idx} has unresolved source identity: {exc}"
            ) from exc
        val_regions_by_frame.setdefault(region.source_frame_id, []).append(region)

    # Build axis-0 sorted NumPy spatial index per frame (O(M log M) build; binary-search prefix scan per query)
    val_index_by_frame: Dict[str, Tuple[np.ndarray, np.ndarray, int, set, bool]] = {}
    for frame_id, regions in val_regions_by_frame.items():
        ndim = len(regions[0].bounds[0])
        if any(len(r.bounds[0]) != ndim for r in regions):
            raise ValueError(f"Mixed 2D/3D validation regions in frame '{frame_id}'.")
        unscaled_levels = {r.raw_level for r in regions if not r.has_explicit_scale}
        has_scaled = any(r.has_explicit_scale for r in regions)
        if len(unscaled_levels) > 1 or (has_scaled and any(lvl != 0 for lvl in unscaled_levels)):
            raise ValueError(
                f"External validation frame '{frame_id}' mixes raw_level values "
                f"{sorted(unscaled_levels)} without explicit source_scale transforms."
            )
        lo_arr = np.asarray([r.bounds[0] for r in regions], dtype=np.float64)
        hi_arr = np.asarray([r.bounds[1] for r in regions], dtype=np.float64)
        order = np.argsort(lo_arr[:, 0], kind="mergesort")
        val_index_by_frame[frame_id] = (
            lo_arr[order],
            hi_arr[order],
            ndim,
            unscaled_levels,
            has_scaled,
        )

    def _overlaps_val(train_idx: int) -> bool:
        try:
            region = extract_patch_source_region(train_patches[train_idx], dataset=train_dataset)
        except ValueError as exc:
            raise ValueError(
                f"Training patch index {train_idx} has unresolved source identity: {exc}"
            ) from exc
        entry = val_index_by_frame.get(region.source_frame_id)
        if entry is None:
            return False
        val_lo, val_hi, ndim, val_unscaled_levels, val_has_scaled = entry
        t_lo, t_hi = region.bounds
        if len(t_lo) != ndim:
            raise ValueError(
                f"Cannot compare {len(t_lo)}D and {ndim}D source regions in frame "
                f"'{region.source_frame_id}'."
            )
        if not region.has_explicit_scale:
            if (val_has_scaled and region.raw_level != 0) or (
                val_unscaled_levels and region.raw_level not in val_unscaled_levels
            ):
                raise ValueError(
                    f"Training patch index {train_idx} has unresolved source identity: "
                    f"cross-level comparison in frame '{region.source_frame_id}' "
                    f"(train raw_level={region.raw_level}, val levels={sorted(val_unscaled_levels)}) "
                    "requires explicit source_scale."
                )
        elif val_unscaled_levels and any(lvl != 0 for lvl in val_unscaled_levels):
            raise ValueError(
                f"External validation frame '{region.source_frame_id}' has unscaled "
                f"raw_level values {sorted(val_unscaled_levels)} compared against scaled train patch."
            )

        right = int(np.searchsorted(val_lo[:, 0], t_hi[0], side="left"))
        if right == 0:
            return False
        mask = val_hi[:right, 0] > t_lo[0]
        if not mask.any():
            return False
        for d in range(1, ndim):
            mask &= (val_lo[:right, d] < t_hi[d]) & (val_hi[:right, d] > t_lo[d])
            if not mask.any():
                return False
        return True

    kept_labeled: List[int] = []
    excluded_labeled: List[int] = []
    for idx in labeled_indices:
        if _overlaps_val(idx):
            excluded_labeled.append(idx)
        else:
            kept_labeled.append(idx)

    kept_unlabeled: List[int] = []
    excluded_unlabeled: List[int] = []
    transductive_unlabeled_overlap: List[int] = []
    for idx in unlabeled_indices:
        if _overlaps_val(idx):
            if policy == "strict":
                excluded_unlabeled.append(idx)
            else:
                kept_unlabeled.append(idx)
                transductive_unlabeled_overlap.append(idx)
        else:
            kept_unlabeled.append(idx)

    if len(kept_labeled) < min_labeled:
        raise ValueError(
            f"External validation source-overlap filtering ({policy}) left too few "
            f"labeled training patches: remaining={len(kept_labeled)}, "
            f"required={min_labeled}, excluded_labeled={len(excluded_labeled)}, "
            f"excluded_unlabeled={len(excluded_unlabeled)}."
        )

    if len(kept_unlabeled) < min_unlabeled:
        raise ValueError(
            f"External validation source-overlap filtering ({policy}) left too few "
            f"unlabeled training patches: remaining={len(kept_unlabeled)}, "
            f"required={min_unlabeled}, excluded_labeled={len(excluded_labeled)}, "
            f"excluded_unlabeled={len(excluded_unlabeled)}."
        )

    is_independent = policy == "strict"
    return ExternalValidationIsolationReport(
        policy=policy,
        is_independent_holdout=is_independent,
        kept_labeled_indices=kept_labeled,
        kept_unlabeled_indices=kept_unlabeled,
        excluded_labeled_indices=excluded_labeled,
        excluded_unlabeled_indices=excluded_unlabeled,
        transductive_unlabeled_overlap_indices=transductive_unlabeled_overlap,
        validation_region_count=len(val_patches),
        checked_source_identity=True,
    )


def split_labeled_indices(labeled_indices, train_fraction, min_train_size):
    """Split a shuffled labeled pool into disjoint train and validation lists."""
    train_fraction = float(train_fraction)
    if not 0.0 <= train_fraction <= 1.0:
        raise ValueError(
            f"tr_val_split must be between 0 and 1, got {train_fraction}."
        )

    split = int(np.floor(train_fraction * len(labeled_indices)))
    train_indices = list(labeled_indices[:split])
    val_indices = list(labeled_indices[split:])
    if len(train_indices) < min_train_size:
        raise ValueError(
            "Internal train/validation split leaves too few labeled training "
            f"samples: need at least {min_train_size}, have "
            f"{len(train_indices)}. Increase tr_val_split or provide more "
            "labeled samples."
        )
    return train_indices, val_indices


class TwoStreamBatchSampler(Sampler):
    """
    Iterate two sets of indices
    
    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    
    This matches the SSL4MIS implementation to ensure consistent
    data sampling behavior for uncertainty-aware mean teacher training.
    """
    
    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        """
        Parameters
        ----------
        primary_indices : list
            Indices of labeled samples (will be iterated once per epoch)
        secondary_indices : list
            Indices of unlabeled samples (will be cycled infinitely)
        batch_size : int
            Total batch size
        secondary_batch_size : int
            Number of unlabeled samples per batch
        """
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size
        
        assert len(self.primary_indices) >= self.primary_batch_size > 0, \
            f"Not enough labeled samples: {len(self.primary_indices)} < {self.primary_batch_size}"
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0, \
            f"Not enough unlabeled samples: {len(self.secondary_indices)} < {self.secondary_batch_size}"
    
    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)

        for primary_batch in grouper(primary_iter, self.primary_batch_size):
            # Pad incomplete primary batch with random samples from primary_indices
            # This ensures all labeled samples are seen while maintaining batch size
            if len(primary_batch) < self.primary_batch_size:
                pad_count = self.primary_batch_size - len(primary_batch)
                padding = tuple(np.random.choice(self.primary_indices, size=pad_count, replace=True))
                primary_batch = primary_batch + padding

            # Get corresponding secondary batch
            secondary_batch = tuple(itertools.islice(secondary_iter, self.secondary_batch_size))

            yield list(primary_batch) + list(secondary_batch)

    def __len__(self):
        """Number of batches per epoch (based on labeled data, ceiling division)"""
        return (len(self.primary_indices) + self.primary_batch_size - 1) // self.primary_batch_size


def iterate_once(iterable):
    """Create a random permutation of the iterable"""
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    """Infinitely cycle through random permutations of indices"""
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    """
    Collect data into fixed-length chunks or blocks.

    Unlike the traditional zip-based grouper, this version yields
    the final incomplete chunk if present, ensuring all samples are used.

    grouper('ABCDEFG', 3) --> ABC DEF G
    """
    it = iter(iterable)
    while True:
        chunk = tuple(itertools.islice(it, n))
        if not chunk:
            return
        yield chunk
