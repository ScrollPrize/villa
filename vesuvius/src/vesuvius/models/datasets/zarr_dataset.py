"""
Simplified zarr-based dataset for volumetric training.

This module provides a streamlined Dataset implementation that:
- Only reads OME-Zarr stores (no adapter abstraction)
- Inlines patch extraction logic (no slicer abstraction)
- Preserves semi-supervised learning support
- Handles normalization and augmentation
- Supports samples_mapping.json for packed sparse zarr datasets
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from vc_reader.reader import ZarrGroup, ZarrReader, open_node

from vesuvius.utils.utils import pad_or_crop_3d, pad_or_crop_2d
from .intensity_properties import initialize_intensity_properties
import vc_reader.transforms as A
from ..augmentation.pipelines import create_training_transforms, sample_seed


logger = logging.getLogger(__name__)


@dataclass
class VolumeInfo:
    """Metadata for a loaded OME-Zarr volume."""
    volume_id: str
    image_path: Path
    image_array: ZarrReader
    label_paths: Dict[str, Optional[Path]]
    label_arrays: Dict[str, Optional[ZarrReader]]
    spatial_shape: Tuple[int, ...]
    has_labels: bool = True


_NNUNET_CHANNEL_RE = re.compile(r'^(?P<base>.+)_(?P<channel>\d{4})$')
_VESUVIUS_COORDS_RE = re.compile(r'^(.+?)_z(\d+)_y(\d+)_x(\d+)$')
_FRAME_Z_SUFFIX_RE = re.compile(r'^(?P<base>.+):z=(?P<z>-?\d+)$')
_PLACEHOLDER_FRAMES = frozenset({"", "unknown", "none", "null", "unassigned", "volume"})


def _is_placeholder_frame(frame_id: Optional[str]) -> bool:
    if frame_id is None:
        return True
    s = str(frame_id).strip().lower()
    if s in _PLACEHOLDER_FRAMES:
        return True
    base = s.split(":z=", 1)[0].strip()
    return base in _PLACEHOLDER_FRAMES


def _zarr_group_is_packed_samples(zarr_path: Path) -> bool:
    """Return True if a Zarr v2/v3 group carries the packer's is_packed_samples marker."""
    if not zarr_path.exists():
        return False
    multiscales = None
    zattrs = zarr_path / '.zattrs'
    if zattrs.is_file():
        try:
            attrs = json.loads(zattrs.read_text())
            if isinstance(attrs, dict):
                multiscales = attrs.get('multiscales')
        except (OSError, json.JSONDecodeError, ValueError):
            multiscales = None
    if multiscales is None:
        zarr_json = zarr_path / 'zarr.json'
        if zarr_json.is_file():
            try:
                doc = json.loads(zarr_json.read_text())
                if isinstance(doc, dict) and isinstance(doc.get('attributes'), dict):
                    multiscales = doc['attributes'].get('multiscales')
            except (OSError, json.JSONDecodeError, ValueError):
                multiscales = None
    if not isinstance(multiscales, list):
        return False
    for entry in multiscales:
        if isinstance(entry, dict):
            meta = entry.get('metadata')
            if isinstance(meta, dict) and meta.get('is_packed_samples') is True:
                return True
    return False


def _read_verified_source_tif_shape(
    source_dir_str: Optional[str],
    filename: Optional[str],
    expected_ndim: int,
) -> Optional[Tuple[int, ...]]:
    """Read pre-resize source TIFF shape only from an unambiguous absolute source path.

    Never resolves relative paths against CWD so an unrelated TIFF cannot mask an overlap.
    """
    if not source_dir_str or not filename:
        return None
    if Path(filename).name != filename or '/' in filename or '\\' in filename:
        return None
    source_dir = Path(str(source_dir_str))
    if not source_dir.is_absolute():
        return None
    tif_path = source_dir / 'images' / filename
    if not tif_path.is_file():
        return None
    try:
        import tifffile
        with tifffile.TiffFile(tif_path) as tf:
            if tf.series:
                shape = tuple(int(v) for v in tf.series[0].shape)
                if len(shape) == expected_ndim and all(v > 0 for v in shape):
                    return shape
    except Exception:
        pass
    try:
        from vc_reader import images as vc_images
        arr = vc_images.read(str(tif_path))
        shape = tuple(int(v) for v in arr.shape)
        if len(shape) == expected_ndim and all(v > 0 for v in shape):
            return shape
    except Exception:
        pass
    return None


def _parse_sample_filename_coords(filename: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse '{segment}_z{z}_y{y}_x{x}[_{channel}][.ome].tif' without native I/O imports."""
    if not filename:
        return None
    stem = Path(filename).stem
    if stem.lower().endswith('.ome'):
        stem = stem[:-4]
    ch_match = _NNUNET_CHANNEL_RE.match(stem)
    base_stem = ch_match.group('base') if ch_match else stem
    match = _VESUVIUS_COORDS_RE.match(base_stem)
    if not match:
        return None
    parsed: Dict[str, Any] = {
        'segment': match.group(1),
        'z': int(match.group(2)),
        'y': int(match.group(3)),
        'x': int(match.group(4)),
    }
    if ch_match:
        parsed['channel'] = ch_match.group('channel')
    return parsed


def _map_packed_axis_to_source(
    rel_start: int,
    rel_end: int,
    packed_size: int,
    orig_size: int,
    source_lo: float,
    source_hi: float,
) -> Tuple[float, float]:
    """Map packed sample slice [rel_start, rel_end) to conservative source bounds.

    When a packed sample was resized (``orig_size != packed_size``) using
    ``scipy.ndimage.zoom(..., order=1)``, linear interpolation of packed voxels
    ``j in [rel_start, rel_end - 1]`` draws from continuous source indices
    ``j * (orig_size - 1) / (packed_size - 1)``, spanning integer source voxels
    ``[floor(c_lo), ceil(c_hi) + 1)``. Taking the conservative union with the
    proportional cell extent ensures all contributing source voxels are covered
    while keeping unresized 1:1 exports exact.
    """
    if packed_size <= 0 or orig_size <= 0:
        return (source_lo, source_hi)

    if orig_size == packed_size:
        orig_lo = float(rel_start)
        orig_hi = float(rel_end)
    else:
        prop_lo = rel_start * float(orig_size) / float(packed_size)
        prop_hi = rel_end * float(orig_size) / float(packed_size)
        if packed_size > 1 and orig_size > 1:
            c_lo = rel_start * float(orig_size - 1) / float(packed_size - 1)
            c_hi = (rel_end - 1) * float(orig_size - 1) / float(packed_size - 1)
            interp_lo = float(math.floor(c_lo))
            interp_hi = float(min(orig_size, math.ceil(c_hi) + 1))
        else:
            interp_lo = 0.0
            interp_hi = float(orig_size)
        orig_lo = max(0.0, min(prop_lo, interp_lo))
        orig_hi = min(float(orig_size), max(prop_hi, interp_hi))

    unit = (source_hi - source_lo) / float(orig_size)
    out_lo = max(source_lo, source_lo + orig_lo * unit)
    out_hi = min(source_hi, source_lo + orig_hi * unit)
    return (out_lo, out_hi)


@dataclass
class PatchInfo:
    """Describes a single extractable patch."""
    volume_index: int
    volume_name: str
    position: Tuple[int, ...]
    patch_size: Tuple[int, ...]
    is_unlabeled_fg: bool = False
    # For packed sparse zarr: boundary beyond which data belongs to neighbor
    safe_boundary: Optional[Tuple[int, ...]] = None
    # Source identity fields for leakage-free external validation
    source_frame_id: Optional[str] = None
    source_bounds: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]] = None
    source_filename: Optional[str] = None
    sample_offset: Optional[Tuple[int, ...]] = None
    source_scale: Optional[Tuple[float, ...]] = None
    raw_level: Optional[int] = None
    is_packed: bool = False
    source_bounds_are_canonical: bool = False
    source_geometry_unverified: bool = False
    source_plane_unresolved: bool = False


class ZarrDataset(Dataset):
    """
    PyTorch Dataset for 3D volumetric data stored in OME-Zarr format.

    Handles:
    - Direct OME-Zarr reading (no adapter abstraction)
    - Inline 3D patch extraction (no slicer abstraction)
    - Semi-supervised support (labeled + unlabeled foreground patches)
    - Normalization and augmentation
    - Patch validation and caching

    Expected directory structure:
        data_path/
            images/
                volume1.zarr/       # OME-Zarr with resolution levels
                volume2.zarr/
            labels/
                volume1_ink.zarr/   # Labels named as {volume_id}_{target}.zarr
                volume2_ink.zarr/

    Parameters
    ----------
    mgr : ConfigManager
        Configuration manager with dataset settings.
    is_training : bool
        Whether this is a training dataset (enables augmentation).
    """

    def __init__(
        self,
        mgr,
        is_training: bool = True,
    ) -> None:
        super().__init__()
        self.mgr = mgr
        self.is_training = is_training

        # Configuration from manager
        self.data_path = Path(mgr.data_path)
        self.patch_size = tuple(mgr.train_patch_size)
        self.targets = getattr(mgr, 'targets', {})
        self.target_names = [
            name for name, info in self.targets.items()
            if not info.get("auxiliary_task", False)
        ]
        if not self.target_names:
            self.target_names = ['ink']  # Default target

        # Determine 2D vs 3D
        self.is_2d = len(self.patch_size) == 2

        # Validation parameters
        self.min_labeled_ratio = getattr(mgr, 'min_labeled_ratio', 0.10)
        self.min_bbox_percent = getattr(mgr, 'min_bbox_percent', 0.95)
        self.skip_patch_validation = getattr(mgr, 'skip_patch_validation', False)
        self.allow_unlabeled_data = getattr(mgr, 'allow_unlabeled_data', False)

        # Mapping file parameters (for packed sparse zarr)
        self.allow_gap_extension = getattr(mgr, 'allow_gap_extension', True)

        # OME-Zarr parameters
        self.ome_zarr_resolution = getattr(mgr, 'ome_zarr_resolution', 0)
        self.valid_patch_find_resolution = getattr(mgr, 'valid_patch_find_resolution', 1)

        # Semi-supervised parameters
        self.unlabeled_fg_enabled = getattr(mgr, 'unlabeled_foreground_enabled', False)
        self.unlabeled_fg_threshold = getattr(mgr, 'unlabeled_foreground_threshold', 0.05)
        self.unlabeled_fg_bbox_threshold = getattr(mgr, 'unlabeled_foreground_bbox_threshold', 0.15)
        self.unlabeled_fg_volume_ids = set(getattr(mgr, 'unlabeled_foreground_volumes', []) or [])

        # Caching
        self.cache_enabled = getattr(mgr, 'cache_valid_patches', True)
        self.cache_dir = self.data_path / '.patches_cache'

        # Initialize storage
        self._volumes: List[VolumeInfo] = []
        self._patches: List[PatchInfo] = []
        self._n_labeled_fg: int = 0
        self._is_packed_mapping: bool = False
        self._invalid_packed_mapping_reason: Optional[str] = None
        self._unsupported_packed_pyramid_reason: Optional[str] = None
        self._n_unlabeled_fg: int = 0

        # Normalization (initialized after loading volumes)
        self.normalization_scheme = getattr(mgr, 'normalization_scheme', 'zscore')
        self.intensity_properties = getattr(mgr, 'intensity_properties', None) or {}
        self.normalizer = None

        # Transforms (initialized after normalization)
        self.transforms = None

        # Initialize
        self._discover_and_load_volumes()
        self._initialize_normalization()
        self._build_patch_index()
        self._initialize_transforms()

        logger.info(
            "ZarrDataset initialized: %d volumes, %d patches (%d labeled, %d unlabeled)",
            len(self._volumes),
            len(self._patches),
            self._n_labeled_fg,
            self._n_unlabeled_fg,
        )

    # -------------------------------------------------------------------------
    # Volume Discovery and Loading
    # -------------------------------------------------------------------------

    def _discover_and_load_volumes(self) -> None:
        """Discover and load all OME-Zarr volumes."""
        volumes_cfg = getattr(self.mgr, "dataset_config", {}).get("volumes")
        if volumes_cfg:
            self._load_explicit_volumes(volumes_cfg)
            return

        images_dir = self.data_path / "images"
        labels_dir = self.data_path / "labels"

        if not images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")

        # Find all image zarrs
        image_zarrs = {
            p.stem: p for p in images_dir.iterdir()
            if p.is_dir() and p.suffix == ".zarr"
        }

        if not image_zarrs:
            raise ValueError(f"No .zarr directories found in {images_dir}")

        logger.info("Found %d image volumes in %s", len(image_zarrs), images_dir)

        # Build volume list
        for volume_id, image_path in sorted(image_zarrs.items()):
            label_paths: Dict[str, Optional[Path]] = {}
            label_arrays: Dict[str, Optional[ZarrReader]] = {}
            has_any_label = False

            for target in self.target_names:
                label_path = labels_dir / f"{volume_id}_{target}.zarr"
                if label_path.exists():
                    label_paths[target] = label_path
                    label_arrays[target] = self._open_zarr(label_path)
                    has_any_label = True
                else:
                    if not self.allow_unlabeled_data:
                        raise FileNotFoundError(
                            f"Label not found: {label_path} (set allow_unlabeled_data=True to allow)"
                        )
                    label_paths[target] = None
                    label_arrays[target] = None
                    logger.warning("No label found for volume '%s' target '%s'", volume_id, target)

            image_array = self._open_zarr(image_path)
            spatial_shape = self._get_spatial_shape(image_array)

            self._volumes.append(VolumeInfo(
                volume_id=volume_id,
                image_path=image_path,
                image_array=image_array,
                label_paths=label_paths,
                label_arrays=label_arrays,
                spatial_shape=spatial_shape,
                has_labels=has_any_label,
            ))

            logger.info(
                "Loaded volume '%s': shape=%s, has_labels=%s",
                volume_id, spatial_shape, has_any_label
            )

    def _load_explicit_volumes(self, volumes_cfg) -> None:
        """Load explicit volume specs from dataset_config.volumes."""
        if isinstance(volumes_cfg, dict):
            volume_specs = list(volumes_cfg.values())
        elif isinstance(volumes_cfg, (list, tuple)):
            volume_specs = list(volumes_cfg)
        else:
            raise ValueError("dataset_config.volumes must be a list or mapping")

        image_id_counts: Dict[str, int] = {}
        logger.info("Loading %d explicit volume specs", len(volume_specs))

        for volume_idx, spec in enumerate(volume_specs):
            if isinstance(spec, (str, Path)):
                spec = {"image": spec}
            if not isinstance(spec, dict):
                raise ValueError("Each explicit volume entry must be a mapping or path string")

            image_path = self._resolve_explicit_volume_path(
                spec.get("image") or spec.get("image_path")
            )
            if image_path is None:
                raise ValueError("Explicit volume entries must define 'image' or 'image_path'")
            if not image_path.exists():
                raise FileNotFoundError(f"Explicit image volume not found: {image_path}")

            label_mapping = self._resolve_explicit_label_mapping(spec)
            label_paths: Dict[str, Optional[Path]] = {}
            label_arrays: Dict[str, Optional[ZarrReader]] = {}
            has_any_label = False
            for target in self.target_names:
                label_path = self._resolve_explicit_volume_path(label_mapping.get(target))
                if label_path is not None:
                    if not label_path.exists():
                        raise FileNotFoundError(f"Explicit label volume not found: {label_path}")
                    label_paths[target] = label_path
                    label_arrays[target] = self._open_zarr(label_path)
                    has_any_label = True
                else:
                    if not self.allow_unlabeled_data:
                        raise FileNotFoundError(
                            f"Missing explicit label for target '{target}' in volume spec #{volume_idx}"
                        )
                    label_paths[target] = None
                    label_arrays[target] = None

            image_array = self._open_zarr(image_path)
            spatial_shape = self._get_spatial_shape(image_array)
            volume_id = self._derive_explicit_volume_id(
                spec=spec,
                image_path=image_path,
                label_paths=label_paths,
                image_id_counts=image_id_counts,
            )

            self._volumes.append(
                VolumeInfo(
                    volume_id=volume_id,
                    image_path=image_path,
                    image_array=image_array,
                    label_paths=label_paths,
                    label_arrays=label_arrays,
                    spatial_shape=spatial_shape,
                    has_labels=has_any_label,
                )
            )

            logger.info(
                "Loaded explicit volume '%s': image=%s shape=%s has_labels=%s",
                volume_id,
                image_path,
                spatial_shape,
                has_any_label,
            )

    def _resolve_explicit_label_mapping(self, spec: dict) -> Dict[str, Optional[str]]:
        labels = spec.get("labels")
        if labels is None:
            labels = spec.get("label_paths")
        if labels is not None:
            if not isinstance(labels, dict):
                raise ValueError("Explicit volume labels must be a mapping of target -> path")
            return {str(k): v for k, v in labels.items()}

        singular_label = spec.get("label")
        if singular_label in (None, ""):
            return {}
        if len(self.target_names) != 1:
            raise ValueError(
                "Explicit volume entries that use singular 'label' require exactly one active target"
            )
        return {self.target_names[0]: singular_label}

    def _resolve_explicit_volume_path(self, value) -> Optional[Path]:
        if value in (None, ""):
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        config_path = getattr(self.mgr, "_config_path", None)
        base_dir = Path(config_path).parent.resolve() if config_path is not None else self.data_path
        return (base_dir / path).resolve()

    def _derive_explicit_volume_id(
        self,
        *,
        spec: dict,
        image_path: Path,
        label_paths: Dict[str, Optional[Path]],
        image_id_counts: Dict[str, int],
    ) -> str:
        configured_id = spec.get("volume_id") or spec.get("name")
        if configured_id not in (None, ""):
            return str(configured_id)

        base_id = image_path.stem
        duplicate_idx = image_id_counts.get(base_id, 0)
        image_id_counts[base_id] = duplicate_idx + 1
        if duplicate_idx == 0:
            return base_id
        return f"{base_id}_{duplicate_idx}"

    def _open_zarr(self, path: Path) -> ZarrReader:
        """Open a zarr array at the configured resolution level."""
        # Read in DataLoader workers, which are the parallelism.
        store = open_node(path, threads=1)

        # Handle zarr Group (OME-Zarr format)
        if isinstance(store, ZarrGroup):
            # Try to get the requested resolution level
            level_key = str(self.ome_zarr_resolution)
            if level_key in store:
                return store[level_key]
            # Fallback keys
            for key in ["0", "data", "arr_0"]:
                if key in store and hasattr(store[key], "shape"):
                    return store[key]
            raise ValueError(f"Cannot find array in zarr Group at {path}")

        return store

    def _get_spatial_shape(self, arr: ZarrReader) -> Tuple[int, ...]:
        """Extract spatial shape (Z, Y, X) or (Y, X) from array."""
        shape = arr.shape
        if self.is_2d:
            if len(shape) == 2:
                return tuple(shape)
            if len(shape) >= 2:
                return tuple(shape[-2:])
        else:
            if len(shape) == 3:
                return tuple(shape)
            if len(shape) >= 3:
                return tuple(shape[-3:])
        raise ValueError(f"Unsupported array shape for {'2D' if self.is_2d else '3D'}: {shape}")

    # -------------------------------------------------------------------------
    # Normalization
    # -------------------------------------------------------------------------

    def _initialize_normalization(self) -> None:
        """Initialize intensity properties and normalizer."""
        skip_sampling = getattr(self.mgr, 'skip_intensity_sampling', True)

        if not skip_sampling and not self.intensity_properties and self.normalization_scheme in ['zscore', 'ct']:
            # Build target_volumes dict for intensity computation (legacy format)
            target_volumes = self._build_target_volumes_for_intensity()
            self.intensity_properties = initialize_intensity_properties(
                target_volumes=target_volumes,
                normalization_scheme=self.normalization_scheme,
                existing_properties=None,
                cache_enabled=self.cache_enabled,
                cache_dir=self.cache_dir,
                mgr=self.mgr,
            )

        scheme = self.normalization_scheme
        if scheme == "ct":
            props = self.intensity_properties
            required = ("mean", "std", "percentile_00_5", "percentile_99_5")
            if not props or any(key not in props for key in required):
                raise ValueError("CT normalization requires mean, std and percentile bounds")
            op = A.Normalize("fixed", center=float(props["mean"]), scale=max(float(props["std"]), 1e-8),
                             bounds=(float(props["percentile_00_5"]), float(props["percentile_99_5"])))
        elif scheme == "zscore":
            op = A.Normalize("zscore", nonzero=False, eps=1e-8)
        elif scheme in ("minmax", "rescale_to_01", "robust"):
            op = A.Normalize("minmax" if scheme == "rescale_to_01" else scheme)
        elif scheme == "none":
            op = None
        else:
            raise ValueError(f"Unknown normalization scheme: {scheme}")
        self.normalizer = A.Pipeline([op], backend="cpu") if op is not None else None

    def _build_target_volumes_for_intensity(self) -> Dict:
        """Build legacy target_volumes format for intensity_properties module."""
        first_target = self.target_names[0]
        volumes_list = []
        for vol in self._volumes:
            label_arr = vol.label_arrays.get(first_target)
            volumes_list.append({
                'data': {
                    'data': vol.image_array,
                    'label': label_arr,
                }
            })
        return {first_target: volumes_list}

    # -------------------------------------------------------------------------
    # Patch Index Building
    # -------------------------------------------------------------------------

    def _has_packed_store_marker(self) -> Optional[Path]:
        """Detect a packed sparse-zarr store from OME-NGFF multiscales metadata."""
        candidate_paths: List[Path] = []
        for vol in self._volumes:
            img_p = getattr(vol, 'image_path', None)
            if img_p is not None:
                candidate_paths.append(Path(img_p))
            lbl_paths = getattr(vol, 'label_paths', None)
            if isinstance(lbl_paths, dict):
                for lp in lbl_paths.values():
                    if lp is not None:
                        candidate_paths.append(Path(lp))
        if getattr(self, 'data_path', None) is not None:
            for sub in ('images', 'labels'):
                subdir = Path(self.data_path) / sub
                if subdir.is_dir():
                    for p in sorted(subdir.glob('*.zarr')):
                        candidate_paths.append(p)
        seen = set()
        for cand in candidate_paths:
            key = str(cand)
            if key in seen:
                continue
            seen.add(key)
            if _zarr_group_is_packed_samples(cand):
                return cand
        return None

    def _build_patch_index(self) -> None:
        """Build the index of valid patches."""
        # Check for samples_mapping.json (packed sparse zarr format)
        mapping_file = self.data_path / 'samples_mapping.json'
        if mapping_file.exists():
            self._load_from_mapping(mapping_file)
            return

        # Try to load from pre-computed cache
        cache_data = self._try_load_cache()
        if cache_data is not None:
            self._load_from_cache(cache_data)
        else:
            # No cache found - enumerate all patches without validation
            logger.warning(
                "No patch cache found. Enumerating all patches without validation. "
                "Run `vesuvius.find_patches --config <config.yaml>` to generate cache."
            )
            self._enumerate_all_patches()

            logger.info(
                "Patch index built: %d labeled FG, %d unlabeled FG, %d total",
                self._n_labeled_fg, self._n_unlabeled_fg, len(self._patches)
            )

        # If this store carries the packer's multiscales marker (`is_packed_samples=True`)
        # but samples_mapping.json is missing, preserve packed provenance status so strict
        # external validation fails closed instead of falling back to frame 'volume'.
        packed_marker = self._has_packed_store_marker()
        if packed_marker is not None:
            self._is_packed_mapping = True
            self._invalid_packed_mapping_reason = (
                f"Missing samples_mapping.json for packed sparse-zarr store "
                f"(detected multiscales metadata is_packed_samples=True in '{packed_marker.name}')"
            )
            logger.warning(
                "%s; strict external validation will refuse to treat packed coordinates as source identity.",
                self._invalid_packed_mapping_reason,
            )
            for patch in self._patches:
                patch.is_packed = True

    def _load_from_mapping(self, mapping_file: Path) -> None:
        """
        Load valid patches from samples_mapping.json (packed sparse zarr format).

        This method generates patches directly from known sample positions,
        avoiding the need to scan the entire sparse volume for valid regions.

        Parameters
        ----------
        mapping_file : Path
            Path to the samples_mapping.json file
        """
        self._is_packed_mapping = True
        self._invalid_packed_mapping_reason = None
        self._unsupported_packed_pyramid_reason = None
        if int(getattr(self, 'ome_zarr_resolution', 0) or 0) != 0:
            self._unsupported_packed_pyramid_reason = (
                f"Packed sparse-zarr store was opened at ome_zarr_resolution={self.ome_zarr_resolution}, "
                "but samples_mapping.json records level-0 zarr_position coordinates; slicing a "
                "downsampled packed pyramid level with level-0 positions reads different voxels than mapped. "
                "To recover: set ome_zarr_resolution=0 for packed sparse-zarr exports (or pack "
                "pre-downsampled TIFs at level 0 with explicit source_scale and source_bounds)."
            )

        def _fallback_from_invalid_mapping(reason: str) -> None:
            self._invalid_packed_mapping_reason = reason
            logger.warning("%s; falling back to standard validation", reason)
            if self.skip_patch_validation:
                self._enumerate_all_patches()
            else:
                # Same path _build_patch_index takes when there is no mapping:
                # a validated cache if one exists, otherwise plain enumeration.
                cache_data = self._try_load_cache()
                if cache_data is not None:
                    self._load_from_cache(cache_data)
                else:
                    self._enumerate_all_patches()
            # Keep packed status on fallback patches so strict external-validation
            # isolation cannot mistake packed grid coordinates for source coordinates.
            for patch in self._patches:
                patch.is_packed = True

        try:
            with open(mapping_file) as f:
                mapping = json.load(f)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _fallback_from_invalid_mapping(f"Invalid or unreadable {mapping_file.name}: {exc}")
            return

        if not isinstance(mapping, dict):
            _fallback_from_invalid_mapping(
                f"Invalid {mapping_file.name}: expected JSON object at top level"
            )
            return

        # Check for target name mismatch
        mapping_target = mapping.get('target_name')
        if mapping_target and mapping_target not in self.target_names:
            logger.warning(
                "Mapping file target '%s' not in config targets %s. "
                "Labels may not be found. Consider adding '%s' to your config targets.",
                mapping_target, self.target_names, mapping_target
            )

        layout = mapping.get('layout')
        samples = mapping.get('samples')
        if not isinstance(layout, dict) or not isinstance(samples, list):
            _fallback_from_invalid_mapping(
                f"Invalid {mapping_file.name}: missing layout object or samples list"
            )
            return

        sample_shape = tuple(layout.get('sample_shape', []))
        gap_size = layout.get('gap_size', 0)

        # Check if patch size would intrude into neighboring samples
        if sample_shape:
            axis_names = ['Z', 'Y', 'X'] if not self.is_2d else ['Y', 'X']
            for i, (ps, ss) in enumerate(zip(self.patch_size, sample_shape)):
                max_safe_size = ss + gap_size
                if ps > max_safe_size:
                    logger.warning(
                        "patch_size[%s]=%d > sample_shape[%s]=%d + gap_size=%d. "
                        "Patches may extend into neighbor region - will zero out intrusion.",
                        axis_names[i], ps, axis_names[i], ss, gap_size
                    )

        if not sample_shape or not samples:
            _fallback_from_invalid_mapping(
                f"Invalid or empty {mapping_file.name}: missing layout.sample_shape or samples"
            )
            return

        logger.info(f"Loading patches from mapping file: {len(samples)} samples")
        mapping_source = mapping.get('source', {}) if isinstance(mapping.get('source'), dict) else {}
        mapping_frame_id = mapping_source.get('source_frame_id')
        mapping_scale = mapping_source.get('source_scale')

        # Track unlabeled samples
        unlabeled_sample_count = 0

        # Generate patches within each sample region
        for sample_info in samples:
            zarr_pos = tuple(sample_info['zarr_position'])
            # Use sample-specific shape if available, otherwise layout shape
            s_shape = tuple(sample_info.get('sample_shape', sample_shape))
            source_filename = sample_info.get('filename')
            orig_shape_raw = sample_info.get('original_shape')
            orig_shape: Optional[Tuple[int, ...]] = None
            geometry_verified = False
            if (
                isinstance(orig_shape_raw, (list, tuple))
                and len(orig_shape_raw) == len(s_shape)
                and all(isinstance(v, (int, float)) and int(v) > 0 for v in orig_shape_raw)
            ):
                orig_shape = tuple(int(v) for v in orig_shape_raw)
                geometry_verified = True
            else:
                verified_shape = _read_verified_source_tif_shape(
                    mapping_source.get('path'),
                    source_filename,
                    len(s_shape),
                )
                if verified_shape is not None:
                    orig_shape = verified_shape
                    geometry_verified = True

            original_coords = sample_info.get('original_coords')
            if original_coords is None and source_filename:
                original_coords = _parse_sample_filename_coords(source_filename)

            sample_frame_id = sample_info.get('source_frame_id') or mapping_frame_id
            if sample_frame_id is None and isinstance(original_coords, dict):
                sample_frame_id = original_coords.get('segment')

            frame_z: Optional[int] = None
            if self.is_2d and sample_frame_id is not None:
                m_z = _FRAME_Z_SUFFIX_RE.match(str(sample_frame_id).strip())
                if m_z:
                    # Normalize "<frame>:z=<z>" back to canonical frame + Z plane,
                    # without ever converting a placeholder frame into a valid one.
                    candidate_base = m_z.group('base').strip()
                    if not _is_placeholder_frame(candidate_base):
                        sample_frame_id = candidate_base
                        frame_z = int(m_z.group('z'))

            explicit_sb = sample_info.get('source_bounds')
            sb_is_3d = (
                isinstance(explicit_sb, (list, tuple))
                and len(explicit_sb) == 2
                and isinstance(explicit_sb[0], (list, tuple))
                and isinstance(explicit_sb[1], (list, tuple))
                and len(explicit_sb[0]) == 3
                and len(explicit_sb[1]) == 3
            )
            slice_z: Optional[float] = None
            plane_unresolved = False
            if self.is_2d:
                if not sb_is_3d:
                    raw_slice_z = sample_info.get('source_z')
                    if raw_slice_z is None and isinstance(original_coords, dict) and 'z' in original_coords:
                        raw_slice_z = original_coords['z']
                    if raw_slice_z is None:
                        raw_slice_z = frame_z
                    if raw_slice_z is not None:
                        slice_z = float(raw_slice_z)
                    else:
                        plane_unresolved = True

            sample_scale = sample_info.get('source_scale', mapping_scale)
            sample_scale_tuple: Optional[Tuple[float, ...]]
            if isinstance(sample_scale, (list, tuple)):
                raw_scale_tuple = tuple(float(v) for v in sample_scale)
                # Lift 2D in-plane scale (sy, sx) to 3D (1.0, sy, sx) when 2D slices
                # carry canonical 3D (z, y, x) plane bounds.
                if self.is_2d and len(raw_scale_tuple) == 2 and (sb_is_3d or slice_z is not None):
                    sample_scale_tuple = (1.0, raw_scale_tuple[0], raw_scale_tuple[1])
                else:
                    sample_scale_tuple = raw_scale_tuple
            elif sample_scale is not None:
                s_val = float(sample_scale)
                if self.is_2d and (sb_is_3d or slice_z is not None):
                    sample_scale_tuple = (1.0, s_val, s_val)
                else:
                    sample_scale_tuple = (s_val,) * len(self.patch_size)
            else:
                sample_scale_tuple = None
            sample_raw_level = sample_info.get('raw_level', self.ome_zarr_resolution)

            coord_axes = ('y', 'x') if self.is_2d else ('z', 'y', 'x')
            sample_origin = None
            if isinstance(original_coords, dict) and all(ax in original_coords for ax in coord_axes):
                sample_origin = tuple(float(original_coords[ax]) for ax in coord_axes)

            # Read pre-computed label validation from preprocessing (if available)
            has_labels = sample_info.get('has_labels', True)
            if not has_labels:
                unlabeled_sample_count += 1

            # Compute effective region size for tiling
            # If allow_gap_extension is True, extend region into gap for more patches
            if self.allow_gap_extension and gap_size > 0:
                effective_shape = tuple(s + gap_size for s in s_shape)
            else:
                effective_shape = s_shape

            # Generate patch positions within this sample region
            if self.is_2d:
                positions = self._iter_2d_positions_in_region(zarr_pos, effective_shape)
            else:
                positions = self._iter_3d_positions_in_region(zarr_pos, effective_shape)

            # Compute safe boundary for this sample (sample data + gap, before next sample)
            safe_boundary = tuple(p + s + gap_size for p, s in zip(zarr_pos, s_shape))

            for pos in positions:
                # Skip patches where >50% would be padding (outside sample data region)
                data_ratio = self._compute_data_overlap_ratio(pos, zarr_pos, s_shape)
                if data_ratio < 0.5:
                    continue

                sample_offset = tuple(int(p - zp) for p, zp in zip(pos, zarr_pos))
                # Clip patch extent to actual sample data (exclude gap padding)
                rel_start = tuple(max(0, o) for o in sample_offset)
                rel_end = tuple(
                    min(int(s), o + int(ps))
                    for o, ps, s in zip(sample_offset, self.patch_size, s_shape)
                )
                patch_source_bounds = None
                bounds_are_canonical = False
                if explicit_sb is not None and all(a < b for a, b in zip(rel_start, rel_end)):
                    sb_lo, sb_hi = explicit_sb
                    sb_offset = 1 if (self.is_2d and sb_is_3d and len(rel_start) == 2) else 0
                    # Map sample-voxel rel_start/rel_end into [sb_lo, sb_hi], expanding to
                    # cover linear interpolation support whenever the sample was resized.
                    if sb_offset == 1:
                        patch_lo = [float(sb_lo[0])]
                        patch_hi = [float(sb_hi[0])]
                    elif self.is_2d and slice_z is not None:
                        patch_lo = [slice_z]
                        patch_hi = [slice_z + 1.0]
                    else:
                        patch_lo = []
                        patch_hi = []
                    for i in range(len(rel_start)):
                        lo_i, hi_i = float(sb_lo[i + sb_offset]), float(sb_hi[i + sb_offset])
                        packed_n = int(s_shape[i])
                        if orig_shape is not None:
                            orig_n = orig_shape[i]
                        else:
                            span_total = hi_i - lo_i
                            # Infer upsampling without original_shape when integer source span < packed size
                            if (
                                span_total >= 2.0
                                and abs(span_total - round(span_total)) < 1e-6
                                and int(round(span_total)) < packed_n
                            ):
                                orig_n = int(round(span_total))
                            else:
                                orig_n = packed_n
                        p_lo_i, p_hi_i = _map_packed_axis_to_source(
                            rel_start[i], rel_end[i], packed_n, orig_n, lo_i, hi_i
                        )
                        patch_lo.append(p_lo_i)
                        patch_hi.append(p_hi_i)
                    patch_source_bounds = (tuple(patch_lo), tuple(patch_hi))
                    # Explicit sample source_bounds are already in canonical source units;
                    # do not multiply by source_scale a second time downstream.
                    bounds_are_canonical = True
                elif sample_origin is not None and all(a < b for a, b in zip(rel_start, rel_end)):
                    effective_orig_shape = orig_shape if orig_shape is not None else tuple(int(s) for s in s_shape)
                    if self.is_2d and slice_z is not None:
                        patch_lo = [slice_z]
                        patch_hi = [slice_z + 1.0]
                    else:
                        patch_lo = []
                        patch_hi = []
                    for i in range(len(sample_origin)):
                        lo_i = sample_origin[i]
                        orig_n = effective_orig_shape[i]
                        hi_i = lo_i + float(orig_n)
                        p_lo_i, p_hi_i = _map_packed_axis_to_source(
                            rel_start[i], rel_end[i], int(s_shape[i]), orig_n, lo_i, hi_i
                        )
                        patch_lo.append(p_lo_i)
                        patch_hi.append(p_hi_i)
                    patch_source_bounds = (tuple(patch_lo), tuple(patch_hi))

                self._patches.append(PatchInfo(
                    volume_index=0,  # Single packed volume
                    volume_name=self._volumes[0].volume_id if self._volumes else 'volume',
                    position=pos,
                    patch_size=self.patch_size,
                    is_unlabeled_fg=not has_labels,
                    safe_boundary=safe_boundary,
                    source_frame_id=sample_frame_id,
                    source_bounds=patch_source_bounds,
                    source_filename=source_filename,
                    sample_offset=sample_offset,
                    source_scale=sample_scale_tuple,
                    raw_level=sample_raw_level,
                    is_packed=True,
                    source_bounds_are_canonical=bounds_are_canonical,
                    source_geometry_unverified=not geometry_verified,
                    source_plane_unresolved=plane_unresolved,
                ))

        # Update counts
        self._n_labeled_fg = sum(1 for p in self._patches if not p.is_unlabeled_fg)
        self._n_unlabeled_fg = sum(1 for p in self._patches if p.is_unlabeled_fg)

        if unlabeled_sample_count > 0:
            logger.warning(
                "%d of %d samples have no labels (marked as unlabeled)",
                unlabeled_sample_count, len(samples)
            )
        logger.info(
            f"Generated {len(self._patches)} patches from {len(samples)} samples "
            f"({self._n_labeled_fg} labeled, {self._n_unlabeled_fg} unlabeled)"
        )

    def _iter_2d_positions_in_region(
        self,
        region_start: Tuple[int, int],
        region_size: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Generate 2D patch positions within a specific region."""
        ry, rx = region_start
        rh, rw = region_size
        ph, pw = self.patch_size

        positions = []
        for y in range(ry, ry + max(1, rh - ph + 1), ph):
            for x in range(rx, rx + max(1, rw - pw + 1), pw):
                positions.append((y, x))
        return positions

    def _iter_3d_positions_in_region(
        self,
        region_start: Tuple[int, int, int],
        region_size: Tuple[int, int, int],
    ) -> List[Tuple[int, int, int]]:
        """Generate 3D patch positions within a specific region."""
        rz, ry, rx = region_start
        rd, rh, rw = region_size
        pd, ph, pw = self.patch_size

        positions = []
        for z in range(rz, rz + max(1, rd - pd + 1), pd):
            for y in range(ry, ry + max(1, rh - ph + 1), ph):
                for x in range(rx, rx + max(1, rw - pw + 1), pw):
                    positions.append((z, y, x))
        return positions

    def _compute_data_overlap_ratio(
        self,
        patch_pos: Tuple[int, ...],
        sample_pos: Tuple[int, ...],
        sample_shape: Tuple[int, ...],
    ) -> float:
        """
        Compute the fraction of a patch that overlaps with actual sample data.

        Parameters
        ----------
        patch_pos : Tuple[int, ...]
            Start position of the patch in zarr coordinates
        sample_pos : Tuple[int, ...]
            Start position of the sample in zarr coordinates
        sample_shape : Tuple[int, ...]
            Shape of the sample data (excluding gap)

        Returns
        -------
        float
            Ratio of patch volume that overlaps with sample data (0.0 to 1.0)
        """
        overlap_volume = 1
        patch_volume = 1

        for i, ps in enumerate(self.patch_size):
            patch_start = patch_pos[i]
            patch_end = patch_start + ps
            sample_start = sample_pos[i]
            sample_end = sample_start + sample_shape[i]

            # Compute overlap on this axis
            overlap_start = max(patch_start, sample_start)
            overlap_end = min(patch_end, sample_end)
            overlap = max(0, overlap_end - overlap_start)

            overlap_volume *= overlap
            patch_volume *= ps

        return overlap_volume / patch_volume if patch_volume > 0 else 0.0

    def _enumerate_all_patches(self) -> None:
        """Enumerate all patches without validation (for dense labels)."""
        stride = tuple(self.patch_size)

        for vol_idx, vol in enumerate(self._volumes):
            if self.is_2d:
                positions = self._iter_2d_positions(vol.spatial_shape, stride)
            else:
                positions = self._iter_3d_positions(vol.spatial_shape, stride)

            for pos in positions:
                self._patches.append(PatchInfo(
                    volume_index=vol_idx,
                    volume_name=vol.volume_id,
                    position=pos,
                    patch_size=self.patch_size,
                ))

        self._n_labeled_fg = len(self._patches)

    def _try_load_cache(self):
        """Attempt to load patch cache using current validation params."""
        from vesuvius.models.preprocessing.patches import try_load_patch_cache

        # Get valid_patch_value from target config, with dataset-level fallback
        valid_patch_value = None
        for target_name in self.target_names:
            info = self.targets.get(target_name, {})
            if 'valid_patch_value' in info:
                valid_patch_value = info['valid_patch_value']
                break
        if valid_patch_value is None:
            dataset_cfg = getattr(self.mgr, "dataset_config", {}) or {}
            valid_patch_value = dataset_cfg.get("valid_patch_value")

        volume_ids = [vol.volume_id for vol in self._volumes]

        return try_load_patch_cache(
            cache_dir=self.cache_dir,
            data_path=self.data_path,
            volume_ids=volume_ids,
            patch_size=self.patch_size,
            min_labeled_ratio=self.min_labeled_ratio,
            bbox_threshold=self.min_bbox_percent,
            valid_patch_find_resolution=self.valid_patch_find_resolution,
            valid_patch_value=valid_patch_value,
            unlabeled_fg_enabled=self.unlabeled_fg_enabled,
            unlabeled_fg_threshold=self.unlabeled_fg_threshold,
            unlabeled_fg_bbox_threshold=self.unlabeled_fg_bbox_threshold,
        )

    def _load_from_cache(self, cache_data) -> None:
        """Load patches from cache data."""
        # Build volume name -> index mapping
        volume_name_to_idx = {vol.volume_id: idx for idx, vol in enumerate(self._volumes)}

        # Add FG patches
        for entry in cache_data.fg_patches:
            vol_idx = volume_name_to_idx.get(entry.volume_name, entry.volume_idx)
            self._patches.append(PatchInfo(
                volume_index=vol_idx,
                volume_name=entry.volume_name,
                position=entry.position,
                patch_size=self.patch_size,
                is_unlabeled_fg=False,
            ))
        self._n_labeled_fg = len(cache_data.fg_patches)

        # Add unlabeled FG patches
        for entry in cache_data.unlabeled_fg_patches:
            vol_idx = volume_name_to_idx.get(entry.volume_name, entry.volume_idx)
            self._patches.append(PatchInfo(
                volume_index=vol_idx,
                volume_name=entry.volume_name,
                position=entry.position,
                patch_size=self.patch_size,
                is_unlabeled_fg=True,
            ))
        self._n_unlabeled_fg = len(cache_data.unlabeled_fg_patches)

        logger.info(
            "Loaded %d patches from cache (%d labeled, %d unlabeled)",
            len(self._patches), self._n_labeled_fg, self._n_unlabeled_fg
        )

    def _iter_2d_positions(
        self,
        spatial_shape: Tuple[int, int],
        stride: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        """Generate all 2D patch positions with given stride."""
        height, width = spatial_shape
        ph, pw = self.patch_size
        sh, sw = stride

        y_positions = list(range(0, max(1, height - ph + 1), sh))
        x_positions = list(range(0, max(1, width - pw + 1), sw))

        return [(y, x) for y in y_positions for x in x_positions]

    def _iter_3d_positions(
        self,
        spatial_shape: Tuple[int, int, int],
        stride: Tuple[int, int, int]
    ) -> List[Tuple[int, int, int]]:
        """Generate all 3D patch positions with given stride."""
        depth, height, width = spatial_shape
        pd, ph, pw = self.patch_size
        sd, sh, sw = stride

        z_positions = list(range(0, max(1, depth - pd + 1), sd))
        y_positions = list(range(0, max(1, height - ph + 1), sh))
        x_positions = list(range(0, max(1, width - pw + 1), sw))

        return [(z, y, x) for z in z_positions for y in y_positions for x in x_positions]

    # -------------------------------------------------------------------------
    # Transforms
    # -------------------------------------------------------------------------

    def _get_skeleton_targets(self) -> tuple[List[str], Dict[str, int]]:
        """Detect targets that need skeleton computation based on loss config.

        Returns
        -------
        tuple[List[str], Dict[str, int]]
            A tuple of (skeleton_targets, skeleton_ignore_values) where:
            - skeleton_targets: List of target names needing skeleton computation
            - skeleton_ignore_values: Dict mapping target_name -> ignore_label value
        """
        SKELETON_LOSSES = {'MedialSurfaceRecall', 'SoftSkeletonRecallLoss', 'DC_SkelREC_and_CE_loss'}
        skeleton_targets = []
        skeleton_ignore_values = {}

        for target_name, target_info in self.targets.items():
            if 'losses' in target_info:
                for loss_cfg in target_info['losses']:
                    if loss_cfg.get('name') in SKELETON_LOSSES:
                        skeleton_targets.append(target_name)
                        # Extract ignore_label if configured
                        ignore_label = target_info.get('ignore_label')
                        if ignore_label is None:
                            ignore_label = target_info.get('ignore_index')
                        if ignore_label is None:
                            ignore_label = target_info.get('ignore_value')
                        if ignore_label is not None:
                            skeleton_ignore_values[target_name] = ignore_label
                        break

        return skeleton_targets, skeleton_ignore_values

    def _initialize_transforms(self) -> None:
        """Initialize augmentation transforms."""
        skeleton_targets, skeleton_ignore_values = self._get_skeleton_targets()

        if self.is_training:
            no_spatial = getattr(self.mgr, 'no_spatial_augmentation', False)
            no_scaling = getattr(self.mgr, 'no_scaling_augmentation', False)

            self.transforms = create_training_transforms(
                patch_size=self.patch_size,
                label_names=self.target_names,
                backend="cuda" if getattr(self.mgr, 'augment_on_device', False) else "cpu",
                no_spatial=no_spatial,
                no_scaling=no_scaling,
                skeleton_targets=skeleton_targets if skeleton_targets else None,
                skeleton_ignore_values=skeleton_ignore_values if skeleton_ignore_values else None,
            )
        elif skeleton_targets:
            # Validation: only apply skeleton generation (no augmentation)
            from vesuvius.models.augmentation.pipelines.training_transforms import create_validation_transforms
            self.transforms = create_validation_transforms(
                label_names=self.target_names,
                skeleton_targets=skeleton_targets,
                skeleton_ignore_values=skeleton_ignore_values if skeleton_ignore_values else None,
            )

    # -------------------------------------------------------------------------
    # Dataset Interface
    # -------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        patch = self._patches[index]
        vol = self._volumes[patch.volume_index]
        size = patch.patch_size
        slices = tuple(slice(p, p + s) for p, s in zip(patch.position, size))
        pad_or_crop = pad_or_crop_2d if self.is_2d else pad_or_crop_3d

        def mask_neighbor_intrusion(data: np.ndarray) -> np.ndarray:
            safe_boundary = patch.safe_boundary
            if safe_boundary is None:
                return data

            ndim = len(patch.position)
            for axis in range(ndim):
                patch_start = patch.position[axis]
                patch_end = patch_start + data.shape[axis]
                boundary = safe_boundary[axis]

                if patch_end > boundary:
                    intrusion_start = max(0, boundary - patch_start)
                    axis_slices = [slice(None)] * ndim
                    axis_slices[axis] = slice(intrusion_start, None)
                    data[tuple(axis_slices)] = 0

            return data

        def load_array(
            arr: Optional[ZarrReader], *, normalize: bool = False, return_original_shape: bool = False
        ) -> np.ndarray | Tuple[np.ndarray, Tuple[int, ...]]:
            if arr is None:
                data = np.zeros(size, dtype=np.float32)
                original_shape = tuple(0 for _ in size)  # All padded
            else:
                data = np.asarray(arr[slices])
                original_shape = data.shape
                if normalize and self.normalizer is not None and data.size:
                    normalized = self.normalizer(
                        {"image": np.asarray(data, dtype=np.float32).reshape(1, 1, -1)}, seed=0
                    )["image"]
                    data = normalized.reshape(data.shape)
                data = pad_or_crop(data.astype(np.float32), size)
            data = mask_neighbor_intrusion(data)
            if return_original_shape:
                return data, original_shape
            return data

        image, original_shape = load_array(vol.image_array, normalize=True, return_original_shape=True)

        # Create padding mask: 1.0 = valid data, 0.0 = padded region
        padding_mask = np.zeros(size, dtype=np.float32)
        valid_slices = tuple(slice(0, min(o, s)) for o, s in zip(original_shape, size))
        padding_mask[valid_slices] = 1.0
        padding_mask = mask_neighbor_intrusion(padding_mask)

        result: Dict[str, torch.Tensor] = {
            'image': torch.from_numpy(image[np.newaxis, ...]),
            'padding_mask': torch.from_numpy(padding_mask[np.newaxis, ...]),
            'patch_info': {
                'volume_name': vol.volume_id,
                'position': patch.position,
            },
        }

        is_unlabeled = True
        for target_name in self.target_names:
            label_arr = vol.label_arrays.get(target_name)
            label_data = load_array(label_arr)
            if label_arr is not None and np.count_nonzero(label_data) > 0:
                is_unlabeled = False
            result[target_name] = torch.from_numpy(label_data[np.newaxis, ...])

        result['is_unlabeled'] = is_unlabeled or patch.is_unlabeled_fg

        if self.transforms is not None and not getattr(self.mgr, 'augment_on_device', False):
            result = self.transforms(result, seed=sample_seed(index))

        return result

    # -------------------------------------------------------------------------
    # Semi-supervised Support
    # -------------------------------------------------------------------------

    def get_labeled_unlabeled_patch_indices(self) -> Tuple[List[int], List[int]]:
        """
        Get indices split into labeled and unlabeled patches.

        Returns
        -------
        labeled_indices : List[int]
            Patches with valid labels (for supervised loss)
        unlabeled_indices : List[int]
            Unlabeled foreground patches (for consistency loss)
        """
        labeled = []
        unlabeled = []

        for idx, patch in enumerate(self._patches):
            if patch.is_unlabeled_fg:
                unlabeled.append(idx)
            else:
                # Check if volume has labels
                vol = self._volumes[patch.volume_index]
                if vol.has_labels:
                    labeled.append(idx)
                else:
                    unlabeled.append(idx)

        return labeled, unlabeled

    @property
    def n_fg(self) -> int:
        """Number of foreground (labeled) patches."""
        return self._n_labeled_fg

    @property
    def n_unlabeled_fg(self) -> int:
        """Number of unlabeled foreground patches."""
        return self._n_unlabeled_fg

    @property
    def valid_patches(self) -> List[PatchInfo]:
        """Access to patch list for compatibility."""
        return self._patches

    @property
    def target_volumes(self) -> Dict[str, List[Dict]]:
        """
        Build target_volumes structure for backward compatibility.

        Provided for compatibility with code that expects this format.
        """
        first_target = self.target_names[0] if self.target_names else 'ink'
        volumes_list = []
        for vol in self._volumes:
            volumes_list.append({
                'volume_id': vol.volume_id,
                'data': {
                    'data': vol.image_array,
                    'label': vol.label_arrays.get(first_target),
                }
            })
        return {first_target: volumes_list}
