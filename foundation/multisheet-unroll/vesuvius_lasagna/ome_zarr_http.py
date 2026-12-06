"""Native-grid CT crops and the two public acquisitions used by the unroller."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from vc_reader import _reader
from vc_reader.reader import open_group


# Pin the acquisition as well as the scroll. Each scroll has several scans.
PUBLIC_VOLUMES = {
    "PHerc0139": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr",
    "PHerc0191": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr",
}
PUBLIC_VOXEL_UM = 9.362


def _ngff_spacing_um(pyramid: dict, path: str) -> float | None:
    """Validate the native grid; resolve NGFF physical spacing when units are declared."""
    axes = pyramid.get("axes")
    units = [None] * 3
    if axes is not None:
        names = [axis.get("name") if isinstance(axis, dict) else axis for axis in axes]
        if names != ["z", "y", "x"]:
            raise ValueError(f"Expected ZYX spatial axes, got {names}")
        if any(isinstance(axis, dict) and axis.get("type", "space") != "space" for axis in axes):
            raise ValueError("All three ZYX axes must be spatial")
        units = [axis.get("unit") if isinstance(axis, dict) else None for axis in axes]

    level = pyramid["datasets"][0]
    transforms = level.get("coordinateTransformations", []) + pyramid.get("coordinateTransformations", [])
    if not any(t.get("type") == "scale" for t in transforms):
        return None
    # Native voxel sizes need the declared transform. Relative level placement
    # is the identity at the finest level, including for anisotropic datasets.
    combined = dict(pyramid, datasets=[dict(level, coordinateTransformations=transforms)])
    scales, _ = _reader.declared_placement({"multiscales": [combined]}, path)
    factors = {"nanometer": 0.001, "micrometer": 1.0, "millimeter": 1000.0, "meter": 1e6}
    known_units = all(unit in factors for unit in units)
    if known_units:
        scales = [s * factors[unit] for s, unit in zip(scales, units)]
    elif len(set(units)) != 1:
        raise ValueError(f"Incompatible NGFF axis units: {units}")
    if (not np.isfinite(scales).all() or min(scales) <= 0
            or not np.allclose(scales, scales[0], rtol=1e-6, atol=0)):
        raise ValueError(f"Reconstruction requires isotropic native voxels, got ZYX scale {scales}")
    return float(scales[0]) if known_units else None


def read_native_crop(
    location: str,
    box: tuple[int, ...],
    *,
    voxel_um: float | None,
    cache_dir: Path | None,
    threads: int,
    connections: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], float]:
    """Return uint8 ZYX voxels, their XYZ origin, native ZYX shape and isotropic spacing."""
    if len(box) != 6:
        raise ValueError("A native crop requires six coordinates: z0,z1,y0,y1,x0,x1")
    with open_group(location, cache_dir=cache_dir, memory_cache=64 << 20,
                    threads=threads, connections=connections) as group:
        levels = group.levels
        if not levels:
            raise ValueError(f"No pyramid levels in {location!r}. Pass the Zarr group root.")
        pyramid = group.multiscales
        if not pyramid and levels[0] != "0":
            raise ValueError("A pyramid without NGFF metadata must have native level 0")
        declared_um = _ngff_spacing_um(pyramid[0], levels[0]) if pyramid else None
        reader = group.level(0)
        if reader.ndim != 3 or reader.dtype != np.uint8:
            raise ValueError(f"Expected a scalar uint8 ZYX volume, got {reader.shape} {reader.dtype}")

        shape = reader.shape
        starts, stops = box[::2], box[1::2]
        if any(start < 0 or stop <= start or stop > size
               for start, stop, size in zip(starts, stops, shape)):
            raise ValueError(f"Native ZYX box {box} is outside shape {shape} or empty")

        spacing = reader.voxel_size_zyx
        if spacing is not None:
            if not np.allclose(spacing, spacing[0], rtol=1e-6, atol=0):
                raise ValueError(f"Reconstruction requires isotropic voxels, got {spacing} µm (ZYX)")
            if voxel_um is None:
                if declared_um is not None and not np.isclose(declared_um, spacing[0], rtol=1e-6, atol=0):
                    raise ValueError("NGFF and volume metadata disagree on voxel size; supply --voxel-um")
                voxel_um = float(spacing[0])
        elif voxel_um is None:
            voxel_um = declared_um
        if voxel_um is None and location.rstrip("/") in PUBLIC_VOLUMES.values():
            voxel_um = PUBLIC_VOXEL_UM
        if voxel_um is None or not np.isfinite(voxel_um) or voxel_um <= 0:
            raise ValueError("A positive isotropic voxel size in micrometers is required; supply --voxel-um")

        selection = tuple(slice(start, stop) for start, stop in zip(starts, stops))
        volume = reader.read(selection)
    return volume, np.asarray(starts[::-1], dtype=np.float64), shape, voxel_um
